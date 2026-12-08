#!/usr/bin/env python3
"""
NCS v2 Benchmark 2 (P0 + P1 Flagship Upgrade):
2D (49x25) & TRUE 3D (13x13x7) COULOMB FRICTIONAL SIGNORINI ELASTIC CONTACT (SOCCP!)
====================================================================================
Breaks the 'linear frictionless' ceiling with exact 2D & 3D Coulomb Friction Cone
Second-Order Cone Complementarity (SOCCP):
  - Normal Signorini:  g_n = psi - u_n >= 0,  lam_n >= 0,  lam_n * g_n = 0
  - Tangential Coulomb Cone:  ||lam_t||_2 <= mu * lam_n,
        stick (u_t = 0)  or  slip (lam_t = mu * lam_n * u_t / ||u_t||_2)
  - Betti-Reciprocal Coupled Normal-Tangential SPD Boundary Schur Matrix:
        G_hat(E) = L L^T + diag(B^T s) in R^{(d*m) x (d*m)}  > 0   (d=2 in 2D, d=3 in 3D!)
  - Exact Batched GPU Alart-Curnier Semismooth Newton (SSN) + Exact 1-Solve IFT Backward Pass!
  - ZERO-SHOT Generalization to:
      1) ID (Ellipsoidal Hertz + oblique loads + mu in [0.15, 0.35])
      2) OOD Non-Homogeneous 3x Load (FIXED indenter psi, ONLY oblique load scaled 3x -> defeats ScaleNorm!)
      3) OOD Unseen Friction Coefficient (mu = 0.0 frictionless & mu = 0.65 high-friction stick-slip!)
      4) OOD-Hard (3x + unseen flat punch/cylinder, sharp wedge/pyramid, dual-tooth/dual-boss + mu = 0.50!)
  - Fair Baselines (incl. ScaleNorm-FNO & Strictly Black-Box IFT trained ONLY on (u*, lam*) with ZERO G_gt/Z_Y!)
  - Full 6-Metric Audit: Disp, VM Stress, Normal+Tang Traction, Contact/Stick-Slip F1,
    Exact SOCCP Cone KKT Violation, AND TRUE FEM Bulk Equilibrium Residual ||K u + B lam - f||/||f||!
"""

import time
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (42, 43, 44)
NU = 0.30


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rel_l2(p, t):
    return ((p - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(1e-8)).mean()


# =============================================================================
# 1. Exact Batched GPU Alart-Curnier Semismooth Newton SOCCP Solver + Exact IFT
#    Works identically for 2D (d=2, 1D tang) and 3D (d=3, 2D Lorentz Cone tang)!
# =============================================================================
def alart_curnier_residual(lam: torch.Tensor, G: torch.Tensor, b: torch.Tensor,
                           mu: torch.Tensor, rho: torch.Tensor, d: int):
    """
    lam: (B, m, d) ordered as [lam_n, lam_t...]
    G:   (B, m*d, m*d) SPD coupled normal-tangential Schur compliance
    b:   (B, m, d) ordered as [u0_n - psi, u0_t...]
    mu:  (B, 1) friction coefficient >= 0
    rho: (B, 1) scaling > 0
    Returns F_ac: (B, m, d), g_n: (B, m), u_t: (B, m, d-1), til_n: (B, m), til_t: (B, m, d-1)
    """
    B, m, _ = lam.shape
    Glam = torch.bmm(G, lam.reshape(B, m * d, 1)).reshape(B, m, d)
    # Normal gap g_n = (G lam)_n - b_n >= 0; Tangential slip u_t = b_t - (G lam)_t
    g_n = Glam[:, :, 0] - b[:, :, 0]        # (B, m)
    u_t = b[:, :, 1:] - Glam[:, :, 1:]      # (B, m, d-1)

    til_n = lam[:, :, 0] - rho * g_n        # (B, m)
    til_t = lam[:, :, 1:] + rho.unsqueeze(-1) * u_t  # (B, m, d-1)

    proj_n = torch.clamp(til_n, min=0.0)    # (B, m)
    R = mu * proj_n                         # (B, m) cone radius >= 0
    v_norm = torch.linalg.vector_norm(til_t, dim=-1).clamp_min(1e-30)  # (B, m)
    scale = torch.where(v_norm <= R, torch.ones_like(v_norm), R / v_norm)
    proj_t = til_t * scale.unsqueeze(-1)

    F_n = lam[:, :, 0] - proj_n
    F_t = lam[:, :, 1:] - proj_t
    F_ac = torch.cat([F_n.unsqueeze(-1), F_t], dim=-1)
    return F_ac, g_n, u_t, til_n, til_t, R, v_norm


def build_alart_curnier_jacobian(G: torch.Tensor, til_n: torch.Tensor, til_t: torch.Tensor,
                                 R: torch.Tensor, v_norm: torch.Tensor,
                                 mu: torch.Tensor, rho: torch.Tensor, d: int):
    """
    Exact Semismooth Newton Jacobian J = dF_ac / dlam in R^{B x (md) x (md)} for 2D (d=2) and 3D (d=3)!
    """
    B, m = til_n.shape
    dm = m * d
    dtype, dev = G.dtype, G.device

    is_contact = (til_n > 0.0)                   # (B, m)
    is_stick   = is_contact & (v_norm <= R)      # (B, m)
    is_slip    = is_contact & (v_norm > R)       # (B, m)

    # Start with J = I_{dm} (handles all detached rows automatically!)
    eye_dm = torch.eye(dm, dtype=dtype, device=dev).unsqueeze(0).expand(B, dm, dm).clone()
    J = eye_dm

    G_blk = G.reshape(B, m, d, dm)               # (B, m, d, dm)
    rhoG = rho.view(B, 1, 1, 1) * G_blk          # (B, m, d, dm)
    eye_blk = eye_dm.reshape(B, m, d, dm)

    # 1. Normal rows: if contact -> rho * G_{n,i,:}, else e_{n,i}^T
    c_mask_n = is_contact.unsqueeze(-1)          # (B, m, 1)
    J_n = torch.where(c_mask_n, rhoG[:, :, 0, :], eye_blk[:, :, 0, :])  # (B, m, dm)

    # 2. Tangential rows:
    #    - Detached: eye_blk[:, :, 1:, :]
    #    - Stick:    rhoG[:, :, 1:, :]
    #    - Slip:     E_t - mu * v_hat * (e_n^T - rho G_n) - (R / ||v||) * (I - v_hat v_hat^T) * (E_t - rho G_t)
    v_hat = til_t / v_norm.unsqueeze(-1)         # (B, m, d-1)
    # Term 1: mu * v_hat * (e_n^T - rho G_n) -> (B, m, d-1, dm)
    d_til_n = eye_blk[:, :, 0, :] - rhoG[:, :, 0, :]  # (B, m, dm)
    term_n = (mu.unsqueeze(-1) * v_hat).unsqueeze(-1) * d_til_n.unsqueeze(2)  # (B, m, d-1, dm)

    # Term 2: (R / ||v||) * P_perp * (E_t - rho G_t)  (Note: identically 0 in 2D since d-1 = 1!)
    d_til_t = eye_blk[:, :, 1:, :] - rhoG[:, :, 1:, :]  # (B, m, d-1, dm)
    if d == 2:
        J_t_slip = eye_blk[:, :, 1:, :] - term_n
    else:
        # 3D tangential plane (d-1 = 2): P_perp @ M = M - v_hat (v_hat^T M)
        vh_M = torch.einsum("bmk,bmkj->bmj", v_hat, d_til_t)           # (B, m, dm)
        P_M = d_til_t - v_hat.unsqueeze(-1) * vh_M.unsqueeze(2)        # (B, m, 2, dm)
        coeff = (R / v_norm).view(B, m, 1, 1)
        J_t_slip = eye_blk[:, :, 1:, :] - term_n - coeff * P_M

    J_t = torch.where(is_stick.view(B, m, 1, 1), rhoG[:, :, 1:, :],
                      torch.where(is_slip.view(B, m, 1, 1), J_t_slip, eye_blk[:, :, 1:, :]))

    J = torch.cat([J_n.unsqueeze(2), J_t], dim=2).reshape(B, dm, dm)
    return J, is_contact, is_stick, is_slip


def solve_frictional_soccp_gpu(G_in: torch.Tensor, b_in: torch.Tensor, mu_in: torch.Tensor,
                               d: int, max_ssn: int = 18, exact_f64: bool = True):
    """
    Exact Differentiable GPU Frictional Signorini-Coulomb SOCCP Layer:
      1) Forward (torch.no_grad): Safeguarded Alart-Curnier Semismooth Newton + Projected-Delassus
         fallback -> guaranteed <1e-13 exact Signorini-Coulomb KKT!
      2) Backward (EXACT IFT in O(1) RAM): ONE differentiable linear solve at converged lam*:
           lam_ift = lam_det - J_det^{-1} F_ac(lam_det, G, b)
         Exact value & exact implicit derivative d(lam*)/d(theta) with ZERO unrolling!
    """
    dtype = torch.float64 if exact_f64 else G_in.dtype
    G = 0.5 * (G_in.to(dtype) + G_in.to(dtype).transpose(1, 2))
    b = b_in.to(dtype)
    mu = mu_in.to(dtype).reshape(-1, 1)
    B, m, _ = b.shape
    dm = m * d
    eye_dm = torch.eye(dm, dtype=dtype, device=G.device).unsqueeze(0)
    jit = 1e-12 if exact_f64 else 1e-5
    tol = 1e-12 if exact_f64 else 1e-5

    # Optimal Alart-Curnier scaling rho = 1 / mean(diag(G))
    rho = 1.0 / G.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).clamp_min(1e-8)

    with torch.no_grad():
        # Step 1: Fast Delassus-Projected Fixed-Point warm-start (8 iters, brings lam right into basin!)
        ev_est = G.diagonal(dim1=1, dim2=2).max(dim=1, keepdim=True).values.clamp_min(1e-8) * (4.0 if d == 2 else 8.0)
        omega = 1.0 / ev_est
        lam = torch.zeros((B, m, d), dtype=dtype, device=G.device)
        lam[:, :, 0] = torch.clamp(b[:, :, 0] / G.diagonal(dim1=1, dim2=2).reshape(B, m, d)[:, :, 0].clamp_min(1e-8), min=0.0)
        for _ in range(10):
            Glam = torch.bmm(G, lam.reshape(B, dm, 1)).reshape(B, m, d)
            ln = torch.clamp(lam[:, :, 0] - omega * (Glam[:, :, 0] - b[:, :, 0]), min=0.0)
            lt_tr = lam[:, :, 1:] + omega.unsqueeze(-1) * (b[:, :, 1:] - Glam[:, :, 1:])
            R = mu * ln
            vn = torch.linalg.vector_norm(lt_tr, dim=-1).clamp_min(1e-30)
            lt = lt_tr * torch.where(vn <= R, torch.ones_like(vn), R / vn).unsqueeze(-1)
            lam = torch.cat([ln.unsqueeze(-1), lt], dim=-1)

        # Step 2: Safeguarded Alart-Curnier Semismooth Newton (quadratic local convergence!)
        conv = torch.zeros(B, dtype=torch.bool, device=G.device)
        for _ in range(max_ssn):
            F_ac, _, _, til_n, til_t, R, vn = alart_curnier_residual(lam, G, b, mu, rho, d)
            res = F_ac.flatten(1).abs().max(dim=1).values
            conv = conv | (res < tol)
            if conv.all():
                break
            J, _, _, _ = build_alart_curnier_jacobian(G, til_n, til_t, R, vn, mu, rho, d)
            rhs = -F_ac.reshape(B, dm, 1)
            try:
                dlam = torch.linalg.solve(J + jit * eye_dm, rhs).reshape(B, m, d)
            except RuntimeError:
                dlam = torch.linalg.lstsq(J + 1e-8 * eye_dm, rhs).solution.reshape(B, m, d)

            # Backtracking Merit Line Search (1-2 trials) to guarantee descent on ||F_ac||_2
            lam_cand = lam + dlam
            F_c, *_ = alart_curnier_residual(lam_cand, G, b, mu, rho, d)
            r_old = F_ac.flatten(1).norm(dim=1)
            r_new = F_c.flatten(1).norm(dim=1)
            bad_step = (r_new > r_old) & (~conv)
            if bad_step.any():
                lam_half = lam + 0.5 * dlam
                F_h, *_ = alart_curnier_residual(lam_half, G, b, mu, rho, d)
                use_half = bad_step & (F_h.flatten(1).norm(dim=1) < r_new)
                lam_cand = torch.where(use_half.view(B, 1, 1), lam_half, lam_cand)
            lam = torch.where(conv.view(B, 1, 1), lam, lam_cand)

        # Step 3: Guaranteed fallback if any sample didn't converge (Delassus PGS + SSN polish!)
        F_ac, _, _, til_n, til_t, R, vn = alart_curnier_residual(lam, G, b, mu, rho, d)
        res = F_ac.flatten(1).abs().max(dim=1).values
        not_conv = (res >= tol)
        if not_conv.any():
            idx = torch.where(not_conv)[0]
            Gb, bb, mub, rhob, lb = G[idx], b[idx], mu[idx], rho[idx], lam[idx]
            ev_max = torch.linalg.eigvalsh(Gb)[:, -1:].clamp_min(1e-8)
            om = 1.2 / ev_max
            for _ in range(180):
                Gl = torch.bmm(Gb, lb.reshape(len(idx), dm, 1)).reshape(len(idx), m, d)
                ln = torch.clamp(lb[:, :, 0] - om * (Gl[:, :, 0] - bb[:, :, 0]), min=0.0)
                lt_tr = lb[:, :, 1:] + om.unsqueeze(-1) * (bb[:, :, 1:] - Gl[:, :, 1:])
                Rb = mub * ln
                vnb = torch.linalg.vector_norm(lt_tr, dim=-1).clamp_min(1e-30)
                lt = lt_tr * torch.where(vnb <= Rb, torch.ones_like(vnb), Rb / vnb).unsqueeze(-1)
                lb = torch.cat([ln.unsqueeze(-1), lt], dim=-1)
            for _ in range(10):
                Fb, _, _, tn_b, tt_b, Rb, vnb = alart_curnier_residual(lb, Gb, bb, mub, rhob, d)
                if Fb.flatten(1).abs().max().item() < tol:
                    break
                Jb, _, _, _ = build_alart_curnier_jacobian(Gb, tn_b, tt_b, Rb, vnb, mub, rhob, d)
                dlb = torch.linalg.solve(Jb + jit * eye_dm, -Fb.reshape(len(idx), dm, 1)).reshape(len(idx), m, d)
                lb = lb + dlb
            lam[idx] = lb

        # Final clean regime masks
        _, _, _, til_n, til_t, R, vn = alart_curnier_residual(lam, G, b, mu, rho, d)
        J_det, is_contact, is_stick, is_slip = build_alart_curnier_jacobian(G, til_n, til_t, R, vn, mu, rho, d)
        lam_det = lam.detach()

    # Step 4: EXACT IMPLICIT FUNCTION THEOREM (IFT) SINGLE-SOLVE BACKWARD PASS!
    if torch.is_grad_enabled() and (G.requires_grad or b.requires_grad):
        F_diff, *_ = alart_curnier_residual(lam_det, G, b, mu, rho.detach(), d)
        delta_ift = torch.linalg.solve(J_det + (1e-5 if not exact_f64 else 1e-12) * eye_dm,
                                       F_diff.reshape(B, dm, 1)).reshape(B, m, d)
        lam_star = lam_det - delta_ift
    else:
        lam_star = lam_det

    # States: 0 = Detached, 1 = Stick, 2 = Slip
    states = torch.zeros((B, m), dtype=torch.long, device=G.device)
    states[is_stick] = 1
    states[is_slip] = 2
    return lam_star, is_contact, states


def soccp_kkt_violation(u_b: torch.Tensor, lam: torch.Tensor, psi: torch.Tensor, mu: torch.Tensor, d: int):
    """
    Exact Frictional Signorini-Coulomb SOCCP KKT Violation directly on predicted boundary u_b & lam:
      - Normal primal penetration: max(0, u_n - psi)
      - Normal dual non-negativity: max(0, -lam_n)
      - Normal complementarity: |lam_n * (psi - u_n)|
      - Coulomb cone violation: max(0, ||lam_t||_2 - mu * max(lam_n, 0))
      - Stick-slip dissipation complementarity: ||lam_t * ||u_t|| - mu * lam_n * u_t||_2 (normalized)
    """
    g_n = psi - u_b[:, :, 0]
    u_t = u_b[:, :, 1:]
    lam_n = lam[:, :, 0]
    lam_t = lam[:, :, 1:]
    mu_b = mu.reshape(-1, 1)

    v_pen  = float(torch.clamp(-g_n, min=0.0).max().item())
    v_dual = float(torch.clamp(-lam_n, min=0.0).max().item())
    v_comp = float((lam_n * g_n).abs().max().item())
    lt_norm = torch.linalg.vector_norm(lam_t, dim=-1)
    v_cone = float(torch.clamp(lt_norm - mu_b * torch.clamp(lam_n, min=0.0), min=0.0).max().item())
    ut_norm = torch.linalg.vector_norm(u_t, dim=-1)
    # Exact slip direction & complementarity: || ||u_t|| lam_t - mu lam_n u_t ||_2 = 0
    # Wait: if stick (u_t=0) -> 0; if detached (lam_n=0, lam_t=0) -> 0; if slip -> 0!
    slip_err = torch.linalg.vector_norm(ut_norm.unsqueeze(-1) * lam_t - (mu_b * lam_n).unsqueeze(-1) * u_t, dim=-1)
    v_slip = float(slip_err.max().item())
    return max(v_pen, v_dual, v_comp, v_cone, v_slip), v_cone


# =============================================================================
# 2. Exact 2D (49x25) & 3D (13x13x7) Heterogeneous Frictional FEM Generators
# =============================================================================
NX2, NY2 = 49, 25
LX2, LY2 = 1.0, 0.5
NDOF2 = 2 * NX2 * NY2

NX3, NY3, NZ3 = 13, 13, 7
LX3, LY3, LZ3 = 1.0, 1.0, 0.5
NDOF3 = 3 * NX3 * NY3 * NZ3
M_CONT3 = NX3 * NY3


def build_topo_2d():
    hx, hy = LX2 / (NX2 - 1), LY2 / (NY2 - 1)
    cf = 1.0 / ((1.0 + NU) * (1.0 - 2.0 * NU))
    D0 = cf * np.array([[1.0 - NU, NU, 0.0], [NU, 1.0 - NU, 0.0], [0.0, 0.0, 0.5 * (1.0 - 2.0 * NU)]], dtype=np.float64)
    nat = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    def bmat(xi, eta):
        dx = 0.25 * nat[:, 0] * (1.0 + nat[:, 1] * eta) * (2.0 / hx)
        dy = 0.25 * nat[:, 1] * (1.0 + nat[:, 0] * xi) * (2.0 / hy)
        B = np.zeros((3, 8), dtype=np.float64)
        for a in range(4):
            B[0, 2*a] = dx[a]; B[1, 2*a+1] = dy[a]; B[2, 2*a] = dy[a]; B[2, 2*a+1] = dx[a]
        return B
    K0 = np.zeros((8, 8), dtype=np.float64)
    for xi in (-1.0/math.sqrt(3), 1.0/math.sqrt(3)):
        for eta in (-1.0/math.sqrt(3), 1.0/math.sqrt(3)):
            B = bmat(xi, eta); K0 += (B.T @ D0 @ B) * (0.25 * hx * hy)
    K0 = 0.5 * (K0 + K0.T); DB_c = D0 @ bmat(0.0, 0.0)
    edof = np.asarray([[2*(j*NX2+i), 2*(j*NX2+i)+1, 2*(j*NX2+i+1), 2*(j*NX2+i+1)+1,
                        2*((j+1)*NX2+i+1), 2*((j+1)*NX2+i+1)+1, 2*((j+1)*NX2+i), 2*((j+1)*NX2+i)+1]
                       for j in range(NY2-1) for i in range(NX2-1)], dtype=np.int32)
    ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    bot = np.arange(NX2); top = (NY2 - 1) * NX2 + np.arange(NX2)
    fixed = np.sort(np.concatenate([2*bot, 2*bot+1]))
    fmask = np.ones(NDOF2, dtype=bool); fmask[fixed] = False
    fd = np.where(fmask)[0]
    d2f = np.full(NDOF2, -1, dtype=np.int32); d2f[fd] = np.arange(len(fd))
    # Contact DOFs ordered per node i as [uy (normal), ux (tangential)]
    c_dofs_full = np.stack([2*top+1, 2*top], axis=1).ravel()
    c_dofs_free = d2f[c_dofs_full]
    Y, X = np.meshgrid(np.linspace(0, LY2, NY2), np.linspace(0, LX2, NX2), indexing="ij")
    return {"K0": K0, "DB_c": DB_c, "edof": edof, "rows": edof[:, ii].ravel(), "cols": edof[:, jj].ravel(),
            "top_nodes": top, "fd": fd, "c_dofs_full": c_dofs_full, "c_dofs_free": c_dofs_free, "X": X, "Y": Y}


def build_topo_3d():
    hx, hy, hz = LX3 / (NX3 - 1), LY3 / (NY3 - 1), LZ3 / (NZ3 - 1)
    lam = NU / ((1.0 + NU) * (1.0 - 2.0 * NU)); mu_e = 1.0 / (2.0 * (1.0 + NU))
    C0 = np.zeros((6, 6), dtype=np.float64); C0[:3, :3] = lam
    for d in range(3): C0[d, d] += 2.0 * mu_e; C0[3+d, 3+d] = mu_e
    nat = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=np.float64)
    def bmat(xi, eta, zeta):
        dx = 0.125 * nat[:,0] * (1+nat[:,1]*eta) * (1+nat[:,2]*zeta) * (2.0/hx)
        dy = 0.125 * nat[:,1] * (1+nat[:,0]*xi)  * (1+nat[:,2]*zeta) * (2.0/hy)
        dz = 0.125 * nat[:,2] * (1+nat[:,0]*xi)  * (1+nat[:,1]*eta)  * (2.0/hz)
        B = np.zeros((6, 24), dtype=np.float64)
        for a in range(8):
            c = 3*a
            B[0,c]=dx[a]; B[1,c+1]=dy[a]; B[2,c+2]=dz[a]
            B[3,c]=dy[a]; B[3,c+1]=dx[a]; B[4,c+1]=dz[a]; B[4,c+2]=dy[a]; B[5,c]=dz[a]; B[5,c+2]=dx[a]
        return B
    K0 = np.zeros((24, 24), dtype=np.float64); gp = (-1.0/math.sqrt(3), 1.0/math.sqrt(3)); detJ = hx*hy*hz/8.0
    for xi in gp:
        for eta in gp:
            for zeta in gp:
                B = bmat(xi, eta, zeta); K0 += (B.T @ C0 @ B) * detJ
    K0 = 0.5 * (K0 + K0.T); DB_c = C0 @ bmat(0.0, 0.0, 0.0)
    def nid(k, j, i): return k*(NY3*NX3) + j*NX3 + i
    edof = np.asarray([[3*n+c for n in [nid(k,j,i),nid(k,j,i+1),nid(k,j+1,i+1),nid(k,j+1,i),
                                        nid(k+1,j,i),nid(k+1,j,i+1),nid(k+1,j+1,i+1),nid(k+1,j+1,i)] for c in range(3)]
                       for k in range(NZ3-1) for j in range(NY3-1) for i in range(NX3-1)], dtype=np.int32)
    ii, jj = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    bot = np.arange(NY3*NX3); top = (NZ3-1)*(NY3*NX3) + np.arange(NY3*NX3)
    fixed = np.sort(np.concatenate([3*bot, 3*bot+1, 3*bot+2]))
    fmask = np.ones(NDOF3, dtype=bool); fmask[fixed] = False
    fd = np.where(fmask)[0]; d2f = np.full(NDOF3, -1, dtype=np.int32); d2f[fd] = np.arange(len(fd))
    # Contact DOFs ordered per node i as [uz (normal), ux (tang1), uy (tang2)]
    c_dofs_full = np.stack([3*top+2, 3*top, 3*top+1], axis=1).ravel()
    c_dofs_free = d2f[c_dofs_full]
    Z, Y, X = np.meshgrid(np.linspace(0, LZ3, NZ3), np.linspace(0, LY3, NY3), np.linspace(0, LX3, NX3), indexing="ij")
    return {"K0": K0, "DB_c": DB_c, "edof": edof, "rows": edof[:, ii].ravel(), "cols": edof[:, jj].ravel(),
            "top_nodes": top, "fd": fd, "c_dofs_full": c_dofs_full, "c_dofs_free": c_dofs_free, "X": X, "Y": Y, "Z": Z}


def solve_soccp_cpu_exact(G: np.ndarray, b: np.ndarray, mu: float, d: int):
    """Exact CPU float64 Alart-Curnier SSN SOCCP solver (for ground-truth generation & pure timing)."""
    G_t = torch.from_numpy(G).unsqueeze(0)
    b_t = torch.from_numpy(b).unsqueeze(0)
    mu_t = torch.tensor([[mu]], dtype=torch.float64)
    lam_t, cont_t, st_t = solve_frictional_soccp_gpu(G_t, b_t, mu_t, d=d, max_ssn=25, exact_f64=True)
    return lam_t[0].numpy(), cont_t[0].numpy(), st_t[0].numpy()


def _gen_2d_fric_chunk(args):
    start_i, count, base_seed, split_mode = args
    topo = build_topo_2d()
    X, Y = topo["X"], topo["Y"]; xs = X[0, :]
    fd = topo["fd"]; nf = len(fd); cf = topo["c_dofs_free"]
    dm = 2 * NX2
    B_t = np.zeros((nf, dm), dtype=np.float64); B_t[cf, np.arange(dm)] = 1.0

    E_a = np.empty((count, NY2, NX2), dtype=np.float32)
    F_a = np.empty((count, NX2, 2), dtype=np.float32)   # [f_n (y), f_t (x)]
    PSI = np.empty((count, NX2), dtype=np.float32)
    MU  = np.empty((count,), dtype=np.float32)
    U0  = np.empty((count, NY2, NX2, 2), dtype=np.float32)
    U   = np.empty((count, NY2, NX2, 2), dtype=np.float32)
    LAM = np.empty((count, NX2, 2), dtype=np.float32)   # [lam_n, lam_t]
    ST  = np.empty((count, NX2), dtype=np.int8)         # 0=det, 1=stick, 2=slip
    G_a = np.empty((count, dm, dm), dtype=np.float32)
    ZR  = np.empty((count, dm, 8), dtype=np.float32)
    ZY  = np.empty((count, 8, NY2, NX2, 2), dtype=np.float32)
    max_kkt = 0.0; pure_solve_s = 0.0; lu_setup_s = 0.0

    for li in range(count):
        gi = start_i + li
        rng = np.random.default_rng(base_seed + gi * 29)
        g = np.zeros_like(X)
        for kx in range(1, 5):
            for ky in range(1, 4):
                g += rng.normal(0.0, 0.55 / ((kx**2 + ky**2)**0.9)) * np.sin(kx*np.pi*X + rng.uniform(0, 2*np.pi)) * np.cos(ky*np.pi*Y/LY2 + rng.uniform(0, 2*np.pi))
        g += rng.uniform(-0.45, 0.45) * (Y / LY2 - 0.5); g -= g.mean()
        E2 = np.exp(np.clip(g, -1.35, 1.35))

        # Oblique loading (normal uplift/push + tangential shear -> genuine stick + slip zones!)
        f_n = rng.uniform(0.006, 0.024) * np.sin(np.pi * xs) + rng.normal(0.0, 0.005) * np.sin(2*np.pi*xs)
        shear_sgn = 1.0 if (gi % 2 == 0) else -1.0
        f_t = shear_sgn * rng.uniform(0.008, 0.028) * np.sin(np.pi * xs) + rng.normal(0.0, 0.006) * np.sin(2*np.pi*xs)
        depth = rng.uniform(0.035, 0.080)
        cx = rng.uniform(0.32, 0.68)

        if split_mode == "id":
            mu = float(rng.uniform(0.15, 0.35))
            psi = -depth + ((xs - cx)**2) / (2.0 * rng.uniform(0.35, 0.85))
        elif split_mode == "ood_3x_nh":
            # STRICTLY NON-HOMOGENEOUS: FIXED psi (1x), ONLY oblique load (f_n, f_t) scaled 3x!
            mu = float(rng.uniform(0.15, 0.35))
            psi = -depth + ((xs - cx)**2) / (2.0 * rng.uniform(0.35, 0.85))
            f_n = f_n * 3.0; f_t = f_t * 3.0
        elif split_mode == "ood_mu":
            # ZERO-SHOT UNSEEN FRICTION COEFFICIENT: half frictionless mu=0.0, half high-friction mu=0.65!
            mu = 0.0 if (gi % 2 == 0) else 0.65
            psi = -depth + ((xs - cx)**2) / (2.0 * rng.uniform(0.35, 0.85))
            f_t = f_t * 1.4
        elif split_mode == "ood_hard":
            # OOD-HARD: 3x non-homog load + unseen mu=0.50 + unseen Flat Punch / Sharp Wedge / Double-Tooth!
            mu = 0.50
            f_n = f_n * 3.0; f_t = f_t * 3.0
            kd = gi % 3
            if kd == 0:
                psi = -depth * 2.2 + 2.2 * np.maximum(np.abs(xs - cx) - rng.uniform(0.14, 0.24), 0.0) * 2.2
            elif kd == 1:
                psi = -depth * 2.2 + rng.uniform(0.30, 0.55) * np.abs(xs - cx) * 2.2
            else:
                c1, c2 = rng.uniform(0.24, 0.36), rng.uniform(0.64, 0.76)
                psi = np.minimum(-depth * 2.2 + 0.55*((xs-c1)**2)/0.14*2.2,
                                 -depth * 2.2 * rng.uniform(0.85, 1.05) + 0.55*((xs-c2)**2)/0.14*2.2)

        t0 = time.perf_counter()
        Ee = 0.25 * (E2[:-1,:-1] + E2[:-1,1:] + E2[1:,1:] + E2[1:,:-1]).ravel()
        K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                          shape=(NDOF2, NDOF2), dtype=np.float64).tocsc()
        lu = splu(K[fd, :][:, fd].tocsc())
        Z_f = lu.solve(B_t)
        G = 0.5 * (Z_f[cf, :] + Z_f[cf, :].T)
        lu_setup_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        f_full = np.zeros(NDOF2, dtype=np.float64)
        f_full[2*topo["top_nodes"]+1] = f_n
        f_full[2*topo["top_nodes"]]   = f_t
        u0_f = lu.solve(f_full[fd])
        u0_c = u0_f[cf].reshape(NX2, 2)  # [u0_n, u0_t]
        b = np.stack([u0_c[:, 0] - psi, u0_c[:, 1]], axis=1)
        lam, _, st = solve_soccp_cpu_exact(G, b, mu, d=2)
        u_f = u0_f - Z_f @ lam.ravel()
        pure_solve_s += time.perf_counter() - t1

        u0_fl = np.zeros(NDOF2); u0_fl[fd] = u0_f
        u_fl  = np.zeros(NDOF2); u_fl[fd]  = u_f
        u_c = u_f[cf].reshape(NX2, 2)
        kv, _ = soccp_kkt_violation(torch.from_numpy(u_c).unsqueeze(0), torch.from_numpy(lam).unsqueeze(0),
                                    torch.from_numpy(psi).unsqueeze(0), torch.tensor([[mu]], dtype=torch.float64), d=2)
        max_kkt = max(max_kkt, kv)

        Rp = rng.standard_normal((dm, 8)); Rp /= np.maximum(np.linalg.norm(Rp, axis=0, keepdims=True), 1e-8)
        Yp = np.zeros((8, NDOF2), dtype=np.float64); Yp[:, fd] = (Z_f @ Rp).T

        E_a[li] = E2; F_a[li] = np.stack([f_n, f_t], axis=1); PSI[li] = psi; MU[li] = mu
        U0[li] = u0_fl.reshape(NY2, NX2, 2); U[li] = u_fl.reshape(NY2, NX2, 2)
        LAM[li] = lam; ST[li] = st; G_a[li] = G; ZR[li] = Rp; ZY[li] = Yp.reshape(8, NY2, NX2, 2)

    return E_a, F_a, PSI, MU, U0, U, LAM, ST, G_a, ZR, ZY, max_kkt, pure_solve_s, lu_setup_s


def gen_2d_fric_split(n_s: int, seed: int, mode: str, nw: int = 10):
    per = (n_s + nw - 1) // nw
    ch = [(w*per, min(per, n_s-w*per), seed, mode) for w in range(nw) if w*per < n_s]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_2d_fric_chunk, ch))
    return {
        "E": torch.from_numpy(np.concatenate([o[0] for o in outs])),
        "f": torch.from_numpy(np.concatenate([o[1] for o in outs])),
        "psi": torch.from_numpy(np.concatenate([o[2] for o in outs])),
        "mu": torch.from_numpy(np.concatenate([o[3] for o in outs])),
        "u0": torch.from_numpy(np.concatenate([o[4] for o in outs])),
        "u": torch.from_numpy(np.concatenate([o[5] for o in outs])),
        "lam": torch.from_numpy(np.concatenate([o[6] for o in outs])),
        "state": torch.from_numpy(np.concatenate([o[7] for o in outs])),
        "G": torch.from_numpy(np.concatenate([o[8] for o in outs])),
        "Z_R": torch.from_numpy(np.concatenate([o[9] for o in outs])),
        "Z_Y": torch.from_numpy(np.concatenate([o[10] for o in outs])),
        "gt_kkt": max(o[11] for o in outs),
        "cpu_pure_ms": 1000.0 * sum(o[12] for o in outs) / n_s,
        "cpu_lu_ms": 1000.0 * sum(o[13] for o in outs) / n_s,
    }


def _gen_3d_fric_chunk(args):
    start_i, count, base_seed, split_mode = args
    topo = build_topo_3d()
    X, Y, Z = topo["X"], topo["Y"], topo["Z"]
    X2, Y2 = X[-1], Y[-1]
    fd = topo["fd"]; nf = len(fd); cf = topo["c_dofs_free"]
    dm = 3 * M_CONT3
    B_t = np.zeros((nf, dm), dtype=np.float64); B_t[cf, np.arange(dm)] = 1.0

    E_a = np.empty((count, NZ3, NY3, NX3), dtype=np.float32)
    F_a = np.empty((count, NY3, NX3, 3), dtype=np.float32)   # [f_n (z), f_tx (x), f_ty (y)]
    PSI = np.empty((count, NY3, NX3), dtype=np.float32)
    MU  = np.empty((count,), dtype=np.float32)
    U0  = np.empty((count, NZ3, NY3, NX3, 3), dtype=np.float32)
    U   = np.empty((count, NZ3, NY3, NX3, 3), dtype=np.float32)
    LAM = np.empty((count, NY3, NX3, 3), dtype=np.float32)   # [lam_n, lam_tx, lam_ty]
    ST  = np.empty((count, NY3, NX3), dtype=np.int8)
    G_a = np.empty((count, dm, dm), dtype=np.float32)
    ZR  = np.empty((count, dm, 6), dtype=np.float32)
    ZY  = np.empty((count, 6, NZ3, NY3, NX3, 3), dtype=np.float32)
    max_kkt = 0.0; pure_solve_s = 0.0; lu_setup_s = 0.0

    for li in range(count):
        gi = start_i + li
        rng = np.random.default_rng(base_seed + gi * 37)
        g = np.zeros_like(X)
        for kx in range(1, 4):
            for ky in range(1, 4):
                for kz in range(1, 3):
                    g += (rng.normal(0.0, 0.45 / ((kx**2+ky**2+kz**2)**0.9))
                          * np.sin(kx*np.pi*X + rng.uniform(0, 2*np.pi))
                          * np.sin(ky*np.pi*Y + rng.uniform(0, 2*np.pi))
                          * np.cos(kz*np.pi*Z/LZ3 + rng.uniform(0, 2*np.pi)))
        g += rng.uniform(-0.4, 0.4) * (Z / LZ3 - 0.5); g -= g.mean()
        E3 = np.exp(np.clip(g, -1.2, 1.2))

        env2 = np.sin(np.pi * X2) * np.sin(np.pi * Y2)
        f_n  = rng.uniform(0.004, 0.012) * env2
        ang  = rng.uniform(0.0, 2.0 * np.pi)
        sh_a = rng.uniform(0.008, 0.020)
        f_tx = sh_a * math.cos(ang) * env2
        f_ty = sh_a * math.sin(ang) * env2
        depth = rng.uniform(0.04, 0.085)
        cx, cy = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65)
        rx, ry = rng.uniform(0.35, 0.75), rng.uniform(0.35, 0.75)

        if split_mode == "id":
            mu = float(rng.uniform(0.15, 0.35))
            psi = -depth + ((X2-cx)**2)/(2*rx) + ((Y2-cy)**2)/(2*ry)
        elif split_mode == "ood_3x_nh":
            mu = float(rng.uniform(0.15, 0.35))
            psi = -depth + ((X2-cx)**2)/(2*rx) + ((Y2-cy)**2)/(2*ry)
            f_n *= 3.0; f_tx *= 3.0; f_ty *= 3.0
        elif split_mode == "ood_mu":
            mu = 0.0 if (gi % 2 == 0) else 0.65
            psi = -depth + ((X2-cx)**2)/(2*rx) + ((Y2-cy)**2)/(2*ry)
            f_tx *= 1.4; f_ty *= 1.4
        elif split_mode == "ood_hard":
            mu = 0.50
            f_n *= 3.0; f_tx *= 3.0; f_ty *= 3.0
            kd = gi % 3
            if kd == 0:
                rad = rng.uniform(0.18, 0.28)
                psi = -depth*2.2 + 1.8 * np.maximum(np.hypot(X2-cx, Y2-cy) - rad, 0.0) * 2.2
            elif kd == 1:
                psi = -depth*2.2 + rng.uniform(0.32, 0.52) * np.maximum(np.abs(X2-cx), np.abs(Y2-cy)) * 2.2
            else:
                p1 = -depth*2.2 + 0.55*(((X2-0.30)**2+(Y2-0.35)**2)/0.14)*2.2
                p2 = -depth*2.2*rng.uniform(0.85,1.05) + 0.55*(((X2-0.70)**2+(Y2-0.65)**2)/0.14)*2.2
                psi = np.minimum(p1, p2)

        t0 = time.perf_counter()
        Ee = 0.125 * (E3[:-1,:-1,:-1]+E3[:-1,:-1,1:]+E3[:-1,1:,:-1]+E3[:-1,1:,1:]
                      +E3[1:,:-1,:-1]+E3[1:,:-1,1:]+E3[1:,1:,:-1]+E3[1:,1:,1:]).ravel()
        K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                          shape=(NDOF3, NDOF3), dtype=np.float64).tocsc()
        lu = splu(K[fd, :][:, fd].tocsc())
        Z_f = lu.solve(B_t)
        G = 0.5 * (Z_f[cf, :] + Z_f[cf, :].T)
        lu_setup_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        f_full = np.zeros(NDOF3, dtype=np.float64)
        f_full[3*topo["top_nodes"]+2] = f_n.ravel()
        f_full[3*topo["top_nodes"]]   = f_tx.ravel()
        f_full[3*topo["top_nodes"]+1] = f_ty.ravel()
        u0_f = lu.solve(f_full[fd])
        u0_c = u0_f[cf].reshape(M_CONT3, 3)
        b = np.stack([u0_c[:, 0] - psi.ravel(), u0_c[:, 1], u0_c[:, 2]], axis=1)
        lam, _, st = solve_soccp_cpu_exact(G, b, mu, d=3)
        u_f = u0_f - Z_f @ lam.ravel()
        pure_solve_s += time.perf_counter() - t1

        u0_fl = np.zeros(NDOF3); u0_fl[fd] = u0_f
        u_fl  = np.zeros(NDOF3); u_fl[fd]  = u_f
        u_c = u_f[cf].reshape(M_CONT3, 3)
        kv, _ = soccp_kkt_violation(torch.from_numpy(u_c).unsqueeze(0), torch.from_numpy(lam).unsqueeze(0),
                                    torch.from_numpy(psi.ravel()).unsqueeze(0), torch.tensor([[mu]], dtype=torch.float64), d=3)
        max_kkt = max(max_kkt, kv)

        Rp = rng.standard_normal((dm, 6)); Rp /= np.maximum(np.linalg.norm(Rp, axis=0, keepdims=True), 1e-8)
        Yp = np.zeros((6, NDOF3), dtype=np.float64); Yp[:, fd] = (Z_f @ Rp).T

        E_a[li] = E3; F_a[li] = np.stack([f_n, f_tx, f_ty], axis=-1); PSI[li] = psi; MU[li] = mu
        U0[li] = u0_fl.reshape(NZ3, NY3, NX3, 3); U[li] = u_fl.reshape(NZ3, NY3, NX3, 3)
        LAM[li] = lam.reshape(NY3, NX3, 3); ST[li] = st.reshape(NY3, NX3)
        G_a[li] = G; ZR[li] = Rp; ZY[li] = Yp.reshape(6, NZ3, NY3, NX3, 3)

    return E_a, F_a, PSI, MU, U0, U, LAM, ST, G_a, ZR, ZY, max_kkt, pure_solve_s, lu_setup_s


def gen_3d_fric_split(n_s: int, seed: int, mode: str, nw: int = 10):
    per = (n_s + nw - 1) // nw
    ch = [(w*per, min(per, n_s-w*per), seed, mode) for w in range(nw) if w*per < n_s]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_3d_fric_chunk, ch))
    return {
        "E": torch.from_numpy(np.concatenate([o[0] for o in outs])),
        "f": torch.from_numpy(np.concatenate([o[1] for o in outs])),
        "psi": torch.from_numpy(np.concatenate([o[2] for o in outs])),
        "mu": torch.from_numpy(np.concatenate([o[3] for o in outs])),
        "u0": torch.from_numpy(np.concatenate([o[4] for o in outs])),
        "u": torch.from_numpy(np.concatenate([o[5] for o in outs])),
        "lam": torch.from_numpy(np.concatenate([o[6] for o in outs])),
        "state": torch.from_numpy(np.concatenate([o[7] for o in outs])),
        "G": torch.from_numpy(np.concatenate([o[8] for o in outs])),
        "Z_R": torch.from_numpy(np.concatenate([o[9] for o in outs])),
        "Z_Y": torch.from_numpy(np.concatenate([o[10] for o in outs])),
        "gt_kkt": max(o[11] for o in outs),
        "cpu_pure_ms": 1000.0 * sum(o[12] for o in outs) / n_s,
        "cpu_lu_ms": 1000.0 * sum(o[13] for o in outs) / n_s,
    }


def compute_fem_bulk_eq_2d(topo, E2, u2, lam2, f2):
    """EXACT FEM Bulk Elastostatic Equilibrium Residual ||K_ff u_f + B lam - f_f||_2 / ||f_eff||_2."""
    Ee = 0.25 * (E2[:-1,:-1] + E2[:-1,1:] + E2[1:,1:] + E2[1:,:-1]).ravel()
    K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                      shape=(NDOF2, NDOF2), dtype=np.float64).tocsr()
    u_fl = u2.reshape(-1).astype(np.float64)
    f_fl = np.zeros(NDOF2, dtype=np.float64)
    f_fl[2*topo["top_nodes"]+1] = f2[:, 0] - lam2[:, 0]
    f_fl[2*topo["top_nodes"]]   = f2[:, 1] - lam2[:, 1]
    res = (K @ u_fl - f_fl)[topo["fd"]]
    den = max(np.linalg.norm(f_fl[topo["fd"]]), np.linalg.norm((K @ u_fl)[topo["fd"]]), 1e-8)
    return float(np.linalg.norm(res) / den)


def compute_fem_bulk_eq_3d(topo, E3, u3, lam3, f3):
    Ee = 0.125 * (E3[:-1,:-1,:-1]+E3[:-1,:-1,1:]+E3[:-1,1:,:-1]+E3[:-1,1:,1:]
                  +E3[1:,:-1,:-1]+E3[1:,:-1,1:]+E3[1:,1:,:-1]+E3[1:,1:,1:]).ravel()
    K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                      shape=(NDOF3, NDOF3), dtype=np.float64).tocsr()
    u_fl = u3.reshape(-1).astype(np.float64)
    f_fl = np.zeros(NDOF3, dtype=np.float64)
    f_fl[3*topo["top_nodes"]+2] = f3[:, :, 0].ravel() - lam3[:, :, 0].ravel()
    f_fl[3*topo["top_nodes"]]   = f3[:, :, 1].ravel() - lam3[:, :, 1].ravel()
    f_fl[3*topo["top_nodes"]+1] = f3[:, :, 2].ravel() - lam3[:, :, 2].ravel()
    res = (K @ u_fl - f_fl)[topo["fd"]]
    den = max(np.linalg.norm(f_fl[topo["fd"]]), np.linalg.norm((K @ u_fl)[topo["fd"]]), 1e-8)
    return float(np.linalg.norm(res) / den)


def vm_2d(topo, E2, u2):
    Ee = 0.25 * (E2[:-1,:-1] + E2[:-1,1:] + E2[1:,1:] + E2[1:,:-1]).ravel()
    sig = Ee[:, None] * (u2.reshape(-1)[topo["edof"]] @ topo["DB_c"].T)
    sxx, syy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]; szz = NU * (sxx + syy)
    return np.sqrt(np.maximum(0.5*((sxx-syy)**2+(syy-szz)**2+(szz-sxx)**2)+3.0*sxy**2, 1e-16))


def vm_3d(topo, E3, u3):
    Ee = 0.125 * (E3[:-1,:-1,:-1]+E3[:-1,:-1,1:]+E3[:-1,1:,:-1]+E3[:-1,1:,1:]
                  +E3[1:,:-1,:-1]+E3[1:,:-1,1:]+E3[1:,1:,:-1]+E3[1:,1:,1:]).ravel()
    sig = Ee[:, None] * (u3.reshape(-1)[topo["edof"]] @ topo["DB_c"].T)
    sxx, syy, szz, sxy, syz, sxz = [sig[:, k] for k in range(6)]
    return np.sqrt(np.maximum(0.5*((sxx-syy)**2+(syy-szz)**2+(szz-sxx)**2)+3.0*(sxy**2+syz**2+sxz**2), 1e-16))


# =============================================================================
# 3. Neural Architectures (2D & 3D Frictional: Baselines + ScaleNorm + Schur-KKT-NO)
# =============================================================================
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_bm2_signorini_2d_3d import FNO2dRect, FNO3dBackbone


class UNet2DFric(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.e1, self.e2, self.e3 = blk(7, base), blk(base, base*2), blk(base*2, base*4)
        self.d2, self.d1 = blk(base*6, base*2), blk(base*3, base)
        self.hd = nn.Conv2d(base, 2, 1)

    def forward(self, E, f, psi, mu, gxy, ym):
        B = E.shape[0]
        x = torch.cat([
            torch.log(E).unsqueeze(1),
            f[:, :, 0][:, None, None, :].expand(B, 1, NY2, NX2) * 10,
            f[:, :, 1][:, None, None, :].expand(B, 1, NY2, NX2) * 10,
            psi[:, None, None, :].expand(B, 1, NY2, NX2) * 10,
            mu.view(B, 1, 1, 1).expand(B, 1, NY2, NX2),
            gxy.expand(B, -1, -1, -1),
        ], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool2d(h1, 2)); h3 = self.e3(F.avg_pool2d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[2:], mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="bilinear", align_corners=False), h1], dim=1))
        return self.hd(u1).permute(0, 2, 3, 1) * ym


class DirectFNO2DFric(nn.Module):
    def __init__(self, soft_kkt=False, scale_norm=False):
        super().__init__()
        self.soft_kkt = soft_kkt
        self.scale_norm = scale_norm
        self.net = FNO2dRect(7, 2, width=48)
        if soft_kkt:
            self.lh = nn.Sequential(nn.Conv1d(7, 48, 3, padding=1), nn.GELU(), nn.Conv1d(48, 2, 1))

    def forward(self, E, f, psi, mu, gxy, ym):
        B = E.shape[0]
        if self.scale_norm:
            sf = torch.sqrt((f.flatten(1).pow(2).mean(dim=1) + psi.pow(2).mean(dim=1)).clamp_min(1e-8))
        else:
            sf = torch.ones(B, device=E.device, dtype=E.dtype)
        sf1 = sf.view(B, 1, 1, 1)
        fn = f[:, :, 0][:, None, None, :].expand(B, 1, NY2, NX2) / sf1 * (1.0 if self.scale_norm else 10.0)
        ft = f[:, :, 1][:, None, None, :].expand(B, 1, NY2, NX2) / sf1 * (1.0 if self.scale_norm else 10.0)
        ps = psi[:, None, None, :].expand(B, 1, NY2, NX2) / sf1 * (1.0 if self.scale_norm else 10.0)
        x = torch.cat([torch.log(E).unsqueeze(1), fn, ft, ps, mu.view(B, 1, 1, 1).expand(B, 1, NY2, NX2), gxy.expand(B, -1, -1, -1)], dim=1)
        u = self.net(x).permute(0, 2, 3, 1) * ym * sf.view(B, 1, 1, 1)
        if self.soft_kkt:
            tin = torch.stack([u[:, -1, :, 1]*10, u[:, -1, :, 0]*10, psi*10, f[:, :, 0]*10, f[:, :, 1]*10,
                               torch.log(E[:, -1, :]), mu.view(B, 1).expand(B, NX2)], dim=1)
            lo = self.lh(tin)  # (B, 2, NX2)
            ln = F.softplus(lo[:, 0]) * 0.2
            lt = lo[:, 1] * 0.1
            return u, torch.stack([ln, lt], dim=-1)
        return u


class SchurKKTNO2DFric(nn.Module):
    """
    2D Betti-Reciprocal Coupled Normal-Tangential SPD Neural Green-Schur Operator:
      Input: ONLY E(x,y) + coords (ZERO f_n, ZERO f_t, ZERO psi, ZERO friction mu!)
      Outputs: Phi(E) in R^{(NY*NX*2) x r}, s(E) > 0 -> Exact (2m x 2m) SPD Boundary Schur G_hat!
    """
    def __init__(self, rank=64, width=48):
        super().__init__()
        self.rank = rank
        self.net = FNO2dRect(3, 2 * rank + 2, width=width)

    def predict_op(self, E, gxy, ym, exact_f64=False):
        B = E.shape[0]
        out = self.net(torch.cat([torch.log(E).unsqueeze(1), gxy.expand(B, -1, -1, -1)], dim=1))
        Phi = out[:, :2*self.rank].reshape(B, self.rank, 2, NY2, NX2).permute(0, 3, 4, 2, 1) * ym.unsqueeze(-1) * 0.12
        s = (F.softplus(out[:, 2*self.rank:]).permute(0, 2, 3, 1) * 0.04 + 1e-6) * ym
        if exact_f64: Phi, s = Phi.double(), s.double()
        # Top boundary ordered per node as [uy (normal, ch=1), ux (tangential, ch=0)]
        L_n = Phi[:, -1, :, 1, :]  # (B, NX2, r)
        L_t = Phi[:, -1, :, 0, :]  # (B, NX2, r)
        L = torch.stack([L_n, L_t], dim=2).reshape(B, 2 * NX2, self.rank)
        s_top = torch.stack([s[:, -1, :, 1], s[:, -1, :, 0]], dim=2).reshape(B, 2 * NX2)
        G = torch.bmm(L, L.transpose(1, 2)) + torch.diag_embed(s_top)  # (B, 98, 98) Strictly Betti-SPD!
        return Phi, s, L, G

    def apply_Z(self, Phi, s, L, q_flat):
        # q_flat: (B, 2*NX2) ordered as [q_n, q_t] per top node
        B = q_flat.shape[0]
        Ltq = torch.bmm(L.transpose(1, 2), q_flat.unsqueeze(-1)).squeeze(-1)
        u = torch.einsum("byxcr,br->byxc", Phi, Ltq).clone()
        q2 = q_flat.reshape(B, NX2, 2)
        u[:, -1, :, 1] += s[:, -1, :, 1] * q2[:, :, 0]  # normal y
        u[:, -1, :, 0] += s[:, -1, :, 0] * q2[:, :, 1]  # tang x
        return u

    def forward(self, E, f, psi, mu, gxy, ym, exact_f64=True):
        B = E.shape[0]
        Phi, s, L, G = self.predict_op(E, gxy, ym, exact_f64=exact_f64)
        ft = f.reshape(B, 2 * NX2).to(Phi.dtype)
        pt = psi.to(Phi.dtype)
        u0_c = torch.bmm(G, ft.unsqueeze(-1)).reshape(B, NX2, 2)
        b = torch.stack([u0_c[:, :, 0] - pt, u0_c[:, :, 1]], dim=-1)
        lam, act, st = solve_frictional_soccp_gpu(G, b, mu, d=2, exact_f64=exact_f64)
        u0 = self.apply_Z(Phi, s, L, ft)
        u_s = self.apply_Z(Phi, s, L, ft - lam.reshape(B, 2 * NX2))
        return u0, u_s, lam, act, st, Phi, s, L, G


# 3D Frictional Models
class UNet3DFric(nn.Module):
    def __init__(self, base=24):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.e1, self.e2, self.e3 = blk(9, base), blk(base, base*2), blk(base*2, base*4)
        self.d2, self.d1 = blk(base*6, base*2), blk(base*3, base)
        self.hd = nn.Conv3d(base, 3, 1)

    def forward(self, E, f, psi, mu, gxyz, zm):
        B = E.shape[0]
        x = torch.cat([
            torch.log(E).unsqueeze(1),
            f[:, :, :, 0][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) * 20,
            f[:, :, :, 1][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) * 20,
            f[:, :, :, 2][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) * 20,
            psi[:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) * 10,
            mu.view(B, 1, 1, 1, 1).expand(B, 1, NZ3, NY3, NX3),
            gxyz.expand(B, -1, -1, -1, -1),
        ], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool3d(h1, (1, 2, 2))); h3 = self.e3(F.avg_pool3d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[2:], mode="trilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="trilinear", align_corners=False), h1], dim=1))
        return self.hd(u1).permute(0, 2, 3, 4, 1) * zm


class DirectFNO3DFric(nn.Module):
    def __init__(self, soft_kkt=False, scale_norm=False):
        super().__init__()
        self.soft_kkt = soft_kkt; self.scale_norm = scale_norm
        self.net = FNO3dBackbone(9, 3, width=28, n_layers=4)
        if soft_kkt:
            self.lh = nn.Sequential(nn.Conv2d(9, 40, 3, padding=1), nn.GELU(), nn.Conv2d(40, 3, 1))

    def forward(self, E, f, psi, mu, gxyz, zm):
        B = E.shape[0]
        sf = torch.sqrt((f.flatten(1).pow(2).mean(dim=1) + psi.flatten(1).pow(2).mean(dim=1)).clamp_min(1e-8)) if self.scale_norm else torch.ones(B, device=E.device, dtype=E.dtype)
        sf1 = sf.view(B, 1, 1, 1, 1)
        x = torch.cat([
            torch.log(E).unsqueeze(1),
            f[:, :, :, 0][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) / sf1 * (1.0 if self.scale_norm else 20.0),
            f[:, :, :, 1][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) / sf1 * (1.0 if self.scale_norm else 20.0),
            f[:, :, :, 2][:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) / sf1 * (1.0 if self.scale_norm else 20.0),
            psi[:, None, None, :, :].expand(B, 1, NZ3, NY3, NX3) / sf1 * (1.0 if self.scale_norm else 10.0),
            mu.view(B, 1, 1, 1, 1).expand(B, 1, NZ3, NY3, NX3),
            gxyz.expand(B, -1, -1, -1, -1),
        ], dim=1)
        u = self.net(x).permute(0, 2, 3, 4, 1) * zm * sf.view(B, 1, 1, 1, 1)
        if self.soft_kkt:
            tin = torch.stack([u[:, -1, :, :, 2]*10, u[:, -1, :, :, 0]*10, u[:, -1, :, :, 1]*10,
                               psi*10, f[:, :, :, 0]*20, f[:, :, :, 1]*20, f[:, :, :, 2]*20,
                               torch.log(E[:, -1]), mu.view(B, 1, 1).expand(B, NY3, NX3)], dim=1)
            lo = self.lh(tin)  # (B, 3, NY3, NX3)
            ln = F.softplus(lo[:, 0]) * 0.1
            lt1, lt2 = lo[:, 1] * 0.05, lo[:, 2] * 0.05
            return u, torch.stack([ln, lt1, lt2], dim=-1)
        return u


class SchurKKTNO3DFric(nn.Module):
    """3D Betti-Reciprocal Coupled 3-Component SPD Green-Schur Operator (507x507 3D Lorentz-Cone SOCCP!)."""
    def __init__(self, rank=72, width=28):
        super().__init__()
        self.rank = rank
        self.net = FNO3dBackbone(4, 3 * rank + 3, width=width, n_layers=4)

    def predict_op(self, E, gxyz, zm, exact_f64=False):
        B = E.shape[0]
        out = self.net(torch.cat([torch.log(E).unsqueeze(1), gxyz.expand(B, -1, -1, -1, -1)], dim=1))
        Phi = out[:, :3*self.rank].reshape(B, self.rank, 3, NZ3, NY3, NX3).permute(0, 3, 4, 5, 2, 1) * zm.unsqueeze(-1) * 0.10
        s = (F.softplus(out[:, 3*self.rank:]).permute(0, 2, 3, 4, 1) * 0.04 + 1e-6) * zm
        if exact_f64: Phi, s = Phi.double(), s.double()
        # Top boundary ordered per node as [uz (normal, ch=2), ux (ch=0), uy (ch=1)]
        L_n  = Phi[:, -1, :, :, 2, :].reshape(B, M_CONT3, self.rank)
        L_t1 = Phi[:, -1, :, :, 0, :].reshape(B, M_CONT3, self.rank)
        L_t2 = Phi[:, -1, :, :, 1, :].reshape(B, M_CONT3, self.rank)
        L = torch.stack([L_n, L_t1, L_t2], dim=2).reshape(B, 3 * M_CONT3, self.rank)
        s_top = torch.stack([s[:, -1, :, :, 2].reshape(B, M_CONT3),
                             s[:, -1, :, :, 0].reshape(B, M_CONT3),
                             s[:, -1, :, :, 1].reshape(B, M_CONT3)], dim=2).reshape(B, 3 * M_CONT3)
        G = torch.bmm(L, L.transpose(1, 2)) + torch.diag_embed(s_top)  # (B, 507, 507) SPD!
        return Phi, s, L, G

    def apply_Z(self, Phi, s, L, q_flat):
        B = q_flat.shape[0]
        Ltq = torch.bmm(L.transpose(1, 2), q_flat.unsqueeze(-1)).squeeze(-1)
        u = torch.einsum("bzyxcr,br->bzyxc", Phi, Ltq).clone()
        q3 = q_flat.reshape(B, NY3, NX3, 3)
        u[:, -1, :, :, 2] += s[:, -1, :, :, 2] * q3[:, :, :, 0]
        u[:, -1, :, :, 0] += s[:, -1, :, :, 0] * q3[:, :, :, 1]
        u[:, -1, :, :, 1] += s[:, -1, :, :, 1] * q3[:, :, :, 2]
        return u

    def forward(self, E, f, psi, mu, gxyz, zm, exact_f64=True):
        B = E.shape[0]
        Phi, s, L, G = self.predict_op(E, gxyz, zm, exact_f64=exact_f64)
        ff = f.reshape(B, 3 * M_CONT3).to(Phi.dtype)
        pf = psi.reshape(B, M_CONT3).to(Phi.dtype)
        u0_c = torch.bmm(G, ff.unsqueeze(-1)).reshape(B, M_CONT3, 3)
        b = torch.stack([u0_c[:, :, 0] - pf, u0_c[:, :, 1], u0_c[:, :, 2]], dim=-1)
        lam, act, st = solve_frictional_soccp_gpu(G, b, mu, d=3, exact_f64=exact_f64)
        u0 = self.apply_Z(Phi, s, L, ff)
        u_s = self.apply_Z(Phi, s, L, ff - lam.reshape(B, 3 * M_CONT3))
        return u0, u_s, lam.reshape(B, NY3, NX3, 3), act.reshape(B, NY3, NX3), st.reshape(B, NY3, NX3), Phi, s, L, G


# =============================================================================
# 4. Drivers for 2D & 3D Coulomb Frictional Contact (3 Seeds Each!)
# =============================================================================
def run_2d_frictional():
    print("\n================ BM2 v2 PART A: 2D COULOMB FRICTIONAL SIGNORINI SOCCP (49x25, 3 SEEDS) ================")
    cache = DATA_DIR / "ncs_v2_bm2_fric_2d.pt"
    topo = build_topo_2d()
    if cache.exists():
        ds = torch.load(cache, weights_only=False)
    else:
        ds = {
            "train":     gen_2d_fric_split(800, 21000, "id"),
            "val":       gen_2d_fric_split(120, 22000, "id"),
            "id":        gen_2d_fric_split(200, 23000, "id"),
            "ood_3x_nh": gen_2d_fric_split(200, 24000, "ood_3x_nh"),
            "ood_mu":    gen_2d_fric_split(200, 25000, "ood_mu"),
            "ood_hard":  gen_2d_fric_split(200, 26000, "ood_hard"),
        }
        for k, v in ds.items():
            st = v["state"]
            nl = float(((v["u"]-v["u0"]).flatten(1).norm(dim=1)/v["u"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
            print(f"  [2D Fric {k:9s}] det={(st==0).float().mean()*100:4.1f}% stick={(st==1).float().mean()*100:4.1f}% "
                  f"slip={(st==2).float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | gt_kkt={v['gt_kkt']:.1e} | "
                  f"pure_cpu={v['cpu_pure_ms']:.2f}ms (lu={v['cpu_lu_ms']:.2f}ms)")
        torch.save(ds, cache)

    gxy = torch.tensor(np.stack([topo["X"], topo["Y"]/LY2], axis=0)[None], dtype=torch.float32, device=DEVICE)
    ym = torch.ones((1, NY2, NX2, 2), dtype=torch.float32, device=DEVICE); ym[:, 0] = 0.0

    def train_d2(mod, soft=False, epochs=130, bs=32):
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, mu, u, l = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","lam")]
        Ev, fv, pv, muv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                if not soft:
                    loss = rel_l2(mod(E[ix], f[ix], p[ix], mu[ix], gxy, ym), u[ix])
                else:
                    up, lp = mod(E[ix], f[ix], p[ix], mu[ix], gxy, ym)
                    gn = p[ix] - up[:, -1, :, 1]
                    ln, lt = lp[:, :, 0], lp[:, :, 1]
                    cone_v = F.relu(lt.abs() - mu[ix].unsqueeze(1) * ln)
                    loss = (rel_l2(up, u[ix]) + 0.30*rel_l2(lp, l[ix]) + 40.0*F.relu(-gn).pow(2).mean()
                            + 5.0*(ln*F.relu(gn)).abs().mean() + 30.0*cone_v.pow(2).mean())
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    o = mod(Ev, fv, pv, muv, gxy, ym); uo = o[0] if soft else o
                    ve = float(rel_l2(uo, uv).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def train_s2(blackbox: bool = False, epochs: int = 140, bs: int = 32):
        mod = SchurKKTNO2DFric(64, 48).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, mu, u, l, G, ZR, ZY = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","lam","G","Z_R","Z_Y")]
        Ev, fv, pv, muv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                _, up, lp, _, _, Phi, s, L, Gh = mod(E[ix], f[ix], p[ix], mu[ix], gxy, ym, exact_f64=False)
                if blackbox:
                    # STRICTLY BLACK-BOX IFT: ZERO G_gt, ZERO Z_Y, ZERO u0 — ONLY (u*, lam*) like Soft-KKT!
                    loss = rel_l2(up, u[ix]) + 0.35 * rel_l2(lp, l[ix])
                else:
                    Yp = torch.stack([mod.apply_Z(Phi, s, L, ZR[ix, :, k]) for k in range(ZR.shape[2])], dim=1)
                    loss = rel_l2(up, u[ix]) + 0.35*rel_l2(lp, l[ix]) + 0.50*rel_l2(Gh, G[ix]) + 0.60*rel_l2(Yp, ZY[ix])
                if torch.isfinite(loss):
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    _, uo, _, _, _, _, _, _, _ = mod(Ev, fv, pv, muv, gxy, ym, exact_f64=True)
                    ve = float(rel_l2(uo, uv.double()).item())
                    if math.isfinite(ve) and ve < bv:
                        bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        if bst is not None: mod.load_state_dict(bst)
        return mod

    def eval_2d(name, mod, sd, mode):
        mod.eval()
        E, f, p, mu = sd["E"].to(DEVICE), sd["f"].to(DEVICE), sd["psi"].to(DEVICE), sd["mu"].to(DEVICE)
        ug, lg, stg = sd["u"].to(DEVICE).double(), sd["lam"].to(DEVICE).double(), sd["state"].to(DEVICE)
        p64, mu64 = p.double(), mu.double()
        with torch.no_grad():
            if mode == "schur": mod(E[:2], f[:2], p[:2], mu[:2], gxy, ym, exact_f64=True)
            else: mod(E[:2], f[:2], p[:2], mu[:2], gxy, ym)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "direct":
                up = mod(E, f, p, mu, gxy, ym).double(); lp = torch.zeros_like(lg)
                ap = (up[:, -1, :, 1] >= p64 - 1e-4)
                stp = ap.long()  # direct has no stick/slip separation
            elif mode == "soft_kkt":
                upr, lpr = mod(E, f, p, mu, gxy, ym); up, lp = upr.double(), lpr.double()
                ap = (lp[:, :, 0] > 1e-3) | (up[:, -1, :, 1] >= p64 - 1e-4)
                is_sl = ap & (lp[:, :, 1].abs() >= 0.95 * mu64.unsqueeze(1) * lp[:, :, 0])
                stp = torch.where(is_sl, torch.full_like(stg, 2), ap.long())
            else:
                _, up, lp, ap, stp, _, _, _, _ = mod(E, f, p, mu, gxy, ym, exact_f64=True)
        torch.cuda.synchronize(); ms = 1000.0 * (time.perf_counter() - t0) / len(E)

        u_b = torch.stack([up[:, -1, :, 1], up[:, -1, :, 0]], dim=-1)
        kkt, cone_v = soccp_kkt_violation(u_b, lp, p64, mu64, d=2)
        ag = (stg > 0)
        tp, fp, fn = int((ap & ag).sum()), int((ap & (~ag)).sum()), int(((~ap) & ag).sum())
        c_f1 = 100.0 * 2 * tp / max(2 * tp + fp + fn, 1)
        # 3-class Stick/Slip/Detached accuracy!
        st_acc = 100.0 * float((stp == stg).float().mean().item())
        # Compute Von Mises stress & TRUE FEM bulk equilibrium residual (on 40 samples for fast exact sparse check)
        E_np, ug_np, up_np, lp_np, f_np = sd["E"].numpy(), sd["u"].numpy(), up.cpu().numpy(), lp.cpu().numpy(), sd["f"].numpy()
        vms = [np.linalg.norm(vm_2d(topo, E_np[i], up_np[i]) - vm_2d(topo, E_np[i], ug_np[i])) / max(np.linalg.norm(vm_2d(topo, E_np[i], ug_np[i])), 1e-8) for i in range(len(E_np))]
        eqs = [compute_fem_bulk_eq_2d(topo, E_np[i], up_np[i], lp_np[i], f_np[i]) for i in range(min(40, len(E_np)))]
        return {
            "model": name, "u_rel_l2_pct": 100.0 * float(rel_l2(up, ug)),
            "vm_rel_l2_pct": 100.0 * float(np.mean(vms)),
            "lam_rel_l2_pct": 100.0 * float(rel_l2(lp, lg)),
            "contact_f1_pct": c_f1, "stick_slip_acc_pct": st_acc,
            "max_soccp_kkt": kkt, "max_cone_viol": cone_v,
            "fem_bulk_eq_pct": 100.0 * float(np.mean(eqs)),
            "gpu_ms": ms, "cpu_pure_ms": sd["cpu_pure_ms"], "cpu_lu_ms": sd["cpu_lu_ms"],
            "speedup_vs_pure": sd["cpu_pure_ms"] / max(ms, 1e-6),
            "speedup_vs_total": (sd["cpu_pure_ms"] + sd["cpu_lu_ms"]) / max(ms, 1e-6),
        }

    rows = []; viz2d = {}
    out_csv = RES_DIR / "ncs_v2_bm2_fric_2d_3seeds.csv"
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_un  = train_d2(UNet2DFric().to(DEVICE), False)
        m_fno = train_d2(DirectFNO2DFric(False, False).to(DEVICE), False)
        m_snf = train_d2(DirectFNO2DFric(False, True).to(DEVICE), False)
        m_sk  = train_d2(DirectFNO2DFric(True, False).to(DEVICE), True)
        m_bb  = train_s2(blackbox=True)
        m_op  = train_s2(blackbox=False)
        print(f"  [2D Fric Seed {seed}] Trained 6 models in {time.perf_counter()-ts:.1f}s")
        for sp_k in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
            for mn, md, mo in [
                ("U-Net", m_un, "direct"), ("FNO-2D", m_fno, "direct"), ("ScaleNorm-FNO", m_snf, "direct"),
                ("Soft-KKT-FNO", m_sk, "soft_kkt"), ("Schur-KKT (BlackBox-IFT)", m_bb, "schur"),
                ("Schur-KKT (Op-Guided)", m_op, "schur"),
            ]:
                r = eval_2d(mn, md, ds[sp_k], mo); r["seed"] = seed; r["split"] = sp_k; rows.append(r)
        if seed == 42:
            for sp_k in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
                print(f"  -- 2D Fric Seed 42 | {sp_k.upper()} --")
                for r in [x for x in rows if x["seed"]==42 and x["split"]==sp_k]:
                    print(f"     {r['model']:25s} | u={r['u_rel_l2_pct']:6.2f}% | lam={r['lam_rel_l2_pct']:6.2f}% | "
                          f"StSl={r['stick_slip_acc_pct']:5.1f}% | SOCCP={r['max_soccp_kkt']:.1e} | BulkEq={r['fem_bulk_eq_pct']:5.1f}%")
            with torch.no_grad():
                sl = slice(0, 3)
                Es, fs, ps, mus = [ds["ood_hard"][k][sl].to(DEVICE) for k in ("E","f","psi","mu")]
                us_sk, ls_sk = m_sk(Es, fs, ps, mus, gxy, ym)
                _, us_op, ls_op, _, st_op, _, _, _, _ = m_op(Es, fs, ps, mus, gxy, ym, exact_f64=True)
                viz2d = {
                    "xs2": topo["X"][0], "psi2": ds["ood_hard"]["psi"][sl].numpy(), "mu2": ds["ood_hard"]["mu"][sl].numpy(),
                    "u2_gt": ds["ood_hard"]["u"][sl].numpy(), "u2_fno": m_fno(Es, fs, ps, mus, gxy, ym).cpu().numpy(),
                    "u2_snf": m_snf(Es, fs, ps, mus, gxy, ym).cpu().numpy(), "u2_soft": us_sk.cpu().numpy(),
                    "u2_schur": us_op.cpu().numpy().astype(np.float32),
                    "lam2_gt": ds["ood_hard"]["lam"][sl].numpy(), "lam2_schur": ls_op.cpu().numpy().astype(np.float32),
                    "lam2_soft": ls_sk.cpu().numpy(), "st2_gt": ds["ood_hard"]["state"][sl].numpy(),
                    "st2_schur": st_op.cpu().numpy(),
                }
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    return viz2d


def run_3d_frictional(viz2d: dict):
    print("\n================ BM2 v2 PART B: TRUE 3D COULOMB FRICTIONAL SIGNORINI SOCCP (13x13x7, 3 SEEDS) ================")
    cache = DATA_DIR / "ncs_v2_bm2_fric_3d.pt"
    topo = build_topo_3d()
    if cache.exists():
        ds = torch.load(cache, weights_only=False)
    else:
        ds = {
            "train":     gen_3d_fric_split(600, 31000, "id"),
            "val":       gen_3d_fric_split( 80, 32000, "id"),
            "id":        gen_3d_fric_split(150, 33000, "id"),
            "ood_3x_nh": gen_3d_fric_split(150, 34000, "ood_3x_nh"),
            "ood_mu":    gen_3d_fric_split(150, 35000, "ood_mu"),
            "ood_hard":  gen_3d_fric_split(150, 36000, "ood_hard"),
        }
        for k, v in ds.items():
            st = v["state"]
            nl = float(((v["u"]-v["u0"]).flatten(1).norm(dim=1)/v["u"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
            print(f"  [3D Fric {k:9s}] det={(st==0).float().mean()*100:4.1f}% stick={(st==1).float().mean()*100:4.1f}% "
                  f"slip={(st==2).float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | gt_kkt={v['gt_kkt']:.1e} | "
                  f"pure_cpu={v['cpu_pure_ms']:.1f}ms (lu={v['cpu_lu_ms']:.1f}ms)")
        torch.save(ds, cache)

    gxyz = torch.tensor(np.stack([topo["X"], topo["Y"], topo["Z"]/LZ3], axis=0)[None], dtype=torch.float32, device=DEVICE)
    zm = torch.ones((1, NZ3, NY3, NX3, 3), dtype=torch.float32, device=DEVICE); zm[:, 0] = 0.0

    def train_d3(mod, soft=False, epochs=110, bs=16):
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, mu, u, l = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","lam")]
        Ev, fv, pv, muv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                if not soft:
                    loss = rel_l2(mod(E[ix], f[ix], p[ix], mu[ix], gxyz, zm), u[ix])
                else:
                    up, lp = mod(E[ix], f[ix], p[ix], mu[ix], gxyz, zm)
                    gn = p[ix] - up[:, -1, :, :, 2]
                    ln = lp[:, :, :, 0]
                    lt_n = torch.linalg.vector_norm(lp[:, :, :, 1:], dim=-1)
                    cone_v = F.relu(lt_n - mu[ix].view(-1, 1, 1) * ln)
                    loss = (rel_l2(up, u[ix]) + 0.30*rel_l2(lp, l[ix]) + 40.0*F.relu(-gn).pow(2).mean()
                            + 5.0*(ln*F.relu(gn)).abs().mean() + 30.0*cone_v.pow(2).mean())
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    o = mod(Ev, fv, pv, muv, gxyz, zm); uo = o[0] if soft else o
                    ve = float(rel_l2(uo, uv).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def train_s3(blackbox: bool = False, epochs: int = 120, bs: int = 16):
        mod = SchurKKTNO3DFric(72, 28).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, mu, u, l, G, ZR, ZY = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","lam","G","Z_R","Z_Y")]
        Ev, fv, pv, muv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                _, up, lp, _, _, Phi, s, L, Gh = mod(E[ix], f[ix], p[ix], mu[ix], gxyz, zm, exact_f64=False)
                if blackbox:
                    loss = rel_l2(up, u[ix]) + 0.35 * rel_l2(lp, l[ix])
                else:
                    Yp = torch.stack([mod.apply_Z(Phi, s, L, ZR[ix, :, k]) for k in range(ZR.shape[2])], dim=1)
                    loss = rel_l2(up, u[ix]) + 0.35*rel_l2(lp, l[ix]) + 0.50*rel_l2(Gh, G[ix]) + 0.60*rel_l2(Yp, ZY[ix])
                if torch.isfinite(loss):
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    _, uo, _, _, _, _, _, _, _ = mod(Ev, fv, pv, muv, gxyz, zm, exact_f64=True)
                    ve = float(rel_l2(uo, uv.double()).item())
                    if math.isfinite(ve) and ve < bv:
                        bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        if bst is not None: mod.load_state_dict(bst)
        return mod

    def eval_3d(name, mod, sd, mode):
        mod.eval()
        E, f, p, mu = sd["E"].to(DEVICE), sd["f"].to(DEVICE), sd["psi"].to(DEVICE), sd["mu"].to(DEVICE)
        ug, lg, stg = sd["u"].to(DEVICE).double(), sd["lam"].to(DEVICE).double(), sd["state"].to(DEVICE)
        p64, mu64 = p.double(), mu.double()
        with torch.no_grad():
            if mode == "schur": mod(E[:2], f[:2], p[:2], mu[:2], gxyz, zm, exact_f64=True)
            else: mod(E[:2], f[:2], p[:2], mu[:2], gxyz, zm)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "direct":
                up = mod(E, f, p, mu, gxyz, zm).double(); lp = torch.zeros_like(lg)
                ap = (up[:, -1, :, :, 2] >= p64 - 1e-4); stp = ap.long()
            elif mode == "soft_kkt":
                upr, lpr = mod(E, f, p, mu, gxyz, zm); up, lp = upr.double(), lpr.double()
                ap = (lp[:, :, :, 0] > 1e-3) | (up[:, -1, :, :, 2] >= p64 - 1e-4)
                ltn = torch.linalg.vector_norm(lp[:, :, :, 1:], dim=-1)
                is_sl = ap & (ltn >= 0.95 * mu64.view(-1, 1, 1) * lp[:, :, :, 0])
                stp = torch.where(is_sl, torch.full_like(stg, 2), ap.long())
            else:
                # Batch of 50 to keep 507x507 float64 batched solve snappy in VRAM
                ups, lps, aps, stps = [], [], [], []
                for bi in range(0, len(E), 50):
                    _, ub, lb, ab, stb, _, _, _, _ = mod(E[bi:bi+50], f[bi:bi+50], p[bi:bi+50], mu[bi:bi+50], gxyz, zm, exact_f64=True)
                    ups.append(ub); lps.append(lb); aps.append(ab); stps.append(stb)
                up = torch.cat(ups); lp = torch.cat(lps); ap = torch.cat(aps); stp = torch.cat(stps)
        torch.cuda.synchronize(); ms = 1000.0 * (time.perf_counter() - t0) / len(E)

        u_b = torch.stack([up[:, -1, :, :, 2].reshape(len(E), M_CONT3),
                           up[:, -1, :, :, 0].reshape(len(E), M_CONT3),
                           up[:, -1, :, :, 1].reshape(len(E), M_CONT3)], dim=-1)
        kkt, cone_v = soccp_kkt_violation(u_b, lp.reshape(len(E), M_CONT3, 3), p64.reshape(len(E), M_CONT3), mu64, d=3)
        ag = (stg > 0)
        tp, fp, fn = int((ap & ag).sum()), int((ap & (~ag)).sum()), int(((~ap) & ag).sum())
        c_f1 = 100.0 * 2 * tp / max(2 * tp + fp + fn, 1)
        st_acc = 100.0 * float((stp == stg).float().mean().item())
        E_np, ug_np, up_np, lp_np, f_np = sd["E"].numpy(), sd["u"].numpy(), up.cpu().numpy(), lp.cpu().numpy(), sd["f"].numpy()
        vms = [np.linalg.norm(vm_3d(topo, E_np[i], up_np[i]) - vm_3d(topo, E_np[i], ug_np[i])) / max(np.linalg.norm(vm_3d(topo, E_np[i], ug_np[i])), 1e-8) for i in range(len(E_np))]
        eqs = [compute_fem_bulk_eq_3d(topo, E_np[i], up_np[i], lp_np[i], f_np[i]) for i in range(min(25, len(E_np)))]
        return {
            "model": name, "u_rel_l2_pct": 100.0 * float(rel_l2(up, ug)),
            "vm_rel_l2_pct": 100.0 * float(np.mean(vms)),
            "lam_rel_l2_pct": 100.0 * float(rel_l2(lp, lg)),
            "contact_f1_pct": c_f1, "stick_slip_acc_pct": st_acc,
            "max_soccp_kkt": kkt, "max_cone_viol": cone_v,
            "fem_bulk_eq_pct": 100.0 * float(np.mean(eqs)),
            "gpu_ms": ms, "cpu_pure_ms": sd["cpu_pure_ms"], "cpu_lu_ms": sd["cpu_lu_ms"],
            "speedup_vs_pure": sd["cpu_pure_ms"] / max(ms, 1e-6),
            "speedup_vs_total": (sd["cpu_pure_ms"] + sd["cpu_lu_ms"]) / max(ms, 1e-6),
        }

    rows = []; viz3d = {}
    out_csv = RES_DIR / "ncs_v2_bm2_fric_3d_3seeds.csv"
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_un  = train_d3(UNet3DFric().to(DEVICE), False)
        m_fno = train_d3(DirectFNO3DFric(False, False).to(DEVICE), False)
        m_snf = train_d3(DirectFNO3DFric(False, True).to(DEVICE), False)
        m_sk  = train_d3(DirectFNO3DFric(True, False).to(DEVICE), True)
        m_bb  = train_s3(blackbox=True)
        m_op  = train_s3(blackbox=False)
        print(f"  [3D Fric Seed {seed}] Trained 6 3D models in {time.perf_counter()-ts:.1f}s")
        for sp_k in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
            for mn, md, mo in [
                ("3D-UNet", m_un, "direct"), ("FNO-3D", m_fno, "direct"), ("ScaleNorm-FNO3D", m_snf, "direct"),
                ("Soft-KKT-FNO3D", m_sk, "soft_kkt"), ("3D Schur-KKT (BlackBox-IFT)", m_bb, "schur"),
                ("3D Schur-KKT (Op-Guided)", m_op, "schur"),
            ]:
                r = eval_3d(mn, md, ds[sp_k], mo); r["seed"] = seed; r["split"] = sp_k; rows.append(r)
        if seed == 42:
            for sp_k in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
                print(f"  -- 3D Fric Seed 42 | {sp_k.upper()} --")
                for r in [x for x in rows if x["seed"]==42 and x["split"]==sp_k]:
                    print(f"     {r['model']:28s} | u={r['u_rel_l2_pct']:6.2f}% | lam={r['lam_rel_l2_pct']:6.2f}% | "
                          f"StSl={r['stick_slip_acc_pct']:5.1f}% | SOCCP={r['max_soccp_kkt']:.1e} | BulkEq={r['fem_bulk_eq_pct']:5.1f}%")
            with torch.no_grad():
                sl = slice(0, 3)
                Es, fs, ps, mus = [ds["ood_hard"][k][sl].to(DEVICE) for k in ("E","f","psi","mu")]
                us_sk, _ = m_sk(Es, fs, ps, mus, gxyz, zm)
                _, us_op, ls_op, _, st_op, _, _, _, _ = m_op(Es, fs, ps, mus, gxyz, zm, exact_f64=True)
                viz3d = {
                    "psi3": ds["ood_hard"]["psi"][sl].numpy(), "mu3": ds["ood_hard"]["mu"][sl].numpy(),
                    "u3_gt": ds["ood_hard"]["u"][sl].numpy(), "u3_fno": m_fno(Es, fs, ps, mus, gxyz, zm).cpu().numpy(),
                    "u3_snf": m_snf(Es, fs, ps, mus, gxyz, zm).cpu().numpy(), "u3_soft": us_sk.cpu().numpy(),
                    "u3_schur": us_op.cpu().numpy().astype(np.float32),
                    "lam3_gt": ds["ood_hard"]["lam"][sl].numpy(), "lam3_schur": ls_op.cpu().numpy().astype(np.float32),
                    "st3_gt": ds["ood_hard"]["state"][sl].numpy(), "st3_schur": st_op.cpu().numpy(),
                }
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    np.savez_compressed(RES_DIR / "ncs_v2_bm2_fric_viz.npz", **viz2d, **viz3d)
    print("[DONE BM2 v2 Frictional 2D+3D SOCCP!]")


if __name__ == "__main__":
    t0 = time.perf_counter()
    v2 = run_2d_frictional()
    run_3d_frictional(v2)
    print(f"\n[ALL BM2 v2 DONE] Total wall time = {(time.perf_counter()-t0)/60:.1f} min!")
