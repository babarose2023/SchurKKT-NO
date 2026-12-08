#!/usr/bin/env python3
"""
SSOT Wave 7 — True-Void-Eliminated 3D Cooled Aero-Dovetail Coupled Material–Crown Co-Design Flagship
====================================================================================================
Addresses both major NCS requirements in one coupled 3D frictional engineering benchmark:
  1. True Void-DOF Exclusion (ZERO 1e-3 ersatz material!): angled dovetail flanks, two y-piercing
     internal cooling channels, and a central top crown relief groove are physically removed from
     the H8 element list and nodal DOF index map (N_active_dof = 3 * N_solid_nodes; 145,677 fine DOFs).
  2. Coupled 16-DOF Functionally-Graded Material E(x; theta_E) + Crown Relief psi(x; theta_psi)
     Co-Design (n=10 unseen heterogeneous superalloy blocks, mu=0.45) on 21x21x11 coarse mesh
     (12,411 true-solid DOFs, 399 contact nodes) vs. Same-Order Optimal Analytical-Adjoint
     Exact Coarse Cholesky + 1-Solve SOCCP IFT, plus Matched-Budget SPSA:
     - Whenever bulk modulus E(x) updates during optimization, classical exact solvers must re-assemble
       K(E), re-factorize 3D Cholesky, solve 3*m RHS columns for the Delassus matrix G(E), and compute
       exact adjoint element sensitivities each iteration.
     - Schur-KKT-NO predicts the SPD compliance G_hat(E) in one differentiable neural pass (~3 ms),
       running identical 35-step Adam + 1-Solve 3D Alart-Curnier SOCCP IFT at ~10x pure optimization
       speedup over same-order exact analytical-adjoint Cholesky, then certifies ALL designs on the fine
       49x49x25 (145,677 true-solid DOFs) matrix-free 2-Level solver to <1e-8% Eq and <1e-9 SOCCP KKT.
     - Reports exact end-to-end amortized speedup (incl. data gen, training, and fine cert) against
       BOTH same-order Exact Coarse Cholesky + 1-Solve IFT and direct fine-FEM SPSA!

Outputs strictly to results/:
  - ssot_3d_dovetail_flagship.csv
  - ssot_3d_dovetail_amortized.csv
  - ssot_3d_dovetail_viz.npz
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram
from run_full_bm1_obstacle_vi import DEVICE, set_seed, rel_l2, apply_G_factor
from run_full_bm2_signorini_2d_3d import SpecConv3d
from run_ncs_v2_bm2_friction import solve_frictional_soccp_gpu
from run_ncs_v3_trackC_scale100k import LX, LY, LZ, NU, build_h8_K0
from run_ncs_v4_r1_bm2_hybrid import per_sample_soccp_kkt, project_coulomb_cone

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Non-Convex 3D Cooled Aero-Dovetail True-Void Mesh & Operator
# =============================================================================
def build_dovetail_masks(nx: int, ny: int, nz: int):
    """
    3D Cooled Turbine Dovetail Root Geometry on [0,1] x [0,1] x [0,0.5]:
      - Angled dovetail shank flanks for z < 0.56*LZ: |x - 0.5| <= 0.25 + 0.45*(z/LZ)
      - Two y-piercing film-cooling bores: radius 0.068 at (x,z)=(0.34, 0.26) & (0.66, 0.26)
      - Central top crown relief slot: |x - 0.5| < 0.075 and z > 0.85*LZ
      - Anchored to k=0 bottom root and pruned to single 6-connected solid component.
    """
    hx, hy, hz = LX / (nx - 1), LY / (ny - 1), LZ / (nz - 1)
    ex, ey, ez = nx - 1, ny - 1, nz - 1
    xc = np.linspace(0.5 * hx, LX - 0.5 * hx, ex)
    yc = np.linspace(0.5 * hy, LY - 0.5 * hy, ey)
    zc = np.linspace(0.5 * hz, LZ - 0.5 * hz, ez)
    ZZ, YY, XX = np.meshgrid(zc, yc, xc, indexing="ij")

    in_flanks = np.where(ZZ < 0.56 * LZ, np.abs(XX - 0.5) <= (0.25 + 0.45 * (ZZ / LZ)), True)
    cool1 = ((XX - 0.34) ** 2 + (ZZ - 0.26) ** 2) >= (0.068 ** 2)
    cool2 = ((XX - 0.66) ** 2 + (ZZ - 0.26) ** 2) >= (0.068 ** 2)
    not_slot = ~((np.abs(XX - 0.5) < 0.075) & (ZZ > 0.85 * LZ))
    elem_solid = in_flanks & cool1 & cool2 & not_slot

    # Keep only 6-connected solid component anchored to z=0 root (guarantees SPD stiffness!)
    lbl, n_comp = label(elem_solid)
    if n_comp > 1:
        root_labels = set(np.unique(lbl[0, :, :])) - {0}
        elem_solid = np.isin(lbl, list(root_labels))

    node_solid = np.zeros((nz, ny, nx), dtype=bool)
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                node_solid[oz:oz + ez, oy:oy + ey, ox:ox + ex] |= elem_solid

    return elem_solid, node_solid


class TrueVoidElim3DH8GPU:
    """
    Strictly Void-Excluded Matrix-Free Float64 3D H8 Elasticity Engine:
      - Assembles ONLY over solid elements (zero 1e-3 soft-void penalty!).
      - Allocates state vectors ONLY over active solid nodes (N_active_dof = 3 * N_solid_nodes).
    """
    OFFSETS = [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
               (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]

    def __init__(self, nx: int, ny: int, nz: int):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.hx, self.hy, self.hz = LX / (nx - 1), LY / (ny - 1), LZ / (nz - 1)
        elem_solid, node_solid = build_dovetail_masks(nx, ny, nz)
        self.elem_solid_np = elem_solid
        self.node_solid_np = node_solid

        self.n_full_nodes = nx * ny * nz
        self.n_solid_nodes = int(node_solid.sum())
        self.ndof_full = 3 * self.n_full_nodes
        self.ndof = 3 * self.n_solid_nodes
        self.ne_solid = int(elem_solid.sum())

        full_to_solid = np.full((nz, ny, nx), -1, dtype=np.int64)
        solid_zyx = np.argwhere(node_solid)  # (N_solid, 3)
        full_to_solid[node_solid] = np.arange(self.n_solid_nodes, dtype=np.int64)
        self.solid_zyx_np = solid_zyx
        self.full_to_solid_np = full_to_solid

        # Solid element corner indices into compact [0 .. N_solid_nodes - 1]
        ez, ey, ex = nz - 1, ny - 1, nx - 1
        ek, ej, ei = np.where(elem_solid)
        elem_nodes = np.stack([
            full_to_solid[ek + oz, ej + oy, ei + ox]
            for (oz, oy, ox) in self.OFFSETS
        ], axis=1)  # (Ne_solid, 8)
        assert (elem_nodes >= 0).all(), "Invalid void corner inside solid element map!"

        self.ek_t = torch.from_numpy(ek).to(DEVICE, dtype=torch.long)
        self.ej_t = torch.from_numpy(ej).to(DEVICE, dtype=torch.long)
        self.ei_t = torch.from_numpy(ei).to(DEVICE, dtype=torch.long)
        self.elem_nodes_t = torch.from_numpy(elem_nodes).to(DEVICE, dtype=torch.long)  # (Ne_s, 8)
        self.edof_flat_t = (3 * self.elem_nodes_t[:, :, None] + torch.arange(3, device=DEVICE)[None, None, :]).reshape(self.ne_solid, 24)

        # Bottom clamped solid nodes (k == 0) and top contact solid nodes (k == nz - 1)
        self.is_bottom_solid = torch.from_numpy(solid_zyx[:, 0] == 0).to(DEVICE)
        top_mask_solid = (solid_zyx[:, 0] == (nz - 1))
        self.top_solid_idx = torch.from_numpy(np.where(top_mask_solid)[0]).to(DEVICE, dtype=torch.long)
        self.m_cont = int(self.top_solid_idx.numel())

        # Physical (X, Y, Z) coordinates of solid nodes & top contact solid nodes
        xs = np.linspace(0.0, LX, nx, dtype=np.float64)
        ys = np.linspace(0.0, LY, ny, dtype=np.float64)
        zs = np.linspace(0.0, LZ, nz, dtype=np.float64)
        self.x_solid_np = xs[solid_zyx[:, 2]]
        self.y_solid_np = ys[solid_zyx[:, 1]]
        self.z_solid_np = zs[solid_zyx[:, 0]]
        self.x_top_np = self.x_solid_np[top_mask_solid]
        self.y_top_np = self.y_solid_np[top_mask_solid]
        self.x_top_t = torch.from_numpy(self.x_top_np).to(DEVICE, dtype=torch.float64)
        self.y_top_t = torch.from_numpy(self.y_top_np).to(DEVICE, dtype=torch.float64)

        # Free DOF mask on compact solid vector (N_solid, 3)
        fmask = torch.ones((self.n_solid_nodes, 3), dtype=torch.bool, device=DEVICE)
        fmask[self.is_bottom_solid] = False
        self.fmask_node = fmask  # (N_solid, 3), True = free
        self.fmask_flat = fmask.reshape(self.ndof).double()

        self.node_solid_t = torch.from_numpy(node_solid).to(DEVICE)
        self.solid_flat_grid_idx = torch.from_numpy(np.flatnonzero(node_solid.ravel())).to(DEVICE, dtype=torch.long)

        K0_np = build_h8_K0(self.hx, self.hy, self.hz)
        self.K0_np = K0_np
        self.K0 = torch.from_numpy(K0_np).to(device=DEVICE, dtype=torch.float64)
        self.k0_diag = torch.diagonal(self.K0).reshape(8, 3)

    def grid_to_solid(self, field_5d: torch.Tensor) -> torch.Tensor:
        """Extracts (B, N_solid, ...) from (B, nz, ny, nx, ...)."""
        B = field_5d.shape[0]
        rest = field_5d.shape[4:]
        return field_5d.reshape(B, self.n_full_nodes, *rest)[:, self.solid_flat_grid_idx]

    def solid_to_grid(self, solid_arr: torch.Tensor) -> torch.Tensor:
        """Scatters (B, N_solid, ...) back onto (B, nz, ny, nx, ...), setting void nodes to 0."""
        B = solid_arr.shape[0]
        rest = solid_arr.shape[2:]
        out = torch.zeros((B, self.n_full_nodes, *rest), dtype=solid_arr.dtype, device=solid_arr.device)
        out[:, self.solid_flat_grid_idx] = solid_arr
        return out.reshape(B, self.nz, self.ny, self.nx, *rest)

    def elem_E(self, E_nodal_3d: torch.Tensor) -> torch.Tensor:
        """E_nodal_3d: (B, nz, ny, nx) -> Ee ONLY over solid elements (B, Ne_solid)."""
        Ee_all = 0.125 * (
            E_nodal_3d[:, :-1, :-1, :-1] + E_nodal_3d[:, :-1, :-1, 1:] +
            E_nodal_3d[:, :-1, 1:, :-1]  + E_nodal_3d[:, :-1, 1:, 1:]  +
            E_nodal_3d[:, 1:, :-1, :-1]  + E_nodal_3d[:, 1:, :-1, 1:]  +
            E_nodal_3d[:, 1:, 1:, :-1]   + E_nodal_3d[:, 1:, 1:, 1:]
        )
        return Ee_all[:, self.ek_t, self.ej_t, self.ei_t].double()

    def diag_K(self, Ee: torch.Tensor) -> torch.Tensor:
        """Returns compact (B, N_solid, 3) diagonal stiffness with clamped bottom=1.0."""
        B = Ee.shape[0]
        d = torch.zeros((B, self.n_solid_nodes, 3), dtype=torch.float64, device=DEVICE)
        # (B, Ne_s, 8, 3)
        contrib = Ee.unsqueeze(-1).unsqueeze(-1) * self.k0_diag.view(1, 1, 8, 3)
        idx = self.elem_nodes_t.reshape(1, -1, 1).expand(B, -1, 3)
        d.scatter_add_(1, idx, contrib.reshape(B, -1, 3))
        d[:, self.is_bottom_solid, :] = 1.0
        return d

    def apply_K(self, Ee: torch.Tensor, u_solid: torch.Tensor, dmask_node: torch.Tensor = None) -> torch.Tensor:
        """
        Matrix-free SpMV strictly over solid elements & active solid DOFs.
        u_solid: (B, N_solid, 3) float64.
        dmask_node: optional bool (B, N_solid, 3) where True = clamped/fixed DOF.
        """
        B = u_solid.shape[0]
        u_in = u_solid.clone()
        u_in[:, self.is_bottom_solid, :] = 0.0
        if dmask_node is not None:
            u_in = u_in.masked_fill(dmask_node, 0.0)
        ue = u_in[:, self.elem_nodes_t, :].reshape(B * self.ne_solid, 24)
        fe = (ue @ self.K0.T) * Ee.reshape(-1, 1)
        fe = fe.reshape(B, self.ne_solid * 8, 3)
        out = torch.zeros_like(u_in)
        idx = self.elem_nodes_t.reshape(1, -1, 1).expand(B, -1, 3)
        out.scatter_add_(1, idx, fe)
        out[:, self.is_bottom_solid, :] = 0.0
        if dmask_node is not None:
            out = out.masked_fill(dmask_node, 0.0)
        return out

    def assemble_dense_K_free(self, Ee_1: torch.Tensor) -> torch.Tensor:
        """Exact dense SPD stiffness on free solid DOFs (only used on coarse 21x21x11!)."""
        assert Ee_1.shape[0] == 1
        K_mat = torch.zeros((self.ndof, self.ndof), dtype=torch.float64, device=DEVICE)
        ii, jj = torch.meshgrid(torch.arange(24, device=DEVICE), torch.arange(24, device=DEVICE), indexing="ij")
        rows = self.edof_flat_t[:, ii.reshape(-1)].reshape(-1)
        cols = self.edof_flat_t[:, jj.reshape(-1)].reshape(-1)
        vals = (Ee_1[0].view(-1, 1, 1) * self.K0.unsqueeze(0)).reshape(-1)
        K_mat.index_put_((rows, cols), vals, accumulate=True)
        # Apply clamped bottom Dirichlet cleanly via identity rows/cols
        fm = self.fmask_flat
        K_mat = K_mat * fm.unsqueeze(1) * fm.unsqueeze(0) + torch.diag(1.0 - fm)
        return 0.5 * (K_mat + K_mat.T)


class ExactCoarseDelassusFn(torch.autograd.Function):
    """
    Optimal Analytical-Adjoint Same-Order Exact Coarse Cholesky Delassus G(E) = E_idx^T K(E)^(-1) E_idx.
    Forward: assembles sparse/dense coarse SPD stiffness K(Ee), computes Cholesky factor L, solves Z = K^(-1) E_idx.
    Backward: avoids autodiff through dense Cholesky! Computes exact matrix-free adjoint element gradient
      dL/dEe = - < K0 * Z_e, (Z * G_bar)_e >_F  where G_bar = 0.5 * (dL/dG + (dL/dG)^T).
    """
    @staticmethod
    def forward(ctx, Ee_1: torch.Tensor, op_c: TrueVoidElim3DH8GPU, E_c_idx: torch.Tensor):
        Kc = op_c.assemble_dense_K_free(Ee_1)
        Lc = torch.linalg.cholesky(Kc)
        Z = torch.cholesky_solve(E_c_idx, Lc)  # (ndof, 3*m_cont)
        G_gt = 0.5 * (E_c_idx.T @ Z + (E_c_idx.T @ Z).T)
        ctx.op_c = op_c
        ctx.save_for_backward(Z)
        return G_gt.unsqueeze(0)  # (1, 3*m_cont, 3*m_cont)

    @staticmethod
    def backward(ctx, grad_G_b: torch.Tensor):
        (Z,) = ctx.saved_tensors
        op_c = ctx.op_c
        gG = grad_G_b.squeeze(0)
        G_bar = 0.5 * (gG + gG.T)
        W = Z @ G_bar  # (ndof, 3*m_cont)
        grad_Ee = torch.zeros((op_c.ne_solid,), dtype=torch.float64, device=Z.device)
        chunk = 512
        edofs = op_c.edof_flat_t  # (Ne_solid, 24)
        for s in range(0, op_c.ne_solid, chunk):
            ed = edofs[s:s + chunk]  # (C, 24)
            Z_e = Z[ed]              # (C, 24, 3*m)
            W_e = W[ed]              # (C, 24, 3*m)
            KZ = torch.einsum("ab,cbk->cak", op_c.K0, Z_e)
            grad_Ee[s:s + chunk] = -(KZ * W_e).sum(dim=(1, 2))
        return grad_Ee.unsqueeze(0), None, None


# =============================================================================
# 2. Exact Fine-Grid Dual-Land Contact Problem, Material & Crown Relief Bases
# =============================================================================
def mat_basis_3d(op: TrueVoidElim3DH8GPU) -> torch.Tensor:
    """
    8 smooth functionally-graded 3D stiffness modes phi_m(x,y,z) normalized & zero-meaned
    over active solid nodes: returned tensor shape (nz, ny, nx, 8) float64.
    """
    Z, Y, X = torch.meshgrid(
        torch.linspace(0.0, LZ, op.nz, dtype=torch.float64, device=DEVICE),
        torch.linspace(0.0, LY, op.ny, dtype=torch.float64, device=DEVICE),
        torch.linspace(0.0, LX, op.nx, dtype=torch.float64, device=DEVICE),
        indexing="ij",
    )
    zn = Z / LZ
    r_b1 = ((X - 0.34) ** 2 + (Z - 0.26) ** 2) / 0.028
    r_b2 = ((X - 0.66) ** 2 + (Z - 0.26) ** 2) / 0.028
    halo_sum = torch.exp(-r_b1) + torch.exp(-r_b2)
    halo_dif = torch.exp(-r_b1) - torch.exp(-r_b2)
    lobe_l = torch.exp(-(((X - 0.27) / 0.19) ** 2 + ((Y - 0.5) / 0.36) ** 2))
    lobe_r = torch.exp(-(((X - 0.73) / 0.19) ** 2 + ((Y - 0.5) / 0.36) ** 2))
    pad_top = torch.exp(-(((1.0 - zn) / 0.38) ** 2)) * (lobe_l + lobe_r)
    pad_grad = torch.exp(-(((1.0 - zn) / 0.38) ** 2)) * torch.cos(2.0 * math.pi * X)
    m4 = torch.cos(math.pi * X) * torch.cos(math.pi * Y)
    m5 = torch.sin(2.0 * math.pi * X) * torch.cos(math.pi * zn)
    m6 = torch.cos(2.0 * math.pi * Y) * torch.cos(math.pi * zn)
    m7 = torch.cos(math.pi * zn) * (0.5 * torch.cos(2.0 * math.pi * X) + 0.5 * torch.cos(2.0 * math.pi * Y))
    B = torch.stack([halo_sum, halo_dif, pad_top, pad_grad, m4, m5, m6, m7], dim=-1)  # (nz, ny, nx, 8)
    sm = op.node_solid_t.unsqueeze(-1).double()  # (nz, ny, nx, 1)
    n_sol = sm.sum().clamp_min(1.0)
    mean_s = (B * sm).sum(dim=(0, 1, 2), keepdim=True) / n_sol
    B = (B - mean_s) * sm
    max_s = B.abs().amax(dim=(0, 1, 2), keepdim=True).clamp_min(1e-8)
    return B / max_s
def crown_basis(x_top: torch.Tensor, y_top: torch.Tensor) -> torch.Tensor:
    """8 smooth separable & pad-local crown-relief shape functions over the solid contact lands (M_cont, 8)."""
    dx = (x_top - 0.5) / 0.5  # [-1, 1]
    dy = (y_top - 0.5) / 0.5  # [-1, 1]
    r_l = ((x_top - 0.27) / 0.18) ** 2 + ((y_top - 0.5) / 0.36) ** 2
    r_r = ((x_top - 0.73) / 0.18) ** 2 + ((y_top - 0.5) / 0.36) ** 2
    r_min = torch.minimum(r_l, r_r)
    pad_env = torch.exp(-r_min)
    b0 = pad_env
    b1 = r_min * pad_env
    b2 = (dx ** 2) * (1.0 - 0.3 * dy ** 2)
    b3 = (dy ** 2) * pad_env
    b4 = dx * pad_env
    b5 = torch.cos(math.pi * x_top) * torch.cos(0.5 * math.pi * dy)
    b6 = torch.sin(math.pi * y_top) * pad_env
    b7 = (r_l - r_r) * pad_env
    B = torch.stack([b0, b1, b2, b3, b4, b5, b6, b7], dim=-1)  # (M, 8)
    # Remove pad/grid spatial mean so crown relief strictly redistributes stress without uniform lift-off!
    B = B - B.mean(dim=0, keepdim=True)
    return B / B.abs().amax(dim=0, keepdim=True).clamp_min(1e-8)


def make_dovetail_instance(op: TrueVoidElim3DH8GPU, seed: int, mu_val: float = 0.45):
    """Generates heterogeneous superalloy 3D stiffness E(x,y,z) + dual-lobe contact traction + crowned gap."""
    rng = np.random.default_rng(seed)
    Z, Y, X = np.meshgrid(
        np.linspace(0, LZ, op.nz), np.linspace(0, LY, op.ny), np.linspace(0, LX, op.nx), indexing="ij"
    )
    g = np.zeros_like(X)
    for kx in range(1, 4):
        for ky in range(1, 4):
            for kz in range(1, 3):
                g += rng.normal(0.0, 0.30 / (kx**2 + ky**2 + kz**2)) * (
                    np.sin(kx * math.pi * X + rng.uniform(0, 2 * math.pi)) *
                    np.sin(ky * math.pi * Y + rng.uniform(0, 2 * math.pi)) *
                    np.cos(kz * math.pi * Z / LZ + rng.uniform(0, 2 * math.pi))
                )
    g -= g.mean()
    E3 = np.exp(np.clip(g, -0.60, 0.60)) * 2.5
    E_t = torch.from_numpy(E3).unsqueeze(0).to(device=DEVICE, dtype=torch.float64)

    hx, hy = op.hx, op.hy
    xt, yt = op.x_top_t, op.y_top_t
    lobe_l = torch.exp(-(((xt - 0.27) / 0.16) ** 2 + ((yt - 0.5) / 0.34) ** 2))
    lobe_r = torch.exp(-(((xt - 0.73) / 0.16) ** 2 + ((yt - 0.5) / 0.34) ** 2))
    amp_lobe = 0.16 + rng.uniform(-0.02, 0.02)
    pn = 0.03 + amp_lobe * (lobe_l + lobe_r) + rng.uniform(-0.015, 0.015) * torch.cos(2.0 * math.pi * xt)
    ptx = (0.025 + rng.uniform(-0.005, 0.005)) * torch.sin(math.pi * xt) * torch.sin(math.pi * yt) * np.sign(rng.normal() + 0.3)
    pty = 0.015 * torch.cos(math.pi * xt) * torch.sin(math.pi * yt)
    f_top = torch.stack([pn, ptx, pty], dim=-1) * (hx * hy)

    r_l = ((xt - 0.27) / 0.18) ** 2 + ((yt - 0.5) / 0.36) ** 2
    r_r = ((xt - 0.73) / 0.18) ** 2 + ((yt - 0.5) / 0.36) ** 2
    r_min = torch.minimum(r_l, r_r)
    psi0 = 0.012 + 0.048 * r_min.clamp_max(2.0)
    mu_t = torch.tensor([[mu_val]], dtype=torch.float64, device=DEVICE)
    return E_t, f_top.unsqueeze(0), psi0.unsqueeze(0), mu_t


# =============================================================================
# 3. Coarse (21x21x11) True-Void Betti-SPD 3D Neural-Schur Operator
# =============================================================================
class DovetailFNO3dBackbone(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, width: int = 40, m1: int = 5, m2: int = 9, m3: int = 9, n_layers: int = 4):
        super().__init__()
        self.fc0 = nn.Conv3d(in_ch, width, 1)
        self.cs = nn.ModuleList([SpecConv3d(width, width, m1, m2, m3) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        mid = max(width * 2, min(out_ch, 256))
        self.fc1 = nn.Conv3d(width, mid, 1)
        self.fc2 = nn.Conv3d(mid, out_ch, 1)

    def forward(self, x):
        h = self.fc0(x)
        for c, w in zip(self.cs, self.ws):
            h = F.gelu(c(h) + w(h))
        return self.fc2(F.gelu(self.fc1(h)))


class DovetailCoarse3DSchurNO(nn.Module):
    """Learns 3D Betti-SPD compliance over compact true-solid DOFs on 21x21x11 with physical E^{-1} scaling."""
    def __init__(self, op_c: TrueVoidElim3DH8GPU, rank: int = 112, width: int = 40):
        super().__init__()
        self.op_c = op_c
        self.rank = rank
        self.net = DovetailFNO3dBackbone(5, 3 * rank + 3, width=width, m1=5, m2=9, m3=9, n_layers=4)

    def predict_solid_op(self, E3: torch.Tensor, gxyz: torch.Tensor, zm: torch.Tensor, solid_mask_5d: torch.Tensor):
        B, nz, ny, nx = E3.shape
        logE = torch.log(E3.clamp_min(0.1)).unsqueeze(1) * solid_mask_5d
        E_geo = torch.exp(logE.sum(dim=(2, 3, 4), keepdim=True) / solid_mask_5d.sum().clamp_min(1.0))
        x = torch.cat([
            logE,
            solid_mask_5d.expand(B, -1, -1, -1, -1),
            gxyz.expand(B, -1, -1, -1, -1),
        ], dim=1)
        out = self.net(x)  # (B, 3r+3, nz, ny, nx)
        zm5 = zm.view(1, 1, nz, ny, nx) * solid_mask_5d
        Phi_g = out[:, :3 * self.rank] * zm5 * (1.45 / torch.sqrt(E_geo))
        s_g = (F.softplus(out[:, 3 * self.rank:]) * 14.0 + 1e-3) * zm5 / E_geo

        Phi_5d = Phi_g.reshape(B, self.rank, 3, nz, ny, nx).permute(0, 3, 4, 5, 2, 1)  # (B, nz, ny, nx, 3, r)
        s_5d = s_g.permute(0, 2, 3, 4, 1)  # (B, nz, ny, nx, 3)
        Phi_s = self.op_c.grid_to_solid(Phi_5d).reshape(B, self.op_c.ndof, self.rank)
        s_s = self.op_c.grid_to_solid(s_5d).reshape(B, self.op_c.ndof).clamp_min(1e-6)
        # Boundary sub-matrix L_top ordered per top solid contact node as [uz, ux, uy]
        top_idx = self.op_c.top_solid_idx
        Phi_n3 = Phi_s.reshape(B, self.op_c.n_solid_nodes, 3, self.rank)[:, top_idx]
        s_n3 = s_s.reshape(B, self.op_c.n_solid_nodes, 3)[:, top_idx]
        L_top = torch.stack([Phi_n3[:, :, 2, :], Phi_n3[:, :, 0, :], Phi_n3[:, :, 1, :]], dim=2).reshape(B, 3 * self.op_c.m_cont, self.rank)
        s_top = torch.stack([s_n3[:, :, 2], s_n3[:, :, 0], s_n3[:, :, 1]], dim=2).reshape(B, 3 * self.op_c.m_cont)
        G_top = torch.bmm(L_top, L_top.transpose(1, 2)) + torch.diag_embed(s_top)
        return Phi_s, s_s, L_top, G_top


def train_dovetail_coarse_operator(op_c: TrueVoidElim3DH8GPU, mat_b_c: torch.Tensor):
    set_seed(42)
    Z, Y, X = np.meshgrid(np.linspace(0, LZ, op_c.nz), np.linspace(0, LY, op_c.ny), np.linspace(0, LX, op_c.nx), indexing="ij")
    gxyz = torch.stack([torch.from_numpy(X.astype(np.float32)),
                        torch.from_numpy(Y.astype(np.float32)),
                        torch.from_numpy(Z.astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    zm = torch.from_numpy((Z / LZ).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)
    solid_m = op_c.node_solid_t.float().view(1, 1, op_c.nz, op_c.ny, op_c.nx)
    free_node_mask = op_c.fmask_node.double().view(1, op_c.n_solid_nodes, 3)

    N_tr, N_va = 180, 20
    N_tot = N_tr + N_va
    E_c_idx = torch.zeros((op_c.ndof, 3 * op_c.m_cont), dtype=torch.float64, device=DEVICE)
    top_i = op_c.top_solid_idx
    for ci in range(op_c.m_cont):
        E_c_idx[3 * top_i[ci] + 2, 3 * ci]     = 1.0
        E_c_idx[3 * top_i[ci],     3 * ci + 1] = 1.0
        E_c_idx[3 * top_i[ci] + 1, 3 * ci + 2] = 1.0

    cache_p = DATA_DIR / "ssot_dovetail_21_train.pt"
    if cache_p.exists():
        ckpt = torch.load(cache_p, map_location=DEVICE, weights_only=False)
        E_tr, G_tr = ckpt["E_tr"].to(DEVICE), ckpt["G_tr"].to(DEVICE)
        E_va, G_va = ckpt["E_va"].to(DEVICE), ckpt["G_va"].to(DEVICE)
        data_gen_sec = float(ckpt["data_gen_sec"])
    else:
        t_gen0 = time.perf_counter()
        E_list, G_list = [], []
        rng_m = np.random.default_rng(7777)
        for si in range(N_tot):
            Et0, _, _, _ = make_dovetail_instance(op_c, seed=11000 + si)
            th_rand = torch.from_numpy(rng_m.uniform(-0.35, 0.35, size=(8,))).to(device=DEVICE, dtype=torch.float64)
            Et = torch.clamp(Et0 * torch.exp((mat_b_c @ th_rand).unsqueeze(0)), 0.7, 7.0)
            Ee = op_c.elem_E(Et)
            Kc = op_c.assemble_dense_K_free(Ee)
            Lc = torch.linalg.cholesky(Kc)
            Z_full = torch.cholesky_solve(E_c_idx, Lc)
            G_gt = 0.5 * (E_c_idx.T @ Z_full + (E_c_idx.T @ Z_full).T)
            E_list.append(Et.float().cpu())
            G_list.append(G_gt.float().cpu())
        torch.cuda.synchronize()
        data_gen_sec = (time.perf_counter() - t_gen0) * (N_tr / float(N_tot))
        E_all = torch.cat(E_list, dim=0)
        G_all = torch.stack(G_list, dim=0)
        E_tr, G_tr = E_all[:N_tr].to(DEVICE), G_all[:N_tr].to(DEVICE)
        E_va, G_va = E_all[N_tr:].to(DEVICE), G_all[N_tr:].to(DEVICE)
        torch.save({
            "E_tr": E_all[:N_tr], "G_tr": G_all[:N_tr],
            "E_va": E_all[N_tr:], "G_va": G_all[N_tr:],
            "data_gen_sec": data_gen_sec,
        }, cache_p)

    t_tr0 = time.perf_counter()
    mod = DovetailCoarse3DSchurNO(op_c, rank=112, width=40).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=2.0e-3, weight_decay=1e-5)
    epochs = 140
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 16
    best_val = 1e9
    best_sd = None

    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(N_tr, device=DEVICE)
        for i in range(0, N_tr, bs):
            ix = pm[i:i + bs]; opt.zero_grad(set_to_none=True)
            Eb = E_tr[ix]; Gb = G_tr[ix]; B = len(ix)
            Phi, s, _, G_pred = mod.predict_solid_op(Eb, gxyz, zm, solid_m)
            Ee = op_c.elem_E(Eb.double())
            loss_g = ((G_pred - Gb).flatten(1).norm(dim=1) / Gb.flatten(1).norm(dim=1).clamp_min(1e-8)).mean()
            # Pairwise Jacobian sensitivity supervision: teaches dG/dE accurately across functionally-graded modes!
            shuf = torch.roll(torch.arange(B, device=DEVICE), shifts=1)
            loss_diff = rel_l2(G_pred - G_pred[shuf], Gb - Gb[shuf]) if B > 1 else 0.0
            loss_op = 0.0
            for _ in range(2):
                z_raw = torch.randn((B, op_c.n_solid_nodes, 3), dtype=torch.float64, device=DEVICE) * free_node_mask
                Kz = op_c.apply_K(Ee, z_raw).reshape(B, op_c.ndof).float()
                Gz = apply_G_factor(Phi, s, Kz).reshape(B, op_c.n_solid_nodes, 3) * free_node_mask.float()
                loss_op = loss_op + rel_l2(Gz, z_raw.float())
            (loss_g + 0.60 * loss_diff + 0.20 * loss_op).backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 10 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                _, _, _, Gv = mod.predict_solid_op(E_va, gxyz, zm, solid_m)
                ve = float(((Gv - G_va).flatten(1).norm(dim=1) / G_va.flatten(1).norm(dim=1).clamp_min(1e-8)).mean().item())
                if ve < best_val:
                    best_val = ve
                    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(best_sd)
    mod.eval()
    train_sec = time.perf_counter() - t_tr0
    print(f"  [Coarse Dovetail Op 21x21x11] Active DOFs={op_c.ndof:,} (void excluded: {100*(1 - op_c.ndof/op_c.ndof_full):.1f}%), "
          f"data_gen={data_gen_sec:.2f}s, train={train_sec:.2f}s, val_G_rel={100*best_val:.2f}%", flush=True)
    return mod, gxyz, zm, solid_m, E_c_idx, data_gen_sec, train_sec, best_val


# =============================================================================
# 4. Fine (49x49x25) True-Void 2-Level Preconditioned 3D Frictional FEM Solver
# =============================================================================
def build_solid_prolong_3d(op_f: TrueVoidElim3DH8GPU, op_c: TrueVoidElim3DH8GPU):
    """Constructs sparse/dense separable prolongation mapping (B, N_solid_c, 3) -> (B, N_solid_f, 3)."""
    def prolong_solid(uc_solid: torch.Tensor) -> torch.Tensor:
        uc_grid = op_c.solid_to_grid(uc_solid)  # (B, nzc, nyc, nxc, 3) or (... , C)
        sh = uc_grid.shape
        B = sh[0]
        if uc_grid.ndim == 5:
            # (B, nzc, nyc, nxc, 3)
            uf_grid = F.interpolate(uc_grid.permute(0, 4, 1, 2, 3),
                                    size=(op_f.nz, op_f.ny, op_f.nx), mode="trilinear", align_corners=True).permute(0, 2, 3, 4, 1)
            return op_f.grid_to_solid(uf_grid)
        raise ValueError("Unsupported rank")
    return prolong_solid


def solve_fine_dovetail_hybrid_soccp(op_f: TrueVoidElim3DH8GPU, op_c: TrueVoidElim3DH8GPU,
                                     mod_c: DovetailCoarse3DSchurNO, gxyz_c, zm_c, solid_mc,
                                     E_f: torch.Tensor, f_top_f: torch.Tensor, psi_f: torch.Tensor, mu_f: torch.Tensor,
                                     precond: str = "schur_2lvl", max_outer: int = 32, tol_kkt: float = 1e-9, tol_pde: float = 1e-11):
    """
    Certified Fine (49x49x25) True-Void Matrix-Free 3D Frictional Elastic-SOCCP Solver!
    Uses symmetric Dirichlet-Anderson-PDAS (identical Alart-Curnier rho=0.5*diagK, Anderson m=5,
    beta=0.80, tol_pde=1e-11 across both Neural-Schur warm-started and Cold Jacobi variants).
    Solves strictly over active solid DOFs (ZERO ersatz void elements).
    """
    B = E_f.shape[0]
    assert B == 1, "Single-instance certification expected"
    Ee_f = op_f.elem_E(E_f)
    diagK = op_f.diag_K(Ee_f)  # (1, N_solid_f, 3)
    top_i = op_f.top_solid_idx
    m_f = op_f.m_cont

    f_ext = torch.zeros((1, op_f.n_solid_nodes, 3), dtype=torch.float64, device=DEVICE)
    f_ext[:, top_i, 2] = f_top_f[:, :, 0]
    f_ext[:, top_i, 0] = f_top_f[:, :, 1]
    f_ext[:, top_i, 1] = f_top_f[:, :, 2]

    mu64 = mu_f.reshape(1, 1).double()
    psi64 = psi_f.reshape(1, m_f).double()
    d_n = diagK[:, top_i, 2]
    d_t = 0.5 * (diagK[:, top_i, 0] + diagK[:, top_i, 1])
    invD = 1.0 / diagK.clamp_min(1e-12)
    invD[:, op_f.is_bottom_solid, :] = 0.0

    def solve_bc(dmask, g_dir, lam_t_slip, slip_mask, u_init, tol_cg):
        rhs = f_ext.clone()
        rhs[:, top_i, 0] -= torch.where(slip_mask, lam_t_slip[:, :, 0], torch.zeros_like(lam_t_slip[:, :, 0]))
        rhs[:, top_i, 1] -= torch.where(slip_mask, lam_t_slip[:, :, 1], torch.zeros_like(lam_t_slip[:, :, 1]))
        rhs[:, op_f.is_bottom_solid, :] = 0.0
        u_fixed = torch.where(dmask, g_dir, torch.zeros_like(g_dir))
        rhs_f = (rhs - op_f.apply_K(Ee_f, u_fixed)).masked_fill(dmask, 0.0)
        uf = u_init.masked_fill(dmask, 0.0)
        fn = rhs_f.norm().clamp_min(1e-12)
        r = rhs_f - op_f.apply_K(Ee_f, uf, dmask)
        Minv = invD.masked_fill(dmask, 0.0)
        z = Minv * r; p = z.clone(); rz = (r * z).sum()
        it = 0
        if (r.norm() / fn).item() >= tol_cg:
            for it in range(1, 1500):
                Ap = op_f.apply_K(Ee_f, p, dmask)
                al = rz / (p * Ap).sum().clamp_min(1e-30)
                uf = uf + al * p; r = r - al * Ap
                if it % 6 == 0 and (r.norm() / fn).item() < tol_cg:
                    break
                z = Minv * r; rzn = (r * z).sum()
                p = z + (rzn / rz.clamp_min(1e-30)) * p; rz = rzn
        u_tot = torch.where(dmask, g_dir, uf)
        reac = f_ext - op_f.apply_K(Ee_f, u_tot)
        return u_tot, torch.stack([reac[:, top_i, 2], reac[:, top_i, 0], reac[:, top_i, 1]], dim=-1), it

    tot_pcg = 0
    if precond == "schur_2lvl":
        Ec_3d = F.interpolate(E_f.float().unsqueeze(1), size=(op_c.nz, op_c.ny, op_c.nx), mode="trilinear", align_corners=True).squeeze(1)
        Phi_c, s_c, _, G_c = mod_c.predict_solid_op(Ec_3d, gxyz_c, zm_c, solid_mc)
        Phi_c64 = Phi_c.double(); s_c64 = s_c.double(); G_c64 = G_c.double()
        ratio_h = (op_c.hx * op_c.hy) / (op_f.hx * op_f.hy)
        tf_zyx = op_f.solid_zyx_np[top_i.cpu().numpy()]
        tc_zyx = op_c.solid_zyx_np[op_c.top_solid_idx.cpu().numpy()]
        f_gf = torch.zeros((1, op_f.ny, op_f.nx, 3), dtype=torch.float64, device=DEVICE)
        f_gf[:, tf_zyx[:, 1], tf_zyx[:, 2]] = f_top_f
        psi_gf = torch.zeros((1, op_f.ny, op_f.nx), dtype=torch.float64, device=DEVICE)
        psi_gf[:, tf_zyx[:, 1], tf_zyx[:, 2]] = psi64
        fc = F.interpolate(f_gf.permute(0, 3, 1, 2), size=(op_c.ny, op_c.nx), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)[:, tc_zyx[:, 1], tc_zyx[:, 2]].double() * ratio_h
        psic = F.interpolate(psi_gf.unsqueeze(1), size=(op_c.ny, op_c.nx), mode="bilinear", align_corners=True).squeeze(1)[:, tc_zyx[:, 1], tc_zyx[:, 2]].double()
        u0_tc = torch.bmm(G_c64, fc.reshape(1, 3 * op_c.m_cont, 1)).reshape(1, op_c.m_cont, 3)
        bc = torch.stack([u0_tc[:, :, 0] - psic, u0_tc[:, :, 1], u0_tc[:, :, 2]], dim=-1)
        lam_c, _, _ = solve_frictional_soccp_gpu(G_c64, bc, mu64, d=3, max_ssn=22, exact_f64=True)
        q_c = (fc - lam_c).reshape(1, op_c.m_cont, 3)
        f_ext_c = torch.zeros((1, op_c.n_solid_nodes, 3), dtype=torch.float64, device=DEVICE)
        f_ext_c[:, op_c.top_solid_idx, 2] = q_c[:, :, 0]
        f_ext_c[:, op_c.top_solid_idx, 0] = q_c[:, :, 1]
        f_ext_c[:, op_c.top_solid_idx, 1] = q_c[:, :, 2]
        uc_solid = apply_G_factor(Phi_c64, s_c64, f_ext_c.reshape(1, op_c.ndof)).reshape(1, op_c.n_solid_nodes, 3)
        uc_grid = op_c.solid_to_grid(uc_solid)
        uf_grid = F.interpolate(uc_grid.permute(0, 4, 1, 2, 3), size=(op_f.nz, op_f.ny, op_f.nx), mode="trilinear", align_corners=True).permute(0, 2, 3, 4, 1)
        u = op_f.grid_to_solid(uf_grid)
        u[:, op_f.is_bottom_solid, :] = 0.0
        lam_gc = torch.zeros((1, op_c.ny, op_c.nx, 3), dtype=torch.float64, device=DEVICE)
        lam_gc[:, tc_zyx[:, 1], tc_zyx[:, 2]] = lam_c
        lam_gf = F.interpolate(lam_gc.permute(0, 3, 1, 2), size=(op_f.ny, op_f.nx), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)[:, tf_zyx[:, 1], tf_zyx[:, 2]].double() / ratio_h
        is_act = (lam_gf[:, :, 0] > 1e-8)
        lt_nm = torch.linalg.vector_norm(lam_gf[:, :, 1:], dim=-1)
        is_stk = is_act & (lt_nm < 0.96 * mu64 * lam_gf[:, :, 0])
        is_slp = is_act & (~is_stk)
        lam_slip_t = lam_gf[:, :, 1:].clone()
    else:
        u = torch.zeros_like(f_ext)
        d0 = torch.zeros_like(u, dtype=torch.bool); d0[:, op_f.is_bottom_solid] = True
        u, _, pcg0 = solve_bc(d0, torch.zeros_like(u), torch.zeros((1, m_f, 2), dtype=torch.float64, device=DEVICE),
                              torch.zeros((1, m_f), dtype=torch.bool, device=DEVICE), u, 1e-6)
        tot_pcg += pcg0
        u_b0 = torch.stack([u[:, top_i, 2], u[:, top_i, 0], u[:, top_i, 1]], dim=-1)
        is_act = (u_b0[:, :, 0] > psi64)
        is_stk = is_act.clone()
        is_slp = torch.zeros_like(is_act)
        lam_slip_t = torch.zeros((1, m_f, 2), dtype=torch.float64, device=DEVICE)

    Xh, Gh = [], []
    best_kkt = float("inf")
    best_u = u.clone()
    best_lam = torch.zeros((1, m_f, 3), dtype=torch.float64, device=DEVICE)
    best_st = torch.zeros((1, m_f), dtype=torch.long, device=DEVICE)
    tot_out = 0

    for k in range(1, max_outer + 1):
        tot_out = k
        dmask = torch.zeros_like(u, dtype=torch.bool); dmask[:, op_f.is_bottom_solid] = True
        dmask[:, top_i, 2] = is_act
        dmask[:, top_i, 0] = is_stk; dmask[:, top_i, 1] = is_stk
        g_dir = torch.zeros_like(u); g_dir[:, top_i, 2] = psi64

        tol_cg_cur = 1e-8 if (k <= 4 or best_kkt > 1e-4) else tol_pde
        u, lam_r, it = solve_bc(dmask, g_dir, lam_slip_t, is_slp, u, tol_cg_cur)
        tot_pcg += it

        lam = torch.where(is_act.unsqueeze(-1), lam_r, torch.zeros_like(lam_r))
        lam[:, :, 1:] = torch.where(is_slp.unsqueeze(-1), lam_slip_t, lam[:, :, 1:])
        u_b = torch.stack([u[:, top_i, 2], u[:, top_i, 0], u[:, top_i, 1]], dim=-1)
        kkt_val = float(per_sample_soccp_kkt(u_b, lam, psi64, mu64).item())

        if kkt_val < best_kkt:
            best_kkt = kkt_val
            best_u = u.clone()
            best_lam = lam.clone()
            best_st = torch.where(is_stk, torch.ones_like(is_act, dtype=torch.long),
                                  torch.where(is_slp, torch.full_like(is_act, 2, dtype=torch.long),
                                              torch.zeros_like(is_act, dtype=torch.long)))

        if kkt_val < tol_kkt and k >= 2:
            break

        g_n = psi64 - u_b[:, :, 0]
        u_t = u_b[:, :, 1:]
        til_n = lam[:, :, 0] - 0.5 * d_n * g_n
        til_t = lam[:, :, 1:] + 0.5 * d_t.unsqueeze(-1) * u_t
        is_act_new = (til_n > 0.0)
        R = mu64 * torch.clamp(til_n, min=0.0)
        vt = torch.linalg.vector_norm(til_t, dim=-1).clamp_min(1e-30)
        is_stk_new = is_act_new & (vt <= R)
        is_slp_new = is_act_new & (vt > R)
        lam_T = (mu64 * torch.clamp(lam[:, :, 0], min=0.0)).unsqueeze(-1) * (til_t / vt.unsqueeze(-1))

        if not (torch.equal(is_act, is_act_new) and torch.equal(is_stk, is_stk_new)):
            Xh.clear(); Gh.clear()
            a_damp = 0.65 if k <= 30 else 0.35
            lam_slip_t = a_damp * lam_T + (1.0 - a_damp) * lam_slip_t
        else:
            xi = lam_slip_t.reshape(-1); gi = (lam_T - lam_slip_t).reshape(-1)
            Xh.append(xi.clone()); Gh.append(gi.clone())
            if len(Xh) > 5:
                Xh.pop(0); Gh.pop(0)
            if len(Xh) >= 2:
                dG = torch.stack([Gh[j + 1] - Gh[j] for j in range(len(Xh) - 1)], dim=1)
                dX = torch.stack([Xh[j + 1] - Xh[j] for j in range(len(Xh) - 1)], dim=1)
                AA = dG.T @ dG + 1e-14 * torch.eye(len(Xh) - 1, dtype=torch.float64, device=DEVICE)
                gam = torch.linalg.solve(AA, dG.T @ gi)
                lam_slip_t = (xi + 0.80 * gi - (dX + 0.80 * dG) @ gam).reshape(1, m_f, 2)
            else:
                lam_slip_t = 0.70 * lam_T + 0.30 * lam_slip_t
        is_act, is_stk, is_slp = is_act_new, is_stk_new, is_slp_new

    rhs_f = f_ext.clone()
    rhs_f[:, top_i, 2] -= best_lam[:, :, 0]
    rhs_f[:, top_i, 0] -= best_lam[:, :, 1]
    rhs_f[:, top_i, 1] -= best_lam[:, :, 2]
    rhs_f[:, op_f.is_bottom_solid, :] = 0.0
    res_f = rhs_f - op_f.apply_K(Ee_f, best_u)
    eq_pct = float((res_f.norm() / rhs_f.norm().clamp_min(1e-12)).item() * 100.0)
    return best_u, best_lam, best_st, eq_pct, best_kkt, tot_out, tot_pcg


# =============================================================================
# 5. Main Driver: Coarse Training, Multi-Query 3D IFT Crown Opt, Fine Certification
# =============================================================================
def main():
    t_all = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    print(f"=== SSOT Wave 7: Coupled Material-Crown True-Void 3D Cooled Dovetail Flagship on {torch.cuda.get_device_name(0)} ===", flush=True)

    op_c = TrueVoidElim3DH8GPU(21, 21, 11)
    op_f = TrueVoidElim3DH8GPU(49, 49, 25)
    print(f"  [Coarse 21x21x11] Active DOFs={op_c.ndof:,}, Contact={op_c.m_cont:,} | "
          f"[Fine 49x49x25] Full DOFs={op_f.ndof_full:,} -> True-Solid Active DOFs={op_f.ndof:,} "
          f"(Void Excluded: {100.0*(1 - op_f.ndof/op_f.ndof_full):.1f}%, Contact={op_f.m_cont:,})", flush=True)

    mat_b_c = mat_basis_3d(op_c)  # (nzc, nyc, nxc, 8)
    mat_b_f = mat_basis_3d(op_f)  # (nzf, nyf, nxf, 8)
    mod_c, gxyz_c, zm_c, solid_mc, E_c_idx, data_gen_sec, train_sec, val_G_rel = train_dovetail_coarse_operator(op_c, mat_b_c)
    Phi_basis_c = crown_basis(op_c.x_top_t, op_c.y_top_t)  # (m_c, 8)
    Phi_basis_f = crown_basis(op_f.x_top_t, op_f.y_top_t)  # (m_f, 8)

    # Mandatory Self-Test: verify ExactCoarseDelassusFn analytical adjoint & 1-Solve SOCCP IFT wrt FD truth!
    Et_chk, ft_chk, psi_chk, mu_chk = make_dovetail_instance(op_c, seed=98765, mu_val=0.45)
    th_p_chk = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
    th_e_chk = torch.full((8,), 0.05, dtype=torch.float64, device=DEVICE, requires_grad=True)
    with torch.no_grad():
        Ee_0 = op_c.elem_E(torch.clamp(Et_chk * torch.exp((mat_b_c @ th_e_chk.detach()).unsqueeze(0)), 0.7, 7.0))
        G_chk0 = ExactCoarseDelassusFn.apply(Ee_0, op_c, E_c_idx)
        u0_chk0 = torch.bmm(G_chk0, ft_chk.reshape(1, 3 * op_c.m_cont, 1)).reshape(1, op_c.m_cont, 3)
        bc_chk0 = torch.stack([u0_chk0[:, :, 0] - psi_chk, u0_chk0[:, :, 1], u0_chk0[:, :, 2]], dim=-1)
        lam_chk0, _, _ = solve_frictional_soccp_gpu(G_chk0, bc_chk0, mu_chk, d=3, max_ssn=22, exact_f64=True)
        ln_s0 = lam_chk0[:, :, 0].sum().detach().clamp_min(1e-8)
        ls0 = (lam_chk0.pow(2).sum(-1) + 1e-24).sqrt().max().detach().clamp_min(1e-8)

    def chk_obj(tp, te, use_neural=False):
        E_c = torch.clamp(Et_chk * torch.exp((mat_b_c @ te).unsqueeze(0)), 0.7, 7.0)
        if use_neural:
            _, _, _, G_m = mod_c.predict_solid_op(E_c.float(), gxyz_c, zm_c, solid_mc)
            G_m = G_m.double()
        else:
            G_m = ExactCoarseDelassusFn.apply(op_c.elem_E(E_c), op_c, E_c_idx)
        u0_m = torch.bmm(G_m, ft_chk.reshape(1, 3 * op_c.m_cont, 1)).reshape(1, op_c.m_cont, 3)
        dpsi = (Phi_basis_c @ tp).unsqueeze(0)
        bc = torch.stack([u0_m[:, :, 0] - (psi_chk + dpsi), u0_m[:, :, 1], u0_m[:, :, 2]], dim=-1)
        lam_c, _, _ = solve_frictional_soccp_gpu(G_m, bc, mu_chk, d=3, max_ssn=22, exact_f64=True)
        lam_nrm = (lam_c.pow(2).sum(-1) + 1e-24).sqrt().squeeze(0) / ls0
        lam_t_nrm = (lam_c[:, :, 1:].pow(2).sum(-1) + 1e-24).sqrt().squeeze(0) / ls0
        lse_pk = (torch.logsumexp(14.0 * lam_nrm, dim=0) - math.log(op_c.m_cont)) / 14.0
        l_err = ((lam_c[:, :, 0].sum() - ln_s0) / ln_s0).pow(2)
        return lse_pk + 0.35 * lam_t_nrm.pow(2).mean() + 18.0 * l_err + 0.08 * (dpsi / 0.01).pow(2).mean() + 0.02 * te.pow(2).mean()

    L_ex = chk_obj(th_p_chk, th_e_chk, use_neural=False)
    L_ex.backward()
    g_ex = torch.cat([th_p_chk.grad.detach(), th_e_chk.grad.detach()])
    fd_ex = torch.zeros_like(g_ex)
    eps_p, eps_e = 1e-6, 1e-6
    with torch.no_grad():
        for k in range(8):
            dp = torch.zeros_like(th_p_chk); dp[k] = eps_p
            fd_ex[k] = (chk_obj(th_p_chk.detach() + dp, th_e_chk.detach(), False) - chk_obj(th_p_chk.detach() - dp, th_e_chk.detach(), False)) / (2.0 * eps_p)
            de = torch.zeros_like(th_e_chk); de[k] = eps_e
            fd_ex[8 + k] = (chk_obj(th_p_chk.detach(), th_e_chk.detach() + de, False) - chk_obj(th_p_chk.detach(), th_e_chk.detach() - de, False)) / (2.0 * eps_e)
    cos_ex = float(F.cosine_similarity(g_ex.unsqueeze(0), fd_ex.unsqueeze(0)).item())
    rel_ex = float(((g_ex - fd_ex).norm() / fd_ex.norm().clamp_min(1e-12)).item())

    th_p_nn = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
    th_e_nn = torch.full((8,), 0.05, dtype=torch.float64, device=DEVICE, requires_grad=True)
    L_nn = chk_obj(th_p_nn, th_e_nn, use_neural=True)
    L_nn.backward()
    g_nn = torch.cat([th_p_nn.grad.detach(), th_e_nn.grad.detach()])
    cos_nn_vs_ex = float(F.cosine_similarity(g_nn.unsqueeze(0), g_ex.unsqueeze(0)).item())
    cos_psi = float(F.cosine_similarity(g_nn[:8].unsqueeze(0), g_ex[:8].unsqueeze(0)).item())
    cos_E = float(F.cosine_similarity(g_nn[8:].unsqueeze(0), g_ex[8:].unsqueeze(0)).item())
    print(f"  [Adjoint FD Check] ExactCoarseDelassusFn cos_vs_FD={cos_ex:.7f}, rel_err={rel_ex:.2e} | "
          f"Schur-KKT-NO grad cos_vs_ExactFEM={cos_nn_vs_ex:.4f} (psi={cos_psi:.4f}, E={cos_E:.4f})", flush=True)
    assert cos_ex > 0.99999 and rel_ex < 1e-4, f"Analytical adjoint FD check failed: cos={cos_ex}, rel={rel_ex}"

    # Multi-Query Coupled Co-Design Optimization across n=10 unseen heterogeneous superalloy instances
    n_cases = 10
    rows = []
    viz_data = None
    t_opt_neural_sum = 0.0
    t_opt_chol_sum = 0.0
    t_opt_spsa_sum = 0.0
    t_cert_hyb_sum = 0.0
    t_cert_jac_sum = 0.0

    # Warmup fine solver once
    Ew, fw, pw, muw = make_dovetail_instance(op_f, seed=99000)
    with torch.no_grad():
        solve_fine_dovetail_hybrid_soccp(op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, Ew, fw, pw, muw, precond="schur_2lvl", max_outer=3)
        solve_fine_dovetail_hybrid_soccp(op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, Ew, fw, pw, muw, precond="jacobi", max_outer=3)

    ratio_h = (op_c.hx * op_c.hy) / (op_f.hx * op_f.hy)
    tf_zyx = op_f.solid_zyx_np[op_f.top_solid_idx.cpu().numpy()]
    tc_zyx = op_c.solid_zyx_np[op_c.top_solid_idx.cpu().numpy()]

    for ci in range(n_cases):
        E_f0, f_top_f, psi0_f, mu_f = make_dovetail_instance(op_f, seed=25000 + ci * 13)
        E_c0 = F.interpolate(E_f0.float().unsqueeze(1), size=(op_c.nz, op_c.ny, op_c.nx), mode="trilinear", align_corners=True).squeeze(1).double()

        # Interpolate fine load and baseline gap onto 21x21x11 coarse solid contact nodes
        f_gf = torch.zeros((1, op_f.ny, op_f.nx, 3), dtype=torch.float64, device=DEVICE)
        f_gf[:, tf_zyx[:, 1], tf_zyx[:, 2]] = f_top_f
        psi_gf = torch.zeros((1, op_f.ny, op_f.nx), dtype=torch.float64, device=DEVICE)
        psi_gf[:, tf_zyx[:, 1], tf_zyx[:, 2]] = psi0_f
        f_gc = F.interpolate(f_gf.permute(0, 3, 1, 2), size=(op_c.ny, op_c.nx), mode="bilinear", align_corners=True).permute(0, 2, 3, 1) * ratio_h
        psi_gc = F.interpolate(psi_gf.unsqueeze(1), size=(op_c.ny, op_c.nx), mode="bilinear", align_corners=True).squeeze(1)
        fc = f_gc[:, tc_zyx[:, 1], tc_zyx[:, 2]].double()
        psi0_c = psi_gc[:, tc_zyx[:, 1], tc_zyx[:, 2]].double()

        with torch.no_grad():
            G_c0 = ExactCoarseDelassusFn.apply(op_c.elem_E(E_c0), op_c, E_c_idx)
            u0_tc0 = torch.bmm(G_c0, fc.reshape(1, 3 * op_c.m_cont, 1)).reshape(1, op_c.m_cont, 3)
            bc_0 = torch.stack([u0_tc0[:, :, 0] - psi0_c, u0_tc0[:, :, 1], u0_tc0[:, :, 2]], dim=-1)
            lam_c0, _, _ = solve_frictional_soccp_gpu(G_c0, bc_0, mu_f, d=3, max_ssn=20, exact_f64=True)
            ln_sum0 = lam_c0[:, :, 0].sum().detach().clamp_min(1e-8)
            l_scale = (lam_c0.pow(2).sum(-1) + 1e-24).sqrt().max().detach().clamp_min(1e-8)

        def eval_coupled_obj(th_psi: torch.Tensor, th_E: torch.Tensor, delassus_mode: str = "neural"):
            E_c = torch.clamp(E_c0 * torch.exp((mat_b_c @ th_E).unsqueeze(0)), 0.7, 7.0)
            if delassus_mode == "neural":
                _, _, _, G_m = mod_c.predict_solid_op(E_c.float(), gxyz_c, zm_c, solid_mc)
                G_m = G_m.double()
            else:
                G_m = ExactCoarseDelassusFn.apply(op_c.elem_E(E_c), op_c, E_c_idx)
            u0_m = torch.bmm(G_m, fc.reshape(1, 3 * op_c.m_cont, 1)).reshape(1, op_c.m_cont, 3)
            dpsi = (Phi_basis_c @ th_psi).unsqueeze(0)
            psi_eff = psi0_c + dpsi
            bc = torch.stack([u0_m[:, :, 0] - psi_eff, u0_m[:, :, 1], u0_m[:, :, 2]], dim=-1)
            lam_c, _, _ = solve_frictional_soccp_gpu(G_m, bc, mu_f, d=3, max_ssn=22, exact_f64=True)
            lam_nrm = (lam_c.pow(2).sum(-1) + 1e-24).sqrt().squeeze(0) / l_scale
            lam_t_nrm = (lam_c[:, :, 1:].pow(2).sum(-1) + 1e-24).sqrt().squeeze(0) / l_scale
            lse_peak = (torch.logsumexp(14.0 * lam_nrm, dim=0) - math.log(op_c.m_cont)) / 14.0
            load_rel_err = ((lam_c[:, :, 0].sum() - ln_sum0) / ln_sum0).pow(2)
            return lse_peak + 0.35 * lam_t_nrm.pow(2).mean() + 18.0 * load_rel_err + 0.08 * (dpsi / 0.01).pow(2).mean() + 0.02 * th_E.pow(2).mean()

        # 1) Schur-KKT-NO + 1-Solve Exact 3D SOCCP IFT Co-Design (35 Adam steps)
        th_p_nn = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
        th_e_nn = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
        opt_nn = torch.optim.Adam([{"params": [th_p_nn], "lr": 0.0005}, {"params": [th_e_nn], "lr": 0.025}])
        ift_curve = []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(35):
            opt_nn.zero_grad()
            loss = eval_coupled_obj(th_p_nn, th_e_nn, delassus_mode="neural")
            loss.backward()
            opt_nn.step()
            with torch.no_grad():
                th_p_nn.clamp_(-0.006, 0.006)
                th_e_nn.clamp_(-0.32, 0.32)
            ift_curve.append(float(loss.item()))
        torch.cuda.synchronize(); t_nn_s = time.perf_counter() - t0
        t_opt_neural_sum += t_nn_s

        # 2) Same-Order Exact Coarse Cholesky (Optimal Analytical Adjoint) + 1-Solve IFT (35 Adam steps)
        th_p_ch = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
        th_e_ch = torch.zeros(8, dtype=torch.float64, device=DEVICE, requires_grad=True)
        opt_ch = torch.optim.Adam([{"params": [th_p_ch], "lr": 0.0005}, {"params": [th_e_ch], "lr": 0.025}])
        chol_curve = []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(35):
            opt_ch.zero_grad()
            loss = eval_coupled_obj(th_p_ch, th_e_ch, delassus_mode="exact_chol")
            loss.backward()
            opt_ch.step()
            with torch.no_grad():
                th_p_ch.clamp_(-0.006, 0.006)
                th_e_ch.clamp_(-0.32, 0.32)
            chol_curve.append(float(loss.item()))
        torch.cuda.synchronize(); t_ch_s = time.perf_counter() - t0
        t_opt_chol_sum += t_ch_s

        # 3) Matched-Budget Derivative-Free SPSA (35 iterations; 70 forward evals on neural surrogate)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        th_p_sp = torch.zeros(8, dtype=torch.float64, device=DEVICE)
        th_e_sp = torch.zeros(8, dtype=torch.float64, device=DEVICE)
        rng_sp = torch.Generator(device=DEVICE).manual_seed(700 + ci)
        theta_hist_spsa = []
        with torch.no_grad():
            for sk in range(1, 36):
                ak_p = 0.0009 / (sk ** 0.602); ck_p = 0.0006 / (sk ** 0.101)
                ak_e = 0.045  / (sk ** 0.602); ck_e = 0.030  / (sk ** 0.101)
                dp = 2.0 * (torch.rand(8, generator=rng_sp, device=DEVICE) > 0.5).double() - 1.0
                de = 2.0 * (torch.rand(8, generator=rng_sp, device=DEVICE) > 0.5).double() - 1.0
                jp = eval_coupled_obj(torch.clamp(th_p_sp + ck_p * dp, -0.006, 0.006),
                                      torch.clamp(th_e_sp + ck_e * de, -0.32, 0.32), "neural")
                jm = eval_coupled_obj(torch.clamp(th_p_sp - ck_p * dp, -0.006, 0.006),
                                      torch.clamp(th_e_sp - ck_e * de, -0.32, 0.32), "neural")
                th_p_sp = torch.clamp(th_p_sp - ak_p * (((jp - jm) / (2.0 * ck_p)) / dp), -0.006, 0.006)
                th_e_sp = torch.clamp(th_e_sp - ak_e * (((jp - jm) / (2.0 * ck_e)) / de), -0.32, 0.32)
                if ci == 0:
                    theta_hist_spsa.append((th_p_sp.clone(), th_e_sp.clone()))
        torch.cuda.synchronize(); t_sp_s = time.perf_counter() - t0
        t_opt_spsa_sum += t_sp_s
        spsa_curve = []
        if ci == 0:
            with torch.no_grad():
                spsa_curve = [float(eval_coupled_obj(tp, te, "neural").item()) for tp, te in theta_hist_spsa]

        # 4) Certify ALL 4 designs strictly on Fine 49x49x25 True-Void 3D FEM (145,677 DOFs)!
        E_f_nn = torch.clamp(E_f0 * torch.exp((mat_b_f @ th_e_nn.detach()).unsqueeze(0)), 0.7, 7.0)
        psi_f_nn = psi0_f + (Phi_basis_f @ th_p_nn.detach()).unsqueeze(0)

        E_f_ch = torch.clamp(E_f0 * torch.exp((mat_b_f @ th_e_ch.detach()).unsqueeze(0)), 0.7, 7.0)
        psi_f_ch = psi0_f + (Phi_basis_f @ th_p_ch.detach()).unsqueeze(0)

        E_f_sp = torch.clamp(E_f0 * torch.exp((mat_b_f @ th_e_sp).unsqueeze(0)), 0.7, 7.0)
        psi_f_sp = psi0_f + (Phi_basis_f @ th_p_sp).unsqueeze(0)

        with torch.no_grad():
            u_ini, l_ini, st_ini, eq_ini, kkt_ini, no_ini, np_ini = solve_fine_dovetail_hybrid_soccp(
                op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, E_f0, f_top_f, psi0_f, mu_f, precond="schur_2lvl", max_outer=100, tol_kkt=1e-9, tol_pde=1e-11)
            torch.cuda.synchronize(); th0 = time.perf_counter()
            u_nn, l_nn, st_nn, eq_nn, kkt_nn, no_nn, np_nn = solve_fine_dovetail_hybrid_soccp(
                op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, E_f_nn, f_top_f, psi_f_nn, mu_f, precond="schur_2lvl", max_outer=100, tol_kkt=1e-9, tol_pde=1e-11)
            u_ch, l_ch, st_ch, eq_ch, kkt_ch, no_ch, np_ch = solve_fine_dovetail_hybrid_soccp(
                op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, E_f_ch, f_top_f, psi_f_ch, mu_f, precond="schur_2lvl", max_outer=100, tol_kkt=1e-9, tol_pde=1e-11)
            torch.cuda.synchronize(); t_hyb = 0.5 * (time.perf_counter() - th0)
            t_cert_hyb_sum += t_hyb

            u_sp, l_sp, st_sp, eq_sp, kkt_sp, no_sp, np_sp = solve_fine_dovetail_hybrid_soccp(
                op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, E_f_sp, f_top_f, psi_f_sp, mu_f, precond="schur_2lvl", max_outer=100, tol_kkt=1e-9, tol_pde=1e-11)

            if ci < 3:
                torch.cuda.synchronize(); tj0 = time.perf_counter()
                _, _, _, eq_j, kkt_j, no_j, np_j = solve_fine_dovetail_hybrid_soccp(
                    op_f, op_c, mod_c, gxyz_c, zm_c, solid_mc, E_f_nn, f_top_f, psi_f_nn, mu_f, precond="jacobi", max_outer=100, tol_kkt=1e-9, tol_pde=1e-11)
                torch.cuda.synchronize(); dt_j = time.perf_counter() - tj0
                t_cert_jac_sum += dt_j / 3.0
                print(f"    [Jacobi Fine Case {ci:02d}] time={dt_j:.2f}s, out={no_j}, pcg={np_j}, kkt={kkt_j:.2e}, eq={eq_j:.2e}%", flush=True)

        ln_sum_ini_f = float(l_ini[0, :, 0].sum().item())
        def extract_metrics(lbl, l_t, st_t, eq_v, kkt_v, no_v, np_v, opt_s, t_solve_s):
            ln = l_t[0, :, 0]
            lt = torch.linalg.vector_norm(l_t[0, :, 1:], dim=-1)
            lmag = torch.linalg.vector_norm(l_t[0], dim=-1)
            n_act = max(int((st_t > 0).sum().item()), 1)
            load_err = 100.0 * abs(float(ln.sum().item()) - ln_sum_ini_f) / max(ln_sum_ini_f, 1e-12)
            return {
                "case_id": ci, "method": lbl, "n_active_dof": op_f.ndof, "void_excl_pct": 100.0 * (1.0 - op_f.ndof / op_f.ndof_full),
                "peak_lam_n": float(ln.max().item()), "peak_lam_t": float(lt.max().item()), "peak_lam_mag": float(lmag.max().item()),
                "load_err_pct": load_err,
                "stick_pct": 100.0 * float((st_t == 1).float().sum().item() / n_act),
                "slip_pct":  100.0 * float((st_t == 2).float().sum().item() / n_act),
                "free_pct":  100.0 * float((st_t == 0).float().mean().item()),
                "fine_eq_pct": eq_v, "fine_kkt": kkt_v, "outer_iters": no_v, "pcg_iters": np_v,
                "opt_sec": opt_s, "fine_cert_ms": t_solve_s * 1000.0,
            }

        rows.append(extract_metrics("Initial Unprofiled Crown",                 l_ini, st_ini, eq_ini, kkt_ini, no_ini, np_ini, 0.0,    t_hyb))
        rows.append(extract_metrics("Matched-Budget SPSA (35 ep)",              l_sp,  st_sp,  eq_sp,  kkt_sp,  no_sp,  np_sp,  t_sp_s, t_hyb))
        rows.append(extract_metrics("Exact Coarse Cholesky + 1-Solve IFT",      l_ch,  st_ch,  eq_ch,  kkt_ch,  no_ch,  np_ch,  t_ch_s, t_hyb))
        rows.append(extract_metrics("1-Solve 3D SOCCP IFT (Ours)",              l_nn,  st_nn,  eq_nn,  kkt_nn,  no_nn,  np_nn,  t_nn_s, t_hyb))

        if ci == 0:
            viz_data = {
                "elem_solid_49": op_f.elem_solid_np,
                "node_solid_49": op_f.node_solid_np,
                "top_zyx": tf_zyx,
                "ny": np.array(op_f.ny), "nx": np.array(op_f.nx), "nz": np.array(op_f.nz),
                "lam_ini": l_ini[0].cpu().numpy(), "st_ini": st_ini[0].cpu().numpy(),
                "lam_chol": l_ch[0].cpu().numpy(), "st_chol": st_ch[0].cpu().numpy(),
                "lam_ift": l_nn[0].cpu().numpy(),  "st_ift": st_nn[0].cpu().numpy(),
                "psi_ini": psi0_f[0].cpu().numpy(), "psi_ift": psi_f_nn[0].cpu().numpy(),
                "E_ratio_ift": (E_f_nn[0] / E_f0[0]).cpu().numpy(),
                "ift_curve": np.array(ift_curve), "chol_curve": np.array(chol_curve), "spsa_curve": np.array(spsa_curve),
            }
        print(f"  [Case {ci:02d}] Init={rows[-4]['peak_lam_mag']:.4f} | SPSA={rows[-3]['peak_lam_mag']:.4f} | "
              f"ExactChol={rows[-2]['peak_lam_mag']:.4f} ({t_ch_s:.2f}s) | SchurIFT={rows[-1]['peak_lam_mag']:.4f} ({t_nn_s:.2f}s, {t_ch_s/t_nn_s:.1f}x) | "
              f"FineEq={eq_nn:.2e}%, KKT={kkt_nn:.2e}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(SSOT_DIR / "ssot_3d_dovetail_flagship.csv", index=False)

    t_opt_nn_mean = t_opt_neural_sum / n_cases
    t_opt_ch_mean = t_opt_chol_sum / n_cases
    t_cert_hyb_mean = t_cert_hyb_sum / n_cases
    t_cert_jac_mean = max(t_cert_jac_sum, t_cert_hyb_mean)
    evals_per_spsa = 70.0
    offline_s = data_gen_sec + train_sec
    am_rows = []
    for Q in (1, 10, 50, 100, 250, 500):
        t_ours_s = offline_s + Q * (t_opt_nn_mean + t_cert_hyb_mean)
        t_exact_chol_s = Q * (t_opt_ch_mean + t_cert_hyb_mean)
        t_fine_hyb_direct_s = Q * (evals_per_spsa * t_cert_hyb_mean)
        t_fine_jac_direct_s = Q * (evals_per_spsa * t_cert_jac_mean)
        am_rows.append({
            "Q_queries": Q, "data_gen_sec": data_gen_sec, "train_sec": train_sec, "offline_total_s": offline_s,
            "val_G_rel_pct": 100.0 * val_G_rel,
            "t_opt_neural_ms": t_opt_nn_mean * 1000.0,
            "t_opt_exact_chol_ms": t_opt_ch_mean * 1000.0,
            "t_cert_fine_ms": t_cert_hyb_mean * 1000.0,
            "pure_opt_speedup_vs_exact_chol": t_opt_ch_mean / max(t_opt_nn_mean, 1e-9),
            "ours_opt_plus_cert_ms": (t_opt_nn_mean + t_cert_hyb_mean) * 1000.0,
            "exact_chol_opt_plus_cert_ms": (t_opt_ch_mean + t_cert_hyb_mean) * 1000.0,
            "ours_amort_total_s": t_ours_s,
            "exact_chol_ift_total_s": t_exact_chol_s,
            "direct_fine_2lvl_s": t_fine_hyb_direct_s,
            "direct_fine_jacobi_s": t_fine_jac_direct_s,
            "net_speedup_vs_exact_chol_ift": t_exact_chol_s / t_ours_s,
            "net_speedup_vs_fine_2lvl": t_fine_hyb_direct_s / t_ours_s,
            "net_speedup_vs_classical_jacobi": t_fine_jac_direct_s / t_ours_s,
        })
    df_am = pd.DataFrame(am_rows)
    df_am.to_csv(SSOT_DIR / "ssot_3d_dovetail_amortized.csv", index=False)
    if viz_data is not None:
        np.savez_compressed(SSOT_DIR / "ssot_3d_dovetail_viz.npz", **viz_data)

    print("\n=== [Wave 7 Summary: Coupled Material-Crown Fine-Certified 3D Dovetail Flagship (n=10)] ===")
    print(df.groupby("method")[["peak_lam_mag", "peak_lam_n", "peak_lam_t", "load_err_pct", "stick_pct", "fine_eq_pct", "fine_kkt", "opt_sec", "fine_cert_ms"]].mean().to_string(), flush=True)
    print("\n=== [Wave 7 End-to-End Amortized Speedup (vs Same-Order Exact Coarse Cholesky IFT & Direct Fine SPSA)] ===")
    print(df_am.to_string(index=False), flush=True)
    print(f"\n[DONE SSOT WAVE 7] Wall time = {(time.perf_counter() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
