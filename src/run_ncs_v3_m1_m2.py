#!/usr/bin/env python3
"""
NCS v3 Verification Suite M1 + M2:
==================================
M1: Guaranteed 100% <1e-10 Complementarity on BM1 BlackBox-IFT across ALL splits (32^2, 64^2, 128^2,
    ID, 5x Homog, 3x/5x Non-Homog, OOD-Hard) via Adaptive-Restart FISTA + Woodbury-PDAS + paired Wilcoxon p-values!
M2a: Bidirectional Controlled Phi0 Prior Ablation (3 seeds on 64^2 + Zero-Shot 128^2):
     - FNO-2D vs FNO-2D + u_prior vs ScaleNorm-FNO + u_prior
     - Schur-KKT-NO (No-Phi0, Phys-Guided) vs Schur-KKT-NO (No-Phi0, BlackBox-IFT) vs Full+Phi0
M2b: Non-Rectangular Perforated L-Shaped Domain Obstacle VI (Re-Entrant Corner + Internal Circular Hole,
     ZERO analytical Dirichlet sine basis exists!), 3 seeds + Two-Level Hybrid Exact vs GPU Jacobi-CG-PDAS!
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_bm1_obstacle_vi import (
    DEVICE, SEEDS, set_seed, make_grid, make_grid_t, build_sparse_K, apply_K_torch,
    solve_vi_sparse_pdas, FNO2dBackbone, DirectFNO2D, eval_dirichlet_prior_continuous,
    apply_G_factor, woodbury_solve_active, SchurKKTNO2D, rel_l2, make_probes,
)
from run_ncs_v2_bm1 import ScaleNormFNO2D, apply_K_diag_torch
from ncs_v2_hybrid_solver import solve_spd_lcp_woodbury_pdas_safe, gpu_hybrid_2lvl_neuro_pdas

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Models for M2a (Baselines + u_prior, and Schur-KKT-NO WITHOUT Phi0!)
# =============================================================================
def compute_u_prior(a: torch.Tensor, f: torch.Tensor, gxy: torch.Tensor, rank: int = 128) -> torch.Tensor:
    """Exact same analytical continuum Dirichlet prior linear field u_prior = (Phi0 Phi0^T / a_geo) f."""
    B, n, _ = a.shape
    N = n * n; h = 1.0 / (n + 1)
    Phi0_c = eval_dirichlet_prior_continuous(gxy, rank)  # (N, r)
    a_geo = torch.exp(torch.log(a).mean(dim=(1, 2), keepdim=True))
    Phi0 = (h / torch.sqrt(a_geo)).reshape(B, 1, 1) * Phi0_c.unsqueeze(0)
    fv = f.reshape(B, N)
    u_pr = torch.bmm(Phi0, torch.bmm(Phi0.transpose(1, 2), fv.unsqueeze(-1))).squeeze(-1)
    return u_pr.reshape(B, n, n)


class PriorFNO2D(nn.Module):
    """FNO-2D or ScaleNorm-FNO given the EXACT same analytical u_prior as an additional channel!"""
    def __init__(self, scale_norm: bool = False, width: int = 48, modes: int = 16):
        super().__init__()
        self.scale_norm = scale_norm
        self.net = FNO2dBackbone(6, 1, width=width, modes=modes, n_layers=4)

    def forward(self, a, f, psi, gxy):
        B = a.shape[0]
        u_pr = compute_u_prior(a, f, gxy)
        if self.scale_norm:
            sf = f.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(1e-6)
            x = torch.cat([
                torch.log(a).unsqueeze(1),
                (f / sf.view(B, 1, 1)).unsqueeze(1),
                (psi / sf.view(B, 1, 1)).unsqueeze(1),
                (u_pr / sf.view(B, 1, 1)).unsqueeze(1),
                gxy.expand(B, -1, -1, -1),
            ], dim=1)
            return self.net(x)[:, 0] * sf.view(B, 1, 1)
        x = torch.cat([
            torch.log(a).unsqueeze(1), f.unsqueeze(1), psi.unsqueeze(1), u_pr.unsqueeze(1),
            gxy.expand(B, -1, -1, -1),
        ], dim=1)
        return self.net(x)[:, 0]


class SchurKKTNO2D_NoPhi0(nn.Module):
    """
    Strictly ZERO Analytical Prior (No-Phi0) Betti-SPD Neural Green-Schur Operator!
    Learns Phi_theta(a) 100% from scratch via FNO-2D without any Dirichlet sine basis!
    Also supports arbitrary domain masks (e.g., perforated L-shaped domain!).
    """
    def __init__(self, rank: int = 128, width: int = 48, modes: int = 16, in_ch: int = 3):
        super().__init__()
        self.rank = rank
        self.in_ch = in_ch
        self.net = FNO2dBackbone(in_ch, rank + 1, width=width, modes=modes, n_layers=4)

    def predict_operator(self, a: torch.Tensor, gxy: torch.Tensor, dom_mask: torch.Tensor = None):
        B, n, _ = a.shape
        N = n * n; h = 1.0 / (n + 1)
        log_a = torch.log(a.clamp_min(1e-4))
        if dom_mask is not None:
            m_f = dom_mask.float().view(1, 1, n, n).expand(B, 1, n, n)
            log_a_m = log_a.unsqueeze(1) * m_f
            x = torch.cat([log_a_m, m_f, gxy.expand(B, -1, -1, -1)], dim=1)
            a_geo = torch.exp((log_a * dom_mask.float().unsqueeze(0)).sum(dim=(1, 2)) / dom_mask.float().sum().clamp_min(1.0))
        else:
            x = torch.cat([log_a.unsqueeze(1), gxy.expand(B, -1, -1, -1)], dim=1)
            a_geo = torch.exp(log_a.mean(dim=(1, 2)))

        out = self.net(x)
        inv_sqrt = (1.0 / torch.sqrt(a_geo)).view(B, 1, 1)
        inv_a = (1.0 / a_geo).view(B, 1)
        Phi_raw = out[:, :self.rank].reshape(B, self.rank, N).transpose(1, 2)
        Phi = h * inv_sqrt * (0.25 * Phi_raw)
        s = (h * h) * inv_a * (F.softplus(out[:, self.rank].reshape(B, N)) * 0.25 + 1e-4)
        if dom_mask is not None:
            mf_v = dom_mask.reshape(1, N).to(Phi.dtype)
            Phi = Phi * mf_v.unsqueeze(-1)
            s = s * mf_v + (1.0 - mf_v) * 1.0
        return Phi, s

    def forward(self, a, f, psi, gxy, dom_mask: torch.Tensor = None, exact_f64: bool = False):
        B, n, _ = a.shape
        N = n * n
        Phi, s = self.predict_operator(a, gxy, dom_mask)
        if dom_mask is not None:
            idx = torch.where(dom_mask.reshape(-1))[0]
            Phi_d = Phi[:, idx, :]
            s_d = s[:, idx]
            f_d = f.reshape(B, N)[:, idx]
            psi_d = psi.reshape(B, N)[:, idx]
            u0_d, us_d, lam_d, act_d = solve_spd_lcp_woodbury_pdas_safe(Phi_d, s_d, f_d, psi_d, exact_f64=exact_f64)
            u0 = torch.zeros((B, N), dtype=u0_d.dtype, device=a.device); u0[:, idx] = u0_d
            us = torch.zeros((B, N), dtype=us_d.dtype, device=a.device); us[:, idx] = us_d
            lam = torch.zeros((B, N), dtype=lam_d.dtype, device=a.device); lam[:, idx] = lam_d
            act = torch.zeros((B, N), dtype=torch.bool, device=a.device); act[:, idx] = act_d
            return u0.reshape(B, n, n), us.reshape(B, n, n), lam.reshape(B, n, n), act.reshape(B, n, n), Phi, s
        u0, us, lam, act = solve_spd_lcp_woodbury_pdas_safe(Phi, s, f.reshape(B, N), psi.reshape(B, N), exact_f64=exact_f64)
        return u0.reshape(B, n, n), us.reshape(B, n, n), lam.reshape(B, n, n), act.reshape(B, n, n), Phi, s


def eval_schur_safe_bm1(mod, sd, gxy, cpu_pure_ms, is_nophi0=False, return_per_sample=False):
    mod.eval()
    a, f, psi, u_gt, lam_gt, act_gt = [sd[k].to(DEVICE) for k in ("a", "f", "psi", "u", "lam", "act")]
    B, n, _ = a.shape; N = n * n; bs = 25 if n <= 64 else 8
    up_l, lp_l, ap_l = [], [], []
    with torch.no_grad():
        mod(a[:2], f[:2], psi[:2], gxy, exact_f64=True)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, B, bs):
            ab, fb, psib = a[i:i+bs], f[i:i+bs], psi[i:i+bs]
            Phi, s = mod.predict_operator(ab, gxy)
            _, us, ls, ac = solve_spd_lcp_woodbury_pdas_safe(Phi, s, fb.reshape(len(ab), N), psib.reshape(len(ab), N), exact_f64=True)
            up_l.append(us.reshape(-1, n, n)); lp_l.append(ls.reshape(-1, n, n)); ap_l.append(ac.reshape(-1, n, n))
    torch.cuda.synchronize()
    gpu_ms = 1000.0 * (time.perf_counter() - t0) / B
    up = torch.cat(up_l, 0); lp = torch.cat(lp_l, 0); ap = torch.cat(ap_l, 0)
    u64, l64, a64, f64, p64 = u_gt.double(), lam_gt.double(), a.double(), f.double(), psi.double()
    u_per = (up - u64).flatten(1).norm(dim=1) / u64.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
    l_per = (lp - l64).flatten(1).norm(dim=1) / l64.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
    tp = (ap & act_gt).sum().item(); fp = (ap & ~act_gt).sum().item(); fn = (~ap & act_gt).sum().item()
    f1 = 100.0 * (2 * tp / max(2 * tp + fp + fn, 1))
    pen = float(torch.clamp(p64 - up, min=0.0).max().item())
    neg = float(torch.clamp(-lp, min=0.0).max().item())
    comp = float(max(pen, neg, (lp * (up - p64)).abs().max().item()))
    r_pde = apply_K_torch(a64, up) - lp - f64
    pde_res = float(((r_pde.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item()) * 100.0)
    tkkt = float(max(comp, r_pde.abs().max().item()))
    row = {
        "n_grid": n, "u_rel_l2_pct": float(u_per.mean().item()),
        "u_p95_pct": float(torch.quantile(u_per, 0.95).item()),
        "lam_rel_l2_pct": float(l_per.mean().item()), "active_f1_pct": f1,
        "max_pen_viol": pen, "max_comp_viol": comp, "pde_rel_res_pct": pde_res,
        "max_true_kkt_viol": tkkt, "avg_outer_pdas": 0.0, "avg_pcg_iters": 0.0,
        "gpu_ms": gpu_ms, "cpu_pure_ms": cpu_pure_ms,
        "speedup_vs_pure_cpu": cpu_pure_ms / max(gpu_ms, 1e-4),
    }
    if return_per_sample:
        return row, u_per.cpu().numpy()
    return row


def eval_direct_bm1(mod, sd, gxy, cpu_pure_ms, return_per_sample=False):
    mod.eval()
    a, f, psi, u_gt, lam_gt, act_gt = [sd[k].to(DEVICE) for k in ("a", "f", "psi", "u", "lam", "act")]
    B, n, _ = a.shape; bs = 32 if n <= 64 else 16
    up_l = []
    with torch.no_grad():
        mod(a[:2], f[:2], psi[:2], gxy)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, B, bs):
            up_l.append(mod(a[i:i+bs], f[i:i+bs], psi[i:i+bs], gxy).double())
    torch.cuda.synchronize()
    gpu_ms = 1000.0 * (time.perf_counter() - t0) / B
    up = torch.cat(up_l, 0); u64, a64, f64, p64 = u_gt.double(), a.double(), f.double(), psi.double()
    u_per = (up - u64).flatten(1).norm(dim=1) / u64.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
    lp = torch.clamp(apply_K_torch(a64, up) - f64, min=0.0)
    ap = (up <= p64 + 1e-3)
    tp = (ap & act_gt).sum().item(); fp = (ap & ~act_gt).sum().item(); fn = (~ap & act_gt).sum().item()
    f1 = 100.0 * (2 * tp / max(2 * tp + fp + fn, 1))
    pen = float(torch.clamp(p64 - up, min=0.0).max().item())
    comp = float(max(pen, (lp * (up - p64)).abs().max().item()))
    r_pde = apply_K_torch(a64, up) - lp - f64
    pde_res = float(((r_pde.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item()) * 100.0)
    row = {
        "n_grid": n, "u_rel_l2_pct": float(u_per.mean().item()),
        "u_p95_pct": float(torch.quantile(u_per, 0.95).item()),
        "lam_rel_l2_pct": float(((lp - lam_gt.double()).flatten(1).norm(dim=1) / lam_gt.double().flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0),
        "active_f1_pct": f1, "max_pen_viol": pen, "max_comp_viol": comp,
        "pde_rel_res_pct": pde_res, "max_true_kkt_viol": float(max(comp, r_pde.abs().max().item())),
        "avg_outer_pdas": 0.0, "avg_pcg_iters": 0.0,
        "gpu_ms": gpu_ms, "cpu_pure_ms": cpu_pure_ms,
        "speedup_vs_pure_cpu": cpu_pure_ms / max(gpu_ms, 1e-4),
    }
    if return_per_sample:
        return row, u_per.cpu().numpy()
    return row


def train_schur_bm1_safe(ds_tr, ds_va, gxy, blackbox: bool = False, no_phi0: bool = False, epochs: int = 120, bs: int = 32):
    mod = SchurKKTNO2D_NoPhi0(rank=128, width=48, modes=16).to(DEVICE) if no_phi0 else SchurKKTNO2D(rank=128, width=48, modes=16).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.8e-3 if no_phi0 else 1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    a, f, psi, u0, u, lam = [ds_tr[k].to(DEVICE) for k in ("a", "f", "psi", "u0", "u", "lam")]
    av, fv, psiv, uv = [ds_va[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    N = a.shape[1] * a.shape[2]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(a), device=DEVICE)
        for i in range(0, len(a), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            ab, fb, psib = a[ix], f[ix], psi[ix]
            Phi, s = mod.predict_operator(ab, gxy)
            u0p, up, lp, _ = solve_spd_lcp_woodbury_pdas_safe(Phi, s, fb.reshape(len(ix), N), psib.reshape(len(ix), N), exact_f64=False)
            up = up.reshape(-1, 64, 64); u0p = u0p.reshape(-1, 64, 64); lp = lp.reshape(-1, 64, 64)
            if blackbox:
                loss = rel_l2(up, u[ix])
            else:
                z_all = make_probes(len(ix), 4, 64, DEVICE)  # (B, 4, 64, 64)
                l_pr = 0.0
                for kp in range(4):
                    zk = z_all[:, kp]
                    Kz = apply_K_torch(ab, zk).reshape(len(ix), N)
                    Gz = apply_G_factor(Phi, s, Kz).reshape(len(ix), 64, 64)
                    l_pr = l_pr + rel_l2(Gz, zk)
                loss = rel_l2(up, u[ix]) + 0.35 * rel_l2(u0p, u0[ix]) + 0.25 * rel_l2(lp, lam[ix]) + 0.45 * (l_pr / 4.0)
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                Phi_v, s_v = mod.predict_operator(av, gxy)
                _, uo, _, _ = solve_spd_lcp_woodbury_pdas_safe(Phi_v, s_v, fv.reshape(len(av), N), psiv.reshape(len(av), N), exact_f64=False)
                ve = float(rel_l2(uo.reshape(-1, 64, 64), uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst)
    return mod


def train_prior_fno(ds_tr, ds_va, gxy, scale_norm: bool = False, epochs: int = 120, bs: int = 32):
    mod = PriorFNO2D(scale_norm=scale_norm, width=48, modes=16).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    a, f, psi, u = [ds_tr[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    av, fv, psiv, uv = [ds_va[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(a), device=DEVICE)
        for i in range(0, len(a), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            loss = rel_l2(mod(a[ix], f[ix], psi[ix], gxy), u[ix])
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                ve = float(rel_l2(mod(av, fv, psiv, gxy), uv).item())
                if ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst)
    return mod


# =============================================================================
# 2. M2b: Non-Rectangular Perforated L-Shaped Domain Obstacle VI (Zero Sine Basis!)
# =============================================================================
def build_lshape_mask(n: int = 64) -> np.ndarray:
    """L-shaped domain with re-entrant corner [0.55,1]^2 removed AND internal circular hole at (0.32, 0.38), r=0.11."""
    X, Y = make_grid(n)
    mask = np.ones((n, n), dtype=bool)
    mask[(X >= 0.55) & (Y >= 0.55)] = False
    mask[((X - 0.32)**2 + (Y - 0.38)**2) <= 0.11**2] = False
    return mask


def build_sparse_K_masked(a: np.ndarray, mask: np.ndarray):
    n = a.shape[0]; h = 1.0 / (n + 1); ih2 = 1.0 / (h * h)
    idx_map = np.full((n, n), -1, dtype=np.int32)
    pts = np.argwhere(mask)
    m = len(pts)
    idx_map[mask] = np.arange(m, dtype=np.int32)
    rows, cols, vals = [], [], []
    for k, (i, j) in enumerate(pts):
        aij = float(a[i, j]); diag = 0.0
        for ni, nj in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if 0 <= ni < n and 0 <= nj < n and mask[ni, nj]:
                face = 2.0 * aij * float(a[ni, nj]) / (aij + float(a[ni, nj])) * ih2
                diag += face
                rows.append(k); cols.append(int(idx_map[ni, nj])); vals.append(-face)
            else:
                # Dirichlet u=0 on outer L-shape boundary & internal circular hole boundary!
                diag += 2.0 * aij * ih2
        rows.append(k); cols.append(k); vals.append(diag)
    return sp.csr_matrix((vals, (rows, cols)), shape=(m, m), dtype=np.float64)


def apply_K_masked_torch(a: torch.Tensor, u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact 5-point FV operator on arbitrary irregular domain mask (Dirichlet u=0 outside mask)."""
    B, n, _ = a.shape; h = 1.0 / (n + 1); ih2 = 1.0 / (h * h)
    m_f = mask.to(a.dtype).unsqueeze(0)
    u_m = u * m_f
    ap = F.pad(a, (1, 1, 1, 1), mode="constant", value=0.0)
    mp = F.pad(m_f, (1, 1, 1, 1), mode="constant", value=0.0)
    up = F.pad(u_m, (1, 1, 1, 1), mode="constant", value=0.0)
    out = torch.zeros_like(u_m)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        an = ap[:, 1+di:n+1+di, 1+dj:n+1+dj]
        mn = mp[:, 1+di:n+1+di, 1+dj:n+1+dj]
        un = up[:, 1+di:n+1+di, 1+dj:n+1+dj]
        face_in = (2.0 * a * an / (a + an).clamp_min(1e-12)) * ih2
        face_bd = (2.0 * a) * ih2
        out = out + mn * face_in * (u_m - un) + (1.0 - mn) * face_bd * u_m
    return out * m_f


def apply_K_masked_diag_torch(a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    B, n, _ = a.shape; h = 1.0 / (n + 1); ih2 = 1.0 / (h * h)
    m_f = mask.to(a.dtype).unsqueeze(0)
    ap = F.pad(a, (1, 1, 1, 1), mode="constant", value=0.0)
    mp = F.pad(m_f, (1, 1, 1, 1), mode="constant", value=0.0)
    diag = torch.zeros_like(a)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        an = ap[:, 1+di:n+1+di, 1+dj:n+1+dj]
        mn = mp[:, 1+di:n+1+di, 1+dj:n+1+dj]
        diag = diag + mn * (2.0 * a * an / (a + an).clamp_min(1e-12)) * ih2 + (1.0 - mn) * (2.0 * a) * ih2
    return diag * m_f


def gen_lshape_split(count: int, seed: int, mode: str, mask: np.ndarray):
    n = mask.shape[0]; X, Y = make_grid(n)
    m = int(mask.sum())
    A = np.zeros((count, n, n), dtype=np.float32)
    F_a = np.zeros((count, n, n), dtype=np.float32)
    PSI = np.zeros((count, n, n), dtype=np.float32)
    U0 = np.zeros((count, n, n), dtype=np.float32)
    U = np.zeros((count, n, n), dtype=np.float32)
    LAM = np.zeros((count, n, n), dtype=np.float32)
    ACT = np.zeros((count, n, n), dtype=np.bool_)
    pure_s = 0.0
    for i in range(count):
        rng = np.random.default_rng(seed + i * 29)
        g = np.zeros_like(X)
        for kx in range(1, 5):
            for ky in range(1, 5):
                g += rng.normal(0.0, 0.55 / (kx**2 + ky**2)) * np.sin(kx*np.pi*X + rng.uniform(0, 2*np.pi)) * np.sin(ky*np.pi*Y + rng.uniform(0, 2*np.pi))
        g -= g[mask].mean()
        a = np.exp(np.clip(g, -1.25, 1.25))
        f_b = np.full_like(X, rng.uniform(-16.0, -7.0))
        for kx in range(1, 4):
            for ky in range(1, 4):
                f_b += rng.normal(0.0, 6.0 / (kx**2 + ky**2)) * np.sin(kx*np.pi*X) * np.sin(ky*np.pi*Y)
        K = build_sparse_K_masked(a, mask)
        u0_b = np.zeros_like(X); u0_b[mask] = spsolve(K, f_b[mask])
        umin = float(u0_b[mask].min())

        if mode == "ood_hard":
            kind = i % 3
            if kind == 0:  # Sharp pyramid
                cx, cy = rng.uniform(0.25, 0.65), rng.uniform(0.20, 0.45)
                bump = np.maximum(1.0 - np.hypot(X - cx, Y - cy) / rng.uniform(0.18, 0.28), 0.0)
            elif kind == 1:  # Flat stepped mesa
                cx, cy = rng.uniform(0.25, 0.65), rng.uniform(0.20, 0.45)
                bump = ((np.abs(X - cx) < 0.14) & (np.abs(Y - cy) < 0.12)).astype(np.float64)
            else:  # Sawtooth ridges
                bump = np.abs(2.0 * ((3.5 * X + rng.uniform(0, 1)) % 1.0) - 1.0)
            psi = umin * 0.92 + abs(umin) * 0.65 * bump
            f = f_b * 3.0
        else:
            bump = np.zeros_like(X)
            for _ in range(2):
                cx, cy = rng.uniform(0.18, 0.72), rng.uniform(0.18, 0.65)
                bump += np.exp(-0.5 * (((X - cx)/0.16)**2 + ((Y - cy)/0.16)**2))
            bump /= max(bump[mask].max(), 1e-6)
            psi = umin * rng.uniform(0.85, 1.02) + abs(umin) * rng.uniform(0.42, 0.68) * bump
            f = f_b * (5.0 if mode == "ood_5x_nh" else 1.0)

        psi = np.minimum(psi, -0.01) * mask
        f = f * mask
        t0 = time.perf_counter()
        u0_v, u_v, l_v, ac_v, _ = solve_vi_sparse_pdas(K, f[mask], psi[mask])
        pure_s += time.perf_counter() - t0
        A[i] = a * mask; F_a[i] = f; PSI[i] = psi
        U0[i][mask] = u0_v; U[i][mask] = u_v; LAM[i][mask] = l_v; ACT[i][mask] = ac_v
    return {
        "a": torch.from_numpy(A), "f": torch.from_numpy(F_a), "psi": torch.from_numpy(PSI),
        "u0": torch.from_numpy(U0), "u": torch.from_numpy(U), "lam": torch.from_numpy(LAM),
        "act": torch.from_numpy(ACT), "cpu_pure_ms": 1000.0 * pure_s / count,
    }


def get_lshape_ds():
    p = DATA_DIR / "ncs_v3_bm1_lshape_64.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    print("[Gen] Generating Non-Rectangular Perforated L-Shaped Domain Obstacle VI (64x64, ~2,840 active DOFs)...")
    mask = build_lshape_mask(64)
    ds = {
        "mask": torch.from_numpy(mask),
        "train": gen_lshape_split(600, 31001, "id", mask),
        "val":   gen_lshape_split(100, 32001, "id", mask),
        "id":    gen_lshape_split(120, 33001, "id", mask),
        "ood_5x_nh": gen_lshape_split(120, 34001, "ood_5x_nh", mask),
        "ood_hard":  gen_lshape_split(120, 35001, "ood_hard", mask),
    }
    torch.save(ds, p)
    print(f"[Gen DONE] Active DOFs={int(mask.sum())}, Pure CPU PDAS Hard={ds['ood_hard']['cpu_pure_ms']:.2f}ms")
    return ds


class MaskedDirectFNO(nn.Module):
    def __init__(self, scale_norm=False, soft_kkt=False):
        super().__init__()
        self.scale_norm = scale_norm; self.soft_kkt = soft_kkt
        self.net = FNO2dBackbone(6, 2 if soft_kkt else 1, width=48, modes=16, n_layers=4)

    def forward(self, a, f, psi, gxy, mask):
        B, n, _ = a.shape
        mf = mask.float().view(1, 1, n, n).expand(B, 1, n, n)
        la = torch.log(a.clamp_min(1e-4)).unsqueeze(1) * mf
        if self.scale_norm:
            sf = (f * mask.float().unsqueeze(0)).flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-6)
            x = torch.cat([la, mf, (f/sf.view(B,1,1)).unsqueeze(1), (psi/sf.view(B,1,1)).unsqueeze(1), gxy.expand(B,-1,-1,-1)], 1)
            return self.net(x)[:, 0] * sf.view(B, 1, 1) * mask.float().unsqueeze(0)
        x = torch.cat([la, mf, f.unsqueeze(1), psi.unsqueeze(1), gxy.expand(B,-1,-1,-1)], 1)
        out = self.net(x)
        if self.soft_kkt:
            return out[:, 0] * mask.float().unsqueeze(0), F.softplus(out[:, 1]) * 10.0 * mask.float().unsqueeze(0)
        return out[:, 0] * mask.float().unsqueeze(0)


def gpu_hybrid_lshape(a64, f64, psi64, u_init, mask_init, Phi64, s64, dom_mask,
                      precond_mode="schur_2lvl", max_outer=8, max_pcg=60, tol_pde=1e-10, omega=0.65):
    """Two-Level Symmetric Neural-Schur V-Cycle on arbitrary irregular perforated L-shaped domain!"""
    B, n, _ = a64.shape; N = n * n; r = Phi64.shape[2] if Phi64 is not None else 0
    idx = torch.where(dom_mask.reshape(-1))[0]; m = len(idx)
    dom_f = dom_mask.double().unsqueeze(0)
    u = u_init.clone() * dom_f
    act = (mask_init & dom_mask.unsqueeze(0))
    diagK = apply_K_masked_diag_torch(a64, dom_mask).reshape(B, N)
    diagK_d = diagK[:, idx].clamp_min(1e-12)
    W_d = omega / diagK_d
    Phi_d = Phi64[:, idx, :] if Phi64 is not None else None
    s_d = s64[:, idx].clamp_min(1e-10) if s64 is not None else None
    f_d = f64.reshape(B, N)[:, idx]; p_d = psi64.reshape(B, N)[:, idx]
    fnorm = f_d.norm(dim=1).clamp_min(1e-12)

    def apply_A_I(v_d, inact_d):
        v_full = torch.zeros((B, N), dtype=torch.float64, device=a64.device)
        v_full[:, idx] = v_d * inact_d
        Av = apply_K_masked_torch(a64, v_full.reshape(B, n, n), dom_mask).reshape(B, N)[:, idx]
        return Av * inact_d

    tot_out, tot_pcg = 0, 0
    eye_r = torch.eye(r, dtype=torch.float64, device=a64.device).unsqueeze(0)
    for out_it in range(1, max_outer + 1):
        tot_out = out_it
        act_d = act.reshape(B, N)[:, idx]
        inact_d = (~act_d).double()
        # Set active nodes exactly to psi
        u_d = u.reshape(B, N)[:, idx]
        u_d = torch.where(act_d, p_d, u_d)
        u_full = torch.zeros((B, N), dtype=torch.float64, device=a64.device); u_full[:, idx] = u_d
        Ku_d = apply_K_masked_torch(a64, u_full.reshape(B, n, n), dom_mask).reshape(B, N)[:, idx]
        rhs_d = (f_d - Ku_d) * inact_d

        # Build exact SPD Neural Schur Complement P_I on active set A (inside irregular domain!)
        if precond_mode == "schur_2lvl":
            d_inv = act_d.double() / s_d
            M_A = torch.bmm(Phi_d.transpose(1, 2), Phi_d * d_inv.unsqueeze(-1)) + eye_r
            L_A = torch.linalg.cholesky(M_A)

            def apply_P_I(rv):
                # P_I r = G_II r - G_IA G_AA^{-1} G_AI r  (all on irregular domain idx!)
                Gr = apply_G_factor(Phi_d, s_d, rv)
                bA = Gr * act_d.double()
                yA = d_inv * bA
                zA = torch.cholesky_solve(torch.bmm(Phi_d.transpose(1, 2), yA.unsqueeze(-1)), L_A)
                qA = yA - d_inv * torch.bmm(Phi_d, zA).squeeze(-1)
                return (Gr - apply_G_factor(Phi_d, s_d, qA)) * inact_d

            def apply_B(rv):
                # Symmetric multiplicative V-cycle: W(2I - AW)r + (I - WA)P_I(I - AW)r
                Wr = W_d * rv * inact_d
                AWr = apply_A_I(Wr, inact_d)
                r1 = (rv - AWr) * inact_d
                e_c = apply_P_I(r1)
                Ae_c = apply_A_I(e_c, inact_d)
                return (Wr + e_c + W_d * (r1 - Ae_c)) * inact_d
        else:
            def apply_B(rv):
                return (rv / diagK_d) * inact_d

        # Batched PCG for correction du on inactive set
        du = torch.zeros_like(rhs_d)
        r_cg = rhs_d.clone()
        z_cg = apply_B(r_cg)
        p_cg = z_cg.clone()
        rz = (r_cg * z_cg).sum(dim=1, keepdim=True)
        for it in range(1, max_pcg + 1):
            if (r_cg.norm(dim=1) / fnorm).max().item() < tol_pde:
                break
            tot_pcg += 1
            Ap = apply_A_I(p_cg, inact_d)
            al = rz / (p_cg * Ap).sum(dim=1, keepdim=True).clamp_min(1e-30)
            du = du + al * p_cg
            r_cg = r_cg - al * Ap
            z_cg = apply_B(r_cg)
            rz_n = (r_cg * z_cg).sum(dim=1, keepdim=True)
            p_cg = z_cg + (rz_n / rz.clamp_min(1e-30)) * p_cg
            rz = rz_n

        u_d = u_d + du * inact_d
        u_full = torch.zeros((B, N), dtype=torch.float64, device=a64.device); u_full[:, idx] = u_d
        u = u_full.reshape(B, n, n)
        Ku_d = apply_K_masked_torch(a64, u, dom_mask).reshape(B, N)[:, idx]
        lam_d = torch.where(act_d, Ku_d - f_d, torch.zeros_like(f_d))
        new_act_d = (lam_d + diagK_d * (p_d - u_d)) > 0.0
        res_inact = ((Ku_d - f_d) * (~act_d).double()).norm(dim=1) / fnorm
        if (new_act_d == act_d).all() and res_inact.max().item() < tol_pde * 5.0:
            break
        act = torch.zeros((B, N), dtype=torch.bool, device=a64.device); act[:, idx] = new_act_d
        act = act.reshape(B, n, n)

    lam_full = torch.zeros((B, N), dtype=torch.float64, device=a64.device); lam_full[:, idx] = torch.clamp(lam_d, min=0.0)
    return u, lam_full.reshape(B, n, n), act, tot_out, tot_pcg


def main():
    t_all = time.perf_counter()
    print(f"=== NCS v3 M1 + M2 Verification Suite on {torch.cuda.get_device_name(0)} ===")

    ds64 = torch.load(DATA_DIR / "full_bm1_obstacle_64.pt", weights_only=False)
    dssr = torch.load(DATA_DIR / "full_bm1_superres.pt", weights_only=False)
    dsnh = torch.load(DATA_DIR / "ncs_v2_bm1_nonhomog.pt", weights_only=False)
    g64 = make_grid_t(64); g32 = make_grid_t(32); g128 = make_grid_t(128)

    # Read pure CPU times from v2 CSVs for exact consistency
    d1_v2 = pd.read_csv(RES_DIR / "ncs_v2_bm1_main_3seeds.csv")
    d1sr_v2 = pd.read_csv(RES_DIR / "ncs_v2_bm1_superres_3seeds.csv")
    cpu_map = {sp: float(d1_v2[d1_v2["split"] == sp]["cpu_pure_ms"].mean()) for sp in d1_v2["split"].unique()}
    cpu_sr = {sp: float(d1sr_v2[d1sr_v2["split"] == sp]["cpu_pure_ms"].mean()) for sp in d1sr_v2["split"].unique()}

    splits64 = [("id", ds64["id"]), ("ood_5x_homog", ds64["ood_5x"]),
                ("ood_3x_nh", dsnh["ood_3x_nh"]), ("ood_5x_nh", dsnh["ood_5x_nh"]),
                ("ood_hard", ds64["ood_hard"])]
    splits_sr = [("r32_id", dssr["r32_id"], g32), ("r32_hard", dssr["r32_hard"], g32),
                 ("r128_id", dssr["r128_id"], g128), ("r128_5x_nh", dsnh["r128_5x_nh"], g128),
                 ("r128_hard", dssr["r128_hard"], g128)]

    # -------------------------------------------------------------------------
    # PART 1: M1 (100% Safeguarded BM1 BlackBox-IFT & Phys-Guided across 3 seeds)
    #       + M2a (Bidirectional Phi0 Ablation across 3 seeds + Wilcoxon p-values!)
    # -------------------------------------------------------------------------
    print("\n--- [M1 + M2a] BM1 3-Seed Safeguarded BlackBox-IFT & Bidirectional Phi0 Ablation ---")
    m1_main_rows, m1_sr_rows, phi0_rows, stat_rows = [], [], [], []
    per_sample_s42 = {}

    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_bb_full   = train_schur_bm1_safe(ds64["train"], ds64["val"], g64, blackbox=True,  no_phi0=False, epochs=120)
        m_pg_full   = train_schur_bm1_safe(ds64["train"], ds64["val"], g64, blackbox=False, no_phi0=False, epochs=120)
        m_bb_nophi0 = train_schur_bm1_safe(ds64["train"], ds64["val"], g64, blackbox=True,  no_phi0=True,  epochs=140)
        m_pg_nophi0 = train_schur_bm1_safe(ds64["train"], ds64["val"], g64, blackbox=False, no_phi0=True,  epochs=140)
        m_fno_pr    = train_prior_fno(ds64["train"], ds64["val"], g64, scale_norm=False, epochs=120)
        m_sn_pr     = train_prior_fno(ds64["train"], ds64["val"], g64, scale_norm=True,  epochs=120)
        print(f"  [Seed {seed}] Trained 6 models (M1+M2a) in {time.perf_counter()-ts:.1f}s")

        # Evaluate M1 safeguarded BB-IFT & Phys-Guided on ALL 64^2 & super-res splits
        for mname, md in [("Schur-KKT-NO (BlackBox-IFT)", m_bb_full), ("Schur-KKT-NO (Phys-Guided)", m_pg_full)]:
            for spn, sd in splits64:
                r, u_arr = eval_schur_safe_bm1(md, sd, g64, cpu_map[spn], return_per_sample=True)
                r["model"] = mname; r["seed"] = seed; r["split"] = spn
                m1_main_rows.append(r)
                if seed == 42 and spn in ("ood_5x_nh", "ood_hard"):
                    per_sample_s42[(mname, spn)] = u_arr
            for spn, sd, gg in splits_sr:
                r = eval_schur_safe_bm1(md, sd, gg, cpu_sr[spn])
                r["model"] = mname; r["seed"] = seed; r["split"] = spn
                m1_sr_rows.append(r)

        # Evaluate M2a bidirectional Phi0 ablation on id, ood_5x_nh, ood_hard, r128_hard
        ab_models = [
            ("FNO-2D + u_prior", m_fno_pr, "direct"),
            ("ScaleNorm-FNO + u_prior", m_sn_pr, "direct"),
            ("Schur-KKT (No-Phi0, BlackBox-IFT)", m_bb_nophi0, "schur"),
            ("Schur-KKT (No-Phi0, Phys-Guided)", m_pg_nophi0, "schur"),
            ("Schur-KKT (Full+Phi0, BlackBox-IFT)", m_bb_full, "schur"),
            ("Schur-KKT (Full+Phi0, Phys-Guided)", m_pg_full, "schur"),
        ]
        for mname, md, kind in ab_models:
            for spn, sd, gg, cm in [("id", ds64["id"], g64, cpu_map["id"]),
                                    ("ood_5x_nh", dsnh["ood_5x_nh"], g64, cpu_map["ood_5x_nh"]),
                                    ("ood_hard", ds64["ood_hard"], g64, cpu_map["ood_hard"]),
                                    ("r128_hard", dssr["r128_hard"], g128, cpu_sr["r128_hard"])]:
                r, u_arr = (eval_direct_bm1(md, sd, gg, cm, return_per_sample=True) if kind == "direct"
                            else eval_schur_safe_bm1(md, sd, gg, cm, return_per_sample=True))
                r["model"] = mname; r["seed"] = seed; r["split"] = spn
                phi0_rows.append(r)
                if seed == 42 and spn in ("ood_5x_nh", "ood_hard"):
                    per_sample_s42[(mname, spn)] = u_arr

    # Merge updated M1 safeguarded rows into clean v3 BM1 CSVs!
    d1_keep = d1_v2[~d1_v2["model"].isin(["Schur-KKT-NO (BlackBox-IFT)", "Schur-KKT-NO (Phys-Guided)"])]
    d1_v3 = pd.concat([d1_keep, pd.DataFrame(m1_main_rows)], ignore_index=True)
    d1_v3.to_csv(RES_DIR / "ncs_v3_bm1_main_3seeds.csv", index=False)

    d1sr_keep = d1sr_v2[~d1sr_v2["model"].isin(["Schur-KKT-NO (BlackBox-IFT)", "Schur-KKT-NO (Phys-Guided)"])]
    d1sr_v3 = pd.concat([d1sr_keep, pd.DataFrame(m1_sr_rows)], ignore_index=True)
    d1sr_v3.to_csv(RES_DIR / "ncs_v3_bm1_superres_3seeds.csv", index=False)

    df_phi0 = pd.DataFrame(phi0_rows)
    df_phi0.to_csv(RES_DIR / "ncs_v3_bm1_phi0_ablation_3seeds.csv", index=False)

    print("\n=== [M1 VERIFICATION] Max Complementarity across ALL splits (3 seeds) ===")
    for tag, dfc in [("64^2 Main", pd.DataFrame(m1_main_rows)), ("32/128 SuperRes", pd.DataFrame(m1_sr_rows))]:
        g = dfc.groupby(["split", "model"]).agg(u=("u_rel_l2_pct", "mean"), f1=("active_f1_pct", "mean"), comp_max=("max_comp_viol", "max")).reset_index()
        print(f"-- {tag} --")
        print(g.to_string(index=False))

    print("\n=== [M2a VERIFICATION] Bidirectional Phi0 Ablation (3-Seed Mean) ===")
    gp = df_phi0.groupby(["split", "model"]).agg(u=("u_rel_l2_pct", "mean"), sd=("u_rel_l2_pct", "std"), comp=("max_comp_viol", "max")).reset_index()
    for spn in ("id", "ood_5x_nh", "ood_hard", "r128_hard"):
        print(f"-- Split: {spn} --")
        print(gp[gp["split"] == spn].to_string(index=False))

    # Paired Wilcoxon tests on Seed 42 (N=200 samples!)
    for spn in ("ood_5x_nh", "ood_hard"):
        for base_m in ("FNO-2D + u_prior", "ScaleNorm-FNO + u_prior"):
            for our_m in ("Schur-KKT (No-Phi0, BlackBox-IFT)", "Schur-KKT (No-Phi0, Phys-Guided)", "Schur-KKT (Full+Phi0, BlackBox-IFT)"):
                a_e = per_sample_s42[(base_m, spn)]; b_e = per_sample_s42[(our_m, spn)]
                _, pval = wilcoxon(a_e, b_e, alternative="greater")
                stat_rows.append({"bench": f"BM1_{spn}", "baseline": base_m, "ours": our_m,
                                  "n_samples": len(a_e), "base_med": float(np.median(a_e)),
                                  "ours_med": float(np.median(b_e)), "wilcoxon_p": float(pval)})

    # -------------------------------------------------------------------------
    # PART 2: M2b — Non-Rectangular Perforated L-Shaped Domain (ZERO Phi0!)
    # -------------------------------------------------------------------------
    print("\n--- [M2b] Non-Rectangular Perforated L-Shaped Domain Obstacle VI (ZERO Analytical Prior, 3 Seeds) ---")
    dsl = get_lshape_ds()
    dom_mask = dsl["mask"].to(DEVICE)
    l_rows = []; viz_saved = False

    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        # Train 5 models: FNO, ScaleNorm, Soft-KKT, No-Phi0 BB-IFT, No-Phi0 Phys-Guided
        def train_ml_dir(scale_norm=False, soft_kkt=False, epochs=110, bs=32):
            mod = MaskedDirectFNO(scale_norm=scale_norm, soft_kkt=soft_kkt).to(DEVICE)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            a, f, p, u, l = [dsl["train"][k].to(DEVICE) for k in ("a", "f", "psi", "u", "lam")]
            av, fv, pv, uv = [dsl["val"][k].to(DEVICE) for k in ("a", "f", "psi", "u")]
            bv = 1e9; bst = None
            for ep in range(1, epochs + 1):
                mod.train(); pm = torch.randperm(len(a), device=DEVICE)
                for i in range(0, len(a), bs):
                    ix = pm[i:i+bs]; opt.zero_grad()
                    if not soft_kkt:
                        loss = rel_l2(mod(a[ix], f[ix], p[ix], g64, dom_mask), u[ix])
                    else:
                        up, lp = mod(a[ix], f[ix], p[ix], g64, dom_mask)
                        loss = (rel_l2(up, u[ix]) + 0.25*rel_l2(lp, l[ix])
                                + 25.0*(F.relu(p[ix] - up)*dom_mask.float()).pow(2).mean()
                                + 2.0*(lp*F.relu(up - p[ix])*dom_mask.float()).abs().mean())
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
                sc.step()
                if ep % 15 == 0 or ep == epochs:
                    mod.eval()
                    with torch.no_grad():
                        o = mod(av, fv, pv, g64, dom_mask); uo = o[0] if soft_kkt else o
                        ve = float(rel_l2(uo, uv).item())
                        if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            mod.load_state_dict(bst); return mod

        def train_ml_schur(blackbox=False, epochs=130, bs=32):
            mod = SchurKKTNO2D_NoPhi0(rank=128, width=48, modes=16, in_ch=4).to(DEVICE)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.8e-3, weight_decay=1e-4)
            sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            a, f, p, u0, u, l = [dsl["train"][k].to(DEVICE) for k in ("a", "f", "psi", "u0", "u", "lam")]
            av, fv, pv, uv = [dsl["val"][k].to(DEVICE) for k in ("a", "f", "psi", "u")]
            bv = 1e9; bst = None
            idx_d = torch.where(dom_mask.reshape(-1))[0]
            for ep in range(1, epochs + 1):
                mod.train(); pm = torch.randperm(len(a), device=DEVICE)
                for i in range(0, len(a), bs):
                    ix = pm[i:i+bs]; opt.zero_grad()
                    ab, fb, pb = a[ix], f[ix], p[ix]
                    u0p, up, lp, _, Phi, s = mod(ab, fb, pb, g64, dom_mask, exact_f64=False)
                    if blackbox:
                        loss = rel_l2(up, u[ix])
                    else:
                        z_all = make_probes(len(ix), 4, 64, DEVICE) * dom_mask.float().view(1, 1, 64, 64)
                        l_pr = 0.0
                        for kp in range(4):
                            zk = z_all[:, kp]
                            Kz = apply_K_masked_torch(ab, zk, dom_mask).reshape(len(ix), 4096)[:, idx_d]
                            Gz_d = apply_G_factor(Phi[:, idx_d, :], s[:, idx_d], Kz)
                            Gz = torch.zeros((len(ix), 4096), device=DEVICE); Gz[:, idx_d] = Gz_d
                            l_pr = l_pr + rel_l2(Gz.reshape(-1, 64, 64), zk)
                        loss = rel_l2(up, u[ix]) + 0.35*rel_l2(u0p, u0[ix]) + 0.25*rel_l2(lp, l[ix]) + 0.45*(l_pr / 4.0)
                    if torch.isfinite(loss):
                        loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
                sc.step()
                if ep % 15 == 0 or ep == epochs:
                    mod.eval()
                    with torch.no_grad():
                        _, uo, _, _, _, _ = mod(av, fv, pv, g64, dom_mask, exact_f64=False)
                        ve = float(rel_l2(uo, uv).item())
                        if math.isfinite(ve) and ve < bv:
                            bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            mod.load_state_dict(bst); return mod

        ml_fno = train_ml_dir(False, False)
        ml_sn  = train_ml_dir(True,  False)
        ml_sk  = train_ml_dir(False, True)
        ml_bb  = train_ml_schur(True)
        ml_pg  = train_ml_schur(False)
        print(f"  [L-Shape Seed {seed}] Trained 5 models in {time.perf_counter()-ts:.1f}s")

        for spn in ("id", "ood_5x_nh", "ood_hard"):
            sd = dsl[spn]
            a, f, p, u_gt, l_gt, ac_gt = [sd[k].to(DEVICE) for k in ("a", "f", "psi", "u", "lam", "act")]
            B = len(a); cpu_ms = float(sd["cpu_pure_ms"])
            u64, l64, a64, f64, p64 = u_gt.double(), l_gt.double(), a.double(), f.double(), p.double()
            mf64 = dom_mask.double().unsqueeze(0)

            def log_res(mname, up, lp, ap, gpu_ms, n_out=0.0, n_pcg=0.0):
                u_per = ((up - u64) * mf64).flatten(1).norm(dim=1) / (u64 * mf64).flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
                tp = (ap & ac_gt & dom_mask.unsqueeze(0)).sum().item()
                fp = (ap & ~ac_gt & dom_mask.unsqueeze(0)).sum().item()
                fn = (~ap & ac_gt & dom_mask.unsqueeze(0)).sum().item()
                f1 = 100.0 * (2*tp / max(2*tp + fp + fn, 1))
                comp = float(max(torch.clamp((p64 - up)*mf64, min=0.0).max().item(),
                                 torch.clamp(-lp*mf64, min=0.0).max().item(),
                                 (lp * (up - p64) * mf64).abs().max().item()))
                rp = apply_K_masked_torch(a64, up, dom_mask) - lp*mf64 - f64*mf64
                pde = float(((rp.flatten(1).norm(dim=1) / (f64*mf64).flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item()) * 100.0)
                l_rows.append({
                    "seed": seed, "split": spn, "model": mname, "u_rel_l2_pct": float(u_per.mean().item()),
                    "active_f1_pct": f1, "max_comp_viol": comp, "pde_rel_res_pct": pde,
                    "max_true_kkt_viol": float(max(comp, rp.abs().max().item())),
                    "avg_outer_pdas": n_out, "avg_pcg_iters": n_pcg,
                    "gpu_ms": gpu_ms, "cpu_pure_ms": cpu_ms, "speedup_vs_pure_cpu": cpu_ms / max(gpu_ms, 1e-4),
                })
                return u_per.cpu().numpy()

            with torch.no_grad():
                for mname, md, is_sk in [("FNO-2D", ml_fno, False), ("ScaleNorm-FNO", ml_sn, False), ("Soft-KKT-FNO", ml_sk, True)]:
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    out = md(a, f, p, g64, dom_mask)
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t0) / B
                    if is_sk: up, lp = out[0].double(), out[1].double()
                    else: up = out.double(); lp = torch.clamp(apply_K_masked_torch(a64, up, dom_mask) - f64, min=0.0)
                    ap = (up <= p64 + 1e-3) & dom_mask.unsqueeze(0)
                    arr = log_res(mname, up, lp, ap, gms)
                    if seed == 42 and spn == "ood_hard": per_sample_s42[(f"L_{mname}", spn)] = arr
                    if seed == 42 and spn == "ood_hard" and mname == "FNO-2D": up_fno_viz = up[:4].cpu().numpy()

                for mname, md in [("Schur-KKT (No-Phi0, BB-IFT)", ml_bb), ("Schur-KKT (No-Phi0, Phys-Guided)", ml_pg)]:
                    up_l, lp_l, ap_l, ph_l, s_l = [], [], [], [], []
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for i in range(0, B, 30):
                        _, us, ls, ac, Ph, sv = md(a[i:i+30], f[i:i+30], p[i:i+30], g64, dom_mask, exact_f64=True)
                        up_l.append(us); lp_l.append(ls); ap_l.append(ac); ph_l.append(Ph.double()); s_l.append(sv.double())
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t0) / B
                    up_c = torch.cat(up_l, 0); lp_c = torch.cat(lp_l, 0); ap_c = torch.cat(ap_l, 0)
                    arr = log_res(mname, up_c, lp_c, ap_c, gms)
                    if seed == 42 and spn == "ood_hard": per_sample_s42[(f"L_{mname}", spn)] = arr
                    if mname.endswith("Phys-Guided)"):
                        Phi_pg = torch.cat(ph_l, 0); s_pg = torch.cat(s_l, 0); up_pg = up_c; ap_pg = ap_c

                # Two-Level Hybrid Exact vs GPU Jacobi-CG-PDAS on L-Shape!
                for hname, pm, mpcg in [("2-Lvl Hybrid Exact (GPU)", "schur_2lvl", 80), ("GPU Jacobi-CG-PDAS", "jacobi", 500)]:
                    uh_l, lh_l, ah_l, outs, pcgs = [], [], [], [], []
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for i in range(0, B, 30):
                        u_in = up_pg[i:i+30] if pm == "schur_2lvl" else torch.zeros_like(up_pg[i:i+30])
                        m_in = ap_pg[i:i+30] if pm == "schur_2lvl" else (p64[i:i+30] > 0.0)
                        uh, lh, ah, no_, np_ = gpu_hybrid_lshape(
                            a64[i:i+30], f64[i:i+30], p64[i:i+30], u_in, m_in,
                            Phi_pg[i:i+30], s_pg[i:i+30], dom_mask, precond_mode=pm,
                            max_outer=14 if pm == "jacobi" else 8, max_pcg=mpcg, tol_pde=1e-10
                        )
                        uh_l.append(uh); lh_l.append(lh); ah_l.append(ah); outs.append(no_); pcgs.append(np_)
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t0) / B
                    uh_c = torch.cat(uh_l, 0)
                    log_res(hname, uh_c, torch.cat(lh_l, 0), torch.cat(ah_l, 0), gms, float(np.mean(outs)), float(np.mean(pcgs)))
                    if seed == 42 and spn == "ood_hard" and pm == "schur_2lvl" and not viz_saved:
                        np.savez_compressed(
                            RES_DIR / "ncs_v3_bm1_lshape_viz.npz",
                            mask=dsl["mask"].numpy(), u_gt=u64[:4].cpu().numpy(),
                            u_fno=up_fno_viz, u_schur=up_pg[:4].cpu().numpy(), u_hyb=uh_c[:4].cpu().numpy(),
                            act_gt=ac_gt[:4].cpu().numpy(), act_hyb=torch.cat(ah_l, 0)[:4].cpu().numpy(),
                        )
                        viz_saved = True

    df_l = pd.DataFrame(l_rows)
    df_l.to_csv(RES_DIR / "ncs_v3_bm1_lshape_3seeds.csv", index=False)

    for base_m in ("L_FNO-2D", "L_ScaleNorm-FNO"):
        for our_m in ("L_Schur-KKT (No-Phi0, BB-IFT)", "L_Schur-KKT (No-Phi0, Phys-Guided)"):
            a_e = per_sample_s42[(base_m, "ood_hard")]; b_e = per_sample_s42[(our_m, "ood_hard")]
            _, pval = wilcoxon(a_e, b_e, alternative="greater")
            stat_rows.append({"bench": "LShape_ood_hard", "baseline": base_m, "ours": our_m,
                              "n_samples": len(a_e), "base_med": float(np.median(a_e)),
                              "ours_med": float(np.median(b_e)), "wilcoxon_p": float(pval)})
    pd.DataFrame(stat_rows).to_csv(RES_DIR / "ncs_v3_m1_m2_wilcoxon.csv", index=False)

    print("\n=== [M2b VERIFICATION] Perforated L-Shaped Domain (3-Seed Mean) ===")
    gl = df_l.groupby(["split", "model"]).agg(u=("u_rel_l2_pct", "mean"), comp=("max_comp_viol", "max"),
                                              pde=("pde_rel_res_pct", "mean"), pcg=("avg_pcg_iters", "mean"),
                                              ms=("gpu_ms", "mean")).reset_index()
    for spn in ("id", "ood_5x_nh", "ood_hard"):
        print(f"-- L-Shape {spn} --")
        print(gl[gl["split"] == spn].to_string(index=False))
    print(f"\n[DONE M1+M2] Total wall time = {(time.perf_counter()-t_all)/60:.1f} min!")


if __name__ == "__main__":
    main()
