#!/usr/bin/env python3
"""
NCS v2 Benchmark 1: 2D Heterogeneous Rough-Obstacle Elliptic VI (P0 + P1 Overhaul)
==================================================================================
Addresses EVERY Nature Computational Science reviewer criterion:
1. Full 5-Metric Physical Audit (ZERO hidden columns):
   - Primal Rel-L2(u), Dual Rel-L2(lam), Active-Set F1,
   - Complementarity Violation (max_comp_viol),
   - TRUE PDE Equilibrium Residual ||K(a)u - lam - f||_2 / ||f||_2,
   - Full True KKT Violation max(comp, ||K(a)u - lam - f||_inf).
2. True Non-Homogeneous OOD Splits (Defeating Trivial 1-Homogeneity):
   - ID (1x), OOD-5x-Homog (5x f & 5x psi),
   - NEW OOD-3x-NonHomog & OOD-5x-NonHomog (FIXED psi, ONLY f scaled 3x/5x -> massive active-set expansion!),
   - OOD-Hard (3x + unseen pyramid / box mesa / sawtooth),
   - Zero-Shot Super-Resolution 32x32 & 128x128 (ID, NonHomog-5x, Hard).
3. Fair Baselines (9 Models x 3 Seeds 42, 43, 44):
   - DeepONet, U-Net, FNO-2D, U-NO, ScaleNorm-FNO (NEW 1-homogeneous equivariant baseline!),
     PostHoc-ReLU-FNO, Soft-KKT-FNO,
   - Schur-KKT-NO (BlackBox-IFT): STRICTLY u*-only supervision (ZERO u0, ZERO lam, ZERO K probes!),
   - Schur-KKT-NO (Physics-Guided): self-consistent K(a) probes (same PDE operator as Soft-KKT-FNO).
4. NOEM-Grade GPU Hybrid Neuro-PDAS Defect Correction (Exact True PDE Equilibrium < 1e-10!):
   - Uses learned Betti-SPD operator G_hat as exact Schur-complement SPD preconditioner
     P_I = G_II - G_IA G_AA^{-1} G_AI > 0 inside batched float64 GPU PCG + PDAS!
   - Compares Pure Surrogate -> Hybrid-Fast (8 PCG) -> Hybrid-Exact (<1e-10 PDE & KKT)
     vs Unpreconditioned GPU-CG-PDAS, Jacobi-GPU-CG-PDAS, and Pure CPU Sparse PDAS (clean timing!).
5. Strictly Controlled Ablation Suite (Fixing Table S2):
   - Black-Box Regime (ONLY u* supervision): Full IFT vs Naive-Linear (No IFT) vs FixedTiny-DiagS vs NonSPD-Asym
     (100% identical training loop, epochs, optimizer, val early-stopping!).
   - Rank Sweep (r=16..160) with both Pure Surrogate accuracy AND Hybrid Preconditioner PCG iteration count!
   - Data Efficiency (N_train = 100, 250, 500, 1000) including ScaleNorm-FNO & BlackBox-IFT!
"""

import os
import sys
import time
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_bm1_obstacle_vi import (
    DEVICE, SEEDS, set_seed, make_grid, make_grid_t, build_sparse_K, apply_K_torch,
    solve_vi_sparse_pdas, FNO2dBackbone, DeepONet2D, UNet2D, UNO2D, DirectFNO2D,
    eval_dirichlet_prior_continuous, apply_G_factor, woodbury_solve_active,
    solve_spd_lcp_woodbury_pdas, SchurKKTNO2D, rel_l2, make_probes,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. Clean Non-Homogeneous Split Generator & PURE CPU PDAS Timing (Zero Overhead!)
# -----------------------------------------------------------------------------
def _gen_nonhomog_chunk(args):
    n_grid, start_i, count, base_seed, f_scale = args
    X, Y = make_grid(n_grid)
    env = np.sin(np.pi * X) * np.sin(np.pi * Y)
    A = np.empty((count, n_grid, n_grid), dtype=np.float32)
    F_a = np.empty((count, n_grid, n_grid), dtype=np.float32)
    PSI = np.empty((count, n_grid, n_grid), dtype=np.float32)
    U0 = np.empty((count, n_grid, n_grid), dtype=np.float32)
    U = np.empty((count, n_grid, n_grid), dtype=np.float32)
    LAM = np.empty((count, n_grid, n_grid), dtype=np.float32)
    ACT = np.empty((count, n_grid, n_grid), dtype=np.bool_)
    pure_pdas_s = 0.0
    asm_s = 0.0
    max_kkt = 0.0

    for loc_i in range(count):
        gi = start_i + loc_i
        rng = np.random.default_rng(base_seed + gi * 17)
        g = np.zeros_like(X)
        for kx in range(1, 6):
            for ky in range(1, 6):
                amp = 0.58 / (kx ** 2 + ky ** 2)
                g += rng.normal(0.0, amp) * np.sin(kx * np.pi * X + rng.uniform(0, 2 * np.pi)) * np.sin(ky * np.pi * Y + rng.uniform(0, 2 * np.pi))
        g -= g.mean()
        a = np.exp(np.clip(g, -1.35, 1.35))

        f_base = np.full_like(X, rng.uniform(-14.0, -6.0))
        for kx in range(1, 5):
            for ky in range(1, 5):
                f_base += rng.normal(0.0, 7.0 / (kx ** 2 + ky ** 2)) * np.sin(kx * np.pi * X) * np.sin(ky * np.pi * Y)

        ta0 = time.perf_counter()
        K = build_sparse_K(a)
        asm_s += time.perf_counter() - ta0

        # Obstacle psi is generated from 1x baseline load (FIXED non-homogeneous obstacle!)
        u0_base = spsolve(K, f_base.ravel()).reshape(n_grid, n_grid)
        u_min = float(u0_base.min())
        bump = np.zeros_like(X)
        for _ in range(int(rng.integers(2, 4))):
            cx, cy = rng.uniform(0.22, 0.78), rng.uniform(0.22, 0.78)
            sx, sy = rng.uniform(0.11, 0.22), rng.uniform(0.11, 0.22)
            bump += rng.uniform(0.5, 1.2) * np.exp(-0.5 * (((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))
        bump /= max(bump.max(), 1e-6)
        psi = u_min * rng.uniform(0.85, 1.05) + abs(u_min) * rng.uniform(0.45, 0.72) * bump
        psi = np.minimum(psi, -0.02) * (0.25 + 0.75 * env) - 0.02 * (1.0 - env)

        # NOW scale ONLY f by f_scale while keeping psi FIXED -> strictly NON-HOMOGENEOUS!
        f = f_base * f_scale

        tp0 = time.perf_counter()
        u0, u, lam, act, _ = solve_vi_sparse_pdas(K, f.ravel(), psi.ravel())
        pure_pdas_s += time.perf_counter() - tp0

        kkt = max(float(np.maximum(psi.ravel() - u, 0.0).max()),
                  float(np.maximum(-lam, 0.0).max()),
                  float(np.abs(lam * (u - psi.ravel())).max()))
        max_kkt = max(max_kkt, kkt)
        A[loc_i] = a; F_a[loc_i] = f; PSI[loc_i] = psi
        U0[loc_i] = u0.reshape(n_grid, n_grid); U[loc_i] = u.reshape(n_grid, n_grid)
        LAM[loc_i] = lam.reshape(n_grid, n_grid); ACT[loc_i] = act.reshape(n_grid, n_grid)

    return A, F_a, PSI, U0, U, LAM, ACT, max_kkt, pure_pdas_s, asm_s


def gen_nonhomog_split(n_grid: int, n_samples: int, base_seed: int, f_scale: float, nw: int = 10):
    per = (n_samples + nw - 1) // nw
    ch = [(n_grid, w * per, min(per, n_samples - w * per), base_seed, f_scale) for w in range(nw) if w * per < n_samples]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_nonhomog_chunk, ch))
    return {
        "n": n_grid,
        "a": torch.from_numpy(np.concatenate([o[0] for o in outs], axis=0)),
        "f": torch.from_numpy(np.concatenate([o[1] for o in outs], axis=0)),
        "psi": torch.from_numpy(np.concatenate([o[2] for o in outs], axis=0)),
        "u0": torch.from_numpy(np.concatenate([o[3] for o in outs], axis=0)),
        "u": torch.from_numpy(np.concatenate([o[4] for o in outs], axis=0)),
        "lam": torch.from_numpy(np.concatenate([o[5] for o in outs], axis=0)),
        "act": torch.from_numpy(np.concatenate([o[6] for o in outs], axis=0)),
        "gt_max_kkt": max(o[7] for o in outs),
        "cpu_pdas_pure_ms": 1000.0 * sum(o[8] for o in outs) / n_samples,
        "cpu_asm_ms": 1000.0 * sum(o[9] for o in outs) / n_samples,
    }


def benchmark_pure_cpu_pdas(sp_d: dict, n_bench: int = 30) -> tuple:
    """Honest single-core CPU timing strictly separating matrix assembly from pure PDAS solve."""
    a_np = sp_d["a"][:n_bench].numpy().astype(np.float64)
    f_np = sp_d["f"][:n_bench].numpy().astype(np.float64)
    p_np = sp_d["psi"][:n_bench].numpy().astype(np.float64)
    asm_t, solve_t, iters = 0.0, 0.0, []
    for i in range(len(a_np)):
        t0 = time.perf_counter()
        K = build_sparse_K(a_np[i])
        asm_t += time.perf_counter() - t0
        t1 = time.perf_counter()
        _, _, _, _, it = solve_vi_sparse_pdas(K, f_np[i].ravel(), p_np[i].ravel())
        solve_t += time.perf_counter() - t1
        iters.append(it)
    return 1000.0 * solve_t / len(a_np), 1000.0 * asm_t / len(a_np), float(np.mean(iters))


def get_v2_datasets():
    ds_main = torch.load(DATA_DIR / "full_bm1_obstacle_64.pt", weights_only=False)
    ds_sr = torch.load(DATA_DIR / "full_bm1_superres.pt", weights_only=False)
    p_nh = DATA_DIR / "ncs_v2_bm1_nonhomog.pt"
    if p_nh.exists():
        ds_nh = torch.load(p_nh, weights_only=False)
    else:
        print("[BM1 v2 Data] Generating strictly NON-HOMOGENEOUS OOD splits (fixed psi, 3x/5x f) + pure CPU timing...")
        ds_nh = {
            "ood_3x_nh": gen_nonhomog_split(64, 200, 91000, 3.0),
            "ood_5x_nh": gen_nonhomog_split(64, 200, 92000, 5.0),
            "r128_5x_nh": gen_nonhomog_split(128, 40, 93000, 5.0),
        }
        # Re-time existing splits cleanly (pure PDAS only, excluding GRF gen!)
        pure_times = {}
        for k in ("id", "ood_5x", "ood_hard"):
            pt, at, it = benchmark_pure_cpu_pdas(ds_main[k], n_bench=40)
            pure_times[k] = (pt, at, it)
        for k in ("r32_id", "r32_hard", "r128_id", "r128_hard"):
            pt, at, it = benchmark_pure_cpu_pdas(ds_sr[k], n_bench=25 if "128" in k else 40)
            pure_times[k] = (pt, at, it)
        ds_nh["pure_times"] = pure_times
        for k in ("ood_3x_nh", "ood_5x_nh", "r128_5x_nh"):
            d = ds_nh[k]
            nl = float(((d["u"] - d["u0"]).flatten(1).norm(dim=1) / d["u"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
            print(f"  {k:12s} ({d['n']:3d}^2) | act={d['act'].float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | "
                  f"pure_pdas={d['cpu_pdas_pure_ms']:.1f} ms | asm={d['cpu_asm_ms']:.1f} ms")
        for k, (pt, at, it) in pure_times.items():
            print(f"  [Clean CPU] {k:10s} | pure_pdas={pt:7.2f} ms | asm={at:5.2f} ms | avg_pdas_iters={it:.1f}")
        torch.save(ds_nh, p_nh)
    return ds_main, ds_sr, ds_nh


# -----------------------------------------------------------------------------
# 2. New Strong Equivariant Baseline (ScaleNorm-FNO) & Non-SPD Ablation Model
# -----------------------------------------------------------------------------
class ScaleNormFNO2D(nn.Module):
    """
    Strong 1-Homogeneous Scale-Equivariant FNO Baseline:
      Normalizes (f, psi) by s_f = ||f||_rms before FNO, multiplies output u by s_f!
      Guarantees EXACT zero degradation on homogeneous (alpha*f, alpha*psi),
      exposing whether OOD gains come from trivial scaling vs true Green-Schur physics!
    """
    def __init__(self, width: int = 48, modes: int = 16, n_layers: int = 4):
        super().__init__()
        self.net = FNO2dBackbone(5, 1, width=width, modes=modes, n_layers=n_layers)

    def forward(self, a, f, psi, grid_xy):
        B = a.shape[0]
        # Scale factor strictly positive, 1-homogeneous in (f, psi)
        sf = f.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(1e-6)  # (B,)
        sf_4 = sf.view(B, 1, 1, 1)
        x = torch.cat([
            torch.log(a).unsqueeze(1),
            (f.unsqueeze(1) / sf_4),
            (psi.unsqueeze(1) / sf_4) * 20.0,
            grid_xy.expand(B, -1, -1, -1),
        ], dim=1)
        out = self.net(x)[:, 0]
        return out * sf.view(B, 1, 1)


class NonSPDSchurAblation2D(nn.Module):
    """Ablation breaking Betti reciprocity: G_hat = Phi Psi^T + diag(s) (asymmetric, non-SPD!)."""
    def __init__(self, rank: int = 128, width: int = 48, modes: int = 16, n_layers: int = 4):
        super().__init__()
        self.rank = rank
        self.net = FNO2dBackbone(3, 2 * rank + 1, width=width, modes=modes, n_layers=n_layers)
        nn.init.zeros_(self.net.fc2.weight); nn.init.zeros_(self.net.fc2.bias)
        self._prior_cache = {}

    def _get_prior(self, grid_xy):
        key = (grid_xy.shape[-1], str(grid_xy.device))
        if key not in self._prior_cache:
            self._prior_cache[key] = eval_dirichlet_prior_continuous(grid_xy, self.rank)
        return self._prior_cache[key]

    def predict_operator(self, a, grid_xy):
        B, n, _ = a.shape; N = n * n; h = 1.0 / (n + 1)
        Phi0 = self._get_prior(grid_xy)
        log_a = torch.log(a); a_geo = torch.exp(log_a.mean(dim=(1, 2), keepdim=True))
        out = self.net(torch.cat([log_a.unsqueeze(1), grid_xy.expand(B, -1, -1, -1)], dim=1))
        inv_sq = (1.0 / torch.sqrt(a_geo)).reshape(B, 1, 1)
        inv_a = (1.0 / a_geo).reshape(B, 1)
        dPhi = out[:, :self.rank].reshape(B, self.rank, N).transpose(1, 2)
        dPsi = out[:, self.rank:2*self.rank].reshape(B, self.rank, N).transpose(1, 2)
        Phi = h * (Phi0.unsqueeze(0) * inv_sq + 0.15 * dPhi)
        Psi = h * (Phi0.unsqueeze(0) * inv_sq + 0.15 * dPsi)
        s = (h * h) * (0.14 * inv_a * F.softplus(out[:, 2*self.rank].reshape(B, N) + 0.5413) + 1e-4)
        return Phi, Psi, s

    def apply_G_asym(self, Phi, Psi, s, v):
        return torch.bmm(Phi, torch.bmm(Psi.transpose(1, 2), v.unsqueeze(-1))).squeeze(-1) + s * v

    def woodbury_solve_asym(self, Phi, Psi, s, b, mask):
        B, N, r = Phi.shape
        d_inv = mask.to(Phi.dtype) / s
        M = torch.bmm(Psi.transpose(1, 2), Phi * d_inv.unsqueeze(-1)) + torch.eye(r, dtype=Phi.dtype, device=Phi.device).unsqueeze(0)
        y = d_inv * b
        # Asymmetric M cannot use Cholesky! Must use general LU solve (can be indefinite/singular!)
        rhs = torch.bmm(Psi.transpose(1, 2), y.unsqueeze(-1))
        try:
            z = torch.linalg.solve(M, rhs)
        except RuntimeError:
            z = torch.linalg.solve(M + 1e-4 * torch.eye(r, dtype=Phi.dtype, device=Phi.device).unsqueeze(0), rhs)
        return y - d_inv * torch.bmm(Phi, z).squeeze(-1)

    def forward(self, a, f, psi, grid_xy, exact_f64: bool = True):
        B, n, _ = a.shape; N = n * n
        Phi, Psi, s = self.predict_operator(a, grid_xy)
        dtype = torch.float64 if exact_f64 else Phi.dtype
        Phi, Psi, s = Phi.to(dtype), Psi.to(dtype), s.to(dtype)
        ff, pf = f.reshape(B, N).to(dtype), psi.reshape(B, N).to(dtype)
        with torch.no_grad():
            u0_ng = self.apply_G_asym(Phi, Psi, s, ff)
            b_ng = pf - u0_ng
            c_sc = 1.0 / s.clamp_min(1e-10)
            mask = (b_ng > 0.0)
            conv = torch.zeros(B, dtype=torch.bool, device=Phi.device)
            for _ in range(16):
                lam = self.woodbury_solve_asym(Phi, Psi, s, b_ng, mask)
                u = u0_ng + self.apply_G_asym(Phi, Psi, s, lam)
                nm = (lam + c_sc * (pf - u)) > 0.0
                done = (nm == mask).all(dim=1)
                conv = conv | done
                if conv.all(): break
                mask = torch.where(conv.unsqueeze(1), mask, nm)
        u0 = self.apply_G_asym(Phi, Psi, s, ff)
        lam_s = self.woodbury_solve_asym(Phi, Psi, s, pf - u0, mask)
        u_s = u0 + self.apply_G_asym(Phi, Psi, s, lam_s)
        return u0.reshape(B, n, n), u_s.reshape(B, n, n), lam_s.reshape(B, n, n), mask.reshape(B, n, n), Phi, s


class SchurKKTNO2DV2(SchurKKTNO2D):
    """
    V2 Discretization-Invariant Betti-Reciprocal SPD Neural Green-Schur Operator:
      Uses exact 2D Green's-function diagonal logarithmic tail scaling + local 1/a(x)
      so zero-shot super-resolution (32^2 -> 64^2 -> 128^2) preserves BOTH Rel-L2 AND Active-Set F1!
    """
    def predict_operator(self, a: torch.Tensor, grid_xy: torch.Tensor):
        B, n, _ = a.shape
        N = n * n; h = 1.0 / (n + 1)
        Phi0_c = self._get_prior(grid_xy)
        log_a = torch.log(a)
        a_geo = torch.exp(log_a.mean(dim=(1, 2), keepdim=True))
        x = torch.cat([log_a.unsqueeze(1), grid_xy.expand(B, -1, -1, -1)], dim=1)
        out = self.net(x)

        inv_sqrt = (1.0 / torch.sqrt(a_geo)).reshape(B, 1, 1)
        inv_a_loc = (1.0 / a.reshape(B, N))
        dPhi = out[:, :self.rank].reshape(B, self.rank, N).transpose(1, 2)
        Phi = h * (Phi0_c.unsqueeze(0) * inv_sqrt + 0.15 * dPhi)
        if self.use_diag_s:
            # Exact 2D logarithmic unresolved high-frequency tail ratio (identically 1.0 at n=64!)
            rt_r = math.sqrt(float(self.rank))
            num = max(0.08, math.log(max(n / rt_r, 1.2)) / (2.0 * math.pi) + 0.06)
            den = max(0.08, math.log(max(64.0 / rt_r, 1.2)) / (2.0 * math.pi) + 0.06)
            log_ratio = num / den
            s = (h * h) * log_ratio * (0.14 * inv_a_loc * F.softplus(out[:, self.rank].reshape(B, N) + 0.5413) + 1e-4)
        else:
            s = torch.full((B, N), (h * h) * 1e-4, dtype=a.dtype, device=a.device)
        return Phi, s


# -----------------------------------------------------------------------------
# 3. GPU Preconditioned Hybrid Neuro-PDAS (EXACT SPD Schur-Complement PCG!)
# -----------------------------------------------------------------------------
def apply_K_diag_torch(a: torch.Tensor) -> torch.Tensor:
    B, n, _ = a.shape
    h2 = (1.0 / (n + 1)) ** 2
    ax = torch.empty((B, n, n + 1), dtype=a.dtype, device=a.device)
    ay = torch.empty((B, n + 1, n), dtype=a.dtype, device=a.device)
    ax[:, :, 0] = a[:, :, 0]; ax[:, :, -1] = a[:, :, -1]
    ax[:, :, 1:-1] = 2.0 * a[:, :, :-1] * a[:, :, 1:] / (a[:, :, :-1] + a[:, :, 1:])
    ay[:, 0, :] = a[:, 0, :]; ay[:, -1, :] = a[:, -1, :]
    ay[:, 1:-1, :] = 2.0 * a[:, :-1, :] * a[:, 1:, :] / (a[:, :-1, :] + a[:, 1:, :])
    return (ax[:, :, :-1] + ax[:, :, 1:] + ay[:, :-1, :] + ay[:, 1:, :]) / h2


def gpu_hybrid_neuro_pdas(a64: torch.Tensor, f64: torch.Tensor, psi64: torch.Tensor,
                          u_init: torch.Tensor, mask_init: torch.Tensor,
                          Phi64: torch.Tensor, s64: torch.Tensor,
                          max_outer: int = 6, max_pcg: int = 30, tol_pde: float = 1e-10,
                          precond_mode: str = "schur"):
    """
    Batched float64 GPU Preconditioned Hybrid Neuro-PDAS!
    On active set A, u_A = psi_A; on inactive set I, solves K_II u_I = f_I - K_IA psi_A
    via Preconditioned Conjugate Gradient with EXACT Betti-SPD Neural Schur-Complement Preconditioner:
      P_I = G_II - G_IA G_AA^{-1} G_AI > 0   (computed in O(nr^2) using ONE r x r Cholesky!)
    Drives BOTH true PDE equilibrium ||K u - lam - f|| / ||f|| AND true KKT residual below tol_pde!
    """
    B, n, _ = a64.shape
    N = n * n
    K_diag = apply_K_diag_torch(a64)  # (B, n, n)
    c_sc = K_diag.flatten(1).mean(dim=1, keepdim=True).view(B, 1, 1)
    f_norm = f64.flatten(1).norm(dim=1).clamp_min(1e-12)  # (B,)

    u = u_init.clone()
    mask = mask_init.clone()
    lam = torch.zeros_like(u)
    r_dim = Phi64.shape[2] if Phi64 is not None else 0
    eye_r = torch.eye(r_dim, dtype=torch.float64, device=a64.device).unsqueeze(0) if r_dim > 0 else None

    tot_pcg = 0
    outer_used = 0

    for out_it in range(1, max_outer + 1):
        outer_used = out_it
        # Enforce primal equality on active set A
        u = torch.where(mask, psi64, u)
        inact_f = (~mask).to(torch.float64)  # (B, n, n)
        act_f = mask.to(torch.float64).reshape(B, N)

        # Precompute r x r Cholesky of M_A = I_r + Phi_A^T D_A^{-1} Phi_A once per outer step!
        if precond_mode == "schur":
            d_inv = act_f / s64  # (B, N)
            M = torch.bmm(Phi64.transpose(1, 2), Phi64 * d_inv.unsqueeze(-1)) + eye_r
            L_chol = torch.linalg.cholesky(M)

            def apply_P(r_2d):
                rf = r_2d.reshape(B, N)  # already 0 on A
                v = apply_G_factor(Phi64, s64, rf)
                y = d_inv * v
                z_r = torch.cholesky_solve(torch.bmm(Phi64.transpose(1, 2), y.unsqueeze(-1)), L_chol)
                mu = y - d_inv * torch.bmm(Phi64, z_r).squeeze(-1)
                out_f = v - apply_G_factor(Phi64, s64, mu)
                return out_f.reshape(B, n, n) * inact_f
        elif precond_mode == "jacobi":
            inv_d = (1.0 / K_diag.clamp_min(1e-12)) * inact_f
            def apply_P(r_2d):
                return r_2d * inv_d
        else:
            def apply_P(r_2d):
                return r_2d * inact_f

        # Residual on inactive set I: r_I = (f - K u)_I
        r = (f64 - apply_K_torch(a64, u)) * inact_f
        r_norm = r.flatten(1).norm(dim=1)
        if (r_norm / f_norm).max().item() > tol_pde:
            z = apply_P(r)
            p = z.clone()
            rz = (r * z).flatten(1).sum(dim=1)  # (B,)
            for pcg_it in range(1, max_pcg + 1):
                tot_pcg += 1
                Ap = apply_K_torch(a64, p) * inact_f
                pAp = (p * Ap).flatten(1).sum(dim=1)
                active_cg = (r_norm / f_norm > tol_pde) & (pAp > 1e-30) & (rz > 1e-30)
                if not active_cg.any():
                    break
                alpha = torch.where(active_cg, rz / pAp.clamp_min(1e-30), torch.zeros_like(rz))
                a3 = alpha.view(B, 1, 1)
                u = u + a3 * p
                r = r - a3 * Ap
                r_norm = r.flatten(1).norm(dim=1)
                if (r_norm / f_norm).max().item() <= tol_pde:
                    break
                z = apply_P(r)
                rz_new = (r * z).flatten(1).sum(dim=1)
                beta = torch.where(active_cg, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
                p = z + beta.view(B, 1, 1) * p
                rz = rz_new

        # Exact dual reaction on active set: lam_A = (K u - f)_A, lam_I = 0
        Ku = apply_K_torch(a64, u)
        lam = torch.where(mask, Ku - f64, torch.zeros_like(u))
        new_mask = (lam + c_sc * (psi64 - u)) > 0.0
        if torch.equal(new_mask, mask) and (r_norm / f_norm).max().item() <= tol_pde:
            break
        mask = new_mask

    # Final exact dual update if last step changed mask or hit max_pcg
    lam = torch.where(mask, torch.clamp(apply_K_torch(a64, u) - f64, min=0.0), torch.zeros_like(u))
    return u, lam, mask, outer_used, tot_pcg


# -----------------------------------------------------------------------------
# 4. Training Routines (Including STRICT Black-Box IFT & Controlled Ablations!)
# -----------------------------------------------------------------------------
def train_schur_v2(ds_tr, ds_va, grid_xy, mode: str = "blackbox_ift",
                   rank: int = 128, epochs: int = 120, bs: int = 32, n_sub: int = None):
    """
    Modes (100% identical optimizer, schedule, batch size, epochs, and val early stopping!):
      - 'blackbox_ift'      : STRICTLY u*-ONLY supervision (ZERO u0, ZERO lam, ZERO K probes!) via End-to-End IFT!
      - 'physics_guided'    : u* + lam + u0 + K(a) probes (full operator-informed model for hybrid preconditioning!)
      - 'bb_naive_noift'    : STRICTLY u*-ONLY, trains G_hat f ~ u* WITHOUT LCP/IFT (shows IFT necessity!)
      - 'bb_fixed_tiny_s'   : STRICTLY u*-ONLY via IFT, but diag(s) fixed tiny 5e-3*h^2 (fair Theorem 1 ablation!)
      - 'bb_nonspd_asym'    : STRICTLY u*-ONLY via IFT, asymmetric Phi Psi^T + diag(s) (fair Betti reciprocity ablation!)
    """
    if mode == "bb_nonspd_asym":
        model = NonSPDSchurAblation2D(rank=rank, width=48, modes=16, n_layers=4).to(DEVICE)
    else:
        use_ds = (mode != "bb_fixed_tiny_s")
        model = SchurKKTNO2DV2(rank=rank, width=48, modes=16, n_layers=4, use_diag_s=use_ds).to(DEVICE)
        if mode == "bb_fixed_tiny_s":
            # Fixed non-learned positive diagonal s = 5e-3 * h^2 (fairly small, numerically finite in f32!)
            orig_pred = model.predict_operator
            def _pred_fix(a, gxy, _orig=orig_pred):
                Phi, _ = _orig(a, gxy)
                n = a.shape[-1]; h = 1.0 / (n + 1)
                return Phi, torch.full((a.shape[0], n * n), (h * h) * 5e-3, dtype=a.dtype, device=a.device)
            model.predict_operator = _pred_fix

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N_use = len(ds_tr["a"]) if n_sub is None else min(n_sub, len(ds_tr["a"]))
    a_tr, f_tr, psi_tr, u0_tr, u_tr, lam_tr = [ds_tr[k][:N_use].to(DEVICE) for k in ("a", "f", "psi", "u0", "u", "lam")]
    a_va, f_va, psi_va, u_va = [ds_va[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    n_g = a_tr.shape[-1]; N_d = n_g * n_g
    best_v = 1e9; best_st = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_use, device=DEVICE)
        for i in range(0, N_use, bs):
            idx = perm[i:i + bs]
            ab, fb, psib, u0b, ub, lamb = a_tr[idx], f_tr[idx], psi_tr[idx], u0_tr[idx], u_tr[idx], lam_tr[idx]
            opt.zero_grad()
            if mode == "bb_naive_noift":
                # Without IFT, black-box VI only has u* -> naive linear operator fits G f ~ u*!
                Phi, s = model.predict_operator(ab, grid_xy)
                u_lin = apply_G_factor(Phi, s, fb.reshape(-1, N_d)).reshape(-1, n_g, n_g)
                loss = rel_l2(u_lin, ub)
            elif mode in ("blackbox_ift", "bb_fixed_tiny_s", "bb_nonspd_asym"):
                # STRICT BLACK-BOX: ONLY observed contact displacement u*! Zero u0, zero lam, zero K probes!
                _, up, _, _, _, _ = model(ab, fb, psib, grid_xy, exact_f64=False)
                loss = rel_l2(up, ub)
            elif mode == "physics_guided":
                u0p, up, lp, _, Phi, s = model(ab, fb, psib, grid_xy, exact_f64=False)
                u_g_gt = apply_G_factor(Phi, s, (fb + lamb).reshape(-1, N_d)).reshape(-1, n_g, n_g)
                # Staged probe annealing: broad global operator discovery early -> sharp contact-boundary IFT precision late!
                prog = max(0.0, (ep - 0.55 * epochs) / max(0.45 * epochs, 1.0))
                w_probe = 0.40 * (1.0 - prog) + 0.10 * prog
                w_u = 1.20 + 0.60 * prog
                loss = w_u * rel_l2(up, ub) + 0.45 * rel_l2(lp, lamb) + 0.25 * rel_l2(u0p, u0b) + 0.25 * rel_l2(u_g_gt, ub)
                Bc = ab.shape[0]; n_p = 6
                vp = make_probes(Bc, n_p, n_g, DEVICE)
                ab_r = ab.unsqueeze(1).expand(-1, n_p, -1, -1).reshape(Bc * n_p, n_g, n_g)
                Kv = apply_K_torch(ab_r, vp.reshape(Bc * n_p, n_g, n_g)).reshape(Bc, n_p, N_d)
                Gv = torch.bmm(Phi, torch.bmm(Phi.transpose(1, 2), Kv.transpose(1, 2))).transpose(1, 2) + s.unsqueeze(1) * Kv
                vf = vp.reshape(Bc, n_p, N_d)
                loss = loss + w_probe * ((Gv - vf).norm(dim=2) / vf.norm(dim=2).clamp_min(1e-8)).mean()
            else:
                raise ValueError(mode)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        if ep % 15 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                try:
                    _, uv, _, _, _, _ = model(a_va, f_va, psi_va, grid_xy, exact_f64=True)
                    ve = float(rel_l2(uv, u_va.to(torch.float64)).item())
                    if math.isfinite(ve) and ve < best_v:
                        best_v = ve
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                except Exception:
                    pass
    if best_st is not None:
        model.load_state_dict(best_st)
    return model, best_v


def train_baseline_v2(model, ds_tr, ds_va, grid_xy, soft_kkt: bool = False, epochs: int = 120, bs: int = 32, n_sub: int = None):
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N_use = len(ds_tr["a"]) if n_sub is None else min(n_sub, len(ds_tr["a"]))
    a_tr, f_tr, psi_tr, u_tr, lam_tr = [ds_tr[k][:N_use].to(DEVICE) for k in ("a", "f", "psi", "u", "lam")]
    a_va, f_va, psi_va, u_va = [ds_va[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    best_v = 1e9; best_st = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_use, device=DEVICE)
        for i in range(0, N_use, bs):
            idx = perm[i:i + bs]; opt.zero_grad()
            if not soft_kkt:
                loss = rel_l2(model(a_tr[idx], f_tr[idx], psi_tr[idx], grid_xy), u_tr[idx])
            else:
                up, lp = model(a_tr[idx], f_tr[idx], psi_tr[idx], grid_xy)
                loss = (rel_l2(up, u_tr[idx]) + 0.25 * rel_l2(lp, lam_tr[idx])
                        + 20.0 * F.relu(psi_tr[idx] - up).pow(2).mean()
                        + 2.0 * (lp * F.relu(up - psi_tr[idx])).abs().mean()
                        + 0.05 * rel_l2(apply_K_torch(a_tr[idx], up) - lp, f_tr[idx]))
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        if ep % 15 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                out = model(a_va, f_va, psi_va, grid_xy)
                uv = out[0] if soft_kkt else out
                ve = float(rel_l2(uv, u_va).item())
                if ve < best_v:
                    best_v = ve; best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    return model, best_v


# -----------------------------------------------------------------------------
# 5. Full 6-Metric Evaluation (Including TRUE PDE Residual & Hybrid Neuro-PDAS!)
# -----------------------------------------------------------------------------
def eval_model_v2(name, model, sp_d, mode: str, cpu_pure_ms: float, batch_size: int = 50,
                  hybrid_cfg: dict = None):
    if model is not None:
        model.eval()
    n_g = sp_d["n"]; grid_xy = make_grid_t(n_g)
    N_tot = len(sp_d["a"])
    u_errs, lam_errs, pde_errs = [], [], []
    tp = fp = fn = 0
    max_comp = 0.0; max_true_kkt = 0.0; max_pen = 0.0
    pcg_list, outer_list = [], []

    # Warmup
    with torch.no_grad():
        aw = sp_d["a"][:2].to(DEVICE); fw = sp_d["f"][:2].to(DEVICE); pw = sp_d["psi"][:2].to(DEVICE)
        if mode in ("schur", "hybrid"):
            _, u0w, _, m0w, Phiw, sw = model(aw, fw, pw, grid_xy, exact_f64=True)
            if mode == "hybrid":
                gpu_hybrid_neuro_pdas(aw.double(), fw.double(), pw.double(), u0w, m0w, Phiw.double(), sw.double(),
                                      max_outer=hybrid_cfg["max_outer"], max_pcg=hybrid_cfg["max_pcg"],
                                      tol_pde=hybrid_cfg["tol"], precond_mode=hybrid_cfg["precond"])
        elif mode == "gpu_cg_only":
            gpu_hybrid_neuro_pdas(aw.double(), fw.double(), pw.double(), torch.zeros_like(aw.double()),
                                  (pw.double() > 0.0), None, None, max_outer=6, max_pcg=20,
                                  tol_pde=1e-10, precond_mode=hybrid_cfg["precond"])
        else:
            model(aw, fw, pw, grid_xy)
    torch.cuda.synchronize()

    t_inf = 0.0
    with torch.no_grad():
        for i in range(0, N_tot, batch_size):
            a = sp_d["a"][i:i + batch_size].to(DEVICE)
            f = sp_d["f"][i:i + batch_size].to(DEVICE)
            psi = sp_d["psi"][i:i + batch_size].to(DEVICE)
            ugt = sp_d["u"][i:i + batch_size].to(DEVICE).double()
            lgt = sp_d["lam"][i:i + batch_size].to(DEVICE).double()
            agt = sp_d["act"][i:i + batch_size].to(DEVICE)
            a64, f64, psi64 = a.double(), f.double(), psi.double()

            torch.cuda.synchronize(); t0 = time.perf_counter()
            if mode == "direct":
                up = model(a, f, psi, grid_xy).double()
                lp = torch.clamp(apply_K_torch(a64, up) - f64, min=0.0)
                ap = (up <= psi64 + 1e-4)
            elif mode == "posthoc":
                ur = model(a, f, psi, grid_xy).double()
                up = torch.maximum(ur, psi64)
                lp = torch.clamp(apply_K_torch(a64, up) - f64, min=0.0)
                ap = (ur <= psi64)
            elif mode == "soft_kkt":
                up_r, lp_r = model(a, f, psi, grid_xy)
                up, lp = up_r.double(), lp_r.double()
                ap = (lp > 0.1) | (up <= psi64 + 1e-4)
            elif mode == "schur":
                _, up, lp, ap, _, _ = model(a, f, psi, grid_xy, exact_f64=True)
            elif mode == "hybrid":
                _, u_init, _, m_init, Phi_m, s_m = model(a, f, psi, grid_xy, exact_f64=True)
                up, lp, ap, o_it, p_it = gpu_hybrid_neuro_pdas(
                    a64, f64, psi64, u_init, m_init, Phi_m.double(), s_m.double(),
                    max_outer=hybrid_cfg["max_outer"], max_pcg=hybrid_cfg["max_pcg"],
                    tol_pde=hybrid_cfg["tol"], precond_mode=hybrid_cfg["precond"],
                )
                outer_list.append(o_it); pcg_list.append(p_it)
            elif mode == "gpu_cg_only":
                u_init = torch.zeros_like(a64)
                m_init = (psi64 > 0.0)
                up, lp, ap, o_it, p_it = gpu_hybrid_neuro_pdas(
                    a64, f64, psi64, u_init, m_init, None, None,
                    max_outer=hybrid_cfg["max_outer"], max_pcg=hybrid_cfg["max_pcg"],
                    tol_pde=hybrid_cfg["tol"], precond_mode=hybrid_cfg["precond"],
                )
                outer_list.append(o_it); pcg_list.append(p_it)
            torch.cuda.synchronize(); t_inf += time.perf_counter() - t0

            u_errs.append(((up - ugt).flatten(1).norm(dim=1) / ugt.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())
            lam_errs.append(((lp - lgt).flatten(1).norm(dim=1) / lgt.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())
            pde_res_vec = apply_K_torch(a64, up) - lp - f64
            pde_errs.append((pde_res_vec.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())

            pen = float(torch.clamp(psi64 - up, min=0.0).max().item())
            dual = float(torch.clamp(-lp, min=0.0).max().item())
            comp = float(torch.abs(lp * (up - psi64)).max().item())
            pde_inf = float(pde_res_vec.abs().max().item())
            c_viol = max(pen, dual, comp)
            max_pen = max(max_pen, pen)
            max_comp = max(max_comp, c_viol)
            max_true_kkt = max(max_true_kkt, c_viol, pde_inf)
            tp += int((ap & agt).sum().item()); fp += int((ap & (~agt)).sum().item()); fn += int(((~ap) & agt).sum().item())

    ms = 1000.0 * t_inf / N_tot
    u_arr = np.concatenate(u_errs) * 100.0
    return {
        "model": name, "n_grid": n_g,
        "u_rel_l2_pct": float(u_arr.mean()),
        "u_p95_pct": float(np.percentile(u_arr, 95)),
        "lam_rel_l2_pct": 100.0 * float(np.concatenate(lam_errs).mean()),
        "active_f1_pct": 100.0 * (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0),
        "max_pen_viol": max_pen,
        "max_comp_viol": max_comp,
        "pde_rel_res_pct": 100.0 * float(np.concatenate(pde_errs).mean()),
        "max_true_kkt_viol": max_true_kkt,
        "avg_outer_pdas": float(np.mean(outer_list)) if outer_list else 0.0,
        "avg_pcg_iters": float(np.mean(pcg_list)) if pcg_list else 0.0,
        "gpu_ms": ms, "cpu_pure_ms": cpu_pure_ms, "speedup_vs_pure_cpu": cpu_pure_ms / max(ms, 1e-6),
        "_u_arr": u_arr,
    }


def main():
    t_all = time.perf_counter()
    print(f"=== NCS v2 BM1 (Black-Box IFT + Non-Homog OOD + ScaleNorm + GPU Hybrid Neuro-PDAS) on {torch.cuda.get_device_name(0)} ===")
    ds_main, ds_sr, ds_nh = get_v2_datasets()
    pt_map = ds_nh["pure_times"]
    grid64 = make_grid_t(64)

    # Assemble complete 64x64 and Super-Res split dictionaries with PURE CPU PDAS times!
    splits_64 = {
        "id":            (ds_main["id"],       pt_map["id"][0]),
        "ood_5x_homog":  (ds_main["ood_5x"],   pt_map["ood_5x"][0]),
        "ood_3x_nh":     (ds_nh["ood_3x_nh"],  ds_nh["ood_3x_nh"]["cpu_pdas_pure_ms"]),
        "ood_5x_nh":     (ds_nh["ood_5x_nh"],  ds_nh["ood_5x_nh"]["cpu_pdas_pure_ms"]),
        "ood_hard":      (ds_main["ood_hard"], pt_map["ood_hard"][0]),
    }
    splits_sr = {
        "r32_id":     (ds_sr["r32_id"],      pt_map["r32_id"][0]),
        "r32_hard":   (ds_sr["r32_hard"],    pt_map["r32_hard"][0]),
        "r128_id":    (ds_sr["r128_id"],     pt_map["r128_id"][0]),
        "r128_5x_nh": (ds_nh["r128_5x_nh"],  ds_nh["r128_5x_nh"]["cpu_pdas_pure_ms"]),
        "r128_hard":  (ds_sr["r128_hard"],   pt_map["r128_hard"][0]),
    }

    main_csv = RES_DIR / "ncs_v2_bm1_main_3seeds.csv"
    sr_csv   = RES_DIR / "ncs_v2_bm1_superres_3seeds.csv"
    hyb_csv  = RES_DIR / "ncs_v2_bm1_hybrid_pareto.csv"
    abl_csv  = RES_DIR / "ncs_v2_bm1_ablations_fair.csv"
    de_csv   = RES_DIR / "ncs_v2_bm1_data_efficiency.csv"

    main_rows, sr_rows, hyb_rows = [], [], []
    viz_saved = False

    # -------------------------------------------------------------------------
    # PART A: 10 Models (incl. ScaleNorm-FNO, BlackBox-IFT, Physics-Guided, Hybrid-Exact) x 3 Seeds
    # -------------------------------------------------------------------------
    for seed in SEEDS:
        print(f"\n================ BM1 v2 SEED {seed} ================")
        set_seed(seed); ts = time.perf_counter()
        m_don, _ = train_baseline_v2(DeepONet2D(128).to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=120)
        m_un, _  = train_baseline_v2(UNet2D(5, 32).to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=120)
        m_fno, _ = train_baseline_v2(DirectFNO2D(False).to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=120)
        m_uno, _ = train_baseline_v2(UNO2D(5, 36).to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=120)
        m_snf, _ = train_baseline_v2(ScaleNormFNO2D().to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=120)
        m_sk, _  = train_baseline_v2(DirectFNO2D(True).to(DEVICE), ds_main["train"], ds_main["val"], grid64, True, epochs=120)
        m_bb, _  = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode="blackbox_ift", rank=128, epochs=120)
        m_pg, _  = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode="physics_guided", rank=128, epochs=120)
        print(f"  [Seed {seed}] Trained 8 neural models in {time.perf_counter()-ts:.1f}s")

        suite = [
            ("DeepONet", m_don, "direct", None),
            ("U-Net", m_un, "direct", None),
            ("FNO-2D", m_fno, "direct", None),
            ("U-NO", m_uno, "direct", None),
            ("ScaleNorm-FNO", m_snf, "direct", None),
            ("PostHoc-ReLU-FNO", m_fno, "posthoc", None),
            ("Soft-KKT-FNO", m_sk, "soft_kkt", None),
            ("Schur-KKT-NO (BlackBox-IFT)", m_bb, "schur", None),
            ("Schur-KKT-NO (Phys-Guided)", m_pg, "schur", None),
            ("Schur-KKT-Hybrid (Exact GPU)", m_pg, "hybrid", {"max_outer": 6, "max_pcg": 35, "tol": 1e-10, "precond": "schur"}),
        ]
        dist_hard = {}
        dist_nh = {}
        for sp_k, (sp_d, c_ms) in splits_64.items():
            for mn, md, mo, hcfg in suite:
                r = eval_model_v2(mn, md, sp_d, mo, c_ms, batch_size=50, hybrid_cfg=hcfg)
                u_arr = r.pop("_u_arr")
                if seed == 42 and sp_k == "ood_hard":
                    dist_hard[mn] = u_arr
                if seed == 42 and sp_k == "ood_5x_nh":
                    dist_nh[mn] = u_arr
                r["seed"] = seed; r["split"] = sp_k
                main_rows.append(r)
        if seed == 42:
            np.savez_compressed(
                RES_DIR / "ncs_v2_bm1_dist.npz",
                **{f"hard__{k}": v for k, v in dist_hard.items()},
                **{f"nh5x__{k}": v for k, v in dist_nh.items()},
            )

        for sp_k in ("id", "ood_5x_homog", "ood_5x_nh", "ood_hard"):
            print(f"  -- Seed {seed} | {sp_k.upper()} --")
            for r in [x for x in main_rows if x["seed"] == seed and x["split"] == sp_k]:
                print(f"     {r['model']:28s} | u={r['u_rel_l2_pct']:6.2f}% | lam={r['lam_rel_l2_pct']:6.2f}% | "
                      f"F1={r['active_f1_pct']:5.1f}% | Comp={r['max_comp_viol']:.1e} | PDE={r['pde_rel_res_pct']:6.2f}% | "
                      f"{r['gpu_ms']:5.2f}ms ({r['speedup_vs_pure_cpu']:5.1f}x)")

        # Zero-shot Cross-Resolution (32 -> 64 -> 128)
        sr_suite = [
            ("FNO-2D", m_fno, "direct", None),
            ("ScaleNorm-FNO", m_snf, "direct", None),
            ("Soft-KKT-FNO", m_sk, "soft_kkt", None),
            ("Schur-KKT-NO (BlackBox-IFT)", m_bb, "schur", None),
            ("Schur-KKT-NO (Phys-Guided)", m_pg, "schur", None),
            ("Schur-KKT-Hybrid (Exact GPU)", m_pg, "hybrid", {"max_outer": 8, "max_pcg": 45, "tol": 1e-10, "precond": "schur"}),
        ]
        for sr_k, (sp_d, c_ms) in splits_sr.items():
            bs_sr = 20 if "128" in sr_k else 50
            for mn, md, mo, hcfg in sr_suite:
                r = eval_model_v2(mn, md, sp_d, mo, c_ms, batch_size=bs_sr, hybrid_cfg=hcfg)
                r.pop("_u_arr", None)
                r["seed"] = seed; r["split"] = sr_k
                sr_rows.append(r)

        # Detailed GPU Hybrid Pareto & Preconditioner Benchmark on Seed 42 (64x64 Hard & 128x128 Hard!)
        if seed == 42:
            for sp_tag, (sp_d, c_ms), bsz in [
                ("64_ood_hard", splits_64["ood_hard"], 50),
                ("128_ood_hard", splits_sr["r128_hard"], 20),
            ]:
                # 1) Pure Surrogate (0 defect steps)
                r0 = eval_model_v2("Pure_Surrogate", m_pg, sp_d, "schur", c_ms, batch_size=bsz)
                r0.pop("_u_arr", None)
                r0["bench"] = sp_tag; r0["stage"] = "0_Surrogate"; hyb_rows.append(r0)
                # 2) Hybrid Schur-PCG with increasing PCG budget: 1, 3, 6, 12, Exact(tol=1e-10)
                for k_pcg, m_out, tol_v, lbl in [
                    (2,  1, 1e-12, "1_SchurPCG_2it"),
                    (5,  1, 1e-12, "2_SchurPCG_5it"),
                    (10, 2, 1e-12, "3_SchurPCG_10it"),
                    (50, 8, 1e-10, "4_SchurPCG_Exact1e-10"),
                ]:
                    rh = eval_model_v2(lbl, m_pg, sp_d, "hybrid", c_ms, batch_size=bsz,
                                       hybrid_cfg={"max_outer": m_out, "max_pcg": k_pcg, "tol": tol_v, "precond": "schur"})
                    rh.pop("_u_arr", None)
                    rh["bench"] = sp_tag; rh["stage"] = lbl; hyb_rows.append(rh)
                # 3) Classical GPU Baselines: Jacobi-Preconditioned GPU-CG-PDAS & Unpreconditioned GPU-CG-PDAS
                for prec, mpcg, lbl in [
                    ("jacobi", 600, "5_GPU_Jacobi_CG_PDAS"),
                    ("none",   600, "6_GPU_Unprec_CG_PDAS"),
                ]:
                    rc = eval_model_v2(lbl, None, sp_d, "gpu_cg_only", c_ms, batch_size=bsz,
                                       hybrid_cfg={"max_outer": 14, "max_pcg": mpcg, "tol": 1e-10, "precond": prec})
                    rc.pop("_u_arr", None)
                    rc["bench"] = sp_tag; rc["stage"] = lbl; hyb_rows.append(rc)

            print("\n  -- [Seed 42] GPU Hybrid Neuro-PDAS Pareto vs Classical GPU-CG-PDAS --")
            for rh in hyb_rows:
                print(f"     [{rh['bench']:12s}] {rh['stage']:22s} | u={rh['u_rel_l2_pct']:6.3f}% | lam={rh['lam_rel_l2_pct']:6.2f}% | "
                      f"PDE={rh['pde_rel_res_pct']:.2e}% | TrueKKT={rh['max_true_kkt_viol']:.1e} | "
                      f"outer={rh['avg_outer_pdas']:.1f}, pcg={rh['avg_pcg_iters']:5.1f} | {rh['gpu_ms']:6.2f}ms ({rh['speedup_vs_pure_cpu']:5.1f}x)")

        if not viz_saved:
            with torch.no_grad():
                sl = slice(0, 3)
                a64 = ds_main["ood_hard"]["a"][sl].to(DEVICE)
                f64 = ds_main["ood_hard"]["f"][sl].to(DEVICE)
                p64 = ds_main["ood_hard"]["psi"][sl].to(DEVICE)
                _, u_bb64, _, act_bb64, _, _ = m_bb(a64, f64, p64, grid64, exact_f64=True)
                _, u_pg64, _, act_pg64, Phi64, s64 = m_pg(a64, f64, p64, grid64, exact_f64=True)
                u_hyb64, lam_hyb64, act_hyb64, _, _ = gpu_hybrid_neuro_pdas(
                    a64.double(), f64.double(), p64.double(), u_pg64, act_pg64, Phi64.double(), s64.double(),
                    max_outer=6, max_pcg=35, tol_pde=1e-10, precond_mode="schur"
                )
                g128 = make_grid_t(128)
                a128 = ds_sr["r128_hard"]["a"][:2].to(DEVICE)
                f128 = ds_sr["r128_hard"]["f"][:2].to(DEVICE)
                p128 = ds_sr["r128_hard"]["psi"][:2].to(DEVICE)
                _, u_pg128, _, act_pg128, Phi128, s128 = m_pg(a128, f128, p128, g128, exact_f64=True)
                u_hyb128, _, act_hyb128, _, _ = gpu_hybrid_neuro_pdas(
                    a128.double(), f128.double(), p128.double(), u_pg128, act_pg128, Phi128.double(), s128.double(),
                    max_outer=8, max_pcg=45, tol_pde=1e-10, precond_mode="schur"
                )
                np.savez_compressed(
                    RES_DIR / "ncs_v2_bm1_viz.npz",
                    a64=ds_main["ood_hard"]["a"][sl].numpy(), psi64=ds_main["ood_hard"]["psi"][sl].numpy(),
                    u_gt64=ds_main["ood_hard"]["u"][sl].numpy(), act_gt64=ds_main["ood_hard"]["act"][sl].numpy(),
                    u_fno64=m_fno(a64, f64, p64, grid64).cpu().numpy(),
                    u_snf64=m_snf(a64, f64, p64, grid64).cpu().numpy(),
                    u_bb64=u_bb64.cpu().numpy().astype(np.float32),
                    u_pg64=u_pg64.cpu().numpy().astype(np.float32),
                    u_hyb64=u_hyb64.cpu().numpy().astype(np.float32),
                    act_hyb64=act_hyb64.cpu().numpy(),
                    psi128=ds_sr["r128_hard"]["psi"][:2].numpy(), u_gt128=ds_sr["r128_hard"]["u"][:2].numpy(),
                    u_fno128=m_fno(a128, f128, p128, g128).cpu().numpy(),
                    u_pg128=u_pg128.cpu().numpy().astype(np.float32),
                    u_hyb128=u_hyb128.cpu().numpy().astype(np.float32),
                )
            viz_saved = True

        pd.DataFrame(main_rows).to_csv(main_csv, index=False)
        pd.DataFrame(sr_rows).to_csv(sr_csv, index=False)
        if hyb_rows:
            pd.DataFrame(hyb_rows).to_csv(hyb_csv, index=False)

    # -------------------------------------------------------------------------
    # PART B: Strictly Controlled Black-Box Ablations + Rank Sweep + Data Efficiency (Seed 42)
    # -------------------------------------------------------------------------
    print("\n================ BM1 v2 PART B: STRICT BLACK-BOX ABLATIONS, RANK SWEEP & DATA EFF ================")
    abl_rows = []
    # 1. Strictly Black-Box Component Ablations (100% identical u*-only supervision & training loop!)
    for tag, mode_k in [
        ("BB_Full_IFT_SPD",      "blackbox_ift"),
        ("BB_NaiveLinear_NoIFT", "bb_naive_noift"),
        ("BB_FixedTiny_DiagS",   "bb_fixed_tiny_s"),
        ("BB_NonSPD_Asym",       "bb_nonspd_asym"),
    ]:
        set_seed(42)
        mod, _ = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode=mode_k, rank=128, epochs=100)
        for sp_k in ("id", "ood_5x_nh", "ood_hard"):
            sp_d, c_ms = splits_64[sp_k]
            r = eval_model_v2(tag, mod, sp_d, "schur", c_ms)
            r.pop("_u_arr", None)
            r["group"] = "blackbox_ablation"; r["param"] = tag; r["split"] = sp_k
            abl_rows.append(r)
        print(f"  [BB-Abl {tag:22s}] ID={abl_rows[-3]['u_rel_l2_pct']:6.2f}% | 5x-NH={abl_rows[-2]['u_rel_l2_pct']:6.2f}% | "
              f"Hard={abl_rows[-1]['u_rel_l2_pct']:6.2f}% | Comp={abl_rows[-1]['max_comp_viol']:.1e}")

    # 2. Spectral Rank Sweep (measuring BOTH pure surrogate error AND Hybrid PCG convergence speed!)
    for rk in (16, 32, 64, 96, 128, 160):
        set_seed(42)
        mod, _ = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode="physics_guided", rank=rk, epochs=90)
        sp_d, c_ms = splits_64["ood_hard"]
        r_s = eval_model_v2(f"Rank_r={rk}", mod, sp_d, "schur", c_ms); r_s.pop("_u_arr", None)
        r_h = eval_model_v2(f"Rank_r={rk}_Hyb", mod, sp_d, "hybrid", c_ms,
                            hybrid_cfg={"max_outer": 6, "max_pcg": 60, "tol": 1e-10, "precond": "schur"}); r_h.pop("_u_arr", None)
        r_s["group"] = "rank_sweep"; r_s["param"] = str(rk); r_s["split"] = "ood_hard"
        r_s["hyb_pcg_iters"] = r_h["avg_pcg_iters"]; r_s["hyb_gpu_ms"] = r_h["gpu_ms"]
        abl_rows.append(r_s)
        print(f"  [Rank r={rk:3d}] Surr Hard={r_s['u_rel_l2_pct']:5.2f}% (PDE={r_s['pde_rel_res_pct']:5.1f}%) | "
              f"Hybrid-Exact PCG iters={r_h['avg_pcg_iters']:4.1f} ({r_h['gpu_ms']:.2f} ms)")

    pd.DataFrame(abl_rows).to_csv(abl_csv, index=False)

    # 3. Data-Efficiency Curve (N_train = 100, 250, 500, 1000) — Apples-to-Apples Black-Box u*-only vs Baselines!
    de_rows = []
    for n_tr in (100, 250, 500, 1000):
        set_seed(42)
        m_f, _  = train_baseline_v2(DirectFNO2D(False).to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=90, n_sub=n_tr)
        m_sn, _ = train_baseline_v2(ScaleNormFNO2D().to(DEVICE), ds_main["train"], ds_main["val"], grid64, False, epochs=90, n_sub=n_tr)
        m_sk, _ = train_baseline_v2(DirectFNO2D(True).to(DEVICE), ds_main["train"], ds_main["val"], grid64, True, epochs=90, n_sub=n_tr)
        m_bb, _ = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode="blackbox_ift", rank=128, epochs=90, n_sub=n_tr)
        m_pg, _ = train_schur_v2(ds_main["train"], ds_main["val"], grid64, mode="physics_guided", rank=128, epochs=90, n_sub=n_tr)
        for mn, md, mo in [
            ("FNO-2D", m_f, "direct"), ("ScaleNorm-FNO", m_sn, "direct"),
            ("Soft-KKT-FNO", m_sk, "soft_kkt"), ("Schur-KKT (BlackBox-IFT)", m_bb, "schur"),
            ("Schur-KKT (Phys-Guided)", m_pg, "schur"),
        ]:
            for sp_k in ("id", "ood_5x_nh", "ood_hard"):
                sp_d, c_ms = splits_64[sp_k]
                r = eval_model_v2(mn, md, sp_d, mo, c_ms); r.pop("_u_arr", None)
                r["n_train"] = n_tr; r["split"] = sp_k; de_rows.append(r)
        print(f"  [DataEff N={n_tr:4d}] Hard: FNO={de_rows[-13]['u_rel_l2_pct']:5.1f}% | ScaleNorm={de_rows[-10]['u_rel_l2_pct']:5.1f}% | "
              f"SoftKKT={de_rows[-7]['u_rel_l2_pct']:5.1f}% | BB-IFT={de_rows[-4]['u_rel_l2_pct']:5.2f}% | Phys={de_rows[-1]['u_rel_l2_pct']:5.2f}%")
    pd.DataFrame(de_rows).to_csv(de_csv, index=False)

    print(f"\n[DONE BM1 v2] Total wall time = {(time.perf_counter()-t_all)/60:.1f} min!")


if __name__ == "__main__":
    main()
