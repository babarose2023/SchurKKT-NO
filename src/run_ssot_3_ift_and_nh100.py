#!/usr/bin/env python3
"""
SSOT Wave 3 — True Full-Graph Unrolled vs 1-Solve IFT + Full 100/100 Symmetric NH Hybrid
              + Honest Betti-SPD vs Non-SPD Ablation + Single-Pass 2D Exact-Adjoint Hybrid
==========================================================================================
Eliminates P2-03, P2-04, P2-07 (Table S4), P2-08 (NH 40/100 & Jacobi asymmetry), and P2-10 (2D FMG-VI):
  - Wave 3A: True Full-Graph Unrolled PGD (K=20,50,150,300, stable eta=1.6/Lmax) & FISTA (K=10,30,60)
             vs 1-Solve Exact IFT against float64 central finite-difference directional truth.
  - Wave 3B: Full 100/100 Finite-Strain Neo-Hookean Certified Hybrid & 100% Symmetric GPU Jacobi-Newton
             (identical tolerances tol_eq=1e-9, tol_kkt=1e-9, max_newton=40, max_pcg=700, beta_mix=0.70!).
  - Wave 3C: Matched-140-epoch Obstacle VI Black-Box Ablation reporting BOTH native PDAS-only (no IPM)
             AND SPD Woodbury-Mehrotra IPM fallback transparently for all SPD variants alongside
             Non-SPD Asymmetric (native LU-PDAS; SPD Cholesky IPM mathematically inapplicable).
  - Wave 3D: Single-pass 2D Hybrid Preconditioner Comparison (64^2 & 128^2 Obstacle OOD-Hard + Reynolds OOD-Tex):
             2-Lvl Neural-Schur V-Cycle vs Genuine Coarse-VI FMG-Warm Exact-Adjoint GMG vs Cold Exact-Adjoint GMG
             vs FCG-NO (ICML 2024) vs GPU Jacobi-CG-PDAS — ZERO cross-generation mixing!

Outputs strictly to results_ssot/:
  - ssot_ift_true_unrolled_audit.csv
  - ssot_neohookean_hybrid_full100.csv
  - ssot_obstacle_bb_ablation_honest.csv
  - ssot_2d_hybrid_comparison.csv
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram
from modern_no_baselines import gpu_fcgno_pdas_2d
from run_full_bm1_obstacle_vi import (
    DEVICE, set_seed, make_grid_t, rel_l2, apply_G_factor, woodbury_solve_active,
    apply_K_torch, FNO2dBackbone,
)
from run_ncs_v2_bm1 import get_v2_datasets, SchurKKTNO2DV2, train_schur_v2, apply_K_diag_torch
from run_full_bm3_reynolds_cavitation import get_ds as get_bm3_ds
from ncs_v2_hybrid_solver import solve_spd_lcp_woodbury_pdas_safe, gpu_hybrid_2lvl_neuro_pdas
from run_ncs_v3_trackA_neohookean import (
    NX, NY, LY, NDOF, M_CONT, build_nh_topo, get_nh_ds, build_gpu_nh_ops,
)
from run_ncs_v4_r2_trackA_tangent import (
    ExactTangentSchurKKTNO2D, project_coulomb_cone, per_sample_soccp_kkt,
)
from run_ncs_v2_bm2_friction import solve_frictional_soccp_gpu, soccp_kkt_violation
from run_ncs_v4_r5_r6_modern_and_audits import assemble_coarse_2d_fdm_batch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)


def estimate_Lmax_G(Phi: torch.Tensor, s: torch.Tensor, n_it: int = 12) -> torch.Tensor:
    B, N, _ = Phi.shape
    v = torch.ones((B, N), device=Phi.device, dtype=Phi.dtype)
    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
    with torch.no_grad():
        for _ in range(n_it):
            Gv = apply_G_factor(Phi, s, v)
            lam = (v * Gv).sum(dim=1)
            v = Gv / Gv.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return lam.clamp_min(1e-8)


# =============================================================================
# Wave 3A: True Full-Graph Unrolled PGD & FISTA vs 1-Solve Exact IFT
# =============================================================================
def run_true_unrolled_vs_ift():
    print("\n=== [Wave 3A] True Full-Graph Unrolled vs 1-Solve Exact IFT Audit (Obstacle 64^2 OOD-Hard) ===", flush=True)
    ds_main, _, _ = get_v2_datasets()
    g64 = make_grid_t(64)

    ckpt = DATA_DIR / "plan2_bm1_pg_seed42.pt"
    assert ckpt.exists(), f"Missing {ckpt}"
    m_schur = SchurKKTNO2DV2(rank=128).to(DEVICE)
    m_schur.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
    m_schur.eval()
    for p in m_schur.parameters():
        p.requires_grad_(False)

    sd = ds_main["ood_hard"]
    B = 8; N = 64 * 64
    a0 = sd["a"][:B].to(DEVICE).float()
    f0 = sd["f"][:B].to(DEVICE).float()
    p0 = sd["psi"][:B].to(DEVICE).float()
    u_tgt = sd["u"][:B].to(DEVICE).float() * 1.12

    # Compute exact float64 central finite-difference directional ground truth (zero float32 rounding noise!)
    import copy
    m_f64 = copy.deepcopy(m_schur).eval()
    for p in m_f64.parameters():
        p.data = p.data.to(torch.complex128 if p.data.is_complex() else torch.float64)
    m_f64._prior_cache = {}
    f0_64, p0_64, g64_64, ut_64 = f0.double(), p0.double(), g64.double(), u_tgt.double()
    def eval_loss_exact_f64(log_a_t64):
        with torch.no_grad():
            _, u_s, *_ = m_f64(torch.exp(log_a_t64), f0_64, p0_64, g64_64, exact_f64=True)
            return float(((u_s.double() - ut_64) ** 2).mean().item())

    set_seed(42)
    log_a_base = torch.log(a0).detach().clone()
    log_a_base64 = log_a_base.double()
    dirs = torch.randn((16, B, 64, 64), device=DEVICE, dtype=torch.float64)
    dirs = dirs / dirs.flatten(1).norm(dim=1).view(16, 1, 1, 1)
    eps_fd = 1e-6
    fd_projs = []
    for k in range(16):
        lp = eval_loss_exact_f64(log_a_base64 + eps_fd * dirs[k])
        lm = eval_loss_exact_f64(log_a_base64 - eps_fd * dirs[k])
        fd_projs.append((lp - lm) / (2.0 * eps_fd))
    fd_vec = torch.tensor(fd_projs, device=DEVICE, dtype=torch.float64)
    del m_f64; torch.cuda.empty_cache()
    print(f"  [FD Truth f64] 16 directional derivatives computed, ||fd||={fd_vec.norm().item():.4e}", flush=True)

    rows = []

    def check_grad_accuracy(g_est: torch.Tensor):
        est_projs = torch.stack([(g_est.double() * dirs[k].double()).sum() for k in range(16)])
        cos_fd = float(F.cosine_similarity(est_projs.unsqueeze(0), fd_vec.unsqueeze(0)).item())
        rel_fd = float(((est_projs - fd_vec).norm() / fd_vec.norm().clamp_min(1e-12)).item())
        return cos_fd, rel_fd

    import copy, gc
    # Re-create matched-precision float64 model for same-precision IFT verification
    m_f64_ift = copy.deepcopy(m_schur).eval()
    for p in m_f64_ift.parameters():
        p.data = p.data.to(torch.complex128 if p.data.is_complex() else torch.float64)
        p.requires_grad_(False)
    m_f64_ift._prior_cache = {}
    la_w = log_a_base64.clone().requires_grad_(True)
    _, u_w64, *_ = m_f64_ift(torch.exp(la_w), f0_64, p0_64, g64_64, exact_f64=True)
    ((u_w64 - ut_64) ** 2).mean().backward()
    del la_w, u_w64
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base_vram_f64 = torch.cuda.memory_allocated() / (1024.0 ** 2)
    t_fwd_sum = 0.0; t_bwd_sum = 0.0; n_rep = 5
    for _ in range(n_rep):
        la64 = log_a_base64.clone().requires_grad_(True)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _, u_s64, *_ = m_f64_ift(torch.exp(la64), f0_64, p0_64, g64_64, exact_f64=True)
        loss64 = ((u_s64 - ut_64) ** 2).mean()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        loss64.backward()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        t_fwd_sum += (t1 - t0) * 1000.0; t_bwd_sum += (t2 - t1) * 1000.0
        g_ift_f64 = la64.grad.detach().clone()
        del la64, u_s64, loss64
    vram_ift_f64 = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    cos_fd64, rel_fd64 = check_grad_accuracy(g_ift_f64)
    del m_f64_ift; gc.collect(); torch.cuda.empty_cache()

    # Warmup fp32-operator + f64-solve IFT
    la = log_a_base.clone().requires_grad_(True)
    _, u_w, *_ = m_schur(torch.exp(la), f0, p0, g64, exact_f64=True)
    ((u_w - u_tgt.double()) ** 2).mean().backward()
    del la, u_w
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base_vram = torch.cuda.memory_allocated() / (1024.0 ** 2)
    t_fwd_sum32 = 0.0; t_bwd_sum32 = 0.0
    for _ in range(n_rep):
        la = log_a_base.clone().requires_grad_(True)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        _, u_s, *_ = m_schur(torch.exp(la), f0, p0, g64, exact_f64=True)
        loss = ((u_s - u_tgt.double()) ** 2).mean()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(); t2 = time.perf_counter()
        t_fwd_sum32 += (t1 - t0) * 1000.0; t_bwd_sum32 += (t2 - t1) * 1000.0
        g_ift = la.grad.detach().clone()
        del la, u_s, loss
    vram_ift = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    cos_fd, rel_fd = check_grad_accuracy(g_ift)

    rows.append({
        "method": "1-Solve Exact IFT (Same-Prec f64, O(1) RAM)", "unroll_steps": 1,
        "cos_vs_fd_truth": cos_fd64, "rel_l2_vs_fd_truth": rel_fd64,
        "cos_vs_ift": float(F.cosine_similarity(g_ift_f64.flatten(), g_ift.flatten(), dim=0).item()),
        "rel_l2_vs_ift": float(((g_ift_f64.float() - g_ift).norm() / g_ift.norm().clamp_min(1e-12)).item()),
        "fwd_ms": t_fwd_sum / n_rep, "bwd_ms": t_bwd_sum / n_rep,
        "total_ms": (t_fwd_sum + t_bwd_sum) / n_rep,
        "base_vram_mb": base_vram_f64, "peak_vram_mb": vram_ift_f64,
        "delta_vram_mb": max(0.0, vram_ift_f64 - base_vram_f64),
    })
    rows.append({
        "method": "1-Solve Exact IFT (Ours, fp32 Op + f64 Solve)", "unroll_steps": 1,
        "cos_vs_fd_truth": cos_fd, "rel_l2_vs_fd_truth": rel_fd,
        "cos_vs_ift": 1.0, "rel_l2_vs_ift": 0.0,
        "fwd_ms": t_fwd_sum32 / n_rep, "bwd_ms": t_bwd_sum32 / n_rep,
        "total_ms": (t_fwd_sum32 + t_bwd_sum32) / n_rep,
        "base_vram_mb": base_vram, "peak_vram_mb": vram_ift,
        "delta_vram_mb": max(0.0, vram_ift - base_vram),
    })

    for K in [20, 50, 150, 300, 600]:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_vram_k = torch.cuda.memory_allocated() / (1024.0 ** 2)
        t_fwd_sum = 0.0; t_bwd_sum = 0.0
        for _ in range(n_rep):
            la = log_a_base.clone().requires_grad_(True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            Phi, s = m_schur.predict_operator(torch.exp(la), g64)
            Phi64, s64 = Phi.double(), s.double()
            ff = f0.double().reshape(B, N); pf = p0.double().reshape(B, N)
            u0 = apply_G_factor(Phi64, s64, ff); b = pf - u0
            Lmax = estimate_Lmax_G(Phi64, s64); eta = (1.6 / Lmax).unsqueeze(1)
            lam = torch.zeros_like(ff)
            for _ in range(K):
                grad_l = apply_G_factor(Phi64, s64, lam) - b
                lam = F.relu(lam - eta * grad_l)
            u_fin = u0 + apply_G_factor(Phi64, s64, lam)
            loss = ((u_fin.reshape(B, 64, 64) - u_tgt.double()) ** 2).mean()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            t_fwd_sum += (t1 - t0) * 1000.0; t_bwd_sum += (t2 - t1) * 1000.0
            g_k = la.grad.detach().clone()
            del la, Phi, s, Phi64, s64, u0, b, lam, u_fin, loss
        vram_k = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        c_fd, r_fd = check_grad_accuracy(g_k)
        c_if = float(F.cosine_similarity(g_k.flatten(), g_ift.flatten(), dim=0).item())
        r_if = float(((g_k - g_ift).norm() / g_ift.norm().clamp_min(1e-12)).item())
        rows.append({
            "method": f"True Unrolled PGD (K={K}, stable eta)", "unroll_steps": K,
            "cos_vs_fd_truth": c_fd, "rel_l2_vs_fd_truth": r_fd,
            "cos_vs_ift": c_if, "rel_l2_vs_ift": r_if,
            "fwd_ms": t_fwd_sum / n_rep, "bwd_ms": t_bwd_sum / n_rep,
            "total_ms": (t_fwd_sum + t_bwd_sum) / n_rep,
            "base_vram_mb": base_vram_k, "peak_vram_mb": vram_k,
            "delta_vram_mb": max(0.0, vram_k - base_vram_k),
        })

    for K in [10, 30, 60]:
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_vram_k = torch.cuda.memory_allocated() / (1024.0 ** 2)
        t_fwd_sum = 0.0; t_bwd_sum = 0.0
        for _ in range(n_rep):
            la = log_a_base.clone().requires_grad_(True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            Phi, s = m_schur.predict_operator(torch.exp(la), g64)
            Phi64, s64 = Phi.double(), s.double()
            ff = f0.double().reshape(B, N); pf = p0.double().reshape(B, N)
            u0 = apply_G_factor(Phi64, s64, ff); b = pf - u0
            Lmax = estimate_Lmax_G(Phi64, s64); eta = (1.5 / Lmax).unsqueeze(1)
            lam = torch.zeros_like(ff); y = lam.clone(); tk = 1.0
            for _ in range(K):
                grad_y = apply_G_factor(Phi64, s64, y) - b
                lam_next = F.relu(y - eta * grad_y)
                tk_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
                y = lam_next + ((tk - 1.0) / tk_next) * (lam_next - lam)
                lam = lam_next; tk = tk_next
            u_fin = u0 + apply_G_factor(Phi64, s64, lam)
            loss = ((u_fin.reshape(B, 64, 64) - u_tgt.double()) ** 2).mean()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            t_fwd_sum += (t1 - t0) * 1000.0; t_bwd_sum += (t2 - t1) * 1000.0
            g_k = la.grad.detach().clone()
            del la, Phi, s, Phi64, s64, u0, b, lam, y, u_fin, loss
        vram_k = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        c_fd, r_fd = check_grad_accuracy(g_k)
        c_if = float(F.cosine_similarity(g_k.flatten(), g_ift.flatten(), dim=0).item())
        r_if = float(((g_k - g_ift).norm() / g_ift.norm().clamp_min(1e-12)).item())
        rows.append({
            "method": f"True Unrolled FISTA (K={K}, Nesterov)", "unroll_steps": K,
            "cos_vs_fd_truth": c_fd, "rel_l2_vs_fd_truth": r_fd,
            "cos_vs_ift": c_if, "rel_l2_vs_ift": r_if,
            "fwd_ms": t_fwd_sum / n_rep, "bwd_ms": t_bwd_sum / n_rep,
            "total_ms": (t_fwd_sum + t_bwd_sum) / n_rep,
            "base_vram_mb": base_vram_k, "peak_vram_mb": vram_k,
            "delta_vram_mb": max(0.0, vram_k - base_vram_k),
        })

    df_ift = pd.DataFrame(rows)
    df_ift.to_csv(SSOT_DIR / "ssot_ift_true_unrolled_audit.csv", index=False)
    print(df_ift.to_string(index=False), flush=True)


def run_ift_vram_128():
    print("\n=== [Wave 3A-ext] Net Delta-VRAM(K) & Latency Scaling (64^2 vs 128^2, B=8) ===", flush=True)
    import gc
    ds_main, _, _ = get_v2_datasets()
    ckpt = DATA_DIR / "plan2_bm1_pg_seed42.pt"
    m_schur = SchurKKTNO2DV2(rank=128).to(DEVICE)
    m_schur.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
    m_schur.eval()
    for p in m_schur.parameters():
        p.requires_grad_(False)

    sd = ds_main["ood_hard"]
    B = 8
    a_base = sd["a"][:B].to(DEVICE).float()
    f_base = sd["f"][:B].to(DEVICE).float()
    p_base = sd["psi"][:B].to(DEVICE).float()
    u_base = sd["u"][:B].to(DEVICE).float() * 1.12

    vram_rows = []
    for n in (64, 128):
        g_n = make_grid_t(n)
        if n == 64:
            a_n, f_n, p_n, ut_n = a_base, f_base, p_base, u_base
        else:
            a_n = F.interpolate(a_base.unsqueeze(1), size=(n, n), mode="bilinear", align_corners=False).squeeze(1)
            f_n = F.interpolate(f_base.unsqueeze(1), size=(n, n), mode="bilinear", align_corners=False).squeeze(1)
            p_n = F.interpolate(p_base.unsqueeze(1), size=(n, n), mode="bilinear", align_corners=False).squeeze(1)
            ut_n = F.interpolate(u_base.unsqueeze(1), size=(n, n), mode="bilinear", align_corners=False).squeeze(1)
        la_base = torch.log(a_n.clamp_min(1e-4)).detach().clone()
        N = n * n

        # Warmup
        la = la_base.clone().requires_grad_(True)
        _, u_w, *_ = m_schur(torch.exp(la), f_n, p_n, g_n, exact_f64=True)
        ((u_w - ut_n.double()) ** 2).mean().backward()
        del la, u_w

        # 1-Solve Exact IFT
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
        n_rep = 4
        t_fwd = 0.0; t_bwd = 0.0
        for _ in range(n_rep):
            la = la_base.clone().requires_grad_(True)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _, u_s, *_ = m_schur(torch.exp(la), f_n, p_n, g_n, exact_f64=True)
            loss = ((u_s - ut_n.double()) ** 2).mean()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize(); t2 = time.perf_counter()
            t_fwd += (t1 - t0) * 1000.0; t_bwd += (t2 - t1) * 1000.0
            del la, u_s, loss
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        vram_rows.append({
            "resolution": f"{n}x{n}", "n_grid": n, "batch_size": B,
            "method": "1-Solve Exact IFT (O(1) RAM)", "unroll_steps": 1,
            "fwd_ms": t_fwd / n_rep, "bwd_ms": t_bwd / n_rep, "total_ms": (t_fwd + t_bwd) / n_rep,
            "base_vram_mb": base_mb, "peak_vram_mb": peak_mb, "delta_vram_mb": max(0.0, peak_mb - base_mb),
        })

        for K in [20, 50, 150, 300, 600, 1200]:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            base_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
            t_fwd = 0.0; t_bwd = 0.0
            for _ in range(n_rep):
                la = la_base.clone().requires_grad_(True)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                Phi, s = m_schur.predict_operator(torch.exp(la), g_n)
                Phi64, s64 = Phi.double(), s.double()
                ff = f_n.double().reshape(B, N); pf = p_n.double().reshape(B, N)
                u0 = apply_G_factor(Phi64, s64, ff); b = pf - u0
                Lmax = estimate_Lmax_G(Phi64, s64); eta = (1.6 / Lmax).unsqueeze(1)
                lam = torch.zeros_like(ff)
                for _ in range(K):
                    grad_l = apply_G_factor(Phi64, s64, lam) - b
                    lam = F.relu(lam - eta * grad_l)
                u_fin = u0 + apply_G_factor(Phi64, s64, lam)
                loss = ((u_fin.reshape(B, n, n) - ut_n.double()) ** 2).mean()
                torch.cuda.synchronize(); t1 = time.perf_counter()
                loss.backward()
                torch.cuda.synchronize(); t2 = time.perf_counter()
                t_fwd += (t1 - t0) * 1000.0; t_bwd += (t2 - t1) * 1000.0
                del la, Phi, s, Phi64, s64, u0, b, lam, u_fin, loss
            peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            vram_rows.append({
                "resolution": f"{n}x{n}", "n_grid": n, "batch_size": B,
                "method": f"True Unrolled PGD (K={K})", "unroll_steps": K,
                "fwd_ms": t_fwd / n_rep, "bwd_ms": t_bwd / n_rep, "total_ms": (t_fwd + t_bwd) / n_rep,
                "base_vram_mb": base_mb, "peak_vram_mb": peak_mb, "delta_vram_mb": max(0.0, peak_mb - base_mb),
            })

    df_vram = pd.DataFrame(vram_rows)
    df_vram.to_csv(SSOT_DIR / "ssot_ift_vram_128.csv", index=False)
    print(df_vram.to_string(index=False), flush=True)


# =============================================================================
# Wave 3B: Full 100/100 Symmetric Finite-Strain Neo-Hookean Hybrid vs Jacobi-Newton
# =============================================================================
def _run_nh_stage_sym(E64, f_ext, psi64, mu64, u_init, lam_init, mod_tan, gxy, ym,
                      eval_nh_gpu, apply_Ktan, fmask, top_n, precond="schur_2lvl",
                      max_newton=40, max_pcg=700, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70, m_aa=5):
    """100% Symmetric Newton-SOCCP stage: IDENTICAL tol_eq, tol_kkt, max_newton, max_pcg, and beta_mix for both solvers!"""
    B = E64.shape[0]
    u = u_init.clone()
    lam = project_coulomb_cone(lam_init.clone(), mu64)
    E32 = E64.float()

    def build_res_force(f_int_v, lam_v):
        rhs = f_ext - f_int_v
        rhs[:, 2 * top_n + 1] -= lam_v[:, :, 0]
        rhs[:, 2 * top_n]     -= lam_v[:, :, 1]
        return rhs * fmask.unsqueeze(0)

    def pcg_tan(K_e8, diagK, rhs, Phi64, s64, tol_p=1e-11):
        W = (0.45 / diagK.clamp_min(1e-12)) * fmask.unsqueeze(0)
        fn = rhs.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if precond == "schur_2lvl" and Phi64 is not None:
            def apply_B(rv):
                Wr = W * rv
                r1 = (rv - apply_Ktan(K_e8, Wr)) * fmask.unsqueeze(0)
                ec = apply_G_factor(Phi64, s64, r1) * fmask.unsqueeze(0)
                return (Wr + ec + W * (r1 - apply_Ktan(K_e8, ec))) * fmask.unsqueeze(0)
        else:
            invD = (1.0 / diagK.clamp_min(1e-12)) * fmask.unsqueeze(0)
            def apply_B(rv):
                return invD * rv
        x = torch.zeros_like(rhs); r = rhs.clone(); z = apply_B(r); p = z.clone()
        rz = (r * z).sum(dim=1, keepdim=True)
        its = 0
        for it in range(1, max_pcg + 1):
            its = it
            Ap = apply_Ktan(K_e8, p)
            pAp = (p * Ap).sum(dim=1, keepdim=True)
            good = (pAp > 1e-28) & (rz > 1e-30)
            if not good.any():
                break
            al = torch.where(good, rz / pAp.clamp_min(1e-28), torch.zeros_like(rz))
            x = x + al * p
            r = r - al * Ap
            if (it % 4 == 0) or (it == max_pcg):
                if (r.norm(dim=1, keepdim=True) / fn).max().item() < tol_p:
                    break
            z = apply_B(r)
            rz_n = (r * z).sum(dim=1, keepdim=True)
            beta = torch.where(good & (rz.abs() > 1e-30), rz_n / rz.clamp_min(1e-30), torch.zeros_like(rz))
            p = torch.where(good, z + beta * p, torch.zeros_like(p))
            rz = torch.where(good, rz_n, rz)
        return x, its

    X_hist = [[] for _ in range(B)]; G_hist = [[] for _ in range(B)]
    tot_newt = 0; tot_pcg = 0; res_max = 1.0

    for k in range(1, max_newton + 1):
        tot_newt = k
        f_int, K_e8, diagK, mJ = eval_nh_gpu(E64, u)
        db = torch.stack([diagK[:, 2 * top_n + 1], diagK[:, 2 * top_n]], dim=-1).reshape(B, 2 * M_CONT)
        D_inv_b = torch.diag_embed(1.0 / db.clamp_min(1e-8))
        if precond == "schur_2lvl" and mod_tan is not None:
            Phi, s, _, _, G_b, _ = mod_tan.predict_tangent_operator(E32, u.reshape(B, NY, NX, 2).float(), gxy, ym)
            Phi64, s64 = Phi.double(), s.double()
            G_eff = 1.30 * G_b.double() + 0.35 * D_inv_b
        else:
            Phi64, s64 = None, None
            G_eff = 3.5 * D_inv_b

        r_bulk = build_res_force(f_int, lam)
        tol_in = max(1e-12, min(1e-3, 0.02 * res_max)) if k > 1 else 1e-4
        du_b, it1 = pcg_tan(K_e8, diagK, r_bulk, Phi64, s64, tol_p=tol_in)
        tot_pcg += it1

        al_s = torch.ones((B, 1), dtype=torch.float64, device=DEVICE)
        accepted = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        u_next = u.clone()
        for _ in range(14):
            rem = ~accepted
            if not rem.any(): break
            u_try = u + al_s * du_b
            f_try, _, _, mJt = eval_nh_gpu(E64, u_try)
            ok = rem & (mJt > 0.16) & torch.isfinite(f_try).all(dim=1)
            if ok.any():
                u_next = torch.where(ok.unsqueeze(1), u_try, u_next)
                accepted = accepted | ok
            al_s = torch.where(accepted.unsqueeze(1), al_s, 0.5 * al_s)
        u = u_next

        f_int2, _, _, _ = eval_nh_gpu(E64, u)
        r_chk = build_res_force(f_int2, lam)
        den = torch.maximum(f_ext.norm(dim=1), f_int2.norm(dim=1)).clamp_min(1e-10)
        eq_vec = r_chk.norm(dim=1) / den
        ub = torch.stack([u[:, 2 * top_n + 1], u[:, 2 * top_n]], dim=-1)
        kkt_vec = per_sample_soccp_kkt(ub, lam, psi64, mu64)
        res_max = float(max(eq_vec.max().item(), kkt_vec.max().item()))
        if eq_vec.max().item() < tol_eq and kkt_vec.max().item() < tol_kkt:
            break

        G_lam = torch.bmm(G_eff, lam.reshape(B, 2 * M_CONT, 1)).reshape(B, M_CONT, 2)
        d_k = ub + G_lam
        b_eff = torch.cat([(d_k[:, :, 0] - psi64).unsqueeze(-1), d_k[:, :, 1:]], dim=-1)
        lam_T, _, _ = solve_frictional_soccp_gpu(G_eff, b_eff, mu64, d=2, max_ssn=22, exact_f64=True)

        lam_next = lam.clone()
        g_all = (lam_T - lam).reshape(B, 2 * M_CONT)
        x_all = lam.reshape(B, 2 * M_CONT)
        for bi in range(B):
            if eq_vec[bi].item() < tol_eq and kkt_vec[bi].item() < tol_kkt:
                continue
            xi = x_all[bi]; gi = g_all[bi]
            X_hist[bi].append(xi.clone()); G_hist[bi].append(gi.clone())
            if len(X_hist[bi]) > m_aa:
                X_hist[bi].pop(0); G_hist[bi].pop(0)
            mk = len(X_hist[bi])
            if mk >= 2 and k >= 2:
                dG = torch.stack([G_hist[bi][j + 1] - G_hist[bi][j] for j in range(mk - 1)], dim=1)
                dX = torch.stack([X_hist[bi][j + 1] - X_hist[bi][j] for j in range(mk - 1)], dim=1)
                A_aa = dG.T @ dG
                tr = torch.diagonal(A_aa).abs().max().clamp_min(1e-24)
                A_aa = A_aa + (1e-10 * tr) * torch.eye(mk - 1, dtype=torch.float64, device=DEVICE)
                try:
                    gamma = torch.linalg.solve(A_aa, dG.T @ gi)
                    x_aa = xi + beta_mix * gi - (dX + beta_mix * dG) @ gamma
                    if torch.isfinite(x_aa).all() and (x_aa - xi).norm() <= 6.0 * (beta_mix * gi).norm().clamp_min(1e-14):
                        lam_next[bi] = x_aa.reshape(M_CONT, 2)
                    else:
                        X_hist[bi].clear(); G_hist[bi].clear()
                        lam_next[bi] = (xi + beta_mix * gi).reshape(M_CONT, 2)
                except Exception:
                    X_hist[bi].clear(); G_hist[bi].clear()
                    lam_next[bi] = (xi + beta_mix * gi).reshape(M_CONT, 2)
            else:
                lam_next[bi] = (xi + beta_mix * gi).reshape(M_CONT, 2)
        lam = project_coulomb_cone(lam_next, mu64)
    return u, lam, eq_vec, kkt_vec, tot_newt, tot_pcg


def solve_nh_sym_homotopy(E_b, f_b, psi_b, mu_b, u_init, lam_init, mod_tan, gxy, ym,
                          eval_nh_gpu, apply_Ktan, fmask, top_n, precond="schur_2lvl",
                          max_newton=40, max_pcg=700, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70):
    B = E_b.shape[0]
    E64 = E_b.double()
    f_ext = torch.zeros((B, NDOF), dtype=torch.float64, device=DEVICE)
    f_ext[:, 2 * top_n + 1] = f_b[:, :, 0].double()
    f_ext[:, 2 * top_n]     = f_b[:, :, 1].double()
    psi64 = psi_b.double()
    mu64 = mu_b.reshape(B, 1).double()

    u = u_init.reshape(B, NDOF).double() * fmask.unsqueeze(0)
    lam = lam_init.reshape(B, M_CONT, 2).double()
    for _ in range(8):
        _, _, _, mJ0 = eval_nh_gpu(E64, u)
        bad0 = mJ0 < 0.28
        if not bad0.any(): break
        u[bad0] *= 0.72; lam[bad0] *= 0.72

    u, lam, eq_v, kkt_v, n_newt, n_pcg = _run_nh_stage_sym(
        E64, f_ext, psi64, mu64, u, lam, mod_tan, gxy, ym, eval_nh_gpu, apply_Ktan, fmask, top_n,
        precond=precond, max_newton=max_newton, max_pcg=max_pcg, tol_eq=tol_eq, tol_kkt=tol_kkt, beta_mix=beta_mix,
    )
    bad = (eq_v > tol_eq) | (kkt_v > tol_kkt)
    if bad.any():
        idx = torch.where(bad)[0]
        Eb_s, fe_s, ps_s, mu_s = E64[idx], f_ext[idx], psi64[idx], mu64[idx]
        u_s = torch.zeros_like(u[idx]); lam_s = torch.zeros_like(lam[idx])
        for s_load in (0.20, 0.45, 0.70, 0.88, 1.00):
            psi_c = torch.where(ps_s < 0.0, s_load * ps_s, ps_s)
            t_st = 1e-6 if s_load < 1.0 else tol_eq
            u_s, lam_s, _, _, nn_s, np_s = _run_nh_stage_sym(
                Eb_s, s_load * fe_s, psi_c, mu_s, u_s, lam_s, mod_tan, gxy, ym, eval_nh_gpu, apply_Ktan, fmask, top_n,
                precond=precond, max_newton=28 if s_load < 1.0 else 100, max_pcg=max_pcg, tol_eq=t_st, tol_kkt=t_st, beta_mix=beta_mix,
            )
            n_newt += nn_s * len(idx) / B; n_pcg += np_s * len(idx) / B
        u[idx] = u_s; lam[idx] = lam_s
    return u.reshape(B, NY, NX, 2), lam, float(n_newt), float(n_pcg)


def _run_nh_stage_direct_chol(E64, f_ext, psi64, mu64, u_init, lam_init, edof_t, fmask, top_n,
                              ndof, m_cont, max_newton=40, tol_eq=1e-9, tol_kkt=1e-9,
                              beta_mix=0.70, m_aa=5, eval_nh_fn=None):
    """GPU Batched Exact Direct Cholesky-Schur Newton-SOCCP stage (zero iterative PCG, exact Delassus G_tan = E_c^T K^{-1} E_c)."""
    B = E64.shape[0]
    u = u_init.clone()
    lam = project_coulomb_cone(lam_init.clone(), mu64)
    ii_e, jj_e = torch.meshgrid(torch.arange(8, device=DEVICE), torch.arange(8, device=DEVICE), indexing="ij")
    flat_idx = (edof_t[:, ii_e.reshape(-1)] * ndof + edof_t[:, jj_e.reshape(-1)]).reshape(-1)
    dir_diag = torch.diag(1.0 - fmask).unsqueeze(0)  # (1, ndof, ndof)
    E_c = torch.zeros((ndof, 2 * m_cont), dtype=torch.float64, device=DEVICE)
    for c_i in range(m_cont):
        E_c[2 * top_n[c_i] + 1, 2 * c_i] = 1.0
        E_c[2 * top_n[c_i],     2 * c_i + 1] = 1.0
    E_c_b = E_c.unsqueeze(0).expand(B, -1, -1)

    def build_res_force(f_int_v, lam_v):
        rhs = f_ext - f_int_v
        rhs[:, 2 * top_n + 1] -= lam_v[:, :, 0]
        rhs[:, 2 * top_n]     -= lam_v[:, :, 1]
        return rhs * fmask.unsqueeze(0)

    X_hist = [[] for _ in range(B)]; G_hist = [[] for _ in range(B)]
    tot_newt = 0
    for k in range(1, max_newton + 1):
        tot_newt = k
        f_int, K_e8, _, _ = eval_nh_fn(E64, u)
        K_flat = torch.zeros((B, ndof * ndof), dtype=torch.float64, device=DEVICE)
        K_flat.scatter_add_(1, flat_idx.unsqueeze(0).expand(B, -1), K_e8.reshape(B, -1))
        K_mat = K_flat.reshape(B, ndof, ndof)
        K_mat = K_mat * fmask.view(1, ndof, 1) * fmask.view(1, 1, ndof) + dir_diag

        r_bulk = build_res_force(f_int, lam)
        L_chol, info = torch.linalg.cholesky_ex(K_mat)
        rhs_stack = torch.cat([r_bulk.unsqueeze(-1), E_c_b], dim=-1)  # (B, ndof, 1 + 2*m_cont)
        if (info == 0).all():
            sol_stack = torch.cholesky_solve(rhs_stack, L_chol)
        else:
            sol_stack = torch.linalg.solve(K_mat, rhs_stack)
        du_b = sol_stack[:, :, 0]
        G_exact = torch.bmm(E_c_b.transpose(1, 2), sol_stack[:, :, 1:])

        al_s = torch.ones((B, 1), dtype=torch.float64, device=DEVICE)
        accepted = torch.zeros(B, dtype=torch.bool, device=DEVICE)
        u_next = u.clone()
        for _ in range(14):
            rem = ~accepted
            if not rem.any(): break
            u_try = u + al_s * du_b
            f_try, _, _, mJt = eval_nh_fn(E64, u_try)
            ok = rem & (mJt > 0.16) & torch.isfinite(f_try).all(dim=1)
            if ok.any():
                u_next = torch.where(ok.unsqueeze(1), u_try, u_next)
                accepted = accepted | ok
            al_s = torch.where(accepted.unsqueeze(1), al_s, 0.5 * al_s)
        u = u_next

        f_int2, _, _, _ = eval_nh_fn(E64, u)
        r_chk = build_res_force(f_int2, lam)
        den = torch.maximum(f_ext.norm(dim=1), f_int2.norm(dim=1)).clamp_min(1e-10)
        eq_vec = r_chk.norm(dim=1) / den
        ub = torch.stack([u[:, 2 * top_n + 1], u[:, 2 * top_n]], dim=-1)
        kkt_vec = per_sample_soccp_kkt(ub, lam, psi64, mu64)
        if eq_vec.max().item() < tol_eq and kkt_vec.max().item() < tol_kkt:
            break

        G_lam = torch.bmm(G_exact, lam.reshape(B, 2 * m_cont, 1)).reshape(B, m_cont, 2)
        d_k = ub + G_lam
        b_eff = torch.cat([(d_k[:, :, 0] - psi64).unsqueeze(-1), d_k[:, :, 1:]], dim=-1)
        lam_T, _, _ = solve_frictional_soccp_gpu(G_exact, b_eff, mu64, d=2, max_ssn=22, exact_f64=True)

        lam_next = lam.clone()
        g_all = (lam_T - lam).reshape(B, 2 * m_cont)
        x_all = lam.reshape(B, 2 * m_cont)
        for bi in range(B):
            if eq_vec[bi].item() < tol_eq and kkt_vec[bi].item() < tol_kkt:
                continue
            xi = x_all[bi]; gi = g_all[bi]
            X_hist[bi].append(xi.clone()); G_hist[bi].append(gi.clone())
            if len(X_hist[bi]) > m_aa:
                X_hist[bi].pop(0); G_hist[bi].pop(0)
            mk = len(X_hist[bi])
            if mk >= 2 and k >= 2:
                dG = torch.stack([G_hist[bi][j + 1] - G_hist[bi][j] for j in range(mk - 1)], dim=1)
                dX = torch.stack([X_hist[bi][j + 1] - X_hist[bi][j] for j in range(mk - 1)], dim=1)
                A_aa = dG.T @ dG
                tr = torch.diagonal(A_aa).abs().max().clamp_min(1e-24)
                A_aa = A_aa + (1e-10 * tr) * torch.eye(mk - 1, dtype=torch.float64, device=DEVICE)
                try:
                    gamma = torch.linalg.solve(A_aa, dG.T @ gi)
                    x_aa = xi + beta_mix * gi - (dX + beta_mix * dG) @ gamma
                    if torch.isfinite(x_aa).all() and (x_aa - xi).norm() <= 6.0 * (beta_mix * gi).norm().clamp_min(1e-14):
                        lam_next[bi] = x_aa.reshape(m_cont, 2)
                    else:
                        X_hist[bi].clear(); G_hist[bi].clear()
                        lam_next[bi] = (xi + beta_mix * gi).reshape(m_cont, 2)
                except Exception:
                    X_hist[bi].clear(); G_hist[bi].clear()
                    lam_next[bi] = (xi + beta_mix * gi).reshape(m_cont, 2)
            else:
                lam_next[bi] = (xi + beta_mix * gi).reshape(m_cont, 2)
        lam = project_coulomb_cone(lam_next, mu64)
    return u, lam, eq_vec, kkt_vec, tot_newt


def solve_nh_direct_cholesky(E_b, f_b, psi_b, mu_b, edof_t, eval_nh_fn, fmask, top_n,
                             nx=NX, ny=NY, max_newton=40, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70):
    B = E_b.shape[0]; ndof = 2 * nx * ny; m_cont = nx
    E64 = E_b.double()
    f_ext = torch.zeros((B, ndof), dtype=torch.float64, device=DEVICE)
    f_ext[:, 2 * top_n + 1] = f_b[:, :, 0].double()
    f_ext[:, 2 * top_n]     = f_b[:, :, 1].double()
    psi64 = psi_b.double()
    mu64 = mu_b.reshape(B, 1).double()
    u = torch.zeros((B, ndof), dtype=torch.float64, device=DEVICE)
    lam = torch.zeros((B, m_cont, 2), dtype=torch.float64, device=DEVICE)
    u, lam, eq_v, kkt_v, n_newt = _run_nh_stage_direct_chol(
        E64, f_ext, psi64, mu64, u, lam, edof_t, fmask, top_n, ndof, m_cont,
        max_newton=max_newton, tol_eq=tol_eq, tol_kkt=tol_kkt, beta_mix=beta_mix, eval_nh_fn=eval_nh_fn,
    )
    bad = (eq_v > tol_eq) | (kkt_v > tol_kkt)
    if bad.any():
        idx = torch.where(bad)[0]
        Eb_s, fe_s, ps_s, mu_s = E64[idx], f_ext[idx], psi64[idx], mu64[idx]
        u_s = torch.zeros_like(u[idx]); lam_s = torch.zeros_like(lam[idx])
        for s_load in (0.20, 0.45, 0.70, 0.88, 1.00):
            psi_c = torch.where(ps_s < 0.0, s_load * ps_s, ps_s)
            t_st = 1e-6 if s_load < 1.0 else tol_eq
            u_s, lam_s, _, _, nn_s = _run_nh_stage_direct_chol(
                Eb_s, s_load * fe_s, psi_c, mu_s, u_s, lam_s, edof_t, fmask, top_n, ndof, m_cont,
                max_newton=28 if s_load < 1.0 else 100, tol_eq=t_st, tol_kkt=t_st, beta_mix=beta_mix, eval_nh_fn=eval_nh_fn,
            )
            n_newt += nn_s * len(idx) / B
        u[idx] = u_s; lam[idx] = lam_s
    return u.reshape(B, ny, nx, 2), lam, float(n_newt), 0.0


def run_neohookean_full100_hybrid():
    print("\n=== [Wave 3B] Full 100/100 Symmetric Finite-Strain Neo-Hookean Hybrid vs Jacobi-Newton ===", flush=True)
    ds = get_nh_ds()
    topo = build_nh_topo()
    eval_nh_gpu, apply_Ktan, fmask, top_n = build_gpu_nh_ops(topo)
    gxy = torch.stack([torch.from_numpy(topo["X"].astype(np.float32)),
                       torch.from_numpy(topo["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym = torch.from_numpy((topo["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)

    ckpt = DATA_DIR / "ncs_v4_trackA_seed42_tan.pt"
    assert ckpt.exists(), f"Missing {ckpt}"
    mod_tan = ExactTangentSchurKKTNO2D(rank=56, width=48, state_dependent=True).to(DEVICE)
    mod_tan.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    mod_tan.eval()

    rows = []
    for spn in ("id", "ood_deep_nh", "ood_mu", "ood_hard"):
        sd = ds[spn]
        Eb, fb, pb, mub, ub_gt, lb_gt = [sd[k].to(DEVICE) for k in ("E","f","psi","mu","u","lam")]
        B = len(Eb)  # FULL 100/100 SAMPLES!
        cpu_ms = float(sd["cpu_ms"])
        f_ext_v = torch.zeros((B, NDOF), dtype=torch.float64, device=DEVICE)
        f_ext_v[:, 2 * top_n + 1] = fb[:, :, 0].double()
        f_ext_v[:, 2 * top_n]     = fb[:, :, 1].double()

        with torch.no_grad():
            # Warmup BOTH surrogate AND Newton-SOCCP GPU kernels before timing ANY split!
            uw_t, lw_t, _, _, _ = mod_tan.incremental_predict(Eb[:2], fb[:2], pb[:2], mub[:2], gxy, ym, exact_f64=True, n_steps=3)
            if spn == "id":
                solve_nh_sym_homotopy(Eb[:2], fb[:2], pb[:2], mub[:2], uw_t, lw_t, mod_tan, gxy, ym, eval_nh_gpu, apply_Ktan, fmask, top_n, precond="schur_2lvl", max_newton=2, max_pcg=20)
                solve_nh_sym_homotopy(Eb[:2], fb[:2], pb[:2], mub[:2], torch.zeros_like(uw_t), torch.zeros_like(lw_t), None, gxy, ym, eval_nh_gpu, apply_Ktan, fmask, top_n, precond="jacobi", max_newton=2, max_pcg=20)
                edof_t = torch.from_numpy(topo["edof"]).to(device=DEVICE, dtype=torch.long)
                solve_nh_direct_cholesky(Eb[:2], fb[:2], pb[:2], mub[:2], edof_t, eval_nh_gpu, fmask, top_n, max_newton=2)
            edof_t = torch.from_numpy(topo["edof"]).to(device=DEVICE, dtype=torch.long)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            u_tan, l_tan, _, _, _ = mod_tan.incremental_predict(Eb, fb, pb, mub, gxy, ym, exact_f64=True, n_steps=3)
            torch.cuda.synchronize(); t_surr = 1000.0 * (time.perf_counter() - t0) / B

            uh_l, lh_l = [], []; nn_h_sum = 0.0; np_h_sum = 0.0
            torch.cuda.synchronize(); t1 = time.perf_counter()
            for ci in range(0, B, 50):
                uh_c, lh_c, nn_c, np_c = solve_nh_sym_homotopy(
                    Eb[ci:ci+50], fb[ci:ci+50], pb[ci:ci+50], mub[ci:ci+50],
                    u_tan[ci:ci+50], l_tan[ci:ci+50], mod_tan, gxy, ym,
                    eval_nh_gpu, apply_Ktan, fmask, top_n,
                    precond="schur_2lvl", max_newton=40, max_pcg=700, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70,
                )
                uh_l.append(uh_c); lh_l.append(lh_c)
                nn_h_sum += nn_c * len(uh_c); np_h_sum += np_c * len(uh_c)
            torch.cuda.synchronize(); t_hyb = t_surr + 1000.0 * (time.perf_counter() - t1) / B
            uh = torch.cat(uh_l, dim=0); lh = torch.cat(lh_l, dim=0)

            uj_l, lj_l = [], []; nn_j_sum = 0.0; np_j_sum = 0.0
            torch.cuda.synchronize(); t2 = time.perf_counter()
            for ci in range(0, B, 50):
                uj_c, lj_c, nn_c, np_c = solve_nh_sym_homotopy(
                    Eb[ci:ci+50], fb[ci:ci+50], pb[ci:ci+50], mub[ci:ci+50],
                    torch.zeros_like(u_tan[ci:ci+50]), torch.zeros_like(l_tan[ci:ci+50]), None, gxy, ym,
                    eval_nh_gpu, apply_Ktan, fmask, top_n,
                    precond="jacobi", max_newton=40, max_pcg=700, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70,
                )
                uj_l.append(uj_c); lj_l.append(lj_c)
                nn_j_sum += nn_c * len(uj_c); np_j_sum += np_c * len(uj_c)
            torch.cuda.synchronize(); t_jac = 1000.0 * (time.perf_counter() - t2) / B
            uj = torch.cat(uj_l, dim=0); lj = torch.cat(lj_l, dim=0)

            uc_l, lc_l = [], []; nn_c_sum = 0.0
            torch.cuda.synchronize(); t3 = time.perf_counter()
            for ci in range(0, B, 50):
                uc_c, lc_c, nn_cc, _ = solve_nh_direct_cholesky(
                    Eb[ci:ci+50], fb[ci:ci+50], pb[ci:ci+50], mub[ci:ci+50],
                    edof_t, eval_nh_gpu, fmask, top_n,
                    max_newton=40, tol_eq=1e-9, tol_kkt=1e-9, beta_mix=0.70,
                )
                uc_l.append(uc_c); lc_l.append(lc_c)
                nn_c_sum += nn_cc * len(uc_c)
            torch.cuda.synchronize(); t_chol = 1000.0 * (time.perf_counter() - t3) / B
            uc = torch.cat(uc_l, dim=0); lc = torch.cat(lc_l, dim=0)

            for mname, up64, lp64, gms, nn_m, np_m in [
                ("2-Lvl Tangent Hybrid Exact (GPU, 100/100)",         uh, lh, t_hyb,  nn_h_sum / B, np_h_sum / B),
                ("GPU Jacobi-Newton-SOCCP (Symmetric, 100/100)",      uj, lj, t_jac,  nn_j_sum / B, np_j_sum / B),
                ("GPU Batched Direct Cholesky-Schur (Exact, 100/100)",uc, lc, t_chol, nn_c_sum / B, 0.0),
            ]:
                ug = ub_gt.double(); lg = lb_gt.double()
                u_per = (up64 - ug).flatten(1).norm(dim=1) / ug.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
                l_err = float(rel_l2(lp64, lg).item() * 100.0)
                ub_top = torch.stack([up64[:, -1, :, 1], up64[:, -1, :, 0]], dim=-1)
                kkt_v, cone_v = soccp_kkt_violation(ub_top, lp64, pb.double(), mub.reshape(B, 1).double(), d=2)
                kkt_per = per_sample_soccp_kkt(ub_top, lp64, pb.double(), mub.reshape(B, 1).double())
                f_int_v, _, _, min_J = eval_nh_gpu(Eb.double(), up64.reshape(B, NDOF))
                r_pk = f_ext_v - f_int_v
                r_pk[:, 2 * top_n + 1] -= lp64[:, :, 0]
                r_pk[:, 2 * top_n]     -= lp64[:, :, 1]
                r_pk = r_pk * fmask.unsqueeze(0)
                den = torch.maximum(f_ext_v.norm(dim=1), f_int_v.norm(dim=1)).clamp_min(1e-10)
                pk_per = r_pk.norm(dim=1) / den
                conv_1e9 = 100.0 * float(((pk_per <= 1e-9) & (kkt_per <= 1e-9) & (min_J > 0.05)).float().mean().item())
                conv_1e8 = 100.0 * float(((pk_per <= 1e-8) & (kkt_per <= 1e-8) & (min_J > 0.05)).float().mean().item())
                rows.append({
                    "split": spn, "n_samples": B, "model": mname,
                    "u_rel_l2_pct": float(u_per.mean().item()), "lam_rel_l2_pct": l_err,
                    "max_soccp_kkt": kkt_v, "max_cone_viol": cone_v,
                    "pk_bulk_eq_pct": float(pk_per.mean().item() * 100.0),
                    "pk_bulk_eq_max_pct": float(pk_per.max().item() * 100.0),
                    "min_J": float(min_J.min().item()),
                    "conv_rate_pct": conv_1e9, "conv_1e8_pct": conv_1e8,
                    "newton_iters": nn_m, "pcg_iters": np_m, "gpu_ms": gms, "cpu_ms": cpu_ms,
                })

    df_nh = pd.DataFrame(rows)
    df_nh.to_csv(SSOT_DIR / "ssot_neohookean_hybrid_full100.csv", index=False)
    print(df_nh[["split","n_samples","model","u_rel_l2_pct","pk_bulk_eq_pct","max_soccp_kkt","conv_rate_pct","gpu_ms","cpu_ms"]].to_string(index=False), flush=True)


def build_nh_topo_grid(nx: int, ny: int):
    hx, hy = 1.0 / (nx - 1), LY / (ny - 1)
    ndof = 2 * nx * ny
    nat = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    dN_gp = []
    for xi in gp:
        for eta in gp:
            dNx = 0.25 * nat[:, 0] * (1.0 + nat[:, 1] * eta) * (2.0 / hx)
            dNy = 0.25 * nat[:, 1] * (1.0 + nat[:, 0] * xi) * (2.0 / hy)
            dN_gp.append(np.stack([dNx, dNy], axis=1))
    dN_gp = np.stack(dN_gp, axis=0)
    w_gp = 0.25 * hx * hy
    edof = np.asarray([[2*(j*nx+i), 2*(j*nx+i)+1, 2*(j*nx+i+1), 2*(j*nx+i+1)+1,
                        2*((j+1)*nx+i+1), 2*((j+1)*nx+i+1)+1, 2*((j+1)*nx+i), 2*((j+1)*nx+i)+1]
                       for j in range(ny - 1) for i in range(nx - 1)], dtype=np.int32)
    bot = np.arange(nx); top = (ny - 1) * nx + np.arange(nx)
    fixed = np.sort(np.concatenate([2 * bot, 2 * bot + 1]))
    fmask = np.ones(ndof, dtype=bool); fmask[fixed] = False
    fd = np.where(fmask)[0]
    Y, X = np.meshgrid(np.linspace(0, LY, ny), np.linspace(0, 1.0, nx), indexing="ij")
    return {
        "nx": nx, "ny": ny, "ndof": ndof, "m_cont": nx,
        "dN_gp": dN_gp, "w_gp": w_gp, "edof": edof, "top_nodes": top, "fd": fd, "X": X, "Y": Y,
    }


def build_gpu_nh_ops_grid(topo):
    NU_L = 0.30
    ndof = topo["ndof"]
    dN_gp = torch.from_numpy(topo["dN_gp"]).to(device=DEVICE, dtype=torch.float64)
    w = float(topo["w_gp"])
    edof = torch.from_numpy(topo["edof"]).to(device=DEVICE, dtype=torch.long)
    fd = torch.from_numpy(topo["fd"]).to(device=DEVICE, dtype=torch.long)
    top_n = torch.from_numpy(topo["top_nodes"]).to(device=DEVICE, dtype=torch.long)
    fmask = torch.zeros(ndof, dtype=torch.float64, device=DEVICE); fmask[fd] = 1.0
    I2 = torch.eye(2, dtype=torch.float64, device=DEVICE)

    def eval_nh_gpu(E2: torch.Tensor, u: torch.Tensor):
        B = E2.shape[0]
        Ee = 0.25 * (E2[:, :-1, :-1] + E2[:, :-1, 1:] + E2[:, 1:, 1:] + E2[:, 1:, :-1]).reshape(B, -1)
        mu_L = Ee / (2.0 * (1.0 + NU_L))
        lam_L = Ee * NU_L / ((1.0 + NU_L) * (1.0 - 2.0 * NU_L))
        ue = u[:, edof].reshape(B, -1, 4, 2)
        Ne = ue.shape[1]
        f_e = torch.zeros((B, Ne, 4, 2), dtype=torch.float64, device=DEVICE)
        K_e = torch.zeros((B, Ne, 4, 2, 4, 2), dtype=torch.float64, device=DEVICE)
        minJ = torch.full((B,), 10.0, dtype=torch.float64, device=DEVICE)
        for g in range(4):
            dN = dN_gp[g]
            F_mat = torch.einsum("beai,aJ->beiJ", ue, dN)
            F_mat[:, :, 0, 0] += 1.0; F_mat[:, :, 1, 1] += 1.0
            J = F_mat[:, :, 0, 0] * F_mat[:, :, 1, 1] - F_mat[:, :, 0, 1] * F_mat[:, :, 1, 0]
            minJ = torch.minimum(minJ, J.amin(dim=1))
            Jc = J.clamp_min(1e-4)
            invJ = 1.0 / Jc
            Finv = torch.empty_like(F_mat)
            Finv[:, :, 0, 0] =  F_mat[:, :, 1, 1] * invJ
            Finv[:, :, 0, 1] = -F_mat[:, :, 0, 1] * invJ
            Finv[:, :, 1, 0] = -F_mat[:, :, 1, 0] * invJ
            Finv[:, :, 1, 1] =  F_mat[:, :, 0, 0] * invJ
            FinvT = Finv.transpose(-1, -2)
            lnJ = torch.log(Jc)
            P = mu_L[:, :, None, None] * (F_mat - FinvT) + (lam_L * lnJ)[:, :, None, None] * FinvT
            f_e = f_e + w * torch.einsum("beiJ,aJ->beai", P, dN)
            c1 = (mu_L - lam_L * lnJ)[:, :, None, None, None, None]
            c2 = lam_L[:, :, None, None, None, None]
            A = (mu_L[:, :, None, None, None, None] * I2[None, None, :, None, :, None] * I2[None, None, None, :, None, :]
                 + c1 * FinvT[:, :, :, None, None, :] * Finv[:, :, None, :, :, None]
                 + c2 * FinvT[:, :, :, :, None, None] * FinvT[:, :, None, None, :, :])
            K_e = K_e + w * torch.einsum("meijkl,aj,bl->meaibk", A, dN, dN)
        K_e8 = K_e.reshape(B, Ne, 8, 8)
        f_int = torch.zeros((B, ndof), dtype=torch.float64, device=DEVICE)
        diagK = torch.zeros((B, ndof), dtype=torch.float64, device=DEVICE)
        idx_exp = edof.reshape(-1).unsqueeze(0).expand(B, -1)
        f_int.scatter_add_(1, idx_exp, f_e.reshape(B, -1))
        diagK.scatter_add_(1, idx_exp, torch.diagonal(K_e8, dim1=-2, dim2=-1).reshape(B, -1))
        diagK = diagK * fmask.unsqueeze(0) + (1.0 - fmask.unsqueeze(0))
        return f_int, K_e8, diagK, minJ

    def apply_Ktan(K_e8: torch.Tensor, v: torch.Tensor):
        B = v.shape[0]
        vm = v * fmask.unsqueeze(0)
        ve = vm[:, edof]
        fe = torch.einsum("bnef,bnf->bne", K_e8, ve)
        out = torch.zeros_like(vm)
        idx_exp = edof.reshape(-1).unsqueeze(0).expand(B, -1)
        out.scatter_add_(1, idx_exp, fe.reshape(B, -1))
        return out * fmask.unsqueeze(0)

    return eval_nh_gpu, apply_Ktan, fmask, top_n, edof


def run_direct_cholesky_scaling():
    print("\n=== [Wave 3B-ext] GPU Direct Cholesky-Schur vs Matrix-Free 2-Lvl Schur Scaling ===", flush=True)
    import gc
    ds = get_nh_ds()
    sd = ds["id"]
    topo_c = build_nh_topo_grid(NX, NY)
    gxy_c = torch.stack([torch.from_numpy(topo_c["X"].astype(np.float32)),
                         torch.from_numpy(topo_c["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym_c = torch.from_numpy((topo_c["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)
    mod_tan = ExactTangentSchurKKTNO2D(rank=56, width=48, state_dependent=True).to(DEVICE)
    mod_tan.load_state_dict(torch.load(DATA_DIR / "ncs_v4_trackA_seed42_tan.pt", map_location=DEVICE, weights_only=True))
    mod_tan.eval()

    rows = []
    # Mesh progression from 1,122 DOFs up to 9,506 DOFs
    grid_specs = [
        ("33x17", 33, 17, 4),
        ("49x25", 49, 25, 4),
        ("65x33", 65, 33, 4),
        ("97x49", 97, 49, 1),
    ]
    for gname, nx, ny, bsz in grid_specs:
        ndof = 2 * nx * ny
        m_cont = nx
        topo_g = build_nh_topo_grid(nx, ny)
        eval_g, apply_g, fmask_g, top_g, edof_g = build_gpu_nh_ops_grid(topo_g)

        E_0 = sd["E"][:bsz].to(DEVICE)
        f_0 = sd["f"][:bsz].to(DEVICE)
        p_0 = sd["psi"][:bsz].to(DEVICE)
        mu_0 = sd["mu"][:bsz].to(DEVICE)

        if (nx, ny) == (NX, NY):
            Eg, fg, pg = E_0, f_0, p_0
        else:
            Eg = F.interpolate(E_0.unsqueeze(1), size=(ny, nx), mode="bilinear", align_corners=True).squeeze(1)
            # Continuous traction density conservation across mesh refinement
            w_c = torch.ones((1, NX, 1), device=DEVICE, dtype=f_0.dtype)
            w_c[:, 0, :] = 0.5; w_c[:, -1, :] = 0.5
            w_g = torch.ones((1, nx, 1), device=DEVICE, dtype=f_0.dtype)
            w_g[:, 0, :] = 0.5; w_g[:, -1, :] = 0.5
            t_0 = (f_0 / w_c) * float(NX - 1)
            t_g = F.interpolate(t_0.permute(0, 2, 1), size=nx, mode="linear", align_corners=True).permute(0, 2, 1)
            fg = (t_g / float(nx - 1)) * w_g
            pg = F.interpolate(p_0.unsqueeze(1), size=nx, mode="linear", align_corners=True).squeeze(1)

        with torch.no_grad():
            # Coarse 33x17 surrogate warm-start
            u_c, l_c, _, _, _ = mod_tan.incremental_predict(E_0, f_0, p_0, mu_0, gxy_c, ym_c, exact_f64=True, n_steps=3)
            if (nx, ny) == (NX, NY):
                u_init_g = u_c
            else:
                u_init_g = F.interpolate(u_c.permute(0, 3, 1, 2), size=(ny, nx), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
            lam_init_g = F.interpolate(l_c.permute(0, 2, 1), size=nx, mode="linear", align_corners=True).permute(0, 2, 1)

            def eval_prolonged_tan(uu_flat):
                uu_4d = uu_flat.reshape(bsz, ny, nx, 2).float()
                if (nx, ny) == (NX, NY):
                    uc_now = uu_4d
                else:
                    uc_now = F.interpolate(uu_4d.permute(0, 3, 1, 2), size=(NY, NX), mode="bilinear", align_corners=True).permute(0, 2, 3, 1)
                Phi_c, s_c, _, _, G_c, _ = mod_tan.predict_tangent_operator(E_0, uc_now, gxy_c, ym_c)
                if (nx, ny) == (NX, NY):
                    return Phi_c.double(), s_c.double(), G_c.double()
                Phi_c_4d = Phi_c.reshape(bsz, NY, NX, 2, 56).permute(0, 4, 3, 1, 2).reshape(bsz, 112, NY, NX)
                s_c_4d = s_c.reshape(bsz, NY, NX, 2).permute(0, 3, 1, 2)
                Phi_f_4d = F.interpolate(Phi_c_4d, size=(ny, nx), mode="bilinear", align_corners=True)
                s_f_4d = F.interpolate(s_c_4d, size=(ny, nx), mode="bilinear", align_corners=True) * (float(NX - 1) / float(nx - 1))
                Phi_g = Phi_f_4d.reshape(bsz, 56, 2, ny, nx).permute(0, 3, 4, 2, 1).reshape(bsz, ndof, 56).double()
                s_g = s_f_4d.permute(0, 2, 3, 1).reshape(bsz, ndof).double()
                Phi_top_g = Phi_f_4d[:, :, -1, :].reshape(bsz, 56, 2, nx).permute(0, 3, 2, 1)
                L_g = torch.stack([Phi_top_g[:, :, 1, :], Phi_top_g[:, :, 0, :]], dim=2).reshape(bsz, 2 * m_cont, 56).double()
                s_top_g = s_f_4d[:, :, -1, :].permute(0, 2, 1)
                sb_g = torch.stack([s_top_g[:, :, 1], s_top_g[:, :, 0]], dim=2).reshape(bsz, 2 * m_cont).double()
                G_g = torch.bmm(L_g, L_g.transpose(1, 2)) + torch.diag_embed(sb_g)
                return Phi_g, s_g, G_g

            def run_2lvl_grid(n_steps_limit=40):
                E64 = Eg.double()
                f_ext = torch.zeros((bsz, ndof), dtype=torch.float64, device=DEVICE)
                f_ext[:, 2 * top_g + 1] = fg[:, :, 0].double()
                f_ext[:, 2 * top_g]     = fg[:, :, 1].double()
                psi64 = pg.double(); mu64 = mu_0.reshape(bsz, 1).double()
                ug = u_init_g.reshape(bsz, ndof).double() * fmask_g.unsqueeze(0)
                lg = project_coulomb_cone(lam_init_g.reshape(bsz, m_cont, 2).double(), mu64)
                for _ in range(8):
                    _, _, _, mJ0 = eval_g(E64, ug)
                    bad0 = mJ0 < 0.28
                    if not bad0.any(): break
                    ug[bad0] *= 0.72; lg[bad0] *= 0.72

                def run_stage(u_in, l_in, ps_in, f_in, max_n=40, tol=1e-9):
                    uu = u_in.clone(); ll = project_coulomb_cone(l_in.clone(), mu64)
                    Xh = [[] for _ in range(bsz)]; Gh = [[] for _ in range(bsz)]
                    res_m = 1.0; n_n = 0; n_p = 0
                    for kk in range(1, max_n + 1):
                        n_n = kk
                        fi, Ke8, dK, _ = eval_g(E64, uu)
                        Phi_g, s_g, G_g = eval_prolonged_tan(uu)
                        db = torch.stack([dK[:, 2 * top_g + 1], dK[:, 2 * top_g]], dim=-1).reshape(bsz, 2 * m_cont)
                        D_inv = torch.diag_embed(1.0 / db.clamp_min(1e-8))
                        Geff = 1.30 * G_g + 0.35 * D_inv
                        rb = f_in - fi
                        rb[:, 2 * top_g + 1] -= ll[:, :, 0]; rb[:, 2 * top_g] -= ll[:, :, 1]
                        rb = rb * fmask_g.unsqueeze(0)
                        tol_p = max(1e-12, min(1e-3, 0.02 * res_m)) if kk > 1 else 1e-4
                        W = (0.45 / dK.clamp_min(1e-12)) * fmask_g.unsqueeze(0)
                        fn = rb.norm(dim=1, keepdim=True).clamp_min(1e-12)
                        def B_op(rv):
                            Wr = W * rv
                            r1 = (rv - apply_g(Ke8, Wr)) * fmask_g.unsqueeze(0)
                            ec = apply_G_factor(Phi_g, s_g, r1) * fmask_g.unsqueeze(0)
                            return (Wr + ec + W * (r1 - apply_g(Ke8, ec))) * fmask_g.unsqueeze(0)
                        xk = torch.zeros_like(rb); rk = rb.clone(); zk = B_op(rk); pk = zk.clone()
                        rzk = (rk * zk).sum(dim=1, keepdim=True)
                        for it in range(1, 701):
                            n_p += 1
                            Apk = apply_g(Ke8, pk); pApk = (pk * Apk).sum(dim=1, keepdim=True)
                            gd = (pApk > 1e-28) & (rzk > 1e-30)
                            if not gd.any(): break
                            al = torch.where(gd, rzk / pApk.clamp_min(1e-28), torch.zeros_like(rzk))
                            xk = xk + al * pk; rk = rk - al * Apk
                            if (it % 4 == 0) and (rk.norm(dim=1, keepdim=True) / fn).max().item() < tol_p:
                                break
                            zk = B_op(rk); rzn = (rk * zk).sum(dim=1, keepdim=True)
                            be = torch.where(gd & (rzk.abs() > 1e-30), rzn / rzk.clamp_min(1e-30), torch.zeros_like(rzk))
                            pk = torch.where(gd, zk + be * pk, torch.zeros_like(pk)); rzk = torch.where(gd, rzn, rzk)
                        al_s = torch.ones((bsz, 1), dtype=torch.float64, device=DEVICE)
                        acc = torch.zeros(bsz, dtype=torch.bool, device=DEVICE); un = uu.clone()
                        for _ in range(14):
                            rm = ~acc
                            if not rm.any(): break
                            ut = uu + al_s * xk; ft, _, _, mjt = eval_g(E64, ut)
                            ok = rm & (mjt > 0.16) & torch.isfinite(ft).all(dim=1)
                            if ok.any(): un = torch.where(ok.unsqueeze(1), ut, un); acc = acc | ok
                            al_s = torch.where(acc.unsqueeze(1), al_s, 0.5 * al_s)
                        uu = un
                        fi2, _, _, _ = eval_g(E64, uu)
                        rchk = f_in - fi2
                        rchk[:, 2 * top_g + 1] -= ll[:, :, 0]; rchk[:, 2 * top_g] -= ll[:, :, 1]
                        rchk = rchk * fmask_g.unsqueeze(0)
                        den = torch.maximum(f_in.norm(dim=1), fi2.norm(dim=1)).clamp_min(1e-10)
                        eqv = rchk.norm(dim=1) / den
                        ub = torch.stack([uu[:, 2 * top_g + 1], uu[:, 2 * top_g]], dim=-1)
                        kktv = per_sample_soccp_kkt(ub, ll, ps_in, mu64)
                        res_m = float(max(eqv.max().item(), kktv.max().item()))
                        if eqv.max().item() < tol and kktv.max().item() < tol: break
                        Glam = torch.bmm(Geff, ll.reshape(bsz, 2 * m_cont, 1)).reshape(bsz, m_cont, 2)
                        dk = ub + Glam
                        beff = torch.cat([(dk[:, :, 0] - ps_in).unsqueeze(-1), dk[:, :, 1:]], dim=-1)
                        lT, _, _ = solve_frictional_soccp_gpu(Geff, beff, mu64, d=2, max_ssn=22, exact_f64=True)
                        gall = (lT - ll).reshape(bsz, 2 * m_cont); xall = ll.reshape(bsz, 2 * m_cont)
                        ln = ll.clone()
                        for bi in range(bsz):
                            if eqv[bi].item() < tol and kktv[bi].item() < tol: continue
                            xi = xall[bi]; gi = gall[bi]
                            Xh[bi].append(xi.clone()); Gh[bi].append(gi.clone())
                            if len(Xh[bi]) > 5: Xh[bi].pop(0); Gh[bi].pop(0)
                            mk = len(Xh[bi])
                            if mk >= 2 and kk >= 2:
                                dG = torch.stack([Gh[bi][j+1] - Gh[bi][j] for j in range(mk-1)], dim=1)
                                dX = torch.stack([Xh[bi][j+1] - Xh[bi][j] for j in range(mk-1)], dim=1)
                                A_a = dG.T @ dG + 1e-10 * torch.diagonal(dG.T @ dG).abs().max().clamp_min(1e-24) * torch.eye(mk-1, dtype=torch.float64, device=DEVICE)
                                try:
                                    gm = torch.linalg.solve(A_a, dG.T @ gi)
                                    xa = xi + 0.70 * gi - (dX + 0.70 * dG) @ gm
                                    if torch.isfinite(xa).all() and (xa - xi).norm() <= 6.0 * (0.70 * gi).norm().clamp_min(1e-14):
                                        ln[bi] = xa.reshape(m_cont, 2)
                                    else:
                                        Xh[bi].clear(); Gh[bi].clear(); ln[bi] = (xi + 0.70 * gi).reshape(m_cont, 2)
                                except Exception:
                                    Xh[bi].clear(); Gh[bi].clear(); ln[bi] = (xi + 0.70 * gi).reshape(m_cont, 2)
                            else:
                                ln[bi] = (xi + 0.70 * gi).reshape(m_cont, 2)
                        ll = project_coulomb_cone(ln, mu64)
                    return uu, ll, eqv, kktv, n_n, n_p

                u_out, l_out, eq_v, kkt_v, n_n, n_p = run_stage(ug, lg, psi64, f_ext, max_n=n_steps_limit, tol=1e-9)
                bad = (eq_v > 1e-9) | (kkt_v > 1e-9)
                if bad.any():
                    u_s = torch.zeros_like(ug); l_s = torch.zeros_like(lg)
                    for sl in (0.25, 0.55, 0.80, 1.00):
                        ps_c = torch.where(psi64 < 0.0, sl * psi64, psi64)
                        u_s, l_s, eq_v, kkt_v, nn_s, np_s = run_stage(u_s, l_s, ps_c, sl * f_ext, max_n=28 if sl < 1.0 else 90, tol=1e-6 if sl < 1.0 else 1e-9)
                        n_n += nn_s; n_p += np_s
                    u_out, l_out = u_s, l_s
                return u_out, l_out, eq_v, kkt_v, n_n, n_p

            # Warmup both solvers briefly
            run_2lvl_grid(n_steps_limit=2)
            solve_nh_direct_cholesky(Eg[:1], fg[:1], pg[:1], mu_0[:1], edof_g, eval_g, fmask_g, top_g, nx=nx, ny=ny, max_newton=2)

            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            base_m = torch.cuda.memory_allocated() / (1024.0 ** 2)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _, _, eq_s, kkt_s, nn_s, np_s = run_2lvl_grid(n_steps_limit=40)
            torch.cuda.synchronize(); t_s = 1000.0 * (time.perf_counter() - t0) / bsz
            delta_s = max(0.0, torch.cuda.max_memory_allocated() / (1024.0 ** 2) - base_m)
            rows.append({
                "grid": gname, "ndofs": ndof, "batch": bsz,
                "solver": "2-Lvl Tangent-Schur (Ours, Matrix-Free)",
                "ms_per_sample": t_s, "delta_vram_mb": delta_s,
                "newton_iters": float(nn_s), "pcg_iters": float(np_s),
                "max_eq_pct": float(eq_s.max().item() * 100.0), "max_kkt": float(kkt_s.max().item()),
            })

            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            base_c = torch.cuda.memory_allocated() / (1024.0 ** 2)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            uc, lc, nn_c, _ = solve_nh_direct_cholesky(Eg, fg, pg, mu_0, edof_g, eval_g, fmask_g, top_g, nx=nx, ny=ny, max_newton=40, tol_eq=1e-9, tol_kkt=1e-9)
            torch.cuda.synchronize(); t_c = 1000.0 * (time.perf_counter() - t1) / bsz
            delta_c = max(0.0, torch.cuda.max_memory_allocated() / (1024.0 ** 2) - base_c)
            f_ext_c = torch.zeros((bsz, ndof), dtype=torch.float64, device=DEVICE)
            f_ext_c[:, 2 * top_g + 1] = fg[:, :, 0].double()
            f_ext_c[:, 2 * top_g]     = fg[:, :, 1].double()
            fi_c, _, _, _ = eval_g(Eg.double(), uc.reshape(bsz, ndof))
            rk_c = f_ext_c - fi_c
            rk_c[:, 2 * top_g + 1] -= lc[:, :, 0]; rk_c[:, 2 * top_g] -= lc[:, :, 1]
            rk_c = rk_c * fmask_g.unsqueeze(0)
            eq_c = rk_c.norm(dim=1) / torch.maximum(f_ext_c.norm(dim=1), fi_c.norm(dim=1)).clamp_min(1e-10)
            ub_c = torch.stack([uc[:, -1, :, 1], uc[:, -1, :, 0]], dim=-1)
            kkt_c = per_sample_soccp_kkt(ub_c, lc, pg.double(), mu_0.reshape(bsz, 1).double())
            rows.append({
                "grid": gname, "ndofs": ndof, "batch": bsz,
                "solver": "GPU Batched Direct Cholesky-Schur (Exact)",
                "ms_per_sample": t_c, "delta_vram_mb": delta_c,
                "newton_iters": float(nn_c), "pcg_iters": 0.0,
                "max_eq_pct": float(eq_c.max().item() * 100.0), "max_kkt": float(kkt_c.max().item()),
            })

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(SSOT_DIR / "ssot_direct_cholesky_scaling.csv", index=False)
    print(df_sc.to_string(index=False), flush=True)


# =============================================================================
# Wave 3C: Honest Obstacle VI Black-Box Ablation (Matched 140 ep, Native PDAS vs SPD-IPM)
# =============================================================================
def run_honest_bb_ablation():
    print("\n=== [Wave 3C] Honest Obstacle VI Black-Box Ablation (140 ep, Native PDAS vs SPD-IPM) ===", flush=True)
    ds_main, _, ds_nh = get_v2_datasets()
    g64 = make_grid_t(64)
    rows = []
    for tag, mode_str in [
        ("BB_Full_IFT_SPD",    "blackbox_ift"),
        ("BB_No_IFT_NaiveLin", "bb_naive_noift"),
        ("BB_FixedTiny_DiagS", "bb_fixed_tiny_s"),
        ("BB_NonSPD_Asym",     "bb_nonspd_asym"),
    ]:
        set_seed(42)
        mod_ab, _ = train_schur_v2(ds_main["train"], ds_main["val"], g64, mode=mode_str, rank=128, epochs=140)
        for sp_k, sd in [("ood_5x_nh", ds_nh["ood_5x_nh"]), ("ood_hard", ds_main["ood_hard"])]:
            a, f, p, ugt, agt = [sd[k].to(DEVICE) for k in ("a","f","psi","u","act")]
            if mode_str == "bb_nonspd_asym":
                u_l = []; tp = fp = fn = 0; max_c = 0.0
                with torch.no_grad():
                    for i in range(0, len(a), 50):
                        _, up, lp, ap, *_ = mod_ab(a[i:i+50], f[i:i+50], p[i:i+50], g64, exact_f64=True)
                        u_l.append(((up - ugt[i:i+50].double()).flatten(1).norm(dim=1) / ugt[i:i+50].double().flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy() * 100.0)
                        p64 = p[i:i+50].double()
                        max_c = max(max_c, float(torch.clamp(p64 - up, 0.0).max()), float(torch.clamp(-lp, 0.0).max()), float((lp*(up-p64)).abs().max()))
                        tp += int((ap & agt[i:i+50]).sum()); fp += int((ap & ~agt[i:i+50]).sum()); fn += int((~ap & agt[i:i+50]).sum())
                rows.append({
                    "variant": tag, "solver_mode": "Native LU-PDAS (SPD IPM inapplicable)", "split": sp_k,
                    "u_rel_l2_pct": float(np.concatenate(u_l).mean()), "active_f1_pct": 100.0*2*tp/max(2*tp+fp+fn, 1),
                    "max_comp_viol": max_c, "ipm_fallback_pct": float("nan"),
                })
            else:
                # Report BOTH Native PDAS-Only (NO IPM) AND Unified SPD Mehrotra IPM Safeguard!
                u_pdas_l, u_ipm_l = [], []
                tp_p = fp_p = fn_p = 0; tp_i = fp_i = fn_i = 0
                mc_p = 0.0; mc_i = 0.0; ipm_cnt = 0
                with torch.no_grad():
                    for i in range(0, len(a), 50):
                        ab, fb, pb = a[i:i+50], f[i:i+50], p[i:i+50]
                        ug_b, ag_b = ugt[i:i+50].double(), agt[i:i+50]
                        B_b = len(ab); p64 = pb.double()
                        Phi, s = mod_ab.predict_operator(ab, g64)
                        Ph64, s64, f64v, p64v = Phi.double(), s.double(), fb.reshape(B_b, -1).double(), pb.reshape(B_b, -1).double()
                        u0_ng = apply_G_factor(Ph64, s64, f64v); b_ng = p64v - u0_ng
                        c_sc = 1.0 / s64.clamp_min(1e-10); m_f = (b_ng > 0.0)
                        conv_f = torch.zeros(B_b, dtype=torch.bool, device=DEVICE)
                        for _ in range(20):
                            lm_f = woodbury_solve_active(Ph64, s64, b_ng, m_f)
                            u_f = u0_ng + apply_G_factor(Ph64, s64, lm_f)
                            nm_f = (lm_f + c_sc * (p64v - u_f)) > 0.0
                            kkt_f = torch.maximum(torch.maximum(torch.clamp(p64v - u_f, min=0.0), torch.clamp(-lm_f, min=0.0)), (lm_f*(u_f-p64v)).abs()).amax(dim=1)
                            conv_f = conv_f | (((nm_f == m_f).all(dim=1)) & (kkt_f < 1e-10))
                            if conv_f.all(): break
                            m_f = torch.where(conv_f.unsqueeze(1), m_f, nm_f)
                        ipm_cnt += int((~conv_f).sum().item())
                        # Native PDAS-only result (before IPM)
                        up_p = u_f.reshape(B_b, 64, 64); lp_p = lm_f.reshape(B_b, 64, 64); ap_p = m_f.reshape(B_b, 64, 64)
                        u_pdas_l.append(((up_p - ug_b).flatten(1).norm(dim=1) / ug_b.flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy() * 100.0)
                        mc_p = max(mc_p, float(torch.clamp(p64 - up_p, 0.0).max()), float(torch.clamp(-lp_p, 0.0).max()), float((lp_p*(up_p-p64)).abs().max()))
                        tp_p += int((ap_p & ag_b).sum()); fp_p += int((ap_p & ~ag_b).sum()); fn_p += int((~ap_p & ag_b).sum())

                        # With SPD Woodbury-Mehrotra IPM Safeguard
                        _, up_i, lp_i, ap_i = solve_spd_lcp_woodbury_pdas_safe(Phi, s, fb.reshape(B_b, -1), pb.reshape(B_b, -1), max_pdas=20, exact_f64=True)
                        up_i = up_i.reshape(B_b, 64, 64); lp_i = lp_i.reshape(B_b, 64, 64); ap_i = ap_i.reshape(B_b, 64, 64)
                        u_ipm_l.append(((up_i - ug_b).flatten(1).norm(dim=1) / ug_b.flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy() * 100.0)
                        mc_i = max(mc_i, float(torch.clamp(p64 - up_i, 0.0).max()), float(torch.clamp(-lp_i, 0.0).max()), float((lp_i*(up_i-p64)).abs().max()))
                        tp_i += int((ap_i & ag_b).sum()); fp_i += int((ap_i & ~ag_b).sum()); fn_i += int((~ap_i & ag_b).sum())

                rows.append({
                    "variant": tag, "solver_mode": "Native PDAS-Only (No IPM)", "split": sp_k,
                    "u_rel_l2_pct": float(np.concatenate(u_pdas_l).mean()), "active_f1_pct": 100.0*2*tp_p/max(2*tp_p+fp_p+fn_p, 1),
                    "max_comp_viol": mc_p, "ipm_fallback_pct": 0.0,
                })
                rows.append({
                    "variant": tag, "solver_mode": "PDAS + SPD Woodbury-Mehrotra IPM", "split": sp_k,
                    "u_rel_l2_pct": float(np.concatenate(u_ipm_l).mean()), "active_f1_pct": 100.0*2*tp_i/max(2*tp_i+fp_i+fn_i, 1),
                    "max_comp_viol": mc_i, "ipm_fallback_pct": 100.0 * ipm_cnt / len(a),
                })
        del mod_ab; torch.cuda.empty_cache()

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(SSOT_DIR / "ssot_obstacle_bb_ablation_honest.csv", index=False)
    print(df_ab.to_string(index=False), flush=True)


# =============================================================================
# Wave 3D: Single-Pass 2D Hybrid Comparison (Genuine Coarse-VI Exact-Adjoint FMG-GMG!)
# =============================================================================
def _rest_2d_exact(x: torch.Tensor) -> torch.Tensor:
    # Exact adjoint of piecewise-constant cell-centered prolongation P (P^T = sum over 2x2 block * 0.25)
    return F.avg_pool2d(x.unsqueeze(1), 2, 2).squeeze(1)


def _prol_2d_exact(xc: torch.Tensor) -> torch.Tensor:
    # Exact algebraic transpose of avg_pool2d(2,2) up to scalar factor 4 -> exact symmetric V-cycle!
    return F.interpolate(xc.unsqueeze(1), scale_factor=2, mode="nearest").squeeze(1)


def gmg_vcycle_2d_exact_adjoint(a_levels, d_levels, m_levels, L_coarse, r: torch.Tensor, lvl: int = 0, omega: float = 0.65):
    a_l, d_l, inact_l = a_levels[lvl], d_levels[lvl], m_levels[lvl]
    r = r * inact_l
    B, n, _ = r.shape
    if lvl == len(a_levels) - 1:
        sol = torch.cholesky_solve(r.reshape(B, n * n, 1), L_coarse).reshape(B, n, n)
        return sol * inact_l
    x = (omega / d_l) * r * inact_l
    res = (r - apply_K_torch(a_l, x)) * inact_l
    rc = _rest_2d_exact(res)
    ec = gmg_vcycle_2d_exact_adjoint(a_levels, d_levels, m_levels, L_coarse, rc, lvl + 1, omega=omega)
    x = x + _prol_2d_exact(ec) * inact_l
    x = x + (omega / d_l) * (r - apply_K_torch(a_l, x)) * inact_l
    return x


def gpu_exact_adjoint_gmg_2d(a64, f64, psi64, fmg_coarse_vi: bool = True, max_outer=36, max_pcg=120, tol_pde=1e-10):
    """Exact-Adjoint 2D 4-Level GMG V-Cycle PCG-PDAS with optional Genuine Coarse-Grid VI FMG Warm-Start!"""
    B, n, _ = a64.shape
    fnorm = f64.flatten(1).norm(dim=1).clamp_min(1e-12)
    diag0 = apply_K_diag_torch(a64).clamp_min(1e-12)
    a_levels = [a64]; d_levels = [diag0]; ac = a64
    while ac.shape[-1] > 8:
        ac = torch.exp(F.avg_pool2d(torch.log(ac.clamp_min(1e-8)).unsqueeze(1), 2, 2).squeeze(1))
        a_levels.append(ac); d_levels.append(apply_K_diag_torch(ac).clamp_min(1e-12))

    if fmg_coarse_vi:
        # Genuine textbook FMG: solve the 8x8 coarse-grid obstacle VI via exact Cholesky PDAS!
        fc = f64; psic = psi64
        for _ in range(len(a_levels) - 1):
            fc = _rest_2d_exact(fc); psic = _rest_2d_exact(psic)
        ac_c, dc_c = a_levels[-1], d_levels[-1]
        nc = ac_c.shape[-1]
        uc = torch.zeros_like(fc); act_c = (psic > 0.0)
        for _ in range(10):
            in_c = (~act_c).double()
            uc = torch.where(act_c, psic, uc)
            rhs_c = (fc - apply_K_torch(ac_c, uc)) * in_c
            L_0 = assemble_coarse_2d_fdm_batch(ac_c, in_c)
            duc = torch.cholesky_solve(rhs_c.reshape(B, nc * nc, 1), L_0).reshape(B, nc, nc) * in_c
            uc = uc + duc
            lam_c = torch.where(act_c, apply_K_torch(ac_c, uc) - fc, torch.zeros_like(fc))
            nac = (lam_c + dc_c * (psic - uc)) > 0.0
            if torch.equal(nac, act_c): break
            act_c = nac
        for _ in range(len(a_levels) - 1):
            uc = _prol_2d_exact(uc)
        u = torch.maximum(uc, psi64)
        act = (uc <= psi64 + 1e-6)
    else:
        u = torch.zeros_like(f64)
        act = (psi64 > 0.0)

    tot_out, tot_pcg = 0, 0
    for out_it in range(1, max_outer + 1):
        tot_out = out_it
        inact = (~act).double()
        u = torch.where(act, psi64, u)
        rhs = (f64 - apply_K_torch(a64, u)) * inact
        m_levels = [inact]; mc = inact
        for _ in range(len(a_levels) - 1):
            mc = (F.avg_pool2d(mc.unsqueeze(1), 2, 2).squeeze(1) > 0.5).double()
            m_levels.append(mc)
        L_c = assemble_coarse_2d_fdm_batch(a_levels[-1], m_levels[-1])

        du = torch.zeros_like(rhs); r = rhs.clone()
        z = gmg_vcycle_2d_exact_adjoint(a_levels, d_levels, m_levels, L_c, r, 0)
        p = z.clone(); rz = (r * z).flatten(1).sum(1, keepdim=True)
        for it in range(1, max_pcg + 1):
            if (r.flatten(1).norm(dim=1) / fnorm).max().item() < tol_pde:
                break
            tot_pcg += 1
            Ap = apply_K_torch(a64, p) * inact
            al = rz / (p * Ap).flatten(1).sum(1, keepdim=True).clamp_min(1e-30)
            du = du + al.view(B, 1, 1) * p
            r = r - al.view(B, 1, 1) * Ap
            z = gmg_vcycle_2d_exact_adjoint(a_levels, d_levels, m_levels, L_c, r, 0)
            rz_n = (r * z).flatten(1).sum(1, keepdim=True)
            p = z + (rz_n / rz.clamp_min(1e-30)).view(B, 1, 1) * p
            rz = rz_n
        u = u + du * inact
        Ku = apply_K_torch(a64, u)
        lam = torch.where(act, Ku - f64, torch.zeros_like(f64))
        new_act = (lam + diag0 * (psi64 - u)) > 0.0
        res_in = ((Ku - f64) * inact).flatten(1).norm(dim=1) / fnorm
        if (new_act == act).all() and res_in.max().item() < tol_pde * 5.0:
            break
        act = new_act
    lam = torch.clamp(torch.where(act, apply_K_torch(a64, u) - f64, torch.zeros_like(f64)), min=0.0)
    return u, lam, act, tot_out, tot_pcg


def run_2d_hybrid_ssot():
    print("\n=== [Wave 3D] Single-Pass 2D Hybrid Comparison (Genuine Coarse-VI FMG-GMG + Neural-Schur + FCG-NO + Jacobi) ===", flush=True)
    ds_main, ds_sr, ds_nh = get_v2_datasets()
    pt = ds_nh["pure_times"]
    grids = {64: make_grid_t(64), 128: make_grid_t(128)}
    bm3_ds = get_bm3_ds()
    d3_v2 = pd.read_csv(ROOT / "results" / "ncs_v2_bm3_2lvl_reynolds_3seeds.csv")
    bm3_tex_cpu = float(d3_v2[d3_v2["split"] == "ood_tex"]["cpu_pure_ms"].mean())

    ckpt = DATA_DIR / "plan2_bm1_pg_seed42.pt"
    pg_mod = SchurKKTNO2DV2(rank=128).to(DEVICE)
    pg_mod.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False))
    pg_mod.eval()

    # Train FCG-NO preconditioner (Seed 42, 90 ep) cleanly
    set_seed(42)
    fno_prec = FNO2dBackbone(5, 1, width=48, modes=16, n_layers=4).to(DEVICE)
    opt_fp = torch.optim.AdamW(fno_prec.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sc_fp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fp, T_max=90)
    a_tr, ac_tr = ds_main["train"]["a"].to(DEVICE), ds_main["train"]["act"].to(DEVICE)
    g64 = grids[64]
    for ep in range(1, 91):
        fno_prec.train(); pm = torch.randperm(len(a_tr), device=DEVICE)
        for i in range(0, len(a_tr), 32):
            ix = pm[i:i+32]; opt_fp.zero_grad()
            ab = a_tr[ix]; B_b = len(ix)
            inact_b = (~ac_tr[ix]).float() if (ep % 2 == 0) else torch.ones_like(ab)
            z_raw = torch.randn((B_b, 64, 64), device=DEVICE)
            z_sm = F.avg_pool2d(F.avg_pool2d(z_raw.unsqueeze(1), 5, 1, 2), 5, 1, 2).squeeze(1)
            z_gt = (z_sm + 0.05 * z_raw) * inact_b
            r_in = apply_K_torch(ab, z_gt) * inact_b
            rn = r_in.flatten(1).norm(dim=1).clamp_min(1e-8).view(B_b, 1, 1)
            inp = torch.stack([torch.log(ab), r_in / rn, inact_b, g64[0,0].expand(B_b,64,64), g64[0,1].expand(B_b,64,64)], dim=1)
            loss = rel_l2(fno_prec(inp).squeeze(1) * inact_b, z_gt / rn)
            loss.backward(); torch.nn.utils.clip_grad_norm_(fno_prec.parameters(), 2.0); opt_fp.step()
        sc_fp.step()
    fno_prec.eval()

    rows = []
    for btag, sd, bsz, cpu_ms, use_zero_psi in [
        ("Obstacle_64_ood_hard",  ds_main["ood_hard"], 50, pt["ood_hard"][0],  False),
        ("Obstacle_128_ood_hard", ds_sr["r128_hard"],  20, pt["r128_hard"][0], False),
        ("Reynolds_64_ood_tex",   bm3_ds["ood_tex"],   50, bm3_tex_cpu,        True),
    ]:
        a64 = sd["a"][:bsz].to(DEVICE, dtype=torch.float64)
        f64 = sd["f"][:bsz].to(DEVICE, dtype=torch.float64)
        psi64 = torch.zeros_like(f64) if use_zero_psi else sd["psi"][:bsz].to(DEVICE, dtype=torch.float64)
        gt64 = (sd["p"] if use_zero_psi else sd["u"])[:bsz].to(DEVICE, dtype=torch.float64)
        ng = a64.shape[-1]

        # Warmup
        with torch.no_grad():
            gpu_exact_adjoint_gmg_2d(a64[:2], f64[:2], psi64[:2], fmg_coarse_vi=True, max_outer=3, max_pcg=15)
            gpu_hybrid_2lvl_neuro_pdas(a64[:2], f64[:2], psi64[:2], torch.zeros_like(f64[:2]), (psi64[:2] > 0.0), None, None, max_outer=3, max_pcg=15, precond_mode="jacobi")
            if not use_zero_psi:
                gpu_fcgno_pdas_2d(a64[:2], f64[:2], psi64[:2], fno_prec, grids[ng], apply_K_torch, apply_K_diag_torch, max_outer=3, max_fcg=15)

        def log_res(mlbl, u_, l_, no_, np_, ms_):
            rp = apply_K_torch(a64, u_) - l_ - f64
            pde = float((rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
            cv = float(max(torch.clamp(psi64 - u_, min=0.0).max().item(), (l_ * (u_ - psi64)).abs().max().item()))
            rows.append({
                "bench": btag, "model": mlbl, "u_or_p_err_pct": float(rel_l2(u_, gt64).item() * 100.0),
                "pde_rel_res_pct": pde, "max_true_kkt_viol": float(max(cv, rp.abs().max().item())),
                "avg_outer_pdas": no_, "avg_pcg_iters": np_, "gpu_ms": ms_, "cpu_pure_ms": cpu_ms,
            })

        # 1. Exact-Adjoint FMG-Warm GMG (Genuine 8x8 Coarse-VI PDAS!)
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            u1, l1, _, no1, np1 = gpu_exact_adjoint_gmg_2d(a64, f64, psi64, fmg_coarse_vi=True, max_outer=36 if not use_zero_psi else 16, max_pcg=120, tol_pde=1e-10)
            torch.cuda.synchronize(); m1 = 1000.0 * (time.perf_counter() - t0) / bsz
        log_res("GPU 4-Lvl Exact-Adjoint GMG (FMG-VI Warm)", u1, l1, no1, np1, m1)

        # 2. Exact-Adjoint Cold GMG
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            u2, l2, _, no2, np2 = gpu_exact_adjoint_gmg_2d(a64, f64, psi64, fmg_coarse_vi=False, max_outer=36 if not use_zero_psi else 16, max_pcg=120, tol_pde=1e-10)
            torch.cuda.synchronize(); m2 = 1000.0 * (time.perf_counter() - t0) / bsz
        log_res("GPU 4-Lvl Exact-Adjoint GMG (Cold)", u2, l2, no2, np2, m2)

        # 3. GPU Jacobi-CG-PDAS
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            u3, l3, _, no3, np3 = gpu_hybrid_2lvl_neuro_pdas(a64, f64, psi64, torch.zeros_like(f64), (psi64 > 0.0), None, None, max_outer=36 if not use_zero_psi else 16, max_pcg=400, tol_pde=1e-10, precond_mode="jacobi")
            torch.cuda.synchronize(); m3 = 1000.0 * (time.perf_counter() - t0) / bsz
        log_res("GPU Jacobi-CG-PDAS", u3, l3, no3, np3, m3)

        # 4 & 5. FCG-NO and 2-Lvl Neural-Schur V-Cycle (all solvers in single-pass harness!)
        if not use_zero_psi:
            with torch.no_grad():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                u4, l4, _, no4, np4 = gpu_fcgno_pdas_2d(a64, f64, psi64, fno_prec, grids[ng], apply_K_torch, apply_K_diag_torch, max_outer=28, max_fcg=120, tol_pde=1e-10, m_trunc=10)
                torch.cuda.synchronize(); m4 = 1000.0 * (time.perf_counter() - t0) / bsz
            log_res("FCG-NO (ICML 2024, Non-SPD FNO)", u4, l4, no4, np4, m4)

            with torch.no_grad():
                Phi_w, s_w = pg_mod.predict_operator(a64[:2].float(), grids[ng])
                _, ui_w, _, mi_w = solve_spd_lcp_woodbury_pdas_safe(Phi_w, s_w, f64[:2].float().reshape(2, -1), psi64[:2].float().reshape(2, -1), exact_f64=True)
                gpu_hybrid_2lvl_neuro_pdas(a64[:2], f64[:2], psi64[:2], ui_w.reshape(2, ng, ng), mi_w.reshape(2, ng, ng), Phi_w.double(), s_w.double(), max_outer=3, max_pcg=15, precond_mode="schur_2lvl")
                torch.cuda.synchronize(); t0 = time.perf_counter()
                Phi_s, s_s = pg_mod.predict_operator(a64.float(), grids[ng])
                _, ui_s, _, mi_s = solve_spd_lcp_woodbury_pdas_safe(Phi_s, s_s, f64.float().reshape(bsz, -1), psi64.float().reshape(bsz, -1), exact_f64=True)
                u5, l5, _, no5, np5 = gpu_hybrid_2lvl_neuro_pdas(a64, f64, psi64, ui_s.reshape(bsz, ng, ng), mi_s.reshape(bsz, ng, ng), Phi_s.double(), s_s.double(), max_outer=12, max_pcg=80, tol_pde=1e-10, precond_mode="schur_2lvl")
                torch.cuda.synchronize(); m5 = 1000.0 * (time.perf_counter() - t0) / bsz
            log_res("2-Lvl Neural-Schur V-Cycle (Ours)", u5, l5, no5, np5, m5)
        else:
            from run_ncs_v2_bm3 import train_s_v2
            set_seed(42)
            m_rey = train_s_v2(bm3_ds["train"], bm3_ds["val"], grids[64], blackbox=False, epochs=120, bs=32)
            if isinstance(m_rey, tuple):
                m_rey = m_rey[0]
            m_rey.eval()
            h32 = sd["h"][:bsz].to(DEVICE, dtype=torch.float32)
            with torch.no_grad():
                Pw, sw = m_rey.predict_op(h32[:4], a64[:4].float(), grids[64])
                _, uw, _, mw = solve_spd_lcp_woodbury_pdas_safe(Pw, sw, f64[:4].float().reshape(4, -1), psi64[:4].float().reshape(4, -1), exact_f64=True)
                gpu_hybrid_2lvl_neuro_pdas(a64[:4], f64[:4], psi64[:4], uw.reshape(4, 64, 64), mw.reshape(4, 64, 64), Pw.double(), sw.double(), max_outer=3, max_pcg=15, precond_mode="schur_2lvl")
                torch.cuda.synchronize(); t0 = time.perf_counter()
                Ps, ss = m_rey.predict_op(h32, a64.float(), grids[64])
                _, us, _, ms_ = solve_spd_lcp_woodbury_pdas_safe(Ps, ss, f64.float().reshape(bsz, -1), psi64.float().reshape(bsz, -1), exact_f64=True)
                u5, l5, _, no5, np5 = gpu_hybrid_2lvl_neuro_pdas(a64, f64, psi64, us.reshape(bsz, 64, 64), ms_.reshape(bsz, 64, 64), Ps.double(), ss.double(), max_outer=16, max_pcg=120, tol_pde=1e-10, precond_mode="schur_2lvl")
                torch.cuda.synchronize(); m5 = 1000.0 * (time.perf_counter() - t0) / bsz
            log_res("2-Lvl Neural-Schur V-Cycle (Ours)", u5, l5, no5, np5, m5)

    df_2d = pd.DataFrame(rows)
    df_2d.to_csv(SSOT_DIR / "ssot_2d_hybrid_comparison.csv", index=False)
    print(df_2d.to_string(index=False), flush=True)


def run_lshape_seed42_per_sample():
    print("\n=== [Wave 3E] Perforated L-Shape Seed-42 Per-Sample Reference (for Paired Wilcoxon) ===", flush=True)
    from run_ncs_v3_m1_m2 import get_lshape_ds, SchurKKTNO2D_NoPhi0
    dsl = get_lshape_ds()
    dom_mask = dsl["mask"].to(DEVICE)
    g64 = make_grid_t(64)
    set_seed(42)
    ml_bb = SchurKKTNO2D_NoPhi0(rank=128, width=48, modes=16, in_ch=4).to(DEVICE)
    opt_l = torch.optim.AdamW(ml_bb.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sc_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=140)
    al, fl, pl, ul = [dsl["train"][k].to(DEVICE) for k in ("a","f","psi","u")]
    alv, flv, plv, ulv = [dsl["val"][k].to(DEVICE) for k in ("a","f","psi","u")]
    bv = 1e9; bst = None
    for ep in range(1, 141):
        ml_bb.train(); pm = torch.randperm(len(al), device=DEVICE)
        for i in range(0, len(al), 32):
            ix = pm[i:i+32]; opt_l.zero_grad()
            _, up, *_ = ml_bb(al[ix], fl[ix], pl[ix], g64, dom_mask, exact_f64=False)
            loss = rel_l2(up, ul[ix])
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(ml_bb.parameters(), 2.0); opt_l.step()
        sc_l.step()
        if ep % 15 == 0 or ep == 140:
            ml_bb.eval()
            with torch.no_grad():
                _, uo, *_ = ml_bb(alv, flv, plv, g64, dom_mask, exact_f64=False)
                ve = float(rel_l2(uo, ulv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in ml_bb.state_dict().items()}
    ml_bb.load_state_dict(bst); ml_bb.eval()
    with torch.no_grad():
        sdh = dsl["ood_hard"]
        ah, fh, ph, ugh = [sdh[k].to(DEVICE) for k in ("a","f","psi","u")]
        mf64 = dom_mask.double().unsqueeze(0)
        ups = [ml_bb(ah[i:i+30], fh[i:i+30], ph[i:i+30], g64, dom_mask, exact_f64=True)[1] for i in range(0, len(ah), 30)]
        up_bb = torch.cat(ups, 0)
        arr = (((up_bb - ugh.double()) * mf64).flatten(1).norm(dim=1)
               / (ugh.double() * mf64).flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0).cpu().numpy()
    np.savez_compressed(SSOT_DIR / "ssot_lshape_bb_seed42.npz", ood_hard__bb_ift=arr)
    print(f"  [L-Shape Seed 42 BB-IFT] mean={arr.mean():.2f}%, median={np.median(arr):.2f}%", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=str, default="all", help="Comma-separated waves: 3a,3a_vram128,3b,chol,3c,3d,3e or all")
    args = ap.parse_args()
    ws = set(w.strip().lower() for w in args.waves.split(",")) if args.waves != "all" else {"3a", "3a_vram128", "3b", "chol", "3c", "3d", "3e"}

    t0 = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    if "3a" in ws:          run_true_unrolled_vs_ift()
    if "3a_vram128" in ws:  run_ift_vram_128()
    if "3b" in ws:          run_neohookean_full100_hybrid()
    if "chol" in ws:        run_direct_cholesky_scaling()
    if "3c" in ws:          run_honest_bb_ablation()
    if "3d" in ws:          run_2d_hybrid_ssot()
    if "3e" in ws:          run_lshape_seed42_per_sample()
    print(f"\n[DONE SSOT WAVE 3] Wall time = {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
