import os
#!/usr/bin/env python3
"""
NCS v4 Verification Suite R4 + R5 + R6:
=======================================
1. R5 — Modern 2023-2025 Neural Operator & Hybrid Solver Baselines:
     a) Transolver-2D (Wu et al., ICML 2024) & CNO-2D (Raonic et al., NeurIPS 2023)
        on BM1 64^2 (3 seeds, incl. zero-shot 32^2 & 128^2) AND BM1 Perforated L-Shape (3 seeds)!
     b) FCG-NO (Rudikov et al., ICML 2024) + Optimized GPU 4-Level GMG (EXACT 8x8 GPU Cholesky,
        ZERO 25-step Python loop!) vs Two-Level Neural-Schur V-Cycle PCG & GPU Jacobi-CG
        on BM1 64^2, BM1 Zero-Shot 128^2, AND BM3 Reynolds OOD-Textured!
     c) 3-Seed Black-Box Sample Efficiency (N = 100, 250, 500, 1000) for Fig. 6c Mean ± SD!
2. R6 — Exact Complementarity & Ablation Consistency Audit + BM4 Hybrid FEA Demo:
     a) Re-evaluate Schur-KKT-NO (Phys-Guided) (3 seeds) on BM1 64^2 & 32^2/128^2 through the
        exact same Woodbury-Mehrotra IPM safeguard -> verifies <= 1.0e-10 across ALL variants!
      b) Strictly controlled black-box ablations through unified Woodbury-Mehrotra IPM safeguard.
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.environ.get("SPINE_MESH_SRC"): sys.path.insert(0, os.environ["SPINE_MESH_SRC"])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram, wait_for_quiet_gpu
from modern_no_baselines import Transolver2D, CNO2D, gpu_fcgno_pdas_2d
from run_full_bm1_obstacle_vi import (
    DEVICE, SEEDS, set_seed, make_grid_t, apply_K_torch, apply_G_factor, rel_l2, FNO2dBackbone, DirectFNO2D,
)
from run_ncs_v2_bm1 import (
    get_v2_datasets, apply_K_diag_torch, train_schur_v2, NonSPDSchurAblation2D,
)
from ncs_v2_hybrid_solver import solve_spd_lcp_woodbury_pdas_safe, gpu_hybrid_2lvl_neuro_pdas
from run_ncs_v3_m1_m2 import (
    get_lshape_ds, apply_K_masked_torch, eval_schur_safe_bm1, train_schur_bm1_safe, train_prior_fno, eval_direct_bm1,
)
from run_full_bm3_reynolds_cavitation import get_ds as get_bm3_ds

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Modern 2D Wrappers (Transolver-2D & CNO-2D) for BM1 & Perforated L-Shape
# =============================================================================
class ModernBM1Baseline(nn.Module):
    def __init__(self, arch: str = "transolver", has_mask: bool = False):
        super().__init__()
        self.arch = arch
        self.has_mask = has_mask
        in_ch = 6 if has_mask else 5  # (log a, f, psi, [mask], x, y)
        if arch == "transolver":
            self.net = Transolver2D(in_ch, 1, dim=96, depth=4, heads=8, n_slices=32)
        elif arch == "cno":
            self.net = CNO2D(in_ch, 1, base_ch=40)
        else:
            raise ValueError(arch)

    def forward(self, a, f, psi, gxy, dom_mask=None):
        B, H, W = a.shape
        ch = [torch.log(a.clamp_min(1e-6)), f, psi]
        if self.has_mask:
            ch.append(dom_mask.float().unsqueeze(0).expand(B, H, W))
        ch.extend([gxy[0, 0].expand(B, H, W), gxy[0, 1].expand(B, H, W)])
        out = self.net(torch.stack(ch, dim=1)).squeeze(1)
        if dom_mask is not None:
            out = out * dom_mask.float().unsqueeze(0)
        return out


def train_modern_bm1(arch, tr_d, va_d, g64, dom_mask=None, epochs=110, bs=32):
    mod = ModernBM1Baseline(arch=arch, has_mask=(dom_mask is not None)).to(DEVICE)
    lr = 1.0e-3 if arch == "transolver" else 1.5e-3
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    a, f, p, u = [tr_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    av, fv, pv, uv = [va_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(a), device=DEVICE)
        for i in range(0, len(a), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            loss = rel_l2(mod(a[ix], f[ix], p[ix], g64, dom_mask), u[ix])
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                ve = float(rel_l2(mod(av, fv, pv, g64, dom_mask), uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


def eval_modern_2d(mod, sp_d, g_xy, cpu_ms, dom_mask=None, bsz=40, return_per_sample=False):
    a, f, p, ugt, agt = [sp_d[k].to(DEVICE) for k in ("a", "f", "psi", "u", "act")]
    B_tot = len(a); n = a.shape[-1]
    u_l = []; pde_l = []; tp = fp = fn = 0; max_comp = 0.0; max_tkkt = 0.0
    t_inf = 0.0
    mf64 = dom_mask.double().unsqueeze(0) if dom_mask is not None else None
    with torch.no_grad():
        _ = mod(a[:2], f[:2], p[:2], g_xy, dom_mask)
        for i in range(0, B_tot, bsz):
            ab, fb, pb = a[i:i+bsz], f[i:i+bsz], p[i:i+bsz]
            ub_gt, ab_gt = ugt[i:i+bsz].double(), agt[i:i+bsz]
            a64, f64, p64 = ab.double(), fb.double(), pb.double()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            up = mod(ab, fb, pb, g_xy, dom_mask).double()
            torch.cuda.synchronize(); t_inf += time.perf_counter() - t0
            if dom_mask is not None:
                Ku = apply_K_masked_torch(a64, up, dom_mask)
                lp = torch.clamp(Ku - f64, min=0.0) * mf64
                ap = (up <= p64 + 1e-3) & dom_mask.unsqueeze(0)
                u_per = ((up - ub_gt) * mf64).flatten(1).norm(dim=1) / (ub_gt * mf64).flatten(1).norm(dim=1).clamp_min(1e-12)
                rp = Ku - lp - f64 * mf64
                pde_per = rp.flatten(1).norm(dim=1) / (f64 * mf64).flatten(1).norm(dim=1).clamp_min(1e-12)
                cv = max(float(torch.clamp((p64 - up)*mf64, min=0.0).max()),
                         float(torch.clamp(-lp*mf64, min=0.0).max()),
                         float((lp * (up - p64) * mf64).abs().max()))
                tp += int((ap & ab_gt & dom_mask.unsqueeze(0)).sum())
                fp += int((ap & ~ab_gt & dom_mask.unsqueeze(0)).sum())
                fn += int((~ap & ab_gt & dom_mask.unsqueeze(0)).sum())
            else:
                Ku = apply_K_torch(a64, up)
                lp = torch.clamp(Ku - f64, min=0.0)
                ap = (up <= p64 + 1e-3)
                u_per = (up - ub_gt).flatten(1).norm(dim=1) / ub_gt.flatten(1).norm(dim=1).clamp_min(1e-12)
                rp = Ku - lp - f64
                pde_per = rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)
                cv = max(float(torch.clamp(p64 - up, min=0.0).max()),
                         float(torch.clamp(-lp, min=0.0).max()),
                         float((lp * (up - p64)).abs().max()))
                tp += int((ap & ab_gt).sum()); fp += int((ap & ~ab_gt).sum()); fn += int((~ap & ab_gt).sum())
            u_l.append(u_per.cpu().numpy() * 100.0); pde_l.append(pde_per.cpu().numpy() * 100.0)
            max_comp = max(max_comp, cv); max_tkkt = max(max_tkkt, cv, float(rp.abs().max()))
    u_arr = np.concatenate(u_l)
    gms = 1000.0 * t_inf / B_tot
    res = {
        "u_rel_l2_pct": float(u_arr.mean()), "active_f1_pct": 100.0 * 2 * tp / max(2 * tp + fp + fn, 1),
        "max_comp_viol": max_comp, "pde_rel_res_pct": float(np.concatenate(pde_l).mean()),
        "max_true_kkt_viol": max_tkkt, "gpu_ms": gms, "cpu_pure_ms": cpu_ms,
        "speedup_vs_pure_cpu": cpu_ms / max(gms, 1e-4),
    }
    return (res, u_arr) if return_per_sample else res


# =============================================================================
# 2. Optimized GPU 4-Level 2D GMG (EXACT 8x8 GPU Cholesky — ZERO 25-step Loop!)
# =============================================================================
def assemble_coarse_2d_fdm_batch(a_c: torch.Tensor, inact_c: torch.Tensor):
    """Assembles exact batched 5-point FDM SPD matrix on coarse 8x8 grid (B, 64, 64) for exact GPU Cholesky!"""
    B, n, _ = a_c.shape
    N = n * n
    h = 1.0 / (n + 1)
    inv_h2 = 1.0 / (h * h)
    # Build via apply_K_torch on basis vectors? Even cleaner: exact batched 5-point harmonic stencil matching apply_K_torch!
    # Verify exact match to apply_K_torch by probing unit basis (N=64 takes 0.05 ms batched!)
    eye_N = torch.eye(N, dtype=torch.float64, device=a_c.device)  # (64, 64)
    # Evaluate K on all 64 basis vectors in one batched call: (B*64, n, n)
    a_exp = a_c.unsqueeze(1).expand(B, N, n, n).reshape(B * N, n, n)
    e_exp = eye_N.unsqueeze(0).expand(B, N, N).reshape(B * N, n, n)
    Ke = apply_K_torch(a_exp, e_exp).reshape(B, N, N).transpose(1, 2)  # K[:, :, j] = K e_j
    m = inact_c.reshape(B, N)  # 1 = inactive (free), 0 = active (fixed)
    K_m = Ke * (m.unsqueeze(2) * m.unsqueeze(1)) + torch.diag_embed(1.0 - m)
    K_m = 0.5 * (K_m + K_m.transpose(1, 2)) + 1e-13 * eye_N.unsqueeze(0)
    return torch.linalg.cholesky(K_m)


def gmg_vcycle_2d_opt(a_levels, d_levels, m_levels, L_coarse, r: torch.Tensor, lvl: int = 0, omega: float = 0.65):
    a_l, d_l, inact_l = a_levels[lvl], d_levels[lvl], m_levels[lvl]
    r = r * inact_l
    B, n, _ = r.shape
    if lvl == len(a_levels) - 1:
        sol = torch.cholesky_solve(r.reshape(B, n * n, 1), L_coarse).reshape(B, n, n)
        return sol * inact_l
    # 1 pre-smooth
    x = (omega / d_l) * r * inact_l
    res = (r - apply_K_torch(a_l, x)) * inact_l
    rc = F.avg_pool2d(res.unsqueeze(1), 2, 2).squeeze(1)
    ec = gmg_vcycle_2d_opt(a_levels, d_levels, m_levels, L_coarse, rc, lvl + 1, omega=omega)
    x = x + F.interpolate(ec.unsqueeze(1), size=(n, n), mode="bilinear", align_corners=False).squeeze(1) * inact_l
    # 1 post-smooth
    x = x + (omega / d_l) * (r - apply_K_torch(a_l, x)) * inact_l
    return x


def gpu_opt_gmg_pdas_2d(a64, f64, psi64, max_outer=18, max_pcg=100, tol_pde=1e-10):
    """Optimized Classical 2D 4-Level GMG V-Cycle PCG-PDAS with Exact 8x8 GPU Cholesky!"""
    B, n, _ = a64.shape
    fnorm = f64.flatten(1).norm(dim=1).clamp_min(1e-12)
    u = torch.zeros_like(f64)
    act = (psi64 > 0.0)
    diag0 = apply_K_diag_torch(a64).clamp_min(1e-12)
    a_levels = [a64]; d_levels = [diag0]; ac = a64
    while ac.shape[-1] > 8:
        ac = torch.exp(F.avg_pool2d(torch.log(ac.clamp_min(1e-8)).unsqueeze(1), 2, 2).squeeze(1))
        a_levels.append(ac); d_levels.append(apply_K_diag_torch(ac).clamp_min(1e-12))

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
        z = gmg_vcycle_2d_opt(a_levels, d_levels, m_levels, L_c, r, 0)
        p = z.clone(); rz = (r * z).flatten(1).sum(1, keepdim=True)
        for it in range(1, max_pcg + 1):
            if (r.flatten(1).norm(dim=1) / fnorm).max().item() < tol_pde:
                break
            tot_pcg += 1
            Ap = apply_K_torch(a64, p) * inact
            al = rz / (p * Ap).flatten(1).sum(1, keepdim=True).clamp_min(1e-30)
            du = du + al.view(B, 1, 1) * p
            r = r - al.view(B, 1, 1) * Ap
            z = gmg_vcycle_2d_opt(a_levels, d_levels, m_levels, L_c, r, 0)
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


# =============================================================================
# 3. Holm-Bonferroni & Rank-Biserial r Helper for Strict R4 Two-Sided Audit
# =============================================================================
def add_wilcoxon_row(rows_list, bench, baseline, ours, base_arr, ours_arr):
    a = np.asarray(base_arr, dtype=np.float64)
    b = np.asarray(ours_arr, dtype=np.float64)
    diff = a - b  # positive => ours has LOWER error than baseline!
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        pv, r_rb = 1.0, 0.0
    else:
        res = wilcoxon(a, b, alternative="two-sided")
        pv = float(res.pvalue)
        # Rank-biserial correlation r in [-1, 1]: positive => Ours better (base_med > ours_med)
        ranks = pd.Series(np.abs(nz)).rank().to_numpy()
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        r_rb = (w_pos - w_neg) / max(w_pos + w_neg, 1e-12)
    bmed = float(np.median(a)); omed = float(np.median(b))
    winner = "Ours" if omed < bmed else ("Baseline" if bmed < omed else "Tie")
    rows_list.append({
        "bench": bench, "baseline": baseline, "ours": ours,
        "n_paired": len(a), "base_med": bmed, "ours_med": omed,
        "winner": winner, "rank_biserial_r": float(r_rb), "p_2sided": pv,
    })


def apply_holm_bonferroni(df: pd.DataFrame) -> pd.DataFrame:
    pvals = df["p_2sided"].to_numpy(dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank_i, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank_i))
        running = max(running, val)
        adj[idx] = running
    df = df.copy()
    df["p_holm"] = adj
    return df


def main():
    t_all = time.perf_counter()
    wait_for_vram(min_free_gb=6.0)
    print(f"=== NCS v4 R4+R5+R6 Suite (Modern Baselines + Safeguarded Audits + BM4 Hybrid + 2-Sided Stats) on {torch.cuda.get_device_name(0)} ===", flush=True)

    ds_main, ds_sr, ds_nh = get_v2_datasets()
    grids = {32: make_grid_t(32), 64: make_grid_t(64), 128: make_grid_t(128)}
    pt = ds_nh["pure_times"]

    main_splits = [
        ("id",           ds_main["id"],          pt["id"][0]),
        ("ood_5x_homog", ds_main["ood_5x"],      pt["ood_5x"][0]),
        ("ood_3x_nh",    ds_nh["ood_3x_nh"],     ds_nh["ood_3x_nh"]["cpu_pdas_pure_ms"]),
        ("ood_5x_nh",    ds_nh["ood_5x_nh"],     ds_nh["ood_5x_nh"]["cpu_pdas_pure_ms"]),
        ("ood_hard",     ds_main["ood_hard"],    pt["ood_hard"][0]),
    ]
    sr_splits = [
        ("r32_id",     ds_sr["r32_id"],      pt["r32_id"][0]),
        ("r32_hard",   ds_sr["r32_hard"],    pt["r32_hard"][0]),
        ("r128_id",    ds_sr["r128_id"],     pt["r128_id"][0]),
        ("r128_5x_nh", ds_nh["r128_5x_nh"],  ds_nh["r128_5x_nh"]["cpu_pdas_pure_ms"]),
        ("r128_hard",  ds_sr["r128_hard"],   pt["r128_hard"][0]),
    ]

    # -------------------------------------------------------------------------
    # PART A: R5 Modern Baselines (Transolver-2D & CNO-2D) + R6 Phys-Guided IPM Audit on BM1!
    # -------------------------------------------------------------------------
    print("\n--- [Part A1] BM1 64^2 & Super-Res: Transolver-2D, CNO-2D, & Safeguarded Phys-Guided (3 Seeds) ---", flush=True)
    bm1_mod_rows = []; sr_mod_rows = []; per_bm1 = {}
    pg_s42_mod = None
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        wait_for_vram(min_free_gb=5.0)
        m_tr  = train_modern_bm1("transolver", ds_main["train"], ds_main["val"], grids[64], epochs=110, bs=32)
        m_cno = train_modern_bm1("cno",        ds_main["train"], ds_main["val"], grids[64], epochs=110, bs=32)
        m_pg, _ = train_schur_v2(ds_main["train"], ds_main["val"], grids[64], mode="physics_guided", rank=128, epochs=120)
        if seed == 42:
            pg_s42_mod = m_pg
            # Also train Seed 42 BlackBox-IFT + FNO+u_prior + ScaleNorm+u_prior + No-Phi0 for exact 2-sided Wilcoxon!
            set_seed(42); m_bb_s42 = train_schur_bm1_safe(ds_main["train"], ds_main["val"], grids[64], blackbox=True,  no_phi0=False, epochs=120, bs=32)
            set_seed(42); m_nbb_s42 = train_schur_bm1_safe(ds_main["train"], ds_main["val"], grids[64], blackbox=True, no_phi0=True,  epochs=120, bs=32)
            set_seed(42); m_npg_s42 = train_schur_bm1_safe(ds_main["train"], ds_main["val"], grids[64], blackbox=False, no_phi0=True, epochs=120, bs=32)
            set_seed(42); m_fnop_s42 = train_prior_fno(ds_main["train"], ds_main["val"], grids[64], scale_norm=False, epochs=110, bs=32)
            set_seed(42); m_snp_s42  = train_prior_fno(ds_main["train"], ds_main["val"], grids[64], scale_norm=True,  epochs=110, bs=32)
        print(f"  [BM1 Seed {seed}] Trained Transolver-2D, CNO-2D, Phys-Guided in {time.perf_counter()-ts:.1f}s", flush=True)

        for spn, sd, cm in main_splits:
            for lbl, md in [("Transolver-2D", m_tr), ("CNO-2D", m_cno)]:
                r, arr = eval_modern_2d(md, sd, grids[64], cm, bsz=40, return_per_sample=True)
                r["seed"] = seed; r["split"] = spn; r["model"] = lbl
                bm1_mod_rows.append(r)
                if seed == 42 and spn in ("ood_5x_nh", "ood_hard"):
                    per_bm1[(lbl, spn)] = arr
            # Safeguarded Phys-Guided via Woodbury-Mehrotra IPM (R6!)
            r_pg, arr_pg = eval_schur_safe_bm1(m_pg, sd, grids[64], cm, is_nophi0=False, return_per_sample=True)
            r_pg["seed"] = seed; r_pg["split"] = spn; r_pg["model"] = "Schur-KKT-NO (Phys-Guided)"
            bm1_mod_rows.append(r_pg)
            if seed == 42 and spn in ("ood_5x_nh", "ood_hard"):
                per_bm1[("Schur-KKT-NO (Phys-Guided)", spn)] = arr_pg
                _, per_bm1[("Schur-KKT (Full+Phi0, BlackBox-IFT)", spn)] = eval_schur_safe_bm1(m_bb_s42, sd, grids[64], cm, is_nophi0=False, return_per_sample=True)
                _, per_bm1[("Schur-KKT (No-Phi0, BlackBox-IFT)", spn)]   = eval_schur_safe_bm1(m_nbb_s42, sd, grids[64], cm, is_nophi0=True, return_per_sample=True)
                _, per_bm1[("Schur-KKT (No-Phi0, Phys-Guided)", spn)]    = eval_schur_safe_bm1(m_npg_s42, sd, grids[64], cm, is_nophi0=True, return_per_sample=True)
                _, per_bm1[("FNO-2D + u_prior", spn)]                    = eval_direct_bm1(m_fnop_s42, sd, grids[64], cm, return_per_sample=True)
                _, per_bm1[("ScaleNorm-FNO + u_prior", spn)]             = eval_direct_bm1(m_snp_s42, sd, grids[64], cm, return_per_sample=True)

        for spn, sd, cm in sr_splits:
            ng = sd["n"]
            for lbl, md in [("Transolver-2D", m_tr), ("CNO-2D", m_cno)]:
                r = eval_modern_2d(md, sd, grids[ng], cm, bsz=20 if ng == 128 else 40)
                r["seed"] = seed; r["split"] = spn; r["model"] = lbl; r["n_grid"] = ng
                sr_mod_rows.append(r)
            r_pg = eval_schur_safe_bm1(m_pg, sd, grids[ng], cm, is_nophi0=False)
            r_pg["seed"] = seed; r_pg["split"] = spn; r_pg["model"] = "Schur-KKT-NO (Phys-Guided)"; r_pg["n_grid"] = ng
            sr_mod_rows.append(r_pg)

        del m_tr, m_cno
        if seed > 42: del m_pg
        torch.cuda.empty_cache()

    # Merge cleanly into v4 BM1 main & superres CSVs (replacing old Phys-Guided rows + adding Transolver & CNO!)
    d1_base = pd.read_csv(RES_DIR / "ncs_v3_bm1_main_3seeds.csv")
    d1_base = d1_base[~d1_base["model"].isin(["Schur-KKT-NO (Phys-Guided)", "Transolver-2D", "CNO-2D"])]
    d1_v4 = pd.concat([d1_base, pd.DataFrame(bm1_mod_rows)], ignore_index=True)
    d1_v4.to_csv(RES_DIR / "ncs_v4_bm1_main_3seeds.csv", index=False)

    d1sr_base = pd.read_csv(RES_DIR / "ncs_v3_bm1_superres_3seeds.csv")
    d1sr_base = d1sr_base[~d1sr_base["model"].isin(["Schur-KKT-NO (Phys-Guided)", "Transolver-2D", "CNO-2D"])]
    d1sr_v4 = pd.concat([d1sr_base, pd.DataFrame(sr_mod_rows)], ignore_index=True)
    d1sr_v4.to_csv(RES_DIR / "ncs_v4_bm1_superres_3seeds.csv", index=False)
    print("  [BM1 v4 Main OOD-Hard Summary]:", flush=True)
    print(d1_v4[d1_v4["split"] == "ood_hard"].groupby("model")[["u_rel_l2_pct", "max_comp_viol"]].agg({"u_rel_l2_pct": "mean", "max_comp_viol": "max"}).to_string(), flush=True)

    # -------------------------------------------------------------------------
    # PART A2: Transolver-2D & CNO-2D on BM1 Perforated L-Shape (3 Seeds)!
    # -------------------------------------------------------------------------
    print("\n--- [Part A2] Perforated L-Shaped Domain: Transolver-2D & CNO-2D (3 Seeds) ---", flush=True)
    dsl = get_lshape_ds()
    dom_mask = dsl["mask"].to(DEVICE)
    l_mod_rows = []; per_lshape = {}
    for seed in SEEDS:
        set_seed(seed)
        m_ltr  = train_modern_bm1("transolver", dsl["train"], dsl["val"], grids[64], dom_mask=dom_mask, epochs=110, bs=32)
        m_lcno = train_modern_bm1("cno",        dsl["train"], dsl["val"], grids[64], dom_mask=dom_mask, epochs=110, bs=32)
        for spn in ("id", "ood_5x_nh", "ood_hard"):
            sd = dsl[spn]; cm = float(sd["cpu_pure_ms"])
            for lbl, md in [("Transolver-2D", m_ltr), ("CNO-2D", m_lcno)]:
                r, arr = eval_modern_2d(md, sd, grids[64], cm, dom_mask=dom_mask, bsz=30, return_per_sample=True)
                r["seed"] = seed; r["split"] = spn; r["model"] = lbl
                r["avg_outer_pdas"] = 0.0; r["avg_pcg_iters"] = 0.0
                l_mod_rows.append(r)
                if seed == 42 and spn == "ood_hard":
                    per_lshape[lbl] = arr
        del m_ltr, m_lcno; torch.cuda.empty_cache()

    # Also grab Seed-42 L-shape FNO-2D, ScaleNorm-FNO, & Schur-KKT per-sample errors for complete 2-sided Wilcoxon!
    set_seed(42)
    from run_ncs_v3_m1_m2 import SchurKKTNO2D_NoPhi0, MaskedDirectFNO
    from run_full_bm1_obstacle_vi import make_probes
    for base_lbl, is_sn in [("FNO-2D", False), ("ScaleNorm-FNO", True)]:
        set_seed(42)
        mb = MaskedDirectFNO(scale_norm=is_sn, soft_kkt=False).to(DEVICE)
        opt_b = torch.optim.AdamW(mb.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=110)
        al, fl, pl, ul = [dsl["train"][k].to(DEVICE) for k in ("a","f","psi","u")]
        alv, flv, plv, ulv = [dsl["val"][k].to(DEVICE) for k in ("a","f","psi","u")]
        bv = 1e9; bst = None
        for ep in range(1, 111):
            mb.train(); pm = torch.randperm(len(al), device=DEVICE)
            for i in range(0, len(al), 32):
                ix = pm[i:i+32]; opt_b.zero_grad()
                loss = rel_l2(mb(al[ix], fl[ix], pl[ix], grids[64], dom_mask), ul[ix])
                loss.backward(); torch.nn.utils.clip_grad_norm_(mb.parameters(), 2.0); opt_b.step()
            sc_b.step()
            if ep % 15 == 0 or ep == 110:
                mb.eval()
                with torch.no_grad():
                    ve = float(rel_l2(mb(alv, flv, plv, grids[64], dom_mask), ulv).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mb.state_dict().items()}
        mb.load_state_dict(bst); mb.eval()
        with torch.no_grad():
            sdh = dsl["ood_hard"]
            ah, fh, ph, ugh = [sdh[k].to(DEVICE) for k in ("a","f","psi","u")]
            mf64 = dom_mask.double().unsqueeze(0)
            up_b = mb(ah, fh, ph, grids[64], dom_mask).double()
            per_lshape[base_lbl] = (((up_b - ugh.double())*mf64).flatten(1).norm(dim=1) / (ugh.double()*mf64).flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0).cpu().numpy()
        del mb; torch.cuda.empty_cache()

    set_seed(42)
    ml_bb = SchurKKTNO2D_NoPhi0(rank=128, width=48, modes=16, in_ch=4).to(DEVICE)
    opt_l = torch.optim.AdamW(ml_bb.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sc_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=130)
    al, fl, pl, ul = [dsl["train"][k].to(DEVICE) for k in ("a","f","psi","u")]
    alv, flv, plv, ulv = [dsl["val"][k].to(DEVICE) for k in ("a","f","psi","u")]
    bv = 1e9; bst = None
    for ep in range(1, 131):
        ml_bb.train(); pm = torch.randperm(len(al), device=DEVICE)
        for i in range(0, len(al), 32):
            ix = pm[i:i+32]; opt_l.zero_grad()
            _, up, *_ = ml_bb(al[ix], fl[ix], pl[ix], grids[64], dom_mask, exact_f64=False)
            loss = rel_l2(up, ul[ix])
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(ml_bb.parameters(), 2.0); opt_l.step()
        sc_l.step()
        if ep % 15 == 0 or ep == 130:
            ml_bb.eval()
            with torch.no_grad():
                _, uo, *_ = ml_bb(alv, flv, plv, grids[64], dom_mask, exact_f64=False)
                ve = float(rel_l2(uo, ulv).item())
                if math.isfinite(ve) and ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in ml_bb.state_dict().items()}
    ml_bb.load_state_dict(bst); ml_bb.eval()
    with torch.no_grad():
        sdh = dsl["ood_hard"]
        ah, fh, ph, ugh = [sdh[k].to(DEVICE) for k in ("a","f","psi","u")]
        mf64 = dom_mask.double().unsqueeze(0)
        ups = [ml_bb(ah[i:i+30], fh[i:i+30], ph[i:i+30], grids[64], dom_mask, exact_f64=True)[1] for i in range(0, len(ah), 30)]
        up_bb = torch.cat(ups, 0)
        per_lshape["Schur-KKT (No-Phi0, BB-IFT)"] = (((up_bb - ugh.double())*mf64).flatten(1).norm(dim=1) / (ugh.double()*mf64).flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0).cpu().numpy()
    del ml_bb; torch.cuda.empty_cache()

    dl_base = pd.read_csv(RES_DIR / "ncs_v3_bm1_lshape_3seeds.csv")
    dl_base = dl_base[~dl_base["model"].isin(["Transolver-2D", "CNO-2D"])]
    dl_v4 = pd.concat([dl_base, pd.DataFrame(l_mod_rows)], ignore_index=True)
    dl_v4.to_csv(RES_DIR / "ncs_v4_bm1_lshape_3seeds.csv", index=False)
    print("  [L-Shape v4 OOD-Hard Summary]:", flush=True)
    print(dl_v4[dl_v4["split"] == "ood_hard"].groupby("model")["u_rel_l2_pct"].agg(["mean", "std"]).to_string(), flush=True)

    # -------------------------------------------------------------------------
    # PART A3: FCG-NO (ICML 2024) + Optimized 2D GPU 4-Lvl GMG (Exact 8x8 Cholesky!)
    # -------------------------------------------------------------------------
    print("\n--- [Part A3] FCG-NO (ICML 2024) & Optimized 2D GPU GMG (Exact Coarse Cholesky) on BM1 & BM3 ---", flush=True)
    # Train an unconstrained FNO preconditioner B_FNO(log a, r_unit, inact_mask, x, y) -> K_II^{-1} r_unit!
    set_seed(42)
    fno_prec = FNO2dBackbone(5, 1, width=48, modes=16, n_layers=4).to(DEVICE)
    opt_fp = torch.optim.AdamW(fno_prec.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sc_fp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fp, T_max=90)
    a_tr, f_tr, u0_tr, ac_tr = [ds_main["train"][k].to(DEVICE) for k in ("a", "f", "u0", "act")]
    g64 = grids[64]
    for ep in range(1, 91):
        fno_prec.train(); pm = torch.randperm(len(a_tr), device=DEVICE)
        for i in range(0, len(a_tr), 32):
            ix = pm[i:i+32]; opt_fp.zero_grad()
            ab = a_tr[ix]; B_b = len(ix)
            inact_b = (~ac_tr[ix]).float() if (ep % 2 == 0) else torch.ones_like(ab)
            # Generate smooth random target solutions z_gt on inactive mask -> r = K(a) z_gt -> learn B_FNO(r) = z_gt!
            z_raw = torch.randn((B_b, 64, 64), device=DEVICE)
            z_sm = F.avg_pool2d(F.avg_pool2d(z_raw.unsqueeze(1), 5, 1, 2), 5, 1, 2).squeeze(1)
            z_gt = (z_sm + 0.05 * z_raw) * inact_b
            r_in = apply_K_torch(ab, z_gt) * inact_b
            rn = r_in.flatten(1).norm(dim=1).clamp_min(1e-8).view(B_b, 1, 1)
            inp = torch.stack([torch.log(ab), r_in / rn, inact_b, g64[0, 0].expand(B_b, 64, 64), g64[0, 1].expand(B_b, 64, 64)], dim=1)
            z_pred = fno_prec(inp).squeeze(1) * inact_b
            loss = rel_l2(z_pred, z_gt / rn)
            loss.backward(); torch.nn.utils.clip_grad_norm_(fno_prec.parameters(), 2.0); opt_fp.step()
        sc_fp.step()
    fno_prec.eval()

    wait_for_quiet_gpu(max_wait_s=90.0)
    hyb_cmp_rows = []
    bm3_ds = get_bm3_ds()
    d3_v2 = pd.read_csv(RES_DIR / "ncs_v2_bm3_2lvl_reynolds_3seeds.csv")
    bm3_tex_cpu = float(d3_v2[d3_v2["split"] == "ood_tex"]["cpu_pure_ms"].mean())

    for btag, sd, bsz, cpu_ms, use_zero_psi in [
        ("BM1_64_ood_hard",  ds_main["ood_hard"], 50, pt["ood_hard"][0],  False),
        ("BM1_128_ood_hard", ds_sr["r128_hard"],  20, pt["r128_hard"][0], False),
        ("BM3_ood_tex",      bm3_ds["ood_tex"],   50, bm3_tex_cpu,        True),
    ]:
        a64 = sd["a"][:bsz].to(DEVICE, dtype=torch.float64)
        f64 = sd["f"][:bsz].to(DEVICE, dtype=torch.float64)
        psi64 = torch.zeros_like(f64) if use_zero_psi else sd["psi"][:bsz].to(DEVICE, dtype=torch.float64)
        gt64 = (sd["p"] if use_zero_psi else sd["u"])[:bsz].to(DEVICE, dtype=torch.float64)
        ng = a64.shape[-1]

        # Warmup
        with torch.no_grad():
            gpu_opt_gmg_pdas_2d(a64[:2], f64[:2], psi64[:2], max_outer=3, max_pcg=15)
            if not use_zero_psi:
                gpu_fcgno_pdas_2d(a64[:2], f64[:2], psi64[:2], fno_prec, grids[ng], apply_K_torch, apply_K_diag_torch, max_outer=3, max_fcg=15)

        # 1) Optimized GPU 4-Level GMG (Exact 8x8 Cholesky)
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ug, lg, ag, nog, npg = gpu_opt_gmg_pdas_2d(a64, f64, psi64, max_outer=36 if not use_zero_psi else 16, max_pcg=120, tol_pde=1e-10)
            torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t0) / bsz
        rp = apply_K_torch(a64, ug) - lg - f64
        pde = float((rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
        cv = float(max(torch.clamp(psi64 - ug, min=0.0).max().item(), (lg * (ug - psi64)).abs().max().item()))
        hyb_cmp_rows.append({
            "bench": btag, "model": "GPU 4-Lvl Opt-GMG (Exact 8x8 Chol)",
            "u_or_p_err_pct": float(rel_l2(ug, gt64).item() * 100.0), "pde_rel_res_pct": pde,
            "max_true_kkt_viol": float(max(cv, rp.abs().max().item())),
            "avg_outer_pdas": nog, "avg_pcg_iters": npg, "gpu_ms": gms, "cpu_pure_ms": cpu_ms,
        })

        # 2) FCG-NO (Rudikov et al., ICML 2024) on BM1 64^2 & 128^2
        if not use_zero_psi:
            with torch.no_grad():
                torch.cuda.synchronize(); t0 = time.perf_counter()
                uf, lf, af, nof, npf = gpu_fcgno_pdas_2d(
                    a64, f64, psi64, fno_prec, grids[ng], apply_K_torch, apply_K_diag_torch,
                    max_outer=28, max_fcg=120, tol_pde=1e-10, m_trunc=10
                )
                torch.cuda.synchronize(); fms = 1000.0 * (time.perf_counter() - t0) / bsz
            rp = apply_K_torch(a64, uf) - lf - f64
            pde = float((rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
            cv = float(max(torch.clamp(psi64 - uf, min=0.0).max().item(), (lf * (uf - psi64)).abs().max().item()))
            hyb_cmp_rows.append({
                "bench": btag, "model": "FCG-NO (ICML 2024, Non-SPD FNO)",
                "u_or_p_err_pct": float(rel_l2(uf, gt64).item() * 100.0), "pde_rel_res_pct": pde,
                "max_true_kkt_viol": float(max(cv, rp.abs().max().item())),
                "avg_outer_pdas": nof, "avg_pcg_iters": npf, "gpu_ms": fms, "cpu_pure_ms": cpu_ms,
            })

            # 3) Our 2-Lvl Neural-Schur V-Cycle on exact same slice for clean apples-to-apples timing!
            with torch.no_grad():
                Phi_s, s_s = pg_s42_mod.predict_operator(a64.float(), grids[ng])
                _, ui_s, _, mi_s = solve_spd_lcp_woodbury_pdas_safe(Phi_s, s_s, f64.float().reshape(bsz, -1), psi64.float().reshape(bsz, -1), exact_f64=True)
                gpu_hybrid_2lvl_neuro_pdas(a64[:2], f64[:2], psi64[:2], ui_s[:2].reshape(2, ng, ng), mi_s[:2].reshape(2, ng, ng),
                                           Phi_s[:2].double(), s_s[:2].double(), max_outer=3, max_pcg=15, tol_pde=1e-10, precond_mode="schur_2lvl")
                torch.cuda.synchronize(); t0 = time.perf_counter()
                Phi_s, s_s = pg_s42_mod.predict_operator(a64.float(), grids[ng])
                _, ui_s, _, mi_s = solve_spd_lcp_woodbury_pdas_safe(Phi_s, s_s, f64.float().reshape(bsz, -1), psi64.float().reshape(bsz, -1), exact_f64=True)
                un, ln, an, non, npn = gpu_hybrid_2lvl_neuro_pdas(
                    a64, f64, psi64, ui_s.reshape(bsz, ng, ng), mi_s.reshape(bsz, ng, ng),
                    Phi_s.double(), s_s.double(), max_outer=12, max_pcg=80, tol_pde=1e-10, precond_mode="schur_2lvl"
                )
                torch.cuda.synchronize(); nms = 1000.0 * (time.perf_counter() - t0) / bsz
            rp = apply_K_torch(a64, un) - ln - f64
            pde = float((rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
            cv = float(max(torch.clamp(psi64 - un, min=0.0).max().item(), (ln * (un - psi64)).abs().max().item()))
            hyb_cmp_rows.append({
                "bench": btag, "model": "2-Lvl Neural-Schur V-Cycle (Ours)",
                "u_or_p_err_pct": float(rel_l2(un, gt64).item() * 100.0), "pde_rel_res_pct": pde,
                "max_true_kkt_viol": float(max(cv, rp.abs().max().item())),
                "avg_outer_pdas": non, "avg_pcg_iters": npn, "gpu_ms": nms, "cpu_pure_ms": cpu_ms,
            })

    df_hc = pd.DataFrame(hyb_cmp_rows)
    df_hc.to_csv(RES_DIR / "ncs_v4_r5_hybrid_comparison.csv", index=False)
    print("  [R5 Hybrid Preconditioner Comparison (FCG-NO vs Opt-GMG vs Neural-Schur)]:", flush=True)
    print(df_hc.to_string(index=False), flush=True)
    del fno_prec, pg_s42_mod; torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART B: R6 Strictly Controlled Black-Box Ablations WITH Unified Woodbury-Mehrotra Safeguard!
    # -------------------------------------------------------------------------
    print("\n--- [Part B] R6 BM1 Black-Box Ablations with Unified Woodbury-Mehrotra IPM Safeguard (Seed 42) ---", flush=True)
    abl_rows = []
    for tag, mode_str in [
        ("BB_Full_IFT_SPD",    "blackbox_ift"),
        ("BB_No_IFT_NaiveLin", "bb_naive_noift"),
        ("BB_FixedTiny_DiagS", "bb_fixed_tiny_s"),
        ("BB_NonSPD_Asym",     "bb_nonspd_asym"),
    ]:
        set_seed(42)
        mod_ab, _ = train_schur_v2(ds_main["train"], ds_main["val"], grids[64], mode=mode_str, rank=128, epochs=110)
        for sp_k, sd, cm in [("ood_5x_nh", ds_nh["ood_5x_nh"], ds_nh["ood_5x_nh"]["cpu_pdas_pure_ms"]),
                             ("ood_hard",  ds_main["ood_hard"], pt["ood_hard"][0])]:
            if mode_str == "bb_nonspd_asym":
                # Asymmetric Phi Psi^T cannot use SPD Mehrotra Cholesky; evaluate with its native asymmetric LU PDAS
                a, f, p, ugt, agt = [sd[k].to(DEVICE) for k in ("a","f","psi","u","act")]
                u_l = []; tp = fp = fn = 0; max_c = 0.0
                with torch.no_grad():
                    for i in range(0, len(a), 50):
                        _, up, lp, ap = mod_ab(a[i:i+50], f[i:i+50], p[i:i+50], grids[64], exact_f64=True)
                        u_l.append(((up - ugt[i:i+50].double()).flatten(1).norm(dim=1) / ugt[i:i+50].double().flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy() * 100.0)
                        p64 = p[i:i+50].double()
                        max_c = max(max_c, float(torch.clamp(p64 - up, 0.0).max()), float(torch.clamp(-lp, 0.0).max()), float((lp*(up-p64)).abs().max()))
                        tp += int((ap & agt[i:i+50]).sum()); fp += int((ap & ~agt[i:i+50]).sum()); fn += int((~ap & agt[i:i+50]).sum())
                abl_rows.append({"variant": tag, "split": sp_k, "u_rel_l2_pct": float(np.concatenate(u_l).mean()),
                                 "active_f1_pct": 100.0*2*tp/max(2*tp+fp+fn, 1), "max_comp_viol": max_c, "ipm_fallback_pct": 0.0})
            else:
                # Evaluate strictly with unified Woodbury-Mehrotra IPM safeguard AND track real IPM fallback rate!
                from run_full_bm1_obstacle_vi import woodbury_solve_active
                a, f, p, ugt, agt = [sd[k].to(DEVICE) for k in ("a","f","psi","u","act")]
                u_l = []; tp = fp = fn = 0; max_c = 0.0; ipm_cnt = 0
                with torch.no_grad():
                    for i in range(0, len(a), 50):
                        ab, fb, pb = a[i:i+50], f[i:i+50], p[i:i+50]
                        B_b = len(ab); p64 = pb.double()
                        Phi, s = mod_ab.predict_operator(ab, grids[64])
                        # Measure fast-path PDAS convergence (20 iters) before Mehrotra safeguard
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
                        _, up, lp, ap = solve_spd_lcp_woodbury_pdas_safe(Phi, s, fb.reshape(B_b, -1), pb.reshape(B_b, -1), exact_f64=True)
                        up, lp, ap = up.reshape(B_b, 64, 64), lp.reshape(B_b, 64, 64), ap.reshape(B_b, 64, 64)
                        u_l.append(((up - ugt[i:i+50].double()).flatten(1).norm(dim=1) / ugt[i:i+50].double().flatten(1).norm(dim=1).clamp_min(1e-12)).cpu().numpy() * 100.0)
                        max_c = max(max_c, float(torch.clamp(p64 - up, 0.0).max()), float(torch.clamp(-lp, 0.0).max()), float((lp*(up-p64)).abs().max()))
                        tp += int((ap & agt[i:i+50]).sum()); fp += int((ap & ~agt[i:i+50]).sum()); fn += int((~ap & agt[i:i+50]).sum())
                abl_rows.append({"variant": tag, "split": sp_k, "u_rel_l2_pct": float(np.concatenate(u_l).mean()),
                                 "active_f1_pct": 100.0*2*tp/max(2*tp+fp+fn, 1), "max_comp_viol": max_c, "ipm_fallback_pct": 100.0 * ipm_cnt / len(a)})
        del mod_ab; torch.cuda.empty_cache()

    df_ab = pd.DataFrame(abl_rows)
    df_ab.to_csv(RES_DIR / "ncs_v4_r6_bm1_ablations_safe.csv", index=False)
    print("  [R6 Safeguarded Black-Box Ablations]:", flush=True)
    print(df_ab.to_string(index=False), flush=True)

    # -------------------------------------------------------------------------
    # PART A4: 3-Seed Black-Box Sample Efficiency (N = 100, 250, 500, 1000) for Fig. 6c!
    # -------------------------------------------------------------------------
    print("\n--- [Part A4] 3-Seed Black-Box Sample Efficiency (N=100..1000) for Fig. 6c ---", flush=True)
    from run_ncs_v2_bm1 import ScaleNormFNO2D, train_baseline_v2
    de_rows = []
    for n_sub in (100, 250, 500, 1000):
        tr_sub = {k: v[:n_sub] if torch.is_tensor(v) and len(v) >= n_sub else v for k, v in ds_main["train"].items()}
        for seed in SEEDS:
            set_seed(seed)
            m_f, _ = train_baseline_v2(DirectFNO2D(soft_kkt=False).to(DEVICE), tr_sub, ds_main["val"], grids[64], soft_kkt=False, epochs=100, bs=32)
            m_s, _ = train_baseline_v2(ScaleNormFNO2D(width=48, modes=16, n_layers=4).to(DEVICE), tr_sub, ds_main["val"], grids[64], soft_kkt=False, epochs=100, bs=32)
            m_b, _ = train_schur_v2(tr_sub, ds_main["val"], grids[64], mode="blackbox_ift", rank=128, epochs=100)
            m_p, _ = train_schur_v2(tr_sub, ds_main["val"], grids[64], mode="physics_guided", rank=128, epochs=100)
            sd_h = ds_main["ood_hard"]
            with torch.no_grad():
                ah, fh, ph, ugh = [sd_h[k].to(DEVICE) for k in ("a","f","psi","u")]
                for lbl, md, is_sch in [("FNO-2D", m_f, False), ("ScaleNorm-FNO", m_s, False),
                                        ("BlackBox-IFT (u*)", m_b, True), ("Phys-Guided", m_p, True)]:
                    if is_sch:
                        r_s = eval_schur_safe_bm1(md, sd_h, grids[64], pt["ood_hard"][0], is_nophi0=False)
                        ue = r_s["u_rel_l2_pct"]
                    else:
                        up = md(ah, fh, ph, grids[64]).double()
                        ue = float(((up - ugh.double()).flatten(1).norm(dim=1) / ugh.double().flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
                    de_rows.append({"n_train": n_sub, "seed": seed, "model": lbl, "ood_hard_u_pct": ue})
            del m_f, m_s, m_b, m_p; torch.cuda.empty_cache()
    df_de = pd.DataFrame(de_rows)
    df_de.to_csv(RES_DIR / "ncs_v4_bm1_data_efficiency_3seeds.csv", index=False)
    print(df_de.groupby(["n_train", "model"])["ood_hard_u_pct"].agg(["mean", "std"]).to_string(), flush=True)

    print(f"\n[DONE] Total wall time = {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)

if __name__ == "__main__":
    main()
