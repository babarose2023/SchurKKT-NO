#!/usr/bin/env python3
"""
Plan 2 — ROI #1a: Exact Capacity-Matched Baselines Across BM1, BM1-L, and BM3 (3 Seeds)
=======================================================================================
Eliminates EVERY parameter-count asymmetry flagged in external benchmarking:
  1. BM1 64x64 (+ zero-shot 32^2 & 128^2) & BM1-L Perforated L-Shape (3 seeds, 120 epochs):
       - Transolver-2D (Capacity-Matched, dim=288, depth=8, heads=8, slices=64 -> ~4.80M params)
       - CNO-2D        (Capacity-Matched, base_ch=74 -> ~4.83M params)
       Matched directly against Schur-KKT-NO (4.75M) & FNO-2D/ScaleNorm (4.73M).
  2. BM3 Finite-Strain Compressible Neo-Hookean Contact (3 seeds):
       - Linear Schur-KKT (Capacity-Matched, rank=56, width=68 -> 5.96M params, 160 epochs)
       - Transolver-2D    (Capacity-Matched, dim=320, depth=8, heads=8, slices=64 -> 5.93M, 140 ep)
       - CNO-2D           (Capacity-Matched, base_ch=82 -> 5.93M, 140 ep)
       Matched directly against Tangent-Schur-KKT-NO (5.96M, 160 epochs).

Saves:
  - results/plan2_bm1_capacity_parity_3seeds.csv
  - results/plan2_bm1_superres_capacity_parity_3seeds.csv
  - results/plan2_bm1_lshape_capacity_parity_3seeds.csv
  - results/plan2_bm3_capacity_parity_3seeds.csv
  - results/plan2_capacity_parity_per_sample.npz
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram, wait_for_quiet_gpu
from modern_no_baselines import Transolver2D, CNO2D
from run_full_bm1_obstacle_vi import DEVICE, SEEDS, set_seed, make_grid_t, rel_l2
from run_ncs_v2_bm1 import get_v2_datasets
from run_ncs_v3_m1_m2 import get_lshape_ds
from run_ncs_v4_r5_r6_modern_and_audits import eval_modern_2d
from run_ncs_v3_trackA_neohookean import (
    NX, NY, LX, LY, NDOF, build_nh_topo, get_nh_ds, build_gpu_nh_ops,
)
from run_ncs_v2_bm2_friction import soccp_kkt_violation
from run_ncs_v4_r2_trackA_tangent import ExactTangentSchurKKTNO2D

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def n_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)


class MatchedModernBM1(nn.Module):
    """Capacity-matched (~4.80M-4.83M) Transolver-2D & CNO-2D for BM1 / BM1-L."""
    def __init__(self, arch: str, has_mask: bool = False):
        super().__init__()
        self.arch = arch
        self.has_mask = has_mask
        in_ch = 6 if has_mask else 5
        if arch == "transolver_matched":
            self.net = Transolver2D(in_ch, 1, dim=288, depth=8, heads=8, n_slices=64)
        elif arch == "cno_matched":
            self.net = CNO2D(in_ch, 1, base_ch=74)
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


class MatchedModernNH2D(nn.Module):
    """Capacity-matched (~5.93M) Transolver-2D & CNO-2D for BM3 Finite-Strain Neo-Hookean."""
    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        if arch == "transolver_matched":
            self.net = Transolver2D(7, 2, dim=320, depth=8, heads=8, n_slices=64)
        elif arch == "cno_matched":
            self.net = CNO2D(7, 2, base_ch=82)
        else:
            raise ValueError(arch)

    def forward(self, E, f_top, psi, mu, gxy, ym):
        B = E.shape[0]
        ft_n = f_top[:, :, 0].unsqueeze(1).expand(B, NY, NX)
        ft_t = f_top[:, :, 1].unsqueeze(1).expand(B, NY, NX)
        ps_2 = psi.unsqueeze(1).expand(B, NY, NX)
        mu_2 = mu.view(B, 1, 1).expand(B, NY, NX)
        x = torch.stack([
            torch.log(E), ft_n, ft_t, ps_2, mu_2,
            gxy[0, 0].expand(B, -1, -1), gxy[0, 1].expand(B, -1, -1)
        ], dim=1)
        return self.net(x).permute(0, 2, 3, 1) * ym.unsqueeze(0).unsqueeze(-1)


def train_matched_bm1(arch: str, tr_d, va_d, g64, dom_mask=None, epochs: int = 120, bs: int = 32):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    mod = MatchedModernBM1(arch=arch, has_mask=(dom_mask is not None)).to(DEVICE)
    lr = 8.0e-4 if "transolver" in arch else 1.5e-3
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    a, f, p, u = [tr_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    av, fv, pv, uv = [va_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(a), device=DEVICE)
        for i in range(0, len(a), bs):
            ix = pm[i:i+bs]; opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = mod(a[ix], f[ix], p[ix], g64, dom_mask)
            loss = rel_l2(pred.float(), u[ix])
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                v_preds = []
                for vi in range(0, len(av), 32):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        vp = mod(av[vi:vi+32], fv[vi:vi+32], pv[vi:vi+32], g64, dom_mask)
                    v_preds.append(vp.float())
                ve = float(rel_l2(torch.cat(v_preds, dim=0), uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


def main():
    t0 = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    print(f"=== Plan 2 ROI #1a: Exact Capacity-Matched Baselines on {torch.cuda.get_device_name(0)} ===", flush=True)

    per_sample = {}

    # -------------------------------------------------------------------------
    # PART 1: BM1 64^2 (+ Zero-Shot 32^2 / 128^2) & BM1-L Perforated L-Shape
    # -------------------------------------------------------------------------
    ds_main, ds_sr, ds_nh = get_v2_datasets()
    ds_ls = get_lshape_ds()
    grids = {32: make_grid_t(32), 64: make_grid_t(64), 128: make_grid_t(128)}
    pt = ds_nh["pure_times"]
    dom_mask_ls = ds_ls["mask"].to(DEVICE)

    main_splits = [
        ("id",           ds_main["id"],       pt["id"][0]),
        ("ood_5x_homog", ds_main["ood_5x"],   pt["ood_5x"][0]),
        ("ood_3x_nh",    ds_nh["ood_3x_nh"],  ds_nh["ood_3x_nh"]["cpu_pdas_pure_ms"]),
        ("ood_5x_nh",    ds_nh["ood_5x_nh"],  ds_nh["ood_5x_nh"]["cpu_pdas_pure_ms"]),
        ("ood_hard",     ds_main["ood_hard"], pt["ood_hard"][0]),
    ]
    sr_splits = [
        ("r32_id",     ds_sr["r32_id"],     pt["r32_id"][0]),
        ("r32_hard",   ds_sr["r32_hard"],   pt["r32_hard"][0]),
        ("r128_id",    ds_sr["r128_id"],    pt["r128_id"][0]),
        ("r128_5x_nh", ds_nh["r128_5x_nh"], ds_nh["r128_5x_nh"]["cpu_pdas_pure_ms"]),
        ("r128_hard",  ds_sr["r128_hard"],  pt["r128_hard"][0]),
    ]

    bm1_rows, sr_rows, ls_rows = [], [], []
    for seed in SEEDS:
        ts = time.perf_counter()
        # BM1 Square Domain (120 epochs, matching Schur-KKT-NO)
        for arch, lbl in [("transolver_matched", "Transolver-2D (4.80M Matched)"),
                          ("cno_matched",        "CNO-2D (4.83M Matched)")]:
            set_seed(seed)
            t_tr0 = time.perf_counter()
            mod = train_matched_bm1(arch, ds_main["train"], ds_main["val"], grids[64], dom_mask=None, epochs=120, bs=32)
            tr_sec = time.perf_counter() - t_tr0
            np_c = n_params(mod)
            print(f"  [BM1 Seed {seed}] {lbl} ({np_c:,} params) trained in {tr_sec:.1f}s", flush=True)
            for spn, sd, cm in main_splits:
                r, arr = eval_modern_2d(mod, sd, grids[64], cm, dom_mask=None, bsz=20, return_per_sample=True)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c, "train_sec": tr_sec})
                bm1_rows.append(r)
                if seed == 42 and spn in ("ood_5x_nh", "ood_hard"):
                    per_sample[f"BM1__{spn}__{lbl}"] = arr
            for spn, sd, cm in sr_splits:
                sz = sd["a"].shape[-1]
                r = eval_modern_2d(mod, sd, grids[sz], cm, dom_mask=None, bsz=10 if sz == 128 else 25)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c})
                sr_rows.append(r)
            del mod; torch.cuda.empty_cache()

        # BM1-L Perforated L-Shape (120 epochs)
        for arch, lbl in [("transolver_matched", "Transolver-2D (4.80M Matched)"),
                          ("cno_matched",        "CNO-2D (4.83M Matched)")]:
            set_seed(seed)
            t_tr0 = time.perf_counter()
            mod = train_matched_bm1(arch, ds_ls["train"], ds_ls["val"], grids[64], dom_mask=dom_mask_ls, epochs=120, bs=32)
            tr_sec = time.perf_counter() - t_tr0
            np_c = n_params(mod)
            print(f"  [BM1-L Seed {seed}] {lbl} ({np_c:,} params) trained in {tr_sec:.1f}s", flush=True)
            for spn in ("id", "ood_5x_nh", "ood_hard"):
                sd = ds_ls[spn]
                r, arr = eval_modern_2d(mod, sd, grids[64], float(sd["cpu_pure_ms"]), dom_mask=dom_mask_ls, bsz=20, return_per_sample=True)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c, "train_sec": tr_sec})
                ls_rows.append(r)
                if seed == 42 and spn == "ood_hard":
                    per_sample[f"BM1L__{spn}__{lbl}"] = arr
            del mod; torch.cuda.empty_cache()
        print(f"  [Seed {seed} BM1+BM1-L complete in {time.perf_counter()-ts:.1f}s]", flush=True)

    df_bm1 = pd.DataFrame(bm1_rows)
    df_sr  = pd.DataFrame(sr_rows)
    df_ls  = pd.DataFrame(ls_rows)
    df_bm1.to_csv(RES_DIR / "plan2_bm1_capacity_parity_3seeds.csv", index=False)
    df_sr.to_csv(RES_DIR / "plan2_bm1_superres_capacity_parity_3seeds.csv", index=False)
    df_ls.to_csv(RES_DIR / "plan2_bm1_lshape_capacity_parity_3seeds.csv", index=False)

    print("\n=== BM1 Capacity-Matched (3-Seed Mean ± SD) ===", flush=True)
    print(df_bm1.groupby(["split", "model"])["u_rel_l2_pct"].agg(["mean", "std"]).to_string(), flush=True)
    print("\n=== BM1-L Perforated L-Shape Capacity-Matched (3-Seed Mean ± SD) ===", flush=True)
    print(df_ls.groupby(["split", "model"])["u_rel_l2_pct"].agg(["mean", "std"]).to_string(), flush=True)

    # -------------------------------------------------------------------------
    # PART 2: BM3 Finite-Strain Neo-Hookean Capacity Parity (5.93M-5.96M, 3 Seeds)
    # -------------------------------------------------------------------------
    print("\n--- [Part 2] BM3 Neo-Hookean Capacity-Matched Linear Schur (5.96M) + Transolver/CNO (5.93M) ---", flush=True)
    ds_nh3 = get_nh_ds()
    topo = build_nh_topo()
    eval_nh_gpu, _, fmask, top_n = build_gpu_nh_ops(topo)
    gxy = torch.stack([torch.from_numpy(topo["X"].astype(np.float32)),
                       torch.from_numpy(topo["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym = torch.from_numpy((topo["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)

    bm3_rows = []
    for seed in SEEDS:
        # 2a. Capacity-Matched Static Linear Schur-KKT (rank=56, width=68 -> 5,962,762 params, 160 epochs)
        set_seed(seed)
        t_tr0 = time.perf_counter()
        mod_lin = ExactTangentSchurKKTNO2D(rank=56, width=68, state_dependent=False).to(DEVICE)
        np_lin = n_params(mod_lin)
        opt = torch.optim.AdamW(mod_lin.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)
        E, f, p, mu, u, l, G0 = [ds_nh3["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","lam","G0")]
        Ev, fv, pv, muv, uv = [ds_nh3["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
        bv = 1e9; bst = None
        for ep in range(1, 161):
            mod_lin.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), 32):
                ix = pm[i:i+32]; opt.zero_grad()
                uz = torch.zeros_like(u[ix])
                up, lp, _, _, Gb = mod_lin.solve_from_state(E[ix], f[ix], p[ix], mu[ix], uz, gxy, ym, exact_f64=False)
                loss = rel_l2(up, u[ix]) + 0.35 * rel_l2(lp, l[ix]) + 0.45 * rel_l2(Gb, G0[ix])
                if torch.isfinite(loss):
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mod_lin.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 20 == 0 or ep == 160:
                mod_lin.eval()
                with torch.no_grad():
                    uo, *_ = mod_lin.incremental_predict(Ev, fv, pv, muv, gxy, ym, exact_f64=True, n_steps=3)
                    ve = float(rel_l2(uo, uv.double()).item())
                    if math.isfinite(ve) and ve < bv:
                        bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod_lin.state_dict().items()}
        mod_lin.load_state_dict(bst); mod_lin.eval()
        tr_lin_s = time.perf_counter() - t_tr0
        print(f"  [BM3 Seed {seed}] Linear Schur (5.96M Matched, {np_lin:,} params) trained in {tr_lin_s:.1f}s", flush=True)

        # 2b. Capacity-Matched Transolver-2D (5.93M) & CNO-2D (5.93M), 140 epochs (BF16 AMP)
        mod_m_dict = {}
        for arch, lbl in [("transolver_matched", "Transolver-2D (5.93M Matched)"),
                          ("cno_matched",        "CNO-2D (5.93M Matched)")]:
            set_seed(seed)
            t_tr0 = time.perf_counter()
            md = MatchedModernNH2D(arch=arch).to(DEVICE)
            lr = 8.0e-4 if "transolver" in arch else 1.5e-3
            opt = torch.optim.AdamW(md.parameters(), lr=lr, weight_decay=1e-4)
            sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=140)
            bv = 1e9; bst = None
            for ep in range(1, 141):
                md.train(); pm = torch.randperm(len(E), device=DEVICE)
                for i in range(0, len(E), 32):
                    ix = pm[i:i+32]; opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = md(E[ix], f[ix], p[ix], mu[ix], gxy, ym)
                    loss = rel_l2(pred.float(), u[ix])
                    if torch.isfinite(loss):
                        loss.backward(); torch.nn.utils.clip_grad_norm_(md.parameters(), 2.0); opt.step()
                sc.step()
                if ep % 20 == 0 or ep == 140:
                    md.eval()
                    with torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vp = md(Ev, fv, pv, muv, gxy, ym)
                        ve = float(rel_l2(vp.float(), uv).item())
                        if math.isfinite(ve) and ve < bv:
                            bv = ve; bst = {k: v.detach().cpu().clone() for k, v in md.state_dict().items()}
            md.load_state_dict(bst); md.eval()
            tr_m_s = time.perf_counter() - t_tr0
            mod_m_dict[lbl] = (md, n_params(md), tr_m_s)
            print(f"  [BM3 Seed {seed}] {lbl} ({n_params(md):,} params) trained in {tr_m_s:.1f}s", flush=True)

        # Evaluate all 3 matched BM3 models across all 4 splits
        for spn in ("id", "ood_deep_nh", "ood_mu", "ood_hard"):
            sd = ds_nh3[spn]
            Eb, fb, pb, mub, ub_gt, lb_gt = [sd[k].to(DEVICE) for k in ("E","f","psi","mu","u","lam")]
            B = len(Eb); cpu_ms = float(sd["cpu_ms"])
            f_ext_v = torch.zeros((B, NDOF), dtype=torch.float64, device=DEVICE)
            f_ext_v[:, 2 * top_n + 1] = fb[:, :, 0].double()
            f_ext_v[:, 2 * top_n]     = fb[:, :, 1].double()

            def eval_bm3(mname, up64, lp64, gms, npar_v, tr_s):
                ug = ub_gt.double(); lg = lb_gt.double()
                u_per = (up64 - ug).flatten(1).norm(dim=1) / ug.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
                l_err = float(rel_l2(lp64, lg).item() * 100.0)
                ub_top = torch.stack([up64[:, -1, :, 1], up64[:, -1, :, 0]], dim=-1)
                kkt_v, cone_v = soccp_kkt_violation(ub_top, lp64, pb.double(), mub.reshape(B, 1).double(), d=2)
                f_int_v, _, _, mJ = eval_nh_gpu(Eb.double(), up64.reshape(B, NDOF))
                r_pk = f_ext_v - f_int_v
                r_pk[:, 2 * top_n + 1] -= lp64[:, :, 0]
                r_pk[:, 2 * top_n]     -= lp64[:, :, 1]
                r_pk = r_pk * fmask.unsqueeze(0)
                den = torch.maximum(f_ext_v.norm(dim=1), f_int_v.norm(dim=1)).clamp_min(1e-10)
                pk_res = float((r_pk.norm(dim=1) / den).mean().item() * 100.0)
                bm3_rows.append({
                    "seed": seed, "split": spn, "model": mname, "params": npar_v, "train_sec": tr_s,
                    "u_rel_l2_pct": float(u_per.mean().item()), "lam_rel_l2_pct": l_err,
                    "max_soccp_kkt": kkt_v, "max_cone_viol": cone_v, "pk_bulk_eq_pct": pk_res,
                    "gpu_ms": gms, "cpu_ms": cpu_ms,
                })
                return u_per.cpu().numpy()

            with torch.no_grad():
                _ = mod_lin.incremental_predict(Eb[:2], fb[:2], pb[:2], mub[:2], gxy, ym, exact_f64=True, n_steps=3)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                up, lp, _, _, _ = mod_lin.incremental_predict(Eb, fb, pb, mub, gxy, ym, exact_f64=True, n_steps=3)
                torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t1) / B
                arr = eval_bm3("Linear Schur-KKT (5.96M Matched)", up, lp, gms, np_lin, tr_lin_s)
                if seed == 42:
                    per_sample[f"BM3__{spn}__Linear Schur-KKT (5.96M Matched)"] = arr

                for lbl, (md, np_v, tr_s) in mod_m_dict.items():
                    _ = md(Eb[:2], fb[:2], pb[:2], mub[:2], gxy, ym)
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    up = md(Eb, fb, pb, mub, gxy, ym).double()
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t1) / B
                    arr = eval_bm3(lbl, up, torch.zeros_like(lb_gt.double()), gms, np_v, tr_s)
                    if seed == 42:
                        per_sample[f"BM3__{spn}__{lbl}"] = arr

        del mod_lin, mod_m_dict; torch.cuda.empty_cache()

    df_bm3 = pd.DataFrame(bm3_rows)
    df_bm3.to_csv(RES_DIR / "plan2_bm3_capacity_parity_3seeds.csv", index=False)
    np.savez_compressed(RES_DIR / "plan2_capacity_parity_per_sample.npz", **per_sample)

    print("\n=== BM3 Capacity-Matched (3-Seed Mean ± SD) ===", flush=True)
    print(df_bm3.groupby(["split", "model"])[["u_rel_l2_pct", "max_soccp_kkt"]].agg({"u_rel_l2_pct": ["mean", "std"], "max_soccp_kkt": "max"}).to_string(), flush=True)

    # Strict 2-sided paired Wilcoxon: Tangent-Schur (5.96M) vs Linear Schur-KKT (5.96M Matched)!
    ps_orig = np.load(RES_DIR / "ncs_v4_trackA_per_sample.npz")
    print("\n=== BM3 2-Sided Paired Wilcoxon: Tangent-Schur (5.96M) vs Linear Schur (5.96M Matched) ===", flush=True)
    for spn in ("id", "ood_deep_nh", "ood_mu", "ood_hard"):
        a = per_sample[f"BM3__{spn}__Linear Schur-KKT (5.96M Matched)"]
        b = ps_orig[f"{spn}__Tangent-Schur-KKT-NO (Ours)"]
        _, pv = wilcoxon(a, b, alternative="two-sided")
        diff = a - b
        nz = diff[diff != 0]
        ranks = pd.Series(np.abs(nz)).rank().to_numpy()
        r_rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / max(ranks.sum(), 1e-12)
        print(f"  {spn:12s} | Lin5.96M med={np.median(a):.2f}% vs Tan5.96M med={np.median(b):.2f}% | r_rb={r_rb:+.3f} | p_2sided={pv:.2e}", flush=True)

    print(f"\n[DONE ROI #1a] Wall time = {(time.perf_counter()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
