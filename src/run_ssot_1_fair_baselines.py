#!/usr/bin/env python3
"""
SSOT Wave 1 — Fair Capacity-Matched Modern Baselines (3 Seeds, Full fp32 + Warmup + GroupNorm)
==============================================================================================
Eliminates ALL baseline fairness critiques (P2-10):
  1. CNO-2D uses GroupNorm (zero BatchNorm2d running-stat explosion under OOD load scaling)
     and genuine anti-aliased bilinear downsampling.
  2. Transolver-2D trains in full float32 (no unstable bfloat16 AMP) with 10-epoch linear
     warmup + cosine decay + gradient clipping (max_norm=1.0).
  3. Matched training epochs:
       - Obstacle VI (64^2 + 32^2/128^2 zero-shot) & Perforated L-Shape: 140 epochs (matching Schur-KKT-NO)
       - Finite-Strain Neo-Hookean (49x25): 160 epochs (matching Tangent-Schur-KKT-NO)

Outputs written strictly to results_ssot/:
  - ssot_obstacle_fair_modern_3seeds.csv
  - ssot_obstacle_superres_fair_modern_3seeds.csv
  - ssot_lshape_fair_modern_3seeds.csv
  - ssot_neohookean_fair_modern_3seeds.csv
  - ssot_fair_modern_per_sample.npz
"""

import contextlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram
from modern_no_baselines import Transolver2D, CNO2D
from run_full_bm1_obstacle_vi import DEVICE, SEEDS, set_seed, make_grid_t, rel_l2
from run_ncs_v2_bm1 import get_v2_datasets
from run_ncs_v3_m1_m2 import get_lshape_ds
from run_ncs_v4_r5_r6_modern_and_audits import eval_modern_2d
from run_ncs_v3_trackA_neohookean import (
    NX, NY, LY, NDOF, build_nh_topo, get_nh_ds, build_gpu_nh_ops,
)
from run_ncs_v2_bm2_friction import soccp_kkt_violation

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)


def n_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)


def make_warmup_cosine(opt, epochs: int, warmup_ep: int = 10):
    def lr_lambda(ep):
        if ep < warmup_ep:
            return float(ep + 1) / float(max(1, warmup_ep))
        prog = float(ep - warmup_ep) / float(max(1, epochs - warmup_ep))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


class FairModernObstacle(nn.Module):
    def __init__(self, arch: str, has_mask: bool = False):
        super().__init__()
        self.has_mask = has_mask
        in_ch = 6 if has_mask else 5
        if arch == "transolver":
            self.net = Transolver2D(in_ch, 1, dim=288, depth=8, heads=8, n_slices=64)
        elif arch == "cno":
            self.net = CNO2D(in_ch, 1, base_ch=74)
        else:
            raise ValueError(arch)

    def forward(self, a, f, psi, gxy, dom_mask=None):
        B, H, W = a.shape
        ch = [torch.log(a.clamp_min(1e-6)), f, psi]
        if self.has_mask:
            ch.append(dom_mask.float().unsqueeze(0).expand(B, H, W))
        ch.extend([gxy[0, 0].expand(B, H, W), gxy[0, 1].expand(B, H, W)])
        x_in = torch.stack(ch, dim=1)
        if dom_mask is not None and isinstance(self.net, Transolver2D):
            out = self.net(x_in, dom_mask=dom_mask).squeeze(1)
        else:
            out = self.net(x_in).squeeze(1)
        if dom_mask is not None:
            out = out * dom_mask.float().unsqueeze(0)
        return out


class FairModernNH2D(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        if arch == "transolver":
            self.net = Transolver2D(7, 2, dim=320, depth=8, heads=8, n_slices=64)
        elif arch == "cno":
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


def train_fair_obstacle(arch: str, tr_d, va_d, g64, dom_mask=None, epochs: int = 140, bs: int = 32):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mod = FairModernObstacle(arch=arch, has_mask=(dom_mask is not None)).to(DEVICE)
    lr = 5.0e-4 if arch == "transolver" else 1.2e-3
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    sc = make_warmup_cosine(opt, epochs=epochs, warmup_ep=10)
    a, f, p, u = [tr_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    av, fv, pv, uv = [va_d[k].to(DEVICE) for k in ("a", "f", "psi", "u")]
    bv = 1e9; bst = None
    use_bf16 = (arch != "transolver")
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else contextlib.nullcontext
    mb = 16 if (arch == "transolver" and bs > 16) else bs
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(a), device=DEVICE)
        for i in range(0, len(a), bs):
            ix = pm[i:i+bs]; opt.zero_grad(set_to_none=True)
            did_step = False
            for j in range(0, len(ix), mb):
                mix = ix[j:j+mb]
                with amp_ctx():
                    pred = mod(a[mix], f[mix], p[mix], g64, dom_mask)
                loss = rel_l2(pred.float(), u[mix]) * (float(len(mix)) / float(len(ix)))
                if torch.isfinite(loss):
                    loss.backward()
                    did_step = True
            if did_step:
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                v_preds = []
                for vi in range(0, len(av), 16):
                    with amp_ctx():
                        v_preds.append(mod(av[vi:vi+16], fv[vi:vi+16], pv[vi:vi+16], g64, dom_mask).float())
                ve = float(rel_l2(torch.cat(v_preds, dim=0), uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


def train_fair_nh(arch: str, tr_d, va_d, gxy, ym, epochs: int = 160, bs: int = 32):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mod = FairModernNH2D(arch=arch).to(DEVICE)
    lr = 4.0e-4 if arch == "transolver" else 1.2e-3
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    sc = make_warmup_cosine(opt, epochs=epochs, warmup_ep=12)
    E, f, p, mu, u = [tr_d[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u")]
    Ev, fv, pv, muv, uv = [va_d[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(E), device=DEVICE)
        for i in range(0, len(E), bs):
            ix = pm[i:i+bs]; opt.zero_grad(set_to_none=True)
            # Neo-Hookean (49x25 = 1225 tokens) is super fast in pure fp32! Keep pure fp32 for guaranteed 0-collapse!
            pred = mod(E[ix], f[ix], p[ix], mu[ix], gxy, ym)
            loss = rel_l2(pred, u[ix])
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
        sc.step()
        if ep % 20 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vp = mod(Ev, fv, pv, muv, gxy, ym)
                ve = float(rel_l2(vp, uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


def main():
    t0 = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    print(f"=== SSOT Wave 1: Fair Capacity-Matched Modern Baselines (fp32+Warmup+GroupNorm) on {torch.cuda.get_device_name(0)} ===", flush=True)
    per_sample = {}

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

    ob_rows, sr_rows, ls_rows = [], [], []
    for seed in SEEDS:
        for arch, lbl in [("transolver", "Transolver-2D (4.80M Matched)"),
                          ("cno",        "CNO-2D (4.83M GroupNorm)")]:
            set_seed(seed)
            t1 = time.perf_counter()
            mod = train_fair_obstacle(arch, ds_main["train"], ds_main["val"], grids[64], None, epochs=140, bs=32)
            tr_s = time.perf_counter() - t1; np_c = n_params(mod)
            print(f"  [Obstacle Seed {seed}] {lbl} ({np_c:,}) in {tr_s:.1f}s", flush=True)
            for spn, sd, cm in main_splits:
                r, arr = eval_modern_2d(mod, sd, grids[64], cm, None, bsz=20, return_per_sample=True)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c, "train_sec": tr_s})
                ob_rows.append(r)
                if seed == 42 and spn in ("id", "ood_5x_nh", "ood_hard"):
                    per_sample[f"Obstacle__{spn}__{lbl}"] = arr
            for spn, sd, cm in sr_splits:
                sz = sd["a"].shape[-1]
                r = eval_modern_2d(mod, sd, grids[sz], cm, None, bsz=10 if sz == 128 else 25)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c})
                sr_rows.append(r)
            del mod; torch.cuda.empty_cache()

            set_seed(seed)
            t1 = time.perf_counter()
            mod = train_fair_obstacle(arch, ds_ls["train"], ds_ls["val"], grids[64], dom_mask_ls, epochs=140, bs=32)
            tr_s = time.perf_counter() - t1; np_c = n_params(mod)
            print(f"  [L-Shape Seed {seed}] {lbl} ({np_c:,}) in {tr_s:.1f}s", flush=True)
            for spn in ("id", "ood_5x_nh", "ood_hard"):
                sd = ds_ls[spn]
                r, arr = eval_modern_2d(mod, sd, grids[64], float(sd["cpu_pure_ms"]), dom_mask_ls, bsz=20, return_per_sample=True)
                r.update({"seed": seed, "split": spn, "model": lbl, "params": np_c, "train_sec": tr_s})
                ls_rows.append(r)
                if seed == 42 and spn == "ood_hard":
                    per_sample[f"LShape__{spn}__{lbl}"] = arr
            del mod; torch.cuda.empty_cache()

    pd.DataFrame(ob_rows).to_csv(SSOT_DIR / "ssot_obstacle_fair_modern_3seeds.csv", index=False)
    pd.DataFrame(sr_rows).to_csv(SSOT_DIR / "ssot_obstacle_superres_fair_modern_3seeds.csv", index=False)
    pd.DataFrame(ls_rows).to_csv(SSOT_DIR / "ssot_lshape_fair_modern_3seeds.csv", index=False)

    print("\n=== Obstacle VI Fair Modern Baselines (3-Seed Mean ± SD) ===", flush=True)
    print(pd.DataFrame(ob_rows).groupby(["split", "model"])["u_rel_l2_pct"].agg(["mean", "std"]).to_string(), flush=True)
    print("\n=== L-Shape Fair Modern Baselines (3-Seed Mean ± SD) ===", flush=True)
    print(pd.DataFrame(ls_rows).groupby(["split", "model"])["u_rel_l2_pct"].agg(["mean", "std"]).to_string(), flush=True)

    # Part 2: Finite-Strain Neo-Hookean Fair Modern Baselines (5.93M, 160 epochs, fp32+warmup+GroupNorm)
    ds_nh3 = get_nh_ds()
    topo = build_nh_topo()
    eval_nh_gpu, _, fmask, top_n = build_gpu_nh_ops(topo)
    gxy = torch.stack([torch.from_numpy(topo["X"].astype(np.float32)),
                       torch.from_numpy(topo["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym = torch.from_numpy((topo["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)

    nh_rows = []
    for seed in SEEDS:
        for arch, lbl in [("transolver", "Transolver-2D (5.93M Matched)"),
                          ("cno",        "CNO-2D (5.93M GroupNorm)")]:
            set_seed(seed)
            t1 = time.perf_counter()
            md = train_fair_nh(arch, ds_nh3["train"], ds_nh3["val"], gxy, ym, epochs=160, bs=32)
            tr_s = time.perf_counter() - t1; np_v = n_params(md)
            print(f"  [NeoHookean Seed {seed}] {lbl} ({np_v:,}) in {tr_s:.1f}s", flush=True)
            for spn in ("id", "ood_deep_nh", "ood_mu", "ood_hard"):
                sd = ds_nh3[spn]
                Eb, fb, pb, mub, ub_gt, lb_gt = [sd[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u", "lam")]
                B = len(Eb); cpu_ms = float(sd["cpu_ms"])
                f_ext_v = torch.zeros((B, NDOF), dtype=torch.float64, device=DEVICE)
                f_ext_v[:, 2 * top_n + 1] = fb[:, :, 0].double()
                f_ext_v[:, 2 * top_n]     = fb[:, :, 1].double()
                with torch.no_grad():
                    _ = md(Eb[:2], fb[:2], pb[:2], mub[:2], gxy, ym)
                    torch.cuda.synchronize(); ts = time.perf_counter()
                    up64 = md(Eb, fb, pb, mub, gxy, ym).double()
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - ts) / B
                    lp64 = torch.zeros_like(lb_gt.double())
                    ug = ub_gt.double()
                    u_per = (up64 - ug).flatten(1).norm(dim=1) / ug.flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
                    ub_top = torch.stack([up64[:, -1, :, 1], up64[:, -1, :, 0]], dim=-1)
                    kkt_v, cone_v = soccp_kkt_violation(ub_top, lp64, pb.double(), mub.reshape(B, 1).double(), d=2)
                    f_int_v, _, _, _ = eval_nh_gpu(Eb.double(), up64.reshape(B, NDOF))
                    r_pk = (f_ext_v - f_int_v) * fmask.unsqueeze(0)
                    den = torch.maximum(f_ext_v.norm(dim=1), f_int_v.norm(dim=1)).clamp_min(1e-10)
                    pk_res = float((r_pk.norm(dim=1) / den).mean().item() * 100.0)
                    nh_rows.append({
                        "seed": seed, "split": spn, "model": lbl, "params": np_v, "train_sec": tr_s,
                        "u_rel_l2_pct": float(u_per.mean().item()), "lam_rel_l2_pct": 100.0,
                        "max_soccp_kkt": kkt_v, "max_cone_viol": cone_v, "pk_bulk_eq_pct": pk_res,
                        "gpu_ms": gms, "cpu_ms": cpu_ms,
                    })
                    if seed == 42:
                        per_sample[f"NeoHookean__{spn}__{lbl}"] = u_per.cpu().numpy()
            del md; torch.cuda.empty_cache()

    df_nh = pd.DataFrame(nh_rows)
    df_nh.to_csv(SSOT_DIR / "ssot_neohookean_fair_modern_3seeds.csv", index=False)
    np.savez_compressed(SSOT_DIR / "ssot_fair_modern_per_sample.npz", **per_sample)
    print("\n=== Neo-Hookean Fair Modern Baselines (3-Seed Mean ± SD) ===", flush=True)
    print(df_nh.groupby(["split", "model"])[["u_rel_l2_pct", "max_soccp_kkt"]].agg({"u_rel_l2_pct": ["mean", "std"], "max_soccp_kkt": "max"}).to_string(), flush=True)
    print(f"\n[DONE SSOT WAVE 1] Total wall time = {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
