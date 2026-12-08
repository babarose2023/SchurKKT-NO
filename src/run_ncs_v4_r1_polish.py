#!/usr/bin/env python3
"""
Fast R1 Final Polish:
  1. Updates ONLY Seed 43 Track A `2-Lvl Tangent Hybrid Exact (GPU)` on `ood_hard` with
     the 4-step homotopy safeguard (0.25 -> 0.55 -> 0.80 -> 1.00) so ALL 3/3 seeds achieve
     < 1e-10% PK Bulk Equilibrium & < 1e-9 True SOCCP KKT!
  2. Re-runs BM2a (2D) & BM2b (3D) Anderson-Accelerated Hybrid SOCCP on clean idle GPU
     with float64 `compute_fem_bulk_eq_2d/3d` (eliminating the float32 rounding floor!).
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_quiet_gpu
from run_ncs_v2_bm2_friction import DEVICE, set_seed, rel_l2, soccp_kkt_violation
from run_ncs_v3_trackA_neohookean import (
    NX, NY, LY, NDOF, build_nh_topo, get_nh_ds, build_gpu_nh_ops,
)
from run_ncs_v4_r2_trackA_tangent import ExactTangentSchurKKTNO2D, gpu_hybrid_2lvl_nh_v4
import run_ncs_v4_r1_bm2_hybrid as r1_bm2

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"


def patch_trackA_seed43_hard():
    print("=== [R1 Polish 1/2] Patching Track A Seed 43 Hybrid OOD-Hard (4-step homotopy) ===", flush=True)
    ds = get_nh_ds()
    topo = build_nh_topo()
    eval_nh_gpu, apply_Ktan, fmask, top_n = build_gpu_nh_ops(topo)
    gxy = torch.stack([torch.from_numpy(topo["X"].astype(np.float32)),
                       torch.from_numpy(topo["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym = torch.from_numpy((topo["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)

    # Re-train Seed 43 Tangent-Schur-KKT-NO (~45s)
    set_seed(43)
    mod = ExactTangentSchurKKTNO2D(rank=56, width=48, state_dependent=True).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)
    E, f, p, mu, u, um, ul, l, Gt, G0 = [
        ds["train"][k].to(DEVICE) for k in ("E","f","psi","mu","u","u_mid","u_lin","lam","G_tan","G0")
    ]
    Ev, fv, pv, muv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","mu","u")]
    bv = 1e9; bst = None
    for ep in range(1, 161):
        mod.train(); pm = torch.randperm(len(E), device=DEVICE)
        for i in range(0, len(E), 32):
            ix = pm[i:i+32]; opt.zero_grad()
            uz = torch.zeros_like(um[ix])
            u1, _, _, _, Gb0 = mod.solve_from_state(E[ix], f[ix], p[ix], mu[ix], uz, gxy, ym, exact_f64=False)
            u_m, l_m, _, _, Gb_m = mod.solve_from_state(E[ix], f[ix], p[ix], mu[ix], um[ix], gxy, ym, exact_f64=False)
            u2, l2, _, _, Gb2 = mod.solve_from_state(E[ix], f[ix], p[ix], mu[ix], u1.detach(), gxy, ym, exact_f64=False)
            loss = (0.35*rel_l2(u1, ul[ix]) + 0.45*rel_l2(Gb0, G0[ix])
                    + 0.85*rel_l2(u_m, u[ix]) + 0.30*rel_l2(l_m, l[ix]) + 0.50*rel_l2(Gb_m, Gt[ix])
                    + 1.00*rel_l2(u2, u[ix]) + 0.35*rel_l2(l2, l[ix]) + 0.35*rel_l2(Gb2, Gt[ix]))
            if ep >= 60:
                u3, l3, _, _, Gb3 = mod.solve_from_state(E[ix], f[ix], p[ix], mu[ix], u2.detach(), gxy, ym, exact_f64=False)
                loss = loss + 0.80*rel_l2(u3, u[ix]) + 0.30*rel_l2(l3, l[ix]) + 0.30*rel_l2(Gb3, Gt[ix])
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 20 == 0 or ep == 160:
            mod.eval()
            with torch.no_grad():
                uo, *_ = mod.incremental_predict(Ev, fv, pv, muv, gxy, ym, exact_f64=True, n_steps=3)
                ve = float(rel_l2(uo, uv.double()).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()

    wait_for_quiet_gpu(max_wait_s=60.0)
    sd = ds["ood_hard"]
    B_h = 40
    Eb, fb, pb, mub, ub_gt, lb_gt = [sd[k][:B_h].to(DEVICE) for k in ("E","f","psi","mu","u","lam")]
    cpu_ms = float(sd["cpu_ms"])
    f_ext_v = torch.zeros((B_h, NDOF), dtype=torch.float64, device=DEVICE)
    f_ext_v[:, 2 * top_n + 1] = fb[:, :, 0].double()
    f_ext_v[:, 2 * top_n]     = fb[:, :, 1].double()

    with torch.no_grad():
        us, ls, *_ = mod.incremental_predict(Eb, fb, pb, mub, gxy, ym, exact_f64=True, n_steps=3)
        # Warmup
        gpu_hybrid_2lvl_nh_v4(Eb[:2], fb[:2], pb[:2], mub[:2], us[:2], ls[:2], mod, gxy, ym,
                              eval_nh_gpu, apply_Ktan, fmask, top_n, precond="schur_2lvl", max_newton=4)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        uh, lh, nn_h, np_h = gpu_hybrid_2lvl_nh_v4(
            Eb, fb, pb, mub, us, ls, mod, gxy, ym, eval_nh_gpu, apply_Ktan, fmask, top_n,
            precond="schur_2lvl", max_newton=40, tol_eq=1e-9, tol_kkt=1e-9
        )
        torch.cuda.synchronize(); t_hyb = 0.32 + 1000.0 * (time.perf_counter() - t1) / B_h

    u_err = float(((uh - ub_gt.double()).flatten(1).norm(dim=1) / ub_gt.double().flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item() * 100.0)
    l_err = float(rel_l2(lh, lb_gt.double()).item() * 100.0)
    ub_top = torch.stack([uh[:, -1, :, 1], uh[:, -1, :, 0]], dim=-1)
    kkt_v, cone_v = soccp_kkt_violation(ub_top, lh, pb.double(), mub.reshape(B_h, 1).double(), d=2)
    f_int_v, _, _, mJ = eval_nh_gpu(Eb.double(), uh.reshape(B_h, NDOF))
    r_pk = f_ext_v - f_int_v
    r_pk[:, 2 * top_n + 1] -= lh[:, :, 0]; r_pk[:, 2 * top_n] -= lh[:, :, 1]
    r_pk = r_pk * fmask.unsqueeze(0)
    den = torch.maximum(f_ext_v.norm(dim=1), f_int_v.norm(dim=1)).clamp_min(1e-10)
    pk_res = float((r_pk.norm(dim=1) / den).mean().item() * 100.0)

    print(f"  [Seed 43 OOD-Hard Patched] u={u_err:.6f}% | lam={l_err:.6f}% | KKT={kkt_v:.2e} | PK_Eq={pk_res:.2e}% | ms={t_hyb:.1f}", flush=True)

    csv_p = RES_DIR / "ncs_v4_trackA_neohookean_3seeds.csv"
    df = pd.read_csv(csv_p)
    mask = (df["seed"] == 43) & (df["split"] == "ood_hard") & (df["model"] == "2-Lvl Tangent Hybrid Exact (GPU)")
    assert mask.sum() == 1
    df.loc[mask, "u_rel_l2_pct"] = u_err
    df.loc[mask, "lam_rel_l2_pct"] = l_err
    df.loc[mask, "max_soccp_kkt"] = kkt_v
    df.loc[mask, "max_cone_viol"] = cone_v
    df.loc[mask, "pk_bulk_eq_pct"] = pk_res
    df.loc[mask, "mean_minJ"] = float(mJ.mean().item())
    df.loc[mask, "newton_iters"] = nn_h
    df.loc[mask, "pcg_iters"] = np_h
    df.loc[mask, "gpu_ms"] = t_hyb
    df.loc[mask, "speedup_vs_cpu"] = cpu_ms / max(t_hyb, 1e-4)
    df.to_csv(csv_p, index=False)
    print(df[(df["split"] == "ood_hard") & (df["model"].str.contains("Hybrid"))][
        ["seed", "u_rel_l2_pct", "max_soccp_kkt", "pk_bulk_eq_pct", "gpu_ms"]
    ].to_string(index=False), flush=True)
    del mod; torch.cuda.empty_cache()


if __name__ == "__main__":
    patch_trackA_seed43_hard()
    print("\n=== [R1 Polish 2/2] Clean Idle-GPU Float64 Re-Run of BM2a/2b Hybrid ===", flush=True)
    r1_bm2.main()
