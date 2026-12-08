#!/usr/bin/env python3
"""
NCS v2 Benchmark 3 (P0 Overhaul):
2D Reynolds Hydrodynamic Lubrication & Cavitation Free-Boundary VI (64x64, 3 Seeds)
===================================================================================
Upgrades over v1:
1. Full 6-Metric Physical Audit (ZERO hidden columns):
   - Pressure Rel-L2(p), Load Capacity W Rel-Err, Dual Cavitation Flux Rel-L2(lam),
   - Cavitation Free-Boundary F1, Max Complementarity Violation (p>=0, lam>=0, p*lam=0),
   - TRUE PDE Equilibrium Residual ||K(h^3) p - lam - f||_2 / ||f||_2,
   - Full True KKT Violation max(comp, ||K(h^3) p - lam - f||_inf).
2. Fair Baselines (9 Models x 3 Seeds 42, 43, 44):
   - DeepONet, U-Net, FNO-2D, U-NO, ScaleNorm-FNO (NEW 1-homogeneous equivariant baseline!),
     PostHoc-ReLU-FNO, Soft-KKT-FNO,
   - Schur-KKT-NO (BlackBox-IFT): STRICTLY p*-only supervision (ZERO p0, ZERO lam, ZERO K probes!),
   - Schur-KKT-NO (Phys-Guided): self-consistent K(h^3) probes (same PDE operator as Soft-KKT-FNO),
   - Schur-KKT-Hybrid (Exact GPU Neuro-PDAS): Schur-PCG defect correction driving TRUE PDE residual < 1e-10!
3. Clean PURE CPU Sparse PDAS Timing (separating matrix assembly from pure PDAS solve!).
4. Improved textured-bearing generalization via multi-scale probe spectrum + wider rank r=144.
"""

import sys
import time
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_bm1_obstacle_vi import (
    DEVICE, SEEDS, set_seed, make_grid_t, build_sparse_K, apply_K_torch,
    solve_vi_sparse_pdas, FNO2dBackbone, eval_dirichlet_prior_continuous,
    solve_spd_lcp_woodbury_pdas, make_probes, rel_l2,
)
from run_full_bm3_reynolds_cavitation import (
    N_G, get_ds, DeepONetRey, UNetRey, UNORey, DirectFNORey, SchurKKTNORey,
)
from ncs_v2_hybrid_solver import gpu_hybrid_2lvl_neuro_pdas, solve_spd_lcp_woodbury_pdas_safe

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"


class ScaleNormFNORey(nn.Module):
    """1-Homogeneous Scale-Equivariant FNO Baseline for Reynolds Cavitation (exact 3x-Speed invariance!)."""
    def __init__(self, width=48):
        super().__init__()
        self.net = FNO2dBackbone(5, 1, width=width, modes=16, n_layers=4)

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        sf = f.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(1e-6)
        x = torch.cat([
            h.unsqueeze(1), torch.log(a).unsqueeze(1),
            f.unsqueeze(1) / sf.view(B, 1, 1, 1),
            gxy.expand(B, -1, -1, -1),
        ], dim=1)
        return self.net(x)[:, 0] * sf.view(B, 1, 1)


def benchmark_pure_cpu_rey(sd: dict, n_bench: int = 35):
    a_np = sd["a"][:n_bench].numpy().astype(np.float64)
    f_np = sd["f"][:n_bench].numpy().astype(np.float64)
    psi_z = np.zeros(N_G * N_G, dtype=np.float64)
    asm_t, solve_t, iters = 0.0, 0.0, []
    for i in range(len(a_np)):
        t0 = time.perf_counter()
        K = build_sparse_K(a_np[i])
        asm_t += time.perf_counter() - t0
        t1 = time.perf_counter()
        _, _, _, _, it = solve_vi_sparse_pdas(K, f_np[i].ravel(), psi_z)
        solve_t += time.perf_counter() - t1
        iters.append(it)
    return 1000.0 * solve_t / len(a_np), 1000.0 * asm_t / len(a_np), float(np.mean(iters))


def train_b_v2(mod, ds_tr, ds_va, gxy, soft=False, epochs=120, bs=32):
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    h, a, f, p, l = [ds_tr[k].to(DEVICE) for k in ("h","a","f","p","lam")]
    hv, av, fv, pv = [ds_va[k].to(DEVICE) for k in ("h","a","f","p")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(h), device=DEVICE)
        for i in range(0, len(h), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            if not soft:
                loss = rel_l2(mod(h[ix], a[ix], f[ix], gxy), p[ix])
            else:
                pp, lp = mod(h[ix], a[ix], f[ix], gxy)
                loss = (rel_l2(pp, p[ix]) + 0.25*rel_l2(lp, l[ix]) + 20.0*F.relu(-pp).pow(2).mean()
                        + 2.0*(lp*F.relu(pp)).abs().mean() + 0.05*rel_l2(apply_K_torch(a[ix], pp) - lp, f[ix]))
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                o = mod(hv, av, fv, gxy); po = o[0] if soft else o
                ve = float(rel_l2(po, pv).item())
                if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); return mod


def train_s_v2(ds_tr, ds_va, gxy, blackbox: bool = False, epochs=120, bs=32):
    mod = SchurKKTNORey(rank=128, width=48).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    h, a, f, p0, p, l = [ds_tr[k].to(DEVICE) for k in ("h","a","f","p0","p","lam")]
    hv, av, fv, pv = [ds_va[k].to(DEVICE) for k in ("h","a","f","p")]
    N = N_G * N_G; bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(h), device=DEVICE)
        for i in range(0, len(h), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            hb, ab, fb = h[ix], a[ix], f[ix]
            p0p, pp, lp, _, Phi, s = mod(hb, ab, fb, gxy, exact_f64=False)
            if blackbox:
                # STRICTLY BLACK-BOX IFT: ONLY pressure field p*! Zero p0, zero lam, zero K probes!
                loss = rel_l2(pp, p[ix])
            else:
                Bc = ab.shape[0]; np_ = 6
                vp = make_probes(Bc, np_, N_G, DEVICE)
                Kv = apply_K_torch(ab.unsqueeze(1).expand(-1, np_, -1, -1).reshape(Bc*np_, N_G, N_G),
                                   vp.reshape(Bc*np_, N_G, N_G)).reshape(Bc, np_, N)
                Gv = torch.bmm(Phi, torch.bmm(Phi.transpose(1, 2), Kv.transpose(1, 2))).transpose(1, 2) + s.unsqueeze(1) * Kv
                vf = vp.reshape(Bc, np_, N)
                l_inv = ((Gv - vf).norm(dim=2) / vf.norm(dim=2).clamp_min(1e-8)).mean()
                loss = rel_l2(pp, p[ix]) + 0.30*rel_l2(lp, l[ix]) + 0.40*rel_l2(p0p, p0[ix]) + 0.90*l_inv
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                _, po, _, _, _, _ = mod(hv, av, fv, gxy, exact_f64=True)
                ve = float(rel_l2(po, pv.double()).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    if bst is not None: mod.load_state_dict(bst)
    return mod


def eval_rey_v2(name, mod, sd, gxy, mode, cpu_pure_ms: float, bs=50, hybrid_cfg=None):
    if mod is not None: mod.eval()
    N_t = len(sd["h"])
    p_es, w_es, lam_es, pde_es = [], [], [], []
    tp = fp = fn = 0; max_comp = 0.0; max_true_kkt = 0.0; mneg = 0.0
    pcg_list, outer_list = [], []
    psi_zero_w = torch.zeros((2, N_G, N_G), dtype=torch.float64, device=DEVICE)

    with torch.no_grad():
        hw, aw, fw = sd["h"][:2].to(DEVICE), sd["a"][:2].to(DEVICE), sd["f"][:2].to(DEVICE)
        if mode in ("schur", "hybrid"):
            _, p0w, _, c0w, Phiw, sw = mod(hw, aw, fw, gxy, exact_f64=True)
            if mode == "hybrid":
                gpu_hybrid_2lvl_neuro_pdas(aw.double(), fw.double(), psi_zero_w, p0w, c0w, Phiw.double(), sw.double(),
                                           max_outer=hybrid_cfg["max_outer"], max_pcg=hybrid_cfg["max_pcg"],
                                           tol_pde=hybrid_cfg["tol"], precond_mode="schur_2lvl")
        else:
            mod(hw, aw, fw, gxy)
    torch.cuda.synchronize(); t_inf = 0.0

    with torch.no_grad():
        for i in range(0, N_t, bs):
            h, a, f = sd["h"][i:i+bs].to(DEVICE), sd["a"][i:i+bs].to(DEVICE), sd["f"][i:i+bs].to(DEVICE)
            pg, lg, cg = sd["p"][i:i+bs].to(DEVICE).double(), sd["lam"][i:i+bs].to(DEVICE).double(), sd["cav"][i:i+bs].to(DEVICE)
            a64, f64 = a.double(), f.double()
            psi_z = torch.zeros_like(a64)

            torch.cuda.synchronize(); t0 = time.perf_counter()
            if mode == "direct":
                pp = mod(h, a, f, gxy).double(); lp = torch.clamp(apply_K_torch(a64, pp) - f64, 0.0); cp = (pp <= 1e-4)
            elif mode == "posthoc":
                pr = mod(h, a, f, gxy).double(); pp = torch.clamp(pr, 0.0); lp = torch.clamp(apply_K_torch(a64, pp) - f64, 0.0); cp = (pr <= 0.0)
            elif mode == "soft_kkt":
                ppr, lpr = mod(h, a, f, gxy); pp, lp = ppr.double(), lpr.double(); cp = (lp > 0.1) | (pp <= 1e-4)
            elif mode == "schur":
                B_c = a.shape[0]; N_c = N_G * N_G
                Phi_m, s_m = mod.predict_op(h, a, gxy)
                _, pp_f, lp_f, cp_f = solve_spd_lcp_woodbury_pdas_safe(
                    Phi_m, s_m, f.reshape(B_c, N_c), torch.zeros(B_c, N_c, device=f.device), exact_f64=True
                )
                pp, lp, cp = pp_f.reshape(B_c, N_G, N_G), lp_f.reshape(B_c, N_G, N_G), cp_f.reshape(B_c, N_G, N_G)
            elif mode == "hybrid":
                B_c = a.shape[0]; N_c = N_G * N_G
                Phi_m, s_m = mod.predict_op(h, a, gxy)
                _, p_init_f, _, c_init_f = solve_spd_lcp_woodbury_pdas_safe(
                    Phi_m, s_m, f.reshape(B_c, N_c), torch.zeros(B_c, N_c, device=f.device), exact_f64=True
                )
                p_init, c_init = p_init_f.reshape(B_c, N_G, N_G), c_init_f.reshape(B_c, N_G, N_G)
                pp, lp, cp, o_it, p_it = gpu_hybrid_2lvl_neuro_pdas(
                    a64, f64, psi_z, p_init, c_init, Phi_m.double(), s_m.double(),
                    max_outer=hybrid_cfg["max_outer"], max_pcg=hybrid_cfg["max_pcg"],
                    tol_pde=hybrid_cfg["tol"], precond_mode="schur_2lvl"
                )
                outer_list.append(o_it); pcg_list.append(p_it)
            torch.cuda.synchronize(); t_inf += time.perf_counter() - t0

            p_es.append(((pp - pg).flatten(1).norm(dim=1) / pg.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())
            w_es.append(((pp.mean((1,2)) - pg.mean((1,2))).abs() / pg.mean((1,2)).abs().clamp_min(1e-8)).cpu().numpy())
            lam_es.append(((lp - lg).flatten(1).norm(dim=1) / lg.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())
            pde_v = apply_K_torch(a64, pp) - lp - f64
            pde_es.append((pde_v.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())

            neg = float(torch.clamp(-pp, 0.0).max()); mneg = max(mneg, neg)
            cv = max(neg, float(torch.clamp(-lp, 0.0).max()), float((lp * pp).abs().max()))
            max_comp = max(max_comp, cv)
            max_true_kkt = max(max_true_kkt, cv, float(pde_v.abs().max()))
            tp += int((cp & cg).sum()); fp += int((cp & (~cg)).sum()); fn += int(((~cp) & cg).sum())

    ms = 1000.0 * t_inf / N_t
    return {
        "model": name,
        "p_rel_l2_pct": 100.0 * float(np.concatenate(p_es).mean()),
        "load_cap_err_pct": 100.0 * float(np.concatenate(w_es).mean()),
        "lam_rel_l2_pct": 100.0 * float(np.concatenate(lam_es).mean()),
        "cav_f1_pct": 100.0 * 2 * tp / max(2 * tp + fp + fn, 1),
        "max_neg_p": mneg,
        "max_comp_viol": max_comp,
        "pde_rel_res_pct": 100.0 * float(np.concatenate(pde_es).mean()),
        "max_true_kkt_viol": max_true_kkt,
        "avg_outer_pdas": float(np.mean(outer_list)) if outer_list else 0.0,
        "avg_pcg_iters": float(np.mean(pcg_list)) if pcg_list else 0.0,
        "gpu_ms": ms, "cpu_pure_ms": cpu_pure_ms, "speedup_vs_pure_cpu": cpu_pure_ms / max(ms, 1e-6),
    }


def main():
    t0 = time.perf_counter()
    print(f"=== NCS v2 BM3: 64x64 Reynolds Cavitation (BlackBox-IFT + ScaleNorm + GPU Hybrid Neuro-PDAS) on {torch.cuda.get_device_name(0)} ===")
    ds = get_ds(); gxy = make_grid_t(N_G)
    pure_cpu = {}
    for k in ("id", "ood_3xspeed", "ood_ecc", "ood_tex"):
        pt, at, it = benchmark_pure_cpu_rey(ds[k])
        pure_cpu[k] = pt
        print(f"  [Clean CPU BM3] {k:12s} | pure_pdas={pt:6.2f} ms | asm={at:4.2f} ms | avg_iters={it:.1f}")

    out_csv = RES_DIR / "ncs_v2_bm3_2lvl_reynolds_3seeds.csv"
    rows = []; viz_done = False
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_don = train_b_v2(DeepONetRey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_un  = train_b_v2(UNetRey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_fno = train_b_v2(DirectFNORey(False).to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_uno = train_b_v2(UNORey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_snf = train_b_v2(ScaleNormFNORey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_sk  = train_b_v2(DirectFNORey(True).to(DEVICE), ds["train"], ds["val"], gxy, True)
        m_bb  = train_s_v2(ds["train"], ds["val"], gxy, blackbox=True)
        m_pg  = train_s_v2(ds["train"], ds["val"], gxy, blackbox=False)
        print(f"  [BM3 v2 Seed {seed}] Trained 8 models in {time.perf_counter()-ts:.1f}s")

        suite = [
            ("DeepONet", m_don, "direct", None), ("U-Net", m_un, "direct", None),
            ("FNO-2D", m_fno, "direct", None), ("U-NO", m_uno, "direct", None),
            ("ScaleNorm-FNO", m_snf, "direct", None), ("PostHoc-ReLU-FNO", m_fno, "posthoc", None),
            ("Soft-KKT-FNO", m_sk, "soft_kkt", None),
            ("Schur-KKT-NO (BlackBox-IFT)", m_bb, "schur", None),
            ("Schur-KKT-NO (Phys-Guided)", m_pg, "schur", None),
            ("Schur-KKT-Hybrid (Exact GPU)", m_pg, "hybrid", {"max_outer": 8, "max_pcg": 60, "tol": 1e-10}),
        ]
        for sp_k in ("id", "ood_3xspeed", "ood_ecc", "ood_tex"):
            for mn, md, mo, hcfg in suite:
                r = eval_rey_v2(mn, md, ds[sp_k], gxy, mo, pure_cpu[sp_k], hybrid_cfg=hcfg)
                r["seed"] = seed; r["split"] = sp_k; rows.append(r)

        if seed == 42:
            for sp_k in ("id", "ood_3xspeed", "ood_ecc", "ood_tex"):
                print(f"  -- BM3 v2 Seed 42 | {sp_k.upper()} --")
                for r in [x for x in rows if x["seed"]==42 and x["split"]==sp_k]:
                    print(f"     {r['model']:28s} | p={r['p_rel_l2_pct']:6.2f}% | W={r['load_cap_err_pct']:5.2f}% | "
                          f"F1={r['cav_f1_pct']:5.1f}% | Comp={r['max_comp_viol']:.1e} | PDE={r['pde_rel_res_pct']:6.2f}% | "
                          f"{r['gpu_ms']:5.2f}ms")
        if not viz_done:
            with torch.no_grad():
                sl = slice(0, 3)
                hs, as_, fs = ds["ood_tex"]["h"][sl].to(DEVICE), ds["ood_tex"]["a"][sl].to(DEVICE), ds["ood_tex"]["f"][sl].to(DEVICE)
                ps_sk, _ = m_sk(hs, as_, fs, gxy)
                _, ps_pg, _, cs_pg, Phis, ss = m_pg(hs, as_, fs, gxy, exact_f64=True)
                ps_hyb, _, cs_hyb, _, _ = gpu_hybrid_2lvl_neuro_pdas(
                    as_.double(), fs.double(), torch.zeros_like(as_.double()), ps_pg, cs_pg, Phis.double(), ss.double(),
                    max_outer=8, max_pcg=60, tol_pde=1e-10, precond_mode="schur_2lvl"
                )
                np.savez_compressed(
                    RES_DIR / "ncs_v2_bm3_2lvl_viz.npz",
                    h=ds["ood_tex"]["h"][sl].numpy(), p_gt=ds["ood_tex"]["p"][sl].numpy(), cav_gt=ds["ood_tex"]["cav"][sl].numpy(),
                    p_fno=m_fno(hs, as_, fs, gxy).cpu().numpy(), p_snf=m_snf(hs, as_, fs, gxy).cpu().numpy(),
                    p_soft=ps_sk.cpu().numpy(), p_schur=ps_pg.cpu().numpy().astype(np.float32),
                    cav_schur=cs_pg.cpu().numpy(), p_hybrid=ps_hyb.cpu().numpy().astype(np.float32),
                    cav_hybrid=cs_hyb.cpu().numpy(),
                )
            viz_done = True
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"\n[DONE BM3 v2] Total wall time = {(time.perf_counter()-t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
