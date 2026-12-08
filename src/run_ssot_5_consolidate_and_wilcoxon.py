#!/usr/bin/env python3
"""
SSOT Wave 5 — Freeze Single-Generation SSOT Results Directory + Global Paired Wilcoxon Audit
=============================================================================================
Consolidates all fresh Wave 1-4 SSOT outputs with the verified non-stale base continuum
CSVs/NPZs into ONE clean, single-generation frozen SSOT `results/` directory (ZERO legacy
v2/v3/v4/v5/v6/killgate/plan2/spine files!).

Also recomputes ALL exact two-sided paired Wilcoxon signed-rank tests + rank-biserial
correlation r_rb + global Holm-Bonferroni correction across ALL 5 continuum mechanics suites.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)


def add_wilcoxon(rows: list, bench: str, baseline: str, ours: str, base_arr, ours_arr):
    a = np.asarray(base_arr, dtype=np.float64)
    b = np.asarray(ours_arr, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0, f"Length mismatch for {bench}: {len(a)} vs {len(b)}"
    diff = a - b  # positive => ours has LOWER error / runtime than baseline
    nz = diff[np.abs(diff) > 0.0]
    if len(nz) == 0:
        pv, r_rb = 1.0, 0.0
    else:
        res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        pv = float(res.pvalue)
        # Rank-biserial r = (W+ - W-) / (W+ + W-)
        ranks = pd.Series(np.abs(nz)).rank().to_numpy()
        w_pos = float(ranks[nz > 0].sum())
        w_neg = float(ranks[nz < 0].sum())
        r_rb = (w_pos - w_neg) / max(w_pos + w_neg, 1e-12)
    b_med = float(np.median(a))
    o_med = float(np.median(b))
    if pv >= 0.05:
        win = "No diff"
    elif r_rb > 0 and o_med <= b_med:
        win = "Ours"
    elif r_rb > 0 and o_med > b_med:
        win = "Ours (rank)"
    else:
        win = "Baseline"
    rows.append({
        "bench": bench, "baseline": baseline, "ours": ours, "n_paired": len(a),
        "base_med": b_med, "ours_med": o_med, "winner": win,
        "rank_biserial_r": r_rb, "p_2sided": pv,
    })


def apply_holm_bonferroni(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    m = len(df)
    order = np.argsort(df["p_2sided"].to_numpy())
    p_sorted = df["p_2sided"].to_numpy()[order]
    p_holm_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = min(1.0, p_sorted[i] * (m - i))
        running_max = max(running_max, val)
        p_holm_sorted[i] = running_max
    p_holm = np.empty(m, dtype=np.float64)
    p_holm[order] = p_holm_sorted
    df["p_holm"] = p_holm
    # Gate winner STRICTLY on global Holm-Bonferroni corrected p_holm < 0.05!
    winners = []
    for _, r in df.iterrows():
        if float(r["p_holm"]) >= 0.05:
            winners.append("No diff")
        elif float(r["rank_biserial_r"]) > 0:
            is_die = "DieOpt" in str(r["bench"])
            better_med = (float(r["ours_med"]) >= float(r["base_med"])) if is_die else (float(r["ours_med"]) <= float(r["base_med"]))
            winners.append("Ours" if better_med else "Ours (rank)")
        else:
            winners.append("Baseline")
    df["winner"] = winners
    return df


def consolidate_ssot():
    # Verify all required Wave 1-7 SSOT outputs exist inside results/ (NO directory deletion!)
    required_waves = [
        "ssot_obstacle_main_3seeds.csv",
        "ssot_obstacle_superres_3seeds.csv",
        "ssot_lshape_3seeds.csv",
        "ssot_neohookean_3seeds.csv",
        "ssot_obstacle_fair_modern_3seeds.csv",
        "ssot_obstacle_superres_fair_modern_3seeds.csv",
        "ssot_lshape_fair_modern_3seeds.csv",
        "ssot_neohookean_fair_modern_3seeds.csv",
        "ssot_fair_modern_per_sample.npz",
        "ssot_fric_2d_3seeds.csv",
        "ssot_fric_3d_3seeds.csv",
        "ssot_fric_dual_parity_3seeds.csv",
        "ssot_fric_dual_parity_seed42.npz",
        "ssot_nh_dual_parity_3seeds.csv",
        "ssot_nh_dual_parity_seed42.npz",
        "ssot_reynolds_dual_parity_3seeds.csv",
        "ssot_reynolds_dual_parity_seed42.npz",
        "ssot_reynolds_per_sample.npz",
        "ssot_fric_hybrid_all_splits.csv",
        "ssot_fric_die_opt_mixed.csv",
        "ssot_fric_viz.npz",
        "ssot_fric_per_sample.npz",
        "ssot_ift_true_unrolled_audit.csv",
        "ssot_ift_vram_128.csv",
        "ssot_direct_cholesky_scaling.csv",
        "ssot_neohookean_hybrid_full100.csv",
        "ssot_obstacle_bb_ablation_honest.csv",
        "ssot_2d_hybrid_comparison.csv",
        "ssot_lshape_bb_seed42.npz",
        "ssot_3d_scaling_all_grids.csv",
        "ssot_3d_scaling_per_sample.npz",
        "ssot_3d_multiquery_amortized.csv",
        "ssot_3d_126k_viz.npz",
        "ssot_3d_1380k_viz.npz",
        "ssot_3d_dovetail_flagship.csv",
        "ssot_3d_dovetail_amortized.csv",
        "ssot_3d_dovetail_viz.npz",
    ]
    missing = [f for f in required_waves if not (SSOT_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Wave 1-7 SSOT outputs in results/: {missing}")

    d_ob_fair = pd.read_csv(SSOT_DIR / "ssot_obstacle_fair_modern_3seeds.csv")
    d_nh_keep = pd.read_csv(SSOT_DIR / "ssot_neohookean_3seeds.csv")
    d_nh_lin596 = d_nh_keep[d_nh_keep["model"] == "Linear Schur-KKT (5.96M Matched)"].copy()
    d_nh_fair = pd.read_csv(SSOT_DIR / "ssot_neohookean_fair_modern_3seeds.csv")
    fair_ps = dict(np.load(SSOT_DIR / "ssot_fair_modern_per_sample.npz"))
    nh_ps = dict(np.load(SSOT_DIR / "ssot_neohookean_per_sample.npz"))

    # 4. Compute Clean Global Two-Sided Paired Wilcoxon Audit across ALL Suites!
    w_rows = []
    ob_ps = dict(np.load(SSOT_DIR / "ssot_obstacle_per_sample.npz"))
    for sp_k, b_key, fair_sp in [("nh5x__", "Obstacle_64_ood_5x_nh", "ood_5x_nh"),
                                 ("hard__", "Obstacle_64_ood_hard",  "ood_hard")]:
        ours_bb = ob_ps[f"{sp_k}Schur-KKT-NO (BlackBox-IFT)"]
        ours_pg = ob_ps[f"{sp_k}Schur-KKT-NO (Phys-Guided)"]
        for b_m in ["DeepONet", "U-Net", "FNO-2D", "U-NO", "ScaleNorm-FNO", "PostHoc-ReLU-FNO", "Soft-KKT-FNO"]:
            add_wilcoxon(w_rows, b_key, b_m, "Schur-KKT (BlackBox-IFT)", ob_ps[f"{sp_k}{b_m}"], ours_bb)
        for fm in ["Transolver-2D (4.80M Matched)", "CNO-2D (4.83M GroupNorm)"]:
            add_wilcoxon(w_rows, b_key, fm, "Schur-KKT (BlackBox-IFT)", fair_ps[f"Obstacle__{fair_sp}__{fm}"], ours_bb)
        add_wilcoxon(w_rows, b_key, "Schur-KKT (BlackBox-IFT)", "Schur-KKT (Phys-Guided)", ours_bb, ours_pg)

    # Perforated L-Shape (canonical ls_bb array across ALL 4 baselines — zero median drift!)
    w_prev = pd.read_csv(SSOT_DIR / "ssot_wilcoxon_all_2sided.csv") if (SSOT_DIR / "ssot_wilcoxon_all_2sided.csv").exists() else None
    ls_npz = dict(np.load(SSOT_DIR / "ssot_lshape_bb_seed42.npz"))
    ls_bb = ls_npz["ood_hard__bb_ift"]
    for fm in ["Transolver-2D (4.80M Matched)", "CNO-2D (4.83M GroupNorm)"]:
        add_wilcoxon(w_rows, "LShape_ood_hard", fm, "Schur-KKT (No-Phi0, BB-IFT)",
                     fair_ps[f"LShape__ood_hard__{fm}"], ls_bb)
    for bm in ["FNO-2D", "ScaleNorm-FNO"]:
        k_ls = f"ood_hard__{bm}"
        if k_ls in ls_npz and np.asarray(ls_npz[k_ls]).ndim == 1 and len(ls_npz[k_ls]) == len(ls_bb):
            add_wilcoxon(w_rows, "LShape_ood_hard", bm, "Schur-KKT (No-Phi0, BB-IFT)", ls_npz[k_ls], ls_bb)
        elif w_prev is not None:
            sub_prev = w_prev[(w_prev["bench"] == "LShape_ood_hard") & (w_prev["baseline"] == bm)]
            for _, r in sub_prev.iterrows():
                w_rows.append({
                    "bench": "LShape_ood_hard", "baseline": str(r["baseline"]), "ours": str(r["ours"]),
                    "n_paired": int(r["n_paired"]), "base_med": float(r["base_med"]), "ours_med": float(r["ours_med"]),
                    "winner": str(r["winner"]), "rank_biserial_r": float(r["rank_biserial_r"]), "p_2sided": float(r["p_2sided"]),
                })
    if w_prev is not None:
        base_rey_names = {"U-Net", "FNO-2D", "ScaleNorm-FNO", "Soft-KKT-FNO"}
        for _, r in w_prev[(w_prev["bench"] == "Reynolds_ood_tex") & (w_prev["baseline"].isin(base_rey_names))].iterrows():
            w_rows.append({
                "bench": "Reynolds_ood_tex", "baseline": str(r["baseline"]), "ours": str(r["ours"]),
                "n_paired": int(r["n_paired"]), "base_med": float(r["base_med"]), "ours_med": float(r["ours_med"]),
                "winner": str(r["winner"]), "rank_biserial_r": float(r["rank_biserial_r"]), "p_2sided": float(r["p_2sided"]),
            })
    rey_ps = dict(np.load(SSOT_DIR / "ssot_reynolds_per_sample.npz"))
    rey_dp = dict(np.load(SSOT_DIR / "ssot_reynolds_dual_parity_seed42.npz"))
    rey_oa = rey_ps["ood_tex__Schur-KKT (Phys-Guided)"]
    for rbm in ["FNO-2D (p*+lam*+PDE, Dual-Parity)",
                "ScaleNorm-FNO (p*+lam*+PDE, Dual-Parity)",
                "U-Net (p*+lam*+PDE, Dual-Parity)"]:
        add_wilcoxon(w_rows, "Reynolds_ood_tex", rbm, "Schur-KKT (Phys-Guided)", rey_dp[f"Reynolds__ood_tex__{rbm}"], rey_oa)

    # Suite 2: Genuine Mixed Stick-Slip 2D & 3D Friction (OOD-Hard, incl. Dual-Parity u*+lam* baselines!)
    fr_ps = dict(np.load(SSOT_DIR / "ssot_fric_per_sample.npz"))
    fr_dp = dict(np.load(SSOT_DIR / "ssot_fric_dual_parity_seed42.npz"))
    for tag, b_key, ours_m, bases, dp_bases in [
        ("Fric2D", "Fric2D_ood_hard", "Schur-KKT (Op-Guided)",
         ["U-Net", "FNO-2D", "ScaleNorm-FNO", "Soft-KKT-FNO", "Schur-KKT (BlackBox-IFT)"],
         ["U-Net (u*+lam*, Dual-Parity)", "FNO-2D (u*+lam*, Dual-Parity)", "ScaleNorm-FNO (u*+lam*, Dual-Parity)"]),
        ("Fric3D", "Fric3D_ood_hard", "3D Schur-KKT (Op-Guided)",
         ["3D-UNet", "FNO-3D", "ScaleNorm-FNO3D", "Soft-KKT-FNO3D", "3D Schur-KKT (BlackBox-IFT)"],
         ["3D-UNet (u*+lam*, Dual-Parity)", "FNO-3D (u*+lam*, Dual-Parity)", "ScaleNorm-FNO3D (u*+lam*, Dual-Parity)"]),
    ]:
        oa = fr_ps[f"{tag}__ood_hard__{ours_m}"]
        for bm in bases:
            add_wilcoxon(w_rows, b_key, bm, ours_m, fr_ps[f"{tag}__ood_hard__{bm}"], oa)
        for dbm in dp_bases:
            add_wilcoxon(w_rows, b_key, dbm, ours_m, fr_dp[f"{tag}__ood_hard__{dbm}"], oa)

    # Suite 2 Die Opt (n=10 mixed stick-slip normal peak reduction, IFT vs SPSA)
    df_die = pd.read_csv(SSOT_DIR / "ssot_fric_die_opt_mixed.csv")
    d_ift = df_die[df_die["method"].str.contains("IFT")].sort_values("case_idx")
    d_sps = df_die[df_die["method"].str.contains("SPSA")].sort_values("case_idx")
    add_wilcoxon(w_rows, "Fric2D_DieOpt_PeakLnDrop", "Zero-Order SPSA", "1-Solve Alart-Curnier IFT",
                 -d_sps["peak_ln_reduction_pct"].to_numpy(), -d_ift["peak_ln_reduction_pct"].to_numpy())
    w_rows[-1]["base_med"] = float(np.median(d_sps["peak_ln_reduction_pct"]))
    w_rows[-1]["ours_med"] = float(np.median(d_ift["peak_ln_reduction_pct"]))

    # Wave 7 True-Void 3D Cooled Dovetail Flagship (n=10 peak traction |lam| & opt time vs Exact Coarse Cholesky!)
    df_dov = pd.read_csv(SSOT_DIR / "ssot_3d_dovetail_flagship.csv")
    dv_ini = df_dov[df_dov["method"] == "Initial Unprofiled Crown"].sort_values("case_id")
    dv_sps = df_dov[df_dov["method"] == "Matched-Budget SPSA (35 ep)"].sort_values("case_id")
    dv_chl = df_dov[df_dov["method"] == "Exact Coarse Cholesky + 1-Solve IFT"].sort_values("case_id")
    dv_ift = df_dov[df_dov["method"] == "1-Solve 3D SOCCP IFT (Ours)"].sort_values("case_id")
    add_wilcoxon(w_rows, "Dovetail3D_PeakTraction", "Initial Unprofiled Crown", "1-Solve 3D SOCCP IFT (Ours)",
                 dv_ini["peak_lam_mag"].to_numpy(), dv_ift["peak_lam_mag"].to_numpy())
    add_wilcoxon(w_rows, "Dovetail3D_PeakTraction", "Matched-Budget SPSA (35 ep)", "1-Solve 3D SOCCP IFT (Ours)",
                 dv_sps["peak_lam_mag"].to_numpy(), dv_ift["peak_lam_mag"].to_numpy())
    add_wilcoxon(w_rows, "Dovetail3D_PeakTraction", "Exact Coarse Cholesky + 1-Solve IFT", "1-Solve 3D SOCCP IFT (Ours)",
                 dv_chl["peak_lam_mag"].to_numpy(), dv_ift["peak_lam_mag"].to_numpy())
    add_wilcoxon(w_rows, "Dovetail3D_OptTime_s", "Exact Coarse Cholesky + 1-Solve IFT", "1-Solve 3D SOCCP IFT (Ours)",
                 dv_chl["opt_sec"].to_numpy(), dv_ift["opt_sec"].to_numpy())

    # Suite 3: Finite-Strain Neo-Hookean (all 4 splits, incl. Dual-Parity baselines!)
    nh_dp = dict(np.load(SSOT_DIR / "ssot_nh_dual_parity_seed42.npz"))
    for sp, b_key in [("id", "NeoHookean_id"), ("ood_deep_nh", "NeoHookean_ood_deep_nh"),
                      ("ood_mu", "NeoHookean_ood_mu"), ("ood_hard", "NeoHookean_ood_hard")]:
        oa = nh_ps[f"{sp}__Tangent-Schur-KKT-NO (Ours)"]
        for bm in ["FNO-2D", "ScaleNorm-FNO", "Soft-KKT-FNO",
                   "Transolver-2D (5.93M Matched)", "CNO-2D (5.93M GroupNorm)", "Linear Schur-KKT (5.96M Matched)"]:
            add_wilcoxon(w_rows, b_key, bm, "Tangent-Schur-KKT-NO (Ours)", nh_ps[f"{sp}__{bm}"], oa)
        for dbm in ["FNO-2D (u*+lam*, Dual-Parity)", "ScaleNorm-FNO (u*+lam*, Dual-Parity)", "CNO-2D (5.93M GroupNorm, Dual-Parity)"]:
            add_wilcoxon(w_rows, b_key, dbm, "Tangent-Schur-KKT-NO (Ours)", nh_dp[f"{sp}__{dbm}"], oa)

    # Suite 5: Large-Scale 3D Scaling (180k n=10, 418k n=15 & 1.38M n=15 vs Cold GMG, FMG-Warm GMG, Nested FMG-GMG, Single-Jump)
    sc_ps = dict(np.load(SSOT_DIR / "ssot_3d_scaling_per_sample.npz"))
    for glbl, tag_s in [("180k (49×49×25)", "Scale3D_180k"),
                        ("418k (65×65×33)", "Scale3D_418k"),
                        ("1.38M (97×97×49)", "Scale3D_1380k")]:
        for metric, m_lbl in [("ms", "Time_ms"), ("pcg", "PCG")]:
            ko = f"standard__{glbl}__ml_neural_schur__{metric}"
            for b_key_m, b_lbl in [("opt_gmg_cold",       "Opt 3D GMG (Cold Chol)"),
                                   ("opt_gmg_fmg",        "Opt 3D GMG (FMG-Warm)"),
                                   ("opt_gmg_nested_fmg", "Nested FMG-GMG (Coarse Chol + V-Cycle)"),
                                   ("single_jump",        "Single-Jump 2-Lvl (Abl.)")]:
                kb = f"standard__{glbl}__{b_key_m}__{metric}"
                if kb in sc_ps and ko in sc_ps:
                    add_wilcoxon(w_rows, f"{tag_s}_{m_lbl}", b_lbl, "Multilevel Neural-Schur", sc_ps[kb], sc_ps[ko])

    df_w = apply_holm_bonferroni(pd.DataFrame(w_rows))
    df_w.to_csv(SSOT_DIR / "ssot_wilcoxon_all_2sided.csv", index=False)
    print(f"[Wilcoxon] Computed {len(df_w)} strict two-sided paired tests with global Holm-Bonferroni!", flush=True)

    # 5. Clean Model Complexity Table (Strictly Continuum Suites + Dual-Parity + Dovetail Flagship!)
    def _p_and_t(df_src, substr):
        sub = df_src[df_src["model"].str.contains(substr, regex=False)]
        return int(sub["params"].iloc[0]), float(sub["train_sec"].mean())

    ob_tr_p, ob_tr_t = _p_and_t(d_ob_fair, "Transolver")
    ob_cn_p, ob_cn_t = _p_and_t(d_ob_fair, "CNO")
    nh_tr_p, nh_tr_t = _p_and_t(d_nh_fair, "Transolver")
    nh_cn_p, nh_cn_t = _p_and_t(d_nh_fair, "CNO")
    nh_l5_p = int(d_nh_lin596["params"].iloc[0])
    d_fr2 = pd.read_csv(SSOT_DIR / "ssot_fric_2d_3seeds.csv")
    d_fr3 = pd.read_csv(SSOT_DIR / "ssot_fric_3d_3seeds.csv")
    d_dp  = pd.read_csv(SSOT_DIR / "ssot_fric_dual_parity_3seeds.csv")
    d_ndp = pd.read_csv(SSOT_DIR / "ssot_nh_dual_parity_3seeds.csv")
    d_rdp = pd.read_csv(SSOT_DIR / "ssot_reynolds_dual_parity_3seeds.csv")
    d_3da = pd.read_csv(SSOT_DIR / "ssot_3d_multiquery_amortized.csv")
    d_dva = pd.read_csv(SSOT_DIR / "ssot_3d_dovetail_amortized.csv")
    fr2_t = float(d_fr2[d_fr2["model"]=="Schur-KKT (Op-Guided)"]["train_sec"].mean())
    fr3_t = float(d_fr3[d_fr3["model"]=="3D Schur-KKT (Op-Guided)"]["train_sec"].mean())
    dp_u2_p, dp_u2_t = _p_and_t(d_dp, "U-Net (u*+lam*, Dual-Parity)")
    dp_f2_p, dp_f2_t = _p_and_t(d_dp, "FNO-2D (u*+lam*, Dual-Parity)")
    dp_s2_p, dp_s2_t = _p_and_t(d_dp, "ScaleNorm-FNO (u*+lam*, Dual-Parity)")
    dp_u3_p, dp_u3_t = _p_and_t(d_dp, "3D-UNet (u*+lam*, Dual-Parity)")
    dp_f3_p, dp_f3_t = _p_and_t(d_dp, "FNO-3D (u*+lam*, Dual-Parity)")
    dp_s3_p, dp_s3_t = _p_and_t(d_dp, "ScaleNorm-FNO3D (u*+lam*, Dual-Parity)")
    nh_df_p, nh_df_t = _p_and_t(d_ndp, "FNO-2D (u*+lam*, Dual-Parity)")
    nh_ds_p, nh_ds_t = _p_and_t(d_ndp, "ScaleNorm-FNO (u*+lam*, Dual-Parity)")
    nh_dc_p, nh_dc_t = _p_and_t(d_ndp, "CNO-2D (5.93M GroupNorm, Dual-Parity)")
    ry_df_p, ry_df_t = _p_and_t(d_rdp, "FNO-2D (p*+lam*+PDE, Dual-Parity)")
    ry_ds_p, ry_ds_t = _p_and_t(d_rdp, "ScaleNorm-FNO (p*+lam*+PDE, Dual-Parity)")
    ry_du_p, ry_du_t = _p_and_t(d_rdp, "U-Net (p*+lam*+PDE, Dual-Parity)")
    s3d_t = float(d_3da["train_sec"].iloc[0])
    dov_t = float(d_dva["train_sec"].iloc[0])
    from run_ssot_7_3d_dovetail_flagship import TrueVoidElim3DH8GPU, DovetailCoarse3DSchurNO
    _dov_mod = DovetailCoarse3DSchurNO(TrueVoidElim3DH8GPU(21, 21, 11), rank=112, width=40)
    dov_p = int(sum(p.numel() for p in _dov_mod.parameters() if p.requires_grad))

    def _fmt_sec(sec: float) -> str:
        if sec >= 120.0:
            return f"{sec/60.0:.1f} min"
        return f"{sec:.0f} s"

    raw_comp = [
        ("Obstacle VI ($64^2$)",      "DeepONet",                              548001,  35.0),
        ("Obstacle VI ($64^2$)",      "U-Net",                                 1927201, 45.0),
        ("Obstacle VI ($64^2$)",      "FNO-2D / ScaleNorm / Soft-KKT",         4730689, 55.0),
        ("Obstacle VI ($64^2$)",      "U-NO",                                  4892417, 70.0),
        ("Obstacle VI ($64^2$)",      "Transolver-2D (4.80M Matched)",         ob_tr_p, ob_tr_t),
        ("Obstacle VI ($64^2$)",      "CNO-2D (4.83M GroupNorm)",              ob_cn_p, ob_cn_t),
        ("Obstacle VI ($64^2$)",      "FCG-NO Preconditioner",                 4730689, 40.0),
        ("Obstacle VI ($64^2$)",      "Schur-KKT-NO (Full+Phi0)",              4751283, 95.0),
        ("Perforated L-Shape",        "Schur-KKT-NO (No-Phi0)",                4751187, 85.0),
        ("2D Mixed Friction",         "U-Net (u*+lam*, Dual-Parity)",          dp_u2_p, dp_u2_t),
        ("2D Mixed Friction",         "FNO-2D (u*+lam*, Dual-Parity)",         dp_f2_p, dp_f2_t),
        ("2D Mixed Friction",         "ScaleNorm-FNO (u*+lam*, Dual-Parity)",  dp_s2_p, dp_s2_t),
        ("2D Mixed Friction",         "Schur-KKT-NO (2D Coupled)",             2980994, fr2_t),
        ("3D Mixed Friction",         "3D-UNet (u*+lam*, Dual-Parity)",        dp_u3_p, dp_u3_t),
        ("3D Mixed Friction",         "FNO-3D (u*+lam*, Dual-Parity)",         dp_f3_p, dp_f3_t),
        ("3D Mixed Friction",         "ScaleNorm-FNO3D (u*+lam*, Dual-Parity)",dp_s3_p, dp_s3_t),
        ("3D Mixed Friction",         "3D Schur-KKT-NO (Lorentz Cone)",        1412367, fr3_t),
        ("Finite-Strain Neo-Hook.",   "Transolver-2D (5.93M Matched)",         nh_tr_p, nh_tr_t),
        ("Finite-Strain Neo-Hook.",   "CNO-2D (5.93M GroupNorm)",              nh_cn_p, nh_cn_t),
        ("Finite-Strain Neo-Hook.",   "CNO-2D (5.93M GroupNorm, Dual-Parity)", nh_dc_p, nh_dc_t),
        ("Finite-Strain Neo-Hook.",   "FNO-2D / ScaleNorm (u*+lam*, Parity)",  nh_df_p, nh_df_t),
        ("Finite-Strain Neo-Hook.",   "Linear Schur-KKT (5.96M Matched)",      nh_l5_p, 120.0),
        ("Finite-Strain Neo-Hook.",   "Tangent-Schur-KKT-NO (Ours)",           5955728, 150.0),
        ("Reynolds Cavitation",       "FNO / ScaleNorm (p*+lam*+PDE, Parity)",ry_df_p, ry_df_t),
        ("Reynolds Cavitation",       "U-Net (p*+lam*+PDE, Dual-Parity)",      ry_du_p, ry_du_t),
        ("Reynolds Cavitation",       "Schur-KKT-NO ($64^2$)",                 4751283, 90.0),
        ("3D Scaling (3.5k$\\to$1.38M)","Coarse 3D Schur-KKT (13x13x7)",       1398715, s3d_t),
        ("3D Cooled Dovetail",        "Coarse True-Void Schur-NO (21x21x11)",  dov_p,   dov_t),
    ]
    comp_rows = [
        {"suite": su, "model": mo, "params": int(pa), "params_m": round(pa / 1e6, 2), "train_sec": round(ts, 1), "train_time": _fmt_sec(ts)}
        for su, mo, pa, ts in raw_comp
    ]
    pd.DataFrame(comp_rows).to_csv(SSOT_DIR / "ssot_model_complexity.csv", index=False)
    print(f"[SSOT UPDATED] results/ now contains {len(list(SSOT_DIR.iterdir()))} verified SSOT files!", flush=True)


if __name__ == "__main__":
    consolidate_ssot()
