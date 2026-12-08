#!/usr/bin/env python3
"""
Supplementary Figures Generator (Plan A — Strictly 5 SI Figures S1-S5, Zero Spine)
===================================================================================
100% programmatic extraction from the single frozen SSOT `results/` directory
(ZERO hardcoded metrics, ZERO BM1-BM6 codenames, ZERO overlaps, ZERO ASCII sci-notation).
Outputs 300-DPI PNG + Illustrator-editable TrueType vector PDF (pdf.fonttype=42):
  - SI_FigS1_Obstacle_Diagnostics.png/.pdf
  - SI_FigS2_LShape_And_MixedFriction.png/.pdf
  - SI_FigS3_NeoHookean_Diagnostics.png/.pdf
  - SI_FigS4_Reynolds_And_3D_Ladder.png/.pdf
  - SI_FigS5_IFT_Inverse_And_MillionDOF.png/.pdf
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RES  = ROOT / "results"
FIG  = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.90,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_OURS = "#005F73"
C_TEAL = "#0A9396"
C_HYB  = "#1D4ED8"
C_BB   = "#2A9D8F"
C_SOFT = "#E76F51"
C_SNF  = "#E9C46A"
C_FNO  = "#3D5A80"
C_UNET = "#8D99AE"
C_DON  = "#B5838D"
C_TR   = "#9B5DE5"
C_CNO  = "#F15BB5"
C_DARK = "#0F172A"
C_RED  = "#AE2012"
C_GRN  = "#15803D"


def save_si(fig, stem: str):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[Saved SI] {stem}.png & .pdf", flush=True)


def set_panel_title(fig, gs_slot, text: str, fontsize: float = 9.8, dy: float = 0.011, dx: float = 0.0):
    bbox = gs_slot.get_position(fig)
    parts = text.split("  ", 1)
    if len(parts) == 2 and len(parts[0]) <= 2:
        letter, title = parts
        fig.text(bbox.x0 + dx, bbox.y1 + dy, letter, ha="left", va="bottom",
                 fontsize=13.2, fontweight="bold", color=C_DARK)
        fig.text(bbox.x0 + dx + 0.015, bbox.y1 + dy + 0.001, title, ha="left", va="bottom",
                 fontsize=fontsize, fontweight="bold", color=C_DARK)
    else:
        fig.text(bbox.x0 + dx, bbox.y1 + dy, text, ha="left", va="bottom",
                 fontsize=fontsize, fontweight="bold", color=C_DARK)


def add_side_colorbar(fig, ax, mappable, label: str = None, pad: float = 0.005, width: float = 0.009,
                      fontsize: float = 9.0, ticksize: float = 8.4):
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + pad, pos.y0, width, pos.height])
    cb = fig.colorbar(mappable, cax=cax)
    if label is not None:
        cb.set_label(label, fontsize=fontsize)
    cb.ax.tick_params(labelsize=ticksize)
    return cb


def style_img_box(ax):
    """Apply subtle, uniform 4-sided border to imshow/field panels (no asymmetric L-spines)."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#CBD5E1")
        ax.spines[sp].set_linewidth(0.50)


def fmt_sci_tex(val: float, suffix: str = "") -> str:
    if not np.isfinite(val) or val <= 0.0:
        return f"$<10^{{-15}}${suffix}"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return f"${mant:.1f}\\times 10^{{{exp}}}${suffix}"


# =============================================================================
# SI FIGURE S1: Obstacle VI Spatial Fields (64^2 & Zero-Shot 128^2) + n=200 Distributions
# =============================================================================
def make_fig_s1():
    vz = np.load(RES / "ssot_obstacle_viz.npz")
    ds = np.load(RES / "ssot_obstacle_per_sample.npz")

    fig = plt.figure(figsize=(11.2, 7.6), facecolor="white")
    gs_top = GridSpec(2, 5, figure=fig, hspace=0.40, wspace=0.56, left=0.048, right=0.935, top=0.935, bottom=0.42)
    gs_bot = GridSpec(1, 2, figure=fig, wspace=0.22, left=0.055, right=0.955, top=0.33, bottom=0.075)

    u_gt = vz["u_gt64"][0]; act_gt = vz["act_gt64"][0]
    e_fno = np.abs(vz["u_fno64"][0] - u_gt)
    e_snf = np.abs(vz["u_snf64"][0] - u_gt)
    e_bb  = np.abs(vz["u_bb64"][0] - u_gt)
    e_hyb = np.abs(vz["u_hyb64"][0] - u_gt)
    vmax64 = max(float(np.percentile(e_fno, 99.5)), float(np.percentile(e_snf, 99.5)), 1e-4)

    ax = fig.add_subplot(gs_top[0, 0])
    im0 = ax.imshow(u_gt, origin="lower", cmap="viridis")
    ax.contour(act_gt, levels=[0.5], colors="white", linewidths=1.1)
    ax.set_anchor("NW"); style_img_box(ax)
    add_side_colorbar(fig, ax, im0, label="$u^*$")
    set_panel_title(fig, gs_top[0, 0], "a  64² Exact $u^*$")

    for col_i, (arr, tit) in enumerate([
        (e_fno, f"b  FNO-2D ({100*np.linalg.norm(e_fno)/np.linalg.norm(u_gt):.1f}%)"),
        (e_snf, f"c  ScaleNorm ({100*np.linalg.norm(e_snf)/np.linalg.norm(u_gt):.1f}%)"),
        (e_bb,  f"d  BB-IFT ({100*np.linalg.norm(e_bb)/np.linalg.norm(u_gt):.2f}%)"),
        (e_hyb, f"e  2-Lvl Hyb ({fmt_sci_tex(100*np.linalg.norm(e_hyb)/np.linalg.norm(u_gt), '%')})"),
    ], start=1):
        ax = fig.add_subplot(gs_top[0, col_i])
        im = ax.imshow(arr, origin="lower", cmap="magma", vmin=0.0, vmax=vmax64)
        ax.set_anchor("NW"); style_img_box(ax)
        if col_i == 4:
            add_side_colorbar(fig, ax, im, label="$|u-u^*|$")
        set_panel_title(fig, gs_top[0, col_i], tit, fontsize=9.4)

    u128_gt = vz["u_gt128"][0]; psi128 = vz["psi128"][0]
    e128_fno = np.abs(vz["u_fno128"][0] - u128_gt)
    e128_pg  = np.abs(vz["u_pg128"][0] - u128_gt)
    e128_hyb = np.abs(vz["u_hyb128"][0] - u128_gt)
    vmax128  = max(float(np.percentile(e128_fno, 99.5)), 1e-4)

    for col_i, (arr, cmap, vmin, vmax, tit, cbl) in enumerate([
        (psi128,   "coolwarm", None, None, "f  128² Obstacle $\\psi$", "$\\psi$"),
        (u128_gt,  "viridis",  None, None, "g  128² Exact $u^*$", "$u^*$"),
        (e128_fno, "magma", 0.0, vmax128, f"h  128² FNO ({100*np.linalg.norm(e128_fno)/np.linalg.norm(u128_gt):.1f}%)", None),
        (e128_pg,  "magma", 0.0, vmax128, f"i  128² Phys-G ({100*np.linalg.norm(e128_pg)/np.linalg.norm(u128_gt):.2f}%)", None),
        (e128_hyb, "magma", 0.0, vmax128, f"j  128² Hyb ({fmt_sci_tex(100*np.linalg.norm(e128_hyb)/np.linalg.norm(u128_gt), '%')})", "$|u-u^*|$"),
    ]):
        ax = fig.add_subplot(gs_top[1, col_i])
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_anchor("NW"); style_img_box(ax)
        if cbl is not None:
            add_side_colorbar(fig, ax, im, label=cbl)
        set_panel_title(fig, gs_top[1, col_i], tit, fontsize=9.4)

    # Row 3: Full n=200 Empirical Distributions INCLUDING Fair GroupNorm CNO & fp32-Warmup Transolver!
    models = [
        ("DeepONet",                        "DeepO.",   C_DON),
        ("U-Net",                           "U-Net",    C_UNET),
        ("FNO-2D",                          "FNO",      C_FNO),
        ("Transolver-2D (4.80M Matched)",   "Trans.",   C_TR),
        ("CNO-2D (4.83M GroupNorm)",        "CNO-GN",   C_CNO),
        ("ScaleNorm-FNO",                   "ScaleN.",  C_SNF),
        ("Soft-KKT-FNO",                    "Soft",     C_SOFT),
        ("Schur-KKT-NO (BlackBox-IFT)",     "BB-IFT",   C_BB),
        ("Schur-KKT-NO (Phys-Guided)",      "Phys-G",   C_OURS),
    ]
    fair_ds = np.load(RES / "ssot_fair_modern_per_sample.npz")
    rng = np.random.default_rng(42)
    for pi, (pref, fsp, ptitle) in enumerate([
        ("hard__", "ood_hard",  "k  $n=200$ OOD-Hard (3× Load + Rough)"),
        ("nh5x__", "ood_5x_nh", "l  $n=200$ 5× Non-Homogeneous"),
    ]):
        ax = fig.add_subplot(gs_bot[0, pi])
        data = [
            np.clip(ds[pref + m] if (pref + m) in ds.files else fair_ds[f"Obstacle__{fsp}__{m}"], 1e-3, 1e4)
            for m, _, _ in models
        ]
        pos = np.arange(len(models))
        bp = ax.boxplot(data, positions=pos, widths=0.52, patch_artist=True, showfliers=False,
                        medianprops=dict(color=C_DARK, lw=1.4), whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
        for patch, (_, _, col) in zip(bp["boxes"], models):
            patch.set_facecolor(col); patch.set_alpha(0.72); patch.set_edgecolor(C_DARK); patch.set_linewidth(0.7)
        for i_m, (arr, (_, _, col)) in enumerate(zip(data, models)):
            jit = rng.uniform(-0.15, 0.15, size=len(arr))
            ax.scatter(np.full_like(arr, i_m) + jit, arr, s=3.6, color=col, alpha=0.28, edgecolors="none", zorder=2)
        ax.set_yscale("log"); ax.set_ylim(0.15, 650)
        ax.set_xticks(pos); ax.set_xticklabels([sl for _, sl, _ in models], fontsize=8.4)
        ax.set_ylabel("Per-Sample Rel-$L_2(u)$ (%, log)")
        set_panel_title(fig, gs_bot[0, pi], ptitle, fontsize=10.2)
        ax.grid(axis="y", alpha=0.25, ls="--")

    save_si(fig, "SI_FigS1_Obstacle_Diagnostics")


# =============================================================================
# SI FIGURE S2: Perforated L-Shape + Genuine Mixed Stick–Slip 2D/3D Friction Diagnostics
# =============================================================================
def make_fig_s2():
    vl = np.load(RES / "ssot_lshape_viz.npz")
    v2 = np.load(RES / "ssot_fric_viz.npz")

    fig = plt.figure(figsize=(11.2, 6.0), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.05],
                  hspace=0.44, wspace=0.58, left=0.055, right=0.942, top=0.935, bottom=0.095)

    mask = vl["dom_mask"].astype(bool)
    idx = 1
    def masked(a): return np.ma.array(a.copy(), mask=~mask)
    u_gt  = vl["u_gt"][idx]
    e_fno = np.abs(vl["u_fno"][idx] - u_gt)
    e_sch = np.abs(vl["u_schur"][idx] - u_gt)
    e_hyb = np.abs(vl["u_hyb"][idx] - u_gt)
    vmax_l = max(float(np.percentile(e_fno[mask], 99.5)), 1e-4)
    cmap_v = plt.get_cmap("viridis").copy(); cmap_v.set_bad("#E2E8F0")
    cmap_m = plt.get_cmap("magma").copy();   cmap_m.set_bad("#E2E8F0")

    for ci, (arr, cm, vmin, vmax, tit, cbl) in enumerate([
        (masked(u_gt),  cmap_v, None, None, "a  L-Shape Exact $u^*$", "$u^*$"),
        (masked(e_fno), cmap_m, 0.0, vmax_l, f"b  FNO-2D ({100*np.linalg.norm(e_fno[mask])/np.linalg.norm(u_gt[mask]):.1f}%)", None),
        (masked(e_sch), cmap_m, 0.0, vmax_l, f"c  BB-IFT ({100*np.linalg.norm(e_sch[mask])/np.linalg.norm(u_gt[mask]):.1f}%)", None),
        (masked(e_hyb), cmap_m, 0.0, vmax_l, f"d  2-Lvl ({fmt_sci_tex(100*np.linalg.norm(e_hyb[mask])/np.linalg.norm(u_gt[mask]), '%')})", "$|u-u^*|$"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(arr, origin="lower", cmap=cm, vmin=vmin, vmax=vmax)
        if ci == 0:
            ax.contour(vl["act_gt"][idx], levels=[0.5], colors="white", linewidths=1.1)
        ax.set_anchor("NW"); style_img_box(ax)
        if cbl is not None:
            add_side_colorbar(fig, ax, im, label=cbl)
        set_panel_title(fig, gs[0, ci], tit)

    # Panel e: 2D Normal Traction (dynamic ylim so legend NEVER collides with y-axis or curve!)
    xs2 = v2["xs2"]
    ax = fig.add_subplot(gs[1, 0])
    ln_g = v2["lam2_gt"][0, :, 0]; ln_s = v2["lam2_schur"][0, :, 0]; ln_k = v2["lam2_soft"][0, :, 0]
    ax.plot(xs2, ln_g, color=C_DARK, lw=2.0, label="Exact FEM $\\lambda_n^*$")
    ax.plot(xs2, ln_s, color=C_OURS, lw=1.4, ls="--", marker="o", ms=2.4, markevery=2, label="Schur-KKT $\\hat{\\lambda}_n$")
    ax.plot(xs2, ln_k, color=C_SOFT, lw=1.3, ls="-.", label="Soft-KKT $\\hat{\\lambda}_n$")
    ax.axhline(0.0, color="#64748B", lw=0.7, ls=":")
    ymax_e = max(float(ln_g.max()), float(ln_k.max()), 1e-3) * 1.55
    ax.set_ylim(-0.04 * ymax_e, ymax_e)
    ax.set_xlabel("Contact Surface $x \\in [0,1]$")
    ax.set_ylabel("Normal Traction $\\lambda_n$")
    set_panel_title(fig, gs[1, 0], "e  2D Normal Traction $\\lambda_n$")
    ax.legend(frameon=False, fontsize=7.9, loc="upper right")
    ax.grid(alpha=0.25, ls="--")

    # Panel f: 2D Bulk Displacement Error
    ax = fig.add_subplot(gs[1, 1])
    u2_gt = np.linalg.norm(v2["u2_gt"][0], axis=-1)
    u2_ef = np.linalg.norm(v2["u2_fno"][0] - v2["u2_gt"][0], axis=-1)
    u2_es = np.linalg.norm(v2["u2_schur"][0] - v2["u2_gt"][0], axis=-1)
    comb = np.vstack([u2_ef, np.full((3, 49), np.nan), u2_es])
    cm_m = plt.get_cmap("magma").copy(); cm_m.set_bad("white")
    im = ax.imshow(comb, origin="lower", cmap=cm_m, aspect="equal")
    ax.text(2, 20, f"FNO-2D ({100*np.linalg.norm(u2_ef)/np.linalg.norm(u2_gt):.1f}%)", color="white", fontsize=8.4, fontweight="bold")
    ax.text(2, 48, f"Schur ({100*np.linalg.norm(u2_es)/np.linalg.norm(u2_gt):.2f}%)", color="white", fontsize=8.4, fontweight="bold")
    ax.set_anchor("NW"); style_img_box(ax)
    add_side_colorbar(fig, ax, im, label="$\\|\\mathbf{u}-\\mathbf{u}^*\\|_2$")
    set_panel_title(fig, gs[1, 1], "f  2D Bulk Error")

    # Panel g: Genuine 3D Mixed Free (gray) / Stick (blue) / Slip (orange) Map!
    ax = fig.add_subplot(gs[1, 2])
    best3 = 0; best3_sc = -1
    for cand in range(len(v2["st3_gt"])):
        sc_c = min(int((v2["st3_gt"][cand]==1).sum()), int((v2["st3_gt"][cand]==2).sum()))
        if sc_c > best3_sc:
            best3_sc = sc_c; best3 = cand
    st_gt = v2["st3_gt"][best3]; st_sc = v2["st3_schur"][best3]
    st_comb = np.hstack([st_gt, np.full((13, 1), np.nan), st_sc])
    cmap_st = matplotlib.colors.ListedColormap(["#E2E8F0", "#0284C7", "#F97316"])
    cmap_st.set_bad("white")
    ax.imshow(st_comb, origin="lower", cmap=cmap_st, vmin=0, vmax=2, interpolation="nearest")
    acc3 = 100.0 * float(np.mean(st_gt == st_sc))
    ax.set_ylim(-0.5, 14.8)
    ax.text(6,  14.4, "Exact FEM", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_DARK)
    ax.text(20, 14.4, f"Schur ({acc3:.1f}%)", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_OURS)
    handles = [Patch(fc="#E2E8F0", ec="#94A3B8", label="Free"),
               Patch(fc="#0284C7", label="Stick"),
               Patch(fc="#F97316", label="Slip")]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=7.8, handlelength=1.0, columnspacing=0.8)
    ax.set_anchor("W"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top","right","left","bottom"): ax.spines[sp].set_visible(False)
    set_panel_title(fig, gs[1, 2], "g  3D Mixed Free/Stick/Slip")

    # Panel h: 3D Lorentz Coulomb Cone Audit showing BOTH interior Stick & boundary Slip points!
    ax = fig.add_subplot(gs[1, 3])
    mu3 = float(v2["mu3"][best3])
    ln_gt = v2["lam3_gt"][best3, :, :, 0].ravel()
    lt_gt = np.linalg.norm(v2["lam3_gt"][best3, :, :, 1:], axis=-1).ravel()
    ln_sc = v2["lam3_schur"][best3, :, :, 0].ravel()
    lt_sc = np.linalg.norm(v2["lam3_schur"][best3, :, :, 1:], axis=-1).ravel()
    st_fl = st_gt.ravel()
    act = ln_gt > 1e-5
    stk = act & (st_fl == 1); slp = act & (st_fl == 2)
    ax.scatter(mu3 * ln_gt[stk], lt_gt[stk], s=26, facecolors="none", edgecolors="#0284C7", lw=1.1, label="FEM Stick")
    ax.scatter(mu3 * ln_gt[slp], lt_gt[slp], s=26, facecolors="none", edgecolors="#EA580C", lw=1.1, label="FEM Slip")
    ax.scatter(mu3 * ln_sc[act], lt_sc[act], s=11, color=C_OURS, alpha=0.85, label="3D Schur-KKT")
    mx = max(float(np.max(mu3 * ln_gt[act])), 1e-4) * 1.12
    ax.plot([0, mx], [0, mx], color=C_DARK, ls="--", lw=1.2, label="$\\|\\vec{\\lambda}_t\\|=\\mu\\lambda_n$")
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("Friction Limit $\\mu\\lambda_n$")
    ax.set_ylabel("Tangential $\\|\\vec{\\lambda}_t\\|_2$")
    set_panel_title(fig, gs[1, 3], "h  3D Lorentz Cone Audit")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25, ls="--")

    save_si(fig, "SI_FigS2_LShape_And_MixedFriction")


# =============================================================================
# SI FIGURE S3: Finite-Strain Neo-Hookean Gallery, Tractions & Fair n=100 Distributions
# =============================================================================
def make_fig_s3():
    vz = np.load(RES / "ssot_neohookean_viz.npz")
    ps = np.load(RES / "ssot_neohookean_per_sample.npz")

    fig = plt.figure(figsize=(11.2, 6.2), facecolor="white")
    gs_top = GridSpec(1, 4, figure=fig, wspace=0.72, left=0.055, right=0.972, top=0.935, bottom=0.60)
    gs_bot = GridSpec(1, 4, figure=fig, wspace=0.38, left=0.055, right=0.968, top=0.47, bottom=0.11)

    X, Y = vz["X"], vz["Y"]
    sample_ids = [0, 1, 3]
    vmax_u = max(float(np.linalg.norm(vz["u_gt"][si], axis=-1).max()) for si in sample_ids)
    pcm_last = None
    for ci, (si, lbl_p) in enumerate(zip(sample_ids, ["a  Case #1", "b  Deep Wedge", "c  Case #3"])):
        ax = fig.add_subplot(gs_top[0, ci])
        ug = vz["u_gt"][si]; ul = vz["u_lin"][si]; ut = vz["u_tan"][si]
        umag = np.linalg.norm(ug, axis=-1)
        pcm_last = ax.pcolormesh(X + ug[..., 0], Y + ug[..., 1], umag, shading="gouraud", cmap="viridis", vmin=0.0, vmax=vmax_u)
        ax.plot(X[-1, :] + ul[-1, :, 0], Y[-1, :] + ul[-1, :, 1], color="#F87171", ls="--", lw=1.5, label="Lin-FEM")
        ax.plot(X[-1, :] + ug[-1, :, 0], Y[-1, :] + ug[-1, :, 1], color="white", lw=1.7, label="Exact Neo-H.")
        ax.scatter(X[-1, ::2] + ut[-1, ::2, 0], Y[-1, ::2] + ut[-1, ::2, 1], s=14, fc="#FDE047", ec=C_DARK, lw=0.4, zorder=5, label="Tangent")
        e_lin = 100.0 * np.linalg.norm(ul - ug) / np.linalg.norm(ug)
        e_tan = 100.0 * np.linalg.norm(ut - ug) / np.linalg.norm(ug)
        ax.set_xlabel("Deformed $x + u_x$", fontsize=9.2)
        ax.set_ylim(-0.02, 0.78)
        ax.set_aspect("equal"); ax.set_anchor("W")
        if ci == 0:
            ax.set_ylabel("Deformed $y + u_y$", fontsize=9.2)
            leg = ax.legend(frameon=True, facecolor="#1E293B", framealpha=0.92, edgecolor="#334155",
                            fontsize=7.4, loc="upper center", ncol=2, columnspacing=0.6)
            for t in leg.get_texts(): t.set_color("white")
        if ci == 2:
            cb = add_side_colorbar(fig, ax, pcm_last, label=None, pad=0.004, width=0.009)
            cb.ax.set_title("$\\|\\mathbf{u}\\|_2$", fontsize=8.6, pad=4)
        set_panel_title(fig, gs_top[0, ci], f"{lbl_p} ({e_tan:.1f}% vs {e_lin:.1f}%)", fontsize=9.2)

    # Panel d: Surface Tractions (generous ylim so legend never hits y-axis!)
    ax = fig.add_subplot(gs_top[0, 3])
    xs = X[-1, :]
    ax.plot(xs, vz["lam_gt"][0, :, 0],  color=C_DARK, lw=1.9, label="Exact $\\lambda_n^*$")
    ax.plot(xs, vz["lam_tan"][0, :, 0], color=C_OURS, ls="--", lw=1.4, label="Tang. $\\hat{\\lambda}_n$")
    ax.plot(xs, vz["lam_hyb"][0, :, 0], color=C_HYB,  ls=":", marker=".", ms=3.0, label="Hyb. $\\lambda_n$")
    ax.plot(xs, vz["lam_gt"][0, :, 1],  color=C_SOFT, lw=1.7, label="Exact $\\lambda_t^*$")
    ax.plot(xs, vz["lam_tan"][0, :, 1], color=C_TEAL, ls="--", lw=1.2, label="Tang. $\\hat{\\lambda}_t$")
    ax.plot(xs, vz["lam_hyb"][0, :, 1], color=C_GRN,  ls=":", marker=".", ms=2.8, label="Hyb. $\\lambda_t$")
    ax.axhline(0, color="#94A3B8", lw=0.6)
    ax.set_ylim(-0.020, 0.095)
    ax.set_xlabel("Contact Surface $x$")
    ax.set_ylabel("Traction")
    set_panel_title(fig, gs_top[0, 3], "d  Surface Tractions")
    ax.legend(frameon=False, fontsize=7.4, ncol=2, loc="upper right", columnspacing=0.6)
    ax.grid(alpha=0.25, ls="--")

    # Row 2: Full n=100 Per-Sample Distributions (with FAIR Wave 1 fp32-Warmup Transolver & GroupNorm CNO + 5.96M Lin-Schur!)
    mlist = [
        ("FNO-2D",                           "FNO",    C_FNO),
        ("Transolver-2D (5.93M Matched)",    "Trans.", C_TR),
        ("CNO-2D (5.93M GroupNorm)",         "CNO-GN", C_CNO),
        ("ScaleNorm-FNO",                    "ScaleN.",C_SNF),
        ("Soft-KKT-FNO",                     "Soft",   C_SOFT),
        ("Linear Schur-KKT (5.96M Matched)", "Lin-S.", C_BB),
        ("Tangent-Schur-KKT-NO (Ours)",      "Tang.",  C_OURS),
    ]
    rng = np.random.default_rng(7)
    for si, (sp, stit) in enumerate([
        ("id__",          "e  ID (13–21%, $n=100$)"),
        ("ood_deep_nh__", "f  30% Deep Strain"),
        ("ood_mu__",      "g  Unseen $\\mu\\in\\{0,0.65\\}$"),
        ("ood_hard__",    "h  OOD-Hard ($\\mu=0.50$)"),
    ]):
        ax = fig.add_subplot(gs_bot[0, si])
        data = [np.clip(ps[sp + m], 0.2, 500) for m, _, _ in mlist]
        pos = np.arange(len(mlist))
        bp = ax.boxplot(data, positions=pos, widths=0.52, patch_artist=True, showfliers=False,
                        medianprops=dict(color=C_DARK, lw=1.3), whiskerprops=dict(lw=0.85))
        for patch, (_, _, col) in zip(bp["boxes"], mlist):
            patch.set_facecolor(col); patch.set_alpha(0.72); patch.set_edgecolor(C_DARK); patch.set_lw(0.7)
        for im_, (arr, (_, _, col)) in enumerate(zip(data, mlist)):
            ax.scatter(np.full_like(arr, im_) + rng.uniform(-0.14, 0.14, len(arr)), arr, s=3.6, color=col, alpha=0.28, edgecolors="none")
        ax.set_yscale("log"); ax.set_ylim(0.5, 280)
        ax.set_xticks(pos); ax.set_xticklabels([sl for _, sl, _ in mlist], fontsize=7.9, rotation=26, ha="right")
        if si == 0: ax.set_ylabel("Per-Sample Rel-$L_2(\\mathbf{u})$ (%, log)")
        set_panel_title(fig, gs_bot[0, si], stit)
        ax.grid(axis="y", alpha=0.25, ls="--")

    save_si(fig, "SI_FigS3_NeoHookean_Diagnostics")


# =============================================================================
# SI FIGURE S4: Reynolds Gallery + Single-Pass 3D Ladder (ALL 4 Solvers incl. FMG-VI!)
# =============================================================================
def make_fig_s4():
    v3 = np.load(RES / "ssot_reynolds_viz.npz")
    vc = np.load(RES / "ssot_3d_126k_viz.npz")
    dc = pd.read_csv(RES / "ssot_3d_scaling_all_grids.csv")

    fig = plt.figure(figsize=(11.2, 5.8), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.0],
                  hspace=0.44, wspace=0.62, left=0.048, right=0.945, top=0.935, bottom=0.11)

    idx = 1
    h_f = v3["h"][idx]; p_gt = v3["p_gt"][idx]; cav = v3["cav_gt"][idx]
    e_fno = np.abs(v3["p_fno"][idx] - p_gt)
    e_sch = np.abs(v3["p_schur"][idx] - p_gt)
    vmax_p = max(float(np.percentile(e_fno, 99.5)), 1e-4)

    for ci, (arr, cm, vmin, vmax, tit, cbl) in enumerate([
        (h_f,   "cividis", None, None,   "a  Film Thickness $h$", "$h$"),
        (p_gt,  "turbo",   0.0,  None,   "b  Exact $p^*$ ($p=0$)", "$p^*$"),
        (e_fno, "magma",   0.0,  vmax_p, f"c  FNO ({100*np.linalg.norm(e_fno)/np.linalg.norm(p_gt):.1f}%)", None),
        (e_sch, "magma",   0.0,  vmax_p, f"d  Schur ({100*np.linalg.norm(e_sch)/np.linalg.norm(p_gt):.1f}%)", "$|p-p^*|$"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(arr, origin="lower", cmap=cm, vmin=vmin, vmax=vmax)
        ax.set_anchor("NW")
        if ci == 1: ax.contour(cav, levels=[0.5], colors="white", linewidths=1.1)
        set_panel_title(fig, gs[0, ci], tit)
        style_img_box(ax)
        if cbl is not None: add_side_colorbar(fig, ax, im, label=cbl)

    for ci, (arr, cm, tit, cbl, ov) in enumerate([
        (vc["E_top"],        "plasma",  "e  126k Modulus $E$", "$E$", False),
        (vc["uz_top"],       "viridis", "f  126k Indentation $u_z$", "$u_z$", True),
        (vc["lam_n"] * 1e4,  "inferno", "g  126k Traction $\\lambda_n$", "$\\lambda_n\\,(\\times 10^{-4})$", True),
    ]):
        ax = fig.add_subplot(gs[1, ci])
        im = ax.imshow(arr, origin="lower", cmap=cm)
        ax.set_anchor("NW")
        if ov: ax.contour(vc["act"], levels=[0.5], colors="#FDE047", linewidths=1.0)
        set_panel_title(fig, gs[1, ci], tit)
        style_img_box(ax)
        cb = add_side_colorbar(fig, ax, im, label=None if ci==2 else cbl)
        if ci == 2: cb.ax.set_title("$\\lambda_n\\,(\\times 10^{-4})$", fontsize=7.6, pad=4)

    # Panel h: Single-Pass ALL 4 SOLVERS (Cold GMG, FMG-VI GMG, Single-Jump, Multilevel) — fixes hidden FMG-Warm bug!
    ax = fig.add_subplot(gs[1, 3])
    dc_std = dc[dc["regime"]=="standard"]
    grids = ["3.5k (13×13×7)", "24k (25×25×13)", "126k (41×41×25)", "180k (49×49×25)",
             "418k (65×65×33)", "1.38M (97×97×49)", "126k-Cavity (41×41×25)"]
    glbls = ["3.5k", "24k", "126k", "180k", "418k", "1.38M", "126k\nCav."]
    x = np.arange(len(grids)); w = 0.20
    for off, pat, lbl, col in [
        (-1.5*w, "Cold",        "Opt-GMG (Cold)",      C_FNO),
        (-0.5*w, "FMG-Warm",    "Opt-GMG (FMG-VI)",    C_TR),
        (+0.5*w, "Single-Jump", "Single-Jump (Abl.)",  C_SNF),
        (+1.5*w, "Multilevel",  "Multilevel (Ours)",   C_OURS),
    ]:
        tms = [float(dc_std[(dc_std["grid"]==g)&(dc_std["model"].str.contains(pat))]["gpu_ms_mean"].iloc[0]) for g in grids]
        sds = [float(dc_std[(dc_std["grid"]==g)&(dc_std["model"].str.contains(pat))]["gpu_ms_sd"].iloc[0])   for g in grids]
        ax.bar(x + off, tms, w, yerr=sds, capsize=1.2, error_kw={"lw": 0.5}, color=col, alpha=0.90, label=lbl)
    ax.axvline(5.5, color="#94A3B8", ls="--", lw=0.85, alpha=0.85)
    ax.set_yscale("log"); ax.set_ylim(20, 90000)
    ax.set_xticks(x); ax.set_xticklabels(glbls, fontsize=7.6, rotation=28, ha="right")
    ax.set_ylabel("Time (ms, log)")
    set_panel_title(fig, gs[1, 3], "h  3D Time to 1.38M (All 4)")
    ax.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=1)
    ax.grid(axis="y", alpha=0.25, ls="--")

    save_si(fig, "SI_FigS4_Reynolds_And_3D_Ladder")


# =============================================================================
# SI FIGURE S5: 1-Solve IFT Inverse Material ID, Mixed Stick–Slip Die Opt & 1.38M / 100:1 Contrast
# =============================================================================
def make_fig_s5():
    df_inv = pd.read_csv(RES / "ssot_ift_inverse_id.csv")
    df_die = pd.read_csv(RES / "ssot_fric_die_opt_mixed.csv")
    df_3d  = pd.read_csv(RES / "ssot_3d_scaling_all_grids.csv")
    vz_inv = np.load(RES / "ssot_ift_inverse_viz.npz")
    vz_fr  = np.load(RES / "ssot_fric_viz.npz")
    vz_13  = np.load(RES / "ssot_3d_1380k_viz.npz")

    fig = plt.figure(figsize=(11.2, 6.0), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.0],
                  hspace=0.46, wspace=0.62, left=0.055, right=0.968, top=0.935, bottom=0.095)

    # Row 1 (a-c): Inverse Heterogeneous Material Recovery (2% noise, OOD-Hard probes)
    a_gt   = vz_inv["a_true"][0]
    a_ift  = vz_inv["a_rec_2pct_ift"][0]
    a_spsa = vz_inv["a_rec_2pct_spsa"][0]
    vmin_a = float(min(a_gt.min(), a_ift.min())); vmax_a = float(max(a_gt.max(), a_ift.max()))
    e_ift  = 100.0 * np.linalg.norm(a_ift - a_gt) / np.linalg.norm(a_gt)
    e_spsa = 100.0 * np.linalg.norm(a_spsa - a_gt) / np.linalg.norm(a_gt)
    for ci, (arr, tit, show_cb) in enumerate([
        (a_gt,   "a  True Field $a^*(x,y)$", False),
        (a_ift,  f"b  1-Solve IFT ({e_ift:.1f}%)", False),
        (a_spsa, f"c  SPSA ({e_spsa:.1f}%)", True),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        im = ax.imshow(arr, origin="lower", cmap="plasma", vmin=vmin_a, vmax=vmax_a)
        ax.set_anchor("NW"); style_img_box(ax)
        if show_cb:
            cb = add_side_colorbar(fig, ax, im, label=None)
            cb.ax.set_title("$a$", fontsize=8.8, pad=4)
        set_panel_title(fig, gs[0, ci], tit)

    # Panel d: Quantitative Inverse Material ID (generous ylim=22000 so tall bars NEVER enter legend!)
    ax = fig.add_subplot(gs[0, 3])
    conds = [("ID_Probes", 0.0, "ID\n0%"), ("ID_Probes", 2.0, "ID\n2%"),
             ("OOD_Hard_Probes", 0.0, "OOD\n0%"), ("OOD_Hard_Probes", 2.0, "OOD\n2%")]
    mods = [
        ("FNO-2D (Grad)",                  "FNO (Grad)",  C_FNO),
        ("Soft-KKT-FNO (Grad)",            "Soft (Grad)", C_SOFT),
        ("Schur-KKT-NO (Zero-Order SPSA)", "SPSA",        C_SNF),
        ("Schur-KKT-NO (1-Solve IFT)",     "1-Solve IFT", C_OURS),
    ]
    x = np.arange(len(conds)); w = 0.19
    for im_, (mn, ml, col) in enumerate(mods):
        vals = [float(df_inv[(df_inv["probe_regime"]==pr)&(df_inv["noise_pct"]==np_)&(df_inv["model"]==mn)]["a_rel_l2_mean"].iloc[0]) for pr, np_, _ in conds]
        sds  = [float(df_inv[(df_inv["probe_regime"]==pr)&(df_inv["noise_pct"]==np_)&(df_inv["model"]==mn)]["a_rel_l2_sd"].iloc[0]) for pr, np_, _ in conds]
        lo = np.minimum(sds, np.asarray(vals) * 0.6)
        bars = ax.bar(x + (im_ - 1.5)*w, vals, w, yerr=[lo, sds], capsize=1.2, error_kw={"lw": 0.5}, label=ml, color=col, edgecolor="white")
        if im_ == 3:
            for b, v, sd in zip(bars, vals, sds):
                ax.text(b.get_x() + b.get_width()*0.55, (v + sd)*1.28, f"{v:.1f}%", ha="left", va="bottom",
                        fontsize=7.7, fontweight="bold", color=C_OURS,
                        bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.95))
    ax.set_yscale("log"); ax.set_ylim(1.2, 24000); ax.set_xlim(-0.48, 4.10)
    ax.set_xticks(x); ax.set_xticklabels([c[2] for c in conds], fontsize=8.4)
    ax.set_ylabel("Field $a$ Err. (%, log)")
    set_panel_title(fig, gs[0, 3], "d  Inverse Field Recovery ($n=20$)", fontsize=9.2)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2, columnspacing=0.6)
    ax.grid(axis="y", alpha=0.25, ls="--")

    # Panel e: Genuine Mixed Stick-Slip Die Optimization (100% programmatic from ssot_fric_viz.npz — ZERO hardcoding!)
    ax = fig.add_subplot(gs[1, 0])
    xs2 = vz_fr["die_xs2"]
    ln0, ln1 = vz_fr["die_ln_init_gt"], vz_fr["die_ln_opt_gt"]
    lt0, lt1 = np.abs(vz_fr["die_lt_init_gt"]), np.abs(vz_fr["die_lt_opt_gt"])
    ln_dr = float(vz_fr["die_ln_drop0"]); lt_dr = float(vz_fr["die_lt_drop0"])
    ld_er = float(vz_fr["die_load_err0"]); kkt0 = float(vz_fr["die_kkt0"])
    ax.plot(xs2, ln0, color=C_RED,  ls="--", lw=1.6, label="Init. $\\lambda_n^*$")
    ax.plot(xs2, ln1, color=C_OURS, lw=1.9, label="Opt. $\\lambda_n^*$")
    ax.plot(xs2, lt0, color=C_SOFT, ls=":",  lw=1.4, label="Init. $|\\lambda_t^*|$")
    ax.plot(xs2, lt1, color=C_HYB,  ls="-.", lw=1.4, label="Opt. $|\\lambda_t^*|$")
    ax.fill_between(xs2, 0, ln1, color=C_TEAL, alpha=0.14)
    ymx_d = max(float(ln0.max()), float(ln1.max()), 1e-3) * 1.98
    ax.set_ylim(-0.04 * ymx_d, ymx_d)
    s_ln = f"{-ln_dr:+.1f}%".replace("-", "\u2212")
    s_lt = f"{-lt_dr:+.1f}%".replace("-", "\u2212")
    ax.text(0.50, 0.97, f"Peak $\\lambda_n$: {s_ln} | $|\\lambda_t|$: {s_lt}\nLoad Err {ld_er:.2f}% | KKT {fmt_sci_tex(kkt0)}",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_OURS,
            bbox=dict(boxstyle="round,pad=0.12", fc="#E6F4F1", ec=C_OURS, lw=0.55))
    ax.set_xlabel("Surface $x \\in [0, 1]$")
    ax.set_ylabel("Exact FEM Traction")
    set_panel_title(fig, gs[1, 0], "e  Mixed Die Opt. ($\\mu=0.50$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
              fontsize=7.2, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 0.80), columnspacing=0.6)
    ax.grid(alpha=0.25, ls="--")

    # Panel f: Per-Case (n=10) Peak Normal Drop (1-Solve IFT vs SPSA)
    ax = fig.add_subplot(gs[1, 1])
    sub_ift = df_die[df_die["method"].str.contains("IFT")].sort_values("case_idx")
    sub_sp  = df_die[df_die["method"].str.contains("SPSA")].sort_values("case_idx")
    xc = np.arange(1, len(sub_ift) + 1)
    ax.bar(xc - 0.18, sub_sp["peak_ln_reduction_pct"],  0.35, color=C_SNF, edgecolor="white",
           label=f"SPSA ({sub_sp['peak_ln_reduction_pct'].mean():.1f}±{sub_sp['peak_ln_reduction_pct'].std():.1f}%)")
    ax.bar(xc + 0.18, sub_ift["peak_ln_reduction_pct"], 0.35, color=C_OURS, edgecolor="white",
           label=f"1-Solve IFT ({sub_ift['peak_ln_reduction_pct'].mean():.1f}±{sub_ift['peak_ln_reduction_pct'].std():.1f}%)")
    ymax_f = max(float(sub_ift["peak_ln_reduction_pct"].max()), float(sub_sp["peak_ln_reduction_pct"].max()), 20.0) * 1.42
    ax.set_xticks(xc); ax.set_ylim(0, ymax_f)
    ax.set_xlabel("Mixed Instance ($n=10$)")
    ax.set_ylabel("Peak $\\lambda_n$ Drop (%)")
    set_panel_title(fig, gs[1, 1], "f  Peak Stress Reduction")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(axis="y", alpha=0.25, ls="--")

    # Panel g: Fair Dual-Supervised Parity Across ALL 4 Tier-2 Suites (OOD-Hard / OOD-Tex)
    ax = fig.add_subplot(gs[1, 2])
    df_fr2 = pd.read_csv(RES / "ssot_fric_2d_3seeds.csv")
    df_fr3 = pd.read_csv(RES / "ssot_fric_3d_3seeds.csv")
    df_nh  = pd.read_csv(RES / "ssot_neohookean_3seeds.csv")
    df_rey = pd.read_csv(RES / "ssot_reynolds_3seeds.csv")
    df_dp  = pd.read_csv(RES / "ssot_fric_dual_parity_3seeds.csv")
    df_ndp = pd.read_csv(RES / "ssot_nh_dual_parity_3seeds.csv")
    df_rdp = pd.read_csv(RES / "ssot_reynolds_dual_parity_3seeds.csv")
    dp_cats = ["2D Fric.\n($u$ %)", "3D Fric.\n($u$ %)", "Neo-Hook.\n($u$ %)", "Reynolds\n($p$ %)"]
    dp_f = [
        float(df_dp[(df_dp["dim"]=="2D")&(df_dp["split"]=="ood_hard")&(df_dp["model"].str.contains("FNO-2D"))]["u_rel_l2_pct"].mean()),
        float(df_dp[(df_dp["dim"]=="3D")&(df_dp["split"]=="ood_hard")&(df_dp["model"].str.contains("FNO-3D"))]["u_rel_l2_pct"].mean()),
        float(df_ndp[(df_ndp["split"]=="ood_hard")&(df_ndp["model"].str.contains("FNO-2D"))]["u_rel_l2_pct"].mean()),
        float(df_rdp[(df_rdp["split"]=="ood_tex")&(df_rdp["model"].str.contains("FNO-2D"))]["p_rel_l2_pct"].mean()),
    ]
    dp_u = [
        float(df_dp[(df_dp["dim"]=="2D")&(df_dp["split"]=="ood_hard")&(df_dp["model"].str.contains("U-Net"))]["u_rel_l2_pct"].mean()),
        float(df_dp[(df_dp["dim"]=="3D")&(df_dp["split"]=="ood_hard")&(df_dp["model"].str.contains("3D-UNet"))]["u_rel_l2_pct"].mean()),
        float(df_ndp[(df_ndp["split"]=="ood_hard")&(df_ndp["model"].str.contains("CNO-2D"))]["u_rel_l2_pct"].mean()),
        float(df_rdp[(df_rdp["split"]=="ood_tex")&(df_rdp["model"].str.contains("U-Net"))]["p_rel_l2_pct"].mean()),
    ]
    dp_o = [
        float(df_fr2[(df_fr2["split"]=="ood_hard")&(df_fr2["model"]=="Schur-KKT (Op-Guided)")]["u_rel_l2_pct"].mean()),
        float(df_fr3[(df_fr3["split"]=="ood_hard")&(df_fr3["model"]=="3D Schur-KKT (Op-Guided)")]["u_rel_l2_pct"].mean()),
        float(df_nh[(df_nh["split"]=="ood_hard")&(df_nh["model"]=="Tangent-Schur-KKT-NO (Ours)")]["u_rel_l2_pct"].mean()),
        float(df_rey[(df_rey["split"]=="ood_tex")&(df_rey["model"]=="Schur-KKT-NO (Phys-Guided)")]["p_rel_l2_pct"].mean()),
    ]
    xg = np.arange(4); wg = 0.25
    ax.bar(xg - wg, dp_f, wg, color=C_FNO,  label="FNO (Dual-Parity)")
    ax.bar(xg,      dp_u, wg, color=C_UNET, label="U-Net / CNO (Parity)")
    bo = ax.bar(xg + wg, dp_o, wg, color=C_OURS, label="Schur-KKT (Ours)")
    for b, v in zip(bo, dp_o):
        ax.text(b.get_x() + b.get_width()/2, v * 1.25, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=C_OURS)
    ax.set_yscale("log"); ax.set_ylim(2.0, 4500); ax.set_xlim(-0.55, 3.60)
    ax.set_xticks(xg); ax.set_xticklabels(dp_cats, fontsize=7.8)
    ax.set_ylabel("Rel-$L_2$ Err. (%, log)")
    set_panel_title(fig, gs[1, 2], "g  4-Suite Dual-Parity (OOD)")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.25, ls="--")

    # Panel h: 100:1 High-Contrast 180k Stress Test (incl. Nested FMG-GMG!)
    ax = fig.add_subplot(gs[1, 3])
    hc = df_3d[df_3d["regime"] == "high_contrast_100x"]
    h_mods = [
        ("Nested",     "Nested\nFMG",   "#0284C7"),
        ("FMG-Warm",   "FMG-VI\nGMG",   C_TR),
        ("Cold",       "Cold\nGMG",     C_FNO),
        ("Multilevel", "ML\nOurs",      C_OURS),
    ]
    xh = np.arange(len(h_mods))
    tms = [float(hc[hc["model"].str.contains(p)]["gpu_ms_mean"].iloc[0])  for p, _, _ in h_mods]
    sds = [float(hc[hc["model"].str.contains(p)]["gpu_ms_sd"].iloc[0])    for p, _, _ in h_mods]
    pcs = [float(hc[hc["model"].str.contains(p)]["pcg_per_pdas"].iloc[0]) for p, _, _ in h_mods]
    ymax_h = max(t + sd for t, sd in zip(tms, sds)) * 1.44
    bars = ax.bar(xh, tms, 0.52, yerr=sds, capsize=2.4, color=[c for _, _, c in h_mods], edgecolor="white")
    for b, t, sd, pc in zip(bars, tms, sds, pcs):
        ax.text(b.get_x() + b.get_width()/2, t + sd + 0.04 * ymax_h, f"{t:.0f}\n({pc:.0f}/st)",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK)
    ax.set_ylim(0, ymax_h); ax.set_xlim(-0.62, 3.62)
    ax.set_xticks(xh); ax.set_xticklabels([lb for _, lb, _ in h_mods], fontsize=8.0)
    ax.set_ylabel("Solve Time (ms)")
    set_panel_title(fig, gs[1, 3], "h  100:1 Contrast (180k)")
    ax.grid(axis="y", alpha=0.25, ls="--")

    save_si(fig, "SI_FigS5_IFT_Inverse_And_MillionDOF")


if __name__ == "__main__":
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()
    make_fig_s4()
    make_fig_s5()
    print("[ALL 5 PLAN-A SI FIGURES RENDERED CLEANLY]", flush=True)
