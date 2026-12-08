#!/usr/bin/env python3
"""
Editorial Figure 1a & 1b Renderer (3D Workflow + 4-Row Visual Guarantee Strip)
==============================================================================
Composites the zero-text 3D isometric workflow illustration at exact 1:1 aspect ratio
with Illustrator-editable vector typography and LaTeX math (pdf.fonttype=42), paired
with a 4-row Nature-editorial visual mathematical guarantee strip driven 100% by SSOT data.
"""

from pathlib import Path
import numpy as np
from PIL import Image

ROOT  = Path(__file__).resolve().parents[1]
ASSET = ROOT / "figures/assets/fig1a_workflow_base.png"

C_OURS  = "#005F73"
C_HYB   = "#1D4ED8"
C_SOFT  = "#C2410C"
C_DARK  = "#0F172A"
C_SLATE = "#334155"
C_GRN   = "#15803D"


def draw_panel_a_workflow(ax):
    """Render 3D multi-physics workflow illustration with crisp collision-free vector math."""
    img = np.asarray(Image.open(ASSET).convert("RGB"))
    H, W = img.shape[:2]
    asp = W / H

    ax.imshow(img, extent=[0.0, asp, 0.0, 1.0], aspect="equal", interpolation="lanczos", zorder=1)
    ax.set_xlim(0.005, asp * 1.035)
    ax.set_ylim(-0.085, 1.075)
    ax.axis("off")

    def xy(u, v):
        return u * asp, v

    def stage_header(u, v, num, title, color, underline_w=0.28):
        x0, y0 = xy(u, v)
        ax.text(x0, y0, f"{num}  {title}", ha="center", va="bottom",
                fontsize=12.6, fontweight="bold", color=color, zorder=6)
        ax.plot([x0 - underline_w * asp / 2, x0 + underline_w * asp / 2],
                [y0 - 0.012, y0 - 0.012], color=color, lw=2.0, alpha=0.90, zorder=5)

    def math_pill(u, v, text, tc, ec, fc="#FFFFFF", fs=10.0, alpha=0.97):
        x0, y0 = xy(u, v)
        ax.text(x0, y0, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc,
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.18", fc=fc, ec=ec, lw=1.05, alpha=alpha),
                zorder=7)

    # STAGE 1: Five Continuum Mechanics Non-Smooth VI Suites
    stage_header(0.165, 1.012, "1.", "Non-Smooth Continuum VI Suites", C_DARK, underline_w=0.31)

    lbl_kw = dict(ha="center", va="top", fontsize=9.4, fontweight="bold", color=C_SLATE, linespacing=1.12, zorder=6)
    ax.text(*xy(0.086, 0.515), "Obstacle VI &\nPerforated L-Shape", **lbl_kw)
    ax.text(*xy(0.226, 0.515), "Mixed Stick–Slip &\n30% Neo-Hookean", **lbl_kw)
    ax.text(*xy(0.088, 0.168), "Reynolds Bearing\nCavitation VI", **lbl_kw)
    ax.text(*xy(0.220, 0.168), "1.38M-DOF 3D\nCavity Contact", **lbl_kw)

    ax.text(*xy(0.328, 0.545), "Medium\n$a, E, \\mathbf{u}^{(k)}$", ha="center", va="bottom",
            fontsize=9.4, fontweight="bold", color=C_SLATE, linespacing=1.10, zorder=6)

    # STAGE 2: Symmetric SPD Green-Schur & Newton-Schur Tangent Operator
    stage_header(0.515, 1.012, "2.", "SPD Green–Schur Bulk Operator", C_OURS, underline_w=0.35)
    math_pill(
        0.515, 0.946,
        "$\\hat{\\mathcal{G}}_\\theta = \\hat{\\Phi}_\\theta\\hat{\\Phi}_\\theta^\\top + \\mathrm{diag}(\\hat{\\mathbf{s}}_\\theta) \\succ 0$  "
        "($\\hat{\\mathbf{G}}_\\theta = \\mathbf{B}^\\top\\hat{\\mathcal{G}}_\\theta\\mathbf{B} \\succ 0$)",
        tc=C_OURS, ec="#5EEAD4", fc="#F0FDFA", fs=9.8
    )
    ax.text(*xy(0.515, 0.884),
            "Load-, Obstacle- & $\\mu$-Agnostic Bulk Compliance · Lifts to $(\\hat{\\mathbf{r}}_{\\mathrm{nl}},\\,\\hat{\\mathcal{G}}_{\\mathrm{tan}})$ for Finite Strain",
            ha="center", va="top", fontsize=9.0, style="italic", color=C_OURS, zorder=6)

    # BYPASS: Test-Time Loads, Obstacles & Friction (shifted cleanly right of Cavity label -> ZERO overlap!)
    ax.text(*xy(0.495, 0.125), "Test-Time Loads, Dies & Friction (Bypass Encoder)",
            ha="center", va="top", fontsize=10.0, fontweight="bold", color=C_SOFT, zorder=6)
    ax.text(*xy(0.495, 0.068),
            "Non-homog. 3×–5× loads · unseen dies & $\\mu\\in[0,0.65]$ · 30% strain",
            ha="center", va="top", fontsize=8.9, color="#7C2D12", zorder=6)
    ax.text(*xy(0.618, 0.295), "Direct\nBypass", ha="center", va="center", rotation=36,
            fontsize=9.2, fontweight="bold", color=C_SOFT, zorder=6)

    # STAGE 3: Differentiable GPU KKT & 3D Coulomb SOCCP Layer (isolates non-symmetric friction!)
    stage_header(0.855, 1.012, "3.", "GPU KKT & 3D Coulomb SOCCP", C_HYB, underline_w=0.31)
    math_pill(
        0.855, 0.946,
        "Woodbury-PDAS + IPM & 3D Alart–Curnier SSN",
        tc="#1E40AF", ec="#93C5FD", fc="#EFF6FF", fs=9.3
    )
    ax.text(*xy(0.734, 0.742), "$\\hat{\\mathcal{G}}_\\theta$", ha="center", va="bottom",
            fontsize=11.5, fontweight="bold", color=C_OURS, zorder=7)
    ax.text(*xy(0.922, 0.835), "$\\lambda_n \\geq 0$\n(Normal)", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_OURS, linespacing=1.12, zorder=7)
    ax.text(*xy(0.922, 0.675), "Coulomb Cone\n$\\|\\vec{\\lambda}_t\\|_2 \\leq \\mu\\lambda_n$", ha="left", va="center",
            fontsize=9.5, fontweight="bold", color=C_SOFT, linespacing=1.12, zorder=7)

    # Emerald curved IFT return arrow label
    math_pill(
        0.542, 0.515,
        "1-Solve Exact IFT ($\\mathcal{O}(1)$ RAM)\n$\\hat{\\lambda}_{\\mathrm{ift}} = \\hat{\\lambda}^* - \\mathbf{J}^{-1}\\mathbf{F}(\\hat{\\lambda}^*,\\theta)$ $\\Rightarrow$ Black-Box $u^*$ & Inverse Opt.",
        tc="#166534", ec="#86EFAC", fc="#F0FDF4", fs=8.9, alpha=0.97
    )

    # STAGE 4: Certified Multilevel Exact-Adjoint 3D V-Cycle (cleanly separated at right & larger readable font!)
    ax.text(*xy(0.835, 0.036), "4.  Certified Multilevel Exact-Adjoint 3D V-Cycle",
            ha="center", va="top", fontsize=10.6, fontweight="bold", color=C_GRN, zorder=6)
    ax.text(*xy(0.805, -0.022),
            "$\\mathbf{B}_\\ell = \\mathbf{W}_\\ell(2\\mathbf{I}-\\mathbf{A}_\\ell\\mathbf{W}_\\ell)+(\\mathbf{I}-\\mathbf{W}_\\ell\\mathbf{A}_\\ell)(\\mathbf{I}_{\\ell-1}^\\ell\\mathbf{B}_{\\ell-1}\\mathbf{I}_\\ell^{\\ell-1})(\\mathbf{I}-\\mathbf{A}_\\ell\\mathbf{W}_\\ell)\\succ 0$",
            ha="center", va="top", fontsize=9.8, fontweight="bold", color="#14532D", zorder=6)

    ax.text(*xy(0.710, 0.305), "Fine\n1.38M", ha="right", va="center", fontsize=9.4, fontweight="bold", color=C_GRN, zorder=6)
    ax.text(*xy(0.975, 0.305), "Certified\n1.38M", ha="left", va="center", fontsize=9.4, fontweight="bold", color=C_GRN, zorder=6)
    ax.text(*xy(0.842, 0.095), "Coarse 3.5k ($\\hat{\\mathcal{G}}_\\theta$)", ha="center", va="top",
            fontsize=9.4, fontweight="bold", color=C_OURS, zorder=6)
    ax.text(*xy(0.865, 0.488), "Warm-Start $+\\hat{\\mathcal{G}}_\\theta$", ha="left", va="center",
            fontsize=9.4, fontweight="bold", color=C_GRN, zorder=6)


def draw_panel_b_guarantees(ax, bm1_res_errs, ml_pcg_seq, sj_pcg_seq):
    """
    Nature-editorial 4-row visual mathematical guarantee strip driven 100% by SSOT arrays (ZERO hardcoding!).
    """
    from matplotlib.patches import Rectangle, FancyBboxPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ml_lo, ml_hi = float(ml_pcg_seq[0]), float(ml_pcg_seq[-1])
    sj_hi = float(sj_pcg_seq[-1])

    rows = [
        {
            "y0": 0.765, "h": 0.215,
            "col": C_OURS, "bg": "#F0FDFA", "tag": "T1",
            "title": "SPD Bulk Compliance & Well-Posedness",
            "eq": "$\\hat{\\mathcal{G}}_\\theta = \\hat{\\Phi}_\\theta\\hat{\\Phi}_\\theta^\\top\\!+\\!\\mathrm{diag}(\\hat{\\mathbf{s}}_\\theta) \\succ 0$",
            "sub": "Unique LCP & SPD Delassus ($\\mu < \\mu_{\\mathrm{KP}}$)",
        },
        {
            "y0": 0.515, "h": 0.215,
            "col": C_HYB, "bg": "#EFF6FF", "tag": "T2",
            "title": "Woodbury $\\mathcal{O}(nr^2\\!+\\!r^3)$, IPM & 1-Solve IFT",
            "eq": "$\\mathbf{M}_{\\mathcal{A}} = \\mathbf{I}_r + \\hat{\\Phi}_{\\mathcal{A}}^\\top\\mathbf{S}_{\\mathcal{A}}^{-1}\\hat{\\Phi}_{\\mathcal{A}} \\succeq \\mathbf{I}_r$",
            "sub": "SPD enables Mehrotra IPM & $\\mathcal{O}(1)$-RAM IFT",
        },
        {
            "y0": 0.265, "h": 0.215,
            "col": C_SOFT, "bg": "#FFF7ED", "tag": "T3",
            "title": "Conditional Energy Stability + Weyl Floor",
            "eq": "$\\|\\hat{u}^*\\!-\\!u^*\\|_{\\mathcal{G}^{-1}} \\leq \\frac{2\\varepsilon_{\\mathcal{G}}}{1-\\varepsilon_{\\mathcal{G}}}(\\|f\\|_\\mathcal{G}+\\|\\lambda^*\\|_\\mathcal{G})$",
            "sub": "Rank-$r$ truncation motivates V-cycle smoother",
        },
        {
            "y0": 0.015, "h": 0.215,
            "col": C_GRN, "bg": "#F0FDF4", "tag": "T4",
            "title": "Exact-Adjoint SPD Multilevel V-Cycle",
            "eq": "$\\mathbf{I}_\\ell^{\\ell-1} = (\\mathbf{I}_{\\ell-1}^\\ell)^\\top,\\; h_{\\ell-1}/h_\\ell \\leq 2,\\; \\mathbf{B}_0 \\succ 0$",
            "sub": f"Bounded-contrast $\\mathcal{{O}}(1)$ ({ml_lo:.1f}$\\to${ml_hi:.1f} PCG/st)",
        },
    ]

    for idx, r in enumerate(rows):
        y0, h, col, bg = r["y0"], r["h"], r["col"], r["bg"]
        ax.add_patch(Rectangle((0.0, y0), 1.0, h, facecolor=bg, edgecolor="none", alpha=0.72, zorder=1))
        ax.add_patch(Rectangle((0.0, y0), 0.014, h, facecolor=col, edgecolor="none", zorder=3))
        if idx > 0:
            ax.plot([0.0, 1.0], [y0 + h + 0.017, y0 + h + 0.017], color="#E2E8F0", lw=0.8, zorder=2)

        gx0, gx1 = 0.036, 0.224
        gy0, gy1 = y0 + 0.028, y0 + h - 0.028
        gw, gh = gx1 - gx0, gy1 - gy0

        ax.add_patch(FancyBboxPatch((gx0 - 0.008, gy0 - 0.010), gw + 0.016, gh + 0.020,
                                    boxstyle="round,pad=0.004,rounding_size=0.010",
                                    facecolor="white", edgecolor="#CBD5E1", lw=0.65, zorder=2))

        if r["tag"] == "T1":
            mat = np.array([[1.0, 0.58, 0.30, 0.14],
                            [0.58, 0.92, 0.54, 0.26],
                            [0.30, 0.54, 0.88, 0.52],
                            [0.14, 0.26, 0.52, 0.96]])
            cw, ch = (gw * 0.56) / 4.0, gh / 4.0
            for ii in range(4):
                for jj in range(4):
                    v = mat[ii, jj]
                    rgba = (1.0 - 0.85 * v, 1.0 - 0.38 * v, 1.0 - 0.32 * v)
                    ax.add_patch(Rectangle((gx0 + jj * cw, gy1 - (ii + 1) * ch), cw * 0.92, ch * 0.92,
                                           facecolor=rgba, edgecolor="none", zorder=4))
            ex0 = gx0 + gw * 0.64
            ew = (gw * 0.34) / 4.0
            for kk, ev in enumerate([0.96, 0.68, 0.44, 0.26]):
                ax.add_patch(Rectangle((ex0 + kk * ew, gy0 + 0.008), ew * 0.72, ev * (gh - 0.016),
                                       facecolor=col, alpha=0.88, zorder=4))
            ax.plot([ex0 - 0.004, gx1], [gy0 + 0.008, gy0 + 0.008], color="#64748B", lw=0.7, zorder=5)

        elif r["tag"] == "T2":
            xs = np.linspace(0.0, 1.0, 20)
            y_cub = gy0 + 0.010 + (gh - 0.022) * (xs ** 2.4)
            y_lin = gy0 + 0.010 + (gh - 0.022) * (0.30 * xs)
            ax.plot(gx0 + xs * gw, y_cub, color="#DC2626", ls="--", lw=1.35, alpha=0.80, zorder=4)
            ax.plot(gx0 + xs * gw, y_lin, color=col, lw=1.9, zorder=5)
            ax.scatter([gx1 - 0.008], [y_lin[-1]], color=col, s=16, zorder=6)
            # Cleanly separated top-left vs bottom-right -> ZERO overlap with curve!
            ax.text(gx0 + gw * 0.05, gy1 - 0.002, "$\\mathcal{O}(n^3)$", fontsize=8.4, color="#DC2626", ha="left", va="top", zorder=6)
            ax.text(gx1 - 0.002, gy0 + 0.002, "$\\mathcal{O}(nr^2)$", fontsize=8.2, fontweight="bold", color=col, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.92), zorder=7)
            ax.plot([gx0, gx1], [gy0 + 0.004, gy0 + 0.004], color="#94A3B8", lw=0.6, zorder=3)
            ax.plot([gx0, gx0], [gy0 + 0.004, gy1], color="#94A3B8", lw=0.6, zorder=3)

        elif r["tag"] == "T3":
            xs = np.array([0.14, 0.50, 0.86])
            yb = gy0 + gh * 0.68
            ax.fill_between(gx0 + np.array([0.04, 0.96]) * gw, gy0 + 0.006, yb, color="#FED7AA", alpha=0.50, zorder=3)
            ax.plot(gx0 + np.array([0.04, 0.96]) * gw, [yb, yb], color=col, ls="--", lw=1.25, zorder=4)
            vmax_t3 = max(max(bm1_res_errs) * 1.35, 3.8)
            emp = [gy0 + gh * (0.08 + 0.56 * (v / vmax_t3)) for v in bm1_res_errs]
            ax.plot(gx0 + xs * gw, emp, color=C_DARK, marker="o", ms=3.5, lw=1.4, zorder=5)
            ax.text(gx0 + gw * 0.50, yb + 0.008, "$32^2\\!\\to\\!128^2$",
                    fontsize=7.6, fontweight="bold", color=col, ha="center", va="bottom", zorder=6)
            ax.text(gx0 + xs[2] * gw, emp[2] + 0.014, f"{bm1_res_errs[2]:.1f}%", fontsize=7.6, color=C_DARK, ha="center", va="bottom", zorder=6)
            ax.plot([gx0, gx1], [gy0 + 0.004, gy0 + 0.004], color="#94A3B8", lw=0.6, zorder=3)

        elif r["tag"] == "T4":
            npts = len(ml_pcg_seq)
            xs = np.linspace(0.08, 0.92, npts)
            vmax_p = max(sj_hi * 1.18, 115.0)
            y_ml = [gy0 + gh * (0.12 + 0.78 * (v / vmax_p)) for v in ml_pcg_seq]
            y_sj = [gy0 + gh * (0.12 + 0.78 * (v / vmax_p)) for v in sj_pcg_seq]
            ax.plot(gx0 + xs * gw, y_sj, color="#D97706", ls=":", marker="^", ms=3.0, lw=1.35, zorder=4)
            ax.plot(gx0 + xs * gw, y_ml, color=col, marker="s", ms=3.0, lw=1.8, zorder=5)
            # Top-left for 2-Lvl label, bottom-right below line for ML label -> ZERO overlap!
            ax.text(gx0 + gw * 0.05, gy1 - 0.002, f"2-Lvl: {sj_hi:.0f}", fontsize=8.1, color="#B45309", ha="left", va="top", zorder=6)
            ax.text(gx1 - 0.002, gy0 - 0.002, f"ML: {ml_hi:.1f}", fontsize=8.2, fontweight="bold", color=col, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.94), zorder=7)
            ax.plot([gx0, gx1], [gy0 + 0.004, gy0 + 0.004], color="#94A3B8", lw=0.6, zorder=3)

        tx = 0.246
        ax.text(tx, y0 + h - 0.018, f"{r['tag']}  {r['title']}",
                ha="left", va="top", fontsize=9.6, fontweight="bold", color=col, zorder=5)
        ax.text(tx, y0 + h * 0.47, r["eq"],
                ha="left", va="center", fontsize=8.8, color=C_DARK, zorder=5)
        ax.text(tx, y0 + 0.016, r["sub"],
                ha="left", va="bottom", fontsize=8.5, color=C_SLATE, zorder=5)
