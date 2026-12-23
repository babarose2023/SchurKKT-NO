# Symmetric Neural Green–Schur Operators (Schur-KKT-NO)

Official companion repository for **"Symmetric Neural Green–Schur Operators for Differentiable and Certified Continuum Variational Inequalities"** (Jiang Zhang, Zihan Dong, and Ming Li; https://github.com/babarose2023/SchurKKT-NO). Note: large cached `.pt` datasets (`data/*.pt`) are omitted from Git tracking and regenerated automatically via `./reproduce_all.sh --full`.

## Overview

Schur-KKT-NO decouples medium- and deformation-state-dependent symmetric positive-definite (SPD) compliance learning from test-time loads, obstacles, and Coulomb friction projection across five continuum variational inequality (VI) suites:

1. **Heterogeneous 2D Obstacle VI & Perforated L-Shape**: Rough obstacles ($64^2$, zero-shot $32^2/128^2$) and a non-convex perforated L-shape with an excised circular void (zero analytical prior $\Phi_0$), benchmarked against fair capacity-matched GroupNorm anti-aliased `CNO-2D`, stabilized float32-warmup `Transolver-2D`, `FCG-NO`, and exact-adjoint coarse-VI FMG-warm GPU multigrid.
2. **Genuine Mixed Stick–Slip 2D & 3D Frictional Contact**: Calibrated holonomic Cattaneo–Mindlin mixed stick–slip benchmarks (46%–50% stick / 50%–54% slip on train & ID; 31%–75% stick / 25%–69% slip across OOD splits) with 2D/3D Alart–Curnier semismooth Newton SOCCP projection, Tier 1 strictly primal $u^*$-only black-box IFT vs. Tier 2 dual-parity $(u^*+\boldsymbol{\lambda}^*)$ `FNO`/`ScaleNorm-FNO`/`U-Net`/`3D-UNet` baselines, Anderson-accelerated certified hybrid defect correction, and gradient-based mixed stick–slip die profile optimization.
3. **Finite-Strain Compressible Neo-Hookean Frictional Contact**: 2D plane-strain total-Lagrangian Q4 contact ($>30\%$ compressive strain, small-sliding reference-normal gap) with Newton–Schur tangent compliance lifting conditioned on kinematic invariants $(\nabla\mathbf{u}, \ln J)$, 1:1 5.96M capacity-matched ablations, Tier 2 dual-parity $(u^*+\boldsymbol{\lambda}^*)$ `FNO`/`ScaleNorm-FNO`/`CNO` controls, four-grid $\mathcal{O}(N^2)$ Schur-complement VRAM scaling ($33\times 17$ to $97\times 49$), and full 100/100 5-stage homotopy-safeguarded certification under strict $10^{-9}$ tolerance vs. GPU batched Direct Cholesky-Schur and symmetric GPU Jacobi-Newton.
4. **Hydrodynamic Reynolds Cavitation VI**: Unwrapped finite rectangular pad bearings (Swift–Stieber complementarity VI) across smooth, $3\times$ speed, extreme eccentricity, and unseen chevron/dimple micro-grooves, including Tier 2 dual-parity $(p^*+\boldsymbol{\lambda}^*+\text{PDE})$ `FNO`/`ScaleNorm-FNO`/`U-Net` controls and single-pass 4-solver GPU hybrid timing.
5. **Large-Scale 3D Elastic Contact Scaling to 1,383,123 DOFs & True-Void 3D Cooled Aero-Dovetail Co-Design Flagship**: Single-pass scaling ladder from 3.5k to 1.38M DOFs ($390\times$ zero-shot extrapolation, $n=15$ at `418k`/`1.38M`, benchmarked against Nested FMG-GMG Coarse Chol + V-Cycle and GPU Direct Cholesky) with strict $\le 2.0\times$ per-level coarsening, pre-built mesh templates outside timing loops, 126k ersatz cavities, 100:1 composites, plus an industrial true-void (`19.1%` eliminated, zero ersatz) `145,677`-DOF (`49×49×25`, coarse `21×21×11`) 16-DOF coupled functionally-graded modulus $E(\mathbf{x})$ + crown-relief $\psi(\mathbf{x})$ 1-Solve 3D SOCCP IFT co-design flagship ($n=10$ measured cases, $\mu=0.45$: $-41.8\%$ peak nodal contact force, $28.27\text{ s}\to 2.10\text{ s}$ [$13.5\times$ measured pure opt. speedup], and $8.0\times$ projected amortized speedup at $Q=500$ via measured-cost model incl. offline training and shared fine-grid certification vs. same-order Exact Coarse Cholesky Analytical-Adjoint IFT).

## Repository Structure

```text
.
├── reproduce_all.sh        # One-command reproduction (fast artifact build or --full GPU waves)
├── data/                   # Cached PyTorch datasets (.pt) and seed-42 checkpoints
├── figures/                # 5 Main Figures + 5 SI Figures (300-DPI PNG + TrueType vector PDF)
│   └── assets/             # Conceptual workflow illustration base (Fig. 1a)
├── manuscript/             # Programmatically built Manuscript.tex/.pdf, Supplementary_Information.tex/.pdf & Submission_Checklists.md
├── results/                # Single frozen Single-Source-of-Truth (ssot_*.csv / ssot_*.npz) + SHA-256 manifest
└── src/                    # Self-contained solvers, SSOT benchmark waves, figure builders, manuscript & CI auditor
```

## Quick Reproduction

Ensure Python 3.10+, PyTorch (CUDA), SciPy, NumPy, Pandas, Matplotlib, and `tectonic` (or `pdflatex`) are installed, then run:

```bash
# Fast verification (~25s): regenerate all 10 figures, compile both PDFs, run CI audit
PYTHON_BIN=python3 TECTONIC_BIN=tectonic ./reproduce_all.sh

# Full SSOT GPU wave reproduction (re-runs Waves 1-7 on GPU, updates frozen results/, builds figures/PDFs, runs CI)
PYTHON_BIN=python3 TECTONIC_BIN=tectonic ./reproduce_all.sh --full
```

All outputs are audited automatically by `src/audit_manuscript_ci.py` to enforce zero hardcoded figures/tables, programmatic table bolding, repository hygiene (zero personal home paths, cache artifacts, or internal tags), strict LaTeX compilation, and full text–figure–CSV parity.
