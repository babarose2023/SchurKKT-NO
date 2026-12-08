#!/usr/bin/env bash
# =============================================================================
# One-Command Reproducibility Pipeline for Schur-KKT-NO (Double-Blind Clean)
# =============================================================================
# Modes:
#   ./reproduce_all.sh          # Fast mode (~25s): rebuild all 10 figures, compile
#                               # Manuscript.pdf + Supplementary_Information.pdf,
#                               # and run the full automated pre-submission CI audit.
#   ./reproduce_all.sh --full   # Full mode: re-run SSOT GPU Waves 1-4 and 6-7 (fair modern
#                               # baselines, mixed stick-slip 2D/3D friction + die opt,
#                               # dual-parity (u*+lam*) baselines across 4 Tier-2 suites, true unrolled
#                               # vs 1-solve IFT + 128^2 VRAM + Direct Cholesky + full 100/100 NH
#                               # hybrid + 2D FMG-VI, single-pass <=2x 3D scaling to 1.38M
#                               # DOFs vs Nested FMG-GMG (Coarse Chol + V-Cycle), and True-Void 3D
#                               # Cooled Dovetail coupled E(x)+crown co-design flagship), re-freeze
#                               # results/ & 112-test Wilcoxon audit (Wave 5), render all 10 figures,
#                               # compile both PDFs strictly, and pass CI.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${1:-}" == "--full" ]]; then
    echo "[1/10] Running SSOT Wave 1: Fair capacity-matched GroupNorm CNO & fp32-warmup Transolver..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_1_fair_baselines.py"

    echo "[2/10] Running SSOT Wave 2: Genuine mixed stick-slip 2D/3D friction, hybrid & die optimization..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_2_mixed_stick_slip_friction.py"

    echo "[3/10] Running SSOT Wave 3: True full-graph unrolled vs 1-solve IFT, 128^2 VRAM, Direct Chol & 100/100 NH..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_3_ift_and_nh100.py"

    echo "[4/10] Running SSOT Wave 4: Single-pass <=2x 3D scaling (3.5k -> 1.38M vs Nested FMG-GMG + Cavity + 100:1)..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_4_3d_scaling_ssot.py"

    echo "[5/10] Running SSOT Wave 6: Dual-parity (u*+lam*) 4-suite baselines..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_6_dual_parity_baselines.py"

    echo "[6/10] Running SSOT Wave 7: True-void 145,677-DOF 3D Cooled Dovetail coupled co-design IFT flagship..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_7_3d_dovetail_flagship.py"

    echo "[7/10] Running SSOT Wave 5: Consolidating frozen SSOT results & 112-test Holm-Bonferroni Wilcoxon audit..."
    "${PYTHON_BIN}" "${ROOT_DIR}/src/run_ssot_5_consolidate_and_wilcoxon.py"
fi

echo "[8/10] Rendering 5 Main Figures + 5 Supplementary Figures (300-DPI PNG + TrueType Vector PDF)..."
"${PYTHON_BIN}" "${ROOT_DIR}/src/make_main_figures.py"
"${PYTHON_BIN}" "${ROOT_DIR}/src/make_si_figures.py"

echo "[9/10] Compiling Manuscript.pdf & Supplementary_Information.pdf + SHA-256 manifest..."
"${PYTHON_BIN}" "${ROOT_DIR}/src/build_manuscript.py"

echo "[10/10] Running automated Gate-3 pre-submission CI verification..."
"${PYTHON_BIN}" "${ROOT_DIR}/src/audit_manuscript_ci.py"

echo "[SUCCESS] All figures, manuscript PDFs, and CI integrity gates verified."
