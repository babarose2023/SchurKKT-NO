# *Nature Computational Science* Submission & Reporting Checklist

**Manuscript Title:** Symmetric Neural Green--Schur Operators for Differentiable and Certified Continuum Variational Inequalities  
**Authors:** Jiang Zhang (First & Corresponding Author, Huashan Hospital, Fudan University / Shenzhen University Medical School; `2022221216@email.szu.edu.cn`), Zihan Dong (`18594277504@163.com`), and Ming Li (`lingmingwry@163.com`)  
**Display Item Inventory:** 5 Main Figures + 1 Unified Main Summary Table = **6 Main Display Items** (Algorithms S1--S4 placed in Supplementary Note 2; strictly compliant with *Nature Computational Science* Article guidelines).  
**Repository & Manuscript Hygiene:** Verified clean across `Manuscript.pdf`, `Supplementary_Information.pdf`, all 10 figure PDFs/PNGs, `src/`, `README.md`, `reproduce_all.sh`, and this checklist (zero host paths, internal codenames, version tags, or `__pycache__` artifacts).

---

## 1. Nature Portfolio Reporting Summary (Computational Methods)

### A. Software, Hardware & Determinism
- **Primary Hardware:** Single NVIDIA GeForce RTX 5090 (32 GB VRAM) and single-core CPU reference timings (OpenMP/BLAS pinned to 1 thread during ground-truth sparse LU solves and timing sweeps).
- **Software Environment:** Python 3.12, PyTorch 2.x (float64 for exact complementarity/hybrid verification and central finite-difference gradient truth; float32 for neural backbones), SciPy sparse direct solver, NumPy, Pandas, Matplotlib, offline Tectonic LaTeX engine.
- **Random Seeds & Multi-Seed Protocol:** Every learned surrogate benchmark is trained and evaluated independently across **3 fixed random seeds** (`42, 43, 44`), reporting `mean ± s.d.` across seeds alongside full per-sample empirical distributions.
- **Cryptographic Provenance:** All frozen SSOT outputs in `results/`, all 10 figure PDFs/PNGs, LaTeX sources, compiled PDFs, and this checklist are hashed in `results/sha256_manifest.csv`.

### B. Five Continuum Variational Inequality Suites (Sample Sizes & Splits)
1. **Heterogeneous 2D Obstacle VI & Non-Convex Perforated L-Shape** (`Supplementary Figs. S1–S2a–d; Tables S1–S5, S12`):
   - Unit square $64\times 64$ ($4{,}096$ DOFs): $n=200$ test instances per split (`ID`, `5× Homog.`, `3× Non-Homog.`, `5× Non-Homog.`, `OOD-Hard`), plus zero-shot $32^2$ and $128^2$ super-resolution ($n=100$–$200$). Single-pass GPU hybrid timing subsets: $n=50$ ($64^2$) and $n=20$ ($128^2$).
   - Perforated L-shape with excised internal circular void ($3{,}096$ active DOFs, zero analytical prior $\Phi_0$): $n=120$ test instances per split.
2. **Genuine Mixed Stick--Slip 2D & 3D Signorini--Coulomb Frictional Contact** (`Supplementary Fig. S2e–h; Table S6`):
   - 2D plane-strain Q4 ($49\times 25$, $2{,}450$ DOFs, 49 contact nodes): $n=200$ per split; 3D H8 ($13\times 13\times 7$, $3{,}549$ DOFs, 169 contact nodes): $n=150$ per split.
   - Calibrated holonomic Cattaneo--Mindlin mixed regime: `46%–50%` active stick / `50%–54%` active slip on train and ID (`31%–75%` stick / `25%–69%` slip across OOD splits including $\mu\in\{0, 0.65\}$ and $\mu=0.50$).
   - Stratified Tier 1 ($u^*$-only) vs. Tier 2 dual-parity $(u^*+\boldsymbol{\lambda}^*)$ 2D/3D `FNO`/`ScaleNorm-FNO`/`U-Net`/`3D-UNet` baselines across 3 seeds (`42, 43, 44`).
   - Hybrid certification subsets: $n=60$ (2D) and $n=40$ (3D) across all 4 splits; mixed stick--slip die optimization: $n=10$ unseen heterogeneous blocks ($\mu=0.50$).
3. **Finite-Strain Compressible Neo-Hookean Frictional Contact** (`Supplementary Fig. S3; Tables S7, S12`):
   - 2D plane-strain total-Lagrangian Q4 ($33\times 17$, small-sliding reference-normal gap formulation, $>30\%$ compressive strain, mean $J_{\min}=0.59$–$0.61$): $n=100$ test instances per split (`ID`, `30% Deep Strain`, `Unseen μ`, `OOD-Hard`), plus Tier 2 dual-parity $(u^*+\boldsymbol{\lambda}^*)$ `FNO`/`ScaleNorm-FNO`/`CNO` controls (`42, 43, 44`) and four-grid $\mathcal{O}(N^2)$ Schur-complement VRAM scaling ($33\times 17$ to $97\times 49$).
   - Certified hybrid evaluation spans the **full 100/100 test set** on all four splits under symmetric strict stopping criteria ($10^{-9}$) and identical 5-stage homotopy continuation against GPU batched Direct Cholesky-Schur and symmetric GPU Jacobi-Newton.
4. **Hydrodynamic Reynolds Bearing Cavitation VI** (`Supplementary Fig. S4a–d; Table S8`):
   - Unwrapped finite rectangular pad $64\times 64$ ($4{,}096$ DOFs, Swift--Stieber complementarity VI; zero-Dirichlet boundaries): $n=200$ per split (`ID`, `3× Speed`, `Extr. Ecc.`, `OOD-Textured`), plus Tier 2 dual-parity $(p^*+\boldsymbol{\lambda}^*+\text{PDE})$ `FNO`/`ScaleNorm-FNO`/`U-Net` controls (`42, 43, 44`). Single-pass GPU 4-solver comparison on `OOD-Textured` uses $n=50$.
5. **Large-Scale 3D Elastic Signorini Contact Scaling & True-Void 3D Cooled Aero-Dovetail Co-Design Flagship** (`Supplementary Figs. S4e–h, S5e–h; Tables S9, S13`):
   - Single-pass unified timing ladder from $3{,}549$ to $1{,}383{,}123$ DOFs ($390\times$ zero-shot DOF extrapolation) enforcing $\le 2.0\times$ inter-level coarsening on every axis, with pre-built mesh/transfer templates cached outside the timing loop for all solvers (incl. Nested FMG-GMG Coarse Chol + V-Cycle and GPU Direct Cholesky): $n=10$ (`3.5k`, `24k`, `126k`, `180k`, `180k 100:1 contrast`), $n=5$ (`126k` ersatz soft-material cavity $E_{\mathrm{void}}=10^{-3}$), and $n=15$ (`418k`, `1.38M`).
   - Industrial true-void (`19.1%` eliminated, zero ersatz) `145,677`-DOF (`49×49×25`, coarse `21×21×11`) 3D Cooled Aero-Dovetail 16-DOF coupled functionally-graded modulus $E(\mathbf{x})$ + crown-relief $\psi(\mathbf{x})$ optimization flagship ($n=10$ measured cases, $\mu=0.45$; peak nodal contact force $\max_i\|\boldsymbol{\lambda}_i\|_2$ reduced by $41.8\%$, pure opt. time $28.27\to 2.10\,\text{s}$; $Q=10\text{--}500$ projected from the measured-cost amortization model incl. offline training and a shared fine-grid certification backend vs. same-order Exact Coarse Cholesky Analytical-Adjoint IFT and 70-solve direct fine-FEM SPSA cost).

### C. Statistical Testing & Multiple-Comparison Control
- **112 strict two-sided paired Wilcoxon signed-rank tests** (`Supplementary Tables S10a–b`, `results/ssot_wilcoxon_all_2sided.csv`) with rank-biserial effect size $r_{\mathrm{rb}}$ and **one global Holm--Bonferroni family-wise error correction**.
- Every table `Favored` verdict is gated strictly on $p_{\mathrm{Holm}} < 0.05$; non-significant pairs (including `Perforated L-Shape` vs. GroupNorm `CNO-2D`, `Reynolds OOD-Tex` vs. Dual-Parity `U-Net`, `Dovetail3D` peak nodal contact force vs. Exact Coarse Cholesky IFT, and `1.38M` 3D scaling vs. Nested FMG-GMG Coarse Chol + V-Cycle at $n=15$) are transparently marked `No diff. (n.s.)` (no formal equivalence test claimed).

### D. Human Subjects, Animal Ethics & Clinical Data
- **Not applicable.** All five benchmark suites consist purely of synthetic continuum mechanics partial differential equations and variational inequalities solved numerically on structured and perforated meshes. No human, clinical, biological, or animal data are used.

---

## 2. Automated Pre-Submission CI Verification Checklist
- [x] Single-generation frozen SSOT `results/` directory (zero stale legacy CSVs/NPZs).
- [x] Programmatic table bolding across Main Table 1 and Supplementary Tables S1--S13 (strictly best converged comparable method + exact ties; never bolds `Params`, reference FEM lines, stalled solvers, or single-method columns).
- [x] Zero internal codenames, version strings, raw code identifiers, or ASCII scientific notation in `Manuscript.pdf`, `Supplementary_Information.pdf`, and all 10 figure PDFs.
- [x] Strict LaTeX compilation (zero error-suppression flags, zero undefined citations/references).
- [x] Fair capacity-matched modern baselines (GroupNorm anti-aliased `CNO-2D`, float32-warmup `Transolver-2D`, 5.96M static `Linear Schur-KKT`, dual-parity $(u^*+\boldsymbol{\lambda}^*)$ `FNO`/`ScaleNorm-FNO`/`CNO`/`U-Net`/`3D-UNet` across all 4 Tier-2 suites, `FCG-NO`, GPU Direct Cholesky-Schur, GPU Jacobi-CG/Newton, Exact Coarse Cholesky Analytical-Adjoint IFT, and exact-adjoint cold + coarse-VI FMG-warm / Nested FMG-GMG Coarse Chol + V-Cycle GPU multigrid).
- [x] Explicit separation of surrogate complementarity feasibility vs. true discrete equilibrium residual.
- [x] Complete algorithmic transparency (`Supplementary Note 2`, Algorithms S1--S4) and scoped formal proofs (`Supplementary Note 1`, Theorems 1--4a/4b).
- [x] Honest scope and failure-mode disclosures (plane strain, holonomic friction, small-sliding fixed-normal Neo-Hookean contact, Swift--Stieber vs. JFO cavitation, primal-only friction dual traction errors, Reynolds Dual-Parity `U-Net` paired median parity, 100:1 high-contrast coarse-solver boundary, and $1.38\text{M}$ parity with Nested FMG-GMG Coarse Chol + V-Cycle).
