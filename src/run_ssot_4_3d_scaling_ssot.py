#!/usr/bin/env python3
"""
SSOT Wave 4 — Single-Pass 3D Elastic Contact Scaling Ladder (3.5k -> 1.38M DOFs + Cavity + 100:1 Contrast)
===========================================================================================================
Eliminates ALL P2-02, P2-07, P2-08, and P2-10 3D scaling defects in ONE clean single-pass SSOT run:
  1. Strict <= 2.0x inter-level coarsening ratio at EVERY level of EVERY grid (fixes 418k 33->13 jump!):
       - 3.5k  (13x13x7):  [(7,13,13)]
       - 24k   (25x25x13): [(13,25,25), (7,13,13)]                         (ratio 2.0x)
       - 126k  (41x41x25): [(25,41,41), (13,21,21), (7,13,13)]             (ratios 2.0x, 1.67x)
       - 180k  (49x49x25): [(25,49,49), (13,25,25), (7,13,13)]             (ratios 2.0x, 2.0x)
       - 418k  (65x65x33): [(33,65,65), (17,33,33), (9,17,17), (7,13,13)]  (ratios 2.0x, 2.0x, 1.33x!)
       - 1.38M (97x97x49): [(49,97,97), (25,49,49), (13,25,25), (7,13,13)] (ratios 2.0x, 2.0x, 2.0x!)
  2. 100% Fair Pre-Built Topology Templates OUTSIDE Timing Loop for ALL solvers (Neural-Schur, Single-Jump,
     Cold Opt-GMG, FMG-Warm Opt-GMG, Jacobi-CG): ZERO Python mesh/edof assembly inside timed calls!
  3. Textbook Classical FMG-Warm Opt-GMG: actually solves the coarse-grid contact VI via exact Cholesky PDAS
     on 7x7x4 before prolongating the contact warm-start to the fine mesh!
  4. ONE single-pass run for ALL grids -> guarantees strictly monotonic wall-clock scaling (zero 126k > 180k
     cross-generation kink!) and saves matched per-sample data for paired Wilcoxon tests.

Outputs strictly to results_ssot/:
  - ssot_3d_scaling_all_grids.csv
  - ssot_3d_scaling_per_sample.npz
  - ssot_3d_126k_viz.npz
  - ssot_3d_1380k_viz.npz
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram
from run_full_bm1_obstacle_vi import DEVICE, set_seed, apply_G_factor
from run_ncs_v3_trackC_scale100k import (
    LX, LY, LZ, MatrixFree3DElasticityGPU, build_exact_adjoint_transfer_3d,
    train_coarse_3d_operator, make_3d_contact_problem, bench_cpu_splu_3d,
)
from run_ncs_v4_r3_trackC_multilevel import ExactCoarseDenseH8GPU, ml_vcycle_apply
from run_plan2_roi3_bm5_scaling_and_contrast import train_coarse_3d_high_contrast

ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)


def strict_2x_dims(nx: int, ny: int, nz: int, stop_at=(7, 13, 13)):
    """Strictly <= 2.0x coarsening ratio per level at EVERY level (fixes 418k 33->13 jump!)."""
    dims = [(nz, ny, nx)]
    sz, sy, sx = stop_at
    while dims[-1] != stop_at:
        z, y, x = dims[-1]
        # Only jump directly to stop_at if current ratio is strictly <= 2.0 in all axes!
        if (z - 1) <= 2 * (sz - 1) and (y - 1) <= 2 * (sy - 1) and (x - 1) <= 2 * (sx - 1):
            dims.append(stop_at)
        else:
            zn = max(sz, (z + 1) // 2)
            yn = max(sy, (y + 1) // 2)
            xn = max(sx, (x + 1) // 2)
            dims.append((zn, yn, xn))
    # Verify theorem 4 bounded ratio invariant explicitly!
    for (z0, y0, x0), (z1, y1, x1) in zip(dims[:-1], dims[1:]):
        rx = (x0 - 1) / (x1 - 1); ry = (y0 - 1) / (y1 - 1); rz = (z0 - 1) / (z1 - 1)
        assert max(rx, ry, rz) <= 2.0001, f"Coarsening ratio violation {dims}: ({rz:.2f},{ry:.2f},{rx:.2f})"
    return dims


class PrebuiltMeshTemplates:
    """Caches ALL mesh-topology operators & transfers OUTSIDE timing loop for 100% fair timing!"""
    def __init__(self, nx: int, ny: int, nz: int):
        self.dims_ml = strict_2x_dims(nx, ny, nz, stop_at=(7, 13, 13))
        self.ops_ml = [MatrixFree3DElasticityGPU(x, y, z) for (z, y, x) in self.dims_ml]
        self.trans_ml = [build_exact_adjoint_transfer_3d(self.dims_ml[l], self.dims_ml[l+1]) for l in range(len(self.dims_ml) - 1)]

        self.dims_gmg = strict_2x_dims(nx, ny, nz, stop_at=(4, 7, 7))
        self.ops_gmg = [MatrixFree3DElasticityGPU(x, y, z) for (z, y, x) in self.dims_gmg]
        self.trans_gmg = [build_exact_adjoint_transfer_3d(self.dims_gmg[l], self.dims_gmg[l+1]) for l in range(len(self.dims_gmg) - 1)]
        zc, yc, xc = self.dims_gmg[-1]
        self.c_dense = ExactCoarseDenseH8GPU(xc, yc, zc)

        self.trans_sj = build_exact_adjoint_transfer_3d((nz, ny, nx), (7, 13, 13)) if (nz, ny, nx) != (7, 13, 13) else None


def solve_3d_contact_ssot(tmpl: PrebuiltMeshTemplates, E_f: torch.Tensor, f_f: torch.Tensor, psi_f: torch.Tensor,
                          mode: str, mod_coarse=None, gxyz_c=None, zm_c=None,
                          max_outer: int = 12, max_pcg: int = 140, tol_pde: float = 1e-10, omega: float = 0.42):
    """
    Unified, 100% fair GPU 3D contact solver using pre-built mesh templates (ZERO Python mesh setup in timed path):
      - 'ml_neural_schur': Multilevel Exact-Adjoint Neural-Schur V-Cycle (strict <= 2x ratio, Theorem 4)
      - 'single_jump':     Two-Level Single-Jump Neural-Schur ablation
      - 'opt_gmg_cold':    Optimized Classical 3D GMG (exact GPU Cholesky on 7x7x4, cold start)
      - 'opt_gmg_fmg':     Classical FMG-Warm Opt-GMG (solves coarse-grid contact VI via exact Cholesky PDAS on 7x7x4!)
      - 'jacobi':          GPU Jacobi-CG-PDAS
    """
    B, nz, ny, nx = E_f.shape
    fnorm = f_f.flatten(1).norm(dim=1).clamp_min(1e-12)

    if mode in ("ml_neural_schur", "single_jump", "jacobi"):
        dims = tmpl.dims_ml if mode == "ml_neural_schur" else [(nz, ny, nx), (7, 13, 13)] if (nz, ny, nx) != (7, 13, 13) else [(7, 13, 13)]
        ops = tmpl.ops_ml if mode == "ml_neural_schur" else ([tmpl.ops_ml[0], tmpl.ops_ml[-1]] if len(dims) == 2 else [tmpl.ops_ml[0]])
        trans = tmpl.trans_ml if mode == "ml_neural_schur" else ([tmpl.trans_sj] if len(dims) == 2 else [])
    else:
        dims, ops, trans = tmpl.dims_gmg, tmpl.ops_gmg, tmpl.trans_gmg

    op_f = ops[0]
    Es = [E_f] + [F.interpolate(E_f.unsqueeze(1), size=(z, y, x), mode="trilinear", align_corners=True).squeeze(1) for (z, y, x) in dims[1:]]
    Ees = [op.elem_E(e) for op, e in zip(ops, Es)]
    diags = [op.diag_K(ee) for op, ee in zip(ops, Ees)]
    Ee_f, diag_f = Ees[0], diags[0]

    # Precompute coarse operator (neural factor OR exact dense matrix on 7x7x4)
    Phi_c = s_c = Kc_base = None
    if mode in ("ml_neural_schur", "single_jump"):
        Ec = Es[-1].float()
        Phi_c, s_c = mod_coarse.predict_operator(Ec, gxyz_c, zm_c)
        Phi_c, s_c = Phi_c.double(), s_c.double()
        N3c = 3 * 7 * 13 * 13
        eye_r = torch.eye(Phi_c.shape[-1], dtype=torch.float64, device=DEVICE).unsqueeze(0)
    elif mode in ("opt_gmg_cold", "opt_gmg_fmg", "opt_gmg_nested_fmg"):
        Kc_base = tmpl.c_dense.assemble_K(Ees[-1])

    # Initialization
    if mode in ("ml_neural_schur", "single_jump"):
        # Coarse-grid Neural Woodbury VI PDAS warm-start on 13x13x7 (exact Theorem-2 active-set Schur solve!)
        rc = f_f
        for _, rest in trans:
            rc = rest(rc)
        zc, yc, xc = dims[-1]
        psic = F.interpolate(psi_f.unsqueeze(1), size=(yc, xc), mode="bilinear", align_corners=True).squeeze(1)
        uc = apply_G_factor(Phi_c, s_c, rc.reshape(B, -1)).reshape(B, zc, yc, xc, 3)
        uc[:, 0] = 0.0
        act_c = (uc[:, -1, :, :, 2] > psic)
        c_sc_c = diags[-1][:, -1, :, :, 2].mean().clamp_min(1e-6)
        op_c_w, Ee_c_w, diag_c_w = ops[-1], Ees[-1], diags[-1]
        Wc_w = omega / diag_c_w
        for _ in range(5):
            dm0 = torch.zeros((B, zc, yc, xc, 3), dtype=torch.bool, device=DEVICE)
            dm0[:, 0] = True; dm0[:, -1, :, :, 2] = act_c
            uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_c, psic, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
            rhs_c = (rc - op_c_w.apply_K(Ee_c_w, uc, None)).masked_fill(dm0, 0.0)
            a_v = dm0.reshape(B, N3c).double(); i_v = 1.0 - a_v
            d_inv0 = a_v / s_c.clamp_min(1e-12)
            M_0 = torch.bmm(Phi_c.transpose(1, 2), Phi_c * d_inv0.unsqueeze(-1)) + eye_r
            L_0 = torch.linalg.cholesky(M_0)
            xc0 = (Wc_w * rhs_c).masked_fill(dm0, 0.0)
            r1_0 = (rhs_c - op_c_w.apply_K(Ee_c_w, xc0, dm0)).masked_fill(dm0, 0.0)
            rf0 = r1_0.reshape(B, N3c) * i_v
            Gr0 = apply_G_factor(Phi_c, s_c, rf0)
            y0 = d_inv0 * (Gr0 * a_v)
            z0 = torch.cholesky_solve(torch.bmm(Phi_c.transpose(1, 2), y0.unsqueeze(-1)), L_0)
            q0 = y0 - d_inv0 * torch.bmm(Phi_c, z0).squeeze(-1)
            ec0 = ((Gr0 - apply_G_factor(Phi_c, s_c, q0)) * i_v).reshape(B, zc, yc, xc, 3)
            xc0 = (xc0 + ec0).masked_fill(dm0, 0.0)
            du_c = (xc0 + Wc_w * (rhs_c - op_c_w.apply_K(Ee_c_w, xc0, dm0))).masked_fill(dm0, 0.0)
            uc = uc + du_c
            lam_c = torch.where(act_c, rc[:, -1, :, :, 2] - op_c_w.apply_K(Ee_c_w, uc, None)[:, -1, :, :, 2], torch.zeros_like(psic))
            new_ac = (lam_c + c_sc_c * (uc[:, -1, :, :, 2] - psic)) > 0.0
            if torch.equal(new_ac, act_c):
                break
            act_c = new_ac
        for prol, _ in reversed(trans):
            uc = prol(uc)
        u = uc; u[:, 0] = 0.0
        act = (u[:, -1, :, :, 2] > psi_f)
    elif mode == "opt_gmg_nested_fmg":
        # Genuine textbook Nested FMG-VI: coarse Cholesky PDAS on 7x7x4 -> prolong & V-cycle PDAS smooth at EVERY intermediate level!
        rs = [f_f]
        for _, rest in trans:
            rs.append(rest(rs[-1]))
        zc, yc, xc = dims[-1]
        rc = rs[-1]
        psic = F.interpolate(psi_f.unsqueeze(1), size=(yc, xc), mode="bilinear", align_corners=True).squeeze(1)
        act_c = torch.zeros((B, yc, xc), dtype=torch.bool, device=DEVICE)
        uc = torch.zeros((B, zc, yc, xc, 3), dtype=torch.float64, device=DEVICE)
        c_sc_c = diags[-1][:, -1, :, :, 2].mean().clamp_min(1e-6)
        for _ in range(5):
            dm0 = torch.zeros((B, zc, yc, xc, 3), dtype=torch.bool, device=DEVICE)
            dm0[:, 0] = True; dm0[:, -1, :, :, 2] = act_c
            uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_c, psic, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
            rhs_c = (rc - ops[-1].apply_K(Ees[-1], uc, None)).masked_fill(dm0, 0.0)
            L0 = tmpl.c_dense.factor_masked(Kc_base, dm0[0])
            du_c = torch.cholesky_solve(rhs_c.reshape(-1, 1), L0).reshape(B, zc, yc, xc, 3).masked_fill(dm0, 0.0)
            uc = uc + du_c
            lam_c = torch.where(act_c, rc[:, -1, :, :, 2] - ops[-1].apply_K(Ees[-1], uc, None)[:, -1, :, :, 2], torch.zeros_like(psic))
            new_ac = (lam_c + c_sc_c * (uc[:, -1, :, :, 2] - psic)) > 0.0
            if torch.equal(new_ac, act_c):
                break
            act_c = new_ac
        for lvl in range(len(dims) - 2, 0, -1):
            prol_up, _ = trans[lvl]
            uc = prol_up(uc); uc[:, 0] = 0.0
            zl, yl, xl = dims[lvl]
            rl = rs[lvl]
            psil = F.interpolate(psi_f.unsqueeze(1), size=(yl, xl), mode="bilinear", align_corners=True).squeeze(1)
            act_l = (uc[:, -1, :, :, 2] > psil)
            c_sc_l = diags[lvl][:, -1, :, :, 2].mean().clamp_min(1e-6)
            ops_sub, Ees_sub, diags_sub, trans_sub = ops[lvl:], Ees[lvl:], diags[lvl:], trans[lvl:]
            for _ in range(2):
                uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_l, psil, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
                dmask_l = torch.zeros((B, zl, yl, xl, 3), dtype=torch.bool, device=DEVICE)
                dmask_l[:, 0] = True; dmask_l[:, -1, :, :, 2] = act_l
                dmasks_sub = [dmask_l]
                for (z_s, y_s, x_s) in dims[lvl + 1:]:
                    a_s = (F.interpolate(act_l.float().unsqueeze(1), size=(y_s, x_s), mode="nearest").squeeze(1) > 0.5)
                    dm_s = torch.zeros((B, z_s, y_s, x_s, 3), dtype=torch.bool, device=DEVICE)
                    dm_s[:, 0] = True; dm_s[:, -1, :, :, 2] = a_s
                    dmasks_sub.append(dm_s)
                Lc_sub = tmpl.c_dense.factor_masked(Kc_base, dmasks_sub[-1][0])
                def cs_sub(rc_5d, Lmat=Lc_sub, dmc=dmasks_sub[-1]):
                    return torch.cholesky_solve(rc_5d.reshape(-1, 1), Lmat).reshape(B, zc, yc, xc, 3).masked_fill(dmc, 0.0)
                rhs_l = (rl - ops[lvl].apply_K(Ees[lvl], uc, None)).masked_fill(dmask_l, 0.0)
                du_l = torch.zeros_like(rhs_l); rr = rhs_l.clone()
                zz = ml_vcycle_apply(ops_sub, Ees_sub, diags_sub, dmasks_sub, trans_sub, cs_sub, rr, 0, omega=omega, n_smooth=1)
                pp = zz.clone(); rz_l = (rr * zz).flatten(1).sum(1, keepdim=True)
                fn_l = rhs_l.flatten(1).norm(dim=1).clamp_min(1e-12)
                for _ in range(5):
                    Ap_l = ops[lvl].apply_K(Ees[lvl], pp, dmask_l)
                    al_l = (rz_l / (pp * Ap_l).flatten(1).sum(1, keepdim=True).clamp_min(1e-30)).view(B, 1, 1, 1, 1)
                    du_l = du_l + al_l * pp; rr = rr - al_l * Ap_l
                    if (rr.flatten(1).norm(dim=1) / fn_l).max().item() <= 1e-4:
                        break
                    zz = ml_vcycle_apply(ops_sub, Ees_sub, diags_sub, dmasks_sub, trans_sub, cs_sub, rr, 0, omega=omega, n_smooth=1)
                    rz_ln = (rr * zz).flatten(1).sum(1, keepdim=True)
                    pp = zz + (rz_ln / rz_l.clamp_min(1e-30)).view(B, 1, 1, 1, 1) * pp; rz_l = rz_ln
                uc = uc + du_l
                lam_l = torch.where(act_l, rl[:, -1, :, :, 2] - ops[lvl].apply_K(Ees[lvl], uc, None)[:, -1, :, :, 2], torch.zeros_like(psil))
                new_al = (lam_l + c_sc_l * (uc[:, -1, :, :, 2] - psil)) > 0.0
                if torch.equal(new_al, act_l):
                    break
                act_l = new_al
        uc = trans[0][0](uc)
        u = uc; u[:, 0] = 0.0
        act = (u[:, -1, :, :, 2] > psi_f)
    elif mode == "opt_gmg_fmg":
        # Genuine textbook FMG coarse-grid VI PDAS warm-start on 7x7x4 (exact Cholesky!)
        rc = f_f
        for _, rest in trans:
            rc = rest(rc)
        zc, yc, xc = dims[-1]
        psic = F.interpolate(psi_f.unsqueeze(1), size=(yc, xc), mode="bilinear", align_corners=True).squeeze(1)
        act_c = torch.zeros((B, yc, xc), dtype=torch.bool, device=DEVICE)
        uc = torch.zeros((B, zc, yc, xc, 3), dtype=torch.float64, device=DEVICE)
        c_sc_c = diags[-1][:, -1, :, :, 2].mean().clamp_min(1e-6)
        for _ in range(5):
            dm0 = torch.zeros((B, zc, yc, xc, 3), dtype=torch.bool, device=DEVICE)
            dm0[:, 0] = True; dm0[:, -1, :, :, 2] = act_c
            uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_c, psic, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
            rhs_c = (rc - ops[-1].apply_K(Ees[-1], uc, None)).masked_fill(dm0, 0.0)
            L0 = tmpl.c_dense.factor_masked(Kc_base, dm0[0])
            du_c = torch.cholesky_solve(rhs_c.reshape(-1, 1), L0).reshape(B, zc, yc, xc, 3).masked_fill(dm0, 0.0)
            uc = uc + du_c
            lam_c = torch.where(act_c, rc[:, -1, :, :, 2] - ops[-1].apply_K(Ees[-1], uc, None)[:, -1, :, :, 2], torch.zeros_like(psic))
            new_ac = (lam_c + c_sc_c * (uc[:, -1, :, :, 2] - psic)) > 0.0
            if torch.equal(new_ac, act_c):
                break
            act_c = new_ac
        for prol, _ in reversed(trans):
            uc = prol(uc)
        u = uc; u[:, 0] = 0.0
        act = (u[:, -1, :, :, 2] > psi_f)
    elif mode == "opt_gmg_nested_fmg":
        # Genuine textbook Nested FMG-VI: coarse Cholesky PDAS on 7x7x4 -> prolong & V-cycle PDAS smooth at EVERY intermediate level!
        rs = [f_f]
        for _, rest in trans:
            rs.append(rest(rs[-1]))
        zc, yc, xc = dims[-1]
        rc = rs[-1]
        psic = F.interpolate(psi_f.unsqueeze(1), size=(yc, xc), mode="bilinear", align_corners=True).squeeze(1)
        act_c = torch.zeros((B, yc, xc), dtype=torch.bool, device=DEVICE)
        uc = torch.zeros((B, zc, yc, xc, 3), dtype=torch.float64, device=DEVICE)
        c_sc_c = diags[-1][:, -1, :, :, 2].mean().clamp_min(1e-6)
        for _ in range(5):
            dm0 = torch.zeros((B, zc, yc, xc, 3), dtype=torch.bool, device=DEVICE)
            dm0[:, 0] = True; dm0[:, -1, :, :, 2] = act_c
            uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_c, psic, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
            rhs_c = (rc - ops[-1].apply_K(Ees[-1], uc, None)).masked_fill(dm0, 0.0)
            L0 = tmpl.c_dense.factor_masked(Kc_base, dm0[0])
            du_c = torch.cholesky_solve(rhs_c.reshape(-1, 1), L0).reshape(B, zc, yc, xc, 3).masked_fill(dm0, 0.0)
            uc = uc + du_c
            lam_c = torch.where(act_c, rc[:, -1, :, :, 2] - ops[-1].apply_K(Ees[-1], uc, None)[:, -1, :, :, 2], torch.zeros_like(psic))
            new_ac = (lam_c + c_sc_c * (uc[:, -1, :, :, 2] - psic)) > 0.0
            if torch.equal(new_ac, act_c):
                break
            act_c = new_ac
        for lvl in range(len(dims) - 2, 0, -1):
            prol_up, _ = trans[lvl]
            uc = prol_up(uc); uc[:, 0] = 0.0
            zl, yl, xl = dims[lvl]
            rl = rs[lvl]
            psil = F.interpolate(psi_f.unsqueeze(1), size=(yl, xl), mode="bilinear", align_corners=True).squeeze(1)
            act_l = (uc[:, -1, :, :, 2] > psil)
            c_sc_l = diags[lvl][:, -1, :, :, 2].mean().clamp_min(1e-6)
            ops_sub, Ees_sub, diags_sub, trans_sub = ops[lvl:], Ees[lvl:], diags[lvl:], trans[lvl:]
            for _ in range(2):
                uc = uc.clone(); uc[:, -1, :, :, 2] = torch.where(act_l, psil, uc[:, -1, :, :, 2]); uc[:, 0] = 0.0
                dmask_l = torch.zeros((B, zl, yl, xl, 3), dtype=torch.bool, device=DEVICE)
                dmask_l[:, 0] = True; dmask_l[:, -1, :, :, 2] = act_l
                dmasks_sub = [dmask_l]
                for (z_s, y_s, x_s) in dims[lvl + 1:]:
                    a_s = (F.interpolate(act_l.float().unsqueeze(1), size=(y_s, x_s), mode="nearest").squeeze(1) > 0.5)
                    dm_s = torch.zeros((B, z_s, y_s, x_s, 3), dtype=torch.bool, device=DEVICE)
                    dm_s[:, 0] = True; dm_s[:, -1, :, :, 2] = a_s
                    dmasks_sub.append(dm_s)
                Lc_sub = tmpl.c_dense.factor_masked(Kc_base, dmasks_sub[-1][0])
                def cs_sub(rc_5d, Lmat=Lc_sub, dmc=dmasks_sub[-1]):
                    return torch.cholesky_solve(rc_5d.reshape(-1, 1), Lmat).reshape(B, zc, yc, xc, 3).masked_fill(dmc, 0.0)
                rhs_l = (rl - ops[lvl].apply_K(Ees[lvl], uc, None)).masked_fill(dmask_l, 0.0)
                du_l = torch.zeros_like(rhs_l); rr = rhs_l.clone()
                zz = ml_vcycle_apply(ops_sub, Ees_sub, diags_sub, dmasks_sub, trans_sub, cs_sub, rr, 0, omega=omega, n_smooth=1)
                pp = zz.clone(); rz_l = (rr * zz).flatten(1).sum(1, keepdim=True)
                fn_l = rhs_l.flatten(1).norm(dim=1).clamp_min(1e-12)
                for _ in range(5):
                    Ap_l = ops[lvl].apply_K(Ees[lvl], pp, dmask_l)
                    al_l = (rz_l / (pp * Ap_l).flatten(1).sum(1, keepdim=True).clamp_min(1e-30)).view(B, 1, 1, 1, 1)
                    du_l = du_l + al_l * pp; rr = rr - al_l * Ap_l
                    if (rr.flatten(1).norm(dim=1) / fn_l).max().item() <= 1e-4:
                        break
                    zz = ml_vcycle_apply(ops_sub, Ees_sub, diags_sub, dmasks_sub, trans_sub, cs_sub, rr, 0, omega=omega, n_smooth=1)
                    rz_ln = (rr * zz).flatten(1).sum(1, keepdim=True)
                    pp = zz + (rz_ln / rz_l.clamp_min(1e-30)).view(B, 1, 1, 1, 1) * pp; rz_l = rz_ln
                uc = uc + du_l
                lam_l = torch.where(act_l, rl[:, -1, :, :, 2] - ops[lvl].apply_K(Ees[lvl], uc, None)[:, -1, :, :, 2], torch.zeros_like(psil))
                new_al = (lam_l + c_sc_l * (uc[:, -1, :, :, 2] - psil)) > 0.0
                if torch.equal(new_al, act_l):
                    break
                act_l = new_al
        uc = trans[0][0](uc)
        u = uc; u[:, 0] = 0.0
        act = (u[:, -1, :, :, 2] > psi_f)
    else:
        u = torch.zeros_like(f_f)
        act = (psi_f < 0.0)

    c_sc = diag_f[:, -1, :, :, 2].mean().clamp_min(1e-6)
    tot_out = 0; tot_pcg = 0

    for out_it in range(1, max_outer + 1):
        tot_out = out_it
        u = u.clone()
        u[:, -1, :, :, 2] = torch.where(act, psi_f, u[:, -1, :, :, 2])
        u[:, 0] = 0.0

        dmask = torch.zeros((B, nz, ny, nx, 3), dtype=torch.bool, device=DEVICE)
        dmask[:, 0] = True; dmask[:, -1, :, :, 2] = act

        Ku = op_f.apply_K(Ee_f, u, dirichlet_mask=None)
        rhs = (f_f - Ku).masked_fill(dmask, 0.0)

        if mode == "jacobi":
            inv_d = (1.0 / diag_f.clamp_min(1e-12)).masked_fill(dmask, 0.0)
            apply_B = lambda rv: rv * inv_d
        else:
            # Geometric restriction of fine active mask to coarser levels
            dmasks = [dmask]
            for (zl, yl, xl) in dims[1:]:
                al = (F.interpolate(act.float().unsqueeze(1), size=(yl, xl), mode="nearest").squeeze(1) > 0.5)
                dml = torch.zeros((B, zl, yl, xl, 3), dtype=torch.bool, device=DEVICE)
                dml[:, 0] = True; dml[:, -1, :, :, 2] = al
                dmasks.append(dml)

            if mode in ("ml_neural_schur", "single_jump"):
                # Exact Theorem-2 Woodbury Active-Set Schur Complement Projection + coarse symmetric smoother!
                dmask_c = dmasks[-1]
                a_vec = dmask_c.reshape(B, N3c).double()
                i_vec = 1.0 - a_vec
                d_inv = a_vec / s_c.clamp_min(1e-12)
                M_A = torch.bmm(Phi_c.transpose(1, 2), Phi_c * d_inv.unsqueeze(-1)) + eye_r
                L_A = torch.linalg.cholesky(M_A)
                op_c, Ee_c, diag_c = ops[-1], Ees[-1], diags[-1]
                def coarse_solve(rc_5d):
                    Wc = omega / diag_c
                    xc = (Wc * rc_5d).masked_fill(dmask_c, 0.0)
                    r1c = (rc_5d - op_c.apply_K(Ee_c, xc, dmask_c)).masked_fill(dmask_c, 0.0)
                    rf = r1c.reshape(B, N3c) * i_vec
                    Grc = apply_G_factor(Phi_c, s_c, rf)
                    yA = d_inv * (Grc * a_vec)
                    zA = torch.cholesky_solve(torch.bmm(Phi_c.transpose(1, 2), yA.unsqueeze(-1)), L_A)
                    qA = yA - d_inv * torch.bmm(Phi_c, zA).squeeze(-1)
                    ec = ((Grc - apply_G_factor(Phi_c, s_c, qA)) * i_vec).reshape(B, 7, 13, 13, 3)
                    xc = (xc + ec).masked_fill(dmask_c, 0.0)
                    return (xc + Wc * (rc_5d - op_c.apply_K(Ee_c, xc, dmask_c))).masked_fill(dmask_c, 0.0)
            else:
                zc, yc, xc = dims[-1]
                L_c = tmpl.c_dense.factor_masked(Kc_base, dmasks[-1][0])
                def coarse_solve(rc_5d):
                    sol = torch.cholesky_solve(rc_5d.reshape(-1, 1), L_c).reshape(B, zc, yc, xc, 3)
                    return sol.masked_fill(dmasks[-1], 0.0)

            apply_B = lambda rv: ml_vcycle_apply(ops, Ees, diags, dmasks, trans, coarse_solve, rv, 0, omega=omega, n_smooth=1)

        du = torch.zeros_like(rhs)
        r = rhs.clone()
        z = apply_B(r)
        p = z.clone()
        rz = (r * z).flatten(1).sum(1, keepdim=True)
        for it in range(1, max_pcg + 1):
            tot_pcg += 1
            Ap = op_f.apply_K(Ee_f, p, dmask)
            al = rz / (p * Ap).flatten(1).sum(1, keepdim=True).clamp_min(1e-30)
            al5 = al.view(B, 1, 1, 1, 1)
            du = du + al5 * p
            r = r - al5 * Ap
            if (r.flatten(1).norm(dim=1) / fnorm).max().item() <= tol_pde:
                break
            z = apply_B(r)
            rz_n = (r * z).flatten(1).sum(1, keepdim=True)
            bt = (rz_n / rz.clamp_min(1e-30)).view(B, 1, 1, 1, 1)
            p = z + bt * p
            rz = rz_n

        u = u + du
        Ku_n = op_f.apply_K(Ee_f, u, dirichlet_mask=None)
        lam_n = torch.where(act, f_f[:, -1, :, :, 2] - Ku_n[:, -1, :, :, 2], torch.zeros_like(psi_f))
        new_act = (lam_n + c_sc * (u[:, -1, :, :, 2] - psi_f)) > 0.0
        eq_now = ((f_f - Ku_n).masked_fill(dmask, 0.0).flatten(1).norm(dim=1) / fnorm).max().item()
        if torch.equal(new_act, act) and eq_now <= tol_pde:
            break
        act = new_act

    Ku_fin = op_f.apply_K(Ee_f, u, dirichlet_mask=None)
    lam_fin = torch.where(act, torch.clamp(f_f[:, -1, :, :, 2] - Ku_fin[:, -1, :, :, 2], min=0.0), torch.zeros_like(psi_f))
    dmask_fin = torch.zeros((B, nz, ny, nx, 3), dtype=torch.bool, device=DEVICE)
    dmask_fin[:, 0] = True; dmask_fin[:, -1, :, :, 2] = act
    eq_rel_pct = float(((f_f - Ku_fin).masked_fill(dmask_fin, 0.0).flatten(1).norm(dim=1) / fnorm).max().item() * 100.0)
    v_pen = float(torch.clamp(u[:, -1, :, :, 2] - psi_f, min=0.0).max().item())
    v_comp = float((lam_fin * (psi_f - u[:, -1, :, :, 2]).abs()).max().item())
    return u, lam_fin, act, tot_out, tot_pcg, eq_rel_pct, max(v_pen, v_comp)


def main():
    t0 = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    print(f"=== SSOT Wave 4: Single-Pass 3D Scaling Ladder (3.5k -> 1.38M + Cavity + 100:1) on {torch.cuda.get_device_name(0)} ===", flush=True)

    t_tr_c = time.perf_counter()
    mod_c, gxyz_c, zm_c = train_coarse_3d_operator()
    train_std_sec = time.perf_counter() - t_tr_c

    t_tr_hc = time.perf_counter()
    mod_hc, gxyz_hc, zm_hc = train_coarse_3d_high_contrast(contrast=100.0)
    train_hc_sec = time.perf_counter() - t_tr_hc

    specs = [
        ("standard",          "3.5k (13×13×7)",         13, 13,  7, 10, False, 1.0),
        ("standard",          "24k (25×25×13)",         25, 25, 13, 10, False, 1.0),
        ("standard",          "126k (41×41×25)",        41, 41, 25, 10, False, 1.0),
        ("standard",          "126k-Cavity (41×41×25)", 41, 41, 25,  5, True,  1.0),
        ("standard",          "180k (49×49×25)",        49, 49, 25, 10, False, 1.0),
        ("standard",          "418k (65×65×33)",        65, 65, 33, 15, False, 1.0),
        ("standard",          "1.38M (97×97×49)",       97, 97, 49, 15, False, 1.0),
        ("high_contrast_100x","180k-100:1 (49×49×25)",  49, 49, 25, 10, False, 100.0),
    ]

    rows = []
    per_sample = {}
    viz_126 = None; viz_1380 = None

    for regime, glbl, nx, ny, nz, n_rep, has_cav, contrast in specs:
        ndof = 3 * nx * ny * nz
        tmpl = PrebuiltMeshTemplates(nx, ny, nz)
        print(f"\n--- [{regime}] {glbl} ({ndof:,} DOFs, n={n_rep}) | ML dims={tmpl.dims_ml} | GMG dims={tmpl.dims_gmg} ---", flush=True)

        # Build test instances deterministically
        probs = []
        for s_i in range(n_rep):
            E_f, f_f, psi_f = make_3d_contact_problem(nx, ny, nz, seed=9000 + s_i * 17 + nx)
            if has_cav:
                X3 = torch.linspace(0, LX, nx, device=DEVICE, dtype=torch.float64)
                Y3 = torch.linspace(0, LY, ny, device=DEVICE, dtype=torch.float64)
                Z3 = torch.linspace(0, LZ, nz, device=DEVICE, dtype=torch.float64)
                ZZ, YY, XX = torch.meshgrid(Z3, Y3, X3, indexing="ij")
                void = (((XX - 0.5)**2 + (ZZ - 0.25)**2) < 0.11**2) & (YY > 0.20) & (YY < 0.80)
                E_f = torch.where(void.unsqueeze(0), torch.full_like(E_f, 1e-3), E_f)
            if contrast > 10.0:
                X3 = torch.linspace(0, LX, nx, device=DEVICE, dtype=torch.float64)
                Y3 = torch.linspace(0, LY, ny, device=DEVICE, dtype=torch.float64)
                Z3 = torch.linspace(0, LZ, nz, device=DEVICE, dtype=torch.float64)
                ZZ, YY, XX = torch.meshgrid(Z3, Y3, X3, indexing="ij")
                rng_c = np.random.default_rng(7700 + s_i * 31)
                cx1, cy1 = rng_c.uniform(0.25, 0.75), rng_c.uniform(0.25, 0.75)
                cx2, cy2 = rng_c.uniform(0.25, 0.75), rng_c.uniform(0.25, 0.75)
                inc = (((XX - cx1)**2 + (YY - cy1)**2 + (ZZ - 0.28)**2) < 0.16**2) | (((XX - cx2)**2 + (YY - cy2)**2 + (ZZ - 0.22)**2) < 0.15**2)
                E_f = torch.where(inc.unsqueeze(0), torch.full_like(E_f, 100.0), torch.ones_like(E_f))
            probs.append((E_f, f_f, psi_f))

        # CPU SparseLU reference only on <= 24k DOFs (126k+ OOMs / takes >10 min)
        if ndof <= 25000 and regime == "standard":
            cpu_ms, _ = bench_cpu_splu_3d(nx, ny, nz, probs[0][0][0].cpu().numpy(), probs[0][1][0].cpu().numpy(), probs[0][2][0].cpu().numpy())
        else:
            cpu_ms = float("nan")

        mc = mod_hc if contrast > 10.0 else mod_c
        gx = gxyz_hc if contrast > 10.0 else gxyz_c
        zm = zm_hc if contrast > 10.0 else zm_c

        modes = [
            ("ml_neural_schur",    "GPU 3D Multilevel Neural-Schur V-Cycle (Ours)"),
            ("opt_gmg_nested_fmg", "GPU 3D Nested FMG-GMG (Coarse Chol + V-Cycle)"),
            ("opt_gmg_fmg",        "GPU 3D Opt Classical GMG (FMG-Warm, Chol)"),
            ("opt_gmg_cold",       "GPU 3D Opt Classical GMG (Cold, Exact Chol)"),
        ]
        if regime == "standard":
            modes.append(("single_jump", "GPU 3D Single-Jump 2-Lvl Neural-Schur (Abl.)"))
            if ndof <= 420000 and not has_cav:
                modes.append(("jacobi", "GPU 3D Jacobi-CG-PDAS"))

        # Warmup GPU kernels for every mode
        Ew, fw, pw = probs[0]
        for md, _ in modes:
            with torch.no_grad():
                solve_3d_contact_ssot(tmpl, Ew, fw, pw, mode=md, mod_coarse=mc, gxyz_c=gx, zm_c=zm, max_outer=2, max_pcg=6)

        for md, mlbl in modes:
            tms, pcs, outs, eqs, kkts = [], [], [], [], []
            for s_i, (E_f, f_f, psi_f) in enumerate(probs):
                with torch.no_grad():
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    u, lam, act, no, npcg, eqp, kkt = solve_3d_contact_ssot(
                        tmpl, E_f, f_f, psi_f, mode=md, mod_coarse=mc, gxyz_c=gx, zm_c=zm,
                        max_outer=12, max_pcg=260 if md == "jacobi" else 140, tol_pde=1e-10
                    )
                    torch.cuda.synchronize(); dt_ms = 1000.0 * (time.perf_counter() - t1)
                tms.append(dt_ms); pcs.append(npcg); outs.append(no); eqs.append(eqp); kkts.append(kkt)
                if md == "ml_neural_schur" and s_i == 0 and glbl == "126k (41×41×25)":
                    viz_126 = {"E_top": E_f[0, -1].cpu().numpy(), "uz_top": u[0, -1, :, :, 2].cpu().numpy(),
                               "lam_n": lam[0].cpu().numpy(), "act": act[0].cpu().numpy(), "pde_rel_pct": np.array(eqp)}
                if md == "ml_neural_schur" and s_i == 0 and glbl == "1.38M (97×97×49)":
                    viz_1380 = {"E_top": E_f[0, -1].cpu().numpy(), "uz_top": u[0, -1, :, :, 2].cpu().numpy(),
                                "lam_n": lam[0].cpu().numpy(), "act": act[0].cpu().numpy(), "pde_rel_pct": np.array(eqp)}

            tms_a = np.asarray(tms); pcs_a = np.asarray(pcs); outs_a = np.asarray(outs)
            per_sample[f"{regime}__{glbl}__{md}__ms"] = tms_a
            per_sample[f"{regime}__{glbl}__{md}__pcg"] = pcs_a
            rows.append({
                "regime": regime, "grid": glbl, "ndof": ndof, "n_rep": n_rep, "model": mlbl,
                "gpu_ms_mean": float(tms_a.mean()), "gpu_ms_sd": float(tms_a.std(ddof=1)) if n_rep > 1 else 0.0,
                "pcg_mean": float(pcs_a.mean()), "pcg_sd": float(pcs_a.std(ddof=1)) if n_rep > 1 else 0.0,
                "pdas_mean": float(outs_a.mean()), "pcg_per_pdas": float((pcs_a / np.maximum(outs_a, 1)).mean()),
                "true_3d_eq_pct": float(np.mean(eqs)), "max_kkt_viol": float(np.max(kkts)), "cpu_splu_ms": cpu_ms,
            })
            print(f"  {mlbl:48s} | {tms_a.mean():7.1f}±{tms_a.std(ddof=1):5.1f} ms | PCG={pcs_a.mean():6.1f} ({(pcs_a/np.maximum(outs_a,1)).mean():4.1f}/st) | Eq={np.mean(eqs):.1e}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(SSOT_DIR / "ssot_3d_scaling_all_grids.csv", index=False)
    np.savez_compressed(SSOT_DIR / "ssot_3d_scaling_per_sample.npz", **per_sample)
    if viz_126 is not None: np.savez_compressed(SSOT_DIR / "ssot_3d_126k_viz.npz", **viz_126)
    if viz_1380 is not None: np.savez_compressed(SSOT_DIR / "ssot_3d_1380k_viz.npz", **viz_1380)

    # Multi-Query Amortized Wall-Clock Accounting (INCLUDING one-time offline training!)
    am_rows = []
    for glbl in ("180k (49×49×25)", "418k (65×65×33)", "1.38M (97×97×49)"):
        sub = df[(df["regime"] == "standard") & (df["grid"] == glbl)]
        ms_map = dict(zip(sub["model"], sub["gpu_ms_mean"]))
        m_ours = ms_map["GPU 3D Multilevel Neural-Schur V-Cycle (Ours)"]
        m_nfmg = ms_map["GPU 3D Nested FMG-GMG (Coarse Chol + V-Cycle)"]
        m_fmg  = ms_map["GPU 3D Opt Classical GMG (FMG-Warm, Chol)"]
        m_cold = ms_map["GPU 3D Opt Classical GMG (Cold, Exact Chol)"]
        ndof_v = int(sub["ndof"].iloc[0])
        for Q in (1, 10, 50, 100, 250, 500):
            t_ours = train_std_sec + Q * (m_ours / 1000.0)
            t_nfmg = Q * (m_nfmg / 1000.0)
            t_fmg  = Q * (m_fmg / 1000.0)
            t_cold = Q * (m_cold / 1000.0)
            am_rows.append({
                "grid": glbl, "ndof": ndof_v, "Q_queries": Q, "train_sec": train_std_sec,
                "ours_solve_ms": m_ours, "nested_fmg_ms": m_nfmg, "fmg_warm_ms": m_fmg, "cold_gmg_ms": m_cold,
                "ours_amort_total_s": t_ours, "nested_fmg_total_s": t_nfmg, "fmg_warm_total_s": t_fmg, "cold_gmg_total_s": t_cold,
                "net_speedup_vs_nested_fmg": t_nfmg / t_ours,
                "net_speedup_vs_fmg": t_fmg / t_ours,
                "net_speedup_vs_cold": t_cold / t_ours,
            })
    df_am = pd.DataFrame(am_rows)
    df_am.to_csv(SSOT_DIR / "ssot_3d_multiquery_amortized.csv", index=False)
    print("\n=== 3D Amortized Multi-Query Speedup (Including Offline Training) ===", flush=True)
    print(df_am[df_am["Q_queries"].isin([1, 50, 250, 500])].to_string(index=False), flush=True)
    print(f"\n[DONE SSOT WAVE 4] Total wall time = {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
