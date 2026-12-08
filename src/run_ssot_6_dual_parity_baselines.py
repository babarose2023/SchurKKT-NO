#!/usr/bin/env python3
"""
SSOT Wave 6 — Complete 4-Suite Dual-Supervised Parity Baselines (Seeds 42, 43, 44)
=================================================================================
Eliminates ALL Tier-2 supervision asymmetry critiques across ALL FOUR Tier-2 suites
using canonical seeds SEEDS = (42, 43, 44):
  1. 2D Mixed Stick-Slip Friction (49x25, 140 epochs): U-Net, FNO-2D, ScaleNorm-FNO (u*+lam*)
  2. 3D Mixed Stick-Slip Friction (13x13x7, 120 epochs): 3D-UNet, FNO-3D, ScaleNorm-FNO3D (u*+lam*)
  3. Finite-Strain Compressible Neo-Hookean (33x17, 160 epochs):
     FNO-2D, ScaleNorm-FNO, CNO-2D (5.93M GroupNorm) with identical (u*+lam* + SOCCP KKT) supervision
  4. Hydrodynamic Reynolds Cavitation (64x64, 120 epochs):
     FNO-2D, ScaleNorm-FNO, U-Net with identical (p*+lam*+PDE + KKT) supervision

Outputs strictly to results/:
  - ssot_fric_dual_parity_3seeds.csv & ssot_fric_dual_parity_seed42.npz
  - ssot_nh_dual_parity_3seeds.csv   & ssot_nh_dual_parity_seed42.npz
  - ssot_reynolds_dual_parity_3seeds.csv & ssot_reynolds_dual_parity_seed42.npz
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_guard import wait_for_vram
from run_full_bm1_obstacle_vi import DEVICE, set_seed, rel_l2, make_grid_t, apply_K_torch, FNO2dBackbone
from run_ncs_v2_bm2_friction import (
    NX2, NY2, LX2, LY2, NX3, NY3, NZ3, LX3, LZ3, build_topo_2d, build_topo_3d,
    UNet2DFric, DirectFNO2DFric, UNet3DFric, DirectFNO3DFric, soccp_kkt_violation,
)
from run_ssot_2_mixed_stick_slip_friction import train_2d, train_3d, eval_2d, eval_3d
from run_ncs_v3_trackA_neohookean import (
    NX, NY, LY, NDOF, M_CONT, build_nh_topo, get_nh_ds, build_gpu_nh_ops, DirectNH2D,
)
from run_ssot_1_fair_baselines import FairModernNH2D, make_warmup_cosine
from run_full_bm3_reynolds_cavitation import N_G, DirectFNORey, UNetRey

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SSOT_DIR = ROOT / "results"
SSOT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44)


# =============================================================================
# 1. Dual-Parity Friction Heads (2D & 3D)
# =============================================================================
class UNet2DFricDual(UNet2DFric):
    """U-Net2D augmented with identical boundary contact traction head as Soft-KKT-FNO2D."""
    def __init__(self, base: int = 32):
        super().__init__(base=base)
        self.lh = nn.Sequential(nn.Conv1d(7, 48, 3, padding=1), nn.GELU(), nn.Conv1d(48, 2, 1))

    def forward(self, E, f, psi, mu, gxy, ym):
        B = E.shape[0]
        u = super().forward(E, f, psi, mu, gxy, ym)
        tin = torch.stack([
            u[:, -1, :, 1] * 10, u[:, -1, :, 0] * 10, psi * 10,
            f[:, :, 0] * 10, f[:, :, 1] * 10,
            torch.log(E[:, -1, :]), mu.view(B, 1).expand(B, NX2),
        ], dim=1)
        lo = self.lh(tin)
        ln = F.softplus(lo[:, 0]) * 0.2
        lt = lo[:, 1] * 0.1
        return u, torch.stack([ln, lt], dim=-1)


class UNet3DFricDual(UNet3DFric):
    """3D-UNet augmented with identical surface contact traction head as Soft-KKT-FNO3D."""
    def __init__(self, base: int = 24):
        super().__init__(base=base)
        self.lh = nn.Sequential(nn.Conv2d(9, 40, 3, padding=1), nn.GELU(), nn.Conv2d(40, 3, 1))

    def forward(self, E, f, psi, mu, gxyz, zm):
        B = E.shape[0]
        u = super().forward(E, f, psi, mu, gxyz, zm)
        tin = torch.stack([
            u[:, -1, :, :, 2] * 10, u[:, -1, :, :, 0] * 10, u[:, -1, :, :, 1] * 10,
            psi * 10, f[:, :, :, 0] * 20, f[:, :, :, 1] * 20, f[:, :, :, 2] * 20,
            torch.log(E[:, -1]), mu.view(B, 1, 1).expand(B, NY3, NX3),
        ], dim=1)
        lo = self.lh(tin)
        ln = F.softplus(lo[:, 0]) * 0.1
        lt1, lt2 = lo[:, 1] * 0.05, lo[:, 2] * 0.05
        return u, torch.stack([ln, lt1, lt2], dim=-1)


# =============================================================================
# 2. Dual-Parity Finite-Strain Neo-Hookean Models (FNO, ScaleNorm, CNO-5.93M)
# =============================================================================
class NH2DDual(nn.Module):
    """Wraps DirectNH2D (standard / scale_norm) or 5.93M CNO-2D with unified Conv1d contact traction head."""
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "fno":
            self.u_net = DirectNH2D(scale_norm=False, soft_kkt=False)
        elif kind == "scale_fno":
            self.u_net = DirectNH2D(scale_norm=True, soft_kkt=False)
        elif kind == "cno":
            self.u_net = FairModernNH2D(arch="cno")
        else:
            raise ValueError(kind)
        self.lh = nn.Sequential(nn.Conv1d(7, 48, 3, padding=1), nn.GELU(), nn.Conv1d(48, 2, 1))

    def forward(self, E, f_top, psi, mu, gxy, ym):
        B = E.shape[0]
        u = self.u_net(E, f_top, psi, mu, gxy, ym)  # (B, NY, NX, 2)
        tin = torch.stack([
            u[:, -1, :, 1] * 5.0, u[:, -1, :, 0] * 5.0, psi * 5.0,
            f_top[:, :, 0] * 10.0, f_top[:, :, 1] * 10.0,
            torch.log(E[:, -1, :]), mu.view(B, 1).expand(B, NX),
        ], dim=1)
        lo = self.lh(tin)
        ln = F.softplus(lo[:, 0]) * 0.25
        lt = lo[:, 1] * 0.15
        return u, torch.stack([ln, lt], dim=-1)


def train_nh_dual(kind: str, tr_d, va_d, gxy, ym, epochs: int = 160, bs: int = 32):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mod = NH2DDual(kind).to(DEVICE)
    lr = 1.2e-3 if kind == "cno" else 1.5e-3
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-4)
    sc = make_warmup_cosine(opt, epochs=epochs, warmup_ep=12) if kind == "cno" else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    E, f, p, mu, u, l = [tr_d[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u", "lam")]
    Ev, fv, pv, muv, uv = [va_d[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(E), device=DEVICE)
        for i in range(0, len(E), bs):
            ix = pm[i:i + bs]; opt.zero_grad(set_to_none=True)
            up, lp = mod(E[ix], f[ix], p[ix], mu[ix], gxy, ym)
            un_t = up[:, -1, :, 1]
            ln_t, lt_t = lp[:, :, 0], lp[:, :, 1]
            loss = (rel_l2(up, u[ix]) + 0.35 * rel_l2(lp, l[ix])
                    + 20.0 * F.relu(un_t - p[ix]).pow(2).mean()
                    + 10.0 * F.relu(lt_t.abs() - mu[ix].unsqueeze(1) * ln_t).pow(2).mean()
                    + 2.0 * (ln_t * (p[ix] - un_t).abs()).mean())
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.5)
                opt.step()
        sc.step()
        if ep % 20 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                vp, _ = mod(Ev, fv, pv, muv, gxy, ym)
                ve = float(rel_l2(vp, uv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


# =============================================================================
# 3. Dual-Parity Reynolds Cavitation Models (FNO, ScaleNorm, U-Net)
# =============================================================================
class ScaleNormFNOReyDual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = FNO2dBackbone(5, 2, width=48, modes=16, n_layers=4)

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        sf = f.abs().mean(dim=(1, 2)).clamp_min(1e-4)
        sf1 = sf.view(B, 1, 1)
        x = torch.cat([h.unsqueeze(1), torch.log(a).unsqueeze(1), (f / sf1).unsqueeze(1), gxy.expand(B, -1, -1, -1)], dim=1)
        out = self.net(x)
        return out[:, 0] * sf1, F.softplus(out[:, 1]) * sf1


class UNetReyDual(UNetRey):
    def __init__(self, base: int = 32):
        super().__init__(base=base)
        self.hd = nn.Conv2d(base, 2, 1)

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        x = torch.cat([h.unsqueeze(1), torch.log(a).unsqueeze(1), f.unsqueeze(1) / 10.0, gxy.expand(B, -1, -1, -1)], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool2d(h1, 2)); h3 = self.e3(F.avg_pool2d(h2, 2)); b = self.bot(F.avg_pool2d(h3, 2))
        u3 = self.d3(torch.cat([F.interpolate(b, size=h3.shape[2:], mode="bilinear", align_corners=False), h3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=h2.shape[2:], mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="bilinear", align_corners=False), h1], dim=1))
        out = self.hd(u1)
        return out[:, 0], F.softplus(out[:, 1]) * 10.0


def train_rey_dual(mod, ds_tr, ds_va, gxy, epochs: int = 120, bs: int = 32):
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    h, a, f, p, l = [ds_tr[k].to(DEVICE) for k in ("h", "a", "f", "p", "lam")]
    hv, av, fv, pv = [ds_va[k].to(DEVICE) for k in ("h", "a", "f", "p")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(h), device=DEVICE)
        for i in range(0, len(h), bs):
            ix = pm[i:i + bs]; opt.zero_grad()
            pp, lp = mod(h[ix], a[ix], f[ix], gxy)
            loss = (rel_l2(pp, p[ix]) + 0.25 * rel_l2(lp, l[ix])
                    + 20.0 * F.relu(-pp).pow(2).mean()
                    + 2.0 * (lp * F.relu(pp)).abs().mean()
                    + 0.05 * rel_l2(apply_K_torch(a[ix], pp) - lp, f[ix]))
            if torch.isfinite(loss):
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                po, _ = mod(hv, av, fv, gxy)
                ve = float(rel_l2(po, pv).item())
                if math.isfinite(ve) and ve < bv:
                    bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); mod.eval()
    return mod


def eval_rey_dual(mname, mod, sd, gxy, bs: int = 50):
    mod.eval(); N_t = len(sd["h"])
    p_es, l_es, pde_es = [], [], []
    tp = fp = fn = 0; mk = 0.0
    with torch.no_grad():
        mod(sd["h"][:2].to(DEVICE), sd["a"][:2].to(DEVICE), sd["f"][:2].to(DEVICE), gxy)
    torch.cuda.synchronize(); t_inf = 0.0
    with torch.no_grad():
        for i in range(0, N_t, bs):
            h, a, f = sd["h"][i:i + bs].to(DEVICE), sd["a"][i:i + bs].to(DEVICE), sd["f"][i:i + bs].to(DEVICE)
            pg = sd["p"][i:i + bs].to(DEVICE).double()
            lg = sd["lam"][i:i + bs].to(DEVICE).double()
            cg = sd["cav"][i:i + bs].to(DEVICE)
            a64, f64 = a.double(), f.double()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ppr, lpr = mod(h, a, f, gxy)
            torch.cuda.synchronize(); t_inf += time.perf_counter() - t0
            pp, lp = ppr.double(), lpr.double()
            cp = (lp > 0.1) | (pp <= 1e-4)
            p_per = 100.0 * (pp - pg).flatten(1).norm(dim=1) / pg.flatten(1).norm(dim=1).clamp_min(1e-8)
            l_per = 100.0 * (lp - lg).flatten(1).norm(dim=1) / lg.flatten(1).norm(dim=1).clamp_min(1e-8)
            rp = apply_K_torch(a64, pp) - lp - f64
            pde_per = 100.0 * rp.flatten(1).norm(dim=1) / f64.flatten(1).norm(dim=1).clamp_min(1e-12)
            p_es.append(p_per.cpu().numpy())
            l_es.append(l_per.cpu().numpy())
            pde_es.append(pde_per.cpu().numpy())
            mk = max(mk, float(torch.clamp(-pp, 0.0).max()), float(torch.clamp(-lp, 0.0).max()), float((lp * pp).abs().max()))
            tp += int((cp & cg).sum()); fp += int((cp & (~cg)).sum()); fn += int(((~cp) & cg).sum())
    p_arr = np.concatenate(p_es)
    return {
        "model": mname,
        "p_rel_l2_pct": float(p_arr.mean()),
        "lam_rel_l2_pct": float(np.concatenate(l_es).mean()),
        "pde_rel_res_pct": float(np.concatenate(pde_es).mean()),
        "cav_f1_pct": 100.0 * 2 * tp / max(2 * tp + fp + fn, 1),
        "max_kkt_viol": mk,
        "gpu_ms": 1000.0 * t_inf / N_t,
    }, p_arr


# =============================================================================
# 4. Unified Driver Across All 4 Suites (Seeds 42, 43, 44)
# =============================================================================
def main():
    t_all = time.perf_counter()
    wait_for_vram(min_free_gb=8.0)
    print(f"=== SSOT Wave 6: Complete 4-Suite Dual-Supervised Parity Baselines (Seeds {SEEDS}) on {torch.cuda.get_device_name(0)} ===", flush=True)

    # ---- Parts 1 & 2: 2D & 3D Mixed Stick-Slip Friction Dual-Parity ----
    d2 = torch.load(DATA_DIR / "ssot_fric_2d_mixed.pt", weights_only=False)
    d3 = torch.load(DATA_DIR / "ssot_fric_3d_mixed.pt", weights_only=False)
    topo2 = build_topo_2d(); topo3 = build_topo_3d()
    gxy2 = torch.tensor(np.stack([topo2["X"], topo2["Y"] / LY2], axis=0)[None], dtype=torch.float32, device=DEVICE)
    ym2 = torch.ones((1, NY2, NX2, 2), dtype=torch.float32, device=DEVICE); ym2[:, 0] = 0.0
    gxyz3 = torch.tensor(np.stack([topo3["X"], topo3["Y"], topo3["Z"] / LZ3], axis=0)[None], dtype=torch.float32, device=DEVICE)
    zm3 = torch.ones((1, NZ3, NY3, NX3, 3), dtype=torch.float32, device=DEVICE); zm3[:, 0] = 0.0

    rows_fr, ps_fr = [], {}
    for seed in SEEDS:
        specs2 = [
            ("U-Net (u*+lam*, Dual-Parity)",         lambda: UNet2DFricDual(base=32)),
            ("FNO-2D (u*+lam*, Dual-Parity)",        lambda: DirectFNO2DFric(soft_kkt=True, scale_norm=False)),
            ("ScaleNorm-FNO (u*+lam*, Dual-Parity)", lambda: DirectFNO2DFric(soft_kkt=True, scale_norm=True)),
        ]
        for mname, ctor in specs2:
            set_seed(seed); t0 = time.perf_counter()
            mod = ctor().to(DEVICE)
            n_par = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            mod = train_2d(mod, d2["train"], d2["val"], gxy2, ym2, mode="soft_kkt", epochs=140, bs=32)
            tr_s = time.perf_counter() - t0
            for spn in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
                if seed == 42 and spn == "ood_hard":
                    r, arr, _, _, _ = eval_2d(mod, d2[spn], gxy2, ym2, topo2, "soft_kkt", return_per=True)
                    ps_fr[f"Fric2D__{spn}__{mname}"] = arr
                else:
                    r = eval_2d(mod, d2[spn], gxy2, ym2, topo2, "soft_kkt")
                r.update({"dim": "2D", "seed": seed, "split": spn, "model": mname, "params": n_par, "train_sec": tr_s})
                rows_fr.append(r)
            del mod; torch.cuda.empty_cache()

        specs3 = [
            ("3D-UNet (u*+lam*, Dual-Parity)",         lambda: UNet3DFricDual(base=24)),
            ("FNO-3D (u*+lam*, Dual-Parity)",          lambda: DirectFNO3DFric(soft_kkt=True, scale_norm=False)),
            ("ScaleNorm-FNO3D (u*+lam*, Dual-Parity)", lambda: DirectFNO3DFric(soft_kkt=True, scale_norm=True)),
        ]
        for mname, ctor in specs3:
            set_seed(seed); t0 = time.perf_counter()
            mod = ctor().to(DEVICE)
            n_par = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            mod = train_3d(mod, d3["train"], d3["val"], gxyz3, zm3, mode="soft_kkt", epochs=120, bs=16)
            tr_s = time.perf_counter() - t0
            for spn in ("id", "ood_3x_nh", "ood_mu", "ood_hard"):
                if seed == 42 and spn == "ood_hard":
                    r, arr, _, _, _ = eval_3d(mod, d3[spn], gxyz3, zm3, topo3, "soft_kkt", return_per=True)
                    ps_fr[f"Fric3D__{spn}__{mname}"] = arr
                else:
                    r = eval_3d(mod, d3[spn], gxyz3, zm3, topo3, "soft_kkt")
                r.update({"dim": "3D", "seed": seed, "split": spn, "model": mname, "params": n_par, "train_sec": tr_s})
                rows_fr.append(r)
            del mod; torch.cuda.empty_cache()
        print(f"  [Friction 2D+3D Dual-Parity Seed {seed} done]", flush=True)

    df_fr = pd.DataFrame(rows_fr)
    df_fr.to_csv(SSOT_DIR / "ssot_fric_dual_parity_3seeds.csv", index=False)
    np.savez_compressed(SSOT_DIR / "ssot_fric_dual_parity_seed42.npz", **ps_fr)

    # ---- Part 3: Finite-Strain Neo-Hookean Dual-Parity (u*+lam* + SOCCP KKT) ----
    ds_nh = get_nh_ds()
    topo_nh = build_nh_topo()
    eval_nh_gpu, _, fmask_nh, top_nh = build_gpu_nh_ops(topo_nh)
    gxy_nh = torch.stack([torch.from_numpy(topo_nh["X"].astype(np.float32)),
                          torch.from_numpy(topo_nh["Y"].astype(np.float32))], dim=0).unsqueeze(0).to(DEVICE)
    ym_nh = torch.from_numpy((topo_nh["Y"] / LY).astype(np.float32)).to(DEVICE).clamp(0.0, 1.0)

    rows_nh, ps_nh = [], {}
    for seed in SEEDS:
        for mname, kind in [
            ("FNO-2D (u*+lam*, Dual-Parity)",            "fno"),
            ("ScaleNorm-FNO (u*+lam*, Dual-Parity)",     "scale_fno"),
            ("CNO-2D (5.93M GroupNorm, Dual-Parity)",    "cno"),
        ]:
            set_seed(seed); t0 = time.perf_counter()
            mod = train_nh_dual(kind, ds_nh["train"], ds_nh["val"], gxy_nh, ym_nh, epochs=160, bs=32)
            tr_s = time.perf_counter() - t0
            n_par = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            for spn in ("id", "ood_deep_nh", "ood_mu", "ood_hard"):
                sd = ds_nh[spn]
                Eb, fb, pb, mub, ub_gt, lb_gt = [sd[k].to(DEVICE) for k in ("E", "f", "psi", "mu", "u", "lam")]
                B = len(Eb)
                f_ext_v = torch.zeros((B, NDOF), dtype=torch.float64, device=DEVICE)
                f_ext_v[:, 2 * top_nh + 1] = fb[:, :, 0].double()
                f_ext_v[:, 2 * top_nh]     = fb[:, :, 1].double()
                with torch.no_grad():
                    mod(Eb[:2], fb[:2], pb[:2], mub[:2], gxy_nh, ym_nh)
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    up, lp = mod(Eb, fb, pb, mub, gxy_nh, ym_nh)
                    torch.cuda.synchronize(); gms = 1000.0 * (time.perf_counter() - t1) / B
                    up64, lp64 = up.double(), lp.double()
                    u_per = (up64 - ub_gt.double()).flatten(1).norm(dim=1) / ub_gt.double().flatten(1).norm(dim=1).clamp_min(1e-12) * 100.0
                    l_err = float(rel_l2(lp64, lb_gt.double()).item() * 100.0)
                    ub_top = torch.stack([up64[:, -1, :, 1], up64[:, -1, :, 0]], dim=-1)
                    kkt_v, cone_v = soccp_kkt_violation(ub_top, lp64, pb.double(), mub.reshape(B, 1).double(), d=2)
                    f_int_v, _, _, _ = eval_nh_gpu(Eb.double(), up64.reshape(B, NDOF))
                    r_pk = f_ext_v - f_int_v
                    r_pk[:, 2 * top_nh + 1] -= lp64[:, :, 0]; r_pk[:, 2 * top_nh] -= lp64[:, :, 1]
                    r_pk = r_pk * fmask_nh.unsqueeze(0)
                    den = torch.maximum(f_ext_v.norm(dim=1), f_int_v.norm(dim=1)).clamp_min(1e-10)
                    pk_res = float((r_pk.norm(dim=1) / den).mean().item() * 100.0)
                if seed == 42:
                    ps_nh[f"{spn}__{mname}"] = u_per.cpu().numpy()
                rows_nh.append({
                    "seed": seed, "split": spn, "model": mname, "params": n_par, "train_sec": tr_s,
                    "u_rel_l2_pct": float(u_per.mean().item()), "lam_rel_l2_pct": l_err,
                    "max_soccp_kkt": kkt_v, "max_cone_viol": cone_v, "pk_bulk_eq_pct": pk_res, "gpu_ms": gms,
                })
            del mod; torch.cuda.empty_cache()
        print(f"  [Neo-Hookean Dual-Parity Seed {seed} done]", flush=True)

    df_nh = pd.DataFrame(rows_nh)
    df_nh.to_csv(SSOT_DIR / "ssot_nh_dual_parity_3seeds.csv", index=False)
    np.savez_compressed(SSOT_DIR / "ssot_nh_dual_parity_seed42.npz", **ps_nh)

    # ---- Part 4: Hydrodynamic Reynolds Cavitation Dual-Parity (p*+lam*+PDE) ----
    ds_ry = torch.load(DATA_DIR / "full_bm3_reynolds_64.pt", map_location="cpu", weights_only=False)
    gxy_ry = make_grid_t(N_G)
    rows_ry, ps_ry = [], {}
    for seed in SEEDS:
        specs_ry = [
            ("FNO-2D (p*+lam*+PDE, Dual-Parity)",        lambda: DirectFNORey(soft_kkt=True)),
            ("ScaleNorm-FNO (p*+lam*+PDE, Dual-Parity)", lambda: ScaleNormFNOReyDual()),
            ("U-Net (p*+lam*+PDE, Dual-Parity)",         lambda: UNetReyDual(base=32)),
        ]
        for mname, ctor in specs_ry:
            set_seed(seed); t0 = time.perf_counter()
            mod = ctor().to(DEVICE)
            n_par = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            mod = train_rey_dual(mod, ds_ry["train"], ds_ry["val"], gxy_ry, epochs=120, bs=32)
            tr_s = time.perf_counter() - t0
            for spn in ("id", "ood_3xspeed", "ood_ecc", "ood_tex"):
                r, arr = eval_rey_dual(mname, mod, ds_ry[spn], gxy_ry, bs=50)
                r.update({"seed": seed, "split": spn, "params": n_par, "train_sec": tr_s})
                rows_ry.append(r)
                if seed == 42 and spn == "ood_tex":
                    ps_ry[f"Reynolds__{spn}__{mname}"] = arr
            del mod; torch.cuda.empty_cache()
        print(f"  [Reynolds Dual-Parity Seed {seed} done]", flush=True)

    df_ry = pd.DataFrame(rows_ry)
    df_ry.to_csv(SSOT_DIR / "ssot_reynolds_dual_parity_3seeds.csv", index=False)
    np.savez_compressed(SSOT_DIR / "ssot_reynolds_dual_parity_seed42.npz", **ps_ry)

    print("\n=== [Wave 6 Summary: OOD-Hard / OOD-Tex 3-Seed Dual-Parity Means] ===")
    print("-- Friction --")
    print(df_fr[df_fr["split"] == "ood_hard"].groupby(["dim", "model"])[["u_rel_l2_pct", "lam_rel_l2_pct", "state_acc_pct", "max_soccp_kkt"]].mean().to_string())
    print("-- Neo-Hookean (ood_hard) --")
    print(df_nh[df_nh["split"] == "ood_hard"].groupby("model")[["u_rel_l2_pct", "lam_rel_l2_pct", "max_soccp_kkt", "pk_bulk_eq_pct"]].mean().to_string())
    print("-- Reynolds (ood_tex) --")
    print(df_ry[df_ry["split"] == "ood_tex"].groupby("model")[["p_rel_l2_pct", "lam_rel_l2_pct", "pde_rel_res_pct", "max_kkt_viol"]].mean().to_string())
    print(f"\n[DONE SSOT WAVE 6] Wall time = {(time.perf_counter() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
