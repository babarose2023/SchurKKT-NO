#!/usr/bin/env python3
"""
Full-Paper Benchmark 3 (Nature Computational Science):
2D Reynolds Hydrodynamic Lubrication / Cavitation Free-Boundary VI (64x64 + Wide Prior + 3 Seeds)
=================================================================================================
Physics (Swift-Stieber / Reynolds Bearing Free-Boundary Cavitation VI on Omega=(0,1)^2, p|_{dOmega}=0):
  K(h^3) p* - lam* = -Lambda * dh/dx,   p* >= 0,   lam* >= 0,   (lam*)^T p* = 0.
Splits (64x64 = 4,096 interior DOFs, 10-worker exact sparse PDAS):
  - Train (1,000) / Val (150) / ID (200): Wide eccentricity eps in [0.20, 0.72] + smooth micro-waviness
  - OOD-3xSpeed (200): 3x shaft speed (Lambda = 18 vs training Lambda = 6 -> exact linear load scaling!)
  - OOD-ExtremeEcc (200): Extreme eccentricity eps in [0.74, 0.80] (>55x cubic film contrast!)
  - OOD-Textured (200): Unseen industrial Chevron Herringbone Grooves, Rayleigh Step Pockets, & Dimple Arrays!
Models (7 SOTA x 3 Seeds 42, 43, 44):
  DeepONet, U-Net, FNO-2D, U-NO, PostHoc-ReLU-FNO, Soft-KKT-FNO, Schur-KKT-NO (Ours, r=128)
"""

import sys
import time
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_full_bm1_obstacle_vi import (
    DEVICE, SEEDS, set_seed, make_grid, make_grid_t, build_sparse_K, apply_K_torch,
    solve_vi_sparse_pdas, FNO2dBackbone, SpectralConv2d,
    eval_dirichlet_prior_continuous, solve_spd_lcp_woodbury_pdas, make_probes, rel_l2,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
N_G = 64


def _gen_rey_chunk(args):
    start_i, count, base_seed, mode = args
    X, Y = make_grid(N_G); hx = 1.0 / (N_G + 1)
    psi_z = np.zeros(N_G * N_G, dtype=np.float64)
    H_a = np.empty((count, N_G, N_G), dtype=np.float32)
    A_a = np.empty((count, N_G, N_G), dtype=np.float32)
    F_a = np.empty((count, N_G, N_G), dtype=np.float32)
    P0  = np.empty((count, N_G, N_G), dtype=np.float32)
    P   = np.empty((count, N_G, N_G), dtype=np.float32)
    LAM = np.empty((count, N_G, N_G), dtype=np.float32)
    CAV = np.empty((count, N_G, N_G), dtype=np.bool_)
    mk = 0.0; t0 = time.perf_counter()

    for li in range(count):
        gi = start_i + li
        rng = np.random.default_rng(base_seed + gi * 19)
        phi = rng.uniform(-0.35, 0.35)
        lam_num = 18.0 if mode == "ood_3xspeed" else 6.0

        if mode in ("id", "ood_3xspeed"):
            eps = rng.uniform(0.20, 0.72)
            tex = (rng.normal(0.0, 0.05) * np.sin(2*np.pi*X + rng.uniform(0, 2*np.pi)) * np.sin(np.pi*Y)
                   + rng.normal(0.0, 0.03) * np.cos(4*np.pi*X + rng.uniform(0, 2*np.pi)) * np.cos(2*np.pi*Y))
        elif mode == "ood_ecc":
            eps = rng.uniform(0.74, 0.80)
            tex = rng.normal(0.0, 0.03) * np.sin(2*np.pi*X + rng.uniform(0, 2*np.pi)) * np.sin(np.pi*Y)
        else:
            eps = rng.uniform(0.45, 0.70)
            kd = gi % 3
            if kd == 0:
                # Chevron herringbone micro-grooves
                tex = 0.085 * np.tanh(3.0 * np.sin(6*np.pi*(X + 0.65*np.abs(Y - 0.5)))) * np.sin(np.pi * Y)
            elif kd == 1:
                # Discontinuous Rayleigh step pocket
                tex = 0.16 * ((X > 0.18) & (X < 0.52) & (Y > 0.22) & (Y < 0.78)).astype(np.float64)
            else:
                # Periodic 2D micro-dimple array!
                tex = 0.09 * np.maximum(np.sin(6*np.pi*X) * np.sin(6*np.pi*Y), 0.0) * np.sin(np.pi * Y)

        h = np.clip(1.0 + eps * np.cos(2.0 * np.pi * X + phi) + tex, 0.18, 2.2)
        a = h ** 3
        f = -lam_num * np.gradient(h, hx, axis=1)
        K = build_sparse_K(a)
        p0, p, lam, cav, _ = solve_vi_sparse_pdas(K, f.ravel(), psi_z)
        mk = max(mk, float(np.maximum(-p, 0).max()), float(np.maximum(-lam, 0).max()), float(np.abs(lam * p).max()))
        H_a[li] = h; A_a[li] = a; F_a[li] = f
        P0[li] = p0.reshape(N_G, N_G); P[li] = p.reshape(N_G, N_G)
        LAM[li] = lam.reshape(N_G, N_G); CAV[li] = cav.reshape(N_G, N_G)
    return H_a, A_a, F_a, P0, P, LAM, CAV, mk, time.perf_counter() - t0


def gen_rey_split(n_s: int, seed: int, mode: str, nw: int = 10):
    per = (n_s + nw - 1) // nw
    ch = [(w*per, min(per, n_s-w*per), seed, mode) for w in range(nw) if w*per < n_s]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_rey_chunk, ch))
    return {
        "h": torch.from_numpy(np.concatenate([o[0] for o in outs])),
        "a": torch.from_numpy(np.concatenate([o[1] for o in outs])),
        "f": torch.from_numpy(np.concatenate([o[2] for o in outs])),
        "p0": torch.from_numpy(np.concatenate([o[3] for o in outs])),
        "p": torch.from_numpy(np.concatenate([o[4] for o in outs])),
        "lam": torch.from_numpy(np.concatenate([o[5] for o in outs])),
        "cav": torch.from_numpy(np.concatenate([o[6] for o in outs])),
        "gt_kkt": max(o[7] for o in outs),
        "cpu_ms": 1000.0 * sum(o[8] for o in outs) / n_s,
    }


def get_ds():
    p = DATA_DIR / "full_bm3_reynolds_64.pt"
    if p.exists(): return torch.load(p, weights_only=False)
    print("[BM3 Data] Generating 64x64 Reynolds Hydrodynamic Cavitation Free-Boundary VI splits...")
    ds = {
        "train":       gen_rey_split(1000, 10100, "id"),
        "val":         gen_rey_split( 150, 20200, "id"),
        "id":          gen_rey_split( 200, 30300, "id"),
        "ood_3xspeed": gen_rey_split( 200, 40400, "ood_3xspeed"),
        "ood_ecc":     gen_rey_split( 200, 50500, "ood_ecc"),
        "ood_tex":     gen_rey_split( 200, 60600, "ood_tex"),
    }
    for k, v in ds.items():
        nl = float(((v["p"]-v["p0"]).flatten(1).norm(dim=1)/v["p"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
        print(f"  {k:12s} | cav={v['cav'].float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | gt_kkt={v['gt_kkt']:.1e} | cpu={v['cpu_ms']:.1f} ms")
    torch.save(ds, p)
    print(f"[BM3 Data] Saved {p.name} ({p.stat().st_size/1e6:.1f} MB)")
    return ds


# Architectures
class DeepONetRey(nn.Module):
    def __init__(self, p=128):
        super().__init__()
        self.br = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(128*16, 256), nn.GELU(), nn.Linear(256, p)
        )
        self.tr = nn.Sequential(nn.Linear(10, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, p))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        bv = self.br(torch.stack([h, torch.log(a), f / 10.0], dim=1))
        xy = gxy[0].permute(1, 2, 0).reshape(-1, 2)
        pe = torch.cat([xy, torch.sin(math.pi*xy), torch.cos(math.pi*xy), torch.sin(2*math.pi*xy), torch.cos(2*math.pi*xy)], dim=-1)
        return (bv @ self.tr(pe).T + self.b).reshape(B, N_G, N_G)


class UNetRey(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.e1, self.e2, self.e3, self.bot = blk(5, base), blk(base, base*2), blk(base*2, base*4), blk(base*4, base*4)
        self.d3, self.d2, self.d1 = blk(base*8, base*2), blk(base*4, base), blk(base*2, base)
        self.hd = nn.Conv2d(base, 1, 1)

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        x = torch.cat([h.unsqueeze(1), torch.log(a).unsqueeze(1), f.unsqueeze(1)/10.0, gxy.expand(B,-1,-1,-1)], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool2d(h1, 2)); h3 = self.e3(F.avg_pool2d(h2, 2)); b = self.bot(F.avg_pool2d(h3, 2))
        u3 = self.d3(torch.cat([F.interpolate(b, size=h3.shape[2:], mode="bilinear", align_corners=False), h3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=h2.shape[2:], mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="bilinear", align_corners=False), h1], dim=1))
        return self.hd(u1).squeeze(1)


class UNORey(nn.Module):
    def __init__(self, w=36):
        super().__init__()
        self.fc0 = nn.Conv2d(5, w, 1)
        self.s1, self.w1 = SpectralConv2d(w, w, 16, 16), nn.Conv2d(w, w, 1)
        self.s2, self.w2 = SpectralConv2d(w, w*2, 12, 12), nn.Conv2d(w, w*2, 1)
        self.sb, self.wb = SpectralConv2d(w*2, w*2, 8, 8), nn.Conv2d(w*2, w*2, 1)
        self.u2, self.wu2 = SpectralConv2d(w*4, w, 12, 12), nn.Conv2d(w*4, w, 1)
        self.u1, self.wu1 = SpectralConv2d(w*2, w, 16, 16), nn.Conv2d(w*2, w, 1)
        self.hd = nn.Sequential(nn.Conv2d(w, w*2, 1), nn.GELU(), nn.Conv2d(w*2, 1, 1))

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        x = torch.cat([h.unsqueeze(1), torch.log(a).unsqueeze(1), f.unsqueeze(1)/10.0, gxy.expand(B,-1,-1,-1)], dim=1)
        h1 = F.gelu(self.s1(self.fc0(x)) + self.w1(self.fc0(x)))
        h2 = F.gelu(self.s2(F.avg_pool2d(h1, 2)) + self.w2(F.avg_pool2d(h1, 2)))
        hb = F.gelu(self.sb(F.avg_pool2d(h2, 2)) + self.wb(F.avg_pool2d(h2, 2)))
        u2 = torch.cat([F.interpolate(hb, size=h2.shape[2:], mode="bilinear", align_corners=False), h2], dim=1)
        g2 = F.gelu(self.u2(u2) + self.wu2(u2))
        u1 = torch.cat([F.interpolate(g2, size=h1.shape[2:], mode="bilinear", align_corners=False), h1], dim=1)
        return self.hd(F.gelu(self.u1(u1) + self.wu1(u1))).squeeze(1)


class DirectFNORey(nn.Module):
    def __init__(self, soft_kkt=False):
        super().__init__()
        self.soft_kkt = soft_kkt
        self.net = FNO2dBackbone(5, 2 if soft_kkt else 1, width=48, modes=16, n_layers=4)

    def forward(self, h, a, f, gxy):
        B = h.shape[0]
        out = self.net(torch.cat([h.unsqueeze(1), torch.log(a).unsqueeze(1), f.unsqueeze(1)/10.0, gxy.expand(B,-1,-1,-1)], dim=1))
        if self.soft_kkt: return out[:, 0], F.softplus(out[:, 1]) * 10.0
        return out[:, 0]


class SchurKKTNORey(nn.Module):
    def __init__(self, rank=128, width=48):
        super().__init__()
        self.rank = rank
        self.net = FNO2dBackbone(4, rank + 1, width=width, modes=16, n_layers=4)
        nn.init.zeros_(self.net.fc2.weight); nn.init.zeros_(self.net.fc2.bias)
        self.register_buffer("Phi0_c", eval_dirichlet_prior_continuous(make_grid_t(N_G), rank))

    def predict_op(self, h, a, gxy):
        B = a.shape[0]; N = N_G * N_G; hs = 1.0 / (N_G + 1)
        log_a = torch.log(a); a_geo = torch.exp(log_a.mean(dim=(1, 2), keepdim=True))
        out = self.net(torch.cat([h.unsqueeze(1), log_a.unsqueeze(1), gxy.expand(B, -1, -1, -1)], dim=1))
        inv_sq = (1.0 / torch.sqrt(a_geo)).reshape(B, 1, 1)
        inv_a = (1.0 / a_geo).reshape(B, 1)
        dPhi = out[:, :self.rank].reshape(B, self.rank, N).transpose(1, 2)
        Phi = hs * (self.Phi0_c.unsqueeze(0) * inv_sq + 0.18 * dPhi)
        s = (hs * hs) * (0.14 * inv_a * F.softplus(out[:, self.rank].reshape(B, N) + 0.5413) + 1e-4)
        return Phi, s

    def forward(self, h, a, f, gxy, exact_f64=True):
        B = a.shape[0]; N = N_G * N_G
        Phi, s = self.predict_op(h, a, gxy)
        p0, ps, ls, cav = solve_spd_lcp_woodbury_pdas(Phi, s, f.reshape(B, N), torch.zeros(B, N, device=f.device), exact_f64=exact_f64)
        return p0.reshape(B, N_G, N_G), ps.reshape(B, N_G, N_G), ls.reshape(B, N_G, N_G), cav.reshape(B, N_G, N_G), Phi, s


def train_b(mod, ds_tr, ds_va, gxy, soft=False, epochs=120, bs=32):
    opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    h, a, f, p, l = [ds_tr[k].to(DEVICE) for k in ("h","a","f","p","lam")]
    hv, av, fv, pv = [ds_va[k].to(DEVICE) for k in ("h","a","f","p")]
    bv = 1e9; bst = None
    for ep in range(1, epochs + 1):
        mod.train(); pm = torch.randperm(len(h), device=DEVICE)
        for i in range(0, len(h), bs):
            ix = pm[i:i+bs]; opt.zero_grad()
            if not soft: loss = rel_l2(mod(h[ix], a[ix], f[ix], gxy), p[ix])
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


def train_s(ds_tr, ds_va, gxy, epochs=120, bs=32):
    mod = SchurKKTNORey(128, 48).to(DEVICE)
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
            Bc = ab.shape[0]; np_ = 6
            vp = make_probes(Bc, np_, N_G, DEVICE)
            Kv = apply_K_torch(ab.unsqueeze(1).expand(-1, np_, -1, -1).reshape(Bc*np_, N_G, N_G), vp.reshape(Bc*np_, N_G, N_G)).reshape(Bc, np_, N)
            Gv = torch.bmm(Phi, torch.bmm(Phi.transpose(1, 2), Kv.transpose(1, 2))).transpose(1, 2) + s.unsqueeze(1) * Kv
            vf = vp.reshape(Bc, np_, N)
            l_inv = ((Gv - vf).norm(dim=2) / vf.norm(dim=2).clamp_min(1e-8)).mean()
            loss = rel_l2(pp, p[ix]) + 0.30*rel_l2(lp, l[ix]) + 0.40*rel_l2(p0p, p0[ix]) + 0.90*l_inv
            loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
        sc.step()
        if ep % 15 == 0 or ep == epochs:
            mod.eval()
            with torch.no_grad():
                _, po, _, _, _, _ = mod(hv, av, fv, gxy, exact_f64=True)
                ve = float(rel_l2(po, pv.to(torch.float64)).item())
                if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(bst); return mod


def eval_rey(name, mod, sd, gxy, mode, bs=50):
    mod.eval(); N_t = len(sd["h"])
    p_es, w_es = [], []; tp = fp = fn = 0; mk = 0.0; mneg = 0.0
    with torch.no_grad():
        hw, aw, fw = sd["h"][:2].to(DEVICE), sd["a"][:2].to(DEVICE), sd["f"][:2].to(DEVICE)
        if mode == "schur": mod(hw, aw, fw, gxy, exact_f64=True)
        else: mod(hw, aw, fw, gxy)
    torch.cuda.synchronize(); t_inf = 0.0
    with torch.no_grad():
        for i in range(0, N_t, bs):
            h, a, f = sd["h"][i:i+bs].to(DEVICE), sd["a"][i:i+bs].to(DEVICE), sd["f"][i:i+bs].to(DEVICE)
            pg, cg = sd["p"][i:i+bs].to(DEVICE).to(torch.float64), sd["cav"][i:i+bs].to(DEVICE)
            a64, f64 = a.to(torch.float64), f.to(torch.float64)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            if mode == "direct":
                pp = mod(h, a, f, gxy).to(torch.float64); lp = torch.clamp(apply_K_torch(a64, pp) - f64, 0.0); cp = (pp <= 1e-4)
            elif mode == "posthoc":
                pr = mod(h, a, f, gxy).to(torch.float64); pp = torch.clamp(pr, 0.0); lp = torch.clamp(apply_K_torch(a64, pp) - f64, 0.0); cp = (pr <= 0.0)
            elif mode == "soft_kkt":
                ppr, lpr = mod(h, a, f, gxy); pp, lp = ppr.to(torch.float64), lpr.to(torch.float64); cp = (lp > 0.1) | (pp <= 1e-4)
            else:
                _, pp, lp, cp, _, _ = mod(h, a, f, gxy, exact_f64=True)
            torch.cuda.synchronize(); t_inf += time.perf_counter() - t0
            p_es.append(((pp - pg).flatten(1).norm(dim=1) / pg.flatten(1).norm(dim=1).clamp_min(1e-8)).cpu().numpy())
            w_es.append(((pp.mean((1,2)) - pg.mean((1,2))).abs() / pg.mean((1,2)).abs().clamp_min(1e-8)).cpu().numpy())
            neg = float(torch.clamp(-pp, 0.0).max()); mneg = max(mneg, neg)
            mk = max(mk, neg, float(torch.clamp(-lp, 0.0).max()), float((lp * pp).abs().max()))
            tp += int((cp & cg).sum()); fp += int((cp & (~cg)).sum()); fn += int(((~cp) & cg).sum())
    ms = 1000.0 * t_inf / N_t
    return {
        "model": name, "p_rel_l2_pct": 100.0*float(np.concatenate(p_es).mean()),
        "load_cap_err_pct": 100.0*float(np.concatenate(w_es).mean()),
        "cav_f1_pct": 100.0 * 2*tp / max(2*tp+fp+fn, 1),
        "max_neg_p": mneg, "max_kkt_viol": mk, "gpu_ms": ms, "cpu_ms": sd["cpu_ms"], "speedup": sd["cpu_ms"] / max(ms, 1e-6),
    }


def main():
    t0 = time.perf_counter()
    print(f"=== FULL PAPER BM3: 64x64 REYNOLDS HYDRODYNAMIC CAVITATION VI (3 SEEDS) on {torch.cuda.get_device_name(0)} ===")
    ds = get_ds(); gxy = make_grid_t(N_G)
    out_csv = RES_DIR / "full_bm3_reynolds_3seeds.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done_seeds = set(int(r["seed"]) for r in rows)
    viz_done = (RES_DIR / "full_bm3_viz_samples.npz").exists()

    for seed in SEEDS:
        if seed in done_seeds:
            print(f"  [BM3 Seed {seed}] Already saved, skipping.")
            continue
        set_seed(seed); ts = time.perf_counter()
        m_don = train_b(DeepONetRey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_un  = train_b(UNetRey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_fno = train_b(DirectFNORey(False).to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_uno = train_b(UNORey().to(DEVICE), ds["train"], ds["val"], gxy, False)
        m_sk  = train_b(DirectFNORey(True).to(DEVICE), ds["train"], ds["val"], gxy, True)
        m_sch = train_s(ds["train"], ds["val"], gxy)
        print(f"  [BM3 Seed {seed}] Trained 6 backbones in {time.perf_counter()-ts:.1f}s")
        for sp_k in ("id", "ood_3xspeed", "ood_ecc", "ood_tex"):
            for mn, md, mo in [("DeepONet", m_don, "direct"), ("U-Net", m_un, "direct"), ("FNO-2D", m_fno, "direct"),
                               ("U-NO", m_uno, "direct"), ("PostHoc-ReLU-FNO", m_fno, "posthoc"),
                               ("Soft-KKT-FNO", m_sk, "soft_kkt"), ("Schur-KKT-NO (Ours)", m_sch, "schur")]:
                r = eval_rey(mn, md, ds[sp_k], gxy, mo); r["seed"] = seed; r["split"] = sp_k; rows.append(r)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"  [BM3 Seed {seed}] Incrementally saved {out_csv.name} ({len(rows)} rows)")
        if not viz_done:
            with torch.no_grad():
                sl = slice(0, 3)
                hs, as_, fs = ds["ood_tex"]["h"][sl].to(DEVICE), ds["ood_tex"]["a"][sl].to(DEVICE), ds["ood_tex"]["f"][sl].to(DEVICE)
                ps_sk, _ = m_sk(hs, as_, fs, gxy)
                _, ps_sch, _, cs_sch, _, _ = m_sch(hs, as_, fs, gxy, exact_f64=True)
                np.savez_compressed(
                    RES_DIR / "full_bm3_viz_samples.npz",
                    h=ds["ood_tex"]["h"][sl].numpy(), p_gt=ds["ood_tex"]["p"][sl].numpy(), cav_gt=ds["ood_tex"]["cav"][sl].numpy(),
                    p_fno=m_fno(hs, as_, fs, gxy).cpu().numpy(), p_soft=ps_sk.cpu().numpy(),
                    p_schur=ps_sch.cpu().numpy().astype(np.float32), cav_schur=cs_sch.cpu().numpy(),
                )
            viz_done = True

    df = pd.DataFrame(rows); df.to_csv(RES_DIR / "full_bm3_reynolds_3seeds.csv", index=False)
    print(df.groupby(["split", "model"]).agg(p=("p_rel_l2_pct","mean"), p_sd=("p_rel_l2_pct","std"),
          W=("load_cap_err_pct","mean"), f1=("cav_f1_pct","mean"), kkt=("max_kkt_viol","max"), spd=("speedup","mean")).to_string())
    print(f"\n[DONE BM3] Total wall time = {(time.perf_counter()-t0)/60:.1f} min!")


if __name__ == "__main__":
    main()
