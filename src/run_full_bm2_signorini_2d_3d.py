#!/usr/bin/env python3
"""
Full-Paper Benchmark 2 (Nature Computational Science):
2D High-Res (49x25) & TRUE 3D (13x13x7) Heterogeneous Elastic Signorini Unilateral Contact VI (3 Seeds)
=======================================================================================================
Part 2A (2D Plane-Strain, 49x25 = 2,450 DOFs, m=49 contact boundary nodes):
  - 6 Models x 3 Seeds: DeepONet, U-Net, FNO-2D, PostHoc-Clamp-FNO, Soft-KKT-FNO, Schur-KKT-NO (r=49)
  - Splits: ID (Hertz), OOD-3x, OOD-5x, OOD-Hard (3x + Flat Rigid Punch, Sharp V-Wedge, Double-Tooth Stamp)
Part 2B (TRUE 3D Q1 Hexahedral Elasticity, 13x13x7 = 3,549 DOFs, m=169 3D top-face contact nodes):
  - 5 Models x 3 Seeds: 3D-UNet, FNO-3D, PostHoc-Clamp-FNO3D, Soft-KKT-FNO3D, 3D Schur-KKT-NO (r=64)
  - Splits: ID (3D Ellipsoidal Hertz), OOD-3x, OOD-Hard (3x + 3D Flat Cylinder Punch, 3D Pyramid, 3D Dual-Boss/Cross Stamp!)
  - Evaluates 3D vector displacement Rel-L2, 3D von Mises stress Rel-L2, 3D contact traction lam,
    3D contact-patch Active-Set F1, Exact 3D Signorini KKT (<1e-13), and GPU speedup vs 3D SuperLU FEM!
"""

import time
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (42, 43, 44)
NU = 0.30


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rel_l2(p, t):
    return ((p - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1).clamp_min(1e-8)).mean()


# -----------------------------------------------------------------------------
# Shared Batched Exact SPD-LCP Solver (Exact IFT Backward Pass, Float64 at Eval!)
# -----------------------------------------------------------------------------
def solve_batched_boundary_lcp(G_in: torch.Tensor, b_in: torch.Tensor, max_pdas: int = 20, exact_f64: bool = True):
    dtype = torch.float64 if exact_f64 else G_in.dtype
    G = 0.5 * (G_in.to(dtype) + G_in.to(dtype).transpose(1, 2))
    b = b_in.to(dtype)
    B, m, _ = G.shape
    eye_m = torch.eye(m, dtype=dtype, device=G.device).unsqueeze(0)
    jit = 1e-13 if exact_f64 else 1e-6

    with torch.no_grad():
        c_sc = 1.0 / G.diagonal(dim1=1, dim2=2).mean(dim=1, keepdim=True).clamp_min(1e-8)
        mask = (b > 0.0)
        conv = torch.zeros(B, dtype=torch.bool, device=G.device)
        for _ in range(max_pdas):
            mf = mask.to(dtype)
            A_eff = G * (mf.unsqueeze(2) * mf.unsqueeze(1)) + torch.diag_embed(1.0 - mf)
            L = torch.linalg.cholesky(A_eff + jit * eye_m)
            lam = torch.cholesky_solve((b * mf).unsqueeze(-1), L).squeeze(-1) * mf
            gap = torch.bmm(G, lam.unsqueeze(-1)).squeeze(-1) - b
            new_m = (lam - c_sc * gap) > 0.0
            done = (new_m == mask).all(dim=1)
            conv = conv | done
            if conv.all():
                break
            mask = torch.where(conv.unsqueeze(1), mask, new_m)

        if not conv.all():
            bad = torch.where(~conv)[0]
            Gb, bb, cb = G[bad], b[bad], c_sc[bad]
            ev_max = torch.linalg.eigvalsh(Gb)[:, -1:].clamp_min(1e-8)
            alpha = 1.0 / ev_max
            lb = torch.zeros_like(bb)
            for _ in range(90):
                grad = torch.bmm(Gb, lb.unsqueeze(-1)).squeeze(-1) - bb
                ln = torch.clamp(lb - alpha * grad, min=0.0)
                dl = ln - lb; dg = torch.bmm(Gb, dl.unsqueeze(-1)).squeeze(-1)
                alpha = torch.clamp((dl * dl).sum(1, keepdim=True) / (dl * dg).sum(1, keepdim=True).clamp_min(1e-18),
                                    min=0.05 / ev_max, max=20.0 / ev_max)
                lb = ln
            gap_b = torch.bmm(Gb, lb.unsqueeze(-1)).squeeze(-1) - bb
            mb = (lb - cb * gap_b) > 0.0
            for _ in range(6):
                mf = mb.to(dtype)
                A_eff = Gb * (mf.unsqueeze(2) * mf.unsqueeze(1)) + torch.diag_embed(1.0 - mf)
                L = torch.linalg.cholesky(A_eff + jit * eye_m)
                lb = torch.cholesky_solve((bb * mf).unsqueeze(-1), L).squeeze(-1) * mf
                gap_b = torch.bmm(Gb, lb.unsqueeze(-1)).squeeze(-1) - bb
                mn = (lb - cb * gap_b) > 0.0
                if (mn == mb).all():
                    break
                mb = mn
            mask[bad] = mb

    # Single differentiable Cholesky solve on converged active set A* (Exact IFT!)
    mf = mask.to(dtype)
    A_eff = G * (mf.unsqueeze(2) * mf.unsqueeze(1)) + torch.diag_embed(1.0 - mf)
    L = torch.linalg.cholesky(A_eff + jit * eye_m)
    lam_star = torch.cholesky_solve((b * mf).unsqueeze(-1), L).squeeze(-1) * mf
    return lam_star, mask


# =============================================================================
# PART 2A: 2D HIGH-RES SIGNORINI ELASTIC CONTACT (49 x 25 = 2,450 DOFs, m = 49)
# =============================================================================
NX2, NY2 = 49, 25
LX2, LY2 = 1.0, 0.5
NDOF2 = 2 * NX2 * NY2


def build_topo_2d():
    hx, hy = LX2 / (NX2 - 1), LY2 / (NY2 - 1)
    cf = 1.0 / ((1.0 + NU) * (1.0 - 2.0 * NU))
    D0 = cf * np.array([[1.0 - NU, NU, 0.0], [NU, 1.0 - NU, 0.0], [0.0, 0.0, 0.5 * (1.0 - 2.0 * NU)]], dtype=np.float64)
    nat = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64)

    def bmat(xi, eta):
        dx = 0.25 * nat[:, 0] * (1.0 + nat[:, 1] * eta) * (2.0 / hx)
        dy = 0.25 * nat[:, 1] * (1.0 + nat[:, 0] * xi) * (2.0 / hy)
        B = np.zeros((3, 8), dtype=np.float64)
        for a in range(4):
            B[0, 2*a] = dx[a]; B[1, 2*a+1] = dy[a]; B[2, 2*a] = dy[a]; B[2, 2*a+1] = dx[a]
        return B

    K0 = np.zeros((8, 8), dtype=np.float64)
    gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
    for xi in gp:
        for eta in gp:
            B = bmat(xi, eta)
            K0 += (B.T @ D0 @ B) * (0.25 * hx * hy)
    K0 = 0.5 * (K0 + K0.T)
    DB_c = D0 @ bmat(0.0, 0.0)

    edof = []
    for j in range(NY2 - 1):
        for i in range(NX2 - 1):
            n0, n1, n2, n3 = j*NX2+i, j*NX2+i+1, (j+1)*NX2+i+1, (j+1)*NX2+i
            edof.append([2*n0, 2*n0+1, 2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n3, 2*n3+1])
    edof = np.asarray(edof, dtype=np.int32)
    ii, jj = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    rows, cols = edof[:, ii].ravel(), edof[:, jj].ravel()

    bot = np.arange(NX2); top = (NY2 - 1) * NX2 + np.arange(NX2)
    fixed = np.sort(np.concatenate([2 * bot, 2 * bot + 1]))
    fmask = np.ones(NDOF2, dtype=bool); fmask[fixed] = False
    fd = np.where(fmask)[0]
    d2f = np.full(NDOF2, -1, dtype=np.int32); d2f[fd] = np.arange(len(fd))
    Y, X = np.meshgrid(np.linspace(0, LY2, NY2), np.linspace(0, LX2, NX2), indexing="ij")
    return {"K0": K0, "DB_c": DB_c, "edof": edof, "rows": rows, "cols": cols,
            "top_nodes": top, "fd": fd, "top_uy_f": d2f[2*top+1], "X": X, "Y": Y}


def _gen_2d_chunk(args):
    start_i, count, base_seed, load_scale, ood_shape = args
    topo = build_topo_2d()
    X, Y = topo["X"], topo["Y"]; xs = X[0, :]
    fd = topo["fd"]; nf = len(fd); ty = topo["top_uy_f"]
    B_t = np.zeros((nf, NX2), dtype=np.float64); B_t[ty, np.arange(NX2)] = 1.0

    E_a = np.empty((count, NY2, NX2), dtype=np.float32)
    F_a = np.empty((count, NX2), dtype=np.float32)
    PSI = np.empty((count, NX2), dtype=np.float32)
    U0  = np.empty((count, NY2, NX2, 2), dtype=np.float32)
    U   = np.empty((count, NY2, NX2, 2), dtype=np.float32)
    LAM = np.empty((count, NX2), dtype=np.float32)
    ACT = np.empty((count, NX2), dtype=np.bool_)
    G_a = np.empty((count, NX2, NX2), dtype=np.float32)
    ZR  = np.empty((count, NX2, 8), dtype=np.float32)
    ZY  = np.empty((count, 8, NY2, NX2, 2), dtype=np.float32)
    max_kkt = 0.0; t0 = time.perf_counter()

    for li in range(count):
        gi = start_i + li
        rng = np.random.default_rng(base_seed + gi * 23)
        g = np.zeros_like(X)
        for kx in range(1, 5):
            for ky in range(1, 4):
                g += rng.normal(0.0, 0.55 / ((kx**2 + ky**2) ** 0.9)) * np.sin(kx*np.pi*X + rng.uniform(0, 2*np.pi)) * np.cos(ky*np.pi*Y/LY2 + rng.uniform(0, 2*np.pi))
        g += rng.uniform(-0.45, 0.45) * (Y / LY2 - 0.5)
        g -= g.mean()
        E2 = np.exp(np.clip(g, -1.35, 1.35))

        f_top = (rng.uniform(0.004, 0.020) * np.sin(np.pi * xs) + rng.normal(0.0, 0.005) * np.sin(2*np.pi*xs)) * load_scale
        depth = rng.uniform(0.035, 0.085) * load_scale
        cx = rng.uniform(0.32, 0.68)
        if not ood_shape:
            psi = -depth + ((xs - cx) ** 2) / (2.0 * rng.uniform(0.35, 0.85)) * load_scale
        else:
            kd = gi % 3
            if kd == 0:
                psi = -depth + 2.2 * np.maximum(np.abs(xs - cx) - rng.uniform(0.14, 0.24), 0.0) * load_scale
            elif kd == 1:
                psi = -depth + rng.uniform(0.30, 0.55) * np.abs(xs - cx) * load_scale
            else:
                c1, c2 = rng.uniform(0.24, 0.36), rng.uniform(0.64, 0.76)
                psi = np.minimum(-depth + 0.55 * ((xs - c1) ** 2) / 0.14 * load_scale,
                                 -depth * rng.uniform(0.85, 1.05) + 0.55 * ((xs - c2) ** 2) / 0.14 * load_scale)

        Ee = 0.25 * (E2[:-1, :-1] + E2[:-1, 1:] + E2[1:, 1:] + E2[1:, :-1]).ravel()
        K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                          shape=(NDOF2, NDOF2), dtype=np.float64).tocsc()
        lu = splu(K[fd, :][:, fd].tocsc())
        Z_f = lu.solve(B_t)
        G = 0.5 * (Z_f[ty, :] + Z_f[ty, :].T)
        f_full = np.zeros(NDOF2, dtype=np.float64); f_full[2 * topo["top_nodes"] + 1] = f_top
        u0_f = lu.solve(f_full[fd])
        b = u0_f[ty] - psi

        c_sc = 1.0 / max(float(np.diag(G).mean()), 1e-12)
        act = (b > 0.0); lam = np.zeros(NX2, dtype=np.float64)
        for _ in range(25):
            lam[:] = 0.0
            if act.any():
                idx = np.where(act)[0]; lam[idx] = np.linalg.solve(G[np.ix_(idx, idx)], b[idx])
            na = (lam - c_sc * (G @ lam - b)) > 0.0
            if np.array_equal(na, act): break
            act = na
        u_f = u0_f - Z_f @ lam
        u0_fl = np.zeros(NDOF2); u0_fl[fd] = u0_f
        u_fl  = np.zeros(NDOF2); u_fl[fd]  = u_f
        gap = psi - u_fl[2 * topo["top_nodes"] + 1]
        max_kkt = max(max_kkt, float(np.maximum(-gap, 0.0).max()), float(np.maximum(-lam, 0.0).max()), float(np.abs(lam * gap).max()))

        Rp = rng.standard_normal((NX2, 8)); Rp /= np.maximum(np.linalg.norm(Rp, axis=0, keepdims=True), 1e-8)
        Zf_R = Z_f @ Rp
        Yp = np.zeros((8, NDOF2), dtype=np.float64); Yp[:, fd] = Zf_R.T

        E_a[li] = E2; F_a[li] = f_top; PSI[li] = psi
        U0[li] = u0_fl.reshape(NY2, NX2, 2); U[li] = u_fl.reshape(NY2, NX2, 2)
        LAM[li] = lam; ACT[li] = act; G_a[li] = G; ZR[li] = Rp; ZY[li] = Yp.reshape(8, NY2, NX2, 2)
    return E_a, F_a, PSI, U0, U, LAM, ACT, G_a, ZR, ZY, max_kkt, time.perf_counter() - t0


def gen_2d_split(n_s: int, seed: int, scale: float, ood_sh: bool, nw: int = 10):
    per = (n_s + nw - 1) // nw
    ch = [(w*per, min(per, n_s-w*per), seed, scale, ood_sh) for w in range(nw) if w*per < n_s]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_2d_chunk, ch))
    return {
        "E": torch.from_numpy(np.concatenate([o[0] for o in outs])),
        "f": torch.from_numpy(np.concatenate([o[1] for o in outs])),
        "psi": torch.from_numpy(np.concatenate([o[2] for o in outs])),
        "u0": torch.from_numpy(np.concatenate([o[3] for o in outs])),
        "u": torch.from_numpy(np.concatenate([o[4] for o in outs])),
        "lam": torch.from_numpy(np.concatenate([o[5] for o in outs])),
        "act": torch.from_numpy(np.concatenate([o[6] for o in outs])),
        "G": torch.from_numpy(np.concatenate([o[7] for o in outs])),
        "Z_R": torch.from_numpy(np.concatenate([o[8] for o in outs])),
        "Z_Y": torch.from_numpy(np.concatenate([o[9] for o in outs])),
        "gt_kkt": max(o[10] for o in outs),
        "cpu_ms": 1000.0 * sum(o[11] for o in outs) / n_s,
    }


def vm_2d(topo, E2, u2):
    Ee = 0.25 * (E2[:-1, :-1] + E2[:-1, 1:] + E2[1:, 1:] + E2[1:, :-1]).ravel()
    sig = Ee[:, None] * (u2.reshape(-1)[topo["edof"]] @ topo["DB_c"].T)
    sxx, syy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]; szz = NU * (sxx + syy)
    return np.sqrt(np.maximum(0.5 * ((sxx-syy)**2 + (syy-szz)**2 + (szz-sxx)**2) + 3.0*sxy**2, 1e-16))


# 2D Architectures
class SpecConv2dRect(nn.Module):
    def __init__(self, ci, co, m1, m2):
        super().__init__()
        self.ci, self.co, self.m1, self.m2 = ci, co, m1, m2
        sc = 1.0 / (ci * co)
        self.w1 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        xf = torch.fft.rfft2(x)
        of = torch.zeros(B, self.co, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        of[:, :, :self.m1, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], self.w1)
        of[:, :, -self.m1:, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], self.w2)
        return torch.fft.irfft2(of, s=(H, W))


class FNO2dRect(nn.Module):
    def __init__(self, in_ch, out_ch, width=48, m1=10, m2=16, n_layers=4):
        super().__init__()
        self.fc0 = nn.Conv2d(in_ch, width, 1)
        self.cs = nn.ModuleList([SpecConv2dRect(width, width, m1, m2) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        mid = max(width * 2, out_ch)
        self.fc1 = nn.Conv2d(width, mid, 1); self.fc2 = nn.Conv2d(mid, out_ch, 1)

    def forward(self, x):
        h = self.fc0(x)
        for c, w in zip(self.cs, self.ws): h = F.gelu(c(h) + w(h))
        return self.fc2(F.gelu(self.fc1(h)))


class DeepONet2DSig(nn.Module):
    def __init__(self, p=128):
        super().__init__()
        self.br = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 6)), nn.Flatten(), nn.Linear(64*24, 256), nn.GELU(), nn.Linear(256, 2*p)
        )
        self.tr = nn.Sequential(nn.Linear(10, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, p))
        self.p = p

    def forward(self, E, f, psi, gxy, ym):
        B = E.shape[0]
        x = torch.cat([torch.log(E).unsqueeze(1), f[:,None,None,:].expand(B,1,NY2,NX2)*10, psi[:,None,None,:].expand(B,1,NY2,NX2)*10], dim=1)
        bv = self.br(x).reshape(B, 2, self.p)
        xy = gxy[0].permute(1, 2, 0).reshape(-1, 2)
        pe = torch.cat([xy, torch.sin(math.pi*xy), torch.cos(math.pi*xy), torch.sin(2*math.pi*xy), torch.cos(2*math.pi*xy)], dim=-1)
        tm = self.tr(pe)
        u = torch.einsum("bcp,np->bnc", bv, tm).reshape(B, NY2, NX2, 2)
        return u * ym


class UNet2DSig(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.e1, self.e2, self.e3 = blk(5, base), blk(base, base*2), blk(base*2, base*4)
        self.d2, self.d1 = blk(base*6, base*2), blk(base*3, base)
        self.hd = nn.Conv2d(base, 2, 1)

    def forward(self, E, f, psi, gxy, ym):
        B = E.shape[0]
        x = torch.cat([torch.log(E).unsqueeze(1), f[:,None,None,:].expand(B,1,NY2,NX2)*10, psi[:,None,None,:].expand(B,1,NY2,NX2)*10, gxy.expand(B,-1,-1,-1)], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool2d(h1, 2)); h3 = self.e3(F.avg_pool2d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[2:], mode="bilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="bilinear", align_corners=False), h1], dim=1))
        return self.hd(u1).permute(0, 2, 3, 1) * ym


class DirectFNO2DSig(nn.Module):
    def __init__(self, soft_kkt=False):
        super().__init__()
        self.soft_kkt = soft_kkt
        self.net = FNO2dRect(5, 2, width=48)
        if soft_kkt:
            self.lh = nn.Sequential(nn.Conv1d(4, 32, 3, padding=1), nn.GELU(), nn.Conv1d(32, 1, 1))

    def forward(self, E, f, psi, gxy, ym):
        B = E.shape[0]
        x = torch.cat([torch.log(E).unsqueeze(1), f[:,None,None,:].expand(B,1,NY2,NX2)*10, psi[:,None,None,:].expand(B,1,NY2,NX2)*10, gxy.expand(B,-1,-1,-1)], dim=1)
        u = self.net(x).permute(0, 2, 3, 1) * ym
        if self.soft_kkt:
            tin = torch.stack([u[:, -1, :, 1]*10, psi*10, f*10, torch.log(E[:, -1, :])], dim=1)
            return u, F.softplus(self.lh(tin).squeeze(1)) * 0.2
        return u


class SchurKKTNO2DSig(nn.Module):
    def __init__(self, rank=49, width=48):
        super().__init__()
        self.rank = rank
        self.net = FNO2dRect(3, 2 * rank + 2, width=width)

    def predict_op(self, E, gxy, ym, exact_f64=False):
        B = E.shape[0]
        out = self.net(torch.cat([torch.log(E).unsqueeze(1), gxy.expand(B, -1, -1, -1)], dim=1))
        Phi = out[:, :2*self.rank].reshape(B, self.rank, 2, NY2, NX2).permute(0, 3, 4, 2, 1) * ym.unsqueeze(-1) * 0.12
        s = (F.softplus(out[:, 2*self.rank:]).permute(0, 2, 3, 1) * 0.04 + 1e-6) * ym
        if exact_f64: Phi, s = Phi.to(torch.float64), s.to(torch.float64)
        L = Phi[:, -1, :, 1, :]
        G = torch.bmm(L, L.transpose(1, 2)) + torch.diag_embed(s[:, -1, :, 1])
        return Phi, s, L, G

    def apply_Z(self, Phi, s, L, q):
        Ltq = torch.bmm(L.transpose(1, 2), q.unsqueeze(-1)).squeeze(-1)
        u = torch.einsum("byxcr,br->byxc", Phi, Ltq).clone()
        u[:, -1, :, 1] += s[:, -1, :, 1] * q
        return u

    def forward(self, E, f, psi, gxy, ym, exact_f64=True):
        Phi, s, L, G = self.predict_op(E, gxy, ym, exact_f64=exact_f64)
        ft, pt = f.to(Phi.dtype), psi.to(Phi.dtype)
        b = torch.bmm(G, ft.unsqueeze(-1)).squeeze(-1) - pt
        lam, act = solve_batched_boundary_lcp(G, b, exact_f64=exact_f64)
        return self.apply_Z(Phi, s, L, ft), self.apply_Z(Phi, s, L, ft - lam), lam, act, Phi, s, L, G


# =============================================================================
# PART 2B: TRUE 3D HETEROGENEOUS SIGNORINI ELASTIC CONTACT (13x13x7, m = 169!)
# =============================================================================
NX3, NY3, NZ3 = 13, 13, 7
LX3, LY3, LZ3 = 1.0, 1.0, 0.5
N_NOD3 = NX3 * NY3 * NZ3      # 1,183
N_DOF3 = 3 * N_NOD3           # 3,549
M_CONT3 = NX3 * NY3           # 169 3D top-face unilateral contact nodes!


def build_topo_3d():
    hx, hy, hz = LX3 / (NX3 - 1), LY3 / (NY3 - 1), LZ3 / (NZ3 - 1)
    lam = NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
    mu = 1.0 / (2.0 * (1.0 + NU))
    C0 = np.zeros((6, 6), dtype=np.float64)
    C0[:3, :3] = lam
    for d in range(3): C0[d, d] += 2.0 * mu; C0[3 + d, 3 + d] = mu

    nat = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=np.float64)
    def bmat(xi, eta, zeta):
        dx = 0.125 * nat[:,0] * (1+nat[:,1]*eta) * (1+nat[:,2]*zeta) * (2.0/hx)
        dy = 0.125 * nat[:,1] * (1+nat[:,0]*xi)  * (1+nat[:,2]*zeta) * (2.0/hy)
        dz = 0.125 * nat[:,2] * (1+nat[:,0]*xi)  * (1+nat[:,1]*eta)  * (2.0/hz)
        B = np.zeros((6, 24), dtype=np.float64)
        for a in range(8):
            c = 3*a
            B[0,c]=dx[a]; B[1,c+1]=dy[a]; B[2,c+2]=dz[a]
            B[3,c]=dy[a]; B[3,c+1]=dx[a]
            B[4,c+1]=dz[a]; B[4,c+2]=dy[a]
            B[5,c]=dz[a]; B[5,c+2]=dx[a]
        return B

    K0 = np.zeros((24, 24), dtype=np.float64)
    gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
    detJ = hx * hy * hz / 8.0
    for xi in gp:
        for eta in gp:
            for zeta in gp:
                B = bmat(xi, eta, zeta)
                K0 += (B.T @ C0 @ B) * detJ
    K0 = 0.5 * (K0 + K0.T)
    DB_c = C0 @ bmat(0.0, 0.0, 0.0)

    # Node indexing: k * (NY3 * NX3) + j * NX3 + i
    def nid(k, j, i): return k * (NY3 * NX3) + j * NX3 + i
    edof = []
    for k in range(NZ3 - 1):
        for j in range(NY3 - 1):
            for i in range(NX3 - 1):
                ns = [nid(k,j,i), nid(k,j,i+1), nid(k,j+1,i+1), nid(k,j+1,i),
                      nid(k+1,j,i), nid(k+1,j,i+1), nid(k+1,j+1,i+1), nid(k+1,j+1,i)]
                edof.append([3*n+c for n in ns for c in range(3)])
    edof = np.asarray(edof, dtype=np.int32)
    ii, jj = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    rows, cols = edof[:, ii].ravel(), edof[:, jj].ravel()

    bot = np.arange(NY3 * NX3)  # k = 0
    top = (NZ3 - 1) * (NY3 * NX3) + np.arange(NY3 * NX3)  # k = NZ3 - 1
    fixed = np.sort(np.concatenate([3*bot, 3*bot+1, 3*bot+2]))
    fmask = np.ones(N_DOF3, dtype=bool); fmask[fixed] = False
    fd = np.where(fmask)[0]
    d2f = np.full(N_DOF3, -1, dtype=np.int32); d2f[fd] = np.arange(len(fd))
    Z, Y, X = np.meshgrid(np.linspace(0, LZ3, NZ3), np.linspace(0, LY3, NY3), np.linspace(0, LX3, NX3), indexing="ij")
    return {"K0": K0, "DB_c": DB_c, "edof": edof, "rows": rows, "cols": cols,
            "top_nodes": top, "fd": fd, "top_uz_f": d2f[3*top+2], "X": X, "Y": Y, "Z": Z}


def _gen_3d_chunk(args):
    start_i, count, base_seed, load_scale, ood_shape = args
    topo = build_topo_3d()
    X, Y, Z = topo["X"], topo["Y"], topo["Z"]
    X2, Y2 = X[-1], Y[-1]  # (NY3, NX3) top surface coords
    fd = topo["fd"]; nf = len(fd); tz = topo["top_uz_f"]
    B_t = np.zeros((nf, M_CONT3), dtype=np.float64); B_t[tz, np.arange(M_CONT3)] = 1.0

    E_a = np.empty((count, NZ3, NY3, NX3), dtype=np.float32)
    F_a = np.empty((count, NY3, NX3), dtype=np.float32)
    PSI = np.empty((count, NY3, NX3), dtype=np.float32)
    U0  = np.empty((count, NZ3, NY3, NX3, 3), dtype=np.float32)
    U   = np.empty((count, NZ3, NY3, NX3, 3), dtype=np.float32)
    LAM = np.empty((count, NY3, NX3), dtype=np.float32)
    ACT = np.empty((count, NY3, NX3), dtype=np.bool_)
    G_a = np.empty((count, M_CONT3, M_CONT3), dtype=np.float32)
    ZR  = np.empty((count, M_CONT3, 8), dtype=np.float32)
    ZY  = np.empty((count, 8, NZ3, NY3, NX3, 3), dtype=np.float32)
    max_kkt = 0.0; t0 = time.perf_counter()

    for li in range(count):
        gi = start_i + li
        rng = np.random.default_rng(base_seed + gi * 31)
        g = np.zeros_like(X)
        for kx in range(1, 4):
            for ky in range(1, 4):
                for kz in range(1, 3):
                    g += (rng.normal(0.0, 0.45 / ((kx**2 + ky**2 + kz**2) ** 0.9))
                          * np.sin(kx*np.pi*X + rng.uniform(0, 2*np.pi))
                          * np.sin(ky*np.pi*Y + rng.uniform(0, 2*np.pi))
                          * np.cos(kz*np.pi*Z/LZ3 + rng.uniform(0, 2*np.pi)))
        g += rng.uniform(-0.4, 0.4) * (Z / LZ3 - 0.5)
        g -= g.mean()
        E3 = np.exp(np.clip(g, -1.2, 1.2))

        f_top = (rng.uniform(0.002, 0.008) * np.sin(np.pi * X2) * np.sin(np.pi * Y2)) * load_scale
        depth = rng.uniform(0.04, 0.085) * load_scale
        cx, cy = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65)
        if not ood_shape:
            # Smooth 3D ellipsoidal Hertzian indenter
            rx, ry = rng.uniform(0.35, 0.75), rng.uniform(0.35, 0.75)
            psi = -depth + (((X2 - cx) ** 2) / (2 * rx) + ((Y2 - cy) ** 2) / (2 * ry)) * load_scale
        else:
            kd = gi % 3
            if kd == 0:
                # 3D Flat Rigid Cylindrical Punch (circular singular edge!)
                rad = rng.uniform(0.18, 0.28)
                psi = -depth + 1.8 * np.maximum(np.hypot(X2 - cx, Y2 - cy) - rad, 0.0) * load_scale
            elif kd == 1:
                # 3D Sharp Square Pyramid Indenter!
                sl = rng.uniform(0.32, 0.52)
                psi = -depth + sl * np.maximum(np.abs(X2 - cx), np.abs(Y2 - cy)) * load_scale
            else:
                # 3D Dual-Boss Stamp (disconnected 3D contact islands!)
                p1 = -depth + 0.55 * (((X2 - 0.30)**2 + (Y2 - 0.35)**2) / 0.14) * load_scale
                p2 = -depth * rng.uniform(0.85, 1.05) + 0.55 * (((X2 - 0.70)**2 + (Y2 - 0.65)**2) / 0.14) * load_scale
                psi = np.minimum(p1, p2)

        Ee = 0.125 * (E3[:-1,:-1,:-1]+E3[:-1,:-1,1:]+E3[:-1,1:,:-1]+E3[:-1,1:,1:]
                      +E3[1:,:-1,:-1]+E3[1:,:-1,1:]+E3[1:,1:,:-1]+E3[1:,1:,1:]).ravel()
        K = sp.coo_matrix(((Ee[:, None] * topo["K0"].ravel()[None, :]).ravel(), (topo["rows"], topo["cols"])),
                          shape=(N_DOF3, N_DOF3), dtype=np.float64).tocsc()
        lu = splu(K[fd, :][:, fd].tocsc())
        Z_f = lu.solve(B_t)
        G = 0.5 * (Z_f[tz, :] + Z_f[tz, :].T)
        f_full = np.zeros(N_DOF3, dtype=np.float64); f_full[3 * topo["top_nodes"] + 2] = f_top.ravel()
        u0_f = lu.solve(f_full[fd])
        b = u0_f[tz] - psi.ravel()

        c_sc = 1.0 / max(float(np.diag(G).mean()), 1e-12)
        act = (b > 0.0); lam = np.zeros(M_CONT3, dtype=np.float64)
        for _ in range(30):
            lam[:] = 0.0
            if act.any():
                idx = np.where(act)[0]; lam[idx] = np.linalg.solve(G[np.ix_(idx, idx)], b[idx])
            na = (lam - c_sc * (G @ lam - b)) > 0.0
            if np.array_equal(na, act): break
            act = na
        u_f = u0_f - Z_f @ lam
        u0_fl = np.zeros(N_DOF3); u0_fl[fd] = u0_f
        u_fl  = np.zeros(N_DOF3); u_fl[fd]  = u_f
        gap = psi.ravel() - u_fl[3 * topo["top_nodes"] + 2]
        max_kkt = max(max_kkt, float(np.maximum(-gap, 0.0).max()), float(np.maximum(-lam, 0.0).max()), float(np.abs(lam * gap).max()))

        Rp = rng.standard_normal((M_CONT3, 8)); Rp /= np.maximum(np.linalg.norm(Rp, axis=0, keepdims=True), 1e-8)
        Zf_R = Z_f @ Rp
        Yp = np.zeros((8, N_DOF3), dtype=np.float64); Yp[:, fd] = Zf_R.T

        E_a[li] = E3; F_a[li] = f_top; PSI[li] = psi
        U0[li] = u0_fl.reshape(NZ3, NY3, NX3, 3); U[li] = u_fl.reshape(NZ3, NY3, NX3, 3)
        LAM[li] = lam.reshape(NY3, NX3); ACT[li] = act.reshape(NY3, NX3); G_a[li] = G
        ZR[li] = Rp; ZY[li] = Yp.reshape(8, NZ3, NY3, NX3, 3)
    return E_a, F_a, PSI, U0, U, LAM, ACT, G_a, ZR, ZY, max_kkt, time.perf_counter() - t0


def gen_3d_split(n_s: int, seed: int, scale: float, ood_sh: bool, nw: int = 10):
    per = (n_s + nw - 1) // nw
    ch = [(w*per, min(per, n_s-w*per), seed, scale, ood_sh) for w in range(nw) if w*per < n_s]
    with ProcessPoolExecutor(max_workers=len(ch)) as ex:
        outs = list(ex.map(_gen_3d_chunk, ch))
    return {
        "E": torch.from_numpy(np.concatenate([o[0] for o in outs])),
        "f": torch.from_numpy(np.concatenate([o[1] for o in outs])),
        "psi": torch.from_numpy(np.concatenate([o[2] for o in outs])),
        "u0": torch.from_numpy(np.concatenate([o[3] for o in outs])),
        "u": torch.from_numpy(np.concatenate([o[4] for o in outs])),
        "lam": torch.from_numpy(np.concatenate([o[5] for o in outs])),
        "act": torch.from_numpy(np.concatenate([o[6] for o in outs])),
        "G": torch.from_numpy(np.concatenate([o[7] for o in outs])),
        "Z_R": torch.from_numpy(np.concatenate([o[8] for o in outs])),
        "Z_Y": torch.from_numpy(np.concatenate([o[9] for o in outs])),
        "gt_kkt": max(o[10] for o in outs),
        "cpu_ms": 1000.0 * sum(o[11] for o in outs) / n_s,
    }


def vm_3d(topo, E3, u3):
    Ee = 0.125 * (E3[:-1,:-1,:-1]+E3[:-1,:-1,1:]+E3[:-1,1:,:-1]+E3[:-1,1:,1:]
                  +E3[1:,:-1,:-1]+E3[1:,:-1,1:]+E3[1:,1:,:-1]+E3[1:,1:,1:]).ravel()
    sig = Ee[:, None] * (u3.reshape(-1)[topo["edof"]] @ topo["DB_c"].T)
    sxx, syy, szz, sxy, syz, sxz = [sig[:, k] for k in range(6)]
    return np.sqrt(np.maximum(0.5*((sxx-syy)**2+(syy-szz)**2+(szz-sxx)**2)+3.0*(sxy**2+syz**2+sxz**2), 1e-16))


# 3D Architectures
class SpecConv3d(nn.Module):
    def __init__(self, ci, co, m1, m2, m3):
        super().__init__()
        self.ci, self.co, self.m1, self.m2, self.m3 = ci, co, m1, m2, m3
        sc = 1.0 / (ci * co)
        self.w1 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, m3, dtype=torch.cfloat))
        self.w2 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, m3, dtype=torch.cfloat))
        self.w3 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, m3, dtype=torch.cfloat))
        self.w4 = nn.Parameter(sc * torch.randn(ci, co, m1, m2, m3, dtype=torch.cfloat))

    def forward(self, x):
        B, C, D, H, W = x.shape
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        of = torch.zeros(B, self.co, D, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2, m3 = self.m1, self.m2, self.m3
        of[:, :, :m1, :m2, :m3]   = torch.einsum("bizyx,iozyx->bozyx", xf[:, :, :m1, :m2, :m3], self.w1)
        of[:, :, -m1:, :m2, :m3]  = torch.einsum("bizyx,iozyx->bozyx", xf[:, :, -m1:, :m2, :m3], self.w2)
        of[:, :, :m1, -m2:, :m3]  = torch.einsum("bizyx,iozyx->bozyx", xf[:, :, :m1, -m2:, :m3], self.w3)
        of[:, :, -m1:, -m2:, :m3] = torch.einsum("bizyx,iozyx->bozyx", xf[:, :, -m1:, -m2:, :m3], self.w4)
        return torch.fft.irfftn(of, s=(D, H, W), dim=(-3, -2, -1))


class FNO3dBackbone(nn.Module):
    def __init__(self, in_ch, out_ch, width=28, n_layers=4):
        super().__init__()
        self.fc0 = nn.Conv3d(in_ch, width, 1)
        self.cs = nn.ModuleList([SpecConv3d(width, width, 3, 6, 6) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv3d(width, width, 1) for _ in range(n_layers)])
        mid = max(width * 2, min(out_ch, 192))
        self.fc1 = nn.Conv3d(width, mid, 1); self.fc2 = nn.Conv3d(mid, out_ch, 1)

    def forward(self, x):
        h = self.fc0(x)
        for c, w in zip(self.cs, self.ws): h = F.gelu(c(h) + w(h))
        return self.fc2(F.gelu(self.fc1(h)))


class UNet3DSig(nn.Module):
    def __init__(self, base=24):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(nn.Conv3d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                                 nn.Conv3d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())
        self.e1, self.e2, self.e3 = blk(6, base), blk(base, base*2), blk(base*2, base*4)
        self.d2, self.d1 = blk(base*6, base*2), blk(base*3, base)
        self.hd = nn.Conv3d(base, 3, 1)

    def forward(self, E, f, psi, gxyz, zm):
        B = E.shape[0]
        x = torch.cat([torch.log(E).unsqueeze(1), f[:,None,None,:,:].expand(B,1,NZ3,NY3,NX3)*20,
                       psi[:,None,None,:,:].expand(B,1,NZ3,NY3,NX3)*10, gxyz.expand(B,-1,-1,-1,-1)], dim=1)
        h1 = self.e1(x); h2 = self.e2(F.avg_pool3d(h1, (1, 2, 2))); h3 = self.e3(F.avg_pool3d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[2:], mode="trilinear", align_corners=False), h2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=h1.shape[2:], mode="trilinear", align_corners=False), h1], dim=1))
        return self.hd(u1).permute(0, 2, 3, 4, 1) * zm


class DirectFNO3DSig(nn.Module):
    def __init__(self, soft_kkt=False):
        super().__init__()
        self.soft_kkt = soft_kkt
        self.net = FNO3dBackbone(6, 3, width=28, n_layers=4)
        if soft_kkt:
            self.lh = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, E, f, psi, gxyz, zm):
        B = E.shape[0]
        x = torch.cat([torch.log(E).unsqueeze(1), f[:,None,None,:,:].expand(B,1,NZ3,NY3,NX3)*20,
                       psi[:,None,None,:,:].expand(B,1,NZ3,NY3,NX3)*10, gxyz.expand(B,-1,-1,-1,-1)], dim=1)
        u = self.net(x).permute(0, 2, 3, 4, 1) * zm
        if self.soft_kkt:
            tin = torch.stack([u[:, -1, :, :, 2]*10, psi*10, f*20, torch.log(E[:, -1])], dim=1)
            return u, F.softplus(self.lh(tin).squeeze(1)) * 0.1
        return u


class SchurKKTNO3DSig(nn.Module):
    """
    3D Betti-Reciprocal SPD Neural Green-Schur Operator for 3D Heterogeneous Signorini Contact:
      Input: ONLY 3D modulus E(x,y,z) + (x,y,z)! ZERO dependence on 3D indenter psi(x,y) or load f(x,y)!
      Outputs: Phi(E) in R^{(NZ*NY*NX*3) x r}, s(E) > 0 -> Exact 169x169 SPD Boundary Schur G_hat = L L^T + diag(B s)!
    """
    def __init__(self, rank=64, width=28):
        super().__init__()
        self.rank = rank
        self.net = FNO3dBackbone(4, 3 * rank + 3, width=width, n_layers=4)

    def predict_op(self, E, gxyz, zm, exact_f64=False):
        B = E.shape[0]
        out = self.net(torch.cat([torch.log(E).unsqueeze(1), gxyz.expand(B, -1, -1, -1, -1)], dim=1))
        Phi = out[:, :3*self.rank].reshape(B, self.rank, 3, NZ3, NY3, NX3).permute(0, 3, 4, 5, 2, 1) * zm.unsqueeze(-1) * 0.10
        s = (F.softplus(out[:, 3*self.rank:]).permute(0, 2, 3, 4, 1) * 0.04 + 1e-6) * zm
        if exact_f64: Phi, s = Phi.to(torch.float64), s.to(torch.float64)
        L = Phi[:, -1, :, :, 2, :].reshape(B, M_CONT3, self.rank)  # (B, 169, r)
        s_top = s[:, -1, :, :, 2].reshape(B, M_CONT3)
        G = torch.bmm(L, L.transpose(1, 2)) + torch.diag_embed(s_top)  # (B, 169, 169) SPD!
        return Phi, s, L, G

    def apply_Z(self, Phi, s, L, q_flat):
        # q_flat: (B, 169)
        B = q_flat.shape[0]
        Ltq = torch.bmm(L.transpose(1, 2), q_flat.unsqueeze(-1)).squeeze(-1)  # (B, r)
        u = torch.einsum("bzyxcr,br->bzyxc", Phi, Ltq).clone()
        u[:, -1, :, :, 2] += s[:, -1, :, :, 2] * q_flat.reshape(B, NY3, NX3)
        return u

    def forward(self, E, f, psi, gxyz, zm, exact_f64=True):
        B = E.shape[0]
        Phi, s, L, G = self.predict_op(E, gxyz, zm, exact_f64=exact_f64)
        ff = f.reshape(B, M_CONT3).to(Phi.dtype)
        pf = psi.reshape(B, M_CONT3).to(Phi.dtype)
        b = torch.bmm(G, ff.unsqueeze(-1)).squeeze(-1) - pf
        lam, act = solve_batched_boundary_lcp(G, b, exact_f64=exact_f64)
        u0 = self.apply_Z(Phi, s, L, ff)
        u_s = self.apply_Z(Phi, s, L, ff - lam)
        return u0, u_s, lam.reshape(B, NY3, NX3), act.reshape(B, NY3, NX3), Phi, s, L, G


# =============================================================================
# Training & Evaluation Drivers (2D & 3D)
# =============================================================================
def run_part_2a():
    print("\n================ PART 2A: 2D HIGH-RES SIGNORINI CONTACT (49x25, 3 SEEDS) ================")
    cache = DATA_DIR / "full_bm2_signorini_2d.pt"
    topo = build_topo_2d()
    if cache.exists():
        ds = torch.load(cache, weights_only=False)
    else:
        ds = {
            "train":    gen_2d_split(800, 11000, 1.0, False),
            "val":      gen_2d_split(120, 22000, 1.0, False),
            "id":       gen_2d_split(200, 33000, 1.0, False),
            "ood_3x":   gen_2d_split(200, 44000, 3.0, False),
            "ood_5x":   gen_2d_split(200, 55000, 5.0, False),
            "ood_hard": gen_2d_split(200, 66000, 3.0, True),
        }
        for k, v in ds.items():
            nl = float(((v["u"]-v["u0"]).flatten(1).norm(dim=1)/v["u"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
            print(f"  [2D {k:8s}] act={v['act'].float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | gt_kkt={v['gt_kkt']:.1e} | cpu={v['cpu_ms']:.2f} ms")
        torch.save(ds, cache)
        print(f"  Saved {cache.name} ({cache.stat().st_size/1e6:.1f} MB)")

    gxy = torch.tensor(np.stack([topo["X"], topo["Y"]/LY2], axis=0)[None], dtype=torch.float32, device=DEVICE)
    ym = torch.ones((1, NY2, NX2, 2), dtype=torch.float32, device=DEVICE); ym[:, 0] = 0.0

    def train_d2(mod, soft=False, epochs=130, bs=32):
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, u, l = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","u","lam")]
        Ev, fv, pv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                if not soft: loss = rel_l2(mod(E[ix], f[ix], p[ix], gxy, ym), u[ix])
                else:
                    up, lp = mod(E[ix], f[ix], p[ix], gxy, ym)
                    gap = p[ix] - up[:, -1, :, 1]
                    loss = rel_l2(up, u[ix]) + 0.30*rel_l2(lp, l[ix]) + 50.0*F.relu(-gap).pow(2).mean() + 5.0*(lp*F.relu(gap)).abs().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    o = mod(Ev, fv, pv, gxy, ym); uo = o[0] if soft else o
                    ve = float(rel_l2(uo, uv).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def train_s2(epochs=140, bs=32):
        mod = SchurKKTNO2DSig(49, 48).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, u, l, G, ZR, ZY = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","u","lam","G","Z_R","Z_Y")]
        Ev, fv, pv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                _, up, lp, _, Phi, s, L, Gh = mod(E[ix], f[ix], p[ix], gxy, ym, exact_f64=False)
                Yp = torch.stack([mod.apply_Z(Phi, s, L, ZR[ix, :, k]) for k in range(ZR.shape[2])], dim=1)
                loss = rel_l2(up, u[ix]) + 0.35*rel_l2(lp, l[ix]) + 0.50*rel_l2(Gh, G[ix]) + 0.60*rel_l2(Yp, ZY[ix])
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    _, uo, _, _, _, _, _, _ = mod(Ev, fv, pv, gxy, ym, exact_f64=True)
                    ve = float(rel_l2(uo, uv.to(torch.float64)).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def eval_2d(name, mod, sd, mode):
        mod.eval()
        E, f, p = sd["E"].to(DEVICE), sd["f"].to(DEVICE), sd["psi"].to(DEVICE)
        ug, lg, ag = sd["u"].to(DEVICE).to(torch.float64), sd["lam"].to(DEVICE).to(torch.float64), sd["act"].to(DEVICE)
        p64 = p.to(torch.float64)
        with torch.no_grad():
            if mode == "schur": mod(E[:2], f[:2], p[:2], gxy, ym, exact_f64=True)
            else: mod(E[:2], f[:2], p[:2], gxy, ym)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "direct":
                up = mod(E, f, p, gxy, ym).to(torch.float64); lp = torch.zeros_like(lg); ap = (up[:, -1, :, 1] >= p64 - 1e-4)
            elif mode == "posthoc":
                ur = mod(E, f, p, gxy, ym).to(torch.float64); up = ur.clone(); up[:, -1, :, 1] = torch.minimum(ur[:, -1, :, 1], p64)
                lp = torch.zeros_like(lg); ap = (ur[:, -1, :, 1] >= p64)
            elif mode == "soft_kkt":
                upr, lpr = mod(E, f, p, gxy, ym); up, lp = upr.to(torch.float64), lpr.to(torch.float64)
                ap = (lp > 1e-3) | (up[:, -1, :, 1] >= p64 - 1e-4)
            else:
                _, up, lp, ap, _, _, _, _ = mod(E, f, p, gxy, ym, exact_f64=True)
        torch.cuda.synchronize(); ms = 1000.0 * (time.perf_counter() - t0) / len(E)
        gap = p64 - up[:, -1, :, 1]
        kkt = max(float(torch.clamp(-gap, 0).max()), float(torch.clamp(-lp, 0).max()), float((lp * gap).abs().max()))
        tp, fp, fn = int((ap & ag).sum()), int((ap & (~ag)).sum()), int(((~ap) & ag).sum())
        E_np, ug_np, up_np = sd["E"].numpy(), sd["u"].numpy(), up.cpu().numpy()
        vms = [np.linalg.norm(vm_2d(topo, E_np[i], up_np[i]) - vm_2d(topo, E_np[i], ug_np[i])) / max(np.linalg.norm(vm_2d(topo, E_np[i], ug_np[i])), 1e-8) for i in range(len(E_np))]
        return {
            "model": name, "u_rel_l2_pct": 100.0 * float(rel_l2(up, ug)), "vm_rel_l2_pct": 100.0 * float(np.mean(vms)),
            "lam_rel_l2_pct": 100.0 * float(rel_l2(lp, lg)), "active_f1_pct": 100.0 * 2*tp / max(2*tp+fp+fn, 1),
            "max_kkt_viol": kkt, "gpu_ms": ms, "cpu_ms": sd["cpu_ms"], "speedup": sd["cpu_ms"] / max(ms, 1e-6),
        }

    rows = []; viz2d = {}
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_don = train_d2(DeepONet2DSig().to(DEVICE), False)
        m_un  = train_d2(UNet2DSig().to(DEVICE), False)
        m_fno = train_d2(DirectFNO2DSig(False).to(DEVICE), False)
        m_sk  = train_d2(DirectFNO2DSig(True).to(DEVICE), True)
        m_sch = train_s2()
        print(f"  [2D Seed {seed}] Trained 5 backbones in {time.perf_counter()-ts:.1f}s")
        for sp_k in ("id", "ood_3x", "ood_5x", "ood_hard"):
            for mn, md, mo in [("DeepONet", m_don, "direct"), ("U-Net", m_un, "direct"), ("FNO-2D", m_fno, "direct"),
                               ("PostHoc-Clamp-FNO", m_fno, "posthoc"), ("Soft-KKT-FNO", m_sk, "soft_kkt"), ("Schur-KKT-NO (Ours)", m_sch, "schur")]:
                r = eval_2d(mn, md, ds[sp_k], mo); r["seed"] = seed; r["split"] = sp_k; rows.append(r)
        if not viz2d:
            with torch.no_grad():
                sl = slice(0, 3)
                Es, fs, ps = ds["ood_hard"]["E"][sl].to(DEVICE), ds["ood_hard"]["f"][sl].to(DEVICE), ds["ood_hard"]["psi"][sl].to(DEVICE)
                us_sk, _ = m_sk(Es, fs, ps, gxy, ym)
                _, us_sch, ls_sch, _, _, _, _, _ = m_sch(Es, fs, ps, gxy, ym, exact_f64=True)
                viz2d = {
                    "xs2": topo["X"][0], "E2": ds["ood_hard"]["E"][sl].numpy(), "psi2": ds["ood_hard"]["psi"][sl].numpy(),
                    "u2_gt": ds["ood_hard"]["u"][sl].numpy(), "u2_fno": m_fno(Es, fs, ps, gxy, ym).cpu().numpy(),
                    "u2_soft": us_sk.cpu().numpy(), "u2_schur": us_sch.cpu().numpy().astype(np.float32),
                    "lam2_gt": ds["ood_hard"]["lam"][sl].numpy(), "lam2_schur": ls_sch.cpu().numpy().astype(np.float32),
                }
    df2 = pd.DataFrame(rows); df2.to_csv(RES_DIR / "full_bm2_2d_3seeds.csv", index=False)
    print(df2.groupby(["split", "model"]).agg(u=("u_rel_l2_pct","mean"), vm=("vm_rel_l2_pct","mean"),
          lam=("lam_rel_l2_pct","mean"), f1=("active_f1_pct","mean"), kkt=("max_kkt_viol","max"), spd=("speedup","mean")).to_string())
    return viz2d


def run_part_2b(viz2d: dict):
    print("\n================ PART 2B: TRUE 3D SIGNORINI ELASTIC CONTACT (13x13x7, m=169, 3 SEEDS) ================")
    cache = DATA_DIR / "full_bm2_signorini_3d.pt"
    topo = build_topo_3d()
    if cache.exists():
        ds = torch.load(cache, weights_only=False)
    else:
        ds = {
            "train":    gen_3d_split(600, 11100, 1.0, False),
            "val":      gen_3d_split( 80, 22200, 1.0, False),
            "id":       gen_3d_split(150, 33300, 1.0, False),
            "ood_3x":   gen_3d_split(150, 44400, 3.0, False),
            "ood_hard": gen_3d_split(150, 55500, 3.0, True),
        }
        for k, v in ds.items():
            nl = float(((v["u"]-v["u0"]).flatten(1).norm(dim=1)/v["u"].flatten(1).norm(dim=1).clamp_min(1e-8)).mean())
            print(f"  [3D {k:8s}] act={v['act'].float().mean()*100:4.1f}% | nonlin={nl*100:5.1f}% | gt_kkt={v['gt_kkt']:.1e} | cpu_3dfem={v['cpu_ms']:.1f} ms")
        torch.save(ds, cache)
        print(f"  Saved {cache.name} ({cache.stat().st_size/1e6:.1f} MB)")

    gxyz = torch.tensor(np.stack([topo["X"], topo["Y"], topo["Z"]/LZ3], axis=0)[None], dtype=torch.float32, device=DEVICE)
    zm = torch.ones((1, NZ3, NY3, NX3, 3), dtype=torch.float32, device=DEVICE); zm[:, 0] = 0.0

    def train_d3(mod, soft=False, epochs=110, bs=16):
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, u, l = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","u","lam")]
        Ev, fv, pv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                if not soft: loss = rel_l2(mod(E[ix], f[ix], p[ix], gxyz, zm), u[ix])
                else:
                    up, lp = mod(E[ix], f[ix], p[ix], gxyz, zm)
                    gap = p[ix] - up[:, -1, :, :, 2]
                    loss = rel_l2(up, u[ix]) + 0.30*rel_l2(lp, l[ix]) + 50.0*F.relu(-gap).pow(2).mean() + 5.0*(lp*F.relu(gap)).abs().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    o = mod(Ev, fv, pv, gxyz, zm); uo = o[0] if soft else o
                    ve = float(rel_l2(uo, uv).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def train_s3(epochs=120, bs=16):
        mod = SchurKKTNO3DSig(64, 28).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        E, f, p, u, l, G, ZR, ZY = [ds["train"][k].to(DEVICE) for k in ("E","f","psi","u","lam","G","Z_R","Z_Y")]
        Ev, fv, pv, uv = [ds["val"][k].to(DEVICE) for k in ("E","f","psi","u")]
        bv = 1e9; bst = None
        for ep in range(1, epochs + 1):
            mod.train(); pm = torch.randperm(len(E), device=DEVICE)
            for i in range(0, len(E), bs):
                ix = pm[i:i+bs]; opt.zero_grad()
                _, up, lp, _, Phi, s, L, Gh = mod(E[ix], f[ix], p[ix], gxyz, zm, exact_f64=False)
                Yp = torch.stack([mod.apply_Z(Phi, s, L, ZR[ix, :, k]) for k in range(ZR.shape[2])], dim=1)
                loss = rel_l2(up, u[ix]) + 0.35*rel_l2(lp, l[ix]) + 0.50*rel_l2(Gh, G[ix]) + 0.60*rel_l2(Yp, ZY[ix])
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 2.0); opt.step()
            sc.step()
            if ep % 15 == 0 or ep == epochs:
                mod.eval()
                with torch.no_grad():
                    _, uo, _, _, _, _, _, _ = mod(Ev, fv, pv, gxyz, zm, exact_f64=True)
                    ve = float(rel_l2(uo, uv.to(torch.float64)).item())
                    if ve < bv: bv = ve; bst = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict(bst); return mod

    def eval_3d(name, mod, sd, mode):
        mod.eval()
        E, f, p = sd["E"].to(DEVICE), sd["f"].to(DEVICE), sd["psi"].to(DEVICE)
        ug, lg, ag = sd["u"].to(DEVICE).to(torch.float64), sd["lam"].to(DEVICE).to(torch.float64), sd["act"].to(DEVICE)
        p64 = p.to(torch.float64)
        with torch.no_grad():
            if mode == "schur": mod(E[:2], f[:2], p[:2], gxyz, zm, exact_f64=True)
            else: mod(E[:2], f[:2], p[:2], gxyz, zm)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            if mode == "direct":
                up = mod(E, f, p, gxyz, zm).to(torch.float64); lp = torch.zeros_like(lg); ap = (up[:, -1, :, :, 2] >= p64 - 1e-4)
            elif mode == "posthoc":
                ur = mod(E, f, p, gxyz, zm).to(torch.float64); up = ur.clone(); up[:, -1, :, :, 2] = torch.minimum(ur[:, -1, :, :, 2], p64)
                lp = torch.zeros_like(lg); ap = (ur[:, -1, :, :, 2] >= p64)
            elif mode == "soft_kkt":
                upr, lpr = mod(E, f, p, gxyz, zm); up, lp = upr.to(torch.float64), lpr.to(torch.float64)
                ap = (lp > 1e-3) | (up[:, -1, :, :, 2] >= p64 - 1e-4)
            else:
                _, up, lp, ap, _, _, _, _ = mod(E, f, p, gxyz, zm, exact_f64=True)
        torch.cuda.synchronize(); ms = 1000.0 * (time.perf_counter() - t0) / len(E)
        gap = p64 - up[:, -1, :, :, 2]
        kkt = max(float(torch.clamp(-gap, 0).max()), float(torch.clamp(-lp, 0).max()), float((lp * gap).abs().max()))
        tp, fp, fn = int((ap & ag).sum()), int((ap & (~ag)).sum()), int(((~ap) & ag).sum())
        E_np, ug_np, up_np = sd["E"].numpy(), sd["u"].numpy(), up.cpu().numpy()
        vms = [np.linalg.norm(vm_3d(topo, E_np[i], up_np[i]) - vm_3d(topo, E_np[i], ug_np[i])) / max(np.linalg.norm(vm_3d(topo, E_np[i], ug_np[i])), 1e-8) for i in range(len(E_np))]
        return {
            "model": name, "u_rel_l2_pct": 100.0 * float(rel_l2(up, ug)), "vm_rel_l2_pct": 100.0 * float(np.mean(vms)),
            "lam_rel_l2_pct": 100.0 * float(rel_l2(lp, lg)), "active_f1_pct": 100.0 * 2*tp / max(2*tp+fp+fn, 1),
            "max_kkt_viol": kkt, "gpu_ms": ms, "cpu_ms": sd["cpu_ms"], "speedup": sd["cpu_ms"] / max(ms, 1e-6),
        }

    rows = []; viz3d = {}
    for seed in SEEDS:
        set_seed(seed); ts = time.perf_counter()
        m_un  = train_d3(UNet3DSig().to(DEVICE), False)
        m_fno = train_d3(DirectFNO3DSig(False).to(DEVICE), False)
        m_sk  = train_d3(DirectFNO3DSig(True).to(DEVICE), True)
        m_sch = train_s3()
        print(f"  [3D Seed {seed}] Trained 4 3D backbones in {time.perf_counter()-ts:.1f}s")
        for sp_k in ("id", "ood_3x", "ood_hard"):
            for mn, md, mo in [("3D-UNet", m_un, "direct"), ("FNO-3D", m_fno, "direct"),
                               ("PostHoc-Clamp-FNO3D", m_fno, "posthoc"), ("Soft-KKT-FNO3D", m_sk, "soft_kkt"), ("3D Schur-KKT-NO (Ours)", m_sch, "schur")]:
                r = eval_3d(mn, md, ds[sp_k], mo); r["seed"] = seed; r["split"] = sp_k; rows.append(r)
        if not viz3d:
            with torch.no_grad():
                sl = slice(0, 3)
                Es, fs, ps = ds["ood_hard"]["E"][sl].to(DEVICE), ds["ood_hard"]["f"][sl].to(DEVICE), ds["ood_hard"]["psi"][sl].to(DEVICE)
                us_sk, _ = m_sk(Es, fs, ps, gxyz, zm)
                _, us_sch, ls_sch, as_sch, _, _, _, _ = m_sch(Es, fs, ps, gxyz, zm, exact_f64=True)
                viz3d = {
                    "psi3": ds["ood_hard"]["psi"][sl].numpy(), "u3_gt": ds["ood_hard"]["u"][sl].numpy(),
                    "u3_fno": m_fno(Es, fs, ps, gxyz, zm).cpu().numpy(), "u3_soft": us_sk.cpu().numpy(),
                    "u3_schur": us_sch.cpu().numpy().astype(np.float32),
                    "lam3_gt": ds["ood_hard"]["lam"][sl].numpy(), "lam3_schur": ls_sch.cpu().numpy().astype(np.float32),
                    "act3_gt": ds["ood_hard"]["act"][sl].numpy(), "act3_schur": as_sch.cpu().numpy(),
                }
    df3 = pd.DataFrame(rows); df3.to_csv(RES_DIR / "full_bm2_3d_3seeds.csv", index=False)
    print(df3.groupby(["split", "model"]).agg(u=("u_rel_l2_pct","mean"), vm=("vm_rel_l2_pct","mean"),
          lam=("lam_rel_l2_pct","mean"), f1=("active_f1_pct","mean"), kkt=("max_kkt_viol","max"), spd=("speedup","mean")).to_string())
    np.savez_compressed(RES_DIR / "full_bm2_viz_samples.npz", **viz2d, **viz3d)
    print("[Saved] full_bm2_2d_3seeds.csv, full_bm2_3d_3seeds.csv, full_bm2_viz_samples.npz")


if __name__ == "__main__":
    t0 = time.perf_counter()
    v2 = run_part_2a()
    run_part_2b(v2)
    print(f"\n[DONE BM2 2D+3D] Total wall time = {(time.perf_counter()-t0)/60:.1f} min!")
