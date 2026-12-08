#!/usr/bin/env python3
"""
Modern 2023-2025 Neural Operator & Hybrid Solver Baselines:
===========================================================
1. Transolver2D (Wu et al., ICML 2024): Physics-Attention Transformer for PDEs on
   general & irregular geometries (learned physics slices + slice self-attention + deslice).
2. CNO2D (Raonic et al., NeurIPS 2023): Band-Limited Convolutional Neural Operator
   using OOD-stable GroupNorm (no BatchNorm running-stat drift under overload scaling)
   and genuine anti-aliased bilinear up/downsampling.
3. FCGNO_PDAS (Rudikov et al., ICML 2024): Flexible Conjugate Gradient with an
   unconstrained FNO preconditioner (truncated orthogonalization m_trunc=10)
   inside active-set PDAS.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Transolver-2D (Wu et al., ICML 2024) — Authentic Physics-Attention Layer
# =============================================================================
class PhysicsAttention2D(nn.Module):
    """Physics-Attention: projects N mesh tokens -> M physics slices -> MHSA -> deslices back to N."""
    def __init__(self, dim: int, heads: int = 8, n_slices: int = 32):
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads
        self.n_slices = n_slices
        self.scale = self.dim_head ** -0.5

        self.in_proj_x = nn.Linear(dim, dim)
        self.in_proj_fx = nn.Linear(dim, dim)
        self.in_proj_slice = nn.Linear(self.dim_head, n_slices)
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)

        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor = None):
        # x: (B, N, C)
        B, N, C = x.shape
        H, D, M = self.heads, self.dim_head, self.n_slices
        fx = self.in_proj_fx(x).reshape(B, N, H, D).permute(0, 2, 1, 3)       # (B, H, N, D)
        xm = self.in_proj_x(x).reshape(B, N, H, D).permute(0, 2, 1, 3)        # (B, H, N, D)

        temp = self.temperature.clamp(0.1, 5.0)
        # Keep slice & attention softmax strictly in fp32 for numerical stability
        w = F.softmax((self.in_proj_slice(xm).float() / temp.float()), dim=-1).to(xm.dtype)  # (B, H, N, M)
        if token_mask is not None:
            w = w * token_mask.view(B, 1, N, 1).to(w.dtype)
        w_norm = w.float().sum(dim=2, keepdim=True).clamp_min(1e-6)                          # (B, H, 1, M)

        # Slice aggregation: (B, H, M, D)
        slices = (torch.matmul(w.transpose(-2, -1), fx).float() / w_norm.transpose(-1, -2)).to(xm.dtype)

        # Multi-head self-attention over M physics slice tokens (fp32 logits/softmax)
        q = self.to_q(slices)
        k = self.to_k(slices)
        v = self.to_v(slices)
        attn = F.softmax(torch.matmul(q.float(), k.float().transpose(-1, -2)) * self.scale, dim=-1).to(xm.dtype)
        out_slices = torch.matmul(attn, v)                                                   # (B, H, M, D)

        # Deslice back to mesh points: (B, H, N, D) -> (B, N, C) (identical to einsum bhnm,bhmd->bhnd)
        out = torch.matmul(w, out_slices)
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        if token_mask is not None:
            out = out * token_mask.view(B, N, 1).to(out.dtype)
        return self.out_proj(out)


class TransolverBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, n_slices: int = 32, mlp_ratio: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention2D(dim, heads=heads, n_slices=n_slices)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor = None):
        x = x + self.attn(self.ln1(x), token_mask=token_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class Transolver2D(nn.Module):
    """
    Transolver (Wu et al., ICML 2024) for 2D structured & irregular-masked PDEs.
    Accepts (B, in_ch, H, W) and returns (B, out_ch, H, W).
    """
    def __init__(self, in_ch: int, out_ch: int, dim: int = 96, depth: int = 4, heads: int = 8, n_slices: int = 32):
        super().__init__()
        self.lift = nn.Sequential(nn.Linear(in_ch, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([TransolverBlock(dim, heads=heads, n_slices=n_slices) for _ in range(depth)])
        self.ln_out = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_ch)

    def forward(self, x: torch.Tensor, dom_mask: torch.Tensor = None):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        tok = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        token_mask = None
        if dom_mask is not None:
            dm = dom_mask.float()
            if dm.ndim == 2:
                dm = dm.unsqueeze(0).expand(B, H, W)
            elif dm.ndim == 3 and dm.shape[0] == 1 and B > 1:
                dm = dm.expand(B, H, W)
            token_mask = dm.reshape(B, H * W)
        h = self.lift(tok)
        for blk in self.blocks:
            h = blk(h, token_mask=token_mask)
        out = self.proj(self.ln_out(h)).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return out


# =============================================================================
# 2. CNO-2D (Raonic et al., NeurIPS 2023) — Band-Limited Convolutional Neural Operator
# =============================================================================
class FilteredActivation2D(nn.Module):
    """Alias-free upsample -> nonlinear activation -> anti-aliased band-limited downsample (CNO primitive)."""
    def __init__(self, channels: int, up_factor: int = 2):
        super().__init__()
        self.up_factor = up_factor
        self.act = nn.LeakyReLU(0.2, inplace=False)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2], x.shape[-1]
        if self.up_factor > 1:
            xu = F.interpolate(x, size=(H * self.up_factor, W * self.up_factor), mode="bilinear", align_corners=False)
            xu = self.act(xu)
            xd = F.interpolate(xu, size=(H, W), mode="bilinear", align_corners=False, antialias=True)
            return self.conv(xd)
        return self.conv(self.act(x))


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class CNOBlock(nn.Module):
    """OOD-stable CNO residual block using GroupNorm (zero BatchNorm running-stat explosion)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.fa = FilteredActivation2D(out_ch, up_factor=2)
        self.gn2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor):
        h = self.gn1(self.c1(x))
        h = self.gn2(self.fa(h))
        return h + self.skip(x)


class CNO2D(nn.Module):
    """
    Convolutional Neural Operator (Raonic et al., NeurIPS 2023) with resolution-agnostic
    anti-aliased encoder-decoder + filtered activations + GroupNorm invariant blocks.
    """
    def __init__(self, in_ch: int, out_ch: int, base_ch: int = 44):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.lift = nn.Conv2d(in_ch, c1, kernel_size=3, padding=1)
        self.enc1 = CNOBlock(c1, c1)
        self.enc2 = CNOBlock(c1, c2)
        self.enc3 = CNOBlock(c2, c3)
        self.mid = CNOBlock(c3, c3)
        self.inv1 = CNOBlock(c1, c1)
        self.inv2 = CNOBlock(c2, c2)
        self.dec2 = CNOBlock(c3 + c2, c2)
        self.dec1 = CNOBlock(c2 + c1, c1)
        self.proj = nn.Sequential(nn.Conv2d(c1, c1, kernel_size=3, padding=1), nn.GELU(), nn.Conv2d(c1, out_ch, kernel_size=1))

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2], x.shape[-1]
        h0 = self.lift(x)
        e1 = self.enc1(h0)
        d1 = F.interpolate(e1, size=(max(H // 2, 4), max(W // 2, 4)), mode="bilinear", align_corners=False, antialias=True)
        e2 = self.enc2(d1)
        d2 = F.interpolate(e2, size=(max(H // 4, 4), max(W // 4, 4)), mode="bilinear", align_corners=False, antialias=True)
        m = self.mid(self.enc3(d2))
        u2 = F.interpolate(m, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, self.inv2(e2)], dim=1))
        u1 = F.interpolate(u2, size=(H, W), mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, self.inv1(e1)], dim=1))
        return self.proj(u1)


# =============================================================================
# 3. FCG-NO (Rudikov et al., ICML 2024) — Flexible CG with Neural Preconditioner
# =============================================================================
def gpu_fcgno_pdas_2d(a64: torch.Tensor, f64: torch.Tensor, psi64: torch.Tensor,
                      fno_precond_mod: nn.Module, grid_xy: torch.Tensor,
                      apply_K_fn, apply_K_diag_fn,
                      max_outer: int = 12, max_fcg: int = 100, tol_pde: float = 1e-10, m_trunc: int = 10):
    """
    Authentic FCG-NO (Rudikov et al., ICML 2024) inside PDAS for obstacle VIs:
    Because a standard FNO preconditioner B_FNO(a, r) -> z is NON-SYMMETRIC and non-SPD,
    standard PCG can break down; FCG-NO replaces PCG with Flexible Conjugate Gradients
    explicitly orthogonalizing search directions against the last m_trunc A-conjugate vectors!
    """
    B, n, _ = a64.shape
    fnorm = f64.flatten(1).norm(dim=1).clamp_min(1e-12)
    K_diag = apply_K_diag_fn(a64).clamp_min(1e-12)
    c_sc = K_diag.flatten(1).mean(dim=1, keepdim=True).view(B, 1, 1)

    log_a_f32 = torch.log(a64.float().clamp_min(1e-6))
    gx = grid_xy[0, 0].expand(B, n, n)
    gy = grid_xy[0, 1].expand(B, n, n)

    u = torch.zeros_like(f64)
    mask = (psi64 > 0.0)
    tot_fcg = 0
    outer_used = 0

    for out_it in range(1, max_outer + 1):
        outer_used = out_it
        u = torch.where(mask, psi64, u)
        inact = (~mask).double()
        r = (f64 - apply_K_fn(a64, u)) * inact
        r_norm = r.flatten(1).norm(dim=1)

        if (r_norm / fnorm).max().item() > tol_pde:
            # Truncated Flexible CG orthogonalization history (m_trunc vectors)
            P_hist = []
            AP_hist = []
            pAp_hist = []
            for it in range(max_fcg):
                tot_fcg += 1
                # Apply non-SPD FNO preconditioner on normalized residual + inactive mask
                rn_sc = r.flatten(1).norm(dim=1).clamp_min(1e-30)
                r_unit = (r / rn_sc.view(B, 1, 1)).float()
                inp = torch.stack([log_a_f32, r_unit, inact.float(), gx, gy], dim=1)
                z_raw = fno_precond_mod(inp).squeeze(1).double() * rn_sc.view(B, 1, 1) * inact
                # Add diagonal fallback damping if neural direction is non-descent
                rz_check = (r * z_raw).flatten(1).sum(dim=1)
                z = torch.where((rz_check > 1e-30).view(B, 1, 1), z_raw, (r / K_diag) * inact)

                # Explicit A-orthogonalization against last m_trunc search directions (FCG(m))
                d = z.clone()
                for pj, Apj, denomj in zip(P_hist, AP_hist, pAp_hist):
                    coeff = (z * Apj).flatten(1).sum(dim=1) / denomj.clamp_min(1e-30)
                    d = d - coeff.view(B, 1, 1) * pj
                d = d * inact
                Ad = apply_K_fn(a64, d) * inact
                dAd = (d * Ad).flatten(1).sum(dim=1)
                dr = (d * r).flatten(1).sum(dim=1)
                act_b = (r_norm / fnorm > tol_pde) & (dAd > 1e-30)
                if not act_b.any():
                    break
                alpha = torch.where(act_b, dr / dAd.clamp_min(1e-30), torch.zeros_like(dr))
                u = u + alpha.view(B, 1, 1) * d
                r = r - alpha.view(B, 1, 1) * Ad
                r_norm = r.flatten(1).norm(dim=1)

                P_hist.append(d); AP_hist.append(Ad); pAp_hist.append(dAd)
                if len(P_hist) > m_trunc:
                    P_hist.pop(0); AP_hist.pop(0); pAp_hist.pop(0)
                if (r_norm / fnorm).max().item() <= tol_pde:
                    break

        Ku = apply_K_fn(a64, u)
        lam = torch.where(mask, Ku - f64, torch.zeros_like(u))
        new_mask = (lam + c_sc * (psi64 - u)) > 0.0
        if torch.equal(new_mask, mask) and (r_norm / fnorm).max().item() <= tol_pde:
            break
        mask = new_mask

    lam = torch.where(mask, torch.clamp(apply_K_fn(a64, u) - f64, min=0.0), torch.zeros_like(u))
    return u, lam, mask, outer_used, tot_fcg
