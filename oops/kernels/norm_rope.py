"""Small fused norm kernels for decode on the RTX 3090 Ti.

* `add_rmsnorm`: h = x + residual (written back into `residual`, fp16), y = rmsnorm(h) * (offset + w).
  offset = 1.0 is Qwen3.5's zero-centred RMSNorm, 0.0 the Llama-style one. One CTA per row: at
  decode shapes (B <= 8, N = 2560) this is pure latency (~20 KB of traffic), so in the decode step it
  is better fused into the next GEMV's RMSNorm prologue (oops.kernels.gemv) + the previous GEMV's
  residual epilogue; this standalone kernel is the fallback / prefill path.
* `qk_norm_rope`: per-head RMSNorm (offset + w) + partial rotate_half RoPE for q or k rows of one
  token per sequence (the attention decode kernel has the same prologue fused; this is for prefill
  and for tests).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .attn_decode import _norm_rope_rows


@triton.jit
def _add_rmsnorm_kernel(X, RES, W, Y, s_x, s_r, s_y, N, eps, offset, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    m = n < N
    h = tl.load(X + row * s_x + n, mask=m, other=0.0).to(tl.float32) + \
        tl.load(RES + row * s_r + n, mask=m, other=0.0).to(tl.float32)
    h16 = h.to(RES.dtype.element_ty)
    tl.store(RES + row * s_r + n, h16, mask=m)
    h = h16.to(tl.float32)  # normalise exactly what the residual stream holds
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=0) / N + eps)
    w = offset + tl.load(W + n, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + row * s_y + n, (h * rstd * w).to(Y.dtype.element_ty), mask=m)


def add_rmsnorm(x, residual, w, *, out=None, eps=1e-6, offset=1.0):
    """x, residual [B, N] fp16 (residual updated in place to x + residual). Returns y [B, N] fp16."""
    B, N = x.shape
    assert x.stride(1) == 1 and residual.stride(1) == 1
    if out is None:
        out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(N)
    _add_rmsnorm_kernel[(B,)](x, residual, w, out, x.stride(0), residual.stride(0), out.stride(0), N, eps, offset,
                              BLOCK=BLOCK, num_warps=8 if BLOCK >= 4096 else 4)
    return out


@triton.jit
def _qk_norm_rope_kernel(X, W, POS, INVF, Y, s_x, s_y, eps, offset, H, D: tl.constexpr, ROT: tl.constexpr,
                         BH: tl.constexpr):
    b = tl.program_id(0)
    hb = tl.program_id(1)
    hs = hb * BH + tl.arange(0, BH)
    d = tl.arange(0, D)
    posf = tl.load(POS + b).to(tl.float32)
    y = _norm_rope_rows(X + b * s_x, hs, d, D, hs < H, W, INVF, posf, eps, offset, D, ROT)
    tl.store(Y + b * s_y + hs[:, None] * D + d[None, :], y.to(Y.dtype.element_ty), mask=(hs < H)[:, None])


def qk_norm_rope(x, w, pos, inv_freq, *, head_dim=256, out=None, eps=1e-6, offset=1.0):
    """x [B, H*D] (heads contiguous), pos [B] int32 -> rope(rmsnorm(x_head) * (offset + w)) [B, H*D]."""
    B = x.shape[0]
    H = x.shape[1] // head_dim
    if out is None:
        out = torch.empty_like(x)
    BH = 4
    _qk_norm_rope_kernel[(B, triton.cdiv(H, BH))](x, w, pos, inv_freq, out, x.stride(0), out.stride(0), eps, offset,
                                                 H, D=head_dim, ROT=2 * inv_freq.numel(), BH=BH)
    return out
