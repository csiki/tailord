"""Triton helpers for the QAD students: one-pass int4 dequant and per-group (s, b) gradient reduction.

codes uint8 [R, K/2]: byte j of a row holds q[2j] (low nibble) and q[2j+1] (high nibble), logical order.
s, b [R, K/G] (fp32 holding fp16 values). w = q * s + b.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _deq_kernel(C, S, B, W, R, KB, NG, BR: tl.constexpr, G2: tl.constexpr):
    pr = tl.program_id(0)
    g = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    rm = rows < R
    cols = g * G2 + tl.arange(0, G2)
    c = tl.load(C + rows[:, None] * KB + cols[None, :], mask=rm[:, None], other=0).to(tl.int32)
    lo = (c & 15).to(tl.float32)
    hi = (c >> 4).to(tl.float32)
    s = tl.load(S + rows * NG + g, mask=rm, other=0.0)
    b = tl.load(B + rows * NG + g, mask=rm, other=0.0)
    q = tl.reshape(tl.join(lo, hi), (BR, 2 * G2))
    w = q * s[:, None] + b[:, None]
    oc = g * 2 * G2 + tl.arange(0, 2 * G2)
    tl.store(W + rows[:, None] * (2 * KB) + oc[None, :], w.to(W.dtype.element_ty), mask=rm[:, None])


@triton.jit
def _gsb_kernel(D, C, GS, GB, R, KB, NG, BR: tl.constexpr, G2: tl.constexpr):
    pr = tl.program_id(0)
    g = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    rm = rows < R
    cols = g * G2 + tl.arange(0, G2)
    c = tl.load(C + rows[:, None] * KB + cols[None, :], mask=rm[:, None], other=0).to(tl.int32)
    q = tl.reshape(tl.join((c & 15).to(tl.float32), (c >> 4).to(tl.float32)), (BR, 2 * G2))
    oc = g * 2 * G2 + tl.arange(0, 2 * G2)
    d = tl.load(D + rows[:, None] * (2 * KB) + oc[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    tl.store(GS + rows * NG + g, tl.sum(d * q, 1), mask=rm)
    tl.store(GB + rows * NG + g, tl.sum(d, 1), mask=rm)


def deq(codes: torch.Tensor, s: torch.Tensor, b: torch.Tensor, G: int = 128, dtype=torch.bfloat16) -> torch.Tensor:
    """codes [..., N, K/2], s / b [..., N, K/G] -> [..., N, K]."""
    sh = codes.shape
    KB = sh[-1]
    R = codes.numel() // KB
    NG = 2 * KB // G
    out = torch.empty(*sh[:-1], 2 * KB, device=codes.device, dtype=dtype)
    BR = 32
    _deq_kernel[(triton.cdiv(R, BR), NG)](codes, s.contiguous().float(), b.contiguous().float(), out, R, KB, NG,
                                         BR=BR, G2=G // 2, num_warps=4)
    return out


def gsb(dW: torch.Tensor, codes: torch.Tensor, G: int = 128):
    """dW [..., N, K] -> (sum dW * q, sum dW) per group, fp32 [..., N, K/G]."""
    sh = codes.shape
    KB = sh[-1]
    R = codes.numel() // KB
    NG = 2 * KB // G
    gs = torch.empty(*sh[:-1], NG, device=codes.device, dtype=torch.float32)
    gb = torch.empty_like(gs)
    BR = 32
    _gsb_kernel[(triton.cdiv(R, BR), NG)](dW.contiguous(), codes, gs, gb, R, KB, NG, BR=BR, G2=G // 2, num_warps=4)
    return gs, gb
