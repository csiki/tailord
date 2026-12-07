"""Product-key memory layer for decode (HWOPT 2026-11-17; Lample et al. 2019, Berges et al. "Memory Layers at Scale").

    y = memory_layer(x, Wq, K1, K2, values, heads=4, topk=32)
x fp16 [R, d]; Wq fp16 [heads * 2 * dk, d]; K1, K2 fp16 [heads, S, dk] sub-keys (S = sqrt(M)); values int8 [M, d] with
per-row fp16 scales. Per row and head: q = x Wq -> two halves; s1 = q1 K1^T, s2 = q2 K2^T (S scores each); top-k of
each; the k x k candidate sums; top-k of those -> slots i * S + j; softmax weights; y += sum_t w_t * values[slot_t].
Bytes per call: Wq + sub-keys + R * heads * topk value rows - the M x d table is never streamed.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_wsum_kernel(V, VS, IDX, W, Y, D, s_v, s_y, TOPK: tl.constexpr, HEADS: tl.constexpr, BD: tl.constexpr):
    """Y[r, dblk] = sum_{h, t} W[r, h, t] * VS[slot] * V[slot, dblk] (int8 rows, fp32 accumulate)."""
    r = tl.program_id(0)
    db = tl.program_id(1)
    d = db * BD + tl.arange(0, BD)
    dm = d < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for h in range(HEADS):
        for t in range(TOPK):
            o = (r * HEADS + h) * TOPK + t
            slot = tl.load(IDX + o).to(tl.int64)
            w = tl.load(W + o).to(tl.float32) * tl.load(VS + slot).to(tl.float32)
            v = tl.load(V + slot * s_v + d, mask=dm, other=0).to(tl.float32)
            acc += w * v
    tl.store(Y + r * s_y + d, acc.to(tl.float16), mask=dm)


def memory_layer(x, Wq, K1, K2, values, vscale, heads=4, topk=32, out=None):
    R, d = x.shape
    H, S, dk = K1.shape
    q = (x @ Wq.t()).view(R, heads, 2, dk)                       # [R, H, 2, dk]
    s1 = torch.einsum("rhk,hsk->rhs", q[:, :, 0], K1)            # [R, H, S]
    s2 = torch.einsum("rhk,hsk->rhs", q[:, :, 1], K2)
    v1, i1 = s1.topk(topk, dim=-1)
    v2, i2 = s2.topk(topk, dim=-1)
    cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)     # [R, H, k*k]
    cv, ci = cand.topk(topk, dim=-1)
    slot = (i1.gather(-1, ci // topk) * S + i2.gather(-1, ci % topk)).to(torch.int32).contiguous()
    w = torch.softmax(cv.float(), dim=-1).to(torch.float16).contiguous()
    if out is None:
        out = torch.empty(R, d, device=x.device, dtype=torch.float16)
    BD = 256
    _gather_wsum_kernel[(R, triton.cdiv(d, BD))](values, vscale, slot, w, out, d, values.stride(0), out.stride(0),
                                                TOPK=topk, HEADS=heads, BD=BD, num_warps=4)
    return out
