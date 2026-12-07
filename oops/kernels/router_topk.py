"""Fused MoE router GEMV + top-k union (one launch instead of two; 40 per decode step on the 35B).

    logits[b, e] = x[b] . Wr[e]        fp16 Wr [N = E + 1, d] (row E = shared_expert_gate), fp32 accumulate
    -> fp16 logits in LG (same format the separate topk_union_kernel reads), then the *last CTA to finish*
    (atomic ticket, acq_rel) runs the top-k union exactly as oops.kernels.moe_gemv.topk_union_kernel and
    resets the ticket to 0 (graph-replay safe).

Each CTA computes RB router rows for all B tokens over the full K (no split-K: one fp32 dot order per row).
The logits' fp16 rounding equals the GEMV path's up to the fp32 summation order.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def router_topk_kernel(X, stride_x, W, LG, stride_l, CNT, IDS, WTS, B, N, K, E, SHARED_ID, S_MAX,
                       BB: tl.constexpr, RB: tl.constexpr, BK: tl.constexpr, EP: tl.constexpr,
                       TOPK: tl.constexpr, SG: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * RB + tl.arange(0, RB)
    rm = r < N
    bi = tl.arange(0, BB)
    bm = bi < B
    kk = tl.arange(0, BK)
    acc = tl.zeros((BB, RB), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        w = tl.load(W + r[:, None] * K + (k0 + kk)[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        x = tl.load(X + bi[:, None] * stride_x + (k0 + kk)[None, :], mask=bm[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(LG + bi[:, None] * stride_l + r[None, :], acc.to(tl.float16), mask=bm[:, None] & rm[None, :])
    tl.debug_barrier()
    t = tl.atomic_add(CNT, 1, sem="acq_rel")
    if t == tl.num_programs(0) - 1:
        # ---- top-k union (= moe_gemv.topk_union_kernel), logits read through L2 (other CTAs' stores)
        b = tl.arange(0, BB)[:, None]
        e = tl.arange(0, EP)[None, :]
        valid = (b < B) & (e < E)
        raw = tl.load(LG + b * stride_l + e, mask=valid, other=0.0, cache_modifier=".cg")
        h = raw.to(tl.int16, bitcast=True).to(tl.int32)
        o = tl.where(h < 0, h ^ 0x7FFF, h)
        NEG: tl.constexpr = -2147483647 - 1
        key = tl.where(valid, (o << 16) | (0xFFFF - e), NEG)
        sel = e < 0
        for _ in tl.static_range(TOPK):
            km = tl.max(key, axis=1)[:, None]
            hit = (key == km) & valid
            sel = sel | hit
            key = tl.where(hit, NEG, key)
        lg = raw.to(tl.float32)
        mx = tl.max(tl.where(sel, lg, -float("inf")), axis=1)[:, None]
        p = tl.where(sel, tl.exp(lg - mx), 0.0)
        g = p / tl.maximum(tl.sum(p, axis=1)[:, None], 1e-20)
        used = tl.max(sel.to(tl.int32), axis=0)
        pos = tl.cumsum(used, axis=0)
        ev = tl.arange(0, EP)
        m = (used > 0) & (pos < S_MAX)
        tl.store(IDS + pos, ev, mask=m)
        gb = tl.arange(0, BB)
        tl.store(WTS + pos[None, :] * BB + gb[:, None], g, mask=m[None, :])
        nused = tl.sum(used, axis=0)
        if SG:
            sl = tl.load(LG + gb * stride_l + E, mask=gb < B, other=0.0, cache_modifier=".cg").to(tl.float32)
            tl.store(WTS + gb, tl.where(gb < B, 1.0 / (1.0 + tl.exp(-sl)), 0.0))
        else:
            tl.store(WTS + gb, tl.where(gb < B, 1.0, 0.0))
        tl.store(IDS, SHARED_ID)
        tl.store(IDS + 1 + nused + ev, -1, mask=(1 + nused + ev) < S_MAX)
        tl.atomic_xchg(CNT, 0)


DEFAULT_CFG = {1: dict(RB=4, BK=512, num_warps=4), 2: dict(RB=4, BK=256, num_warps=4),
               4: dict(RB=4, BK=256, num_warps=4)}


def router_topk(x, w, lg, cnt, ids, wts, E, S_MAX, k, sg=True, config=None):
    """x fp16 [B, K]; w fp16 [N, K] contiguous; lg fp16 [B, >= N]; cnt int32 [1] zeroed; ids int32 [S_MAX];
    wts fp32 [S_MAX, BB]."""
    B, K = x.shape
    N = w.shape[0]
    BB = triton.next_power_of_2(B)
    c = dict(config or DEFAULT_CFG.get(BB, DEFAULT_CFG[4]))
    RB, BK, nw = c["RB"], c["BK"], c["num_warps"]
    assert K % BK == 0 and w.is_contiguous()
    router_topk_kernel[(triton.cdiv(N, RB),)](
        x, x.stride(0), w, lg, lg.stride(0), cnt, ids, wts, B, N, K, E, E, S_MAX,
        BB=BB, RB=RB, BK=BK, EP=triton.next_power_of_2(E), TOPK=k, SG=sg, num_warps=nw)
