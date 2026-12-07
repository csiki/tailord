"""Exact MoE decode layer, fewer launches (v2) — same routing / numerics semantics as the `moe_gemv` graph path.

The `moe_gemv` graph path (oops.model.fast_moe) runs, per MoE layer and T verify rows:

    add_rmsnorm -> router gemv (fp16 logits [T, E+1]) -> topk_union -> grouped gate_up (S slots) -> grouped down
    (yd fp16 [S, T, d]) -> combine (+ residual)                                                     = 6 launches

v2 runs the same computation in 4 launches:

    add_rmsnorm (unchanged)
    moe_route_kernel   router GEMV, bit-identical to `gemv_kernel` for the fp16 router (same tile layout, same
                       split-K partial order, same fp16 rounding of the logits), plus
                       * top-k + union + shared gate, run by the last router tile to finish (arrival counter);
                         same rule as `topk_union_kernel` (exact fp16 key, ties -> lowest id), so the selected
                         experts and slot layout are identical,
                       * the shared expert's gate/up tiles (slot 0: no dependency on routing) as extra CTAs,
                         overlapping the router -> top-k latency chain.
    moe_gemv           routed gate/up of slots 1..S-1 (the unchanged grouped kernel on views ids[1:], h[1:]).
    moe_down_combine   down projection of *all* slots for a column tile in one CTA: every slot's weights are
                       loaded up front (SPC slots unrolled: many independent loads in flight), x routing gate
                       (x int8 channel scale), summed over slots in fp32 in fixed slot order + residual -> fp16,
                       written in place. Replaces the down kernel, the fp16 yd round trip and the combine
                       kernel. For large unions the slots are split over SPLIT CTAs per column tile; the last
                       CTA to arrive sums the fp32 partials in fixed split order (deterministic).

Numerics vs the graph path: identical routing (ids, slot order, gates up to the fp32 summation order of the 8
selected probabilities), identical h (same gate/up code), and the output differs only by the fp16 rounding of
the per-slot yd that v2 no longer does (v2 accumulates the slots in fp32) — i.e. within fp16 rounding.

Counters (split-K, top-k arrival, down split arrival) self-reset, so launches are CUDA-graph replayable.
Do not run two launches that share one `MoEV2Buffers` concurrently.
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .gemv import EPW, FMT_ID, _dequant, _dot, _wload, _wprep, _xpairs, default_config
from .moe_fused import _signal, _spin
from .moe_gemv import _i32, _scales, combine_kernel, default_moe_config, moe_gemv
from .quant import QWeight


@gluon.jit
def _add(a, b):
    return a + b


# ----------------------------------------------------------------------------- fused add + RMSNorm (exact)
@gluon.jit
def _rstd_exact(TMP, H, b, stride_t, stride_h, N, eps, B, num_warps: gl.constexpr):
    """1/rms of fp16(tmp[b] + h[b]) computed exactly as norm_rope._add_rmsnorm_kernel does for N = 2048 (its
    4-warp layout [8]x[32]x[4], 2 repetitions, read from its TTGIR / PTX): per virtual thread vt (128) an fma
    chain over its 16 elements e = rep * 1024 + vt * 8 + j in order, then shfl.bfly 16..1 over the lane bits
    (vt bits 4..0), then the 4 warp partials xor 2, 1 (vt bits 6, 5); div.full / sqrt.approx as tl lowers them."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    vt = gl.arange(0, 128, layout=LV)
    acc = gl.zeros([128], gl.float32, layout=LV)
    for i in gl.static_range(16):
        e = (i // 8) * 1024 + vt * 8 + (i % 8)
        ok = b < B
        hv = (gl.load(TMP + b * stride_t + e, mask=ok, other=0.0).to(gl.float32) +
              gl.load(H + b * stride_h + e, mask=ok, other=0.0).to(gl.float32))
        hv = hv.to(gl.float16).to(gl.float32)
        if i == 0:
            acc = hv * hv
        else:
            acc = gl.fma(hv, hv, acc)
    r = gl.reshape(acc, [2, 2, 2, 2, 2, 2, 2])  # vt bits 6..0
    r = gl.sum(r, axis=2)
    r = gl.sum(r, axis=2)
    r = gl.sum(r, axis=2)
    r = gl.sum(r, axis=2)
    r = gl.sum(r, axis=2)
    r = gl.sum(r, axis=0)
    ssq = gl.sum(r, axis=0)
    return gl.fdiv(1.0, gl.sqrt(gl.fdiv(ssq, N * 1.0) + eps))


@gluon.jit
def _rstds(TMP, H, B, stride_t, stride_h, N, eps, BB: gl.constexpr, num_warps: gl.constexpr):
    rs = ()
    for b in gl.static_range(BB):  # rows >= B: zeros (rstd = 1/sqrt(eps), never stored)
        rs = rs + (_rstd_exact(TMP, H, b, stride_t, stride_h, N, eps, B, num_warps),)
    return rs


@gluon.jit
def _xn_pairs(t32, h32, g32, rv, offset):
    """int32 f16x2 words of tmp / h / norm weight -> f16x2 x' = fp16(fp16(t + h) * rstd * (offset + g))."""
    tl_ = (t32 & 0xFFFF).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    th_ = (t32 >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    hl_ = (h32 & 0xFFFF).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    hh_ = (h32 >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    gl_ = (g32 & 0xFFFF).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    gh_ = (g32 >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    vl = (tl_ + hl_).to(gl.float16).to(gl.float32)
    vh = (th_ + hh_).to(gl.float16).to(gl.float32)
    yl = ((vl * rv) * (offset + gl_)).to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    yh = ((vh * rv) * (offset + gh_)).to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32)
    return yl | (yh << 16)


@gluon.jit
def _stage_xn(TMP32, H32, NW32, rs, offset, B, stride_t32, stride_h32, KT, P: gl.constexpr, CW: gl.constexpr,
              BB: gl.constexpr, KTP: gl.constexpr, num_warps: gl.constexpr):
    """x' pairs of all K tiles into shared memory [KTP * P, BB, CW] (index t * P + p, as gemv._stage_x), computed
    from tmp + h with the exact rstds rs (one per row)."""
    LS: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [num_warps, 1], [1, 0])
    ROWS: gl.constexpr = KTP * P * BB
    rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LS))
    r2_ = gl.expand_dims(rr, 1)
    j2 = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LS)), 0)
    tp = r2_ // BB
    b2 = r2_ % BB
    t = tp // P
    BW: gl.constexpr = 8 if P == 8 else 16
    if P == 1:
        o = t * CW + j2
    else:
        o = t * (CW * P) + (tp % P) * BW + (j2 // BW) * (BW * P) + j2 % BW
    m = (t < KT) & (b2 < B)
    rv = gl.zeros([ROWS, 1], gl.float32, layout=LS)
    for b in gl.static_range(BB):
        rv = gl.where(b2 == b, rs[b], rv)
    xt = gl.load(TMP32 + b2 * stride_t32 + o, mask=m, other=0)
    xh = gl.load(H32 + b2 * stride_h32 + o, mask=m, other=0)
    g = gl.load(NW32 + o, mask=t < KT, other=0)
    xn = _xn_pairs(xt, xh, g, rv, offset)
    sm = gl.allocate_shared_memory(gl.int32, [ROWS, CW], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]), xn)
    gl.thread_barrier()
    return sm._reinterpret(gl.int32, [KTP * P, BB, CW], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]))


@gluon.jit
def _write_xn_hnew(TMP32, H32, NW32, XN32, HN32, rs, offset, B, stride_t32, stride_h32, stride_x32, stride_n32,
                   NW2: gl.constexpr, BB: gl.constexpr, num_warps: gl.constexpr):
    """CTA 0: x' (for the routed gate/up launch) and the new residual fp16(tmp + h) (for down + combine)."""
    LV: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    q = gl.arange(0, NW2, layout=LV)
    g = gl.load(NW32 + q)
    for b in gl.static_range(BB):
        ok = (q >= 0) & (b < B)
        xt = gl.load(TMP32 + b * stride_t32 + q, mask=ok, other=0)
        xh = gl.load(H32 + b * stride_h32 + q, mask=ok, other=0)
        gl.store(XN32 + b * stride_x32 + q, _xn_pairs(xt, xh, g, rs[b], offset), mask=ok)
        gl.store(HN32 + b * stride_n32 + q, _xn_pairs(xt, xh, gl.full_like(g, 0x3C003C00), 1.0, 0.0), mask=ok)


# ----------------------------------------------------------------------------- shared-expert gate/up tile
@gluon.jit
def _up_tile(X32, stride_xb, W, S, W2, S2, Y, stride_yb, eid, pid_n, B, Ne, K, row_stride,
             FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
             R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr, num_warps: gl.constexpr,
             XS=0, STAGED: gl.constexpr = False):
    """= moe_gemv_kernel (GATED, PF = 0) for one (row tile, expert): Y[b, n] = silu(W2 x) * (W x), fp16."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    n_w = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nn = gl.expand_dims(gl.minimum(n_w, Ne - 1) + eid * Ne, 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    if P == 1:
        xk = j_x
    else:
        BW: gl.constexpr = 8 if P == 8 else 16
        xk = (j_x // BW) * (BW * P) + j_x % BW
    xp = X32 + bb * stride_xb + xk
    xm = bb < B
    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    KT = (K // (2 * P)) // CW
    prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
    prep2 = _wprep(W2, S2, nn, j_w, K, row_stride, FMT, P, GROUP)
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    for t in range(0, KT):
        raw = _wload(prep, t, CW, FMT, P, GROUP)
        if STAGED:
            xs = _xpairs(xp, xp, t, r2, xm, XS, P, CW, False, True, LX)
        else:
            xs = _xpairs(xp, xp, t, r2, xm, r2, P, CW, False, False, LX)
        acc += _dot(_dequant(raw, FMT), xs, P)
        raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
        acc2 += _dot(_dequant(raw2, FMT), xs, P)
    y = gl.sum(acc, axis=2)
    y2 = gl.sum(acc2, axis=2)
    ni = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    nmask = ni < Ne
    if FMT == 1:
        y = y * gl.load(S + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
        y2 = y2 * gl.load(S2 + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
    y = y * (y2 / (1.0 + gl.exp(-y2)))
    gl.store(Y + bi * stride_yb + ni, y.to(Y.dtype.element_ty), mask=(bi < B) & nmask)


# ----------------------------------------------------------------------------- top-k + union (one CTA)
@gluon.jit
def _topk_union(LOGITS, stride_l, IDS, WTS, B, E, SHARED_ID, S_MAX,
                BB: gl.constexpr, EP: gl.constexpr, TOPK: gl.constexpr, GAX: gl.constexpr, num_warps: gl.constexpr):
    """= topk_union_kernel (SG = True): exact packed fp16 key (monotone fp16 bits << 16 | 0xFFFF - e), k max-
    reductions (warps along tokens: each reduction stays inside one warp), softmax over the selected, union ->
    ids ascending in slots 1.., slot 0 = shared (gate sigmoid(logit[E])). GAX (EP = 256): the softmax denominator
    is summed in the exact binary-tree order of topk_union_kernel's tl.sum (its 4-warp layout), so the gates are
    bit-identical too (same exp / div.full lowering)."""
    LT: gl.constexpr = gl.BlockedLayout([1, EP // 32], [1, 32], [num_warps, 1], [1, 0])
    b = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LT)), 1)
    e = gl.expand_dims(gl.arange(0, EP, layout=gl.SliceLayout(0, LT)), 0)
    valid = (b < B) & (e < E)
    raw = gl.load(LOGITS + b * stride_l + e, mask=valid, other=0.0, cache_modifier=".cg")
    h = raw.to(gl.int16, bitcast=True).to(gl.int32)
    o = gl.where(h < 0, h ^ 0x7FFF, h)
    NEG: gl.constexpr = -2147483647 - 1
    key = gl.where(valid, (o << 16) | (0xFFFF - e), NEG)
    sel = e < 0
    for _ in gl.static_range(TOPK):
        km = gl.expand_dims(gl.max(key, axis=1), 1)
        hit = (key == km) & valid
        sel = sel | hit
        key = gl.where(hit, NEG, key)
    lg = raw.to(gl.float32)
    mx = gl.expand_dims(gl.max(gl.where(sel, lg, -float("inf")), axis=1), 1)
    p = gl.where(sel, gl.exp(lg - mx), 0.0)
    if len(GAX) > 0:  # the fp32 summation tree of topk_union_kernel's tl.sum (zeros drop out exactly)
        r = gl.reshape(p, [BB, 2, 2, 2, 2, 2, 2, 2, 2])
        for i in gl.static_range(len(GAX)):
            r = gl.sum(r, axis=GAX[i])
        den = gl.convert_layout(r, gl.SliceLayout(1, LT))
    else:
        den = gl.sum(p, axis=1)
    g = p / gl.maximum(gl.expand_dims(den, 1), 1e-20)
    L1: gl.constexpr = gl.BlockedLayout([EP // (32 * num_warps)], [32], [num_warps], [0])
    used2 = gl.max(sel.to(gl.int32), axis=0)
    used = gl.convert_layout(used2, L1)
    pos = gl.associative_scan(used, 0, _add)  # 1-based slot (0 = shared)
    ev = gl.arange(0, EP, layout=L1)
    m = (used > 0) & (pos < S_MAX)
    gl.store(IDS + pos, ev, mask=m)
    pos2 = gl.expand_dims(gl.convert_layout(pos, gl.SliceLayout(0, LT)), 0)
    m2 = gl.expand_dims(used2 > 0, 0) & (pos2 < S_MAX) & (b < BB)
    gl.store(WTS + pos2 * BB + b, g, mask=m2)
    nused = gl.sum(used, axis=0)
    gl.store(IDS + 1 + nused + ev, gl.full([EP], -1, gl.int32, layout=L1), mask=(1 + nused + ev) < S_MAX)
    gl.store(IDS + ev, gl.full([EP], 0, gl.int32, layout=L1) + SHARED_ID, mask=ev == 0)
    LB: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    gb = gl.arange(0, BB, layout=LB)
    sl = gl.load(LOGITS + gb * stride_l + E, mask=gb < B, other=0.0, cache_modifier=".cg").to(gl.float32)
    gl.store(WTS + gb, gl.where(gb < B, 1.0 / (1.0 + gl.exp(-sl)), 0.0))


# ----------------------------------------------------------------------------- router + top-k + shared up
@gluon.jit
def _router_tile(X32, stride_xb, WR, LOGITS, stride_l, WS, CNT, IDS, WTS, pid, ntile, tiles_per_split,
                 B, N, K, E, S_MAX, TF,
                 BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
                 SPLIT_K: gl.constexpr, EP: gl.constexpr, TOPK: gl.constexpr, GAX: gl.constexpr,
                 SIGNAL: gl.constexpr, num_warps: gl.constexpr, INCTA: gl.constexpr = False,
                 TPS: gl.constexpr = 1, XS=0, STAGED: gl.constexpr = False):
    """One router CTA: the fp16 CUDA-core gemv_kernel (FMT 0, P 1, PF 1; same op order -> same logit bits).
    The last tile to finish runs top-k + union; SIGNAL: then releases the int64 flag TF (+1).
    INCTA: this CTA computes all SPLIT_K partials of its row tile itself (TPS tiles each, all weight loads issued
    up front) and sums them in split order — the same fp32 ops as the split-K reduction, without its workspace
    round trip and arrival atomic."""
    if INCTA:
        pid_n = pid
        pid_k = 0
    else:
        pid_n = pid % ntile
        pid_k = pid // ntile
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    n_w = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nn = gl.expand_dims(gl.minimum(n_w, N - 1), 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    xp = X32 + bb * stride_xb + j_x
    xm = bb < B
    KT = (K // 2) // CW
    t0 = pid_k * tiles_per_split
    t1 = gl.minimum(t0 + tiles_per_split, KT)
    prep = _wprep(WR, WR, nn, j_w, K, K // 2, 0, 1, 128)
    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    ni = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    m = (bi < B) & (ni < N)
    if INCTA:
        raws = ()
        for t in gl.static_range(SPLIT_K * TPS):
            raws = raws + (_wload(prep, t, CW, 0, 1, 128),)
        y = gl.zeros([BB, BN], gl.float32, layout=LY)
        for sq in gl.static_range(SPLIT_K):
            acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
            for j in gl.static_range(TPS):
                if STAGED:
                    xs = _xpairs(xp, xp, sq * TPS + j, r2, xm, XS, 1, CW, False, True, LX)
                else:
                    xs = _xpairs(xp, xp, sq * TPS + j, r2, xm, r2, 1, CW, False, False, LX)
                acc += _dot(_dequant(raws[sq * TPS + j], 0), xs, 1)
            y += gl.sum(acc, axis=2)
        gl.store(LOGITS + bi * stride_l + ni, y.to(gl.float16), mask=m)
        gl.thread_barrier()
        done = gl.atomic_add(CNT + ntile, 1, sem="acq_rel", scope="gpu")
        if done == ntile - 1:
            _topk_union(LOGITS, stride_l, IDS, WTS, B, E, E, S_MAX, BB, EP, TOPK, GAX, num_warps)
            gl.atomic_xchg(CNT + ntile, 0)
            if SIGNAL:
                _signal(TF, num_warps)
        return
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    raw = _wload(prep, t0, CW, 0, 1, 128)
    xs = _xpairs(xp, xp, t0, r2, xm, r2, 1, CW, False, False, LX)
    acc += _dot(_dequant(raw, 0), xs, 1)
    for t in range(t0 + 1, t1):
        raw = _wload(prep, t, CW, 0, 1, 128)
        xs = _xpairs(xp, xp, t, r2, xm, r2, 1, CW, False, False, LX)
        acc += _dot(_dequant(raw, 0), xs, 1)
    y = gl.sum(acc, axis=2)
    last = True
    if SPLIT_K > 1:
        nb = bi * N + ni
        nbm = (ni < N) & (bi < BB)
        gl.store(WS + pid_k * BB * N + nb, y, mask=nbm)
        gl.thread_barrier()
        arrived = gl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu")
        last = arrived == SPLIT_K - 1
        if last:
            y = gl.zeros_like(y)
            for sk in range(SPLIT_K):  # fixed order: deterministic (= gemv _finish)
                y += gl.load(WS + sk * BB * N + nb, mask=nbm, other=0.0, cache_modifier=".cg")
            gl.store(LOGITS + bi * stride_l + ni, y.to(gl.float16), mask=m)
            gl.atomic_xchg(CNT + pid_n, 0)
    else:
        gl.store(LOGITS + bi * stride_l + ni, y.to(gl.float16), mask=m)
    if last:
        gl.thread_barrier()  # this tile's logits precede the release below
        done = gl.atomic_add(CNT + ntile, 1, sem="acq_rel", scope="gpu")
        if done == ntile - 1:  # every router tile is in: top-k + union here
            _topk_union(LOGITS, stride_l, IDS, WTS, B, E, E, S_MAX, BB, EP, TOPK, GAX, num_warps)
            gl.atomic_xchg(CNT + ntile, 0)
            if SIGNAL:
                _signal(TF, num_warps)


@gluon.jit
def moe_route_kernel(X32, stride_xb, WR, LOGITS, stride_l, WS, CNT, IDS, WTS,
                     WU, SU, WG, SG, HS, stride_hb, ntile, tiles_per_split,
                     B, N, K, E, S_MAX, Fe, row_stride_u, SH_EID,
                     BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
                     SPLIT_K: gl.constexpr, EP: gl.constexpr, TOPK: gl.constexpr, GAX: gl.constexpr,
                     NSH: gl.constexpr,
                     UFMT: gl.constexpr, UP: gl.constexpr, UGROUP: gl.constexpr, UR: gl.constexpr,
                     UV: gl.constexpr, UTR: gl.constexpr, UTC: gl.constexpr, num_warps: gl.constexpr,
                     INCTA: gl.constexpr = False, TPS: gl.constexpr = 1, RNW: gl.constexpr = 0,
                     TMP=0, HOLD=0, TMP32=0, HOLD32=0, NWG32=0, XN32=0, HN32=0, stride_t=0, stride_h=0, stride_xo=0, stride_ho=0,
                     eps=0.0, offset=0.0, NORM: gl.constexpr = False, KTPR: gl.constexpr = 1,
                     KTPU: gl.constexpr = 1, DW: gl.constexpr = 1024):
    """CTAs 0 .. ntile*SPLIT_K-1: router tiles (fp16 W [N = E+1, K], gemv_kernel's CUDA-core path, PF = 1);
    the remaining NSH CTAs: shared-expert gate/up row tiles -> HS (= h[slot 0]): expert SH_EID of the stack
    WU / WG (= E when the shared expert is stacked; 0 with its own int8 weights, UFMT 1).
    CNT: int32 [ntile + 1] (split-K arrivals per tile, then the top-k arrival counter), self-resetting."""
    pid = gl.program_id(0)
    if INCTA:
        NRT = ntile
    else:
        NRT = ntile * SPLIT_K
    if NORM:  # fused add_rmsnorm (bit-identical): every CTA normalizes tmp + h itself into shared memory
        rs = _rstds(TMP, HOLD, B, stride_t, stride_h, K, eps, BB, num_warps)
        T32 = TMP32
        H32o = HOLD32
        if pid == 0:
            _write_xn_hnew(T32, H32o, NWG32, XN32, HN32, rs, offset, B, stride_t // 2, stride_h // 2, stride_xo // 2,
                           stride_ho // 2, DW, BB, num_warps)
        if pid >= NRT:
            UCW: gl.constexpr = UV * UTC
            XSU = _stage_xn(T32, H32o, NWG32, rs, offset, B, stride_t // 2, stride_h // 2, (K // (2 * UP)) // UCW,
                            UP, UCW, BB, KTPU, num_warps)
            _up_tile(X32, stride_xb, WU, SU, WG, SG, HS, stride_hb, SH_EID, pid - NRT, B, Fe, K, row_stride_u,
                     UFMT, UP, UGROUP, BB, UR, UV, UTR, UTC, num_warps, XSU, True)
        else:
            RCW: gl.constexpr = V * TC
            XSR = _stage_xn(T32, H32o, NWG32, rs, offset, B, stride_t // 2, stride_h // 2, (K // 2) // RCW,
                            1, RCW, BB, KTPR, num_warps)
            _router_tile(X32, stride_xb, WR, LOGITS, stride_l, WS, CNT, IDS, WTS, pid, ntile, tiles_per_split,
                         B, N, K, E, S_MAX, CNT, BB, R, V, TR, TC, SPLIT_K, EP, TOPK, GAX, False, num_warps, INCTA,
                         TPS, XSR, True)
    elif pid >= NRT:
        _up_tile(X32, stride_xb, WU, SU, WG, SG, HS, stride_hb, SH_EID, pid - NRT, B, Fe, K, row_stride_u,
                 UFMT, UP, UGROUP, BB, UR, UV, UTR, UTC, num_warps)
    else:
        _router_tile(X32, stride_xb, WR, LOGITS, stride_l, WS, CNT, IDS, WTS, pid, ntile, tiles_per_split,
                     B, N, K, E, S_MAX, CNT, BB, R, V, TR, TC, SPLIT_K, EP, TOPK, GAX, False, num_warps, INCTA, TPS)


# ----------------------------------------------------------------------------- one-launch layer (tickets)
@gluon.jit
def moe_layer_kernel(X32, stride_xb, WR, LOGITS, stride_l, WS_R, CNT_R, ntile_r, tps_r, N_R, E,
                     WU, SU, WG, SG, row_stride_u, H16, H32, h_slot_stride, stride_hb, Fe, Kx,
                     WD, SD, row_stride_d, IDS, WTS, RES, OUT, stride_rb, stride_ob, WS_D, CNT_D,
                     slots_per_split, ntile_d, SYNC, ERR, B, S_MAX, NRT, NSH, NUP, NDN, NUT, s_up0,
                     ROUTE: gl.constexpr, BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr,
                     TC: gl.constexpr, SPLIT_K: gl.constexpr, EP: gl.constexpr, TOPK: gl.constexpr,
                     GAX: gl.constexpr, UFMT: gl.constexpr, UP: gl.constexpr, UGROUP: gl.constexpr,
                     UR: gl.constexpr, UV: gl.constexpr, UTR: gl.constexpr, UTC: gl.constexpr,
                     KD: gl.constexpr, DR: gl.constexpr, DV: gl.constexpr, DTR: gl.constexpr, DTC: gl.constexpr,
                     SPC: gl.constexpr, DSPLIT: gl.constexpr, EXACT: gl.constexpr, TICKET: gl.constexpr,
                     MAX_SPIN: gl.constexpr, SP: gl.constexpr, num_warps: gl.constexpr, TREE16: gl.constexpr = False):
    """[ROUTE: router tiles + top-k | shared gate/up] -> routed gate/up tiles -> down + combine tiles, one launch.
    Task t (TICKET: from an atomic ticket, so a task only waits on lower tickets already held by running CTAs ->
    deadlock-free for any dispatch order; else blockIdx) waits only on earlier tasks: routed gate/up on the top-k
    flag (ROUTE), down on the h-tile counters of its slots (issuing its weight loads first, so the down weight
    stream overlaps the gate/up tail). SYNC int64: [0] ticket, [16] done, [32] top-k flag, [48 + 16 s] slot s
    counters; the last CTA to finish resets them (graph-replayable). Same arithmetic as the 3-launch v2 path."""
    if TICKET:
        t = gl.atomic_add(SYNC, 1, sem="relaxed", scope="gpu").to(gl.int32)
    else:
        t = gl.program_id(0)
    TF = SYNC + 32
    SC = SYNC + 48
    a1 = NRT + NSH
    a2 = a1 + NUP
    if t < NRT:
        _router_tile(X32, stride_xb, WR, LOGITS, stride_l, WS_R, CNT_R, IDS, WTS, t, ntile_r, tps_r,
                     B, N_R, Kx, E, S_MAX, TF, BB, R, V, TR, TC, SPLIT_K, EP, TOPK, GAX, True, num_warps)
    elif t < a1:
        _up_tile(X32, stride_xb, WU, SU, WG, SG, H16, stride_hb * 2, E, t - NRT, B, Fe, Kx,
                 row_stride_u, UFMT, UP, UGROUP, BB, UR, UV, UTR, UTC, num_warps)
        _signal(SC, num_warps)
    elif t < a2:
        u = t - a1
        slot = s_up0 + u // NUT
        if ROUTE:
            _spin(TF, 1, ERR, MAX_SPIN)
            eid = gl.load(IDS + slot, cache_modifier=".cg")
        else:
            eid = gl.load(IDS + slot)
        if eid >= 0:
            _up_tile(X32, stride_xb, WU, SU, WG, SG, H16 + slot * (2 * h_slot_stride), stride_hb * 2, eid, u % NUT, B,
                     Fe, Kx, row_stride_u, UFMT, UP, UGROUP, BB, UR, UV, UTR, UTC, num_warps)
            _signal(SC + 16 * slot, num_warps)
    elif t < a2 + NDN:
        dd = t - a2
        if ROUTE:
            _spin(TF, 1, ERR, MAX_SPIN)
        _down_tile(H32, h_slot_stride, stride_hb, WD, SD, IDS, WTS, RES, OUT, stride_rb, stride_ob,
                   WS_D, CNT_D, B, Kx, row_stride_d, S_MAX, slots_per_split, dd % ntile_d, dd // ntile_d,
                   SC, 1 - ROUTE, NUT, ERR, KD, UFMT, UP, UGROUP, BB, DR, DV, DTR, DTC, SPC, DSPLIT, EXACT,
                   True, MAX_SPIN, num_warps, TREE16)
    # completion: the last CTA resets the ticket, flags and counters for the next launch
    gl.thread_barrier()
    done = gl.atomic_add(SYNC + 16, 1, sem="acq_rel", scope="gpu")
    if done == a2 + NDN - 1:
        LS: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
        sv = gl.arange(0, SP, layout=LS)
        gl.store(SC + 16 * sv, gl.zeros([SP], gl.int64, layout=LS), mask=sv < S_MAX)
        gl.store(TF, 0)
        gl.store(SYNC, 0)
        gl.store(SYNC + 16, 0)


# ----------------------------------------------------------------------------- down + combine
@gluon.jit
def _xpairs_cg(xp, t, mask, P: gl.constexpr, CW: gl.constexpr):
    """= _xpairs (no norm, not staged) with L2-only loads (data produced inside the same launch)."""
    BW: gl.constexpr = 8 if P == 8 else 16
    xs = (gl.load(xp + t * (CW * P), mask=mask, other=0, cache_modifier=".cg"),)
    for p in gl.static_range(1, P):
        xs = xs + (gl.load(xp + t * (CW * P) + p * BW, mask=mask, other=0, cache_modifier=".cg"),)
    return xs


@gluon.jit
def _down_tile(H32, h_slot_stride, stride_hb, W, SZ, IDS, WTS, RES, OUT, stride_rb, stride_ob,
               WS, CNT, B, D, row_stride, S_MAX, slots_per_split, pid_n, pid_s,
               SC, s_wait_lo, NUT, ERR,
               K: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr,
               BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr,
               TC: gl.constexpr, SPC: gl.constexpr, SPLIT: gl.constexpr, EXACT: gl.constexpr,
               WAIT: gl.constexpr, MAX_SPIN: gl.constexpr, num_warps: gl.constexpr, TREE16: gl.constexpr = False):
    """Body of moe_down_combine_kernel for column tile pid_n / slot split pid_s (see there).
    WAIT (in-launch producer, moe_layer_kernel): every used slot s >= s_wait_lo is awaited (int64 counter
    SC + 16 s >= NUT) after this chunk's weight loads are issued and before its h is read (L2-only loads).
    TREE16 (EXACT, S <= 16, SPLIT = 4, SPC = 4): CTA pid_s = g takes slots {2g, 2g+1, 2g+8, 2g+9} and the slot
    terms are summed in exactly combine_kernel's tl.sum tree for SP = 16 (its [1,8]x[2,16]x[4,1] layout: s bit 3
    within thread, then bit 0 (shfl 16), then bits 2, 1 (the warp partials)): bit-identical even when the fp32 sum
    of the fp16 terms is inexact."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    KT: gl.constexpr = (K // (2 * P)) // CW
    n_w = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nloc = gl.expand_dims(gl.minimum(n_w, D - 1), 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    if P == 1:
        xk = j_x
    else:
        BW: gl.constexpr = 8 if P == 8 else 16
        xk = (j_x // BW) * (BW * P) + j_x % BW
    xm = bb < B
    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    b3 = gl.expand_dims(gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1), 2)  # [BB, 1, 1]
    n3 = gl.expand_dims(gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0), 2)
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    ytot = gl.zeros([BB, BN], gl.float32, layout=LY)
    bY = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    nY = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    if TREE16:
        s_lo = 0
        s_hi = 1
    else:
        s_lo = pid_s * slots_per_split
        s_hi = gl.minimum(s_lo + slots_per_split, S_MAX)
    for c0 in range(s_lo, s_hi, SPC):
        terms = ()
        eids = ()
        for i in gl.static_range(SPC):
            if TREE16:
                s = 2 * pid_s + (i % 2) + 8 * (i // 2)
                if WAIT:  # ids written in this launch (moe_layer_kernel ROUTE): L2 read after the acquire
                    eids = eids + (gl.load(IDS + s, mask=s < S_MAX, other=-1, cache_modifier=".cg"),)
                else:
                    eids = eids + (gl.load(IDS + s, mask=s < S_MAX, other=-1),)
            elif WAIT:
                s = c0 + i
                eids = eids + (gl.load(IDS + s, mask=s < s_hi, other=-1, cache_modifier=".cg"),)
            else:
                s = c0 + i
                eids = eids + (gl.load(IDS + s, mask=s < s_hi, other=-1),)
        raws = ()
        for i in gl.static_range(SPC):
            ok = eids[i] >= 0
            nn = nloc + gl.maximum(eids[i], 0) * D
            prep = _wprep(W, SZ, nn, j_w, K, row_stride, FMT, P, GROUP)
            for t in gl.static_range(KT):
                raws = raws + (_wload_m(prep, t, CW, FMT, P, GROUP, ok),)
        if WAIT:
            for i in gl.static_range(SPC):
                s = c0 + i
                if (eids[i] >= 0) & (s >= s_wait_lo):
                    _spin(SC + 16 * s, NUT, ERR, MAX_SPIN)
        for i in gl.static_range(SPC):
            if TREE16:
                s = 2 * pid_s + (i % 2) + 8 * (i // 2)
            else:
                s = c0 + i
            ok = eids[i] >= 0
            xp = H32 + s * h_slot_stride + bb * stride_hb + xk
            part = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
            for t in gl.static_range(KT):
                if WAIT:
                    xs = _xpairs_cg(xp, t, xm & ok, P, CW)
                else:
                    xs = _xpairs(xp, xp, t, r2, xm & ok, r2, P, CW, False, False, LX)
                part += _dot(_dequant(raws[i * KT + t], FMT), xs, P)
            if WAIT:
                wv2 = gl.load(WTS + s * BB + bY, mask=(bY < B) & ok, other=0.0, cache_modifier=".cg")
                wv3 = gl.load(WTS + s * BB + b3, mask=(b3 < B) & ok, other=0.0, cache_modifier=".cg")
            else:
                wv2 = gl.load(WTS + s * BB + bY, mask=(bY < B) & ok, other=0.0)
                wv3 = gl.load(WTS + s * BB + b3, mask=(b3 < B) & ok, other=0.0)
            if EXACT:
                ys = gl.sum(part, axis=2)
                if FMT == 1:
                    ys = ys * gl.load(SZ + gl.maximum(eids[i], 0) * D + nY, mask=(nY < D) & ok,
                                      other=0.0).to(gl.float32)
                ys = ys * wv2
                if TREE16:
                    terms = terms + (gl.where(ok, ys.to(gl.float16).to(gl.float32), 0.0),)
                else:
                    ytot += gl.where(ok, ys.to(gl.float16).to(gl.float32), 0.0)
            else:
                wv = wv3
                if FMT == 1:
                    wv = wv * gl.load(SZ + gl.maximum(eids[i], 0) * D + n3, mask=(n3 < D) & ok,
                                      other=0.0).to(gl.float32)
                acc += gl.where(ok, part * wv, 0.0)
        if TREE16:  # (runs once)
            ytot = (terms[0] + terms[2]) + (terms[1] + terms[3])
    if EXACT:
        y = ytot
    else:
        y = gl.sum(acc, axis=2)
    ni = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    m = (bi < B) & (ni < D)
    if SPLIT > 1:
        nb = bi * D + ni
        nbm = (ni < D) & (bi < BB)
        gl.store(WS + pid_s * BB * D + nb, y, mask=nbm)
        gl.thread_barrier()
        arrived = gl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT - 1:
            if TREE16:  # partials of the slot groups g = (bit 2, bit 1): bit 2 first, then bit 1
                p0 = gl.load(WS + 0 * BB * D + nb, mask=nbm, other=0.0, cache_modifier=".cg")
                p1 = gl.load(WS + 1 * BB * D + nb, mask=nbm, other=0.0, cache_modifier=".cg")
                p2 = gl.load(WS + 2 * BB * D + nb, mask=nbm, other=0.0, cache_modifier=".cg")
                p3 = gl.load(WS + 3 * BB * D + nb, mask=nbm, other=0.0, cache_modifier=".cg")
                y = (p0 + p2) + (p1 + p3)
            else:
                y = gl.zeros_like(y)
                for sk in range(SPLIT):
                    y += gl.load(WS + sk * BB * D + nb, mask=nbm, other=0.0, cache_modifier=".cg")
            y = y + gl.load(RES + bi * stride_rb + ni, mask=m, other=0.0).to(gl.float32)
            gl.store(OUT + bi * stride_ob + ni, y.to(gl.float16), mask=m)
            gl.atomic_xchg(CNT + pid_n, 0)
    else:
        y = y + gl.load(RES + bi * stride_rb + ni, mask=m, other=0.0).to(gl.float32)
        gl.store(OUT + bi * stride_ob + ni, y.to(gl.float16), mask=m)


@gluon.jit
def moe_down_combine_kernel(H32, h_slot_stride, stride_hb, W, SZ, IDS, WTS, RES, OUT, stride_rb, stride_ob,
                            WS, CNT, B, D, row_stride, S_MAX, slots_per_split,
                            K: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr,
                            BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr,
                            TC: gl.constexpr, SPC: gl.constexpr, SPLIT: gl.constexpr, EXACT: gl.constexpr,
                            num_warps: gl.constexpr, TREE16: gl.constexpr = False):
    """OUT[b, n] = RES[b, n] + sum_s WTS[s, b] * (W[ids[s] * D + n, :] . h[s, b, :]) for the CTA's BN columns.
    Slots s in [pid_s * slots_per_split, +slots_per_split) in chunks of SPC (all SPC slots' loads issued before
    any dot). SPLIT > 1: fp32 partials -> WS, the last CTA of the column tile sums them in split order.
    EXACT: every slot's term is reduced over K and rounded to fp16 exactly as moe_gemv's down epilogue does
    (y * int8 scale * gate -> fp16; bit-identical when V / TC equal the graph path's down tile, since the K-lane
    accumulation order is the same), then summed in fp32 like combine_kernel (order-independent whenever the fp32
    sum of the fp16 terms is exact, i.e. almost always) -> the output matches the graph path bit for bit in
    practice. EXACT = 0: fp32 accumulation of the unrounded terms (one K reduction per tile; slightly more accurate)."""
    _down_tile(H32, h_slot_stride, stride_hb, W, SZ, IDS, WTS, RES, OUT, stride_rb, stride_ob,
               WS, CNT, B, D, row_stride, S_MAX, slots_per_split, gl.program_id(0), gl.program_id(1),
               CNT, 0, 0, CNT, K, FMT, P, GROUP, BB, R, V, TR, TC, SPC, SPLIT, EXACT, False, 1, num_warps, TREE16)


@gluon.jit
def _wload_m(prep, t, CW: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, ok):
    """_wload with a scalar predicate (empty slot -> no DRAM traffic, zeros)."""
    wp, sp, hp, half = prep
    word = gl.load(wp + t * CW, mask=ok, other=0, cache_modifier=".cg")
    if FMT >= 2:
        sz = gl.load(sp + t * ((CW * 2 * P) // GROUP), mask=ok, other=0)
    else:
        sz = word
    if FMT == 3:
        hi = gl.load(hp + t * (CW // 2), mask=ok, other=0, cache_modifier=".cg")
    else:
        hi = word
    return word, sz, hi, half


# ----------------------------------------------------------------------------- host side
def _gate_tree_axes(E: int, BB: int) -> tuple:
    """Reduction axes (of p reshaped to [BB, 2 x 8], axis 1 = bit 7 of the expert id) reproducing the fp32 tree of
    topk_union_kernel's softmax denominator (EP = 256, num_warps = 4; layouts read from its TTGIR: BB = 1
    [1,2]x[1,32]x[1,4], BB >= 2 [1,1]x[1,32]x[1,4]; within-thread, then shfl.bfly 16..1, then the 4 warp partials
    xor 2, 1). Verified bit-exact on random logits (tests/test_moe_v2.py). () = plain gl.sum (other E)."""
    if triton.next_power_of_2(E) != 256:
        return ()
    bits = (0, 5, 4, 3, 2, 1, 7, 6) if BB == 1 else (7, 4, 3, 2, 1, 0, 6, 5)
    rem, out = list(range(8)), []
    for b in bits:
        out.append(1 + sum(1 for x in rem if x > b))
        rem.remove(b)
    return tuple(out)



def default_down_config(fmt: str, f: int, B: int, exact: bool = True) -> dict:
    """moe_down_combine tile (all slots of a column tile per CTA). exact: the K-lane layout (V, TC) of the graph
    path's down tile (moe_gemv.default_moe_config), so every slot's fp32 dot is bit-identical to it."""
    words = f // EPW[fmt]
    if exact:
        m = default_moe_config(fmt, 0, f, B, "down")
        c = dict(R=1, V=m["V"], TC=m["TC"], num_warps=1 if B == 1 else 2, SPC=3 if B == 1 else 4, EXACT=1)
    elif fmt == "int4":
        c = dict(R=1, V=4, TC=16, num_warps=2, SPC=9 if B == 1 else 8, EXACT=0)
    elif fmt == "int8":
        c = dict(R=1, V=4, TC=32, num_warps=2, SPC=9 if B == 1 else 8, EXACT=0)
    else:
        c = dict(R=1, V=4, TC=16, num_warps=2, SPC=8, EXACT=0)
    while c["TC"] > 1 and words % (c["V"] * c["TC"]) != 0:
        c["TC"] //= 2
    c["TR"] = 32 // c["TC"]
    c["SPLIT"] = 0  # 0: auto = cdiv(S, SPC) (one chunk per CTA); 1: all slots in one CTA (chunks in sequence)
    return c


class MoEV2Buffers:
    """Per-(T) workspaces of the v2 path: router split-K partials + counters, down split partials + counters."""

    def __init__(self, E: int, d: int, T: int, device, k: int = 8, max_split: int | None = None):
        self.BB = triton.next_power_of_2(T)
        max_split = max_split or 1 + min(k * T, E)  # down: up to one slot per split
        self.ws_r = torch.zeros(16 * self.BB * (E + 1), dtype=torch.float32, device=device)
        self.cnt_r = torch.zeros(1024, dtype=torch.int32, device=device)
        self.ws_d = torch.zeros(max_split * self.BB * d, dtype=torch.float32, device=device)
        self.cnt_d = torch.zeros(4096, dtype=torch.int32, device=device)
        self.sync = torch.zeros(48 + 16 * max_split, dtype=torch.int64, device=device)  # moe_layer_kernel
        self.err = torch.zeros(1, dtype=torch.int32, device=device)
        self.hnew = torch.zeros(T, d, dtype=torch.float16, device=device)  # fused-norm residual fp16(tmp + h)
        self.yd = None  # graph-path down output (allocated on first use of the OLD down)

    def check(self):
        if int(self.err.item()):
            raise RuntimeError("moe_layer_kernel watchdog: a wait timed out")


def moe_route(x, w_router: QWeight, logits, ids, wts, buf: MoEV2Buffers, *, k: int, w_up: QWeight | None = None,
              w_gate: QWeight | None = None, hs=None, f: int = 0, router_cfg: dict | None = None,
              up_cfg: dict | None = None, norm: tuple | None = None, w_up_sh: QWeight | None = None,
              w_gate_sh: QWeight | None = None):
    """Router logits (fp16, bit-identical to gemv(x, w_router, config=router_cfg)) + top-k/union into ids/wts
    (as topk_union_kernel, SG=True) + optionally the shared expert's gate/up (expert id E) into hs [BB, f].
    w_up_sh / w_gate_sh: the shared expert's own int8 QWeights [f, K] (then the stacks w_up / w_gate hold only the
    routed experts and the shared tiles run the int8 tile code at the int8 tile config).
    norm = (tmp, h, w, eps, offset, hnew): fuse add_rmsnorm(tmp, h, w) (bit-identical, d = 2048 only): x is then
    an OUTPUT (x' written by CTA 0), the new residual fp16(tmp + h) goes to hnew (h is not modified)."""
    B, K = x.shape
    N = w_router.N
    E = N - 1
    assert w_router.fmt == "fp16" and x.stride(1) == 1 and K == w_router.K
    cfg = dict(default_config("fp16", N, K, B))
    # warps per router CTA (rows per CTA only; the per-row arithmetic and so the logits bits do not depend on it):
    # measured best 1 at T = 1, 2 at T = 2-3, 4 at T >= 4 (run6)
    cfg["num_warps"] = 1 if B == 1 else (2 if B < 4 else 4)
    if router_cfg:
        cfg.update(router_cfg)
    assert not cfg.get("MMA") and int(cfg.get("PF", 1)) == 1 and not cfg.get("PD", 0), cfg
    R, V, TR, TC, nw = cfg["R"], cfg["V"], cfg["TR"], cfg["TC"], cfg["num_warps"]
    BN, CW = R * TR * nw, V * TC
    words = K // 2
    assert words % CW == 0
    ntile = triton.cdiv(N, BN)
    KT = words // CW
    split = min(cfg["SPLIT_K"], KT)
    tps = triton.cdiv(KT, split)
    split = triton.cdiv(KT, tps)
    BB = triton.next_power_of_2(B)
    assert BB == buf.BB and split <= 16 and ntile + 1 <= buf.cnt_r.numel()
    incta = bool(cfg.get("INCTA", 1)) and tps * split == KT
    S_MAX = ids.numel()
    nsh = 0
    ucfg = dict(R=1, V=1, TR=32, TC=1, num_warps=nw)
    sh_eid = E
    if hs is not None:
        # tile config of the stack's format (also for a separate int8 shared expert: the graph path runs slot 0 at
        # the stack's V / TC, and the same K-lane order keeps h[0] bit-identical between the two paths)
        ucfg = dict(default_moe_config(w_up.fmt, f, K, B, "up"))
        if up_cfg:
            ucfg.update(up_cfg)
        ucfg["num_warps"] = nw
        nsh = triton.cdiv(f, ucfg["R"] * ucfg["TR"] * nw)
        assert w_gate is not None and w_gate.fmt == w_up.fmt
        if w_up_sh is not None:  # shared expert with its own int8 weights: expert 0 of [f, K]
            assert w_gate_sh is not None and w_up_sh.fmt == "int8" and w_gate_sh.fmt == "int8" and w_up_sh.N == f \
                and w_up_sh.K == K and (K // 2) % (ucfg["V"] * ucfg["TC"]) == 0, (w_up_sh, f, K, ucfg)
            w_up, w_gate, sh_eid = w_up_sh, w_gate_sh, 0
    uf = w_up.fmt if hs is not None else "fp16"
    wu = _i32(w_up.data) if hs is not None else logits
    su = _scales(w_up, logits) if hs is not None else logits
    wg = _i32(w_gate.data) if hs is not None else logits
    sg = _scales(w_gate, logits) if hs is not None else logits
    hs_ = hs if hs is not None else logits
    nkw = {}
    if norm is not None:
        tmp, hold, nwt, eps, offset, hnew = norm
        assert K == 2048 and incta and tmp.stride(1) == 1 and hold.stride(1) == 1 and hnew.stride(1) == 1
        nkw = dict(TMP=tmp, HOLD=hold, TMP32=_i32(tmp), HOLD32=_i32(hold), NWG32=_i32(nwt), XN32=_i32(x),
                   HN32=_i32(hnew), stride_t=tmp.stride(0), stride_h=hold.stride(0), stride_xo=x.stride(0),
                   stride_ho=hnew.stride(0), eps=float(eps), offset=float(offset), NORM=True, DW=K // 2,
                   KTPR=triton.next_power_of_2(KT),
                   KTPU=triton.next_power_of_2((K // EPW[w_up.fmt]) // (ucfg["V"] * ucfg["TC"])) if hs is not None else 1)
    moe_route_kernel[((ntile if incta else ntile * split) + nsh,)](
        _i32(x), x.stride(0) // 2, _i32(w_router.data), logits, logits.stride(0), buf.ws_r, buf.cnt_r, ids, wts,
        wu, su, wg, sg, hs_, hs_.stride(0) if hs is not None else 0, ntile, tps,
        B, N, K, E, S_MAX, f, wu.stride(0) if hs is not None else 0, sh_eid,
        BB=BB, R=R, V=V, TR=TR, TC=TC, SPLIT_K=split, EP=max(triton.next_power_of_2(E), 32 * nw), TOPK=k,
        GAX=gl.constexpr(_gate_tree_axes(E, BB)), NSH=nsh,
        UFMT=FMT_ID[uf], UP=EPW[uf] // 2, UGROUP=(w_up.group or 128) if hs is not None else 128,
        UR=ucfg["R"], UV=ucfg["V"], UTR=ucfg["TR"], UTC=ucfg["TC"], num_warps=nw, INCTA=incta, TPS=tps, **nkw)


def moe_down_combine(h, w_down: QWeight, ids, wts, res, out, buf: MoEV2Buffers, *, B: int, d: int,
                     config: dict | None = None):
    """out[b] = res[b] + sum_s wts[s, b] * down_{ids[s]}(h[s, b]); h fp16 [S, BB, f]; out may alias res."""
    f = h.shape[-1]
    fmt = w_down.fmt
    exact = bool((config or {}).get("EXACT", 1))
    cfg = dict(default_down_config(fmt, f, B, exact))
    if config:
        cfg.update(config)
    if "TC" in (config or {}) and "TR" not in config:
        cfg["TR"] = 32 // cfg["TC"]
    R, V, TR, TC, nw, SPC = cfg["R"], cfg["V"], cfg["TR"], cfg["TC"], cfg["num_warps"], cfg["SPC"]
    BN, CW = R * TR * nw, V * TC
    P = EPW[fmt] // 2
    words = f // EPW[fmt]
    assert words % CW == 0 and (P == 1 or CW % 16 == 0) and (P < 4 or (CW * 2 * P) % (w_down.group or 128) == 0), \
        (fmt, f, cfg)
    S = ids.numel()
    tree = bool(cfg.get("EXACT", 1)) and 8 < S <= 16 and bool(cfg.get("TREE", 1))
    if tree:  # combine_kernel's SP = 16 summation tree (bit-identical even for inexact fp32 sums)
        split, sps, SPC = 4, 4, 4
    else:
        split = int(cfg.get("SPLIT", 0)) or triton.cdiv(S, SPC)
        sps = triton.cdiv(S, split)
        split = triton.cdiv(S, sps)
    BB = h.shape[1]
    ntile = triton.cdiv(d, BN)
    assert split * BB * d <= buf.ws_d.numel() and ntile <= buf.cnt_d.numel()
    moe_down_combine_kernel[(ntile, split)](
        _i32(h), h.stride(0) // 2, h.stride(1) // 2, _i32(w_down.data), _scales(w_down, out), ids, wts, res, out,
        res.stride(0), out.stride(0), buf.ws_d, buf.cnt_d, B, d, _i32(w_down.data).stride(0), S, sps,
        K=f, FMT=FMT_ID[fmt], P=P, GROUP=w_down.group or 128, BB=BB, R=R, V=V, TR=TR, TC=TC, SPC=SPC,
        SPLIT=split, EXACT=bool(cfg.get("EXACT", 1)), num_warps=nw, TREE16=tree)
    return out


def moe_layer(x, res, w_router, w_gate, w_up, w_down, logits, ids, wts, hb, buf: MoEV2Buffers, *, k: int, f: int,
              d: int, B: int, cfg: dict | None = None, route: bool = True, ticket: bool = True,
              max_spin: int = 1 << 22):
    """moe_layer_kernel launch. route=True: the whole MoE FFN after the norm in ONE launch; route=False: the routed
    gate/up + down/combine only (moe_route with the shared expert must have run before)."""
    cfg = cfg or {}
    K = x.shape[1]
    E = w_router.N - 1
    BB = triton.next_power_of_2(B)
    S = ids.numel()
    fmt = w_up.fmt
    assert w_gate.fmt == fmt and w_down.fmt == fmt and BB == buf.BB
    rc = dict(default_config("fp16", w_router.N, K, B))
    rc.update(cfg.get("router") or {})
    nw = rc["num_warps"]
    R, V, TR, TC = rc["R"], rc["V"], rc["TR"], rc["TC"]
    ntile_r = triton.cdiv(w_router.N, R * TR * nw)
    KT = (K // 2) // (V * TC)
    split = min(rc["SPLIT_K"], KT)
    tps = triton.cdiv(KT, split)
    split = triton.cdiv(KT, tps)
    uc = dict(default_moe_config(fmt, f, K, B, "up"))
    uc.update(cfg.get("up") or {})
    uc["num_warps"] = nw
    NUT = triton.cdiv(f, uc["R"] * uc["TR"] * nw)
    exact = bool((cfg.get("down") or {}).get("EXACT", 1))
    dc = dict(default_down_config(fmt, f, B, exact))
    dc.update(cfg.get("down") or {})
    if "TC" in (cfg.get("down") or {}) and "TR" not in cfg["down"]:
        dc["TR"] = 32 // dc["TC"]
    dc["num_warps"] = nw
    ntile_d = triton.cdiv(d, dc["R"] * dc["TR"] * nw)
    tree = exact and 8 < S <= 16 and bool(dc.get("TREE", 1))
    if tree:
        dsplit, sps, dc["SPC"] = 4, 4, 4
    else:
        dsplit = int(dc.get("SPLIT", 0)) or triton.cdiv(S, dc["SPC"])
        sps = triton.cdiv(S, dsplit)
        dsplit = triton.cdiv(S, sps)
    NRT = ntile_r * split if route else 0
    NSH = NUT if route else 0
    s_up0 = 0 if route else 1
    NUP = (S - s_up0) * NUT
    NDN = ntile_d * dsplit
    P = EPW[fmt] // 2
    wu, wg, wd = _i32(w_up.data), _i32(w_gate.data), _i32(w_down.data)
    moe_layer_kernel[(NRT + NSH + NUP + NDN,)](
        _i32(x), x.stride(0) // 2, _i32(w_router.data), logits, logits.stride(0), buf.ws_r, buf.cnt_r, ntile_r, tps,
        w_router.N, E, wu, _scales(w_up, logits), wg, _scales(w_gate, logits), wu.stride(0), hb, _i32(hb),
        hb.stride(0) // 2, hb.stride(1) // 2, f, K, wd, _scales(w_down, logits), wd.stride(0), ids, wts, res, res,
        res.stride(0), res.stride(0), buf.ws_d, buf.cnt_d, sps, ntile_d, buf.sync, buf.err, B, S, NRT, NSH, NUP, NDN,
        NUT, s_up0,
        ROUTE=route, BB=BB, R=R, V=V, TR=TR, TC=TC, SPLIT_K=split, EP=max(triton.next_power_of_2(E), 32 * nw),
        TOPK=k, GAX=gl.constexpr(_gate_tree_axes(E, BB)), UFMT=FMT_ID[fmt], UP=P, UGROUP=w_up.group or 128,
        UR=uc["R"], UV=uc["V"], UTR=uc["TR"], UTC=uc["TC"], KD=f, DR=dc["R"], DV=dc["V"], DTR=dc["TR"],
        DTC=dc["TC"], SPC=dc["SPC"], DSPLIT=dsplit, EXACT=exact, TICKET=ticket, MAX_SPIN=max_spin,
        SP=triton.next_power_of_2(S), num_warps=nw, TREE16=tree)
    return res


def moe_v2_step(x, res, w_router, w_gate, w_up, w_down, logits, ids, wts, hb, buf: MoEV2Buffers, *, k: int,
                f: int, d: int, B: int, cfg: dict | None = None, norm: tuple | None = None):
    """The MoE FFN after the norm: x = x' fp16 [B, d] (normalized), res [B, d] (updated in place: res += MoE(x)).
    hb fp16 [S, BB, f], ids int32 [S], wts fp32 [S, BB], logits fp16 [B, E+1].
    cfg["launch"]: 3 (default: route | routed gate/up | down+combine), 2 (route | moe_layer_kernel(route=False)),
    1 (moe_layer_kernel(route=True)); cfg["ticket"] (default True) for the 1-2 launch forms."""
    cfg = cfg or {}
    nl = int(cfg.get("launch", 3))
    if nl == 1:
        return moe_layer(x, res, w_router, w_gate, w_up, w_down, logits, ids, wts, hb, buf, k=k, f=f, d=d, B=B,
                         cfg=cfg, route=True, ticket=bool(cfg.get("ticket", True)))
    sh = bool(cfg.get("shared_in_route", True)) or nl == 2  # False: shared expert = slot 0 of the grouped gate/up
    rres = res
    nt = None
    if norm is not None:  # norm = (tmp, w, eps, offset): fused add_rmsnorm(tmp, res, w) -> x' into x
        assert nl == 3
        tmp, nwt, eps, offset = norm
        if buf.hnew is None or buf.hnew.shape[0] < B:
            buf.hnew = torch.zeros(B, d, dtype=torch.float16, device=x.device)
        rres = buf.hnew[:B]
        nt = (tmp, res, nwt, eps, offset, rres)
    moe_route(x, w_router, logits, ids, wts, buf, k=k, w_up=w_up, w_gate=w_gate, hs=hb[0] if sh else None, f=f,
              router_cfg=cfg.get("router"), up_cfg=cfg.get("shared_up"), norm=nt)
    if nl == 2:
        return moe_layer(x, res, w_router, w_gate, w_up, w_down, logits, ids, wts, hb, buf, k=k, f=f, d=d, B=B,
                         cfg=cfg, route=False, ticket=bool(cfg.get("ticket", True)))
    if sh:
        moe_gemv(x, 0, w_up, f, ids[1:], hb[1:], gate=w_gate, config=cfg.get("up"), B=B)
    else:
        moe_gemv(x, 0, w_up, f, ids, hb, gate=w_gate, config=cfg.get("up"), B=B)
    return moe_v2_down(hb, w_down, ids, wts, rres, res, buf, B=B, d=d, config=cfg.get("down"))


def moe_v2_down(hb, w_down, ids, wts, res_in, out, buf: MoEV2Buffers, *, B: int, d: int, config: dict | None = None,
                w_down_sh: QWeight | None = None):
    """out = res_in + sum_s wts[s] * down(h[s]): by default (config["OLD"] = 1) the graph path's grouped down +
    combine (measured fastest exact option at every T, data/measurements/moe_v2/run6.jsonl); OLD = 0:
    moe_down_combine (one launch; bit-identical via TREE16 at T = 1 but slower).
    w_down_sh: the shared expert's own int8 down [d, f] (slot 0; OLD path only)."""
    dcfg = dict(config or {})
    if dcfg.pop("OLD", True):
        S = ids.numel()
        if buf.yd is None or buf.yd.shape[0] < S:
            buf.yd = torch.zeros(S, hb.shape[1], d, dtype=torch.float16, device=hb.device)
        yd = buf.yd[:S]
        moe_gemv(hb, hb.stride(0), w_down, d, ids, yd, wts=wts, config=dcfg or None, B=B, role="down",
                 shared=w_down_sh)
        combine_kernel[(triton.cdiv(d, 128),)](yd, ids, res_in, out, B, d, S, BB=hb.shape[1],
                                               SP=triton.next_power_of_2(S), BLOCK=128, num_warps=4)
        return out
    assert w_down_sh is None, "moe_down_combine (OLD = 0) has no separate shared-expert format; use the default"
    return moe_down_combine(hb, w_down, ids, wts, res_in, out, buf, B=B, d=d, config=dcfg)
