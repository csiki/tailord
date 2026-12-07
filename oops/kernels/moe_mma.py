"""Tensor-core grouped MoE GEMV for verify widths T = 5..8 (RTX 3090 Ti, sm_86): no power-of-two cost cliff.

Why. The CUDA-core grouped kernel (`moe_gemv.moe_gemv_kernel`) pads the T verify rows to BB = next_pow2(T) and
does one f16x2 dot (4 HFMA2 + 2 cvt + 2 fadd) per weight word *per padded row*, with BB x R x V fp32 accumulators
per thread. At BB = 8 that is ~85 issue slots per int4 word and 173-190 registers (10-11 warps/SM), so T = 5 costs
like T = 8 and T = 8 costs ~2x T = 4 at the same union (int4 corr: 84 vs 43 us/layer).

What. The weights-as-A tensor-core scheme of `gemv.gemv_mmaa_kernel` (dense verify GEMV, already used for T >= 3
by the dense projections) on the grouped (slot, expert id) grid of `moe_gemv`:
  * mma.m16n8k16, A = 16 dequantized weight rows x k16 *as they sit in registers* (lane (g, t) holds words
    v + V t (+ 4V w for WK K-warps) of rows 16 mb + g and + 8), B = x' (k16 x 8 batch columns) loaded in the
    matching K order ("B fragment as loaded"), fp32 accumulate. The 8 batch columns are the mma N dimension, so
    T = 5..8 cost the same issue slots as T = 8 and no more than ~1 dequant + 1 mma per word per lane.
  * grid (cdiv(Ne, BN), S): slot -> expert id on device (ids[s] < 0: empty slot, the CTA exits), stacked rows
    eid * Ne + n, per-slot activations (x_slot_stride, 0 = shared x) and outputs, SwiGLU (gate = W2) and the
    routing-weight epilogue (wts[s, b]) exactly as `moe_gemv`.
  * `combine_rows_kernel`: out[b] = res[b] + sum_s yd[s, b] over the used slots only (16-slot chunks, fixed slot
    order, fp32), grid (d / BLOCK, T) instead of `combine_kernel`'s d / 128 CTAs looping all S_MAX slots per row.

Numerics vs the CUDA-core graph path: same routing (router and top-k unchanged: same experts, slots, gates). The
expert dot products differ by rounding only: the mma forms exact fp16 products and sums them in fp32, the CUDA-core
path sums 4 fp16 products in fp16 before converting (so this path is the more accurate one); h and yd are rounded
to fp16 at the same points. Combine sums the same fp16 slot terms in fp32 in a different order. => outputs within
fp16 rounding, not bit-identical. Batch-row independent (a row's result does not depend on T or the other rows).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .gemv import EPW, FMT_ID, _dequant, _mma_a, _wa_reduce, _wload, _wprep, _xk, _xpair
from .quant import QWeight


@gluon.jit
def _xs_tile(xp, t, xm, P: gl.constexpr, CW: gl.constexpr):
    xs = (_xpair(xp, xp, t, xm, xm, 0, P, CW, False),)
    for p in gl.static_range(1, P):
        xs = xs + (_xpair(xp, xp, t, xm, xm, p, P, CW, False),)
    return xs


@gluon.jit
def moe_mmaa_kernel(X32, x_slot_stride, stride_xb, W, S, W2, S2, IDS, WTS, wts_stride, Y, y_slot_stride, stride_yb,
                    B, Ne, K, row_stride, WS, SS, WS2, SS2, sh_row_stride,
                    FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, R: gl.constexpr, V: gl.constexpr,
                    WK: gl.constexpr, GATED: gl.constexpr, SCALE_OUT: gl.constexpr, PF: gl.constexpr,
                    num_warps: gl.constexpr, SH: gl.constexpr = False):
    """Y[slot, b, n] = epi(sum_k W[ids[slot] * Ne + n, k] * X[slot, b, k]), b < B <= 8, rows n of tile pid_n.
    epi: int8 per-channel scale, SwiGLU with W2 (= gate) if GATED, * WTS[slot, b] if SCALE_OUT.
    PF = 1: one-tile-ahead register prefetch of the weight words.
    SH: slot 0 reads the shared expert's own int8 weights WS / SS (/ WS2 / SS2) [Ne, K] (as moe_gemv_kernel)."""
    pid_n = gl.program_id(0)
    slot = gl.program_id(1)
    eid = gl.load(IDS + slot)
    if SH and slot == 0:
        _mma_tile(X32, x_slot_stride, stride_xb, WS, SS, WS2, SS2, WTS, wts_stride, Y, y_slot_stride, stride_yb,
                  B, Ne, K, sh_row_stride, slot, 0, pid_n, 1, 2, 128, R, V, WK, GATED, SCALE_OUT, PF, num_warps)
    elif eid >= 0:
        _mma_tile(X32, x_slot_stride, stride_xb, W, S, W2, S2, WTS, wts_stride, Y, y_slot_stride, stride_yb,
                  B, Ne, K, row_stride, slot, eid, pid_n, FMT, P, GROUP, R, V, WK, GATED, SCALE_OUT, PF, num_warps)


@gluon.jit
def _mma_tile(X32, x_slot_stride, stride_xb, W, S, W2, S2, WTS, wts_stride, Y, y_slot_stride, stride_yb,
              B, Ne, K, row_stride, slot, eid, pid_n,
              FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, R: gl.constexpr, V: gl.constexpr,
              WK: gl.constexpr, GATED: gl.constexpr, SCALE_OUT: gl.constexpr, PF: gl.constexpr,
              num_warps: gl.constexpr):
    """One (row tile, slot) of moe_mmaa_kernel for expert eid of the stack W."""
    WR: gl.constexpr = num_warps // WK
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [WR, WK], [1, 0])
    BH: gl.constexpr = R * 8 * WR
    BN: gl.constexpr = 2 * BH
    CW: gl.constexpr = V * 4 * WK
    i = gl.arange(0, BH, layout=gl.SliceLayout(1, L))
    gq = (i // R) % 8
    mb = (i % R) + R * (i // (8 * R))
    nlo = pid_n * BN + 16 * mb + gq
    nn_l = gl.expand_dims(gl.minimum(nlo, Ne - 1) + eid * Ne, 1)
    nn_h = gl.expand_dims(gl.minimum(nlo + 8, Ne - 1) + eid * Ne, 1)
    gb = gl.expand_dims(gq, 1)  # batch column this lane feeds into the B fragment
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xp = X32 + slot * x_slot_stride + gb * stride_xb + _xk(j_w, P)
    xm = (gb < B) & (j_w >= 0)
    KT = (K // (2 * P)) // CW
    pl = _wprep(W, S, nn_l, j_w, K, row_stride, FMT, P, GROUP)
    ph = _wprep(W, S, nn_h, j_w, K, row_stride, FMT, P, GROUP)
    pl2 = _wprep(W2, S2, nn_l, j_w, K, row_stride, FMT, P, GROUP)
    ph2 = _wprep(W2, S2, nn_h, j_w, K, row_stride, FMT, P, GROUP)
    z = gl.zeros([BH, CW], gl.float32, layout=L)
    c = (z, z, z, z)
    cg = (z, z, z, z)
    if PF > 0:
        q_l = _wload(pl, 0, CW, FMT, P, GROUP)
        q_h = _wload(ph, 0, CW, FMT, P, GROUP)
        q_l2 = q_l
        q_h2 = q_h
        if GATED:
            q_l2 = _wload(pl2, 0, CW, FMT, P, GROUP)
            q_h2 = _wload(ph2, 0, CW, FMT, P, GROUP)
        for t in range(0, KT):
            tn = gl.minimum(t + 1, KT - 1)  # last iteration re-loads its own tile (L2 hit), no branch
            rl = q_l
            rh = q_h
            q_l = _wload(pl, tn, CW, FMT, P, GROUP)
            q_h = _wload(ph, tn, CW, FMT, P, GROUP)
            rl2 = q_l2
            rh2 = q_h2
            if GATED:
                q_l2 = _wload(pl2, tn, CW, FMT, P, GROUP)
                q_h2 = _wload(ph2, tn, CW, FMT, P, GROUP)
            xs = _xs_tile(xp, t, xm, P, CW)
            c = _mma_a(_dequant(rl, FMT), _dequant(rh, FMT), xs, c, P, False)
            if GATED:
                cg = _mma_a(_dequant(rl2, FMT), _dequant(rh2, FMT), xs, cg, P, False)
    else:
        for t in range(0, KT):
            rl = _wload(pl, t, CW, FMT, P, GROUP)
            rh = _wload(ph, t, CW, FMT, P, GROUP)
            xs = _xs_tile(xp, t, xm, P, CW)
            c = _mma_a(_dequant(rl, FMT), _dequant(rh, FMT), xs, c, P, False)
            if GATED:
                rl2 = _wload(pl2, t, CW, FMT, P, GROUP)
                rh2 = _wload(ph2, t, CW, FMT, P, GROUP)
                cg = _mma_a(_dequant(rl2, FMT), _dequant(rh2, FMT), xs, cg, P, False)
    y = _wa_reduce(c, BH, V, WK)
    yg = _wa_reduce(cg, BH, V, WK)
    LO: gl.constexpr = y.type.layout
    ii = gl.arange(0, BH, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, LO))))
    tt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, LO))))
    cc = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, LO))))
    hh = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, LO))))
    i4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(ii, 1), 2), 3)
    t4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(tt, 0), 2), 3)
    c4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(cc, 0), 1), 3)
    h4 = gl.expand_dims(gl.expand_dims(gl.expand_dims(hh, 0), 1), 2)
    bi = 2 * t4 + c4
    ni = pid_n * BN + 16 * ((i4 % R) + R * (i4 // (8 * R))) + (i4 // R) % 8 + 8 * h4
    nmask = ni < Ne
    if FMT == 1:
        y = y * gl.load(S + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
        if GATED:
            yg = yg * gl.load(S2 + eid * Ne + ni, mask=nmask, other=0.0).to(gl.float32)
    if GATED:
        y = y * (yg / (1.0 + gl.exp(-yg)))
    bm = bi < B
    if SCALE_OUT:
        y = y * gl.load(WTS + slot * wts_stride + bi, mask=bm, other=0.0)
    gl.store(Y + slot * y_slot_stride + bi * stride_yb + ni, y.to(Y.dtype.element_ty), mask=bm & nmask)


@triton.jit
def combine_rows_kernel(YD, IDS, RES, OUT, D, S_MAX, stride_ys, stride_yb, SP: tl.constexpr, SPB: tl.constexpr,
                        BLOCK: tl.constexpr):
    """OUT[b, c] = RES[b, c] + sum over used slots s (ids[s] >= 0, a prefix) of YD[s, b, c]; program (c tile, b).
    Slots in chunks of SPB (one [SPB, BLOCK] load per chunk), fp32, fixed order. RES may alias OUT."""
    pid = tl.program_id(0)
    b = tl.program_id(1)
    s_all = tl.arange(0, SP)
    nused = tl.sum((tl.load(IDS + s_all, mask=s_all < S_MAX, other=-1) >= 0).to(tl.int32), axis=0)
    c = pid * BLOCK + tl.arange(0, BLOCK)
    cm = c < D
    s = tl.arange(0, SPB)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s0 in range(0, nused, SPB):
        sm = (s0 + s) < nused
        y = tl.load(YD + (s0 + s)[:, None] * stride_ys + b * stride_yb + c[None, :], mask=sm[:, None] & cm[None, :],
                    other=0.0)
        acc += tl.sum(y.to(tl.float32), axis=0)
    acc += tl.load(RES + b * D + c, mask=cm, other=0.0).to(tl.float32)
    tl.store(OUT + b * D + c, acc.to(OUT.dtype.element_ty), mask=cm)


# ----------------------------------------------------------------------------- host side
def default_mma_config(fmt: str, Ne: int, K: int, role: str = "up") -> dict:
    """R (row pairs of 8 per lane), V (words per lane per tile), WK (warps along K), num_warps, PF."""
    words = K // EPW[fmt]
    if role == "up":
        c = dict(R=1, V=4, WK=1, num_warps=2, PF=0)
    else:
        c = dict(R=1, V=4, WK=1, num_warps=2, PF=0)
    while c["V"] * 4 * c["WK"] > words:
        c["WK"] = max(1, c["WK"] // 2)
    return c


def _i32(t):
    return t if t.dtype == torch.int32 else t.view(torch.int32)


def _scales(q: QWeight, dummy):
    return q.scale if q.fmt == "int8" else (_i32(q.sz) if q.sz is not None else dummy)


def moe_mma(x, x_slot_stride, qw: QWeight, Ne: int, ids, y, *, gate: QWeight | None = None, wts=None,
            config: dict | None = None, B: int | None = None, role: str = "up", shared: QWeight | None = None,
            shared_gate: QWeight | None = None):
    """Tensor-core grouped GEMV launch (same interface as moe_gemv.moe_gemv). x: fp16 [*, >=B, K] (x_slot_stride
    elements between slots; 0 = shared x), qw: stacked [(E+1)*Ne, K] int4 / int8, ids: int32 [S], y: [S, BBy, Ne]
    (fp16 or fp32), wts fp32 [S, BBw]. B <= 8."""
    K = x.shape[-1]
    B = B or x.shape[-2]
    assert 1 <= B <= 8
    S = ids.numel()
    fmt = qw.fmt
    assert fmt in ("int4", "int8"), fmt
    cfg = dict(default_mma_config(fmt, Ne, K, role))
    if config:
        cfg.update(config)
    R, V, WK, nw = cfg["R"], cfg["V"], cfg["WK"], cfg["num_warps"]
    assert nw % WK == 0
    BN, CW = 2 * R * 8 * (nw // WK), V * 4 * WK
    P = EPW[fmt] // 2
    words = K // EPW[fmt]
    assert words % CW == 0 and CW % 16 == 0 and (P < 4 or (CW * 2 * P) % (qw.group or 128) == 0), (fmt, K, cfg)
    assert Ne % 16 == 0
    assert y.shape[1] >= B and (wts is None or wts.shape[1] >= B)
    data = _i32(qw.data)
    Sx = _scales(qw, y)
    data2, S2 = (_i32(gate.data), _scales(gate, y)) if gate is not None else (data, Sx)
    sh = shared is not None
    if sh:
        assert shared.fmt == "int8" and shared.N == Ne and shared.K == K and (gate is None) == (shared_gate is None) \
            and (K // 2) % CW == 0, (shared.fmt, shared.N, Ne, shared.K, K, cfg)
        ws_, ss_ = _i32(shared.data), shared.scale
        ws2, ss2 = (_i32(shared_gate.data), shared_gate.scale) if shared_gate is not None else (ws_, ss_)
        sh_rs = ws_.stride(0)
    else:
        ws_, ss_, ws2, ss2, sh_rs = data, Sx, data2, S2, 0
    grid = (triton.cdiv(Ne, BN), S)
    moe_mmaa_kernel[grid](_i32(x), x_slot_stride // 2, x.stride(-2) // 2, data, Sx, data2, S2, ids,
                          wts if wts is not None else y, wts.stride(0) if wts is not None else 0,
                          y, y.stride(0), y.stride(1), B, Ne, K, data.stride(0), ws_, ss_, ws2, ss2, sh_rs,
                          FMT=FMT_ID[fmt], P=P, GROUP=qw.group or 128, R=R, V=V, WK=WK,
                          GATED=gate is not None, SCALE_OUT=wts is not None, PF=int(cfg.get("PF", 0)), num_warps=nw,
                          SH=sh)
    return y


def combine_rows(yd, ids, res, out, B: int, d: int, *, block: int = 256, spb: int = 16, num_warps: int = 4):
    """out[b] = res[b] + sum_used_s yd[s, b] (res may alias out), grid (d / block, B)."""
    S = ids.numel()
    combine_rows_kernel[(triton.cdiv(d, block), B)](yd, ids, res, out, d, S, yd.stride(0), yd.stride(1),
                                                    SP=triton.next_power_of_2(S), SPB=spb, BLOCK=block,
                                                    num_warps=num_warps)
    return out
