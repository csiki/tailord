"""Persistent MoE-decode megakernel (Gluon, sm_86): L chained MoE FFN layers in ONE cooperative launch.

Same execution model as `oops.megakernel.interp` (all CTAs co-resident, release/acquire counters in
L2, generation-based waits so counters never need resetting, watchdog-capped spins), but with
*dynamic* expert tasks: the weight rows a task streams are chosen on device from the routing result.
Tasks are implicit (no descriptor table): per layer, in topological order

    router tiles   (NR)        logits[b, e] = x[b] . Wr[e]               (fp16, B = n tokens)
    shared-up      (NU)        h[0] = silu(Wg[E] x) * (Wu[E] x)          (routing-independent: overlaps router)
    topk           (1)         ids / wts as `moe_gemv.topk_union_kernel` (one CTA)
    routed-up      ((S-1)*NU)  h[s] = silu(Wg[ids[s]] x) * (Wu[ids[s]] x)    waits topk
    down           (S*ND)      yd[s] = wts[s] * (Wd[ids[s]] h[s])         waits up[s] (per-slot counter)
    combine        (NC)        x_next = x + sum_s yd[s]                   waits all down
    (next layer's router / shared-up tiles wait for this layer's combine)

Task i is run by CTA i % G, in order (topological order + in-order per CTA = deadlock-free with all
CTAs resident). Router and shared-expert tasks issue `prefetch.global.L2` for their whole weight
slab *before* their dependency wait (the weight phase); routed experts cannot be prefetched before
the routing result. Weights of all L layers are stacked: expert e of layer l = stacked expert l*(E+1)+e.
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..kernels.gemv import EPW, FMT_ID, _dequant, _dot, _wload, _wprep
from ..kernels.moe_gemv import random_qweight
from .interp import _SMID, _fence, _gtime, _wait1

_PF = gl.constexpr("prefetch.global.L2 [$1]; mov.u32 $0, 0;")


@gluon.jit
def _l2_prefetch(W, row0, nrows, words, num_warps: gl.constexpr):
    """prefetch.global.L2 of rows [row0, row0 + nrows) x words int32 (one 128 B line per request)."""
    LP: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    NT: gl.constexpr = 32 * num_warps
    lpr = (words + 31) // 32
    nl = nrows * lpr
    for l0 in range(0, nl, NT):
        li = gl.minimum(l0 + gl.arange(0, NT, layout=LP), nl - 1)
        p = W + (row0 + li // lpr) * words + (li % lpr) * 32
        gl.inline_asm_elementwise(_PF, "=r,l", [p], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _xcg(xp, xm, t, P: gl.constexpr, CW: gl.constexpr):
    xs = ()
    for p in gl.static_range(P):
        if P == 1:
            o = t * CW
        else:
            o = t * (CW * P) + p * (8 if P == 8 else 16)
        xs = xs + (gl.load(xp + o, mask=xm, other=0, cache_modifier=".cg"),)
    return xs


@gluon.jit
def _tile(X32, stride_xb, W, S, W2, S2, row0, n0, Ne, K, B, WTS, Y, stride_yb,
          FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
          R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
          GATED: gl.constexpr, SCALE_OUT: gl.constexpr, num_warps: gl.constexpr, KTC: gl.constexpr = 0):
    """Rows n0 .. n0+BN of an Ne-row matrix whose first stacked row is row0; full K; B <= BB tokens.
    Activations are read with .cg (written by other CTAs during this launch)."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    n_w = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nn = gl.expand_dims(gl.minimum(n_w, Ne - 1) + row0, 1)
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
    KT = (K // (2 * P)) // CW
    prep = _wprep(W, S, nn, j_w, K, K // (2 * P) if FMT != 1 else K // 4, FMT, P, GROUP)
    prep2 = _wprep(W2, S2, nn, j_w, K, K // (2 * P) if FMT != 1 else K // 4, FMT, P, GROUP)
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    if KTC > 0:  # K steps known at compile time: issue every weight load of the task first (MLP)
        raws = ()
        raws2 = ()
        for t in gl.static_range(KTC):
            raws = raws + (_wload(prep, t, CW, FMT, P, GROUP),)
            if GATED:
                raws2 = raws2 + (_wload(prep2, t, CW, FMT, P, GROUP),)
        for t in gl.static_range(KTC):
            xs = _xcg(xp, xm, t, P, CW)
            acc += _dot(_dequant(raws[t], FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raws2[t], FMT), xs, P)
    else:
        for t in range(0, KT):
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            xs = _xcg(xp, xm, t, P, CW)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
    y = gl.sum(acc, axis=2)
    y2 = gl.sum(acc2, axis=2)
    ni = gl.expand_dims(n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    nmask = ni < Ne
    if FMT == 1:
        y = y * gl.load(S + row0 + ni, mask=nmask, other=0.0).to(gl.float32)
        if GATED:
            y2 = y2 * gl.load(S2 + row0 + ni, mask=nmask, other=0.0).to(gl.float32)
    if GATED:
        y = y * (y2 / (1.0 + gl.exp(-y2)))
    if SCALE_OUT:
        y = y * gl.load(WTS + bi, mask=bi < B, other=0.0, cache_modifier=".cg")
    gl.store(Y + bi * stride_yb + ni, y.to(Y.dtype.element_ty), mask=(bi < B) & nmask)


@gluon.jit
def _topk(LG, IDS, WTS, B, E, SHARED_ID, S, BB: gl.constexpr, EP: gl.constexpr, TOPK: gl.constexpr,
          num_warps: gl.constexpr):
    """Gluon port of moe_gemv.topk_union_kernel (packed-key top-k, union, compaction)."""
    LT: gl.constexpr = gl.BlockedLayout([1, EP // (32 * num_warps)], [1, 32], [1, num_warps], [1, 0])
    b = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LT)), 1)
    e = gl.expand_dims(gl.arange(0, EP, layout=gl.SliceLayout(0, LT)), 0)
    valid = (b < B) & (e < E)
    raw = gl.load(LG + b * E + e, mask=valid, other=0.0, cache_modifier=".cg")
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
    g = p / gl.maximum(gl.expand_dims(gl.sum(p, axis=1), 1), 1e-20)
    L1: gl.constexpr = gl.BlockedLayout([EP // (32 * num_warps)], [32], [num_warps], [0])
    used2 = gl.max(sel.to(gl.int32), axis=0)
    used = gl.convert_layout(used2, L1)
    pos = gl.associative_scan(used, 0, _add)   # 1-based slot (0 = shared)
    ev = gl.arange(0, EP, layout=L1)
    m = (used > 0) & (pos < S)
    gl.store(IDS + pos, ev, mask=m)
    pos2 = gl.convert_layout(pos, gl.SliceLayout(0, LT))
    m2 = (used2 > 0) & (pos2 < S)
    gl.store(WTS + gl.expand_dims(pos2, 0) * BB + b, g, mask=gl.expand_dims(m2, 0) & (b < BB))
    nused = gl.sum(used, axis=0)
    gl.store(IDS + 1 + nused + ev, gl.full([EP], -1, gl.int32, layout=L1), mask=(1 + nused + ev) < S)
    gl.store(IDS + ev, gl.full([EP], 0, gl.int32, layout=L1) + SHARED_ID, mask=ev == 0)


@gluon.jit
def _smid():
    return gl.inline_asm_elementwise(_SMID, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _signal(CNT, c):
    gl.thread_barrier()
    gl.atomic_add(CNT + c, 1, sem="release", scope="gpu")


@gluon.jit
def _pf_task(ii, total, per_layer, l_seen, IDS, WG, WU, WD, E, f, d, S, NR, NU, ND, uw, dw,
             UBN: gl.constexpr, DBN: gl.constexpr, num_warps: gl.constexpr):
    """L2-prefetch the weight slab of task ii if it is a routed-up / down task of layer l_seen
    (whose routing this CTA has already observed)."""
    if ii < total:
        l = ii // per_layer
        j = ii - l * per_layer
        u0 = NR + NU + 1
        if l == l_seen:
            if (j >= u0) & (j < u0 + (S - 1) * NU):
                q = j - u0
                s = 1 + q // NU
                eid = gl.load(IDS + l * S + s, volatile=True)
                if eid >= 0:
                    r0 = (l * (E + 1) + eid) * f + (q - (s - 1) * NU) * UBN
                    _l2_prefetch(WG, r0, UBN, uw, num_warps)
                    _l2_prefetch(WU, r0, UBN, uw, num_warps)
            elif (j >= u0 + (S - 1) * NU) & (j < u0 + (S - 1) * NU + S * ND):
                q = j - (u0 + (S - 1) * NU)
                s = q // ND
                eid = gl.load(IDS + l * S + s, volatile=True)
                if s == 0:
                    eid = E
                if eid >= 0:
                    _l2_prefetch(WD, (l * (E + 1) + eid) * d + (q - s * ND) * DBN, DBN, dw, num_warps)


@gluon.jit
def moe_megakernel(TRB, X, X32, LG, IDS, WTS, H, H32, YD, WR, WG, SG, WU, SU, WD, SD, CNT, GEN, ERR,
                   B, E, f, d, S, L, NR, NU, ND, NC,
                   FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr, EP: gl.constexpr,
                   TOPK: gl.constexpr, MAX_SPIN: gl.constexpr, PREFETCH: gl.constexpr,
                   RR: gl.constexpr, RV: gl.constexpr, RTR: gl.constexpr, RTC: gl.constexpr,
                   UR: gl.constexpr, UV: gl.constexpr, UTR: gl.constexpr, UTC: gl.constexpr,
                   DR: gl.constexpr, DV: gl.constexpr, DTR: gl.constexpr, DTC: gl.constexpr,
                   CBLK: gl.constexpr, SP: gl.constexpr, UKT: gl.constexpr, DKT: gl.constexpr,
                   SKIPW: gl.constexpr, RKT: gl.constexpr, TRACE: gl.constexpr, PFR: gl.constexpr,
                   num_warps: gl.constexpr):
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    gen = gl.load(GEN, volatile=True)
    RBN: gl.constexpr = RR * RTR * num_warps
    UBN: gl.constexpr = UR * UTR * num_warps
    DBN: gl.constexpr = DR * DTR * num_warps
    # per-layer counters: 0 router, 1 topk, 2 down, 3 combine, 4.. 4+S up[s]
    NCNT = 4 + S
    per_layer = NR + NU + 1 + (S - 1) * NU + S * ND + NC
    total = L * per_layer
    xw = d // 2                                   # x row stride in int32 words
    uw = (d // (2 * P)) if FMT != 1 else d // 4   # weight words per gate/up row
    dw = (f // (2 * P)) if FMT != 1 else f // 4   # weight words per down row
    topk_seen = -1  # last layer whose topk this CTA has already observed complete
    for i in range(pid, total, G):
        l = i // per_layer
        j = i - l * per_layer
        cbase = l * NCNT
        t0 = gl.to_tensor(0).to(gl.int64)
        if TRACE:
            t0 = _gtime()
        t_ready = t0
        Xl = X + l * BB * d
        Xl32 = X32 + l * BB * xw
        if j < NR + NU:  # ----- router tile or shared-expert up tile (static weights)
            if j < NR:
                if PREFETCH:
                    _l2_prefetch(WR, l * E + j * RBN, RBN, d // 2, num_warps)
            else:
                if PREFETCH:
                    r0 = (l * (E + 1) + E) * f + (j - NR) * UBN
                    _l2_prefetch(WG, r0, UBN, uw, num_warps)
                    _l2_prefetch(WU, r0, UBN, uw, num_warps)
            if l > 0:
                _wait1(CNT, ERR, (l - 1) * NCNT + 3, NC, gen, i, MAX_SPIN)
                if TRACE:
                    t_ready = _gtime()
            if j < NR:
                _tile(Xl32, xw, WR, WR, WR, WR, l * E, j * RBN, E, d, B,
                      WTS, LG + l * BB * E, E, 0, 1, 128, BB, RR, RV, RTR, RTC, False, False, num_warps, RKT)
                _signal(CNT, cbase + 0)
            else:
                ex = l * (E + 1) + E
                _tile(Xl32, xw, WU, SU, WG, SG, ex * f, (j - NR) * UBN,
                      f, d, B, WTS, H + (l * S) * BB * f, f, FMT, P, GROUP, BB, UR, UV, UTR, UTC, True, False,
                      num_warps, UKT)
                _signal(CNT, cbase + 4)
        elif j == NR + NU:  # ----- topk
            _wait1(CNT, ERR, cbase + 0, NR, gen, i, MAX_SPIN)
            if TRACE:
                t_ready = _gtime()
            _topk(LG + l * BB * E, IDS + l * S, WTS + l * S * BB, B, E, E, S, BB, EP, TOPK, num_warps)
            _signal(CNT, cbase + 1)
        elif j < NR + NU + 1 + (S - 1) * NU:  # ----- routed up tile
            q = j - (NR + NU + 1)
            s = 1 + q // NU
            t = q - (s - 1) * NU
            if SKIPW:
                if topk_seen != l:
                    _wait1(CNT, ERR, cbase + 1, 1, gen, i, MAX_SPIN)
                    if TRACE:
                        t_ready = _gtime()
                    topk_seen = l
            else:
                _wait1(CNT, ERR, cbase + 1, 1, gen, i, MAX_SPIN)
                if TRACE:
                    t_ready = _gtime()
            if PFR > 0:
                _pf_task(i, total, per_layer, l, IDS, WG, WU, WD, E, f, d, S, NR, NU, ND, uw, dw, UBN, DBN, num_warps)
            if PFR > 1:
                _pf_task(i + G, total, per_layer, l, IDS, WG, WU, WD, E, f, d, S, NR, NU, ND, uw, dw, UBN, DBN,
                         num_warps)
            eid = gl.load(IDS + l * S + s, volatile=True)
            if eid >= 0:
                ex = l * (E + 1) + eid
                _tile(Xl32, xw, WU, SU, WG, SG, ex * f, t * UBN,
                      f, d, B, WTS, H + (l * S + s) * BB * f, f, FMT, P, GROUP, BB, UR, UV, UTR, UTC, True, False,
                      num_warps, UKT)
            _signal(CNT, cbase + 4 + s)
        elif j < NR + NU + 1 + (S - 1) * NU + S * ND:  # ----- down tile
            q = j - (NR + NU + 1 + (S - 1) * NU)
            s = q // ND
            t = q - s * ND
            if s == 0:
                if PREFETCH:
                    _l2_prefetch(WD, (l * (E + 1) + E) * d + t * DBN, DBN, dw, num_warps)
            elif PFR > 0:  # routed down: ids known once topk is done -> weight phase before the up[s] wait
                if topk_seen != l:
                    _wait1(CNT, ERR, cbase + 1, 1, gen, i, MAX_SPIN)
                    topk_seen = l
                _pf_task(i, total, per_layer, l, IDS, WG, WU, WD, E, f, d, S, NR, NU, ND, uw, dw, UBN, DBN, num_warps)
            if PFR > 1:
                _pf_task(i + G, total, per_layer, topk_seen, IDS, WG, WU, WD, E, f, d, S, NR, NU, ND, uw, dw, UBN,
                         DBN, num_warps)
            _wait1(CNT, ERR, cbase + 4 + s, NU, gen, i, MAX_SPIN)
            if TRACE:
                t_ready = _gtime()
            eid = gl.load(IDS + l * S + s, volatile=True)
            if s == 0:
                eid = E
            if eid >= 0:
                ex = l * (E + 1) + eid
                _tile(H32 + (l * S + s) * BB * (f // 2), f // 2, WD, SD, WD, SD, ex * d, t * DBN,
                      d, f, B, WTS + (l * S + s) * BB, YD + (l * S + s) * BB * d, d, FMT, P, GROUP, BB,
                      DR, DV, DTR, DTC, False, True, num_warps, DKT)
            _signal(CNT, cbase + 2)
        else:  # ----- combine chunk
            c = j - (NR + NU + 1 + (S - 1) * NU + S * ND)
            _wait1(CNT, ERR, cbase + 2, S * ND, gen, i, MAX_SPIN)
            if TRACE:
                t_ready = _gtime()
            LC: gl.constexpr = gl.BlockedLayout([1, CBLK // (32 * num_warps)], [1, 32], [1, num_warps], [1, 0])
            sv = gl.arange(0, SP, layout=gl.SliceLayout(1, LC))
            ids = gl.load(IDS + l * S + sv, mask=sv < S, other=-1, volatile=True)
            sm = gl.expand_dims(ids >= 0, 1)
            cc = c * CBLK + gl.arange(0, CBLK, layout=gl.SliceLayout(0, LC))
            cm = cc < d
            for b in gl.static_range(BB):
                if b < B:
                    yp = YD + (l * S + gl.expand_dims(sv, 1)) * (BB * d) + b * d + gl.expand_dims(cc, 0)
                    y = gl.load(yp, mask=sm & gl.expand_dims(cm, 0), other=0.0, cache_modifier=".cg").to(gl.float32)
                    acc = gl.sum(y, axis=0) + gl.load(Xl + b * d + cc, mask=cm, other=0.0,
                                                      cache_modifier=".cg").to(gl.float32)
                    gl.store(Xl + BB * d + b * d + cc, acc.to(gl.float16), mask=cm)
            _signal(CNT, cbase + 3)
        if TRACE:
            t1 = _gtime()
            gl.store(TRB + i * 4, t0)
            gl.store(TRB + i * 4 + 1, t_ready)
            gl.store(TRB + i * 4 + 2, t1)
            gl.store(TRB + i * 4 + 3, _smid().to(gl.int64))
    gl.thread_barrier()
    old = gl.atomic_add(GEN + 1, 1, sem="acq_rel", scope="gpu")
    if old == (gen + 1) * G - 1:
        gl.atomic_xchg(GEN, gen + 1, sem="release", scope="gpu")


# ----------------------------------------------------------------------------- host side
def _layouts(fmt: str, B: int, d: int, f: int, num_warps: int):
    # best of a layout x CTA-count sweep at E=512 f=640 d=2560 k=10 (docs/user_research/measured_moe_3090ti.md)
    one = B == 1
    if fmt == "int4":
        up = (4, 4, 2, 16) if one else (2, 4, 2, 16)
        dn = (8, 4, 8, 4) if one else (4, 4, 8, 4)
    elif fmt == "int8":
        up = (4, 4, 1, 32) if one else (2, 4, 2, 16)
        dn = (4, 4, 4, 8)
    else:
        up = (1, 4, 2, 16)
        dn = (1, 4, 2, 16)
    # shrink TC (grow TR) until CW divides the row words
    def fit(c, words):
        R, V, TR, TC = c
        while TC > 1 and words % (V * TC):
            TC //= 2
            TR *= 2
        return (R, V, TR, TC)
    epw = EPW[fmt]
    return dict(router=fit((1, 4, 1, 32), d // 2), up=fit(up, d // epw), down=fit(dn, f // epw))


class MoEMegaKernel:
    """L chained MoE layers (E routed experts of width f + 1 shared, top-k, n = B tokens) in one launch."""

    def __init__(self, E, f, d, k, fmt, B, L, *, n_ctas=None, num_warps=4, prefetch=True, max_spin=1 << 22,
                 cblk=256, device="cuda", seed=0, weights=None, unroll=None, skip_waits=True,
                 lay=None, unroll_router=True, trace=False, prefetch_routed=0):
        self.E, self.f, self.d, self.k, self.fmt, self.B, self.L = E, f, d, k, fmt, B, L
        self.BB = triton.next_power_of_2(B)
        self.S = 1 + min(B * k, E)
        nexp = L * (E + 1)
        self.w = weights or dict(router=random_qweight("fp16", L * E, d, device=device, seed=seed),
                                 gate=random_qweight(fmt, nexp * f, d, device=device, seed=seed + 1),
                                 up=random_qweight(fmt, nexp * f, d, device=device, seed=seed + 2),
                                 down=random_qweight(fmt, nexp * d, f, device=device, seed=seed + 3))
        self.lay = _layouts(fmt, B, d, f, num_warps)
        if lay:
            self.lay.update(lay)
        R, V, TR, TC = self.lay["router"]
        self.NR = triton.cdiv(E, R * TR * num_warps)
        R, V, TR, TC = self.lay["up"]
        self.NU = triton.cdiv(f, R * TR * num_warps)
        R, V, TR, TC = self.lay["down"]
        self.ND = triton.cdiv(d, R * TR * num_warps)
        self.cblk = cblk
        self.NC = triton.cdiv(d, cblk)
        BB, S = self.BB, self.S
        dev = device
        self.x = torch.zeros(L + 1, BB, d, device=dev, dtype=torch.float16)
        self.lg = torch.zeros(L, BB, E, device=dev, dtype=torch.float16)
        self.ids = torch.full((L, S), -1, device=dev, dtype=torch.int32)
        self.wts = torch.zeros(L, S, BB, device=dev, dtype=torch.float32)
        self.wts[:, 0, :B] = 1.0  # shared expert gate (topk rewrites it identically)
        self.h = torch.zeros(L, S, BB, f, device=dev, dtype=torch.float16)
        self.yd = torch.zeros(L, S, BB, d, device=dev, dtype=torch.float16)
        self.cnt = torch.zeros(L * (4 + S), device=dev, dtype=torch.int32)
        self.gen = torch.zeros(2, device=dev, dtype=torch.int32)
        self.err = torch.zeros(1, device=dev, dtype=torch.int32)
        self.n_ctas = n_ctas or (84 if B == 1 else 168)
        self.num_warps = num_warps
        self.prefetch = prefetch
        self.max_spin = max_spin
        self.kernel = None
        if unroll is None:
            unroll = fmt == "int8" and B == 1
        self.unroll, self.skip_waits, self.unroll_router = unroll, skip_waits, unroll_router
        self.trace = trace
        self.prefetch_routed = prefetch_routed
        self.trb = torch.zeros(4, dtype=torch.int64, device=device)

    def _kt(self, K, lay):
        return (K // EPW[self.fmt]) // (lay[1] * lay[3])

    def task_kinds(self):
        """Per-task (layer, kind) labels in task order; kind in router/shared_up/topk/up/down/combine."""
        per = [("router", self.NR), ("shared_up", self.NU), ("topk", 1), ("up", (self.S - 1) * self.NU),
               ("down", self.S * self.ND), ("combine", self.NC)]
        return [(l, k) for l in range(self.L) for k, n in per for _ in range(n)]

    def n_tasks(self):
        return self.L * (self.NR + self.NU + 1 + (self.S - 1) * self.NU + self.S * self.ND + self.NC)

    def __call__(self):
        i32 = lambda t: t if t.dtype == torch.int32 else t.view(torch.int32)  # noqa: E731
        w = self.w
        sc = lambda q: q.scale if q.fmt == "int8" else (i32(q.sz) if q.sz is not None else self.wts)  # noqa: E731
        lay = self.lay
        if self.trace and self.trb.numel() < self.n_tasks() * 4:
            self.trb = torch.zeros(self.n_tasks() * 4, dtype=torch.int64, device=self.x.device)
        self.kernel = moe_megakernel[(self.n_ctas,)](
            self.trb,
            self.x, i32(self.x), self.lg, self.ids, self.wts, self.h, i32(self.h), self.yd, i32(w["router"].data),
            i32(w["gate"].data), sc(w["gate"]), i32(w["up"].data), sc(w["up"]), i32(w["down"].data), sc(w["down"]),
            self.cnt, self.gen, self.err, self.B, self.E, self.f, self.d, self.S, self.L,
            self.NR, self.NU, self.ND, self.NC,
            FMT=FMT_ID[self.fmt], P=EPW[self.fmt] // 2, GROUP=w["gate"].group or 128, BB=self.BB,
            EP=max(triton.next_power_of_2(self.E), 32 * self.num_warps), TOPK=self.k, MAX_SPIN=self.max_spin,
            PREFETCH=self.prefetch,
            RR=lay["router"][0], RV=lay["router"][1], RTR=lay["router"][2], RTC=lay["router"][3],
            UR=lay["up"][0], UV=lay["up"][1], UTR=lay["up"][2], UTC=lay["up"][3],
            DR=lay["down"][0], DV=lay["down"][1], DTR=lay["down"][2], DTC=lay["down"][3],
            CBLK=self.cblk, SP=triton.next_power_of_2(self.S), num_warps=self.num_warps,
            UKT=self._kt(self.d, lay["up"]) if self.unroll else 0, DKT=self._kt(self.f, lay["down"]) if self.unroll else 0,
            SKIPW=self.skip_waits, TRACE=self.trace, PFR=int(self.prefetch_routed), RKT=(self.d // 2) // (lay["router"][1] * lay["router"][3]) if self.unroll_router else 0,
            launch_cooperative_grid=True)

    def check(self):
        torch.cuda.synchronize()
        if int(self.err.item()):
            raise RuntimeError(f"moe megakernel watchdog: task {int(self.err.item()) - 1} timed out")

    def layer_weights(self, l):
        """QWeight views of layer l (for the reference / the multi-kernel path)."""
        from ..kernels.quant import QWeight
        E, f, d = self.E, self.f, self.d

        def rows(q, r0, n):
            return QWeight(q.fmt, n, q.K, q.data[r0:r0 + n], scale=None if q.scale is None else q.scale[r0:r0 + n],
                           sz=None if q.sz is None else q.sz[r0:r0 + n], group=q.group)
        e0 = l * (E + 1)
        return dict(router=rows(self.w["router"], l * E, E), gate=rows(self.w["gate"], e0 * f, (E + 1) * f),
                    up=rows(self.w["up"], e0 * f, (E + 1) * f), down=rows(self.w["down"], e0 * d, (E + 1) * d))
