"""Persistent cooperative-grid megakernel interpreter for the RTX 3090 Ti (sm_86), in Gluon.

Structure (the ByteDance `mega_triton_kernel` pattern, doc 03 §1.6, ported to upstream Gluon):

    grid = (n_ctas,), launch_cooperative_grid=True (all CTAs co-resident: spin waits are safe)
    gen = GEN[0]                                    # launch generation (bumped on device at exit)
    for i in range(QLEN[pid]):                      # this CTA's static queue
        d = QUEUE[pid, i, :]                        # fixed-width int32 descriptor (schedule.F)
        if   type == GEMV_*:  weight phase   -> L2 prefetch + first weight tile into registers
                              wait counters  -> acquire spin until CNT[c] >= (gen+1)*expected
                              gated compute  -> RMSNorm prologue, f16x2 dot, SwiGLU / residual epilogue
        elif type == RMSNORM / RESADD / SWIGLU: wait, elementwise body
        bar.sync; CNT[signal] += 1 (release, gpu scope)
    last CTA to exit: GEN[0] = gen + 1              # counters never need resetting

Watchdog: every spin is capped at MAX_SPIN iterations and polls ERR; on timeout the CTA writes
ERR = 1 + task id (first failure wins) and continues without waiting, so every CTA drains its
queue and the kernel terminates (results are then garbage; `MegaKernel.check()` raises).

The GEMV task bodies are adapted from `oops.kernels.gemv` (same weight formats, same PTX dequant
and f16x2 dot); differences: B = 1, warps may also split K (WK), K-tail masking (any K multiple
of 128 works with any tile width), row-range tasks of any length (rows clamped/masked), and a
one-step-ahead register prefetch that is issued *before* the dependency wait.

Optional tracing (TRACE=True): per task %clock64 at dispatch, after the wait (deps ready) and at
the end into TRACE_BUF[pid, i, 0:3]; per CTA (globaltimer, clock64) at start and end in row max_q
(maps cycles to the GPU-wide ns clock) and %smid. See `oops.megakernel.trace`.
"""
from __future__ import annotations

import os
import subprocess
import sys

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from .schedule import DW, TT, F, Schedule, ScheduleIR, encode, validate

EPW = {"fp16": 2, "int4": 8}  # elements per 32-bit word


# ----------------------------------------------------------------------------- inline PTX (from gemv)
def _ptx_dq_int4() -> str:
    """$4 = word (quant.PERM4 nibble order), $5 = (scale, bias) fp16 pair -> $0..$3 f16x2 w."""
    return """
    {
    .reg .b32 a, b, c, d, s, k1024, k16, km64, s2, z2;
    .reg .b16 sl, bl;
    mov.b32 k1024, 0x64006400;
    mov.b32 k16, 0x2c002c00;
    mov.b32 km64, 0xd400d400;
    lop3.b32 a, $4, 0x000f000f, 0x64006400, 0xea;
    lop3.b32 b, $4, 0x00f000f0, 0x64006400, 0xea;
    shr.u32 s, $4, 8;
    lop3.b32 c, s, 0x000f000f, 0x64006400, 0xea;
    lop3.b32 d, s, 0x00f000f0, 0x64006400, 0xea;
    sub.f16x2 a, a, k1024;
    fma.rn.f16x2 b, b, k16, km64;
    sub.f16x2 c, c, k1024;
    fma.rn.f16x2 d, d, k16, km64;
    mov.b32 {sl, bl}, $5;
    mov.b32 s2, {sl, sl};
    mov.b32 z2, {bl, bl};
    fma.rn.f16x2 $0, a, s2, z2;
    fma.rn.f16x2 $1, b, s2, z2;
    fma.rn.f16x2 $2, c, s2, z2;
    fma.rn.f16x2 $3, d, s2, z2;
    }
    """


def _ptx_dot(P: int) -> str:
    """$0 (f32) = sum over P f16x2 lanes of w ($1..$P) * x ($P+1..$2P): fp16 products, fp32 sum."""
    L = ["{", ".reg .b32 p;", ".reg .b16 pl, ph;", ".reg .f32 fl, fh;"]
    for c0 in range(0, P, 4):
        for i in range(c0, min(P, c0 + 4)):
            w, x = f"${1 + i}", f"${1 + P + i}"
            L.append(f"mul.rn.f16x2 p, {w}, {x};" if i == c0 else f"fma.rn.f16x2 p, {w}, {x}, p;")
        L += ["mov.b32 {pl, ph}, p;", "cvt.f32.f16 fl, pl;", "cvt.f32.f16 fh, ph;"]
        L += ["add.f32 $0, fl, fh;"] if c0 == 0 else ["add.f32 fl, fl, fh;", "add.f32 $0, $0, fl;"]
    L.append("}")
    return "\n".join(L)


_DQ4 = gl.constexpr(_ptx_dq_int4())
_DOT1 = gl.constexpr(_ptx_dot(1))
_DOT4 = gl.constexpr(_ptx_dot(4))
_XNORM = gl.constexpr("{ .reg .b32 t; mul.rn.f16x2 t, $1, $3; mul.rn.f16x2 $0, t, $2; }")
_GTIMER = gl.constexpr("mov.u64 $0, %globaltimer;")
_SMID = gl.constexpr("mov.u32 $0, %smid;")
_CLK = gl.constexpr("mov.u64 $0, %clock64;")
_FENCE = gl.constexpr("fence.acq_rel.gpu; mov.u32 $0, 0;")
_PREFETCH = gl.constexpr("prefetch.global.L2 [$1]; mov.u32 $0, 0;")


# ----------------------------------------------------------------------------- small helpers
@gluon.jit
def _gtime():
    return gl.inline_asm_elementwise(_GTIMER, "=l", [], dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _clk():
    """SM cycle counter (cheap; per-task stamps). Converted to globaltimer ns on the host from a
    (globaltimer, clock64) pair taken by each CTA at start and end."""
    return gl.inline_asm_elementwise(_CLK, "=l", [], dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _fence():
    return gl.inline_asm_elementwise(_FENCE, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


# Tensors are addressed as (typed base pointer argument) + (int64 byte offset from a table). An
# int->pointer cast would lose all alignment information, and then every 16-byte weight load is
# split into four 4-byte loads (4x the L2 sector traffic, ~55% of DRAM BW). Base pointers are
# kernel arguments (16-byte divisibility specialization) and offsets carry a multiple_of hint;
# all registered tensors are 16-byte aligned (checked on the host).
@gluon.jit
def _off(TB, i):
    """Byte offset of tensor i from the base buffer (multiple of 16: host-checked)."""
    return gl.multiple_of(gl.load(TB[0] + i), 16)


@gluon.jit
def _p16(TB, i):
    return TB[1] + _off(TB, i) // 2


@gluon.jit
def _p32(TB, i):
    return TB[2] + _off(TB, i) // 4


@gluon.jit
def _pf32(TB, i):
    return TB[3] + _off(TB, i) // 4


@gluon.jit
def _wait1(CNT, ERR, cid, expected, gen, tid, MAX_SPIN: gl.constexpr):
    """Acquire-spin until CNT[cid] >= (gen + 1) * expected (no-op for cid < 0). Watchdog-capped."""
    if cid >= 0:
        target = (gen + 1) * expected
        v = gl.load(CNT + cid, volatile=True)
        spins = 0
        while (v < target) & (spins < MAX_SPIN):
            v = gl.load(CNT + cid, volatile=True)
            spins += 1
            if (spins & 1023) == 0:
                if gl.load(ERR, volatile=True) != 0:  # another CTA already timed out: bail out
                    spins = MAX_SPIN
        if spins >= MAX_SPIN:
            gl.atomic_cas(ERR, 0, tid + 1, sem="relaxed", scope="gpu")
        _fence()  # relaxed poll + fence.acq_rel = acquire


@gluon.jit
def _wait(d, CNT, ERR, gen, MAX_SPIN: gl.constexpr):
    tid = gl.load(d + 2)
    _wait1(CNT, ERR, gl.load(d + 17), gl.load(d + 18), gen, tid, MAX_SPIN)
    _wait1(CNT, ERR, gl.load(d + 19), gl.load(d + 20), gen, tid, MAX_SPIN)


@gluon.jit
def _signal(d, CNT):
    """All threads' stores -> bar.sync -> one release add (gpu scope)."""
    gl.thread_barrier()
    sig = gl.load(d + 21)
    if sig >= 0:
        gl.atomic_add(CNT + sig, 1, sem="release", scope="gpu")


# ----------------------------------------------------------------------------- GEMV task
@gluon.jit
def _xk(j, P: gl.constexpr):
    if P == 1:
        return j
    else:
        return (j // 16) * (16 * P) + j % 16


@gluon.jit
def _xpairs(X32, NW32, xk, t, r2, xmask, P: gl.constexpr, CW: gl.constexpr, RMS: gl.constexpr):
    """x' pairs of tile step t (P tensors [1, CW] of f16x2), x' = x * rstd * g if RMS. Computed once
    per step and shared by both matrices of a GLU pair."""
    xs = ()
    for p in gl.static_range(P):
        if P == 1:
            o = t * CW
        else:
            o = t * (CW * P) + p * 16
        x = gl.load(X32 + xk + o, mask=xmask, other=0)
        if RMS:
            g = gl.load(NW32 + xk + o, mask=xmask, other=0)
            x = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, r2], dtype=gl.int32, is_pure=True, pack=1)
        xs = xs + (gl.expand_dims(x, 0),)
    return xs


@gluon.jit
def _dot(w, sz, xs, P: gl.constexpr):
    """fp32 [BN, CW] per-word dot products of dequantized weights with x' pairs."""
    if P == 1:
        return gl.inline_asm_elementwise(_DOT1, "=f,r,r", [w, xs[0]], dtype=gl.float32, is_pure=True, pack=1)
    else:
        q = gl.inline_asm_elementwise(_DQ4, "=r,=r,=r,=r,r,r", [w, sz], dtype=(gl.int32,) * 4, is_pure=True, pack=1)
        return gl.inline_asm_elementwise(_DOT4, "=f" + ",r" * 8, [q[0], q[1], q[2], q[3], xs[0], xs[1], xs[2], xs[3]],
                                         dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _rstd(X16, K, eps, num_warps: gl.constexpr):
    L1: gl.constexpr = gl.BlockedLayout([8], [32], [num_warps], [0])
    RCH: gl.constexpr = 256 * num_warps
    ss = gl.zeros([RCH], gl.float32, layout=L1)
    for k0 in range(0, K, RCH):
        k = k0 + gl.arange(0, RCH, layout=L1)
        xv = gl.load(X16 + k, mask=k < K, other=0.0).to(gl.float32)
        ss += xv * xv
    return gl.rsqrt(gl.sum(ss, axis=0) / K + eps)


@gluon.jit
def _l2pf_step(W, n0, n1, s, KT, words, BN: gl.constexpr, CW: gl.constexpr, num_warps: gl.constexpr):
    """prefetch.global.L2 of the weight lines of flattened step s (BN rows x CW words): one
    128 B line per thread (no registers, no stall) -- the deep part of the weight pipeline."""
    LP: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    NT: gl.constexpr = 32 * num_warps
    LPR: gl.constexpr = (CW + 31) // 32           # lines per row per step
    NL: gl.constexpr = BN * LPR
    b = s // KT
    t = s - b * KT
    for l0 in gl.static_range(0, NL, NT):
        li = gl.minimum(l0 + gl.arange(0, NT, layout=LP), NL - 1)
        row = gl.minimum(n0 + b * BN + li // LPR, n1 - 1)
        col = gl.minimum(t * CW + (li % LPR) * 32, words - 1)
        gl.inline_asm_elementwise(_PREFETCH, "=r,l", [W + row * words + col], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _wptr(W, n0, n1, ri, jw, s, KT, words, BN: gl.constexpr, CW: gl.constexpr):
    """Pointers [BN, CW] + mask of the weight words of flattened step s = blk * KT + t."""
    b = s // KT
    t = s - b * KT
    rows = gl.expand_dims(gl.minimum(n0 + b * BN + ri, n1 - 1), 1)
    col = t * CW + jw
    return W + rows * words + col, col < words


@gluon.jit
def _cp_issue(ring, ring2, W, W2, n0, n1, ri, jw, s, total, KT, words, NS: gl.constexpr, BN: gl.constexpr,
              CW: gl.constexpr, GLU: gl.constexpr):
    """cp.async step s (if < total) into ring slot s % NS; always commits one group."""
    if s < total:
        p, m = _wptr(W, n0, n1, ri, jw, s, KT, words, BN, CW)
        async_copy.async_copy_global_to_shared(ring.index(s % NS), p, mask=m, cache_modifier=".cg")
        if GLU:
            p2, m2 = _wptr(W2, n0, n1, ri, jw, s, KT, words, BN, CW)
            async_copy.async_copy_global_to_shared(ring2.index(s % NS), p2, mask=m2, cache_modifier=".cg")
    async_copy.commit_group()


@gluon.jit
def _sload(S, n0, n1, ri, jw, s, KT, words, ngrp, BN: gl.constexpr, CW: gl.constexpr, P: gl.constexpr,
           GROUP: gl.constexpr):
    b = s // KT
    t = s - b * KT
    rows = gl.expand_dims(gl.minimum(n0 + b * BN + ri, n1 - 1), 1)
    col = t * CW + jw
    return gl.load(S + rows * ngrp + (col * (2 * P)) // GROUP, mask=col < words, other=0)


@gluon.jit
def _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE: gl.constexpr, MAX_SPIN: gl.constexpr,
               P: gl.constexpr, RMS: gl.constexpr, GLU: gl.constexpr, RES: gl.constexpr,
               R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
               WN: gl.constexpr, WK: gl.constexpr, NS: gl.constexpr, GROUP: gl.constexpr,
               num_warps: gl.constexpr):
    """GEMV rows [n0, n1) of W [N, K] (fp16 P=1 / int4 P=4 words).

    Weight pipeline: NS > 0 -> cp.async ring of NS tile steps in shared memory (NS-1 steps in
    flight; the first NS-1 are issued *before* the dependency wait = the weight phase); NS == 0 ->
    one-step-ahead register prefetch. Each thread reads back exactly the smem elements it copied
    (same distributed layout), so the ring needs no CTA barrier. int4 group scales are loaded
    one step ahead into registers."""
    L: gl.constexpr = gl.BlockedLayout([R, V], [TR, TC], [WN, WK], [1, 0])
    LR: gl.constexpr = gl.SliceLayout(1, L)  # [BN] rows
    LC: gl.constexpr = gl.SliceLayout(0, L)  # [CW] words
    BN: gl.constexpr = R * TR * WN
    CW: gl.constexpr = V * TC * WK
    NSA: gl.constexpr = NS if NS > 0 else 1
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])

    n0 = gl.load(d + 13)
    n1 = gl.load(d + 14)
    K = gl.load(d + 15)
    words = gl.multiple_of(K // (2 * P), 16)  # K % 128 == 0 (host-checked)
    KT = (words + CW - 1) // CW
    nblk = (n1 - n0 + BN - 1) // BN
    total = nblk * KT
    W = _p32(TB, gl.load(d + 7))
    S = _p32(TB, gl.load(d + 8))
    W2 = _p32(TB, gl.load(d + 9))
    S2 = _p32(TB, gl.load(d + 10))
    pfd = gl.load(d + 22)  # steps 1..pfd are L2-prefetched before the wait (0 = off)
    ri = gl.arange(0, BN, layout=LR)
    jw = gl.expand_dims(gl.arange(0, CW, layout=LC), 0)  # [1, CW]
    ngrp = K // GROUP

    # ---- weight phase (dependency-free)
    for sp_ in range(1, gl.minimum(pfd, total - 1) + 1):
        _l2pf_step(W, n0, n1, sp_, KT, words, BN, CW, num_warps)
        if GLU:
            _l2pf_step(W2, n0, n1, sp_, KT, words, BN, CW, num_warps)
    ring = gl.allocate_shared_memory(gl.int32, [NSA, BN, CW], SL)
    ring2 = ring
    if GLU:
        ring2 = gl.allocate_shared_memory(gl.int32, [NSA, BN, CW], SL)
    if NS > 0:
        for i in gl.static_range(NS - 1):
            _cp_issue(ring, ring2, W, W2, n0, n1, ri, jw, i, total, KT, words, NS, BN, CW, GLU)
        w_c = gl.zeros([BN, CW], gl.int32, layout=L)
        w2_c = w_c
    else:
        p0, m0 = _wptr(W, n0, n1, ri, jw, 0, KT, words, BN, CW)
        w_c = gl.load(p0, mask=m0, other=0, cache_modifier=".cg")
        w2_c = w_c
        if GLU:
            p0, m0 = _wptr(W2, n0, n1, ri, jw, 0, KT, words, BN, CW)
            w2_c = gl.load(p0, mask=m0, other=0, cache_modifier=".cg")
    s_c = w_c
    s2_c = w_c
    if P > 1:
        s_c = _sload(S, n0, n1, ri, jw, 0, KT, words, ngrp, BN, CW, P, GROUP)
        if GLU:
            s2_c = _sload(S2, n0, n1, ri, jw, 0, KT, words, ngrp, BN, CW, P, GROUP)

    # ---- wait for activations
    _wait(d, CNT, ERR, gen, MAX_SPIN)
    t_ready = gl.to_tensor(0).to(gl.int64)
    if TRACE:
        t_ready = _clk()

    # ---- gated compute phase
    X16 = _p16(TB, gl.load(d + 4))
    X32 = _p32(TB, gl.load(d + 4))
    NW32 = _p32(TB, gl.load(d + 11))
    Y = _p16(TB, gl.load(d + 6))
    RESP = _p16(TB, gl.load(d + 5))
    jx = gl.arange(0, CW, layout=LC)
    xk = gl.max_contiguous(gl.multiple_of(_xk(jx, P), V), V)  # runs of V consecutive x pairs
    r2 = gl.zeros([CW], gl.int32, layout=LC)
    aux = gl.load(d + 12)
    if RMS:
        if aux != 0:  # sum of squares produced by the producers' epilogues: reduce <= 256 partials
            LA: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
            ia = gl.arange(0, 256, layout=LA)
            part = gl.load(_pf32(TB, aux) + ia, mask=ia < gl.load(d + 24), other=0.0)
            rstd = gl.rsqrt(gl.sum(part, axis=0) / K + eps)
        else:
            rstd = _rstd(X16, K, eps, num_warps)
        h = rstd.to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
        r2 = r2 + (h | (h << 16))

    acc = gl.zeros([BN, CW], gl.float32, layout=L)
    acc2 = gl.zeros([BN, CW], gl.float32, layout=L)
    ssq = gl.sum(gl.zeros([BN], gl.float32, layout=LR), axis=0)
    for s in range(total):
        b = s // KT
        t = s - b * KT
        sn = gl.minimum(s + 1, total - 1)
        if NS > 0:
            _cp_issue(ring, ring2, W, W2, n0, n1, ri, jw, s + NS - 1, total, KT, words, NS, BN, CW, GLU)
            async_copy.wait_group(NS - 1)
            w_c = ring.index(s % NS).load(L)
            if GLU:
                w2_c = ring2.index(s % NS).load(L)
            w_f = w_c
            w2_f = w2_c
        else:
            pn, mn = _wptr(W, n0, n1, ri, jw, sn, KT, words, BN, CW)
            w_f = gl.load(pn, mask=mn, other=0, cache_modifier=".cg")
            w2_f = w_f
            if GLU:
                pn, mn = _wptr(W2, n0, n1, ri, jw, sn, KT, words, BN, CW)
                w2_f = gl.load(pn, mask=mn, other=0, cache_modifier=".cg")
        s_f = s_c
        s2_f = s2_c
        if P > 1:
            s_f = _sload(S, n0, n1, ri, jw, sn, KT, words, ngrp, BN, CW, P, GROUP)
            if GLU:
                s2_f = _sload(S2, n0, n1, ri, jw, sn, KT, words, ngrp, BN, CW, P, GROUP)
        xs = _xpairs(X32, NW32, xk, t, r2, (t * CW + jx) < words, P, CW, RMS)
        acc += _dot(w_c, s_c, xs, P)
        if GLU:
            acc2 += _dot(w2_c, s2_c, xs, P)
        if t == KT - 1:
            y = gl.sum(acc, axis=1)
            ni = n0 + b * BN + ri
            m = ni < n1
            if GLU:
                y2 = gl.sum(acc2, axis=1)
                y = y * (y2 / (1.0 + gl.exp(-y2)))
                acc2 = gl.zeros([BN, CW], gl.float32, layout=L)
            if RES:
                y = y + gl.load(RESP + ni, mask=m, other=0.0).to(gl.float32)
            yh = y.to(gl.float16)
            gl.store(Y + ni, yh, mask=m)
            if RES:  # partial sum of squares of the stored output (feeds the next RMSNorm)
                yf = yh.to(gl.float32)
                ssq += gl.sum(gl.where(m, yf * yf, 0.0), axis=0)
            acc = gl.zeros([BN, CW], gl.float32, layout=L)
        w_c = w_f
        w2_c = w2_f
        s_c = s_f
        s2_c = s2_f
    if NS > 0:
        async_copy.wait_group(0)
    if RES:
        if aux != 0:
            gl.store(_pf32(TB, aux) + gl.load(d + 23), ssq)
    _signal(d, CNT)
    return t_ready


# ----------------------------------------------------------------------------- elementwise tasks
@gluon.jit
def _elt_task(d, TB, CNT, ERR, gen, eps, KIND: gl.constexpr, TRACE: gl.constexpr, MAX_SPIN: gl.constexpr,
              num_warps: gl.constexpr):
    """KIND 0: RMSNORM, 1: RESADD, 2: SWIGLU."""
    LE: gl.constexpr = gl.BlockedLayout([8], [32], [num_warps], [0])
    BLK: gl.constexpr = 256 * num_warps
    n0 = gl.load(d + 13)
    n1 = gl.load(d + 14)
    A = _p16(TB, gl.load(d + 4))
    B = _p16(TB, gl.load(d + 5))
    Y = _p16(TB, gl.load(d + 6))
    G = _p16(TB, gl.load(d + 11))
    aux = gl.load(d + 12)
    _wait(d, CNT, ERR, gen, MAX_SPIN)
    t_ready = gl.to_tensor(0).to(gl.int64)
    if TRACE:
        t_ready = _clk()
    rstd = 0.0
    if KIND == 0:
        K = gl.load(d + 15)
        ssv = gl.zeros([BLK], gl.float32, layout=LE)
        for k0 in range(0, K, BLK):
            k = k0 + gl.arange(0, BLK, layout=LE)
            xv = gl.load(A + k, mask=k < K, other=0.0).to(gl.float32)
            ssv += xv * xv
        ss = gl.sum(ssv, axis=0)
        rstd = gl.rsqrt(ss / K + eps)
        if aux != 0:
            gl.store(_pf32(TB, aux), ss)
    for i0 in range(n0, n1, BLK):
        i = i0 + gl.arange(0, BLK, layout=LE)
        m = i < n1
        a = gl.load(A + i, mask=m, other=0.0).to(gl.float32)
        if KIND == 0:
            y = (a * rstd).to(gl.float16) * gl.load(G + i, mask=m, other=0.0)
        elif KIND == 1:
            y = (a + gl.load(B + i, mask=m, other=0.0).to(gl.float32)).to(gl.float16)
        else:
            bv = gl.load(B + i, mask=m, other=0.0).to(gl.float32)
            y = (bv * (a / (1.0 + gl.exp(-a)))).to(gl.float16)
        gl.store(Y + i, y, mask=m)
    _signal(d, CNT)
    return t_ready


# ----------------------------------------------------------------------------- the interpreter
@gluon.jit
def megakernel(QUEUE, QLEN, TAB, B16, B32, BF32, CNT, GEN, ERR, TRACE_BUF, max_q, eps,
               EN: gl.constexpr, TRACE: gl.constexpr, MAX_SPIN: gl.constexpr,
               F_R: gl.constexpr, F_V: gl.constexpr, F_TR: gl.constexpr, F_TC: gl.constexpr,
               F_WN: gl.constexpr, F_WK: gl.constexpr, F_NS: gl.constexpr,
               I_R: gl.constexpr, I_V: gl.constexpr, I_TR: gl.constexpr, I_TC: gl.constexpr,
               I_WN: gl.constexpr, I_WK: gl.constexpr, I_NS: gl.constexpr, GROUP: gl.constexpr,
               PAD_SMEM: gl.constexpr, num_warps: gl.constexpr):
    """EN: bitmask of enabled task types (bit TT.x); disabled branches are compiled out."""
    TB = (TAB, B16, B32, BF32)
    if PAD_SMEM > 0:  # occupy > half the SM's shared memory: guarantees one CTA per SM
        LPD: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
        pad = gl.allocate_shared_memory(gl.int32, [PAD_SMEM], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
        pad.slice(0, 32 * num_warps).store(gl.zeros([32 * num_warps], gl.int32, layout=LPD))
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    gen = gl.load(GEN, volatile=True)
    qn = gl.load(QLEN + pid)
    qbase = QUEUE + pid * (max_q * 32)
    if TRACE:
        tbc = TRACE_BUF + (pid * (max_q + 1) + max_q) * 4
        gl.store(tbc, _gtime())
        gl.store(tbc + 1, _clk())
    for i in range(qn):
        d = qbase + i * 32
        ty = gl.load(d)
        t0 = gl.to_tensor(0).to(gl.int64)
        if TRACE:
            t0 = _clk()
        tr = gl.to_tensor(0).to(gl.int64)
        if ty == 1:
            if (EN >> 1) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 1, False, False, False,
                                F_R, F_V, F_TR, F_TC, F_WN, F_WK, F_NS, GROUP, num_warps)
        elif ty == 2:
            if (EN >> 2) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 1, True, True, False,
                                F_R, F_V, F_TR, F_TC, F_WN, F_WK, F_NS, GROUP, num_warps)
        elif ty == 3:
            if (EN >> 3) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 1, False, False, True,
                                F_R, F_V, F_TR, F_TC, F_WN, F_WK, F_NS, GROUP, num_warps)
        elif ty == 4:
            if (EN >> 4) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 1, True, False, False,
                                F_R, F_V, F_TR, F_TC, F_WN, F_WK, F_NS, GROUP, num_warps)
        elif ty == 5:
            if (EN >> 5) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 4, False, False, False,
                                I_R, I_V, I_TR, I_TC, I_WN, I_WK, I_NS, GROUP, num_warps)
        elif ty == 6:
            if (EN >> 6) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 4, True, True, False,
                                I_R, I_V, I_TR, I_TC, I_WN, I_WK, I_NS, GROUP, num_warps)
        elif ty == 7:
            if (EN >> 7) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 4, False, False, True,
                                I_R, I_V, I_TR, I_TC, I_WN, I_WK, I_NS, GROUP, num_warps)
        elif ty == 8:
            if (EN >> 8) & 1:
                tr = _gemv_task(d, TB, CNT, ERR, gen, eps, TRACE, MAX_SPIN, 4, True, False, False,
                                I_R, I_V, I_TR, I_TC, I_WN, I_WK, I_NS, GROUP, num_warps)
        elif ty == 9:
            if (EN >> 9) & 1:
                tr = _elt_task(d, TB, CNT, ERR, gen, eps, 0, TRACE, MAX_SPIN, num_warps)
        elif ty == 10:
            if (EN >> 10) & 1:
                tr = _elt_task(d, TB, CNT, ERR, gen, eps, 1, TRACE, MAX_SPIN, num_warps)
        elif ty == 11:
            if (EN >> 11) & 1:
                tr = _elt_task(d, TB, CNT, ERR, gen, eps, 2, TRACE, MAX_SPIN, num_warps)
        if TRACE:
            t1 = _clk()
            tb = TRACE_BUF + (pid * (max_q + 1) + i) * 4
            gl.store(tb, t0)
            gl.store(tb + 1, tr)
            gl.store(tb + 2, t1)
    if TRACE:
        smid = gl.inline_asm_elementwise(_SMID, "=r", [], dtype=gl.int32, is_pure=False, pack=1)
        gl.store(tbc + 2, _gtime())
        gl.store(tbc + 3, _clk())
        gl.store(tbc - 4 * max_q + 3, smid.to(gl.int64))  # slot 3 of task 0 row: SM id
    # generation bump by the last CTA to exit (all CTAs have read GEN by then)
    gl.thread_barrier()
    old = gl.atomic_add(GEN + 1, 1, sem="acq_rel", scope="gpu")
    if old == (gen + 1) * nprog - 1:
        gl.atomic_xchg(GEN, gen + 1, sem="release", scope="gpu")


# ----------------------------------------------------------------------------- host side
# Tile configs: L = BlockedLayout([R, V], [TR, TC], [WN, WK]); BN = R*TR*WN rows, CW = V*TC*WK words;
# NS = cp.async shared-memory ring stages (0: one-step-ahead register prefetch).
DEFAULT_CFG = {
    "fp16": dict(R=2, V=4, TR=2, TC=16, WN=2, WK=4, NS=0),   # BN 8, CW 256 words = 512 elements
    "int4": dict(R=2, V=4, TR=2, TC=16, WN=8, WK=1, NS=0),   # BN 32, CW 64 words = 512 elements (no cross-warp reduce)
}


class MegaKernelError(RuntimeError):
    pass


class MegaKernel:
    """Launchable megakernel for a validated (ScheduleIR, Schedule).

    mk = MegaKernel(ir, sched); mk(); mk.check()
    Counters/generation live in this object: one MegaKernel = one independent stream of launches.
    """

    def __init__(self, ir: ScheduleIR, sched: Schedule, *, num_warps: int = 8, cfg: dict | None = None,
                 trace: bool = False, max_spin: int = 1 << 20, eps: float = 1e-6, do_validate: bool = True,
                 maxnreg: int | None = None, one_cta_per_sm: bool = False, device="cuda"):
        if do_validate:
            validate(ir, sched)
        self.ir, self.sched = ir, sched
        q, qlen = encode(ir, sched)
        self.max_q = q.shape[1]
        self.queue = q.to(device)
        self.qlen = qlen.to(device)
        dummy = torch.zeros(64, dtype=torch.int32, device=device)
        self._dummy = dummy  # base buffer; tensor id 0 = the base itself
        base = dummy.data_ptr()
        ptrs = [0] + [ti.t.data_ptr() - base for ti in ir.tensors[1:]]
        self.b16, self.b32, self.bf32 = dummy.view(torch.float16), dummy, dummy.view(torch.float32)
        for ti in ir.tensors[1:]:
            assert ti.t.data_ptr() % 16 == 0, f"tensor {ti.name} is not 16-byte aligned"
        for t in ir.tasks:
            assert not TT.is_gemv(t.type) or t.K % 128 == 0, f"task {t.name}: K % 128 != 0"
        self.tab = torch.tensor(ptrs, dtype=torch.int64, device=device)
        self.cnt = torch.zeros(max(1, len(ir.counters)), dtype=torch.int32, device=device)
        self.gen = torch.zeros(2, dtype=torch.int32, device=device)
        self.err = torch.zeros(1, dtype=torch.int32, device=device)
        self.trace = trace
        self.trace_buf = torch.zeros((sched.n_ctas, self.max_q + 1, 4) if trace else (1,), dtype=torch.int64,
                                     device=device)
        en = 0
        for t in ir.tasks:
            en |= 1 << t.type
        self.en = en
        c = {k: dict(v) for k, v in DEFAULT_CFG.items()}
        for k, v in (cfg or {}).items():
            c[k].update(v)
        self.cfg = c
        used = {TT.gemv_fmt(t.type) for t in ir.tasks if TT.is_gemv(t.type)}
        for fmt, P in (("fp16", 1), ("int4", 4)):
            cc = c[fmt]
            if cc["WN"] * cc["WK"] != num_warps and fmt not in used:  # unused: any valid layout
                cc.update(WK=1, WN=num_warps)
            assert cc["TR"] * cc["TC"] == 32 and cc["WN"] * cc["WK"] == num_warps, (fmt, cc, num_warps)
            assert P == 1 or (cc["V"] * cc["TC"] * cc["WK"]) % 16 == 0
        self.num_warps = num_warps
        self.maxnreg = maxnreg
        # with fewer CTAs than SMs the block scheduler may co-locate two CTAs on one SM (half rate
        # for both -> every stage waits for them); padding shared memory forbids that, but the 64 KB
        # carve-out shrinks L1 (activation reuse) and measured slower -> off by default; use n_ctas = 84
        rings = any(cc.get("NS", 0) > 0 for cc in self.cfg.values())
        self.pad_smem = 16384 if (one_cta_per_sm and sched.n_ctas <= 84 and not rings) else 0  # 64 KB
        self.max_spin = max_spin
        self.eps = eps
        self.grid = (sched.n_ctas,)
        self.kernel = None

    def __call__(self):
        f, i = self.cfg["fp16"], self.cfg["int4"]
        self.kernel = megakernel[self.grid](
            self.queue, self.qlen, self.tab, self.b16, self.b32, self.bf32, self.cnt, self.gen, self.err, self.trace_buf, self.max_q, self.eps,
            EN=self.en, TRACE=self.trace, MAX_SPIN=self.max_spin,
            F_R=f["R"], F_V=f["V"], F_TR=f["TR"], F_TC=f["TC"], F_WN=f["WN"], F_WK=f["WK"], F_NS=f["NS"],
            I_R=i["R"], I_V=i["V"], I_TR=i["TR"], I_TC=i["TC"], I_WN=i["WN"], I_WK=i["WK"], I_NS=i["NS"],
            GROUP=128, PAD_SMEM=self.pad_smem, num_warps=self.num_warps, launch_cooperative_grid=True,
            **({"maxnreg": self.maxnreg} if self.maxnreg else {}))

    def check(self):
        torch.cuda.synchronize()
        e = int(self.err.item())
        if e:
            t = self.ir.tasks[e - 1]
            raise MegaKernelError(f"megakernel watchdog: task {e - 1} ({t.name}) timed out waiting on {t.waits}")

    def reset(self):
        self.cnt.zero_()
        self.gen.zero_()
        self.err.zero_()

    def regs(self) -> dict:
        """Register / spill report of the compiled kernel (after the first launch)."""
        k = self.kernel
        return {"n_regs": k.n_regs, "n_spills": k.n_spills, "shared": k.metadata.shared}


def run_isolated(script: str, timeout_s: float = 300.0, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run a Python snippet in a child process with a hard timeout (protects against GPU hangs)."""
    e = dict(os.environ)
    e.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    e.setdefault("CUDA_VISIBLE_DEVICES", "1")
    e.update(env or {})
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=timeout_s, env=e)
