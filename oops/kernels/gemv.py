"""Decode GEMV for the RTX 3090 Ti (sm_86): y[b, n] = epilogue(sum_k W[n, k] * x'[b, k]), B = 1..8.

Written in Gluon (Triton's explicit-layout dialect) so that the weight tile, the x operands and
the accumulators share one register layout. (A first plain-Triton version spent its time in
shuffle/smem layout conversions between the 16-byte weight loads and the strided x loads, and
the int4 path was ALU-bound at ~35-60% of DRAM bandwidth.)

Weights: fp16, int8 (per-channel), int4 / int3 / int2 (group-wise, sym or asym); formats and the
Marlin-style interleaved packing are documented in `oops.kernels.quant`.

Fusions
  * prologue: RMSNorm of x (each CTA recomputes rstd over the full K from L2; x is a few KB),
  * epilogue: per-channel scale (int8), bias, SwiGLU gate (y = silu(Wg x') * (Wu x')),
    residual add, fp16 store.

Inner loop. Everything is expressed in 32-bit *words* of packed weight data (fp16: 2 elements,
int8: 4, int4: 8, int2: 16, int3: 16 per lo-plane word), i.e. P = elements/2 f16x2 lanes. Per word:
  1. dequant in inline PTX (lop3 / prmt magic-number tricks) -> P f16x2 registers holding
     w = q * s + b (group scale/bias applied in f16x2; int8 scale is applied in the epilogue),
  2. per batch row: an f16x2 dot product with the P matching x pairs (x is read as int32 pairs,
     L1-resident, shared by the R rows a thread owns), converted to fp32 once per word and
     accumulated elementwise in fp32; the reduction over K happens once at the end.
Register layout of the [BB, BLOCK_N, CW] tile: each thread owns R rows x V consecutive words
(V = 4 -> one 16-byte load per row), TR x TC lanes, warps stacked along N.

Work decomposition. grid = (cdiv(N, BLOCK_N), SPLIT_K). With SPLIT_K > 1 every CTA writes its
fp32 partial to a workspace, bumps a per-N-tile arrival counter (acq_rel, gpu scope) and the
*last* CTA to arrive reduces the partials in a fixed order (deterministic), applies the epilogue
and resets the counter to 0 (self-cleaning: one kernel, no zero-fill launch). The 3090 Ti needs
>= 32 streaming CTAs to saturate DRAM (one CTA ~53 GB/s), so the launcher gives several CTAs/SM.

Verify widths B = 3..8 (MTP-k): `gemv_mmaa_kernel` (config WA=1) puts the dequantized weights in the mma A
operand (16 rows x k16) and x' in B (8 batch columns), so no half of an m16n8k16 is zero padding (the older
`gemv_mma_kernel` padded x to 16 rows: twice the mma issues and x loads per weight). See its docstring and
docs/fast_decode_3090ti.md ("Verify GEMV, weights as A") for the measured knobs.

Numerics: products are formed in fp16 (as in Marlin's fp16 MMA path) over one word (chains of
<= 4 f16x2 FMAs) and accumulated in fp32: relative error ~1e-3 of |y|. |w*x| summed over <= 8
elements must stay below 65504 (fp16 range), true for normalized activations and outliers up to
~1e3-1e4 at typical weight magnitudes; with RMSNORM, x is normalized before the gain multiply.
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy

from .quant import QWeight

FMT_ID = {"fp16": 0, "int8": 1, "int4": 2, "int3": 3, "int2": 4}
EPW = {"fp16": 2, "int8": 4, "int4": 8, "int3": 16, "int2": 16}  # elements per 32-bit word
SMS = 84


# ----------------------------------------------------------------------------- inline PTX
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


def _ptx_dq_int8() -> str:
    """$2 = 4 x int8 -> $0, $1 = f16x2 q (exact): byte ^ 0x80 under 0x64 = 1024 + q + 128."""
    return """
    {
    .reg .b32 u, k64, k1152;
    mov.b32 k64, 0x64646464;
    mov.b32 k1152, 0x64806480;
    xor.b32 u, $2, 0x80808080;
    prmt.b32 $0, u, k64, 0x5140;
    prmt.b32 $1, u, k64, 0x5342;
    sub.f16x2 $0, $0, k1152;
    sub.f16x2 $1, $1, k1152;
    }
    """


def _ptx_dq_2bit(hi_plane: bool) -> str:
    """int2: $8 = word (PERM2), $9 = (s, b) -> $0..$7 f16x2 w.
    int3: $8 = lo-plane word, $9 = hi-plane word, $10 = half h (0/1), $11 = (s, b)."""
    sz = "$11" if hi_plane else "$9"
    L = ["{", ".reg .b32 a, s, u, v, k1024, s2, z2;", ".reg .b16 sl, bl;", "mov.b32 k1024, 0x64006400;",
         f"mov.b32 {{sl, bl}}, {sz};", "mov.b32 s2, {sl, sl};", "mov.b32 z2, {bl, bl};"]
    if hi_plane:
        L.append("shr.u32 u, $9, $10;")  # bit (2t + h) -> bit 2t
    for t in range(8):
        L.append(f"shr.u32 s, $8, {2 * t};")
        L.append("lop3.b32 a, s, 0x00030003, 0x64006400, 0xea;")
        if hi_plane:  # bit 2t of u -> bit 2 of each half
            sh = 2 * t - 2
            L.append(f"shr.u32 v, u, {sh};" if sh >= 0 else f"shl.b32 v, u, {-sh};")
            L.append("lop3.b32 a, v, 0x00040004, a, 0xea;")
        L.append("sub.f16x2 a, a, k1024;")
        L.append(f"fma.rn.f16x2 ${t}, a, s2, z2;")
    L.append("}")
    return "\n".join(L)


def _ptx_dot(P: int) -> str:
    """$0 (f32) = sum over P f16x2 lanes of w ($1..$P) * x ($P+1..$2P): fp16 products, fp32 sum."""
    L = ["{", ".reg .b32 p;", ".reg .b16 pl, ph;", ".reg .f32 fl, fh;"]
    for c0 in range(0, P, 4):  # fp16 chains of <= 4 FMAs per half, then fp32
        for i in range(c0, min(P, c0 + 4)):
            w, x = f"${1 + i}", f"${1 + P + i}"
            L.append(f"mul.rn.f16x2 p, {w}, {x};" if i == c0 else f"fma.rn.f16x2 p, {w}, {x}, p;")
        L += ["mov.b32 {pl, ph}, p;", "cvt.f32.f16 fl, pl;", "cvt.f32.f16 fh, ph;"]
        L += ["add.f32 $0, fl, fh;"] if c0 == 0 else ["add.f32 fl, fl, fh;", "add.f32 $0, $0, fl;"]
    L.append("}")
    return "\n".join(L)


_DQ4 = gl.constexpr(_ptx_dq_int4())
_DQ8 = gl.constexpr(_ptx_dq_int8())
_DQ2 = gl.constexpr(_ptx_dq_2bit(False))
_DQ3 = gl.constexpr(_ptx_dq_2bit(True))
_DOT1 = gl.constexpr(_ptx_dot(1))
_DOT2 = gl.constexpr(_ptx_dot(2))
_DOT4 = gl.constexpr(_ptx_dot(4))
_DOT8 = gl.constexpr(_ptx_dot(8))
# x' = (x * rstd) * g  (normalize first so fp16 stays in range)
_XNORM = gl.constexpr("{ .reg .b32 t; mul.rn.f16x2 t, $1, $3; mul.rn.f16x2 $0, t, $2; }")


@gluon.jit
def _wprep(W, SZ, nn, j, K, row_stride, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr):
    """Loop-invariant pointers for rows nn ([BN, 1]) and tile-local words j ([1, CW]):
    (word ptrs, scale/bias ptrs, int3 hi-plane ptrs, int3 half index)."""
    row = W + nn * row_stride
    wp = row + j
    if FMT >= 2:
        sp = SZ + nn * (K // GROUP) + (j * (2 * P)) // GROUP
    else:
        sp = SZ
    if FMT == 3:
        return wp, sp, row + K // 16 + j // 2, j % 2
    else:
        return wp, sp, wp, j


@gluon.jit
def _wload(prep, t, CW: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr):
    """Raw loads of tile t: (word, scale/bias, hi-plane word, half).
    (An explicit one-tile-ahead register prefetch was measured slower: more registers, fewer CTAs.)"""
    wp, sp, hp, half = prep
    word = gl.load(wp + t * CW, cache_modifier=".cg")  # streamed once: L2 only
    if FMT >= 2:
        sz = gl.load(sp + t * ((CW * 2 * P) // GROUP))  # (scale, bias) fp16 pair, L1 hit
    else:
        sz = word
    if FMT == 3:
        hi = gl.load(hp + t * (CW // 2), cache_modifier=".cg")
    else:
        hi = word
    return word, sz, hi, half


_PF1 = gl.constexpr("prefetch.global.L2 [$1]; mov.u32 $0, 0;")
_PF4 = gl.constexpr("prefetch.global.L2 [$4]; mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0;")


@gluon.jit
def _wprefetch(prep, t, CW: gl.constexpr):
    """L2 prefetch of the weight words of tile t (one request per thread: its V = 4 words share a line)."""
    wp = prep[0]
    gl.inline_asm_elementwise(_PF4, "=r,=r,=r,=r,l,l,l,l", [wp + t * CW], dtype=gl.int32, is_pure=False, pack=4)


@gluon.jit
def _dequant(raw, FMT: gl.constexpr):
    """(word, sz, hi, half) -> tuple of P f16x2 int32 weights (int8: unscaled q)."""
    word, sz, hi, half = raw
    if FMT == 0:
        return (word,)
    elif FMT == 1:
        return gl.inline_asm_elementwise(_DQ8, "=r,=r,r", [word], dtype=(gl.int32,) * 2, is_pure=True, pack=1)
    elif FMT == 2:
        return gl.inline_asm_elementwise(_DQ4, "=r,=r,=r,=r,r,r", [word, sz], dtype=(gl.int32,) * 4,
                                         is_pure=True, pack=1)
    elif FMT == 4:
        return gl.inline_asm_elementwise(_DQ2, "=r,=r,=r,=r,=r,=r,=r,=r,r,r", [word, sz],
                                         dtype=(gl.int32,) * 8, is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(_DQ3, "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r", [word, hi, half, sz],
                                         dtype=(gl.int32,) * 8, is_pure=True, pack=1)


@gluon.jit
def _xk(j, P: gl.constexpr):
    """int32-pair offset of pair 0 of tile-local word j. Quantized formats use the BW-word block
    interleave (quant.interleave_k), so pair p of consecutive words is contiguous (+BW*p)."""
    if P == 1:
        return j
    else:
        BW: gl.constexpr = 8 if P == 8 else 16
        return (j // BW) * (BW * P) + j % BW


@gluon.jit
def _xpair(xp, gp, t, r2, mask, p: gl.constexpr, P: gl.constexpr, CW: gl.constexpr, RMSNORM: gl.constexpr,
           XR: gl.constexpr = False):
    """x' pair p of tile t -> int32 f16x2. xp / gp: invariant x / norm-weight pointers (pair 0).
    XR: x' = x * g only (the caller applies rstd to the fp32 result)."""
    BW: gl.constexpr = 8 if P == 8 else 16
    o = t * (CW * P) + p * BW
    x = gl.load(xp + o, mask=mask, other=0)
    if RMSNORM:
        g = gl.load(gp + o)
        if XR:
            x = gl.inline_asm_elementwise("mul.rn.f16x2 $0, $1, $2;", "=r,r,r", [x, g], dtype=gl.int32,
                                          is_pure=True, pack=1)
        else:
            x = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, r2], dtype=gl.int32, is_pure=True, pack=1)
    return x


@gluon.jit
def _xpairs(xp, gp, t, r2, xm, XS, P: gl.constexpr, CW: gl.constexpr, RMSNORM: gl.constexpr,
            STAGED: gl.constexpr, LX: gl.constexpr):
    """The P x' pair tiles ([BB, CW] int32 f16x2) of tile t: from global (+ norm) or from the smem stage."""
    if STAGED:
        xs = (XS.index(t * P).load(LX),)
        for p in gl.static_range(1, P):
            xs = xs + (XS.index(t * P + p).load(LX),)
    else:
        xs = (_xpair(xp, gp, t, r2, xm, 0, P, CW, RMSNORM),)
        for p in gl.static_range(1, P):
            xs = xs + (_xpair(xp, gp, t, r2, xm, p, P, CW, RMSNORM),)
    return xs


@gluon.jit
def _stage_x(X32, NW32, XS_LAYOUT: gl.constexpr, B, K, KT, stride_xb, eps, P: gl.constexpr, CW: gl.constexpr,
             BB: gl.constexpr, KTP: gl.constexpr, num_warps: gl.constexpr):
    """Gather x (one pass, all K tiles), rstd per batch row from it, and store x' = x * rstd * g into shared
    memory [KTP * P, BB, CW] (index t * P + p)."""
    LS: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [num_warps, 1], [1, 0])
    ROWS: gl.constexpr = KTP * P * BB
    rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LS))
    b1 = rr % BB
    r2_ = gl.expand_dims(rr, 1)
    j2 = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LS)), 0)
    tp = r2_ // BB
    b2 = r2_ % BB
    t = tp // P
    BW: gl.constexpr = 8 if P == 8 else 16
    o = t * (CW * P) + (tp % P) * BW + _xk(j2, P)
    m = (t < KT) & (b2 < B)
    x = gl.load(X32 + b2 * stride_xb + o, mask=m, other=0)
    g = gl.load(NW32 + o, mask=t < KT, other=0)
    lo = (x & 0xFFFF).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    hi = (x >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    ss_row = gl.sum(lo * lo + hi * hi, axis=1)  # [ROWS], row = (t * P + p) * BB + b
    # per-batch total, broadcast back to the rows: one-hot over the BB entries (BB <= 8)
    LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
    bq = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(0, LQ)), 0)
    hit = gl.expand_dims(gl.convert_layout(b1, gl.SliceLayout(1, LQ)), 1) == bq
    ssb = gl.sum(gl.where(hit, gl.expand_dims(gl.convert_layout(ss_row, gl.SliceLayout(1, LQ)), 1), 0.0), axis=0)
    rstd = gl.rsqrt(ssb / K + eps)  # [BB]
    rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
    rh = gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, LS))), 1)
    xn = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, rh], dtype=gl.int32, is_pure=True, pack=1)
    sm = gl.allocate_shared_memory(gl.int32, [ROWS, CW], XS_LAYOUT, xn)
    return sm._reinterpret(gl.int32, [KTP * P, BB, CW], XS_LAYOUT)


@gluon.jit
def _dot(w, xs1, P: gl.constexpr):
    """fp32 [BB, BN, CW] = per-word dot of weights w (P x [BN, CW]) with x' pairs (P x [BB, CW])."""
    xs = (gl.expand_dims(xs1[0], 1),)
    ws = (gl.expand_dims(w[0], 0),)
    for p in gl.static_range(1, P):
        xs = xs + (gl.expand_dims(xs1[p], 1),)
        ws = ws + (gl.expand_dims(w[p], 0),)
    if P == 1:
        return gl.inline_asm_elementwise(_DOT1, "=f,r,r", ws + xs, dtype=gl.float32, is_pure=True, pack=1)
    elif P == 2:
        return gl.inline_asm_elementwise(_DOT2, "=f" + ",r" * 4, ws + xs, dtype=gl.float32,
                                         is_pure=True, pack=1)
    elif P == 4:
        return gl.inline_asm_elementwise(_DOT4, "=f" + ",r" * 8, ws + xs, dtype=gl.float32,
                                         is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(_DOT8, "=f" + ",r" * 16, ws + xs, dtype=gl.float32,
                                         is_pure=True, pack=1)


# ----------------------------------------------------------------------------- kernels
@gluon.jit
def _epilogue(y, y2, bi, ni, B, N, S, S2, BIAS, RES, Y, stride_rb, stride_yb,
              FMT: gl.constexpr, HAS_BIAS: gl.constexpr, HAS_RES: gl.constexpr, GATED: gl.constexpr):
    """y, y2: fp32 full dot products of W (and gate W2) for output (batch bi, column ni); bi / ni
    are index tensors broadcastable to y's shape. Writes Y[bi, ni] (fp16)."""
    nmask = ni < N
    if FMT == 1:  # int8 per-output-channel scale
        y = y * gl.load(S + ni, mask=nmask, other=0.0).to(gl.float32)
        if GATED:
            y2 = y2 * gl.load(S2 + ni, mask=nmask, other=0.0).to(gl.float32)
    if HAS_BIAS:
        y = y + gl.load(BIAS + ni, mask=nmask, other=0.0).to(gl.float32)
    if GATED:  # SwiGLU: silu(gate) * up
        y = y * (y2 / (1.0 + gl.exp(-y2)))
    m = (bi < B) & nmask
    if HAS_RES:
        y = y + gl.load(RES + bi * stride_rb + ni, mask=m, other=0.0).to(gl.float32)
    gl.store(Y + bi * stride_yb + ni, y.to(Y.dtype.element_ty), mask=m)


@gluon.jit
def _finish(y, y2, bi, ni, pid_n, pid_k, B, N, S, S2, BIAS, RES, Y, WS, CNT, stride_rb, stride_yb,
            FMT: gl.constexpr, BB: gl.constexpr, SPLIT_K: gl.constexpr, HAS_BIAS: gl.constexpr,
            HAS_RES: gl.constexpr, GATED: gl.constexpr):
    """Epilogue, or with SPLIT_K > 1: publish the partial, the last CTA of this N tile reduces."""
    if SPLIT_K == 1:
        _epilogue(y, y2, bi, ni, B, N, S, S2, BIAS, RES, Y, stride_rb, stride_yb, FMT, HAS_BIAS, HAS_RES, GATED)
    else:
        NACC: gl.constexpr = 2 if GATED else 1
        nb = bi * N + ni
        nbm = (ni < N) & (bi < BB)
        gl.store(WS + (pid_k * NACC) * BB * N + nb, y, mask=nbm)
        if GATED:
            gl.store(WS + (pid_k * NACC + 1) * BB * N + nb, y2, mask=nbm)
        gl.thread_barrier()  # every thread's partial stores precede the release below
        arrived = gl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            y = gl.zeros_like(y)
            y2 = gl.zeros_like(y)
            for sk in range(SPLIT_K):  # fixed order: deterministic
                y += gl.load(WS + (sk * NACC) * BB * N + nb, mask=nbm, other=0.0, cache_modifier=".cg")
                if GATED:
                    y2 += gl.load(WS + (sk * NACC + 1) * BB * N + nb, mask=nbm, other=0.0, cache_modifier=".cg")
            _epilogue(y, y2, bi, ni, B, N, S, S2, BIAS, RES, Y, stride_rb, stride_yb, FMT, HAS_BIAS, HAS_RES, GATED)
            gl.atomic_xchg(CNT + pid_n, 0)  # self-reset for the next launch / graph replay


@gluon.jit
def _rstd(X16, B, K, stride_xb, eps, BB: gl.constexpr, num_warps: gl.constexpr, KP: gl.constexpr = 0):
    """RMSNorm 1/rms per batch row, fp32 [BB] (x is tiny and L2-resident; every CTA recomputes).
    KP (power of two >= K, or 0): load all of x in one shot (one L2 round trip instead of K / RCH)."""
    LR: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, num_warps], [1, 0])
    RCH: gl.constexpr = KP if KP > 0 else 256 * num_warps
    br = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LR)), 1)
    ss = gl.zeros([BB, RCH], gl.float32, layout=LR)
    for k0 in range(0, K, RCH):
        k = gl.expand_dims(k0 + gl.arange(0, RCH, layout=gl.SliceLayout(0, LR)), 0)
        xv = gl.load(X16 + br * (2 * stride_xb) + k, mask=(br < B) & (k < K), other=0.0).to(gl.float32)
        ss += xv * xv
    return gl.rsqrt(gl.sum(ss, axis=1) / K + eps)


@gluon.jit
def _half2(v):
    """fp32 tensor -> int32 f16x2 (v, v)."""
    h = v.to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    return h | (h << 16)


@gluon.jit
def gemv_kernel(X16, X32, NW32, W, S, W2, S2, BIAS, RES, Y, WS, CNT,
                B, N, K, row_stride, stride_xb, stride_rb, stride_yb, eps, tiles_per_split,
                FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr,
                SPLIT_K: gl.constexpr, RMSNORM: gl.constexpr, HAS_BIAS: gl.constexpr,
                HAS_RES: gl.constexpr, GATED: gl.constexpr, num_warps: gl.constexpr,
                KP: gl.constexpr = 0, PF: gl.constexpr = 0, KTP: gl.constexpr = 0, PD: gl.constexpr = 0,
                SKIP=None, HAS_SKIP: gl.constexpr = False):
    """CUDA-core variant (best for B <= 2 and for fp16): f16x2 dot per word, fp32 accumulate.
    PF = 1: the first weight tile is loaded before the RMSNorm prologue (its DRAM latency overlaps the
    rstd reduction); PF = 2: additionally a one-tile-ahead register prefetch in the main loop.
    KTP > 0 (RMSNORM): x' = x * rstd * g is computed once per CTA into shared memory (KTP = pow2 >=
    number of K tiles) instead of per tile and weight-row group in the main loop."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)  # [BN, CW] weight words
    LX: gl.constexpr = gl.SliceLayout(1, L3)  # [BB, CW] x pairs
    LY: gl.constexpr = gl.SliceLayout(2, L3)  # [BB, BN] results
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)

    n_w = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(1, LW))
    nn = gl.expand_dims(gl.minimum(n_w, N - 1), 1)  # clamp, not mask, the weight rows
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    xk = _xk(j_x, P)
    xp = X32 + bb * stride_xb + xk
    gp = NW32 + xk
    xm = bb < B

    KT = (K // (2 * P)) // CW
    t0 = pid_k * tiles_per_split
    t1 = gl.minimum(t0 + tiles_per_split, KT)
    if HAS_SKIP:  # device flag != 0: no weight stream (the output is don't-care), e.g. a cut-off MTP draft step
        t1 = gl.minimum(t1, t0 + (gl.load(SKIP) == 0).to(gl.int32) * KT)
    prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
    prep2 = _wprep(W2, S2, nn, j_w, K, row_stride, FMT, P, GROUP)
    acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
    if PD > 0:  # L2 prefetch of tiles t0+1 .. t0+PD (weights) before the prologue; the loop keeps PD ahead
        for d in gl.static_range(1, PD + 1):
            tq = gl.minimum(t0 + d, t1 - 1)
            _wprefetch(prep, tq, CW)
            if GATED:
                _wprefetch(prep2, tq, CW)
    if PF > 0:  # issue the first tile's weight loads before the prologue
        raw = _wload(prep, t0, CW, FMT, P, GROUP)
        raw2 = raw
        if GATED:
            raw2 = _wload(prep2, t0, CW, FMT, P, GROUP)

    r2 = gl.zeros([BB, 1], gl.int32, layout=LX)
    STAGED: gl.constexpr = RMSNORM and KTP > 0
    XS = r2
    if STAGED:
        XS = _stage_x(X32, NW32, gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]), B, K, KT, stride_xb, eps, P,
                      CW, BB, KTP, num_warps)
        gl.thread_barrier()
    elif RMSNORM:
        rstd = gl.convert_layout(_rstd(X16, B, K, stride_xb, eps, BB, num_warps, KP), gl.SliceLayout(1, LX))
        r2 = gl.expand_dims(_half2(rstd), 1)

    if PF == 0:
        for t in range(t0, t1):
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            if GATED:
                raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
            xs = _xpairs(xp, gp, t, r2, xm, XS, P, CW, RMSNORM, STAGED, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
    elif PF == 1:
        xs = _xpairs(xp, gp, t0, r2, xm, XS, P, CW, RMSNORM, STAGED, LX)
        acc += _dot(_dequant(raw, FMT), xs, P)
        if GATED:
            acc2 += _dot(_dequant(raw2, FMT), xs, P)
        for t in range(t0 + 1, t1):
            if PD > 0:
                tq = gl.minimum(t + PD, t1 - 1)
                _wprefetch(prep, tq, CW)
                if GATED:
                    _wprefetch(prep2, tq, CW)
            raw = _wload(prep, t, CW, FMT, P, GROUP)
            if GATED:
                raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
            xs = _xpairs(xp, gp, t, r2, xm, XS, P, CW, RMSNORM, STAGED, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
    else:
        for t in range(t0, t1):
            tn = gl.minimum(t + 1, t1 - 1)  # last iteration re-loads its own tile (L2 hit), no branch
            nxt = _wload(prep, tn, CW, FMT, P, GROUP)
            nxt2 = nxt
            if GATED:
                nxt2 = _wload(prep2, tn, CW, FMT, P, GROUP)
            xs = _xpairs(xp, gp, t, r2, xm, XS, P, CW, RMSNORM, STAGED, LX)
            acc += _dot(_dequant(raw, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raw2, FMT), xs, P)
            raw = nxt
            raw2 = nxt2
    y = gl.sum(acc, axis=2)  # [BB, BN] in LY
    y2 = gl.sum(acc2, axis=2)
    ni = gl.expand_dims(pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    _finish(y, y2, bi, ni, pid_n, pid_k, B, N, S, S2, BIAS, RES, Y, WS, CNT, stride_rb, stride_yb,
            FMT, BB, SPLIT_K, HAS_BIAS, HAS_RES, GATED)


def _ptx_mma(P: int) -> str:
    """Tensor-core word product: $0,$1 (f32 out) = $2P+2,$2P+3 (f32 acc in) + mma over the P f16x2
    weight lanes ($2..$P+1) and P x lanes ($P+2..$2P+1), P/2 x m16n8k16 (A rows 8..15 = 0)."""
    L = ["{", ".reg .b32 z;", ".reg .f32 d0, d1, d2, d3;", "mov.b32 z, 0;",
         f"mov.f32 d0, ${2 * P + 2};", f"mov.f32 d1, ${2 * P + 3};", "mov.f32 d2, 0f00000000;",
         "mov.f32 d3, 0f00000000;"]
    for i in range(0, P, 2):
        w0, w1, x0, x1 = f"${2 + i}", f"${3 + i}", f"${2 + P + i}", f"${3 + P + i}"
        L.append(f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{d0, d1, d2, d3}}, "
                 f"{{{x0}, z, {x1}, z}}, {{{w0}, {w1}}}, {{d0, d1, d2, d3}};")
    L += ["mov.f32 $0, d0;", "mov.f32 $1, d1;", "}"]
    return "\n".join(L)


_MMA2 = gl.constexpr(_ptx_mma(2))
_MMA4 = gl.constexpr(_ptx_mma(4))
_MMA8 = gl.constexpr(_ptx_mma(8))


@gluon.jit
def _mma(w, xs, a0, a1, P: gl.constexpr):
    if P == 2:
        return gl.inline_asm_elementwise(_MMA2, "=f,=f" + ",r" * 4 + ",f,f", w + xs + (a0, a1),
                                         dtype=(gl.float32, gl.float32), is_pure=False, pack=1)
    elif P == 4:
        return gl.inline_asm_elementwise(_MMA4, "=f,=f" + ",r" * 8 + ",f,f", w + xs + (a0, a1),
                                         dtype=(gl.float32, gl.float32), is_pure=False, pack=1)
    else:
        return gl.inline_asm_elementwise(_MMA8, "=f,=f" + ",r" * 16 + ",f,f", w + xs + (a0, a1),
                                         dtype=(gl.float32, gl.float32), is_pure=False, pack=1)


@gluon.jit
def gemv_mma_kernel(X16, X32, NW32, W, S, W2, S2, BIAS, RES, Y, WS, CNT,
                    B, N, K, row_stride, stride_xb, stride_rb, stride_yb, eps, tiles_per_split,
                    FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                    R: gl.constexpr, V: gl.constexpr, SPLIT_K: gl.constexpr, RMSNORM: gl.constexpr,
                    HAS_BIAS: gl.constexpr, HAS_RES: gl.constexpr, GATED: gl.constexpr,
                    num_warps: gl.constexpr, PD: gl.constexpr = 0, SKIP=None, HAS_SKIP: gl.constexpr = False):
    """Tensor-core variant for B = 3..8 with quantized weights (P >= 2 f16x2 lanes per word).

    Register tile [BN, CW] words, lanes laid out 8 (rows) x 4 (words): lane = 4*g + t holds rows
    i = r + R*g + 8R*warp and words j = v + V*t. For each (r, v) element the warp issues
    mma.m16n8k16 with the dequantized words as the B fragment *as they sit in registers*: K is
    permuted consistently for W and x (lane t's word supplies logical k = 2t.. of the k16 step),
    so no shuffles or smem are needed (the Marlin idea, done at load time instead of offline).
    A = x rows 0..7 = batch (lane g loads batch row g's x pairs for the same word), rows 8..15 = 0.
    D fragment: lane (g, t) gets y[batch g][W rows of lanes 2t and 2t+1] in (d0, d1).
    """
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [num_warps, 1], [1, 0])
    BN: gl.constexpr = R * 8 * num_warps
    CW: gl.constexpr = V * 4
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)

    i = gl.arange(0, BN, layout=gl.SliceLayout(1, L))
    nn = gl.expand_dims(gl.minimum(pid_n * BN + i, N - 1), 1)
    gb = gl.expand_dims((i // R) % 8, 1)  # batch row this lane feeds into the A fragment
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xk = _xk(j_w, P)
    xp = X32 + gb * stride_xb + xk
    gp = NW32 + xk
    xm = gb < B

    r2 = gl.zeros([BN, 1], gl.int32, layout=L)
    if RMSNORM:  # gather rstd[gb] per row-lane via a tiny one-hot reduction
        LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
        rstd = gl.convert_layout(_rstd(X16, B, K, stride_xb, eps, BB, num_warps), gl.SliceLayout(0, LQ))
        iq = gl.arange(0, BN, layout=gl.SliceLayout(1, LQ))
        bq = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ))
        hit = gl.expand_dims((iq // R) % 8, 1) == gl.expand_dims(bq, 0)
        rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
        r2 = gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, L))), 1)

    KT = (K // (2 * P)) // CW
    t0 = pid_k * tiles_per_split
    t1 = gl.minimum(t0 + tiles_per_split, KT)
    if HAS_SKIP:  # device flag != 0: no weight stream (the output is don't-care), e.g. a cut-off MTP draft step
        t1 = gl.minimum(t1, t0 + (gl.load(SKIP) == 0).to(gl.int32) * KT)
    prep = _wprep(W, S, nn, j_w, K, row_stride, FMT, P, GROUP)
    prep2 = _wprep(W2, S2, nn, j_w, K, row_stride, FMT, P, GROUP)
    a0 = gl.zeros([BN, CW], gl.float32, layout=L)
    a1 = gl.zeros([BN, CW], gl.float32, layout=L)
    g0 = gl.zeros([BN, CW], gl.float32, layout=L)
    g1 = gl.zeros([BN, CW], gl.float32, layout=L)
    if PD > 0:  # L2 prefetch PD tiles ahead (as in the CUDA-core variant)
        for d in gl.static_range(1, PD + 1):
            tq = gl.minimum(t0 + d, t1 - 1)
            _wprefetch(prep, tq, CW)
            if GATED:
                _wprefetch(prep2, tq, CW)
    for t in range(t0, t1):
        if PD > 0:
            tq = gl.minimum(t + PD, t1 - 1)
            _wprefetch(prep, tq, CW)
            if GATED:
                _wprefetch(prep2, tq, CW)
        raw = _wload(prep, t, CW, FMT, P, GROUP)
        if GATED:
            raw2 = _wload(prep2, t, CW, FMT, P, GROUP)
        xs = (_xpair(xp, gp, t, r2, xm, 0, P, CW, RMSNORM),)
        for p in gl.static_range(1, P):
            xs = xs + (_xpair(xp, gp, t, r2, xm, p, P, CW, RMSNORM),)
        a0, a1 = _mma(_dequant(raw, FMT), xs, a0, a1, P)
        if GATED:
            g0, g1 = _mma(_dequant(raw2, FMT), xs, g0, g1, P)

    # (i, t*V + v) -> sum over v in-thread, then decode the D-fragment mapping
    y0 = gl.sum(gl.reshape(a0, [BN, 4, V]), axis=2)
    y1 = gl.sum(gl.reshape(a1, [BN, 4, V]), axis=2)
    y = gl.join(y0, y1)  # [BN, 4, 2]: (i, t, c) -> batch (i//R)%8, row r + R*(2t+c) + 8R*warp
    yg = gl.join(gl.sum(gl.reshape(g0, [BN, 4, V]), axis=2), gl.sum(gl.reshape(g1, [BN, 4, V]), axis=2))
    LO: gl.constexpr = y.type.layout
    ii = gl.arange(0, BN, layout=gl.SliceLayout(1, gl.SliceLayout(2, LO)))
    tt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LO)))
    cc = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, LO)))
    i3 = gl.expand_dims(gl.expand_dims(ii, 1), 2)
    t3 = gl.expand_dims(gl.expand_dims(tt, 0), 2)
    c3 = gl.expand_dims(gl.expand_dims(cc, 0), 1)
    bi = (i3 // R) % 8
    ni = pid_n * BN + (i3 % R) + R * (2 * t3 + c3) + (i3 // (8 * R)) * (8 * R)
    _finish(y, yg, bi, ni, pid_n, pid_k, B, N, S, S2, BIAS, RES, Y, WS, CNT, stride_rb, stride_yb,
            FMT, BB, SPLIT_K, HAS_BIAS, HAS_RES, GATED)


def _ptx_mma_a(P: int, acc16: bool) -> str:
    """Weights-as-A word-pair product. $0..$3 = (acc) out, $4..$P+3 = f16x2 lanes of the word of A row g
    ("lo"), $P+4..$2P+3 = the word of A row g + 8 ("hi"), $2P+4..$3P+3 = x pairs (B column = batch g),
    $3P+4..$3P+7 = acc in. P/2 x m16n8k16 (no zero padding: 16 weight rows x 8 batch columns).
    acc16: $0, $1 / in $3P+4, $3P+5 are two f16x2 registers (fp16 accumulate, full rate on GeForce)."""
    na = 2 if acc16 else 4
    L = ["{"]
    ai = 3 * P + 4
    if acc16:
        L += [".reg .b32 d0, d1;", f"mov.b32 d0, ${ai};", f"mov.b32 d1, ${ai + 1};"]
        D = "{d0, d1}"
        ty = "f16.f16.f16.f16"
    else:
        L += [".reg .f32 d0, d1, d2, d3;"] + [f"mov.f32 d{c}, ${ai + c};" for c in range(4)]
        D = "{d0, d1, d2, d3}"
        ty = "f32.f16.f16.f32"
    for i in range(0, P, 2):
        lo0, lo1 = f"${4 + i}", f"${5 + i}"
        hi0, hi1 = f"${4 + P + i}", f"${5 + P + i}"
        x0, x1 = f"${4 + 2 * P + i}", f"${5 + 2 * P + i}"
        L.append(f"mma.sync.aligned.m16n8k16.row.col.{ty} {D}, {{{lo0}, {hi0}, {lo1}, {hi1}}}, {{{x0}, {x1}}}, {D};")
    L += [f"mov.b32 ${c}, d{c};" if acc16 else f"mov.f32 ${c}, d{c};" for c in range(na)]
    if acc16:  # keep 4 outputs for a uniform signature: $2, $3 unused
        L += ["mov.b32 $2, 0;", "mov.b32 $3, 0;"]
    L.append("}")
    return "\n".join(L)


_MMAA_2F = gl.constexpr(_ptx_mma_a(2, False))
_MMAA_4F = gl.constexpr(_ptx_mma_a(4, False))
_MMAA_8F = gl.constexpr(_ptx_mma_a(8, False))
_MMAA_2H = gl.constexpr(_ptx_mma_a(2, True))
_MMAA_4H = gl.constexpr(_ptx_mma_a(4, True))
_MMAA_8H = gl.constexpr(_ptx_mma_a(8, True))
# flush two f16x2 partial accumulators into four fp32 ones: $0..$3 = $4..$7 + cvt($8 lo/hi, $9 lo/hi)
_FLUSH16 = gl.constexpr("""
{
.reg .b16 l0, h0, l1, h1;
.reg .f32 f0, f1, f2, f3;
mov.b32 {l0, h0}, $8;
mov.b32 {l1, h1}, $9;
cvt.f32.f16 f0, l0;
cvt.f32.f16 f1, h0;
cvt.f32.f16 f2, l1;
cvt.f32.f16 f3, h1;
add.f32 $0, $4, f0;
add.f32 $1, $5, f1;
add.f32 $2, $6, f2;
add.f32 $3, $7, f3;
}
""")


def _ptx_gp4(V: int, acc16: bool) -> str:
    """int4 weights-as-A with group promotion (config GP=1), one asm per V words of a row pair (pack = V).
    Operands (each V consecutive registers = the V words of one thread row): out c0..c3, in wl, wh (lo / hi row
    words), x0..x3 (x pairs), szl, szh (group (scale, bias) of the two rows; one group per thread and tile),
    c0..c3 (acc in). The zero point z = rint(-b / s) (integer-valued by construction of the format) is folded into
    the dequant, so the A operand is the exact small integer q - z (lop3 + one f16x2 sub/fma per pair, no scale
    FMA); the V * P/2 mma chain into one accumulator D per tile, and the group scale is applied once at
    promotion: c += s * D (fp32). Results land in element 0 of each c (elements 1.. pass through)."""
    def op(o, v):
        return f"${4 * V + o * V + v}"
    WL, WH, X0, SZL, SZH, CI = 0, 1, 2, 6, 7, 8
    L = ["{", ".reg .b32 a, b, c, d, s, k16, ez, oz, ezh, ozh;", ".reg .b32 la0, la1, la2, la3, ha0, ha1, ha2, ha3;",
         ".reg .b16 sl, bl, h1, h2;", ".reg .f32 fs, fb, r, z, t1, sL, sH;",
         "mov.b32 k16, 0x2c002c00;"]
    for nm, src, sreg in (("ez", SZL, "sL"), ("ezh", SZH, "sH")):
        oz = "oz" if nm == "ez" else "ozh"
        L += [f"mov.b32 {{sl, bl}}, {op(src, 0)};", "cvt.f32.f16 fs, sl;", "cvt.f32.f16 fb, bl;",
              f"mov.f32 {sreg}, fs;", "rcp.approx.ftz.f32 r, fs;", "mul.f32 z, fb, r;", "neg.f32 z, z;",
              "cvt.rni.f32.f32 z, z;", "max.f32 z, z, 0f00000000;", "min.f32 z, z, 0f41700000;",
              "add.f32 t1, z, 0f44800000;", "cvt.rn.f16.f32 h1, t1;", f"mov.b32 {nm}, {{h1, h1}};",
              "add.f32 t1, z, 0f42800000;", "neg.f32 t1, t1;", "cvt.rn.f16.f32 h2, t1;", f"mov.b32 {oz}, {{h2, h2}};"]
    if acc16:
        L += [".reg .b32 D0, D1;", "mov.b32 D0, 0;", "mov.b32 D1, 0;"]
        Dr, ty = "{D0, D1}", "f16.f16.f16.f16"
    else:
        L += [".reg .f32 D0, D1, D2, D3;"] + [f"mov.f32 D{q}, 0f00000000;" for q in range(4)]
        Dr, ty = "{D0, D1, D2, D3}", "f32.f16.f16.f32"
    for v in range(V):
        for w, pre, e, o in ((op(WL, v), "la", "ez", "oz"), (op(WH, v), "ha", "ezh", "ozh")):
            L += [f"lop3.b32 a, {w}, 0x000f000f, 0x64006400, 0xea;", f"lop3.b32 b, {w}, 0x00f000f0, 0x64006400, 0xea;",
                  f"shr.u32 s, {w}, 8;", "lop3.b32 c, s, 0x000f000f, 0x64006400, 0xea;",
                  "lop3.b32 d, s, 0x00f000f0, 0x64006400, 0xea;",
                  f"sub.f16x2 {pre}0, a, {e};", f"fma.rn.f16x2 {pre}1, b, k16, {o};",
                  f"sub.f16x2 {pre}2, c, {e};", f"fma.rn.f16x2 {pre}3, d, k16, {o};"]
        L.append(f"mma.sync.aligned.m16n8k16.row.col.{ty} {Dr}, {{la0, ha0, la1, ha1}}, "
                 f"{{{op(X0, v)}, {op(X0 + 1, v)}}}, {Dr};")
        L.append(f"mma.sync.aligned.m16n8k16.row.col.{ty} {Dr}, {{la2, ha2, la3, ha3}}, "
                 f"{{{op(X0 + 2, v)}, {op(X0 + 3, v)}}}, {Dr};")
    if acc16:
        L += [".reg .b16 q0, q1, q2, q3;", ".reg .f32 E0, E1, E2, E3;", "mov.b32 {q0, q1}, D0;", "mov.b32 {q2, q3}, D1;"]
        L += [f"cvt.f32.f16 E{q}, q{q};" for q in range(4)]
        E = ["E0", "E1", "E2", "E3"]
    else:
        E = ["D0", "D1", "D2", "D3"]
    for q in range(4):
        L.append(f"fma.rn.f32 ${q * V}, {E[q]}, {'sL' if q < 2 else 'sH'}, {op(CI + q, 0)};")
        L += [f"mov.f32 ${q * V + v}, {op(CI + q, v)};" for v in range(1, V)]
    L.append("}")
    return "\n".join(L)


_GP4_4F = gl.constexpr(_ptx_gp4(4, False))
_GP4_8F = gl.constexpr(_ptx_gp4(8, False))
_GP4_4H = gl.constexpr(_ptx_gp4(4, True))
_GP4_8H = gl.constexpr(_ptx_gp4(8, True))
_GP4_C4 = gl.constexpr(",".join(["=&f"] * 16 + ["r"] * 32 + ["f"] * 16))
_GP4_C8 = gl.constexpr(",".join(["=&f"] * 32 + ["r"] * 64 + ["f"] * 32))


@gluon.jit
def _mma_gp(rl, rh, xs, c, V: gl.constexpr, ACC16: gl.constexpr):
    ops = (rl[0], rh[0]) + xs + (rl[1], rh[1]) + c
    if V == 4:
        if ACC16:
            return gl.inline_asm_elementwise(_GP4_4H, _GP4_C4, ops, dtype=(gl.float32,) * 4, is_pure=True, pack=4)
        else:
            return gl.inline_asm_elementwise(_GP4_4F, _GP4_C4, ops, dtype=(gl.float32,) * 4, is_pure=True, pack=4)
    else:
        if ACC16:
            return gl.inline_asm_elementwise(_GP4_8H, _GP4_C8, ops, dtype=(gl.float32,) * 4, is_pure=True, pack=8)
        else:
            return gl.inline_asm_elementwise(_GP4_8F, _GP4_C8, ops, dtype=(gl.float32,) * 4, is_pure=True, pack=8)


@gluon.jit
def _mma_a(wl, wh, xs, c, P: gl.constexpr, ACC16: gl.constexpr):
    """c: tuple of 4 accumulators (fp32, or 2 used f16x2 int32 + 2 dummies for ACC16)."""
    ops = wl + wh + xs + c
    if ACC16:
        if P == 2:
            return gl.inline_asm_elementwise(_MMAA_2H, "=r,=r,=r,=r" + ",r" * 10, ops, dtype=(gl.int32,) * 4,
                                             is_pure=False, pack=1)
        elif P == 4:
            return gl.inline_asm_elementwise(_MMAA_4H, "=r,=r,=r,=r" + ",r" * 16, ops, dtype=(gl.int32,) * 4,
                                             is_pure=False, pack=1)
        else:
            return gl.inline_asm_elementwise(_MMAA_8H, "=r,=r,=r,=r" + ",r" * 28, ops, dtype=(gl.int32,) * 4,
                                             is_pure=False, pack=1)
    else:
        if P == 2:
            return gl.inline_asm_elementwise(_MMAA_2F, "=f,=f,=f,=f" + ",r" * 6 + ",f,f,f,f", ops,
                                             dtype=(gl.float32,) * 4, is_pure=False, pack=1)
        elif P == 4:
            return gl.inline_asm_elementwise(_MMAA_4F, "=f,=f,=f,=f" + ",r" * 12 + ",f,f,f,f", ops,
                                             dtype=(gl.float32,) * 4, is_pure=False, pack=1)
        else:
            return gl.inline_asm_elementwise(_MMAA_8F, "=f,=f,=f,=f" + ",r" * 24 + ",f,f,f,f", ops,
                                             dtype=(gl.float32,) * 4, is_pure=False, pack=1)


@gluon.jit
def _flush16(c, h):
    return gl.inline_asm_elementwise(_FLUSH16, "=f,=f,=f,=f,f,f,f,f,r,r", c + (h[0], h[1]),
                                     dtype=(gl.float32,) * 4, is_pure=True, pack=1)


@gluon.jit
def _wa_step(rl, rh, xp, gp, t, r2, xm, c, ss, CW: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr,
             RMSNORM: gl.constexpr, ACC16: gl.constexpr, XR: gl.constexpr, GP: gl.constexpr = False,
             V: gl.constexpr = 4, SS: gl.constexpr = False):
    """One K tile of one row pair: x' pairs (SS: also accumulate x^2 into ss), dequant, mma. -> (c, ss)."""
    if SS:
        xs, ss = _xpairs_ss(xp, gp, t, xm, ss, P, CW)
    else:
        xs = (_xpair(xp, gp, t, r2, xm, 0, P, CW, RMSNORM, XR > 0),)
        for p in gl.static_range(1, P):
            xs = xs + (_xpair(xp, gp, t, r2, xm, p, P, CW, RMSNORM, XR > 0),)
    if GP:
        return _mma_gp(rl, rh, xs, c, V, ACC16), ss
    else:
        return _mma_a(_dequant(rl, FMT), _dequant(rh, FMT), xs, c, P, ACC16), ss


_XG_SS = gl.constexpr("""
{
.reg .b16 l, h;
.reg .f32 a, b, q;
mul.rn.f16x2 $0, $2, $3;
mov.b32 {l, h}, $2;
cvt.f32.f16 a, l;
cvt.f32.f16 b, h;
fma.rn.f32 q, a, a, $4;
fma.rn.f32 $1, b, b, q;
}
""")


@gluon.jit
def _xpairs_ss(xp, gp, t, xm, ss, P: gl.constexpr, CW: gl.constexpr):
    """XR = 2: the P x' = x * g pair tiles of tile t, and ss += x^2 (raw x, fp32) for the in-loop rstd."""
    BW: gl.constexpr = 8 if P == 8 else 16
    xs = ()
    for p in gl.static_range(P):
        o = t * (CW * P) + p * BW
        x = gl.load(xp + o, mask=xm, other=0)
        g = gl.load(gp + o)
        xg, ss = gl.inline_asm_elementwise(_XG_SS, "=r,=f,r,r,f", [x, g, ss], dtype=(gl.int32, gl.float32),
                                           is_pure=True, pack=1)
        xs = xs + (xg,)
    return xs, ss


@gluon.jit
def _wa_raw(prep, t, buf, s, CW: gl.constexpr, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr,
            STAGES: gl.constexpr, L: gl.constexpr):
    """Raw words of tile t: direct loads, or (STAGES > 0) the words from smem stage s + a direct sz load."""
    if STAGES > 0:
        wp, sp, hp, half = prep
        word = buf.index(s).load(L)
        if FMT >= 2:
            sz = gl.load(sp + t * ((CW * 2 * P) // GROUP))
        else:
            sz = word
        return word, sz, word, half
    else:
        return _wload(prep, t, CW, FMT, P, GROUP)


@gluon.jit
def _wa_issue(buf, s, pl, ph, pl2, ph2, t, CW: gl.constexpr, GATED: gl.constexpr):
    """cp.async the weight words of tile t (lo, hi[, gate lo, gate hi]; word pointer tensors) into stage s."""
    NB: gl.constexpr = 4 if GATED else 2
    async_copy.async_copy_global_to_shared(buf.index(NB * s), pl + t * CW, cache_modifier=".cg")
    async_copy.async_copy_global_to_shared(buf.index(NB * s + 1), ph + t * CW, cache_modifier=".cg")
    if GATED:
        async_copy.async_copy_global_to_shared(buf.index(NB * s + 2), pl2 + t * CW, cache_modifier=".cg")
        async_copy.async_copy_global_to_shared(buf.index(NB * s + 3), ph2 + t * CW, cache_modifier=".cg")
    async_copy.commit_group()


@gluon.jit
def _wa_red1(c, BH: gl.constexpr, V: gl.constexpr, WK: gl.constexpr):
    """[BH, CW] (j = v + V*t + 4V*w) -> [BH, 4]: sum over v (in-thread) and the WK K-warps (smem)."""
    if WK == 1:
        return gl.sum(gl.reshape(c, [BH, 4, V]), axis=2)
    else:
        return gl.sum(gl.sum(gl.reshape(c, [BH, WK, 4, V]), axis=3), axis=1)


@gluon.jit
def _wa_reduce(c, BH: gl.constexpr, V: gl.constexpr, WK: gl.constexpr = 1):
    """4 accumulators [BH, CW] -> [BH, 4, 2, 2] (i, t, c, h): batch 2t + c, weight row lo(i) + 8h."""
    s0 = _wa_red1(c[0], BH, V, WK)
    s1 = _wa_red1(c[1], BH, V, WK)
    s2 = _wa_red1(c[2], BH, V, WK)
    s3 = _wa_red1(c[3], BH, V, WK)
    return gl.join(gl.join(s0, s1), gl.join(s2, s3))


@gluon.jit
def gemv_mmaa_kernel(X16, X32, NW32, W, S, W2, S2, BIAS, RES, Y, WS, CNT,
                     B, N, K, row_stride, stride_xb, stride_rb, stride_yb, eps, tiles_per_split,
                     FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                     R: gl.constexpr, V: gl.constexpr, SPLIT_K: gl.constexpr, RMSNORM: gl.constexpr,
                     HAS_BIAS: gl.constexpr, HAS_RES: gl.constexpr, GATED: gl.constexpr,
                     num_warps: gl.constexpr, PD: gl.constexpr = 0, ACC16: gl.constexpr = False,
                     CH: gl.constexpr = 1, STAGES: gl.constexpr = 0, XR: gl.constexpr = 0, GP: gl.constexpr = False, PF: gl.constexpr = 0, WK: gl.constexpr = 1, PS: gl.constexpr = False, SKIP=None, HAS_SKIP: gl.constexpr = False, H2: gl.constexpr = 1):
    """Tensor-core variant with the *weights as the A operand* (config WA=1), B = 1..8 rows per CTA; H2 = number of
    8-row chunks (B up to 8 * H2, HWOPT 2026-11-17: up to 128 rows for row-batched decode; was 2).

    H2: rows 8..15 run as a second CTA per tile, interleaved with the first (grid dim 0 = 2 * tiles, half = the
    fastest index), so the two CTAs of a tile stream the same weight words at the same time (the second read hits
    L2); each half has its own split-K workspace / counter slice.

    m16n8k16 with A = 16 weight rows x k16 (dequantized in registers, as they sit) and B = x' (k16 x 8 batch
    columns), so no half of the mma is zero padding: half the mma issues and half the x loads per weight of
    gemv_mma_kernel (the f32-accumulate mma is half rate on GeForce GA102; the padded variant kept the tensor
    pipe ~75% busy at the DRAM rate for int4). Lane (g, t) holds words j = v + V*t of two weight rows, A rows g
    and g + 8 of a 16-row block mb = r + R*warp: rows n_lo = 16*mb + g and n_lo + 8 of the CTA's BN = 16*R*nw.
    D: lane (g, t) gets y[batch 2t, 2t+1][n_lo] (c0, c1) and [n_lo + 8] (c2, c3).
    ACC16: fp16 mma accumulate within CH K tiles (full rate on GeForce), fp32 across chunks / splits.
    """
    WR: gl.constexpr = num_warps // WK  # warps along N; WK warps along K (each covers 4V adjacent words of a row)
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [WR, WK], [1, 0])
    BH: gl.constexpr = R * 8 * WR
    BN: gl.constexpr = 2 * BH
    CW: gl.constexpr = V * 4 * WK
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1)
    if H2 > 1:
        half = pid_n % H2
        nt2 = gl.num_programs(0) // H2
        pid_n = pid_n // H2
        X16 += half * 16 * stride_xb
        X32 += half * 8 * stride_xb
        RES += half * 8 * stride_rb
        Y += half * 8 * stride_yb
        B = B - 8 * half
        WS += half * (SPLIT_K * (2 if GATED else 1) * BB * N)
        CNT += half * nt2

    i = gl.arange(0, BH, layout=gl.SliceLayout(1, L))
    gq = (i // R) % 8
    mb = (i % R) + R * (i // (8 * R))
    nlo = pid_n * BN + 16 * mb + gq
    nn_l = gl.expand_dims(gl.minimum(nlo, N - 1), 1)
    nn_h = gl.expand_dims(gl.minimum(nlo + 8, N - 1), 1)
    gb = gl.expand_dims(gq, 1)  # batch column this lane feeds into the B fragment
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xk = _xk(j_w, P)
    xp = X32 + gb * stride_xb + xk
    gp = NW32 + xk
    xm = gb < B

    KT = (K // (2 * P)) // CW
    t0 = pid_k * tiles_per_split
    t1 = gl.minimum(t0 + tiles_per_split, KT)
    if HAS_SKIP:
        t1 = gl.minimum(t1, t0 + (gl.load(SKIP) == 0).to(gl.int32) * KT)
    pl = _wprep(W, S, nn_l, j_w, K, row_stride, FMT, P, GROUP)
    ph = _wprep(W, S, nn_h, j_w, K, row_stride, FMT, P, GROUP)
    pl2 = _wprep(W2, S2, nn_l, j_w, K, row_stride, FMT, P, GROUP)
    ph2 = _wprep(W2, S2, nn_h, j_w, K, row_stride, FMT, P, GROUP)
    z = gl.zeros([BH, CW], gl.float32, layout=L)
    c = (z, z, z, z)
    cg = (z, z, z, z)
    if PD > 0:
        for d in gl.static_range(1, PD + 1):
            tq = gl.minimum(t0 + d, t1 - 1)
            _wprefetch(pl, tq, CW)
            _wprefetch(ph, tq, CW)
            if GATED:
                _wprefetch(pl2, tq, CW)
                _wprefetch(ph2, tq, CW)
    if PS and FMT >= 2:  # L2 prefetch of the (scale, bias) rows of this CTA's K range (1/16 of the bytes, but
        # 4-byte loads from 2 x 8 rows per warp that otherwise wait on DRAM every few tiles)
        GPT: gl.constexpr = (CW * 2 * P) // GROUP  # groups per tile
        rl_s = gl.expand_dims(gl.minimum(nlo, N - 1), 1) * (K // GROUP) + t0 * GPT
        rh_s = gl.expand_dims(gl.minimum(nlo + 8, N - 1), 1) * (K // GROUP) + t0 * GPT
        for l in range(0, (t1 - t0) * GPT, 32):
            gl.inline_asm_elementwise(_PF1, "=r,l", [S + rl_s + l], dtype=gl.int32, is_pure=False, pack=1)
            gl.inline_asm_elementwise(_PF1, "=r,l", [S + rh_s + l], dtype=gl.int32, is_pure=False, pack=1)
            if GATED:
                gl.inline_asm_elementwise(_PF1, "=r,l", [S2 + rl_s + l], dtype=gl.int32, is_pure=False, pack=1)
                gl.inline_asm_elementwise(_PF1, "=r,l", [S2 + rh_s + l], dtype=gl.int32, is_pure=False, pack=1)
    buf = j_w
    cl = pl[0]
    ch = ph[0]
    cl2 = pl2[0]
    ch2 = ph2[0]
    if STAGES > 0:  # cp.async ring of STAGES tiles
        NBUF: gl.constexpr = STAGES * (4 if GATED else 2)
        # (each thread reads back exactly the words it copied; a coalesced copy layout + swizzled smem + CTA
        # barriers was measured 2-8 points slower)
        buf = gl.allocate_shared_memory(gl.int32, [NBUF, BH, CW], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]))
        for d in gl.static_range(STAGES - 1):
            _wa_issue(buf, d, cl, ch, cl2, ch2, gl.maximum(gl.minimum(t0 + d, t1 - 1), t0), CW, GATED)
    if PF > 0:  # register prefetch: tile t0 is loaded before the prologue, the loop loads t + 1 before computing t
        q_l = _wload(pl, t0, CW, FMT, P, GROUP)
        q_h = _wload(ph, t0, CW, FMT, P, GROUP)
        q_l2 = q_l
        q_h2 = q_h
        if GATED:
            q_l2 = _wload(pl2, t0, CW, FMT, P, GROUP)
            q_h2 = _wload(ph2, t0, CW, FMT, P, GROUP)
    # RMSNorm prologue after the first weight copies are in flight (its x reads overlap their DRAM latency)
    r2 = gl.zeros([BH, 1], gl.int32, layout=L)
    rsx = _rstd(X16, B, K, stride_xb, eps, BB, num_warps) if RMSNORM and XR < 2 else 0.0  # (XR: applied after the loop)
    if RMSNORM and not XR:  # gather rstd[gb] per row-lane via a tiny one-hot reduction
        LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
        rstd = gl.convert_layout(rsx, gl.SliceLayout(0, LQ))
        iq = gl.arange(0, BH, layout=gl.SliceLayout(1, LQ))
        bq = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ))
        hit = gl.expand_dims((iq // R) % 8, 1) == gl.expand_dims(bq, 0)
        rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
        r2 = gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, L))), 1)

    zi = gl.zeros([BH, CW], gl.int32, layout=L)
    SS: gl.constexpr = RMSNORM and XR == 2  # rstd from the x the loop streams anyway (needs SPLIT_K == 1)
    ss = z
    h = (zi, zi, zi, zi)
    hg = (zi, zi, zi, zi)
    for t in range(t0, t1):
        if PD > 0:
            tq = gl.minimum(t + PD, t1 - 1)
            _wprefetch(pl, tq, CW)
            _wprefetch(ph, tq, CW)
            if GATED:
                _wprefetch(pl2, tq, CW)
                _wprefetch(ph2, tq, CW)
        s = 0
        if STAGES > 0:
            k = t - t0
            _wa_issue(buf, (k + STAGES - 1) % STAGES, cl, ch, cl2, ch2, gl.minimum(t + STAGES - 1, t1 - 1), CW,
                      GATED)
            async_copy.wait_group(STAGES - 1)

            s = (4 if GATED else 2) * (k % STAGES)
        if PF > 0:
            tn = gl.minimum(t + 1, t1 - 1)  # last iteration re-loads its own tile (L2 hit), no branch
            rl = q_l
            rh = q_h
            q_l = _wload(pl, tn, CW, FMT, P, GROUP)
            q_h = _wload(ph, tn, CW, FMT, P, GROUP)
            if GATED:
                rl2 = q_l2
                rh2 = q_h2
                q_l2 = _wload(pl2, tn, CW, FMT, P, GROUP)
                q_h2 = _wload(ph2, tn, CW, FMT, P, GROUP)
        else:
            rl = _wa_raw(pl, t, buf, s, CW, FMT, P, GROUP, STAGES, L)
            rh = _wa_raw(ph, t, buf, s + 1, CW, FMT, P, GROUP, STAGES, L)
        A16: gl.constexpr = ACC16 and not GP  # (GP: fp16 accumulate only inside the per-tile mma chain)
        if A16:
            h, ss = _wa_step(rl, rh, xp, gp, t, r2, xm, h, ss, CW, FMT, P, RMSNORM, True, XR, False, V, SS)
        else:
            c, ss = _wa_step(rl, rh, xp, gp, t, r2, xm, c, ss, CW, FMT, P, RMSNORM, ACC16, XR, GP, V, SS)
        if GATED:
            if PF == 0:
                rl2 = _wa_raw(pl2, t, buf, s + 2, CW, FMT, P, GROUP, STAGES, L)
                rh2 = _wa_raw(ph2, t, buf, s + 3, CW, FMT, P, GROUP, STAGES, L)
            if A16:
                hg, _u = _wa_step(rl2, rh2, xp, gp, t, r2, xm, hg, ss, CW, FMT, P, RMSNORM, True, XR)
            else:
                cg, _u = _wa_step(rl2, rh2, xp, gp, t, r2, xm, cg, ss, CW, FMT, P, RMSNORM, ACC16, XR, GP, V)
        if A16:
            if ((t - t0) % CH == CH - 1) | (t == t1 - 1):  # fp16 chunk done: fold into fp32
                c = _flush16(c, h)
                h = (zi, zi, zi, zi)
                if GATED:
                    cg = _flush16(cg, hg)
                    hg = (zi, zi, zi, zi)
    if STAGES > 0:
        async_copy.wait_group(0)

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
    if SS:  # every element of a row lane saw batch gq's x over all K once per (r, warp row): reduce + one-hot
        LQ2: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
        ssr = gl.convert_layout(gl.sum(ss, axis=1), gl.SliceLayout(1, LQ2))
        iq2 = gl.arange(0, BH, layout=gl.SliceLayout(1, LQ2))
        bq2 = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ2))
        hit2 = gl.expand_dims((iq2 // R) % 8, 1) == gl.expand_dims(bq2, 0)
        ssb = gl.sum(gl.where(hit2, gl.expand_dims(ssr, 1), 0.0), axis=0) / (R * WR)
        rsx = gl.rsqrt(ssb / K + eps)
    if RMSNORM and XR:  # y = rstd[b] * (W (x * g)): rstd applied in fp32 here
        rs = gl.reshape(rsx, [4, 2])
        rs = gl.convert_layout(rs, gl.SliceLayout(0, gl.SliceLayout(3, LO)))
        rs = gl.expand_dims(gl.expand_dims(rs, 0), 3)
        y = y * rs
        yg = yg * rs
    ni = pid_n * BN + 16 * ((i4 % R) + R * (i4 // (8 * R))) + (i4 // R) % 8 + 8 * h4
    _finish(y, yg, bi, ni, pid_n, pid_k, B, N, S, S2, BIAS, RES, Y, WS, CNT, stride_rb, stride_yb,
            FMT, BB, SPLIT_K, HAS_BIAS, HAS_RES, GATED)


# ----------------------------------------------------------------------------- launcher
_ws_cache: dict = {}
# Superseded workspaces are never freed: CUDA graphs captured before a grow still hold their pointers (freeing them
# let graph replays write into memory the caching allocator had handed to other tensors -> illegal access / silent
# corruption, found 2026-11-05 via test-order-dependent failures in test_fast_moe_mma).
_ws_retired: list = []


def _workspace(device, numel: int, ntiles: int):
    """Per-device fp32 split-K workspace + int32 arrival counters (counters self-reset to 0).
    Shared by all launches on a device: do not run two split-K GEMVs concurrently on
    different streams. Grows by allocating a new buffer; old buffers stay alive (see _ws_retired)."""
    ws, cnt = _ws_cache.get(device, (None, None))
    if ws is None or ws.numel() < numel:
        if ws is not None:
            _ws_retired.append(ws)
        ws = torch.empty(max(numel, 1 << 16), dtype=torch.float32, device=device)
    if cnt is None or cnt.numel() < ntiles:
        if cnt is not None:
            _ws_retired.append(cnt)
        cnt = torch.zeros(max(ntiles, 1 << 15), dtype=torch.int32, device=device)
    _ws_cache[device] = (ws, cnt)
    return ws, cnt


def default_config(fmt: str, N: int, K: int, B: int = 1, group: int = 128, rmsnorm: bool = False, wa3: bool = False) -> dict:
    """Heuristic config, from the sweeps in scripts/bench_gemv.py on the 3090 Ti.

    * CUDA-core path for fp16 (always), int8 B <= 4, int4/int3/int2 B <= 2; tensor-core path
      otherwise (the CUDA-core dot cost grows with B).
    * more rows per thread (R) as B grows: x pairs are loaded once per thread and reused R times.
    * split K only until there are >= ~256 CTAs (~600 for the tensor-core path): the split-K
      fix-up (last CTA re-reads the partials) costs more than the extra parallelism buys once
      there are a few CTAs per SM. With a fused RMSNorm every CTA re-reads all of x in its
      prologue, so fewer, fatter CTAs win (target 256 for both paths).
    """
    words = K // EPW[fmt]
    P = EPW[fmt] // 2
    if wa3 and fmt == "int8" and 3 <= B <= 128:
        # HWOPT 2026-11-17: weights-as-A tensor-core kernel for 3+ rows (the MTP verify shapes). The CUDA-core path ran
        # 2.4x slower on untuned shapes (330 vs 808 GB/s, data/hwopt/opmodel/opbest_measured.json). Tile width
        # V*4*WK words must divide K: pick the widest that does (d = 2944 -> 736 words).
        if rmsnorm:
            for V, WK in ((8, 4), (8, 2), (4, 4), (4, 2), (8, 1), (4, 1)):
                if words % (V * 4 * WK) == 0:
                    return dict(MMA=True, WA=1, R=1, V=V, TR=8, TC=4, WK=WK, num_warps=4, SPLIT_K=1, ACC16=1, CH=4, GP=0, XR=2)
        else:
            for V, WK in ((4, 8), (4, 4), (8, 2), (4, 2), (4, 1)):
                if words % (V * 4 * WK) == 0:
                    return dict(MMA=True, WA=1, R=1, V=V, TR=8, TC=4, WK=WK, num_warps=max(4, WK), SPLIT_K=1, ACC16=0, CH=4, GP=0, XR=0)
    mma = (fmt == "int8" and B > 4) or (P >= 4 and B >= 3)
    target = 256
    if mma:
        R, TR, TC, num_warps = 1, 8, 4, 2
        V = 8 if (fmt == "int8" or N // 16 >= 600 or K >= 12288) and words % 32 == 0 else 4
        target = 256 if rmsnorm else 600
    else:
        V, num_warps = 4, 2
        TC = 16 if words % 64 == 0 else 8
        if fmt == "fp16":
            R = 1
        elif fmt == "int8":
            R = 1 if B == 1 else 2
        elif fmt == "int4":
            R = (4 if N >= 12288 else 1) if B == 1 else 4
            if B > 1 and words % 128 == 0:
                TC = 32
        else:  # int3 / int2: x reuse matters most (8 pairs per word)
            R, TC = 4, 8
        TR = 32 // TC
    BN, CW = R * TR * num_warps, V * TC
    KT = words // CW
    ntile = triton.cdiv(N, BN)
    split = 1
    while ntile * split < target and split * 2 <= KT:
        split *= 2
    return dict(MMA=mma, R=R, V=V, TR=TR, TC=TC, num_warps=num_warps, SPLIT_K=split)


def gemv(x: torch.Tensor, qw: QWeight, *, bias=None, residual=None, gate: QWeight | None = None,
         norm_w=None, eps: float = 1e-6, out=None, config: dict | None = None, skip=None) -> torch.Tensor:
    """y = epilogue(x' @ W.T) -> fp16 [B, N], B <= 8 (B <= 16 on the WA tensor-core path: two interleaved halves).

    x: fp16 [B, K] (unit column stride, even row stride).
    norm_w: fused RMSNorm weight [K] (x' = x * rsqrt(mean(x^2) + eps) * norm_w) or None.
    gate: if given, y = silu(x' @ gate.T) * (x' @ qw.T) (SwiGLU; `qw` is the up projection).
    bias [N] is added to x' @ qw.T before gating; residual [B, N] is added last.
    config: overrides of default_config (MMA, R, V, TR, TC, num_warps, SPLIT_K, PF, PD, XS, KP_MAX). With MMA and
      WA=1 the weights-as-A tensor-core kernel (gemv_mmaa_kernel) runs instead, with its own keys: WK (warps
      along K), STAGES (cp.async ring), PF (register prefetch), ACC16 (+CH: fp16 mma accumulate over CH tiles),
      XR (1: rstd applied to the fp32 result, 2: rstd from the x the loop streams, no prologue; SPLIT_K = 1),
      GP (int4 group promotion: exact (q - z) A operand, scale applied per tile), PS (sz L2 prefetch).
    skip: optional int32 [1] device flag; != 0 -> the weight loop is skipped (output undefined).
    """
    B, K = x.shape
    assert K == qw.K and 1 <= B <= 128 and x.stride(1) == 1 and x.dtype == torch.float16
    assert x.stride(0) % 2 == 0 or B == 1
    N, fmt = qw.N, qw.fmt
    if gate is not None:
        assert gate.fmt == fmt and gate.N == N and gate.K == K and gate.group == qw.group
    cfg = dict(default_config(fmt, N, K, B, qw.group or 128, rmsnorm=norm_w is not None, wa3=config is None or not config))
    if config:
        cfg.update(config)
    mma = bool(cfg["MMA"])
    P = EPW[fmt] // 2
    assert not (mma and P < 2), "the tensor-core variant needs >= 2 f16x2 lanes per word (not fp16)"
    R, V, nw = cfg["R"], cfg["V"], cfg["num_warps"]
    TR, TC = (8, 4) if mma else (cfg["TR"], cfg["TC"])
    wa = mma and bool(cfg.get("WA", 0))
    wk = int(cfg.get("WK", 1)) if wa else 1  # weights-as-A: warps along K
    assert nw % wk == 0
    BN, CW = R * TR * (nw // wk) * (2 if wa else 1), V * TC * wk
    words = K // EPW[fmt]
    assert words % CW == 0, f"K={K} ({words} words) not a multiple of the tile width {CW}"
    assert P == 1 or CW % (8 if P == 8 else 16) == 0, "tile width must cover whole interleave blocks"
    assert P < 4 or (CW * 2 * P) % (qw.group or 128) == 0, "tile must cover whole quant groups"
    BB = 8 if mma else triton.next_power_of_2(B)
    ntile = triton.cdiv(N, BN)
    KT = words // CW
    split = min(cfg["SPLIT_K"], KT)
    tps = triton.cdiv(KT, split)
    split = triton.cdiv(KT, tps)  # no empty splits
    if out is None:
        out = torch.empty(B, N, dtype=torch.float16, device=x.device)
    hn = triton.cdiv(B, 8) if B > 8 else 1        # 8-row chunks, sibling CTAs per weight tile (L2 shares the weights)
    h2 = hn > 1
    assert not h2 or (mma and cfg.get("WA", 0)), "B > 8 needs the WA tensor-core path"
    ws, cnt = _workspace(x.device, hn * split * 2 * BB * N if split > 1 else 0, hn * ntile)

    def i32(t):
        return t if t.dtype == torch.int32 else t.view(torch.int32)

    def scales(q):
        return q.scale if q.fmt == "int8" else (i32(q.sz) if q.sz is not None else out)

    data = i32(qw.data)
    S = scales(qw)
    data2, S2 = (i32(gate.data), scales(gate)) if gate is not None else (data, S)
    nw32 = i32(norm_w) if norm_w is not None else i32(x)
    args = (x, i32(x), nw32, data, S, data2, S2,
            bias if bias is not None else out, residual if residual is not None else out, out, ws, cnt,
            B, N, K, data.stride(0), x.stride(0) // 2, residual.stride(0) if residual is not None else 0,
            out.stride(0), eps, tps)
    flags = dict(FMT=FMT_ID[fmt], P=P, GROUP=qw.group or 128, BB=BB, R=R, V=V, SPLIT_K=split,
                 RMSNORM=norm_w is not None, HAS_BIAS=bias is not None, HAS_RES=residual is not None,
                 GATED=gate is not None, num_warps=nw)
    if mma and wa:
        assert not (cfg.get("STAGES", 0) and fmt == "int3"), "STAGES (cp.async ring) does not cover the int3 hi plane"
        assert int(cfg.get("XR", 0)) < 2 or norm_w is None or split == 1, "XR = 2 (in-loop rstd) needs SPLIT_K = 1"
        assert not cfg.get("GP", 0) or (fmt == "int4" and V in (4, 8) and (qw.group or 128) % (V * 32) == 0), \
            "GP (group promotion): int4, V = 4 or 8, one quant group per tile row (the mma sums over the 4 lanes)"
        gemv_mmaa_kernel[(hn * ntile, split)](*args, H2=hn, PD=int(cfg.get("PD", 0)), ACC16=bool(cfg.get("ACC16", 0)),
                                         CH=int(cfg.get("CH", 1)), STAGES=int(cfg.get("STAGES", 0)), XR=int(cfg.get("XR", 0)), GP=bool(cfg.get("GP", 0)),
                                         PF=int(cfg.get("PF", 0)) if not cfg.get("STAGES", 0) else 0, WK=wk, PS=bool(cfg.get("PS", 0)), SKIP=skip, HAS_SKIP=skip is not None, **flags)
    elif mma:
        gemv_mma_kernel[(ntile, split)](*args, PD=int(cfg.get("PD", 0)), SKIP=skip, HAS_SKIP=skip is not None,
                                        **flags)
    else:
        KP = triton.next_power_of_2(K) if norm_w is not None and K <= int(cfg.get("KP_MAX", 4096)) else 0
        KTP = 0
        if norm_w is not None and cfg.get("XS", 1):
            KTP = triton.next_power_of_2(KT)
            if KTP * P * BB * CW * 4 > int(cfg.get("XS_MAX", 32768)):
                KTP = 0
        gemv_kernel[(ntile, split)](*args, TR=TR, TC=TC, KP=KP, PF=int(cfg.get("PF", 1)), KTP=KTP,
                                    PD=int(cfg.get("PD", 0)), SKIP=skip, HAS_SKIP=skip is not None, **flags)
    return out
