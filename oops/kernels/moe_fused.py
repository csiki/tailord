"""Fused MoE decode layer for the RTX 3090 Ti (sm_86): ONE launch per Qwen3.5/3.6-MoE FFN block.

    out[b] = h[b] + sum_{e in topk(b)} g[b, e] * Wd_e (silu(Wg_e x[b]) * Wu_e x[b])
                  + sigmoid(w_sg . x[b]) * Wd_sh (silu(Wg_sh x[b]) * Wu_sh x[b]),
    x[b] = RMSNorm_qwen(h[b]) = h * rsqrt(mean(h^2) + eps) * (1 + w_norm)

for n = B <= 4 tokens (batch-1 decode or n verify tokens), exactly the transformers
`Qwen3_5MoeSparseMoeBlock` (softmax -> top-k -> renormalise; shared expert with sigmoid gate)
preceded by `post_attention_layernorm` and followed by the residual add.

Dataflow inside one launch (no grid barrier, no cooperative launch). A persistent grid of CTAs loops over
*tickets* (atomic counter) and runs the task with that number, so a task only ever waits on tasks with lower
tickets, which are held by running CTAs: deadlock-free for any grid size / residency. Task order (ord = 0):

    router   NR   fp32 logits of the E routing rows + the shared-expert gate row (bf16 weights, fp32
                  math = HF-exact selection). The LAST router CTA to finish (arrival counter) does
                  top-k + renormalisation + n-token union and releases the "routing" flag.
    sh-up    NU   shared expert gate/up tiles + SwiGLU -> h[0]   (routing-independent: overlap router)
    sh-down  ND   shared expert down tiles -> fp32 partial P[0]   (waits h[0] complete)
    up       (S-1) NU  routed slot s: waits routing flag, expert id on device, gate/up + SwiGLU -> h[s]
    down     (S-1) ND  routed slot s: waits h[s] complete; P[s] = g[s] * Wd h[s]
                  every down task bumps its column tile's counter; the LAST of the S slots reduces
                  out = h + sigmoid(sg) P[0] + sum_s P[s] in fixed slot order (deterministic), stores
                  fp16 and resets the counter.
    Counters are int64 and never reset: each launch consumes exactly (tasks + grid) tickets, so
    gen = ticket // that is the launch number and every wait is gen-relative (CUDA-graph replayable).
    Options (cfg): ord = 1 / 2 alternative task orders (all up first / routed tickets compacted by the union),
    f1u / f1d weight loads before the dependency wait, pf2 next-task L2 prefetch, up_mma / down_mma
    tensor-core tiles -- all measured and documented in docs/moe_fused_3090ti.md (defaults = best).

Slots: slot 0 = shared expert, slots 1.. = the union of the n tokens' experts, ascending id; unused
slots (union < n*k) exit immediately. Each slot's weights stream exactly once for all n tokens.

Pre-gating (option, `pregate=True`): the router tasks evaluate the *next* layer's router on this layer's
normed input and write the next layer's ids/gates; this layer's routed tasks use ids written by the
previous launch, so they start immediately (speed experiment; quality effect not assessed here).

All waits are acquire spins with nanosleep and a watchdog (MAX_SPIN polls): on timeout the CTA sets
ERR and continues (wrong output, no hang); `FusedMoE.check()` raises.

The weight format / dequant / dot building blocks are those of `oops.kernels.gemv` (int4 g128 lop3
magic-number dequant, block-interleaved K for 16-byte x loads, int8 per-channel), copied here so that
this file does not depend on gemv.py internals.
"""
from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .quant import QWeight

FMT_ID = {"int8": 1, "int4": 2}
EPW = {"int8": 4, "int4": 8}


# ----------------------------------------------------------------------------- inline PTX (from gemv.py)
def _ptx_dq_int4() -> str:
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


def _ptx_dot(P: int) -> str:
    L = ["{", ".reg .b32 p;", ".reg .b16 pl, ph;", ".reg .f32 fl, fh;"]
    for c0 in range(0, P, 4):
        for i in range(c0, min(P, c0 + 4)):
            w, x = f"${1 + i}", f"${1 + P + i}"
            L.append(f"mul.rn.f16x2 p, {w}, {x};" if i == c0 else f"fma.rn.f16x2 p, {w}, {x}, p;")
        L += ["mov.b32 {pl, ph}, p;", "cvt.f32.f16 fl, pl;", "cvt.f32.f16 fh, ph;"]
        L += ["add.f32 $0, fl, fh;"] if c0 == 0 else ["add.f32 fl, fl, fh;", "add.f32 $0, $0, fl;"]
    L.append("}")
    return "\n".join(L)


def _ptx_mma(P: int) -> str:
    """Tensor-core word product (gemv.py's Marlin-in-registers trick): $0,$1 += mma of P f16x2 weight
    lanes (B fragment as loaded) with P x lanes (A rows 0..7 = tokens, rows 8..15 = 0)."""
    L = ["{", ".reg .b32 z;", ".reg .f32 d0, d1, d2, d3;", "mov.b32 z, 0;",
         f"mov.f32 d0, ${2 * P + 2};", f"mov.f32 d1, ${2 * P + 3};", "mov.f32 d2, 0f00000000;",
         "mov.f32 d3, 0f00000000;"]
    for i in range(0, P, 2):
        w0, w1, x0, x1 = f"${2 + i}", f"${3 + i}", f"${2 + P + i}", f"${3 + P + i}"
        L.append(f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{d0, d1, d2, d3}}, "
                 f"{{{x0}, z, {x1}, z}}, {{{w0}, {w1}}}, {{d0, d1, d2, d3}};")
    L += ["mov.f32 $0, d0;", "mov.f32 $1, d1;", "}"]
    return "\n".join(L)


_DQ4 = gl.constexpr(_ptx_dq_int4())
_DQ8 = gl.constexpr(_ptx_dq_int8())
_DOT2 = gl.constexpr(_ptx_dot(2))
_DOT4 = gl.constexpr(_ptx_dot(4))
_MMA2 = gl.constexpr(_ptx_mma(2))
_MMA4 = gl.constexpr(_ptx_mma(4))
_XNORM = gl.constexpr("{ .reg .b32 t; mul.rn.f16x2 t, $1, $3; mul.rn.f16x2 $0, t, $2; }")
_FENCE = gl.constexpr("fence.acq_rel.gpu; mov.u32 $0, 0;")
_SLEEP = gl.constexpr("nanosleep.u32 100; mov.u32 $0, 0;")
_GTIMER = gl.constexpr("mov.u64 $0, %globaltimer;")
_SMID = gl.constexpr("mov.u32 $0, %smid;")


@gluon.jit
def _gtime():
    return gl.inline_asm_elementwise(_GTIMER, "=l", [], dtype=gl.int64, is_pure=False, pack=1)


@gluon.jit
def _smid():
    return gl.inline_asm_elementwise(_SMID, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _fence():
    return gl.inline_asm_elementwise(_FENCE, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _sleep():
    return gl.inline_asm_elementwise(_SLEEP, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


_RED = gl.constexpr("{ .reg .pred p; setp.ne.s32 p, $1, 0; @p red.release.gpu.global.add.u64 [$2], $3; mov.u32 $0, 0; }")


@gluon.jit
def _spin(ptr, target, ERR, MAX_SPIN: gl.constexpr):
    """Acquire-spin until *ptr (int64) >= target: relaxed volatile polls + nanosleep, then ONE fence.acq_rel
    (ld.acquire polls were measured slower: each acquire also invalidates the SM's L1 for the co-resident
    CTAs). Watchdog: after MAX_SPIN polls (or once another CTA has timed out) set ERR and continue."""
    v = gl.load(ptr, volatile=True)
    n = 0
    while (v < target) & (n < MAX_SPIN):
        _sleep()
        v = gl.load(ptr, volatile=True)
        n += 1
        if (n & 255) == 0:
            if gl.load(ERR, volatile=True) != 0:
                n = n + MAX_SPIN
    if n >= MAX_SPIN:
        gl.atomic_xchg(ERR, 1)
    _fence()


@gluon.jit
def _signal(ptr, num_warps: gl.constexpr):
    """bar.sync, then ONE fire-and-forget red.release.gpu add of 1 (no return value, no CTA broadcast)."""
    gl.thread_barrier()
    LS: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    tid = gl.arange(0, 32 * num_warps, layout=LS)
    gl.inline_asm_elementwise(_RED, "=r,r,l,l", [(tid == 0).to(gl.int32), ptr + 0 * tid,
                                                gl.full([32 * num_warps], 1, gl.int64, layout=LS)],
                              dtype=gl.int32, is_pure=False, pack=1)


_PFL2 = gl.constexpr("prefetch.global.L2 [$1]; mov.u32 $0, 0;")


@gluon.jit
def _l2_prefetch(W, row0, nrows, WORDS: gl.constexpr, num_warps: gl.constexpr):
    """prefetch.global.L2 of rows [row0, row0 + nrows) x WORDS int32 (one 128-B line per request)."""
    LP: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    NT: gl.constexpr = 32 * num_warps
    LPR: gl.constexpr = (WORDS + 31) // 32
    nl = nrows * LPR
    for l0 in range(0, nl, NT):
        li = gl.minimum(l0 + gl.arange(0, NT, layout=LP), nl - 1)
        gl.inline_asm_elementwise(_PFL2, "=r,l", [W + (row0 + li // LPR) * WORDS + (li % LPR) * 32],
                                  dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _half2(v):
    h = v.to(gl.float16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    return h | (h << 16)


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _dequant(word, sz, FMT: gl.constexpr):
    if FMT == 1:
        return gl.inline_asm_elementwise(_DQ8, "=r,=r,r", [word], dtype=(gl.int32,) * 2, is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(_DQ4, "=r,=r,=r,=r,r,r", [word, sz], dtype=(gl.int32,) * 4,
                                         is_pure=True, pack=1)


@gluon.jit
def _dot(w, xs1, P: gl.constexpr):
    xs = (gl.expand_dims(xs1[0], 1),)
    ws = (gl.expand_dims(w[0], 0),)
    for p in gl.static_range(1, P):
        xs = xs + (gl.expand_dims(xs1[p], 1),)
        ws = ws + (gl.expand_dims(w[p], 0),)
    if P == 2:
        return gl.inline_asm_elementwise(_DOT2, "=f" + ",r" * 4, ws + xs, dtype=gl.float32, is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(_DOT4, "=f" + ",r" * 8, ws + xs, dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _mma(w, xs, a0, a1, P: gl.constexpr):
    if P == 2:
        return gl.inline_asm_elementwise(_MMA2, "=f,=f" + ",r" * 4 + ",f,f", w + xs + (a0, a1),
                                         dtype=(gl.float32, gl.float32), is_pure=True, pack=1)
    else:
        return gl.inline_asm_elementwise(_MMA4, "=f,=f" + ",r" * 8 + ",f,f", w + xs + (a0, a1),
                                         dtype=(gl.float32, gl.float32), is_pure=True, pack=1)


@gluon.jit
def _rstd(X16, B, D: gl.constexpr, eps, BB: gl.constexpr, num_warps: gl.constexpr):
    """1/rms per token [BB] (x is 4 KB/token, L2-resident; every task recomputes it)."""
    LR: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, num_warps], [1, 0])
    RCH: gl.constexpr = 256 * num_warps
    br = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LR)), 1)
    ss = gl.zeros([BB, RCH], gl.float32, layout=LR)
    for k0 in gl.static_range(0, D, RCH):
        k = gl.expand_dims(k0 + gl.arange(0, RCH, layout=gl.SliceLayout(0, LR)), 0)
        xv = gl.load(X16 + br * D + k, mask=(br < B) & (k < D), other=0.0).to(gl.float32)
        ss += xv * xv
    return gl.rsqrt(gl.sum(ss, axis=1) / D + eps)


# ----------------------------------------------------------------------------- GEMV tile (CUDA cores)
@gluon.jit
def _tile(X32, xs_b, X_CG: gl.constexpr, NW32, X16N, eps, W, SZ, W2, SZ2, row0, n0,
          K: gl.constexpr, B, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
          R: gl.constexpr, V: gl.constexpr, TR: gl.constexpr, TC: gl.constexpr, GATED: gl.constexpr,
          NORM: gl.constexpr, num_warps: gl.constexpr, PRE: gl.constexpr = 1,
          WP=None, WT=0, ERR=None, MAX_SPIN: gl.constexpr = 0):
    """[BB, BN] fp32 = (SwiGLU of) W[row0 + n0 + i, :] . x'[b, :] over the full K. PRE = 1: all weight loads
    of the task issued first (K is small: 2048 / 512); PRE = 0: plain K loop (fewer registers, more CTAs
    resident). x' = XNORM(x, g, rstd) if NORM.
    Returns (y, bi, ni) with bi / ni index tensors (ni tile-local + n0) in the result layout."""
    L3: gl.constexpr = gl.BlockedLayout([1, R, V], [1, TR, TC], [1, num_warps, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(0, L3)
    LX: gl.constexpr = gl.SliceLayout(1, L3)
    LY: gl.constexpr = gl.SliceLayout(2, L3)
    BN: gl.constexpr = R * TR * num_warps
    CW: gl.constexpr = V * TC
    WORDS: gl.constexpr = K // (2 * P)
    KT: gl.constexpr = WORDS // CW
    BW: gl.constexpr = 16
    nn = gl.expand_dims(row0 + n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, LW)), 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LW)), 0)
    j_x = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, LX)), 0)
    bb = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LX)), 1)
    xk = (j_x // BW) * (BW * P) + j_x % BW
    xp = X32 + bb * xs_b + xk
    gp = NW32 + xk
    xm = bb < B
    wp = W + nn * WORDS + j_w
    wp2 = W2 + nn * WORDS + j_w
    if FMT == 2:
        sp = SZ + nn * (K // GROUP) + (j_w * (2 * P)) // GROUP
        sp2 = SZ2 + nn * (K // GROUP) + (j_w * (2 * P)) // GROUP
    if PRE:
        raws = ()
        raws2 = ()
        szs = ()
        szs2 = ()
        for t in gl.static_range(KT):
            raws = raws + (gl.load(wp + t * CW, cache_modifier=".cg"),)
            if GATED:
                raws2 = raws2 + (gl.load(wp2 + t * CW, cache_modifier=".cg"),)
        for t in gl.static_range(KT):
            if FMT == 2:
                szs = szs + (gl.load(sp + t * ((CW * 2 * P) // GROUP)),)
                if GATED:
                    szs2 = szs2 + (gl.load(sp2 + t * ((CW * 2 * P) // GROUP)),)
            else:
                szs = szs + (raws[t],)
                szs2 = szs2 + (raws[t],)
        if WP is not None:  # dependency wait AFTER the weight loads are in flight (F1)
            _spin(WP, WT, ERR, MAX_SPIN)
        r2_rstd = gl.zeros([BB, 1], gl.int32, layout=LX)
        if NORM:  # x is L2-resident: its round trip overlaps the weights' DRAM latency
            r2_rstd = gl.expand_dims(_half2(gl.convert_layout(_rstd(X16N, B, K, eps, BB, num_warps),
                                                              gl.SliceLayout(1, LX))), 1)
        acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
        acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
        for t in gl.static_range(KT):
            xs = ()
            for p in gl.static_range(P):
                o = t * (CW * P) + p * BW
                if X_CG:
                    x = gl.load(xp + o, mask=xm, other=0, cache_modifier=".cg")
                else:
                    x = gl.load(xp + o, mask=xm, other=0)
                if NORM:
                    g = gl.load(gp + o)
                    x = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, r2_rstd], dtype=gl.int32,
                                                  is_pure=True, pack=1)
                xs = xs + (x,)
            sz = szs[t]
            sz2 = szs[t]
            if GATED:
                sz2 = szs2[t]
            acc += _dot(_dequant(raws[t], sz, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(raws2[t], sz2, FMT), xs, P)
    else:
        if WP is not None:
            _spin(WP, WT, ERR, MAX_SPIN)
        r2_rstd = gl.zeros([BB, 1], gl.int32, layout=LX)
        if NORM:
            r2_rstd = gl.expand_dims(_half2(gl.convert_layout(_rstd(X16N, B, K, eps, BB, num_warps),
                                                              gl.SliceLayout(1, LX))), 1)
        acc = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
        acc2 = gl.zeros([BB, BN, CW], gl.float32, layout=L3)
        for t in range(KT):
            w1 = gl.load(wp + t * CW, cache_modifier=".cg")
            w2 = w1
            if GATED:
                w2 = gl.load(wp2 + t * CW, cache_modifier=".cg")
            sz = w1
            sz2 = w1
            if FMT == 2:
                sz = gl.load(sp + t * ((CW * 2 * P) // GROUP))
                if GATED:
                    sz2 = gl.load(sp2 + t * ((CW * 2 * P) // GROUP))
            xs = ()
            for p in gl.static_range(P):
                o = t * (CW * P) + p * BW
                if X_CG:
                    x = gl.load(xp + o, mask=xm, other=0, cache_modifier=".cg")
                else:
                    x = gl.load(xp + o, mask=xm, other=0)
                if NORM:
                    g = gl.load(gp + o)
                    x = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, r2_rstd], dtype=gl.int32,
                                                  is_pure=True, pack=1)
                xs = xs + (x,)
            acc += _dot(_dequant(w1, sz, FMT), xs, P)
            if GATED:
                acc2 += _dot(_dequant(w2, sz2, FMT), xs, P)
    y = gl.sum(acc, axis=2)
    y2 = gl.sum(acc2, axis=2)
    ni = gl.expand_dims(n0 + gl.arange(0, BN, layout=gl.SliceLayout(0, LY)), 0)
    bi = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LY)), 1)
    if FMT == 1:
        y = y * gl.load(SZ + row0 + ni).to(gl.float32)
        if GATED:
            y2 = y2 * gl.load(SZ2 + row0 + ni).to(gl.float32)
    if GATED:
        y = y * (y2 / (1.0 + gl.exp(-y2)))
    return y, bi, ni


# ----------------------------------------------------------------------------- GEMV tile (tensor cores)
@gluon.jit
def _tile_mma(X32, xs_b, X_CG: gl.constexpr, NW32, X16N, eps, W, SZ, W2, SZ2, row0, n0,
              K: gl.constexpr, B, FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
              R: gl.constexpr, V: gl.constexpr, GATED: gl.constexpr, NORM: gl.constexpr,
              num_warps: gl.constexpr, WP=None, WT=0, ERR=None, MAX_SPIN: gl.constexpr = 0):
    """Tensor-core variant of _tile for n = 2..8 tokens (gemv.gemv_mma_kernel's register mapping:
    lanes 8 rows x 4 words; the dequantized words are the mma B fragment as loaded; A = 8 token rows).
    rrow: [BN, 1] f16x2 rstd of the token row this lane feeds (NORM). Returns (y, bi, ni) like _tile."""
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [num_warps, 1], [1, 0])
    BN: gl.constexpr = R * 8 * num_warps
    CW: gl.constexpr = V * 4
    WORDS: gl.constexpr = K // (2 * P)
    KT: gl.constexpr = WORDS // CW
    BW: gl.constexpr = 16
    i = gl.arange(0, BN, layout=gl.SliceLayout(1, L))
    nn = gl.expand_dims(row0 + n0 + i, 1)
    gb = gl.expand_dims((i // R) % 8, 1)
    j_w = gl.expand_dims(gl.arange(0, CW, layout=gl.SliceLayout(0, L)), 0)
    xk = (j_w // BW) * (BW * P) + j_w % BW
    xp = X32 + gb * xs_b + xk
    gp = NW32 + xk
    xm = gb < B
    wp = W + nn * WORDS + j_w
    wp2 = W2 + nn * WORDS + j_w
    if FMT == 2:
        sp = SZ + nn * (K // GROUP) + (j_w * (2 * P)) // GROUP
        sp2 = SZ2 + nn * (K // GROUP) + (j_w * (2 * P)) // GROUP
    raws = ()
    raws2 = ()
    szs = ()
    szs2 = ()
    for t in gl.static_range(KT):
        raws = raws + (gl.load(wp + t * CW, cache_modifier=".cg"),)
        if GATED:
            raws2 = raws2 + (gl.load(wp2 + t * CW, cache_modifier=".cg"),)
    for t in gl.static_range(KT):
        if FMT == 2:
            szs = szs + (gl.load(sp + t * ((CW * 2 * P) // GROUP)),)
            if GATED:
                szs2 = szs2 + (gl.load(sp2 + t * ((CW * 2 * P) // GROUP)),)
        else:
            szs = szs + (raws[t],)
            szs2 = szs2 + (raws[t],)
    if WP is not None:  # dependency wait AFTER the weight loads are in flight (F1)
        _spin(WP, WT, ERR, MAX_SPIN)
    rrow = gl.zeros([BN, 1], gl.int32, layout=L)
    if NORM:
        rrow = _rstd_rows(X16N, B, K, eps, BB, R, V, num_warps)
    a0 = gl.zeros([BN, CW], gl.float32, layout=L)
    a1 = gl.zeros([BN, CW], gl.float32, layout=L)
    g0 = gl.zeros([BN, CW], gl.float32, layout=L)
    g1 = gl.zeros([BN, CW], gl.float32, layout=L)
    for t in gl.static_range(KT):
        xs = ()
        for p in gl.static_range(P):
            o = t * (CW * P) + p * BW
            if X_CG:
                x = gl.load(xp + o, mask=xm, other=0, cache_modifier=".cg")
            else:
                x = gl.load(xp + o, mask=xm, other=0)
            if NORM:
                g = gl.load(gp + o)
                x = gl.inline_asm_elementwise(_XNORM, "=r,r,r,r", [x, g, rrow], dtype=gl.int32,
                                              is_pure=True, pack=1)
            xs = xs + (x,)
        sz = szs[t]
        sz2 = szs[t]
        if GATED:
            sz2 = szs2[t]
        a0, a1 = _mma(_dequant(raws[t], sz, FMT), xs, a0, a1, P)
        if GATED:
            g0, g1 = _mma(_dequant(raws2[t], sz2, FMT), xs, g0, g1, P)
    y = gl.join(gl.sum(gl.reshape(a0, [BN, 4, V]), axis=2), gl.sum(gl.reshape(a1, [BN, 4, V]), axis=2))
    yg = gl.join(gl.sum(gl.reshape(g0, [BN, 4, V]), axis=2), gl.sum(gl.reshape(g1, [BN, 4, V]), axis=2))
    LO: gl.constexpr = y.type.layout
    ii = gl.arange(0, BN, layout=gl.SliceLayout(1, gl.SliceLayout(2, LO)))
    tt = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(2, LO)))
    cc = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(1, LO)))
    i3 = gl.expand_dims(gl.expand_dims(ii, 1), 2)
    t3 = gl.expand_dims(gl.expand_dims(tt, 0), 2)
    c3 = gl.expand_dims(gl.expand_dims(cc, 0), 1)
    bi = (i3 // R) % 8
    ni = n0 + (i3 % R) + R * (2 * t3 + c3) + (i3 // (8 * R)) * (8 * R)
    if FMT == 1:
        y = y * gl.load(SZ + row0 + ni).to(gl.float32)
        if GATED:
            yg = yg * gl.load(SZ2 + row0 + ni).to(gl.float32)
    if GATED:
        y = y * (yg / (1.0 + gl.exp(-yg)))
    return y, bi, ni


@gluon.jit
def _rstd_rows(X16, B, D: gl.constexpr, eps, BB: gl.constexpr, R: gl.constexpr, V: gl.constexpr,
               num_warps: gl.constexpr):
    """[BN, 1] f16x2 rstd of token (i // R) % 8 for the mma lane layout (one-hot gather, BB <= 8)."""
    L: gl.constexpr = gl.BlockedLayout([R, V], [8, 4], [num_warps, 1], [1, 0])
    BN: gl.constexpr = R * 8 * num_warps
    LQ: gl.constexpr = gl.BlockedLayout([1, BB], [32, 1], [num_warps, 1], [1, 0])
    rstd = gl.convert_layout(_rstd(X16, B, D, eps, BB, num_warps), gl.SliceLayout(0, LQ))
    iq = gl.arange(0, BN, layout=gl.SliceLayout(1, LQ))
    bq = gl.arange(0, BB, layout=gl.SliceLayout(0, LQ))
    hit = gl.expand_dims((iq // R) % 8, 1) == gl.expand_dims(bq, 0)
    rrow = gl.sum(gl.where(hit, gl.expand_dims(rstd, 0), 0.0), axis=1)
    return gl.expand_dims(_half2(gl.convert_layout(rrow, gl.SliceLayout(1, L))), 1)


# ----------------------------------------------------------------------------- router + top-k
@gluon.jit
def _router_task(r, X16, GF, WR, LG, B, eps, E: gl.constexpr, D: gl.constexpr, LGS: gl.constexpr,
                 BB: gl.constexpr, RR: gl.constexpr, num_warps: gl.constexpr, XN=None):
    """fp32 logits of router rows r*RBN .. (rows 0..E-1 routing, row E shared-expert gate), bf16 weights,
    x' = h * rstd * (1 + w) in fp32 (HF order). Threads split K (KPT contiguous elements each, all weight
    loads issued first), one CTA-wide reduction per row at the end."""
    KPT: gl.constexpr = min(8 // BB if BB < 8 else 1, D // (32 * num_warps))
    L2: gl.constexpr = gl.BlockedLayout([1, KPT], [1, 32], [1, num_warps], [1, 0])
    LK: gl.constexpr = gl.SliceLayout(0, L2)
    LB: gl.constexpr = gl.SliceLayout(1, L2)
    RBN: gl.constexpr = RR * num_warps
    KC: gl.constexpr = KPT * 32 * num_warps
    NKC: gl.constexpr = D // KC
    k = gl.arange(0, KC, layout=LK)
    ws = ()
    for i in gl.static_range(RBN):
        row = gl.minimum(r * RBN + i, E)
        for c in gl.static_range(NKC):
            ws = ws + (gl.load(WR + row * D + c * KC + k, cache_modifier=".cg"),)
    bv = gl.arange(0, BB, layout=LB)
    bx = gl.expand_dims(bv, 1)
    kk = gl.expand_dims(k, 0)
    xm = (bx < B) & (kk < KC)
    ss = gl.zeros([BB, KC], gl.float32, layout=L2)
    for c in gl.static_range(NKC):
        xv = gl.load(X16 + bx * D + c * KC + kk, mask=xm, other=0.0).to(gl.float32)
        ss += xv * xv
    rstd = gl.expand_dims(gl.rsqrt(gl.sum(ss, axis=1) / D + eps), 1)
    accs = ()
    for i in gl.static_range(RBN):
        accs = accs + (gl.zeros([BB, KC], gl.float32, layout=L2),)
    for c in gl.static_range(NKC):
        xv = gl.load(X16 + bx * D + c * KC + kk, mask=xm, other=0.0).to(gl.float32)
        g = gl.expand_dims(gl.load(GF + c * KC + k), 0)
        xn = (xv * rstd) * g
        if XN is not None:
            if r == 0:  # the normalized expert input x' (fp16), written once for all routed tiles
                gl.store(XN + bx * D + c * KC + kk, xn.to(gl.float16), mask=xm)
        na = ()
        for i in gl.static_range(RBN):
            na = na + (accs[i] + xn * gl.expand_dims(ws[i * NKC + c].to(gl.float32), 0),)
        accs = na
    for i in gl.static_range(RBN):
        row = r * RBN + i
        gl.store(LG + bv * LGS + row, gl.sum(accs[i], axis=1), mask=(bv < BB) & (row <= E))


@gluon.jit
def _topk_task(LG, IDS_O, WTS_O, SGV, B, S, E: gl.constexpr, LGS: gl.constexpr, BB: gl.constexpr,
               EP: gl.constexpr, TOPK: gl.constexpr, num_warps: gl.constexpr):
    """Per token: top-k over the fp32 logits (exact int64 key: monotone fp32 bits << 32 | (EP-1-e), ties ->
    lowest e), gates = softmax over the selected (= softmax + renormalise, Qwen3.5/3.6), union of the
    tokens' experts -> slots 1.. (ascending id), slot 0 = shared; shared gate sigmoid(logit[E])."""
    # warps along the token dim: each token's k max-reductions stay inside one warp (no smem/bar.sync)
    LT: gl.constexpr = gl.BlockedLayout([1, EP // 32], [1, 32], [num_warps, 1], [1, 0])
    b = gl.expand_dims(gl.arange(0, BB, layout=gl.SliceLayout(1, LT)), 1)
    e = gl.expand_dims(gl.arange(0, EP, layout=gl.SliceLayout(0, LT)), 0)
    valid = (b < B) & (e < E)
    lg = gl.load(LG + b * LGS + e, mask=valid, other=0.0, cache_modifier=".cg")
    bits = lg.to(gl.int32, bitcast=True)
    o = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    NEG: gl.constexpr = -9223372036854775807 - 1
    key = gl.where(valid, (o.to(gl.int64) << 32) | (EP - 1 - e).to(gl.int64), NEG)
    sel = e < 0
    for _ in gl.static_range(TOPK):
        km = gl.expand_dims(gl.max(key, axis=1), 1)
        hit = (key == km) & valid
        sel = sel | hit
        key = gl.where(hit, NEG, key)
    mx = gl.expand_dims(gl.max(gl.where(sel, lg, -float("inf")), axis=1), 1)
    p = gl.where(sel, gl.exp(lg - mx), 0.0)
    g = p / gl.maximum(gl.expand_dims(gl.sum(p, axis=1), 1), 1e-30)
    L1: gl.constexpr = gl.BlockedLayout([EP // (32 * num_warps)], [32], [num_warps], [0])
    used2 = gl.max(sel.to(gl.int32), axis=0)
    used = gl.convert_layout(used2, L1)
    pos = gl.associative_scan(used, 0, _add)  # 1-based slot
    ev = gl.arange(0, EP, layout=L1)
    m = (used > 0) & (pos < S)
    gl.store(IDS_O + pos, ev, mask=m)
    pos2 = gl.expand_dims(gl.convert_layout(pos, gl.SliceLayout(0, LT)), 0)
    m2 = gl.expand_dims((used2 > 0), 0) & (pos2 < S) & (b < BB)
    gl.store(WTS_O + pos2 * BB + b, g, mask=m2)
    nused = gl.sum(used, axis=0)
    gl.store(IDS_O + 1 + nused + ev, gl.full([EP], -1, gl.int32, layout=L1), mask=(1 + nused + ev) < S)
    gl.store(IDS_O + ev, gl.full([EP], E, gl.int32, layout=L1), mask=ev == 0)
    LB: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
    bv = gl.arange(0, BB, layout=LB)
    sl = gl.load(LG + bv * LGS + E, mask=bv < B, other=0.0, cache_modifier=".cg")
    gl.store(SGV + bv, 1.0 / (1.0 + gl.exp(-sl)), mask=bv < BB)
    return nused


# ----------------------------------------------------------------------------- the kernel
@gluon.jit
def moe_fused_kernel(X16, X32, NW32, GF, WR, LG, IDS, WTS, SGV, IDS_N, WTS_N,
                     WG, SG, WU, SU, WD, SD, H16, H32, PART, OUT, XN, XN32, CNT, ERR,
                     eps, B: gl.constexpr, S: gl.constexpr, NR: gl.constexpr, NU: gl.constexpr,
                     ND: gl.constexpr, G: gl.constexpr,
                     E: gl.constexpr, F: gl.constexpr, D: gl.constexpr, TOPK: gl.constexpr,
                     FMT: gl.constexpr, P: gl.constexpr, GROUP: gl.constexpr, BB: gl.constexpr,
                     EP: gl.constexpr, LGS: gl.constexpr, SP: gl.constexpr, RR: gl.constexpr,
                     UR: gl.constexpr, UV: gl.constexpr, UTR: gl.constexpr, UTC: gl.constexpr,
                     DR: gl.constexpr, DV: gl.constexpr, DTR: gl.constexpr, DTC: gl.constexpr,
                     UMMA: gl.constexpr, DMMA: gl.constexpr, UPRE: gl.constexpr, DPRE: gl.constexpr,
                     PREGATE: gl.constexpr, PHASES: gl.constexpr, XCG: gl.constexpr, PF2: gl.constexpr, F1U: gl.constexpr, F1D: gl.constexpr, ORD: gl.constexpr,
                     MAX_SPIN: gl.constexpr, TRB, TRACE: gl.constexpr, NFL: gl.constexpr, num_warps: gl.constexpr):
    # CNT int64, one 128-B line (16 x int64) each: 0 ticket, 1 router arrivals, 4.. routing-flag copies,
    # then h[s] arrivals, column-tile arrivals, x'-ready copies. Counters are never reset: every launch consumes exactly
    # PER = total + G tickets, so gen = ticket // PER numbers the launch and every wait targets gen-relative
    # values (no "last CTA resets" step). int64: no overflow in practice.
    if UMMA:
        UBN: gl.constexpr = UR * 8 * num_warps
    else:
        UBN: gl.constexpr = UR * UTR * num_warps
    if DMMA:
        DBN: gl.constexpr = DR * 8 * num_warps
    else:
        DBN: gl.constexpr = DR * DTR * num_warps
    a1 = NR + NU
    a2 = a1 + ND
    a3 = a2 + (S - 1) * NU
    total = a3 + (S - 1) * ND
    PER = total + G
    HC = CNT + 16 * (4 + NFL)
    DC = CNT + 16 * (4 + NFL + SP)
    XF = CNT + 16 * (4 + NFL + SP + ND)
    tk = gl.atomic_add(CNT, 1, sem="relaxed", scope="gpu")
    gen = tk // PER
    t = (tk - gen * PER).to(gl.int32)
    while t < total:
        tr0 = gl.to_tensor(0).to(gl.int64)
        if TRACE:
            tr0 = _gtime()
        tr1 = tr0
        FL = CNT + 16 * 4 + 16 * (t % NFL)  # this task's copy of the routing flag
        # next ticket now (its round trip overlaps this task; each CTA still ends on exactly one ticket >= total,
        # so PER is unchanged). Deadlock-free: a held, unstarted ticket belongs to a CTA running a lower one.
        tkn = gl.atomic_add(CNT, 1, sem="relaxed", scope="gpu")
        tn = (tkn - gen * PER).to(gl.int32)
        if PF2 & (ORD == 0):  # L2 prefetch of the next task's weight slab if it is a routed task whose expert id is known
            if (tn >= a2) & (tn < total):
                known = True
                if not PREGATE:
                    known = gl.load(CNT + 16 * 4 + 16 * (tn % NFL), volatile=True) >= gen + 1
                if known:
                    if tn < a3:
                        sq = 1 + (tn - a2) // NU
                        en = gl.load(IDS + sq, volatile=True)
                        if en >= 0:
                            r0 = en * F + (tn - a2 - (sq - 1) * NU) * UBN
                            _l2_prefetch(WU, r0, UBN, D // (2 * P), num_warps)
                            _l2_prefetch(WG, r0, UBN, D // (2 * P), num_warps)
                    else:
                        sq = 1 + (tn - a3) // ND
                        en = gl.load(IDS + sq, volatile=True)
                        if en >= 0:
                            _l2_prefetch(WD, en * D + (tn - a3 - (sq - 1) * ND) * DBN, DBN, F // (2 * P), num_warps)
        is_sig = t < 0
        s2 = t * 0
        u2 = t * 0
        if ORD == 2:  # [router][shared up][routed region compacted by the actual union][shared down] (F3/F4)
            R0 = NR + NU
            RS = (S - 1) * (NU + ND)
            is_up = (t >= NR) & (t < R0)
            is_dn = t >= R0 + RS
            s2 = gl.where(is_dn, 0, s2)
            u2 = gl.where(is_dn, t - R0 - RS, gl.where(is_up, t - NR, u2))
            if (t >= R0) & (t < R0 + RS):
                if not PREGATE:
                    _spin(FL, gen + 1, ERR, MAX_SPIN)
                nus = gl.load(IDS + S, volatile=True)   # union size, written by the top-k that produced IDS
                q = t - R0
                if q < nus * NU:
                    is_up = t >= 0
                    s2 = 1 + q // NU
                    u2 = q - (s2 - 1) * NU
                elif q < nus * (NU + ND):
                    is_dn = t >= 0
                    q2 = q - nus * NU
                    s2 = 1 + q2 // ND
                    u2 = q2 - (s2 - 1) * ND
                elif q < nus * (NU + ND) + (S - 1 - nus) * NU:  # keep unused slots' h-counters generation-aligned
                    is_sig = t >= 0
                    s2 = 1 + nus + (q - nus * (NU + ND)) // NU
        elif ORD == 1:  # [router][up: slot-major, shared first][down: slot-major, shared first] (F4)
            is_up = (t >= NR) & (t < NR + S * NU)
            is_dn = t >= NR + S * NU
        else:         # [router][shared up][shared down][routed up][routed down]
            is_up = ((t >= NR) & (t < a1)) | ((t >= a2) & (t < a3))
            is_dn = ((t >= a1) & (t < a2)) | (t >= a3)
        if t < NR:  # ------------------------------------------------ router (+ top-k by the last one)
            if (PHASES & 1) != 0:
                _router_task(t, X16, GF, WR, LG, B, eps, E, D, LGS, BB, RR, num_warps, XN)
            if t == 0:  # x' ready: NFL copies (spread the pollers over L2 slices)
                if PREGATE:
                    if ORD == 2:  # this layer's union is known at launch: pre-arrive its empty slots before XF
                        nu0 = gl.load(IDS + S, volatile=True)
                        if nu0 < S - 1:
                            LD0: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
                            for c0 in range(0, ND, 32 * num_warps):
                                ci0 = c0 + gl.arange(0, 32 * num_warps, layout=LD0)
                                gl.atomic_add(DC + 16 * ci0, gl.full([32 * num_warps], 0, gl.int64, layout=LD0)
                                              + (S - 1 - nu0), mask=ci0 < ND, sem="relaxed", scope="gpu")
                gl.thread_barrier()
                LX1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
                xi = gl.arange(0, NFL, layout=LX1)
                gl.atomic_xchg(XF + 16 * xi, gl.full([NFL], 0, gl.int64, layout=LX1) + (gen + 1),
                               sem="release", scope="gpu")
            gl.thread_barrier()
            arrived = gl.atomic_add(CNT + 16, 1, sem="acq_rel", scope="gpu")
            if (arrived + 1) % NR == 0:
                if TRACE:
                    tr1 = _gtime()
                nu = S - 1
                if (PHASES & 1) != 0:
                    nu = _topk_task(LG, IDS_N, WTS_N, SGV, B, S, E, LGS, BB, EP, TOPK, num_warps)
                gl.store(IDS_N + S, nu)
                if not PREGATE:  # pre-arrive the S-1-nused empty slots on every column-tile counter
                    if nu < S - 1:
                        LD1: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
                        for c0 in range(0, ND, 32 * num_warps):
                            ci = c0 + gl.arange(0, 32 * num_warps, layout=LD1)
                            gl.atomic_add(DC + 16 * ci, gl.full([32 * num_warps], 0, gl.int64, layout=LD1) + (S - 1 - nu),
                                          mask=ci < ND, sem="relaxed", scope="gpu")
                gl.thread_barrier()
                LF: gl.constexpr = gl.BlockedLayout([1], [32], [num_warps], [0])
                fi = gl.arange(0, NFL, layout=LF)
                gl.atomic_xchg(CNT + 16 * 4 + 16 * fi, gl.full([NFL], 0, gl.int64, layout=LF) + (gen + 1),
                               sem="release", scope="gpu")
                if TRACE:
                    gl.store(TRB + 4 * total, tr1)
                    gl.store(TRB + 4 * total + 1, _gtime())
        if is_sig:  # unused slot: keep its h-counter on the generation schedule (nobody waits on it)
            _signal(HC + 16 * s2, num_warps)
        if is_up:  # ------------------------------------------------ gate/up + SwiGLU of slot s, row tile u
            if ORD == 2:
                s = s2
                u = u2
            elif ORD == 1:
                s = (t - NR) // NU
                u = (t - NR) - s * NU
            else:
                sh = (t < a1).to(gl.int32)
                q = t - a2
                s = (1 - sh) * (1 + q // NU)
                u = sh * (t - NR) + (1 - sh) * (q - (s - 1) * NU)
            if s > 0:
                if ORD == 2:
                    if PREGATE:
                        if not F1U:
                            _spin(XF + 16 * (t % NFL), gen + 1, ERR, MAX_SPIN)
                elif not PREGATE:
                    _spin(FL, gen + 1, ERR, MAX_SPIN)        # routing done (implies x' written)
                elif not F1U:
                    _spin(XF + 16 * (t % NFL), gen + 1, ERR, MAX_SPIN)
            XWP = None  # pregate + F1U: x'-ready wait issued inside the tile, after the weight loads (F1)
            if F1U:
                XWP = XF + 16 * (t % NFL)
            eid = gl.load(IDS + s, volatile=True)  # slot 0 always holds E (shared expert)
            if TRACE:
                tr1 = _gtime()
            if (eid >= 0) & ((PHASES & 2) != 0):
                if s == 0:  # shared expert: no wait, RMSNorm inline
                    if UMMA:
                        y, bi, ni = _tile_mma(X32, D // 2, False, NW32, X16, eps, WU, SU, WG, SG, eid * F, u * UBN,
                                              D, B, FMT, P, GROUP, BB, UR, UV, True, True, num_warps)
                    else:
                        y, bi, ni = _tile(X32, D // 2, False, NW32, X16, eps, WU, SU, WG, SG, eid * F, u * UBN, D, B,
                                          FMT, P, GROUP, BB, UR, UV, UTR, UTC, True, True, num_warps, UPRE)
                    gl.store(H16 + (s * BB + bi) * F + ni, y.to(gl.float16), mask=(bi < BB) & (ni < F))
                else:       # routed: x' from the router
                    if UMMA:
                        if PREGATE:
                            y, bi, ni = _tile_mma(XN32, D // 2, XCG, NW32, X16, eps, WU, SU, WG, SG, eid * F,
                                                  u * UBN, D, B, FMT, P, GROUP, BB, UR, UV, True, False, num_warps,
                                                  XWP, gen + 1, ERR, MAX_SPIN)
                        else:
                            y, bi, ni = _tile_mma(XN32, D // 2, XCG, NW32, X16, eps, WU, SU, WG, SG, eid * F,
                                                  u * UBN, D, B, FMT, P, GROUP, BB, UR, UV, True, False, num_warps)
                    else:
                        if PREGATE:
                            y, bi, ni = _tile(XN32, D // 2, XCG, NW32, X16, eps, WU, SU, WG, SG, eid * F, u * UBN, D,
                                              B, FMT, P, GROUP, BB, UR, UV, UTR, UTC, True, False, num_warps, UPRE,
                                              XWP, gen + 1, ERR, MAX_SPIN)
                        else:
                            y, bi, ni = _tile(XN32, D // 2, XCG, NW32, X16, eps, WU, SU, WG, SG, eid * F, u * UBN, D,
                                              B, FMT, P, GROUP, BB, UR, UV, UTR, UTC, True, False, num_warps, UPRE)
                    gl.store(H16 + (s * BB + bi) * F + ni, y.to(gl.float16), mask=(bi < BB) & (ni < F))
            _signal(HC + 16 * s, num_warps)
        if is_dn:  # ------------------------------------------------ down of slot s, column tile c (+ combine)
            if ORD == 2:
                s = s2
                c = u2
                if s == 0:  # shared down (last region): its arrival must follow the empty-slot pre-arrival
                    if PREGATE:
                        _spin(XF + 16 * (t % NFL), gen + 1, ERR, MAX_SPIN)
                    else:
                        _spin(FL, gen + 1, ERR, MAX_SPIN)
            elif ORD == 1:
                s = (t - NR - S * NU) // ND
                c = (t - NR - S * NU) - s * ND
            else:
                sh = (t < a2).to(gl.int32)
                q = t - a3
                s = (1 - sh) * (1 + q // ND)
                c = sh * (t - a1) + (1 - sh) * (q - (s - 1) * ND)
            if ORD != 2:
                if not PREGATE:
                    if s > 0:
                        _spin(FL, gen + 1, ERR, MAX_SPIN)
            eid = gl.load(IDS + s, volatile=True)
            if eid >= 0:
                if TRACE:
                    tr1 = _gtime()
                if F1D:
                    if (PHASES & 4) == 0:
                        _spin(HC + 16 * s, (gen + 1) * NU, ERR, MAX_SPIN)
                else:
                    _spin(HC + 16 * s, (gen + 1) * NU, ERR, MAX_SPIN)
                if (PHASES & 4) != 0:  # F1D: h[s]-complete wait inside the tile, after its weight loads are issued
                    HW = None
                    if F1D:
                        HW = HC + 16 * s
                    if DMMA:
                        y, bi, ni = _tile_mma(H32 + s * (BB * (F // 2)), F // 2, XCG, H32, X16, eps, WD, SD, WD, SD,
                                              eid * D, c * DBN, F, B, FMT, P, GROUP, BB, DR, DV, False, False,
                                              num_warps, HW, (gen + 1) * NU, ERR, MAX_SPIN)
                    else:
                        y, bi, ni = _tile(H32 + s * (BB * (F // 2)), F // 2, XCG, H32, X16, eps, WD, SD, WD, SD,
                                          eid * D, c * DBN, F, B, FMT, P, GROUP, BB, DR, DV, DTR, DTC, False, False,
                                          num_warps, DPRE, HW, (gen + 1) * NU, ERR, MAX_SPIN)
                    wt = gl.load(WTS + s * BB + bi, mask=bi < BB, other=0.0, volatile=True)
                    y = gl.where(s > 0, y * wt, y)
                    gl.store(PART + (s * BB + bi) * D + ni, y, mask=(bi < BB) & (ni < D))
            gl.thread_barrier()
            arrived = gl.to_tensor(1).to(gl.int64)
            if PREGATE:
                arrived = gl.atomic_add(DC + 16 * c, 1, sem="acq_rel", scope="gpu")
            else:
                if eid >= 0:  # (empty slots were pre-arrived by the top-k CTA)
                    arrived = gl.atomic_add(DC + 16 * c, 1, sem="acq_rel", scope="gpu")
            if (arrived + 1) % S == 0:  # last slot of this column tile: deterministic reduction + residual
                _spin(FL, gen + 1, ERR, MAX_SPIN)  # the shared-expert gate comes from this launch's top-k
                LC: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, num_warps], [1, 0])
                NCH: gl.constexpr = 32 * num_warps
                sv = gl.arange(0, SP, layout=gl.SliceLayout(1, LC))
                ids = gl.load(IDS + sv, mask=sv < S, other=-1, volatile=True)
                sm = gl.expand_dims((ids >= 0) & (sv > 0), 1)
                for c0 in gl.static_range(0, DBN, NCH):
                    cc = c * DBN + c0 + gl.arange(0, NCH, layout=gl.SliceLayout(0, LC))
                    cm = (cc < (c + 1) * DBN) & (cc < D)
                    for b in gl.static_range(BB):
                        if b < B:
                            pr = gl.load(PART + (gl.expand_dims(sv, 1) * BB + b) * D + gl.expand_dims(cc, 0),
                                         mask=sm & gl.expand_dims(cm, 0), other=0.0, cache_modifier=".cg")
                            p0 = gl.load(PART + b * D + cc, mask=cm, other=0.0, cache_modifier=".cg")
                            sg = gl.load(SGV + b + 0 * cc, volatile=True)
                            res = gl.load(X16 + b * D + cc, mask=cm, other=0.0).to(gl.float32)
                            o = res + (sg * p0 + gl.sum(pr, axis=0))
                            gl.store(OUT + b * D + cc, o.to(gl.float16), mask=cm)
        if TRACE:
            gl.store(TRB + 4 * t, tr0)
            gl.store(TRB + 4 * t + 1, tr1)
            gl.store(TRB + 4 * t + 2, _gtime())
            gl.store(TRB + 4 * t + 3, _smid().to(gl.int64))
        t = tn


# ----------------------------------------------------------------------------- host side
def default_fused_config(fmt: str, B: int) -> dict:
    """Tile configs, best of the sweeps in scripts/bench_moe_fused.py / data/measurements/moe_fused/sweep_*.jsonl
    (Qwen3.6 shape). up = (R, V, TR, TC) of the gate/up tiles (K = d), down = same for the down tiles (K = f);
    *_mma: tensor-core tiles (R, V; lanes fixed 8 x 4). ctas: persistent grid size."""
    if B == 1:
        down = (2, 4, 8, 4)
        return dict(num_warps=2, up=(1, 4, 2, 16), down=down, RR=2, up_mma=False, down_mma=False, ctas=672)
    # n >= 2: the tensor-core tiles and the 2-warp CUDA-core tiles spill at BB = 2..4 (255 regs); the
    # 4-warp, RR = 1, loop-form (PRE = 0) CUDA-core config is the spill-free one (spill gate, F2)
    return dict(num_warps=4, up=(1, 4, 2, 16), down=(2, 4, 8, 4) if fmt == "int4" else (2, 4, 4, 8), RR=1,
                up_mma=False, down_mma=False, ctas=672, up_pre=0, down_pre=0)


def _i32(t):
    return t if t.dtype == torch.int32 else t.view(torch.int32)


def random_qweight(fmt: str, N: int, K: int, group: int = 128, device="cuda", seed: int = 0,
                   scale_jitter: bool = False) -> QWeight:
    """Kernel-valid QWeight with random codes (|w| ~ 0.02). scale_jitter: per-group random scales
    (and an asymmetric zero) so that tests exercise the scale indexing."""
    g = torch.Generator(device=device).manual_seed(seed)
    if fmt == "int8":
        q = torch.randint(-127, 128, (N, K), device=device, dtype=torch.int8, generator=g)
        s = torch.full((N,), 0.02 / 127, device=device, dtype=torch.float16)
        if scale_jitter:
            s = (s.float() * (0.5 + torch.rand(N, device=device, generator=g))).half()
        return QWeight("int8", N, K, q, scale=s)
    assert fmt == "int4"
    data = torch.randint(-2**31, 2**31 - 1, (N, K // 8), device=device, dtype=torch.int32, generator=g)
    s = torch.full((N, K // group), 0.04 / 15, device=device, dtype=torch.float16)
    z = torch.full_like(s, 8.0)
    if scale_jitter:
        s = (s.float() * (0.5 + torch.rand(N, K // group, device=device, generator=g))).half()
        z = torch.randint(6, 10, (N, K // group), device=device, generator=g).half()
    sz = torch.stack([s, (-(z.float() * s.float())).half()], -1).contiguous()
    return QWeight("int4", N, K, data, sz=sz, group=group, sym=not scale_jitter)


def random_moe_weights(E, f, d, fmt, device="cuda", seed=0, scale_jitter=False, router_scale=0.05):
    """Random weights in FusedMoE's layout: router bf16 [E+1, d] (row E = shared_expert_gate),
    stacked experts (expert E = shared), norm weight w (HF parameterisation: gain = 1 + w)."""
    g = torch.Generator(device=device).manual_seed(seed)
    n = E + 1
    return dict(router=(torch.randn(n, d, device=device, generator=g) * router_scale).bfloat16(),
                norm=(torch.randn(d, device=device, generator=g) * 0.1).bfloat16(),
                gate=random_qweight(fmt, n * f, d, device=device, seed=seed + 1, scale_jitter=scale_jitter),
                up=random_qweight(fmt, n * f, d, device=device, seed=seed + 2, scale_jitter=scale_jitter),
                down=random_qweight(fmt, n * d, f, device=device, seed=seed + 3, scale_jitter=scale_jitter))


class FusedMoE:
    """One Qwen3.5/3.6 MoE block decode step (post-attention RMSNorm + router + top-k + shared/routed experts
    + combine + residual) in ONE kernel launch. CUDA-graph capturable; buffers preallocated.

    step(h) -> out fp16 [B, d] = h + MoE(RMSNorm(h)).   h: fp16 [B, d] (the residual stream after attention).
    pregate=True: see module docstring; set `next_layer` (FusedMoE whose ids/wts this layer's router fills) and
    pass `router_next` = that layer's router rows 0..E-1 (row E of this layer's router stays its own).
    """

    def __init__(self, E, f, d, k, fmt, B, *, weights=None, device="cuda", seed=0, cfg=None,
                 pregate=False, max_spin=1 << 20, eps=1e-6, phases=7, allow_spills=False):
        assert B <= 4 and d % 256 == 0
        self.E, self.f, self.d, self.k, self.fmt, self.B = E, f, d, k, fmt, B
        self.BB = triton.next_power_of_2(B)
        self.w = weights if weights is not None else random_moe_weights(E, f, d, fmt, device, seed)
        self.cfg = dict(default_fused_config(fmt, B))
        if cfg:
            self.cfg.update(cfg)
        self.S = 1 + min(B * k, E)
        self.SP = triton.next_power_of_2(self.S)
        self.LGS = E + 1
        dev = device
        self.gf = (1.0 + self.w["norm"].float()).contiguous()          # fp32 gain (router, HF-exact)
        self.g16 = self.gf.half().contiguous()                          # fp16 gain (expert x')
        self.lg = torch.zeros(self.BB, self.LGS, device=dev, dtype=torch.float32)
        self.ids = torch.full((self.S + 1,), -1, device=dev, dtype=torch.int32)  # [S] = union size
        self.ids[0] = E  # slot 0 = shared expert (top-k rewrites it identically)
        self.ids[self.S] = 0
        self.wts = torch.zeros(self.S, self.BB, device=dev, dtype=torch.float32)
        self.sgv = torch.zeros(self.BB, device=dev, dtype=torch.float32)
        self.h = torch.zeros(self.S, self.BB, f, device=dev, dtype=torch.float16)
        self.part = torch.zeros(self.S, self.BB, d, device=dev, dtype=torch.float32)
        self.out = torch.zeros(B, d, device=dev, dtype=torch.float16)
        self.err = torch.zeros(1, device=dev, dtype=torch.int32)
        self.pregate, self.max_spin, self.eps, self.phases = pregate, max_spin, eps, phases
        self.next_layer = None
        self.n_regs = self.n_spills = None
        self.allow_spills = allow_spills
        self.trace = False
        self.trb = torch.zeros(4, device=dev, dtype=torch.int64)
        self.router_rows = self.w["router"]
        c = self.cfg
        nw = c["num_warps"]
        self.RBN = c["RR"] * nw
        self.NR = triton.cdiv(E + 1, self.RBN)
        UR = c["up"][0]
        DR = c["down"][0]
        self.UBN = UR * 8 * nw if c["up_mma"] else UR * c["up"][2] * nw
        self.DBN = DR * 8 * nw if c["down_mma"] else DR * c["down"][2] * nw
        assert f % self.UBN == 0 and d % self.DBN == 0, (self.UBN, self.DBN)
        self.NU = f // self.UBN
        self.ND = d // self.DBN
        self.nfl = 32  # routing-flag copies (one 128-B line each): spreads the pollers over L2 slices
        self.cnt = torch.zeros(16 * (4 + 2 * self.nfl + self.SP + self.ND), device=dev, dtype=torch.int64)
        self.xn = torch.zeros(self.BB, d, device=dev, dtype=torch.float16)
        P = EPW[fmt] // 2
        for role, K in (("up", d), ("down", f)):
            R, V, TR, TC = c[role]
            CW = V * 4 if c[f"{role}_mma"] else V * TC
            assert (K // (2 * P)) % CW == 0 and CW % 16 == 0 and (fmt != "int4" or (CW * 8) % 128 == 0), (role, c)

    def set_pregate(self, next_layer: "FusedMoE"):
        """This layer's router rows 0..E-1 := next layer's routing rows; its top-k fills next layer's ids/wts."""
        self.pregate = True
        self.next_layer = next_layer
        self.router_rows = torch.cat([next_layer.w["router"][:self.E], self.w["router"][self.E:]], 0).contiguous()

    def n_tasks(self):
        return self.NR + self.S * (self.NU + self.ND)

    def bytes(self, n_used: int | None = None) -> dict:
        """DRAM bytes of the step: router (bf16 (E+1) x d) + (union + shared) experts (weights + scales)."""
        if n_used is None:
            n_used = int((self.ids[1:self.S] >= 0).sum())
        per_row = lambda q: q.nbytes() / q.N  # noqa: E731
        e1 = self.f * (per_row(self.w["gate"]) + per_row(self.w["up"])) + self.d * per_row(self.w["down"])
        r = self.router_rows.numel() * 2
        return dict(router=r, expert=e1, total=r + (n_used + 1) * e1, n_used=n_used)

    def step(self, h):
        assert h.shape == (self.B, self.d) and h.dtype == torch.float16 and h.is_contiguous()
        c = self.cfg
        w = self.w
        sc = lambda q: q.scale if q.fmt == "int8" else _i32(q.sz)  # noqa: E731
        nxt = self.next_layer if self.pregate else self
        self.grid = min(self.n_tasks(), int(c.get("ctas", 84 * 8)))
        k = moe_fused_kernel[(self.grid,)](
            h, _i32(h), _i32(self.g16), self.gf, self.router_rows, self.lg, self.ids, self.wts, self.sgv,
            nxt.ids, nxt.wts,
            _i32(w["gate"].data), sc(w["gate"]), _i32(w["up"].data), sc(w["up"]), _i32(w["down"].data), sc(w["down"]),
            self.h, _i32(self.h), self.part, self.out, self.xn, _i32(self.xn), self.cnt, self.err,
            self.eps, B=self.B, S=self.S, NR=self.NR, NU=self.NU, ND=self.ND, G=self.grid,
            E=self.E, F=self.f, D=self.d, TOPK=self.k, FMT=FMT_ID[self.fmt], P=EPW[self.fmt] // 2,
            GROUP=w["gate"].group or 128, BB=self.BB, EP=max(triton.next_power_of_2(self.E), 32 * c["num_warps"]),
            LGS=self.LGS, SP=self.SP, RR=c["RR"],
            UR=c["up"][0], UV=c["up"][1], UTR=c["up"][2], UTC=c["up"][3],
            DR=c["down"][0], DV=c["down"][1], DTR=c["down"][2], DTC=c["down"][3],
            UMMA=bool(c["up_mma"]), DMMA=bool(c["down_mma"]), UPRE=int(c.get("up_pre", 1)), DPRE=int(c.get("down_pre", 1)),
            PREGATE=self.pregate, PHASES=self.phases, MAX_SPIN=self.max_spin, XCG=bool(c.get("xcg", 0)), PF2=bool(c.get("pf2", 0)), F1U=int(c.get("f1u", 0)), F1D=int(c.get("f1d", 0)), ORD=int(c.get("ord", 0)),
            TRB=self.trb, TRACE=self.trace, NFL=self.nfl,
            num_warps=c["num_warps"])
        if self.n_regs is None:  # spill gate (DeepGEMM-style): local-memory spills are refused
            self.n_regs, self.n_spills = k.n_regs, k.n_spills
            if k.n_spills and not self.allow_spills:
                raise RuntimeError(f"moe_fused: config spills ({k.n_regs} regs, {k.n_spills} spills): {c}")
        return self.out

    def enable_trace(self):
        """Per-task globaltimer stamps (start, ready, end, smid) + (topk start, flag set) in self.trb."""
        self.trace = True
        self.trb = torch.zeros(4 * self.n_tasks() + 4, device=self.out.device, dtype=torch.int64)

    def check(self):
        torch.cuda.synchronize()
        if int(self.err.item()):
            raise RuntimeError("moe_fused watchdog: a wait timed out")
        per = self.n_tasks() + self.grid
        if int(self.cnt[0]) % per:
            raise RuntimeError(f"moe_fused: ticket counter {int(self.cnt[0])} not a multiple of {per}")
