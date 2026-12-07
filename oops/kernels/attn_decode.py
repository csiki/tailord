"""Gated full-attention decode (Qwen3.5 style) for the RTX 3090 Ti (sm_86), batch 1..8.

One decode step = 2 kernels (both CUDA-graph safe: the context length is read from device memory,
the grid depends only on (B, NSPLIT)):

1. `_attn_split_kernel`, grid (NSPLIT, B * KVH). Flash-decoding: the cached tokens [0, pos) of one
   (batch, kv-head) are cut into NSPLIT contiguous chunks (multiples of BLOCK_N), one CTA each.
   Prologue (fused, recomputed per CTA from L2 — a few KB):
     * the G = QH/KVH query heads of this kv head are loaded from the q_proj output (per head
       [q | gate]), RMS-normalised (zero-centred weight 1 + w), partial-RoPE'd (rotate_half on the
       first `rot` dims; cos/sin from pos * inv_freq in fp32 + libdevice, matching HF), scaled by
       D^-0.5 * log2(e) and padded to 16 rows so QK^T and PV run on mma (`tl.dot`, fp32 acc);
     * the new token's k (k_norm + RoPE) and v; split 0 appends them to the cache at index pos
       (int8: per-head-per-token absmax scale) and seeds its online softmax with them from
       registers, so no CTA ever reads a cache slot written in the same launch.
   Main loop: stream K and V tiles [BLOCK_N, D] (cp.async pipelined, .cg), exp2 online softmax.
   int8: tiles are converted to fp16 exactly with a prmt/sub.f16x2 trick (`_i8_to_f16`; Triton's
   default I2F path made the kernel ALU-bound), the K scale multiplies the score columns and the V
   scale is folded into P (relative to the tile max, so P stays in fp16 normal range).
   Writes unnormalised partials (acc [16 rows of G used, D] fp32, m, l).
2. `_attn_reduce_kernel`, grid (B * QH, D / BLOCK_D): log-sum-exp merge of the splits (one-shot
   loads when NSPLIT <= 64), then the sigmoid output gate (read from the q_proj output) is applied in
   the epilogue; fp16 store. (`fused_reduce=True` instead lets the last-arriving split CTA merge via an
   arrival counter; measured slower at B=1 because one CTA then serialises 4 heads x NSPLIT loads.)

Cache layout: [B, KVH, T_max, D] (token-major per head: every CTA streams one contiguous range).
int8 scales: [B, KVH, T_max] fp16.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

SMS = 84
LOG2E = 1.4426950408889634


@triton.jit
def _norm_rope_rows(ptr, rows, d, row_stride, rmask, nw_ptr, inv_freq_ptr, posf, eps, norm_offset,
                    D: tl.constexpr, ROT: tl.constexpr):
    """Load rows [R, D] at ptr + rows*row_stride + d, RMSNorm (offset + w) over D, partial RoPE."""
    HALF: tl.constexpr = ROT // 2
    x = tl.load(ptr + rows[:, None] * row_stride + d[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    dp = tl.where(d < HALF, d + HALF, tl.where(d < ROT, d - HALF, d))
    xp = tl.load(ptr + rows[:, None] * row_stride + dp[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    w = norm_offset + tl.load(nw_ptr + d).to(tl.float32)
    wp = norm_offset + tl.load(nw_ptr + dp).to(tl.float32)
    xn = x * rstd[:, None] * w[None, :]
    xpn = xp * rstd[:, None] * wp[None, :]
    fi = tl.where(d < HALF, d, d - HALF)
    inv = tl.load(inv_freq_ptr + fi, mask=d < ROT, other=0.0)
    ang = posf * inv
    c = libdevice.cos(ang)
    s = libdevice.sin(ang)
    sign = tl.where(d < HALF, -1.0, 1.0)
    rot = xn * c[None, :] + sign[None, :] * xpn * s[None, :]
    return tl.where((d < ROT)[None, :], rot, xn)


@triton.jit
def _i8_to_f16(x):
    """Exact int8 -> fp16 for 4 values per 32-bit word: bias to uint8, splice under the 0x64 exponent
    byte (fp16 1024 + u), subtract 1152. 5 integer/f16x2 ops per 4 values instead of 4 I2F (quarter rate)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 t, k;
        xor.b32 t, $2, 0x80808080;
        mov.b32 k, 0x64806480;
        prmt.b32 $0, t, 0x64646464, 0x4140;
        prmt.b32 $1, t, 0x64646464, 0x4342;
        sub.f16x2 $0, $0, k;
        sub.f16x2 $1, $1, k;
        }""", constraints="=r,=r,r", args=[x], dtype=tl.float16, is_pure=True, pack=4)


@triton.jit
def _quant_row(x, D: tl.constexpr):
    """x [1, D] fp32 -> (q int8-valued fp32, scale fp16-rounded fp32)."""
    s = tl.maximum(tl.max(tl.abs(x), axis=1) / 127.0, 1e-8).to(tl.float16).to(tl.float32)
    q = tl.minimum(tl.maximum(libdevice.rint(x / s[:, None]), -127.0), 127.0)
    return q, s


@triton.jit
def _attn_split_kernel(
    QG, KN, VN, POS, KC, VC, KS, VS, QNW, KNW, INVF, PO, PML, OUT, CNT,
    s_qg_b, s_kn_b, s_c_b, s_c_h, s_s_b, s_s_h, s_o_b,
    NSPLIT, sm_scale_log2, eps, norm_offset,
    KVH: tl.constexpr, G: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr, BLOCK_N: tl.constexpr,
    INT8: tl.constexpr, NUM_STAGES: tl.constexpr, FUSED_REDUCE: tl.constexpr, KT_A: tl.constexpr,
):
    GP: tl.constexpr = 16
    sp = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // KVH
    h = bh % KVH
    pos = tl.load(POS + b)
    posf = pos.to(tl.float32)
    d = tl.arange(0, D)
    r = tl.arange(0, GP)
    rmask = r < G

    # ---- q: norm + rope (fp32), fold softmax scale * log2e, pad to 16 rows
    q = _norm_rope_rows(QG + b * s_qg_b + h * G * 2 * D, r, d, 2 * D, rmask, QNW, INVF, posf, eps,
                        norm_offset, D, ROT)
    q = q * sm_scale_log2
    q16 = q.to(tl.float16)

    # ---- new token k/v (k: norm + rope)
    one = tl.arange(0, 1)
    kn = _norm_rope_rows(KN + b * s_kn_b + h * D, one, d, D, one < 1, KNW, INVF, posf, eps, norm_offset,
                         D, ROT)  # [1, D]
    vn = tl.load(VN + b * s_kn_b + h * D + d[None, :]).to(tl.float32)  # [1, D]
    kc_base = KC + b * s_c_b + h * s_c_h
    vc_base = VC + b * s_c_b + h * s_c_h
    first = sp == 0
    if INT8:
        kq, ks = _quant_row(kn, D)
        vq, vs = _quant_row(vn, D)
        tl.store(kc_base + pos * D + d[None, :], kq.to(tl.int8), mask=first)
        tl.store(vc_base + pos * D + d[None, :], vq.to(tl.int8), mask=first)
        tl.store(KS + b * s_s_b + h * s_s_h + pos + one, ks.to(tl.float16), mask=first)
        tl.store(VS + b * s_s_b + h * s_s_h + pos + one, vs.to(tl.float16), mask=first)
        kn = kq * ks[:, None]
        vn = vq * vs[:, None]
    else:
        kn16 = kn.to(tl.float16)
        vn16 = vn.to(tl.float16)
        tl.store(kc_base + pos * D + d[None, :], kn16, mask=first)
        tl.store(vc_base + pos * D + d[None, :], vn16, mask=first)
        kn = kn16.to(tl.float32)
        vn = vn16.to(tl.float32)

    # ---- online softmax state; split 0 is seeded with the new token
    s_new = tl.sum(q16.to(tl.float32) * kn, axis=1)  # [GP]
    m_i = tl.where(first, s_new, float("-inf"))
    l_i = tl.where(first, 1.0, 0.0) + tl.zeros([GP], tl.float32)
    acc = tl.where(first, 1.0, 0.0) * (tl.zeros([GP, D], tl.float32) + vn)

    chunk = tl.cdiv(tl.cdiv(pos, NSPLIT), BLOCK_N) * BLOCK_N
    start = sp * chunk
    end = tl.minimum(start + chunk, pos)
    n_off = tl.arange(0, BLOCK_N)
    for n0 in tl.range(start, end, BLOCK_N, num_stages=NUM_STAGES):
        tok = n0 + n_off
        tm = tok < end
        kt = tl.load(kc_base + tok[:, None] * D + d[None, :], mask=tm[:, None], other=0.0,
                     cache_modifier=".cg")
        vt = tl.load(vc_base + tok[:, None] * D + d[None, :], mask=tm[:, None], other=0.0,
                     cache_modifier=".cg")
        if INT8:
            k16 = _i8_to_f16(kt)
        else:
            k16 = kt
        if KT_A:  # K as the (K-contiguous) A operand: S^T = K q^T
            s = tl.trans(tl.dot(k16, tl.trans(q16)))
        else:
            s = tl.dot(q16, tl.trans(k16))
        if INT8:
            ksc = tl.load(KS + b * s_s_b + h * s_s_h + tok, mask=tm, other=0.0).to(tl.float32)
            s = s * ksc[None, :]
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if INT8:
            # fold the per-token V scale into P, relative to the tile max so P stays in fp16 normal range
            vsc = tl.load(VS + b * s_s_b + h * s_s_h + tok, mask=tm, other=0.0).to(tl.float32)
            vmax = tl.max(vsc, axis=0)
            pv = tl.dot((p * (vsc / vmax)[None, :]).to(tl.float16), _i8_to_f16(vt)) * vmax
        else:
            pv = tl.dot(p.to(tl.float16), vt)
        acc = acc * alpha[:, None] + pv
        m_i = m_new

    # ---- partials: PO [B, QH, NSPLIT, D], PML [B, QH, NSPLIT, 2]
    qh = h * G + r
    po = PO + ((b * KVH * G + qh) * NSPLIT + sp)[:, None] * D + d[None, :]
    tl.store(po, acc, mask=rmask[:, None])
    pml = PML + ((b * KVH * G + qh) * NSPLIT + sp) * 2
    tl.store(pml, m_i, mask=rmask)
    tl.store(pml + 1, l_i, mask=rmask)
    if FUSED_REDUCE:  # the last CTA of this (batch, kv head) merges the splits and applies the gate
        tl.debug_barrier()  # every thread's partial stores precede the release below
        arrived = tl.atomic_add(CNT + bh, 1, sem="acq_rel", scope="gpu")
        if arrived == NSPLIT - 1:
            for g in tl.static_range(G):
                _merge_head(PO, PML, QG, OUT, b * KVH * G + h * G + g, b, h * G + g, d, NSPLIT, s_qg_b, s_o_b,
                            D, 16)
            tl.atomic_xchg(CNT + bh, 0)  # self-reset for the next launch / graph replay


@triton.jit
def _merge_head(PO, PML, QG, OUT, bq, b, qh, d, NSPLIT, s_qg_b, s_o_b, D: tl.constexpr, BLOCK_S: tl.constexpr,
                ONE_SHOT: tl.constexpr = False):
    """Log-sum-exp merge of the NSPLIT partials of query head bq = b*QH + qh on columns d, then gate."""
    so = tl.arange(0, BLOCK_S)
    base = bq * NSPLIT
    if ONE_SHOT:  # all splits in one tile: every load is issued up front
        sm = so < NSPLIT
        m = tl.load(PML + (base + so) * 2, mask=sm, other=float("-inf"), cache_modifier=".cg")
        l = tl.load(PML + (base + so) * 2 + 1, mask=sm, other=0.0, cache_modifier=".cg")
        o = tl.load(PO + (base + so)[:, None] * D + d[None, :], mask=sm[:, None], other=0.0, cache_modifier=".cg")
        gate = tl.load(QG + b * s_qg_b + qh * 2 * D + D + d).to(tl.float32)
        M = tl.max(m, axis=0)
        w = tl.where(m > float("-inf"), tl.math.exp2(m - M), 0.0)
        out = tl.sum(o * w[:, None], axis=0) / tl.sum(w * l, axis=0)
        tl.store(OUT + b * s_o_b + qh * D + d, (out * tl.sigmoid(gate)).to(OUT.dtype.element_ty))
    else:
        m_max = tl.full([BLOCK_S], float("-inf"), tl.float32)
        for s0 in range(0, NSPLIT, BLOCK_S):
            sm = s0 + so < NSPLIT
            m = tl.load(PML + (base + s0 + so) * 2, mask=sm, other=float("-inf"), cache_modifier=".cg")
            m_max = tl.maximum(m_max, m)
        M = tl.max(m_max, axis=0)
        l_tot = tl.zeros([BLOCK_S], tl.float32)
        acc = tl.zeros([d.shape[0]], tl.float32)
        for s0 in range(0, NSPLIT, BLOCK_S):
            sm = s0 + so < NSPLIT
            m = tl.load(PML + (base + s0 + so) * 2, mask=sm, other=float("-inf"), cache_modifier=".cg")
            l = tl.load(PML + (base + s0 + so) * 2 + 1, mask=sm, other=0.0, cache_modifier=".cg")
            w = tl.where(m > float("-inf"), tl.math.exp2(m - M), 0.0)
            l_tot += w * l
            o = tl.load(PO + (base + s0 + so)[:, None] * D + d[None, :], mask=(sm & (w > 0))[:, None], other=0.0,
                        cache_modifier=".cg")
            acc += tl.sum(o * w[:, None], axis=0)
        out = acc / tl.sum(l_tot, axis=0)
        gate = tl.load(QG + b * s_qg_b + qh * 2 * D + D + d).to(tl.float32)
        out = out * tl.sigmoid(gate)
        tl.store(OUT + b * s_o_b + qh * D + d, out.to(OUT.dtype.element_ty))


@triton.jit
def _attn_reduce_kernel(PO, PML, QG, OUT, s_qg_b, s_o_b, NSPLIT,
                        QH: tl.constexpr, D: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
                        ONE_SHOT: tl.constexpr):
    bq = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    _merge_head(PO, PML, QG, OUT, bq, bq // QH, bq % QH, d, NSPLIT, s_qg_b, s_o_b, D, BLOCK_S, ONE_SHOT)


def default_nsplit(B: int, max_ctx: int, KVH: int = 4, block_n: int = 32, target_ctas: int = 4 * SMS,
                   min_tokens: int = 128) -> int:
    """Splits per (batch, kv-head): enough CTAs to fill the GPU (~target_ctas), but >= min_tokens each."""
    want = max(1, -(-target_ctas // (B * KVH)))
    cap = max(1, max_ctx // max(min_tokens, block_n))
    return max(1, min(want, cap))


class AttnWorkspace:
    """Partials for the split kernel; reuse across calls / graph replays."""

    def __init__(self, B, QH, D, nsplit, device="cuda"):
        self.nsplit = nsplit
        self.po = torch.empty(B, QH, nsplit, D, device=device, dtype=torch.float32)
        self.pml = torch.empty(B, QH, nsplit, 2, device=device, dtype=torch.float32)
        self.cnt = torch.zeros(B * QH, device=device, dtype=torch.int32)  # arrival counters (self-resetting)


def attn_decode(qg, k, v, pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq, *, k_scale=None, v_scale=None,
                out=None, ws: AttnWorkspace | None = None, nsplit=None, max_ctx=None, eps=1e-6,
                norm_offset=1.0, block_n=None, num_warps=4, num_stages=2, fused_reduce=False, kt_a=False):
    """One decode step of gated full attention; appends the new k/v at index pos[b] (in place).

    qg [B, QH*2*D] fp16 (q_proj output, per head [q | gate]); k, v [B, KVH*D] fp16; pos [B] int32 (tokens
    already cached); caches [B, KVH, T, D] fp16 or int8 (+ k_scale / v_scale [B, KVH, T] fp16);
    q_norm_w / k_norm_w [D]; inv_freq [rot/2] fp32 (see oops.ref.attn_gdn.rope_inv_freq).
    Returns out [B, QH*D] fp16 = attention * sigmoid(gate). `max_ctx` (host-side upper bound of
    pos+1, default T) only picks NSPLIT."""
    B, KVH, T, D = k_cache.shape
    QH = qg.shape[1] // (2 * D)
    G = QH // KVH
    assert G <= 16 and qg.stride(1) == 1 and k.stride(1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    int8 = k_cache.dtype == torch.int8
    if block_n is None:
        block_n = 64 if int8 else 32
    if nsplit is None:
        nsplit = ws.nsplit if ws is not None else default_nsplit(B, max_ctx or T, KVH, block_n)
    if ws is None or ws.nsplit != nsplit or ws.po.shape[0] < B:
        ws = AttnWorkspace(B, QH, D, nsplit, qg.device)
    if out is None:
        out = torch.empty(B, QH * D, device=qg.device, dtype=torch.float16)
    ks = k_scale if int8 else k_cache
    vs = v_scale if int8 else v_cache
    s_s_b, s_s_h = (k_scale.stride(0), k_scale.stride(1)) if int8 else (0, 0)
    _attn_split_kernel[(nsplit, B * KVH)](
        qg, k, v, pos, k_cache, v_cache, ks, vs, q_norm_w, k_norm_w, inv_freq, ws.po, ws.pml, out, ws.cnt,
        qg.stride(0), k.stride(0), k_cache.stride(0), k_cache.stride(1), s_s_b, s_s_h, out.stride(0),
        nsplit, D ** -0.5 * LOG2E, eps, norm_offset,
        KVH=KVH, G=G, D=D, ROT=2 * inv_freq.numel(), BLOCK_N=block_n, INT8=int8, NUM_STAGES=num_stages,
        FUSED_REDUCE=fused_reduce, KT_A=kt_a, num_warps=num_warps, num_stages=num_stages)
    if fused_reduce:
        return out
    BLOCK_D = 64
    _attn_reduce_kernel[(B * QH, D // BLOCK_D)](
        ws.po, ws.pml, qg, out, qg.stride(0), out.stride(0), nsplit,
        QH=QH, D=D, BLOCK_S=min(64, triton.next_power_of_2(nsplit)), BLOCK_D=BLOCK_D, ONE_SHOT=nsplit <= 64,
        num_warps=2)
    return out


def kv_bytes(B, KVH, L, D, int8: bool) -> int:
    """Bytes the attention step must read from the KV cache (L cached tokens per sequence)."""
    per_tok = 2 * D * (1 if int8 else 2) + (4 if int8 else 0)
    return B * KVH * L * per_tok
