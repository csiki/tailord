"""Multi-token decode-step kernels for the OOpS fast path (`oops.model.fast`), RTX 3090 Ti, batch 1.

A step feeds T = 1 (plain decode) or T = 2 (MTP verify: [pending token, draft]) consecutive tokens of
one sequence. All kernels read the position from device memory, so one CUDA graph serves every step.

* `attn_step`: gated full attention (Qwen3.5) for T new tokens. Same split-K flash-decoding scheme as
  `oops.kernels.attn_decode` (and its reduce kernel), generalised to T tokens: the T*G query rows of a
  kv head (G = 4 -> 8 rows for T = 2) share one pass over the cache; split 0 appends the T new k/v rows at
  pos .. pos+T-1 and seeds its online softmax with them under the causal mask (row of token j sees new
  keys 0..j). fp16 cache only.
* `gdn_step`: Gated DeltaNet recurrent step for T tokens with **double-buffered state for MTP
  rollback**: state buffer [2, HV, DK, DV] fp32 and a device index `cur`. T = 1: S[cur] -> S[cur].
  T = 2: S[cur] -> (after token 0) S[cur] -> (after token 1) S[1 - cur]. If the draft is accepted the
  step flips `cur` (`spec_finalize`), otherwise S[cur] already holds the state after the verified token:
  rollback costs nothing. Conv state is a ring of RS >= K-1+T slots (slot = time % RS) so that tokens
  1..T-1 take their in-step conv taps from the projection rows (registers) and the slots written in a
  step are never read in the same step; a rejected token's slot is simply overwritten later.
* `mtp_prep`: MTP head input [norm_e(embed(tok_j)) ; norm_h(norm_final(x_j))] for T rows.
* `argmax_rows` + `decode_finalize` / `verify_accept` / `spec_finalize`: greedy token selection and the
  device-side bookkeeping (token ring, emitted-token buffer, pos, cur), so graph replays are self-feeding:
  the host can enqueue many steps back to back and read the emitted tokens afterwards.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .attn_decode import LOG2E, SMS, _attn_reduce_kernel, _i8_to_f16, _quant_row


# ----------------------------------------------------------------------------- attention, T tokens
@triton.jit
def _norm_rope_tile(ptr, offs, d, rmask, nw_ptr, inv_freq_ptr, pos, jrow, eps, norm_offset,
                    D: tl.constexpr, ROT: tl.constexpr, T: tl.constexpr):
    """rows at ptr + offs[r] + d: RMSNorm over D with (offset + w), partial rotate_half RoPE at position
    pos + jrow[r] (jrow in [0, T)). cos / sin are evaluated once per token ([D] vectors), not per row."""
    HALF: tl.constexpr = ROT // 2
    x = tl.load(ptr + offs[:, None] + d[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    dp = tl.where(d < HALF, d + HALF, tl.where(d < ROT, d - HALF, d))
    xp = tl.load(ptr + offs[:, None] + dp[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
    w = norm_offset + tl.load(nw_ptr + d).to(tl.float32)
    wp = norm_offset + tl.load(nw_ptr + dp).to(tl.float32)
    xn = x * rstd[:, None] * w[None, :]
    xpn = xp * rstd[:, None] * wp[None, :]
    fi = tl.where(d < HALF, d, d - HALF)
    inv = tl.load(inv_freq_ptr + fi, mask=d < ROT, other=0.0)
    ang = pos.to(tl.float32) * inv
    c = libdevice.cos(ang)[None, :] + tl.zeros_like(xn)
    s = libdevice.sin(ang)[None, :] + tl.zeros_like(xn)
    for j in tl.static_range(1, T):
        angj = (pos + j).to(tl.float32) * inv
        sel = (jrow == j)[:, None]
        c = tl.where(sel, libdevice.cos(angj)[None, :], c)
        s = tl.where(sel, libdevice.sin(angj)[None, :], s)
    sign = tl.where(d < HALF, -1.0, 1.0)
    rot = xn * c + sign[None, :] * xpn * s
    return tl.where((d < ROT)[None, :], rot, xn)


@triton.jit
def _attn_step_kernel(QG, KN, VN, POS, KC, VC, QNW, KNW, INVF, PO, PML, OUT, CNT,
                      s_qg_t, s_kn_t, s_c_h, s_o_t, NSPLIT, sm_scale_log2, eps, norm_offset,
                      KVH: tl.constexpr, G: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
                      T: tl.constexpr, TP: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr,
                      MIN_CHUNK: tl.constexpr = 0, FUSED: tl.constexpr = False, GP: tl.constexpr = 16,
                      SKIP=None, HAS_SKIP: tl.constexpr = False, KS=None, VS=None, s_s_h=0, pos_off=0,
                      INT8: tl.constexpr = False, TR: tl.constexpr = 0):
    """INT8: the caches are int8 with per-(kv head, token) fp16 absmax scales KS / VS [KVH, Tmax] (stride s_s_h):
    the T new rows are quantized from their fp16-rounded k / v (exactly as the prefill writer, attn_decode._quant_row)
    and written with their scales; cached tiles are converted exactly to fp16 (_i8_to_f16), the K scale multiplies
    the score columns and the V scale is folded into P relative to the tile max (as oops.kernels.attn_decode)."""
    if TR > 0:  # grid (chunks, splits, heads): sibling chunks of one split are adjacent -> co-resident, KV tiles hit L2
        sp = tl.program_id(1)
        h = tl.program_id(2)
    else:
        sp = tl.program_id(0)
        h = tl.program_id(1)
    pos = tl.load(POS) + pos_off
    d = tl.arange(0, D)
    r = tl.arange(0, GP)
    gr = r % G
    if TR > 0:  # row-chunk grid (program_id 2 = chunk of TR tokens); every chunk sees all T new keys from registers
        c_id = tl.program_id(0)
        jr = c_id * TR + r // G
        rmask = (r < G * TR) & (jr < T)
        first_c = c_id == 0
    else:
        jr = r // G
        rmask = r < G * T
        first_c = True
    q = _norm_rope_tile(QG, jr * s_qg_t + (h * G + gr) * 2 * D, d, rmask, QNW, INVF, pos, jr,
                        eps, norm_offset, D, ROT, T)
    q16 = (q * sm_scale_log2).to(tl.float16)

    jt = tl.arange(0, TP)
    tmask = jt < T
    kn = _norm_rope_tile(KN, jt * s_kn_t + h * D, d, tmask, KNW, INVF, pos, jt, eps,
                         norm_offset, D, ROT, T)  # [TP, D]
    vn = tl.load(VN + jt[:, None] * s_kn_t + h * D + d[None, :], mask=tmask[:, None], other=0.0)
    kc_base = KC + h * s_c_h
    vc_base = VC + h * s_c_h
    first = sp == 0
    kn16 = kn.to(tl.float16)
    vn16 = vn.to(tl.float16)
    smask = tmask[:, None] & first & first_c
    if INT8:
        kq, ks = _quant_row(kn16.to(tl.float32), D)
        vq, vs = _quant_row(vn16.to(tl.float32), D)
        tl.store(kc_base + (pos + jt)[:, None] * D + d[None, :], kq.to(tl.int8), mask=smask)
        tl.store(vc_base + (pos + jt)[:, None] * D + d[None, :], vq.to(tl.int8), mask=smask)
        tl.store(KS + h * s_s_h + pos + jt, ks.to(tl.float16), mask=tmask & first & first_c)
        tl.store(VS + h * s_s_h + pos + jt, vs.to(tl.float16), mask=tmask & first & first_c)
        knf = kq * ks[:, None]
        vnf = vq * vs[:, None]
    else:
        tl.store(kc_base + (pos + jt)[:, None] * D + d[None, :], kn16, mask=smask)
        tl.store(vc_base + (pos + jt)[:, None] * D + d[None, :], vn16, mask=smask)
        knf = kn16.to(tl.float32)
        vnf = vn16.to(tl.float32)

    # new keys (causal among the T new tokens), only in split 0: one [GP, TP] tile through the tensor cores,
    # exactly like a cache tile (TP >= 16 rows, masked)
    vis = (jt[None, :] <= jr[:, None]) & tmask[None, :] & first
    if INT8:  # padded rows (jt >= T) quantize 0 / 0: zero them so they cannot poison the dots
        kq = tl.where(tmask[:, None], kq, 0.0)
        vq = tl.where(tmask[:, None], vq, 0.0)
        ks = tl.where(tmask, ks, 0.0)
        vs = tl.where(tmask, vs, 0.0)
        sn = tl.dot(q16, tl.trans(kq.to(tl.float16))) * ks[None, :]
    else:
        sn = tl.dot(q16, tl.trans(kn16))
    sn = tl.where(vis, sn, float("-inf"))
    m_i = tl.max(sn, axis=1)
    m_s = tl.where(m_i > float("-inf"), m_i, 0.0)
    pn = tl.math.exp2(sn - m_s[:, None])
    l_i = tl.sum(pn, axis=1)
    if INT8:
        vmax = tl.maximum(tl.max(tl.where(tmask, vs, 0.0), axis=0), 1e-30)
        acc = tl.dot((pn * (vs / vmax)[None, :]).to(tl.float16), vq.to(tl.float16)) * vmax
    else:
        acc = tl.dot(pn.to(tl.float16), vn16)

    chunk = tl.maximum(tl.cdiv(tl.cdiv(pos, NSPLIT), BLOCK_N) * BLOCK_N, MIN_CHUNK)  # trailing splits may idle
    start = sp * chunk
    end = tl.minimum(start + chunk, pos)
    if HAS_SKIP:  # cut-off draft step: no cache stream
        end = tl.where(tl.load(SKIP) != 0, start, end)
    n_off = tl.arange(0, BLOCK_N)
    for n0 in tl.range(start, end, BLOCK_N, num_stages=NUM_STAGES):
        tok = n0 + n_off
        tm = tok < end
        kt = tl.load(kc_base + tok[:, None] * D + d[None, :], mask=tm[:, None], other=0.0, cache_modifier=".cg")
        vt = tl.load(vc_base + tok[:, None] * D + d[None, :], mask=tm[:, None], other=0.0, cache_modifier=".cg")
        if INT8:
            s = tl.dot(q16, tl.trans(_i8_to_f16(kt)))
            ksc = tl.load(KS + h * s_s_h + tok, mask=tm, other=0.0).to(tl.float32)
            s = s * ksc[None, :]
        else:
            s = tl.dot(q16, tl.trans(kt))
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if INT8:  # per-token V scale folded into P, relative to the tile max (P stays in fp16 normal range)
            vsc = tl.load(VS + h * s_s_h + tok, mask=tm, other=0.0).to(tl.float32)
            vmax = tl.max(vsc, axis=0)
            pv = tl.dot((p * (vsc / vmax)[None, :]).to(tl.float16), _i8_to_f16(vt)) * vmax
        else:
            pv = tl.dot(p.to(tl.float16), vt)
        acc = acc * alpha[:, None] + pv
        m_i = m_new

    # partials, query rows token-major: PO [T*QH, NSPLIT, D], PML [T*QH, NSPLIT, 2]
    qrow = jr * (KVH * G) + h * G + gr
    tl.store(PO + (qrow * NSPLIT + sp)[:, None] * D + d[None, :], acc, mask=rmask[:, None])
    pml = PML + (qrow * NSPLIT + sp) * 2
    tl.store(pml, m_i, mask=rmask)
    tl.store(pml + 1, l_i, mask=rmask)
    if FUSED:  # the last split CTA of this kv head merges all splits of its T*G query rows (no reduce kernel)
        tl.debug_barrier()  # every thread's partial stores precede the release below
        cidx = h + (tl.program_id(0) * KVH if TR > 0 else 0)
        arrived = tl.atomic_add(CNT + cidx, 1, sem="acq_rel", scope="gpu")
        if arrived == NSPLIT - 1:
            M = tl.full([GP], float("-inf"), tl.float32)
            Ls = tl.zeros([GP], tl.float32)
            O = tl.zeros([GP, D], tl.float32)
            for s2 in range(0, NSPLIT):
                mm = tl.load(PML + (qrow * NSPLIT + s2) * 2, mask=rmask, other=float("-inf"), cache_modifier=".cg")
                ll = tl.load(PML + (qrow * NSPLIT + s2) * 2 + 1, mask=rmask, other=0.0, cache_modifier=".cg")
                oo = tl.load(PO + (qrow * NSPLIT + s2)[:, None] * D + d[None, :], mask=rmask[:, None], other=0.0,
                             cache_modifier=".cg")
                Mn = tl.maximum(M, mm)
                Ms = tl.where(Mn > float("-inf"), Mn, 0.0)
                wa = tl.where(M > float("-inf"), tl.math.exp2(M - Ms), 0.0)
                wb = tl.where(mm > float("-inf"), tl.math.exp2(mm - Ms), 0.0)
                Ls = Ls * wa + ll * wb
                O = O * wa[:, None] + oo * wb[:, None]
                M = Mn
            gate = tl.load(QG + jr[:, None] * s_qg_t + ((h * G + gr) * 2 * D + D)[:, None] + d[None, :],
                           mask=rmask[:, None], other=0.0).to(tl.float32)
            o = O / tl.where(rmask, Ls, 1.0)[:, None] * tl.sigmoid(gate)
            tl.store(OUT + jr[:, None] * s_o_t + ((h * G + gr) * D)[:, None] + d[None, :],
                     o.to(OUT.dtype.element_ty), mask=rmask[:, None])
            tl.atomic_xchg(CNT + cidx, 0)  # self-reset for the next launch / graph replay


class AttnStepWorkspace:
    def __init__(self, T, QH, D, nsplit, device="cuda"):
        self.nsplit = nsplit
        self.po = torch.empty(T * QH, nsplit, D, device=device, dtype=torch.float32)
        self.pml = torch.empty(T * QH, nsplit, 2, device=device, dtype=torch.float32)
        self.cnt = torch.zeros(64, device=device, dtype=torch.int32)  # per kv head arrival counters (self-reset)


def attn_nsplit(max_ctx: int, KVH: int = 4, block_n: int = 32, target_ctas: int = 64, min_tokens: int = 128):
    """Splits per kv head. 64 streaming CTAs (16 splits x 4 kv heads) saturate DRAM with the cp.async pipeline;
    more splits only add per-CTA prologue / partial traffic (3090 Ti, Qwen3.5-4B, 4k: 16 splits 25.5 us vs 84
    splits 33.4 us per layer; 32k: 16 -> 95% of SOL)."""
    want = max(1, -(-target_ctas // KVH))
    cap = max(1, max_ctx // max(min_tokens, block_n))
    return max(1, min(want, cap))


def attn_step(qg, k, v, pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq, *, out, ws: AttnStepWorkspace,
              eps=1e-6, norm_offset=1.0, block_n=32, num_warps=None, num_stages=None, min_chunk=0, fused=False,
              skip=None, k_scale=None, v_scale=None, block_n_int8=64, pos_off=0):
    """T (G * T <= 64) new tokens of one sequence. qg [T, QH*2*D] (rows may be strided), k / v [T, KVH*D], pos int32 [1]
    (tokens already cached), caches [1, KVH, Tmax, D] fp16 (rows pos..pos+T-1 written), inv_freq [rot/2] fp32.
    out [T, QH*D] fp16 = attention * sigmoid(gate).
    int8 caches: k_scale / v_scale fp16 [1, KVH, Tmax] (per-head-per-token absmax scales, written for the new rows);
    tile BLOCK_N = block_n_int8."""
    T = qg.shape[0]
    _, KVH, _, D = k_cache.shape
    QH = qg.shape[1] // (2 * D)
    G = QH // KVH
    TC = max(1, 32 // G)
    # G * T > 32: "2" (default, 11-11) = row chunks of 32 / G tokens as the fastest grid dimension, one launch: sibling
    # chunks run together and share each KV tile through L2, every chunk takes all T new keys from registers (causal
    # mask on the global row), splits / chunks so the grid stays one wave. 35B T = 8: 4k 45 -> 27 us, 32k 173 -> 123
    # (data/measurements/kernel_1111/attn_grid_test*.log). "1" = the older sequential row-chunk launches.
    mode = os.environ.get("OOPS_ATTN_SPLIT", "2")
    TR = TC if (T > TC and mode == "2") else 0
    # HWOPT 2026-11-17: one or two kv heads leave the grid at nsplit CTAs; at G * T = 32 a single 32-row tile per CTA
    # measured 21.7 us vs 9.0 at T = 1 (G = 8, KVH = 1, 4k). Row chunks of 16 / G tokens put the rows on the grid.
    if not TR and mode == "2" and KVH <= 2 and G * T >= 32 and os.environ.get("OOPS_ATTN_SMALLKV", "1") == "1":
        TR = max(1, 16 // G)
    if T > TC and mode == "1":
        # G * T > 32 -> GP 64 tile is 4-6x slower (35B G = 8, T = 5: 4k 23 -> 88 us, 32k 86 -> 520): causal row
        # chunks of <= 32 / G tokens; chunk j sees the earlier chunks' keys through the cache (written by them)
        for r0 in range(0, T, TC):
            r1 = min(T, r0 + TC)
            attn_step(qg[r0:r1], k[r0:r1], v[r0:r1], pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq,
                      out=out[r0:r1], ws=ws, eps=eps, norm_offset=norm_offset, block_n=block_n, num_warps=num_warps,
                      num_stages=num_stages, min_chunk=min_chunk, fused=fused, skip=skip, k_scale=k_scale,
                      v_scale=v_scale, block_n_int8=block_n_int8, pos_off=pos_off + r0)
        return out
    GP = max(16, triton.next_power_of_2(G * (TR or T)))
    nch = triton.cdiv(T, TR) if TR else 1
    assert GP <= 64 and k_cache.is_contiguous() and qg.stride(1) == 1 and k.stride(0) == v.stride(0)
    int8 = k_cache.dtype == torch.int8
    if int8:
        assert k_scale is not None and v_scale is not None and k_scale.shape == (1, KVH, k_cache.shape[2]) and \
            k_scale.dtype == torch.float16 and k_scale.is_contiguous() and v_scale.is_contiguous()
        block_n = block_n_int8
    if num_warps is None:
        num_warps = 4 if GP <= 16 else 8
    if num_stages is None:  # deeper cp.async ring for verify widths >= 3 (35B dims: 32k -7%, 128k -10%, 4k flat)
        num_stages = int(os.environ.get("OOPS_ATTN_STAGES", 0)) or (3 if T >= 3 and not int8 else 2)
    nsplit = ws.nsplit
    if TR:  # fewer splits so (chunks x splits x heads) stays one wave of CTAs (env knob for the A/B)
        nsplit = max(1, nsplit // int(os.environ.get("OOPS_ATTN_GRID_DIV", 0) or triton.cdiv(T, TR)))
    _attn_step_kernel[(nch, nsplit, KVH) if TR else (nsplit, KVH)](
        qg, k, v, pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq, ws.po, ws.pml, out, ws.cnt,
        qg.stride(0), k.stride(0), k_cache.stride(1), out.stride(0), nsplit, D ** -0.5 * LOG2E, eps, norm_offset,
        KVH=KVH, G=G, D=D, ROT=2 * inv_freq.numel(), T=T, TP=max(16, triton.next_power_of_2(T)), BLOCK_N=block_n,
        NUM_STAGES=num_stages, MIN_CHUNK=min_chunk, FUSED=fused, GP=GP, SKIP=skip, HAS_SKIP=skip is not None,
        KS=k_scale if int8 else None, VS=v_scale if int8 else None, s_s_h=k_scale.stride(1) if int8 else 0,
        pos_off=pos_off, INT8=int8, TR=TR, num_warps=num_warps, num_stages=num_stages)
    if fused:
        return out
    BLOCK_D = 64
    _attn_reduce_kernel[(T * QH, D // BLOCK_D)](
        ws.po, ws.pml, qg, out, qg.stride(0), out.stride(0), nsplit,
        QH=QH, D=D, BLOCK_S=min(64, triton.next_power_of_2(nsplit)), BLOCK_D=BLOCK_D, ONE_SHOT=nsplit <= 64,
        num_warps=2)
    return out


# ----------------------------------------------------------------------------- Gated DeltaNet, T tokens
@triton.jit
def _conv_tok(QKV, RING, CW, ch, t, s_qkv_t, s_ring_k, J: tl.constexpr, KC: tl.constexpr, RS: tl.constexpr):
    """Token J (time t+J): raw input x and silu(causal conv) on channels ch. Taps at times >= t come from
    the projection rows (this step), older ones from the ring (slot = time % RS)."""
    x = tl.load(QKV + J * s_qkv_t + ch).to(tl.float32)
    acc = x * tl.load(CW + ch * KC + (KC - 1)).to(tl.float32)
    for jj in tl.static_range(KC - 1):
        if J - (KC - 1) + jj >= 0:  # time offset relative to t
            xin = tl.load(QKV + (J - (KC - 1) + jj) * s_qkv_t + ch).to(tl.float32)
        else:
            slot = ((t + (J - (KC - 1) + jj)) % RS + RS) % RS
            xin = tl.load(RING + slot * s_ring_k + ch).to(tl.float32)
        acc += xin * tl.load(CW + ch * KC + jj).to(tl.float32)
    return x, acc * tl.sigmoid(acc)


@triton.jit
def _gdn_prep(QKV, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t, s_ab_t, s_ring_k,
              J: tl.constexpr, HK: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
              RS: tl.constexpr):
    """Token J of the step: conv + silu, l2-normalised q (scaled) / k, v, decay, beta (all fp32) and the raw
    conv inputs (for the ring)."""
    KD: tl.constexpr = HK * DK
    xq, q = _conv_tok(QKV, RING, CW, hk * DK + i, t, s_qkv_t, s_ring_k, J, KC, RS)
    xk, k = _conv_tok(QKV, RING, CW, KD + hk * DK + i, t, s_qkv_t, s_ring_k, J, KC, RS)
    xv, v = _conv_tok(QKV, RING, CW, 2 * KD + hv * DV + jcol, t, s_qkv_t, s_ring_k, J, KC, RS)
    q = q / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DK * 1.0))
    k = k / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6)
    a = tl.load(A + J * s_ab_t + hv).to(tl.float32) + tl.load(DTB + hv).to(tl.float32)
    sp_a = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))
    decay = tl.exp(-tl.exp(tl.load(ALOG + hv).to(tl.float32)) * sp_a)
    beta = tl.sigmoid(tl.load(BB + J * s_ab_t + hv).to(tl.float32))
    return q, k, v, decay, beta, xq, xk, xv


@triton.jit
def _gdn_update(st, k, v, decay, beta):
    """Delta-rule state update S <- decay * S + k (beta (v - k^T decay S))^T on a [DK, BV] tile. The one
    definition shared by the step kernels and the replay loop (bit-identical replays)."""
    st = st * decay
    kv = tl.sum(st * k[:, None], axis=0)
    delta = (v - kv) * beta
    st = st + k[:, None] * delta[None, :]
    return st


@triton.jit
def _gdn_tok(st, QKV, Z, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t, s_ab_t, s_ring_k,
             J: tl.constexpr, HK: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
             RS: tl.constexpr):
    q, k, v, decay, beta, xq, xk, xv = _gdn_prep(QKV, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t,
                                                 s_ab_t, s_ring_k, J, HK, DK, DV, KC, RS)
    st = _gdn_update(st, k, v, decay, beta)
    o = tl.sum(st * q[:, None], axis=0)
    return st, o, xq, xk, xv


@triton.jit
def _ring_store(RING, t, s_ring_k, hk, hv, i, jcol, xq, xk, xv, qk_writer, J: tl.constexpr, HK: tl.constexpr,
                DK: tl.constexpr, DV: tl.constexpr, RS: tl.constexpr):
    KD: tl.constexpr = HK * DK
    base = RING + ((t + J) % RS) * s_ring_k
    tl.store(base + hk * DK + i, xq.to(RING.dtype.element_ty), mask=qk_writer)
    tl.store(base + KD + hk * DK + i, xk.to(RING.dtype.element_ty), mask=qk_writer)
    tl.store(base + 2 * KD + hv * DV + jcol, xv.to(RING.dtype.element_ty))


@triton.jit
def _gdn_step_kernel(QKV, Z, A, BB, POS, CUR, RING, S, CW, ALOG, DTB, NW, OUT, OWS, CNT,
                     s_qkv_t, s_z_t, s_ab_t, s_ring_k, s_o_t, eps,
                     HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
                     RS: tl.constexpr, T: tl.constexpr, BV: tl.constexpr):
    NCTA: tl.constexpr = DV // BV
    REP: tl.constexpr = HV // HK
    c = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // REP
    i = tl.arange(0, DK)
    jcol = c * BV + tl.arange(0, BV)
    cur = tl.load(CUR)
    HS: tl.constexpr = HV * DK * DV
    s_cur = S + cur * HS + (hv * DK + i)[:, None] * DV + jcol[None, :]
    st = tl.load(s_cur, cache_modifier=".cg")  # the big stream first
    t = tl.load(POS)
    qk_writer = ((hv % REP) == 0) & (c == 0)

    st, o0, xq, xk, xv = _gdn_tok(st, QKV, Z, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t, s_ab_t,
                                  s_ring_k, 0, HK, DK, DV, KC, RS)
    tl.store(s_cur, st, cache_modifier=".cg")
    _ring_store(RING, t, s_ring_k, hk, hv, i, jcol, xq, xk, xv, qk_writer, 0, HK, DK, DV, RS)
    tl.store(OWS + hv * DV + jcol, o0)
    if T == 2:
        st, o1, xq, xk, xv = _gdn_tok(st, QKV, Z, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t, s_ab_t,
                                      s_ring_k, 1, HK, DK, DV, KC, RS)
        s_alt = S + (1 - cur) * HS + (hv * DK + i)[:, None] * DV + jcol[None, :]
        tl.store(s_alt, st, cache_modifier=".cg")
        _ring_store(RING, t, s_ring_k, hk, hv, i, jcol, xq, xk, xv, qk_writer, 1, HK, DK, DV, RS)
        tl.store(OWS + HV * DV + hv * DV + jcol, o1)

    # gated RMSNorm over the whole head: the last CTA of the head to arrive does it for all T rows
    tl.debug_barrier()
    if NCTA > 1:
        arrived = tl.atomic_add(CNT + hv, 1, sem="acq_rel", scope="gpu")
    else:
        arrived = 0
    if arrived == NCTA - 1:
        jj = tl.arange(0, DV)
        for J in tl.static_range(T):
            oo = tl.load(OWS + J * HV * DV + hv * DV + jj, cache_modifier=".cg")
            rstd = 1.0 / tl.sqrt(tl.sum(oo * oo, axis=0) / DV + eps)
            zz = tl.load(Z + J * s_z_t + hv * DV + jj).to(tl.float32)
            y = oo * rstd * tl.load(NW + jj).to(tl.float32) * (zz * tl.sigmoid(zz))
            tl.store(OUT + J * s_o_t + hv * DV + jj, y.to(OUT.dtype.element_ty))
        if NCTA > 1:
            tl.atomic_xchg(CNT + hv, 0)


class GdnStepWorkspace:
    def __init__(self, HV=32, DV=128, device="cuda", T=2):
        self.ows = torch.empty(T * HV * DV, device=device, dtype=torch.float32)
        self.cnt = torch.zeros(HV, device=device, dtype=torch.int32)


def gdn_step(qkv, z, a, b, pos, cur, ring, state, conv_w, A_log, dt_bias, norm_w, *, out, ws: GdnStepWorkspace,
             HK=16, HV=32, DK=128, DV=128, eps=1e-6, block_v=16, num_warps=2):
    """T = qkv.shape[0] tokens. qkv [T, 2*HK*DK + HV*DV], z [T, HV*DV], a / b [T, HV] (fp16 views, any row
    stride), pos / cur int32 [1], ring [RS, C] fp16, state [2, HV, DK, DV] fp32, conv_w [C, KC].
    Returns out [T, HV*DV] fp16 (gated RMSNorm applied)."""
    T = qkv.shape[0]
    RS, C = ring.shape
    KC = conv_w.shape[1]
    assert T in (1, 2) and RS >= KC - 1 + T and state.is_contiguous() and state.shape[0] == 2
    assert qkv.stride(1) == 1 and z.stride(1) == 1 and a.stride(0) == b.stride(0) and ring.stride(1) == 1
    _gdn_step_kernel[(DV // block_v, HV)](
        qkv, z, a, b, pos, cur, ring, state, conv_w, A_log, dt_bias, norm_w, out, ws.ows, ws.cnt,
        qkv.stride(0), z.stride(0), a.stride(0), ring.stride(0), out.stride(0), eps,
        HK=HK, HV=HV, DK=DK, DV=DV, KC=KC, RS=RS, T=T, BV=block_v, num_warps=num_warps)
    return out


# ----------------------------------------------------------------------------- Gated DeltaNet, replay rollback
@triton.jit
def _gdn_replay_kernel(QKV, Z, A, BB, POS, REP, RING, PR, S, CW, ALOG, DTB, NW, OUT, OWS, CNT,
                       s_qkv_t, s_z_t, s_ab_t, s_ring_k, s_pr, s_o_t, eps,
                       HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
                       RS: tl.constexpr, RSP: tl.constexpr, T: tl.constexpr, BV: tl.constexpr):
    """One state S [HV, DK, DV] = the state before time pos - rep. Replays the rep tokens at times
    [pos - rep, pos) from the prepared-input ring PR (slot = time % RSP: k [HK*DK] | v [HV*DV] | decay [HV] |
    beta [HV], fp32), stores S (now = state at time pos), then runs the T new tokens (outputs only; their
    prepared inputs go to PR so the next step can replay the accepted prefix)."""
    NCTA: tl.constexpr = DV // BV
    REPH: tl.constexpr = HV // HK
    KD: tl.constexpr = HK * DK
    VD: tl.constexpr = HV * DV
    c = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // REPH
    i = tl.arange(0, DK)
    jcol = c * BV + tl.arange(0, BV)
    s_ptr = S + (hv * DK + i)[:, None] * DV + jcol[None, :]
    st = tl.load(s_ptr, cache_modifier=".cg")
    t = tl.load(POS)
    rep = tl.load(REP)
    qk_writer = ((hv % REPH) == 0) & (c == 0)
    for r in range(0, rep):
        base = PR + ((t - rep + r) % RSP) * s_pr
        k = tl.load(base + hk * DK + i, cache_modifier=".cg")
        v = tl.load(base + KD + hv * DV + jcol, cache_modifier=".cg")
        decay = tl.load(base + KD + VD + hv)
        beta = tl.load(base + KD + VD + HV + hv)
        st = _gdn_update(st, k, v, decay, beta)
    tl.store(s_ptr, st, cache_modifier=".cg")
    for J in tl.static_range(T):
        q, k, v, decay, beta, xq, xk, xv = _gdn_prep(QKV, A, BB, RING, CW, ALOG, DTB, t, hk, hv, i, jcol, s_qkv_t,
                                                     s_ab_t, s_ring_k, J, HK, DK, DV, KC, RS)
        st = _gdn_update(st, k, v, decay, beta)
        o = tl.sum(st * q[:, None], axis=0)
        tl.store(OWS + J * VD + hv * DV + jcol, o)
        _ring_store(RING, t, s_ring_k, hk, hv, i, jcol, xq, xk, xv, qk_writer, J, HK, DK, DV, RS)
        base = PR + ((t + J) % RSP) * s_pr
        tl.store(base + hk * DK + i, k, mask=qk_writer)
        tl.store(base + KD + hv * DV + jcol, v)
        tl.store(base + KD + VD + hv, decay, mask=c == 0)
        tl.store(base + KD + VD + HV + hv, beta, mask=c == 0)

    tl.debug_barrier()
    if NCTA > 1:
        arrived = tl.atomic_add(CNT + hv, 1, sem="acq_rel", scope="gpu")
    else:
        arrived = 0
    if arrived == NCTA - 1:
        jj = tl.arange(0, DV)
        for J in tl.static_range(T):
            oo = tl.load(OWS + J * VD + hv * DV + jj, cache_modifier=".cg")
            rstd = 1.0 / tl.sqrt(tl.sum(oo * oo, axis=0) / DV + eps)
            zz = tl.load(Z + J * s_z_t + hv * DV + jj).to(tl.float32)
            y = oo * rstd * tl.load(NW + jj).to(tl.float32) * (zz * tl.sigmoid(zz))
            tl.store(OUT + J * s_o_t + hv * DV + jj, y.to(OUT.dtype.element_ty))
        if NCTA > 1:
            tl.atomic_xchg(CNT + hv, 0)


PR_SLOTS = 16  # >= max replay (T_max) + T_max


def pr_width(HK=16, HV=32, DK=128, DV=128):
    return HK * DK + HV * DV + 2 * HV


def gdn_step_replay(qkv, z, a, b, pos, rep, ring, pr, state, conv_w, A_log, dt_bias, norm_w, *, out,
                    ws: "GdnStepWorkspace", HK=16, HV=32, DK=128, DV=128, eps=1e-6, block_v=16, num_warps=2):
    """GDN step with rollback by replay (T = qkv.shape[0] <= 8 new tokens). state [HV, DK, DV] fp32 (or [2, ...]:
    buffer 0 is used), pr [RSP, pr_width] fp32 prepared-input ring, rep int32 [1] = accepted tokens of the previous
    step still to fold into the state (the caller sets rep = accepted + 1 after a verify, 1 after a plain step).
    Bit-identical to stepping the accepted tokens one by one (shared `_gdn_update`)."""
    T = qkv.shape[0]
    RS, C = ring.shape
    KC = conv_w.shape[1]
    RSP = pr.shape[0]
    assert T <= 8 and RS >= KC - 1 + T and RSP >= 2 * T and pr.shape[1] == pr_width(HK, HV, DK, DV)
    assert ws.ows.numel() >= T * HV * DV
    assert qkv.stride(1) == 1 and z.stride(1) == 1 and a.stride(0) == b.stride(0) and ring.stride(1) == 1
    _gdn_replay_kernel[(DV // block_v, HV)](
        qkv, z, a, b, pos, rep, ring, pr, state, conv_w, A_log, dt_bias, norm_w, out, ws.ows, ws.cnt,
        qkv.stride(0), z.stride(0), a.stride(0), ring.stride(0), pr.stride(0), out.stride(0), eps,
        HK=HK, HV=HV, DK=DK, DV=DV, KC=KC, RS=RS, RSP=RSP, T=T, BV=block_v, num_warps=num_warps)
    return out


@triton.jit
def _conv_rows(QKV, RING, CW, ch, t, J, valid, s_qkv_t, s_ring_k, KC: tl.constexpr, RS: tl.constexpr):
    """_conv_tok for a vector of token rows J (time t + J; rows with valid False give 0): raw input x and
    silu(causal conv) on channels ch, [rows, ch]."""
    m = valid[:, None]
    x = tl.load(QKV + J[:, None] * s_qkv_t + ch[None, :], mask=m, other=0.0).to(tl.float32)
    acc = x * tl.load(CW + ch * KC + (KC - 1)).to(tl.float32)[None, :]
    for jj in tl.static_range(KC - 1):
        off = J - (KC - 1) + jj
        fp = (off >= 0)[:, None]
        slot = ((t + off) % RS + RS) % RS
        xp = tl.load(QKV + tl.maximum(off, 0)[:, None] * s_qkv_t + ch[None, :], mask=m & fp, other=0.0)
        xr = tl.load(RING + slot[:, None] * s_ring_k + ch[None, :], mask=m & (~fp), other=0.0)
        xin = tl.where(fp, xp.to(tl.float32), xr.to(tl.float32))
        acc += xin * tl.load(CW + ch * KC + jj).to(tl.float32)[None, :]
    return x, acc * tl.sigmoid(acc)


@triton.jit
def _row(X2, rows, J):
    return tl.sum(tl.where(rows[:, None] == J, X2, 0.0), axis=0)


@triton.jit
def _gdn_replay2_kernel(QKV, Z, A, BB, POS, REP, RING, PR, S, CW, ALOG, DTB, NW, OUT, OWS, CNT,
                        s_qkv_t, s_z_t, s_ab_t, s_ring_k, s_pr, s_o_t, eps,
                        HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
                        RS: tl.constexpr, RSP: tl.constexpr, T: tl.constexpr, BV: tl.constexpr, TP: tl.constexpr,
                        RM: tl.constexpr, RMP: tl.constexpr):
    """_gdn_replay_kernel with all state-independent work hoisted out of the sequential chain: the replayed
    tokens' prepared inputs are loaded as one [RMP, .] tile, the new tokens' conv / l2 norm / decay / beta are
    computed as [TP, .] tiles; the chain then only runs _gdn_update (+ the output dot) per token. Same
    per-token math as _gdn_replay_kernel (shared _gdn_update)."""
    NCTA: tl.constexpr = DV // BV
    REPH: tl.constexpr = HV // HK
    KD: tl.constexpr = HK * DK
    VD: tl.constexpr = HV * DV
    c = tl.program_id(0)
    hv = tl.program_id(1)
    hk = hv // REPH
    i = tl.arange(0, DK)
    jcol = c * BV + tl.arange(0, BV)
    s_ptr = S + (hv * DK + i)[:, None] * DV + jcol[None, :]
    st = tl.load(s_ptr, cache_modifier=".cg")
    t = tl.load(POS)
    rep = tl.load(REP)
    qk_writer = ((hv % REPH) == 0) & (c == 0)

    # replay inputs, rows r < rep (rows are in time order t - rep + r)
    rr = tl.arange(0, RMP)
    rv = rr < rep
    prow = PR + ((t - rep + rr) % RSP + RSP) % RSP * s_pr
    k_r = tl.load(prow[:, None] + hk * DK + i[None, :], mask=rv[:, None], other=0.0, cache_modifier=".cg")
    v_r = tl.load(prow[:, None] + KD + hv * DV + jcol[None, :], mask=rv[:, None], other=0.0, cache_modifier=".cg")
    dec_r = tl.load(prow + KD + VD + hv, mask=rv, other=1.0)
    beta_r = tl.load(prow + KD + VD + HV + hv, mask=rv, other=0.0)

    # new tokens: conv + silu, l2 norm, decay, beta for all T rows at once
    jr = tl.arange(0, TP)
    nv = jr < T
    xq, q2 = _conv_rows(QKV, RING, CW, hk * DK + i, t, jr, nv, s_qkv_t, s_ring_k, KC, RS)
    xk, k2 = _conv_rows(QKV, RING, CW, KD + hk * DK + i, t, jr, nv, s_qkv_t, s_ring_k, KC, RS)
    xv, v2 = _conv_rows(QKV, RING, CW, 2 * KD + hv * DV + jcol, t, jr, nv, s_qkv_t, s_ring_k, KC, RS)
    q2 = q2 / tl.sqrt(tl.sum(q2 * q2, axis=1) + 1e-6)[:, None] * (1.0 / tl.sqrt(DK * 1.0))
    k2 = k2 / tl.sqrt(tl.sum(k2 * k2, axis=1) + 1e-6)[:, None]
    a = tl.load(A + jr * s_ab_t + hv, mask=nv, other=0.0).to(tl.float32) + tl.load(DTB + hv).to(tl.float32)
    sp_a = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))
    dec_n = tl.exp(-tl.exp(tl.load(ALOG + hv).to(tl.float32)) * sp_a)
    beta_n = tl.sigmoid(tl.load(BB + jr * s_ab_t + hv, mask=nv, other=0.0).to(tl.float32))
    nm = nv[:, None]
    rbase = RING + ((t + jr) % RS) * s_ring_k
    tl.store(rbase[:, None] + hk * DK + i[None, :], xq.to(RING.dtype.element_ty), mask=nm & qk_writer)
    tl.store(rbase[:, None] + KD + hk * DK + i[None, :], xk.to(RING.dtype.element_ty), mask=nm & qk_writer)
    tl.store(rbase[:, None] + 2 * KD + hv * DV + jcol[None, :], xv.to(RING.dtype.element_ty), mask=nm)
    pbase = PR + ((t + jr) % RSP) * s_pr
    tl.store(pbase[:, None] + hk * DK + i[None, :], k2, mask=nm & qk_writer)
    tl.store(pbase[:, None] + KD + hv * DV + jcol[None, :], v2, mask=nm)
    tl.store(pbase + KD + VD + hv, dec_n, mask=nv & (c == 0))
    tl.store(pbase + KD + VD + HV + hv, beta_n, mask=nv & (c == 0))

    # the chain
    for r in tl.range(0, rep, loop_unroll_factor=1):  # rolled loops: small code (the I-cache is cold in a decode graph)
        st = _gdn_update(st, _row(k_r, rr, r), _row(v_r, rr, r), tl.sum(tl.where(rr == r, dec_r, 0.0), axis=0),
                         tl.sum(tl.where(rr == r, beta_r, 0.0), axis=0))
    tl.store(s_ptr, st, cache_modifier=".cg")
    for J in tl.range(0, T, loop_unroll_factor=1):
        st = _gdn_update(st, _row(k2, jr, J), _row(v2, jr, J), tl.sum(tl.where(jr == J, dec_n, 0.0), axis=0),
                         tl.sum(tl.where(jr == J, beta_n, 0.0), axis=0))
        o = tl.sum(st * _row(q2, jr, J)[:, None], axis=0)
        tl.store(OWS + J * VD + hv * DV + jcol, o)

    tl.debug_barrier()
    if NCTA > 1:
        arrived = tl.atomic_add(CNT + hv, 1, sem="acq_rel", scope="gpu")
    else:
        arrived = 0
    if arrived == NCTA - 1:
        jj = tl.arange(0, DV)
        rm = nm
        oo = tl.load(OWS + jr[:, None] * VD + hv * DV + jj[None, :], mask=rm, other=0.0, cache_modifier=".cg")
        rstd = 1.0 / tl.sqrt(tl.sum(oo * oo, axis=1) / DV + eps)
        zz = tl.load(Z + jr[:, None] * s_z_t + hv * DV + jj[None, :], mask=rm, other=0.0).to(tl.float32)
        y = oo * rstd[:, None] * tl.load(NW + jj).to(tl.float32)[None, :] * (zz * tl.sigmoid(zz))
        tl.store(OUT + jr[:, None] * s_o_t + hv * DV + jj[None, :], y.to(OUT.dtype.element_ty), mask=rm)
        if NCTA > 1:
            tl.atomic_xchg(CNT + hv, 0)


def gdn_replay2(qkv, z, a, b, pos, rep, ring, pr, state, conv_w, A_log, dt_bias, norm_w, *, out,
                ws: "GdnStepWorkspace", HK=16, HV=32, DK=128, DV=128, eps=1e-6, block_v=16, num_warps=1, rmax=8):
    """gdn_step_replay with hoisted prep (_gdn_replay2_kernel). rmax = the largest rep the caller produces."""
    T = qkv.shape[0]
    RS, C = ring.shape
    KC = conv_w.shape[1]
    RSP = pr.shape[0]
    assert T <= 8 and RS >= KC - 1 + T and RSP >= rmax + T and pr.shape[1] == pr_width(HK, HV, DK, DV)
    assert ws.ows.numel() >= T * HV * DV
    assert qkv.stride(1) == 1 and z.stride(1) == 1 and a.stride(0) == b.stride(0) and ring.stride(1) == 1
    _gdn_replay2_kernel[(DV // block_v, HV)](
        qkv, z, a, b, pos, rep, ring, pr, state, conv_w, A_log, dt_bias, norm_w, out, ws.ows, ws.cnt,
        qkv.stride(0), z.stride(0), a.stride(0), ring.stride(0), pr.stride(0), out.stride(0), eps,
        HK=HK, HV=HV, DK=DK, DV=DV, KC=KC, RS=RS, RSP=RSP, T=T, BV=block_v, TP=8,  # fixed tile: same rounding for any T
        RM=rmax, RMP=max(2, triton.next_power_of_2(rmax)), num_warps=num_warps)
    return out


def ring_from_hf(conv_hf: torch.Tensor, t: int, RS: int) -> torch.Tensor:
    """HF/reference conv state [C, K-1] (column j = x_{t-(K-1)+j}) -> ring [RS, C] fp16 (slot = time % RS)."""
    C, Km1 = conv_hf.shape
    ring = torch.zeros(RS, C, device=conv_hf.device, dtype=torch.float16)
    for j in range(Km1):
        ring[(t - Km1 + j) % RS] = conv_hf[:, j]
    return ring


# ----------------------------------------------------------------------------- MTP input
@triton.jit
def _mtp_prep_kernel(X, TOK, EMB, WF, WH, WE, OUT, s_x, s_o, N, eps, offset, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.arange(0, BLOCK)
    m = n < N
    x = tl.load(X + row * s_x + n, mask=m, other=0.0).to(tl.float32)
    hn = x / tl.sqrt(tl.sum(x * x, axis=0) / N + eps) * (offset + tl.load(WF + n, mask=m, other=0.0).to(tl.float32))
    hn = hn.to(tl.float16).to(tl.float32)  # the model's normed hidden (rounded like the reference)
    hh = hn / tl.sqrt(tl.sum(hn * hn, axis=0) / N + eps) * (offset + tl.load(WH + n, mask=m, other=0.0).to(tl.float32))
    tok = tl.load(TOK + row).to(tl.int64)
    e = tl.load(EMB + tok * N + n, mask=m, other=0.0).to(tl.float32)
    en = e / tl.sqrt(tl.sum(e * e, axis=0) / N + eps) * (offset + tl.load(WE + n, mask=m, other=0.0).to(tl.float32))
    tl.store(OUT + row * s_o + n, en.to(OUT.dtype.element_ty), mask=m)
    tl.store(OUT + row * s_o + N + n, hh.to(OUT.dtype.element_ty), mask=m)


def mtp_prep(x, tok, emb, w_final, w_hidden, w_emb, *, out, eps=1e-6, offset=1.0):
    """x [T, d] residual stream after the last main layer, tok [T] token ids (t_{i+1}), emb [V, d] fp16.
    out [T, 2d] = [norm_e(emb[tok]) ; norm_h(norm_final(x))]."""
    T, N = x.shape
    _mtp_prep_kernel[(T,)](x, tok, emb, w_final, w_hidden, w_emb, out, x.stride(0), out.stride(0), N, eps, offset,
                           BLOCK=triton.next_power_of_2(N), num_warps=8)
    return out


# ----------------------------------------------------------------------------- argmax + bookkeeping
@triton.jit
def _argmax_partial_kernel(L, PV, PI, s_l, V, NCH, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(L + row * s_l + n, mask=n < V, other=float("-inf")).to(tl.float32)
    mx = tl.max(x, axis=0)
    idx = tl.min(tl.where(x == mx, n, 2147483647), axis=0)
    tl.store(PV + row * NCH + ch, mx)
    tl.store(PI + row * NCH + ch, idx)


@triton.jit
def _argmax_final(PV, PI, row, NCH, BLOCK_C: tl.constexpr):
    c = tl.arange(0, BLOCK_C)
    m = c < NCH
    v = tl.load(PV + row * NCH + c, mask=m, other=float("-inf"))
    ix = tl.load(PI + row * NCH + c, mask=m, other=2147483647)
    mx = tl.max(v, axis=0)
    return tl.min(tl.where(v == mx, ix, 2147483647), axis=0)


@triton.jit
def _decode_finalize_kernel(PV, PI, NCH, TOK, POS, OUTBUF, NOUT, CAP, BLOCK_C: tl.constexpr):
    """Plain decode: next token -> TOK[0], appended to OUTBUF; pos += 1."""
    y = _argmax_final(PV, PI, 0, NCH, BLOCK_C)
    tl.store(TOK, y.to(tl.int64))
    n = tl.load(NOUT)
    tl.store(OUTBUF + n % CAP, y.to(tl.int64))
    tl.store(NOUT, n + 1)
    tl.store(POS, tl.load(POS) + 1)


@triton.jit
def _verify_accept_kernel(PV, PI, NCH, TOK, MTOK, ACC, OUTBUF, NOUT, CAP, BLOCK_C: tl.constexpr):
    """Verify of [x, d]: y0 = argmax row 0 (token after x), y1 = argmax row 1. accept = (y0 == d).
    Emits y0 (+ y1 if accepted); MTP rows get tokens (y0, y1)."""
    y0 = _argmax_final(PV, PI, 0, NCH, BLOCK_C).to(tl.int64)
    y1 = _argmax_final(PV, PI, 1, NCH, BLOCK_C).to(tl.int64)
    d = tl.load(TOK + 1)
    acc = (y0 == d).to(tl.int32)
    tl.store(ACC, acc)
    tl.store(MTOK, y0)
    tl.store(MTOK + 1, y1)
    n = tl.load(NOUT)
    tl.store(OUTBUF + n % CAP, y0)
    tl.store(OUTBUF + (n + 1) % CAP, y1, mask=acc == 1)
    tl.store(NOUT, n + 1 + acc)


@triton.jit
def _spec_finalize_kernel(PV, PI, NCH, TOK, MTOK, ACC, POS, CUR, STATS, BLOCK_C: tl.constexpr):
    """After the MTP head: draft = argmax of MTP row `acc`; pending = y_acc; pos += 1 + acc; cur ^= acc."""
    acc = tl.load(ACC)
    y = _argmax_final(PV, PI, acc, NCH, BLOCK_C)
    tl.store(TOK + 1, y.to(tl.int64))
    tl.store(TOK, tl.load(MTOK + acc))
    tl.store(POS, tl.load(POS) + 1 + acc)
    tl.store(CUR, tl.load(CUR) ^ acc)
    tl.store(STATS, tl.load(STATS) + 1)          # verify steps
    tl.store(STATS + 1, tl.load(STATS + 1) + acc)  # accepted drafts


class ArgmaxWorkspace:
    BLOCK = 4096

    def __init__(self, T, V, device="cuda"):
        self.V, self.nch = V, triton.cdiv(V, self.BLOCK)
        self.pv = torch.empty(T, self.nch, device=device, dtype=torch.float32)
        self.pi = torch.empty(T, self.nch, device=device, dtype=torch.int32)
        self.pm = torch.empty(T, self.nch, device=device, dtype=torch.float32)  # confidence partials (drafter)
        self.ps = torch.empty(T, self.nch, device=device, dtype=torch.float32)
        self.block_c = triton.next_power_of_2(self.nch)


def argmax_partial(logits, ws: ArgmaxWorkspace):
    T = logits.shape[0]
    _argmax_partial_kernel[(T, ws.nch)](logits, ws.pv, ws.pi, logits.stride(0), ws.V, ws.nch, BLOCK=ws.BLOCK,
                                        num_warps=8)


def decode_finalize(ws, tok, pos, outbuf, nout):
    _decode_finalize_kernel[(1,)](ws.pv, ws.pi, ws.nch, tok, pos, outbuf, nout, outbuf.numel(), BLOCK_C=ws.block_c,
                                  num_warps=1)


def verify_accept(ws, tok, mtok, acc, outbuf, nout):
    _verify_accept_kernel[(1,)](ws.pv, ws.pi, ws.nch, tok, mtok, acc, outbuf, nout, outbuf.numel(),
                                BLOCK_C=ws.block_c, num_warps=1)


def spec_finalize(ws, tok, mtok, acc, pos, cur, stats):
    _spec_finalize_kernel[(1,)](ws.pv, ws.pi, ws.nch, tok, mtok, acc, pos, cur, stats, BLOCK_C=ws.block_c,
                                num_warps=1)


# ----------------------------------------------------------------------------- multi-token speculation (MTP-k)
# Device scalars of a speculative cycle (all int32 unless noted):
#   POS  main position of tok[0];  REP  GDN tokens to replay;  ACC  accepted drafts of the last verify;
#   MPOS MTP chain position (= POS + ACC after the verify, + 1 per draft);  SEED / INVT (fp32) sampling.
# Sampling = Gumbel-max with noise g(seed, position, token id) shared by drafter and verifier ("coupled"):
#   y = argmax_v (logit_v / temperature + g(seed, p, v)) is an exact sample of softmax(logit / temperature), and a
#   draft for position p uses the same g(seed, p, .), so it is accepted whenever it equals the target's sample.

@triton.jit
def _mix32(x):
    """lowbias32 (C. Wellons) on int64 lanes holding uint32 values."""
    M: tl.constexpr = 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & M
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & M
    x = x ^ (x >> 16)
    return x


@triton.jit
def _gumbel(seed, p, tok):
    """Gumbel(0, 1) noise for (seed, position p, token ids tok): two hash rounds -> 24-bit uniform in (0, 1)."""
    M: tl.constexpr = 0xFFFFFFFF
    h = _mix32((seed.to(tl.int64) * 0x9E3779B1 + p.to(tl.int64)) & M)
    h = _mix32((h ^ (tok.to(tl.int64) * 0x85EBCA77)) & M)
    u = ((h >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
    return -tl.log(-tl.log(u))


@triton.jit
def _sample_partial_kernel(L, PV, PI, s_l, V, NCH, POSP, pos_off, SEED, INVT, IDMAP, PM, PS, BLOCK: tl.constexpr,
                           SAMPLE: tl.constexpr, HAS_MAP: tl.constexpr, CONF: tl.constexpr, SALT: tl.constexpr = 0):
    """Per (row, chunk): max and argmax of logits (SAMPLE: logits * invT + gumbel(seed, pos + pos_off + row, id))."""
    row = tl.program_id(0)
    ch = tl.program_id(1)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < V
    x = tl.load(L + row * s_l + n, mask=nm, other=float("-inf")).to(tl.float32)
    if CONF:  # chunk max and sum exp of the (tempered) logits: the drafter's softmax, for the confidence cut-off
        xc = x * tl.load(INVT) if SAMPLE else x
        mc = tl.max(xc, axis=0)
        tl.store(PM + row * NCH + ch, mc)
        tl.store(PS + row * NCH + ch, tl.sum(tl.exp(xc - mc), axis=0))
    if SAMPLE:
        if HAS_MAP:
            tid = tl.load(IDMAP + n, mask=nm, other=0)
        else:
            tid = n
        p = tl.load(POSP) + pos_off + row
        x = x * tl.load(INVT) + _gumbel(tl.load(SEED) ^ SALT, p, tid)
        x = tl.where(nm, x, float("-inf"))
    mx = tl.max(x, axis=0)
    idx = tl.min(tl.where(x == mx, n, 2147483647), axis=0)
    tl.store(PV + row * NCH + ch, mx)
    tl.store(PI + row * NCH + ch, idx)


def sample_partial(logits, ws: "ArgmaxWorkspace", pos, pos_off: int, seed=None, invt=None, idmap=None,
                   sample: bool = False, conf: bool = False, salt: int = 0):
    """Greedy (sample=False) or Gumbel-max sampled per-chunk argmax of logits [T, V'] (row r predicts the token at
    position pos + pos_off + r; idmap [V'] maps columns to token ids for the noise; salt != 0: the independent
    noise stream seed ^ salt, see the speculative-sampling section)."""
    T = logits.shape[0]
    _sample_partial_kernel[(T, ws.nch)](logits, ws.pv, ws.pi, logits.stride(0), ws.V, ws.nch, pos, pos_off,
                                        seed if seed is not None else pos, invt if invt is not None else logits,
                                        idmap if idmap is not None else pos, ws.pm, ws.ps, BLOCK=ws.BLOCK,
                                        SAMPLE=sample, HAS_MAP=idmap is not None, CONF=conf, SALT=salt, num_warps=8)


def gumbel_torch(seed: int, p: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
    """Host/torch replica of `_gumbel` (int64 math), for tests and prefill."""
    M = 0xFFFFFFFF

    def mix(x):
        x = x ^ (x >> 16)
        x = (x * 0x7FEB352D) & M
        x = x ^ (x >> 15)
        x = (x * 0x846CA68B) & M
        return x ^ (x >> 16)
    h = mix((int(seed) * 0x9E3779B1 + p.long()) & M)
    h = mix((h ^ (tok.long() * 0x85EBCA77)) & M)
    u = ((h >> 8).float() + 0.5) * (1.0 / 16777216.0)
    return -torch.log(-torch.log(u))


@triton.jit
def _plain_finalize_kernel(PV, PI, NCH, TOK, POS, REP, OUTBUF, NOUT, CAP, BLOCK_C: tl.constexpr):
    """Plain step on the replay path: next token -> TOK[0] and OUTBUF; pos += 1; rep = 1."""
    y = _argmax_final(PV, PI, 0, NCH, BLOCK_C)
    tl.store(TOK, y.to(tl.int64))
    n = tl.load(NOUT)
    tl.store(OUTBUF + n % CAP, y.to(tl.int64))
    tl.store(NOUT, n + 1)
    tl.store(POS, tl.load(POS) + 1)
    tl.store(REP, 1)


def plain_finalize(ws, tok, pos, rep, outbuf, nout):
    _plain_finalize_kernel[(1,)](ws.pv, ws.pi, ws.nch, tok, pos, rep, outbuf, nout, outbuf.numel(),
                                 BLOCK_C=ws.block_c, num_warps=1)


@triton.jit
def _verify_k_kernel(PV, PI, NCH, TOK, MTOK, ACC, POS, MPOS, OUTBUF, NOUT, CAP, STATS, NV, STOP,
                     T: tl.constexpr, BLOCK_C: tl.constexpr):
    """Verify of [x, d_1..d_{T-1}]: y_j = target token after input j. a = length of the accepted prefix
    (d_{j+1} == y_j). Emits y_0..y_a; MTOK = y (MTP catch-up rows); TOK[0] = y_a (pending); MPOS = POS + a.
    STATS: [0] cycles, [1] accepted, [2 + j] drafts verified at position j + 1, [18 + j] accepted at j + 1."""
    n = tl.load(NOUT)
    alive = n >= 0
    a = n * 0
    last = tl.load(TOK).to(tl.int64)
    nv = tl.load(NV)  # valid drafts (confidence cut-off / n-gram override); drafts >= nv are never accepted
    for j in tl.static_range(T):
        y = _argmax_final(PV, PI, j, NCH, BLOCK_C).to(tl.int64)
        tl.store(MTOK + j, y)
        tl.store(OUTBUF + (n + j) % CAP, y, mask=alive)
        last = tl.where(alive, y, last)
        if j < T - 1:
            d = tl.load(TOK + j + 1)
            alive = alive & (j < nv)
            tl.store(STATS + 2 + j, tl.load(STATS + 2 + j) + alive.to(tl.int64))
            alive = alive & (d == y)
            tl.store(STATS + 18 + j, tl.load(STATS + 18 + j) + alive.to(tl.int64))
            a += alive.to(tl.int32)
    tl.store(ACC, a)
    tl.store(NOUT, n + 1 + a)
    tl.store(TOK, last)
    tl.store(MPOS, tl.load(POS) + a)
    tl.store(STATS, tl.load(STATS) + 1)
    tl.store(STATS + 1, tl.load(STATS + 1) + a.to(tl.int64))
    tl.store(STATS + 34, tl.load(STATS + 34) + nv.to(tl.int64))  # drafts proposed (valid)
    tl.store(STOP, 0)


def verify_k(ws, tok, mtok, acc, pos, mpos, outbuf, nout, stats, nv, stop, T: int):
    _verify_k_kernel[(1,)](ws.pv, ws.pi, ws.nch, tok, mtok, acc, pos, mpos, outbuf, nout, outbuf.numel(), stats,
                           nv, stop, T=T, BLOCK_C=ws.block_c, num_warps=1)


@triton.jit
def _gather_row_kernel(ACC, X, Y, s_x, s_y, N, BLOCK: tl.constexpr):
    """Y[0] = X[acc] (row gather by a device index; in place when Y aliases X is fine: acc row -> row 0)."""
    a = tl.load(ACC)
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    v = tl.load(X + a * s_x + off, mask=m)
    tl.store(Y + off, v, mask=m)


def gather_row(acc, x, y):
    """y[0, :] = x[acc, :] (x, y [*, N] fp16, y may alias x)."""
    N = x.shape[1]
    BLOCK = 1024
    _gather_row_kernel[(triton.cdiv(N, BLOCK),)](acc, x, y, x.stride(0), y.stride(0), N, BLOCK=BLOCK, num_warps=4)


@triton.jit
def _draft_finalize_kernel(PV, PI, PM, PS, NCH, LG, INVT, IDMAP, TOK, i, MPOS, POS, REP, ACC, NV, STOP, PMIN, DP,
                           HAS_MAP: tl.constexpr, LAST: tl.constexpr, CUT: tl.constexpr, SAMPLE: tl.constexpr,
                           STOREP: tl.constexpr, BLOCK_C: tl.constexpr):
    """Draft i (1-based): TOK[i] = id of the argmax; MPOS += 1. CUT (i >= 2): if the drafter's probability of the
    token is < PMIN (or an earlier draft was cut), STOP = 1 and the draft is not counted (NV = valid drafts; the
    following chain steps skip their weight / cache streams on STOP). LAST: the cycle ends (pos += acc + 1,
    rep = acc + 1)."""
    yi = _argmax_final(PV, PI, 0, NCH, BLOCK_C)
    y = yi
    if HAS_MAP:
        y = tl.load(IDMAP + yi)
    tl.store(TOK + i, y.to(tl.int64))
    tl.store(MPOS, tl.load(MPOS) + 1)
    if CUT or STOREP:
        c = tl.arange(0, BLOCK_C)
        cm = c < NCH
        m = tl.load(PM + c, mask=cm, other=float("-inf"))
        M = tl.max(m, axis=0)
        Z = tl.sum(tl.where(cm, tl.load(PS + c, mask=cm, other=0.0) * tl.exp(m - M), 0.0), axis=0)
        lg = tl.load(LG + yi).to(tl.float32)
        if SAMPLE:
            lg = lg * tl.load(INVT)
        p = tl.exp(lg - M) / Z
        if STOREP:                                  # drafter probability of draft i (per-cycle verify-width policy)
            tl.store(DP + i, p)
        if CUT:
            stop = tl.load(STOP)
            ok = (stop == 0) & (p >= tl.load(PMIN))
            tl.store(NV, tl.where(ok, i, tl.load(NV)))
            tl.store(STOP, tl.where(ok, 0, 1))
        else:
            tl.store(NV, i)
    else:
        tl.store(NV, i)
    if LAST:
        a = tl.load(ACC)
        tl.store(POS, tl.load(POS) + a + 1)
        tl.store(REP, a + 1)


def draft_finalize(ws, idmap, tok, i: int, mpos, pos, rep, acc, last: bool, nv, stop=None, pmin=None, logits=None,
                   invt=None, sample: bool = False, dprob=None):
    """dprob: optional fp32 [>= i + 1] buffer; stores the drafter's probability of draft i at dprob[i] (needs the
    confidence partials of sample_partial(conf=True) for this draft)."""
    cut = stop is not None and i >= 2
    _draft_finalize_kernel[(1,)](ws.pv, ws.pi, ws.pm, ws.ps, ws.nch, logits if logits is not None else ws.pv,
                                 invt if invt is not None else ws.pv, idmap if idmap is not None else tok, tok, i,
                                 mpos, pos, rep, acc, nv, stop if stop is not None else nv,
                                 pmin if pmin is not None else ws.pv, dprob if dprob is not None else ws.pv,
                                 HAS_MAP=idmap is not None, LAST=last, CUT=cut,
                                 SAMPLE=sample, STOREP=dprob is not None, BLOCK_C=ws.block_c, num_warps=1)


# ----------------------------------------------------------------------------- exact speculative sampling
# Opt-in verifier for temperature > 0 (`FastModel.generate_spec(sampling="spec" | "spec1")`, docs/spec_sampling.md):
# Leviathan / Chen et al. speculative sampling instead of the Gumbel-max coupling above. Per verify row j (target
# p_j = softmax(logits_j / T)) with draft d = TOK[j + 1] drawn from q_j (QD[j + 1] = q_j(d); "spec1": the drafter is
# deterministic, q = one-hot, QD = 1): accept iff u_j < p_j(d) / q_j(d) with u_j = uniform(seed, position, SALT_U);
# at the first rejection emit a sample of the residual norm(max(0, p_j - q_j)) (Gumbel-max over log max(0, p - q)
# with noise g(seed ^ SALT_V, position, id)); after the last accepted draft emit a sample of p_{T-1} (same noise).
# The drafter samples with g(seed ^ SALT_D, ., .) so that no noise is shared between drafter and verifier.
# Pass 1 (`spec_stats`): per (row, chunk) max and sum-exp of the tempered logits. Pass 2 (`spec_residual`): per
# (row, chunk) Gumbel-max partials of the residual scores. `verify_spec`: one program, acceptance chain + bookkeeping
# (same contract as `verify_k`). `draft_q`: q_i over the draft head (QBUF[i]) and q_i(d_i) (QD[i]) after a draft step.
SALT_U = tl.constexpr(0x3C6EF372)
SALT_V = tl.constexpr(0x1B873593)
SALT_D = tl.constexpr(0x7F4A7C15)


@triton.jit
def _uniform(seed, p, salt):
    """Uniform(0, 1) (24-bit) for (seed, position p, salt): same hash family as `_gumbel`."""
    M: tl.constexpr = 0xFFFFFFFF
    h = _mix32((seed.to(tl.int64) * 0x9E3779B1 + p.to(tl.int64)) & M)
    h = _mix32((h ^ salt) & M)
    return ((h >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)


@triton.jit
def _row_mz(PM, PS, row, NCH, BLOCK_C: tl.constexpr):
    """(max, sum exp(x - max)) of a row from its per-chunk partials."""
    c = tl.arange(0, BLOCK_C)
    cm = c < NCH
    m = tl.load(PM + row * NCH + c, mask=cm, other=float("-inf"))
    M = tl.max(m, axis=0)
    Z = tl.sum(tl.where(cm, tl.load(PS + row * NCH + c, mask=cm, other=0.0) * tl.exp(m - M), 0.0), axis=0)
    return M, Z


@triton.jit
def _spec_stats_kernel(L, PM, PS, s_l, V, NCH, INVT, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < V
    x = tl.load(L + row * s_l + n, mask=nm, other=float("-inf")).to(tl.float32) * tl.load(INVT)
    mc = tl.max(x, axis=0)
    tl.store(PM + row * NCH + ch, mc)
    tl.store(PS + row * NCH + ch, tl.sum(tl.where(nm, tl.exp(x - mc), 0.0), axis=0))


@triton.jit
def _spec_residual_kernel(L, PM, PS, PV, PI, s_l, V, NCH, POSP, pos_off, SEED, INVT, TOK, NV, QBUF, s_q, SLOT, VD,
                          T: tl.constexpr, BLOCK: tl.constexpr, BLOCK_C: tl.constexpr, HAS_Q: tl.constexpr,
                          HAS_MAP: tl.constexpr):
    """Per (row j, chunk): max / argmax of log r_j(v) + g(seed ^ SALT_V, pos + pos_off + j, v) with
    r_j = max(0, p_j - q_j) and r_j(d_{j+1}) = 0 for rows with a valid draft (j < min(T - 1, NV)); rows without a
    draft score log p_j + g (a plain sample of p_j)."""
    row = tl.program_id(0)
    ch = tl.program_id(1)
    M, Z = _row_mz(PM, PS, row, NCH, BLOCK_C)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < V
    x = tl.load(L + row * s_l + n, mask=nm, other=float("-inf")).to(tl.float32) * tl.load(INVT)
    p = tl.exp(x - M) / Z
    has_d = (row < T - 1) & (row < tl.load(NV))
    d = tl.load(TOK + tl.minimum(row + 1, T - 1))
    d = tl.where(has_d, d, -1)
    if HAS_Q:
        if HAS_MAP:
            s = tl.load(SLOT + n, mask=nm, other=-1)
        else:
            s = tl.where(n < VD, n, -1)
        q = tl.load(QBUF + (row + 1) * s_q + tl.maximum(s, 0), mask=nm & (s >= 0) & has_d, other=0.0)
        r = tl.maximum(p - q, 0.0)
    else:
        r = p
    r = tl.where(nm & (n != d), r, 0.0)
    seed = tl.load(SEED) ^ SALT_V
    pp = tl.load(POSP) + pos_off + row
    sc = tl.where(r > 0.0, tl.log(r) + _gumbel(seed, pp, n), float("-inf"))
    mx = tl.max(sc, axis=0)
    idx = tl.min(tl.where(sc == mx, n, 2147483647), axis=0)
    tl.store(PV + row * NCH + ch, mx)
    tl.store(PI + row * NCH + ch, idx)


@triton.jit
def _verify_spec_kernel(L, s_l, PV, PI, PM, PS, NCH, INVT, SEED, TOK, QD, MTOK, ACC, POS, MPOS, OUTBUF, NOUT, CAP,
                        STATS, NV, STOP, T: tl.constexpr, BLOCK_C: tl.constexpr):
    """Speculative-sampling verify of [x, d_1..d_{T-1}] (contract of `_verify_k_kernel`): row j accepts d_{j+1}
    iff u_j * q_j(d) < p_j(d); the emitted token of the first rejected row (or of row T - 1 after T - 1 accepts) is
    the residual / target sample reduced from PV / PI. STATS as in `_verify_k_kernel`."""
    n = tl.load(NOUT)
    alive = n >= 0
    a = n * 0
    last = tl.load(TOK).to(tl.int64)
    nv = tl.load(NV)
    pos = tl.load(POS)
    invt = tl.load(INVT)
    seed = tl.load(SEED)
    for j in tl.static_range(T):
        cand = _argmax_final(PV, PI, j, NCH, BLOCK_C)
        if j < T - 1:
            d = tl.load(TOK + j + 1)
            M, Z = _row_mz(PM, PS, j, NCH, BLOCK_C)
            pd = tl.exp(tl.load(L + j * s_l + d).to(tl.float32) * invt - M) / Z
            qd = tl.load(QD + j + 1)
            u = _uniform(seed, pos + 1 + j, SALT_U)
            valid = alive & (j < nv)
            tl.store(STATS + 2 + j, tl.load(STATS + 2 + j) + valid.to(tl.int64))
            acc = valid & (u * qd < pd)
            y = tl.where(acc, d, tl.where(cand == 2147483647, d, cand.to(tl.int64)))
            tl.store(MTOK + j, y)
            tl.store(OUTBUF + (n + j) % CAP, y, mask=alive)
            last = tl.where(alive, y, last)
            alive = acc
            tl.store(STATS + 18 + j, tl.load(STATS + 18 + j) + alive.to(tl.int64))
            a += alive.to(tl.int32)
        else:
            y = tl.where(cand == 2147483647, last, cand.to(tl.int64))
            tl.store(MTOK + j, y)
            tl.store(OUTBUF + (n + j) % CAP, y, mask=alive)
            last = tl.where(alive, y, last)
    tl.store(ACC, a)
    tl.store(NOUT, n + 1 + a)
    tl.store(TOK, last)
    tl.store(MPOS, pos + a)
    tl.store(STATS, tl.load(STATS) + 1)
    tl.store(STATS + 1, tl.load(STATS + 1) + a.to(tl.int64))
    tl.store(STATS + 34, tl.load(STATS + 34) + nv.to(tl.int64))
    tl.store(STOP, 0)


@triton.jit
def _draft_q_kernel(LD, PV, PI, PM, PS, NCH, INVT, QBUF, QD, i, VD, BLOCK: tl.constexpr, BLOCK_C: tl.constexpr):
    """After draft step i (sample_partial with conf=True on the draft head logits LD [VD]): QBUF[i] = softmax(LD /
    T) over the head slots, QD[i] = that probability at the drafted slot (argmax of the Gumbel partials)."""
    ch = tl.program_id(0)
    M, Z = _row_mz(PM, PS, 0, NCH, BLOCK_C)
    n = ch * BLOCK + tl.arange(0, BLOCK)
    nm = n < VD
    x = tl.load(LD + n, mask=nm, other=float("-inf")).to(tl.float32) * tl.load(INVT)
    q = tl.where(nm, tl.exp(x - M) / Z, 0.0)
    tl.store(QBUF + i * VD + n, q, mask=nm)
    yi = _argmax_final(PV, PI, 0, NCH, BLOCK_C)
    qs = tl.sum(tl.where(n == yi, q, 0.0), axis=0)
    tl.store(QD + i, qs, mask=(yi // BLOCK) == ch)


def spec_stats(logits, ws: "ArgmaxWorkspace", invt):
    """Pass 1: per-(row, chunk) max / sum-exp of logits * invt into ws.pm / ws.ps."""
    T = logits.shape[0]
    _spec_stats_kernel[(T, ws.nch)](logits, ws.pm, ws.ps, logits.stride(0), ws.V, ws.nch, invt, BLOCK=ws.BLOCK,
                                    num_warps=8)


def spec_residual(logits, ws: "ArgmaxWorkspace", pos, pos_off: int, seed, invt, tok, nv, qbuf=None, slotmap=None,
                  vd: int = 0, T: int | None = None):
    """Pass 2: residual-sample partials (ws.pv / ws.pi). qbuf [>= T, VD] fp32 = the drafts' q over the draft head
    (None: one-hot drafts); slotmap [V] int32 token id -> head slot or -1 (None: head = ids [0, vd))."""
    T = T or logits.shape[0]
    has_q = qbuf is not None
    _spec_residual_kernel[(T, ws.nch)](logits, ws.pm, ws.ps, ws.pv, ws.pi, logits.stride(0), ws.V, ws.nch, pos,
                                       pos_off, seed, invt, tok, nv, qbuf if has_q else ws.pv,
                                       qbuf.stride(0) if has_q else 0, slotmap if slotmap is not None else tok,
                                       vd, T=T, BLOCK=ws.BLOCK, BLOCK_C=ws.block_c, HAS_Q=has_q,
                                       HAS_MAP=slotmap is not None, num_warps=8)


def verify_spec(logits, ws, invt, seed, tok, qd, mtok, acc, pos, mpos, outbuf, nout, stats, nv, stop, T: int):
    _verify_spec_kernel[(1,)](logits, logits.stride(0), ws.pv, ws.pi, ws.pm, ws.ps, ws.nch, invt, seed, tok, qd,
                              mtok, acc, pos, mpos, outbuf, nout, outbuf.numel(), stats, nv, stop, T=T,
                              BLOCK_C=ws.block_c, num_warps=1)


def draft_q(logits_d, ws: "ArgmaxWorkspace", invt, qbuf, qd, i: int):
    VD = logits_d.shape[-1]
    assert qbuf.shape[1] == VD and qbuf.stride(0) == VD
    _draft_q_kernel[(ws.nch,)](logits_d, ws.pv, ws.pi, ws.pm, ws.ps, ws.nch, invt, qbuf, qd, i, VD, BLOCK=ws.BLOCK,
                               BLOCK_C=ws.block_c, num_warps=8)
