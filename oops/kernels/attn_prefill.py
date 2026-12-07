"""Causal flash-attention prefill against the KV cache, GQA-packed (sm_86, Triton tl.dot -> mma.sync, fp32 softmax).

    o = attn_prefill(q, k_cache, v_cache, s0, scale)   # q [B, T, H, D] at positions s0 .. s0+T-1; cache holds 0..s0+T-1

* GQA packing: the G = H / KVH query heads of one KV head form the M dimension together with the T queries (row
  m = t * G + g), so each K/V tile is read once per G heads (G = 8 for Qwen3.6-35B: 8x less K/V traffic than one
  CTA per query head).
* Bottom-right causal alignment (query t sees keys 0 .. s0 + t), chunked prefill friendly; key blocks fully visible
  to every row of the tile skip the mask (two-phase loop).
* Online softmax in fp32 (exp2, scale * log2 e folded), P rounded to fp16 for the PV mma, fp32 accumulator,
  output rounded to fp16 once.
"""
from __future__ import annotations

import json
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_tile(acc, m_i, l_i, q, kp, vp, stride_kn, stride_vn, n_lo, n_hi, qpos, Lk, qk_scale,
               MASK: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    for n0 in range(n_lo, n_hi, BN):
        kn = n0 + offs_n
        kv_ok = kn < Lk
        k = tl.load(kp + kn[None, :].to(tl.int64) * stride_kn + offs_d[:, None], mask=kv_ok[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale                                    # [BM, BN], log2 units
        if MASK:
            s = tl.where((kn[None, :] <= qpos[:, None]) & kv_ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vp + kn[:, None].to(tl.int64) * stride_vn + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new
    return acc, m_i, l_i


@triton.jit
def attn_prefill_kernel(Q, Kc, Vc, O, s0, T, KVH,
                        sq_b, sq_t, sq_h, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, so_b, so_t, so_h,
                        qk_scale, G: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // KVH
    kvh = bh % KVH
    offs_m = pid_m * BM + tl.arange(0, BM)
    t = offs_m // G
    g = offs_m % G
    rmask = t < T
    offs_d = tl.arange(0, D)
    head = kvh * G + g
    qrow = b.to(tl.int64) * sq_b + t.to(tl.int64) * sq_t + head.to(tl.int64) * sq_h
    q = tl.load(Q + qrow[:, None] + offs_d[None, :], mask=rmask[:, None], other=0.0)
    qpos = s0 + t
    Lk = s0 + T
    kp = Kc + b.to(tl.int64) * sk_b + kvh.to(tl.int64) * sk_h
    vp = Vc + b.to(tl.int64) * sv_b + kvh.to(tl.int64) * sv_h
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    t_lo = (pid_m * BM) // G
    t_hi = tl.minimum((pid_m * BM + BM - 1) // G, T - 1)
    full = ((s0 + t_lo + 1) // BN) * BN                        # keys [0, full) visible to every row of the tile
    hi = s0 + t_hi + 1
    acc, m_i, l_i = _attn_tile(acc, m_i, l_i, q, kp, vp, sk_n, sv_n, 0, full, qpos, Lk, qk_scale, False, BN, D)
    acc, m_i, l_i = _attn_tile(acc, m_i, l_i, q, kp, vp, sk_n, sv_n, full, hi, qpos, Lk, qk_scale, True, BN, D)
    l_i = tl.where(l_i > 0, l_i, 1.0)
    o = acc / l_i[:, None]
    orow = b.to(tl.int64) * so_b + t.to(tl.int64) * so_t + head.to(tl.int64) * so_h
    tl.store(O + orow[:, None] + offs_d[None, :], o.to(tl.float16), mask=rmask[:, None])


CFG = {"BM": 64, "BN": 32, "num_warps": 4, "num_stages": 2}
TUNE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "tuning", "attn_prefill.json")
_TUNED = None


def _tuned() -> dict:
    """data/tuning/attn_prefill.json {"D<d>G<g>": cfg} (scripts/prefill/tune_qgemm.py --attn), else CFG."""
    global _TUNED
    if _TUNED is None:
        _TUNED = {}
        if os.path.exists(TUNE_PATH):
            with open(TUNE_PATH) as f:
                _TUNED = json.load(f)
    return _TUNED


def attn_prefill(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, s0: int, scale: float,
                 cfg: dict | None = None) -> torch.Tensor:
    """q [B, T, H, D] fp16 (positions s0 .. s0+T-1); k/v_cache [B, KVH, S, D] fp16 with rows 0 .. s0+T-1 written.
    Returns o [B, T, H, D] fp16."""
    B, T, H, D = q.shape
    KVH = k_cache.shape[1]
    G = H // KVH
    assert q.dtype == torch.float16 and k_cache.dtype == torch.float16 and q.stride(-1) == 1
    assert k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    c = {**CFG, **_tuned().get(f"D{D}G{G}", {}), **(cfg or {})}
    o = torch.empty(B, T, H, D, dtype=torch.float16, device=q.device)
    grid = (triton.cdiv(T * G, c["BM"]), B * KVH)
    attn_prefill_kernel[grid](q, k_cache, v_cache, o, s0, T, KVH,
                              q.stride(0), q.stride(1), q.stride(2), k_cache.stride(0), k_cache.stride(1),
                              k_cache.stride(2), v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                              o.stride(0), o.stride(1), o.stride(2), scale * 1.4426950408889634,
                              G=G, D=D, BM=c["BM"], BN=c["BN"], num_warps=c["num_warps"], num_stages=c["num_stages"])
    return o
