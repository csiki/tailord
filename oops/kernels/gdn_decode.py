"""Gated DeltaNet recurrent decode step (Qwen3.5 linear-attention layer) for the RTX 3090 Ti, B = 1..8.

One kernel, grid (DV / (BLOCK_V * NB), B * HV). CTA (c, b, hv) owns NB column tiles of width BV of
the fp32 state S[b, hv] (DK x DV, HF layout [B, HV, DK, DV]) and processes them in order, loading
tile n+1 before computing / storing tile n so reads and write-backs overlap; the delta rule is
column-separable:

    q, k  = l2norm(silu(conv(q/k channels of k-head hv // (HV/HK))))      (recomputed per CTA, ~1 KB)
    v     = silu(conv(v channels of this column block))
    S    <- exp(g) * S,  g = -exp(A_log) * softplus(a + dt_bias)
    S    <- S + k (beta * (v - S^T k))^T,  beta = sigmoid(b)
    o     = S^T (q / sqrt(DK))
then the gated RMSNorm over the whole head (o * rstd * w * silu(z)). With several column blocks
per head, each CTA writes its o block to a small fp32 workspace and bumps a per-head arrival counter
(acq_rel, gpu scope); the last CTA to arrive normalises the head, stores it and resets the counter
(self-cleaning, CUDA-graph safe).

Short conv state as a ring buffer: conv_ring[b, s % KC, c] holds input x_s of channel c. At step
t = steps[b] (tokens already processed) the taps read slots (t-KC+1 .. t-1) % KC and the new input
goes to slot t % KC, which no CTA reads in the same step, so many CTAs can share q/k channels
without a race and no extra launch is needed. `steps` is not modified (the runtime advances it
together with the attention `pos`). conv_state_from_hf / conv_state_to_hf convert from/to HF's
shift layout [B, C, KC].

Bandwidth: per step the kernel reads and writes the whole state, B * HV * DK * DV * 4 B * 2
(2 MB + 2 MB per sequence for Qwen3.5-4B); everything else is < 1% of that.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _conv_silu(QKV, RING, CW, ch, b, t, s_qkv_b, s_ring_b, s_ring_k, KC: tl.constexpr):
    x = tl.load(QKV + b * s_qkv_b + ch).to(tl.float32)
    acc = x * tl.load(CW + ch * KC + (KC - 1)).to(tl.float32)
    for jj in tl.static_range(KC - 1):
        slot = (t - (KC - 1) + jj) % KC
        acc += tl.load(RING + b * s_ring_b + slot * s_ring_k + ch).to(tl.float32) * \
            tl.load(CW + ch * KC + jj).to(tl.float32)
    return x, acc * tl.sigmoid(acc)


@triton.jit
def _gdn_tile(st, j, q, k, decay, beta, QKV, RING, CW, b, t, hv, s_qkv_b, s_ring_b, s_ring_k, ring_new,
              KD: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr):
    xv, v = _conv_silu(QKV, RING, CW, 2 * KD + hv * DV + j, b, t, s_qkv_b, s_ring_b, s_ring_k, KC)
    tl.store(ring_new + 2 * KD + hv * DV + j, xv.to(RING.dtype.element_ty))
    st = st * decay
    kv = tl.sum(st * k[:, None], axis=0)
    delta = (v - kv) * beta
    st = st + k[:, None] * delta[None, :]
    o = tl.sum(st * q[:, None], axis=0)  # [BV]
    return st, o


@triton.jit
def _gdn_kernel(QKV, Z, A, BB, STEPS, RING, S, CW, ALOG, DTB, NW, OUT, OWS, CNT,
                s_qkv_b, s_z_b, s_ab_b, s_ring_b, s_ring_k, s_o_b, eps,
                HK: tl.constexpr, HV: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, KC: tl.constexpr,
                BV: tl.constexpr, NB: tl.constexpr):
    NCTA: tl.constexpr = DV // (BV * NB)  # CTAs per head
    REP: tl.constexpr = HV // HK
    KD: tl.constexpr = HK * DK
    c = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // HV
    hv = bh % HV
    hk = hv // REP
    i = tl.arange(0, DK)
    jb = tl.arange(0, BV)
    srow = S + (bh * DK + i)[:, None] * DV

    # the big stream first: state block [DK, BV] of the first tile
    st = tl.load(srow + (c * NB * BV + jb)[None, :], cache_modifier=".cg")

    t = tl.load(STEPS + b)
    xq, q = _conv_silu(QKV, RING, CW, hk * DK + i, b, t, s_qkv_b, s_ring_b, s_ring_k, KC)
    xk, k = _conv_silu(QKV, RING, CW, KD + hk * DK + i, b, t, s_qkv_b, s_ring_b, s_ring_k, KC)
    ring_new = RING + b * s_ring_b + (t % KC) * s_ring_k
    qk_writer = ((hv % REP) == 0) & (c == 0)
    tl.store(ring_new + hk * DK + i, xq.to(RING.dtype.element_ty), mask=qk_writer)
    tl.store(ring_new + KD + hk * DK + i, xk.to(RING.dtype.element_ty), mask=qk_writer)
    q = q / tl.sqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(DK * 1.0))
    k = k / tl.sqrt(tl.sum(k * k, axis=0) + 1e-6)
    a = tl.load(A + b * s_ab_b + hv).to(tl.float32) + tl.load(DTB + hv).to(tl.float32)
    sp_a = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(a, 20.0))))
    decay = tl.exp(-tl.exp(tl.load(ALOG + hv).to(tl.float32)) * sp_a)
    beta = tl.sigmoid(tl.load(BB + b * s_ab_b + hv).to(tl.float32))

    if NCTA * NB == 1:  # whole head in one tile: norm in registers
        j = jb
        st, o = _gdn_tile(st, j, q, k, decay, beta, QKV, RING, CW, b, t, hv, s_qkv_b, s_ring_b, s_ring_k,
                          ring_new, KD, DV, KC)
        tl.store(srow + j[None, :], st, cache_modifier=".cg")
        rstd = 1.0 / tl.sqrt(tl.sum(o * o, axis=0) / DV + eps)
        zz = tl.load(Z + b * s_z_b + hv * DV + j).to(tl.float32)
        y = o * rstd * tl.load(NW + j).to(tl.float32) * (zz * tl.sigmoid(zz))
        tl.store(OUT + b * s_o_b + hv * DV + j, y.to(OUT.dtype.element_ty))
    else:
        for n in tl.static_range(NB):
            j = (c * NB + n) * BV + jb
            if n + 1 < NB:  # prefetch the next tile before computing / storing this one
                st_next = tl.load(srow + (j + BV)[None, :], cache_modifier=".cg")
            st, o = _gdn_tile(st, j, q, k, decay, beta, QKV, RING, CW, b, t, hv, s_qkv_b, s_ring_b, s_ring_k,
                              ring_new, KD, DV, KC)
            tl.store(srow + j[None, :], st, cache_modifier=".cg")
            tl.store(OWS + bh * DV + j, o)
            if n + 1 < NB:
                st = st_next
        tl.debug_barrier()  # all threads' o stores precede the release below
        if NCTA > 1:
            arrived = tl.atomic_add(CNT + bh, 1, sem="acq_rel", scope="gpu")
        else:
            arrived = 0
        if arrived == NCTA - 1:
            jj = tl.arange(0, DV)
            oo = tl.load(OWS + bh * DV + jj, cache_modifier=".cg")
            rstd = 1.0 / tl.sqrt(tl.sum(oo * oo, axis=0) / DV + eps)
            zz = tl.load(Z + b * s_z_b + hv * DV + jj).to(tl.float32)
            y = oo * rstd * tl.load(NW + jj).to(tl.float32) * (zz * tl.sigmoid(zz))
            tl.store(OUT + b * s_o_b + hv * DV + jj, y.to(OUT.dtype.element_ty))
            if NCTA > 1:
                tl.atomic_xchg(CNT + bh, 0)


class GdnWorkspace:
    def __init__(self, B, HV, DV, device="cuda"):
        self.ows = torch.empty(B * HV * DV, device=device, dtype=torch.float32)
        self.cnt = torch.zeros(B * HV, device=device, dtype=torch.int32)


_WS: dict = {}


def default_config(B: int) -> dict:
    """Tuned on the 3090 Ti (scripts/bench_attn_gdn.py sweep, Qwen3.5-4B dims HV=32, DK=DV=128)."""
    if B <= 1:
        return dict(block_v=16, tiles_per_cta=1, num_warps=2)  # 256 CTAs, 8 KB of state each
    if B <= 2:
        return dict(block_v=32, tiles_per_cta=4, num_warps=4)  # one CTA per head, pipelined tiles
    if B <= 4:
        return dict(block_v=32, tiles_per_cta=1, num_warps=2)
    return dict(block_v=32, tiles_per_cta=2, num_warps=4)


def gdn_decode(qkv, z, a, b, steps, conv_ring, state, conv_w, A_log, dt_bias, norm_w, *, out=None,
               HK=16, HV=32, DK=128, DV=128, eps=1e-6, block_v=None, tiles_per_cta=None,
               ws: GdnWorkspace | None = None, num_warps=None):
    """One GDN decode step; updates conv_ring and state in place. Shapes: qkv [B, 2*HK*DK + HV*DV],
    z [B, HV*DV], a/b [B, HV] (fp16), steps [B] int32, conv_ring [B, KC, C] fp16, state [B, HV, DK, DV]
    fp32 (contiguous), conv_w [C, KC], A_log / dt_bias [HV], norm_w [DV]. Returns out [B, HV*DV] fp16."""
    B = qkv.shape[0]
    KC = conv_ring.shape[1]
    assert state.is_contiguous() and state.dtype == torch.float32 and conv_w.is_contiguous()
    assert qkv.stride(1) == 1 and z.stride(1) == 1 and a.stride(0) == b.stride(0) and conv_ring.stride(2) == 1
    cfg = default_config(B)
    bv = block_v or cfg["block_v"]
    nb = tiles_per_cta or (cfg["tiles_per_cta"] if block_v is None else 1)
    if out is None:
        out = torch.empty(B, HV * DV, device=qkv.device, dtype=torch.float16)
    if ws is None:
        key = (qkv.device, B * HV * DV)
        ws = _WS.get(key)
        if ws is None:
            ws = _WS[key] = GdnWorkspace(B, HV, DV, qkv.device)
    if num_warps is None:
        num_warps = cfg["num_warps"] if block_v is None else (4 if bv <= 32 else 8)
    assert DV % (bv * nb) == 0
    _gdn_kernel[(DV // (bv * nb), B * HV)](
        qkv, z, a, b, steps, conv_ring, state, conv_w, A_log, dt_bias, norm_w, out, ws.ows, ws.cnt,
        qkv.stride(0), z.stride(0), a.stride(0), conv_ring.stride(0), conv_ring.stride(1), out.stride(0), eps,
        HK=HK, HV=HV, DK=DK, DV=DV, KC=KC, BV=bv, NB=nb, num_warps=num_warps)
    return out


def conv_state_from_hf(conv_hf: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """HF shift layout [B, C, KC] (column j = x_{t-KC+j}, t = steps[b]) -> ring [B, KC, C] fp16."""
    B, C, KC = conv_hf.shape
    ring = torch.empty(B, KC, C, device=conv_hf.device, dtype=torch.float16)
    for bi in range(B):
        t = int(steps[bi])
        for j in range(KC):
            ring[bi, (t - KC + j) % KC] = conv_hf[bi, :, j]
    return ring


def conv_state_to_hf(ring: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    B, KC, C = ring.shape
    hf = torch.empty(B, C, KC, device=ring.device, dtype=ring.dtype)
    for bi in range(B):
        t = int(steps[bi])
        for j in range(KC):
            hf[bi, :, j] = ring[bi, (t - KC + j) % KC]
    return hf


def state_bytes(B, HV=32, DK=128, DV=128) -> int:
    """DRAM bytes of one step at SOL: fp32 state read + write."""
    return 2 * B * HV * DK * DV * 4
