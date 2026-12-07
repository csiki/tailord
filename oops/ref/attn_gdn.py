"""fp32 torch references for the decode attention / Gated DeltaNet / norm kernels
(`oops.kernels.attn_decode`, `oops.kernels.gdn_decode`, `oops.kernels.norm_rope`).

Semantics follow transformers' Qwen3.5 (`models/qwen3_5/modeling_qwen3_5.py`, v5.20):
  * Qwen3_5RMSNorm is zero-centred: y = x * rsqrt(mean(x^2) + eps) * (1 + w).
  * full attention: q_proj emits per head [q (D) | gate (D)]; q/k RMSNorm over head_dim, then partial
    RoPE (rotate_half on the first `rot` dims; text-only positions make the interleaved mRoPE equal to
    plain RoPE), GQA, scale D^-0.5, output * sigmoid(gate).
  * Gated DeltaNet: depthwise causal conv1d (kernel 4, no bias) + SiLU over [q | k | v] channels,
    l2norm(q), l2norm(k) (eps 1e-6), q *= dk^-0.5, k-heads repeat_interleave'd onto v-heads,
    g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b),
    S <- exp(g) S;  S <- S + k (beta (v - S^T k))^T;  o = S^T q,
    then gated RMSNorm (plain weight): rmsnorm(o) * w * silu(z).
All math here is fp32; the conv state uses HF's shift layout [B, C, K] (last column = newest input).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- norms / rope
def rmsnorm(x, w, eps=1e-6, offset=1.0):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (offset + w.float())


def add_rmsnorm_ref(x, residual, w, eps=1e-6, offset=1.0):
    """h = x + residual; returns (rmsnorm(h) * (offset + w), h) in fp32."""
    h = x.float() + residual.float()
    return rmsnorm(h, w, eps, offset), h


def rope_inv_freq(head_dim=256, partial=0.25, theta=1e7, device="cuda"):
    """Exactly HF's compute_default_rope_parameters (fp32)."""
    dim = int(head_dim * partial)
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))


def rope_ref(x, pos, inv_freq):
    """x [B, H, D] fp32, pos [B] int: partial rotate_half RoPE on the first 2*len(inv_freq) dims."""
    rot = 2 * inv_freq.numel()
    freqs = pos.float()[:, None] * inv_freq[None, :]  # [B, rot/2], fp32 like HF
    cos = torch.cat([freqs.cos()] * 2, -1)[:, None, :]
    sin = torch.cat([freqs.sin()] * 2, -1)[:, None, :]
    xr, xp = x[..., :rot], x[..., rot:]
    x1, x2 = xr[..., : rot // 2], xr[..., rot // 2:]
    xr = xr * cos + torch.cat([-x2, x1], -1) * sin
    return torch.cat([xr, xp], -1)


# ----------------------------------------------------------------------------- attention
def quant_int8_ref(x):
    """Per-row symmetric int8: x [..., D] -> (q int8, scale fp16) with x ~= q * scale."""
    s = (x.float().abs().amax(-1) / 127.0).clamp_min(1e-8).half()
    q = torch.round(x.float() / s.float()[..., None]).clamp(-127, 127).to(torch.int8)
    return q, s


def attn_decode_ref(qg, k, v, pos, k_cache, v_cache, q_norm_w, k_norm_w, inv_freq, *,
                    k_scale=None, v_scale=None, eps=1e-6, norm_offset=1.0):
    """One decode step of Qwen3.5 gated full attention (cache is NOT modified).

    qg [B, QH*2*D] (q_proj output), k/v [B, KVH*D] (k_proj/v_proj outputs), pos [B] = number of tokens
    already in the cache (the new token goes to index pos). Caches [B, KVH, T, D] fp16, or int8 with
    k_scale/v_scale [B, KVH, T] fp16. Returns (out [B, QH*D] fp32, k_new [B, KVH, D], v_new [B, KVH, D])
    where k_new/v_new are what gets appended (post norm+rope, before quantization)."""
    B, KVH, T, D = k_cache.shape
    QH = qg.shape[1] // (2 * D)
    G = QH // KVH
    qg = qg.float().view(B, QH, 2 * D)
    q, gate = qg[..., :D], qg[..., D:]
    q = rope_ref(rmsnorm(q, q_norm_w, eps, norm_offset), pos, inv_freq)
    kn = rope_ref(rmsnorm(k.float().view(B, KVH, D), k_norm_w, eps, norm_offset), pos, inv_freq)
    vn = v.float().view(B, KVH, D)
    out = torch.empty(B, QH, D, device=qg.device)
    for b in range(B):
        L = int(pos[b])
        if k_scale is None:
            kc, vc = k_cache[b, :, :L].float(), v_cache[b, :, :L].float()
            kk, vv = kn[b], vn[b]
        else:
            kc = k_cache[b, :, :L].float() * k_scale[b, :, :L].float()[..., None]
            vc = v_cache[b, :, :L].float() * v_scale[b, :, :L].float()[..., None]
            qk, sk = quant_int8_ref(kn[b])
            qv, sv = quant_int8_ref(vn[b])
            kk, vv = qk.float() * sk.float()[:, None], qv.float() * sv.float()[:, None]
        kc = torch.cat([kc, kk[:, None]], 1)  # [KVH, L+1, D]
        vc = torch.cat([vc, vv[:, None]], 1)
        kc = kc.repeat_interleave(G, 0)
        vc = vc.repeat_interleave(G, 0)
        s = torch.einsum("hd,htd->ht", q[b], kc) * D ** -0.5
        out[b] = torch.einsum("ht,htd->hd", s.softmax(-1), vc)
    out = out * torch.sigmoid(gate)
    return out.reshape(B, QH * D), kn, vn


# ----------------------------------------------------------------------------- gated deltanet
def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn_decode_ref(qkv, z, a, b, conv_state, rec_state, conv_w, A_log, dt_bias, norm_w, *,
                   HK=16, HV=32, DK=128, DV=128, eps=1e-6):
    """One Gated DeltaNet decode step. qkv [B, 2*HK*DK + HV*DV] (in_proj_qkv output), z [B, HV*DV],
    a/b [B, HV], conv_state [B, C, Kc] (HF shift layout), rec_state [B, HV, DK, DV] fp32,
    conv_w [C, Kc]. Returns (out [B, HV*DV] fp32, new_conv_state, new_rec_state); inputs untouched."""
    B = qkv.shape[0]
    xs = torch.cat([conv_state.float(), qkv.float()[:, :, None]], -1)  # [B, C, Kc+1]
    new_conv = xs[:, :, 1:].clone()
    y = F.silu((xs[:, :, -conv_w.shape[1]:] * conv_w.float()[None]).sum(-1))
    KD = HK * DK
    q = y[:, :KD].view(B, HK, DK)
    k = y[:, KD:2 * KD].view(B, HK, DK)
    v = y[:, 2 * KD:].view(B, HV, DV)
    q = l2norm(q) * DK ** -0.5
    k = l2norm(k)
    q = q.repeat_interleave(HV // HK, 1)
    k = k.repeat_interleave(HV // HK, 1)
    beta = torch.sigmoid(b.float())
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    S = rec_state.float() * g.exp()[..., None, None]
    kv = (S * k[..., None]).sum(-2)
    delta = (v - kv) * beta[..., None]
    S = S + k[..., None] * delta[..., None, :]
    o = (S * q[..., None]).sum(-2)  # [B, HV, DV]
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps) * norm_w.float()
    o = o * F.silu(z.float().view(B, HV, DV))
    return o.reshape(B, HV * DV), new_conv, S
