"""Torch reference implementations of the model ops (registered as impl "ref", any dtype).

Numerics follow HF transformers' Qwen3.5 (fp32 norm math, bf16 activations, fp32 recurrent state) so that the
reference is bit-compatible in spirit with the parent's published implementation. The chunked GDN prefill uses
flash-linear-attention; everything else, including the GDN decode step, is plain torch.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .qtensor import dense
from .registry import call, register


@register("linear")
def linear(x, w):
    """w: [N, K] tensor or QTensor (dequantized on use, in x's dtype)."""
    return F.linear(x, dense(w, x.dtype))


@register("lm_head")
def lm_head(x, w):
    if not isinstance(w, torch.Tensor):  # QTensor: chunk the vocab so the dense temp stays small
        V, out = w.shape[0], []
        for r in range(0, V, 8192):
            out.append(F.linear(x, w.rows(r, min(8192, V - r)).dense(x.dtype)).float())
        return torch.cat(out, -1)
    return F.linear(x, w).float()


def _rows(w, r0, n):
    return w[r0:r0 + n] if isinstance(w, torch.Tensor) else w.rows(r0, n)


def served_k(k: int) -> tuple[int, int]:
    """Serving-time top-k override (docs/moe_blogpost_notes.md): env OOPS_MOE_K = k1 experts served per token
    (<= trained k), OOPS_MOE_KDEN = k2: gates = p_i / (sum of the top-k2 softmax probs) (Chen & Yao's
    denominator; default k2 = k1 = the usual renormalisation over the served experts). Unset -> (k, k), exact."""
    k1 = min(int(os.environ.get("OOPS_MOE_K", 0) or k), k)
    return k1, max(int(os.environ.get("OOPS_MOE_KDEN", 0) or k1), k1)


ROUTE_STATS = {"kept": 0, "rows": 0, "union0": 0, "low": 0, "lgroups": 0}  # served-drop / low-bit screens


def _group_gate_max(top, idx, T: int, G: int):
    """Per (token, slot): the max gate any token of its group (G consecutive positions of a [B, T] row, never across
    rows) gives that expert. Returns (gmax [n, k], flat group*E+expert ids [n*k], number of groups, E)."""
    n, k = top.shape
    E = int(idx.max()) + 1 if idx.numel() else 1
    pos = torch.arange(n, device=top.device)
    npr = (T + G - 1) // G
    gid = (pos // T) * npr + (pos % T) // G
    ng = int(gid[-1]) + 1 if n else 0
    gm = torch.zeros(ng * E, device=top.device)
    flat = (gid[:, None] * E + idx).reshape(-1)
    gm.scatter_reduce_(0, flat, top.reshape(-1).float(), reduce="amax")
    return gm[flat].view(n, k), flat, ng, gm


def _group_gate_max_causal(top, idx, T: int, G: int):
    """As _group_gate_max, but token t only sees the gates of group members at positions <= t (no ground-truth
    future tokens; OOPS_MOE_TAU_CAUSAL=1). Teacher-forced scoring with the full group lets token t's kept experts depend
    on the routing of t+1..t+G-1, i.e. on the tokens it predicts (leak); this is the pessimistic bound."""
    n, k = top.shape
    E = int(idx.max()) + 1 if idx.numel() else 1
    B = n // T
    npr = (T + G - 1) // G
    M = torch.zeros(B, npr * G, E, device=top.device)
    D = torch.zeros(n, E, device=top.device)
    D.scatter_(1, idx, top.float())
    M[:, :T] = D.view(B, T, E)
    C = M.view(B, npr, G, E).cummax(dim=2).values.view(B, npr * G, E)[:, :T].reshape(n, E)
    return C.gather(1, idx)


def lowbit_mask(top, idx, T: int, tau_b: float):
    """X3 emulation (plan/THROUGHPUT_NEXT.md): (token, slot) pairs whose expert would be read at the high bit-plane
    only, i.e. every token of the verify group (OOPS_MOE_TAU_G, 4) gives it a gate < tau_b. Never a token's top-1.
    Counts union slots read low-bit / groups in ROUTE_STATS (low, lgroups; union0 = all union slots)."""
    G = int(os.environ.get("OOPS_MOE_TAU_G", 4))
    gmax, flat, ng, gm = _group_gate_max(top, idx, T, G)
    if os.environ.get("OOPS_MOE_TAU_CAUSAL") == "1":
        gmax = _group_gate_max_causal(top, idx, T, G)
    low = gmax < tau_b
    low[:, 0] = False
    full = torch.zeros_like(gm, dtype=torch.bool)
    full[flat[~low.reshape(-1)]] = True
    ROUTE_STATS["low"] += int(((gm > 0) & ~full).sum())
    ROUTE_STATS["union0"] += int((gm > 0).sum())
    ROUTE_STATS["lgroups"] += ng
    return low


def served_drop(top, idx, T: int):
    """Opt-in lossy expert drop on the top-k gates (top [n, k] fp32, trained denominator; idx [n, k]; rows are
    [B, T] flattened). OOPS_MOE_TAU: per token, drop gates < tau. OOPS_MOE_TAU_U: union-level drop over groups of
    OOPS_MOE_TAU_G (4) consecutive positions of a row (emulates the k3 verify): an expert stays for the whole group
    if some token of the group gives it a gate >= tau_u. Each token's top-1 always stays. Dropped gates become 0
    (no renormalisation, as the decode kernel). Unset: returns top unchanged."""
    tau = float(os.environ.get("OOPS_MOE_TAU", 0) or 0)
    if tau:
        keep = top >= tau
        keep[:, 0] = True
        top = torch.where(keep, top, 0.0)
        ROUTE_STATS["kept"] += int(keep.sum())
        ROUTE_STATS["rows"] += keep.shape[0]
    tau_u = float(os.environ.get("OOPS_MOE_TAU_U", 0) or 0)
    if tau_u:
        G = int(os.environ.get("OOPS_MOE_TAU_G", 4))
        gmax, flat, ng, gm = _group_gate_max(top, idx, T, G)  # groups never cross rows
        if os.environ.get("OOPS_MOE_TAU_CAUSAL") == "1":
            gmax = _group_gate_max_causal(top, idx, T, G)
        n, k = top.shape
        keep = gmax >= tau_u
        keep[:, 0] = True
        top = torch.where(keep, top, 0.0)
        used = torch.zeros(gm.numel(), dtype=torch.bool, device=top.device)
        used[flat[keep.reshape(-1)]] = True
        ROUTE_STATS["kept"] += int(used.sum())          # union slots per group
        ROUTE_STATS["rows"] += ng
        ROUTE_STATS["union0"] += int((gm > 0).sum())
    return top


@register("moe")
def moe(x, router, gate, up, down, k: int, shared: bool = True):
    """Qwen3.5/3.6-MoE sparse block (transformers Qwen3_5MoeSparseMoeBlock, eager experts), on the normed input.
    router [E+1, d]: rows 0..E-1 = routing rows, row E = shared_expert_gate; gate / up [E+1, f, d], down
    [E+1, d, f]: experts 0..E-1, expert E = the shared expert (shared_expert_intermediate_size == f).
    Tensors or QTensors. Numerics follow HF: router logits in x's dtype, softmax in fp32, top-k, renormalise,
    gates cast back to x's dtype; experts accumulated in ascending expert order with index_add_ in x's dtype;
    shared output * sigmoid(shared gate logit) added last."""
    if float(os.environ.get("OOPS_MOE_LOWBIT_TAU", 0) or 0):
        raise NotImplementedError("OOPS_MOE_LOWBIT_TAU (X3 emulation) is implemented in prefill_fast.moe_fast only")
    B, T, d = x.shape
    h = x.reshape(-1, d)
    E = router.shape[0] - 1
    logits = call("linear", h, _rows(router, 0, E))     # [n, E] in x.dtype (separate GEMMs, as HF)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    k, kden = served_k(k)
    top, idx = torch.topk(probs, kden, dim=-1)
    idx = idx[:, :k]
    top = served_drop(top[:, :k] / top.sum(-1, keepdim=True), idx, T).to(logits.dtype)
    out = torch.zeros_like(h)
    for e in torch.unique(idx).tolist():               # sorted ascending, like HF's expert_hit loop
        pos, tok = torch.where((idx == e).T)            # HF order: (top_k_pos, token_idx)
        cur = h[tok]
        a = F.silu(call("linear", cur, gate[e])) * call("linear", cur, up[e])
        y = call("linear", a, down[e]) * top[tok, pos, None]
        out.index_add_(0, tok, y.to(out.dtype))
    if shared:
        sa = F.silu(call("linear", h, gate[E])) * call("linear", h, up[E])
        sh = call("linear", sa, down[E])
        out = out + torch.sigmoid(call("linear", h, _rows(router, E, 1))) * sh
    return out.view(B, T, d)


def moe_route(x, router, k: int):
    """(ids [n, k], gates [n, k] in x.dtype, logits [n, E]) exactly as `moe` routes (for tests / analysis)."""
    h = x.reshape(-1, x.shape[-1])
    lg = call("linear", h, _rows(router, 0, router.shape[0] - 1))
    probs = torch.softmax(lg, dim=-1, dtype=torch.float)
    top, idx = torch.topk(probs, k, dim=-1)
    return idx, (top / top.sum(-1, keepdim=True)).to(lg.dtype), lg


@register("rmsnorm")
def rmsnorm(x, w, eps: float, offset: float = 0.0):
    """offset=1 for zero-centered weights (Qwen3.5 / Gemma style: x̂ * (1 + w))."""
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (offset + w.float())).to(x.dtype)


@register("rmsnorm_gated")
def rmsnorm_gated(x, z, w, eps: float):
    """GDN output norm: w * rmsnorm(x) * silu(z). Rounding order as HF Qwen3_5RMSNormGated."""
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = w * h.to(x.dtype)
    return (h * F.silu(z.float())).to(x.dtype)


def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


@register("rope")
def rope(q, k, cos, sin):
    """q, k: [B, T, H, D]; cos, sin: [B, T, R] with R <= D (partial rotary on the first R dims, half-split)."""
    R = cos.shape[-1]
    cos, sin = cos[:, :, None], sin[:, :, None]

    def rot(x):
        xr, xp = x[..., :R], x[..., R:]
        return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], dim=-1)

    return rot(q), rot(k)


@register("swiglu")
def swiglu(x, w_gate, w_up, w_down):
    return call("linear", F.silu(call("linear", x, w_gate)) * call("linear", x, w_up), w_down)


def _attention(q, k_cache, v_cache, start, scale):
    """Causal attention of T new queries per row against the cache (which already holds them).
    q: [B, T, H, D]; k/v_cache: [B, Hkv, S, D]; start: [B] long = cached tokens before this call."""
    B, T, H, D = q.shape
    L = int(start.max()) + T
    k, v = k_cache[:, :, :L], v_cache[:, :, :L]
    qh = q.transpose(1, 2)
    aligned = bool((start == start[0]).all())
    if aligned and T == 1:               # decode, all rows at the same length: every cached key is visible
        o = F.scaled_dot_product_attention(qh, k, v, scale=scale, enable_gqa=True)
    elif aligned and int(start[0]) == 0:  # fresh prefill, all rows aligned
        o = F.scaled_dot_product_attention(qh, k, v, is_causal=True, scale=scale, enable_gqa=True)
    else:
        qpos = start[:, None] + torch.arange(T, device=q.device)[None]            # [B, T]
        mask = torch.arange(L, device=q.device)[None, None] <= qpos[:, :, None]   # [B, T, L]
        o = F.scaled_dot_product_attention(qh, k, v, attn_mask=mask[:, None], scale=scale, enable_gqa=True)
    return o.transpose(1, 2)


register("attn_prefill")(_attention)
register("attn_decode")(_attention)


def _conv(x, conv_state, w):
    """Depthwise causal conv + SiLU. x: [B, T, C]; conv_state: [B, C, K-1] (previous inputs, updated in place)."""
    T, C, K = x.shape[1], w.shape[0], w.shape[1]
    xs = torch.cat([conv_state.to(x.dtype), x.transpose(1, 2)], dim=-1)  # [B, C, K-1+T]
    conv_state.copy_(xs[..., xs.shape[-1] - (K - 1):])
    out = F.conv1d(xs.to(w.dtype), w.unsqueeze(1), groups=C)              # [B, C, T]
    return F.silu(out).to(x.dtype).transpose(1, 2)


register("conv_prefill")(_conv)
register("conv_decode")(_conv)


def _l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


@register("gdn_decode")
def gdn_recurrent(q, k, v, g, beta, state):
    """Gated delta rule, token by token, fp32 (plain torch; used for decode and short verify chunks).
        S_t = exp(g_t) S_{t-1} + k_t (beta_t (v_t - exp(g_t) S_{t-1}^T k_t))^T ;  o_t = S_t^T (q_t / sqrt(Dk))
    with q, k L2-normalized. q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]; g, beta: [B, T, Hv]; state [B, Hv, Dk, Dv].
    Value head j reads key head j // (Hv / Hk). Returns o [B, T, Hv, Dv] in v's dtype."""
    B, T, Hk, Dk = k.shape
    Hv = v.shape[2]
    q, k = _l2norm(q.float()), _l2norm(k.float())
    if Hv != Hk:
        q, k = q.repeat_interleave(Hv // Hk, dim=2), k.repeat_interleave(Hv // Hk, dim=2)
    q = q * Dk ** -0.5
    out_dtype = v.dtype
    v, g, beta = v.float(), g.float(), beta.float()
    S = state.float()
    out = torch.empty(B, T, Hv, v.shape[-1], device=v.device, dtype=torch.float32)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        kv = (S * k[:, t, :, :, None]).sum(-2)                       # [B, Hv, Dv]
        delta = (v[:, t] - kv) * beta[:, t, :, None]
        S = S + k[:, t, :, :, None] * delta[:, :, None, :]
        out[:, t] = (S * q[:, t, :, :, None]).sum(-2)
    state.copy_(S)
    return out.to(out_dtype)


@register("gdn_prefill")
def gdn_chunked(q, k, v, g, beta, state):
    """Chunked gated delta rule via flash-linear-attention (same semantics as gdn_decode)."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    o, s = chunk_gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(), g=g.float().contiguous(),
                                  beta=beta.contiguous(), initial_state=state, output_final_state=True,
                                  use_qk_l2norm_in_kernel=True)
    state.copy_(s)
    return o


@register("gdn_decode", impl="fla")
def gdn_fused_recurrent(q, k, v, g, beta, state):
    """flash-linear-attention fused recurrent step (what HF transformers uses for decode); not the reference."""
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    o, s = fused_recurrent_gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(), g=g.float().contiguous(),
                                            beta=beta.contiguous(), initial_state=state, output_final_state=True,
                                            use_qk_l2norm_in_kernel=True)
    state.copy_(s)
    return o
