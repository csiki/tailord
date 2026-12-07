"""HF/transformers reference for one Qwen3.5/3.6-MoE FFN block decode step (for oops.kernels.moe_fused).

    out = h + Qwen3_5MoeSparseMoeBlock(Qwen3_5MoeRMSNorm(h))       (post_attention_layernorm + mlp + residual)

built from the *transformers* modules themselves (not a re-implementation), loaded with the kernel's
weights exactly as the kernel sees them (int4/int8 dequantized, router bf16), run on the CPU in fp32
(the bf16 parent does not fit the 24 GB card anyway; fp32 gives an exact top-k reference).
Only the experts a token selects are materialized: the other experts' parameters are zero pages,
which the eager experts loop never touches.
"""
from __future__ import annotations

import torch

from ..kernels.quant import QWeight, dequantize


def _rows(q: QWeight, r0: int, n: int) -> torch.Tensor:
    sub = QWeight(q.fmt, n, q.K, q.data[r0:r0 + n], scale=None if q.scale is None else q.scale[r0:r0 + n],
                  sz=None if q.sz is None else q.sz[r0:r0 + n], group=q.group)
    return dequantize(sub).cpu()


def hf_block(E, f, d, k, eps=1e-6):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm, Qwen3_5MoeSparseMoeBlock
    cfg = Qwen3_5MoeTextConfig(hidden_size=d, num_experts=E, moe_intermediate_size=f,
                               shared_expert_intermediate_size=f, num_experts_per_tok=k, rms_norm_eps=eps,
                               hidden_act="silu")
    try:
        cfg._experts_implementation = "eager"
    except Exception:  # noqa: BLE001
        pass
    with torch.device("meta"):
        blk = Qwen3_5MoeSparseMoeBlock(cfg)
        norm = Qwen3_5MoeRMSNorm(d, eps=eps)
    return blk.to_empty(device="cpu").float(), norm.to_empty(device="cpu").float()


@torch.no_grad()
def reference_moe(weights: dict, h: torch.Tensor, E: int, f: int, d: int, k: int, eps: float = 1e-6,
                  router_override: torch.Tensor | None = None):
    """weights: moe_fused.random_moe_weights layout. h: [B, d] (any dtype; used as fp32).
    router_override: [E, d] routing rows to use instead of weights['router'][:E] (pre-gating reference).
    Returns (out fp32 [B, d], top-k ids [B, k] (as torch.topk orders them), probs-after-renorm [B, k],
    logits fp32 [B, E])."""
    blk, norm = hf_block(E, f, d, k, eps)
    wr = weights["router"].float().cpu()
    route = (router_override.float().cpu() if router_override is not None else wr[:E])
    norm.weight.copy_(weights["norm"].float().cpu())
    blk.gate.weight.copy_(route)
    blk.shared_expert_gate.weight.copy_(wr[E:E + 1])
    x = h.float().cpu()
    xn = norm(x)
    logits, scores, idx = blk.gate(xn)
    # materialize the selected experts (+ shared = stacked expert E)
    # (unselected experts stay uninitialized: the eager experts loop only reads expert_hit rows)
    for e in sorted(set(idx.flatten().tolist())):
        blk.experts.gate_up_proj[e, :f] = _rows(weights["gate"], e * f, f)
        blk.experts.gate_up_proj[e, f:] = _rows(weights["up"], e * f, f)
        blk.experts.down_proj[e] = _rows(weights["down"], e * d, d)
    blk.shared_expert.gate_proj.weight.copy_(_rows(weights["gate"], E * f, f))
    blk.shared_expert.up_proj.weight.copy_(_rows(weights["up"], E * f, f))
    blk.shared_expert.down_proj.weight.copy_(_rows(weights["down"], E * d, d))
    y = blk(xn[None])[0]
    return x + y, idx, scores, logits
