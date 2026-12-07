"""Training/eval fast paths for HF Qwen3.5 without the causal_conv1d CUDA package: route the GDN short convolution
(HF reference = depthwise F.conv1d, "much slower") to fla's Triton causal_conv1d. Numerically checked against the
reference in scripts/hwopt/q3_fastpath_check.py (forward + gradients)."""
import torch

_PATCHED = False


def patch_qwen35_conv():
    global _PATCHED
    if _PATCHED:
        return True
    try:
        from fla.modules.convolution import causal_conv1d as fla_conv
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    except Exception:
        return False
    ref = M.causal_conv1d_fn

    def fast(hidden_states, weight, bias=None, activation=None, **kw):
        if kw.get("seq_idx") is not None or hidden_states.device.type != "cuda":
            return ref(hidden_states, weight, bias, activation=activation, **kw)
        dt = hidden_states.dtype if hidden_states.dtype in (torch.bfloat16, torch.float16) else weight.dtype
        x = hidden_states.to(dt).transpose(1, 2)                       # [B, D, T] -> [B, T, D] (fla layout)
        y, _ = fla_conv(x, weight.to(dt), None if bias is None else bias.to(dt), activation=activation)
        return y.transpose(1, 2).to(hidden_states.dtype)

    M.causal_conv1d_fn = fast
    M._ref_causal_conv1d_fn = ref
    _PATCHED = True
    return True
