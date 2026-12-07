"""HuggingFace config.json -> ArchSpec converters (Qwen3.5 dense/MoE, Qwen3, Llama, MiniCPM4)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .archspec import ArchSpec, LayerSlot, OpSpec, Precision

MAX_CONTEXT_CAP = 131072  # we size VRAM for <= 128k even if the parent supports more


def _ctx(c: dict) -> int:
    return min(int(c.get("max_position_embeddings", 32768)), MAX_CONTEXT_CAP)


def _head_dim(c: dict) -> int:
    return int(c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"])


ZERO_CENTERED_NORM = {"qwen3_5", "qwen3_5_moe", "qwen3_next"}  # RMSNorm weight stored as w-1: x̂ * (1 + w)


def _numerics(cfg: dict, c: dict) -> dict:
    """Numerics constants the shapes do not carry (read back by oops.model.ModelConfig.from_hf via meta)."""
    rope = c.get("rope_parameters") or {}
    theta = rope.get("rope_theta", c.get("rope_theta"))
    return {"rope_theta": float(theta) if theta is not None else None,
            "norm_eps": float(c.get("rms_norm_eps", 1e-6)),
            "norm_offset": 1.0 if cfg.get("model_type") in ZERO_CENTERED_NORM else 0.0}


def _swiglu(c: dict) -> OpSpec:
    assert c.get("hidden_act", "silu") == "silu", c.get("hidden_act")
    return OpSpec("SwiGLU", {"f": c["intermediate_size"]})


def _gqa(c: dict, qk_norm: int, gate: int = 0, op: str = "GQA", **extra) -> OpSpec:
    return OpSpec(op, {"n_h": c["num_attention_heads"], "n_kv": c.get("num_key_value_heads",
                                                                      c["num_attention_heads"]),
                       "d_h": _head_dim(c), "qk_norm": qk_norm, "gate": gate, **extra})


def qwen3_5(cfg: dict, name: str) -> ArchSpec:
    c = cfg.get("text_config", cfg)
    rope = c.get("rope_parameters") or {}
    full = _gqa(c, qk_norm=1, gate=int(c.get("attn_output_gate", True)), op="GatedGQA",
                partial_rotary=rope.get("partial_rotary_factor", 1.0))
    lin = OpSpec("GatedDeltaNet", {"n_k": c["linear_num_key_heads"], "n_v": c["linear_num_value_heads"],
                                   "d_k": c["linear_key_head_dim"], "d_v": c["linear_value_head_dim"],
                                   "K": c["linear_conv_kernel_dim"]})
    if c.get("num_experts"):
        ch = OpSpec("MoE", {"E": c["num_experts"], "k": c["num_experts_per_tok"], "f_e": c["moe_intermediate_size"],
                            "s": int(c.get("shared_expert_intermediate_size", 0) > 0),
                            "f_s": c.get("shared_expert_intermediate_size", 0), "shared_gate": 1,
                            "router": "softmax"})
        dense_layers = set(c.get("mlp_only_layers") or [])
    else:
        ch, dense_layers = _swiglu(c), set()
    layers = []
    types = c.get("layer_types") or [
        "full_attention" if (i + 1) % c["full_attention_interval"] == 0 else "linear_attention"
        for i in range(c["num_hidden_layers"])]
    for i, t in enumerate(types):
        chi = _swiglu(c) if i in dense_layers else ch
        # deep copies: per-layer overrides (pruning) must not alias across layers
        layers.append(LayerSlot(mixer=copy.deepcopy(full if t == "full_attention" else lin),
                                channel=copy.deepcopy(chi)))
    tied = bool(cfg.get("tie_word_embeddings", c.get("tie_word_embeddings", False)))
    # mtp_num_hidden_layers = transformer layers inside the single MTP module, not the number of MTP modules
    mtp_layers = int(c.get("mtp_num_hidden_layers", 0))
    mtp = 1 if mtp_layers > 0 else 0
    return ArchSpec(name=name, vocab=c["vocab_size"], d_model=c["hidden_size"], layers=layers, tied=tied,
                    mtp_heads=mtp, mtp_depth=max(mtp_layers, 1), mtp_layer=LayerSlot(copy.deepcopy(full), copy.deepcopy(ch)) if mtp else None,
                    precision=Precision.preset("bf16", tied), max_context=_ctx(c),
                    meta={"model_type": cfg.get("model_type"), "state_dtype": c.get("mamba_ssm_dtype", "float32"),
                          **_numerics(cfg, c)})


def qwen3(cfg: dict, name: str) -> ArchSpec:
    c = cfg
    ly = LayerSlot(_gqa(c, qk_norm=1), _swiglu(c))
    tied = bool(c.get("tie_word_embeddings", False))
    return ArchSpec(name=name, vocab=c["vocab_size"], d_model=c["hidden_size"],
                    layers=[copy.deepcopy(ly) for _ in range(c["num_hidden_layers"])], tied=tied,
                    precision=Precision.preset("bf16", tied),
                    max_context=_ctx(c), meta={"model_type": c["model_type"], **_numerics(cfg, c)})


def llama(cfg: dict, name: str) -> ArchSpec:
    c = cfg
    ly = LayerSlot(_gqa(c, qk_norm=0), _swiglu(c))
    tied = bool(c.get("tie_word_embeddings", False))
    return ArchSpec(name=name, vocab=c["vocab_size"], d_model=c["hidden_size"],
                    layers=[copy.deepcopy(ly) for _ in range(c["num_hidden_layers"])], tied=tied,
                    precision=Precision.preset("bf16", tied),
                    max_context=_ctx(c), meta={"model_type": c["model_type"], **_numerics(cfg, c)})


def minicpm(cfg: dict, name: str) -> ArchSpec:
    """MiniCPM4/4.1. With a `sparse_config` block the attention is InfLLM-v2 (same weights as dense GQA)."""
    c = cfg
    sp = c.get("sparse_config")
    if sp:
        mixer = _gqa(c, qk_norm=0, op="InfLLMv2", topk=sp["topk"], block=sp["block_size"],
                     kernel_size=sp["kernel_size"], kernel_stride=sp["kernel_stride"], window=sp["window_size"],
                     init_blocks=sp["init_blocks"], dense_len=sp["dense_len"])
    else:
        mixer = _gqa(c, qk_norm=0)
    ly = LayerSlot(mixer, _swiglu(c))
    tied = bool(c.get("tie_word_embeddings", False))
    return ArchSpec(name=name, vocab=c["vocab_size"], d_model=c["hidden_size"],
                    layers=[copy.deepcopy(ly) for _ in range(c["num_hidden_layers"])], tied=tied,
                    precision=Precision.preset("bf16", tied),
                    max_context=_ctx(c), meta={"model_type": c["model_type"], "mup": True,
                                                    **_numerics(cfg, c)})


CONVERTERS = {"qwen3_5": qwen3_5, "qwen3_5_moe": qwen3_5, "qwen3_next": qwen3_5, "qwen3": qwen3, "llama": llama,
              "minicpm": minicpm}


def from_hf_config(cfg: dict | str | Path, name: str | None = None) -> ArchSpec:
    if not isinstance(cfg, dict):
        p = Path(cfg)
        cfg = json.loads(p.read_text())
        name = name or cfg.get("_name_or_path") or p.name.replace(".config.json", "").replace(".json", "")
    mt = cfg.get("model_type")
    if mt not in CONVERTERS:
        raise NotImplementedError(f"no converter for model_type={mt!r}")
    spec = CONVERTERS[mt](cfg, name or mt)
    spec.meta["hf_model_type"] = mt
    return spec
