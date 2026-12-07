"""ArchSpec-like plain-dict format used by the expressivity tool, plus HF config.json -> ArchSpec conversion.

If ``oops.ir.archspec`` exists, :func:`as_spec_dict` accepts its objects (anything with ``to_dict()`` /
``asdict``-able dataclass fields) and normalises them into this format.

Plain-dict ArchSpec (all keys optional unless marked *):

    {
      "d_model"*: int,
      "vocab": int,                       # default 32000
      "tied_embeddings": bool,            # default False
      "extra_embedding_params": int,      # per-layer / n-gram embedding tables (not counted as non-emb)
      "context": int,
      "precision_bits": float,            # deploy weight bits (16 = bf16, 4 = int4 QAT, 1.58 = ternary)
      "precision_mode": "qat"|"ptq"|"native",
      "train_tokens": float,              # pretraining tokens D (absolute, e.g. 36e12)
      "layers"*: [                        # one entry per residual block
         {"mixer": "attn"|"swa"|"chunked"|"mla"|"sparse_attn"|"gdn"|"kda"|"lightning"|"linear"|
                   "mamba1"|"mamba2"|"shortconv"|"jet"|"none",
          "parallel": [<mixer dict>, ...],   # optional: extra mixers run in parallel (Falcon-H1, Hymba)
          "n_heads": int, "n_kv_heads": int, "head_dim": int, "v_head_dim": int,
          "window": int,                     # for swa / chunked
          "q_lora": int, "kv_lora": int, "rope_dim": int,       # mla
          "state_dim": int, "expand": float, "n_groups": int,   # mamba / linear-attn state
          "output_gate": bool, "nope": bool,
          "ffn": None | {"type": "dense", "d_ff": int, "gated": bool}
                      | {"type": "moe", "n_experts": int, "top_k": int, "d_expert": int,
                         "n_shared": int, "d_shared": int, "dense_d_ff": int (parallel dense MLP),
                         "zero_experts": int, "active_override": float}
         }, ...],
      # Optional overrides (used when the layer list is unavailable):
      "n_active_nonemb": float, "n_total_nonemb": float,
    }

Every function here is pure python (no torch) so the T0 prior evaluates in microseconds.
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from typing import Any

ATTN_GLOBAL = {"attn", "mla", "sparse_attn"}          # mixers with unbounded (global) KV
ATTN_LOCAL = {"swa", "chunked"}                       # bounded-window softmax attention
LINEAR = {"gdn", "kda", "lightning", "linear", "jet", "mamba1", "mamba2"}  # fixed-size state
CONV = {"shortconv"}


# ----------------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------------
def load_config(path) -> dict:
    s = open(path).read()
    s = re.sub(r"\bNaN\b|\bInfinity\b|-Infinity\b", "null", s)
    return json.loads(s)


def as_spec_dict(spec: Any) -> dict:
    """Accept a plain dict, an oops.ir.archspec object, or a dataclass and return a plain dict."""
    if isinstance(spec, dict):
        return spec
    for attr in ("to_dict", "as_dict", "dict", "model_dump"):
        f = getattr(spec, attr, None)
        if callable(f):
            return f()
    if dataclasses.is_dataclass(spec):
        return dataclasses.asdict(spec)
    raise TypeError(f"cannot interpret {type(spec)} as an ArchSpec")


def _g(cfg: dict, *names, default=None):
    """Lookup with aliases; supports dotted names (e.g. 'moe.num_experts')."""
    for n in names:
        cur = cfg
        ok = True
        for part in n.split("."):
            if isinstance(cur, dict) and part in cur and cur[part] is not None:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return default


# ----------------------------------------------------------------------------------------------
# parameter counting
# ----------------------------------------------------------------------------------------------
def mixer_params(m: dict, d: int) -> float:
    t = m.get("mixer", "attn")
    if t == "none":
        return 0.0
    nh = m.get("n_heads") or max(1, d // 128)
    hd = m.get("head_dim") or d // nh
    nkv = m.get("n_kv_heads") or nh
    vhd = m.get("v_head_dim") or hd
    gate = nh * vhd * d if m.get("output_gate") == "elementwise" else (nh * d if m.get("output_gate") else 0)
    if t in ("attn", "swa", "chunked", "sparse_attn") and not m.get("_mla_params"):
        p = d * nh * hd + d * nkv * hd + d * nkv * vhd + nh * vhd * d + gate
        if m.get("kv_shared"):  # k == v (Gemma-4 global) or cross-layer shared KV
            p -= d * nkv * vhd
        return float(p)
    if t == "mla" or m.get("_mla_params"):
        rope = m.get("rope_dim", 64)
        nope = m.get("nope_dim", 128)
        q = (d * m["q_lora"] + m["q_lora"] * nh * (nope + rope)) if m.get("q_lora") else d * nh * (nope + rope)
        kvl = m.get("kv_lora", 512)
        kv = d * (kvl + rope) + kvl * nh * (nope + vhd)
        return float(q + kv + nh * vhd * d + gate)
    if t in ("gdn", "kda", "jet", "linear", "lightning"):
        nk = m.get("n_kv_heads") or nh  # key heads
        dk = m.get("head_dim") or hd
        nv = m.get("n_v_heads") or nh
        dv = m.get("v_head_dim") or dk
        p = d * nk * dk * 2 + d * nv * dv + nv * dv * d  # q,k,v,o
        if t in ("gdn", "kda", "jet"):
            p += d * nv * dv  # output gate z
            p += d * nv * 2   # alpha/beta
        if t == "kda":
            p += d * nk * dk  # channel-wise decay (approx full-rank gate)
        if t == "lightning":
            p += d * nv * dv  # output gate
        return float(p)
    if t in ("mamba2", "mamba1"):
        e = m.get("expand", 2)
        di = m.get("d_inner") or int(e * d)
        N = m.get("state_dim", 128)
        G = m.get("n_groups", 1)
        H = m.get("n_ssm_heads") or max(1, di // 64)
        if t == "mamba2":
            return float(d * (2 * di + 2 * G * N + H) + di * d)
        dt_rank = m.get("dt_rank") or math.ceil(d / 16)
        return float(d * 2 * di + di * (dt_rank + 2 * N) + dt_rank * di + di * d)
    if t == "shortconv":
        return float(d * 3 * d + d * d)
    raise ValueError(f"unknown mixer {t}")


def ffn_params(f: dict | None, d: int) -> tuple[float, float]:
    """(total, active) params of one FFN block."""
    if not f:
        return 0.0, 0.0
    if f["type"] == "dense":
        k = 3 if f.get("gated", True) else 2
        p = k * d * f["d_ff"]
        return float(p), float(p)
    k = 3 if f.get("gated", True) else 2
    E, top, de = f["n_experts"], f["top_k"], f["d_expert"]
    sh = f.get("n_shared", 0) * k * d * f.get("d_shared", de)
    if f.get("latent"):  # latent MoE (Nemotron-3 Super): experts act in a down-projected latent space
        lat = f["latent"]
        proj = 2 * d * lat
        total = E * k * lat * de + sh + proj + d * E
        active = f.get("active_top_k", top) * k * lat * de + sh + proj + d * E
        return float(total), float(active)
    dense = k * d * f.get("dense_d_ff", 0)
    router = d * E
    total = E * k * d * de + sh + dense + router
    act_top = f.get("active_top_k", top)
    active = act_top * k * d * de + sh + dense + router
    return float(total), float(active)


def count_params(spec: dict) -> dict:
    spec = as_spec_dict(spec)
    d = spec["d_model"]
    tot = act = 0.0
    for L in spec.get("layers", []):
        mp = mixer_params(L, d) if L.get("mixer", "attn") != "none" else 0.0
        for pm in L.get("parallel", []) or []:
            if not pm.get("_shared"):
                mp += mixer_params(pm, d)
        ft, fa = ffn_params(L.get("ffn"), d)
        tot += mp + ft
        act += mp + fa
    tot += spec.get("shared_block_params", 0.0)
    act += spec.get("shared_block_params_active", spec.get("shared_block_params", 0.0))
    V = spec.get("vocab", 32000)
    emb = V * d * (1 if spec.get("tied_embeddings") else 2) + spec.get("extra_embedding_params", 0)
    return {"n_total_nonemb": spec.get("n_total_nonemb") or tot,
            "n_active_nonemb": spec.get("n_active_nonemb") or act,
            "n_embedding": float(emb)}


# ----------------------------------------------------------------------------------------------
# summary features (what the T0 prior consumes)
# ----------------------------------------------------------------------------------------------
def summarize(spec: dict) -> dict:
    """Flat feature dict from an ArchSpec dict. Already-summarised dicts pass through."""
    spec = as_spec_dict(spec)
    if "layers" not in spec:
        return dict(spec)
    layers = spec["layers"]
    d = spec["d_model"]
    pc = count_params(spec)
    n = len(layers)
    mixers = []
    for L in layers:
        ms = [L.get("mixer", "attn")] + [p.get("mixer") for p in (L.get("parallel") or [])]
        mixers.append(ms)
    n_mix = sum(1 for ms in mixers if ms[0] != "none" or len(ms) > 1)
    n_glob = sum(1 for ms in mixers if any(m in ATTN_GLOBAL for m in ms))
    n_loc = sum(1 for ms in mixers if any(m in ATTN_LOCAL for m in ms) and not any(m in ATTN_GLOBAL for m in ms))
    n_lin = sum(1 for ms in mixers if any(m in LINEAR for m in ms) and not any(m in ATTN_GLOBAL | ATTN_LOCAL for m in ms))
    n_conv = sum(1 for ms in mixers if any(m in CONV for m in ms) and not any(m in ATTN_GLOBAL | ATTN_LOCAL | LINEAR for m in ms))
    n_parallel_glob = sum(1 for ms in mixers if len(ms) > 1 and any(m in ATTN_GLOBAL for m in ms))
    windows = [L.get("window") for L in layers if L.get("mixer") in ATTN_LOCAL and L.get("window")]
    lin_types = sorted({m for ms in mixers for m in ms if m in LINEAR | CONV})
    # MoE
    moe = [L["ffn"] for L in layers if L.get("ffn") and L["ffn"].get("type") == "moe"]
    dense = [L["ffn"] for L in layers if L.get("ffn") and L["ffn"].get("type") == "dense"]
    out = {
        "d_model": d, "n_layers": n, "n_mixer_layers": n_mix,
        "n_global_attn": n_glob, "n_local_attn": n_loc, "n_linear": n_lin, "n_conv": n_conv,
        "n_parallel_hybrid": n_parallel_glob,
        "frac_global": n_glob / max(n_mix, 1), "frac_local": n_loc / max(n_mix, 1),
        "frac_linear": n_lin / max(n_mix, 1), "frac_conv": n_conv / max(n_mix, 1),
        "swa_window": min(windows) if windows else None,
        "linear_types": ",".join(lin_types),
        "attn_types": ",".join(sorted({m for ms in mixers for m in ms if m in ATTN_GLOBAL | ATTN_LOCAL})),
        "n_heads": next((L.get("n_heads") for L in layers if L.get("mixer") in ATTN_GLOBAL | ATTN_LOCAL), None),
        "n_kv_heads": next((L.get("n_kv_heads") for L in layers if L.get("mixer") in ATTN_GLOBAL | ATTN_LOCAL), None),
        "head_dim": next((L.get("head_dim") for L in layers if L.get("mixer") in ATTN_GLOBAL | ATTN_LOCAL), None),
        "output_gate": any(bool(L.get("output_gate")) for L in layers if L.get("mixer") in ATTN_GLOBAL | ATTN_LOCAL),
        "is_moe": bool(moe), "n_moe_layers": len(moe), "n_dense_ffn_layers": len(dense),
        "vocab": spec.get("vocab"), "tied_embeddings": spec.get("tied_embeddings"),
        "context": spec.get("context"),
        "precision_bits": spec.get("precision_bits", 16), "precision_mode": spec.get("precision_mode", "native"),
        "train_tokens": spec.get("train_tokens"),
        **pc,
    }
    if moe:
        f = moe[len(moe) // 2]
        dff_dense = dense[0]["d_ff"] if dense else None
        out.update({
            "moe_experts": f["n_experts"], "moe_top_k": f.get("active_top_k", f["top_k"]), "moe_d_expert": f["d_expert"],
            "moe_shared": f.get("n_shared", 0), "moe_zero_experts": f.get("zero_experts", 0),
            # granularity G = d_ff(dense-equivalent) / d_expert, using 4*d (Krajewski convention) when no dense FFN
            "moe_granularity": (dff_dense or 4 * d) / f["d_expert"],
            # activation ratio over expert params (Ling EL convention: activated / total experts)
            "moe_act_ratio": (f.get("active_top_k", f["top_k"]) + f.get("n_shared", 0) * f.get("d_shared", f["d_expert"]) / f["d_expert"])
            / (f["n_experts"] + f.get("n_shared", 0) * f.get("d_shared", f["d_expert"]) / f["d_expert"]),
        })
    else:
        dff = dense[0]["d_ff"] if dense else None
        out.update({"moe_experts": 0, "moe_top_k": 0, "moe_d_expert": None, "moe_shared": 0,
                    "moe_zero_experts": 0, "moe_granularity": None, "moe_act_ratio": 1.0, "d_ff": dff})
    out["d_ff"] = out.get("d_ff") or (dense[0]["d_ff"] if dense else None)
    return out


# ----------------------------------------------------------------------------------------------
# HF config.json -> ArchSpec dict
# ----------------------------------------------------------------------------------------------
_LT_MAP = {
    "full_attention": "attn", "attention": "attn", "attn": "attn", "global": "attn", "global_attention": "attn",
    "sliding_attention": "swa", "sliding": "swa", "local": "swa", "local_attention": "swa", "swa": "swa",
    "chunked_attention": "chunked",
    "conv": "shortconv", "mamba": "mamba2", "jet": "jet",
}


def _linear_kind(mt: str) -> str:
    if mt.startswith(("qwen3_next", "qwen3_5", "qwen4", "olmo_hybrid")):
        return "gdn"
    if "minimax" in mt or "bailing_moe_linear" in mt or "sala" in mt:
        return "lightning"
    if "kimi" in mt or "bailing_hybrid" in mt:
        return "kda"
    return "linear"


def hf_to_archspec(cfg: dict, model_type: str | None = None) -> dict:
    """Best-effort conversion of an HF config.json into an ArchSpec dict.

    Returns spec with an extra key ``_notes`` (list of strings) describing heuristics applied.
    """
    notes: list[str] = []
    top = cfg
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg = {**cfg["text_config"]}
        for k in ("tie_word_embeddings",):
            if k in top and k not in cfg:
                cfg[k] = top[k]
    mt = (model_type or top.get("model_type") or cfg.get("model_type") or "").lower()
    archs = " ".join(top.get("architectures") or [])
    if not mt and "dim" in cfg:
        mt = "mistral_params"
    if not mt:
        if "Longcat" in archs:
            mt = "longcat_flash"
        elif "MiniCPM" in archs:
            mt = "minicpm"
    d = _g(cfg, "hidden_size", "d_model", "n_embd", "dim", "hidden_dim")
    n = _g(cfg, "num_hidden_layers", "n_layers", "num_layers", "n_layer")
    nh = _g(cfg, "num_attention_heads", "n_heads", "n_head", "num_heads")
    nkv = _g(cfg, "num_key_value_heads", "n_kv_heads", "num_kv_heads", "multi_query_group_num",
             "num_attention_groups", default=None)
    if nkv is None:
        if _g(cfg, "multi_query") or (mt == "falcon" and not _g(cfg, "new_decoder_architecture")):
            nkv = 1 if _g(cfg, "multi_query", default=mt == "falcon") else nh
        else:
            nkv = nh
    if mt == "falcon" and _g(cfg, "new_decoder_architecture"):
        nkv = _g(cfg, "num_kv_heads", default=nh)
    hd = _g(cfg, "head_dim", "attention_head_dim", "kv_channels", default=None) or (d // nh if nh else None)
    V = _g(cfg, "vocab_size", "padded_vocab_size", default=32000)
    tied = bool(_g(cfg, "tie_word_embeddings", "tie_embedding", "tied_embeddings", default=False))
    if mt in ("gpt_neox",):
        tied = False
    if "tie_word_embeddings" not in cfg and "tie_embedding" not in cfg and (mt.startswith("gemma") or mt.startswith("minicpm") or mt.startswith("lfm2")):
        tied = True  # HF default for these model classes
    ctx = _g(cfg, "max_position_embeddings", "max_position_embedding", "n_positions", "seq_length", "max_seq_len",
             "max_sequence_length", default=None)
    dff = _g(cfg, "intermediate_size", "ffn_hidden_size", "n_inner", "ffn_dim", "hidden_dim_ffn", default=None)
    if mt == "lfm2" and _g(cfg, "block_ff_dim"):
        dff = _g(cfg, "block_ff_dim")
        if _g(cfg, "block_auto_adjust_ff_dim"):
            dff = int(2 * dff / 3)
            dff = int(_g(cfg, "block_ffn_dim_multiplier", default=1.0) * dff)
            mo = _g(cfg, "block_multiple_of", default=256)
            dff = mo * ((dff + mo - 1) // mo)
            notes.append("lfm2: auto-adjusted ff dim")
    if mt == "mistral_params":
        dff = _g(cfg, "hidden_dim")
        nh, nkv = cfg.get("n_heads"), cfg.get("n_kv_heads")
        V = cfg.get("vocab_size", V)
    if dff is None:
        if mt in ("gpt_neox", "gptj", "phi", "falcon", "gpt2", "bloom", "openlm"):
            dff = 4 * d
        elif mt == "openlm":
            dff = None
    if mt == "openlm":  # DCLM: swiglu with hidden = 256*ceil(8/3 d /256)
        dff = 256 * math.ceil(8 * d / 3 / 256)
        notes.append("openlm: swiglu d_ff=256*ceil(8d/3/256)")
    gated = mt not in ("gpt_neox", "gptj", "phi", "falcon", "gpt2", "bloom", "starcoder2", "stablelm_epoch") \
        and _g(cfg, "hidden_act", "activation_function", default="silu") not in ("gelu_new", "gelu_fast") or mt in ("gemma", "gemma2", "gemma3_text", "gemma4_text")
    if mt == "stablelm":
        gated = True
    if mt == "nemotron":  # Minitron: squared-relu, non-gated
        gated = False
    if mt == "granite" or mt == "granitemoe":
        gated = True

    # ---------------- per-layer mixer pattern ----------------
    layer_mixers: list[str] = []
    lt = _g(cfg, "layer_types", "layers_block_type", "mixer_types", "layer_type")
    if mt == "nemotron_h":
        pass  # handled below
    elif mt == "hymba":
        g_idx = set(_g(cfg, "global_attn_idx", default=[]))
        layer_mixers = ["attn" if i in g_idx else "swa" for i in range(n)]
    elif isinstance(lt, list) and len(lt) >= n:
        for x in lt[:n]:
            x = str(x).lower()
            if x in _LT_MAP:
                layer_mixers.append(_LT_MAP[x])
            elif "linear" in x or "lightning" in x:
                layer_mixers.append(_linear_kind(mt))
            elif x in ("minicpm4", "sparse"):
                layer_mixers.append("sparse_attn")
            elif x == "hybrid":
                layer_mixers.append("mamba2")  # zamba2: mamba + shared attention block, handled below
            elif x == "h":
                layer_mixers.append("swa")
            else:
                layer_mixers.append("attn")
                notes.append(f"unknown layer type {x} -> attn")
    elif _g(cfg, "full_attn_idxs") is not None and mt.startswith("lfm2"):
        fi = set(_g(cfg, "full_attn_idxs"))
        layer_mixers = ["attn" if i in fi else "shortconv" for i in range(n)]
    elif _g(cfg, "linear_attn_config.full_attn_layers"):
        full = set(_g(cfg, "linear_attn_config.full_attn_layers"))
        layer_mixers = ["mla" if (i + 1) in full else "kda" for i in range(n)]
    elif _g(cfg, "attn_type_list"):
        al = _g(cfg, "attn_type_list")
        layer_mixers = ["attn" if a == 1 else _linear_kind(mt) for a in al[:n]]
    elif _g(cfg, "hybrid_layer_pattern") and isinstance(_g(cfg, "hybrid_layer_pattern"), list):
        layer_mixers = ["attn" if a == 0 else "swa" for a in _g(cfg, "hybrid_layer_pattern")[:n]]
    elif _g(cfg, "full_attention_interval"):
        k = _g(cfg, "full_attention_interval")
        layer_mixers = ["attn" if (i + 1) % k == 0 else _linear_kind(mt) for i in range(n)]
    elif mt in ("bailing_moe_linear", "bailing_hybrid") and _g(cfg, "layer_group_size"):
        k = _g(cfg, "layer_group_size")
        lin = "lightning" if mt == "bailing_moe_linear" else "kda"
        glob = "attn" if mt == "bailing_moe_linear" else "mla"
        layer_mixers = [glob if (i + 1) % k == 0 or i == n - 1 else lin for i in range(n)]
        notes.append(f"{mt}: assumed last layer of each group of {k} is softmax attention")
    elif mt == "jamba":
        per, off = cfg["attn_layer_period"], cfg["attn_layer_offset"]
        layer_mixers = ["attn" if i % per == off else "mamba1" for i in range(n)]
    elif mt in ("falcon_mamba", "mamba"):
        layer_mixers = ["mamba1"] * n
    elif mt == "falcon_h1":
        layer_mixers = ["attn"] * n  # + parallel mamba2 (below)
    elif mt == "baichuan_m1":
        sw = set(_g(cfg, "sliding_window_layers", default=[]))
        layer_mixers = ["swa" if i in sw else "attn" for i in range(n)]
    elif mt == "gemma2":
        layer_mixers = ["swa" if i % 2 == 0 else "attn" for i in range(n)]
    elif mt in ("gemma3_text", "gemma3") and _g(cfg, "sliding_window_pattern"):
        k = _g(cfg, "sliding_window_pattern")
        layer_mixers = ["attn" if (i + 1) % k == 0 else "swa" for i in range(n)]
    elif mt in ("llama4_text", "llama4") and _g(cfg, "attention_chunk_size"):
        nrl = _g(cfg, "no_rope_layers")
        if isinstance(nrl, list) and len(nrl) == n:
            layer_mixers = ["chunked" if r else "attn" for r in nrl]
        else:
            layer_mixers = ["attn" if (i + 1) % 4 == 0 else "chunked" for i in range(n)]
    elif mt in ("deepseek_v2", "deepseek_v3", "kimi_k2", "glm4_moe_lite", "longcat_flash", "mistral_params") and \
            _g(cfg, "kv_lora_rank"):
        layer_mixers = ["mla"] * n
    elif mt in ("deepseek_v32", "glm_moe_dsa", "deepseek_v4"):
        layer_mixers = ["sparse_attn"] * n
        notes.append(f"{mt}: DSA/compressed sparse attention treated as global sparse attention")
    else:
        layer_mixers = ["attn"] * n
    if mt in ("minicpm",) and _g(cfg, "sparse_config"):
        layer_mixers = ["sparse_attn"] * n
    if mt == "mistral_params" and _g(cfg, "kv_lora_rank"):
        layer_mixers = ["mla"] * n
    # global sliding window on all layers (Mistral v0.1, Phi-3-small...)
    sw_all = _g(cfg, "sliding_window", default=None)
    use_sw = _g(cfg, "use_sliding_window", default=None)
    if mt in ("mistral",) and sw_all and use_sw is not False and all(m == "attn" for m in layer_mixers):
        if sw_all < (ctx or 0):
            layer_mixers = ["swa"] * n
            notes.append(f"mistral sliding window {sw_all} on all layers")

    # ---------------- attention dims ----------------
    def attn_dict(kind: str, i: int) -> dict:
        m = {"mixer": kind, "n_heads": nh, "n_kv_heads": nkv, "head_dim": hd}
        if kind in ("swa", "chunked"):
            m["window"] = _g(cfg, "sliding_window", "sliding_window_size", "attention_window_size", "attention_chunk_size",
                             "swa.window_size", "efficient_attention_config.swa.window_size", default=4096)
            if kind == "chunked":
                m["window"] = _g(cfg, "attention_chunk_size", default=8192)
            if _g(cfg, "swa_num_attention_heads"):
                m["n_heads"] = _g(cfg, "swa_num_attention_heads")
                m["n_kv_heads"] = _g(cfg, "swa_num_key_value_heads", default=nkv)
                m["head_dim"] = _g(cfg, "swa_head_dim", default=hd)
                m["v_head_dim"] = _g(cfg, "swa_v_head_dim", default=None)
            if _g(cfg, "num_swa_attention_heads"):
                m["n_heads"] = _g(cfg, "num_swa_attention_heads")
                m["n_kv_heads"] = _g(cfg, "num_swa_key_value_heads", default=nkv)
            if _g(cfg, "attention_other_setting.attention_type") == "sliding_attention":
                m["n_heads"] = _g(cfg, "attention_other_setting.num_attention_heads", default=nh)
                m["n_kv_heads"] = _g(cfg, "attention_other_setting.num_attention_groups", default=nkv)
        if kind == "attn" and _g(cfg, "global_head_dim") and mt.startswith("gemma4"):
            m["head_dim"] = _g(cfg, "global_head_dim")
            m["n_kv_heads"] = _g(cfg, "num_global_key_value_heads", default=nkv)
            m["kv_shared"] = bool(_g(cfg, "attention_k_eq_v", default=False))
        if _g(cfg, "v_head_dim") and kind not in ("mla",):
            m["v_head_dim"] = m.get("v_head_dim") or _g(cfg, "v_head_dim")
        if kind in ("mla", "sparse_attn") and _g(cfg, "kv_lora_rank"):
            m.update(mixer="mla" if kind == "mla" else "sparse_attn")
            m.update(q_lora=_g(cfg, "q_lora_rank", default=None), kv_lora=_g(cfg, "kv_lora_rank"),
                     rope_dim=_g(cfg, "qk_rope_head_dim", default=64), nope_dim=_g(cfg, "qk_nope_head_dim", default=128),
                     v_head_dim=_g(cfg, "v_head_dim", default=128), n_kv_heads=nh)
            if kind == "sparse_attn":
                m["_mla_params"] = True
        if _g(cfg, "attn_output_gate", "attn_use_output_gate", "use_head_wise_attn_gate", "headwise_attn_output_gate",
              "gated_attention_proj_granularity_type"):
            gtype = _g(cfg, "gated_attention_proj_granularity_type", default=None)
            m["output_gate"] = "headwise" if (gtype == "head_wise" or _g(cfg, "use_head_wise_attn_gate")) else "elementwise"
        return m

    def linear_dict(kind: str) -> dict:
        if kind == "gdn" or kind == "jet":
            return {"mixer": kind, "n_heads": _g(cfg, "linear_num_value_heads", default=nh),
                    "n_kv_heads": _g(cfg, "linear_num_key_heads", default=nh),
                    "n_v_heads": _g(cfg, "linear_num_value_heads", default=nh),
                    "head_dim": _g(cfg, "linear_key_head_dim", "efficient_attention_config.jet.head_dim", default=128 if kind == "gdn" else 96),
                    "v_head_dim": _g(cfg, "linear_value_head_dim", default=None) or (2 * _g(cfg, "efficient_attention_config.jet.head_dim", default=96) if kind == "jet" else 128)}
        if kind == "kda":
            khd = _g(cfg, "linear_attn_config.head_dim", "head_dim", default=128)
            kh = _g(cfg, "linear_attn_config.num_heads", default=nh)
            return {"mixer": "kda", "n_heads": kh, "n_kv_heads": kh, "n_v_heads": kh, "head_dim": khd, "v_head_dim": khd}
        if kind == "lightning":
            return {"mixer": "lightning", "n_heads": _g(cfg, "lightning_nh", default=nh),
                    "n_kv_heads": _g(cfg, "lightning_nkv", default=nh), "n_v_heads": _g(cfg, "lightning_nh", default=nh),
                    "head_dim": _g(cfg, "lightning_head_dim", "head_dim", default=hd), "v_head_dim": _g(cfg, "lightning_head_dim", "head_dim", default=hd)}
        if kind == "mamba1" and mt in ("falcon_mamba", "mamba"):
            return {"mixer": "mamba1", "d_inner": _g(cfg, "intermediate_size", default=2 * d),
                    "state_dim": _g(cfg, "state_size", default=16), "dt_rank": _g(cfg, "time_step_rank", default=None)}
        if kind in ("mamba2", "mamba1"):
            return {"mixer": kind, "expand": _g(cfg, "mamba_expand", "expand", default=2),
                    "d_inner": _g(cfg, "mamba_d_ssm", default=None) or (_g(cfg, "mamba_num_heads", "n_mamba_heads", default=0) * _g(cfg, "mamba_head_dim", "mamba_headdim", default=64)) or None,
                    "state_dim": _g(cfg, "ssm_state_size", "mamba_d_state", "state_size", "d_state", default=16 if kind == "mamba1" else 128),
                    "n_groups": _g(cfg, "n_groups", "mamba_n_groups", "mamba_ngroups", default=1),
                    "n_ssm_heads": _g(cfg, "mamba_num_heads", "mamba_n_heads", "n_mamba_heads", default=None),
                    "dt_rank": _g(cfg, "mamba_dt_rank", "time_step_rank", default=None)}
        if kind == "shortconv":
            return {"mixer": "shortconv"}
        return {"mixer": kind, "n_heads": nh, "n_kv_heads": nh, "head_dim": hd}

    # ---------------- FFN pattern ----------------
    E = _g(cfg, "n_routed_experts", "num_local_experts", "moe_num_experts", "moe.num_experts", "num_experts", default=0) or 0
    if mt.startswith("gemma4") and not _g(cfg, "enable_moe_block", default=False):
        E = 0
    if mt in ("hymba",):
        E = 0
    topk = _g(cfg, "num_experts_per_tok", "experts_per_token", "moe_topk", "moe_top_k", "moe_k", "top_k_experts",
              "num_experts_per_token", "moe.num_experts_per_tok", default=0)
    if isinstance(topk, list):
        topk = topk[len(topk) // 2]
    de = _g(cfg, "moe_intermediate_size", "expert_ffn_hidden_size", "expert_hidden_dim", "moe.expert_hidden_dim",
            "routed_expert_hidden_size", default=None)
    if isinstance(de, list):
        de = de[len(de) // 2]
    if E and de is None:
        de = dff  # mixtral, gpt-oss, minimax, jamba, olmoe, granitemoe
    n_sh = _g(cfg, "n_shared_experts", "num_shared_experts", "moe_num_shared_experts", "moe.num_shared_experts",
              "num_shared_expert", "n_shared_experts", default=0) or 0
    if isinstance(n_sh, list):
        n_sh = n_sh[len(n_sh) // 2]
    d_sh = _g(cfg, "shared_expert_intermediate_size", "moe_shared_expert_intermediate_size", "share_expert_dim",
              "shared_intermediate_size", default=None)
    if mt == "qwen2_moe" and d_sh:
        n_sh = 1
    if d_sh and not n_sh:
        n_sh = 1
    if mt.startswith("minimax") and not d_sh:
        n_sh = 0
    if mt == "nemotron_h" and _g(cfg, "moe_shared_expert_intermediate_size"):
        n_sh, d_sh = 1, _g(cfg, "moe_shared_expert_intermediate_size")
    if n_sh and not d_sh:
        d_sh = de
    dense_dff = _g(cfg, "dense_intermediate_size", default=None) or dff
    if mt in ("mixtral", "olmoe", "granitemoe", "jamba", "gpt_oss", "minimax", "minimax_m2", "qwen2_moe", "qwen3_moe",
              "qwen3_next", "qwen3_5_moe_text", "qwen3_5_moe", "llama4_text", "llama4"):
        if mt in ("llama4_text", "llama4"):
            dense_dff = _g(cfg, "intermediate_size_mlp", default=dff)
    # which layers are MoE
    moe_layers = [bool(E)] * n
    fkd = _g(cfg, "first_k_dense_replace", "num_dense_layers", "moe.first_k_dense_replace", default=None)
    if E:
        mlf = _g(cfg, "moe_layer_freq")
        if isinstance(mlf, list) and len(mlf) >= n:
            moe_layers = [bool(x) for x in mlf[:n]]
        elif fkd:
            moe_layers = [i >= fkd for i in range(n)]
        if _g(cfg, "moe_layers_enum"):
            idx = {int(x) for x in str(_g(cfg, "moe_layers_enum")).split(",")}
            moe_layers = [i in idx for i in range(n)]
        if _g(cfg, "moe_layer_start_index") is not None:
            s0, s1 = _g(cfg, "moe_layer_start_index"), _g(cfg, "moe_layer_end_index", default=n - 1)
            if isinstance(s0, list):
                s0, s1 = s0[0], s1[0] if isinstance(s1, list) else s1
            moe_layers = [s0 <= i <= s1 for i in range(n)]
        if mt == "jamba":
            per, off = cfg["expert_layer_period"], cfg["expert_layer_offset"]
            moe_layers = [i % per == off for i in range(n)]
        step = _g(cfg, "interleave_moe_layer_step", "decoder_sparse_step", default=1)
        if step and step > 1:
            moe_layers = [(i + 1) % step == 0 for i in range(n)]
        mlo = _g(cfg, "mlp_only_layers", default=[])
        if mlo:
            moe_layers = [m and i not in mlo for i, m in enumerate(moe_layers)]

    def ffn_dict(i: int):
        if moe_layers[i]:
            f = {"type": "moe", "n_experts": E, "top_k": topk, "d_expert": de, "n_shared": n_sh, "d_shared": d_sh or de,
                 "gated": True}
            if mt.startswith("gemma4") and _g(cfg, "enable_moe_block"):
                f["dense_d_ff"] = dff
            if mt == "hunyuan" and _g(cfg, "use_mixed_mlp_moe"):
                f["n_shared"], f["d_shared"] = 1, (_g(cfg, "intermediate_size") or de)
            zero = _g(cfg, "zero_expert_num", default=0)
            if zero:
                f["zero_experts"] = zero
            return f
        return {"type": "dense", "d_ff": dense_dff, "gated": gated}

    # ---------------- assemble ----------------
    layers: list[dict] = []
    if mt == "nemotron_h":
        pat = _g(cfg, "hybrid_override_pattern")
        for ch in pat:
            if ch == "M":
                layers.append({**linear_dict("mamba2"), "ffn": None})
            elif ch == "*":
                layers.append({**attn_dict("attn", 0), "ffn": None})
            elif ch == "-":
                layers.append({"mixer": "none", "ffn": {"type": "dense", "d_ff": dff, "gated": False}})
            elif ch == "E":
                layers.append({"mixer": "none", "ffn": {"type": "moe", "n_experts": E, "top_k": topk, "d_expert": de,
                                                        "n_shared": n_sh, "d_shared": d_sh or de, "gated": False,
                                                        "latent": _g(cfg, "moe_latent_size", default=None)}})
        notes.append("nemotron_h: one sublayer per pattern char; MLP is squared-ReLU (non-gated)")
    else:
        for i in range(n):
            k = layer_mixers[i] if i < len(layer_mixers) else "attn"
            if k in ("attn", "swa", "chunked", "mla", "sparse_attn"):
                L = attn_dict(k, i)
            else:
                L = linear_dict(k)
            if mt == "falcon_h1":
                L["parallel"] = [linear_dict("mamba2")]
                L["parallel"][0]["d_inner"] = _g(cfg, "mamba_d_ssm", default=None) or int(_g(cfg, "mamba_expand", default=2) * d)
                L["parallel"][0]["n_ssm_heads"] = _g(cfg, "mamba_n_heads", default=None)
                L["parallel"][0]["state_dim"] = _g(cfg, "mamba_d_state", default=256)
            if mt == "hymba":
                L["parallel"] = [linear_dict("mamba1")]
            if mt == "zamba2" and i < len(lt or []) and str(lt[i]).lower() == "hybrid":
                L["shared_attn_here"] = True
            L["ffn"] = ffn_dict(i) if mt != "zamba2" and not (mt in ("falcon_mamba", "mamba")) else None
            layers.append(L)
    extra_emb = 0
    if mt.startswith("gemma4") and _g(cfg, "hidden_size_per_layer_input"):
        extra_emb = _g(cfg, "vocab_size_per_layer_input", default=V) * _g(cfg, "hidden_size_per_layer_input") * n
        notes.append("gemma4: per-layer input embeddings counted as embedding params")
    if _g(cfg, "ngram_vocab_size_ratio"):
        extra_emb = V * _g(cfg, "ngram_vocab_size_ratio") * d * 0  # value set from API total later
        notes.append("longcat-lite: n-gram embedding table present (counted via API total)")
    spec = {"d_model": d, "vocab": V, "tied_embeddings": tied, "context": ctx, "layers": layers,
            "extra_embedding_params": extra_emb, "model_type": mt, "_notes": notes}
    if mt == "zamba2":
        # two shared transformer blocks (attention on concat(2d) + MLP), reused at hybrid_layer_ids
        ad = _g(cfg, "attention_hidden_size", default=2 * d)
        nb = _g(cfg, "num_mem_blocks", default=1)
        blk = 4 * ad * ad + 3 * d * _g(cfg, "ffn_hidden_size", default=4 * d)
        spec["shared_block_params"] = nb * blk
        for L in layers:
            if L.get("shared_attn_here"):
                L["parallel"] = [{"mixer": "attn", "n_heads": nh, "n_kv_heads": nh, "head_dim": ad // nh, "_shared": True}]
        notes.append("zamba2: shared attention blocks counted once (shared_block_params)")
    # zamba2 parallel attn params would double count -> zero them
    for L in layers:
        for p in L.get("parallel", []) or []:
            if p.get("_shared"):
                p["mixer"] = "attn"
    return spec


def strip_shared_params(spec: dict) -> dict:
    """Zamba-style shared blocks: count_params must not count parallel '_shared' mixers per layer."""
    return spec
