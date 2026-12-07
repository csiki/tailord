"""Architecture variants of a base HF checkpoint without materialising weights (HWOPT pilot, plan/HWOPT_PILOT.md).

A variant directory holds `config.json` (the base text config with num_hidden_layers / layer_types patched),
`variant.json` and symlinks to the base tokenizer files:

    {"base": "../Qwen3.5-4B-Base",          # relative to the variant dir, or absolute
     "layers": [0, 1, ..., 17, 17, 18, ...],  # parent layer index for every variant layer (drop = omit, loop = repeat)
     "select": {}}                            # optional OopsModel.from_pretrained select (ffn / heads / vocab)

Both loaders understand it: `OopsModel.from_pretrained` (fast runner, bench, capture) via `resolve()`, and the HF
eval backend via `apply_hf()`, which rebuilds the decoder-layer ModuleList (deep copies for repeated layers so each
copy has its own cache slot; weights are tied back to the parent's Parameters).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path


def load(path) -> dict | None:
    p = Path(path) / "variant.json"
    if not p.exists():
        return None
    v = json.loads(p.read_text())
    b = Path(v["base"])
    v["base"] = str((Path(path) / b).resolve() if not b.is_absolute() else b)
    v["dir"] = str(Path(path).resolve())
    return v


def resolve(path):
    """(weights path, variant dict or None, text config of what to build). For a plain checkpoint the weights path
    is `path` itself."""
    v = load(path)
    if v is None:
        return Path(path), None
    return Path(v["base"]), v


def _set_idx(mod, i: int, layer_types: list[str]):
    for m in [mod] + [x for x in mod.modules() if x is not mod]:
        if hasattr(m, "layer_idx"):
            m.layer_idx = i
    if hasattr(mod, "block_type"):
        mod.block_type = layer_types[i]
    if hasattr(mod, "layer_type"):
        mod.layer_type = layer_types[i]


def apply_hf(model, v: dict):
    """Reorder / repeat the decoder layers of a loaded transformers model in place."""
    import torch.nn as nn

    tm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    cfg_txt = json.loads((Path(v["dir"]) / "config.json").read_text())
    tc = cfg_txt.get("text_config", cfg_txt)
    layers, types = v["layers"], list(tc["layer_types"])
    assert len(layers) == len(types) == tc["num_hidden_layers"], (len(layers), len(types), tc["num_hidden_layers"])
    old = list(tm.layers)
    new, seen = [], set()
    for i, j in enumerate(layers):
        blk = old[j]
        if j in seen:  # repeated layer: own module (cache slot), parameters tied to the first copy
            src = blk
            blk = copy.deepcopy(src)
            for (n, p_new), (_, p_src) in zip(blk.named_parameters(), src.named_parameters()):
                parent = blk.get_submodule(n.rsplit(".", 1)[0]) if "." in n else blk
                setattr(parent, n.rsplit(".", 1)[-1], p_src)
        seen.add(j)
        _set_idx(blk, i, types)
        new.append(blk)
    tm.layers = nn.ModuleList(new)
    for c in (tm.config, model.config, getattr(model.config, "text_config", None)):
        if c is not None and hasattr(c, "layer_types"):
            c.layer_types = types
            c.num_hidden_layers = len(types)
    keep = v.get("select", {}).get("vocab")
    if keep:
        apply_hf_vocab(model, tm, list(keep))
    sel = v.get("select", {})
    for i, blk in enumerate(tm.layers):
        ffn = sel.get(str(i), sel.get(i, {})).get("ffn") if isinstance(sel.get(str(i), sel.get(i, {})), dict) else None
        if ffn is not None:
            apply_hf_ffn(blk, list(ffn))
    return model


def apply_hf_ffn(blk, keep: list):
    """Structured FFN prune of one decoder layer: keep the given intermediate channels (gate/up rows, down columns)."""
    import torch
    import torch.nn as nn
    idx = torch.as_tensor(keep, dtype=torch.long, device=blk.mlp.gate_proj.weight.device)
    mlp = blk.mlp
    for name in ("gate_proj", "up_proj"):
        lin = getattr(mlp, name)
        new = nn.Linear(lin.in_features, len(keep), bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype)
        new.weight = nn.Parameter(lin.weight[idx].detach().clone(), requires_grad=False)
        setattr(mlp, name, new)
    lin = mlp.down_proj
    new = nn.Linear(len(keep), lin.out_features, bias=lin.bias is not None, device=lin.weight.device, dtype=lin.weight.dtype)
    new.weight = nn.Parameter(lin.weight[:, idx].detach().clone(), requires_grad=False)
    mlp.down_proj = new
    if hasattr(mlp, "intermediate_size"):
        mlp.intermediate_size = len(keep)


def apply_hf_vocab(model, tm, keep: list, floor: float = 20.0):
    """Keep only the token ids in `keep` (ascending): slice the embedding / tied head to those rows, map input ids
    (dropped ids -> the row of the rarest kept id), and expand the logits back to the full vocabulary with dropped
    ids at logsumexp(kept) - floor nats (a defined 'unknown token' penalty instead of -inf)."""
    import torch
    import torch.nn as nn
    W = tm.embed_tokens.weight
    V, K = W.shape[0], len(keep)
    dev = W.device
    keep_t = torch.as_tensor(keep, dtype=torch.long, device=dev)
    vmap = torch.full((V,), K - 1, dtype=torch.long, device=dev)
    vmap[keep_t] = torch.arange(K, device=dev)
    tied = model.lm_head.weight.data_ptr() == W.data_ptr()
    emb = nn.Embedding(K, W.shape[1], device=dev, dtype=W.dtype)
    emb.weight = nn.Parameter(W[keep_t].detach().clone(), requires_grad=False)
    head = nn.Linear(W.shape[1], K, bias=False, device=dev, dtype=W.dtype)
    head.weight = emb.weight if tied else nn.Parameter(model.lm_head.weight[keep_t].detach().clone(), requires_grad=False)
    tm.embed_tokens, model.lm_head = emb, head
    emb.register_forward_pre_hook(lambda m, args: (vmap[args[0]],) + tuple(args[1:]))

    def expand(m, args, out):
        full = (torch.logsumexp(out.float(), -1, keepdim=True) - floor).to(out.dtype).expand(*out.shape[:-1], V).clone()
        full[..., keep_t] = out
        return full
    head.register_forward_hook(expand)
    for c in (tm.config, model.config, getattr(model.config, "text_config", None)):
        if c is not None and hasattr(c, "vocab_size"):
            c.vocab_size = V
    model._hwopt_vocab = K


def hf_pretrained_path(path) -> str:
    """Path to hand to transformers' from_pretrained (the base for a variant)."""
    v = load(path)
    return v["base"] if v else str(path)


# ------------------------------------------------------------------------------------------- LoRA heal
class LoRALinear(__import__("torch").nn.Module):
    """y = W x + (alpha/r) B A x; W frozen (bf16), A/B trainable fp32."""

    def __init__(self, base, r: int = 64, alpha: float = 128.0):
        import torch
        import torch.nn as nn
        super().__init__()
        self.base = base
        base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
        self.r, self.scale = r, alpha / r
        # kaiming-like init (std 1/sqrt(fan_in), as in the reference LoRA); the earlier 1/sqrt(r) was 6x too large and
        # the 8M-token heals diverged (val KL 0.04 -> 0.36 in 100 steps)
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** .5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        import torch.nn.functional as F
        y = self.base(x)
        return y + (F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale).to(y.dtype)

    def delta(self):
        return (self.B @ self.A * self.scale)


def add_lora(model, r: int = 64, alpha: float = 128.0, target=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                                "down_proj", "in_proj_qkv", "in_proj_z", "in_proj_b",
                                                                "in_proj_a", "out_proj")) -> dict:
    """Wrap every target nn.Linear of the text decoder layers; returns {hf weight key: LoRALinear}."""
    import torch.nn as nn
    tm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    prefix = "model.language_model." if hasattr(model.model, "language_model") else "model."
    out = {}
    for name, mod in list(tm.layers.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if isinstance(mod, nn.Linear) and leaf in target:
            parent = tm.layers.get_submodule(name.rsplit(".", 1)[0])
            lw = LoRALinear(mod, r, alpha)
            setattr(parent, leaf, lw)
            out[prefix + "layers." + name + ".weight"] = lw
    return out


def lora_state(loras: dict) -> dict:
    return {k: dict(A=m.A.detach().cpu(), B=m.B.detach().cpu(), scale=m.scale) for k, m in loras.items()}


def load_lora_state(loras: dict, sd: dict):
    for k, m in loras.items():
        m.A.data.copy_(sd[k]["A"].to(m.A.device))
        m.B.data.copy_(sd[k]["B"].to(m.B.device))
        m.scale = sd[k]["scale"]


def lora_after_edit(v: dict) -> bool:
    """True when the LoRA was trained on the structurally edited modules (FFN prune): merge after apply_hf."""
    sel = v.get("select") or {}
    return any(isinstance(x, dict) and "ffn" in x for x in sel.values())


def lora_file(v: dict):
    p = Path(v["dir"]) / "lora.pt"
    return p if p.exists() else None


def merge_lora_hf(model, sd: dict):
    """Add the LoRA deltas into the base weights of a loaded transformers model (no wrappers)."""
    import torch
    named = dict(model.named_parameters())
    n = 0
    with torch.no_grad():
        for k, d in sd.items():
            w = named[k]
            w.add_((d["B"].to(w.device).float() @ d["A"].to(w.device).float() * d["scale"]).to(w.dtype))
            n += 1
    return n


class LoraCheckpoint:
    """HFCheckpoint wrapper that merges LoRA deltas into the tensors it hands out (fast runner path)."""

    def __init__(self, ck, sd: dict):
        self.ck, self.sd = ck, sd
        self.lm_prefix = ck.lm_prefix

    def get(self, key):
        t = self.ck.get(key)
        d = self.sd.get(key)
        if d is None:
            return t
        if d["B"].shape[0] != t.shape[0] or d["A"].shape[1] != t.shape[1]:
            # LoRA trained on a pruned module (shape differs from the checkpoint tensor): the fast runner is used for
            # timing only, so the delta is skipped rather than scattered
            return t
        return (t.float() + d["B"].float() @ d["A"].float() * d["scale"]).to(t.dtype)

    def __getattr__(self, n):
        return getattr(self.ck, n)
