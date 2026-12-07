"""ArchSpec: a model architecture as global settings + a list of layer slots.

YAML form (see models/archspecs/*.yaml):

    name: Qwen3.5-4B
    vocab: 248320
    d_model: 2560
    tied: true
    mtp_heads: 1          # number of MTP modules (draft steps); each is fc glue + mtp_depth blocks
    mtp_depth: 1          # transformer layers per MTP module (HF mtp_num_hidden_layers); omitted when 1
    max_context: 131072
    track: A
    precision: {weights: {attn: 16, ...}, group_size: 128, kv_cache: 16, state: 32, act: 16}
    slots:
      lin:  {mixer: {op: GatedDeltaNet, n_k: 16, ...}, channel: {op: SwiGLU, f: 9216}}
      full: {mixer: {op: GatedGQA, n_h: 16, ...},     channel: {op: SwiGLU, f: 9216}}
    layout: "(lin lin lin full)*8"
    mtp_slot: full

Tensor classes for precision: embed, lm_head, attn (softmax-attention projections), mixer (recurrent-mixer
projections), ffn (dense FFN + shared experts), experts (routed experts), router, norm (norms, convs, gates
vectors, A_log ...), mtp_fc.

A mixer or channel op `NoOp` (aliases Identity, Skip) removes that branch together with its pre-norm.
"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .catalog import load_catalog

NOOP_FAMILY = "identity"


def is_noop(op: "OpSpec | str") -> bool:
    """True for the NoOp/Identity/Skip op: the branch and its norm are absent."""
    name = op if isinstance(op, str) else op.op
    cat = load_catalog()
    return name in cat and cat[name].family == NOOP_FAMILY


TENSOR_CLASSES = ("embed", "lm_head", "attn", "mixer", "ffn", "experts", "router", "norm", "mtp_fc")


@dataclass
class OpSpec:
    op: str
    hp: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "OpSpec":
        d = dict(d)
        return cls(op=d.pop("op"), hp=d)

    def to_dict(self) -> dict:
        return {"op": self.op, **self.hp}


@dataclass
class LayerSlot:
    mixer: OpSpec
    channel: OpSpec
    norm: str = "RMSNorm"
    residual: str = "prenorm"  # prenorm | sandwich | mHC | ...

    @classmethod
    def from_dict(cls, d: dict) -> "LayerSlot":
        return cls(mixer=OpSpec.from_dict(d["mixer"]), channel=OpSpec.from_dict(d["channel"]),
                   norm=d.get("norm", "RMSNorm"), residual=d.get("residual", "prenorm"))

    def to_dict(self) -> dict:
        out = {"mixer": self.mixer.to_dict(), "channel": self.channel.to_dict()}
        if self.norm != "RMSNorm":
            out["norm"] = self.norm
        if self.residual != "prenorm":
            out["residual"] = self.residual
        return out


@dataclass
class Precision:
    weights: dict = field(default_factory=lambda: {c: 16 for c in TENSOR_CLASSES})
    group_size: int = 128     # quantization group for < 8-bit weights (one fp16 scale per group)
    kv_cache: int = 16
    state: int = 32           # recurrent state (GDN/KDA/Mamba)
    act: int = 16
    w8a8: bool = False        # int8 weights also quantize activations (int8 tensor cores in prefill)

    def bits(self, cls: str) -> float:
        return self.weights.get(cls, 16)

    def weight_bytes(self, cls: str, n: float) -> float:
        b = self.bits(cls)
        scale = n / self.group_size * 2 if b < 8 else 0.0
        return n * b / 8 + scale

    @classmethod
    def preset(cls, name: str, tied: bool = False) -> "Precision":
        """bf16 | int8 | int4. Floors: router >= 16, lm_head >= 16, embed >= 8, norms 16 (PLAN §2.2)."""
        if name == "bf16":
            w = {c: 16 for c in TENSOR_CLASSES}
        elif name in ("int8", "int4"):
            lb = 8 if name == "int8" else 4
            w = {"embed": 16 if tied else 8, "lm_head": 16, "attn": lb, "mixer": lb, "ffn": lb, "experts": lb,
                 "router": 16, "norm": 16, "mtp_fc": lb}
        else:
            raise ValueError(name)
        return cls(weights=w, w8a8=(name == "int8"))


def expand_layout(layout: str) -> list[str]:
    """'(lin lin lin full)*8 full*2 lin' -> list of slot names."""
    toks = re.findall(r"\(|\)\*?\d*|[A-Za-z_][\w\-]*(?:\*\d+)?", layout)
    stack: list[list[str]] = [[]]
    for tok in toks:
        if tok == "(":
            stack.append([])
        elif tok.startswith(")"):
            grp = stack.pop()
            stack[-1].extend(grp * int(tok[2:] or 1) if "*" in tok else grp)
        else:
            name, _, n = tok.partition("*")
            stack[-1].extend([name] * int(n or 1))
    assert len(stack) == 1, f"unbalanced layout {layout!r}"
    return stack[0]


def compress_layout(names: list[str]) -> str:
    """Inverse of expand_layout for the common periodic case."""
    n = len(names)
    for p in range(1, n + 1):
        if n % p == 0 and names == names[:p] * (n // p):
            period = names[:p]
            if n // p == 1:
                break
            return (f"({' '.join(period)})*{n // p}" if p > 1 else f"{period[0]}*{n}")
    # run-length fallback
    out, i = [], 0
    while i < n:
        j = i
        while j < n and names[j] == names[i]:
            j += 1
        out.append(names[i] if j - i == 1 else f"{names[i]}*{j - i}")
        i = j
    return " ".join(out)


@dataclass
class ArchSpec:
    name: str
    vocab: int
    d_model: int
    layers: list[LayerSlot]
    tied: bool = False
    mtp_heads: int = 0
    mtp_depth: int = 1               # blocks (mtp_layer copies) per MTP module
    mtp_layer: LayerSlot | None = None
    precision: Precision = field(default_factory=Precision)
    max_context: int = 32768
    track: str = "A"                 # A (parent-derived) | B (from scratch)
    experimental: bool = False       # track B: allow tier-E ops (flagged)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict) -> "ArchSpec":
        slots = {k: LayerSlot.from_dict(v) for k, v in d["slots"].items()}
        layers = [copy.deepcopy(slots[s]) for s in expand_layout(d["layout"])]
        p = d.get("precision") or {}
        prec = Precision(**{**asdict(Precision()), **p, "weights": {**Precision().weights, **p.get("weights", {})}})
        return cls(name=d["name"], vocab=d["vocab"], d_model=d["d_model"], layers=layers, tied=d.get("tied", False),
                   mtp_heads=d.get("mtp_heads", 0), mtp_depth=d.get("mtp_depth", 1),
                   mtp_layer=copy.deepcopy(slots[d["mtp_slot"]]) if d.get("mtp_slot") else None,
                   precision=prec, max_context=d.get("max_context", 32768), track=d.get("track", "A"),
                   experimental=d.get("experimental", False), meta=d.get("meta", {}))

    @classmethod
    def load(cls, path: str | Path) -> "ArchSpec":
        path = Path(path)
        if path.suffix == ".json":
            from .hf import from_hf_config
            return from_hf_config(path)
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_dict(self) -> dict:
        slots: dict[str, dict] = {}
        names = []
        for ly in self.layers + ([self.mtp_layer] if self.mtp_layer else []):
            dd = ly.to_dict()
            key = next((k for k, v in slots.items() if v == dd), None)
            if key is None:
                base = _slot_name(ly)
                key = base if base not in slots else f"{base}{len(slots)}"
                slots[key] = dd
            names.append(key)
        out = {"name": self.name, "vocab": self.vocab, "d_model": self.d_model, "tied": self.tied,
               "mtp_heads": self.mtp_heads}
        if self.mtp_depth != 1:
            out["mtp_depth"] = self.mtp_depth
        out |= {"max_context": self.max_context, "track": self.track}
        if self.experimental:
            out["experimental"] = True
        out["precision"] = asdict(self.precision)
        out["slots"] = slots
        out["layout"] = compress_layout(names[:len(self.layers)])
        if self.mtp_layer:
            out["mtp_slot"] = names[-1]
        if self.meta:
            out["meta"] = self.meta
        return out

    def save(self, path: str | Path):
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, width=120)

    def with_precision(self, preset: str) -> "ArchSpec":
        s = copy.deepcopy(self)
        s.precision = Precision.preset(preset, tied=self.tied)
        s.name = f"{self.name.split('@')[0]}@{preset}"
        return s

    # ------------------------------------------------------------------ counting
    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def env(self, op: OpSpec) -> dict:
        return {"d": self.d_model, "V": self.vocab, **op.hp}

    def slot_params(self, ly: LayerSlot, active: bool = False) -> dict:
        cat = load_catalog()
        key = "active_params" if active else "params"
        per_branch = self.d_model if ly.residual == "prenorm" else 2 * self.d_model
        branches = (not is_noop(ly.mixer)) + (not is_noop(ly.channel))   # a NoOp branch drops its norm too
        return {"mixer": cat[ly.mixer.op].eval(key, **self.env(ly.mixer)),
                "channel": cat[ly.channel.op].eval(key, **self.env(ly.channel)), "norm": branches * per_branch}

    def param_counts(self) -> dict:
        """Parameter counts by component; 'total' includes MTP heads, 'active' = per-token activated (MoE)."""
        d, V = self.d_model, self.vocab
        c = {"embed": V * d, "lm_head": 0 if self.tied else V * d, "final_norm": d, "mixer": 0, "channel": 0,
             "norm": 0, "mtp": 0, "channel_active": 0}
        for ly in self.layers:
            p = self.slot_params(ly)
            c["mixer"] += p["mixer"]
            c["channel"] += p["channel"]
            c["norm"] += p["norm"]
            c["channel_active"] += self.slot_params(ly, active=True)["channel"]
        if self.mtp_heads and self.mtp_layer:
            # per MTP module: glue (fc 2d->d + 3 norms) once, plus mtp_depth blocks. The catalog MTP formula's
            # `depth` counts sequential modules (DeepSeek MTP depth), so it is evaluated with depth=1 per module.
            cat = load_catalog()
            c["mtp"] = self.mtp_heads * (self.mtp_depth * sum(self.slot_params(self.mtp_layer).values()) +
                                         cat["MTP"].eval("params", d=d, depth=1))
        body = c["embed"] + c["lm_head"] + c["final_norm"] + c["mixer"] + c["norm"]
        c["total_no_mtp"] = body + c["channel"]
        c["total"] = c["total_no_mtp"] + c["mtp"]
        c["active"] = body + c["channel_active"]   # per main-model token, excluding MTP
        c["non_embedding"] = c["total_no_mtp"] - c["embed"] - c["lm_head"]
        return c


def _slot_name(ly: LayerSlot) -> str:
    if is_noop(ly.mixer):
        return "skip"
    fam = load_catalog()[ly.mixer.op]
    if fam.is_recurrent:
        return "lin"
    if "local" in fam.family or ly.mixer.op.startswith(("SWA", "Sliding")):
        return "swa"
    return "full"
