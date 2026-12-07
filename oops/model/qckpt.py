"""Prequantized weight checkpoints for FastModel (GPTQ / AWQ / mixed int4-int8), in the kernel-native QWeight
format of oops.kernels.quant (int4 = g128 asymmetric block-interleaved; int8 = per-channel symmetric).

File (torch.save): {"meta": {...}, "weights": {key: QWeight fields}, "norms": {ref param name: tensor}}
Keys: "layers.<i>.{in,out,up,gate,down}" (FastModel's fused groups: GDN in = [qkv|z|b|a], attn in = [q|k|v]),
"lm_head", "mtp.fc", "mtp.{in,out,up,gate,down}". "norms" (optional) replaces RMSNorm weights (AWQ scale folding).
"""
from __future__ import annotations

from pathlib import Path

import torch

from oops.kernels.quant import QWeight, interleave_k, pack_int4, quantize

FIELDS = ("fmt", "N", "K", "data", "scale", "sz", "group", "sym")


def from_codes(q: torch.Tensor, s: torch.Tensor, b: torch.Tensor, group: int = 128) -> QWeight:
    """int4 QWeight from logical-order codes q uint8 [N, K] in [0, 15] and per-group (scale, offset) fp16
    [N, K/G]: w = q * s + b (b = -zero * scale; any fp16 value, the kernel does one FMA)."""
    N, K = q.shape
    CH = 16384  # rows per chunk: packing uses int64 temporaries
    data = torch.cat([pack_int4(interleave_k(q[r:r + CH].to(torch.uint8), 4)) for r in range(0, N, CH)]).contiguous()
    sz = torch.stack([s.half(), b.half()], -1).contiguous()
    return QWeight("int4", N, K, data, sz=sz, group=group, sym=False)


def to_dict(qw: QWeight) -> dict:
    return {f: (getattr(qw, f).cpu() if isinstance(getattr(qw, f), torch.Tensor) else getattr(qw, f)) for f in FIELDS}


def from_dict(d: dict, device="cuda") -> QWeight:
    kw = {f: (d[f].to(device) if isinstance(d[f], torch.Tensor) else d[f]) for f in FIELDS}
    return QWeight(**kw)


def save_qckpt(path, weights: dict[str, QWeight], meta: dict | None = None, norms: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {"meta": meta or {}, "weights": {k: to_dict(v) for k, v in weights.items()}}
    if norms:
        obj["norms"] = {k: v.cpu() for k, v in norms.items()}
    torch.save(obj, path)


def load_qckpt(path, device="cuda") -> dict:
    """-> {key: QWeight, ..., optionally "norms": {param: tensor}} (FastModel pops what it uses)."""
    path = Path(path)
    if path.is_dir():
        path = path / "qweights.pt"
    obj = torch.load(path, map_location="cpu", weights_only=False)
    out = {k: from_dict(v, device) for k, v in obj["weights"].items()}
    if obj.get("norms"):
        out["norms"] = {k: v.to(device) for k, v in obj["norms"].items()}
    return out


def rtn(w: torch.Tensor, fmt: str, group: int = 128) -> QWeight:
    return quantize(w, fmt, group=group, sym=False)
