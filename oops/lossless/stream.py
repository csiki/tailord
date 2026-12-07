"""Streaming helpers for the lossless store (opt-in, env OOPS_PARENT_LOSSLESS): unit file (page cache) -> pinned
staging -> GPU compressed buffer (copy stream) -> Triton decode into the existing bf16 staging buffer (decode stream).

* `DenseLossless`: used by oops.model.parent_dense.DenseStreamer (27B parent); units L<i> = block i's big tensors in
  _big_map order, H<k> = lm_head rows [k*chunk, (k+1)*chunk).
* `ExpertLossless`: used by oops.model.parent_backend (35B parent) for the streamed-expert prefill path; unit E<i> =
  layer i's gate/up/down stacks.
The decoded GPU bytes are the original bf16 bytes (verified by sha256 for every tensor: scripts/lossless/verify.py),
so every result is bit-identical to the uncompressed path.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from .codec import Store

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "cache" / "parent_lossless"


def store_dir(flag: str | None, model_name: str) -> Path | None:
    """OOPS_PARENT_LOSSLESS value -> store directory (None = off). '1' = data/cache/parent_lossless/<model>."""
    if not flag or flag in ("0", "off", "false"):
        return None
    return DEFAULT_DIR / model_name if flag in ("1", "on", "true") else Path(flag)


class DenseLossless:
    def __init__(self, root, big: list, head_chunks: list, head_cols: int, lm_prefix: str, big_names: list):
        self.store = Store(root)
        st = self.store
        self.units = []
        for i, names in enumerate(big_names):
            u = f"L{i:02d}"
            assert u in st, f"lossless store {root} lacks unit {u}"
            segs = st.segments(u)
            assert [m["name"] for m in segs] == [f"{lm_prefix}layers.{i}.{n}" for n in names], (u, segs[0]["name"])
            assert [m["N"] for m in segs] == [t.numel() for _, t in big[i]], u
            self.units.append(u)
        assert st.index.get("head_chunk") is not None
        self.head_units = {}
        for k, (r0, n) in enumerate(head_chunks):
            u = f"H{k:02d}"
            assert u in st, f"lossless store {root} lacks unit {u}"
            segs = st.segments(u)
            assert len(segs) == 1 and segs[0]["N"] == n * head_cols and \
                segs[0]["name"] == f"lm_head.weight[{r0}:{r0 + n}]", (u, segs[0]["name"])
            self.head_units[r0] = u
        self.max_bytes = st.max_unit_bytes(self.units + list(self.head_units.values()))

    def unit_of(self, job) -> str:
        return self.units[job[1]] if job[0] == "blk" else self.head_units[job[1]]

    def bytes_per_pass(self, head=True) -> int:
        us = self.units + (list(self.head_units.values()) if head else [])
        return sum(self.store.units[u]["size"] for u in us)


class ExpertLossless:
    """35B: synchronous unit load (chunked memcpy -> pinned, async H2D per chunk, then decode) into given buffers."""
    CHUNK = 64 << 20

    def __init__(self, root, n_layers: int):
        self.store = Store(root)
        for i in range(n_layers):
            assert f"E{i:02d}" in self.store, f"lossless store {root} lacks unit E{i:02d}"
        self.max_bytes = self.store.max_unit_bytes([f"E{i:02d}" for i in range(n_layers)])
        self.pin = None
        self.gz = None
        self.ev = None

    def load(self, i: int, outs: list[torch.Tensor]):
        from .gpu import decode_segment
        u = f"E{i:02d}"
        dev = outs[0].device
        if self.pin is None:
            self.pin = torch.empty(self.max_bytes, dtype=torch.uint8).pin_memory()
            self.gz = torch.empty(self.max_bytes, dtype=torch.uint8, device=dev)
        if self.ev is not None:
            self.ev.synchronize()             # previous H2D finished reading the pinned buffer
        src = self.store.data(u)
        n = src.numel()
        cur = torch.cuda.current_stream(dev)
        for o in range(0, n, self.CHUNK):
            e = min(n, o + self.CHUNK)
            self.pin[o:e].copy_(src[o:e])
            self.gz[o:e].copy_(self.pin[o:e], non_blocking=True)
        segs = self.store.segments(u)
        assert len(segs) == len(outs)
        for m, t in zip(segs, outs):
            assert m["N"] == t.numel() and t.is_contiguous(), (u, m["name"])
            decode_segment(self.gz[m["offset"]:m["offset"] + m["size"]], m, t.view(-1))
        self.ev = torch.cuda.Event()
        self.ev.record(cur)
        return n


def env_flag() -> str:
    return os.environ.get("OOPS_PARENT_LOSSLESS", "")
