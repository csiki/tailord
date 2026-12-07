"""Zero-copy, read-only views of safetensors checkpoint tensors (page cache instead of private RAM).

    ck = MMapCheckpoint("models/hf/Qwen3.8-27B")
    w = ck.get("lm_head.weight")          # torch tensor aliasing the file mapping (bf16, CPU, read-only)
    rows = w[ids]                         # only the touched pages are read

`get` never copies: the pages live in the kernel page cache (shared by every process that maps the file and
reclaimable under memory pressure). Writing into a returned tensor is a bug (the mapping is read-only, so it faults).
`HFCheckpoint.get` (safe_open) instead returns a private copy per call; use this module for anything big.
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import warnings
from pathlib import Path

import torch

_DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
       "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
       "BOOL": torch.bool}


class MMapCheckpoint:
    def __init__(self, path):
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
        else:
            wm = {}
        self.files: dict[str, tuple[mmap.mmap, int, dict]] = {}
        for fn in sorted(set(wm.values())) or ["model.safetensors"]:
            fd = os.open(self.path / fn, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            n = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8:8 + n])
            hdr.pop("__metadata__", None)
            self.files[fn] = (mm, 8 + n, hdr)
            if not wm:
                wm = {k: fn for k in hdr}
        self.weight_map = wm
        self.lm_prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) \
            else "model."

    def info(self, name: str) -> tuple[torch.dtype, list[int]]:
        h = self.files[self.weight_map[name]][2][name]
        return _DT[h["dtype"]], h["shape"]

    def get(self, name: str) -> torch.Tensor:
        mm, base, hdr = self.files[self.weight_map[name]]
        h = hdr[name]
        dt = _DT[h["dtype"]]
        a, b = h["data_offsets"]
        n = (b - a) // torch.empty((), dtype=dt).element_size()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "buffer is not writable": intended (read-only mapping)
            t = torch.frombuffer(mm, dtype=dt, count=n, offset=base + a) if n else torch.empty(0, dtype=dt)
        return t.view(h["shape"])

    def keys(self):
        return self.weight_map.keys()

    def file_of(self, name: str) -> Path:
        return self.path / self.weight_map[name]

    def advise(self, names, advice=None):
        """madvise WILLNEED (default) on the byte ranges of `names` (async readahead into the page cache)."""
        adv = mmap.MADV_WILLNEED if advice is None else advice
        for nm in names:
            mm, base, hdr = self.files[self.weight_map[nm]]
            a, b = hdr[nm]["data_offsets"]
            pg = mmap.PAGESIZE
            s = (base + a) // pg * pg
            try:
                mm.madvise(adv, s, base + b - s)
            except (OSError, ValueError):
                pass
