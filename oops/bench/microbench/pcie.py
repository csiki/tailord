"""PCIe H2D / D2H bandwidth with pinned host memory (relevant for P7 offload)."""
from __future__ import annotations

import torch

from ._common import add_rate, run_sweep


def pcie_bw(quick=True, reps=30):
    sizes = [4 << 10, 64 << 10, 1 << 20, 16 << 20, 64 << 20] if quick else \
        [1 << s for s in range(12, 29)]  # 4 KB .. 256 MB
    nmax = max(sizes)
    host = torch.empty(nmax, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(nmax, dtype=torch.uint8, device="cuda")

    def make(direction, size_bytes):
        size = size_bytes
        if direction == "h2d":
            return lambda: dev[:size].copy_(host[:size], non_blocking=True)
        return lambda: host[:size].copy_(dev[:size], non_blocking=True)

    cfgs = [{"direction": d, "size_bytes": s} for d in ("h2d", "d2h") for s in sizes]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    return add_rate(df, "size_bytes", "gbps", 1e9)
