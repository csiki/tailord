"""CPU routed-expert FFNs for the bf16 parent reference (C++/OpenMP/AVX2 extension, csrc/cpu_experts.cpp)."""
from __future__ import annotations

import os
from pathlib import Path

import torch

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        src = Path(__file__).with_name("csrc") / "cpu_experts.cpp"
        _EXT = load(name="oops_cpu_experts", sources=[str(src)], extra_cflags=["-O3", "-march=native", "-fopenmp"],
                    extra_ldflags=["-fopenmp"], verbose=False)
    return _EXT


def routed_experts(h: torch.Tensor, idx: torch.Tensor, gates: torch.Tensor, gate_w, up_w, down_w,
                   threads: int | None = None) -> torch.Tensor:
    """h [n, d] (bf16 or fp32, CPU), idx [n, k] expert ids, gates [n, k] (bf16 values); stacked bf16 weights
    gate/up [E+1, f, d], down [E+1, d, f] (CPU). Returns the routed-expert sum [n, d] in bf16 (reference rounding)."""
    n, k = idx.shape
    pexp = idx.reshape(-1).long()
    ptok = torch.arange(n).repeat_interleave(k)
    order = torch.argsort(pexp * n + ptok)          # by expert, then token
    se = pexp[order]
    uniq, counts = torch.unique_consecutive(se, return_counts=True)
    segs = torch.zeros(len(uniq) + 1, dtype=torch.long)
    segs[1:] = counts.cumsum(0)
    out = ext().moe_experts(h.float().contiguous(), order.contiguous(), ptok, pexp, gates.reshape(-1).float().contiguous(),
                            segs, gate_w, up_w, down_w, int(threads or os.environ.get("OOPS_CPU_THREADS", 16)))
    return out.bfloat16()
