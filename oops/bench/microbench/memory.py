"""DRAM / L2 microbenchmarks (doc 01 §5.4, doc 03 §6.3 item 1).

dram_vs_size     read/write/copy BW, 4 KB .. 1 GB, cold L2
dram_vs_ctas     read BW vs active persistent CTAs x bytes in flight (BLOCK, num_warps, num_stages)
l2_bw            warm read BW vs footprint (.cg loads, L1 bypass) -> L2 plateau and DRAM cliff
pointer_chase    dependent-load latency vs footprint (L1 / L2 / DRAM, TLB effects at large sizes)
"""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from ._common import SMS, add_rate, run_sweep


@triton.jit
def _read(x, out, n, BLOCK: tl.constexpr, STAGES: tl.constexpr):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    acc = tl.zeros([BLOCK], tl.float32)
    for start in tl.range(pid * BLOCK, n, nprog * BLOCK, num_stages=STAGES):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(x + offs, mask=offs < n, other=0.0)
    tl.store(out + pid, tl.sum(acc))


@triton.jit
def _write(y, n, BLOCK: tl.constexpr):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    v = tl.full([BLOCK], 1.0, tl.float32)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(y + offs, v, mask=offs < n)


@triton.jit
def _copy(x, y, n, BLOCK: tl.constexpr):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y + offs, tl.load(x + offs, mask=m), mask=m)


@triton.jit
def _l2_read(x, out, nblk, items, BLOCK: tl.constexpr):
    """Grid-stride over `items` = passes * nblk block reads of a footprint of nblk*BLOCK floats."""
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    acc = tl.zeros([BLOCK], tl.float32)
    for it in range(pid, items, nprog):
        offs = (it % nblk) * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x + offs, cache_modifier=".cg")
    tl.store(out + pid, tl.sum(acc))


@triton.jit
def _chase(nxt, cursor, steps, CG: tl.constexpr):
    # resume where the previous rep stopped, so footprints > steps lines are not re-walked warm
    p = tl.load(cursor)
    for _ in range(steps):
        if CG:
            p = tl.load(nxt + p, cache_modifier=".cg")
        else:
            p = tl.load(nxt + p)
    tl.store(cursor, p)


def _sizes(lo, hi, per_octave=1):
    return sorted({int(2 ** e) for e in np.arange(np.log2(lo), np.log2(hi) + 1e-9, 1 / per_octave)})


def dram_vs_size(quick=True, reps=30):
    sizes = _sizes(4 << 10, (64 << 20) if quick else (1 << 30), 0.5 if quick else 1)
    nmax = max(sizes) // 4
    x = torch.rand(nmax, device="cuda")
    y = torch.empty_like(x)
    out = torch.empty(SMS * 64, device="cuda")
    BLOCK, W = 4096, 8

    def make(kind, size_bytes):
        n = size_bytes // 4
        grid = (min(triton.cdiv(n, BLOCK), SMS * 4),)
        if kind == "read":
            return lambda: _read[grid](x, out, n, BLOCK=BLOCK, STAGES=1, num_warps=W)
        if kind == "write":
            return lambda: _write[grid](y, n, BLOCK=BLOCK, num_warps=W)
        return lambda: _copy[grid](x, y, n, BLOCK=BLOCK, num_warps=W)

    cfgs = [{"kind": k, "size_bytes": s} for k in ("read", "write", "copy") for s in sizes]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=True)
    moved = df.size_bytes * np.where(df.kind == "copy", 2, 1)
    df = add_rate(df, moved, "gbps", 1e9)
    df["gbps_memnorm"] = moved / (df.median_memnorm_ms * 1e-3) / 1e9
    return df


def dram_vs_ctas(quick=True, reps=30):
    size = (64 << 20) if quick else (256 << 20)
    n = size // 4
    x = torch.rand(n, device="cuda")
    out = torch.empty(SMS * 8, device="cuda")
    ctas = [1, 8, 42, 84, 168, 336] if quick else [1, 2, 4, 8, 16, 32, 42, 64, 84, 126, 168, 252, 336, 672]
    blocks = [1024, 4096] if quick else [256, 1024, 4096, 16384]
    stages = [1] if quick else [1, 3]
    warps = [4] if quick else [4, 8]

    def make(ctas, block, stages, num_warps):
        return lambda: _read[(ctas,)](x, out, n, BLOCK=block, STAGES=stages, num_warps=num_warps)

    cfgs = [{"ctas": c, "block": b, "stages": s, "num_warps": w}
            for c in ctas for b in blocks for s in stages for w in warps
            if b * 4 * max(s - 1, 1) <= 96 * 1024]  # cp.async pipeline buffers must fit in SMEM
    df = run_sweep(cfgs, make, reps=reps, flush_l2=True)
    df["size_bytes"] = size
    df["bytes_per_thread_iter"] = df.block * 4 // (32 * df.num_warps)
    df["bytes_per_cta_iter"] = df.block * 4
    df = add_rate(df, "size_bytes", "gbps", 1e9)
    return df


def l2_bw(quick=True, reps=30):
    fps = _sizes(256 << 10, (32 << 20) if quick else (64 << 20), 1 if quick else 2)
    BLOCK, total = 1024, (128 << 20) if quick else (512 << 20)
    x = torch.rand(max(fps) // 4, device="cuda")
    out = torch.empty(SMS * 8, device="cuda")
    grid = (SMS * 4,)

    def make(footprint_bytes):
        nblk = footprint_bytes // (4 * BLOCK)
        items = max(1, total // footprint_bytes) * nblk
        return lambda: _l2_read[grid](x, out, nblk, items, BLOCK=BLOCK, num_warps=4)

    cfgs = [{"footprint_bytes": f} for f in fps]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    df["bytes_read"] = [max(1, total // f) * f for f in df.footprint_bytes]
    return add_rate(df, "bytes_read", "gbps", 1e9)


def pointer_chase(quick=True, reps=30):
    fps = _sizes(16 << 10, (64 << 20) if quick else (512 << 20), 0.5 if quick else 1)
    steps = 2048 if quick else 16384
    LINE = 32  # int32 elements per 128 B line
    g = torch.Generator().manual_seed(0)
    bufs = {}
    for f in fps:
        nl = f // 128
        perm = torch.randperm(nl, generator=g) * LINE
        nxt = torch.zeros(nl * LINE, dtype=torch.int32)
        nxt[perm] = torch.roll(perm, -1).to(torch.int32)  # one cycle through all lines; nxt[0] is on it
        bufs[f] = nxt.cuda()
    cursors = {f: torch.zeros(1, dtype=torch.int32, device="cuda") for f in fps}

    def make(footprint_bytes, cg):
        return lambda: _chase[(1,)](bufs[footprint_bytes], cursors[footprint_bytes], steps, CG=cg, num_warps=1)

    cfgs = [{"footprint_bytes": f, "cg": cg} for f in fps for cg in (False, True)]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    df["steps"] = steps
    df["latency_ns"] = df.median_ms * 1e6 / steps
    df["latency_cycles"] = df.latency_ns * df.sm_mhz_med / 1e3
    return df
