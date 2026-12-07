#!/usr/bin/env python
"""Reverse-engineer the SM topology / CTA scheduler of the 3090 Ti (no profiler counters needed).

Experiments (results -> data/gpuviz/topo/topo.json):
  dispatch  : grid = 84 CTAs (or 84*k), 1 CTA/SM forced by shared memory -> ctaid -> smid map + start order,
              repeated; also 2..16 CTAs/SM (light kernels) -> how the block scheduler fills SMs.
  sm_bw     : per-SM L2->SM read bandwidth with only that SM active (all 84, one at a time).
  set_bw    : L2 read bandwidth of SM subsets: 2..84 SMs, chosen as (a) consecutive smids, (b) stride 7,
              (c) stride 12 -> if a GPC-level link limits bandwidth, sets inside one GPC saturate earlier.
  dram_sets : same for DRAM-streaming (64 MB, cold) -> per-SM DRAM read rate vs number of SMs.
Kernels are plain Triton with inline-asm %smid / %globaltimer.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

OUT = ROOT / "data/gpuviz/topo"


@triton.jit
def _smid():
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _gtime():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def dispatch_kernel(OUT, PAD, SPIN: tl.constexpr, NP: tl.constexpr):
    pid = tl.program_id(0)
    t0 = _gtime()
    s = _smid()
    # spin a little so that a wave is resident at the same time
    acc = tl.zeros([NP], tl.float32) + pid
    for _ in range(SPIN):
        acc = acc * 1.0001 + 0.5
    t1 = _gtime()
    tl.store(PAD + pid * NP + tl.arange(0, NP), acc)
    tl.store(OUT + pid * 4 + 0, t0)
    tl.store(OUT + pid * 4 + 1, t1)
    tl.store(OUT + pid * 4 + 2, s.to(tl.int64))


@triton.jit
def bw_kernel(X, OUT, MLO, MHI, n_words, ITERS: tl.constexpr, BLOCK: tl.constexpr, CG: tl.constexpr):
    """Only CTAs on SMs whose bit is set in (MLO, MHI) work: each streams X (n_words int32) ITERS times."""
    pid = tl.program_id(0)
    s = _smid()
    bit = tl.where(s < 64, (MLO >> s.to(tl.int64)) & 1, (MHI >> (s - 64).to(tl.int64)) & 1)
    t0 = _gtime()
    acc = tl.zeros([BLOCK], tl.int32)
    if bit != 0:
        # each active CTA starts at a different offset to spread over L2 slices
        nb = n_words // BLOCK
        for it in range(ITERS):
            for b in range(0, nb):
                o = ((b + pid * 7) % nb) * BLOCK + tl.arange(0, BLOCK)
                if CG:
                    acc += tl.load(X + o, cache_modifier=".cg")
                else:
                    acc += tl.load(X + o)
    t1 = _gtime()
    tl.store(OUT + pid * 4 + 0, t0)
    tl.store(OUT + pid * 4 + 1, t1)
    tl.store(OUT + pid * 4 + 2, s.to(tl.int64))
    tl.store(OUT + pid * 4 + 3, bit + (tl.sum(acc, 0) == -123456789).to(tl.int64))


def run_dispatch(reps=20):
    res = {}
    pad = torch.empty(84 * 64 * 64, device="cuda")
    for ncta, warps, smem_note in ((84, 4, "1/SM"), (168, 4, "2/SM"), (336, 4, "4/SM"), (84 * 8, 4, "8/SM")):
        maps = []
        for r in range(reps):
            out = torch.zeros(ncta * 4, dtype=torch.int64, device="cuda")
            dispatch_kernel[(ncta,)](out, pad, SPIN=2000, NP=128, num_warps=warps)
            torch.cuda.synchronize()
            o = out.view(-1, 4).cpu().numpy()
            maps.append(o)
        res[smem_note] = [m.tolist() for m in maps]
    return res


def bw(x, mask_sms, iters, cg=True, block=2048, ncta=84 * 2):
    mlo = sum(1 << s for s in mask_sms if s < 64)
    mhi = sum(1 << (s - 64) for s in mask_sms if s >= 64)
    if mlo >= 1 << 63:
        mlo -= 1 << 64
    out = torch.zeros(ncta * 4, dtype=torch.int64, device="cuda")
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    bw_kernel[(ncta,)](x, out, mlo, mhi, x.numel(), ITERS=iters, BLOCK=block, CG=cg, num_warps=8)
    e1.record()
    torch.cuda.synchronize()
    o = out.view(-1, 4).cpu().numpy()
    act = o[o[:, 3] != 0]
    if len(act) == 0:
        return 0.0, 0
    t = e0.elapsed_time(e1) * 1e-3
    nbytes = len(act) * iters * x.numel() * 4
    return nbytes / t / 1e9, len(act)


def median_bw(x, sms, iters, reps=5, **kw):
    v = [bw(x, sms, iters, **kw)[0] for _ in range(reps)]
    return float(np.median(v))


def main():
    from oops.bench.gpu_lock import gpu_lock
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"t": time.strftime("%Y-%m-%d %H:%M:%S")}
    with gpu_lock():
        # dispatch
        res["dispatch"] = run_dispatch()
        # L2-resident buffer (1 MB) and DRAM buffer (256 MB)
        xl2 = torch.randint(0, 100, (1 << 18,), dtype=torch.int32, device="cuda")
        xdr = torch.randint(0, 100, (1 << 26,), dtype=torch.int32, device="cuda")
        for _ in range(3):
            bw(xl2, list(range(84)), 4)
        # per SM, alone (L2 hits), 2 CTAs/SM resident
        res["sm_bw_l2"] = [median_bw(xl2, [s], 8, reps=3) for s in range(84)]
        res["sm_bw_dram"] = [median_bw(xdr, [s], 1, reps=3) for s in range(0, 84, 7)]
        # subsets
        sets = {}
        for n in (2, 4, 6, 8, 12, 16, 24, 32, 42, 48, 64, 84):
            sets[f"consec_{n}"] = list(range(n))
            sets[f"stride7_{n}"] = sorted({(i * 7) % 84 + (i * 7) // 84 for i in range(n)})[:n]
            sets[f"stride12_{n}"] = sorted({(i * 12) % 84 + (i * 12) // 84 for i in range(n)})[:n]
            sets[f"even_{n}"] = [2 * i for i in range(min(n, 42))]
        res["set_bw_l2"] = {k: median_bw(xl2, v, 64) for k, v in sets.items()}
        res["set_bw_dram"] = {k: median_bw(xdr, v, 2) for k, v in sets.items()}
        res["sets"] = sets
        # GPC probing: for 12-SM groups formed by a base SM + 11 others, find partners whose addition saturates
        # (done offline from the pair matrix below: BW of {a, b} for b in all, a in a few bases)
        pm = {}
        for a in (0, 1):
            pm[a] = [median_bw(xl2, [a, b], 8, reps=3) if b != a else 0.0 for b in range(84)]
        res["pair_bw_l2"] = pm
    (OUT / "topo.json").write_text(json.dumps(res))
    print("wrote", OUT / "topo.json")


if __name__ == "__main__":
    main()
