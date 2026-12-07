#!/usr/bin/env python
"""Reverse-engineer how the 3090 Ti spreads addresses over its L2 (2 halves x 6 slices, each slice next to one of
the 12 memory controllers), without profiler counters.

A  near/far half: one thread on a chosen SM pointer-chases a single 128 B line (.cg = L2, L1 bypassed). L2 hits on
   the SM's own half take ~130 ns, on the other half ~195 ns (our earlier measurement). Repeated for every line of a
   window and from one SM in each GPC -> half(address, GPC). The half bit is then fitted as an XOR (GF(2)-linear)
   function of the physical-address bits (we only know virtual addresses; with 2 MB pages the low 21 bits are
   identical, higher bits are tested on random lines).
B  slices: chunks that sit in the same slice have the same latency from every GPC, so the 7-GPC latency vector of
   every 256 B chunk is its fingerprint; complete-linkage clustering (Chebyshev, 1 cycle) of the window + 2048 random
   lines over 256 MB counts the slices and their share of addresses. (A bandwidth-contention variant -- all SMs
   hammering 2 lines -- is useless: same-address requests serialize in L2, 14 GB/s, so it was dropped.)
C  balance: share per half / per slice of contiguous ranges of 256 B .. 64 KB.

Output: data/gpuviz/topo/l2.json
    .venv/bin/python scripts/gpuviz/topo_l2.py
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
LINE = 128


@triton.jit
def _smid():
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _clock():
    return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def lat_kernel(X, ADDR, OUT, FLAG, TARGET, NA, R: tl.constexpr):
    """The first CTA that lands on SM TARGET chases X[a] (X[i] == i) R times for each word index a in ADDR."""
    s = _smid()
    if s == TARGET:
        first = tl.atomic_add(FLAG, 1)
        if first == 0:
            for i in range(NA):
                a = tl.load(ADDR + i)
                j = tl.load(X + a, cache_modifier=".cg")          # warm: line now in L2
                j = tl.load(X + j, cache_modifier=".cg")
                t0 = _clock()
                for r in range(R):
                    j = tl.load(X + j, cache_modifier=".cg")
                t1 = _clock()
                tl.store(OUT + i, (t1 - t0) + (j - a))           # j == a: keeps the chain live
    else:
        acc = s.to(tl.float32)
        for k in range(200):
            acc = acc * 1.0001 + 1.0
        tl.store(OUT + NA + (s % 4), acc.to(tl.int64))


@triton.jit
def hammer_kernel(X, LINES, NL, OUT, ITERS: tl.constexpr):
    """Every warp streams 128 B lines from the small set LINES (word offsets), L1 bypassed."""
    pid = tl.program_id(0)
    lane = tl.arange(0, 32)
    acc = tl.zeros([32], tl.int32)
    for it in range(ITERS):
        k = (it + pid) % NL
        base = tl.load(LINES + k)
        acc += tl.load(X + base + lane, cache_modifier=".cg")
    tl.store(OUT + pid * 32 + lane, acc)


def sm_in_gpc(layout):
    g = layout["smid_to_gpc"]
    return {gp: min(s for s in range(84) if g[s] == gp) for gp in range(7)}


def latency(X, words, target, R=32):
    addr = torch.tensor(words, dtype=torch.int64, device="cuda")
    out = torch.zeros(len(words) + 8, dtype=torch.int64, device="cuda")
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    lat_kernel[(168,)](X, addr, out, flag, target, len(words), R=R, num_warps=1)
    torch.cuda.synchronize()
    return out[: len(words)].cpu().numpy() / R  # cycles per dependent L2 hit


def hammer(X, words, iters=4096, ncta=84 * 8):
    lines = torch.tensor(words, dtype=torch.int64, device="cuda")
    out = torch.empty(ncta * 32, dtype=torch.int32, device="cuda")
    hammer_kernel[(ncta,)](X, lines, len(words), out, ITERS=64, num_warps=4)   # warm / compile
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(3):
        e0.record()
        hammer_kernel[(ncta,)](X, lines, len(words), out, ITERS=iters, num_warps=4)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e-3)
    t = sorted(ts)[1]
    return ncta * 4 * iters * LINE / 4 / t / 1e9   # GB/s: each warp-iteration reads 128 B; 4 warps per CTA


def analyze(res, f_ghz=1.86):
    from scipy.cluster.hierarchy import fcluster, linkage
    L = np.array([res["lat_window_cycles"][g] if g in res["lat_window_cycles"] else
                  res["lat_window_cycles"][str(g)] for g in range(7)])
    R = np.array([res["lat_rand"][g] if g in res["lat_rand"] else res["lat_rand"][str(g)] for g in range(7)]).T
    C = ((L[:, 0::2] + L[:, 1::2]) / 2).T          # 256 B chunks (both 128 B lines of a chunk agree to < 1 cycle)
    allv = np.vstack([C, R])
    lab = fcluster(linkage(allv, "complete", metric="chebyshev"), 1.0, "distance")
    shape = allv - allv.mean(1, keepdims=True)
    side = fcluster(linkage(shape, "complete", metric="chebyshev"), 4, "distance") - 1
    n = int(lab.max())
    cnt = np.bincount(lab[len(C):], minlength=n + 1)[1:]
    dbl = int((cnt > 1.6 * np.median(cnt)).sum())   # fingerprints shared by two slices (equal distances)
    bal = {}
    for sz in (2, 4, 8, 16, 32, 64, 128, 256):
        mx = [np.bincount(lab[:len(C)][st:st + sz], minlength=n + 1)[1:].max() / (sz / (n + dbl))
              for st in range(0, len(C) - sz + 1, sz)]
        bal[str(sz * 256)] = round(float(np.mean(mx)), 2)
    return {"summary": {
        "interleave_bytes": 256,
        "halves": 2, "half_share_random": [int(x) for x in np.bincount(side[len(C):])],
        "half_seq_first_64_chunks": side[:64].tolist(),
        "fingerprints": n, "double_weight_fingerprints": dbl, "slices_est": n + dbl,
        "slice_kb_est": 6144 / (n + dbl),
        "max_slice_load_over_fair_by_range": bal,
        "lat_ns_by_gpc": [{"mean": round(float(allv[:, g].mean() / f_ghz), 1),
                           "min": round(float(allv[:, g].min() / f_ghz), 1),
                           "max": round(float(allv[:, g].max() / f_ghz), 1)} for g in range(7)],
        "lat_ns_by_gpc_side": [[round(float(allv[side == h, g].mean() / f_ghz), 1) for h in (0, 1)] for g in range(7)],
    }}


def main():
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    layout = json.loads((OUT / "layout.json").read_text())
    reps = sm_in_gpc(layout)
    res = {"line": LINE, "gpc_rep_sm": reps}
    with gpu_lock():
        wait_gpu_free(4)
        nbytes = 256 << 20
        X = torch.arange(nbytes // 4, dtype=torch.int32, device="cuda")
        wpl = LINE // 4
        # ---------------- A: near/far for 512 consecutive lines (64 KB) from each GPC + bit probes
        n_win = 512
        win = [i * wpl for i in range(n_win)]
        lat = {}
        for gp, sm in reps.items():
            lat[gp] = latency(X, win, sm).tolist()
        res["lat_window_cycles"] = lat
        # bit probes: line at 2^k bytes (k = 7 .. 27) from GPC 0's SM, plus random lines
        rng = np.random.default_rng(0)
        probes = [0] + [(1 << k) // 4 for k in range(7, 28)]
        rnd = sorted(int(x) * wpl for x in rng.choice(nbytes // LINE, 2048, replace=False))
        res["probe_words"] = probes
        res["rand_words"] = rnd
        res["lat_probe"] = {gp: latency(X, probes, sm).tolist() for gp, sm in reps.items()}
        res["lat_rand"] = {gp: latency(X, rnd, sm).tolist() for gp, sm in reps.items()}
    res.update(analyze(res))
    (OUT / "l2.json").write_text(json.dumps(res))
    print("->", OUT / "l2.json")


if __name__ == "__main__":
    main()
