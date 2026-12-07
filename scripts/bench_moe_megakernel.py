#!/usr/bin/env python
"""Benchmark the persistent MoE megakernel (oops.megakernel.moe_persistent): L chained MoE layers per launch.

Per-layer time = (median time of one launch) / L. Launch timed inside a CUDA graph (one node), so host
launch cost is excluded; one graph-node gap per launch remains (amortised over L layers). Same byte
accounting / SOL (930 GB/s) as scripts/bench_moe.py. Holds the GPU lock.

    .venv/bin/python scripts/bench_moe_megakernel.py --ctas 84,168,252,336
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import torch  # noqa: E402

from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.megakernel.moe_persistent import MoEMegaKernel  # noqa: E402

SOL = 930e9
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "measurements", "moe_megakernel.jsonl")


def nvml_sm():
    try:
        import pynvml as N
        N.nvmlInit()
        h = N.nvmlDeviceGetHandleByIndex(1)
        return N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM), N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM)
    except Exception:  # noqa: BLE001
        return None, None


def run(E, f, d, k, fmt, n, L, ctas, prefetch, corr, reps=40):
    mk = MoEMegaKernel(E, f, d, k, fmt, n, L, n_ctas=ctas or None, prefetch=prefetch, seed=11)
    ctas = mk.n_ctas
    torch.manual_seed(1)
    x0 = torch.randn(1 if corr else n, d, device="cuda", dtype=torch.float16).expand(n, d).clone()
    if corr:
        x0 += 0.05 * torch.randn(n, d, device="cuda", dtype=torch.float16)
    mk.x[0, :n] = x0
    mk()
    mk.check()
    used = [int((mk.ids[l, 1:] >= 0).sum()) for l in range(L)]
    nu = statistics.mean(used)
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mk()
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            mk()
        launch, mode = g.replay, "graph"
    except Exception as e:  # noqa: BLE001
        print("graph capture failed, eager:", repr(e)[:120])
        launch, mode = mk, "eager"
    for _ in range(5):
        launch()
    torch.cuda.synchronize()
    ts = []
    for i in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        launch()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
        if i == reps // 2:
            clk = nvml_sm()
    mk.check()
    ts.sort()
    t = statistics.median(ts) / L
    w = mk.w
    e1 = f * (w["gate"].nbytes() + w["up"].nbytes()) / w["gate"].N + d * w["down"].nbytes() / w["down"].N
    by = w["router"].nbytes() / L + (nu + 1) * e1
    rec = dict(E=E, f=f, d=d, k=k, fmt=fmt, n=n, corr=corr, L=L, ctas=ctas, prefetch=prefetch, mode=mode, union=nu,
               n_tasks=mk.n_tasks(), bytes_layer_MB=by / 1e6, t_layer_us=t * 1e6, t_sol_us=by / SOL * 1e6,
               sol_layer=by / SOL / t, GBps=by / t / 1e9, sm_mhz=clk[0], mem_mhz=clk[1],
               regs=getattr(mk.kernel, "n_regs", None), spills=getattr(mk.kernel, "n_spills", None))
    del mk
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", default="256,512")
    ap.add_argument("--f", default="512,640")
    ap.add_argument("--d", default="2048,2560")
    ap.add_argument("--k", default="8,10")
    ap.add_argument("--fmt", default="int4,int8")
    ap.add_argument("--n", default="1,3")
    ap.add_argument("--corr", default="0")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--ctas", default="0", help="0 = default (84 for n=1, 168 for n>1)")
    ap.add_argument("--prefetch", default="1")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with gpu_lock("1"):
        for E, f, d, k, fmt, n, corr, ctas, pf in itertools.product(
                ints(a.E), ints(a.f), ints(a.d), ints(a.k), a.fmt.split(","), ints(a.n), ints(a.corr), ints(a.ctas),
                ints(a.prefetch)):
            if corr and n == 1:
                continue
            try:
                rec = run(E, f, d, k, fmt, n, a.L, ctas, bool(pf), bool(corr))
            except Exception as e:  # noqa: BLE001
                print("FAILED", E, f, d, k, fmt, n, ctas, pf, repr(e)[:200], flush=True)
                continue
            print(json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rec.items()}), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
