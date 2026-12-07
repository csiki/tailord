#!/usr/bin/env python
"""Benchmark the fused one-launch MoE decode layer (oops.kernels.moe_fused) vs the moe_gemv graph path.

Method (same as scripts/bench_moe.py): L distinct layers (different weights) chained x_{l+1} = layer_l(x_l),
captured in one CUDA graph, per-layer time = replay / L (L x active bytes >> 6 MB L2 -> experts from DRAM;
includes the inter-kernel graph gaps). Median of `reps` replays. GPU lock held for the timed part only.
SOL = bytes / 930 GB/s, bytes = router (bf16 (E+1) x d) + (union of routed experts + shared) x expert bytes.
For the moe_gemv baseline the bytes are its own (fp16 E x d router, no shared gate row).

    .venv/bin/python scripts/bench_moe_fused.py                         # main table -> data/measurements/moe_fused/
    .venv/bin/python scripts/bench_moe_fused.py --sweep                 # tile-config sweep
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import torch  # noqa: E402

from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.kernels.moe_fused import FusedMoE, random_moe_weights  # noqa: E402

SOL = 930e9
OUTDIR = os.path.join(os.path.dirname(__file__), "..", "data", "measurements", "moe_fused")


def nvml_clocks():
    try:
        import pynvml as N
        N.nvmlInit()
        h = N.nvmlDeviceGetHandleByIndex(1)
        return dict(sm_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM), mem_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM),
                    power_w=N.nvmlDeviceGetPowerUsage(h) / 1000, util=N.nvmlDeviceGetUtilizationRates(h).gpu)
    except Exception as e:  # noqa: BLE001
        return dict(err=repr(e))


def time_graph(fn, reps=60, warm=10):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    ts, clk = [], None
    for i in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3)
        if i == reps // 2:
            clk = nvml_clocks()
    ts.sort()
    return dict(t=statistics.median(ts), t_p10=ts[len(ts) // 10], t_p90=ts[(9 * len(ts)) // 10], clk=clk)


def make_x(n, d, corr, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if corr:  # correlated verify tokens: shared hidden + 5% noise -> overlapping routing
        x = torch.randn(1, d, device="cuda", generator=g).expand(n, d) + 0.05 * torch.randn(n, d, device="cuda", generator=g)
    else:
        x = torch.randn(n, d, device="cuda", generator=g)
    return (x * 2).half().contiguous()


def bench_fused(E, f, d, k, fmt, n, L, corr, cfg=None, pregate=False, phases=7, reps=60):
    layers = [FusedMoE(E, f, d, k, fmt, n, weights=random_moe_weights(E, f, d, fmt, seed=17 * l + 3),
                       cfg=cfg, phases=phases) for l in range(L)]
    if pregate:
        for l in range(L):
            layers[l].set_pregate(layers[(l + 1) % L])
    x0 = make_x(n, d, corr)

    def chain():
        x = x0
        for ly in layers:
            x = ly.step(x)
    chain()
    for ly in layers:
        ly.check()
    if pregate:  # routing of layer 0 must exist before the first step: run the chain twice
        chain()
    torch.cuda.synchronize()
    used = [int((ly.ids[1:ly.S] >= 0).sum()) for ly in layers]
    by = [ly.bytes(u) for ly, u in zip(layers, used)]
    bytes_layer = statistics.mean(b["total"] for b in by)
    r = time_graph(chain, reps=reps)
    for ly in layers:
        ly.check()
    t = r["t"] / L
    rec = dict(path="fused", E=E, f=f, d=d, k=k, fmt=fmt, n=n, corr=corr, L=L, pregate=pregate,
               phases=phases, union=statistics.mean(used), bytes_layer_MB=bytes_layer / 1e6,
               t_layer_us=t * 1e6, t_sol_us=bytes_layer / SOL * 1e6, sol=bytes_layer / SOL / t,
               GBps=bytes_layer / t / 1e9, n_tasks=layers[0].n_tasks(), cfg=layers[0].cfg, clk=r["clk"],
               t_p10_us=r["t_p10"] / L * 1e6, t_p90_us=r["t_p90"] / L * 1e6)
    del layers
    torch.cuda.empty_cache()
    return rec


def bench_gemv_path(E, f, d, k, fmt, n, L, corr, reps=60):
    from oops.kernels.moe_gemv import MoELayer
    layers = [MoELayer(E, f, d, k, fmt, n, seed=17 * l) for l in range(L)]
    x0 = make_x(n, d, corr)

    def chain():
        x = x0
        for ly in layers:
            x = ly.step(x, x)
    chain()
    torch.cuda.synchronize()
    used = [int((ly.ids[1:ly.S] >= 0).sum()) for ly in layers]
    b = layers[0].bytes_active(1)
    nu = statistics.mean(used)
    bytes_layer = b["router"] + (nu + 1) * b["expert"]
    r = time_graph(chain, reps=reps)
    t = r["t"] / L
    rec = dict(path="moe_gemv_graph", E=E, f=f, d=d, k=k, fmt=fmt, n=n, corr=corr, L=L, union=nu,
               bytes_layer_MB=bytes_layer / 1e6, t_layer_us=t * 1e6, t_sol_us=bytes_layer / SOL * 1e6,
               sol=bytes_layer / SOL / t, GBps=bytes_layer / t / 1e9, clk=r["clk"])
    del layers
    torch.cuda.empty_cache()
    return rec


def emit(rec, out):
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("clk", "cfg")}),
          rec.get("cfg", ""), (rec.get("clk") or {}).get("sm_mhz"), flush=True)
    rec["clock_mode"] = "locked"
    rec["ts"] = time.strftime("%Y%m%dT%H%M%S")
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--f", type=int, default=512)
    ap.add_argument("--d", type=int, default=2048)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--fmt", default="int4,int8")
    ap.add_argument("--n", default="1,2,3,4")
    ap.add_argument("--corr", default="0,1")
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--baseline", action="store_true", help="also time the moe_gemv graph path")
    ap.add_argument("--pregate", default="0", help="0,1")
    ap.add_argument("--ablate", action="store_true", help="phase ablations (router+topk only, no down compute, experts only)")
    ap.add_argument("--cfg", default=None, help="JSON overrides of default_fused_config")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, f"{a.tag}.jsonl")
    cfg = json.loads(a.cfg) if a.cfg else None
    if cfg:
        for kk in ("up", "down"):
            if kk in cfg:
                cfg[kk] = tuple(cfg[kk])
    with gpu_lock("1"):
        for fmt in a.fmt.split(","):
            for n in [int(v) for v in a.n.split(",")]:
                for corr in [int(v) for v in a.corr.split(",")]:
                    if corr and n == 1:
                        continue
                    if a.sweep:
                        for c in sweep_cfgs(fmt, n):
                            try:
                                emit(bench_fused(a.E, a.f, a.d, a.k, fmt, n, a.L, bool(corr), cfg=c, reps=a.reps), out)
                            except Exception as e:  # noqa: BLE001
                                print("FAIL", c, repr(e)[:200], flush=True)
                        continue
                    for pg in [int(v) for v in a.pregate.split(",")]:
                        emit(bench_fused(a.E, a.f, a.d, a.k, fmt, n, a.L, bool(corr), cfg=cfg, pregate=bool(pg),
                                         reps=a.reps), out)
                    if a.ablate:
                        for ph in (0, 1, 3):
                            rec = bench_fused(a.E, a.f, a.d, a.k, fmt, n, a.L, bool(corr), cfg=cfg, phases=ph,
                                              reps=a.reps)
                            rec["ablation"] = {0: "sync skeleton only (no compute)", 1: "router+topk only",
                                               3: "no down compute"}[ph]
                            emit(rec, out)
                    if a.baseline:
                        emit(bench_gemv_path(a.E, a.f, a.d, a.k, fmt, n, a.L, bool(corr), reps=a.reps), out)


def sweep_cfgs(fmt, n):
    """Tile-config candidates (num_warps, up (R, V, TR, TC), down, RR, mma flags)."""
    cs = []
    if fmt == "int4":
        ups = [(1, 4, 2, 16), (2, 4, 2, 16), (1, 4, 4, 8), (1, 4, 1, 32), (2, 4, 1, 32)]
        dns = [(2, 4, 8, 4), (1, 4, 8, 4), (4, 4, 8, 4), (1, 4, 4, 8), (2, 4, 4, 8)]
    else:
        ups = [(1, 4, 1, 32), (2, 4, 1, 32), (1, 4, 2, 16), (1, 2, 1, 32)]
        dns = [(1, 4, 4, 8), (2, 4, 4, 8), (1, 4, 2, 16), (1, 2, 4, 8)]
    for nw in (2, 4):
        for up in ups:
            cs.append(dict(num_warps=nw, up=up, down=dns[0], RR=2))
        for dn in dns[1:]:
            cs.append(dict(num_warps=nw, up=ups[0], down=dn, RR=2))
        for rr in (1, 4):
            cs.append(dict(num_warps=nw, up=ups[0], down=dns[0], RR=rr))
    if n >= 2:
        for nw in (2, 4):
            for um, dm in ((True, False), (False, True), (True, True)):
                for R in (1, 2):
                    cs.append(dict(num_warps=nw, up=(R, 4, 8, 4) if um else ups[0], down=(R, 4, 8, 4) if dm else dns[0],
                                   RR=2, up_mma=um, down_mma=dm))
    return cs


if __name__ == "__main__":
    main()
