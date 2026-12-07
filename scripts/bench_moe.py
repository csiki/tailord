#!/usr/bin/env python
"""Benchmark one fine-grained-MoE decode layer on the 3090 Ti (oops.kernels.moe_gemv).

Per config: L distinct layers (different weights, x_{l+1} = layer_l(x_l)) are captured into one CUDA
graph; per-layer time = replay time / L (includes the inter-kernel graph gaps a real decode step pays;
L x active bytes >> 6 MB L2, so expert weights come from DRAM). Components are timed the same way
in their own graphs. Holds the GPU lock; NVML clocks of GPU 1 are logged.

SOL = bytes / 930 GB/s; bytes = router (fp16 E x d) + (union of routed experts + shared expert) x
expert bytes (packed weights + scales).

    .venv/bin/python scripts/bench_moe.py                 # full sweep -> data/measurements/moe_decode.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import torch  # noqa: E402
import triton  # noqa: E402

from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.kernels.gemv import gemv  # noqa: E402
from oops.kernels.moe_gemv import MoELayer, moe_gemv  # noqa: E402

SOL = 930e9
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "measurements", "moe_decode.jsonl")


def nvml_clocks():
    try:
        import pynvml as N
        N.nvmlInit()
        h = N.nvmlDeviceGetHandleByIndex(1)
        return dict(sm_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM), mem_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM),
                    power_w=N.nvmlDeviceGetPowerUsage(h) / 1000, temp_c=N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU))
    except Exception as e:  # noqa: BLE001
        return dict(err=repr(e))


def time_graph(fn, inner, reps=50, warm=5):
    """median seconds per `fn` call; fn captured `inner` times in one graph."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    clk = []
    for i in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3 / inner)
        if i == reps // 2:
            clk.append(nvml_clocks())
    ts.sort()
    return dict(t=statistics.median(ts), t_p10=ts[len(ts) // 10], t_p90=ts[(9 * len(ts)) // 10], clk=clk[0])


def bench_cfg(E, f, d, k, fmt, n, L, corr, cfg_up=None, cfg_down=None, components=True, **lkw):
    layers = [MoELayer(E, f, d, k, fmt, n, seed=17 * l, cfg_up=cfg_up, cfg_down=cfg_down, **lkw) for l in range(L)]
    torch.manual_seed(1)
    x0 = torch.randn(1 if corr else n, d, device="cuda", dtype=torch.float16)
    x0 = x0.expand(n, d).contiguous() if corr else x0
    if corr:  # correlated verify tokens: same hidden + small perturbation -> overlapping routing
        x0 += 0.05 * torch.randn(n, d, device="cuda", dtype=torch.float16)

    # out buffers are per-layer (ly.out), so chaining by reference is graph-safe
    def chain():
        x = x0
        for ly in layers:
            x = ly.step(x, x)
    chain()
    torch.cuda.synchronize()
    used = [int((ly.ids[1:] >= 0).sum()) for ly in layers]
    nu = statistics.mean(used)
    b = layers[0].bytes_active(1)
    bytes_layer = b["router"] + (nu + 1) * b["expert"]
    bytes_exp = (nu + 1) * b["expert"]
    r = time_graph(chain, 1, reps=40)
    t_layer = r["t"] / L
    rec = dict(E=E, f=f, d=d, k=k, fmt=fmt, n=n, corr=corr, L=L, union=nu, S=layers[0].S,
               expert_MB=b["expert"] / 1e6, bytes_layer_MB=bytes_layer / 1e6, t_layer_us=t_layer * 1e6,
               GBps_layer=bytes_layer / t_layer / 1e9, sol_layer=bytes_layer / SOL / t_layer,
               t_sol_us=bytes_layer / SOL * 1e6, clk=r["clk"], cfg_up=cfg_up, cfg_down=cfg_down)
    if components:
        ly0 = layers
        comp = {}
        comp["router"] = time_graph(lambda: [gemv(x0, ly.w["router"], out=ly.logits, config=ly.router_cfg) for ly in ly0], 1)["t"] / L
        comp["topk"] = time_graph(lambda: [ly.topk() for ly in ly0], 1)["t"] / L
        comp["gate_up"] = time_graph(lambda: [moe_gemv(x0, 0, ly.w["up"], f, ly.ids, ly.h, gate=ly.w["gate"],
                                                       config=cfg_up) for ly in ly0], 1)["t"] / L
        comp["down"] = time_graph(lambda: [moe_gemv(ly.h, ly.h.stride(0), ly.w["down"], d, ly.ids, ly.yd, wts=ly.wts,
                                                    config=cfg_down, B=n, role="down") for ly in ly0], 1)["t"] / L
        comp["combine"] = time_graph(lambda: [ly.combine(x0) for ly in ly0], 1)["t"] / L
        rec.update({f"t_{k_}_us": v * 1e6 for k_, v in comp.items()})
        bu = (nu + 1) * f * (layers[0].w["gate"].nbytes() + layers[0].w["up"].nbytes()) / layers[0].w["gate"].N
        bd = (nu + 1) * d * layers[0].w["down"].nbytes() / layers[0].w["down"].N
        rec["sol_gate_up"] = bu / SOL / comp["gate_up"]
        rec["sol_down"] = bd / SOL / comp["down"]
        rec["sol_router"] = b["router"] / SOL / comp["router"]
        rec["sol_experts"] = bytes_exp / SOL / (comp["gate_up"] + comp["down"])
        rec["GBps_experts"] = bytes_exp / (comp["gate_up"] + comp["down"]) / 1e9
    del layers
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
    ap.add_argument("--cfg-up", default=None)
    ap.add_argument("--cfg-down", default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-components", action="store_true")
    a = ap.parse_args()
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    cu = json.loads(a.cfg_up) if a.cfg_up else None
    cd = json.loads(a.cfg_down) if a.cfg_down else None
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with gpu_lock("1"):
        for E, f, d, k, fmt, n, corr in itertools.product(ints(a.E), ints(a.f), ints(a.d), ints(a.k), a.fmt.split(","),
                                                          ints(a.n), ints(a.corr)):
            if corr and n == 1:
                continue
            t0 = time.time()
            rec = bench_cfg(E, f, d, k, fmt, n, a.L, bool(corr), cu, cd, components=not a.no_components)
            rec["wall_s"] = time.time() - t0
            print(json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "clk"}),
                  rec["clk"].get("sm_mhz"), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
