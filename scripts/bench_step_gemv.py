"""Decode-step GEMV shapes of Qwen3.5-4B (fast path) at B = 1 / 2: % of DRAM SOL per shape and config.

Each call reads a different weight copy (>= 96 MB rotating set, nothing L2-resident), `inner` calls per graph
replay, so the time per call includes the graph node gap a real step pays. SOL = bytes / 951.5 GB/s.

    .venv/bin/python scripts/bench_step_gemv.py --fmts int4,int8 --batches 1,2
    .venv/bin/python scripts/bench_step_gemv.py --only gate_up --cfg '{"R":2,"TC":16}'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BW = 951.5e9
# name: (N, K, gate, norm, residual)
SHAPES = {"gdn_in": (12352, 2560, 0, 1, 0), "attn_in": (10240, 2560, 0, 1, 0), "out": (2560, 4096, 0, 0, 1),
          "gate_up": (9216, 2560, 1, 1, 0), "down": (2560, 9216, 0, 0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmts", default="int4,int8")
    ap.add_argument("--batches", default="1,2")
    ap.add_argument("--only", default="")
    ap.add_argument("--cfg", default="", help="json config override (or list of them)")
    ap.add_argument("--tuned", action="store_true", help="use data/tuning/fast_gemv.json configs")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--nonorm", action="store_true", help="drop the fused RMSNorm (ablation)")
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch

    from oops.bench.harness import measure
    from oops.kernels.gemv import gemv
    from oops.kernels.quant import quantize
    tune = json.loads((Path(__file__).resolve().parents[1] / "data/tuning/fast_gemv.json").read_text())
    cfgs = json.loads(a.cfg) if a.cfg else [None]
    cfgs = [c if c else None for c in cfgs]
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    torch.manual_seed(0)
    tot = {}
    for fmt in a.fmts.split(","):
        for name, (N, K, gate, norm, res) in SHAPES.items():
            if a.only and name not in a.only.split(","):
                continue
            w0 = quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt, group=128, sym=False)
            nb = w0.nbytes() * (2 if gate else 1)
            copies = max(2, -(-(96 << 20) // nb))
            ws = [(w0, quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt, group=128,
                                sym=False) if gate else None)]
            for _ in range(copies - 1):
                ws.append((quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt, group=128,
                                    sym=False),
                           quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt, group=128,
                                    sym=False) if gate else None))
            norm = norm and not a.nonorm
            nw = torch.rand(K, device="cuda", dtype=torch.float16) + 0.5 if norm else None
            for B in [int(b) for b in a.batches.split(",")]:
                x = torch.randn(B, K, device="cuda", dtype=torch.float16)
                out = torch.empty(B, N, device="cuda", dtype=torch.float16)
                r = torch.randn(B, N, device="cuda", dtype=torch.float16) if res else None
                fns = {}
                for ci, cfg in enumerate(cfgs):
                    if cfg is None and a.tuned:
                        key = f"{fmt}|g{128 if fmt != 'int8' else 0}|N{N}|K{K}|B{B}|gate{gate}|norm{norm}|res{res}"
                        c = tune.get(key)
                    else:
                        c = cfg

                    def mkfn(c, it):
                        def fn():
                            w, g = ws[next(it) % copies]
                            gemv(x, w, gate=g, norm_w=nw, residual=r, out=out, config=c)
                        return fn
                    fn = mkfn(c, iter(range(1 << 30)))
                    try:
                        fn()
                        torch.cuda.synchronize()
                    except Exception as e:  # noqa: BLE001
                        print(f"{fmt} {name} B{B} {c}: {type(e).__name__} {str(e)[:100]}")
                        continue
                    fns[ci] = (c, fn)
                rs = measure({k: f for k, (c, f) in fns.items()}, reps=a.reps, warmup=3, min_warmup_ms=20,
                             flush_l2=False, use_cuda_graph=True, inner=copies * 2, guard=False, interleave=True)
                sol = nb / BW * 1e6
                for k, (c, f) in fns.items():
                    t = rs[k].stats["median_ms"] * 1e3
                    print(f"{fmt:5s} {name:8s} B{B} {t:7.2f} us  SOL {sol:6.2f}  {sol / t:5.1%}  {c}", flush=True)
            del ws
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
