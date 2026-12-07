#!/usr/bin/env python
"""Synthetic 16-layer MLP chain on the 3090 Ti: stand-alone kernels (eager / CUDA graph) vs the
OOpS megakernel (oops.megakernel). B = 1, H = 2560, I = 9216, fp16 and int4 (g128) weights.

Per layer: RMSNorm -> GEMV(up+gate, 2560 -> 2x9216) -> SwiGLU -> GEMV(down, 9216 -> 2560) -> +residual.

  base_eager / base_graph      oops.kernels.gemv, 2 launches/layer (norm+SwiGLU and residual fused)
  unfused_eager / _graph       3 gemv + torch RMSNorm / silu*mul / add per layer
  mk[...]                      megakernel configs (n_ctas, num_warps, L2-prefetch distance in tile steps, fused tasks)

%BW = weight bytes / time / 930 GB/s (measured DRAM-read saturation, hw/3090ti/constants.yaml).
Timed runs hold the GPU lock (taken before the CUDA context is created); results go to
data/measurements/megakernel/. Megakernels run with a spin watchdog; run this under `timeout`.

    timeout 1800 .venv/bin/python scripts/bench_megakernel.py
    timeout 900 .venv/bin/python scripts/bench_megakernel.py --fmts int4 --configs '[[84,8,0,1]]' --trace
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from oops.bench.gpu_lock import gpu_lock  # noqa: E402

SOL_GBPS = 930.0
DEFAULT_CONFIGS = [  # (n_ctas, num_warps, pf_steps, fused, tasks_up, tasks_down, row_align)
    # 72 up/gate tasks of 128 rows and 80 down tasks of 32 rows: whole row tiles for both formats
    (84, 8, 0, 1, 72, 80, 32), (80, 8, 0, 1, 72, 80, 32), (84, 8, 0, 1, 84, 84, 2), (64, 8, 0, 1, 64, 64, 2),
    (84, 8, 2, 1, 72, 80, 32), (84, 8, 0, 0, 72, 80, 32),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmts", default="fp16,int4")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--H", type=int, default=2560)
    ap.add_argument("--I", type=int, default=9216)
    ap.add_argument("--configs", default=None, help="JSON list of [n_ctas, num_warps, pf_steps, fused(, tasks_up, tasks_down, row_align)]")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--trace", action="store_true", help="also run a traced launch of the best config")
    ap.add_argument("--policy", default="list")
    ap.add_argument("--no-store", action="store_true")
    ap.add_argument("--out", default="data/measurements/megakernel_traces")
    a = ap.parse_args()
    cfgs = [tuple(c) for c in json.loads(a.configs)] if a.configs else DEFAULT_CONFIGS

    with gpu_lock():
        import pandas as pd
        import torch

        from oops.bench import store
        from oops.bench.harness import measure
        from oops.megakernel.chain import GemvChain, chain_bytes, make_layers, reference
        from oops.megakernel.interp import MegaKernel
        from oops.megakernel.schedule import build_mlp_chain, schedule
        from oops.megakernel import trace as T

        rows = []
        for fmt in a.fmts.split(","):
            layers = make_layers(fmt, a.H, a.I, a.layers, seed=1)
            nbytes = chain_bytes(layers)
            x = torch.randn(a.H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2)).half()
            ref = reference(layers, x)
            fns, meta, mks = {}, {}, {}
            if not a.no_baselines:
                for fused in (True, False):
                    ch = GemvChain(layers, x, fused=fused)
                    ch()
                    nm = "base" if fused else "unfused"
                    fns[f"{nm}_eager"] = ch
                    fns[f"{nm}_graph"] = ch
                    meta[f"{nm}_eager"] = dict(kind=nm, graph=False)
                    meta[f"{nm}_graph"] = dict(kind=nm, graph=True)
            for cfg in cfgs:
                C, nw, pf, fused = cfg[:4]
                tu, td, al = (cfg[4:] + (C, C, 2)[len(cfg) - 4:]) if len(cfg) > 4 else (C, C, 2)
                name = f"mk[c{C} w{nw} pf{pf} {'fused' if fused else 'unfused'} up{tu} dn{td} a{al}]"
                try:
                    cb = build_mlp_chain(layers, x, tasks_per_stage=C, fused=bool(fused), pf_steps=pf,
                                         tasks_up=tu, tasks_down=td, row_align=al)
                    sch = schedule(cb.ir, C, policy=a.policy)
                    mk = MegaKernel(cb.ir, sch, num_warps=nw)
                    t0 = time.time()
                    mk()
                    mk.check()
                    y = cb.ir.tensors[cb.x_out].t.float()
                    err = ((y - ref).abs().max() / ref.abs().max()).item()
                    print(f"{fmt} {name}: first launch {time.time() - t0:.1f}s, rel err {err:.2e}, {mk.regs()}", flush=True)
                    if not (err < 2e-2):
                        print(f"  WRONG RESULT, skipping {name}")
                        continue
                except Exception as e:  # noqa: BLE001
                    print(f"{fmt} {name}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
                    continue
                fns[name] = mk
                mks[name] = (mk, cb)
                meta[name] = dict(kind="megakernel", graph=False, n_ctas=C, num_warps=nw, pf_steps=pf,
                                  fused=bool(fused), tasks_up=tu, tasks_down=td, row_align=al,
                                  n_tasks=len(cb.ir.tasks))
            # graph and eager variants of the same callable need separate measure() calls
            eager = {k: f for k, f in fns.items() if not meta[k]["graph"]}
            graph = {k: f for k, f in fns.items() if meta[k]["graph"]}
            res = measure(eager, reps=a.reps, flush_l2=True)
            if graph:
                res.update(measure(graph, reps=a.reps, flush_l2=True, use_cuda_graph=True))
            for mkname, (mk, _) in mks.items():
                mk.check()
            for k, r in res.items():
                st = r.stats
                us = st["median_ms"] * 1e3
                gbps = nbytes / (st["median_ms"] * 1e-3) / 1e9
                rows.append({"fmt": fmt, "name": k, **meta[k], "layers": a.layers, "H": a.H, "I": a.I,
                             "weight_bytes": nbytes, "median_us": us, "ci_lo_us": st["ci_lo_ms"] * 1e3,
                             "ci_hi_us": st["ci_hi_ms"] * 1e3, "gbps": gbps, "pct_bw": 100 * gbps / SOL_GBPS,
                             "cv": st["cv"], "contaminated": r.contaminated, "sm_mhz_med": float(pd.Series(r.sm_mhz).median())})
            df = pd.DataFrame([r for r in rows if r["fmt"] == fmt]).sort_values("median_us")
            print(df[["name", "median_us", "ci_lo_us", "ci_hi_us", "gbps", "pct_bw", "cv", "contaminated"]]
                  .to_string(index=False), flush=True)
            if a.trace and mks:
                best = df[df.kind == "megakernel"].iloc[0]["name"]
                mk0, cb = mks[best]
                os.makedirs(a.out, exist_ok=True)
                # traced runs of the best config (tracing overhead reported vs the untraced median)
                mkt = MegaKernel(cb.ir, mk0.sched, num_warps=mk0.num_warps, trace=True)
                rt = measure(mkt, reps=30, flush_l2=True)
                for i in range(5):
                    from oops.bench.harness import flush_l2_cache
                    flush_l2_cache()
                    mkt()
                    mkt.check()
                    tl = T.timeline(mkt)
                    tl["rep"] = i
                    tag = f"{fmt}_{best.replace(' ', '_').replace('[', '').replace(']', '')}"
                    tl.to_parquet(f"{a.out}/{tag}_rep{i}.parquet")
                    if i == 0:
                        T.to_perfetto(tl, f"{a.out}/{tag}.perfetto.json")
                print(f"trace {best}: traced median {rt.stats['median_ms'] * 1e3:.1f} us, "
                      f"summary {T.summary(tl)}", flush=True)
            del fns, mks, layers
            torch.cuda.empty_cache()
        out = pd.DataFrame(rows)
        if not a.no_store:
            p = store.append(out, "megakernel")
            print("stored", p)


if __name__ == "__main__":
    sys.exit(main())
