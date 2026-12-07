#!/usr/bin/env python
"""Benchmark the decode GEMV kernels (oops.kernels.gemv) vs SOL and torch fp16 (cuBLAS).

SOL time = bytes read (packed weights + scales) / 930 GB/s (measured DRAM-read saturation on the
3090 Ti, hw/3090ti/constants.yaml). Every timed run holds the GPU lock and uses the harness in
CUDA-graph mode: one graph replay runs the GEMV on `copies` distinct weight copies (>= 128 MB in
total, so nothing is L2-resident between calls) and the reported time is per call, i.e. it
includes the per-node graph launch gap a real decode step would also pay.

    .venv/bin/python scripts/bench_gemv.py                       # default sweep, stores results
    .venv/bin/python scripts/bench_gemv.py --fmts int4 --batches 1 --shapes 4096x12288 \
        --configs '[{"BLOCK_N":16,"NG":4,"SPLIT_K":2}]' --no-store
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from oops.bench import store  # noqa: E402
from oops.bench.gpu_lock import gpu_lock  # noqa: E402
from oops.bench.harness import measure  # noqa: E402
from oops.kernels.gemv import default_config, gemv  # noqa: E402
from oops.kernels.quant import quantize  # noqa: E402

SOL_GBPS = 930.0
# (K, N): attention-ish squares, FFN up/down, lm_head (Qwen3 151936 / Qwen3.5 248320 vocab)
SHAPES = ["2560x2560", "4096x4096", "2560x9216", "9216x2560", "4096x12288", "12288x4096",
          "2560x151936", "2560x248320"]
FMTS = ["fp16", "int8", "int4", "int4s", "int3", "int2"]
FOOTPRINT = 128 << 20


def make_weights(fmt, N, K, copies, group=128):
    sym = fmt.endswith("s")
    base = fmt.rstrip("s") if fmt != "fp16" else "fp16"
    ws = []
    for _ in range(copies):
        w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
        ws.append(quantize(w, base, group=group, sym=sym))
        del w
    return ws


def bench_one(fmt, K, N, B, cfgs, reps, torch_ref, variant="plain"):
    """variant: plain | rms (fused RMSNorm prologue) | rms_swiglu (RMSNorm + gate/up pair + SiLU,
    reads two weights) | res (residual-add epilogue)."""
    probe = make_weights(fmt, N, K, 1)[0]
    nbytes = probe.nbytes()
    copies = max(1, -(-FOOTPRINT // nbytes))
    ws = [probe] + make_weights(fmt, N, K, copies - 1)
    x = torch.randn(B, K, device="cuda", dtype=torch.float16)
    out = torch.empty(B, N, device="cuda", dtype=torch.float16)
    kw = {}
    if variant in ("rms", "rms_swiglu"):
        kw["norm_w"] = torch.rand(K, device="cuda", dtype=torch.float16) + 0.5
    if variant == "res":
        kw["residual"] = torch.randn(B, N, device="cuda", dtype=torch.float16)
    gates = ws[1:] + ws[:1] if variant == "rms_swiglu" else [None] * len(ws)
    if variant == "rms_swiglu":
        nbytes *= 2  # two weight matrices per call (SOL counts both)
    fns, cfg_of = {}, {}
    for i, cfg in enumerate(cfgs):
        full_cfg = {**default_config(probe.fmt, N, K, B, rmsnorm="norm_w" in kw), **(cfg or {})}
        name = "oops" if len(cfgs) == 1 else f"oops#{i}"
        try:
            gemv(x, ws[0], out=out, config=full_cfg, gate=gates[0], **kw)
        except Exception as e:  # noqa: BLE001  (invalid config in a sweep)
            print(f"skip {fmt} K={K} N={N} B={B} {cfg}: {type(e).__name__}: {str(e)[:120]}")
            continue
        fns[name] = (lambda c: lambda: [gemv(x, w, out=out, config=c, gate=gw, **kw)
                                        for w, gw in zip(ws, gates)])(full_cfg)
        cfg_of[name] = full_cfg
    if torch_ref and fmt == "fp16" and variant == "plain":
        fns["torch_fp16"] = lambda: [torch.matmul(x, w.data.T, out=out) for w in ws]
    res = measure(fns, reps=reps, use_cuda_graph=True, flush_l2=True, warmup=5)
    rows = []
    for name, r in res.items():
        t_ms = r.stats["median_ms"] / copies
        t_us = t_ms * 1e3
        sol_us = nbytes / (SOL_GBPS * 1e9) * 1e6
        row = r.row()
        row.pop("times_ms")
        row.update(impl=name.split("#")[0], fmt=fmt, variant=variant, K=K, N=N, B=B, bytes=nbytes, copies=copies,
                   us_per_call=t_us, sol_us=sol_us, gbps=nbytes / (t_us * 1e-6) / 1e9,
                   pct_sol=100 * sol_us / t_us, config=json.dumps(cfg_of.get(name, {})),
                   contaminated=r.contaminated)
        rows.append(row)
    del ws
    torch.cuda.empty_cache()
    return rows


def main():
    # Hold the shared GPU lock before any CUDA work (context creation included), so this script
    # never overlaps another agent's timed runs.
    with gpu_lock():
        _main()


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmts", default=",".join(FMTS))
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--configs", default=None, help="JSON list of config overrides to sweep")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--variants", default="plain", help="plain,rms,rms_swiglu,res")
    ap.add_argument("--no-store", action="store_true")
    a = ap.parse_args()
    cfgs = json.loads(a.configs) if a.configs else [None]
    rows = []
    if True:  # the GPU lock is held by main() for the whole run
        for shape in a.shapes.split(","):
            K, N = map(int, shape.split("x"))
            for fmt in a.fmts.split(","):
                for B in map(int, a.batches.split(",")):
                    for variant in a.variants.split(","):
                        rs = bench_one(fmt, K, N, B, cfgs, a.reps, not a.no_torch, variant)
                        if len(cfgs) > 1:  # sweep: show the best few configs
                            rs = sorted(rs, key=lambda r: -r["pct_sol"])
                        for r in rs[:6]:
                            print(f"{r['impl']:>10} {fmt:>5} {variant:>10} K={K:>6} N={N:>6} B={B} "
                                  f"{r['us_per_call']:8.2f} us  {r['gbps']:6.0f} GB/s  "
                                  f"{r['pct_sol']:5.1f}% SOL  {'CONTAM ' if r['contaminated'] else ''}"
                                  f"{r['config'] if len(cfgs) > 1 else ''}", flush=True)
                        rows += rs
    df = pd.DataFrame(rows)
    if not a.no_store and len(df):
        print("stored:", store.append(df, "gemv"))
    if len(df):
        piv = df[df.impl == "oops"].pivot_table(index=["variant", "K", "N"], columns=["fmt", "B"],
                                                values="pct_sol", aggfunc="max")
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            print("\n% SOL (oops):\n", piv.round(1))


if __name__ == "__main__":
    main()
