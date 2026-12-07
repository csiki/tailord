#!/usr/bin/env python
"""Benchmark the decode attention / Gated DeltaNet / residual-RMSNorm kernels vs SOL (Qwen3.5-4B dims).

SOL time = bytes that must move through DRAM / 930 GB/s (measured DRAM-read saturation on the
3090 Ti, hw/3090ti/constants.yaml):
  * attention: KV-cache bytes read (K + V [+ int8 scales]) for the cached context,
  * GDN: fp32 recurrent state read + write (2 x 2 MB per sequence per layer),
  * add_rmsnorm: x + residual read, residual + y written (latency-bound at decode shapes).
Every timed run holds the GPU lock (taken before any CUDA context exists) and uses the harness in
CUDA-graph mode. One graph replay runs the op on `copies` distinct layers' buffers (>= 128 MB in total,
like consecutive layers of a real decode step), so neither the reads nor the write-backs can hide in
the 6 MB L2; reported times are per call and include the per-node graph launch gaps.

    .venv/bin/python scripts/bench_attn_gdn.py                     # full sweep, stores results
    .venv/bin/python scripts/bench_attn_gdn.py --ops attn --ctx 8192 --batches 1 --no-store
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from oops.bench.gpu_lock import gpu_lock  # noqa: E402  (no CUDA context yet)

SOL_GBPS = 930.0
FOOTPRINT = 128 << 20
QH, KVH, D = 16, 4, 256
HK, HV, DK, DV, KC = 16, 32, 128, 128, 4
HIDDEN = 2560


def _row(r, copies, nbytes, **kw):
    t_us = r.stats["median_ms"] / copies * 1e3
    sol_us = nbytes / (SOL_GBPS * 1e9) * 1e6
    row = r.row()
    row.pop("times_ms")
    row.update(kw, bytes=nbytes, copies=copies, us_per_call=t_us, sol_us=sol_us,
               gbps=nbytes / (t_us * 1e-6) / 1e9, pct_sol=100 * sol_us / t_us, contaminated=r.contaminated)
    return row


def bench_attn(B, ctx, int8, reps, cfgs):
    import torch

    from oops.kernels.attn_decode import AttnWorkspace, attn_decode, default_nsplit, kv_bytes
    from oops.ref.attn_gdn import rope_inv_freq

    nbytes = kv_bytes(B, KVH, ctx, D, int8)
    copies = max(1, -(-FOOTPRINT // nbytes))
    T = ctx + 1
    dt = torch.int8 if int8 else torch.float16
    layers = []
    for _ in range(copies):
        kc = torch.randint(-127, 127, (B, KVH, T, D), device="cuda", dtype=torch.int8) if int8 else \
            torch.randn(B, KVH, T, D, device="cuda", dtype=dt)
        vc = torch.randint(-127, 127, (B, KVH, T, D), device="cuda", dtype=torch.int8) if int8 else \
            torch.randn(B, KVH, T, D, device="cuda", dtype=dt)
        sc = (torch.rand(B, KVH, T, device="cuda", dtype=torch.float16) * 0.02) if int8 else None
        sv = (torch.rand(B, KVH, T, device="cuda", dtype=torch.float16) * 0.02) if int8 else None
        layers.append((kc, vc, sc, sv))
    qg = torch.randn(B, QH * 2 * D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, KVH * D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, KVH * D, device="cuda", dtype=torch.float16)
    pos = torch.full((B,), ctx, device="cuda", dtype=torch.int32)
    nw = torch.zeros(D, device="cuda", dtype=torch.float16)
    inv = rope_inv_freq(D, 0.25, 1e7)
    out = torch.empty(B, QH * D, device="cuda", dtype=torch.float16)
    fns, cfg_of = {}, {}
    for i, cfg in enumerate(cfgs):
        cfg = dict(cfg or {})
        bn = cfg.get("block_n", 64 if int8 else 32)
        ns = cfg.pop("nsplit", None) or default_nsplit(B, ctx, KVH, bn, **{k: cfg.pop(k) for k in
                                                                         ("target_ctas", "min_tokens") if k in cfg})
        ws = AttnWorkspace(B, QH, D, ns)
        name = "oops" if len(cfgs) == 1 else f"oops#{i}"
        try:
            kc, vc, sc, sv = layers[0]
            attn_decode(qg, k, v, pos, kc, vc, nw, nw, inv, k_scale=sc, v_scale=sv, out=out, ws=ws, **cfg)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001  (invalid config in a sweep)
            print(f"skip attn {cfg} nsplit={ns}: {type(e).__name__}: {str(e)[:100]}")
            continue
        fns[name] = (lambda ws=ws, cfg=cfg: lambda: [
            attn_decode(qg, k, v, pos, kc, vc, nw, nw, inv, k_scale=sc, v_scale=sv, out=out, ws=ws, **cfg)
            for kc, vc, sc, sv in layers])()
        cfg_of[name] = {**cfg, "nsplit": ns}
    from oops.bench.harness import measure

    res = measure(fns, reps=reps, use_cuda_graph=True, flush_l2=True, warmup=5)
    rows = [_row(r, copies, nbytes, op="attn", impl=n.split("#")[0], kv="int8" if int8 else "fp16", B=B, ctx=ctx,
                 config=json.dumps(cfg_of[n])) for n, r in res.items()]
    del layers
    torch.cuda.empty_cache()
    return rows


def bench_gdn(B, reps, cfgs):
    import torch

    from oops.kernels.gdn_decode import GdnWorkspace, gdn_decode, state_bytes

    nbytes = state_bytes(B, HV, DK, DV)
    copies = max(1, -(-FOOTPRINT // (nbytes // 2)))
    C = 2 * HK * DK + HV * DV
    layers = []
    for _ in range(copies):
        layers.append(dict(state=torch.randn(B, HV, DK, DV, device="cuda") * 0.1,
                           conv_ring=torch.randn(B, KC, C, device="cuda", dtype=torch.float16),
                           conv_w=torch.randn(C, KC, device="cuda", dtype=torch.float16) * 0.3))
    qkv = torch.randn(B, C, device="cuda", dtype=torch.float16)
    z = torch.randn(B, HV * DV, device="cuda", dtype=torch.float16)
    a = torch.randn(B, HV, device="cuda", dtype=torch.float16)
    b = torch.randn(B, HV, device="cuda", dtype=torch.float16)
    steps = torch.full((B,), 100, device="cuda", dtype=torch.int32)
    A_log = torch.rand(HV, device="cuda")
    dtb = torch.rand(HV, device="cuda")
    nw = torch.ones(DV, device="cuda")
    out = torch.empty(B, HV * DV, device="cuda", dtype=torch.float16)
    ws = GdnWorkspace(B, HV, DV)
    fns, cfg_of = {}, {}
    for i, cfg in enumerate(cfgs):
        cfg = dict(cfg or {})
        name = "oops" if len(cfgs) == 1 else f"oops#{i}"
        try:
            L = layers[0]
            gdn_decode(qkv, z, a, b, steps, L["conv_ring"], L["state"], L["conv_w"], A_log, dtb, nw, out=out, ws=ws, **cfg)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"skip gdn {cfg}: {type(e).__name__}: {str(e)[:100]}")
            continue
        fns[name] = (lambda cfg=cfg: lambda: [
            gdn_decode(qkv, z, a, b, steps, L["conv_ring"], L["state"], L["conv_w"], A_log, dtb, nw, out=out, ws=ws,
                       **cfg) for L in layers])()
        cfg_of[name] = cfg
    from oops.bench.harness import measure

    res = measure(fns, reps=reps, use_cuda_graph=True, flush_l2=True, warmup=5)
    rows = [_row(r, copies, nbytes, op="gdn", impl=n.split("#")[0], kv="fp32", B=B, ctx=0,
                 config=json.dumps(cfg_of[n])) for n, r in res.items()]
    del layers
    torch.cuda.empty_cache()
    return rows


def bench_norm(B, reps):
    import torch

    from oops.kernels.norm_rope import add_rmsnorm

    copies = 64
    xs = [torch.randn(B, HIDDEN, device="cuda", dtype=torch.float16) for _ in range(copies)]
    rs = [torch.randn(B, HIDDEN, device="cuda", dtype=torch.float16) for _ in range(copies)]
    w = torch.zeros(HIDDEN, device="cuda", dtype=torch.float16)
    ys = [torch.empty(B, HIDDEN, device="cuda", dtype=torch.float16) for _ in range(copies)]
    from oops.bench.harness import measure

    r = measure(lambda: [add_rmsnorm(x, rr, w, out=y) for x, rr, y in zip(xs, rs, ys)], reps=reps,
                use_cuda_graph=True, flush_l2=True, warmup=5)
    nbytes = 4 * B * HIDDEN * 2 + HIDDEN * 2
    return [_row(r, copies, nbytes, op="add_rmsnorm", impl="oops", kv="fp16", B=B, ctx=0, config="{}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ops", default="attn,gdn,norm")
    ap.add_argument("--ctx", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--kv", default="fp16,int8")
    ap.add_argument("--configs", default=None, help="JSON list of kwarg overrides to sweep")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--max-kv-gb", type=float, default=12.0)
    ap.add_argument("--no-store", action="store_true")
    a = ap.parse_args()
    cfgs = json.loads(a.configs) if a.configs else [None]
    ops = a.ops.split(",")
    batches = list(map(int, a.batches.split(",")))
    rows = []
    with gpu_lock():
        import pandas as pd

        from oops.bench import store

        def show(rs):
            rs = sorted(rs, key=lambda r: -r["pct_sol"])
            for r in rs[:6]:
                print(f"{r['op']:>11} {r['kv']:>5} B={r['B']} ctx={r['ctx']:>6} {r['us_per_call']:9.2f} us "
                      f"(SOL {r['sol_us']:8.2f})  {r['gbps']:6.0f} GB/s  {r['pct_sol']:5.1f}% SOL "
                      f"{'CONTAM ' if r['contaminated'] else ''}{r['config'] if len(cfgs) > 1 else ''}", flush=True)
            return rs

        if "attn" in ops:
            for kv in a.kv.split(","):
                for ctx in map(int, a.ctx.split(",")):
                    for B in batches:
                        from oops.kernels.attn_decode import kv_bytes
                        if kv_bytes(B, KVH, ctx, D, kv == "int8") > a.max_kv_gb * 1e9:
                            continue
                        rows += show(bench_attn(B, ctx, kv == "int8", a.reps, cfgs))
        if "gdn" in ops:
            for B in batches:
                rows += show(bench_gdn(B, a.reps, cfgs))
        if "norm" in ops:
            for B in batches:
                rows += show(bench_norm(B, a.reps))
        df = pd.DataFrame(rows)
        if not a.no_store and len(df):
            print("stored:", store.append(df, "attn_gdn"))
    if len(df):
        best = df.sort_values("pct_sol").groupby(["op", "kv", "ctx", "B"]).tail(1)
        with pd.option_context("display.width", 250, "display.max_columns", 50):
            for op in best.op.unique():
                piv = best[best.op == op].pivot_table(index=["kv", "ctx"], columns="B", values="pct_sol")
                print(f"\n% SOL {op}:\n", piv.round(1))
                piv = best[best.op == op].pivot_table(index=["kv", "ctx"], columns="B", values="us_per_call")
                print(f"us/call {op}:\n", piv.round(2))


if __name__ == "__main__":
    main()
