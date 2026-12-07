"""Decode tok/s of the OOpS fast path (oops.model.fast) vs llama.cpp and the SOL model; per-op % SOL breakdown.

    .venv/bin/python scripts/bench_fast.py                                # all configs, depths 0/4k/32k, +-MTP
    .venv/bin/python scripts/bench_fast.py --precisions int4 --depths 4096 --ops   # + per-op isolation timing

Holds oops.bench.gpu_lock for the whole run (taken before any CUDA context exists). Per (precision, depth):
prefill `depth` tokens of FineWeb-Edu text (depth 0: one token), then time the self-feeding decode-step CUDA graph
with oops.bench.harness.measure (reps steps back to back, no L2 flush: consecutive decode steps). tok/s = 1 / median
step time (plain) or (1 + acceptance) / median step (MTP; acceptance counted on the measured steps).
`--ops`: every op of the step captured alone in a CUDA graph (x20) and timed -> % of its bandwidth SOL.
Writes data/measurements/fast_decode/<run>.parquet (+ fast_ops) and prints tables.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
LLAMA = {"Q4_K_M": {0: 193.1, 4096: 188.1, 32768: 156.1}, "Q8_0": {0: 144.7, 4096: 141.6, 32768: 122.9},
         "F16": {0: 92.8, 4096: 91.7, 32768: 83.5}}
SOL_BITS = {"int8": (8, 8), "int4": (4, 8), "int4all": (4, 4), "fp16": (16, 16)}


def context_ids(tok, n):
    if n <= 1:
        return [tok.eos_token_id]
    ids = []
    with open(ROOT / "data/evals/datasets/ppl_fineweb_edu.jsonl") as f:
        for line in f:
            ids += tok(json.loads(line)["text"]).input_ids
            if len(ids) >= n:
                break
    return ids[:n]


def sol_tok_s(prec, ctx, accept=None):
    from oops.ir.hf import from_hf_config
    from oops.perf.sol import decode_tok_s
    spec = from_hf_config(MODEL / "config.json").with_precision("int4")
    lin, head = SOL_BITS[prec]
    for c in ("attn", "mixer", "ffn", "mtp_fc"):
        spec.precision.weights[c] = lin
    spec.precision.weights["lm_head"] = head
    spec.precision.weights["embed"] = head
    if accept is None:
        return decode_tok_s(spec, ctx)
    return decode_tok_s(spec, ctx, mtp_k=1, tau=1 + accept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="HF model dir (default: models/hf/Qwen3.5-4B-Base)")
    ap.add_argument("--precisions", default="int8,int4,int4all")
    ap.add_argument("--depths", default="0,4096,32768")
    ap.add_argument("--reps", type=int, default=128)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--draft-vocab", type=int, default=98304, help="MTP draft head vocab (ids < V); 0 = full")
    ap.add_argument("--no-tune", action="store_true", help="skip GEMV config tuning (default: tune missing keys)")
    ap.add_argument("--ops", action="store_true", help="per-op isolation timing")
    ap.add_argument("--qckpt", type=Path, help="prequantized checkpoint (oops.model.qckpt) applied on top of the preset")
    ap.add_argument("--label", default="", help="row label suffix (default: the qckpt's directory name)")
    ap.add_argument("--ops-only", action="store_true", help="skip the step timing")
    a = ap.parse_args()
    global MODEL
    if a.model:
        MODEL = Path(a.model).resolve()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    from oops.bench.gpu_lock import gpu_lock
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        run(a)


def run(a):
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    from oops.bench import store
    from oops.bench.harness import env_fingerprint, measure
    from oops.model.fast import FastModel
    from oops.perf.sol import load_hw

    hw = load_hw()
    tok = AutoTokenizer.from_pretrained(MODEL)
    depths = [int(x) for x in a.depths.split(",")]
    ctx_all = context_ids(tok, max(depths))
    rows, oprows = [], []
    run_id = time.strftime("%Y%m%d-%H%M%S")
    for prec in a.precisions.split(","):
        fm = FastModel.from_pretrained(MODEL, precision=prec, max_len=1024, draft_vocab=a.draft_vocab or None,
                                       qckpt=a.qckpt)
        sol_prec = prec
        if a.qckpt:
            prec = f"{prec}+{a.label or a.qckpt.parent.name}"
        if not a.no_tune:
            fm.tune()
        wb = fm.weight_bytes()
        for d in depths:
            fm.max_len = max(d, 1) + 1024
            fm._alloc()
            fm.build()
            ids = ctx_all[:d] if d > 1 else ctx_all[:1]
            for mtp in ([False] if a.no_mtp else [False, True]):
                name = "spec" if mtp else "decode"
                if not a.ops_only:
                    fm.prefill(ids, mtp=mtp)
                    torch.cuda.synchronize()
                    s0 = fm.stats.clone()
                    r = measure(lambda: fm.run(name), reps=a.reps, warmup=5, min_warmup_ms=20, flush_l2=False)
                    st = r.stats
                    steps, acc = (fm.stats - s0)[:2].tolist()  # stats: [steps, accepted, ...] (oops.kernels.step)
                    accept = acc / steps if mtp and steps else 0.0
                    toks_per_step = 1 + accept if mtp else 1.0
                    # end-to-end: 128 tokens enqueued back to back, one sync
                    fm.prefill(ids, mtp=mtp)
                    torch.cuda.synchronize()
                    n_steps = 0
                    t0 = time.perf_counter()
                    while True:
                        for _ in range(16):
                            fm.run(name)
                        n_steps += 16
                        if int(fm.nout[0]) >= 127:
                            break
                    torch.cuda.synchronize()
                    e2e = int(fm.nout[0]) / (time.perf_counter() - t0)
                    tps = toks_per_step / (st["median_ms"] / 1e3)
                    sol = sol_tok_s(sol_prec, d, accept if mtp else None)
                    row = dict(precision=prec, depth=d, mtp=mtp, draft_vocab=fm.draft_vocab if mtp else 0, step_ms=st["median_ms"], ci_lo=st["ci_lo_ms"],
                               ci_hi=st["ci_hi_ms"], accept=accept, tok_s=tps, tok_s_e2e=e2e, sol_tok_s=sol,
                               pct_sol=tps / sol, contaminated=r.contaminated, reasons="; ".join(r.reasons),
                               weight_bytes=sum(v for k, v in wb.items() if k != "embed"))
                    rows.append(row)
                    print(f"{prec:8s} d={d:6d} mtp={int(mtp)} step {st['median_ms']:.3f} ms "
                          f"[{st['ci_lo_ms']:.3f},{st['ci_hi_ms']:.3f}] accept {accept:.2f} -> {tps:6.1f} tok/s "
                          f"(e2e {e2e:6.1f}); SOL {sol:6.1f} ({tps / sol:.0%}) contaminated={r.contaminated}",
                          flush=True)
                if a.ops:
                    oprows += op_breakdown(fm, ids, mtp, prec, d, hw, run_id)
        fm.graphs, fm.programs = {}, {}
        del fm
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    env = env_fingerprint()
    if rows:
        df = pd.DataFrame(rows)

        store.append(df, "fast_decode", run_id=run_id)
        print(summary(df))
    if oprows:
        dfo = pd.DataFrame(oprows)
        store.append(dfo, "fast_ops", run_id=run_id)
        print_ops(dfo)


def op_breakdown(fm, ids, mtp, prec, d, hw, run_id):
    import torch

    from oops.bench.harness import measure
    name = "spec" if mtp else "decode"
    fm.prefill(ids, mtp=mtp)
    torch.cuda.synchronize()
    snap = fm._snapshot()
    out = []
    ctx = d + 1
    bw = hw.bw_read
    for op in fm.programs[name]:
        if op.kind == "misc" and op.name != "mtp.prep":
            continue  # state-advancing bookkeeping (pos/tokens): ~2-3 us each, measured with the step
        r = measure(op.fn, reps=30, warmup=3, min_warmup_ms=5, flush_l2=True, use_cuda_graph=True, inner=20,
                    guard=False)
        fm._restore(snap)
        b = op.bytes_fn(ctx)
        t = r.stats["median_ms"] * 1e-3
        out.append(dict(precision=prec, depth=d, mtp=mtp, op=op.name, kind=op.kind, layer=op.layer, t_us=t * 1e6,
                        bytes=b, sol_us=b / bw * 1e6))
    fm._restore(snap)
    return out


def summary(df):
    lines = ["\n| precision | MTP | depth | step ms | accept | tok/s | e2e tok/s | SOL tok/s | % SOL | llama Q4_K_M | Q8_0 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.precision} | {'yes' if r.mtp else 'no'} | {r.depth} | {r.step_ms:.3f} | {r.accept:.2f} | "
                     f"{r.tok_s:.1f} | {r.tok_s_e2e:.1f} | {r.sol_tok_s:.1f} | {r.pct_sol:.0%} | "
                     f"{LLAMA['Q4_K_M'].get(r.depth, float('nan'))} | {LLAMA['Q8_0'].get(r.depth, float('nan'))} |")
    return "\n".join(lines)


def print_ops(dfo):
    import pandas as pd
    for (prec, d, mtp), g in dfo.groupby(["precision", "depth", "mtp"]):
        g = g.copy()
        g["cls"] = g["op"].str.replace(r"^L\d+\.", "", regex=True)
        agg = g.groupby("cls").agg(n=("op", "size"), t_us=("t_us", "sum"), sol_us=("sol_us", "sum"),
                                   MB=("bytes", lambda x: x.sum() / 1e6))
        agg["pct_sol"] = agg["sol_us"] / agg["t_us"]
        agg["gap_us"] = agg["t_us"] - agg["sol_us"]
        agg = agg.sort_values("gap_us", ascending=False)
        print(f"\n== per-op (isolated, CUDA graph x20)  {prec} depth={d} mtp={mtp}: sum {g.t_us.sum():.0f} us, "
              f"SOL {g.sol_us.sum():.0f} us ({g.sol_us.sum() / g.t_us.sum():.0%})")
        with pd.option_context("display.width", 160):
            print(agg.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
