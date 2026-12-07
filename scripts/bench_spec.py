"""MTP-k speculative decode on the fast path: tok/s and per-position acceptance at given context depths.

    .venv/bin/python scripts/bench_spec.py --depths 4096,32768                       # default config grid
    .venv/bin/python scripts/bench_spec.py --depths 4096 --configs plain,k1,k3,auto --temps 0

Contexts: FineWeb-Edu continuation (as scripts/bench_fast.py), `--contexts` different slices per depth. Per
(context, temperature) one prefill; every config starts from the saved post-prefill state (FastModel.save_state).
Timing = CUDA events around each chunk of cycles (GPU time, no host gaps; the host syncs once per chunk, wall tok/s
also reported). Configs:
  legacy       plain decode graph of the original path (T = 1, double-buffer GDN)
  legacy_mtp1  the original MTP-1 path (T = 2 verify, double-buffer GDN rollback, draft head ids < 98304)
  plain        replay-path plain decode (k = 0)
  k<n>[p]      MTP-k fixed n drafts per cycle; suffix p = draft head = id prefix < 98304 instead of the ranked
               16k + 8k-context head
  auto[p]      adaptive k in 1..k_max
Writes data/measurements/spec_decode/<run>.parquet and prints a table.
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
sys.path.insert(0, str(ROOT / "scripts"))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
QCKPT = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"
LIGHT = False
DEFAULT = "legacy,legacy_mtp1,plain,k1,k2,k3,k4,k5,auto,k3p,autop"


SOURCES = dict(  # context sources for --sources (2026-11-21, runtime gap 3: acceptance by text type)
    prose=("ppl_fineweb_edu.jsonl", lambda r: r["text"]),
    code=("ppl_code.jsonl", lambda r: r["text"]),
    math=("gsm8k_test.jsonl", lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}\n\n"),
    chat=("ifeval.jsonl", lambda r: f"User: {r['prompt']}\nAssistant: Sure. "),
)


def stream_ids(tok, n, source="prose"):
    fn, fmt = SOURCES[source]
    ids = []
    with open(ROOT / "data/evals/datasets" / fn) as f:
        for line in f:
            ids += tok(fmt(json.loads(line))).input_ids
            if len(ids) >= n:
                break
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="4096,32768")
    ap.add_argument("--configs", default=DEFAULT)
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--contexts", type=int, default=2)
    ap.add_argument("--n-new", type=int, default=512)
    ap.add_argument("--k-max", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--qckpt", type=Path, default=QCKPT)
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--model", type=Path, default=None, help="HF model dir (MoE configs use oops.model.fast_moe)")
    ap.add_argument("--rank", type=Path, default=None, help="ranked draft vocabulary file")
    ap.add_argument("--moe-fmt", default=None, help="MoE: expert format when not in the qckpt (e.g. int4 with --precision int8)")
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--light-state", action="store_true", help="save_state without KV copies (saves VRAM at long ctx)")
    ap.add_argument("--label", default="")
    ap.add_argument("--sources", default="prose", help="comma list of prose,code,math,chat; context c uses source c %% n")
    a = ap.parse_args()
    global MODEL, RANK
    MODEL = a.model.resolve() if a.model else MODEL
    RANK = a.rank or RANK
    global LIGHT
    LIGHT = a.light_state
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" or os.environ.get("OOPS_GPU_SHARE") == "1"  # A6000: acceptance only
    from oops.bench.gpu_lock import gpu_lock
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        from oops.bench.gpu_wait import wait_gpu_free
        wait_gpu_free(0.0)  # the previous lock holder may still be freeing VRAM after its lock release
        run(a)


def legacy_run(fm, name, n_new, chunk):
    """Original graphs ("decode" / "spec"), timed like generate_spec (events per chunk)."""
    import torch
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    gpu = 0.0
    n0 = int(fm.nout[0])
    s0 = fm.stats.clone()
    while int(fm.nout[0]) - n0 < n_new - 1:
        ev[0].record()
        for _ in range(chunk):
            fm.run(name)
        ev[1].record()
        torch.cuda.synchronize()
        gpu += ev[0].elapsed_time(ev[1])
    gen = int(fm.nout[0]) - n0
    steps, acc = (fm.stats - s0)[:2].tolist()
    return dict(gen=gen, gpu_ms=gpu, tok_s_gpu=gen / (gpu / 1e3), cycles=steps, accepted=acc,
                p_at=[acc / steps if steps and name == "spec" else float("nan")] + [float("nan")] * 6)


def run(a):
    import pandas as pd
    import torch
    from transformers import AutoTokenizer

    from oops.bench import store
    from oops.bench.harness import env_fingerprint
    from oops.model.fast import AdaptiveK, FastModel
    tok = AutoTokenizer.from_pretrained(MODEL)
    depths = [int(x) for x in a.depths.split(",")]
    temps = [float(x) for x in a.temps.split(",")]
    configs = a.configs.split(",")
    srcs = a.sources.split(",")
    per = -(-a.contexts // len(srcs))
    streams = {s_: stream_ids(tok, max(depths) * per + 16, s_) for s_ in srcs}
    from oops.model.fast_moe import load_fast
    xkw = dict(moe_fmt=a.moe_fmt, prefill_chunk=a.prefill_chunk) if a.moe_fmt or a.model else {}
    fm = load_fast(MODEL, **xkw, precision=a.precision, max_len=max(depths) + a.n_new + 64,
                                   qckpt=None if str(a.qckpt) == "none" else a.qckpt, draft_rank=RANK, draft_vocab=98304)
    fm.build()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    env = env_fingerprint()
    rows = []
    head = "ranked"
    for d in depths:
        for c in range(a.contexts):
            src = srcs[c % len(srcs)]
            j = c // len(srcs)
            ids = streams[src][j * d:(j + 1) * d]
            if len(ids) < d:  # source too short for this depth (chat = IFEval prompts, ~29k tokens in all)
                print(f"skip context {c}: {src} has {len(ids)} < {d} tokens", flush=True)
                continue
            for temp in temps:
                if head != "ranked":
                    fm.set_draft_head(RANK)
                    head = "ranked"
                fm.prefill(ids, mtp=True, temperature=temp, seed=c)
                st_r = fm.save_state(light=LIGHT)
                st_p = None
                for cfg in configs:
                    if cfg.startswith("legacy"):
                        if temp > 0:
                            continue
                        name = "spec" if cfg == "legacy_mtp1" else "decode"  # greedy only
                        for _ in range(2):  # warm + timed
                            fm.load_state(st_r)
                            r = legacy_run(fm, name, a.n_new, a.chunk)
                        r.update(p_at=r["p_at"], verified_at=[], accepted_at=[], k_hist={})
                    else:
                        from replay_bench import parse_cfg
                        bcfg, opts = parse_cfg(cfg)
                        prefix = bcfg != "plain" and bcfg.endswith("p")
                        want = "prefix" if prefix else "ranked"
                        if want != head:
                            if prefix:
                                fm.set_draft_head(None, draft_vocab=98304)
                            else:
                                fm.set_draft_head(RANK)
                            head = want
                            if prefix and st_p is None:
                                fm.prefill(ids, mtp=True, temperature=temp, seed=c)
                                st_p = fm.save_state(light=LIGHT)
                        st = st_p if prefix else st_r
                        base = bcfg[:-1] if prefix else bcfg
                        k = 0 if base == "plain" else ("auto" if base == "auto" else int(base[1:]))
                        from replay_bench import guarded

                        def _go():
                            fm.load_state(st)
                            ctl = AdaptiveK(a.k_max) if k == "auto" else None
                            return fm.generate_spec(ids, a.n_new, k=k, temperature=temp, seed=c, chunk=a.chunk,
                                                    k_max=a.k_max, controller=ctl, prefilled=True, **opts)
                        _go()  # warm (graph capture)
                        _, gv = guarded(_go)
                        r = dict(fm.last_stats)
                        r["guard"] = gv
                    acc_cyc = r["accepted"] / r["cycles"] if r.get("cycles") else 0.0
                    row = dict(depth=d, context=c, source=src, temperature=temp, config=cfg, tok_s=r["tok_s_gpu"],
                               tok_s_wall=r.get("tok_s_wall", float("nan")), gen=r["gen"], cycles=r.get("cycles"),
                               acc_per_cycle=acc_cyc, tok_per_cycle=r["gen"] / r["cycles"] if r.get("cycles") else 1.0,
                               p_at=json.dumps([round(x, 4) for x in r["p_at"][:7]]),
                               k_hist=json.dumps({str(k_): v for k_, v in r.get("k_hist", {}).items()}),
                               precision=a.precision + (f"+{a.label}" if a.label else ""),
                               contaminated=r.get("guard", {}).get("contaminated"),
                               sm_mhz_med=r.get("guard", {}).get("sm_mhz_med"))
                    rows.append(row)
                    print(f"d={d} ctx={c} T={temp} {cfg:12s} {row['tok_s']:7.1f} tok/s (wall {row['tok_s_wall']:6.1f})"
                          f" tok/cycle {row['tok_per_cycle']:.2f} sm {row.get('sm_mhz_med')} contam {row.get('contaminated')} p_at {row['p_at']} k {row['k_hist']}", flush=True)
                del st_r, st_p
                torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    store.append(df, "spec_decode", run_id=run_id)
    g = df.groupby(["depth", "temperature", "config"], sort=False).agg(
        tok_s=("tok_s", "mean"), tok_per_cycle=("tok_per_cycle", "mean"), gen=("gen", "sum")).reset_index()
    print("\n| depth | temp | config | tok/s | tok/cycle |\n|---:|---:|---|---:|---:|")
    for _, r in g.iterrows():
        print(f"| {r.depth} | {r.temperature:g} | {r.config} | {r.tok_s:.1f} | {r.tok_per_cycle:.2f} |")
    print(json.dumps({k: env.get(k) for k in ("gpu_name", "clock_mode", "sm_clock_mhz") if isinstance(env, dict)}))


if __name__ == "__main__":
    main()
