"""Session-replay decode benchmark for the fast path (own implementation; the idea of regenerating real
assistant turns comes from feveromo/recipes-qwen3.8-27b-5070ti `replay_bench.py`).

Workload: multi-turn agent trajectories (OpenHands on SWE-Gym, `SWE-Gym/OpenHands-SFT-Trajectories`,
data/replay/openhands_sft/train.success.oss.parquet, 491 sessions: system prompt, task, tool calls in
<function=...> syntax, tool outputs, code). For a deterministic sample of assistant turns, the history before the
turn is rendered in ChatML (<|im_start|>role\\n...<|im_end|>) and the model regenerates the assistant turn
(up to --n-new tokens, stop at <|im_end|> / EOS). Every config regenerates the same turns from one shared prefill
per (turn, temperature). Reports decode tok/s (generated tokens / GPU decode time, summed over turns), tokens per
cycle and per-position acceptance, at temperature 0 and 1.0 (Gumbel-coupled, seed = turn index).

    .venv/bin/python scripts/replay_bench.py --turns 24 --configs plain,k1,k3,auto --temps 0,1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
QCKPT = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"
LIGHT = False
DATA = ROOT / "data/replay/openhands_sft/train.success.oss.parquet"


_GUARD = []


def guarded(fn, retries: int = 4):
    """Run a timed sample under oops.bench.gpu_guard; re-run while the window is contaminated (foreign GPU use).
    Returns (result, verdict_summary dict incl. contaminated flag and SM clock)."""
    from oops.bench.gpu_guard import GpuGuard
    import os as _os
    if _os.environ.get("OOPS_GPU_SHARE") == "1":  # shared GPU (acceptance-only runs): no timing re-runs
        retries = 1
    if not _GUARD:
        _GUARD.append(GpuGuard())
    import time as _t
    import torch as _torch
    for i in range(retries):
        _torch.cuda.synchronize()
        _t.sleep(1.5)  # let NVML's utilization window forget our own previous kernels (pre-check = foreign activity)
        with _GUARD[0].monitor(check_before=True) as mon:
            r = fn()
        v = mon.verdict
        if not v.contaminated:
            break
        print(f"  contaminated sample ({v.reasons}); re-run {i + 1}", flush=True)
    s = v.summary()
    s.update(contaminated=v.contaminated, reruns=i)
    return r, s


def parse_cfg(cfg: str):
    """'auto:pmin=0.2:ng=12:s=spec' -> ('auto', {'pmin': 0.2, 'ngram': 12, 'sampling': 'spec'})."""
    base, *rest = cfg.split(":")
    opts = {}
    for kv in rest:
        k_, v = kv.split("=")
        k_ = {"ng": "ngram", "s": "sampling"}.get(k_, k_)
        opts[k_] = float(v) if k_ == "pmin" else (v if k_ == "sampling" else int(v))
    return base, opts


def render(msgs) -> str:
    out = []
    for m in msgs:
        out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(out) + "<|im_start|>assistant\n"


def build_workload(tok, n_turns: int, max_ctx: int, min_ctx: int, seed: int = 0):
    """Deterministic sample: sessions shuffled with `seed`; per session up to 3 assistant turns (early / middle /
    late) whose rendered history has min_ctx..max_ctx tokens."""
    import pandas as pd
    df = pd.read_parquet(DATA)
    order = list(range(len(df)))
    random.Random(seed).shuffle(order)
    turns = []
    for si in order:
        msgs = list(df.messages.iloc[si])
        a_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if len(a_idx) < 3:
            continue
        pick = [a_idx[1], a_idx[len(a_idx) // 2], a_idx[-1]]
        for i in pick:
            ids = tok(render(msgs[:i])).input_ids
            if min_ctx <= len(ids) <= max_ctx:
                turns.append(dict(session=si, turn=i, ids=ids, ref=msgs[i]["content"]))
        if len(turns) >= n_turns:
            break
    return turns[:n_turns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=24)
    ap.add_argument("--configs", default="plain,k1,k3,k5,auto,k1p,autop")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--n-new", type=int, default=256)
    ap.add_argument("--max-ctx", type=int, default=30000)
    ap.add_argument("--min-ctx", type=int, default=1000)
    ap.add_argument("--k-max", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--qckpt", type=Path, default=QCKPT, help="'none' = preset RTN only")
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--model", type=Path, default=None, help="HF model dir (MoE configs use oops.model.fast_moe)")
    ap.add_argument("--rank", type=Path, default=None, help="ranked draft vocabulary file")
    ap.add_argument("--moe-fmt", default=None, help="MoE: expert format when not in the qckpt (e.g. int4 with --precision int8)")
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--light-state", action="store_true", help="save_state without KV copies (saves VRAM at long ctx)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    global MODEL, RANK
    MODEL = a.model.resolve() if a.model else MODEL
    RANK = a.rank or RANK
    global LIGHT
    LIGHT = a.light_state
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    turns = build_workload(tok, a.turns, a.max_ctx, a.min_ctx)
    print(f"workload: {len(turns)} turns from {len({t['session'] for t in turns})} sessions, prompt tokens "
          f"{sum(len(t['ids']) for t in turns)} (min {min(len(t['ids']) for t in turns)}, "
          f"max {max(len(t['ids']) for t in turns)})", flush=True)
    from oops.bench.gpu_lock import gpu_lock
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        from oops.bench.gpu_wait import wait_gpu_free
        wait_gpu_free(0.0)  # the previous lock holder may still be freeing VRAM after its lock release
        run(a, tok, turns)


def run(a, tok, turns):
    import torch

    from oops.model.fast import K_MAX, AdaptiveK, FastModel
    configs = a.configs.split(",")
    temps = [float(x) for x in a.temps.split(",")]
    from oops.model.fast_moe import load_fast
    xkw = dict(moe_fmt=a.moe_fmt, prefill_chunk=a.prefill_chunk) if a.moe_fmt or a.model else {}
    fm = load_fast(MODEL, **xkw, precision=a.precision, max_len=max(len(t["ids"]) for t in turns) + a.n_new + 64,
                                   qckpt=None if str(a.qckpt) == "none" else a.qckpt, draft_rank=RANK)
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    agg = {}
    head = "ranked"
    ctls = {}  # one adaptive controller per (config, temperature), kept across turns like a server slot
    t_start = time.time()
    for ti, t in enumerate(turns):
        for temp in temps:
            states = {}
            for cfg in configs:
                base, opts = parse_cfg(cfg)
                prefix = base != "plain" and base.endswith("p")
                want = "prefix" if prefix else "ranked"
                if want != head:
                    fm.set_draft_head(None, draft_vocab=98304) if prefix else fm.set_draft_head(RANK)
                    head = want
                if want not in states:
                    fm.prefill(t["ids"], mtp=True, temperature=temp, seed=ti)
                    states[want] = fm.save_state(light=LIGHT)
                base = base[:-1] if prefix else base
                k = 0 if base == "plain" else ("auto" if base == "auto" else int(base[1:]))
                ctl = ctls.setdefault((cfg, temp), AdaptiveK(a.k_max)) if k == "auto" else None
                fm.load_state(states[want])
                if ti == 0:  # first turn: warm the graphs (captures) once, not timed
                    fm.generate_spec(t["ids"], a.n_new, k=k, temperature=temp, seed=ti, stop_ids=stop,
                                     chunk=a.chunk, k_max=a.k_max, controller=AdaptiveK(a.k_max) if ctl else None,
                                     prefilled=True, **opts)
                    fm.load_state(states[want])
                def _go():
                    fm.load_state(states[want])
                    return fm.generate_spec(t["ids"], a.n_new, k=k, temperature=temp, seed=ti, stop_ids=stop,
                                            chunk=a.chunk, k_max=a.k_max, controller=ctl, prefilled=True, **opts)
                out, gv = guarded(_go)
                st = fm.last_stats
                g0 = agg.setdefault((temp, cfg), dict(gen=0, gpu_ms=0.0, wall=0.0, cycles=0, ver=[0] * K_MAX,
                                                      acc=[0] * K_MAX, khist={}, n=0, toks=[], drafted=0, ng=0,
                                                      ng_acc=0))
                g0.setdefault("contaminated", 0)
                g0["contaminated"] += int(gv["contaminated"])
                g0.setdefault("sm_mhz", []).append(gv.get("sm_mhz_med"))
                g = agg.setdefault((temp, cfg), dict(gen=0, gpu_ms=0.0, wall=0.0, cycles=0, ver=[0] * K_MAX,
                                                     acc=[0] * K_MAX, khist={}, n=0, toks=[], drafted=0, ng=0,
                                                     ng_acc=0))
                g["drafted"] += st["drafted"]
                g["ng"] += st["ngram_cycles"]
                g["ng_acc"] += st["ngram_accepted"]
                g["gen"] += st["gen"]
                g["gpu_ms"] += st["gpu_ms"]
                g["wall"] += st["wall_s"]
                g["cycles"] += st["cycles"]
                g["n"] += 1
                g["ver"] = [x + y for x, y in zip(g["ver"], st["verified_at"])]
                g["acc"] = [x + y for x, y in zip(g["acc"], st["accepted_at"])]
                for kk, v in st["k_hist"].items():
                    g["khist"][kk] = g["khist"].get(kk, 0) + v
                g["toks"].append(out)
            del states
            torch.cuda.empty_cache()
        print(f"turn {ti + 1}/{len(turns)} (ctx {len(t['ids'])}) done, {time.time() - t_start:.0f}s", flush=True)
    rows = []
    for (temp, cfg), g in agg.items():
        p_at = [a_ / v if v else float("nan") for a_, v in zip(g["acc"], g["ver"])]
        rows.append(dict(temperature=temp, config=cfg, turns=g["n"], gen=g["gen"],
                         tok_s=g["gen"] / (g["gpu_ms"] / 1e3), tok_s_wall=g["gen"] / g["wall"],
                         tok_per_cycle=g["gen"] / max(g["cycles"], 1), p_at=[round(x, 3) for x in p_at[:a.k_max]],
                         k_hist=g["khist"], drafts_per_cycle=g["drafted"] / max(g["cycles"], 1),
                         ngram_cycle_frac=g["ng"] / max(g["cycles"], 1),
                         ngram_acc_per_cycle=g["ng_acc"] / max(g["ng"], 1),
                         contaminated_turns=g.get("contaminated", 0),
                         sm_mhz_med=sorted(x for x in g.get("sm_mhz", []) if x)[len(g.get("sm_mhz", [])) // 2]
                         if g.get("sm_mhz") else None))
    # exactness on the workload: every config's tokens vs the plain config, per temperature
    for temp in temps:
        base = agg.get((temp, "plain"))
        if not base:
            continue
        for cfg in configs:
            g = agg[(temp, cfg)]
            same = sum(x == y for x, y in zip(base["toks"], g["toks"]))
            for r in rows:
                if r["temperature"] == temp and r["config"] == cfg:
                    r["turns_identical_to_plain"] = same
    print("\n| temp | config | tok/s | wall tok/s | tok/cycle | drafts/cycle | P(accept) at draft pos 1..k | "
          "n-gram cycles (acc/cycle) | turns == plain |")
    print("|---:|---|---:|---:|---:|---:|---|---|---:|")
    for r in rows:
        print(f"| {r['temperature']:g} | {r['config']} | {r['tok_s']:.1f} | {r['tok_s_wall']:.1f} | "
              f"{r['tok_per_cycle']:.2f} | {r['drafts_per_cycle']:.2f} | {r['p_at']} | "
              f"{r['ngram_cycle_frac']:.0%} ({r['ngram_acc_per_cycle']:.2f}) | "
              f"{r.get('turns_identical_to_plain', '')}/{r['turns']} |")
    out = a.out or ROOT / f"data/measurements/replay_bench_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()},
                                   workload=[dict(session=t["session"], turn=t["turn"], ctx=len(t["ids"]))
                                             for t in turns], rows=rows,
                                   toks={f"{tp}|{c}": g["toks"] for (tp, c), g in agg.items()}), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
