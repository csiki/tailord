"""Offline (CPU-only) acceptance of the suffix-match drafter (oops.spec.ngram) on real agent sessions.

Same workload as scripts/replay_bench.py (OpenHands SWE-Gym trajectories, ChatML, Qwen3.5 tokenizer, up to 3
assistant turns per session); here the *reference* assistant turn is teacher-forced, so the numbers say how much of
an agent's output is a copy of its context (the upper bound for prompt lookup; the model's own regeneration differs).

    .venv/bin/python scripts/eval_ngram_replay.py --turns 120 [--max-k 5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oops.spec.ngram import replay_lookup  # noqa: E402

MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
DATA = ROOT / "data/replay/openhands_sft/train.success.oss.parquet"


def render(msgs) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=120)
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--min-match", type=int, default=3)
    ap.add_argument("--max-ctx", type=int, default=30000)
    ap.add_argument("--min-ctx", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "data/measurements/ngram_replay.json"))
    a = ap.parse_args()
    import random

    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    df = pd.read_parquet(DATA)
    order = list(range(len(df)))
    random.Random(0).shuffle(order)
    agg = dict(tokens=0, rounds=0, rounds_with_proposal=0, accepted=0, proposed=0)
    buckets = [[0, 0, 0] for _ in range(4)]
    per_turn, n = [], 0
    for si in order:
        msgs = list(df.messages.iloc[si])
        a_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if len(a_idx) < 3:
            continue
        for i in (a_idx[1], a_idx[len(a_idx) // 2], a_idx[-1]):
            ids = tok(render(msgs[:i])).input_ids
            if not a.min_ctx <= len(ids) <= a.max_ctx:
                continue
            ref = tok(msgs[i]["content"] + "<|im_end|>").input_ids
            r = replay_lookup(ids + ref, len(ids), a.max_k, a.min_match)
            for k in agg:
                agg[k] += r[k]
            for b, rb in zip(buckets, r["by_bucket"]):
                for j in range(3):
                    b[j] += rb[j]
            per_turn.append(dict(session=si, turn=i, ctx=len(ids), gen=len(ref), tpr=r["tokens_per_round"]))
            n += 1
        if n >= a.turns:
            break
    tpr = agg["tokens"] / agg["rounds"]
    res = dict(turns=n, max_k=a.max_k, min_match=a.min_match, **agg, tokens_per_round=tpr,
               proposal_rate=agg["rounds_with_proposal"] / agg["rounds"],
               accept_per_proposed=agg["accepted"] / max(agg["proposed"], 1),
               by_bucket=[dict(match=lab, rounds=b[0], accepted=b[1], proposed=b[2],
                               accept_per_proposed=b[1] / max(b[2], 1)) for lab, b in
                          zip(("3-5", "6-11", "12-23", ">=24"), buckets)],
               turns_detail=per_turn)
    srt = sorted(t["tpr"] for t in per_turn)
    res["tpr_p10_p50_p90"] = [srt[len(srt) // 10], srt[len(srt) // 2], srt[9 * len(srt) // 10]]
    print(json.dumps({k: v for k, v in res.items() if k != "turns_detail"}, indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
