"""QAD training-token pool (CPU only): FineWeb-Edu + DCLM + Python code + math, decontaminated against every
inner-eval set (v1 + v2), packed into 2048-token windows (docs joined with EOS), shuffled.

    .venv/bin/python scripts/qad/build_data.py            # -> data/qad/pool.pt, data/qad/val.pt

Sources (none overlaps the eval data by construction; the n-gram filter is a second line of defense):
  FineWeb-Edu sample/10BT shards 001-005 (evals use shard 013), spread row groups (HfFileSystem range reads)
  DCLM-baseline-1.0 (one parquet file), codeparrot-clean train file 1 (eval ppl_code = codeparrot-clean-valid),
  OpenWebMath train shard 0 (row groups), MetaMathQA-395K (GSM8K/MATH *train* augmentations).
Decontamination: drop any document sharing a 13-word-gram with any eval item text (MMLU-Pro test+validation
question+options, ARC-C, GSM8K test question+answer, HumanEval+ prompt+solution, MBPP+ prompt+code+tests,
IFEval prompts, ppl/haystack docs), and any code file containing a HumanEval/MBPP entry-point definition.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EV = ROOT / "data/evals/datasets"
OUT = ROOT / "data/qad"
NG = 13
WORD = re.compile(r"\w+")


def grams(text: str, n: int = NG):
    w = WORD.findall(text.lower())
    return {hash(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}


def eval_grams():
    g = set()
    rd = lambda n: [json.loads(l) for l in open(EV / f"{n}.jsonl")]  # noqa: E731
    for r in rd("mmlu_pro_test") + rd("mmlu_pro_validation"):
        g |= grams(r["question"] + " " + " ".join(r["options"]))
        g |= grams(r["question"])
    for r in rd("arc_challenge_test"):
        g |= grams(r["question"] + " " + " ".join(r["choices"]))
    for r in rd("gsm8k_test"):
        g |= grams(r["question"])
        g |= grams(r.get("answer_full", "") or "")
    for r in rd("humanevalplus"):
        g |= grams(r["prompt"]) | grams(r.get("canonical_solution", "") or "")
    for r in rd("mbppplus"):
        g |= grams(r["prompt"] + " " + " ".join(r["test_list"])) | grams(r["code"])
    for r in rd("ifeval"):
        g |= grams(r["prompt"])
    for n in ("ppl_fineweb_edu", "haystack_fineweb_edu", "ppl_code"):
        for r in rd(n):
            g |= grams(r["text"])
    sigs = {f"def {r['entry_point']}(" for r in rd("humanevalplus") + rd("mbppplus")}
    return g, sigs


def hf_rowgroups(path, rgs, cols=("text",)):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    with fs.open(path) as f:
        pf = pq.ParquetFile(f)
        for rg in rgs:
            if rg < pf.metadata.num_row_groups:
                yield from pf.read_row_group(rg, columns=list(cols)).column("text").to_pylist()


def fineweb():
    for shard in (1, 2, 3, 4, 5):
        rgs = [(shard * 37 + 53 * k) % 729 for k in range(4)]
        yield from hf_rowgroups(f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{shard:03d}_00000.parquet", rgs)


def dclm():
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    base = ("datasets/mlfoundations/dclm-baseline-1.0-parquet/filtered/OH_eli5_vs_rw_v2_bigram_200k_train/"
            "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/global-shard_03_of_10")
    d = fs.ls(base)[0]["name"]
    files = [x["name"] for x in fs.ls(d) if x["name"].endswith(".parquet")]
    yield from hf_rowgroups(files[0], range(0, 64))


def code():
    with gzip.open(ROOT / "data/calib/codeparrot/file-000000000001.json.gz", "rt") as f:
        for i, line in enumerate(f):
            if i < 60_000:  # first 40k files were the GPTQ calibration set; skip past them
                continue
            c = json.loads(line)["content"]
            if len(c) <= 60_000:
                yield c


def owm():
    yield from hf_rowgroups("datasets/open-web-math/open-web-math/data/train-00000-of-00114-5a023365406cb9c4.parquet",
                            range(10, 56))


def metamath():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("meta-math/MetaMathQA", "MetaMathQA-395K.json", repo_type="dataset")
    rows = json.load(open(p))
    random.Random(0).shuffle(rows)
    for r in rows:
        yield f"Question: {r['query'].strip()}\nAnswer: {r['response'].strip()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=32e6)
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--val", type=int, default=128)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models/hf/Qwen3.5-4B-Base")
    eos = tok.eos_token_id
    t0 = time.time()
    eg, sigs = eval_grams()
    print(f"eval 13-grams: {len(eg)}  ({time.time() - t0:.0f}s)", flush=True)
    mix = {"fineweb_edu": (fineweb, 0.45), "dclm": (dclm, 0.10), "code": (code, 0.25), "owm": (owm, 0.12),
           "metamath": (metamath, 0.08)}
    total = int(a.tokens) + a.val * a.len
    seqs, stats = [], {}
    for si, (name, (gen, frac)) in enumerate(mix.items()):
        need = int(total * frac) // a.len
        buf, out, n_doc, n_drop = [], [], 0, 0
        for t in gen():
            n_doc += 1
            if not t or (name == "code" and any(s in t for s in sigs)) or (grams(t) & eg):
                n_drop += 1
                continue
            buf += tok(t).input_ids + [eos]
            while len(buf) >= a.len and len(out) < need:
                out.append(buf[:a.len])
                buf = buf[a.len:]
            if len(out) >= need:
                break
        stats[name] = dict(seqs=len(out), docs=n_doc, dropped_contaminated=n_drop, need=need)
        print(name, stats[name], f"{time.time() - t0:.0f}s", flush=True)
        seqs += [(x, si) for x in out]
    random.Random(0).shuffle(seqs)
    ids = torch.tensor([x for x, _ in seqs], dtype=torch.int32)
    src = torch.tensor([s for _, s in seqs], dtype=torch.int8)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(sources=list(mix), stats=stats, len=a.len, ngram=NG)
    torch.save(dict(ids=ids[a.val:], src=src[a.val:], meta=meta), OUT / "pool.pt")
    torch.save(dict(ids=ids[:a.val], src=src[:a.val], meta=meta), OUT / "val.pt")
    print(f"pool {tuple(ids[a.val:].shape)}  val {tuple(ids[:a.val].shape)}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
