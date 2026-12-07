"""Build the PTQ calibration set (CPU only): N sequences x L tokens, FineWeb-Edu + Python code, eval data excluded.

    .venv/bin/python scripts/quant/make_calib.py            # -> data/calib/calib_256x2048.pt

Sources (all disjoint from the frozen inner-eval data, data/evals/datasets/manifest.json):
  * FineWeb-Edu sample/10BT/000_00000.parquet row groups 0-2 (evals use shard 013 only); doc ids present in
    ppl_fineweb_edu.jsonl / haystack_fineweb_edu.jsonl are dropped anyway.
  * codeparrot/codeparrot-clean file-000000000001.json.gz (train split; the eval ppl_code is codeparrot-clean-valid);
    files whose repo/path id or content hash occurs in ppl_code.jsonl are dropped, as is anything containing a
    HumanEval entry-point signature.
Documents are joined with EOS and cut into L-token windows; sequences are shuffled (seed 0).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "data/evals/datasets"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--code-frac", type=float, default=0.375)
    ap.add_argument("--skip", type=float, default=0, help="drop the first skip*n sequences of each source (held-out val set)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/calib/calib_256x2048.pt")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models/hf/Qwen3.5-4B-Base")
    eos = tok.eos_token_id
    excl_ids, excl_hash = set(), set()
    for fn in ("ppl_fineweb_edu.jsonl", "haystack_fineweb_edu.jsonl", "ppl_code.jsonl"):
        for line in open(EV / fn):
            r = json.loads(line)
            excl_ids.add(r["id"])
            excl_hash.add(hashlib.sha1(r["text"].encode()).hexdigest())
    he_sigs = [f"def {json.loads(l)['entry_point']}(" for l in open(EV / "humanevalplus.jsonl")]

    def pack(texts, n):
        buf, out = [], []
        for t in texts:
            buf += tok(t).input_ids + [eos]
            while len(buf) >= a.len:
                out.append(buf[:a.len])
                buf = buf[a.len:]
                if len(out) == n:
                    return out
        raise RuntimeError(f"not enough text for {n} sequences")

    n_code = round(a.n * a.code_frac)
    fw = pd.read_parquet(ROOT / "data/calib/fineweb_edu_000_rg0-2.parquet")
    fw = fw[~fw.id.isin(excl_ids)]
    fw = fw[~fw.text.map(lambda t: hashlib.sha1(t.encode()).hexdigest() in excl_hash)]
    k_fw, k_code = int(a.skip * (a.n - n_code)), int(a.skip * n_code)
    fw_seqs = pack(fw.text.tolist(), a.n - n_code + k_fw)[k_fw:]
    code = []
    with gzip.open(ROOT / "data/calib/codeparrot/file-000000000001.json.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            c = r["content"]
            if f"{r['repo_name']}/{r['path']}" in excl_ids or hashlib.sha1(c.encode()).hexdigest() in excl_hash:
                continue
            if any(s in c for s in he_sigs) or len(c) > 60_000:
                continue
            code.append(c)
            if len(code) >= 40_000:
                break
    code_seqs = pack(code, n_code + k_code)[k_code:]
    seqs = [(x, 0) for x in fw_seqs] + [(x, 1) for x in code_seqs]
    random.Random(0).shuffle(seqs)
    ids = torch.tensor([x for x, _ in seqs], dtype=torch.int32)
    is_code = torch.tensor([c for _, c in seqs], dtype=torch.bool)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ids=ids, is_code=is_code, n_fineweb=len(fw_seqs), n_code=len(code_seqs)), a.out)
    print(f"wrote {a.out}: {tuple(ids.shape)} ({len(fw_seqs)} FineWeb-Edu + {len(code_seqs)} code)")


if __name__ == "__main__":
    main()
