"""Long-horizon extension of the fixed healing mixture (q3_data.py): data/hwopt/q3/data_long/
    train.bin = the original 220M-token train.bin (same rows, same order: a long run matches wave 1 exactly for its
                first 220M tokens and can reuse the teacher cache there)
              + fresh documents from the same four streams (continuing after the ones q3_data.py consumed), same
                shares, permuted among themselves
    val_*.bin / meta.json: the originals (validation identical across all runs).

    .venv/bin/python scripts/hwopt/q3_data_long.py --tokens 2.05e9
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q3_data as Q  # noqa: E402

SRC = Q.OUT
OUT = Q.OUT.parent / "data_long"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=2.05e9, help="total train tokens incl. the original 220M")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Q.ROOT / "models/hf/Qwen3.5-0.8B-Base"))
    meta = json.loads((SRC / "meta.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    skip = set()
    for f in ("ppl_fineweb_edu.jsonl", "haystack_fineweb_edu.jsonl"):
        p = Q.ROOT / "data/evals/datasets" / f
        if p.exists():
            for l in p.read_text().splitlines():
                skip.add(json.loads(l).get("id"))
    n_ext = a.tokens - meta["train_tokens"]
    seqs, doms = [], []
    for di, (name, hf, cfg, _, share) in enumerate(Q.SOURCES):
        used = (meta["sources"][name]["val_seqs"] + meta["sources"][name]["train_seqs"] + 2) * Q.SEQ   # tokens consumed
        flat = Q.pack(Q.texts(name, hf, cfg, tok, skip), tok, int(used + n_ext * share))
        ext = flat[used:]
        n = len(ext) // Q.SEQ
        seqs.append(ext[: n * Q.SEQ].reshape(n, Q.SEQ))
        doms.append(np.full(n, di, np.uint8))
        print(name, n, "new sequences", flush=True)
    S = np.concatenate(seqs)
    D = np.concatenate(doms)
    perm = np.random.default_rng(2233).permutation(len(S))
    with open(OUT / "train.bin.tmp", "wb") as f:
        with open(SRC / "train.bin", "rb") as g:
            shutil.copyfileobj(g, f, 1 << 26)
        S[perm].tofile(f)
    (OUT / "train.bin.tmp").rename(OUT / "train.bin")
    np.save(OUT / "train_domain.npy", np.concatenate([np.load(SRC / "train_domain.npy"), D[perm]]))
    for v in SRC.glob("val_*.bin"):
        shutil.copy(v, OUT / v.name)
    m = dict(meta, long=dict(base_train_seqs=meta["train_seqs"], ext_seqs=int(len(S))),
             train_seqs=int(meta["train_seqs"] + len(S)), train_tokens=int((meta["train_seqs"] + len(S)) * (Q.SEQ - 1)))
    (OUT / "meta.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m["long"]), m["train_tokens"])


if __name__ == "__main__":
    main()
