"""Ranked draft vocabulary for the reduced MTP draft head (FastModel(draft_rank=...)).

Counts token ids over our own KD / calibration text (data/qad/pool.pt: FineWeb-Edu, DCLM, code, OpenWebMath,
MetaMath; optionally extra text files tokenized with the model's tokenizer), ranks them by frequency and writes one
id per line (most frequent first). The drafter uses the top N (default 16384) plus slots for ids seen in the current
context; verification always uses the full vocabulary, so the ranking only affects acceptance, never the output.
(Idea from feveromo/recipes-qwen3.8-27b-5070ti `build-draft-vocab.py`; this is our own implementation on our data.)

    CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/build_draft_vocab.py                # -> data/tuning/draft_vocab_qwen35.txt
    .venv/bin/python scripts/build_draft_vocab.py --text extra1.txt,extra2.jsonl --out ...
CPU only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/qad/pool.pt")
    ap.add_argument("--heldout", type=Path, default=ROOT / "data/qad/val.pt")
    ap.add_argument("--text", default="", help="comma list of .txt / .jsonl ('text' field) files to add")
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "models/hf/Qwen3.5-4B-Base")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--out", type=Path, default=ROOT / "data/tuning/draft_vocab_qwen35.txt")
    a = ap.parse_args()
    import numpy as np
    import torch

    counts = np.zeros(a.vocab, dtype=np.int64)
    pool = torch.load(a.pool)
    ids = pool["ids"].numpy().reshape(-1)
    counts += np.bincount(ids[(ids >= 0) & (ids < a.vocab)], minlength=a.vocab)
    n_pool = int(ids.size)
    n_text = 0
    if a.text:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        for f in a.text.split(","):
            p = Path(f)
            lines = p.read_text().splitlines() if p.suffix == ".jsonl" else [p.read_text()]
            for ln in lines:
                t = json.loads(ln)["text"] if p.suffix == ".jsonl" else ln
                x = np.asarray(tok(t).input_ids)
                counts += np.bincount(x, minlength=a.vocab)
                n_text += x.size
    order = np.lexsort((np.arange(a.vocab), -counts))  # frequency desc, id asc
    ranked = [int(t) for t in order if counts[t] > 0]
    cov = {}
    if a.heldout.exists():
        v = torch.load(a.heldout)["ids"].numpy().reshape(-1)
        rank = np.full(a.vocab, a.vocab, dtype=np.int64)
        rank[np.asarray(ranked)] = np.arange(len(ranked))
        rv = rank[v]
        for n in (4096, 8192, 16384, 24576, 32768, 65536, 98304):
            cov[n] = float((rv < n).mean())
        cov["prefix<98304"] = float((v < 98304).mean())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    hdr = [f"# ranked draft vocabulary (scripts/build_draft_vocab.py): {len(ranked)} ids seen in {n_pool} pool + "
           f"{n_text} text tokens of {a.pool.name}",
           "# held-out coverage (data/qad/val.pt): " + json.dumps(cov)]
    a.out.write_text("\n".join(hdr + [str(t) for t in ranked]) + "\n")
    print("\n".join(hdr))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
