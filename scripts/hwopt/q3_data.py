"""Fixed training mixture for the retrofit healing runs (plan/QUALITY_V3.md §5): every run of every parent sees the
same sequences in the same order (common random numbers: run-to-run differences are not data noise).

  fineweb-edu sample-10BT 55 % | finemath-4plus 15 % | codeparrot-clean (train split) 20 % | smoltalk (chat template) 10 %
  -> data/hwopt/q3/data/train.bin  uint32 [N, 2049] (Qwen3.5 tokenizer, EOS between documents, packed)
     data/hwopt/q3/data/train_domain.npy  uint8 [N]  (0 prose, 1 math, 2 code, 3 chat)
     data/hwopt/q3/data/val_<domain>.bin  uint32 [n, 2049] (documents never in train), meta.json
Contamination guard: fineweb-edu documents of our eval sets (ppl_fineweb_edu, haystack) are skipped; codeparrot uses
its train split (the eval uses the valid split). Whatever contamination remains is identical for a run and its control.

    .venv/bin/python scripts/hwopt/q3_data.py --tokens 220e6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/hwopt/q3/data"
SEQ = 2049
SOURCES = [  # name, hf id, config, text fn, share
    ("prose", "HuggingFaceFW/fineweb-edu", "sample-10BT", None, 0.55),
    ("math", "HuggingFaceTB/finemath", "finemath-4plus", None, 0.15),
    ("code", "codeparrot/codeparrot-clean", None, None, 0.20),
    ("chat", "HuggingFaceTB/smoltalk", "all", None, 0.10),
]


def texts(name, hf, cfg, tok, skip_ids):
    from datasets import load_dataset
    ds = load_dataset(hf, cfg, split="train", streaming=True)
    for x in ds:
        if name == "prose":
            if x.get("id") in skip_ids:
                continue
            yield x["text"]
        elif name == "math":
            yield x["text"]
        elif name == "code":
            yield x["content"]
        else:
            yield tok.apply_chat_template(x["messages"], tokenize=False)


def pack(gen, tok, n_tokens, batch=256):
    """Tokenise documents (EOS appended) into a flat stream until n_tokens."""
    eos = tok.eos_token_id
    buf, have, docs = [], 0, []
    for t in gen:
        docs.append(t)
        if len(docs) == batch:
            for ids in tok(docs, add_special_tokens=False).input_ids:
                buf.append(np.asarray(ids + [eos], np.uint32))
                have += len(ids) + 1
            docs = []
            if have >= n_tokens:
                break
    flat = np.concatenate(buf)[:n_tokens]
    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=220e6)
    ap.add_argument("--val", type=float, default=1e6, help="validation tokens per domain")
    ap.add_argument("--tokenizer", default=str(ROOT / "models/hf/Qwen3.5-0.8B-Base"))
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    OUT.mkdir(parents=True, exist_ok=True)
    skip = set()
    for f in ("ppl_fineweb_edu.jsonl", "haystack_fineweb_edu.jsonl"):
        p = ROOT / "data/evals/datasets" / f
        if p.exists():
            for l in p.read_text().splitlines():
                skip.add(json.loads(l).get("id"))
    seqs, doms, meta = [], [], dict(sources={}, seq=SEQ, created=time.strftime("%F %T"))
    for di, (name, hf, cfg, _, share) in enumerate(SOURCES):
        n_train = int(a.tokens * share)
        t0 = time.time()
        flat = pack(texts(name, hf, cfg, tok, skip), tok, int(a.val) + n_train)
        val, tr = flat[: int(a.val)], flat[int(a.val):]           # first documents = validation, never trained on
        nv, nt = len(val) // SEQ, len(tr) // SEQ
        val[: nv * SEQ].reshape(nv, SEQ).tofile(OUT / f"val_{name}.bin")
        seqs.append(tr[: nt * SEQ].reshape(nt, SEQ))
        doms.append(np.full(nt, di, np.uint8))
        meta["sources"][name] = dict(hf=hf, config=cfg, share=share, train_seqs=nt, val_seqs=nv, s=round(time.time() - t0))
        print(name, meta["sources"][name], flush=True)
    S = np.concatenate(seqs)
    D = np.concatenate(doms)
    perm = np.random.default_rng(1122).permutation(len(S))       # one fixed order for every run
    S[perm].tofile(OUT / "train.bin")
    np.save(OUT / "train_domain.npy", D[perm])
    meta.update(train_seqs=int(len(S)), train_tokens=int(len(S) * (SEQ - 1)))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    sys.exit(main())
