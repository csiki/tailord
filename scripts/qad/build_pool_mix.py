"""Task-balanced QAD pool "poolM" (CPU only). Rows 0..n_new-1 are NEW sequences (need teacher logits); the rest are
reused rows of data/qad/pool.pt (>= --reuse-from, i.e. not seen by run sw_s3) whose 4B-teacher logits are copied.

New segments (all 13-gram-deduplicated against every eval set, as build_data.py):
  gsm8k_train  GSM8K *train* split in the eval's "Q: ...\nA: ... The answer is N." style (test split excluded)
  retrieval    2048-token FineWeb-Edu (training shards) haystacks with key-value records / alias chains. The templates,
               key vocabulary and value formats differ from the eval's (no "special magic number", no "VAR" chains).
  instruction  databricks-dolly-15k as "### Instruction / ### Response" text
Reused: web (FineWeb-Edu + DCLM), code, math (OpenWebMath + MetaMathQA) rows of pool.pt.

    .venv/bin/python scripts/qad/build_pool_mix.py   # -> data/qad/poolM.pt, tl_t4bM.npy (+ _val, json)
"""
from __future__ import annotations

import json
import random
import shutil
import string
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/qad"))
from build_data import eval_grams, grams  # noqa: E402

D = ROOT / "data/qad"
L = 2048
N_NEW = dict(gsm8k_train=300, retrieval=400, instruction=300)
N_REUSE = {0: 650, 1: 250, 2: 700, 3: 280, 4: 220}  # src id -> rows (fineweb, dclm, code, owm, metamath)
SRC_NEW = {"gsm8k_train": 5, "retrieval": 6, "instruction": 7}

_W1 = "amber cobalt indigo saffron teal umber ochre jade coral maroon slate ivory".split()
_W2 = "otter heron lynx badger marten ibis gecko tapir okapi puffin vole wren".split()


def gsm8k_train():
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset",
                                         revision="740312add88f781978c0658806c59bc2815b9866"))
    rows = list(df.itertuples())
    random.Random(1).shuffle(rows)
    for r in rows:
        sol, ans = r.answer.split("####")
        sol = "\n".join(l for l in sol.strip().splitlines())
        sol = __import__("re").sub(r"<<[^>]*>>", "", sol)
        yield f"Q: {r.question.strip()}\nA: {sol.strip()} The answer is {ans.strip()}.\n\n"


def instruction():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset",
                        revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a")
    rows = [json.loads(l) for l in open(p)]
    random.Random(2).shuffle(rows)
    for r in rows:
        ctx = f"\n\n### Context:\n{r['context'].strip()}" if r["context"].strip() else ""
        yield f"### Instruction:\n{r['instruction'].strip()}{ctx}\n\n### Response:\n{r['response'].strip()}\n\n"


def retrieval_seqs(tok, n, hay_texts, rng):
    out = []
    eos = tok.eos_token_id
    hi = 0
    while len(out) < n:
        kind = rng.random()
        if kind < 0.6:  # key-value records, query one
            keys = set()
            while len(keys) < rng.randint(2, 6):
                keys.add(f"{rng.choice(_W1)} {rng.choice(_W2)}")
            keys = list(keys)
            vals = ["".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(6)) for _ in keys]
            facts = [f"[record] The access code assigned to the {k} is {v}." for k, v in zip(keys, vals)]
            j = rng.randrange(len(keys))
            q = f"\n\nQuestion: According to the records above, what is the access code assigned to the {keys[j]}?\nAnswer: {vals[j]}"
        else:  # alias chain
            names = rng.sample([a + b for a in _W1 for b in ("-1", "-2", "-3", "-4")], 5)
            city = rng.choice(["Utrecht", "Gdansk", "Arequipa", "Kumasi", "Hobart", "Tromso", "Matsue", "Sfax"])
            facts = [f"[note] {names[0]} is stationed in {city}."] + \
                    [f"[note] {names[h + 1]} is stationed wherever {names[h]} is stationed." for h in range(4)]
            q = f"\n\nQuestion: Following the notes above, where is {names[-1]} stationed?\nAnswer: {city}"
        qt = tok(q).input_ids
        budget = L - len(qt) - 24 * len(facts) - 8
        hay = []
        while len(hay) < budget:
            hay += tok(hay_texts[hi % len(hay_texts)]).input_ids + [eos]
            hi += 1
        hay = tok.decode(hay[:budget])
        cuts = sorted(rng.sample(range(len(hay)), len(facts)))
        if kind >= 0.6:
            pass  # chain order kept by sorted cut positions
        else:
            rng.shuffle(facts)
        txt, last = "", 0
        for c, f in zip(cuts, facts):
            txt += hay[last:c] + " " + f + " "
            last = c
        txt += hay[last:] + q
        ids = (tok(txt).input_ids + [eos])[-L:]
        if len(ids) < L:
            ids = [eos] * (L - len(ids)) + ids
        out.append(ids)
    return out


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / "models/hf/Qwen3.5-4B-Base")
    eos = tok.eos_token_id
    eg, _ = eval_grams()
    P = torch.load(D / "pool.pt")
    ids, src = P["ids"], P["src"]
    rng = random.Random(7)
    new, tags, stats = [], [], {}
    for name, gen in (("gsm8k_train", gsm8k_train), ("instruction", instruction)):
        buf, out, drop = [], [], 0
        for t in gen():
            if grams(t) & eg:
                drop += 1
                continue
            buf += tok(t).input_ids
            while len(buf) >= L and len(out) < N_NEW[name]:
                out.append(buf[:L])
                buf = buf[L:]
            if len(out) >= N_NEW[name]:
                break
        stats[name] = dict(seqs=len(out), dropped_contaminated=drop)
        new += out
        tags += [SRC_NEW[name]] * len(out)
    # retrieval haystacks: FineWeb-Edu training rows of pool.pt that are NOT reused below (rows >= 6400)
    hay_texts = [tok.decode(ids[i].tolist()) for i in range(6400, 6400 + 900) if int(src[i]) == 0]
    r = retrieval_seqs(tok, N_NEW["retrieval"], hay_texts, rng)
    r = [x for x in r if not (grams(tok.decode(x)) & eg)]
    stats["retrieval"] = dict(seqs=len(r))
    new += r
    tags += [SRC_NEW["retrieval"]] * len(r)
    reuse = []
    for s, n in N_REUSE.items():
        rows = [i for i in range(400, 3906) if int(src[i]) == s][:n]
        assert len(rows) == n, (s, len(rows))
        reuse += rows
    rng.shuffle(reuse)
    n_new = len(new)
    allids = torch.cat([torch.tensor(new, dtype=torch.int32), ids[reuse]])
    alltags = torch.tensor(tags + [int(src[i]) for i in reuse], dtype=torch.int8)
    meta = dict(stats=stats, n_new=n_new, reuse_rows=reuse, src_names={0: "fineweb_edu", 1: "dclm", 2: "code", 3: "owm",
                4: "metamath", 5: "gsm8k_train", 6: "retrieval", 7: "instruction"})
    torch.save(dict(ids=allids, src=alltags, meta=meta), D / "poolM.pt")
    old = np.load(D / "tl_t4b.npy", mmap_mode="r")
    st = np.lib.format.open_memmap(D / "tl_t4bM.npy", mode="w+", dtype=np.uint32, shape=(len(allids), L, old.shape[2]))
    for j, i in enumerate(reuse):
        st[n_new + j] = old[i]
    st.flush()
    shutil.copyfile(D / "tl_t4b_val.npy", D / "tl_t4bM_val.npy")
    prog = json.loads((D / "tl_t4b.json").read_text())
    prog.update(done=0, start=0, n=len(allids), val_done=128, tok_s=[], note=f"rows >= {n_new} copied from tl_t4b.npy")
    (D / "tl_t4bM.json").write_text(json.dumps(prog))
    print(stats, "new", n_new, "reused", len(reuse), "total", tuple(allids.shape))


if __name__ == "__main__":
    main()
