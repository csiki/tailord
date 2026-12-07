"""35B QAD teacher store: bf16 parent (Qwen3.6-35B-A3B, experts streamed from host RAM, oops.model.parent_backend)
top-64 log-probs per position, packed uint32 (oops.qad.kd), same layout as scripts/qad/teacher_logits.py.

    CUDA_VISIBLE_DEVICES=<A6000 uuid> OOPS_GPU_SHARE=1 .venv/bin/python scripts/qad/teacher_logits_35b.py \
        --pool poolM --name t35M --budget-min 120

Stores data/qad/tl_<name>.npy [n, 2048, 64] (pool rows 0..n-1) and tl_<name>_val.npy (data/qad/val.pt).
Resumable and time-bounded (progress in data/qad/tl_<name>.json; exit 3 = more to do). The 4B pools are reused:
the 35B tokenizer has the same vocab and merges as the 4B one (checked below).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "data/qad"
PARENT = ROOT / "models/hf/Qwen3.6-35B-A3B"


def check_tokenizer():
    a = json.loads((ROOT / "models/hf/Qwen3.5-4B-Base/tokenizer.json").read_text())
    b = json.loads((PARENT / "tokenizer.json").read_text())
    assert a["model"]["vocab"] == b["model"]["vocab"] and a["model"]["merges"] == b["model"]["merges"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--pool", default="poolM")
    ap.add_argument("--n", type=int, default=0, help="pool rows (0 = all)")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--no-val", action="store_true")
    a = ap.parse_args()
    check_tokenizer()
    import numpy as np
    import torch

    from oops.model import fast_moe  # noqa: F401  (registers ops)
    from oops.model import parent_backend as PB
    from oops.model import registry as R
    from oops.qad.kd import open_store, teacher_topk

    pool = torch.load(D / f"{a.pool}.pt")["ids"]
    pool = pool[: a.n] if a.n else pool
    val = torch.load(D / "val.pt")["ids"][:0 if a.no_val else None]
    L = pool.shape[1]
    prog_p = D / f"tl_{a.name}.json"
    prog = json.loads(prog_p.read_text()) if prog_p.exists() else dict(val_done=0, done=0, n=len(pool), k=a.k,
                                                                        pool=a.pool, teacher=str(PARENT), tok_s=[])
    paths = {"val": D / f"tl_{a.name}_val.npy", "pool": D / f"tl_{a.name}.npy"}
    for key, ids in (("val", val), ("pool", pool)):
        if len(ids) and not paths[key].exists():
            open_store(paths[key], len(ids), L, a.k, "w+").flush()
    if prog["done"] >= len(pool) and prog["val_done"] >= len(val):
        print("complete", prog)
        return
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    m = PB.load_offloaded(PARENT)
    PB.STREAM_MIN[0] = 2048
    print(f"parent loaded in {time.time() - t0:.0f}s, mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    budget = a.budget_min * 60 - (time.time() - t0) - 60
    t1 = time.time()
    for key, ids, fld in (("val", val, "val_done"), ("pool", pool, "done")):
        if not len(ids):
            continue
        store = open_store(paths[key], len(ids), L, a.k, "r+")
        while prog[fld] < len(ids) and time.time() - t1 < budget:
            i0 = prog[fld]
            x = ids[i0:i0 + a.bs].long().cuda()
            tb = time.time()
            with torch.inference_mode(), R.use(moe="offload"):
                st = m.new_state(len(x), L, mtp=False)
                out = m(x, st, logits="none")
                h = out.hidden if m.cfg.mtp_hidden == "normed" else m.norm(out.hidden)
                pk = teacher_topk(h.reshape(-1, h.shape[-1]), m.lm_head, a.k).view(len(x), L, a.k)
                del st, out, h
            store[i0:i0 + len(x)] = pk.cpu().numpy().astype(np.uint32)
            prog[fld] = i0 + len(x)
            rate = len(x) * L / (time.time() - tb)
            store.flush()
            prog["tok_s"] = prog["tok_s"][-50:] + [round(rate)]
            prog_p.write_text(json.dumps(prog))
            print(f"{key} {prog[fld]}/{len(ids)} {rate:.0f} tok/s  elapsed {time.time() - t1:.0f}s", flush=True)
        del store
    prog_p.write_text(json.dumps(prog))
    done = prog["done"] >= len(pool) and prog["val_done"] >= len(val)
    print(f"chunk done: {prog['val_done']} val, {prog['done']}/{len(pool)} pool, wall {time.time() - t0:.0f}s")
    sys.exit(0 if done else 3)


if __name__ == "__main__":
    main()
