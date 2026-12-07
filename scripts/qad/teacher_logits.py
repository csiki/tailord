"""Offline sparse teacher logits for QAD: top-64 log-probs per position, packed uint32 (oops.qad.kd).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/qad/teacher_logits.py \
        --teacher models/hf/Qwen3.5-4B-Base --name t4b --n 15623 --budget-min 44

Resumable and time-bounded: holds oops.bench.gpu_lock for at most --budget-min minutes, then saves progress
(data/qad/tl_<name>.json) and exits; re-run to continue. Val set first, then pool[0:n].
The teacher's tokenizer must be byte-identical to the student's (checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "data/qad"
STUDENT = ROOT / "models/hf/Qwen3.5-4B-Base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=15623)
    ap.add_argument("--pool", default="pool")
    ap.add_argument("--start", type=int, default=0, help="first pool sequence (earlier ones are left empty)")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--budget-min", type=float, default=44)
    ap.add_argument("--embed-cpu", action="store_true", help="keep the input embedding on the CPU (saves VRAM)")
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    th = hashlib.sha256((Path(a.teacher) / "tokenizer.json").read_bytes()).hexdigest()
    sh = hashlib.sha256((STUDENT / "tokenizer.json").read_bytes()).hexdigest()
    assert th == sh, f"tokenizer differs: {th} vs {sh}"
    import numpy as np
    import torch

    from oops.bench.gpu_lock import gpu_lock
    from oops.qad.kd import open_store, teacher_topk

    pool = torch.load(D / f"{a.pool}.pt")["ids"][: a.n]
    val = torch.load(D / "val.pt")["ids"]
    L = pool.shape[1]
    prog_p = D / f"tl_{a.name}.json"
    prog = json.loads(prog_p.read_text()) if prog_p.exists() else dict(val_done=0, done=a.start, start=a.start, n=a.n, k=a.k, teacher=str(a.teacher),
                                                                        tok_s=[], tokenizer_sha256=th)
    paths = {"val": D / f"tl_{a.name}_val.npy", "pool": D / f"tl_{a.name}.npy"}
    for key, ids in (("val", val), ("pool", pool)):
        if not paths[key].exists():
            open_store(paths[key], len(ids), L, a.k, "w+").flush()
    if prog["done"] >= a.n and prog["val_done"] >= len(val):
        print("complete", prog)
        return
    t_start = time.time()
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        t_lock = time.time()
        from transformers import AutoModelForCausalLM
        torch.backends.cuda.matmul.allow_tf32 = False
        m = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16,
                                                 device_map="cpu" if a.embed_cpu else "cuda")
        if a.embed_cpu:
            emb = m.model.embed_tokens
            m.model.embed_tokens = None
            m.to("cuda")
            m.model.embed_tokens = emb
        m.eval()
        head = m.get_output_embeddings().weight
        print(f"loaded {a.teacher} in {time.time() - t_lock:.0f}s, mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
        budget = a.budget_min * 60 - (time.time() - t_lock) - 60
        t0 = time.time()
        for key, ids, field in (("val", val, "val_done"), ("pool", pool, "done")):
            store = open_store(paths[key], len(ids), L, a.k, "r+")
            while prog[field] < len(ids) and time.time() - t0 < budget:
                i0 = prog[field]
                x = ids[i0:i0 + a.bs].long()
                tb = time.time()
                with torch.inference_mode():
                    if a.embed_cpu:
                        e = m.model.embed_tokens(x).cuda()
                        h = m.model(inputs_embeds=e, use_cache=False).last_hidden_state
                    else:
                        h = m.model(input_ids=x.cuda(), use_cache=False).last_hidden_state
                    pk = teacher_topk(h.reshape(-1, h.shape[-1]), head, a.k).view(len(x), L, a.k)
                store[i0:i0 + len(x)] = pk.cpu().numpy().astype(np.uint32)
                torch.cuda.synchronize()
                prog[field] = i0 + len(x)
                rate = len(x) * L / (time.time() - tb)
                if prog[field] % (a.bs * 25) == 0 or prog[field] == len(ids):
                    store.flush()
                    prog["tok_s"] = prog["tok_s"][-50:] + [round(rate)]
                    prog_p.write_text(json.dumps(prog))
                    print(f"{key} {prog[field]}/{len(ids)} {rate:.0f} tok/s  elapsed {time.time() - t0:.0f}s", flush=True)
            store.flush()
            del store
        prog_p.write_text(json.dumps(prog))
    print(f"chunk done: {prog['val_done']} val, {prog['done']}/{a.n} pool; wall {time.time() - t_start:.0f}s (lock {time.time() - t_lock:.0f}s)")
    sys.exit(0 if prog["done"] >= a.n and prog["val_done"] >= len(val) else 3)


if __name__ == "__main__":
    main()
