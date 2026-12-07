"""Teacher cache for the retrofit DoE: the KD teacher is the unmodified parent for every run of a wave, so its
predictions over the fixed training mixture are computed once per parent instead of once per run (the online teacher
is ~37 % of a 0.8B training step on the 3090 Ti).

Per position we store an unbiased sparse estimate of the teacher distribution p (sparse logit sampling, cf.
Anshumann et al. 2025, "Sparse Logit Sampling: Accelerating Knowledge Distillation in LLMs"; plain top-k caching is
biased and the 0.8B teacher leaves 11 % of the prose mass outside its top-64):
    top-K ids + exact log-probs                              (K = 16)
    M ids sampled from the tail (p restricted to non-top-K)  (M = 24) + their log-probs, each weighted p_tail / M
so E[p_hat] = p exactly and the KD gradient (q - p_hat) equals the full-vocabulary KD gradient in expectation; the
KL estimate  sum_i p_hat_i (log p_i - log q_i)  is unbiased as well. Samples are seeded by row index (deterministic, and
identical across runs = common random numbers for the paired DoE comparisons).

Layout data/hwopt/q3/teacher/<parent>/: ids.u32 [rows, S, K+M], lp.f16 [rows, S, K+M], done.u8 [rows], meta.json.
Rows are filled on demand (ensure()), so q3_run caches exactly the rows a run will read, in order of need.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/hwopt/q3_teacher_cache.py --parent models/hf/Qwen3.5-0.8B-Base --tokens 50e6 --data-seed 0 7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/hwopt/q3/data"
CACHE = ROOT / "data/hwopt/q3/teacher"
K, M = 16, 24


def cache_dir(parent):
    return CACHE / Path(parent).name


def rows_needed(n_rows, tokens, seq, data_seed=0, data_offset=0):
    n = int(np.ceil(tokens / seq)) + 64                      # + slack for the last optimizer step
    if data_seed:
        order = np.random.default_rng(data_seed).permutation(n_rows)
        return order[data_offset:data_offset + n]
    return np.arange(data_offset, min(n_rows, data_offset + n))


class Cache:
    """Read side (trainer). mode 'r' never writes; rows not done -> caller uses the live teacher."""

    def __init__(self, parent, mode="r"):
        d = cache_dir(parent)
        self.ok = (d / "meta.json").exists()
        if not self.ok and mode == "r":
            return
        meta = json.loads((DATA / "meta.json").read_text())
        self.S = meta["seq"]                                     # stored row length (seq + 1)
        self.P = self.S - 1                                       # predicted positions per row
        self.rows = int(np.memmap(DATA / "train.bin", dtype=np.uint32, mode="r").shape[0] // self.S)
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "meta.json").exists():
            for f, dt in (("ids.u32", np.uint32), ("lp.f16", np.float16)):
                np.memmap(d / f, dtype=dt, mode="w+", shape=(self.rows, self.P, K + M)).flush()
            np.memmap(d / "done.u8", dtype=np.uint8, mode="w+", shape=(self.rows,)).flush()
            (d / "meta.json").write_text(json.dumps(dict(parent=str(parent), K=K, M=M, seq=self.S, rows=self.rows,
                                                         train_bin_bytes=os.path.getsize(DATA / "train.bin"))))
        mm = "r+" if mode == "w" else "r"
        self.ids = np.memmap(d / "ids.u32", dtype=np.uint32, mode=mm, shape=(self.rows, self.P, K + M))
        self.lp = np.memmap(d / "lp.f16", dtype=np.float16, mode=mm, shape=(self.rows, self.P, K + M))
        self.done = np.memmap(d / "done.u8", dtype=np.uint8, mode=mm, shape=(self.rows,))
        self.ok = True

    def has(self, rows):
        r = np.asarray(rows)
        return self.ok and bool(r.max() < self.rows) and bool(np.all(self.done[r]))   # rows past the cached train.bin: live

    def get(self, rows, n_tok):
        """-> ids [B, n_tok, K+M] int64, lp [B, n_tok, K+M] float16 (numpy); position t = teacher prediction of token t+1."""
        r = np.asarray(rows)
        return self.ids[r, :n_tok].astype(np.int64), np.asarray(self.lp[r, :n_tok])


def fill(teacher, rows, cache, train, dev, batch=4, chunk=1024, log=print):
    import torch
    todo = [int(r) for r in rows if not cache.done[r]]
    if not todo:
        return 0
    t0 = time.time()
    S = cache.P
    for bi in range(0, len(todo), batch):
        rb = todo[bi:bi + batch]
        x = torch.from_numpy(np.asarray(train[rb, :S]).astype(np.int64)).to(dev)
        ids_out = np.empty((len(rb), S, K + M), np.uint32)
        lp_out = np.empty((len(rb), S, K + M), np.float16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            from oops.model import retrofit as RF
            h = RF._tm(teacher)(input_ids=x, use_cache=False).last_hidden_state
            for b, r in enumerate(rb):
                g = torch.Generator(device=dev).manual_seed(1_000_003 * (r + 1))
                for c in range(0, S, chunk):
                    lg = teacher.lm_head(h[b, c:c + chunk]).float()
                    lsm = torch.log_softmax(lg, -1)
                    tv, ti = lsm.topk(K, -1)
                    pt = lsm.exp()
                    pt.scatter_(-1, ti, 0.0)                                 # tail distribution (unnormalised)
                    tail = pt.sum(-1, keepdim=True)
                    si = torch.multinomial(pt / tail.clamp_min(1e-12), M, replacement=True, generator=g)
                    sv = lsm.gather(-1, si)
                    ids_out[b, c:c + chunk] = torch.cat([ti, si], -1).to(torch.int32).cpu().numpy().astype(np.uint32)
                    lp_out[b, c:c + chunk] = torch.cat([tv, sv], -1).clamp_min(-60).half().cpu().numpy()
        cache.ids[rb] = ids_out
        cache.lp[rb] = lp_out
        cache.ids.flush()
        cache.lp.flush()
        cache.done[rb] = 1                                            # mark done only after the data is flushed
        cache.done.flush()
        if bi % (batch * 250) == 0:
            el = time.time() - t0
            log(f"teacher cache {bi + len(rb)}/{len(todo)} rows, {(bi + len(rb)) * S / max(el, 1e-6):.0f} tok/s")
    return len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--tokens", type=float, default=200e6)
    ap.add_argument("--data-seed", type=int, nargs="*", default=[0])
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from oops.model import fastpath
    fastpath.patch_qwen35_conv()
    parent = str(ROOT / a.parent) if not Path(a.parent).is_absolute() else a.parent
    cache = Cache(parent, mode="w")
    train = np.memmap(DATA / "train.bin", dtype=np.uint32, mode="r").reshape(-1, cache.S)
    teacher = AutoModelForCausalLM.from_pretrained(parent, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    for s in a.data_seed:
        rows = rows_needed(cache.rows, a.tokens, cache.P, s)
        n = fill(teacher, rows, cache, train, "cuda", batch=a.batch, log=lambda m: print(m, flush=True))
        print(f"seed {s}: filled {n} rows, {int(cache.done.sum())}/{cache.rows} cached", flush=True)


if __name__ == "__main__":
    main()
