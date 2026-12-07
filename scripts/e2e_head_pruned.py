"""End-to-end exactness of the pruned lm_head: FastModel / FastMoE greedy and Gumbel-sampled decode with
head="full" vs head="pruned" must give the same tokens (any difference is a bug), plus candidate stats.

    .venv/bin/python scripts/e2e_head_pruned.py --precision int8 --qckpt none                      # 4B int8
    .venv/bin/python scripts/e2e_head_pruned.py                                                     # 4B gptq_int4_head8
    .venv/bin/python scripts/e2e_head_pruned.py --model models/hf/Qwen3.6-35B-A3B --qckpt <35B int4 qweights.pt>
Holds the GPU lock (waits for free VRAM).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/hf/Qwen3.5-4B-Base")
    ap.add_argument("--qckpt", default=str(ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"))
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--moe-fmt", default=None)
    ap.add_argument("--rank", type=Path, default=ROOT / "data/tuning/draft_vocab_qwen35.txt")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--contexts", type=int, default=3)
    ap.add_argument("--n-new", type=int, default=256)
    ap.add_argument("--configs", default="legacy,plain,k1,k3,k5")  # fixed k only: auto picks k from timings (different T -> different head kernels)
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--min-free", type=float, default=8.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    with gpu_lock():
        wait_gpu_free(a.min_free)
        run(a)


def run(a):
    import torch
    from transformers import AutoTokenizer
    from bench_spec import stream_ids
    from oops.model.fast import AdaptiveK
    from oops.model.fast_moe import load_fast
    tok = AutoTokenizer.from_pretrained(a.model)
    is_moe = "num_experts" in json.dumps(json.loads((a.model / "config.json").read_text()))
    xkw = dict(moe_fmt=a.moe_fmt) if is_moe else {}
    t0 = time.time()
    fm = load_fast(a.model, **xkw, precision=a.precision, max_len=a.depth + a.n_new + 64,
                   qckpt=None if a.qckpt == "none" else a.qckpt, draft_rank=a.rank, draft_vocab=98304)
    print(f"loaded in {time.time() - t0:.0f}s; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    stream = stream_ids(tok, a.depth * a.contexts + 16)
    val = torch.load(ROOT / "data/calib/calib_val_64x2048.pt")  # code contexts (odd c): concatenated code sequences
    code = val["ids"][val["is_code"].bool()].flatten().tolist()
    temps = [float(t) for t in a.temps.split(",")]
    res, bad = [], 0
    for c in range(a.contexts):
        ids = stream[c * a.depth:(c + 1) * a.depth] if c % 2 == 0 else code[c * a.depth:(c + 1) * a.depth]
        for temp in temps:
            for cfg in a.configs.split(","):
                if cfg == "legacy" and temp > 0:
                    continue
                outs, stats = {}, {}
                for head in ("full", "pruned"):
                    fm.set_head(head)
                    if head == "pruned":
                        fm.phead.stats.zero_()
                    if cfg == "legacy":
                        outs[head] = fm.generate(ids, a.n_new)
                    else:
                        k = 0 if cfg == "plain" else ("auto" if cfg == "auto" else int(cfg[1:]))
                        ctl = AdaptiveK(5) if k == "auto" else None
                        outs[head] = fm.generate_spec(ids, a.n_new, k=k, temperature=temp, seed=c, controller=ctl)
                    if head == "pruned":
                        stats = fm.phead.summary()
                same = outs["full"] == outs["pruned"]
                first = next((i for i, (x, y) in enumerate(zip(outs["full"], outs["pruned"])) if x != y), None)
                bad += not same
                r = dict(context=c, temp=temp, config=cfg, n=len(outs["full"]), equal=same, first_diff=first, **stats)
                res.append(r)
                print(json.dumps(r), flush=True)
    summ = dict(runs=len(res), mismatching_runs=bad, model=str(a.model), precision=a.precision, qckpt=a.qckpt,
                mean_candidates=sum(r.get("mean_candidates", 0) for r in res) / max(1, len(res)),
                max_candidates=max(r.get("max_candidates", 0) for r in res))
    print("SUMMARY", json.dumps(summ), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(summary=summ, runs=res), indent=1))


if __name__ == "__main__":
    main()
