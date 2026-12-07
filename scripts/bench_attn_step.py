"""attn_step (oops.kernels.step) at Qwen3.5-4B dims: time per layer vs KV-read SOL for T = 1 / 2.

8 distinct layer caches per graph replay (like a decode step), SOL = KV bytes / 951.5 GB/s.

    .venv/bin/python scripts/bench_attn_step.py --ctx 4096,32768 --cfg '[{"nsplit":16,"block_n":64}]'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
QH, KVH, D, BW = 16, int(os.environ.get("KVH", 4)), 256, 951.5e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="4096,32768")
    ap.add_argument("--T", default="1,2")
    ap.add_argument("--cfg", default="[{}]")
    ap.add_argument("--layers", type=int, default=8)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch

    from oops.bench.harness import measure
    from oops.kernels import step as K
    from oops.ref.attn_gdn import rope_inv_freq
    inv = rope_inv_freq(D, 0.25, 1e7)
    for ctx in [int(c) for c in a.ctx.split(",")]:
        Lmax = ctx + 64
        caches = [(torch.randn(1, KVH, Lmax, D, device="cuda").half(), torch.randn(1, KVH, Lmax, D, device="cuda").half())
                  for _ in range(a.layers)]
        pos = torch.tensor([ctx], device="cuda", dtype=torch.int32)
        qnw = torch.randn(D, device="cuda").half() * 0.1
        knw = torch.randn(D, device="cuda").half() * 0.1
        for T in [int(t) for t in a.T.split(",")]:
            qg = torch.randn(T, QH * 2 * D, device="cuda").half()
            k = torch.randn(T, KVH * D, device="cuda").half()
            v = torch.randn(T, KVH * D, device="cuda").half()
            out = torch.empty(T, QH * D, device="cuda").half()
            for cfg in json.loads(a.cfg):
                cfg = dict(cfg)
                ns = cfg.pop("nsplit", None) or K.attn_nsplit(Lmax, KVH)
                ws = K.AttnStepWorkspace(T, QH, D, ns)
                it = iter(range(1 << 30))

                def fn():
                    kc, vc = caches[next(it) % a.layers]
                    K.attn_step(qg, k, v, pos, kc, vc, qnw, knw, inv, out=out, ws=ws, **cfg)
                fn()
                torch.cuda.synchronize()
                r = measure(fn, reps=30, warmup=3, min_warmup_ms=20, flush_l2=False, use_cuda_graph=True,
                            inner=a.layers, guard=False)
                t = r.stats["median_ms"] * 1e3
                sol = 2 * KVH * D * 2 * ctx / BW * 1e6
                print(f"ctx {ctx:6d} T{T} nsplit {ns:3d} {cfg}: {t:7.2f} us  SOL {sol:6.2f}  {sol / t:5.1%}", flush=True)
        del caches
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
