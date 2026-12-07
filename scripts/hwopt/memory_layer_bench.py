"""Time one product-key memory layer (oops/kernels/pkm.py) at the op-best size on this GPU, R rows.
M = 4M slots x d = 2944 int8 (12.3 GB), 4 heads, sub-key dim 256, top-32. CUDA-graph timing.
    CUDA_VISIBLE_DEVICES=1 python scripts/hwopt/memory_layer_bench.py [--slots 4194304] [--rows 4,16,64]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4194304)
    ap.add_argument("--d", type=int, default=2944)
    ap.add_argument("--rows", default="4,16,64")
    ap.add_argument("--dk", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "data/hwopt/memory_layer.json"))
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    from oops.kernels.pkm import memory_layer
    H, topk = 4, 32
    S = int(math.isqrt(a.slots))
    res = {}
    with gpu_lock():
        torch.manual_seed(0)
        values = torch.empty(a.slots, a.d, device="cuda", dtype=torch.int8)
        for i in range(0, a.slots, 1 << 18):                      # fill in chunks (no fp16 temp of 24 GB)
            values[i:i + (1 << 18)].random_(-127, 127)
        vscale = torch.full((a.slots,), 1e-3, device="cuda", dtype=torch.float16)
        Wq = torch.randn(H * 2 * a.dk, a.d, device="cuda", dtype=torch.float16) * 0.02
        K1 = torch.randn(H, S, a.dk, device="cuda", dtype=torch.float16) * 0.05
        K2 = torch.randn(H, S, a.dk, device="cuda", dtype=torch.float16) * 0.05
        print(f"table {values.numel() / 1e9:.1f} GB int8, sub-keys 2 x {H} x {S} x {a.dk}", flush=True)
        for R in [int(r) for r in a.rows.split(",")]:
            x = torch.randn(R, a.d, device="cuda", dtype=torch.float16)
            out = torch.empty(R, a.d, device="cuda", dtype=torch.float16)
            memory_layer(x, Wq, K1, K2, values, vscale, out=out)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(10):
                    memory_layer(x, Wq, K1, K2, values, vscale, out=out)
            g.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(10):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            us = e0.elapsed_time(e1) / 100 * 1e3
            byts = Wq.numel() * 2 + 2 * K1.numel() * 2 + R * H * topk * a.d
            res[R] = dict(us=round(us, 1), mb=round(byts / 1e6, 1), gbs=round(byts / us / 1e3, 1), d=a.d, slots=a.slots,
                          key_mb=round((Wq.numel() * 2 + 2 * K1.numel() * 2) / 1e6, 2), R=R)
            print(R, res[R], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
