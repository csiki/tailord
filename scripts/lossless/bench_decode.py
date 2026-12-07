"""Decoder microbench: GPU decode throughput (output GB/s) per (S, kernel, num_warps) on real 27B tensors, plus the
compressed ratio of each S, and a check that every config reproduces the tensor bit-exactly.
    python scripts/lossless/bench_decode.py [--lock] [--out data/measurements/lossless/bench_decode.json]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--S", default="64,128,256")
    ap.add_argument("--warps", default="2,4,8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data/measurements/lossless/bench_decode.json"))
    a = ap.parse_args()
    import contextlib
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    from oops.model.st_mmap import MMapCheckpoint
    from oops.lossless import codec as C, gpu as G
    ck = MMapCheckpoint(ROOT / "models/hf/Qwen3.8-27B")
    names = ["model.language_model.layers.10.mlp.down_proj.weight",
             "model.language_model.layers.10.linear_attn.in_proj_qkv.weight"]
    with (gpu_lock() if a.lock else contextlib.nullcontext()):
        if a.lock:
            wait_gpu_free(4.0)
        res = []
        for nm in names:
            x = ck.get(nm).reshape(-1)
            ref = x.view(torch.int16).cuda()
            out = torch.empty(x.numel(), dtype=torch.bfloat16, device="cuda")
            for S in map(int, a.S.split(",")):
                meta, parts = C.encode(x, S=S)
                buf = torch.zeros(meta["size"], dtype=torch.uint8)
                for o, arr in parts:
                    buf[o:o + arr.nbytes] = torch.from_numpy(arr.view("uint8"))
                gz = buf.cuda()
                for kern in ("2l", "refill", "window"):
                    for nw in map(int, a.warps.split(",")):
                        out.zero_()
                        G.decode_segment(gz, meta, out, num_warps=nw, kernel=kern)
                        ok = bool(torch.equal(out.view(torch.int16), ref))
                        ts = []
                        for _ in range(a.reps):
                            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                            e0.record()
                            for _ in range(5):
                                G.decode_segment(gz, meta, out, num_warps=nw, kernel=kern)
                            e1.record()
                            torch.cuda.synchronize()
                            ts.append(e0.elapsed_time(e1) / 5 / 1e3)
                        t = sorted(ts)[len(ts) // 2]
                        r = dict(tensor=nm.split("layers.")[1], N=meta["N"], S=S, kernel=kern, warps=nw,
                                 ratio=meta["ratio"], exact=ok, ms=t * 1e3, gbs_out=2 * meta["N"] / t / 1e9,
                                 gbs_in=meta["size"] / t / 1e9)
                        res.append(r)
                        print(json.dumps(r), flush=True)
                del gz
            del ref, out
        # D2D copy of the same bytes for reference
        z = torch.empty(2 * 89128960, dtype=torch.uint8, device="cuda")
        y = torch.empty_like(z)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            y.copy_(z)
        torch.cuda.synchronize()
        d2d = z.numel() * 2 / ((time.time() - t0) / 10) / 1e9
        print(f"d2d copy (read+write) {d2d:.0f} GB/s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(results=res, d2d_gbs=d2d, locked=a.lock,
                                           gpu=torch.cuda.get_device_name(), date=time.ctime()), indent=1))


if __name__ == "__main__":
    main()
