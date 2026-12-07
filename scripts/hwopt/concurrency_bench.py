"""Can the 3090 Ti run tensor cores, CUDA cores and DRAM at full rate at the same time, and at what power?

Three workloads on separate CUDA streams, alone and in every combination, each for ~4 s while nvidia-smi samples
power and SM clock every 100 ms:
  T  tensor : fp16 GEMM 8192^3 in a loop (cuBLAS, mma.sync)
  C  cuda   : Triton FP32 FMA burn, 8 independent chains per thread, data in registers (no memory traffic)
  M  dram   : device-to-device copy of a 1 GiB buffer
Achieved rates are measured per workload from CUDA events over the same window.
    CUDA_VISIBLE_DEVICES=1 python scripts/hwopt/concurrency_bench.py  -> data/hwopt/concurrency.json
"""
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


@triton.jit
def fma_burn(x_ptr, iters: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    a0 = x + 0.1
    a1 = x + 0.2
    a2 = x + 0.3
    a3 = x + 0.4
    a4 = x + 0.5
    a5 = x + 0.6
    a6 = x + 0.7
    a7 = x + 0.8
    for _ in range(iters):
        a0 = a0 * 0.9999 + 0.0001
        a1 = a1 * 0.9999 + 0.0001
        a2 = a2 * 0.9999 + 0.0001
        a3 = a3 * 0.9999 + 0.0001
        a4 = a4 * 0.9999 + 0.0001
        a5 = a5 * 0.9999 + 0.0001
        a6 = a6 * 0.9999 + 0.0001
        a7 = a7 * 0.9999 + 0.0001
    tl.store(x_ptr + offs, a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7)


def sampler(stop, out):
    while not stop.is_set():
        r = subprocess.run(["nvidia-smi", "--id=" + os.environ.get("NVSMI_ID", "1"), "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        try:
            p, c, t = (float(x) for x in r.split(","))
            out.append((time.time(), p, c, t))
        except ValueError:
            pass
        time.sleep(0.1)


def main():
    from oops.bench.gpu_lock import gpu_lock
    dev = "cuda"
    N = 8192
    A = torch.randn(N, N, device=dev, dtype=torch.float16)
    B = torch.randn(N, N, device=dev, dtype=torch.float16)
    Cg = torch.empty(N, N, device=dev, dtype=torch.float16)
    BLOCK, ITERS = 256, 4096
    nprog = 84 * 48                         # enough CTAs to fill every SM's warp slots
    X = torch.randn(nprog * BLOCK, device=dev, dtype=torch.float32)
    src = torch.empty(1 << 30, device=dev, dtype=torch.uint8)
    dst = torch.empty_like(src)
    work = {
        "T": (lambda: torch.mm(A, B, out=Cg), 2 * N ** 3, "TFLOP/s"),
        "C": (lambda: fma_burn[(nprog,)](X, ITERS, BLOCK), 2 * 8 * ITERS * nprog * BLOCK, "TFLOP/s"),
        "M": (lambda: dst.copy_(src), 2 * src.numel(), "GB/s"),
    }
    for f, _, _ in work.values():           # compile / warm up
        f()
    torch.cuda.synchronize()
    res = {}
    with gpu_lock():
        for r in range(1, 4):
            for combo in itertools.combinations("TCM", r):
                key = "".join(combo)
                streams = {w: torch.cuda.Stream() for w in combo}
                counts = {w: 0 for w in combo}
                samples, stop = [], threading.Event()
                th = threading.Thread(target=sampler, args=(stop, samples))
                th.start()
                time.sleep(0.3)
                t_end = time.time() + 4.0
                ev0 = {w: torch.cuda.Event(enable_timing=True) for w in combo}
                ev1 = {w: torch.cuda.Event(enable_timing=True) for w in combo}
                for w in combo:
                    ev0[w].record(streams[w])
                while time.time() < t_end:   # keep every stream ~3 launches deep
                    for w in combo:
                        with torch.cuda.stream(streams[w]):
                            work[w][0]()
                        counts[w] += 1
                    torch.cuda.current_stream().synchronize() if False else None
                    if sum(counts.values()) % (6 * len(combo)) == 0:
                        for w in combo:
                            streams[w].synchronize()
                for w in combo:
                    ev1[w].record(streams[w])
                torch.cuda.synchronize()
                stop.set()
                th.join()
                rec = {}
                for w in combo:
                    secs = ev0[w].elapsed_time(ev1[w]) / 1e3
                    rate = counts[w] * work[w][1] / secs
                    rec[w] = round(rate / (1e12 if work[w][2] == "TFLOP/s" else 1e9), 2)
                ps = [s[1] for s in samples[3:]] or [0]
                cs = [s[2] for s in samples[3:]] or [0]
                rec.update(power_w=round(sum(ps) / len(ps), 1), power_max=round(max(ps), 1), sm_mhz=round(sum(cs) / len(cs)),
                           sm_mhz_min=round(min(cs)), temp=samples[-1][3] if samples else None)
                res[key] = rec
                print(key, rec, flush=True)
                time.sleep(2.0)
    (ROOT / "data/hwopt").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/hwopt/concurrency.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
