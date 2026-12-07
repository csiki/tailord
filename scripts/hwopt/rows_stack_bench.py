"""Measured weight-pass time of a whole decoder stack at R activation rows, with our int8 kernels.

For a design's shape (default: the op-best, 96 x 2944), builds random int8 QWeights for every layer's projections and
FFN, and the LM head, then times one CUDA graph that runs every weight GEMM once with R rows:
  R <= 16: gemv (weights-as-A tensor-core path for R >= 3), R >= 16: qgemm (prefill GEMM, tensor cores).
Reports µs per pass, GB/s of weights, TFLOP/s, and the op model's prediction for the same pass (DRAM + tensor terms
only, both stacks). Attention / GDN / drafts are not in this pass.
    CUDA_VISIBLE_DEVICES=1 python scripts/hwopt/rows_stack_bench.py [--rows 1,4,8,16,32,64,128]
"""
import argparse
import os
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/hwopt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,4,8,16,32,64,128")
    ap.add_argument("--modes", default="")
    ap.add_argument("--out", default=str(ROOT / "data/hwopt/rows_stack.json"))
    ap.add_argument("--design", default='{"d":2944,"L":96,"k_attn":6,"nq":8,"nkv":1,"hd":128,"nv":4,"dff":4352,"vocab":65536}')
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    from oops.kernels.quant import quantize
    from oops.kernels.gemv import gemv
    from oops.kernels.qgemm import qgemm
    from oops.kernels.rows_gemm import rows_gemm, rows_gemm_w8a8, rows_gemm_kn
    from concurrency_bench import sampler
    import threading
    import opmodel as OM
    D = OM.Design(**json.loads(a.design))
    dev = "cuda"
    nk = max(1, D.nv // 2)
    shapes = []                                      # (N, K) of every weight GEMM in one decode pass
    for i in range(D.L):
        if (i + 1) % D.k_attn == 0:
            shapes += [(2 * D.nq * D.hd + 2 * D.nkv * D.hd, D.d), (D.d, D.nq * D.hd)]
        else:
            shapes += [(2 * nk * 128 + 2 * D.nv * 128 + 2 * D.nv, D.d), (D.d, D.nv * 128)]
        shapes += [(2 * D.dff, D.d), (D.d, D.dff)]
    shapes.append((D.vocab, D.d))
    res = {}
    with gpu_lock():
        g = torch.Generator(device=dev).manual_seed(0)
        cache = {}
        Ws = []
        for N, K in shapes:              # layers share weights per shape to fit memory? no: distinct tensors (real bytes)
            w = torch.empty(N, K, device=dev, dtype=torch.float16).normal_(0, 0.02, generator=g)
            Ws.append(quantize(w, "int8"))
            del w
        torch.cuda.empty_cache()
        wbytes = sum(q.N * q.K for q in Ws)
        print(f"{len(Ws)} weight GEMMs, {wbytes / 1e9:.2f} GB int8", flush=True)
        Wt = [q.data.t() for q in Ws]                        # [K, N] column-major views for cuBLASLt int8 GEMM
        only = [m for m in a.modes.split(",") if m]
        Wkn = [q.data.t().contiguous() for q in Ws] if any(m.startswith("kn") for m in only) else None   # K-major repack
        for R, mode in [(int(x), m) for x in a.rows.split(",") for m in
                        (only or (["gemv"] if int(x) < 16 else ["gemv", "rows_gemm", "w8a8"] + (["int_mm"] if int(x) >= 32 else [])))]:
            xs = {K: torch.randn(R, K, device=dev, dtype=torch.float16) for _, K in shapes}

            def run():
                for i, (q, wt) in enumerate(zip(Ws, Wt)):
                    x = xs[q.K]
                    if mode in ("kn", "kn8"):
                        rows_gemm_kn(x, Wkn[i], q.scale, i8=mode == "kn8")   # K-major weights (fp16 / int8 activations)
                    elif mode == "gemv":
                        gemv(x, q)             # weights-as-A tensor-core GEMV (8-row chunks share weights via L2)
                    elif mode == "rows_gemm":
                        rows_gemm(x, q.data, q.scale)   # weight-stationary row GEMM, split-K (oops/kernels/rows_gemm.py)
                    elif mode == "w8a8":
                        rows_gemm_w8a8(x, q.data, q.scale)   # int8 activations x int8 weights, int32 mma, fused epilogue
                    else:                      # W8A8: per-row int8 activations, cuBLASLt int8 tensor cores, fp16 out
                        sx = x.abs().amax(1, keepdim=True).float().clamp_min(1e-6) / 127
                        x8 = (x.float() / sx).round().to(torch.int8)
                        (torch._int_mm(x8, wt).float() * sx * q.scale.float()).half()
            try:
                run()
                torch.cuda.synchronize()
            except Exception as e:
                print(R, "failed", repr(e)[:200], flush=True)
                continue
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                run()
            for _ in range(3):
                gr.replay()
            torch.cuda.synchronize()
            smp, stop = [], threading.Event()
            th = threading.Thread(target=sampler, args=(stop, smp))
            th.start()
            time.sleep(0.3)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            n = 0
            e0.record()
            t_end = time.time() + 2.5
            while time.time() < t_end:
                gr.replay()
                n += 1
                if n % 20 == 0:
                    torch.cuda.synchronize()
            e1.record()
            torch.cuda.synchronize()
            stop.set()
            th.join()
            us = e0.elapsed_time(e1) / n * 1e3
            flops = 2 * R * wbytes
            pw = [s[1] for s in smp[3:]] or [0]
            # op model: DRAM and tensor terms of the same pass (stage-wise max summed over the GEMMs)
            pred = {}
            for st in ("current", "mega"):
                stx = dict(OM.STACKS[st])
                if st == "current":
                    stx.update(json.loads(OM.CAL.read_text()))
                t = 0.0
                for q in Ws:
                    b_ = q.N * q.K
                    t += max(b_ / (stx["eff_dram"] * OM.HW["dram"]), 2 * R * b_ / (OM.EFF["tc"] * OM.HW["tc"]))
                pred[st] = round(t * 1e6, 1)
            res[f"{R}|{mode}"] = dict(us=round(us, 1), gbs=round(wbytes / us / 1e3, 1), tflops=round(flops / us / 1e6, 2), power_w=round(sum(pw) / len(pw), 1),
                          pred_dram_tc_current_us=pred["current"], pred_dram_tc_mega_us=pred["mega"], kernels=len(Ws))
            print(R, mode, res[f"{R}|{mode}"], flush=True)
            del gr
    f = Path(a.out)
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(res)
    f.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
