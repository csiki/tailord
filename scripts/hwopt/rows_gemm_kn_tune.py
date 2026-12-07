"""Config sweep of the K-major row GEMM (oops/kernels/rows_gemm.py: rows_gemm_kn) at the op-best weight shapes, for
16/32/64/128 rows, fp16 and int8 activations. CUDA-graph timing. Writes data/hwopt/rows_gemm_kn_tune_3090ti.json.
    CUDA_VISIBLE_DEVICES=1 python scripts/hwopt/rows_gemm_kn_tune.py [--rows 16,32,64,128]
"""
import argparse, itertools, json, sys
from pathlib import Path
import torch, triton
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from oops.bench.gpu_lock import gpu_lock
from oops.kernels.rows_gemm import rows_gemm_kn

SHAPES = [(8704, 2944), (2944, 4352), (65536, 2944), (1544, 2944), (2944, 512), (2304, 2944), (2944, 1024)]


def bench(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / 100 * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="16,32,64,128")
    a = ap.parse_args()
    out = ROOT / "data/hwopt/rows_gemm_kn_tune_3090ti.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    with gpu_lock():
        for N, K in SHAPES:
            wt = torch.randint(-127, 127, (K, N), device="cuda", dtype=torch.int8)
            sc = torch.full((N,), 1e-3, device="cuda", dtype=torch.float16)
            for M in [int(r) for r in a.rows.split(",")]:
                x = torch.randn(M, K, device="cuda", dtype=torch.float16)
                for i8 in (False, True):
                    best = None
                    for BN, BK, nw, st, cps in itertools.product((32, 64, 128, 256), (64, 128, 256), (4, 8), (2, 3, 4), (1, 2, 4)):
                        cfg = dict(BN=BN, BK=BK, num_warps=nw, num_stages=st, ctas_per_sm=cps)
                        try:
                            us = bench(lambda: rows_gemm_kn(x, wt, sc, i8=i8, cfg=cfg))
                        except Exception:
                            continue
                        if best is None or us < best[0]:
                            best = (us, cfg)
                    us, cfg = best
                    res[f"{M}|{N}x{K}|{int(i8)}"] = dict(us=round(us, 1), gbs=round(N * K / us / 1e3), **cfg)
                    print(M, N, K, i8, res[f"{M}|{N}x{K}|{int(i8)}"], flush=True)
                    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
