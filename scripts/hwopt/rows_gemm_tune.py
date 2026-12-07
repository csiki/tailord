# Config sweep of the row GEMM at the op-best shapes (CUDA-graph timing, 20 copies per graph).
import sys, os, json, itertools, torch
sys.path.insert(0, '/u/proj/oops')
from oops.kernels.rows_gemm import rows_gemm
from oops.kernels.quant import quantize
M = int(sys.argv[1]) if len(sys.argv) > 1 else 64
shapes = [(8704, 2944), (2944, 4352), (65536, 2944), (1544, 2944), (2944, 512), (2304, 2944), (2944, 1024)]
res = {}
for (N, K) in shapes:
    q = quantize(torch.randn(N, K, device='cuda', dtype=torch.float16) * 0.02, 'int8')
    x = torch.randn(M, K, device='cuda', dtype=torch.float16)
    best = None
    for wa, BN, BK, nw, st, cps in itertools.product((False, True), (32, 64, 128), (64, 128, 256), (4, 8), (2, 3, 4), (2, 4, 8)):
        kw = dict(wa=wa, BN=BN, BK=BK, num_warps=nw, num_stages=st, ctas_per_sm=cps)
        try:
            rows_gemm(x, q.data, q.scale, **kw); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20): rows_gemm(x, q.data, q.scale, **kw)
            g.replay(); torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(5): g.replay()
            e1.record(); torch.cuda.synchronize()
            us = e0.elapsed_time(e1) / 100 * 1e3
        except Exception as e:
            continue
        if best is None or us < best[0]:
            best = (us, kw)
    us, kw = best
    res[f"{N}x{K}"] = dict(us=round(us, 1), gbs=round(N * K / us / 1e3), tflops=round(2 * M * N * K / us / 1e6, 1), **kw)
    print(N, K, res[f"{N}x{K}"], flush=True)
json.dump(res, open(f'/u/proj/oops/data/hwopt/rows_gemm_tune_M{M}_{os.environ.get("TAG", "x")}.json', 'w'), indent=1)
