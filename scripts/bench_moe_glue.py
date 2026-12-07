"""35B MoE glue microbench (verify width T): router GEMV configs (fp16 [E+1, d]), topk_union num_warps,
combine_rows tiling. Each call reads its own layer's buffers (40 copies, DRAM-cold weights like a decode step).

    .venv/bin/python scripts/bench_moe_glue.py --T 1,4 --part router,topk,combine
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
E, K_, D, F_ = 256, 8, 2048, 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="1,4")
    ap.add_argument("--part", default="router,topk,combine")
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch
    import triton

    from oops.bench.harness import measure
    from oops.kernels.gemv import default_config, gemv
    from oops.kernels.moe_gemv import topk_union_kernel
    from oops.kernels.moe_mma import combine_rows
    from oops.kernels.quant import QWeight
    nl = a.layers
    parts = a.part.split(",")
    for T in [int(t) for t in a.T.split(",")]:
        BB = triton.next_power_of_2(T)
        S = 1 + min(T * K_, E)
        xs = [torch.randn(T, D, device="cuda").half() for _ in range(nl)]

        def timeit(fns):
            for f in fns.values():
                f()
            torch.cuda.synchronize()
            rs = measure(fns, reps=30, warmup=3, min_warmup_ms=20, flush_l2=False, use_cuda_graph=True, inner=nl,
                         guard=False, interleave=True)
            return {k: rs[k].stats["median_ms"] * 1e3 for k in fns}

        if "router" in parts:
            ws = [QWeight("fp16", E + 1, D, (torch.randn(E + 1, D, device="cuda") * 0.02).half()) for _ in range(nl)]
            out = torch.empty(T, E + 1, device="cuda").half()
            base = default_config("fp16", E + 1, D, T)
            cands = [None]
            for R in (1, 2, 4):
                for TC in (8, 16, 32):
                    for nw in (1, 2, 4, 8):
                        for sp in (1, 2, 4, 8):
                            cands.append(dict(MMA=False, R=R, V=4, TC=TC, TR=32 // TC, num_warps=nw, SPLIT_K=sp))
            fns = {}
            for ci, c in enumerate(cands):
                it = iter(range(1 << 30))

                def f(c=c, it=it):
                    j = next(it) % nl
                    gemv(xs[j], ws[j], out=out, config=c)
                try:
                    f()
                    torch.cuda.synchronize()
                    fns[ci] = f
                except Exception:
                    pass
            res = {}
            keys = list(fns)
            for i in range(0, len(keys), 24):
                res.update(timeit({k: fns[k] for k in keys[i:i + 24]}))
            best = sorted(res, key=res.get)[:5]
            print(f"router T{T}: default {base} {res[0]:.2f} us; best:", flush=True)
            for b in best:
                print(f"   {res[b]:.2f} us  {cands[b]}", flush=True)

        if "topk" in parts:
            lgs = [torch.randn(T, E + 1, device="cuda").half() for _ in range(nl)]
            ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
            wts = torch.zeros(S, BB, device="cuda")
            fns = {}
            for nw in (1, 2, 4, 8):
                it = iter(range(1 << 30))

                def f(nw=nw, it=it):
                    lg = lgs[next(it) % nl]
                    topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB,
                                            EP=triton.next_power_of_2(E), TOPK=K_, SG=True, num_warps=nw)
                fns[nw] = f
            r = timeit(fns)
            print(f"topk T{T}: " + "  ".join(f"nw{k} {v:.2f}" for k, v in r.items()), flush=True)

        if "fused" in parts:  # router GEMV + top-k (2 launches, tuned router cfg) vs router_topk (1 launch)
            import json
            from oops.kernels.router_topk import router_topk
            tab = json.load(open("data/tuning/fast_gemv.json"))
            rc = tab.get(f"fp16|g0|N{E + 1}|K{D}|B{T}|gate0|norm0|res0")
            ws = [QWeight("fp16", E + 1, D, (torch.randn(E + 1, D, device="cuda") * 0.05).half()) for _ in range(nl)]
            lg = torch.empty(T, E + 1, device="cuda").half()
            lg2 = torch.empty(T, E + 1, device="cuda").half()
            cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
            ids = torch.full((S,), -1, dtype=torch.int32, device="cuda")
            wts = torch.zeros(S, BB, device="cuda")
            ids2, wts2 = ids.clone(), wts.clone()
            # correctness (layer 0)
            nbad = 0
            for j in range(nl):
                gemv(xs[j], ws[j], out=lg, config=rc)
                topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB,
                                        EP=triton.next_power_of_2(E), TOPK=K_, SG=True, num_warps=4)
                router_topk(xs[j], ws[j].data, lg2, cnt, ids2, wts2, E, S, K_)
                torch.cuda.synchronize()
                dl = (lg.float() - lg2.float()).abs().max().item()
                same = torch.equal(ids, ids2) and torch.allclose(wts, wts2, atol=1e-3)
                nbad += not same
                if j < 2 or not same:
                    print(f"  check T{T} L{j}: max|dlogit| {dl:.2e} ids/wts equal {same} cnt {cnt.item()}", flush=True)
            print(f"  check T{T}: {nl - nbad}/{nl} identical routing", flush=True)
            fns = {}
            it0 = iter(range(1 << 30))

            def f0(it=it0):
                j = next(it) % nl
                gemv(xs[j], ws[j], out=lg, config=rc)
                topk_union_kernel[(1,)](lg, lg.stride(0), ids, wts, T, E, E, S, BB=BB,
                                        EP=triton.next_power_of_2(E), TOPK=K_, SG=True,
                                        num_warps=1 if BB == 1 else 4)
            fns["2-launch"] = f0
            for RB in (1, 2, 4, 8):
                for BK in (256, 512, 1024):
                    for nw in (1, 2, 4, 8):
                        if RB * BK * BB // (32 * nw) > 256 or RB * BK // (32 * nw) < 4:
                            continue
                        it = iter(range(1 << 30))

                        def f(c=dict(RB=RB, BK=BK, num_warps=nw), it=it):
                            j = next(it) % nl
                            router_topk(xs[j], ws[j].data, lg2, cnt, ids2, wts2, E, S, K_, config=c)
                        fns[(RB, BK, nw)] = f
            res = {}
            keys = list(fns)
            for i in range(0, len(keys), 24):
                res.update(timeit({k: fns[k] for k in keys[i:i + 24]}))
            best = sorted((k for k in res if k != "2-launch"), key=res.get)[:6]
            print(f"fused T{T}: 2-launch {res['2-launch']:.2f} us; best: " +
                  "  ".join(f"{b} {res[b]:.2f}" for b in best), flush=True)

        if "combine" in parts:
            yds = [torch.randn(S, BB, D, device="cuda").half() for _ in range(nl)]
            hs = [torch.randn(T, D, device="cuda").half() for _ in range(nl)]
            idv = torch.arange(S, dtype=torch.int32, device="cuda")  # all slots used (worst case)
            fns = {}
            for blk in (64, 128, 256, 512):
                for spb in (8, 16, 32, 64):
                    for nw in (1, 2, 4):
                        if spb * blk // (32 * nw) > 256:
                            continue
                        it = iter(range(1 << 30))

                        def f(blk=blk, spb=spb, nw=nw, it=it):
                            j = next(it) % nl
                            combine_rows(yds[j], idv, hs[j], hs[j], T, D, block=blk, spb=spb, num_warps=nw)
                        fns[(blk, spb, nw)] = f
            r = timeit(fns)
            best = sorted(r, key=r.get)[:6]
            print(f"combine T{T} S{S}: default (256,16,4) {r.get((256, 16, 4), float('nan')):.2f} us; best: " +
                  "  ".join(f"{b} {r[b]:.2f}" for b in best), flush=True)


if __name__ == "__main__":
    main()
