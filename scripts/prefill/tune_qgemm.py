#!/usr/bin/env python
"""Fast-prefill kernel sweep + per-layer kernel benchmark (oops.kernels.qgemm / attn_prefill, FLA GDN) on the 3090 Ti.

    .venv/bin/python scripts/prefill/tune_qgemm.py [--quick] [--no-write]

1. dense qgemm: per (fmt, N, K) of the 35B / 27B projections, every candidate tile config at M = 4096, the top 6
   at M = 512 .. 8192 -> data/tuning/qgemm.json (M buckets per "N,K"); cuBLAS fp16 on the same shape and a
   8192^3 fp16 matmul (the card's practical peak) for the TFLOPS / % columns.
2. grouped MoE (35B: E 256 + shared, f 512, d 2048, k 8): fused SwiGLU gate/up and down configs at n = 4096 tokens
   with a skewed synthetic routing -> keys gsint4 / gint4 (gsint8 / gint8 too); then moe_fast (routing + 2 grouped
   GEMMs + combine) per layer at n = 512 .. 8192 vs ref_ops.moe (QTensor dequantize-on-use) at n = 2048.
3. attention: attn_prefill configs (D 256, G 8, KVH 2) at chunk T = 4096, s0 = 0 and 28672 -> data/tuning/
   attn_prefill.json; the reference memeff impl at the same points.
4. GDN: FLA chunk_gated_delta_rule (35B dims) at T = 512 .. 8192 (for the per-layer table).
Results: data/measurements/prefill_fast/kernels.json (+ .md table). Holds the GPU lock; waits for 4 GiB free.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/measurements/prefill_fast"

# (name, N, K): the reference runner's linear calls (q/k/v and the GDN qkv/z views are separate calls)
SHAPES_35B = [("35b.gdn_qkv", 8192, 2048), ("35b.gdn_z", 4096, 2048), ("35b.gdn_out", 2048, 4096),
              ("35b.attn_q", 8192, 2048), ("35b.attn_kv", 512, 2048), ("35b.attn_o", 2048, 4096)]
SHAPES_27B = [("27b.gdn_qkv", 10240, 5120), ("27b.gdn_z", 6144, 5120), ("27b.gdn_out", 5120, 6144),
              ("27b.attn_q", 12288, 5120), ("27b.attn_kv", 1024, 5120), ("27b.ffn_gu", 17408, 5120),
              ("27b.ffn_down", 5120, 17408)]
MS = [512, 1024, 2048, 4096, 8192]
BUCKETS = [(768, 512), (1536, 1024), (3072, 2048), (6144, 4096), (1 << 30, 8192)]


def smem(BM, BN, BK, ns, fmt, gated=False):
    wb = {"int4": BN * BK // 2, "int8": BN * BK, "fp16": BN * BK * 2}[fmt] * (2 if gated else 1)
    return ns * (BM * BK * 2 + wb)


def dense_cands(fmt, quick=False):
    """Phase-1 candidates (fp32 dequant only; the DQ16 twin of the winners is tried in phase 2)."""
    out = []
    for BM, BN, BK, nw, ns, wt in itertools.product((64, 128, 256), (64, 128, 256), (32, 64, 128), (4, 8), (2, 3, 4),
                                                    (0, 1)):
        if BM * BN > 128 * 256 or (BM * BN > 128 * 128 and nw == 4) or (BM * BN <= 64 * 64 and nw == 8):
            continue
        if BK == 32 and not (BM == 128 and BN == 128):
            continue
        if smem(BM, BN, BK, ns, fmt) > 96 * 1024 or (fmt != "int4" and wt):
            continue
        if quick and (ns == 4 or BK == 32):
            continue
        out.append((BM, BN, BK, nw, ns, wt, 0))
    return out


def grouped_cands(fmt, gated, quick=False):
    out = []
    for BM, BN, BK, nw, ns, wt in itertools.product((32, 64, 128), (64, 128, 256), (64, 128), (4, 8), (2, 3), (0, 1)):
        if BM * BN * (2 if gated else 1) > 128 * 256 or smem(BM, BN, BK, ns, fmt, gated) > 96 * 1024:
            continue
        if (fmt != "int4" and wt) or (BM * BN <= 32 * 64 and nw == 8):
            continue
        if quick and ns == 3:
            continue
        out.append((BM, BN, BK, nw, ns, wt, 0))
    return out


def with_dq(cs, fmt):
    return list(dict.fromkeys(cs + ([c[:6] + (1,) for c in cs] if fmt == "int4" else [])))


def bench(fn, reps=60):
    from triton.testing import do_bench
    return do_bench(fn, warmup=10, rep=reps) * 1e-3  # seconds (median)


def clocks():
    try:
        return subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=clocks.sm,clocks.max.sm,clocks_event_reasons.active",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return str(e)


def _try(fn, c, reps):
    try:
        return bench(fn, reps)
    except Exception as e:  # noqa: BLE001  (out of resources etc.)
        if "resource" not in str(e):
            print("  cfg", c, "error", str(e)[:160], flush=True)
        return float("inf")


def tune_dense(res, quick, fmts, shapes):
    """Phase 1: all candidates on 3 representative shapes at M = 4096 (rank by summed t / t_best). Phase 2: per
    shape the top 10 (+ DQ16 twins) at M = 4096, then its top 4 at every M."""
    import torch
    from oops.kernels.qgemm import qgemm, to_phys
    from oops.kernels.quant import quantize
    tune = {}
    rep_shapes = [s_ for s_ in shapes if s_[0] in ("35b.gdn_qkv", "27b.ffn_gu", "35b.gdn_out")] or shapes[:2]

    def setup(N, K, fmt, Ms):
        torch.manual_seed(0)
        qw = quantize(torch.randn(N, K, device="cuda") * 0.05, fmt)
        xs = {M: to_phys(torch.randn(M, K, device="cuda").half(), fmt) for M in Ms}
        return qw, xs

    for fmt in fmts:
        ent = tune.setdefault(fmt, {})
        score = {}
        for name, N, K in rep_shapes:
            qw, xs = setup(N, K, fmt, [4096])
            t = {c: _try(lambda: qgemm(xs[4096], qw, phys=True, cfg=c), c, 30) for c in dense_cands(fmt, quick)}
            tb = min(t.values())
            for c, v in t.items():
                score[c] = score.get(c, 0.0) + v / tb
            print(f"phase1 {fmt} {name}: best {min(t, key=t.get)} {tb * 1e6:.0f} us", flush=True)
            del qw, xs
        top10 = with_dq(sorted(score, key=score.get)[:10], fmt)
        from oops.kernels.qgemm import _DEF
        ent["*"] = [[16, list(_DEF[fmt][0][1])], [64, list(_DEF[fmt][1][1])],
                    [1 << 30, list(min(score, key=score.get))]]
        res.setdefault("phase1", {})[fmt] = [(list(c), score[c]) for c in sorted(score, key=score.get)[:20]]
        for name, N, K in shapes:
            qw, xs = setup(N, K, fmt, MS)
            wd = torch.randn(N, K, device="cuda").half()
            t4 = {c: _try(lambda: qgemm(xs[4096], qw, phys=True, cfg=c), c, 30) for c in top10}
            top = sorted(t4, key=t4.get)[:4]
            best = {}
            for M in MS:
                tm = {c: (t4[c] if M == 4096 else _try(lambda: qgemm(xs[M], qw, phys=True, cfg=c), c, 40)) for c in top}
                c = min(tm, key=tm.get)
                t = tm[c]
                tc = bench(lambda: xs[M] @ wd.T, 40)
                tp = bench(lambda: to_phys(xs[M], fmt), 40)
                fl = 2 * M * N * K
                row = dict(kind="dense", fmt=fmt, name=name, N=N, K=K, M=M, cfg=c, us=t * 1e6, tflops=fl / t / 1e12,
                           cublas_fp16_us=tc * 1e6, cublas_tflops=fl / tc / 1e12, perm_us=tp * 1e6,
                           dq_exact_us=min([tm[x] for x in tm if not x[6]] or [float("inf")]) * 1e6)
                res["rows"].append(row)
                print(json.dumps(row), flush=True)
                best[M] = list(c)
            ent[f"{N},{K}"] = ent["*"][:2] + [[mmax, best[m]] for mmax, m in BUCKETS]
            del qw, xs, wd
            torch.cuda.empty_cache()
    return tune


def routing(n, E=256, k=8, seed=0):
    """Skewed synthetic routing (log-normal expert popularity, sigma 0.7 ~ real router load imbalance)."""
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    pop = torch.randn(E, device="cuda", generator=g) * 0.7
    logits = torch.randn(n, E, device="cuda", generator=g) + pop
    return torch.topk(logits, k, -1).indices


def tune_grouped(res, quick, fmts, dims=(256, 512, 2048, 8), n=4096):
    import torch
    from oops.kernels.qgemm import inv_perm_k, make_tiles, qgemm_grouped, to_phys
    from oops.kernels.quant import quantize
    E, f, d, k = dims
    tune = {}
    idx = routing(n, E, k)
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = torch.cat([(order // k).to(torch.int32), torch.arange(n, device="cuda", dtype=torch.int32)])
    counts = torch.cat([torch.bincount(flat, minlength=E), torch.tensor([n], device="cuda")])
    R_ = tok.shape[0]
    ws = torch.rand(R_, device="cuda").half()
    for fmt in fmts:
        torch.manual_seed(0)
        gq = quantize(torch.randn((E + 1) * f, d, device="cuda") * 0.05, fmt)
        uq = quantize(torch.randn((E + 1) * f, d, device="cuda") * 0.05, fmt)
        dq_ = quantize(torch.randn((E + 1) * d, f, device="cuda") * 0.05, fmt)
        h = to_phys(torch.randn(n, d, device="cuda").half(), fmt)
        a = torch.randn(R_, f, device="cuda").half()
        operm = inv_perm_k(fmt, f, "cuda") if fmt != "fp16" else None
        for gated in (True, False):
            def run(c):
                tiles = make_tiles(counts, c[0], R_)
                if gated:
                    fn = lambda: qgemm_grouped(h, gq, f, tiles, R_, qw2=uq, rowidx=tok, operm=operm, cfg=c)  # noqa: E731
                else:
                    fn = lambda: qgemm_grouped(a, dq_, d, tiles, R_, rowscale=ws, cfg=c)  # noqa: E731
                return _try(fn, c, 30)
            times = {c: run(c) for c in grouped_cands(fmt, gated, quick)}
            for c in with_dq(sorted(times, key=times.get)[:6], fmt):
                if c not in times:
                    times[c] = run(c)
            c = min(times, key=times.get)
            fl = 2 * R_ * f * d * (2 if gated else 1)
            row = dict(kind="grouped", fmt=fmt, gated=gated, n=n, rows=R_, cfg=c, us=times[c] * 1e6,
                       tflops=fl / times[c] / 1e12, top5=[(list(x), times[x] * 1e6) for x in sorted(times, key=times.get)[:5]])
            res["rows"].append(row)
            print(json.dumps(row), flush=True)
            tune[("gs" if gated else "g") + fmt] = {"*": [[1 << 30, list(c)]]}
        del gq, uq, dq_, h, a
        torch.cuda.empty_cache()
    return tune


def bench_moe_layer(res, fmts):
    """moe_fast per layer (35B dims, real-format random weights) vs ref_ops.moe at n = 2048."""
    import torch
    from oops.kernels.quant import quantize
    from oops.model import ref_ops
    from oops.model import prefill_fast as PF
    from oops.model.qtensor import QTensor
    E, f, d, k = 256, 512, 2048, 8
    for fmt in fmts:
        torch.manual_seed(0)
        router = (torch.randn(E + 1, d, device="cuda") * 0.05).half()
        g = QTensor(quantize(torch.randn((E + 1) * f, d, device="cuda") * 0.05, fmt), (E + 1, f, d))
        u = QTensor(quantize(torch.randn((E + 1) * f, d, device="cuda") * 0.05, fmt), (E + 1, f, d))
        dn = QTensor(quantize(torch.randn((E + 1) * d, f, device="cuda") * 0.05, fmt), (E + 1, d, f))
        for n in MS:
            x = torch.randn(1, n, d, device="cuda").half()
            t = bench(lambda: PF.moe_fast(x, router, g, u, dn, k), 40)
            fl = 2 * n * (k + 1) * 3 * f * d
            row = dict(kind="moe_layer", fmt=fmt, n=n, us=t * 1e6, tflops=fl / t / 1e12)
            if n == 2048:
                tr = bench(lambda: ref_ops.moe(x, router, g, u, dn, k), 5)
                row.update(ref_us=tr * 1e6, speedup=tr / t)
            res["rows"].append(row)
            print(json.dumps(row), flush=True)


def tune_attn(res, quick):
    import torch
    from oops.kernels.attn_prefill import attn_prefill
    from oops.model import fast_moe  # noqa: F401  (registers memeff)
    from oops.model.registry import _IMPLS
    memeff = _IMPLS["attn_prefill"][("memeff", None)]
    H, KVH, D = 16, 2, 256
    best = None
    pts = [(4096, 0), (4096, 28672), (8192, 0), (2048, 126976)]
    cands = [dict(BM=bm, BN=bn, num_warps=nw, num_stages=ns) for bm, bn, nw, ns in
             itertools.product((32, 64, 128), (16, 32, 64), (4, 8), (1, 2, 3))
             if (bm * D * 2 + ns * 2 * bn * D * 2) <= 96 * 1024 and not (quick and ns == 3)]
    times = {}
    for T, s0 in pts[:2]:
        L = s0 + T
        kc = torch.randn(1, KVH, L, D, device="cuda").half()
        vc = torch.randn(1, KVH, L, D, device="cuda").half()
        q = torch.randn(1, T, H, D, device="cuda").half()
        for c in cands:
            key = tuple(sorted(c.items()))
            try:
                times.setdefault(key, 0.0)
                times[key] += bench(lambda: attn_prefill(q, kc, vc, s0, D ** -0.5, cfg=c), 30)
            except Exception as e:  # noqa: BLE001
                times[key] = float("inf")
                if "resource" not in str(e):
                    print("  attn cfg", c, "error", str(e)[:120], flush=True)
        del kc, vc, q
    best = dict(min(times, key=times.get))
    for T, s0 in pts:
        L = s0 + T
        kc = torch.randn(1, KVH, L, D, device="cuda").half()
        vc = torch.randn(1, KVH, L, D, device="cuda").half()
        q = torch.randn(1, T, H, D, device="cuda").half()
        t = bench(lambda: attn_prefill(q, kc, vc, s0, D ** -0.5, cfg=best), 40)
        st = torch.full((1,), s0, device="cuda")
        tm = bench(lambda: memeff(q, kc, vc, st, D ** -0.5), 10)
        fl = 4 * T * (s0 + (T + 1) / 2) * H * D
        row = dict(kind="attn", T=T, s0=s0, cfg=best, us=t * 1e6, tflops=fl / t / 1e12, memeff_us=tm * 1e6,
                   memeff_tflops=fl / tm / 1e12)
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
        del kc, vc, q
        torch.cuda.empty_cache()
    return {f"D{D}G{H // KVH}": best}


def bench_gdn(res):
    import torch
    from oops.model import ref_ops
    Hk, Hv, Dk, Dv = 16, 32, 128, 128
    for T in MS:
        q = torch.randn(1, T, Hk, Dk, device="cuda").half()
        k = torch.randn(1, T, Hk, Dk, device="cuda").half()
        v = torch.randn(1, T, Hv, Dv, device="cuda").half()
        g = -torch.rand(1, T, Hv, device="cuda")
        beta = torch.rand(1, T, Hv, device="cuda").half()
        S = torch.zeros(1, Hv, Dk, Dv, device="cuda")
        t = bench(lambda: ref_ops.gdn_chunked(q, k, v, g, beta, S), 40)
        row = dict(kind="gdn_fla", T=T, us=t * 1e6)
        res["rows"].append(row)
        print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer candidate configs")
    ap.add_argument("--no-write", action="store_true", help="do not write data/tuning/*.json")
    ap.add_argument("--parts", default="dense,grouped,moe,attn,gdn")
    ap.add_argument("--fmts", default="int4,int8")
    ap.add_argument("--tag", default="kernels")
    ap.add_argument("--models", default="35b,27b", help="dense shapes of these models")
    a = ap.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    import torch
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    parts = a.parts.split(",")
    fmts = a.fmts.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(started=time.strftime("%F %T"), args=vars(a), rows=[])
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock(), torch.no_grad():
        wait_gpu_free(4.0)
        res["clocks_start"] = clocks()
        A = torch.randn(8192, 8192, device="cuda").half()
        tp = bench(lambda: A @ A, 100)
        res["peak_fp16_tflops"] = 2 * 8192 ** 3 / tp / 1e12
        print("peak fp16 8192^3:", res["peak_fp16_tflops"], "TFLOPS;", res["clocks_start"], flush=True)
        del A
        tune = {}
        if "dense" in parts:
            shapes = [s_ for s_ in SHAPES_35B + SHAPES_27B if s_[0].split(".")[0] in a.models.split(",")]
            tune.update(tune_dense(res, a.quick, fmts, shapes))
        if "grouped" in parts:
            tune.update(tune_grouped(res, a.quick, fmts))
        if not a.no_write and tune:
            p = ROOT / "data/tuning/qgemm.json"
            old = json.loads(p.read_text()) if p.exists() else {}
            for k_, v_ in tune.items():
                old.setdefault(k_, {}).update(v_)
            p.write_text(json.dumps(old, indent=1))
            import oops.kernels.qgemm as QG
            QG._TUNE = None
        if "moe" in parts:
            bench_moe_layer(res, fmts)
        if "attn" in parts:
            at = tune_attn(res, a.quick)
            if not a.no_write:
                (ROOT / "data/tuning/attn_prefill.json").write_text(json.dumps(at, indent=1))
        if "gdn" in parts:
            bench_gdn(res)
        res["clocks_end"] = clocks()
    res["finished"] = time.strftime("%F %T")
    (OUT / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    write_md(res, OUT / f"{a.tag}.md")


def write_md(res, path):
    pk = res.get("peak_fp16_tflops", 0)
    L = [f"# prefill kernels ({res['started']}, clocks {res.get('clocks_start')}); fp16 8192^3 peak {pk:.0f} TFLOPS", ""]
    L += ["| fmt | layer | N | K | M | us | TFLOPS | % peak | cuBLAS fp16 TFLOPS | perm us | cfg |", "|" + "---|" * 11]
    for r in res["rows"]:
        if r["kind"] == "dense":
            L.append(f"| {r['fmt']} | {r['name']} | {r['N']} | {r['K']} | {r['M']} | {r['us']:.0f} | {r['tflops']:.1f} | "
                     f"{100 * r['tflops'] / pk:.0f}% | {r['cublas_tflops']:.1f} | {r['perm_us']:.0f} | {tuple(r['cfg'])} |")
    L += ["", "| kind | fmt | n / T | s0 | us | TFLOPS | ref us | speedup / cfg |", "|" + "---|" * 8]
    for r in res["rows"]:
        if r["kind"] == "grouped":
            L.append(f"| grouped {'gate/up+SwiGLU' if r['gated'] else 'down'} | {r['fmt']} | {r['n']} | | {r['us']:.0f} | "
                     f"{r['tflops']:.1f} | | {tuple(r['cfg'])} |")
        elif r["kind"] == "moe_layer":
            L.append(f"| moe layer | {r['fmt']} | {r['n']} | | {r['us']:.0f} | {r['tflops']:.1f} | "
                     f"{r.get('ref_us', 0):.0f} | {r.get('speedup', 0):.1f}x |")
        elif r["kind"] == "attn":
            L.append(f"| attn | fp16 | {r['T']} | {r['s0']} | {r['us']:.0f} | {r['tflops']:.1f} | {r['memeff_us']:.0f} | "
                     f"{r['memeff_us'] / r['us']:.1f}x |")
        elif r["kind"] == "gdn_fla":
            L.append(f"| gdn (FLA) | fp16 | {r['T']} | | {r['us']:.0f} | | | |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
