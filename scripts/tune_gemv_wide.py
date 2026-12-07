"""Multi-column (verify width B = 1..8) GEMV tuning for the MTP-k fast path; prints % of DRAM SOL per width.

For every GEMV shape of the main model / MTP head and every B, times the default heuristic config and a joint
search over the CUDA-core variant (R, TC, num_warps, split-K) and the tensor-core variant (R, V, num_warps, split-K),
each call reading a different weight copy from a rotating >= 96 MB set (DRAM-cold, like a decode step). Best configs
go to data/tuning/fast_gemv.json (keys as FastModel._gemv builds them).

    .venv/bin/python scripts/run_locked.py scripts/tune_gemv_wide.py --B 1,2,3,4,5,6,7,8 [--dry] [--match int4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TUNE = ROOT / "data/tuning/fast_gemv.json"
BW = 951.5e9

# (fmt, N, K, gate, norm, res): Qwen3.5-4B main model + MTP head (+ reduced draft head)
SHAPES_4B = [("int4", 12352, 2560, 0, 1, 0), ("int4", 10240, 2560, 0, 1, 0), ("int4", 2560, 4096, 0, 0, 1),
          ("int4", 9216, 2560, 1, 1, 0), ("int4", 2560, 9216, 0, 0, 1), ("int4", 2560, 5120, 0, 0, 0),
          ("int8", 248320, 2560, 0, 1, 0), ("int8", 24576, 2560, 0, 1, 0), ("int8", 98304, 2560, 0, 1, 0)]
# Qwen3.6-35B-A3B non-expert projections (d = 2048): GDN in_proj (qkvz + ba), gated-attention qkv, out_proj
# (GDN and attention, 4096 -> 2048), MTP fc, lm_head (experts / shared expert: oops.kernels.moe_fused)
SHAPES_35B = [("int4", 12352, 2048, 0, 1, 0), ("int4", 9216, 2048, 0, 1, 0), ("int4", 2048, 4096, 0, 0, 1),
              ("int4", 2048, 4096, 0, 0, 0), ("int8", 248320, 2048, 0, 1, 0),
              ("int8", 24576, 2048, 0, 1, 0), ("int4", 24576, 2048, 0, 1, 0)]  # ranked draft head (int8 / OOPS_DRAFT_FMT=int4)
# Qwen3.5-4B int8 RTN build (tailord-...-sa-maxtps): every linear int8 per-channel (lm_head / draft head as above)
SHAPES_4B8 = [("int8", 12352, 2560, 0, 1, 0), ("int8", 10240, 2560, 0, 1, 0), ("int8", 2560, 4096, 0, 0, 1),
              ("int8", 9216, 2560, 1, 1, 0), ("int8", 2560, 9216, 0, 0, 1), ("int8", 2560, 5120, 0, 0, 0),
              ("int8", 248320, 2560, 0, 1, 0), ("int8", 24576, 2560, 0, 1, 0), ("int4", 24576, 2560, 0, 1, 0)]
SHAPES = SHAPES_4B + SHAPES_35B
# per-step GEMV counts for the summary: (model, key prefix up to |B, suffix after |B<n>) -> count per step.
# 4B: 32 layers (24 GDN + 8 attention); 35B: 40 layers (30 GDN + 10 attention), experts excluded.
COUNTS = {"4b": {("int4|g128|N12352|K2560", "gate0|norm1|res0"): 24, ("int4|g128|N10240|K2560", "gate0|norm1|res0"): 8,
                 ("int4|g128|N2560|K4096", "gate0|norm0|res1"): 32, ("int4|g128|N9216|K2560", "gate1|norm1|res0"): 32,
                 ("int4|g128|N2560|K9216", "gate0|norm0|res1"): 32, ("int8|g0|N248320|K2560", "gate0|norm1|res0"): 1},
          "35b": {("int4|g128|N12352|K2048", "gate0|norm1|res0"): 30, ("int4|g128|N9216|K2048", "gate0|norm1|res0"): 10,
                  ("int4|g128|N2048|K4096", "gate0|norm0|res1"): 40, ("int8|g0|N248320|K2048", "gate0|norm1|res0"): 1},
          "4b8": {("int8|g0|N12352|K2560", "gate0|norm1|res0"): 24, ("int8|g0|N10240|K2560", "gate0|norm1|res0"): 8,
                  ("int8|g0|N2560|K4096", "gate0|norm0|res1"): 32, ("int8|g0|N9216|K2560", "gate1|norm1|res0"): 32,
                  ("int8|g0|N2560|K9216", "gate0|norm0|res1"): 32, ("int8|g0|N248320|K2560", "gate0|norm1|res0"): 1}}


def wa_candidates(fmt, N, K, norm, words, acc16="norm"):
    """Weights-as-A grid (gemv_mmaa_kernel). Pruned from the 2026-11-02 sweeps: STAGES / PF / coalesced cp.async
    / the sz L2 prefetch PS never won; R = 2 only with all warps along N; fp16 accumulate only for RMSNorm inputs (normalized x)."""
    import triton
    out = []
    accs = {"norm": (int(norm),), "0": (0,), "both": (0, 1) if norm else (0,)}[acc16]
    for nw_, wk in ((4, 1), (8, 1), (2, 2), (4, 2), (4, 4), (8, 4), (8, 8)):
        for R in ((1, 2) if wk == 1 else (1,)):
            for V in (4, 8):
                if words % (4 * V * wk):
                    continue
                ntile = triton.cdiv(N, R * 16 * nw_ // wk)
                for sp in (1, 2, 4, 8):
                    if ntile * sp > 4096 or (sp > 1 and ntile * sp // 2 >= 700):
                        continue
                    for gp in ((0, 1) if fmt == "int4" and V == 4 else (0,)):
                        for xr in ((0, 2) if norm and sp == 1 else (0,)):
                            for acc in accs:
                                out.append(dict(MMA=True, WA=1, R=R, V=V, TR=8, TC=4, num_warps=nw_, WK=wk,
                                                SPLIT_K=sp, GP=gp, XR=xr, ACC16=acc, CH=4))
    return out


def key_of(fmt, N, K, B, gate, norm, res):
    g = 0 if fmt == "int8" else 128
    return f"{fmt}|g{g}|N{N}|K{K}|B{B}|gate{gate}|norm{norm}|res{res}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--match", default="")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--model", default="4b", choices=["4b", "35b", "all", "4b8"])
    ap.add_argument("--acc16", default="norm", choices=["norm", "0", "both"],
                    help="weights-as-A fp16 accumulate: on for RMSNorm inputs (norm), never (0: fp32 accumulate, "
                         "exact int8 products), or both searched")
    ap.add_argument("--space", default="wa", choices=["wa", "full"],
                    help="wa: weights-as-A mma grid + CUDA-core grid at B <= 2 + table/default; full: + legacy mma grid")
    ap.add_argument("--keep-better", action="store_true", default=True,
                    help="keep an existing table entry if it times faster")
    ap.add_argument("--out", type=Path, default=ROOT / "data/measurements/gemv_wide.json")
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch
    import triton

    from oops.bench.harness import measure
    from oops.kernels.gemv import EPW, default_config, gemv
    from oops.kernels.quant import quantize
    table = json.loads(TUNE.read_text()) if TUNE.exists() else {}
    Bs = [int(b) for b in a.B.split(",")]
    torch.manual_seed(0)
    report = []
    shapes = {"4b": SHAPES_4B, "35b": SHAPES_35B, "all": SHAPES, "4b8": SHAPES_4B8}[a.model]
    for fmt, N, K, gate, norm, res in shapes:
        if a.match and a.match not in key_of(fmt, N, K, 1, gate, norm, res):
            continue
        g = 128 if fmt == "int4" else None
        mk = lambda: quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt,  # noqa: E731
                              group=g or 128, sym=False)
        w0 = mk()
        nb = w0.nbytes() * (2 if gate else 1)
        copies = max(2, -(-(96 << 20) // nb))
        ws = [(w0, mk() if gate else None)] + [(mk(), mk() if gate else None) for _ in range(copies - 1)]
        nw = torch.rand(K, device="cuda", dtype=torch.float16) + 0.5 if norm else None
        words = K // EPW[fmt]
        sol = nb / BW * 1e6
        for B in Bs:
            key = key_of(fmt, N, K, B, gate, norm, res)
            x = torch.randn(B, K, device="cuda", dtype=torch.float16)
            out = torch.empty(B, N, device="cuda", dtype=torch.float16)
            r = torch.randn(B, N, device="cuda", dtype=torch.float16) if res else None

            def mkfn(cfg):
                it = iter(range(1 << 30))

                def fn():
                    w, gg = ws[next(it) % copies]
                    gemv(x, w, gate=gg, norm_w=nw, residual=r, out=out, config=cfg)
                try:
                    fn()
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    return None
                return fn

            def tm(cfgs):
                fns = {i: f for i, f in enumerate(mkfn(c) for c in cfgs) if f is not None}
                o = [float("inf")] * len(cfgs)
                if fns:
                    rs = measure(fns, reps=30, warmup=2, min_warmup_ms=5, flush_l2=False, use_cuda_graph=True,
                                 inner=copies, guard=False, interleave=True)
                    for i in fns:
                        o[i] = rs[i].stats["median_ms"] * 1e3
                return o

            base = default_config(fmt, N, K, B, g or 128, rmsnorm=bool(norm))
            cands = [dict(base)]
            for R in (1, 2, 4) if (B <= 2 or a.space == "full") else ():
                for TC in (8, 16, 32):
                    if words % (4 * TC):
                        continue
                    for nw_ in (2, 4, 8):
                        BN = R * (32 // TC) * nw_
                        ntile = triton.cdiv(N, BN)
                        for sp in (1, 2, 4):
                            if ntile * sp > 2048 or (sp > 1 and ntile * sp // 2 >= 400):
                                continue
                            cands.append(dict(MMA=False, R=R, V=4, TC=TC, TR=32 // TC, num_warps=nw_, SPLIT_K=sp))
            if B >= 2 and fmt != "fp16":  # weights-as-A tensor-core variant
                cands += wa_candidates(fmt, N, K, bool(norm), words, a.acc16)
            if B >= 2 and fmt != "fp16" and a.space == "full":
                for R in (1, 2, 4):
                    for V in (4, 8):
                        if words % (4 * V):
                            continue
                        for nw_ in (2, 4, 8):
                            ntile = triton.cdiv(N, R * 8 * nw_)
                            for sp in (1, 2, 4, 8):
                                if ntile * sp > 4096 or (sp > 1 and ntile * sp // 2 >= 700):
                                    continue
                                for pd in (0, 1, 2):
                                    cands.append(dict(MMA=True, R=R, V=V, TR=8, TC=4, num_warps=nw_, SPLIT_K=sp,
                                                      PD=pd))
            old = table.get(key)
            if old:
                cands.append(dict(old))
            t = tm(cands)
            bi = min(range(len(cands)), key=lambda i: t[i])
            best, tb = cands[bi], t[bi]
            t_def, t_old = t[0], (t[-1] if old else t[0])
            if old and tb > t_old / 1.03:  # benchmark protocol: a new config must be >= 3% faster than the kept one
                best, tb = dict(old), t_old
            report.append(dict(key=key, B=B, sol_us=sol, default_us=t_def, old_us=t_old, best_us=tb, best=best))
            print(f"{key}: SOL {sol:.1f} us | default {t_def:.1f} ({sol / t_def:.0%}) | old {t_old:.1f} | "
                  f"best {tb:.1f} ({sol / tb:.0%}) {best}", flush=True)
            table[key] = best
            if not a.dry:
                TUNE.write_text(json.dumps(table, indent=1, sort_keys=True))
        del ws
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(a.out.read_text()) if a.out.exists() else []
    a.out.write_text(json.dumps(prev + report, indent=1))
    # summary: % SOL of the whole verify GEMV set per width (default config vs best)
    import collections
    for model, cnt in COUNTS.items():
        tot = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
        for r in report:
            pre, rest = r["key"].split("|B")
            c = cnt.get((pre, rest.split("|", 1)[1]), 0)
            tot[r["B"]][0] += c * r["sol_us"]
            tot[r["B"]][1] += c * r["best_us"]
            tot[r["B"]][2] += c * r["old_us"]
        for B in sorted(tot):
            s, t, o = tot[B]
            if s:
                print(f"{model} verify GEMVs B={B}: {t / 1e3:.3f} ms vs SOL {s / 1e3:.3f} ms ({s / t:.0%}); "
                      f"previous table {o / 1e3:.3f} ms ({s / o:.0%})")

if __name__ == "__main__":
    main()
