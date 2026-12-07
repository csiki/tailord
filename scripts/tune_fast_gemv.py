"""Tune the CUDA-core GEMV configs of the fast decode path (data/tuning/fast_gemv.json) on synthetic weights.

Unlike FastModel.tune (one weight copy, so a 5 MB matrix is partly L2-resident across calls), every call here
reads a different weight copy from a rotating set of >= 96 MB, i.e. the DRAM-cold situation of a real decode
step. Stage 1: tile shape (R, TC, num_warps) at an automatic split-K (>= ~192 CTAs); stage 2: split-K
{1, 2, 4, 8} around the 3 best tiles. Keys default to the ones already in the table.

    .venv/bin/python scripts/tune_fast_gemv.py                      # all keys in the table
    .venv/bin/python scripts/tune_fast_gemv.py --match 'int4|g128|N9216' --dry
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


def parse(key):
    f = key.split("|")
    return dict(fmt=f[0], group=int(f[1][1:]), N=int(f[2][1:]), K=int(f[3][1:]), B=int(f[4][1:]),
                gate=int(f[5][4:]), norm=int(f[6][4:]), res=int(f[7][3:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="")
    ap.add_argument("--keys", default="", help="comma list of extra keys")
    ap.add_argument("--dry", action="store_true", help="print, do not write the table")
    ap.add_argument("--max-n", type=int, default=20000, help="skip larger N (lm_head: tuned by FastModel.tune)")
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch
    import triton

    from oops.bench.harness import measure
    from oops.kernels.gemv import EPW, gemv
    from oops.kernels.quant import quantize
    table = json.loads(TUNE.read_text()) if TUNE.exists() else {}
    keys = [k for k in table if a.match in k] + [k for k in a.keys.split(",") if k]
    torch.manual_seed(0)
    for key in keys:
        s = parse(key)
        if s["N"] > a.max_n:
            continue
        fmt, N, K, B = s["fmt"], s["N"], s["K"], s["B"]
        mk = lambda: quantize(torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02, fmt,  # noqa: E731
                              group=s["group"] or 128, sym=False)
        w0 = mk()
        nb = w0.nbytes() * (2 if s["gate"] else 1)
        copies = max(4, -(-(96 << 20) // nb))
        ws = [(w0, mk() if s["gate"] else None)] + [(mk(), mk() if s["gate"] else None) for _ in range(copies - 1)]
        x = torch.randn(B, K, device="cuda", dtype=torch.float16)
        out = torch.empty(B, N, device="cuda", dtype=torch.float16)
        nw = torch.rand(K, device="cuda", dtype=torch.float16) + 0.5 if s["norm"] else None
        r = torch.randn(B, N, device="cuda", dtype=torch.float16) if s["res"] else None
        words = K // EPW[fmt]

        def mkfn(cfg):
            it = iter(range(1 << 30))

            def fn():
                w, g = ws[next(it) % copies]
                gemv(x, w, gate=g, norm_w=nw, residual=r, out=out, config=cfg)
            try:
                fn()
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001  (tile does not divide K, too many registers, ...)
                return None
            return fn

        def tm(cfgs):
            """Interleaved timing (us per call) of a list of configs; inf for invalid ones."""
            fns = {i: f for i, f in enumerate(mkfn(c) for c in cfgs) if f is not None}
            out_ = [float("inf")] * len(cfgs)
            if fns:
                rs = measure(fns, reps=30, warmup=2, min_warmup_ms=5, flush_l2=False, use_cuda_graph=True,
                             inner=copies, guard=False, interleave=True)
                for i in fns:
                    out_[i] = rs[i].stats["median_ms"] * 1e3
            return out_

        def auto_split(R, TC, nw_):
            ntile = triton.cdiv(N, R * (32 // TC) * nw_)
            KT = words // (4 * TC)
            sp = 1
            while ntile * sp < 192 and sp * 2 <= KT // 2:
                sp *= 2
            return sp
        cands = []
        for R in (1, 2, 4):
            for TC in (8, 16, 32):
                if words % (4 * TC):
                    continue
                for nw_ in (2, 4, 8):
                    for pd in (0, 1):
                        cands.append(dict(MMA=False, R=R, V=4, TC=TC, TR=32 // TC, num_warps=nw_,
                                          SPLIT_K=auto_split(R, TC, nw_), PD=pd))
        res = sorted(zip(tm(cands), range(len(cands))))
        top = [cands[i] for _, i in res[:4]]
        cands2 = top + [dict(c0, SPLIT_K=sp) for c0 in top for sp in (1, 2, 4, 8) if sp != c0["SPLIT_K"]]
        old = table.get(key)
        if old:
            cands2.append(old)
        t2 = tm(cands2)
        bi = min(range(len(cands2)), key=lambda i: t2[i])
        best_t, best = t2[bi], cands2[bi]
        t_old = t2[-1] if old else float("nan")
        sol = nb / BW * 1e6
        print(f"{key}: old {t_old:.2f} us ({sol / t_old:.0%}) -> {best_t:.2f} us ({sol / best_t:.0%})  {best}",
              flush=True)
        table[key] = best
        del ws
        torch.cuda.empty_cache()
        if not a.dry:
            TUNE.write_text(json.dumps(table, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
