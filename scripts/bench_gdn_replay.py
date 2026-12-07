"""gdn_step_replay microbench at Qwen3.5/3.6 GDN dims (HK 16, HV 32, DK = DV = 128): time per layer vs (rep, T) and
config. SOL = state read + write once.

    .venv/bin/python scripts/bench_gdn_replay.py --T 1,4 --rep 1,4 --cfg '[{}, {"block_v": 8}]' [--impl chunk]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HK, HV, DK, DV, KC, BW = 16, 32, 128, 128, 4, 929.6e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="1,4")
    ap.add_argument("--rep", default="1,4")
    ap.add_argument("--cfg", default="[{}]")
    ap.add_argument("--layers", type=int, default=30)
    a = ap.parse_args()
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        run(a)


def run(a):
    import torch

    from oops.bench.harness import measure
    from oops.kernels import step as K
    C = 2 * HK * DK + HV * DV
    lay = []
    for _ in range(a.layers):
        lay.append(dict(ring=torch.randn(int(os.environ.get("RS", 16)), C, device="cuda").half(), S=torch.randn(HV, DK, DV, device="cuda") * 0.1,
                        pr=torch.randn(K.PR_SLOTS, K.pr_width(HK, HV, DK, DV), device="cuda") * 0.1,
                        cw=torch.randn(C, KC, device="cuda").half() * 0.3, alog=torch.randn(HV, device="cuda"),
                        dtb=torch.randn(HV, device="cuda"), nw=torch.rand(DV, device="cuda") + 0.5,
                        ws=K.GdnStepWorkspace(HV, DV, T=8)))
    evict = torch.zeros(16 << 20, device="cuda") if os.environ.get("EVICT") else None
    pos = torch.tensor([int(os.environ.get("POS", 100))], device="cuda", dtype=torch.int32)
    for T in [int(t) for t in a.T.split(",")]:
        for rp in [int(r) for r in a.rep.split(",")]:
            rep = torch.tensor([rp], device="cuda", dtype=torch.int32)
            projs = [torch.randn(T, C + HV * DV + 2 * HV, device="cuda").half() for _ in range(a.layers)]
            out = torch.empty(T, HV * DV, device="cuda").half()
            fns = {}
            cfgs = json.loads(a.cfg)
            for ci, cfg in enumerate(cfgs):
                cfg = dict(cfg)
                fnk = getattr(K, cfg.pop("fn", "gdn_step_replay"))
                it = iter(range(1 << 30))

                def fn(cfg=cfg, it=it, fnk=fnk):
                    j = next(it) % a.layers
                    if evict is not None:
                        evict.add_(1)  # 64 MB pass: L2 (and the kernel code in it) cold, like a decode graph
                    L, proj = lay[j], projs[j]
                    fnk(proj[:, :C], proj[:, C:C + HV * DV], proj[:, C + HV * DV + HV:], proj[:, C + HV * DV:C + HV * DV + HV],
                        pos, rep, L["ring"], L["pr"], L["S"], L["cw"], L["alog"], L["dtb"], L["nw"], out=out, ws=L["ws"],
                        HK=HK, HV=HV, DK=DK, DV=DV, **cfg)
                fn()
                fns[ci] = fn
            torch.cuda.synchronize()
            rs = measure(fns, reps=30, warmup=3, min_warmup_ms=20, flush_l2=False, use_cuda_graph=True,
                         inner=a.layers, guard=False, interleave=True)
            sol = HV * DK * DV * 4 * 2 / BW * 1e6
            for ci, cfg in enumerate(cfgs):
                t = rs[ci].stats["median_ms"] * 1e3
                print(f"T{T} rep{rp} {cfg}: {t:6.2f} us  SOL {sol:5.2f}  {sol / t:5.1%}", flush=True)


if __name__ == "__main__":
    main()
