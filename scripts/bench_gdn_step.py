"""gdn_step (oops.kernels.step) at Qwen3.5-4B dims: time per layer vs state SOL (read once, write T times).

    .venv/bin/python scripts/bench_gdn_step.py --cfg '[{}, {"block_v": 32, "num_warps": 4}]'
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
HK, HV, DK, DV, KC, BW = 16, 32, 128, 128, 4, 951.5e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", default="1,2")
    ap.add_argument("--cfg", default="[{}]")
    ap.add_argument("--layers", type=int, default=24)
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
        lay.append(dict(ring=torch.randn(5, C, device="cuda").half(), S=torch.randn(2, HV, DK, DV, device="cuda") * 0.1,
                        cw=torch.randn(C, KC, device="cuda").half() * 0.3, alog=torch.randn(HV, device="cuda"),
                        dtb=torch.randn(HV, device="cuda"), nw=torch.rand(DV, device="cuda") + 0.5,
                        ws=K.GdnStepWorkspace(HV, DV)))
    pos = torch.tensor([100], device="cuda", dtype=torch.int32)
    cur = torch.zeros(1, device="cuda", dtype=torch.int32)
    for T in [int(t) for t in a.T.split(",")]:
        proj = torch.randn(T, C + HV * DV + 2 * HV, device="cuda").half()
        out = torch.empty(T, HV * DV, device="cuda").half()
        fns = {}
        cfgs = json.loads(a.cfg)
        for ci, cfg in enumerate(cfgs):
            it = iter(range(1 << 30))

            def fn(cfg=cfg, it=it):
                L = lay[next(it) % a.layers]
                K.gdn_step(proj[:, :C], proj[:, C:C + HV * DV], proj[:, C + HV * DV + HV:], proj[:, C + HV * DV:C + HV * DV + HV],
                           pos, cur, L["ring"], L["S"], L["cw"], L["alog"], L["dtb"], L["nw"], out=out, ws=L["ws"],
                           HK=HK, HV=HV, DK=DK, DV=DV, **cfg)
            fn()
            fns[ci] = fn
        torch.cuda.synchronize()
        rs = measure(fns, reps=30, warmup=3, min_warmup_ms=20, flush_l2=False, use_cuda_graph=True, inner=a.layers,
                     guard=False, interleave=True)
        sol = HV * DK * DV * 4 * (1 + T) / BW * 1e6
        for ci, cfg in enumerate(cfgs):
            t = rs[ci].stats["median_ms"] * 1e3
            print(f"T{T} {cfg}: {t:6.2f} us  SOL {sol:5.2f}  {sol / t:5.1%}", flush=True)


if __name__ == "__main__":
    main()
