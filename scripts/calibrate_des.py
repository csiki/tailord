#!/usr/bin/env python
"""Calibrate and validate the megakernel DES (oops.perf.des) against traced megakernel runs.

For each config: untraced step time (CUDA events, L2 flushed, median of reps) + traced launches
(%globaltimer per task). The DES parameters are fitted on the TRAIN configs only and evaluated on
all of them; held-out configs measure prediction error.

    timeout 3600 .venv/bin/python scripts/calibrate_des.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from oops.bench.gpu_lock import gpu_lock  # noqa: E402

# (fmt, n_ctas, num_warps, pf, fused, train, tasks_up, tasks_down, row_align)
CONFIGS = [
    ("int4", 84, 8, 0, 1, True, 72, 80, 32),
    ("fp16", 84, 8, 0, 1, True, 72, 80, 32),
    ("int4", 84, 8, 0, 1, False, 84, 84, 2),
    ("int4", 64, 8, 0, 1, False, 64, 64, 2),
    ("int4", 84, 8, 0, 0, False, 72, 80, 32),
    ("int4", 84, 8, 2, 1, False, 72, 80, 32),
    ("fp16", 84, 8, 0, 1, False, 84, 84, 2),
    ("fp16", 84, 8, 0, 0, False, 72, 80, 32),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--trace-reps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--configs", default=None, help="JSON list of [fmt, n_ctas, num_warps, pf, fused, train, tasks_up, tasks_down, row_align]")
    a = ap.parse_args()
    cfgs = [tuple(c) for c in json.loads(a.configs)] if a.configs else CONFIGS
    with gpu_lock():
        import numpy as np
        import pandas as pd
        import torch

        from oops.bench import store
        from oops.bench.harness import flush_l2_cache, measure
        from oops.megakernel import trace as T
        from oops.megakernel.chain import make_layers
        from oops.megakernel.interp import MegaKernel, DEFAULT_CFG
        from oops.megakernel.schedule import build_mlp_chain, schedule
        from oops.perf import des

        cases = []
        layers_by = {}
        for (fmt, C, nw, pf, fused, train, tu, td, al) in cfgs:
            if fmt not in layers_by:
                layers_by.clear()
                torch.cuda.empty_cache()
                layers_by[fmt] = make_layers(fmt, 2560, 9216, a.layers, seed=1)
            layers = layers_by[fmt]
            x = torch.randn(2560, device="cuda").half()
            cb = build_mlp_chain(layers, x, tasks_per_stage=C, fused=bool(fused), pf_steps=pf, tasks_up=tu,
                                 tasks_down=td, row_align=al)
            sch = schedule(cb.ir, C)
            mk = MegaKernel(cb.ir, sch, num_warps=nw)
            r = measure(mk, reps=a.reps, flush_l2=True)
            mk.check()
            mkt = MegaKernel(cb.ir, sch, num_warps=nw, trace=True)
            tls = []
            for i in range(a.trace_reps + 2):
                flush_l2_cache()
                mkt()
                mkt.check()
                if i >= 2:
                    tls.append(T.timeline(mkt))
            spans = [t.t_end.max() for t in tls]
            tl = tls[int(np.argsort(spans)[len(spans) // 2])]
            name = f"{fmt} c{C} w{nw} pf{pf} {'fused' if fused else 'unfused'} up{tu}/dn{td}"
            step_us = r.stats["median_ms"] * 1e3
            print(f"{name}: step {step_us:.1f} us, traced makespan {np.median(spans):.1f} us "
                  f"({len(cb.ir.tasks)} tasks), {cb.weight_bytes / step_us / 1e3:.0f} GB/s", flush=True)
            cfg = DEFAULT_CFG[fmt]
            reg = cfg["R"] * cfg["TR"] * cfg["WN"] * cfg["V"] * cfg["TC"] * cfg["WK"] * 4
            cases.append(dict(name=name, train=train, ir=cb.ir, sch=sch, tl=tl, span=float(np.median(spans)),
                              step_us=step_us, reg=reg, weight_bytes=cb.weight_bytes))
            del mk, mkt
        # ---- calibrate on the train cases
        p0 = des.DESParams(reg_tile_bytes=cases[0]["reg"])
        train = [(c["ir"], c["sch"], c["tl"], c["span"]) for c in cases if c["train"]]
        p, _ = des.calibrate(train, p0, iters=a.iters)
        # launch + prologue offset: untraced step time - traced makespan, on train cases
        off = float(np.median([c["step_us"] - c["span"] for c in cases if c["train"]]))
        rows = []
        for c in cases:
            sim = des.simulate(c["ir"], c["sch"], p)
            rep = des.compare(sim, c["tl"], c["span"])
            pred_step = sim.makespan * 1e6 + off
            rows.append({"config": c["name"], "train": c["train"], "step_meas_us": c["step_us"],
                         "step_pred_us": pred_step, "step_err": (pred_step - c["step_us"]) / c["step_us"],
                         **rep, "gbps_meas": c["weight_bytes"] / c["step_us"] / 1e3})
        df = pd.DataFrame(rows)
        pd.set_option("display.width", 250)
        print(df.drop(columns=["makespan_meas_us", "makespan_pred_us"]).round(4).to_string(index=False))
        print("params:", json.dumps(des.params_dict(p), default=float), "launch offset us:", round(off, 2))
        out = df.copy()
        out["params"] = json.dumps(des.params_dict(p), default=float)
        out["offset_us"] = off
        print("stored", store.append(out, "des_calibration"))
        os.makedirs("data/measurements/megakernel_traces", exist_ok=True)
        with open("data/measurements/megakernel_traces/des_params.json", "w") as f:
            json.dump({"params": des.params_dict(p), "launch_offset_us": off}, f, indent=1, default=float)
        for c in cases:
            c["tl"].to_parquet(f"data/measurements/megakernel_traces/{c['name'].replace(' ', '_').replace('/', '-')}.parquet")


if __name__ == "__main__":
    sys.exit(main())
