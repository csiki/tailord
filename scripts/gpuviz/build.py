#!/usr/bin/env python
"""Build the webapp bundle from a capture: data/gpuviz/<tag> -> webapp/gpuviz/data/<tag>/

    .venv/bin/python scripts/gpuviz/build.py --tag 4b_int8
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from oops.gpuviz.build import Builder, write_bundle  # noqa: E402
from oops.gpuviz import sim as SIM  # noqa: E402
import numpy as np  # noqa: E402


def build_scenarios(b, prefill=True):
    scs = [b.decode("plain", "Decode · plain (1 token/step)")]
    if any(k.startswith("k3|") for k in b.meta["programs"]):
        scs.append(b.decode("k3", "Decode · MTP-3 cycle (verify 4 + 3 drafts)"))
    if prefill:
        scs.append(b.prefill(f"Prefill · {b.meta['depth']} tokens"))
    return scs


def train_sim(tscs, f):
    """Global physics parameters from the training plain decode step; per-class factors from all training
    scenarios (the target dataset is never used)."""
    P0 = dict(SIM.PARAMS0, host_us=2.74)  # measured eager aten launch cost (hw/3090ti/constants.yaml)
    dec = [sc for sc in tscs if sc["kind"] == "decode"]
    pre = [sc for sc in tscs if sc["kind"] == "prefill"]
    # stage 1: memory / latency / issue parameters from the decode scenarios (bandwidth- and latency-bound kernels)
    P, loss = SIM.fit([L for sc in dec for L in sc["launches"]], f, P0=P0,
                      groups=[i for i, sc in enumerate(dec) for _ in sc["launches"]],
                      keys=[k for k in SIM.FIT_KEYS if k != "eta_tc"])
    # stage 2: tensor-core efficiency from the prefill GEMMs only (everything else frozen)
    if pre:
        gem = [L for sc in pre for L in sc["launches"] if L.get("flops") and L["family"] in ("gemm", "attn_prefill")]
        if gem:
            P, _ = SIM.fit(gem, f, P0=P, keys=["eta_tc"])
    cal = SIM.fit_classes([sc["launches"] for sc in tscs], P, f, shrink=0.5)
    # stage 3: host side of the eager prefill -- per-launch issue cost and the host work after each sync point --
    # from the training prefills' step times (the kernels themselves are fixed by now)
    if pre and any(L.get("sync_before") for sc in pre for L in sc["launches"]):
        from scipy.optimize import minimize
        meas = [sc["launches"][-1]["t1"] - sc["launches"][0]["t0"] for sc in pre]

        def lo(x):
            Q = dict(P, host_us=float(np.clip(x[0], 0.5, 30)), sync_us=float(np.clip(x[1], 0, 2000)))
            e = 0.0
            for sc, m in zip(pre, meas):
                pr = SIM.simulate_cal(sc["launches"], Q, f, True, cal)
                e += math.log((pr[-1]["t1"] - pr[0]["t0"]) / m) ** 2
            return e
        r = minimize(lo, [P["host_us"], 50.0], method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 1e-10})
        P = dict(P, host_us=float(np.clip(r.x[0], 0.5, 30)), sync_us=float(np.clip(r.x[1], 0, 2000)))
    return P, cal, loss


def run_sim(b, scs, cap, P, cal, train_id):
    f = b.clock_mhz * 1e-3
    report = {"params": P, "trained_on": train_id, "n_classes": len(cal), "scenarios": {}}
    for sc in scs:
        eager = sc["kind"] == "prefill"
        _, m0 = SIM.evaluate(sc["launches"], P, f, eager, None)
        pred, m = SIM.evaluate(sc["launches"], P, f, eager, cal)
        held = ("|" not in train_id and cap.name not in train_id.split(",")) or \
            ("|" in train_id and not train_id.endswith(sc["id"]))
        m["held_out"] = held
        m["physics_only"] = {k: m0[k] for k in ("kernel_mape", "kernel_wmape", "step_err", "spearman", "kernel_p90_ape")}
        m["physics_families"] = m0["families"]
        report["scenarios"][sc["id"]] = m
        copies = []
        for L, pr in zip(sc["launches"], pred):
            c = {k: v for k, v in L.items() if k not in ("cta_off", "cta_n", "util")}
            c.update(t0=pr["t0"], t1=pr["t1"], dur=pr["t1"] - pr["t0"])
            sm, s0, e0 = SIM.placement(L, pr, max_seg=20000)
            c["_cta"] = (sm, s0, e0, np.arange(len(sm), dtype=np.uint32))
            copies.append(c)
        ssc = b._finish({"id": sc["id"] + "_sim", "probe_overhead": 0}, copies)
        sc["sim"] = {"launches": [{"t0": c["t0"], "t1": c["t1"], "cta_off": c["cta_off"], "cta_n": c["cta_n"]}
                                  for c in copies],
                     "timeline": ssc["timeline"], "_cta": ssc["_cta"], "n_cta": ssc["n_cta"], "metrics": m,
                     "params": P, "trained_on": train_id,
                     "err_txt": f"step {m['step_err']*100:+.1f}%, kernel wMAPE {m['kernel_wmape']*100:.1f}% "
                                f"({'held-out' if held else 'fit'}, trained on {train_id})"}
        p0 = m["physics_only"]
        print(f"sim {sc['id']:13s} {'HELD-OUT' if held else 'fit     '} step {m['step_pred_ns']/1e6:8.3f} vs "
              f"{m['step_meas_ns']/1e6:8.3f} ms ({m['step_err']*100:+.1f}%)  kernel MAPE {m['kernel_mape']*100:5.1f}% "
              f"wMAPE {m['kernel_wmape']*100:5.1f}% p90 {m['kernel_p90_ape']*100:5.1f}% rho {m['spearman']:.3f} | "
              f"physics-only step {p0['step_err']*100:+.1f}% wMAPE {p0['kernel_wmape']*100:.1f}% | "
              f"roofline step {m['roofline_step_err']*100:+.1f}% MAPE {m['roofline_kernel_mape']*100:.1f}%")
        for fam, v in sorted(m["families"].items(), key=lambda x: -x[1]["meas_ns"]):
            print(f"      {fam:12s} n={v['n']:4d} meas {v['meas_ns']/1e3:9.1f} us pred {v['pred_ns']/1e3:9.1f} us "
                  f"err {v['err']*100:+6.1f}%  mape {v['mape']*100:5.1f}%  (physics {m['physics_families'][fam]['err']*100:+.1f}%)")
    print("params", {k: round(v, 3) for k, v in P.items()})
    (cap / "sim_report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="4b_int8")
    ap.add_argument("--label", default="Qwen3.5-4B int8 · tailord maxtps")
    ap.add_argument("--no-prefill", action="store_true")
    ap.add_argument("--train-tag", help="capture to fit the simulator on (held-out evaluation on --tag)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    cap = ROOT / "data/gpuviz" / a.tag
    t0 = time.time()
    b = Builder(cap)
    scs = build_scenarios(b, not a.no_prefill)
    f = b.clock_mhz * 1e-3
    if a.train_tag and a.train_tag != a.tag:
        tscs = []
        for tt in a.train_tag.split(","):
            tscs += build_scenarios(Builder(ROOT / "data/gpuviz" / tt), not a.no_prefill)
        P, cal, _ = train_sim(tscs, f)
        train_id = a.train_tag
    else:
        P, cal, _ = train_sim(scs[:1], f)  # self: physics fit on plain only, classes from plain only
        train_id = f"{a.tag}|decode_plain"
    run_sim(b, scs, cap, P, cal, train_id)
    model = {"name": a.label, "path": b.meta["model"], "precision": b.meta["precision"],
             "layers": b.meta.get("layers"), "depth": b.meta["depth"],
             "config": {k: v for k, v in b.cfg.get("text_config", b.cfg).items() if isinstance(v, (int, float, str))}}
    out = ROOT / "webapp/gpuviz/data" / a.tag
    if a.no_write:
        return
    write_bundle(scs, b, out, model)
    for sc in scs:
        print(f"{sc['id']}: {sc['n_launches']} launches, {sc['n_cta']} CTA segs, {sc['t_total']/1e6:.3f} ms, "
              f"probe overhead {sc['probe_overhead']*100:+.2f}%")
    print(f"bundle -> {out} in {time.time()-t0:.1f} s")


if __name__ == "__main__":
    main()
