"""P1 microbenchmark suite runner -> measurement store + L0 constants sheet.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_microbench.py --full --out hw/3090ti/

--full refuses to run unless the GPU is exclusive (no foreign compute process, util < 5%).
--allow-shared overrides that and tags every result row contaminated.
--quick writes <out>/constants_quick.yaml (smoke test; never overwrites constants.yaml).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from oops.bench import env_fingerprint, store  # noqa: E402
from oops.bench.harness import default_guard  # noqa: E402
from oops.bench.microbench import BENCHES  # noqa: E402


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


TIMER_RES_MS = 1e-3  # observed CUDA-event quantum (~1 us): CIs below res_rel are not meaningful


def rate(row, col, spec=None, clock_scaled=False):
    """Entry for a rate column (higher is better) with 95% CI of the median.

    clock_scaled: spec is quoted at the 1860 MHz reference clock, so compare the SM-clock-normalized
    rate (`value_at_ref_clock`) against it.
    """
    v, lo, hi = row[col], row[col + "_lo"], row[col + "_hi"]
    e = {"value": _r(v), "ci95": [_r(lo), _r(hi)], "ci_rel": _r((hi - lo) / 2 / v),
         "res_rel": _r(TIMER_RES_MS / row.median_ms), "cv": _r(row.cv), "sm_mhz": _r(row.get("sm_mhz_med"), 0),
         "contaminated": bool(row.contaminated)}
    if clock_scaled:
        e["value_at_ref_clock"] = _r(row[col + "_smnorm"])
    if spec:
        e["spec"] = spec
        e["frac_of_spec"] = _r((e["value_at_ref_clock"] if clock_scaled else v) / spec, 3)
    return e


def timed(row, col):
    """Entry for a time-like column proportional to median_ms (lower is better)."""
    k = row[col] / row.median_ms
    return {"value": _r(row[col]), "ci95": [_r(row.ci_lo_ms * k), _r(row.ci_hi_ms * k)],
            "ci_rel": _r((row.ci_hi_ms - row.ci_lo_ms) / 2 / row.median_ms),
            "res_rel": _r(TIMER_RES_MS / row.median_ms), "cv": _r(row.cv),
            "sm_mhz": _r(row.get("sm_mhz_med"), 0), "contaminated": bool(row.contaminated)}


def plain(x):
    """Recursively convert numpy / str-subclass values to plain YAML-safe types."""
    if isinstance(x, dict):
        return {plain(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if x is None or type(x) in (bool, int, float, str):
        return x
    if hasattr(x, "item"):
        return x.item()
    return str(x)


def best(df, col, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    return df.loc[df[col].idxmax()] if len(df) else None


def build_constants(res: dict[str, pd.DataFrame]) -> dict:
    c = {}
    if (d := res.get("dram_vs_size")) is not None:
        c["dram"] = {f"{k}_gbps": rate(best(d, "gbps", kind=k), "gbps", 1008.0) for k in ("read", "write", "copy")}
        c["dram"]["note"] = "max over sizes, cold L2; spec 1008 GB/s"
    if (d := res.get("dram_vs_ctas")) is not None:
        peak = d.gbps.max()
        ok = d[d.gbps >= 0.9 * peak]
        c.setdefault("dram", {})["min_ctas_for_90pct_peak"] = int(ok.ctas.min())
        c["dram"]["read_gbps_by_ctas"] = {int(k): _r(v, 1) for k, v in d.groupby("ctas").gbps.max().items()}
    if (d := res.get("l2_bw")) is not None:
        c["l2"] = {"read_gbps": rate(best(d[d.footprint_bytes <= 4 << 20], "gbps"), "gbps"),
                   "gbps_by_footprint": {int(k): _r(v, 1) for k, v in zip(d.footprint_bytes, d.gbps)}}
    if (d := res.get("pointer_chase")) is not None:
        cg = d[d.cg].sort_values("footprint_bytes")
        l1 = d[~d.cg].sort_values("footprint_bytes").iloc[0]
        c.setdefault("l2", {})["hit_latency_ns"] = timed(cg[cg.footprint_bytes <= 1 << 20].iloc[-1], "latency_ns")
        c["l1_hit_latency_ns"] = timed(l1, "latency_ns")
        c["dram_latency_ns"] = timed(cg.iloc[-1], "latency_ns")
        c["dram_latency_ns"]["footprint_bytes"] = int(cg.iloc[-1].footprint_bytes)
        c["latency_ns_by_footprint_cg"] = {int(k): _r(v, 1) for k, v in zip(cg.footprint_bytes, cg.latency_ns)}
    if (d := res.get("mma")) is not None:
        c["mma_tflops"] = {dt: rate(best(d, "tflops", dtype=dt), "tflops", float(g.spec_tflops.iloc[0]), True)
                           for dt, g in d.groupby("dtype")}
        m = c["mma_tflops"]
        if "fp16_acc32" in m and "fp16_acc16" in m:
            c["mma_fp32acc_over_fp16acc"] = _r(m["fp16_acc32"]["value"] / m["fp16_acc16"]["value"], 3)
        c["clock_under_tensor_load"] = {"sm_mhz_med": _r(d.sm_mhz_med.median(), 0),
                                        "sm_mhz_min": _r(d.sm_mhz_min.min(), 0),
                                        "power_w_max": _r(d.power_w_max.max(), 1),
                                        "temp_c_max": int(d.temp_c_max.max())}
    if (d := res.get("ffma")) is not None:
        c["ffma_tflops"] = {dt: rate(best(d, "tflops", dtype=dt), "tflops", 40.0, True) for dt in d.dtype.unique()}
    if (d := res.get("launch")) is not None:
        c["launch_us"] = {f"{r.kernel}_{r['mode']}": timed(r, "per_launch_us") for _, r in d.iterrows()}
    if (d := res.get("pingpong")) is not None:
        c["flag_roundtrip_ns"] = {r["mode"]: timed(r, "roundtrip_ns") for _, r in d.iterrows()}
    if (d := res.get("grid_barrier")) is not None:
        c["grid_barrier_us"] = {int(r.ctas): timed(r, "barrier_us") for _, r in d.iterrows()}
    if (d := res.get("interp")) is not None:
        c["interp_ns_per_task_per_cta"] = {
            f"{'dynamic' if r.dynamic else 'static'}{'_barrier' if r.barrier else ''}": timed(r, "ns_per_task_per_cta")
            for _, r in d.iterrows()}
    if (d := res.get("pcie")) is not None:
        c["pcie_gbps"] = {k: rate(best(d, "gbps", direction=k), "gbps") for k in ("h2d", "d2h")}
    return c


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--out", default="hw/3090ti/")
    ap.add_argument("--allow-shared", action="store_true", help="run on a shared GPU; tag all rows contaminated")
    ap.add_argument("--only", default="", help="comma-separated subset of: " + ",".join(BENCHES))
    ap.add_argument("--reps", type=int, default=None)
    a = ap.parse_args()

    guard = default_guard()
    exclusive, why = guard.is_exclusive(settle_s=1.0)
    print(f"[guard] nvml index {guard.index}: exclusive={exclusive} {'; '.join(why)}")
    if a.full and not exclusive and not a.allow_shared:
        print("[guard] refusing --full on a shared GPU (use --allow-shared to override; rows will be "
              "tagged contaminated)", file=sys.stderr)
        sys.exit(2)

    reps = a.reps or (30 if a.quick else 50)
    names = [n for n in (a.only.split(",") if a.only else BENCHES) if n]
    run_id = store.new_run_id() + ("-quick" if a.quick else "-full")
    env = env_fingerprint()
    res, failed = {}, {}
    t_all = time.time()
    for n in names:
        t0 = time.time()
        try:
            df = BENCHES[n](quick=a.quick, reps=reps)
        except Exception as e:
            failed[n] = repr(e)
            traceback.print_exc()
            continue
        df["guard_contaminated"] = df.contaminated
        df["suite_mode"] = "quick" if a.quick else "full"
        if a.allow_shared:
            df["contaminated"] = True
            df["reasons"] = (df.reasons + "; allow_shared").str.strip("; ")
        store.append(df, n, run_id=run_id, env=env)
        res[n] = df
        print(f"[{n}] {len(df)} rows in {time.time() - t0:.1f}s, guard_contaminated={bool(df.guard_contaminated.any())}")

    const = build_constants(res)
    contaminated = any(bool(d.contaminated.any()) for d in res.values())
    sheet = {
        "meta": {"run_id": run_id, "suite": "quick" if a.quick else "full", "valid": not contaminated and a.full,
                 "contaminated": contaminated, "exclusive_at_start": exclusive, "guard_reasons_at_start": why,
                 "allow_shared": a.allow_shared, "reps": reps, "failed": failed,
                 "seconds": round(time.time() - t_all, 1),
                 "ci": "ci95 = bootstrap 95% CI of the median; ci_rel = half-width / value",
                 "env": env},
        **const,
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("constants_quick.yaml" if a.quick else "constants.yaml")
    path.write_text(yaml.safe_dump(plain(sheet), sort_keys=False, width=120))
    print(f"[done] {len(res)}/{len(names)} benches, contaminated={contaminated}, wrote {path}; "
          f"rows in {store.ROOT}/<bench>/{run_id}.parquet")


if __name__ == "__main__":
    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():
        main()
