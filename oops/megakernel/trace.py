"""Per-task timeline of a traced megakernel launch (MegaKernel(..., trace=True)).

The interpreter stamps %clock64 at task dispatch, after the dependency wait (deps ready) and at
task end; each CTA also records (%globaltimer, %clock64) at start and end, which maps its cycle
stamps onto the GPU-wide ns clock (%globaltimer alone ticks in 1.024 us steps on this driver and
costs more per read). This module turns that into a pandas DataFrame and a Perfetto /
chrome://tracing JSON (one track per CTA).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .schedule import TT


def timeline(mk) -> pd.DataFrame:
    """DataFrame: cta, slot, tid, name, type, layer, stage, sm, t_start, t_ready, t_end (us, from launch start),
    wait_us, compute_us, dur_us."""
    assert mk.trace, "MegaKernel was built with trace=False"
    buf = mk.trace_buf.cpu().numpy().astype(np.float64)
    rows = []
    for c, q in enumerate(mk.sched.queues):
        g0, k0, g1, k1 = buf[c, -1]
        ns_per_clk = (g1 - g0) / (k1 - k0) if k1 > k0 else 1.0

        def ns(v):
            return g0 + (v - k0) * ns_per_clk
        sm = int(buf[c, 0, 3])
        for i, tid in enumerate(q):
            t0, tr, t1 = buf[c, i, :3]
            t = mk.ir.tasks[tid]
            rows.append((c, i, tid, t.name, TT.NAMES.get(t.type, str(t.type)), t.layer, t.stage, sm,
                         ns(t0), ns(tr), ns(t1), t.wbytes))
    df = pd.DataFrame(rows, columns=["cta", "slot", "tid", "name", "type", "layer", "stage", "sm", "t_start",
                                     "t_ready", "t_end", "wbytes"])
    base = df.t_start.min()
    for k in ("t_start", "t_ready", "t_end"):
        df[k] = (df[k] - base) / 1e3
    df["wait_us"] = df.t_ready - df.t_start
    df["compute_us"] = df.t_end - df.t_ready
    df["dur_us"] = df.t_end - df.t_start
    return df


def summary(df: pd.DataFrame) -> dict:
    ts = np.sort(np.unique(np.concatenate([df.t_start.values, df.t_ready.values, df.t_end.values])))
    d = np.diff(ts)
    d = d[d > 0]
    return {
        "makespan_us": float(df.t_end.max()),
        "tasks": len(df),
        "mean_wait_us": float(df.wait_us.mean()),
        "mean_compute_us_by_type": df.groupby("type").compute_us.mean().round(3).to_dict(),
        "resolution_ns": float(d.min() * 1e3) if len(d) else float("nan"),
    }


def to_perfetto(df: pd.DataFrame, path: str | None = None) -> dict:
    """Chrome trace-event JSON: per CTA a 'wait' slice (dispatch -> deps ready) and a task slice."""
    ev = []
    for r in df.itertuples():
        if r.t_ready > r.t_start:
            ev.append({"name": "wait", "cat": "wait", "ph": "X", "pid": 0, "tid": int(r.cta), "ts": r.t_start,
                       "dur": r.t_ready - r.t_start, "args": {"task": r.name}})
        ev.append({"name": r.name, "cat": r.type, "ph": "X", "pid": 0, "tid": int(r.cta), "ts": r.t_ready,
                   "dur": max(r.t_end - r.t_ready, 1e-3),
                   "args": {"tid": int(r.tid), "sm": int(r.sm), "layer": int(r.layer), "wbytes": int(r.wbytes)}})
    for c in sorted(df.cta.unique()):
        ev.append({"name": "thread_name", "ph": "M", "pid": 0, "tid": int(c), "args": {"name": f"CTA {c}"}})
    out = {"traceEvents": ev, "displayTimeUnit": "ns"}
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    return out
