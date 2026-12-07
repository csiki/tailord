"""Trace export: measured megakernel events + sim3 prediction -> one Chrome/Perfetto JSON (open in ui.perfetto.dev).

  process 0 'measured'  : one track per physical SM (lanes interleave), slices = tasks (wait shown as a thin slice)
  process 1 'sim3'      : one track per simulated SM, slices = tasks
Same op names/colours on both, so a mis-prediction is visible as a misaligned band.
Also: kernel-level traces from nsys can be loaded into the same Perfetto UI next to this one.
"""
import json
import numpy as np


def to_chrome(path, ev, tb, ops, sim=None):
    tid, smp, tw, t0, t1 = ev.T
    base = t0.min()
    E = []
    E.append(dict(ph="M", pid=0, name="process_name", args=dict(name="measured (globaltimer)")))
    E.append(dict(ph="M", pid=1, name="process_name", args=dict(name="sim3 prediction")))
    for i in range(len(tid)):
        op = int(tb["op"][i])
        sm = int(smp[i] // 1024)
        nm = ops[op]["name"]
        args = dict(task=int(i), op=op, prog=int(smp[i] % 1024), bytes=int(tb["nbytes"][i]))
        if t0[i] > tw[i]:
            E.append(dict(ph="X", pid=0, tid=sm, name="wait", cat="wait", ts=(tw[i] - base) / 1e3,
                          dur=(t0[i] - tw[i]) / 1e3, args=dict(task=int(i))))
        E.append(dict(ph="X", pid=0, tid=sm, name=nm, cat=nm, ts=(t0[i] - base) / 1e3, dur=max(1, t1[i] - t0[i]) / 1e3,
                      args=args))
    if sim is not None and "tasks" in sim:
        for i, (op, sm, s0, s1) in enumerate(sim["tasks"]):
            if s0 is None or s1 is None:
                continue
            E.append(dict(ph="X", pid=1, tid=int(sm), name=ops[op]["name"], cat=ops[op]["name"], ts=s0 * 1e6,
                          dur=max(1e-3, (s1 - s0) * 1e6), args=dict(task=i, op=int(op))))
    json.dump(dict(traceEvents=E, displayTimeUnit="ns"), open(path, "w"))
    return path


def op_timeline_compare(ev, tb, sim):
    """Per-op finish time measured vs simulated (us) -> where the model drifts."""
    tid, smp, tw, t0, t1 = ev.T
    base = t0.min()
    out = []
    for j, ids in enumerate(tb["op_tasks"]):
        m = (t1[ids].max() - base) * 1e-3
        s = sim["op_done"][j] * 1e6
        out.append((j, m, s))
    return np.array(out)
