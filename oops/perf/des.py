"""Discrete-event simulation (DES) of the OOpS megakernel over its ScheduleIR (doc 03 §6.2).

Same input as the GPU interpreter: `oops.megakernel.schedule.ScheduleIR` + `Schedule` (per-CTA
in-order queues). Per task, on its CTA:

    dispatch   = previous task's end on this CTA + t_dispatch
    phase A    stream the dependency-free weight bytes (first register tile + `pf` L2-prefetched tile
               steps) from dispatch
    ready      = max over producers (end_p) + t_signal          (counter release -> acquire spin)
    gate       = max(end of A, ready + t_act[type])             (activation load, RMSNorm prologue)
    phase B    stream the remaining weight bytes from gate
    end        = end of B + t_epi[type]                         (reduction, epilogue, store, release)

DRAM is a fluid processor-sharing resource: the n CTAs currently streaming get
rate_i = min(r_cta[fmt] * rows / padded_rows, BW(n) / n) each (padded_rows: rows rounded up to the
GEMV row tile, i.e. the issue/ALU work actually done), where BW(n) is the measured read-bandwidth saturation
curve vs streaming CTAs (data/measurements/dram_vs_ctas, best config per CTA count), scaled by
`bw_scale`. Rates are recomputed at every event.

Parameters (`DESParams`) are few and calibrated on a traced megakernel run (`calibrate`):
r_cta per weight format, bw_scale, t_signal, t_dispatch, t_act / t_epi per task kind.
"""
from __future__ import annotations

import glob
import heapq
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..megakernel.schedule import TT, Schedule, ScheduleIR

ROOT = Path(__file__).resolve().parents[2]


def load_bw_curve() -> list[tuple[int, float]]:
    """[(ctas, B/s)] best measured read BW per number of streaming CTAs (non-contaminated full runs)."""
    files = sorted(glob.glob(str(ROOT / "data/measurements/dram_vs_ctas/*full*.parquet")))
    if files:
        df = pd.concat([pd.read_parquet(f) for f in files])
        df = df[~df.contaminated] if "contaminated" in df else df
        best = df.groupby("ctas").gbps.max().sort_index()
        # enforce monotone (more CTAs never hurt: the scheduler could idle the extra ones)
        vals = np.maximum.accumulate(best.values)
        return [(int(c), float(v) * 1e9) for c, v in zip(best.index, vals)]
    return [(1, 52.8e9), (2, 105.4e9), (4, 209e9), (8, 404.5e9), (16, 734.3e9), (32, 923e9), (84, 929.6e9)]


def _interp_curve(curve, n: int) -> float:
    if n <= 0:
        return 0.0
    xs = [c for c, _ in curve]
    if n >= xs[-1]:
        return curve[-1][1]
    if n <= xs[0]:
        return curve[0][1] * n / xs[0]
    j = int(np.searchsorted(xs, n, side="right"))
    (x0, y0), (x1, y1) = curve[j - 1], curve[j]
    return y0 + (y1 - y0) * (n - x0) / (x1 - x0)


KINDS = ("gemv_glu", "gemv", "elt")


def kind_of(t) -> str:
    if TT.is_gemv(t.type):
        return "gemv_glu" if TT.gemv_glu(t.type) else "gemv"
    return "elt"


@dataclass
class DESParams:
    r_cta_fp16: float = 40e9      # max stream rate of one CTA (bytes/s), fp16 GEMV body
    r_cta_int4: float = 30e9      # int4 (dequant ALU limits the per-CTA rate)
    bw_scale: float = 1.0         # scales the measured saturation curve
    t_signal: float = 0.8e-6      # release -> acquire visibility
    t_dispatch: float = 0.2e-6    # descriptor fetch + dispatch per task
    t_act: dict = field(default_factory=lambda: {"gemv_glu": 1.0e-6, "gemv": 0.6e-6, "elt": 0.5e-6})
    t_epi: dict = field(default_factory=lambda: {"gemv_glu": 0.3e-6, "gemv": 0.3e-6, "elt": 0.2e-6})
    reg_tile_bytes: int = 8192    # weight bytes of the first register tile per matrix (BN * CW * 4)
    elt_rate: float = 20e9        # elementwise activation bytes/s per CTA (L2)
    row_tile: dict = field(default_factory=lambda: {"fp16": 8, "int4": 32})  # GEMV rows per block (BN)

    def vector(self) -> np.ndarray:
        return np.array([self.r_cta_fp16 / 1e9, self.r_cta_int4 / 1e9, self.bw_scale, self.t_signal * 1e6,
                         self.t_dispatch * 1e6, self.t_act["gemv_glu"] * 1e6, self.t_act["gemv"] * 1e6,
                         self.t_act["elt"] * 1e6, self.t_epi["gemv_glu"] * 1e6, self.t_epi["gemv"] * 1e6])

    @classmethod
    def from_vector(cls, v, base: "DESParams | None" = None) -> "DESParams":
        b = base or cls()
        v = np.abs(np.asarray(v, dtype=float))
        return cls(r_cta_fp16=v[0] * 1e9, r_cta_int4=v[1] * 1e9, bw_scale=v[2], t_signal=v[3] * 1e-6,
                   t_dispatch=v[4] * 1e-6, t_act={"gemv_glu": v[5] * 1e-6, "gemv": v[6] * 1e-6, "elt": v[7] * 1e-6},
                   t_epi={"gemv_glu": v[8] * 1e-6, "gemv": v[9] * 1e-6, "elt": b.t_epi["elt"]},
                   reg_tile_bytes=b.reg_tile_bytes, elt_rate=b.elt_rate, row_tile=b.row_tile)


@dataclass
class DESResult:
    makespan: float
    tasks: pd.DataFrame          # per task: cta, t_start (dispatch), t_ready, t_end (seconds)
    dram_bytes: float

    @property
    def gbps(self) -> float:
        return self.dram_bytes / self.makespan / 1e9


def simulate(ir: ScheduleIR, sched: Schedule, p: DESParams | None = None, curve=None) -> DESResult:
    p = p or DESParams()
    curve = curve or load_bw_curve()
    ir.finalize()
    n = len(ir.tasks)
    C = sched.n_ctas
    prod = ir.producers()
    # remaining producers per counter and per task
    ctr_left = [len(x) for x in prod]
    ctr_done_t = [0.0] * len(ir.counters)
    waiting_on = [[] for _ in ir.counters]  # ctas blocked on counter
    pre_b = np.zeros(n)
    post_b = np.zeros(n)
    rate_cap = np.zeros(n)
    for t in ir.tasks:
        if TT.is_gemv(t.type):
            nmat = 2 if TT.gemv_glu(t.type) else 1
            pre = min(t.wbytes, nmat * p.reg_tile_bytes * (1 + t.pf))  # register tile + pf L2-prefetched steps
            pre_b[t.tid], post_b[t.tid] = pre, t.wbytes - pre
            fmt = TT.gemv_fmt(t.type)
            rows, bn = t.n1 - t.n0, p.row_tile[fmt]
            pad = -(-rows // bn) * bn  # a partial row block costs a full block of issue/ALU time
            rate_cap[t.tid] = (p.r_cta_fp16 if fmt == "fp16" else p.r_cta_int4) * rows / pad
    t_start = np.full(n, np.nan)
    t_ready = np.full(n, np.nan)
    t_end = np.full(n, np.nan)

    # per-CTA state
    qpos = [0] * C
    state = ["idle"] * C      # idle | A | waitA (A done, deps not ready) | gap (timer to gate) | B | epi | done
    rem = np.zeros(C)         # bytes remaining in current stream phase
    timer = np.full(C, math.inf)
    cur = [-1] * C
    ready_known = [False] * C
    a_done = [False] * C
    now = 0.0

    def task_ready_time(tid):
        r = 0.0
        for c in ir.tasks[tid].waits:
            if ctr_left[c] > 0:
                return None
            r = max(r, ctr_done_t[c] + p.t_signal)
        return r

    def start_task(c, t0):
        if qpos[c] >= len(sched.queues[c]):
            state[c] = "done"
            timer[c] = math.inf
            return
        tid = sched.queues[c][qpos[c]]
        cur[c] = tid
        t_start[tid] = t0
        state[c] = "disp"
        timer[c] = t0

    def begin(c, tnow):
        tid = cur[c]
        a_done[c] = False
        rem[c] = pre_b[tid]
        timer[c] = math.inf
        if rem[c] > 0:
            state[c] = "A"
        else:
            a_done[c] = True
            after_A(c, tnow)

    def after_A(c, tnow):
        tid = cur[c]
        r = task_ready_time(tid)
        if r is None:
            state[c] = "waitA"
            for cc in ir.tasks[tid].waits:
                if ctr_left[cc] > 0:
                    waiting_on[cc].append(c)
                    break
            timer[c] = math.inf
            return
        t_ready[tid] = max(r, t_start[tid])
        k = kind_of(ir.tasks[tid])
        gate = max(tnow, t_ready[tid] + p.t_act[k])
        if k == "elt":
            gate += ir.tasks[tid].abytes / p.elt_rate
        state[c] = "gap"
        timer[c] = gate

    def finish(c, tnow):
        tid = cur[c]
        t_end[tid] = tnow
        s = ir.tasks[tid].signal
        if s >= 0:
            ctr_left[s] -= 1
            ctr_done_t[s] = max(ctr_done_t[s], tnow)
            if ctr_left[s] == 0:
                for cc in waiting_on[s]:
                    if state[cc] == "waitA":
                        after_A(cc, tnow)
                waiting_on[s] = []
        qpos[c] += 1
        start_task(c, tnow + p.t_dispatch)

    for c in range(C):
        start_task(c, 0.0)

    dram = 0.0
    for _ in range(50 * n + 10 * C + 100):
        streaming = [c for c in range(C) if state[c] in ("A", "B")]
        ns = len(streaming)
        share = _interp_curve(curve, ns) * p.bw_scale / ns if ns else 0.0
        rates = {c: min(rate_cap[cur[c]], share) for c in streaming}
        # next event
        t_next, who = math.inf, -1
        for c in streaming:
            tt = now + rem[c] / rates[c] if rates[c] > 0 else math.inf
            if tt < t_next:
                t_next, who = tt, c
        tmin = timer.min()
        if tmin < t_next:
            t_next, who = tmin, int(timer.argmin())
        if not math.isfinite(t_next):
            break
        dt = t_next - now
        for c in streaming:
            got = min(rem[c], rates[c] * dt)
            rem[c] -= got
            dram += got
        now = t_next
        # process every CTA whose event fires now
        for c in range(C):
            if state[c] in ("A", "B") and rem[c] <= 1e-6:
                if state[c] == "A":
                    a_done[c] = True
                    after_A(c, now)
                else:
                    tid = cur[c]
                    state[c] = "epi"
                    timer[c] = now + p.t_epi[kind_of(ir.tasks[tid])]
            elif timer[c] <= now + 1e-15:
                timer[c] = math.inf
                if state[c] == "disp":
                    begin(c, now)
                elif state[c] == "gap":
                    tid = cur[c]
                    rem[c] = post_b[tid]
                    if rem[c] > 0:
                        state[c] = "B"
                    else:
                        state[c] = "epi"
                        timer[c] = now + p.t_epi[kind_of(ir.tasks[tid])]
                elif state[c] == "epi":
                    finish(c, now)
    if any(s != "done" for s in state):
        raise RuntimeError(f"DES stalled (deadlock?) states={set(state)}")
    df = pd.DataFrame({"tid": np.arange(n), "t_start": t_start, "t_ready": t_ready, "t_end": t_end})
    cta = sched.cta_of()
    df["cta"] = [cta[i] for i in range(n)]
    df["name"] = [t.name for t in ir.tasks]
    df["type"] = [TT.NAMES[t.type] for t in ir.tasks]
    return DESResult(float(np.nanmax(t_end)), df, dram)


# ----------------------------------------------------------------------------- calibration
def compare(sim: DESResult, meas: pd.DataFrame, meas_makespan_us: float | None = None) -> dict:
    """Errors of a simulated timeline vs a measured trace (oops.megakernel.trace.timeline)."""
    m = meas.set_index("tid").sort_index()
    s = sim.tasks.set_index("tid").sort_index()
    span_m = float(m.t_end.max()) if meas_makespan_us is None else meas_makespan_us
    span_s = sim.makespan * 1e6
    e_end = (s.t_end * 1e6 - m.t_end).abs()
    dur_m = m.t_end - m.t_start
    dur_s = (s.t_end - s.t_start) * 1e6
    return {
        "makespan_meas_us": span_m, "makespan_pred_us": span_s,
        "makespan_err": (span_s - span_m) / span_m,
        "task_end_mae_us": float(e_end.mean()), "task_end_mae_rel": float(e_end.mean() / span_m),
        "task_dur_mape": float(((dur_s - dur_m).abs() / dur_m.clip(lower=0.5)).median()),
    }


def calibrate(cases: list[tuple], p0: DESParams | None = None, iters: int = 400) -> tuple[DESParams, list[dict]]:
    """Fit DESParams on traced runs. cases: [(ir, sched, meas_timeline_df, meas_makespan_us)].
    Loss: squared relative makespan error + squared relative mean task-end error, summed over cases."""
    from scipy.optimize import minimize

    p0 = p0 or DESParams()
    curve = load_bw_curve()

    def loss(v):
        p = DESParams.from_vector(v, p0)
        tot = 0.0
        for (ir, sch, meas, span) in cases:
            try:
                r = compare(simulate(ir, sch, p, curve), meas, span)
            except RuntimeError:
                return 1e9
            tot += r["makespan_err"] ** 2 + r["task_end_mae_rel"] ** 2
        return tot

    res = minimize(loss, p0.vector(), method="Nelder-Mead", options={"maxiter": iters, "xatol": 1e-3, "fatol": 1e-7})
    p = DESParams.from_vector(res.x, p0)
    reports = [compare(simulate(ir, sch, p, curve), meas, span) for (ir, sch, meas, span) in cases]
    return p, reports


def params_dict(p: DESParams) -> dict:
    return asdict(p)
