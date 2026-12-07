"""CUDA-event timing harness (doc 01 §4): warmup, >=30 reps, L2 flush, optional CUDA-graph mode,
random interleaving of configs, NVML telemetry with per-sample clock normalization, contamination flag.

    r = measure(lambda: kernel[grid](...), reps=50)                # -> Result
    rs = measure({"a": fa, "b": fb}, reps=50, interleave=True)     # -> {name: Result}
"""
from __future__ import annotations

import functools
import json
import os
import platform
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .gpu_guard import GpuGuard

FLUSH_BYTES = 64 << 20  # >= 4x the 6 MB L2
REF_SM_MHZ = float(os.environ.get("OOPS_REF_SM_MHZ", 1860))  # 3090 Ti FE boost clock
_flush_buf = None
_default_guard = None


def default_guard() -> GpuGuard:
    global _default_guard
    if _default_guard is None:
        _default_guard = GpuGuard()
    return _default_guard


def flush_l2_cache():
    global _flush_buf
    if _flush_buf is None:
        _flush_buf = torch.empty(FLUSH_BYTES, dtype=torch.int8, device="cuda")
    _flush_buf.zero_()


def summarize(times_ms, n_boot: int = 1000, seed: int = 0) -> dict:
    """Robust stats of per-rep times: median, p10/p90, mean, CV, bootstrap 95% CI of the median."""
    t = np.asarray(times_ms, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(t, size=(n_boot, t.size), replace=True), axis=1)
    mean = t.mean()
    return {
        "median_ms": float(np.median(t)),
        "p10_ms": float(np.percentile(t, 10)),
        "p90_ms": float(np.percentile(t, 90)),
        "mean_ms": float(mean),
        "cv": float(t.std(ddof=1) / mean) if t.size > 1 and mean > 0 else float("nan"),
        "ci_lo_ms": float(np.percentile(boot, 2.5)),
        "ci_hi_ms": float(np.percentile(boot, 97.5)),
        "n": int(t.size),
    }


@dataclass
class Result:
    name: str
    times_ms: np.ndarray
    sm_mhz: np.ndarray  # per-rep SM clock (nearest telemetry sample); NaN without telemetry
    mem_mhz: np.ndarray
    contaminated: bool = False
    reasons: list = field(default_factory=list)
    telemetry: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    ref_mem_mhz: float = float("nan")

    @functools.cached_property
    def stats(self) -> dict:
        s = summarize(self.times_ms)
        # Per-sample normalization to reference clocks: t_ref = t * f_measured / f_ref.
        # SM-normalized suits compute-bound kernels, mem-normalized suits DRAM-bound ones.
        s["median_smnorm_ms"] = float(np.nanmedian(self.times_ms * self.sm_mhz / REF_SM_MHZ)) \
            if np.isfinite(self.sm_mhz).any() else float("nan")
        s["median_memnorm_ms"] = float(np.nanmedian(self.times_ms * self.mem_mhz / self.ref_mem_mhz)) \
            if np.isfinite(self.mem_mhz).any() else float("nan")
        return s

    def row(self) -> dict:
        return {"name": self.name, **self.stats, "contaminated": self.contaminated,
                "reasons": "; ".join(self.reasons), **self.telemetry, **self.meta,
                "times_ms": self.times_ms.tolist()}


@functools.lru_cache(maxsize=None)
def _env() -> tuple:
    import triton

    p = torch.cuda.get_device_properties(0)
    env = {
        "host": platform.node(), "python": platform.python_version(),
        "torch": torch.__version__, "triton": triton.__version__, "cuda_runtime": torch.version.cuda,
        "device_name": p.name, "sm_count": p.multi_processor_count, "l2_bytes": p.L2_cache_size,
        "clock_mode": os.environ.get("OOPS_CLOCK_MODE", "unlocked"), "ref_sm_mhz": REF_SM_MHZ,
    }
    try:
        env.update(default_guard().static_info())
    except Exception as e:  # NVML unavailable
        env["nvml_error"] = repr(e)
    return tuple(sorted(env.items()))


def env_fingerprint() -> dict:
    """Driver, torch, triton, CUDA runtime, GPU identity, max clocks, power limit, clock mode."""
    return dict(_env())


def _graphify(fn, inner: int):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    return g.replay


def measure(fn, *, warmup: int = 10, reps: int = 30, flush_l2: bool = True,
            use_cuda_graph: bool = False, inner: int = 1, interleave: bool = True,
            min_warmup_ms: float = 50.0, guard: GpuGuard | None | bool = None,
            tel_interval_s: float = 0.05, seed: int = 0):
    """Time `fn` (a zero-arg callable launching GPU work) or a dict {name: fn} of configs.

    Per rep: [optional 64 MB L2 flush] -> start event -> fn (or graph replay of `inner` calls)
    -> end event. All reps are enqueued and synchronized once, so short kernels see a busy
    queue; per-rep GPU timestamps are reconstructed from the events and matched to NVML samples.
    Each rep runs `fn` `inner` times back to back (eager loop or one graph replay); reported
    times are per call of `fn` (rep time / inner).
    With a dict and interleave=True, each round runs every config once in a random order.
    """
    if reps < 30:
        raise ValueError("reps must be >= 30 (doc 01 §4.2)")
    single = callable(fn)
    fns = {"fn": fn} if single else dict(fn)
    def eager(f):
        return f if inner == 1 else (lambda: [f() for _ in range(inner)])

    calls = {k: (_graphify(f, inner) if use_cuda_graph else eager(f)) for k, f in fns.items()}
    per = inner
    if guard is None:
        guard = default_guard()

    # warmup: >= warmup reps and >= min_warmup_ms per config (clocks ramp up). Sync every call so
    # wall time tracks GPU time (otherwise async launches can queue seconds of work).
    for f in calls.values():
        t0, i = time.perf_counter(), 0
        while i < warmup or (time.perf_counter() - t0) * 1e3 < min_warmup_ms:
            f()
            torch.cuda.synchronize()
            i += 1

    rng = random.Random(seed)
    order = []
    for _ in range(reps):
        names = list(calls)
        if interleave:
            rng.shuffle(names)
        order += names
    if not interleave:
        order.sort(key=list(calls).index)

    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in order]
    mon = guard.monitor(tel_interval_s) if guard else None
    if mon:
        mon.__enter__()
    try:
        for name, (e0, e1) in zip(order, ev):
            if flush_l2:
                flush_l2_cache()
            e0.record()
            calls[name]()
            e1.record()
        torch.cuda.synchronize()
        t_sync = time.time()
    finally:
        if mon:
            mon.__exit__(None, None, None)

    last = ev[-1][1]
    out = {}
    tel = mon.verdict if mon else None
    ts = np.array([s.t for s in tel.samples]) if tel else None
    ref_mem = float(env_fingerprint().get("max_mem_mhz", float("nan")))
    for name in calls:
        idx = [i for i, n in enumerate(order) if n == name]
        times = np.array([ev[i][0].elapsed_time(ev[i][1]) / per for i in idx])
        sm = mem = np.full(len(idx), np.nan)
        if tel and len(ts):
            # GPU-time of each rep, mapped onto host clock via the final sync
            t_rep = np.array([t_sync - ev[i][0].elapsed_time(last) / 1e3 for i in idx])
            j = np.abs(ts[None, :] - t_rep[:, None]).argmin(axis=1)
            sm = np.array([tel.samples[k].sm_mhz for k in j], dtype=float)
            mem = np.array([tel.samples[k].mem_mhz for k in j], dtype=float)
        out[name] = Result(
            name=name, times_ms=times, sm_mhz=sm, mem_mhz=mem,
            contaminated=bool(tel and tel.contaminated), reasons=list(tel.reasons) if tel else [],
            telemetry={**tel.summary(), "bad_throttle": tel.bad_throttle} if tel else {},
            meta={"warmup": warmup, "reps": reps, "flush_l2": flush_l2, "cuda_graph": use_cuda_graph,
                  "inner": per, "interleave": interleave},
            ref_mem_mhz=ref_mem,
        )
    return out["fn"] if single else out


def env_json() -> str:
    return json.dumps(env_fingerprint(), sort_keys=True)
