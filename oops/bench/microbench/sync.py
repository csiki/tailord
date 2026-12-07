"""Launch / synchronization / persistent-kernel microbenchmarks (doc 03 §6.3 items 2-5).

launch_overhead     eager back-to-back launch floor vs CUDA-graph per-node gap (Triton + ATen kernels)
flag_pingpong       round trip between two CTAs via release-store / acquire-spin on global flags
grid_barrier        global spin barrier cost in a cooperative persistent grid (84 / 168 CTAs)
interp_dispatch     empty-task cost of a persistent interpreter loop (descriptor fetch + if/elif dispatch)

Spin loops are bounded by MAX_SPIN so a bug cannot hang the GPU; `timeouts` reports any hits.
"""
from __future__ import annotations

import time

import pandas as pd
import torch
import triton
import triton.language as tl

from ..harness import default_guard, summarize
from ._common import SMS, run_sweep

MAX_SPIN = tl.constexpr(1 << 22)


@triton.jit
def _noop(x):
    pass


@triton.jit
def _read_flag(p, MODE: tl.constexpr):
    if MODE == "atomic":
        v = tl.atomic_add(p, 0, sem="acquire")
    else:
        v = tl.load(p, volatile=True)
    return v


@triton.jit
def _pingpong(flags, err, iters, base, MODE: tl.constexpr):
    pid = tl.program_id(0)
    me = flags + pid * 32  # separate 128 B lines
    other = flags + (1 - pid) * 32
    spins = 0
    for i in range(iters):
        tgt = base + i + 1
        if pid == 0:
            tl.atomic_xchg(me, tgt, sem="release")
        v = _read_flag(other, MODE)
        while (v < tgt) & (spins < MAX_SPIN):
            v = _read_flag(other, MODE)
            spins += 1
        if pid == 1:
            tl.atomic_xchg(me, tgt, sem="release")
    tl.atomic_add(err, (spins >= MAX_SPIN).to(tl.int32))


@triton.jit
def _gridbar(counter, err, iters, base, n_ctas):
    spins = 0
    for i in range(iters):
        tl.atomic_add(counter, 1, sem="release")
        tgt = (base + i + 1) * n_ctas
        v = tl.atomic_add(counter, 0, sem="acquire")
        while (v < tgt) & (spins < MAX_SPIN):
            v = tl.atomic_add(counter, 0, sem="acquire")
            spins += 1
    tl.atomic_add(err, (spins >= MAX_SPIN).to(tl.int32))


@triton.jit
def _interp(tasks, head, out, n_tasks, base, DYNAMIC: tl.constexpr, BARRIER: tl.constexpr):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    if DYNAMIC:
        t = tl.atomic_add(head, 1) - base
    else:
        t = pid
    acc = 0
    while t < n_tasks:
        op = tl.load(tasks + t)
        if op == 0:
            acc += 1
        elif op == 1:
            acc += t
        elif op == 2:
            acc ^= t
        else:
            tl.store(out + nprog + pid, t)
        if BARRIER:
            tl.debug_barrier()
        if DYNAMIC:
            t = tl.atomic_add(head, 1) - base
        else:
            t += nprog
    tl.store(out + pid, acc)


class _Counter:
    """Monotonic base so flags/counters never need a reset kernel between reps."""

    def __init__(self):
        self.v = 0

    def take(self, k):
        b, self.v = self.v, self.v + k
        return b


def launch_overhead(quick=True, reps=30):
    N = 100
    x = torch.zeros(16, device="cuda")
    kern = {"triton_noop": lambda: _noop[(1,)](x), "aten_add": lambda: x.add_(1.0)}
    rows = []
    for k, f in kern.items():
        for mode in ("eager", "graph"):
            rows.append(run_sweep([{"kernel": k, "mode": mode}], lambda f=f, **_: f, reps=reps, flush_l2=False,
                                  use_cuda_graph=mode == "graph", inner=N))
        # host round trip: launch + synchronize, wall clock
        ts = []
        with default_guard().monitor() as mon:
            for i in range(reps + 10):
                t0 = time.perf_counter()
                f()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
        v = mon.verdict
        rows.append(pd.DataFrame([{"kernel": k, "mode": "eager_sync_roundtrip", **summarize(ts[10:]),
                                   "contaminated": v.contaminated, "reasons": "; ".join(v.reasons), **v.summary()}]))
    df = pd.concat(rows, ignore_index=True)
    df["per_launch_us"] = df.median_ms * 1e3
    return df


def flag_pingpong(quick=True, reps=30):
    iters = 1000 if quick else 10000
    flags = torch.zeros(64, dtype=torch.int32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    ctr = _Counter()

    def make(mode):
        return lambda: _pingpong[(2,)](flags, err, iters, ctr.take(iters), MODE=mode, num_warps=1,
                                       launch_cooperative_grid=True)

    df = run_sweep([{"mode": m} for m in ("atomic", "volatile")], make, reps=reps, flush_l2=False)
    df["iters"] = iters
    df["roundtrip_ns"] = df.median_ms * 1e6 / iters
    df["timeouts"] = int(err.item())
    return df


def grid_barrier(quick=True, reps=30):
    iters = 200 if quick else 2000
    err = torch.zeros(1, dtype=torch.int32, device="cuda")

    def make(ctas):
        counter, ctr = torch.zeros(1, dtype=torch.int32, device="cuda"), _Counter()
        return lambda: _gridbar[(ctas,)](counter, err, iters, ctr.take(iters), ctas, num_warps=1,
                                         launch_cooperative_grid=True)

    df = run_sweep([{"ctas": c} for c in ([SMS] if quick else [SMS, 2 * SMS])], make, reps=reps, flush_l2=False)
    df["iters"] = iters
    df["barrier_us"] = df.median_ms * 1e3 / iters
    df["timeouts"] = int(err.item())
    return df


def interp_dispatch(quick=True, reps=30):
    ctas = SMS
    n_tasks = ctas * (256 if quick else 2048)
    tasks = torch.randint(0, 4, (n_tasks,), dtype=torch.int32, device="cuda")
    head = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(2 * ctas, dtype=torch.int32, device="cuda")
    ctr = _Counter()

    def make(dynamic, barrier):
        # dynamic: each CTA overshoots by one atomic, so the head advances n_tasks + ctas per call
        return lambda: _interp[(ctas,)](tasks, head, out, n_tasks, ctr.take(n_tasks + ctas) if dynamic else 0,
                                        DYNAMIC=dynamic, BARRIER=barrier, num_warps=4)

    cfgs = [{"dynamic": d, "barrier": b} for d in (False, True) for b in (False, True)]
    df = run_sweep(cfgs, make, reps=reps, flush_l2=False)
    df["n_tasks"], df["ctas"] = n_tasks, ctas
    df["ns_per_task_per_cta"] = df.median_ms * 1e6 * ctas / n_tasks
    df["mtasks_per_s"] = n_tasks / (df.median_ms * 1e-3) / 1e6
    return df
