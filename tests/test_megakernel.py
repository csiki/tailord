"""OOpS megakernel: ScheduleIR validator / scheduler / DES (CPU) and the persistent interpreter vs
the torch reference (GPU). Outputs are NaN-poisoned before every launch; several launches check
the on-device generation counter (no counter reset between launches)."""
import os
import textwrap

import pytest
import torch

from oops.megakernel.chain import GemvChain, make_layers, reference
from oops.megakernel.schedule import (TT, Schedule, ScheduleError, ScheduleIR, Task, build_mlp_chain, schedule,
                                      split_range, validate)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SEED = int.from_bytes(os.urandom(4), "little")


# ----------------------------------------------------------------------------- CPU: IR / validator / DES
def _cpu_chain(fmt="int4", fused=True, L=2, H=256, I=512, C=6):
    layers = make_layers(fmt, H, I, L, seed=0, device="cpu")
    x = torch.randn(H).half()
    cb = build_mlp_chain(layers, x, tasks_per_stage=C, fused=fused)
    return cb, schedule(cb.ir, C)


def test_split_range():
    for n, p, a in [(2560, 84, 2), (9216, 84, 8), (10, 20, 1), (100, 7, 4)]:
        r = split_range(n, p, a)
        assert r[0][0] == 0 and r[-1][1] == n
        assert all(b0 == a1 for (_, a1), (b0, _) in zip(r, r[1:]))
        assert all(lo % a == 0 for lo, _ in r)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("policy", ["list", "rr"])
def test_schedule_valid(fused, policy):
    cb, _ = _cpu_chain(fused=fused)
    sch = schedule(cb.ir, 6, policy=policy)
    validate(cb.ir, sch)
    loads = [len(q) for q in sch.queues]
    assert max(loads) - min(loads) <= (2 if fused else 6)


def test_validator_rejects_queue_order_deadlock():
    cb, sch = _cpu_chain()
    q = sch.queues
    # put a consumer before its producer on the same CTA: down task of layer 0 first on CTA 0
    down = next(t.tid for t in cb.ir.tasks if "down" in t.name)
    cta = sch.cta_of()
    up_on_0 = [t for t in q[0] if "upgate" in cb.ir.tasks[t].name and cb.ir.tasks[t].layer == 0]
    q[cta[down]].remove(down)
    q[0].insert(0, down)
    assert up_on_0
    with pytest.raises(ScheduleError, match="deadlock"):
        validate(cb.ir, sch)


def test_validator_rejects_missing_producer_and_unscheduled():
    cb, sch = _cpu_chain()
    victim = sch.queues[1].pop()
    with pytest.raises(ScheduleError, match="exactly once"):
        validate(cb.ir, sch)
    sch.queues[1].append(victim)
    c = cb.ir.counter("orphan")
    cb.ir.tasks[0].waits.append(c)
    with pytest.raises(ScheduleError, match="no producer"):
        validate(cb.ir, sch)


def test_validator_rejects_raw_race():
    cb, sch = _cpu_chain()
    # drop the down-GEMV's wait on the h counter: it would read h before it is written
    t = next(t for t in cb.ir.tasks if "down" in t.name)
    t.waits = []
    with pytest.raises(ScheduleError, match="not covered"):
        validate(cb.ir, sch)


def test_validator_rejects_overlapping_writes():
    cb, sch = _cpu_chain()
    ts = [t for t in cb.ir.tasks if "upgate" in t.name and t.layer == 0]
    ts[1].writes = [(ts[1].writes[0][0], ts[0].n0, ts[1].n1)]
    with pytest.raises(ScheduleError, match="overlapping"):
        validate(cb.ir, sch)


def test_validator_cycle_through_counters():
    ir = ScheduleIR()
    a = ir.tensor("a", torch.zeros(8, dtype=torch.float16))
    b = ir.tensor("b", torch.zeros(8, dtype=torch.float16))
    ca, cb_ = ir.counter("a"), ir.counter("b")
    ir.add(Task(TT.RESADD, in0=b, in1=b, out=a, n0=0, n1=8, waits=[cb_], signal=ca, reads=[(b, 0, 8)], writes=[(a, 0, 8)]))
    ir.add(Task(TT.RESADD, in0=a, in1=a, out=b, n0=0, n1=8, waits=[ca], signal=cb_, reads=[(a, 0, 8)], writes=[(b, 0, 8)]))
    ir.finalize()
    with pytest.raises(ScheduleError):
        validate(ir, Schedule(2, [[0], [1]]))


def test_des_runs_and_is_bandwidth_bound():
    from oops.perf.des import DESParams, simulate
    cb, sch = _cpu_chain(L=4, H=2560, I=9216, C=84)
    sch = schedule(cb.ir, 84)
    r = simulate(cb.ir, sch, DESParams())
    assert r.tasks.t_end.notna().all()
    assert abs(r.dram_bytes - cb.weight_bytes) / cb.weight_bytes < 1e-6
    assert 300 < r.gbps < 960
    # a dependency chain can only make it slower than pure streaming at the saturated rate
    assert r.makespan > cb.weight_bytes / 960e9


# ----------------------------------------------------------------------------- GPU: interpreter
def _run_mk(fmt, fused, L, H, I, C, num_warps=8, pf=0, launches=3, cfg=None, **build):
    from oops.megakernel.interp import MegaKernel
    layers = make_layers(fmt, H, I, L, seed=SEED)
    x = torch.randn(H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(SEED + 1)).half()
    cb = build_mlp_chain(layers, x, tasks_per_stage=C, fused=fused, pf_steps=pf, **build)
    sch = schedule(cb.ir, C)
    mk = MegaKernel(cb.ir, sch, num_warps=num_warps, max_spin=1 << 20, cfg=cfg)
    ref = reference(layers, x)
    out = cb.ir.tensors[cb.x_out].t
    for i in range(launches):
        for t in cb.acts.values():
            t.fill_(float("nan"))
        mk()
        mk.check()
        assert not torch.isnan(out).any(), f"NaN (unwritten) in output, launch {i}, seed={SEED}"
        rel = ((out.float() - ref).abs().max() / ref.abs().max()).item()
        assert rel < 5e-3, f"launch {i}: rel err {rel:.2e} seed={SEED}"
    assert mk.gen[0].item() == launches
    # every intermediate activation is written (single assignment)
    for nm, t in cb.acts.items():
        assert not torch.isnan(t).any(), f"{nm} not fully written"
    return layers, x, out


@cuda
@pytest.mark.parametrize("fmt", ["fp16", "int4"])
@pytest.mark.parametrize("fused", [True, False])
def test_megakernel_small(fmt, fused):
    _run_mk(fmt, fused, L=3, H=512, I=1536, C=10)


@cuda
@pytest.mark.parametrize("fmt", ["fp16", "int4"])
def test_megakernel_ragged_tasks_and_ktail(fmt):
    # K = 384 / 1152 is not a multiple of the 256-word tile (K-tail masking); 7 CTAs -> ragged row ranges
    _run_mk(fmt, True, L=2, H=384, I=1152, C=7, pf=2)


@cuda
@pytest.mark.parametrize("fmt", ["fp16", "int4"])
def test_megakernel_full_chain(fmt):
    """The benchmark shape: 16 layers, H 2560, I 9216, 84 CTAs; also agrees with the gemv chain."""
    layers, x, out = _run_mk(fmt, True, L=16, H=2560, I=9216, C=80, launches=2, tasks_up=72, tasks_down=80,
                             row_align=32)
    base = GemvChain(layers, x)().float()
    assert ((out.float() - base).abs().max() / base.abs().max()).item() < 5e-3


@cuda
@pytest.mark.parametrize("ss", [True, False])
def test_megakernel_84ctas_ragged_rows(ss):
    """84 CTAs: row ranges not multiples of the row tile (clamped re-reads), producer-side sum of squares
    on/off, L2 prefetch in the weight phase."""
    _run_mk("int4", True, L=4, H=2560, I=9216, C=84, launches=2, pf=2, ss_partials=ss)


@cuda
def test_megakernel_unfused_2ctas_per_sm():
    _run_mk("int4", False, L=4, H=2560, I=9216, C=168, num_warps=4, launches=2,
            cfg={"int4": dict(R=2, V=4, TR=2, TC=16, WN=4, WK=1), "fp16": dict(R=2, V=4, TR=2, TC=16, WN=2, WK=2)})


@cuda
def test_megakernel_cp_async_ring():
    _run_mk("int4", True, L=2, H=2560, I=9216, C=84, launches=2, cfg={"int4": dict(NS=3)})
    _run_mk("fp16", True, L=2, H=384, I=1152, C=7, launches=2, cfg={"fp16": dict(NS=4)})


@cuda
def test_watchdog_turns_hang_into_error():
    """A wait that can never be satisfied must end with ERR set, not hang (child process + timeout)."""
    from oops.megakernel.interp import run_isolated
    script = textwrap.dedent("""
        import torch
        from oops.megakernel.schedule import ScheduleIR, Task, TT, Schedule
        from oops.megakernel.interp import MegaKernel, MegaKernelError
        ir = ScheduleIR()
        a = ir.tensor("a", torch.ones(64, dtype=torch.float16, device="cuda"), external=True)
        b = ir.tensor("b", torch.zeros(64, dtype=torch.float16, device="cuda"))
        c = ir.counter("never")
        ir.add(Task(TT.RESADD, in0=a, in1=a, out=b, n0=0, n1=64, waits=[c], reads=[(a, 0, 64)], writes=[(b, 0, 64)]))
        ir.finalize()
        ir.expected[c] = 1
        ir.finalize = lambda: ir  # keep the bogus expected count (no producer will ever signal)
        mk = MegaKernel(ir, Schedule(4, [[0], [], [], []]), do_validate=False, max_spin=1 << 14)
        try:
            mk(); mk.check(); print("NO-ERROR")
        except MegaKernelError as e:
            print("WATCHDOG", e)
    """)
    r = run_isolated(script, timeout_s=180)
    assert "WATCHDOG" in r.stdout, r.stdout + r.stderr
