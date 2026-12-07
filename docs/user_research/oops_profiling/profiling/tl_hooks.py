"""In-kernel hooks for Triton: SM id, timers, and a per-task trace buffer (megakernel 'intra-kernel profiler').

  globaltimer()  ns wall clock, same across SMs (ticks every ~32 ns on GeForce: resolution measured in micro_cuda)
  clock64()      SM cycle counter, per-SM, not comparable across SMs, cycle-exact
  smid()         physical SM the CTA runs on (verifies SM affinity / placement assumptions)
  warpid(), laneid()

Trace format (int64 per slot, 4 slots per event): [task_id | (type<<32), sm, t_start_ns, t_end_ns].
The host side (trace.py) converts to Perfetto JSON and to the sim3 task tuple format (op, sm, t0, t1).
Overhead per event: 2 globaltimer reads + one 32 B store from one thread  ~ 20-40 ns  (measured in mk_proto).
"""
import triton
import triton.language as tl


@triton.jit
def globaltimer():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def clock64():
    return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l", [], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def smid():
    return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def nanosleep(ns: tl.constexpr):
    tl.inline_asm_elementwise(f"nanosleep.u32 {ns}; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def trace_event(buf_ptr, slot, task_id, ttype, sm, t0, t1, ENABLE: tl.constexpr):
    if ENABLE:
        base = buf_ptr + slot.to(tl.int64) * 4
        tl.store(base + 0, task_id.to(tl.int64) | (ttype.to(tl.int64) << 32))
        tl.store(base + 1, sm.to(tl.int64))
        tl.store(base + 2, t0)
        tl.store(base + 3, t1)


@triton.jit
def spin_wait_ge(ptr, target):
    """Acquire-spin on a 32-bit counter in global memory (lives in L2). Returns the observed value."""
    v = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    while v < target:
        v = tl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    return v


@triton.jit
def signal(ptr, inc):
    tl.atomic_add(ptr, inc, sem="release", scope="gpu")
