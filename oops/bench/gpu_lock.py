"""Cross-process exclusive lock for timed GPU work.

Several agents/scripts share the 3090 Ti. Anything whose timing matters (benchmarks,
baseline tok/s runs) must hold this lock; correctness-only tests need not.

    from oops.bench.gpu_lock import gpu_lock
    with gpu_lock():          # blocks until free
        measure(...)
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import time
from pathlib import Path

LOCK_DIR = Path(__file__).resolve().parents[2] / "data" / "locks"
_HELD: dict = {}


@contextlib.contextmanager
def gpu_lock(gpu: str | None = None, timeout_s: float | None = None):
    gpu = gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    path = LOCK_DIR / f"gpu{gpu}.lock"
    if _HELD.get(path):  # re-entrant within a process (e.g. a locked runner executing a test suite that locks)
        _HELD[path] += 1
        try:
            yield path
        finally:
            _HELD[path] -= 1
        return
    with open(path, "a+") as f:
        t0 = time.monotonic()
        if timeout_s is None:  # block in the kernel: queued with other blocking waiters (`flock` CLI users)
            fcntl.flock(f, fcntl.LOCK_EX)
        while timeout_s is not None:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if timeout_s is not None and time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f"GPU lock {path} busy for {timeout_s}s")
                time.sleep(0.5)
        f.seek(0), f.truncate(), f.write(f"{os.getpid()} {time.time():.0f}\n"), f.flush()
        _HELD[path] = 1
        try:
            yield path
        finally:
            _HELD[path] = 0
            fcntl.flock(f, fcntl.LOCK_UN)
