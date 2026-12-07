"""Block until the target GPU has no foreign compute process and at least `min_free_gib` free memory.

    from oops.bench.gpu_wait import wait_gpu_free
    with gpu_lock():
        wait_gpu_free(21.0)     # e.g. the user's other project loading a model on the 3090 Ti -> wait
"""
from __future__ import annotations

import os
import time


def wait_gpu_free(min_free_gib: float = 0.0, poll_s: float = 30.0, settle_polls: int = 2, log=print):
    from oops.bench.gpu_guard import GpuGuard
    import pynvml as nv
    g = GpuGuard()
    h = nv.nvmlDeviceGetHandleByIndex(g.index)
    ok, t0, said = 0, time.time(), False
    while True:
        # OOPS_GPU_SHARE=1: quality-only jobs on a shared GPU (A6000) only need the memory, not exclusivity
        foreign = [] if os.environ.get("OOPS_GPU_SHARE") == "1" else \
            [p for p in g.foreign_compute_pids() if p != os.getpid()]
        free = nv.nvmlDeviceGetMemoryInfo(h).free / 2**30
        if not foreign and free >= min_free_gib:
            ok += 1
            if ok >= settle_polls:
                if said:
                    log(f"GPU free after {time.time() - t0:.0f}s", flush=True)
                return
        else:
            ok = 0
            if not said:
                log(f"waiting for GPU: foreign pids {foreign}, free {free:.1f} GiB < {min_free_gib}", flush=True)
                said = True
        time.sleep(poll_s if ok == 0 else 5)
