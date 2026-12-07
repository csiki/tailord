"""Contamination guard: a foreign process on the target GPU must be detected and flag the window."""
import os
import subprocess
import sys
import time

import pytest
import torch

from oops.bench.gpu_guard import GpuGuard
from oops.bench.harness import measure

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

CHILD = """
import torch, sys
torch.cuda.init(); x = torch.ones(1 << 20, device="cuda")
print("ready", flush=True)
for _ in range(400):           # ~ a few seconds of light GPU load, then exit on its own
    torch.cuda._sleep(5_000_000); torch.cuda.synchronize()
"""


@pytest.fixture
def foreign_proc():
    p = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    assert p.stdout.readline().strip() == "ready"
    time.sleep(0.5)
    yield p
    p.terminate()  # our own child process
    p.wait(timeout=10)


def test_own_process_is_not_foreign():
    torch.zeros(1, device="cuda")
    g = GpuGuard()
    assert os.getpid() not in g.foreign_compute_pids()


def test_static_info_and_sample():
    g = GpuGuard()
    s = g.sample()
    assert s.sm_mhz > 0 and s.mem_mhz > 0 and s.power_w > 0
    assert g.static_info()["max_sm_mhz"] > 0


def test_detects_foreign_process(foreign_proc):
    g = GpuGuard()
    assert foreign_proc.pid in g.foreign_compute_pids()
    ok, reasons = g.is_exclusive()
    assert not ok and any(str(foreign_proc.pid) in r for r in reasons)
    with g.monitor(0.02) as m:
        time.sleep(0.2)
    assert m.verdict.contaminated and len(m.verdict.samples) >= 2


def test_measure_flags_contamination(foreign_proc):
    r = measure(lambda: torch.cuda._sleep(100_000), reps=30, flush_l2=False)
    assert r.contaminated and r.reasons


def test_clean_window_when_exclusive():
    g = GpuGuard()
    ok, why = g.is_exclusive(settle_s=0.5)
    if not ok:
        pytest.skip(f"GPU is shared right now: {why}")
    with g.monitor(0.02) as m:
        time.sleep(0.1)
    assert not m.verdict.contaminated, m.verdict.reasons
