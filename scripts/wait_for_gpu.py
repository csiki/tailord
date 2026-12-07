"""Block until the target GPU has been free for N consecutive minutes, then print one line and exit.

Free = no foreign compute process and device utilization < 5% (max of several samples per poll).
  .venv/bin/python scripts/wait_for_gpu.py [--index 1] [--minutes 5] [--interval 60]
Meant to be watched by a Monitor: it prints exactly one line ("GPU <i> FREE ...") on success.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oops.bench.gpu_guard import GpuGuard  # noqa: E402


def poll_free(g: GpuGuard, n: int = 5, dt: float = 0.2) -> bool:
    for _ in range(n):
        s = g.sample()
        if s.foreign_pids or s.util_gpu >= g.util_threshold or s.foreign_sm_util[0] >= g.util_threshold:
            return False
        time.sleep(dt)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=1, help="nvidia-smi / NVML index (PCI order)")
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--interval", type=float, default=60)
    a = ap.parse_args()
    g = GpuGuard(nvml_index=a.index)
    need = max(1, round(a.minutes * 60 / a.interval))
    streak = 0
    while True:
        streak = streak + 1 if poll_free(g) else 0
        if streak >= need:
            print(f"GPU {a.index} FREE for {a.minutes:g} min (no foreign compute procs, util<5%) "
                  f"at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
