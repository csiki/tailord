"""NVML contamination guard and telemetry sampler for the target GPU.

Unlocked-clock protocol (no sudo): every measurement window is sampled in a background thread
(SM/mem clock, power, temperature, utilization, throttle reasons, foreign processes) so that
samples can be clock-normalized and contaminated windows rejected.

A window is *contaminated* if a compute process other than ours is resident on the GPU, or if any
foreign process shows SM utilization (NVML per-process accounting), or if device utilization was
above threshold right before the window started.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field

import pynvml as nv

# Throttle reasons that do not invalidate a measurement under the unlocked protocol.
BENIGN_THROTTLE = (
    nv.nvmlClocksThrottleReasonGpuIdle
    | nv.nvmlClocksThrottleReasonApplicationsClocksSetting
    | nv.nvmlClocksThrottleReasonSwPowerCap
)
BAD_THROTTLE = (
    nv.nvmlClocksThrottleReasonHwSlowdown
    | nv.nvmlClocksThrottleReasonSwThermalSlowdown
    | nv.nvmlClocksThrottleReasonHwThermalSlowdown
    | nv.nvmlClocksThrottleReasonHwPowerBrakeSlowdown
)

_nvml_ready = False
# In the host (init) PID namespace every real process is visible in /proc. NVML's per-process
# accounting sometimes reports a non-existent pid (seen: pid 521 at 99% during PCIe copies);
# such phantom entries are ignored there. Inside a container we cannot tell, so keep them all.
_INIT_PIDNS = os.path.exists("/proc/self/ns/pid") and os.readlink("/proc/self/ns/pid") == "pid:[4026531836]"


def _real_pid(pid: int) -> bool:
    return not _INIT_PIDNS or os.path.exists(f"/proc/{pid}")


def _init():
    global _nvml_ready
    if not _nvml_ready:
        nv.nvmlInit()
        _nvml_ready = True


def resolve_nvml_index() -> int:
    """NVML index of the CUDA device we run on (NVML enumerates in PCI bus order)."""
    if v := os.environ.get("OOPS_NVML_INDEX"):
        return int(v)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and vis.split(",")[0].strip().isdigit():
        return int(vis.split(",")[0])
    try:  # fall back to UUID match through torch
        import torch

        uuid = str(torch.cuda.get_device_properties(0).uuid)
        _init()
        for i in range(nv.nvmlDeviceGetCount()):
            if uuid in nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(i)):
                return i
    except Exception:
        pass
    return 0


@dataclass
class Sample:
    t: float
    sm_mhz: int
    mem_mhz: int
    power_w: float
    temp_c: int
    util_gpu: int
    util_mem: int
    throttle: int
    foreign_pids: tuple
    foreign_sm_util: tuple  # (util %, pid)


@dataclass
class Verdict:
    contaminated: bool
    reasons: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    bad_throttle: bool = False

    def summary(self) -> dict:
        s = self.samples
        if not s:
            return {"n_tel": 0}
        med = lambda xs: float(sorted(xs)[len(xs) // 2])  # noqa: E731
        return {
            "n_tel": len(s),
            "sm_mhz_med": med([x.sm_mhz for x in s]),
            "sm_mhz_min": float(min(x.sm_mhz for x in s)),
            "mem_mhz_med": med([x.mem_mhz for x in s]),
            "power_w_med": med([x.power_w for x in s]),
            "power_w_max": max(x.power_w for x in s),
            "temp_c_max": max(x.temp_c for x in s),
            "throttle_or": int(_or([x.throttle for x in s])),
        }


def _or(xs):
    r = 0
    for x in xs:
        r |= x
    return r


class GpuGuard:
    def __init__(self, nvml_index: int | None = None, util_threshold: int = 5, foreign_util_threshold: int = 1,
                 own_pids=None):
        _init()
        self.index = resolve_nvml_index() if nvml_index is None else nvml_index
        self.h = nv.nvmlDeviceGetHandleByIndex(self.index)
        self.util_threshold = util_threshold
        self.foreign_util_threshold = foreign_util_threshold
        self.own_pids = set(own_pids or ()) | {os.getpid()}
        self._last_putil_ts = int(time.time() * 1e6)

    # ---- point queries -------------------------------------------------------------------
    def foreign_compute_pids(self) -> tuple:
        procs = nv.nvmlDeviceGetComputeRunningProcesses(self.h)
        return tuple(sorted(p.pid for p in procs if p.pid not in self.own_pids))

    def foreign_sm_util(self) -> tuple[int, int]:
        """(max SM util %, pid) of foreign processes since the last call; (0, 0) if unsupported."""
        try:
            stats = nv.nvmlDeviceGetProcessUtilization(self.h, self._last_putil_ts)
        except nv.NVMLError:
            return 0, 0
        self._last_putil_ts = max([self._last_putil_ts] + [s.timeStamp for s in stats])
        return max([(s.smUtil, s.pid) for s in stats if s.pid not in self.own_pids and _real_pid(s.pid)]
                   + [(0, 0)])

    def sample(self) -> Sample:
        h = self.h
        u = nv.nvmlDeviceGetUtilizationRates(h)
        return Sample(
            t=time.time(),
            sm_mhz=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            mem_mhz=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
            power_w=nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
            temp_c=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            util_gpu=u.gpu,
            util_mem=u.memory,
            throttle=nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),
            foreign_pids=self.foreign_compute_pids(),
            foreign_sm_util=self.foreign_sm_util(),
        )

    def is_exclusive(self, settle_s: float = 0.0) -> tuple[bool, list]:
        """True if no foreign compute process and device util < threshold.

        Call while *we* are idle (util is device-wide); `settle_s` waits for NVML's util window.
        """
        if settle_s:
            time.sleep(settle_s)
        s = self.sample()
        reasons = []
        if s.foreign_pids:
            reasons.append(f"foreign compute pids {list(s.foreign_pids)}")
        if s.util_gpu >= self.util_threshold:
            reasons.append(f"device util {s.util_gpu}% >= {self.util_threshold}%")
        if s.foreign_sm_util[0] >= self.foreign_util_threshold:
            reasons.append("foreign process SM util {}% (pid {})".format(*s.foreign_sm_util))
        return not reasons, reasons

    def static_info(self) -> dict:
        h = self.h
        info = {
            "nvml_index": self.index,
            "gpu_name": nv.nvmlDeviceGetName(h),
            "gpu_uuid": nv.nvmlDeviceGetUUID(h),
            "pci_bus_id": nv.nvmlDeviceGetPciInfo(h).busId,
            "driver": nv.nvmlSystemGetDriverVersion(),
            "power_limit_w": nv.nvmlDeviceGetPowerManagementLimit(h) / 1000.0,
            "max_sm_mhz": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_SM),
            "max_mem_mhz": nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM),
        }
        return {k: (v.decode() if isinstance(v, bytes) else v) for k, v in info.items()}

    # ---- window monitor -------------------------------------------------------------------
    def monitor(self, interval_s: float = 0.05, check_before: bool = False):
        return _Monitor(self, interval_s, check_before)

    # ---- optional locked-clock mode (needs root; never called implicitly) ------------------
    def lock_clocks(self, sm_mhz: int) -> bool:
        r = subprocess.run(["nvidia-smi", "-i", str(self.index), "-lgc", f"{sm_mhz},{sm_mhz}"],
                           capture_output=True, text=True)
        return r.returncode == 0

    def reset_clocks(self) -> bool:
        r = subprocess.run(["nvidia-smi", "-i", str(self.index), "-rgc"], capture_output=True, text=True)
        return r.returncode == 0


class _Monitor:
    """Context manager: samples telemetry in a thread; `.verdict` is set on exit."""

    def __init__(self, guard: GpuGuard, interval_s: float, check_before: bool):
        self.g, self.dt, self.check_before = guard, interval_s, check_before
        self.samples: list[Sample] = []
        self.pre_reasons: list = []
        self.verdict: Verdict | None = None
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(self.g.sample())
            except nv.NVMLError:
                pass
            self._stop.wait(self.dt)

    def __enter__(self):
        if self.check_before:
            _, self.pre_reasons = self.g.is_exclusive()
        self.g.foreign_sm_util()  # reset per-process util window to "now"
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.samples.append(self.g.sample())
        reasons = [f"pre: {r}" for r in self.pre_reasons]
        pids = sorted({p for s in self.samples for p in s.foreign_pids})
        if pids:
            reasons.append(f"foreign compute pids {pids}")
        fu = max(s.foreign_sm_util for s in self.samples)
        if fu[0] >= self.g.foreign_util_threshold:
            reasons.append("foreign process SM util {}% (pid {})".format(*fu))
        bad = bool(_or(s.throttle for s in self.samples) & BAD_THROTTLE)
        self.verdict = Verdict(bool(reasons), reasons, self.samples, bad)
        return False
