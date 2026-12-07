"""Shared measurement harness for all OOpS 3090 Ti microbenchmarks.

Rules every benchmark follows (they are what make the numbers fit-able):
  * clocks locked (env_setup.sh) and logged per sample (NVML), so a throttled sample can be rejected
  * timing = CUDA events around a CUDA graph of R back-to-back launches (launch cost excluded), or
    in-kernel %globaltimer for persistent kernels; median of N trials, IQR kept
  * L2 flushed (64 MB write) before each trial when the working set must come from DRAM
  * every record is one JSON line: {bench, params..., t_s, bytes, flops, derived..., clocks...}
    appended to results/<bench>.jsonl; fit_hw.py consumes only these files
"""
import json, os, time, threading, statistics, platform, subprocess
from contextlib import contextmanager

RESULTS = os.environ.get("OOPS_RESULTS", os.path.join(os.path.dirname(__file__), "results"))
os.makedirs(RESULTS, exist_ok=True)

try:
    import torch
except ImportError:          # CPU-only checkout: fit/sim scripts still import this module
    torch = None


# ------------------------------------------------------------------ NVML
class Nvml:
    """Clock / power / temperature / throttle-reason sampler. Background thread at `hz`."""
    REASONS = {0x1: "gpu_idle", 0x2: "app_clock", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
               0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake", 0x100: "display_clock"}

    def __init__(self, idx=0, hz=200):
        self.ok = False
        self.samples, self.hz = [], hz
        try:
            import pynvml as N
            N.nvmlInit()
            self.N, self.h = N, N.nvmlDeviceGetHandleByIndex(idx)
            self.ok = True
        except Exception as e:                      # noqa
            self.err = repr(e)

    def snap(self):
        if not self.ok:
            return {}
        N, h = self.N, self.h
        r = dict(t=time.time(),
                 sm_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
                 mem_mhz=N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM),
                 power_w=N.nvmlDeviceGetPowerUsage(h) / 1000,
                 temp_c=N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU))
        try:
            r["throttle"] = int(N.nvmlDeviceGetCurrentClocksEventReasons(h))
        except Exception:
            r["throttle"] = int(N.nvmlDeviceGetCurrentClocksThrottleReasons(h))
        return r

    def static(self):
        if not self.ok:
            return {}
        N, h = self.N, self.h
        g = lambda f, *a: (lambda: f(h, *a))
        out = {}
        for k, f in dict(name=g(N.nvmlDeviceGetName), driver=lambda: N.nvmlSystemGetDriverVersion(),
                         vbios=g(N.nvmlDeviceGetVbiosVersion), power_limit_w=lambda: N.nvmlDeviceGetPowerManagementLimit(h) / 1000,
                         pcie_gen=g(N.nvmlDeviceGetCurrPcieLinkGeneration), pcie_width=g(N.nvmlDeviceGetCurrPcieLinkWidth),
                         max_sm_mhz=g(N.nvmlDeviceGetMaxClockInfo, N.NVML_CLOCK_SM),
                         max_mem_mhz=g(N.nvmlDeviceGetMaxClockInfo, N.NVML_CLOCK_MEM)).items():
            try:
                v = f()
                out[k] = v.decode() if isinstance(v, bytes) else v
            except Exception:
                pass
        return out

    @contextmanager
    def record(self):
        stop = threading.Event()
        buf = []

        def run():
            while not stop.is_set():
                buf.append(self.snap())
                time.sleep(1 / self.hz)
        th = threading.Thread(target=run, daemon=True)
        if self.ok:
            th.start()
        try:
            yield buf
        finally:
            stop.set()
            if self.ok:
                th.join()

    @staticmethod
    def summarize(buf):
        if not buf:
            return {}
        f = lambda k: [b[k] for b in buf if k in b]
        thr = 0
        for b in buf:
            thr |= b.get("throttle", 0) & ~0x1          # idle bit is not a problem
        return dict(sm_mhz=statistics.median(f("sm_mhz")), sm_mhz_min=min(f("sm_mhz")),
                    mem_mhz=statistics.median(f("mem_mhz")), power_w=max(f("power_w")),
                    temp_c=max(f("temp_c")), throttle=thr,
                    throttle_names=[n for bit, n in Nvml.REASONS.items() if thr & bit])


NVML = Nvml()


# ------------------------------------------------------------------ timing
_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(64 * 2**20 // 4, dtype=torch.int32, device="cuda")
    _FLUSH.zero_()


def bench(fn, reps=20, trials=15, warmup=3, flush=False, graph=True):
    """Median seconds per call of fn().
    graph=True: capture `reps` calls in a CUDA graph and replay (removes CPU launch overhead, keeps
    the GPU-side ~1-2 us inter-kernel gap which we measure separately in micro_launch).
    flush=True: L2 flushed before every trial (then reps should be 1 for a cold measurement)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        run = g.replay
    else:
        def run():
            for _ in range(reps):
                fn()
    ts = []
    for _ in range(trials):
        if flush:
            flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        run()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) / 1e3 / reps)
    ts.sort()
    q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]
    return dict(t_s=statistics.median(ts), t_p25=q(0.25), t_p75=q(0.75), t_min=ts[0])


# ------------------------------------------------------------------ results
class Writer:
    def __init__(self, name):
        self.path = os.path.join(RESULTS, name + ".jsonl")
        self.name = name

    def __call__(self, clocks=None, **rec):
        rec = dict(bench=self.name, **rec)
        if clocks:
            rec["clk"] = clocks
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        keys = [k for k in rec if k not in ("bench", "clk")]
        print("  " + "  ".join(f"{k}={_fmt(rec[k])}" for k in keys), flush=True)
        return rec


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def measure(w, fn, flush=False, reps=20, trials=15, **params):
    """bench + NVML window + write. params may include bytes=, flops= for derived rates."""
    with NVML.record() as buf:
        r = bench(fn, reps=reps, trials=trials, flush=flush)
    if "bytes" in params:
        r["GBps"] = params["bytes"] / r["t_s"] / 1e9
    if "flops" in params:
        r["TFps"] = params["flops"] / r["t_s"] / 1e12
    return w(clocks=Nvml.summarize(buf), **params, **r)


def load(name):
    p = os.path.join(RESULTS, name + ".jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def env_record():
    info = dict(host=platform.node(), python=platform.python_version(), nvml=NVML.static())
    if torch is not None and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(torch=torch.__version__, cuda=torch.version.cuda, device=p.name, sm=p.multi_processor_count,
                    cc=f"{p.major}.{p.minor}", vram=p.total_memory, l2=getattr(p, "L2_cache_size", None))
        try:
            import triton
            info["triton"] = triton.__version__
        except ImportError:
            pass
    try:
        info["nvidia_smi_q"] = subprocess.run(["nvidia-smi", "-q", "-d", "CLOCK,PERFORMANCE,POWER"],
                                              capture_output=True, text=True, timeout=10).stdout
    except Exception:
        pass
    json.dump(info, open(os.path.join(RESULTS, "env.json"), "w"), indent=1)
    return info


N_SM = 84
