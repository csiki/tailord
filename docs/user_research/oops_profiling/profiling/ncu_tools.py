"""Nsight Compute / Nsight Systems hooks: command builders, metric sets, CSV/SQLite parsers -> per-kernel records.

Why each tool:
  ncu  per-kernel counters (exact bytes, pipe utilisation, stall reasons, occupancy limiters, SASS-level PC sampling).
       Aggregated over the kernel's life: perfect for microbenchmarks, coarse for a megakernel (use mk trace there).
  nsys timeline + GPU Metrics Sampling (10-200 kHz SM-active / tensor-active / DRAM-bw / PCIe counters) -> the only
       counter view that is TIME-RESOLVED inside a single long megakernel launch.
  NVTX ranges around every bench call so both tools can filter (ncu --nvtx --nvtx-include "gemv/").

Usage:
  python ncu_tools.py ncu   --set oops  -- python micro_ops.py --only gemv --quick
  python ncu_tools.py nsys  -- python mk_proto.py --model main
  python ncu_tools.py parse-ncu reports/x.csv          -> results/ncu_<name>.jsonl
  python ncu_tools.py parse-nsys reports/x.sqlite      -> results/nsys_metrics.jsonl
"""
import csv, json, os, subprocess, sys, sqlite3
from common import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
os.makedirs(REPORTS, exist_ok=True)

# ---------------------------------------------------------------- metric sets (GA102 / sm_86 names)
METRICS = {
    "time": ["gpu__time_duration.sum", "sm__cycles_elapsed.avg", "sm__cycles_active.avg",
             "sm__cycles_elapsed.avg.per_second"],
    "dram": ["dram__bytes_read.sum", "dram__bytes_write.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
             "dram__bytes_read.sum.per_second"],
    "l2": ["lts__t_bytes.sum", "lts__t_sector_hit_rate.pct", "lts__t_sectors_op_read.sum", "lts__t_sectors_op_atom.sum",
           "lts__t_sectors_op_red.sum", "lts__t_sectors_aperture_sysmem_op_read.sum",
           "lts__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l1": ["l1tex__t_bytes.sum", "l1tex__t_sector_hit_rate.pct", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
           "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "l1tex__throughput.avg.pct_of_peak_sustained_active"],
    "occupancy": ["sm__warps_active.avg.pct_of_peak_sustained_active", "sm__maximum_warps_per_active_cycle_pct",
                  "launch__occupancy_limit_registers", "launch__occupancy_limit_shared_mem", "launch__occupancy_limit_warps",
                  "launch__occupancy_limit_blocks", "launch__registers_per_thread", "launch__shared_mem_per_block_dynamic",
                  "launch__shared_mem_per_block_static", "launch__grid_size", "launch__block_size", "launch__waves_per_multiprocessor"],
    "pipes": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
              "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
              "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
              "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
              "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
              "sm__pipe_shared_cycles_active.avg.pct_of_peak_sustained_active",
              "smsp__issue_active.avg.pct_of_peak_sustained_active", "smsp__inst_executed.sum",
              "smsp__inst_executed_pipe_tensor_op_hmma.sum"],
    "flops": ["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
              "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum",
              "smsp__sass_thread_inst_executed_op_integer_pred_on.sum", "smsp__sass_thread_inst_executed_op_conversion_pred_on.sum"],
    "stalls": ["smsp__warp_issue_stalled_%s_per_warp_active.pct" % s for s in
               ["long_scoreboard", "short_scoreboard", "barrier", "membar", "wait", "math_pipe_throttle", "mio_throttle",
                "lg_throttle", "tex_throttle", "not_selected", "selected", "no_instruction", "dispatch_stall", "drain",
                "imc_miss", "branch_resolving", "sleeping", "misc"]],
}
SETS = {
    "oops": sum(METRICS.values(), []),                  # everything above, ~6-10 replay passes
    "mem": METRICS["time"] + METRICS["dram"] + METRICS["l2"] + METRICS["occupancy"],
    "pipe": METRICS["time"] + METRICS["pipes"] + METRICS["flops"] + METRICS["stalls"],
}


def ncu_cmd(target, name, mset="oops", nvtx=None, kernel=None, full=False, launch_count=None):
    """--clock-control none: keep OUR locked clocks (ncu would otherwise lock to base clock and skew everything).
    --cache-control all: flush caches between replay passes (cold, like decode weights). Use none for L2 benches."""
    c = ["ncu", "--target-processes", "all", "--clock-control", "none", "--cache-control", "all",
         "--replay-mode", "kernel", "-f", "-o", os.path.join(REPORTS, name)]
    if full:
        c += ["--set", "full", "--import-source", "yes"]           # + SourceCounters = per-SASS-line stall sampling
    else:
        c += ["--metrics", ",".join(SETS[mset])]
    if nvtx:
        c += ["--nvtx", "--nvtx-include", nvtx]
    if kernel:
        c += ["-k", f"regex:{kernel}"]
    if launch_count:
        c += ["-c", str(launch_count)]
    return c + ["--"] + target


def ncu_export(name):
    rep = os.path.join(REPORTS, name + ".ncu-rep")
    raw = os.path.join(REPORTS, name + ".csv")
    with open(raw, "w") as f:
        subprocess.run(["ncu", "-i", rep, "--page", "raw", "--csv"], stdout=f, check=True)
    src = os.path.join(REPORTS, name + "_source.csv")
    with open(src, "w") as f:                                       # per-SASS stall samples (needs --set full)
        subprocess.run(["ncu", "-i", rep, "--page", "source", "--csv", "--print-source", "sass"], stdout=f)
    return raw


def parse_ncu_csv(path, out_name=None):
    rows = list(csv.reader(open(path)))
    hdr_i = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    hdr, units = rows[hdr_i], rows[hdr_i + 1]
    recs = []
    for r in rows[hdr_i + 2:]:
        if len(r) != len(hdr):
            continue
        d = {}
        for k, u, v in zip(hdr, units, r):
            v2 = v.replace(",", "")
            try:
                v2 = float(v2)
                # normalise units to base SI
                v2 *= {"nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9,
                       "byte/second": 1, "Gbyte/second": 1e9, "Tbyte/second": 1e12, "Mbyte/second": 1e6,
                       "cycle/nsecond": 1e9, "cycle/usecond": 1e6}.get(u, 1)
            except ValueError:
                v2 = v
            d[k] = v2
        recs.append(d)
    if out_name:
        with open(os.path.join(RESULTS, f"ncu_{out_name}.jsonl"), "w") as f:
            for d in recs:
                f.write(json.dumps(d) + "\n")
    return recs


def summarize_kernel(d):
    """Derived, model-facing numbers from one ncu record."""
    g = lambda k, z=0.0: d.get(k, z) if isinstance(d.get(k, z), float) else z
    t = g("gpu__time_duration.sum")
    st = {k.split("stalled_")[1].split("_per_warp")[0]: g(k) for k in d if "warp_issue_stalled" in k}
    return dict(kernel=d.get("Kernel Name"), t_s=t,
                dram_GBps=(g("dram__bytes_read.sum") + g("dram__bytes_write.sum")) / max(t, 1e-12) / 1e9,
                dram_pct=g("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                l2_hit=g("lts__t_sector_hit_rate.pct"), occ=g("sm__warps_active.avg.pct_of_peak_sustained_active"),
                tc_pct=g("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"),
                fma_pct=g("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"),
                alu_pct=g("sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active"),
                issue_pct=g("smsp__issue_active.avg.pct_of_peak_sustained_active"),
                sm_active=g("sm__cycles_active.avg") / max(g("sm__cycles_elapsed.avg"), 1),
                top_stalls=sorted(st.items(), key=lambda x: -x[1])[:4],
                regs=g("launch__registers_per_thread"), smem=g("launch__shared_mem_per_block_dynamic") + g("launch__shared_mem_per_block_static"))


# ---------------------------------------------------------------- nsys
def nsys_cmd(target, name, metrics_hz=20000):
    """GPU Metrics Sampling: SM active, tensor active, DRAM read/write bandwidth, PCIe, per sample.
    --cuda-graph-trace=node: see individual kernels inside our CUDA graphs."""
    return ["nsys", "profile", "-f", "true", "-o", os.path.join(REPORTS, name), "-t", "cuda,nvtx,osrt",
            "--cuda-graph-trace=node", "--gpu-metrics-devices=0", f"--gpu-metrics-frequency={metrics_hz}",
            "--export=sqlite"] + target


def parse_nsys_metrics(sqlite_path, out_name="nsys_metrics"):
    """GPU_METRICS (timestamp, metricId, value) + TARGET_INFO_GPU_METRICS (metricId -> name) -> wide rows.
    Table names follow nsys 2023-2025 export schema; adjust if your version differs."""
    con = sqlite3.connect(sqlite_path)
    names = dict(con.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS"))
    rows = {}
    for ts, mid, val in con.execute("SELECT timestamp, metricId, value FROM GPU_METRICS"):
        rows.setdefault(ts, {})[names.get(mid, str(mid))] = val
    kern = list(con.execute("SELECT start, end, (SELECT value FROM StringIds WHERE id = shortName) "
                            "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"))
    with open(os.path.join(RESULTS, out_name + ".jsonl"), "w") as f:
        for ts in sorted(rows):
            f.write(json.dumps(dict(ts=ts, **rows[ts])) + "\n")
    with open(os.path.join(RESULTS, out_name + "_kernels.jsonl"), "w") as f:
        for s, e, n in kern:
            f.write(json.dumps(dict(start=s, end=e, name=n)) + "\n")
    return len(rows), len(kern)


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0]
    if cmd in ("ncu", "nsys"):
        i = a.index("--")
        opts, target = a[1:i], a[i + 1:]
        name = os.path.splitext(os.path.basename(target[1] if len(target) > 1 else target[0]))[0]
        if cmd == "ncu":
            mset = opts[opts.index("--set") + 1] if "--set" in opts else "oops"
            full = mset == "full"
            subprocess.run(ncu_cmd(target, name, mset if not full else "oops", full=full), check=False)
            recs = parse_ncu_csv(ncu_export(name), name)
            for d in recs:
                print(summarize_kernel(d))
        else:
            subprocess.run(nsys_cmd(target, name), check=False)
            print(parse_nsys_metrics(os.path.join(REPORTS, name + ".sqlite")))
    elif cmd == "parse-ncu":
        for d in parse_ncu_csv(a[1], os.path.splitext(os.path.basename(a[1]))[0]):
            print(summarize_kernel(d))
    elif cmd == "parse-nsys":
        print(parse_nsys_metrics(a[1]))
