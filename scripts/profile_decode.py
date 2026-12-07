#!/usr/bin/env python
"""nsys-based profiler for the fast decode graphs (FastModel / FastMoE), bench_spec-style.

Default mode (outer): takes oops.bench.gpu_lock + wait_gpu_free, runs this script's `--inner` phase under

    nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi ...

exports the .nsys-rep to sqlite, runs `nsys stats` (cuda_gpu_kern_sum, nvtx_kern_sum), and parses the sqlite into
  * per-kernel-name us / count / share (whole profiled region and per config),
  * per decode step: wall, busy (sum of kernel durations), gaps between consecutive graph nodes, top gap sites,
  * per-op and per-family us (ops matched in program order to the kernel stream, using an eager NVTX-annotated
    pass of the same program to learn how many kernels each StepOp launches), DRAM bytes per family from the
    model's own byte model (StepOp.bytes_fn, the same bytes bench_fast's op_breakdown / oops.perf.sol use) -> % SOL,
  * a bottleneck verdict,
and writes data/measurements/profiles/<tag>/{profile.nsys-rep, profile.sqlite, *.csv, ops.json, result.json, report.md}.

    # 4B int8 maxtps, plain + MTP-3 at 4k
    .venv/bin/python scripts/profile_decode.py --tag 4b_int8_4k --precision int8 --qckpt none --depth 4096 --configs plain,k3
    # 35B int4
    .venv/bin/python scripts/profile_decode.py --tag 35b_int4_4k --model models/hf/Qwen3.6-35B-A3B \
        --qckpt models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/runs/gptq_int4/qweights_head8_mtpq.pt \
        --precision int4 --moe-fmt int4 --prefill-chunk 2048 --light-state --min-free 22 --depth 4096 --configs plain,k3
    # parse an existing report again
    .venv/bin/python scripts/profile_decode.py --parse data/measurements/profiles/4b_int8_4k
    # hardware counters (needs NVreg_RestrictProfilingToAdminUsers=0; fails with ERR_NVGPUCTRPERM until then)
    .venv/bin/python scripts/profile_decode.py --tag 4b_int8_ncu --precision int8 --qckpt none --ncu --ncu-kernels 'gemv|attn|gdn|moe'

Rules: GPU 1 only (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1), run it as a systemd user unit for anything
long (plan/STATE.md §0). The inner process does not take the lock (the outer holds it while nsys runs).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT_ROOT = ROOT / "data/measurements/profiles"
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
QCKPT = ROOT / "models/tailord/qwen35_4b_3090ti_sa_maxtps/gptq_int4_head8"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"
BW = 951.5e9          # measured DRAM read peak (hw/3090ti/constants.yaml); SOL = bytes / BW
NODE_FLOOR_US = 0.63  # CUDA-graph node launch (data/measurements/launch, triton_noop graph)

NCU_METRICS = ("dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,"
               "sm__warps_active.avg.pct_of_peak_sustained_active,"
               "smsp__average_warp_latency_issue_stalled_long_scoreboard.ratio,"
               "smsp__average_warp_latency_issue_stalled_barrier.ratio,"
               "smsp__average_warp_latency_issue_stalled_wait.ratio,"
               "smsp__average_warp_latency_issue_stalled_short_scoreboard.ratio,"
               "smsp__average_warp_latency_issue_stalled_math_pipe_throttle.ratio,"
               "smsp__average_warp_latency_issue_stalled_lg_throttle.ratio,"
               "gpu__time_duration.sum,dram__bytes_read.sum,lts__t_bytes.sum,"
               "sm__throughput.avg.pct_of_peak_sustained_elapsed")

# kernel name -> family (fallback when a kernel cannot be matched to a StepOp)
NAME_FAMILY = [
    (r"gemv_mmaa_kernel|gemv_mma_kernel|gemv_kernel", "dense_gemv"),
    (r"exact_cc_kernel|exact_mma_kernel|exact_mmaa_kernel|_bound_kernel|_select_kernel", "lm_head"),
    (r"_attn_step_kernel|_attn_split_kernel|_attn_reduce_kernel", "attn"),
    (r"_gdn_step_kernel|_gdn_replay_kernel|_gdn_kernel", "gdn"),
    (r"moe_gemv_kernel|moe_mmaa_kernel", "experts"),
    (r"moe_route_kernel", "router"),
    (r"moe_layer_kernel|moe_down_combine_kernel", "experts"),
    (r"topk_union_kernel", "topk"),
    (r"combine_kernel|combine_rows_kernel", "combine"),
    (r"_add_rmsnorm_kernel|_qk_norm_rope_kernel", "norm"),
    (r"index_select|indexSelect|index_elementwise", "embed"),
    (r"_argmax|_sample_partial|_finalize|_verify|_gather_row|_mtp_prep|_decode_finalize|_spec_finalize", "misc"),
]
# StepOp name -> family (preferred)
OP_FAMILY = [
    (r"^L\d+\.(in_proj|out_proj|gate_up|down)$", "dense_proj"),
    (r"^L\d+\.router$", "router"), (r"^L\d+\.moe_route$", "router+topk+shared"),
    (r"^L\d+\.topk$", "topk"), (r"^L\d+\.moe_(up|down|layer)$", "experts"),
    (r"^L\d+\.combine$", "combine"), (r"^L\d+\.moe_norm$", "norm"),
    (r"^L\d+\.attn$", "attn"), (r"^L\d+\.gdn$", "gdn"),
    (r"^lm_head$", "lm_head"), (r"^mtp\d*\.lm_head$", "draft_head"),
    (r"^mtp\d*\.(fc|in_proj|out_proj|gate_up|down|router|topk|moe_up|moe_down|combine|moe_norm|moe_route)$", "mtp_dense"),
    (r"^mtp\d*\.attn$", "mtp_attn"), (r"^mtp\d*\.gdn$", "mtp_gdn"),
    (r"^embed$", "embed"),
    (r"^(argmax|sample|finalize|accept|verify|mtp\d*\.(prep|gather|argmax|sample|finalize))$", "misc"),
]


def family_of_op(name):
    for pat, fam in OP_FAMILY:
        if re.match(pat, name):
            return fam
    return "other"


def family_of_kernel(name):
    for pat, fam in NAME_FAMILY:
        if re.search(pat, name):
            return fam
    return "other"


def short_kernel(name: str) -> str:
    n = re.sub(r"\(.*$", "", name)
    n = re.sub(r"^void ", "", n)
    n = n.split("<")[0]
    return n.split("::")[-1][:60]


# ----------------------------------------------------------------------------------------------- inner (profiled)
def inner(a):
    import torch
    from transformers import AutoTokenizer
    from bench_spec import stream_ids
    from oops.model.fast_moe import load_fast

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = Path(a.model).resolve() if a.model else MODEL
    tok = AutoTokenizer.from_pretrained(model)
    d = a.depth
    ids = stream_ids(tok, d + 16)[:d]
    xkw = dict(moe_fmt=a.moe_fmt, prefill_chunk=a.prefill_chunk) if a.moe_fmt or a.model else {}
    qck = None if str(a.qckpt) == "none" else Path(a.qckpt)
    fm = load_fast(model, **xkw, precision=a.precision, max_len=d + a.n_new + 64, qckpt=qck,
                   draft_rank=a.rank or RANK, draft_vocab=98304)
    fm.build()
    configs = a.configs.split(",")
    ks = [0 if c == "plain" else int(c[1:]) for c in configs]
    nvtx = torch.cuda.nvtx
    cudart = torch.cuda.cudart()
    fm.prefill(ids, mtp=True, temperature=0.0, seed=0)
    st = fm.save_state(light=a.light_state)
    # make sure every graph exists before the profiled region (capture + warmup are not what we measure)
    for k in ks:
        fm.load_state(st)
        fm.generate_spec(ids, min(a.n_new, 32), k=k, temperature=0.0, seed=0, chunk=a.chunk, k_max=a.k_max,
                         prefilled=True)
    torch.cuda.synchronize()
    ops_meta = {"model": str(model), "precision": a.precision, "qckpt": str(a.qckpt), "depth": d, "configs": {},
                "clock": _clocks(), "env": _env()}
    cudart.cudaProfilerStart()
    # phase A: eager pass over each program, one NVTX range per StepOp -> kernel names per op
    if not a.no_map:
        for cfg, k in zip(configs, ks):
            keys = [(0, 0)] if k == 0 else [(k, k), (1, k)]
            for kv, kd in keys:
                pkey = f"{cfg}|kv{kv}kd{kd}"
                prog = fm.program_spec(kv, kd, False)
                fm.load_state(st)
                torch.cuda.synchronize()
                meta = []
                nvtx.range_push(f"map:{pkey}")
                for i, op in enumerate(prog):
                    nvtx.range_push(f"op:{pkey}:{i}:{op.name}")
                    op.fn()
                    nvtx.range_pop()
                    try:
                        nb = float(op.bytes_fn(d + 1))
                    except Exception:
                        nb = 0.0
                    meta.append({"i": i, "name": op.name, "kind": op.kind, "layer": op.layer, "bytes": nb,
                                 "family": family_of_op(op.name)})
                torch.cuda.synchronize()
                nvtx.range_pop()
                ops_meta["configs"][pkey] = {"k": k, "kv": kv, "kd": kd, "ops": meta}
        fm.load_state(st)
    # phase B: the real thing (graph replays, bench_spec-style)
    stats = {}
    for cfg, k in zip(configs, ks):
        fm.load_state(st)
        torch.cuda.synchronize()
        nvtx.range_push(f"run:{cfg}")
        fm.generate_spec(ids, a.n_new, k=k, temperature=0.0, seed=0, chunk=a.chunk, k_max=a.k_max, prefilled=True)
        torch.cuda.synchronize()
        nvtx.range_pop()
        r = dict(fm.last_stats)
        stats[cfg] = {kk: (v if isinstance(v, (int, float, str, list, dict)) else str(v)) for kk, v in r.items()}
        print(f"{cfg}: {r['tok_s_gpu']:.1f} tok/s GPU, {r['gen']} tokens, {r['cycles']} cycles, "
              f"p_at {[round(x, 3) for x in r['p_at'][:k]]}", flush=True)
    cudart.cudaProfilerStop()
    ops_meta["stats"] = stats
    (out / "ops.json").write_text(json.dumps(ops_meta, indent=1, default=str))


def _clocks():
    try:
        r = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"n/a ({e})"


def _env():
    try:
        from oops.bench.harness import env_fingerprint
        e = env_fingerprint()
        return {k: e.get(k) for k in ("gpu_name", "clock_mode", "sm_clock_mhz", "driver", "torch", "triton")}
    except Exception as e:  # noqa: BLE001
        return {"err": str(e)}


# ----------------------------------------------------------------------------------------------- outer (lock + nsys)
def outer(a):
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    out = OUT_ROOT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    inner_args = [sys.executable, str(Path(__file__).resolve()), "--inner", "--out", str(out)] + _passthrough(a)
    rep = out / "profile.nsys-rep"
    print(f"[{time.strftime('%H:%M:%S')}] waiting for GPU lock ...", flush=True)
    with gpu_lock():
        wait_gpu_free(a.min_free)
        print(f"[{time.strftime('%H:%M:%S')}] lock held, clocks {_clocks()}", flush=True)
        if a.ncu:
            return run_ncu(a, out, inner_args)
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true",
               "-o", str(rep)] + inner_args
        print(" ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        if r.returncode != 0:
            print(f"nsys profile exit {r.returncode}", flush=True)
            return r.returncode
    # off the lock: export + parse (CPU only)
    return parse(out, a)


def _passthrough(a):
    args = ["--precision", a.precision, "--qckpt", str(a.qckpt), "--depth", str(a.depth), "--configs", a.configs,
            "--n-new", str(a.n_new), "--chunk", str(a.chunk), "--k-max", str(a.k_max),
            "--prefill-chunk", str(a.prefill_chunk)]
    if a.model:
        args += ["--model", str(a.model)]
    if a.moe_fmt:
        args += ["--moe-fmt", a.moe_fmt]
    if a.rank:
        args += ["--rank", str(a.rank)]
    if a.light_state:
        args.append("--light-state")
    if a.no_map:
        args.append("--no-map")
    return args


def run_ncu(a, out, inner_args):
    """Hardware counters on a kernel subset (one short plain run, graph nodes profiled individually)."""
    csvp = out / "ncu.csv"
    cmd = ["ncu", "--target-processes", "all", "--graph-profiling", "node", "--csv", "--page", "raw",
           "--kernel-name", f"regex:{a.ncu_kernels}", "--launch-skip", str(a.ncu_skip),
           "--launch-count", str(a.ncu_count), "--metrics", NCU_METRICS] + inner_args + ["--no-map"]
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
    (out / "ncu.stderr").write_text(r.stderr)
    txt = r.stdout + r.stderr
    if "ERR_NVGPUCTRPERM" in txt or "permission" in txt.lower() and "counter" in txt.lower():
        msg = ("ncu: ERR_NVGPUCTRPERM - GPU performance counters are restricted to admin users. The user must enable "
               "them once (needs root + driver reload or reboot):\n"
               "  echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-prof.conf\n"
               "  (then reboot, or unload/reload the nvidia modules). Nothing else of this profiler needs it.")
        print(msg, flush=True)
        (out / "report.md").write_text(f"# ncu {a.tag}\n\n{msg}\n")
        return 2
    csvp.write_text(r.stdout)
    rows = list(csv.DictReader(l for l in r.stdout.splitlines() if not l.startswith("==")))
    (out / "report.md").write_text(f"# ncu {a.tag}\n\n{len(rows)} kernel launches profiled; raw CSV in ncu.csv "
                                   f"(metrics: {NCU_METRICS}).\n")
    print(f"ncu: {len(rows)} rows -> {csvp}", flush=True)
    return r.returncode


# ----------------------------------------------------------------------------------------------- parse
def _q(con, sql):
    try:
        return con.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        print(f"sqlite: {e} for: {sql[:80]}", flush=True)
        return []


def load_sqlite(db: Path):
    con = sqlite3.connect(str(db))
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    kcols = {r[1] for r in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_col = "demangledName" if "demangledName" in kcols else ("shortName" if "shortName" in kcols else None)
    extra = ", ".join(f"k.{c}" if c in kcols else f"NULL AS {c}" for c in ("graphNodeId", "graphId"))
    kern = _q(con, f"SELECT k.start, k.end, k.correlationId, k.gridX, k.gridY, k.gridZ, k.blockX, s.value, "
                   f"{extra}, k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.{name_col} "
                   f"ORDER BY k.start")
    kern = [dict(start=r[0], end=r[1], corr=r[2], grid=(r[3], r[4], r[5]), block=r[6], name=r[7] or "?",
                 node=r[8], graph=r[9], stream=r[10]) for r in kern]
    rt = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        rt = _q(con, "SELECT start, end, correlationId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME")
    nv = []
    if "NVTX_EVENTS" in tables:
        nv = _q(con, "SELECT start, end, text, globalTid, eventType FROM NVTX_EVENTS WHERE text IS NOT NULL")
    con.close()
    return kern, [dict(start=r[0], end=r[1], corr=r[2], tid=r[3]) for r in rt], \
        [dict(start=r[0], end=r[1], text=r[2], tid=r[3]) for r in nv if r[1] is not None]


def map_ops(kern, rt, nv):
    """Phase A: kernels launched inside 'op:<pkey>:<i>:<name>' NVTX ranges (host API time inside the range)."""
    api = {r["corr"]: r for r in rt}
    ranges = [r for r in nv if r["text"].startswith("op:")]
    ranges.sort(key=lambda r: r["start"])
    starts = [r["start"] for r in ranges]
    import bisect
    op_kernels = defaultdict(list)   # pkey -> {i -> [names]}
    mapped = set()
    for k in kern:
        r = api.get(k["corr"])
        if r is None:
            continue
        j = bisect.bisect_right(starts, r["start"]) - 1
        while j >= 0:
            rg = ranges[j]
            if rg["start"] <= r["start"] <= rg["end"] and rg["tid"] == r["tid"]:
                _, pkey, i, name = rg["text"].split(":", 3)
                op_kernels[pkey].append((int(i), name, k["name"]))
                mapped.add(id(k))
                break
            if rg["end"] < r["start"] - 5_000_000_000:
                break
            j -= 1
    out = {}
    for pkey, lst in op_kernels.items():
        d = defaultdict(list)
        for i, name, kn in sorted(lst, key=lambda t: t[0]):
            d[i].append(kn)
        out[pkey] = d
    return out, mapped


def parse(out: Path, a=None, tag: str | None = None):
    tag = tag or out.name
    rep = out / "profile.nsys-rep"
    db = out / "profile.sqlite"
    if rep.exists() and (not db.exists() or rep.stat().st_mtime > db.stat().st_mtime):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", str(db), str(rep)],
                       check=True)
        for report in ("cuda_gpu_kern_sum", "nvtx_kern_sum", "nvtx_pushpop_sum"):
            subprocess.run(["nsys", "stats", "--report", report, "--format", "csv", "--force-export=false",
                            "-o", str(out / report), str(db)], capture_output=True)
    ops_meta = json.loads((out / "ops.json").read_text()) if (out / "ops.json").exists() else {"configs": {}}
    kern, rt, nv = load_sqlite(db)
    if not kern:
        (out / "report.md").write_text(f"# profile {tag}\n\nno kernel records in {db}\n")
        print("no kernel records", flush=True)
        return 1
    opmap, mapped_ids = map_ops(kern, rt, nv) if ops_meta["configs"] else ({}, set())
    runs = [r for r in nv if r["text"].startswith("run:")]
    result = {"tag": tag, "configs": {}, "clock": ops_meta.get("clock"), "env": ops_meta.get("env"),
              "stats": ops_meta.get("stats", {}), "n_kernels_total": len(kern)}
    md = [f"# decode profile `{tag}`", "",
          f"model `{ops_meta.get('model')}` precision `{ops_meta.get('precision')}` qckpt `{ops_meta.get('qckpt')}` "
          f"depth {ops_meta.get('depth')}; clocks `{ops_meta.get('clock')}`; nsys --cuda-graph-trace=node; "
          f"{len(kern)} kernel records.", ""]
    for run in runs:
        cfg = run["text"].split(":", 1)[1]
        ks = [k for k in kern if run["start"] <= k["start"] and k["end"] <= run["end"] and id(k) not in mapped_ids]
        if not ks:
            continue
        k_cfg = next((v["k"] for pk, v in ops_meta["configs"].items() if pk.startswith(cfg + "|")), None)
        st = ops_meta.get("stats", {}).get(cfg, {})
        res = analyse_config(cfg, ks, ops_meta, opmap, k_cfg, st)
        result["configs"][cfg] = res
        md += render_config(cfg, res, st)
    (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0


def analyse_config(cfg, ks, ops_meta, opmap, k_cfg, st):
    # step boundaries: the embed kernel (first op of every program) or, failing that, equal partition by cycles
    progs = {pk: v for pk, v in ops_meta["configs"].items() if pk.startswith(cfg + "|")}
    embed_names = set()
    for pk in progs:
        for i, names in opmap.get(pk, {}).items():
            if progs[pk]["ops"][i]["name"] == "embed":
                embed_names.update(names)
    bounds = [i for i, k in enumerate(ks) if k["name"] in embed_names] if embed_names else []
    if len(bounds) < 2:
        n_cyc = int(st.get("cycles") or 0)
        if n_cyc and len(ks) % n_cyc == 0:
            per = len(ks) // n_cyc
            bounds = list(range(0, len(ks), per))
        else:
            bounds = [0]
    bounds.append(len(ks))
    steps = [ks[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]
    # expected kernel sequence per program (from the eager map)
    seqs = {}
    for pk, v in progs.items():
        m = opmap.get(pk)
        if not m:
            continue
        seq = []
        for op in v["ops"]:
            for kn in m.get(op["i"], []):
                seq.append((op, kn))
        seqs[pk] = seq
    by_len = defaultdict(list)
    for pk, seq in seqs.items():
        by_len[len(seq)].append(pk)
    # per-step accounting
    fam_us, fam_bytes, fam_n = defaultdict(float), defaultdict(float), defaultdict(int)
    op_us, op_n = defaultdict(float), defaultdict(int)
    kname_us, kname_n = defaultdict(float), defaultdict(int)
    gap_after = defaultdict(list)
    walls, busys, gaps, inter = [], [], [], []
    matched_steps, unmatched = 0, 0
    prev_end = None
    for sk in steps:
        wall = (sk[-1]["end"] - sk[0]["start"]) / 1e3
        busy = sum(k["end"] - k["start"] for k in sk) / 1e3
        walls.append(wall), busys.append(busy), gaps.append(wall - busy)
        if prev_end is not None:
            inter.append((sk[0]["start"] - prev_end) / 1e3)
        prev_end = sk[-1]["end"]
        seq = None
        for pk in by_len.get(len(sk), []):
            cand = seqs[pk]
            if sum(1 for (o, kn), k in zip(cand, sk) if kn == k["name"]) >= 0.9 * len(sk):
                seq = cand
                break
        if seq is None:
            unmatched += 1
        else:
            matched_steps += 1
        for j, k in enumerate(sk):
            dur = (k["end"] - k["start"]) / 1e3
            kname_us[k["name"]] += dur
            kname_n[k["name"]] += 1
            if seq is not None:
                op, _ = seq[j]
                fam = op["family"]
                op_us[op["name"]] += dur
                op_n[op["name"]] += 1
                if j + 1 < len(sk):
                    gap_after[op["name"]].append((sk[j + 1]["start"] - k["end"]) / 1e3)
            else:
                fam = family_of_kernel(k["name"])
            fam_us[fam] += dur
            fam_n[fam] += 1
    n_steps = len(steps)
    # bytes per family per step from the matched program (use the program of the median-length step)
    fam_bytes_step = defaultdict(float)
    if seqs:
        lens = sorted(len(s) for s in steps)
        med = lens[len(lens) // 2]
        pk = (by_len.get(med) or [max(seqs, key=lambda p: len(seqs[p]))])[0]
        seen = set()
        for op in progs[pk]["ops"]:
            if op["i"] in seen:
                continue
            seen.add(op["i"])
            fam_bytes_step[op["family"]] += op["bytes"]
    fams = sorted(fam_us, key=lambda f: -fam_us[f])
    fam_rows = []
    for f in fams:
        us = fam_us[f] / max(n_steps, 1)
        b = fam_bytes_step.get(f, 0.0)
        sol = b / BW * 1e6
        fam_rows.append({"family": f, "us_per_step": us, "nodes_per_step": fam_n[f] / max(n_steps, 1),
                         "MB_per_step": b / 1e6, "sol_us": sol, "pct_sol": (sol / us if us else 0.0),
                         "share": fam_us[f] / max(sum(fam_us.values()), 1e-9)})
    gap_sites = sorted(((o, sum(g) / len(g), len(g)) for o, g in gap_after.items()), key=lambda t: -t[1])[:15]
    top_ops = sorted(((o, op_us[o] / max(n_steps, 1), op_n[o] / max(n_steps, 1)) for o in op_us), key=lambda t: -t[1])[:25]
    top_k = sorted(((short_kernel(n), kname_us[n] / max(n_steps, 1), kname_n[n] / max(n_steps, 1)) for n in kname_us),
                   key=lambda t: -t[1])[:20]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0.0  # noqa: E731
    total_sol = sum(r["sol_us"] for r in fam_rows)
    res = {"k": k_cfg, "n_steps": n_steps, "kernels_per_step": len(ks) / max(n_steps, 1),
           "matched_steps": matched_steps, "unmatched_steps": unmatched,
           "step_wall_us_med": med(walls), "step_busy_us_med": med(busys), "step_gap_us_med": med(gaps),
           "inter_step_gap_us_med": med(inter), "gap_per_node_us": (med(gaps) / (len(ks) / max(n_steps, 1))) if ks else 0,
           "total_sol_us": total_sol, "pct_sol_overall": total_sol / med(walls) if walls else 0.0,
           "families": fam_rows, "top_ops": top_ops, "top_kernels": top_k, "gap_sites": gap_sites}
    res["verdict"] = verdict(res)
    return res


def verdict(res):
    v = []
    wall = res["step_wall_us_med"] or 1
    gap = res["step_gap_us_med"]
    v.append(f"step {wall:.0f} us, kernels busy {res['step_busy_us_med']:.0f} us, node gaps {gap:.0f} us "
             f"({gap / wall:.0%}, {res['gap_per_node_us']:.2f} us/node over {res['kernels_per_step']:.0f} nodes; "
             f"graph-launch floor {NODE_FLOOR_US} us/node = {NODE_FLOOR_US * res['kernels_per_step']:.0f} us)")
    v.append(f"DRAM SOL of the step (model bytes / {BW / 1e9:.0f} GB/s) {res['total_sol_us']:.0f} us -> "
             f"{res['pct_sol_overall']:.0%} of SOL overall")
    worst = sorted((r for r in res["families"] if r["sol_us"] > 0), key=lambda r: -(r["us_per_step"] - r["sol_us"]))[:3]
    for r in worst:
        v.append(f"largest gap to SOL: {r['family']} {r['us_per_step']:.0f} us vs SOL {r['sol_us']:.0f} "
                 f"({r['pct_sol']:.0%}), {r['nodes_per_step']:.0f} nodes")
    nosol = [r for r in res["families"] if r["sol_us"] == 0 and r["us_per_step"] > 0.02 * wall]
    if nosol:
        v.append("latency-bound (no DRAM bytes modelled): " + ", ".join(f"{r['family']} {r['us_per_step']:.0f} us"
                                                                           for r in nosol))
    if res["gap_sites"]:
        o, g, n = res["gap_sites"][0]
        v.append(f"largest mean gap after op {o}: {g:.2f} us")
    return v


def render_config(cfg, r, st):
    md = [f"## config `{cfg}` (k={r['k']}): {r['n_steps']} steps, {r['kernels_per_step']:.0f} kernels/step, "
          f"{r['matched_steps']} matched to the op program, {r['unmatched_steps']} by kernel name only", ""]
    if st:
        md.append(f"bench_spec stats: {st.get('tok_s_gpu', 0):.1f} tok/s (GPU), {st.get('cycles')} cycles, "
                  f"tok/cycle {st.get('gen', 0) / max(st.get('cycles', 1), 1):.2f}, p_at {st.get('p_at')}")
        md.append("")
    md.append("**Verdict**")
    md += [f"- {line}" for line in r["verdict"]]
    md += ["", "| family | us/step | nodes/step | MB/step | SOL us | % SOL | share |", "|---|---:|---:|---:|---:|---:|---:|"]
    for f in r["families"]:
        md.append(f"| {f['family']} | {f['us_per_step']:.1f} | {f['nodes_per_step']:.1f} | {f['MB_per_step']:.1f} | "
                  f"{f['sol_us']:.1f} | {f['pct_sol']:.0%} | {f['share']:.1%} |")
    md += ["", "| op (per step) | us | n |", "|---|---:|---:|"]
    md += [f"| {o} | {us:.1f} | {n:.1f} |" for o, us, n in r["top_ops"]]
    md += ["", "| kernel | us/step | n/step |", "|---|---:|---:|"]
    md += [f"| `{n}` | {us:.1f} | {c:.1f} |" for n, us, c in r["top_kernels"]]
    md += ["", "| gap after op | mean us | n |", "|---|---:|---:|"]
    md += [f"| {o} | {g:.2f} | {n} |" for o, g, n in r["gap_sites"]]
    md.append("")
    return md


# ----------------------------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--inner", action="store_true", help="(internal) the profiled process")
    ap.add_argument("--out", default=None, help="(internal) output dir of the inner process")
    ap.add_argument("--parse", default=None, help="parse an existing profile dir (no GPU)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--qckpt", default=str(QCKPT))
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--moe-fmt", default=None)
    ap.add_argument("--rank", default=None)
    ap.add_argument("--prefill-chunk", type=int, default=4096)
    ap.add_argument("--light-state", action="store_true")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--configs", default="plain,k3")
    ap.add_argument("--n-new", type=int, default=192, help="tokens per config (64 cycles of MTP-3)")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--k-max", type=int, default=3)
    ap.add_argument("--min-free", type=float, default=8.0, help="GiB free VRAM to wait for")
    ap.add_argument("--no-map", action="store_true", help="skip the eager op->kernel mapping pass")
    ap.add_argument("--ncu", action="store_true", help="hardware counters on a kernel subset instead of nsys")
    ap.add_argument("--ncu-kernels", default="gemv|attn|gdn|moe|topk|combine|rmsnorm")
    ap.add_argument("--ncu-skip", type=int, default=400)
    ap.add_argument("--ncu-count", type=int, default=120)
    a = ap.parse_args()
    if a.parse:
        return parse(Path(a.parse))
    if a.inner:
        assert a.out
        return inner(a)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    if not a.tag:
        a.tag = time.strftime("%Y%m%d-%H%M%S")
    if shutil.which("nsys") is None and not a.ncu:
        sys.exit("nsys not on PATH")
    return outer(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
