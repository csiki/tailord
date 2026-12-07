#!/usr/bin/env python
"""Capture a model run on the RTX 3090 Ti for the gpuviz visualiser.

One nsys run (CUDA + NVTX, graph nodes traced individually) of a child process in which every Triton/Gluon kernel
is PTX-instrumented (oops.gpuviz.ptx_trace: per-CTA smid + %globaltimer start/end; under CUPTI the timer ticks
every 32 ns). Phases, each separated by NVTX ranges and trace-buffer snapshots:

  prefill   : fast quantized prefill of a `depth`-token prompt (second run; the first one compiles)
  map:<cfg> : eager op-by-op pass over the decode program -> which kernels each StepOp launches
  run:<cfg> : graph replays (the real thing), n_new tokens, configs plain and k3 (MTP-3)
  clean:<cfg> (optional second process, --clean): the same graph replays WITHOUT instrumentation, to measure
              the probe overhead (step time with vs without)

Output: data/gpuviz/<tag>/{profile.nsys-rep, profile.sqlite, trace_<phase>.npy, kernels.json, cubin/*, meta.json}

    .venv/bin/python scripts/gpuviz/capture.py --tag 4b_int8 --precision int8 --qckpt none --depth 4096
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT_ROOT = ROOT / "data/gpuviz"
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"


def _clocks():
    try:
        r = subprocess.run(["nvidia-smi", "-i", "1", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"n/a ({e})"


# ------------------------------------------------------------------------------------------------ inner
def inner(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["OOPS_PREFILL"] = "fast"
    import numpy as np
    from oops.gpuviz import ptx_trace
    R = None
    if not a.clean:
        R = ptx_trace.install(1 << a.ring_log2)
    import torch
    from transformers import AutoTokenizer
    from bench_spec import stream_ids
    from oops.model.fast_moe import load_fast
    from oops.model import registry as REGM

    model = Path(a.model).resolve() if a.model else MODEL
    tok = AutoTokenizer.from_pretrained(model)
    d = a.depth
    ids = stream_ids(tok, d + 16)[:d]
    qck = None if str(a.qckpt) == "none" else Path(a.qckpt)
    xkw = dict(moe_fmt=a.moe_fmt) if a.moe_fmt else {}
    fm = load_fast(model, **xkw, precision=a.precision, max_len=d + a.n_new + 64, qckpt=qck,
                   draft_rank=a.rank or RANK, draft_vocab=98304)
    fm.build()
    nvtx = torch.cuda.nvtx
    cudart = torch.cuda.cudart()
    meta = {"model": str(model), "precision": a.precision, "qckpt": str(a.qckpt), "depth": d, "clean": a.clean,
            "clocks_start": _clocks(), "phases": {}, "programs": {}}

    # names for prefill NVTX: module paths + weight names for linear()
    wname = {}
    for mname, mod in fm.ref.named_modules():
        for an, av in list(vars(mod).items()) + list(mod._parameters.items()):
            if hasattr(av, "shape") or type(av).__name__ == "QTensor":
                wname[id(av)] = f"{mname}.{an}"
    orig_call = REGM.call

    def call_nvtx(op, *args, **kw):
        nm = op
        if op in ("linear", "lm_head") and len(args) > 1:
            nm = f"{op}:{wname.get(id(args[1]), '?')}"
        nvtx.range_push(f"pf:{nm}")
        try:
            return orig_call(op, *args, **kw)
        finally:
            nvtx.range_pop()

    hooks = []
    for i, blk in enumerate(fm.ref.layers):
        for sub in ("mixer", "ffn"):
            m = getattr(blk, sub, None)
            if m is None:
                continue
            hooks.append(m.register_forward_pre_hook(lambda mod, inp, _n=f"L{i}.{sub}": (nvtx.range_push(f"pfm:{_n}"), None)[1]))
            hooks.append(m.register_forward_hook(lambda mod, inp, outp: (nvtx.range_pop(), None)[1]))

    def snap(phase):
        torch.cuda.synchronize()
        if R is not None:
            rec = R.records()
            np.save(out / f"trace_{phase}.npy", rec)
            R.reset()
            torch.cuda.synchronize()
            return len(rec)
        return 0

    # ---- prefill: warm (compile) then measured
    REGM.call = call_nvtx
    fm.prefill(ids, mtp=True, temperature=0.0, seed=0)
    torch.cuda.synchronize()
    if R is not None:
        R.reset()
    cudart.cudaProfilerStart()
    nvtx.range_push("phase:prefill")
    t0 = time.perf_counter()
    fm.prefill(ids, mtp=True, temperature=0.0, seed=0)
    torch.cuda.synchronize()
    meta["phases"]["prefill"] = {"wall_s": time.perf_counter() - t0, "n_records": 0, "tokens": d}
    nvtx.range_pop()
    meta["phases"]["prefill"]["n_records"] = snap("prefill")
    REGM.call = orig_call
    for h in hooks:
        h.remove()
    st = fm.save_state(light=False)

    configs = a.configs.split(",")
    ks = [0 if c == "plain" else int(c[1:]) for c in configs]
    for k in ks:  # warm every graph
        fm.load_state(st)
        fm.generate_spec(ids, 16, k=k, temperature=0.0, seed=0, prefilled=True, k_max=3)
    snap("warm")

    # ---- eager mapping op -> kernels
    if not a.clean:
        for cfg, k in zip(configs, ks):
            keys = [(0, 0)] if k == 0 else [(k, k), (1, k)]
            for kv, kd in keys:
                pkey = f"{cfg}|kv{kv}kd{kd}"
                prog = fm.program_spec(kv, kd, False)
                fm.load_state(st)
                torch.cuda.synchronize()
                ops = []
                nvtx.range_push(f"map:{pkey}")
                mbuf = getattr(fm, "moe_buf", None) or {}
                for i, op in enumerate(prog):
                    is_route = mbuf and op.name.endswith((".topk", ".moe_route", ".moe_layer"))
                    if is_route:
                        before = {T: b["ids"].clone() for T, b in mbuf.items()}
                    c0 = R.count()
                    nvtx.range_push(f"op:{pkey}:{i}:{op.name}")
                    op.fn()
                    nvtx.range_pop()
                    torch.cuda.synchronize()
                    c1 = R.count()
                    rec = R.records()[c0:c1] if c1 > c0 else []
                    kids = []
                    if len(rec):
                        o = np.argsort(rec["t0"], kind="stable")
                        for r in rec[o]:
                            if not kids or kids[-1][0] != int(r["kid"]) or kids[-1][2] >= int(r["ncta"]):
                                kids.append([int(r["kid"]), int(r["ncta"]), 0])
                            kids[-1][2] += 1
                    try:
                        nb = float(op.bytes_fn(d + 1))
                    except Exception:  # noqa: BLE001
                        nb = 0.0
                    ent = {"i": i, "name": op.name, "kind": op.kind, "layer": op.layer, "bytes": nb,
                           "kernels": [[kk, nc] for kk, nc, _ in kids]}
                    if is_route:  # routed experts this step actually uses (union over the step's tokens)
                        for T, b in mbuf.items():
                            if not torch.equal(before[T], b["ids"]) or T == max(1, kv + 1):
                                ent["moe_used"] = int((b["ids"][1:] >= 0).sum())
                                ent["moe_T"] = int(T)
                                if not torch.equal(before[T], b["ids"]):
                                    break
                    ops.append(ent)
                nvtx.range_pop()
                meta["programs"][pkey] = ops
                snap(f"map_{pkey.replace('|', '_')}")
        fm.load_state(st)

    # ---- graph replays
    for cfg, k in zip(configs, ks):
        fm.load_state(st)
        torch.cuda.synchronize()
        if R is not None:
            R.reset()
        nvtx.range_push(f"run:{cfg}")
        fm.generate_spec(ids, a.n_new, k=k, temperature=0.0, seed=0, prefilled=True, k_max=3, chunk=a.chunk)
        torch.cuda.synchronize()
        nvtx.range_pop()
        s = dict(fm.last_stats)
        meta["phases"][f"run:{cfg}"] = {kk: (v if isinstance(v, (int, float, str, list)) else str(v))
                                        for kk, v in s.items()}
        meta["phases"][f"run:{cfg}"]["n_records"] = snap(f"run_{cfg}")
        print(f"{cfg}: {s['tok_s_gpu']:.1f} tok/s GPU, {s['gen']} tok, {s['cycles']} cycles", flush=True)
    cudart.cudaProfilerStop()
    meta["clocks_end"] = _clocks()
    meta["layers"] = [L.kind for L in fm.layers]
    try:
        meta["config"] = {k: v for k, v in vars(fm.ref.spec).items() if isinstance(v, (int, float, str, bool))}
    except Exception:  # noqa: BLE001
        pass
    if R is not None:
        ptx_trace.dump(out)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


# ------------------------------------------------------------------------------------------------ outer
def outer(a):
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    out = OUT_ROOT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    runs = [("traced", out, False)] + ([("clean", out / "clean", True)] if a.with_clean else [])
    for label, od, clean in runs:
        od.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, str(Path(__file__).resolve()), "--inner", "--out", str(od), "--precision",
                a.precision, "--qckpt", str(a.qckpt), "--depth", str(a.depth), "--configs", a.configs,
                "--n-new", str(a.n_new_clean if clean else a.n_new), "--chunk", str(a.chunk),
                "--ring-log2", str(a.ring_log2)]
        if a.model:
            args += ["--model", a.model]
        if a.moe_fmt:
            args += ["--moe-fmt", a.moe_fmt]
        if clean:
            args.append("--clean")
        rep = od / "profile.nsys-rep"
        cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
               "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true",
               "-o", str(rep)] + args
        print(f"[{time.strftime('%H:%M:%S')}] {label}: waiting for GPU lock", flush=True)
        with gpu_lock():
            wait_gpu_free(a.min_free)
            print(f"[{time.strftime('%H:%M:%S')}] lock held, {_clocks()}", flush=True)
            r = subprocess.run(cmd, cwd=ROOT)
            if r.returncode:
                print(f"nsys exit {r.returncode}", flush=True)
                return r.returncode
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o",
                        str(od / "profile.sqlite"), str(rep)], check=True)
    print("done", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="4b_int8")
    ap.add_argument("--out")
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--with-clean", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--precision", default="int8")
    ap.add_argument("--qckpt", default="none")
    ap.add_argument("--moe-fmt")
    ap.add_argument("--rank")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--configs", default="plain,k3")
    ap.add_argument("--n-new", type=int, default=16)
    ap.add_argument("--n-new-clean", type=int, default=96)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--min-free", type=float, default=20)
    ap.add_argument("--ring-log2", type=int, default=25, help="trace ring capacity 2^n records (32 B each)")
    a = ap.parse_args()
    sys.exit(inner(a) if a.inner else outer(a))


if __name__ == "__main__":
    main()
