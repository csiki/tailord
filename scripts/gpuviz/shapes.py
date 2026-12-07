#!/usr/bin/env python
"""Exact tensor shapes of every PyTorch (aten) op in the prefill, plus a standalone microbenchmark of each one.

Closed-source kernels (aten elementwise / reduce / cat / copy) cannot be PTX-instrumented and their SASS loop trip
counts are unknown, so the capture only had a grid-size byte estimate for them. This pass re-runs the same prefill
once under a TorchDispatchMode that

  * wraps every aten op in an NVTX range `at:<i>` (so nsys attributes each kernel to its op), and
  * logs the op, its tensor arguments (shape, stride, dtype) and outputs -> exact bytes read + written;

then, after the profiled region, it rebuilds every distinct op signature from the logged metadata and times it
standalone on the 3090 Ti (CUDA events, median of 7, L2 flushed before each run = cold, and without flush = hot).

Output: data/gpuviz/<tag>/shapes/{profile.sqlite, shapes.json}. The builder (oops/gpuviz/build.py) matches these
kernels to the capture's prefill kernels by sequence and uses the exact bytes (+ the standalone time as a feature).

    .venv/bin/python scripts/gpuviz/shapes.py --tag 4b_int8 --depth 4096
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
MODEL = ROOT / "models/hf/Qwen3.5-4B-Base"
RANK = ROOT / "data/tuning/draft_vocab_qwen35.txt"

VIEW_OPS = {"view", "_unsafe_view", "reshape", "expand", "permute", "transpose", "t", "unsqueeze", "squeeze",
            "select", "slice", "as_strided", "alias", "detach", "split", "split_with_sizes", "chunk", "unbind",
            "narrow", "view_as_real", "view_as_complex", "unflatten", "flatten", "lift_fresh", "_reshape_alias",
            "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided", "size", "stride",
            "is_same_size", "_local_scalar_dense", "item", "dim", "numel", "sym_size", "sym_stride", "contiguous"}


def _meta(x):
    import torch
    if isinstance(x, torch.Tensor):
        return {"t": list(x.shape), "s": list(x.stride()), "d": str(x.dtype).replace("torch.", ""),
                "dev": x.device.type, "n": x.numel() * x.element_size(), "ptr": x.untyped_storage().data_ptr()
                if x.device.type == "cuda" else 0}
    if isinstance(x, (list, tuple)):
        return {"l": [_meta(y) for y in x], "tuple": isinstance(x, tuple)}
    if isinstance(x, (bool, int, float, str)) or x is None:
        return {"v": x}
    if isinstance(x, torch.dtype):
        return {"dtype": str(x).replace("torch.", "")}
    if isinstance(x, torch.device):
        return {"device": str(x)}
    if isinstance(x, torch.memory_format):
        return {"mf": str(x).replace("torch.", "")}
    if isinstance(x, torch.layout):
        return {"layout": str(x).replace("torch.", "")}
    return {"repr": repr(x)[:80], "unsupported": True}


def _tensors(m):
    if "t" in m:
        yield m
    for y in m.get("l", []):
        yield from _tensors(y)


def _rebuild(m, dev):
    import torch
    if "t" in m:
        dt = getattr(torch, m["d"])
        need = 1 + sum((a - 1) * s for a, s in zip(m["t"], m["s"]) if a > 0) if all(a > 0 for a in m["t"]) else 0
        base = torch.empty(max(need, 1), dtype=dt, device=dev if m["dev"] == "cuda" else "cpu")
        if dt.is_floating_point:
            base.normal_(0, 0.5)
        else:
            base.zero_()  # integer / bool tensors are indices or masks: zeros are always in range
        return base.as_strided(m["t"], m["s"])
    if "l" in m:
        v = [_rebuild(y, dev) for y in m["l"]]
        return tuple(v) if m["tuple"] else v
    if "v" in m:
        return m["v"]
    if "dtype" in m:
        return getattr(torch, m["dtype"])
    if "device" in m:
        return torch.device(m["device"])
    if "mf" in m:
        return getattr(torch, m["mf"])
    if "layout" in m:
        return getattr(torch, m["layout"])
    raise ValueError("unsupported arg")


def inner(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["OOPS_PREFILL"] = "fast"
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import AutoTokenizer
    from bench_spec import stream_ids
    from oops.model.fast_moe import load_fast

    model = Path(a.model).resolve() if a.model else MODEL
    tok = AutoTokenizer.from_pretrained(model)
    d = a.depth
    ids = stream_ids(tok, d + 16)[:d]
    qck = None if str(a.qckpt) == "none" else Path(a.qckpt)
    xkw = dict(moe_fmt=a.moe_fmt) if a.moe_fmt else {}
    fm = load_fast(model, **xkw, precision=a.precision, max_len=d + 64 + 64, qckpt=qck,
                   draft_rank=a.rank or RANK, draft_vocab=98304)
    fm.build()
    nvtx = torch.cuda.nvtx
    log = []

    class ShapeMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func.overloadpacket.__name__
            i = len(log)
            nvtx.range_push(f"at:{i}")
            try:
                r = func(*args, **kwargs)
            finally:
                nvtx.range_pop()
            ent = {"i": i, "op": str(func), "name": name}
            if name not in VIEW_OPS:
                ent["args"] = [_meta(x) for x in args]
                ent["kwargs"] = {k: _meta(v) for k, v in kwargs.items()}
                ent["out"] = _meta(r)
            log.append(ent)
            return r

    # Triton / Gluon launches are not aten ops: log their tensor arguments too (NVTX `tr:<i>`)
    from triton.runtime.jit import JITFunction
    orig_run = JITFunction.run
    tr_on = [False]

    def run_logged(self, *args, grid, warmup, **kwargs):
        if not tr_on[0] or warmup:
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        i = len(log)
        ts = [x for x in list(args) + list(kwargs.values()) if isinstance(x, torch.Tensor) and x.is_cuda]
        seen, nb, shapes = set(), 0, []
        for x in ts:
            k = (x.data_ptr(), tuple(x.shape))
            if k in seen:
                continue
            seen.add(k)
            nb += x.numel() * x.element_size()
            shapes.append([list(x.shape), str(x.dtype).replace("torch.", "")])
        nvtx.range_push(f"at:{i}")
        try:
            return orig_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        finally:
            nvtx.range_pop()
            log.append({"i": i, "op": "triton." + self.fn.__name__, "name": "triton:" + self.fn.__name__,
                        "triton": True, "tensor_arg_bytes": nb, "arg_shapes": shapes})

    JITFunction.run = run_logged
    fm.prefill(ids, mtp=True, temperature=0.0, seed=0)  # warm / compile
    torch.cuda.synchronize()
    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    nvtx.range_push("phase:prefill")
    tr_on[0] = True
    with ShapeMode():
        fm.prefill(ids, mtp=True, temperature=0.0, seed=0)
    torch.cuda.synchronize()
    tr_on[0] = False
    nvtx.range_pop()
    cudart.cudaProfilerStop()

    # ---- exact bytes per op: distinct input storages read + outputs written (views / in-place counted once)
    for e in log:
        if "args" not in e:
            continue
        ins = [m for x in e["args"] + list(e["kwargs"].values()) for m in _tensors(x) if m["dev"] == "cuda"]
        outs = [m for m in _tensors(e["out"]) if m["dev"] == "cuda"]
        optr = {m["ptr"] for m in outs}
        seen, rb = set(), 0
        for m in ins:
            k = (m["ptr"], tuple(m["t"]), tuple(m["s"]))
            if k in seen:
                continue
            seen.add(k)
            if m["ptr"] in optr and e["name"].endswith("_") and e["name"] not in ("copy_",):
                rb += m["n"]  # in-place op: read once here, written below
            elif m["ptr"] in optr and e["name"] == "copy_":
                continue      # copy_ destination is only written
            else:
                rb += m["n"]
        e["bytes_read"] = rb
        e["bytes_written"] = sum(m["n"] for m in outs)

    # ---- standalone microbenchmark of every distinct signature
    sigs = {}
    for e in log:
        if "args" not in e or (e["bytes_read"] + e["bytes_written"]) == 0:
            continue
        key = _strip_ptr(e["op"], e["args"], e["kwargs"])
        sigs.setdefault(key, []).append(e["i"])
    dev = torch.device("cuda")
    flush = torch.empty(96 << 20, dtype=torch.uint8, device=dev)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    bench = {}
    t_start = time.time()
    for n_sig, (key, idx) in enumerate(sigs.items()):
        e = log[idx[0]]
        try:
            args = [_rebuild(x, dev) for x in e["args"]]
            kwargs = {k: _rebuild(v, dev) for k, v in e["kwargs"].items()}
            fn = eval_op(e["op"])
            for _ in range(2):
                fn(*args, **kwargs)
            cold, hot = [], []
            # the GPU is kept busy (flush / spin) while the host enqueues the op, so the event pair measures only
            # GPU time, not the ~10-30 us of Python dispatch
            for rep in range(7):
                flush.zero_()
                torch.cuda._sleep(200_000)
                ev[0].record()
                fn(*args, **kwargs)
                ev[1].record()
                torch.cuda.synchronize()
                cold.append(ev[0].elapsed_time(ev[1]) * 1e6)
            for rep in range(7):
                torch.cuda._sleep(200_000)
                ev[0].record()
                fn(*args, **kwargs)
                ev[1].record()
                torch.cuda.synchronize()
                hot.append(ev[0].elapsed_time(ev[1]) * 1e6)
            cold.sort(), hot.sort()
            b = {"cold_ns": cold[3], "hot_ns": hot[3]}
        except Exception as ex:  # noqa: BLE001
            b = {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            torch.cuda.synchronize()
        for i in idx:
            log[i]["bench"] = b
        bench[key] = b
        del args, kwargs
    print(f"{len(log)} aten ops, {len(sigs)} signatures benchmarked in {time.time()-t_start:.1f} s "
          f"({sum('error' in b for b in bench.values())} failed)", flush=True)
    for e in log:  # keep the json small: drop the argument metadata of view ops, keep shapes of the rest
        e.pop("kwargs", None)
        if "args" in e:
            e["in_shapes"] = [[m["t"], m["d"]] for x in e.pop("args") for m in _tensors(x)]
            e["out_shapes"] = [[m["t"], m["d"]] for m in _tensors(e.pop("out"))]
    (out / "shapes.json").write_text(json.dumps({"depth": d, "ops": log}))


def _strip_ptr(op, args, kwargs):
    def s(m):
        if isinstance(m, dict):
            return {k: s(v) for k, v in m.items() if k != "ptr"}
        if isinstance(m, list):
            return [s(v) for v in m]
        return m
    return json.dumps([op, s(args), s(kwargs)], sort_keys=True, default=str)


def eval_op(opstr):
    import torch
    # "aten.add.Tensor" -> torch.ops.aten.add.Tensor
    ns, name, ov = (opstr.split(".") + ["default"])[:3]
    pk = getattr(getattr(torch.ops, ns), name)
    return getattr(pk, ov)


def outer(a):
    from oops.bench.gpu_lock import gpu_lock
    from oops.bench.gpu_wait import wait_gpu_free
    od = ROOT / "data/gpuviz" / a.tag / "shapes"
    od.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, str(Path(__file__).resolve()), "--inner", "--out", str(od), "--precision", a.precision,
            "--qckpt", str(a.qckpt), "--depth", str(a.depth)]
    if a.model:
        args += ["--model", a.model]
    if a.moe_fmt:
        args += ["--moe-fmt", a.moe_fmt]
    rep = od / "profile.nsys-rep"
    cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
           "--sample=none", "--cpuctxsw=none", "--force-overwrite=true", "-o", str(rep)] + args
    with gpu_lock():
        wait_gpu_free(a.min_free)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode:
            return r.returncode
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o",
                    str(od / "profile.sqlite"), str(rep)], check=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="4b_int8")
    ap.add_argument("--out")
    ap.add_argument("--inner", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--precision", default="int8")
    ap.add_argument("--qckpt", default="none")
    ap.add_argument("--moe-fmt")
    ap.add_argument("--rank")
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--min-free", type=float, default=20)
    a = ap.parse_args()
    sys.exit(inner(a) if a.inner else outer(a))


if __name__ == "__main__":
    main()
