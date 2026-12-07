"""Naive HF transformers bf16 baseline: batch-1 decode / prefill tok/s on the 3090 Ti.

decode tok/s = (N-1) / (t_generate(N) - t_generate(1)) at a given prompt depth (greedy, forced length).
prefill tok/s = depth / t_generate(1).
Tries static cache + torch.compile first; falls back to the dynamic cache in eager mode.

    .venv/bin/python scripts/run_baselines_hf.py models/hf/Qwen3.5-4B-Base [--depths 0,4096,32768]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
assert os.environ["CUDA_VISIBLE_DEVICES"] == "1", "3090 Ti only"

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from oops.bench.gpu_guard import GpuGuard  # noqa: E402
from oops.bench.gpu_lock import gpu_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/baselines/raw"


def gen_time(model, ids, n, mode, reps):
    kw = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
    if mode == "static_compile":
        kw.update(cache_implementation="static")
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(ids, **kw)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
        assert out.shape[1] == ids.shape[1] + n
    return sorted(ts)[len(ts) // 2], ts


def bench(path, depths, n_gen, reps, mode):
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                 trust_remote_code=True)
    model.eval()
    if mode == "static_compile":
        model.generation_config.compile_config = transformers.CompileConfig(fullgraph=False)
    vocab = model.config.get_text_config().vocab_size
    g = torch.Generator().manual_seed(0)
    rows = []
    for d in depths:
        L = max(d, 1)
        ids = torch.randint(100, min(vocab, 50000), (1, L), generator=g).cuda()
        with torch.inference_mode():
            gen_time(model, ids, n_gen, mode, 1)  # warmup / compile
            gen_time(model, ids, 1, mode, 1)
            t1, t1s = gen_time(model, ids, 1, mode, reps)
            tn, tns = gen_time(model, ids, n_gen, mode, reps)
        dec = (n_gen - 1) / (tn - t1)
        rows.append(dict(depth=d, n_gen=n_gen, decode_tps=dec, prefill_tps=(L / t1 if d else None),
                         t1_s=t1s, tn_s=tns, mode=mode, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9))
        print(path.name, mode, d, f"decode {dec:.1f} tok/s", f"t1 {t1*1e3:.1f} ms", flush=True)
    del model
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--depths", default="0,4096,32768")
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--modes", default="static_compile,dynamic_eager")
    a = ap.parse_args()
    path = Path(a.model).resolve()
    depths = [int(x) for x in a.depths.split(",")]
    RAW.mkdir(parents=True, exist_ok=True)
    gd = GpuGuard()
    for mode in a.modes.split(","):
        rec = dict(model=path.name, mode=mode, transformers=transformers.__version__, torch=torch.__version__)
        with gpu_lock():
            rec["guard_pre_ok"], rec["guard_pre"] = gd.is_exclusive(settle_s=1.0)
            with gd.monitor(interval_s=0.2) as mon:
                rows, err = [], None
                for d in depths:  # per depth so an OOM at 32k keeps the others
                    try:
                        rows += bench(path, [d], a.n_gen, a.reps, mode)
                    except Exception as e:  # noqa: BLE001
                        err = f"depth {d}: {type(e).__name__}: {str(e)[:500]}"
                        print(err, flush=True)
                        traceback.print_exc()
                        torch.cuda.empty_cache()
                        if d == depths[0]:
                            break
            rec["guard_post_ok"], rec["guard_post"] = gd.is_exclusive(settle_s=1.0)
        rec.update(rows=rows, error=err, contaminated=mon.verdict.contaminated, reasons=mon.verdict.reasons,
                   telemetry=mon.verdict.summary())
        (RAW / f"hf.{path.name}.{mode}.d{a.depths.replace(',', '_')}.json").write_text(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
