"""OOpS inner evaluation, suite v2 (oops.eval.v2; powered gate, default compare mode "noninferior"): <= 45 min.

    # parent reference report
    .venv/bin/python scripts/run_inner_eval_v2.py models/hf/Qwen3.5-4B-Base --out data/evals/qwen35_4b_base_bf16.json
    # child + decision against the parent
    .venv/bin/python scripts/run_inner_eval_v2.py models/hf/child --out data/evals/child.json \
        --compare data/evals/qwen35_4b_base_bf16.json
    # compare two existing reports only (no GPU)
    .venv/bin/python scripts/run_inner_eval_v2.py --compare parent.json --child-report child.json

Holds oops.bench.gpu_lock for the whole run (acquired before any CUDA context exists). Model outputs are
cached per (model fingerprint, request) in data/evals/cache/, so a re-run or resumed run is near-instant.
Data must be frozen first: scripts/prepare_inner_eval_data.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", help="HF model dir")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tasks", default="", help="comma-separated subset of task names (debug; changes the fingerprint)")
    ap.add_argument("--instruct", action="store_true", help="instruct model: IFEval gating, chat template")
    ap.add_argument("--no-ifeval", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--compare", type=Path, help="parent report to compare against")
    ap.add_argument("--child-report", type=Path, help="with --compare: compare this existing report, no GPU run")
    ap.add_argument("--floor", type=float, default=0.97)
    ap.add_argument("--mode", default="maxtps_a2", choices=("ratio", "noninferior", "maxtps_a", "maxtps_a2"))
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--oops", metavar="PRECISION", help="evaluate the OOpS fast runner at this precision preset "
                    "(oops.model.fast.PRESETS: int8, int4, int4all, fp16) instead of HF transformers")
    ap.add_argument("--no-mtp", action="store_true", help="--oops: plain decode for generation (no MTP)")
    ap.add_argument("--qckpt", type=Path, help="--oops: prequantized checkpoint (oops.model.qckpt: GPTQ / mixed)")
    args = ap.parse_args()

    from oops.eval.v2.gate import compare, format_compare

    if args.child_report:
        res = compare(args.compare, args.child_report, mode=args.mode, **({} if args.mode.startswith("maxtps") else dict(floor=args.floor, margin=args.margin)))
        print(format_compare(res))
        sys.exit(0 if res["accept"] else 1)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1", "3090 Ti only (CUDA_VISIBLE_DEVICES=1)"
    from oops.bench.gpu_lock import gpu_lock
    from oops.eval.data import CACHE_DIR
    from oops.eval.v2.tasks import suite_v2

    tasks = suite_v2(instruct=args.instruct, ifeval=not args.no_ifeval)
    if args.tasks:
        keep = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.name in keep]
    t0 = time.perf_counter()
    print("waiting for GPU lock ...", flush=True)
    with gpu_lock():
        t_lock = time.perf_counter()
        import torch

        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        from oops.eval.model import CachedModel, HFModel

        if args.oops:
            from oops.model.eval_backend import OOpSModel
            m = OOpSModel(args.model, precision=args.oops, mtp=not args.no_mtp,
                          qckpt=str(args.qckpt.resolve()) if args.qckpt else None)
        else:
            m = HFModel(args.model)
        t_load = time.perf_counter()
        print(f"loaded {m.name} fp={m.fingerprint()} in {t_load - t_lock:.1f}s", flush=True)
        model = m if args.no_cache else CachedModel(m, CACHE_DIR)
        from oops.eval.v2.suite import run_suite

        rep = run_suite(model, tasks, model_meta=dict(path=str(Path(args.model).resolve()), backend="oops" if args.oops else "hf", dtype=m.dtype,
                                                      load_s=t_load - t_lock, lock_wait_s=t_lock - t0,
                                                      peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                                                      backend_stats=m.stats))
    rep["meta"]["total_wall_s"] = time.perf_counter() - t_lock
    print(f"suite wall {rep['meta']['wall_s']:.1f}s, incl. load {rep['meta']['total_wall_s']:.1f}s")
    for c, d in rep["categories"].items():
        print(f"  {c:13s} {d['score']:.4f}  {'(optional)' if d['optional'] else ''}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=1))
        print("wrote", args.out)
    if args.compare:
        res = compare(args.compare, rep, mode=args.mode, **({} if args.mode.startswith("maxtps") else dict(floor=args.floor, margin=args.margin)))
        print(format_compare(res))
        if args.out:
            args.out.with_suffix(".compare.json").write_text(json.dumps(res, indent=1))
        sys.exit(0 if res["accept"] else 1)


if __name__ == "__main__":
    main()
