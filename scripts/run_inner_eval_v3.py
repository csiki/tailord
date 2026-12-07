"""OOpS inner evaluation, suite v3 (oops.eval.v3; gate maxtps_a with the v3 delta table).

    # parent reference report
    .venv/bin/python scripts/run_inner_eval_v3.py models/hf/Qwen3.5-4B-Base --out data/evals/qwen35_4b_base_bf16.json
    # child + decision against the parent
    .venv/bin/python scripts/run_inner_eval_v3.py models/hf/child --out data/evals/child.json \
        --compare data/evals/qwen35_4b_base_bf16.json
    # compare two existing reports only (no GPU)
    .venv/bin/python scripts/run_inner_eval_v3.py --compare parent.json --child-report child.json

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
    ap.add_argument("--budget-min", type=float, default=44, help="lock-hold budget per invocation (0 = unlimited). "
                    "Tasks run one by one through the per-request sqlite cache; when the budget is near, progress is "
                    "saved and the process exits 3 (re-run to resume). The final chunk assembles the report from cache.")
    ap.add_argument("--mode", default="maxtps_a2", choices=("ratio", "noninferior", "maxtps_a", "maxtps_a2"))
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--oops", metavar="PRECISION", help="evaluate the OOpS fast runner at this precision preset "
                    "(oops.model.fast.PRESETS: int8, int4, int4all, fp16) instead of HF transformers")
    ap.add_argument("--no-mtp", action="store_true", help="--oops: plain decode for generation (no MTP)")
    ap.add_argument("--qckpt", type=Path, help="--oops: prequantized checkpoint (oops.model.qckpt: GPTQ / mixed)")
    args = ap.parse_args()

    from oops.eval.v2.gate import compare, format_compare

    if args.child_report:
        res = compare(args.compare, args.child_report, mode=args.mode, suite="v3", **({} if args.mode.startswith("maxtps") else dict(floor=args.floor, margin=args.margin)))
        print(format_compare(res))
        sys.exit(0 if res["accept"] else 1)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" or os.environ.get("OOPS_EVAL_GPU_ANY"), "3090 Ti only (CUDA_VISIBLE_DEVICES=1; OOPS_EVAL_GPU_ANY=1 to override for quality-only runs)"
    from oops.bench.gpu_lock import gpu_lock
    from oops.eval.data import CACHE_DIR
    from oops.eval.v3.tasks import suite_v3

    tasks = suite_v3(instruct=args.instruct, ifeval=not args.no_ifeval)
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
        from oops.eval.v3.suite import run_suite

        prog_p = args.out.with_suffix(".progress.json") if args.out else None
        prog = json.loads(prog_p.read_text()) if prog_p and prog_p.exists() else dict(done={}, chunks=0)
        if prog.get("fp") not in (None, m.fingerprint()):
            prog = dict(done={}, chunks=0)
        prog["fp"] = m.fingerprint()
        prog["chunks"] += 1
        if args.budget_min > 0 and not args.no_cache:
            budget = args.budget_min * 60
            for t in tasks:
                if t.name in prog["done"]:
                    continue
                el = time.perf_counter() - t_lock
                long_task = t.name in ("lcb", "gsm8k") or t.name.endswith("_32k")
                if el > budget - (25 * 60 if long_task else 8 * 60):
                    prog_p.write_text(json.dumps(prog, indent=1))
                    print(f"[chunk] budget reached after {el:.0f}s; {len(prog['done'])}/{len(tasks)} tasks cached; exit 3", flush=True)
                    sys.exit(3)
                tt = time.perf_counter()
                t.run(model)
                prog["done"][t.name] = time.perf_counter() - tt
                prog_p.write_text(json.dumps(prog, indent=1))
                print(f"[chunk {prog['chunks']}] {t.name} cached in {prog['done'][t.name]:.0f}s", flush=True)

        rep = run_suite(model, tasks, model_meta=dict(path=str(Path(args.model).resolve()), backend="oops" if args.oops else "hf", dtype=m.dtype,
                                                      load_s=t_load - t_lock, lock_wait_s=t_lock - t0,
                                                      peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                                                      backend_stats=m.stats))
    rep["meta"]["total_wall_s"] = time.perf_counter() - t_lock
    if prog["done"]:
        for n, w in prog["done"].items():
            if n in rep["tasks"]:
                rep["tasks"][n]["wall_s_uncached"] = w
        rep["meta"]["wall_s_uncached"] = sum(prog["done"].values())
        rep["meta"]["chunks"] = prog["chunks"]
    print(f"suite wall {rep['meta']['wall_s']:.1f}s, incl. load {rep['meta']['total_wall_s']:.1f}s")
    for c, d in rep["categories"].items():
        print(f"  {c:13s} {d['score']:.4f}  {'(optional)' if d['optional'] else ''}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=1))
        print("wrote", args.out)
    if args.compare:
        res = compare(args.compare, rep, mode=args.mode, suite="v3", **({} if args.mode.startswith("maxtps") else dict(floor=args.floor, margin=args.margin)))
        print(format_compare(res))
        if args.out:
            args.out.with_suffix(".compare.json").write_text(json.dumps(res, indent=1))
        sys.exit(0 if res["accept"] else 1)


if __name__ == "__main__":
    main()
