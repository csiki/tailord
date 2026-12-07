"""Baseline llama.cpp decode/prefill speed on the 3090 Ti (nvidia index 1).

For every GGUF: guard check -> GPU lock -> llama-bench under telemetry monitor -> guard check.
Raw llama-bench JSONL and guard verdicts go to data/baselines/raw/.

    .venv/bin/python scripts/run_baselines_llamacpp.py models/gguf/*.gguf
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
assert os.environ["CUDA_VISIBLE_DEVICES"] == "1", "3090 Ti only"

from oops.bench.gpu_guard import GpuGuard  # noqa: E402
from oops.bench.gpu_lock import gpu_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "third_party/llama.cpp/build/bin/llama-bench"
RAW = ROOT / "data/baselines/raw"
REPS = int(os.environ.get("REPS", "5"))

# (label, args): prefill at depth 0; decode at depths 0 / 4k / 32k. batch 1 (single sequence).
SUITES = [
    ("pp", ["-p", "512,4096", "-n", "0", "-d", "0"]),
    ("tg", ["-p", "0", "-n", "128", "-d", "0,4096,32768"]),
]
SUITES = [s for s in SUITES if s[0] in os.environ.get("SUITES", "pp,tg").split(",")]
COMMON = ["-ngl", "99", "-fa", "on", "-r", str(REPS), "-o", "jsonl", "--delay", "2"]


def run(model: Path):
    RAW.mkdir(parents=True, exist_ok=True)
    g = GpuGuard()
    for label, args in SUITES:
        cmd = [str(BENCH), "-m", str(model), *args, *COMMON]
        with gpu_lock():
            ok_pre, pre = g.is_exclusive(settle_s=1.0)
            t0 = time.time()
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            g.own_pids.add(proc.pid)  # llama-bench is ours, not foreign
            with g.monitor(interval_s=0.2) as mon:
                stdout, stderr = proc.communicate()
            r = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
            ok_post, post = g.is_exclusive(settle_s=1.0)
        v = mon.verdict
        rec = {
            "model_file": model.name, "suite": label, "cmd": " ".join(cmd), "returncode": r.returncode,
            "wall_s": time.time() - t0, "guard_pre_ok": ok_pre, "guard_pre": pre,
            "guard_post_ok": ok_post, "guard_post": post, "contaminated": v.contaminated,
            "reasons": v.reasons, "telemetry": v.summary(), "static": g.static_info(),
            "results": [json.loads(line) for line in r.stdout.splitlines() if line.startswith("{")],
            "stderr_tail": r.stderr[-3000:],
        }
        out = RAW / f"{model.stem}.{label}.json"
        out.write_text(json.dumps(rec, indent=1))
        for x in rec["results"]:
            print(model.stem, label, x.get("n_prompt"), x.get("n_gen"), x.get("n_depth"),
                  round(x.get("avg_ts", 0), 2), "+-", round(x.get("stddev_ts", 0), 2), flush=True)
        print(model.stem, label, "rc", r.returncode, "contaminated", v.contaminated, v.reasons, pre, post,
              flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(Path(m).resolve())
