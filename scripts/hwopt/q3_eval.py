"""Quick-suite evals of a retrofit run's checkpoints (same suite as the pilot: plan/HWOPT_PILOT.md) -> data/hwopt/q3/evals.
Zero-shot (ckpt_0) evals are cheap and run locally for every op; cloud runs evaluate 12.5M / 50M / 200M.

    .venv/bin/python scripts/hwopt/q3_eval.py <run> [--ckpts 0,12.5M,50M,200M] [--delete-after]
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/hwopt/q3/runs"
EV = ROOT / "data/hwopt/q3/evals"
TASKS = "lm_fineweb_edu,lm_code,cll_humanevalplus,cll_mbppplus,arc_challenge,mmlu_pro,gsm8k,humanevalplus,mbppplus"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpts", default="0,12.5M,50M,200M")
    ap.add_argument("--delete-after", action="store_true", help="remove intermediate checkpoint weights once evaluated")
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    rc = 0
    cks = a.ckpts.split(",")
    for c in cks:
        d = RUNS / a.run / f"ckpt_{c}"
        out = EV / f"{a.run}__{c}.json"
        if not d.exists():
            continue
        if out.exists():                                   # evaluated in an earlier (breadth-first) pass
            if a.delete_after and c not in ("0", cks[-1]):
                for f in d.glob("*.safetensors"):
                    f.unlink()
            continue
        r = subprocess.run([sys.executable, str(ROOT / "scripts/run_inner_eval_v3.py"), str(d), "--tasks", TASKS, "--no-ifeval",
                            "--out", str(out), "--budget-min", "0"])
        rc |= r.returncode
        if r.returncode == 0 and a.delete_after and c not in ("0", cks[-1]):    # keep zero-shot + final (MTP needs it)
            for f in d.glob("*.safetensors"):
                f.unlink()
    sys.exit(rc)


if __name__ == "__main__":
    main()
