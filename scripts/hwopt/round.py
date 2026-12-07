"""HWOPT search round: run the surrogate search, materialise the picked candidates as variant dirs, log the
pre-measurement predictions (sim + quality model), and write the list of variant names for the GPU queues.

    python scripts/hwopt/round.py --round 1 [--top 7] [--min-speed 1.10]
    -> models/hwopt/r1_*/ , data/hwopt/search/round_1.json, data/hwopt/search/round_1_vars.txt, data/hwopt/sim_pred/r1_*.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/bin/python")


def name_of(c):
    parts = []
    if c["drop"]:
        parts.append("d" + "-".join(map(str, c["drop"])))
    if c["loop"]:
        a, b = c["loop"]
        parts.append(f"l{a}" + (f"-{b}" if b != a else ""))
    if c["vocab"]:
        parts.append(f"v{c['vocab'] // 1024}k")
    if c["ffn"]:
        parts.append(f"f{c['ffn']}")
    return "_".join(parts) or "parent"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--top", type=int, default=7)
    ap.add_argument("--min-speed", type=float, default=1.10)
    a = ap.parse_args()
    r = subprocess.run([PY, str(ROOT / "scripts/hwopt/search.py"), "--round", str(a.round), "--top", str(a.top), "--min-speed", str(a.min_speed)],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode:
        print(r.stderr[-2000:])
        sys.exit(r.returncode)
    S = json.loads((ROOT / f"data/hwopt/search/round_{a.round}.json").read_text())
    names = []
    for c in S["pick"]:
        n = f"r{a.round}_{name_of(c)}"
        args = [PY, str(ROOT / "scripts/hwopt/make_variant.py"), "--base", "models/hf/Qwen3.5-4B-Base", "--out", f"models/hwopt/{n}", "--force"]
        if c["drop"]:
            args += ["--drop", ",".join(map(str, c["drop"]))]
        if c["loop"]:
            args += ["--loop", f"{c['loop'][0]}-{c['loop'][1]}"]
        if c["vocab"]:
            args += ["--vocab", str(c["vocab"])]
        if c["ffn"]:
            args += ["--ffn", str(c["ffn"])]
        out = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
        print(out.stdout.strip().splitlines()[0] if out.stdout else out.stderr[-300:])
        c["name"] = n
        names.append(n)
    (ROOT / f"data/hwopt/search/round_{a.round}_vars.txt").write_text(" ".join(names) + "\n")
    (ROOT / f"data/hwopt/search/round_{a.round}.json").write_text(json.dumps(S, indent=1, default=float))
    # pre-measurement runtime predictions (identical sim path as the pilot; logged before any bench)
    subprocess.run([PY, str(ROOT / "scripts/hwopt/sim_variant.py")] + [f"models/hwopt/{n}" for n in names], cwd=ROOT)
    print("round", a.round, "variants:", names)


if __name__ == "__main__":
    main()
