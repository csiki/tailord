"""Gap 1 design sets (2026-11-21) for the grouped-cycle harness (group_bench.py).

  held-out  models/hwopt/rtg/pick<s>   the four v2 search picks (P, K, k as designed; memory layer -> plain FFN)
            models/hwopt/rtg/fr<NN>    10 designs from the v2 frontier (front_v2.json), 150-1000 tok/s, R <= 64,
                                       stratified by tok/s band (seeded)
  calibration: existing rtcal_/rtmoecal dirs (cal00-07, moecal00-03) on a (P, K) grid (queue script)
Writes data/hwopt/rt/group_sets.json (name, set, dir, design incl. P, K, k).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D_ = ROOT / "data/hwopt/rt"
KEYS = ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied", "E", "topk", "de")
RUN = ("P", "K", "k")


def cal_sets(n_per=(2, 2, 2, 2)):
    """Frontier-region calibration designs (disjoint from the held-out picks / fr*): models/hwopt/rtgc/frc<NN>."""
    front = json.loads((ROOT / "data/hwopt/opmodel/front_v2.json").read_text())
    held = {json.dumps(r["design"], sort_keys=True) for r in json.loads((D_ / "group_sets.json").read_text())}
    rng = random.Random(2211)
    bands = [(150, 250), (250, 400), (400, 600), (600, 1000)]
    pool = [r for r in front if 150 <= r["tok_s"] <= 1000 and r["R"] <= 64]
    res = []
    for (lo, hi), n in zip(bands, n_per):
        b = [r for r in pool if lo <= r["tok_s"] < hi]
        rng.shuffle(b)
        for r in b:
            des = {k: (bool(r[k]) if k == "tied" else int(r[k])) for k in KEYS if k in r}
            if not des.get("E"):
                for k in ("E", "topk", "de"):
                    des.pop(k, None)
            nb = des["d"] * des["L"] * (des.get("dff", 0) * 3 + 4 * des["d"]) + 2 * des["vocab"] * des["d"]
            if json.dumps(des, sort_keys=True) in held or (not des.get("E") and nb > 6.5e9) or n == 0:
                continue                       # dense > ~6.5 B params does not load (fp16 reference + int8 > 24 GB)
            name = f"frc{len(res):02d}"
            subprocess.run([sys.executable, str(ROOT / "scripts/hwopt/make_random_arch.py"), "--design", json.dumps(des),
                            "--out", str(ROOT / "models/hwopt/rtgc" / name)], check=True, stdout=subprocess.DEVNULL)
            run = {k: int(r[k]) for k in RUN}
            res.append(dict(name=name, set="cal", dir="rtgc", ctx=4096, design=des, run=run, tok_s_v2=float(r["tok_s"])))
            held.add(json.dumps(des, sort_keys=True))
            print(name, run, f"{r['tok_s']:.0f} tok/s", des)
            n -= 1
    (D_ / "group_cal_sets.json").write_text(json.dumps(res, indent=1))


def main():
    if "--cal" in sys.argv:
        return cal_sets()
    picks = json.loads((ROOT / "data/hwopt/opmodel/picks_v2.json").read_text())
    front = json.loads((ROOT / "data/hwopt/opmodel/front_v2.json").read_text())
    rng = random.Random(1121)
    out = []
    for s, r in picks.items():
        out.append(dict(name=f"pick{s}", set="holdout", src=r))
    bands = [(150, 250), (250, 400), (400, 600), (600, 1000)]
    pool = [r for r in front if 150 <= r["tok_s"] <= 1000 and r["R"] <= 64]
    n_per = [3, 3, 2, 2]
    for (lo, hi), n in zip(bands, n_per):
        b = [r for r in pool if lo <= r["tok_s"] < hi]
        for r in rng.sample(b, min(n, len(b))):
            out.append(dict(name=f"fr{len(out) - 4:02d}", set="holdout", src=r))
    res = []
    for o in out:
        r = o["src"]
        des = {k: (bool(r[k]) if k == "tied" else int(r[k])) for k in KEYS if k in r}
        des.setdefault("tied", False)
        if not des.get("E"):
            for k in ("E", "topk", "de"):
                des.pop(k, None)
        d = ROOT / "models/hwopt/rtg" / o["name"]
        subprocess.run([sys.executable, str(ROOT / "scripts/hwopt/make_random_arch.py"), "--design", json.dumps(des), "--out", str(d)],
                       check=True, stdout=subprocess.DEVNULL)
        run = {k: int(r[k]) for k in RUN}
        res.append(dict(name=o["name"], set=o["set"], dir="rtg", ctx=4096, design=des, run=run, tok_s_v2=float(r["tok_s"]),
                        R=int(r.get("R", run["P"] * run["K"] * (run["k"] + 1))), mem=int(r.get("mem", 0))))
        print(o["name"], run, f"{r['tok_s']:.0f} tok/s", des)
    (D_ / "group_sets.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
