"""Held-out architectures for validating the runtime model (2026-11-19).

Stratified random designs from the op-model search space, restricted to what today's fast runner can execute
(P = K = 1, no memory layers, dense FFN, int8, MTP-1 head drafted 3x). Strata: size (weight bytes) x shape alignment
(d and dff multiples of 512 vs not). Writes models/hwopt/rt/<name>/ (random_init variant dirs, no weights) and
data/hwopt/rt/holdout.json.

    python scripts/hwopt/rt_holdout.py [--n-per 3] [--seed 7]
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import opmodel as om  # noqa: E402

OUT = ROOT / "data/hwopt/rt"
MOD = ROOT / "models/hwopt/rt"
SIZES = {"tiny": (0.15e9, 0.6e9), "small": (0.6e9, 1.5e9), "mid": (1.5e9, 3.2e9), "large": (3.2e9, 5.0e9)}


def sample(rng):
    g = dict(d=rng.choice(range(512, 4097, 128)), L=rng.choice(range(8, 73, 2)), k_attn=rng.choice([2, 3, 4, 6]),
             nq=rng.choice([4, 8, 16, 32]), nkv=rng.choice([1, 2, 4, 8]), hd=rng.choice([128, 256]),
             nv=rng.choice([4, 8, 16, 32, 48, 64]), dffr=rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]),
             vocab=rng.choice([65536, 98304, 151936, 248320]), tied=rng.choice([True, False]))
    nkv = min(g["nkv"], g["nq"])
    dff = max(256, int(round(g["d"] * g["dffr"] / 128)) * 128)
    return om.Design(d=g["d"], L=g["L"], k_attn=g["k_attn"], nq=g["nq"], nkv=nkv, hd=g["hd"], nv=g["nv"], dff=dff,
                     vocab=g["vocab"], tied=g["tied"], wbits=8, P=1, K=1, k=3)


def wbytes(D):
    return D.n_nonemb() + D.n_emb()


def sweep(n, seed):
    """Calibration sweep (training only): short stacks (6-16 layers) with diverse mixers, widths and contexts."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        D = sample(rng)
        D = om.Design(**{**{k: getattr(D, k) for k in ("d", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied")},
                         "L": rng.choice(range(6, 17, 2)), "k_attn": rng.choice([2, 3]), "wbits": 8, "P": 1, "K": 1, "k": 3})
        if D.nq * D.hd > 4 * D.d or D.nv * 128 > 4 * D.d or wbytes(D) > 2.5e9:
            continue
        ctx = rng.choice([2048, 4096, 8192, 16384, 32768])
        out.append(dict(name=f"cal{len(out):02d}", size="cal", aligned=None, ctx=ctx, gb=wbytes(D) / 1e9,
                        design={k: getattr(D, k) for k in ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied")}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep", type=int, default=0, help="write N calibration designs (models/hwopt/rtcal) instead")
    a = ap.parse_args()
    if a.sweep:
        picked = sweep(a.sweep, a.seed + 1000)
        (OUT / "sweep.json").write_text(json.dumps(picked, indent=1))
        for p in picked:
            subprocess.run([sys.executable, str(ROOT / "scripts/hwopt/make_random_arch.py"), "--design", json.dumps(p["design"]),
                            "--out", str(ROOT / "models/hwopt/rtcal" / p["name"])], check=True, stdout=subprocess.DEVNULL)
            print(f"{p['name']} ctx {p['ctx']:5d} {p['gb']:.2f} GB {p['design']}")
        return
    rng = random.Random(a.seed)
    picked = []
    for size, (lo, hi) in SIZES.items():
        for aligned in (True, False):
            n = 0
            while n < a.n_per:
                D = sample(rng)
                al = D.d % 512 == 0 and D.dff % 512 == 0
                odd = D.d % 256 != 0 or D.dff % 256 != 0
                if not (lo <= wbytes(D) < hi) or (aligned and not al) or (not aligned and not odd):
                    continue
                if D.nq * D.hd > 4 * D.d or D.nv * 128 > 4 * D.d:     # keep heads x dim within 4x the width
                    continue
                name = f"{size}_{'al' if aligned else 'odd'}{n}"
                picked.append(dict(name=name, size=size, aligned=aligned, design={k: getattr(D, k) for k in
                                   ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied")}, gb=wbytes(D) / 1e9))
                n += 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "holdout.json").write_text(json.dumps(picked, indent=1))
    for p in picked:
        subprocess.run([sys.executable, str(ROOT / "scripts/hwopt/make_random_arch.py"), "--design", json.dumps(p["design"]),
                        "--out", str(MOD / p["name"])], check=True, stdout=subprocess.DEVNULL)
        print(f"{p['name']:12s} {p['gb']:.2f} GB  {p['design']}")


if __name__ == "__main__":
    main()
