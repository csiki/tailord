"""MoE + wide-GDN design sets for the runtime model (2026-11-20).

  models/hwopt/rtmoecal/  16 MoE calibration designs (6-16 layers, contexts 2k-32k)        -> training only
  models/hwopt/rtmoe/     10 MoE held-out designs (8-30 layers, 4k)                         -> never fitted
  models/hwopt/rtcal/nvXX  4 dense calibration designs with GDN nv 48 / 64 (runner fixed 11-20)
  models/hwopt/rt/nvXX     4 dense held-out designs with GDN nv 48 / 64
Writes data/hwopt/rt/moe_sets.json (name, set, ctx, design).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import opmodel as om  # noqa: E402

OUT = ROOT / "data/hwopt/rt"


def moe_design(rng, Lr):
    while True:
        d = rng.choice(range(512, 3073, 128))
        E = rng.choice([8, 16, 32, 64, 128])
        D = om.Design(d=d, L=rng.choice(Lr), k_attn=rng.choice([2, 3, 4, 6]), nq=rng.choice([4, 8, 16, 32]), nkv=rng.choice([1, 2, 4]),
                      hd=rng.choice([128, 256]), nv=rng.choice([4, 8, 16, 32, 48, 64]), dff=d, vocab=248320, tied=False, wbits=8,
                      P=1, K=1, k=3, E=E, topk=min(E, rng.choice([1, 2, 4, 8])),
                      de=max(128, int(round(d * rng.choice([0.25, 0.5, 1.0, 2.0]) / 128)) * 128))
        D = om.Design(**{**D.__dict__, "nkv": min(D.nkv, D.nq)})
        tot = D.n_nonemb() + D.n_emb() + D.L * 2 * D.d * D.de        # + shared experts
        if D.nq * D.hd > 4 * D.d or D.nv * 128 > 4 * D.d or tot > 6e9:
            continue
        return D, tot


def dense_wide(rng, Lr):
    while True:
        d = rng.choice(range(1536, 4097, 128))
        D = om.Design(d=d, L=rng.choice(Lr), k_attn=rng.choice([2, 3, 4, 6]), nq=rng.choice([8, 16, 32]), nkv=rng.choice([1, 2, 4]),
                      hd=128, nv=rng.choice([48, 64]), dff=max(256, int(round(d * rng.choice([1.5, 2.5, 3.5]) / 128)) * 128),
                      vocab=rng.choice([65536, 151936]), tied=rng.choice([True, False]), wbits=8, P=1, K=1, k=3)
        if D.nq * D.hd > 4 * D.d or D.nv * 128 > 4 * D.d or D.n_nonemb() + D.n_emb() > 4e9:
            continue
        return D, D.n_nonemb() + D.n_emb()


KEYS = ("d", "L", "k_attn", "nq", "nkv", "hd", "nv", "dff", "vocab", "tied", "E", "topk", "de")


def main():
    rng = random.Random(2026)
    sets = []
    for i in range(16):
        D, gb = moe_design(rng, range(6, 17, 2))
        sets.append(dict(name=f"moecal{i:02d}", set="cal", dir="rtmoecal", ctx=rng.choice([2048, 4096, 8192, 16384, 32768]), D=D, gb=gb))
    for i in range(10):
        D, gb = moe_design(rng, range(8, 31, 2))
        sets.append(dict(name=f"moe{i:02d}", set="holdout", dir="rtmoe", ctx=4096, D=D, gb=gb))
    for i in range(4):
        D, gb = dense_wide(rng, range(6, 17, 2))
        sets.append(dict(name=f"nvcal{i}", set="cal", dir="rtcal", ctx=rng.choice([4096, 16384]), D=D, gb=gb))
    for i in range(4):
        D, gb = dense_wide(rng, range(12, 41, 2))
        sets.append(dict(name=f"nv{i}", set="holdout", dir="rt", ctx=4096, D=D, gb=gb))
    out = []
    for s in sets:
        des = {k: getattr(s["D"], k) for k in KEYS}
        if not des["E"]:
            for k in ("E", "topk", "de"):
                des.pop(k)
        subprocess.run([sys.executable, str(ROOT / "scripts/hwopt/make_random_arch.py"), "--design", json.dumps(des),
                        "--out", str(ROOT / "models/hwopt" / s["dir"] / s["name"])], check=True, stdout=subprocess.DEVNULL)
        out.append(dict(name=s["name"], set=s["set"], dir=s["dir"], ctx=s["ctx"], gb=s["gb"] / 1e9, design=des))
        print(f"{s['set']:8s} {s['name']:9s} ctx {s['ctx']:5d} {s['gb'] / 1e9:5.2f} GB {des}")
    (OUT / "moe_sets.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
