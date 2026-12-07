#!/usr/bin/env python
"""Offline: would longer n-gram continuations (verify width T > 8) pay off on the agent replay?

Greedy (T = 0) is exact offline: an n-gram draft is accepted as far as it equals the model's own greedy output,
which replay_bench dumped (`toks`, config k3:ng=6). The sim replays the engine's loop on those tokens: the
SuffixDrafter indexes prompt + x0, every cycle appends the produced tokens and proposes up to `ngram_k`; a
proposal replaces the MTP drafts (cycle T = len + 1, produces matched + 1), otherwise an MTP-k3 cycle whose
accepted count is drawn from the measured per-position acceptance (p_at of the same run).
Output per ngram_k: cycles, tok/cycle, n-gram cycles by width, and the break-even cost of a wide cycle.

    .venv/bin/python scripts/ngram_len_sim.py data/measurements/kernel_1111/replay_kpick.json --cfg k3:ng=6
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from oops.spec.ngram import SuffixDrafter  # noqa: E402


def sim(prompt, out, ngram_k, p_mtp, ngram=6, k=3, seed=0, window=65536):
    rng = random.Random(seed)
    sd = SuffixDrafter(min_match=ngram, max_match=max(32, ngram))
    sd.append(list(prompt)[-window:] + [out[0]])
    p, prev = 1, False
    cyc = []  # (kind, T, produced)
    while p < len(out):
        prop = sd.propose(ngram_k) if prev else []
        if prop:
            m = 0
            while m < len(prop) and p + m < len(out) and prop[m] == out[p + m]:
                m += 1
            n = min(m + 1, len(out) - p)
            cyc.append(("ng", len(prop) + 1, n))
        else:
            a = 0
            while a < k and rng.random() < p_mtp[a]:
                a += 1
            n = min(a + 1, len(out) - p)
            cyc.append(("mtp", k + 1, n))
        sd.append(out[p:p + n])
        p += n
        prev = True
    return cyc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--cfg", default="k3:ng=6")
    ap.add_argument("--temp", default="0.0")
    ap.add_argument("--ks", default="7,11,15,23,31")
    ap.add_argument("--c4", type=float, default=None, help="ms of a T=4 cycle (default: from the result's k3 row)")
    ap.add_argument("--c8", type=float, default=None, help="ms of a T=8 n-gram cycle")
    a = ap.parse_args()
    d = json.loads(Path(a.result).read_text())
    w = d["workload"]
    key = f"{a.temp}|{a.cfg}"
    toks = d["toks"][key]
    row = next(r for r in d["rows"] if r["config"] == a.cfg and str(r["temperature"]) == a.temp)
    p_mtp = row["p_at"][:3]
    from transformers import AutoTokenizer
    import replay_bench as RB
    args = d["args"]
    tok = AutoTokenizer.from_pretrained(args["model"])
    turns = RB.build_workload(tok, int(args["turns"]), int(args["max_ctx"]), int(args["min_ctx"]))
    assert [(t["session"], t["turn"]) for t in turns] == [(x["session"], x["turn"]) for x in w]
    print(f"{a.cfg} T={a.temp}: {len(turns)} turns, measured tok/cycle {row['tok_per_cycle']:.3f}, "
          f"ngram frac {row['ngram_cycle_frac']:.3f}, p_mtp {p_mtp}")
    res = {}
    for K in map(int, a.ks.split(",")):
        allc = []
        for t, out in zip(turns, toks):
            allc += sim(t["ids"], out, K, p_mtp, seed=t["turn"])
        gen = sum(c[2] for c in allc)
        ng = [c for c in allc if c[0] == "ng"]
        wide = [c for c in ng if c[1] > 8]
        res[K] = dict(cycles=len(allc), gen=gen, ng=len(ng), wide=len(wide),
                      ng_tok=sum(c[2] for c in ng), wide_tok=sum(c[2] for c in wide),
                      mtp=len(allc) - len(ng))
        r = res[K]
        print(f"ngram_k {K:2d}: cycles {r['cycles']:5d} tok/cycle {gen / r['cycles']:.3f} | ngram cycles {r['ng']} "
              f"({r['ng_tok'] / max(r['ng'], 1):.2f} tok each) | T>8 cycles {r['wide']} "
              f"({r['wide_tok'] / max(r['wide'], 1):.2f} tok each)", flush=True)
    # break-even: K vs 7 at equal time; T <= 8 cycles cost c8 (n-gram) / c4 (mtp); wide cycles cost x
    base = res.get(7)
    if base:
        c4 = a.c4 or 1e3 * 3.38 / 639.0
        c8 = a.c8 or 7.0
        t7 = base["mtp"] * c4 + base["ng"] * c8
        for K, r in res.items():
            if K == 7:
                continue
            narrow = r["ng"] - r["wide"]
            # time(K) = mtp*c4 + narrow*c8 + wide*x  <=  t7 * gen/gen7  (same tokens)
            x = (t7 * r["gen"] / base["gen"] - r["mtp"] * c4 - narrow * c8) / max(r["wide"], 1)
            print(f"ngram_k {K:2d}: break-even wide-cycle cost {x:.2f} ms (c4 {c4:.2f}, c8 {c8:.2f}); "
                  f"cycles saved {1 - r['cycles'] / base['cycles']:.1%}")


if __name__ == "__main__":
    main()
