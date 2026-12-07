"""Mixed int4/int8 allocation: 0/1 knapsack over weight groups (sens.py output).

Each group g at int4 adds KL_g (measured alone, assumed additive) and saves save_us_g of decode step time vs int8.
For each KL budget, choose the int4 set maximizing the saving (DP on a discretized KL axis). Prints the frontier and
the --int8 pattern list for gptq.py.

    .venv/bin/python scripts/quant/alloc.py data/quant/sens.json --budgets 0.3,0.5,0.7
(budget = fraction of the all-int4 summed KL)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def knapsack(items, budget, res=2000):
    """items: [(key, kl, save)] -> set of keys at int4 maximizing sum(save) s.t. sum(kl) <= budget."""
    import numpy as np
    unit = budget / res
    w = [max(1, int(round(kl / unit))) if kl > 0 else 0 for _, kl, _ in items]
    best = np.full(res + 1, -1.0)
    best[0] = 0.0
    take = np.zeros((len(items), res + 1), dtype=bool)
    for i, (_, _, s) in enumerate(items):
        wi = w[i]
        if wi > res:
            continue
        cand = np.full(res + 1, -1.0)
        cand[wi:] = np.where(best[:res + 1 - wi] >= 0, best[:res + 1 - wi] + s, -1.0)
        better = cand > best
        take[i] = better
        best = np.where(better, cand, best)
    c = int(np.argmax(best))
    chosen = set()
    for i in range(len(items) - 1, -1, -1):
        if take[i, c]:
            chosen.add(items[i][0])
            c -= w[i]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sens", type=Path)
    ap.add_argument("--budgets", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--metric", default="kl", help="kl | kl_code | mix (0.5 kl + 0.5 kl_code)")
    a = ap.parse_args()
    G = json.loads(a.sens.read_text())["groups"]

    def m(v):
        return 0.5 * v["kl"] + 0.5 * v["kl_code"] if a.metric == "mix" else v[a.metric]
    items = [(k, max(m(v), 0.0), v["save_us"]) for k, v in G.items()]
    tot_kl, tot_save = sum(i[1] for i in items), sum(i[2] for i in items)
    print(f"all int4: sum KL {tot_kl:.4f}, saving {tot_save:.0f} us/step vs int8")
    out = {}
    for b in [float(x) for x in a.budgets.split(",")]:
        ch = knapsack(items, b * tot_kl)
        int8 = sorted(k for k, _, _ in items if k not in ch)
        sv = sum(s for k, _, s in items if k in ch)
        pats = []
        for k in int8:
            pats += [k.replace(".ffn", ".gate"), k.replace(".ffn", ".up")] if k.endswith(".ffn") else [k]
        out[b] = dict(int8=pats, saving_us=sv, kl=sum(kl for k, kl, _ in items if k in ch))
        print(f"budget {b:.2f}: {len(int8):3d} groups int8, saving {sv:6.0f} us ({sv / tot_save:.0%}), "
              f"KL {out[b]['kl']:.4f}\n  --int8 {','.join(pats)}")
    return out


if __name__ == "__main__":
    main()
