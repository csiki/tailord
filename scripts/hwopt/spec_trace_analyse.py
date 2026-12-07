"""Per-round verify width from runtime traces (spec_trace.py -> data/hwopt/acc/trace/<model>.json).

Each trace cycle: drafter probabilities q[0..k-1] of the drafts verified that cycle (k = 6 fixed), accepted a.
Policies (thresholds tuned on half the contexts, scored on the other half), costs from rtmodel (3090 Ti, int8):
cycle(nd drafts made, w verified) = c0 + nd*dd + w*dv (+ host sync for host-decided widths)
  fixed k      nd = w = k
  pmin         nd = chain cut at q_j < p (device, existing), w = 6 (fixed graph)
  adaptw       nd = 6 (or device cut at q_j < p), host: w = max i with prod_{j<=i} q_j >= theta
  oracle       w = a (accepted), nd = min(a + 1, 6)
Tokens of a cycle verifying w drafts: min(a, w) + 1 (a = accepted of the 6-draft verify; a prefix verify accepts the
same prefix: exact under greedy, and under speculative sampling with per-position uniforms).
-> data/hwopt/acc/trace/summary.json and stdout
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TR = HERE.parents[1] / "data/hwopt/acc/trace"
K = 6


def load(m):
    d = json.loads((TR / f"{m}.json").read_text())
    out = []
    for r in d["runs"]:
        q = np.array([c[0] + [0.0] * (K - len(c[0])) for c in r["trace"] if c[1] == K], np.float64)
        a = np.array([c[2] for c in r["trace"] if c[1] == K], np.int64)
        out.append(dict(source=r["source"], T=r["T"], context=r["context"], q=q, a=a))
    return out, d.get("exact", [])


def costs(model, int8=True):
    import dataclasses
    import qmodel3 as Q
    import rtmodel as rt
    rt.LOOP_KV = "per_loop"
    b = dict(depth=0.0, ffn=1.0, dmodel=1.0, gdn=1.0, moe=(0, 0), vocab=248320, loop=(1, 0.0), k=1)
    Dr, _ = Q.design_of(model, b)
    cyc = {k: rt.cycle_v2(dataclasses.replace(Dr, k=k))["cycle_us"] for k in range(0, K + 1)}
    per = (cyc[5] - cyc[1]) / 4
    return dict(c0=cyc[1] - per, dd=per / 3, dv=2 * per / 3, plain=cyc[0])


def score(runs, C, pol, host_us):
    tok = cost = 0.0
    for r in runs:
        for q, a in zip(r["q"], r["a"]):
            nd, w, host = pol(q, a)
            tok += min(a, w) + 1
            cost += (C["c0"] + nd * C["dd"] + w * C["dv"] if w else C["plain"]) + (host_us if host else 0.0)
    return tok / cost * 1e6


def fixed(k):
    return lambda q, a: (k, k, False)


def pmin(p):
    def f(q, a):
        nd = K
        for j in range(1, K):
            if q[j] < p:
                nd = j
                break
        return nd, K, False
    return f


def adaptw(theta, p=0.0):
    def f(q, a):
        nd = K
        if p > 0:
            for j in range(1, K):
                if q[j] < p:
                    nd = j
                    break
        cq = np.cumprod(q[:nd])
        w = int(max(1, (cq >= theta).sum()))
        return nd, w, True
    return f


def oracle(q, a):
    return min(a + 1, K), min(a, K), False


def main():
    host_us = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    summ = {}
    for m in ("0.8B", "2B", "4B"):
        if not (TR / f"{m}.json").exists():
            continue
        runs, exact = load(m)
        C = costs(m)
        print(f"\n== {m}: exactness {sum(e['same'] for e in exact)}/{len(exact)} identical to plain decode")
        for T in sorted({r["T"] for r in runs}):
            R = [r for r in runs if r["T"] == T]
            a = np.concatenate([r["a"] for r in R])
            q = np.concatenate([r["q"] for r in R])
            acc_d = [float(np.mean(a > j) / max(np.mean(a > j - 1) if j else 1.0, 1e-9)) for j in range(K)]
            tr = [r for r in R if r["context"] % 2 == 0]
            te = [r for r in R if r["context"] % 2 == 1] or R
            fx = {k: score(te, C, fixed(k), host_us) for k in range(1, K + 1)}
            kb = max(fx, key=fx.get)
            bp = max((score(tr, C, pmin(p), host_us), p) for p in (0.05, 0.1, 0.2, 0.3, 0.5))[1]
            grid = [(t, p) for t in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6) for p in (0.0, 0.05, 0.1, 0.2)]
            bt = max((score(tr, C, adaptw(*g), host_us), g) for g in grid)[1]
            ad = score(te, C, adaptw(*bt), host_us)
            orc = score(te, C, oracle, host_us)
            pm = score(te, C, pmin(bp), host_us)
            # calibration: P(draft j accepted | drafts < j accepted, q_j bin)
            bins = np.array([0, .2, .4, .6, .8, .95, 1.01])
            cal = {}
            for j in (0, 1, 2):
                sel = a >= j
                qb = np.digitize(q[sel, j], bins) - 1
                cal[j + 1] = [round(float(np.mean(a[sel][qb == i] > j)), 2) if (qb == i).sum() > 20 else None for i in range(len(bins) - 1)]
            dom = {}
            for s in ("prose", "code", "math", "chat"):
                S = [r for r in te if r["source"] == s] or [r for r in R if r["source"] == s]
                if S:
                    f2 = {k: score(S, C, fixed(k), host_us) for k in range(1, K + 1)}
                    dom[s] = (max(f2, key=f2.get), round(f2[kb]), round(score(S, C, adaptw(*bt), host_us)))
            summ[f"{m}|T{T}"] = dict(acc_depth=acc_d, fixed=fx, best_k=kb, pmin=(bp, pm), adaptw=(bt, ad), oracle=orc,
                                     calibration=cal, by_source=dom, n_cycles=int(len(a)))
            print(f" T={T}: {len(a)} cycles; acceptance by depth {np.round(acc_d, 2).tolist()}")
            print(f"   fixed: " + " ".join(f"k{k} {v:.0f}" for k, v in fx.items()) + f" -> best k{kb}")
            print(f"   pmin {bp}: {pm:.0f} ({(pm / fx[kb] - 1) * 100:+.1f}%) | adaptw theta,p={bt}: {ad:.0f} ({(ad / fx[kb] - 1) * 100:+.1f}%)"
                  f" | oracle {orc:.0f} ({(orc / fx[kb] - 1) * 100:+.1f}%)  [host sync {host_us:g} us/cycle]")
            print(f"   calibration P(acc | q bin 0-.2,.2-.4,.4-.6,.6-.8,.8-.95,.95-1): d1 {cal[1]} d2 {cal[2]} d3 {cal[3]}")
            print(f"   by source (best fixed k, global-k tok/s, adaptw tok/s): {dom}")
    (TR / "summary.json").write_text(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
