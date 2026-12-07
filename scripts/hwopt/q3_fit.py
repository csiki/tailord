"""Fit qmodel3's healing / damage / gain parameters from the DoE runs (plan/QUALITY_V3.md §3) -> data/hwopt/q3/fit.json

Data per (run, checkpoint T): quick-suite category scores (q3/evals/<run>__<T>.json) and val KL / CE per domain
(runs/<run>/log.jsonl, every 6.25M tokens: a cheap dense proxy). Everything is paired against the dense control of
the same parent at the same T (same data, same tokens): ratio_c = score_c(run) / score_c(ctrl) (bits-per-byte inverted).

Fits (nonlinear least squares, bootstrap over checkpoints for the parameter spread):
  damage families (depth, ffn, dmodel, gdn, moe, vocab):  1 - ratio = D0(u, size) * (1 + T / tau)^-alpha
      log tau = t0_f + t1_f log(u / u_ref_f) + t2_f log(N / 1e9);   alpha_f per family; D0 from the T = 0 checkpoint
  gains (loops): ratio - 1 vs control, mean +- CI over checkpoints >= 50M and replicas -> G(K, span, T)
  interactions: combos, log ratio_obs - sum log ratio_singles (same parent, same T) -> one coefficient per family pair
  noise: replica pairs -> sd of the category ratio per T;  rank stability: Kendall tau(50M ranking, 200M ranking)
`--selftest` simulates runs from known parameters (incl. noise at the measured eval sd) and checks the fit recovers them.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"
CATS = ("knowledge", "lm", "code_ll", "math", "code")
LOWER = ("lm", "code_ll")
FAM = dict(depth_drop="depth", ffn_prune="ffn", dmodel_prune="dmodel", gdn_heads="gdn", moe_fy="moe", vocab_trim="vocab",
           loop="loop")
NPAR = {"0.8B": 0.75e9, "2B": 1.88e9, "4B": 4.21e9}
U_REF = dict(depth=0.25, ffn=0.25, dmodel=0.125, gdn=0.5, moe=0.75, vocab=0.6)


def magnitude(op):
    f = FAM[op["op"]]
    if f == "depth":
        return op["frac"]
    if f in ("ffn", "dmodel", "gdn"):
        return 1 - op["keep"]
    if f == "moe":
        return 1 - op["k"] / op["E"]
    if f == "vocab":
        return 1 - op["V"] / 248320
    return (op["K"] - 1) * op["frac"]


def cat_scores(path):
    r = json.loads(Path(path).read_text())
    return {c: r["categories"][c]["score"] for c in CATS}


def load_real():
    """rows: run, size, family, u, T, ratio[c] (paired vs control at the same T)."""
    doe = {r["run"]: r for r in json.loads((Q3 / "doe.json").read_text())}
    ev = {}
    for f in (Q3 / "evals").glob("*.json"):
        run, tag = f.stem.split("__")
        T = 0.0 if tag == "0" else float(tag.rstrip("M")) * 1e6
        ev[(run, T)] = cat_scores(f)
    rows = []
    for (run, T), sc in ev.items():
        r = doe.get(run)
        if not r or not r["ops"]:
            continue
        ctrl = f"{r['size'].replace('.', '')}_ctrl"
        base = ev.get((ctrl, T)) or ev.get((ctrl, 0.0))
        if base is None:
            continue
        ratio = {c: (base[c] / sc[c] if c in LOWER else sc[c] / base[c]) for c in CATS}
        fams = [FAM[o["op"]] for o in r["ops"]]
        rows.append(dict(run=run, size=r["size"], fams=fams, u=[magnitude(o) for o in r["ops"]], T=T, ratio=ratio,
                         replica=bool(r.get("data_seed")), purpose=r["purpose"]))
    return rows


def curve(p, u, N, T, fam):
    t0, t1, t2, a = p
    tau = math.exp(t0 + t1 * math.log(max(u, 1e-3) / U_REF[fam]) + t2 * math.log(N / 1e9))
    return (1 + T / (tau * 1e6)) ** (-a)


def fit_family(rows, fam, cat):
    """Single-op rows of one family: D0 per (size, u) from T = 0, then (t0, t1, t2, alpha)."""
    singles = [r for r in rows if r["fams"] == [fam] and not r["replica"]]
    d0 = {(r["size"], r["u"][0]): 1 - r["ratio"][cat] for r in singles if r["T"] == 0}
    pts = [(r["size"], r["u"][0], r["T"], 1 - r["ratio"][cat]) for r in singles if r["T"] > 0 and (r["size"], r["u"][0]) in d0]
    pts = [p for p in pts if d0[(p[0], p[1])] > 0.01]
    if len(pts) < 4:
        return None

    def resid(p):
        return [(d0[(s, u)] * curve(p, u, NPAR[s], T, fam) - y) / 0.02 for s, u, T, y in pts]
    best = None
    for a0 in (0.3, 0.6, 1.0):
        r = least_squares(resid, [math.log(5.0), 1.0, 0.0, a0], bounds=([-5, -2, -3, 0.05], [12, 4, 3, 3]))
        if best is None or r.cost < best.cost:
            best = r
    # bootstrap over points
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(50):
        idx = rng.integers(0, len(pts), len(pts))
        sub = [pts[i] for i in idx]
        rb = least_squares(lambda p: [(d0[(s, u)] * curve(p, u, NPAR[s], T, fam) - y) / 0.02 for s, u, T, y in sub],
                           best.x, bounds=([-5, -2, -3, 0.05], [12, 4, 3, 3]))
        boots.append(rb.x)
    return dict(params=best.x.tolist(), sd=np.std(boots, 0).tolist(), n=len(pts), rmse=float(np.sqrt(2 * best.cost / len(pts)) * 0.02),
                d0={f"{s}|{u:g}": v for (s, u), v in d0.items()})


def gains(rows):
    out = {}
    for r in rows:
        if r["fams"] == ["loop"] and r["T"] >= 50e6:
            k = f"{r['size']}|{r['run'].split('_', 1)[1]}"
            out.setdefault(k, []).append(np.mean([r["ratio"][c] - 1 for c in CATS]))
    return {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for k, v in out.items()}


def interactions(rows):
    single = {(r["size"], r["fams"][0], round(r["u"][0], 3), r["T"]): r["ratio"] for r in rows if len(r["fams"]) == 1}
    out = []
    for r in rows:
        if len(r["fams"]) < 2:
            continue
        parts = [single.get((r["size"], f, round(u, 3), r["T"])) for f, u in zip(r["fams"], r["u"])]
        if any(p is None for p in parts):
            continue
        for c in CATS:
            pred = sum(math.log(max(p[c], 1e-3)) for p in parts)
            out.append(dict(run=r["run"], T=r["T"], cat=c, excess=math.log(max(r["ratio"][c], 1e-3)) - pred))
    return out


def noise(rows):
    rep = {r["run"].rsplit("_seed", 1)[0] + f"|{r['T']}": r["ratio"] for r in rows if r["replica"]}
    diffs = {c: [] for c in CATS}
    for r in rows:
        k = f"{r['run']}|{r['T']}"
        if not r["replica"] and k in rep:
            for c in CATS:
                diffs[c].append(r["ratio"][c] - rep[k][c])
    return {c: float(np.std(v) / math.sqrt(2)) if len(v) > 1 else None for c, v in diffs.items()}


def rank_stability(rows):
    out = {}
    for size in NPAR:
        a = {r["run"]: np.mean(list(r["ratio"].values())) for r in rows if r["size"] == size and r["T"] == 50e6}
        b = {r["run"]: np.mean(list(r["ratio"].values())) for r in rows if r["size"] == size and r["T"] == 200e6}
        k = sorted(set(a) & set(b))
        if len(k) >= 5:
            t, p = kendalltau([a[x] for x in k], [b[x] for x in k])
            out[size] = dict(kendall_tau=float(t), p=float(p), n=len(k))
    return out


def fit(rows):
    res = dict(families={}, gains=gains(rows), interactions=interactions(rows), noise=noise(rows),
               rank_stability=rank_stability(rows), n_rows=len(rows))
    for fam in ("depth", "ffn", "dmodel", "gdn", "moe", "vocab"):
        for c in CATS:
            f = fit_family(rows, fam, c)
            if f:
                res["families"].setdefault(fam, {})[c] = f
    return res


def selftest():
    """Simulate the DoE with known parameters and measured-size eval noise; the fit must recover tau / alpha."""
    rng = np.random.default_rng(1)
    true = dict(depth=(math.log(20.0), 1.2, 0.3, 0.6), ffn=(math.log(8.0), 0.8, 0.2, 0.5), dmodel=(math.log(30.0), 1.0, 0.2, 0.5),
                gdn=(math.log(10.0), 0.5, 0.0, 0.4), moe=(math.log(15.0), 1.0, 0.1, 0.5), vocab=(math.log(2.0), 0.5, 0.0, 0.7))
    d0f = dict(depth=lambda u: min(0.95, 2.5 * u), ffn=lambda u: min(0.9, 1.5 * u), dmodel=lambda u: min(0.95, 3 * u),
               gdn=lambda u: 0.6 * u, moe=lambda u: 0.4 * u, vocab=lambda u: 0.05 * u)
    doe = json.loads((Q3 / "doe.json").read_text())
    rows = []
    sd = 0.01
    for r in doe:
        if not r["ops"]:
            continue
        for T in (0.0, 12.5e6, 25e6, 50e6, 100e6, 200e6):
            ratio = {}
            for c in CATS:
                v = 1.0
                for o in r["ops"]:
                    f = FAM[o["op"]]
                    if f == "loop":
                        continue
                    u = magnitude(o)
                    v *= 1 - d0f[f](u) * curve(true[f], u, NPAR[r["size"]], T, f)
                ratio[c] = v + rng.normal(0, sd)
            rows.append(dict(run=r["run"], size=r["size"], fams=[FAM[o["op"]] for o in r["ops"]],
                             u=[magnitude(o) for o in r["ops"]], T=T, ratio=ratio, replica=bool(r.get("data_seed")),
                             purpose=r["purpose"]))
    res = fit(rows)
    ok = True
    for fam, tp in true.items():
        if fam == "vocab":     # damage ~ eval noise: no healing curve needed (qmodel3 uses the measured zero-shot damage)
            continue
        f = res["families"].get(fam, {}).get("math")
        if not f:
            print(f"{fam}: not identifiable from the DoE")
            ok = False
            continue
        est, sd_ = np.array(f["params"]), np.array(f["sd"])
        # healing half-life at the reference magnitude, 2B: the quantity the search uses
        def half(p):
            return math.exp(p[0] + p[2] * math.log(1.88)) * (2 ** (1 / p[3]) - 1)
        rel = half(est) / half(tp) - 1
        print(f"{fam:7s} true t0 {tp[0]:.2f} t1 {tp[1]:.2f} t2 {tp[2]:.2f} a {tp[3]:.2f} | fit {est[0]:.2f} {est[1]:.2f} {est[2]:.2f} "
              f"{est[3]:.2f} (sd {sd_[0]:.2f} {sd_[1]:.2f} {sd_[2]:.2f} {sd_[3]:.2f}) | healing half-life @2B err {rel * 100:+.0f}% | n {f['n']}")
        ok &= abs(rel) < 0.35
    print("rank stability (simulated):", res["rank_stability"])
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    rows = load_real()
    res = fit(rows)
    (Q3 / "fit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "interactions"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
