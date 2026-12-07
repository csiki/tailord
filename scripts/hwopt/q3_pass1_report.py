"""Pass-1 (50M tokens) usefulness report for the retrofit DoE wave 1: paired ratios vs the dense control, replica noise,
healing of the val-KL gap (every 6.25M tokens), healing-curve fits on the dense val signal. -> stdout + q3/pass1.json"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"
CATS = ("knowledge", "lm", "code_ll", "math", "code")
LOWER = ("lm", "code_ll")
W = dict(knowledge=1, lm=1, code_ll=1, math=1, code=1)
import sys
FULL = "--full" in sys.argv
TS = ("0", "12.5M", "50M", "200M") if FULL else ("0", "12.5M", "50M")
TMAX = 200.2e6 if FULL else 50.2e6
LAST = TS[-1]


def ev(run, T):
    p = Q3 / "evals" / f"{run}__{T}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())["categories"]
    return {c: r[c]["score"] for c in CATS}


def ratio(sc, base):
    return {c: (base[c] / sc[c] if c in LOWER else sc[c] / base[c]) for c in CATS}


def val_curve(run):
    out = {}
    for l in open(Q3 / "runs" / run / "log.jsonl"):
        r = json.loads(l)
        if r.get("event") in ("val", "ckpt") and r["tokens"] <= TMAX:
            out[round(r["tokens"] / 1e6, 1)] = np.mean([v["kl"] for v in r["val"].values()])
    return out


def main():
    doe = [r for r in json.loads((Q3 / "doe.json").read_text()) if r["wave"] == 1]
    ctrl = {T: ev("08B_ctrl", T) for T in TS}
    vc = val_curve("08B_ctrl")
    rows = []
    for r in doe:
        run = r["run"]
        x = {T: ev(run, T) for T in TS}
        if any(v is None for v in x.values()):
            continue
        rat = {T: ratio(x[T], ctrl[T]) for T in x}
        v = val_curve(run)
        gap = {t: v[t] - vc.get(t, np.nan) for t in sorted(v) if t in vc}
        rows.append(dict(run=run, ops=r["ops"], rat=rat, mean={T: float(np.mean([rat[T][c] for c in CATS])) for T in rat},
                         gap=gap, raw50=x[LAST]))
    print("ctrl scores  0:", {c: round(ctrl['0'][c], 3) for c in CATS})
    print("ctrl scores 50:", {c: round(ctrl['50M'][c], 3) for c in CATS})
    # replica noise
    rep = {}
    for a, b in (("08B_ctrl", "08B_ctrl_seed7"), ("08B_drop25", "08B_drop25_seed7"), ("08B_moe8k2", "08B_moe8k2_seed7")):
        ra, rb = next(r for r in rows if r["run"] == a), next(r for r in rows if r["run"] == b)
        for T in TS[1:]:
            for c in CATS:
                rep.setdefault(c, []).append(ra["rat"][T][c] - rb["rat"][T][c])
            rep.setdefault("mean", []).append(ra["mean"][T] - rb["mean"][T])
    noise = {c: float(np.sqrt(np.mean(np.square(v)) / 2)) for c, v in rep.items()}
    print("\nreplica noise (sd of a single run's ratio):", {c: f"{v:.3f}" for c, v in noise.items()})
    print(f"\n| run | mean ratio {' → '.join(TS)} | knowledge | lm | code_ll | math | code ({LAST}) | val-KL gap 0 → {LAST} | gap healed |")
    print("|---|---|---|---|---|---|---|---|---|")
    fits = {}
    for r in sorted(rows, key=lambda r: -r["mean"][LAST]):
        g = r["gap"]
        g0, g50 = g.get(0.0, np.nan), g.get(max(g), np.nan)
        healed = 1 - g50 / g0 if g0 > 0.01 else float("nan")
        m = r["mean"]
        rt = r["rat"][LAST]
        print(f"| {r['run'][4:]} | " + " → ".join(f"{m[T]:.3f}" for T in TS) + " | " + " | ".join(f"{rt[c]:.3f}" for c in CATS)
              + f" | {g0:.3f} → {g50:.3f} | {healed:.0%} |")
        # healing fit on the dense val gap: gap(T) = g0 * (1 + T / tau)^-alpha  (T > 0 points)
        ts = np.array([t for t in sorted(g) if t > 0])
        ys = np.array([g[t] for t in ts])
        fit_ts = ts[ts <= 50.2] if FULL else ts          # FULL: fit on <= 50M, check the 200M prediction (out of sample)
        fit_ys = np.array([g[t] for t in fit_ts])
        if g0 > 0.02 and len(fit_ts) >= 5:
            try:
                p, cov = curve_fit(lambda T, lt, a: g0 * (1 + T / np.exp(lt)) ** (-a), fit_ts, fit_ys, p0=[0.0, 0.4],
                                   bounds=([-6, 0.02], [8, 3]), maxfev=20000)
                sd = np.sqrt(np.diag(cov))
                pred200 = g0 * (1 + 200 / np.exp(p[0])) ** (-p[1])
                fits[r["run"]] = dict(tau_M=float(np.exp(p[0])), alpha=float(p[1]), alpha_sd=float(sd[1]), gap0=float(g0),
                                      gap50=float(g.get(50.1, g.get(50.0, np.nan)) if FULL else g50), gap_last=float(g50), gap200_pred=float(pred200),
                                      rmse=float(np.sqrt(np.mean((g0 * (1 + ts / np.exp(p[0])) ** (-p[1]) - ys) ** 2))))
            except Exception as e:  # noqa: BLE001
                fits[r["run"]] = dict(error=str(e))
    print("\nval-KL gap healing fits  gap(T) = gap0 (1 + T/tau)^-alpha  on 8 points (6.25M .. 50M):")
    print("| run | gap0 | tau (M tok) | alpha ± sd | rmse | gap @50M | predicted gap @200M | measured @200M |\n|---|---|---|---|---|---|---|---|")
    for k, f in sorted(fits.items(), key=lambda kv: kv[1].get("gap0", 0)):
        if "error" in f:
            print(f"| {k[4:]} | fit failed |")
            continue
        print(f"| {k[4:]} | {f['gap0']:.3f} | {f['tau_M']:.2f} | {f['alpha']:.2f} ± {f['alpha_sd']:.2f} | {f['rmse']:.4f} | "
              f"{f['gap50']:.3f} | {f['gap200_pred']:.3f} | {f['gap_last']:.3f} |")
    # rank stability 12.5M -> 50M
    b = [r["mean"][LAST] for r in rows if r["ops"]]
    taus = {T: float(kendalltau([r["mean"][T] for r in rows if r["ops"]], b)[0]) for T in TS[:-1]}
    t0, t1 = (taus["0"],), (taus.get("12.5M"),)
    print(f"\nrank stability (all retrofit runs, mean ratio) vs {LAST}: " + ", ".join(f"Kendall tau {T} = {v:.2f}" for T, v in taus.items()))
    (Q3 / ("wave1_full.json" if FULL else "pass1.json")).write_text(json.dumps(dict(noise=noise, rows=rows, fits=fits, tau_0_50=t0[0], tau_12_50=t1[0]), indent=1, default=float))


if __name__ == "__main__":
    main()
