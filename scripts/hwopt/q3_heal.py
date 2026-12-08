"""Healing model v2 for qmodel3, fitted on the retrofit DoE (wave 1: 0.8B, 0-200M tokens) -> data/hwopt/q3/heal2.json

Two layers (plan/QUALITY_V3.md §8):
 1. val-KL gap to the dense control (every 6.25M tokens: dense, low noise) per single-op run, log-power healing
        gap(T) = g0 * (1 + ln(1 + T / tau)) ^ -alpha
    chosen out of sample (fit <= 88M, predict 175M: rms log err 0.12, bias -5 %; plain power law -18 % / 0.25, power +
    floor +14 % / 0.16). Fitted on T <= 175M (constant LR); the final LR decay is a separate measured factor.
    Per family, g0 / ln tau / alpha are interpolated over the op magnitude u (g0(0) = 0).
 2. category damage from the gap, pooled over families with one multiplier per (family, category):
        D_c = 1 - exp(-a_c * m_fc * gap ^ b_c),   ratio_c = 1 - D_c
    (lm residual 0.02; math / code / knowledge carry family offsets -> m_fc).
Uncertainty (Monte Carlo, shared draws across designs): gap-curve error sigma 0.06 inside the measured range growing by
0.12 per doubling beyond 175M (calibrated out of sample), mapping residual per category, size transfer
(N / 0.75e9) ^ -gamma with gamma ~ N(0.1, 0.1) (pilot 4B vs 0.8B: FFN damage 0.46 vs 0.58 at matched u, depth ~equal),
extra spread for magnitudes / MoE shapes outside the DoE, combos: gaps add with a lognormal(0, 0.25) interaction factor.

    .venv/bin/python scripts/hwopt/q3_heal.py          # fit + out-of-sample check (fit <= 50M -> predict 200M)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"
CATS = ("knowledge", "lm", "code_ll", "math", "code")
LOWER = ("lm", "code_ll")
FAMS = ("depth", "ffn", "dmodel", "gdn", "moe")
OPFAM = dict(depth_drop="depth", ffn_prune="ffn", dmodel_prune="dmodel", gdn_heads="gdn", moe_fy="moe")
T_FIT_MAX = 175.0      # M tokens: constant-LR part of the 200M runs
SIG_IN, SIG_DOUBLING = 0.06, 0.12


def magnitude(op, L=24):
    """Op magnitude u. depth: the fraction of layers actually removed (retrofit.json "chosen" n / L; the DoE's drop10 removed
    2 of 24 = 0.083, not 0.1) - qmodel3 evaluates designs at their real (pattern-rounded) layer count."""
    if op["op"] == "depth_drop":
        ch = op.get("chosen")
        return ch["n"] / L if isinstance(ch, dict) and "n" in ch else op["frac"]
    if op["op"] == "moe_fy":
        return 1 - op["k"] / op["E"]
    return 1 - op["keep"]


def logpow(T, g0, lt, a):
    return g0 * (1 + np.log1p(np.asarray(T, float) / np.exp(lt))) ** (-a)


def val_curve(run):
    out = {}
    for l in open(Q3 / "runs" / run / "log.jsonl"):
        r = json.loads(l)
        if r.get("event") in ("val", "ckpt"):
            out[round(r["tokens"] / 1e6, 2)] = float(np.mean([v["kl"] for v in r["val"].values()]))
    return out


def evals(run, tag):
    p = Q3 / "evals" / f"{run}__{tag}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())["categories"]
    return {c: r[c]["score"] for c in CATS}


def gap_curve(run, ctrl):
    v = val_curve(run)
    near = lambda t: ctrl[min(ctrl, key=lambda x: abs(x - t))]   # noqa: E731
    return {t: g - near(t) for t, g in v.items()}


def collect():
    doe = [r for r in json.loads((Q3 / "doe.json").read_text()) if r["wave"] in (1, 4, 5)]
    ctrl = val_curve("08B_ctrl")
    runs = []
    for r in doe:
        if not r["ops"] or any(o["op"] not in OPFAM for o in r["ops"]):
            continue
        multi = len(r["ops"]) > 1
        if not (Q3 / "runs" / r["run"] / "log.jsonl").exists():
            continue
        g = gap_curve(r["run"], ctrl)
        ev = {}
        for tag, t in (("0", 0.0), ("12.5M", 12.5), ("50M", 50.0), ("200M", 200.0)):
            e, b = evals(r["run"], tag), evals("08B_ctrl", tag)
            if e and b:
                ev[t] = {c: 1 - (b[c] / e[c] if c in LOWER else e[c] / b[c]) for c in CATS}
        rf = Q3 / "runs" / r["run"] / "retrofit.json"
        if rf.exists():
            r = dict(r, ops=json.loads(rf.read_text())["ops"])
        runs.append(dict(run=r["run"], fam=OPFAM[r["ops"][0]["op"]], u=magnitude(r["ops"][0]), E=r["ops"][0].get("E"),
                         replica=bool(r.get("data_seed")), gap=g, D=ev, multi=multi,
                         parts=[(OPFAM[o["op"]], magnitude(o), o.get("E")) for o in r["ops"]]))
    lr = Q3 / "runs" / "08B_drop10_long" / "log.jsonl"
    if lr.exists():                      # long-horizon run (2B-token schedule, constant LR to 1.8B, ctrl flat beyond 200M)
        v = val_curve("08B_drop10_long")
        cfl = float(np.mean([g for t, g in ctrl.items() if 50 < t <= 200]))
        near = lambda t: ctrl[min(ctrl, key=lambda x: abs(x - t))] if t <= 200 else cfl   # noqa: E731
        g = {t: x - near(t) for t, x in v.items()}
        ev = {}
        for tag in ("0", "200M", "400M", "800M", "1200M", "1600M", "2000M"):
            e = evals("08B_drop10_long", tag)
            b = evals("08B_ctrl", "0" if tag == "0" else "200M")
            if e and b:
                ev[0.0 if tag == "0" else float(tag[:-1])] = {c: 1 - (b[c] / e[c] if c in LOWER else e[c] / b[c]) for c in CATS}
        uL = magnitude(json.loads((Q3 / "runs/08B_drop10_long/retrofit.json").read_text())["ops"][0])
        runs.append(dict(run="08B_drop10_long", fam="depth", u=uL, E=None, replica=False, gap=g, D=ev, multi=False,
                         parts=[("depth", uL, None)], long=True, t_const=1800.0))
    return runs


def fit_curve(g, tmax):
    ts = np.array([t for t in sorted(g) if 0 < t <= tmax])
    g0 = max(g[0.0], 1e-4)
    p, _ = curve_fit(lambda T, lt, a: logpow(T, g0, lt, a), ts, [g[t] for t in ts], p0=[0.0, 1.0],
                     bounds=([-6, 0.02], [8, 6]), maxfev=50000)
    return dict(g0=g0, lt=float(p[0]), a=float(p[1]))


def fit_map(pts):
    """pts: (fam, gap, D[cat]) -> a_c, b_c, m_fc, resid sd per category."""
    out = {}
    fams = sorted({f for p in pts for f in p[0]})
    for c in CATS:
        g = np.array([max(p[1], 1e-6) for p in pts])
        y = np.clip(np.array([p[2][c] for p in pts]), -0.2, 0.999)
        W = np.array([[p[0].get(f, 0.0) for f in fams] for p in pts])     # [points, families] gap shares

        def f(X, la, b, c0, *lm):
            gg, WW = X[0], X[1:].T
            m = WW @ np.exp(np.array((0.0,) + lm))                   # gap-weighted family multiplier (ref = first)
            return 1 - np.exp(-np.exp(la) * m * np.maximum(gg - c0, 0.0) ** b)   # dead zone c0 (12-07: small gaps ~ 0)
        n = len(fams) - 1
        p, _ = curve_fit(f, np.vstack([g, W.T]), y, p0=[0.0, 0.8, 0.01] + [0.0] * n,
                         bounds=([-6, 0.05, 0.0] + [-3] * n, [6, 3, 0.5] + [3] * n), maxfev=50000)
        res = y - f(np.vstack([g, W.T]), *p)
        out[c] = dict(a=float(math.exp(p[0])), b=float(p[1]), c0=float(p[2]),
                      m={fams[0]: 1.0, **{fm: float(math.exp(v)) for fm, v in zip(fams[1:], p[3:])}},
                      resid_sd=float(res.std()))
    return out


def fit(tmax_curve=T_FIT_MAX, tmax_map=200.0):
    runs = collect()
    fams = {}
    decay = []
    singles = {r["run"]: r for r in runs if not r["multi"] and not r.get("long")}
    longs = {(r["fam"], r["u"]) for r in runs if r.get("long") and tmax_curve >= T_FIT_MAX}
    decay_long = None
    for r in runs:
        c = fit_curve(r["gap"], r["t_const"] if r.get("long") and tmax_curve >= T_FIT_MAX else tmax_curve)
        r["curve"] = c
        if r.get("long"):
            if tmax_curve < T_FIT_MAX:
                continue
            last = max(r["gap"])
            ratio_ctrl = 0.78                     # the control's own KL drop over its final decay (wave 1: 0.0097 / 0.0125)
            g_end = r["gap"][last] + (1 - ratio_ctrl) * float(np.mean([x for t, x in r["gap"].items() if 1500 < t < 1800]) * 0)
            raw = r["gap"][last] / float(logpow(last, c["g0"], c["lt"], c["a"]))
            decay_long = (float(last), float(raw))
        if (r["fam"], r["u"]) in longs and not r.get("long"):
            continue                              # superseded by the long-horizon curve
        if not r["replica"] and not r["multi"]:
            fams.setdefault(r["fam"], []).append(dict(u=r["u"], E=r["E"], **c))
        last = max(r["gap"])
        if 190 < last < 250 and r["gap"][0.0] > 0.05:
            decay.append(r["gap"][last] / float(logpow(last, c["g0"], c["lt"], c["a"])))
    pts = []
    for r in runs:
        for t, D in r["D"].items():
            if t <= tmax_map:
                near = min(r["gap"], key=lambda x: abs(x - t))
                w = {r["fam"]: 1.0}
                if r["multi"]:                       # family weights = share of the single-op gaps at this T
                    w = {}
                    for f, u, E in r["parts"]:
                        sr = [x for x in singles.values() if x["fam"] == f and abs(x["u"] - u) < 1e-6 and x["E"] == E]
                        if sr:
                            gs = sr[0]["gap"][min(sr[0]["gap"], key=lambda x: abs(x - t))]
                            w[f] = w.get(f, 0.0) + max(gs, 1e-6)
                    tot = sum(w.values()) or 1.0
                    w = {f: v / tot for f, v in w.items()}
                pts.append((w, r["gap"][near], D))
    M = fit_map(pts)
    # measured-anchor residuals (12-08: the pooled map cannot make depth 2/24 ~free and 4/24 -25 % at once): per
    # (family, u, category) mean log(measured / mapped ratio) over checkpoints 50M <= T <= tmax_map; interpolated in u
    tmp = dict(families={}, map=M, decay_factor=1.0, sig_in=0.0, sig_doubling=0.0, gamma=(0.0, 0.0), t_fit_max=T_FIT_MAX)
    anchors = {}
    for r in runs:
        if r["multi"] or r["replica"] or r.get("long"):
            continue
        res = []
        for t, D in r["D"].items():
            if 50 <= t <= tmax_map:
                near = min(r["gap"], key=lambda x: abs(x - t))
                g = r["gap"][near]
                pred = []
                for c in CATS:
                    Mc = M[c]
                    Dp = 1 - math.exp(-Mc["a"] * Mc["m"].get(r["fam"], 1.0) * max(g - Mc.get("c0", 0.0), 0) ** Mc["b"])
                    pred.append(max(1 - Dp, 1e-3))
                res.append([math.log(max(1 - D[c], 1e-3)) - math.log(p_) for c, p_ in zip(CATS, pred)])
        if res:
            anchors.setdefault(r["fam"], []).append(dict(u=r["u"], E=r["E"], res=np.mean(res, 0).tolist()))
    for f in anchors:
        anchors[f] = sorted(anchors[f], key=lambda x: x["u"])
    del tmp
    for f in fams:
        fams[f] = sorted(fams[f], key=lambda x: x["u"])
    vocab = {}
    for run, V in (("08B_vocab98k", 98304), ("08B_vocab64k", 65536)):
        rows = {}
        for tag, t in (("0", 0.0), ("12.5M", 12.5), ("50M", 50.0), ("200M", 200.0)):
            e, b = evals(run, tag), evals("08B_ctrl", tag)
            if e and b:
                rows[t] = [b[c] / e[c] if c in LOWER else e[c] / b[c] for c in CATS]
        if rows:
            vocab[V] = rows
    return dict(families=fams, map=M, vocab=vocab, anchors=anchors, decay_factor=float(np.median(decay)) if decay else 1.0, n_runs=len(runs),
                decay_long=decay_long, decay_long_sd=0.08,
                sig_in=SIG_IN, sig_doubling=SIG_DOUBLING, sig_combo=0.05, combo_gap_factor=1.02, t_fit_max=tmax_curve, gamma=(0.1, 0.1),
                note="see q3_heal.py docstring"), runs


# ------------------------------------------------------------------ prediction (used by qmodel3)
class Heal:
    def __init__(self, H, n_mc, rng):
        self.H = H
        self.n = n_mc
        self.eps_curve = {f: rng.standard_normal(n_mc) for f in FAMS}          # systematic per family
        self.eps_ext = rng.standard_normal(n_mc)                               # extrapolation in T (shared)
        self.gamma = rng.normal(*H["gamma"], n_mc)
        self.eps_x = {f: rng.standard_normal(n_mc) for f in FAMS}              # off-grid magnitude
        self.eps_combo = rng.standard_normal(n_mc)
        self.eps_map = {c: rng.standard_normal(n_mc) for c in CATS}

    def curve_params(self, fam, u, E=None):
        P = self.H["families"][fam]
        if fam == "moe" and E:
            same = [p for p in P if p["E"] == E]
            P = same or P
        us = np.array([0.0] + [p["u"] for p in P])
        g0s = np.array([0.0] + [p["g0"] for p in P])
        lts = np.array([p["lt"] for p in P])
        As = np.array([p["a"] for p in P])
        if u <= us[-1]:
            g0 = float(np.interp(u, us, g0s))
            off = min(abs(u - x) for x in us) / max(us[-1], 1e-6)
        else:                                                                 # extrapolate: last segment slope, x1.3
            sl = (g0s[-1] - g0s[-2]) / (us[-1] - us[-2])
            g0 = float(g0s[-1] + 1.3 * sl * (u - us[-1]))
            off = (u - us[-1]) / us[-1] + 0.5
        ui = np.array([p["u"] for p in P])
        lt = float(np.interp(u, ui, lts))
        a = float(np.interp(u, ui, As))
        if fam == "moe" and E and not any(p["E"] == E for p in self.H["families"][fam]):
            off += 0.5
        return g0, lt, a, off

    def gap(self, fam, u, T, N, E=None):
        """[N_MC] val-KL gap after T tokens (incl. the final LR decay of a healing run)."""
        if u <= 0:
            return np.zeros(self.n)
        g0, lt, a, off = self.curve_params(fam, u, E)
        Tm = T / 1e6
        dec = self.H["decay_factor"]
        dl = self.H.get("decay_long")
        if dl and Tm > 200:                       # final LR decay pays more on long schedules (2B run: x0.72 raw;
            f = min(1.0, math.log(Tm / 200) / math.log(dl[0] / 200))     # the control's own decay -> use x0.8 +- 0.08)
            dec = math.exp((1 - f) * math.log(dec) + f * math.log(max(dl[1], 0.8)))
        g = logpow(Tm, g0, lt, a) * (dec if T > 0 else 1.0)
        tfit = 1800.0 if fam == "depth" and abs(u - 2 / 24) < 0.03 and self.H.get("decay_long") else self.H["t_fit_max"]
        ext = max(0.0, math.log2(max(Tm, 1e-9) / tfit)) if T > 0 else 0.0
        sig = math.hypot(self.H["sig_in"], self.H["sig_doubling"] * ext)
        size = (N / 0.75e9) ** (-self.gamma)
        return g * size * np.exp(sig * self.eps_curve[fam] + 0.3 * off * self.eps_x[fam])

    def damage(self, parts, T, N):
        """parts: [(fam, u, E)] -> [N_MC, cats] category damage D_c."""
        gaps = [(f, self.gap(f, u, T, N, E)) for f, u, E in parts if u > 0]
        if not gaps:
            return np.zeros((self.n, len(CATS)))
        tot = sum(g for _, g in gaps)
        if len(gaps) > 1:
            tot = tot * self.H.get("combo_gap_factor", 1.0)
            tot = tot * np.exp(self.H.get("sig_combo", 0.05) * self.eps_combo)   # wave 4: measured/additive 1.02, sd 0.03
        out = np.empty((self.n, len(CATS)))
        resid = np.zeros(len(CATS))
        A = self.H.get("anchors", {})
        for f, u, E in parts:
            if u <= 0 or f not in A:
                continue
            P = [a for a in A[f] if f != "moe" or not E or a["E"] == E] or A[f]
            us = [0.0] + [a["u"] for a in P]
            for j in range(len(CATS)):
                resid[j] += float(np.interp(u, us, [0.0] + [a["res"][j] for a in P]))
        for j, c in enumerate(CATS):
            M = self.H["map"][c]
            m = sum(M["m"].get(f, 1.0) * g for f, g in gaps) / np.maximum(tot, 1e-9)   # gap-weighted family multiplier
            D = 1 - np.exp(-M["a"] * m * np.maximum(tot - M.get("c0", 0.0), 0) ** M["b"])
            D = 1 - (1 - D) * math.exp(resid[j])                                  # measured-anchor correction
            out[:, j] = np.clip(D + M["resid_sd"] * 0.5 * self.eps_map[c], 0, 1)     # half the residual: part is eval noise
        return out


def vocab_ratio(H, V, T, n, rng):
    """[n, cats] category ratio of a vocab trim to V tokens after T healing tokens (measured, 0.8B DoE; the cost is
    tokenization, assumed size independent): log-T interpolation over 0 / 12.5 / 50 / 200M, held beyond 200M
    (V64k does not heal after 50M); V between measured sizes: linear in V; > 98k: interpolated to no cost at 248k."""
    tab = {int(k): {float(t): np.array(v) for t, v in r.items()} for k, r in H.get("vocab", {}).items()}
    if not tab or V >= 248320:
        return np.ones((n, len(CATS)))

    def at(Vk, T):
        r = tab[Vk]
        ts = sorted(r)
        x = math.log1p(min(T, 200e6) / 1e6)
        xs = [math.log1p(t) for t in ts]
        return np.array([np.interp(x, xs, [r[t][j] for t in ts]) for j in range(len(CATS))])
    Vs = sorted(tab)
    if V <= Vs[0]:
        r = at(Vs[0], T)
    elif V >= Vs[-1]:
        w = (V - Vs[-1]) / (248320 - Vs[-1])
        r = (1 - w) * at(Vs[-1], T) + w
    else:
        w = (V - Vs[0]) / (Vs[1] - Vs[0])
        r = (1 - w) * at(Vs[0], T) + w * at(Vs[1], T)
    r = np.minimum(r, 1.0)
    return r[None, :] * np.exp(0.01 * rng.standard_normal((n, len(CATS))))


def load(n_mc, rng):
    p = Q3 / "heal2.json"
    return Heal(json.loads(p.read_text()), n_mc, rng) if p.exists() else None


# ------------------------------------------------------------------ main: fit + out-of-sample check
def main():
    H, runs = fit()
    (Q3 / "heal2.json").write_text(json.dumps(H, indent=1))
    print(f"fitted {H['n_runs']} single-op runs; final-LR-decay factor on the gap {H['decay_factor']:.3f}")
    for f, P in H["families"].items():
        print(f"  {f:7s} " + "  ".join(f"u={p['u']:.3g}: g0 {p['g0']:.3f} tau {math.exp(p['lt']):.2f}M a {p['a']:.2f}" for p in P))
    for c, M in H["map"].items():
        print(f"  map {c:9s} a {M['a']:.2f} b {M['b']:.2f} c0 {M.get('c0', 0):.3f} resid {M['resid_sd']:.3f} m " +
              " ".join(f"{k}:{v:.2f}" for k, v in M["m"].items()))
    # out of sample: everything fitted on <= 50M, predict the 200M category ratios of every single-op run
    H50, _ = fit(tmax_curve=50.2, tmax_map=50.2)
    hz = Heal(H50, 2000, np.random.default_rng(0))
    errs, errs_mean, inband, rows = [], [], 0, []
    for r in runs:
        if 200.0 not in r["D"] or r["replica"]:
            continue
        D = hz.damage(r["parts"], 200e6, 0.75e9)
        pred = 1 - D
        meas = np.array([1 - r["D"][200.0][c] for c in CATS])
        pm = pred.mean(1)
        errs.append(np.abs(pred.mean(0) - meas))
        errs_mean.append(abs(pm.mean() - meas.mean()))
        lo, hi = np.percentile(pm, [10, 90])
        inband += lo - 0.01 <= meas.mean() <= hi + 0.01
        rows.append((r["run"], pm.mean(), lo, hi, meas.mean()))
    print("\nout of sample (fit <= 50M -> predict 200M), mean ratio over categories:")
    print("| run | predicted (p10–p90) | measured |\n|---|---|---|")
    for run, m, lo, hi, me in rows:
        print(f"| {run[4:]} | {m:.3f} ({lo:.3f}–{hi:.3f}) | {me:.3f} |")
    e = np.array(errs)
    print(f"MAE mean ratio {np.mean(errs_mean):.3f}; per category " + " ".join(f"{c} {v:.3f}" for c, v in zip(CATS, e.mean(0)))
          + f"; inside p10-p90: {inband}/{len(rows)}")


if __name__ == "__main__":
    main()
