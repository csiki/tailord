"""Figures + uncertainty analysis for the quality side (healing model v2, qmodel3 search v2) -> data/hwopt/q3/fig/

  heal_fits.png     val-KL gap healing per family: measured runs, in-sample log-power fit, the <= 50M fit with its
                    p10-p90 band extrapolated to 2B tokens, curve-form out-of-sample errors
  damage_map.png    category damage vs val-KL gap (pooled map + family multipliers, residual band)
  calibration.png   predicted vs measured: prior model (50M) / v2 out of sample (fit <= 50M -> 200M), p10-p90 bars;
                    MTP acceptance ratio per retrofit
  uncertainty.png   predictive sd map (op x parent x budget) and variance shares by source
  search_v2.png     qmodel3 v2 search: designs, robust frontiers (v2, prior re-scored), picks, retrofit-vs-intact gain
  + uncertainty.json (numbers behind uncertainty.png)

    PYTHONPATH=archdb/.pylib .venv/bin/python scripts/hwopt/q3_quality_figs.py
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import q3_heal as QH  # noqa: E402

Q3 = HERE.parents[1] / "data/hwopt/q3"
FIG = Q3 / "fig"
# dark theme, validated categorical slots (dataviz reference palette, dark mode)
BG, INK, INK2, GRID = "#1a1a19", "#f0efec", "#c3c2b7", "#383835"
S = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
FAMC = dict(depth=S[0], ffn=S[1], dmodel=S[2], gdn=S[3], moe=S[4])
PARC = {"0.8B": S[0], "2B": S[1], "4B": S[2], "9B": S[3]}
CATS = QH.CATS
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": INK2, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9.5,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def fam_label(r):
    return f"{r['fam']} u={r['u']:g}" + (f" E{r['E']}" if r.get("E") else "")


# ------------------------------------------------------------------ 1. healing fits
def fig_heal(H, H50, runs):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))
    hz = QH.Heal(H50, 1500, np.random.default_rng(0))
    Ts = np.geomspace(1e6, 2e9, 80)
    for ax, fam in zip(axs.flat, QH.FAMS):
        rs = [r for r in runs if r["fam"] == fam and not r["replica"]]
        for i, r in enumerate(sorted(rs, key=lambda r: r["u"])):
            col = [S[0], S[1], S[2]][i % 3] if fam != "moe" else [S[4], S[6]][i % 2]
            t = np.array([x for x in sorted(r["gap"]) if x > 0])
            g = np.array([r["gap"][x] for x in t])
            ax.plot(t * 1e6, g, "o", ms=3.2, color=col, alpha=0.85, zorder=3)
            c = r["curve"]
            ax.plot(Ts, QH.logpow(Ts / 1e6, c["g0"], c["lt"], c["a"]), "-", color=col, lw=1.6, label=f"u={r['u']:g} fit (all)")
            G = np.array([hz.gap(fam, r["u"], T, 0.75e9, r["E"]) for T in Ts])        # [T, MC]: <= 50M fit, extrapolated
            lo, mid, hi = np.percentile(G, [10, 50, 90], axis=1)
            ax.fill_between(Ts, lo, hi, color=col, alpha=0.13, lw=0)
            ax.plot(Ts, mid, "--", color=col, lw=1.1, alpha=0.9)
            ax.annotate(f"u={r['u']:g}", (Ts[-1], QH.logpow(Ts[-1] / 1e6, c["g0"], c["lt"], c["a"])), color=INK2, fontsize=8,
                        xytext=(3, 0), textcoords="offset points", va="center")
        ax.axvspan(50e6, 2e9, color=INK2, alpha=0.04, lw=0)
        ax.axvline(200e6, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{fam}: val-KL gap to the dense control")
        ax.set_xlabel("healing tokens")
        ax.set_ylabel("KL gap (nats/token)")
        ax.set_xlim(1e6, 4e9)
    ax = axs.flat[5]
    forms = ["power law", "power + floor", "log-power (used)"]
    bias = [-18, 14, -5]
    rms = [0.25, 0.16, 0.12]
    x = np.arange(3)
    ax.bar(x - 0.2, rms, 0.36, color=S[0], label="rms log error")
    ax.bar(x + 0.2, np.abs(bias) / 100, 0.36, color=S[1], label="|bias|")
    for i in range(3):
        ax.text(i - 0.2, rms[i] + 0.006, f"{rms[i]:.2f}", ha="center", color=INK, fontsize=8.5)
        ax.text(i + 0.2, abs(bias[i]) / 100 + 0.006, f"{bias[i]:+d} %", ha="center", color=INK, fontsize=8.5)
    ax.set_xticks(x, forms)
    ax.set_title("curve form, out of sample\n(fit ≤ 88M → predict 175M, 11 runs)")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.suptitle("Healing curves (0.8B, wave 1): dots measured · solid = log-power fit on all ≤175M points · dashed + band = "
                 "fit on ≤50M only, median and p10–p90, extrapolated (grey zone)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "heal_fits.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 2. damage map
def fig_map(H, runs):
    fig, axs = plt.subplots(1, 5, figsize=(17, 3.9))
    g = np.geomspace(0.003, 8, 200)
    for ax, c in zip(axs, CATS):
        M = H["map"][c]
        for fam in QH.FAMS:
            pts = [(min(r["gap"], key=lambda x: abs(x - t)), D[c]) for r in runs if r["fam"] == fam for t, D in r["D"].items()]
            gg = [r_gap for r_gap, _ in pts]
            rr = [r for r in runs if r["fam"] == fam]
            xs = [rr_["gap"][min(rr_["gap"], key=lambda x: abs(x - t))] for rr_ in rr for t in rr_["D"]]
            ys = [D[c] for rr_ in rr for D in rr_["D"].values()]
            ax.plot(xs, ys, "o", ms=4, color=FAMC[fam], alpha=0.85, mec=BG, mew=0.6, label=fam)
            curve = 1 - np.exp(-M["a"] * M["m"].get(fam, 1.0) * g ** M["b"])
            ax.plot(g, curve, "-", color=FAMC[fam], lw=1.3, alpha=0.9)
            del gg
        base = 1 - np.exp(-M["a"] * g ** M["b"])
        ax.fill_between(g, base - M["resid_sd"], base + M["resid_sd"], color=INK2, alpha=0.08, lw=0)
        ax.set_xscale("log")
        ax.set_ylim(-0.15, 1.0)
        ax.set_title(f"{c}  (residual sd {M['resid_sd']:.3f})")
        ax.set_xlabel("val-KL gap")
        if c == CATS[0]:
            ax.set_ylabel("category damage 1 − ratio")
            ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Gap → category damage: D = 1 − exp(−a·m_family·gap^b), pooled over families (lines per family multiplier; "
                 "grey band = ±1 residual sd). Points: every single-op run at 0 / 12.5 / 50 / 200M.", fontsize=10.5, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "damage_map.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 3. calibration
def prior_vs_measured():
    os.environ["Q3_PRIOR"] = "1"
    import qmodel3 as Q
    C = Q.Calib(np.random.default_rng(0))
    del os.environ["Q3_PRIOR"]
    P = json.loads((Q3 / "pass1.json").read_text())
    meas = {r["run"][4:]: r["mean"] for r in P["rows"]}
    base = dict(depth=0.0, ffn=1.0, dmodel=1.0, gdn=1.0, moe=(0, 0), vocab=248320, loop=(1, 0.0), k=1)
    des = dict(drop10=dict(depth=.1), drop25=dict(depth=.25), drop40=dict(depth=.4), ffn75=dict(ffn=.75), ffn50=dict(ffn=.5),
               dm875=dict(dmodel=.875), dm75=dict(dmodel=.75), gdn75=dict(gdn=.75), gdn50=dict(gdn=.5), moe8k2=dict(moe=(8, 2)),
               moe8k4=dict(moe=(8, 4)))
    out = []
    for k, o in des.items():
        q = (Q.quality(C, "0.8B", dict(base, **o), 50e6) / Q.quality(C, "0.8B", base, 50e6)).mean(1)
        out.append((k, float(q.mean()), *np.percentile(q, [10, 90]), meas[k]["50M"]))
    return out


def v2_oos(H50, runs):
    hz = QH.Heal(H50, 2000, np.random.default_rng(0))
    out = []
    for r in runs:
        if r["replica"] or 200.0 not in r["D"]:
            continue
        pm = (1 - hz.damage([(r["fam"], r["u"], r["E"])], 200e6, 0.75e9)).mean(1)
        out.append((r["run"][4:], float(pm.mean()), *np.percentile(pm, [10, 90]), 1 - float(np.mean(list(r["D"][200.0].values()))),
                    r["fam"]))
    return out


def fig_calib(H50, runs):
    pv = prior_vs_measured()
    vv = v2_oos(H50, runs)
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    famof = {r["run"][4:]: r["fam"] for r in runs}
    for ax, data, title in ((axs[0], pv, "prior model (before the DoE): predicted vs measured @ 50M"),
                            (axs[1], vv, "healing model v2, OUT OF SAMPLE: fit on ≤ 50M → predict 200M")):
        errs, cov = [], 0
        for row in data:
            name, m, lo, hi, me = row[:5]
            fam = famof.get(name, "depth")
            ok = lo - 0.01 <= me <= hi + 0.01
            cov += ok
            errs.append(abs(m - me))
            ax.errorbar(me, m, yerr=[[m - lo], [hi - m]], fmt="o", ms=6, color=FAMC[fam], ecolor=FAMC[fam], elinewidth=1.4,
                        capsize=0, mec=BG, mew=0.8, alpha=0.95 if ok else 0.6)
            ax.annotate(name, (me, m), xytext=(5, -3), textcoords="offset points", fontsize=7.5, color=INK2)
        ax.plot([0.3, 1.02], [0.3, 1.02], color=INK2, lw=0.9, ls="--")
        ax.set_xlim(0.38, 1.02)
        ax.set_ylim(0.38, 1.02)
        ax.set_xlabel("measured mean category ratio vs dense control")
        ax.set_ylabel("predicted (median, p10–p90 bar)")
        ax.set_title(title)
        ax.text(0.40, 0.97, f"MAE {np.mean(errs):.3f}\ninside p10–p90: {cov}/{len(data)}", va="top", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc=GRID, ec="none"))
    for fam in QH.FAMS:
        axs[0].plot([], [], "o", color=FAMC[fam], label=fam)
    axs[0].legend(loc="lower right")
    # acceptance
    ax = axs[2]
    import glob
    p1 = {Path(f).parts[-3][4:]: json.loads(Path(f).read_text())["p1_trained"]["mean"]
          for f in glob.glob(str(Q3 / "runs/08B_*/ckpt_200M/mtp.json"))}
    base = p1["ctrl"]
    order = [k for k in ("drop10", "drop25", "drop40", "ffn75", "ffn50", "dm875", "dm75", "gdn75", "gdn50", "moe8k4", "moe8k2",
                         "loopK2s33", "loopK2s50", "loopK3s33", "vocab98k") if k in p1]
    vals = [p1[k] / base for k in order]
    cols = [FAMC.get({"drop": "depth", "ffn": "ffn", "dm": "dmodel", "gdn": "gdn", "moe": "moe"}.get(
        next((p for p in ("drop", "ffn", "dm", "gdn", "moe") if k.startswith(p)), ""), ""), S[6]) for k in order]
    y = np.arange(len(order))
    ax.barh(y, [v - 0.9 for v in vals], left=0.9, color=cols, height=0.62)
    ax.axvline(1.0, color=INK2, lw=0.9, ls="--")
    rep = abs(p1.get("ctrl_seed7", base) - base) / base
    ax.axvspan(1 - 2 * max(rep, 0.002), 1 + 2 * max(rep, 0.002), color=INK2, alpha=0.12, lw=0)
    for yi, v in zip(y, vals):
        ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0.9, 1.02)
    ax.set_title(f"MTP draft acceptance vs control (p1 ratio; control p1 {base:.3f})")
    ax.set_xlabel("p1(retrofit) / p1(control)  ·  grey = ±2× replica spread")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=130)
    plt.close(fig)
    return pv, vv


# ------------------------------------------------------------------ 4. uncertainty map + sources
DESIGNS = [("drop .1", [("depth", 0.10, None)]), ("drop .25", [("depth", 0.25, None)]), ("drop .4", [("depth", 0.40, None)]),
           ("ffn .75", [("ffn", 0.25, None)]), ("ffn .5", [("ffn", 0.5, None)]), ("dm .875", [("dmodel", 0.125, None)]),
           ("gdn .75", [("gdn", 0.25, None)]), ("gdn .5", [("gdn", 0.5, None)]), ("moe 8k4", [("moe", 0.5, 8)]),
           ("moe 16k2", [("moe", 0.875, 16)]), ("drop.1+gdn.5", [("depth", 0.1, None), ("gdn", 0.5, None)]),
           ("drop.1+ffn.75+dm.875+gdn.5", [("depth", 0.1, None), ("ffn", 0.25, None), ("dmodel", 0.125, None), ("gdn", 0.5, None)])]
PARN = {"0.8B": 0.75e9, "2B": 1.88e9, "4B": 4.21e9, "9B": 9.0e9}
BUD = [0, 50e6, 200e6, 1e9, 10e9]
SOURCES = ["curve fit (in range)", "T extrapolation", "size transfer", "off-grid magnitude / MoE shape", "combo interaction",
           "gap→category map"]


def heal_only(H, src, n=3000):
    """Heal with only one uncertainty source active (others at their central value)."""
    H = json.loads(json.dumps(H))
    if src != "curve fit (in range)":
        H["sig_in"] = 0.0
    if src != "T extrapolation":
        H["sig_doubling"] = 0.0
    if src != "size transfer":
        H["gamma"] = (H["gamma"][0], 0.0)
    hz = QH.Heal(H, n, np.random.default_rng(1))
    z = np.zeros(n)
    if src != "off-grid magnitude / MoE shape":
        hz.eps_x = {f: z for f in QH.FAMS}
    if src != "combo interaction":
        hz.eps_combo = z
    if src != "gap→category map":
        hz.eps_map = {c: z for c in CATS}
    return hz


def sd_of(hz, parts, T, N):
    return float((1 - hz.damage(parts, T, N)).mean(1).std())


def mean_of(hz, parts, T, N):
    return float((1 - hz.damage(parts, T, N)).mean(1).mean())


def uncertainty(H):
    full = QH.Heal(H, 3000, np.random.default_rng(1))
    only = {s: heal_only(H, s) for s in SOURCES}
    res = dict(total={}, share={}, mean={})
    for name, parts in DESIGNS:
        for par, N in PARN.items():
            for T in BUD:
                k = f"{name}|{par}|{T:g}"
                res["total"][k] = sd_of(full, parts, T, N)
                res["mean"][k] = mean_of(full, parts, T, N)
                v = {s: sd_of(only[s], parts, T, N) ** 2 for s in SOURCES}
                tot = sum(v.values()) or 1e-12
                res["share"][k] = {s: v[s] / tot for s in SOURCES}
    return res


def fig_unc(U):
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.42, wspace=0.28)
    names = [n for n, _ in DESIGNS]
    for j, T in enumerate((200e6, 1e9, 10e9)):
        ax = fig.add_subplot(gs[0, j])
        M = np.array([[U["total"][f"{n}|{p}|{T:g}"] * 100 for p in PARN] for n in names])
        from matplotlib.colors import LinearSegmentedColormap
        cm = LinearSegmentedColormap.from_list("seq_dark", ["#202a36", "#184f95", "#2a78d6", "#86b6ef", "#cde2fb"])
        im = ax.imshow(M, cmap=cm, vmin=0, vmax=14, aspect="auto")
        for i in range(len(names)):
            for k in range(len(PARN)):
                mu = U["mean"][f"{names[i]}|{list(PARN)[k]}|{T:g}"]
                ax.text(k, i, f"{M[i, k]:.1f}\n({mu:.2f})", ha="center", va="center", fontsize=6.8,
                        color="#0b0b0b" if M[i, k] > 9.5 else INK)
        ax.set_xticks(range(len(PARN)), list(PARN))
        ax.set_yticks(range(len(names)), names if j == 0 else [""] * len(names))
        ax.grid(False)
        ax.set_title(f"predictive sd (% of parent quality) @ {T:.0e} tokens\n(cell: sd, (mean ratio))")
    cb = fig.colorbar(im, ax=fig.axes[:3], fraction=0.015, pad=0.01)
    cb.set_label("sd of mean category ratio × 100", color=INK2)
    # variance shares
    ax = fig.add_subplot(gs[1, :2])
    cases = [("drop .1", "4B"), ("gdn .5", "4B"), ("drop.1+gdn.5", "4B"), ("moe 8k4", "2B"), ("drop .25", "9B"),
             ("drop.1+ffn.75+dm.875+gdn.5", "4B")]
    labels, rows = [], []
    for n, p in cases:
        for T in (200e6, 1e9, 10e9):
            labels.append(f"{n} · {p} · {T:.0e}")
            rows.append([U["share"][f"{n}|{p}|{T:g}"][s] for s in SOURCES])
    rows = np.array(rows)
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for si, s in enumerate(SOURCES):
        ax.barh(y, rows[:, si], left=left, color=S[si], height=0.72, label=s, edgecolor=BG, linewidth=1.2)
        left += rows[:, si]
    ax.set_yticks(y, labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of predictive variance (one source at a time, normalised)")
    ax.set_title("where the uncertainty comes from")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.07), fontsize=8)
    ax.grid(axis="y", visible=False)
    # sd vs T
    ax = fig.add_subplot(gs[1, 2])
    for i, (n, p) in enumerate([("drop .1", "4B"), ("gdn .75", "2B"), ("drop.1+gdn.5", "4B"), ("moe 8k4", "2B"), ("drop .25", "0.8B")]):
        sds = [U["total"][f"{n}|{p}|{T:g}"] * 100 for T in BUD[1:]]
        ax.plot(BUD[1:], sds, "o-", color=S[i], ms=5, label=f"{n} · {p}")
    ax.set_xscale("log")
    ax.set_xlabel("healing budget (tokens)")
    ax.set_ylabel("predictive sd (% of parent)")
    ax.axvspan(200e6, 1.2e10, color=INK2, alpha=0.05, lw=0)
    ax.text(260e6, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] else 1, "beyond measured T", fontsize=8, color=INK2)
    ax.set_title("uncertainty grows with budget and parent size")
    ax.legend(fontsize=8)
    fig.suptitle("Quality-model uncertainty (healing model v2, Monte Carlo): predicted ratio vs the intact parent",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "uncertainty.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 5. search v2 dashboard
def intact_mask(A):
    return ((A.op_depth == 0) & (A.op_ffn == 1) & (A.op_dmodel == 1) & (A.op_gdn == 1) & (A.op_moe.astype(str) == "(0, 0)")
            & (A.op_loop.astype(str) == "(1, 0.0)"))


def frontier(A, T, z=1.0, grid=None):
    lcb = A[f"q_{T}"] - z * A[f"qsd_{T}"]
    out = []
    for s in grid:
        ok = A.tok_s_p10 >= s
        if not ok.any():
            out.append(None)
            continue
        i = lcb[ok].idxmax()
        out.append(i)
    return out


def fig_search():
    A = pd.read_parquet(Q3 / "archive_v2.parquet")
    Ap = pd.read_parquet(Q3 / "archive_prior.parquet")
    picks = json.loads((Q3 / "picks_v2.json").read_text())
    im = intact_mask(A)
    grid = np.geomspace(150, 1400, 90)
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.22)
    for j, T in enumerate(("2e+08", "1e+09", "1e+10")):
        ax = fig.add_subplot(gs[0, j])
        for par, col in PARC.items():
            m = (A.parent == par)
            ax.scatter(A.tok_s_p10[m & ~im], A[f"q_{T}"][m & ~im], s=3, color=col, alpha=0.10, lw=0, rasterized=True)
            ax.scatter(A.tok_s_p10[m & im], A[f"q_{T}"][m & im], s=26, color=col, marker="*", alpha=0.9, lw=0,
                       label=f"{par} intact (+vocab/k)" if j == 0 else None)
        fi = frontier(A, T, 1.0, grid)
        xs = [g for g, i in zip(grid, fi) if i is not None]
        q = np.array([A.loc[i, f"q_{T}"] for i in fi if i is not None])
        sd = np.array([A.loc[i, f"qsd_{T}"] for i in fi if i is not None])
        ax.step(xs, q, where="post", color=INK, lw=1.8, label="v2 robust frontier (q, z = 1 pick)" if j == 0 else None)
        ax.fill_between(xs, q - sd, q + sd, step="post", color=INK, alpha=0.12, lw=0)
        # prior frontier picks, re-scored under v2
        key = ["parent", "op_depth", "op_ffn", "op_dmodel", "op_gdn", "op_vocab", "op_loop", "op_moe", "op_k"]
        kv = A[key].astype(str).agg("|".join, axis=1)
        idx = dict(zip(kv, A.index))
        fp = frontier(Ap, T, 1.0, grid)
        qp, qpv = [], []
        for i in fp:
            if i is None:
                qp.append(np.nan)
                qpv.append(np.nan)
                continue
            k = "|".join(str(Ap.loc[i, c]) for c in key)
            qp.append(Ap.loc[i, f"q_{T}"])
            qpv.append(A.loc[idx[k], f"q_{T}"] if k in idx else np.nan)
        ax.step(grid, qp, where="post", color=S[7], lw=1.2, ls="--", label="prior frontier: promised" if j == 0 else None)
        ax.step(grid, qpv, where="post", color=S[7], lw=1.6, label="prior frontier: re-scored by v2" if j == 0 else None)
        for s in (194, 393, 600, 800):
            p = picks.get(f"T{T}|z1|{s}")
            if p:
                ax.plot(p["tok_s_p10"], p[f"q_{T}"], "o", ms=8, mfc="none", mec=INK, mew=1.5)
            ax.axvline(s, color=GRID, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(150, 1500)
        ax.set_ylim(15, 50)
        ax.set_xlabel("tok/s p10 (robust speed, 3090 Ti)")
        ax.set_ylabel("predicted quality q")
        ax.set_title(f"healing budget {float(T):.0e} tokens")
    fig.axes[0].legend(loc="lower left", fontsize=7.6)
    # gain of best retrofit over best intact per speed target
    ax = fig.add_subplot(gs[1, :2])
    for j, T in enumerate(("0", "2e+08", "1e+09", "1e+10")):
        g, lo, hi = [], [], []
        for s in grid:
            ok = A.tok_s_p10 >= s
            I, R = A[ok & im], A[ok & ~im]
            if I.empty or R.empty:
                g.append(np.nan)
                lo.append(np.nan)
                hi.append(np.nan)
                continue
            bi = I.loc[(I[f"q_{T}"] - I[f"qsd_{T}"]).idxmax()]
            br = R.loc[(R[f"q_{T}"] - R[f"qsd_{T}"]).idxmax()]
            d = br[f"q_{T}"] - bi[f"q_{T}"]
            s_ = math.hypot(br[f"qsd_{T}"], bi[f"qsd_{T}"])
            g.append(d)
            lo.append(d - s_)
            hi.append(d + s_)
        ax.plot(grid, g, color=S[j], lw=1.8, label=f"budget {float(T):.0e}" if T != "0" else "zero-shot")
        ax.fill_between(grid, lo, hi, color=S[j], alpha=0.12, lw=0)
    ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("speed target: tok/s p10 ≥")
    tk = [150, 200, 300, 400, 500, 600, 800, 1000, 1400]
    ax.set_xticks(tk, [str(t) for t in tk])
    ax.minorticks_off()
    ax.set_ylabel("best retrofit − best intact (q, ±1 sd)")
    ax.set_title("where retrofits pay: gain over the best intact parent meeting the same speed (z = 1 picks)")
    ax.legend(fontsize=8.5, loc="upper left")
    for x, lab in ((320, "4B"), (664, "2B k1"), (862, "2B k2"), (1231, "0.8B")):
        ax.axvline(x, color=GRID, lw=0.8, ls=":")
        ax.text(x, ax.get_ylim()[1] * 0.9, f" {lab}", fontsize=8, color=INK2)
    # pick table
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = []
    for T in ("2e+08", "1e+09", "1e+10"):
        for s in (194, 393, 600, 800):
            p = picks.get(f"T{T}|z1|{s}")
            if not p:
                continue
            ops = [f"d{p['op_depth']:g}" if p["op_depth"] else "", f"f{p['op_ffn']:g}" if p["op_ffn"] < 1 else "",
                   f"g{p['op_gdn']:g}" if p["op_gdn"] < 1 else "", f"V{int(p['op_vocab']) // 1024}k" if p["op_vocab"] < 248320 else "",
                   f"k{int(p['op_k'])}"]
            rows.append([f"{float(T):.0e}", f"≥{s}", p["parent"] + " " + " ".join(o for o in ops if o),
                         f"{p[f'q_{T}']:.1f}±{p[f'qsd_{T}']:.1f}", f"{p['tok_s_p10']:.0f}"])
    tb = ax.table(cellText=rows, colLabels=["budget", "tok/s", "v2 pick", "q", "p10"], loc="upper center", cellLoc="left")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.25)
    for (r, c), cell in tb.get_celld().items():
        cell.set_facecolor(BG if r else GRID)
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(INK)
    ax.set_title("v2 picks (z = 1)")
    fig.suptitle("qmodel3 search v2 (measured healing model + MTP acceptance): 75.6k feasible designs · stars = intact parents · "
                 "circles = picks", x=0.01, ha="left", fontsize=11)
    fig.savefig(FIG / "search_v2.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    H, runs = QH.fit()
    H50, _ = QH.fit(tmax_curve=50.2, tmax_map=50.2)
    fig_heal(H, H50, runs)
    print("heal_fits.png")
    fig_map(H, runs)
    print("damage_map.png")
    pv, vv = fig_calib(H50, runs)
    print("calibration.png")
    U = uncertainty(H)
    (Q3 / "uncertainty_quality.json").write_text(json.dumps(U, indent=1))
    fig_unc(U)
    print("uncertainty.png")
    fig_search()
    print("search_v2.png")


if __name__ == "__main__":
    main()
