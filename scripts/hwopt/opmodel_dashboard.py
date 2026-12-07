"""One-image summary of the latest op-level search (stack `current`, 2026-11-17 22:57) + model accuracy.

PYTHONPATH=archdb/.pylib:scripts/hwopt .venv/bin/python scripts/hwopt/opmodel_dashboard.py [out.png]
"""
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec

import opmodel as om

ROOT = Path(__file__).resolve().parents[2]
RUN = "v3" if "--run=v3" in sys.argv or "v3" in sys.argv[1:2] else "current"
args = [a for a in sys.argv[1:] if not a.startswith("--run") and a != "v3"]
OUT = Path(args[0]) if args else ROOT / f"data/hwopt/opmodel/dashboard_{RUN}_dark.png"
# v3 = 2026-11-21 search: stack v2 (kernel-level runtime model, every RUNTIME_GAPS.md gap closed), per-loop KV, greedy
CFG = dict(current=dict(stack="current", archive="archive_current.parquet", log=ROOT / "logs/hwopt/opmodel4_current.log",
                        picks="picks_current.json", n_eval=478942, date="2026-11-17 22:57"),
           v3=dict(stack="v2", archive="archive_v2_v3.parquet", log=ROOT / "data/hwopt/opmodel/search_v3.log",
                   picks="picks_v2_v3.json", n_eval=None, date="2026-11-21 (15 min)"))[RUN]

# ---------------------------------------------------------------- palette (reference instance, light)
SURF, INK, INK2, MUTED, GRID = "#161615", "#f0efec", "#c3c2b7", "#8d8c85", "#2c2c2a"
S1, S2, S3, S4, S7 = "#3987e5", "#d95926", "#199e70", "#c98500", "#9085e9"
SEQ = ["#1c5cab", "#2a78d6", "#5598e7", "#b7d3f6"]
NEG, POS = "#e66767", "#3987e5"
fam = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": fam, "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "legend.frameon": False, "legend.labelcolor": INK2, "text.color": INK, "legend.fontsize": 8.5, "xtick.major.size": 0, "ytick.major.size": 0,
})

# ---------------------------------------------------------------- data
A = pd.read_parquet(ROOT / "data/hwopt/opmodel" / CFG["archive"])          # insertion order = search order
_loglines = open(CFG["log"]).read().splitlines()
log = [json.loads(l) for l in _loglines if l.startswith("{")]
picks = json.loads((ROOT / "data/hwopt/opmodel" / CFG["picks"]).read_text())
cal = json.loads((ROOT / "data/hwopt/opmodel/calibration.json").read_text())
N_INIT = 20001
SPEEDS = [194, 393, 600, 800]
SPC = dict(zip(SPEEDS, [S1, S2, S3, S7]))
Q0 = om.Q_PARENT
parent = om.evaluate(om.PARENT, CFG["stack"])
n_eval, gens, secs = log[-1]["evaluated"], log[-1]["gen"], log[-1]["t"]
n_eval = CFG["n_eval"] or int(next(re.search(r"(\d+) designs, front", l).group(1) for l in _loglines if "designs, front" in l))
if RUN == "v3":
    secs = 15 * 60


def front_of(df):
    d2 = df.sort_values(["tok_s", "q"], ascending=False)
    keep = d2.q.values > np.maximum.accumulate(np.r_[-1e9, d2.q.values[:-1]])
    return d2[keep].sort_values("tok_s")


# runtime model vs measured steps (in-sample: 2 params fitted on these 6 points)
Dz = om.Design
cpts = {"0.8B": (Dz(d=1024, L=24, nq=8, nkv=2, nv=16, dff=3584, k=0), 1.2386),
        "2B": (Dz(d=2048, L=24, nq=8, nkv=2, nv=16, dff=6144, k=0), 2.4221),
        "4B": (Dz(k=0), 5.1618), "4B MTP-3": (Dz(k=3), 6.5559)}
for n, r in json.loads((ROOT / "data/hwopt/opmodel/calibration_points.json").read_text()).items():
    cpts[{"opbest-plain": "op-best", "opbest-k3": "op-best MTP-3"}[n]] = (Dz(**r["design"]), r["ms"])
if RUN == "current":
    sim = [(n, ms, om.cycle(d, "current", cal)["cycle_us"] / 1e3) for n, (d, ms) in cpts.items()]
else:   # v2 model: Qwen3.5-4B captures + the four v3 picks measured on the 3090 Ti (grouped harness, as-run conditions)
    import rtmodel as _rt
    sim = [(n, ms, _rt.cycle_v2(d)["cycle_us"] / 1e3) for n, (d, ms) in cpts.items() if n.startswith("4B")]
    for s_, v in json.loads((ROOT / "data/hwopt/rt/v3_picks_measured.json").read_text()).items():
        sim.append((f"pick ≥{s_}", v["meas_ms"], v["matched_ms"]))
    _E = pd.read_parquet(ROOT / "data/hwopt/rt/eval.parquet")
    _H = _E[_E.split == "holdout"]
    HELD = float(((_H.M5 / _H.meas - 1).abs()).mean() * 100), int(len(_H)), int(_H.tag.str.replace("_32k", "").nunique())

# capability predictor on the pilot variants: predicted Δ pooled MMLU-Pro (M24) vs measured mean gate ratio
pred = {}
for l in open(ROOT / "data/hwopt/e1_predictor_v2.txt"):
    f = l.split()
    pred[f[0]] = float(f[3])
p0 = pred.pop("Qwen/Qwen3.5-4B-Base")
rep = (ROOT / "data/hwopt/REPORT.md").read_text()
meas_zs, meas_h = {}, {}
for l in rep.splitlines():
    m = re.match(r"\| (4b_[^ ]+) \| \d+ \| [^|]+ \| ([^|]+) \| ([^|]+) \|", l)
    if m:
        zs = [float(x) for x in m.group(2).split("/")]
        meas_zs[m.group(1)] = np.mean(zs) - 1
        if m.group(3).strip() != "-":
            meas_h[m.group(1)] = np.mean([float(x) for x in m.group(3).split("/")]) - 1


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


vz = sorted(meas_zs)
rho_zs = spearman([pred[v] - p0 for v in vz], [meas_zs[v] for v in vz])
vh = sorted(meas_h)
rho_h = spearman([pred[v] - p0 for v in vh], [meas_h[v] for v in vh])


# quality decomposition of a pick (IPM terms, points over Qwen3.5-4B)
def decompose(r):
    D = om.Design(**{f: (bool(r[f]) if f == "tied" else int(r[f])) for f in om.Design.__dataclass_fields__})
    n0 = om.PARENT.n_nonemb() + 0.5 * om.PARENT.n_emb()
    dense = D.n_att * D.p_att() + D.n_gdn * D.p_gdn() + 0.5 * D.n_emb()
    ft, fa = (D.L - D.mem) * D.ffn_total(), (D.L - D.mem) * D.ffn_active()
    n_know = dense + (ft / 1.3 if D.E else ft) + D.mem * D.p_mem() / 1.3
    n = dense + (math.sqrt(fa * ft) if D.E else ft)
    q = om.ipm(D)
    lnK, lnP = math.log(min(D.K, 4)), math.log(D.P)
    loopx = 1 + 0.1 * math.log(D.K / 4) if D.K > 4 else 1.0
    lR, lK = math.log10((1 + 0.972 * lnK) * loopx), math.log10((1 + 0.324 * lnK) * loopx)
    pR, pK = math.log10(1 + 0.39 * lnP), math.log10(1 + 0.33 * lnP)
    dep = math.log10(q["m_depth"])
    wk, wr, wi = om.W_K * om.SLOPE_K, om.W_R * om.SLOPE_R, om.W_I * om.SLOPE_I
    base = math.log10(n / n0)
    parts = {
        "dense params": (wk + wr + wi) * base,
        "memory/MoE storage": wk * math.log10(n_know / n),
        "depth (d/L)": (wr + 0.5 * wi) * dep,
        "loops (K)": wk * lK + (wr + 0.5 * wi) * lR,
        "streams (P)": wk * pK + (wr + 0.5 * wi) * pR,
    }
    return parts, q["q"]


# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(20, 15.6))
gs = GridSpec(4, 6, figure=fig, height_ratios=[0.36, 1.25, 1, 1], hspace=0.78, wspace=0.8,
              left=0.06, right=0.975, top=0.905, bottom=0.075)
_rtname = ("calibrated op-level roofline model" if RUN == "current" else
           "kernel-level model v2 (held-out 3.6 %, loops/streams 6 %, measured MTP acceptance)")
fig.text(0.06, 0.962, f"Op-level co-design search · RTX 3090 Ti · today's kernels (stack “{CFG['stack']}”)", fontsize=19,
         weight="semibold", color=INK)
fig.text(0.06, 0.937, f"Latest run {CFG['date']} · evolutionary Pareto search over 21 architecture genes · runtime = "
         f"{_rtname} · quality = M24 predictor + literature priors (IPM) · nothing trained",
         fontsize=10.5, color=INK2)

# KPI tiles
best393 = picks["393"]
kpis = [
    (f"{n_eval:,}", "designs evaluated", f"{len(A):,} fit in 22 GB VRAM"),
    (f"{gens}", "generations", f"{secs / 60:.0f} min wall · 4k children/gen"),
    (f"{len(front_of(A)):,}", "Pareto-front designs", "tok/s vs predicted quality"),
    (f"{best393['q']:.1f}", "pred. quality @ ≥393 tok/s", f"Qwen3.5-4B today: {Q0:.1f}  (+{best393['q'] - Q0:.1f})"),
    ((f"±{np.median([abs(p / m - 1) for _, m, p in sim]) * 100:.1f}%", "runtime model, median |err|",
      f"max {max(abs(p / m - 1) for _, m, p in sim) * 100:.1f}% on 6 measured steps") if RUN == "current" else
     (f"{HELD[0]:.1f}%", "runtime model, held-out MAPE", f"{HELD[2]} unseen designs, {HELD[1]} steps · picks ±2–19 %")),
    ("6.9 pts", "capability predictor MAE", "held-out archdb splits (0–100 scale)"),
]
for i, (big, lab, sub) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#222221", edgecolor="none", clip_on=False))
    ax.text(0.07, 0.62, big, fontsize=21, weight="semibold", color=INK, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.30, lab, fontsize=9.5, color=INK, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.11, sub, fontsize=8.3, color=MUTED, transform=ax.transAxes, va="center")

# A: Pareto front evolution
ax = fig.add_subplot(gs[1, 0:3])
sub = A[(A.tok_s > 20) & (A.tok_s < 4000)]
ax.hexbin(sub.tok_s, sub.q, gridsize=(90, 45), xscale="log", bins="log", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "g", ["#1f1f1e", "#4b4a46"]), mincnt=1, linewidths=0, zorder=1)
snaps = [(N_INIT, "random init (20k)"), (60_000, "60k"), (150_000, "150k"), (len(A), f"final ({len(A) / 1e3:.0f}k)")]
for (n, lab), c in zip(snaps, SEQ):
    f = front_of(A.iloc[:n])
    f = f[(f.tok_s > 20) & (f.tok_s < 4000)]
    ax.step(f.tok_s, f.q, where="post", color=c, lw=2.2 if n == len(A) else 1.6, label=f"front after {lab}", zorder=3)
ax.scatter([parent["tok_s"]], [Q0], s=90, color=INK, zorder=6, edgecolor=SURF, linewidth=2)
ax.annotate(f"Qwen3.5-4B today\n(model: {parent['tok_s']:.0f} tok/s, measured 393)", (parent["tok_s"], Q0), xytext=(14, -26),
            textcoords="offset points", fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
for s in SPEEDS:
    r = picks[str(s)]
    ax.scatter([r["tok_s"]], [r["q"]], s=70, color=SPC[s], zorder=7, edgecolor=SURF, linewidth=2)
    ax.annotate(f"{r['q']:.1f} @ {r['tok_s']:.0f}", (r["tok_s"], r["q"]), xytext=(6, 7), textcoords="offset points",
                fontsize=8.5, color=INK, weight="semibold")
ax.set_xscale("log")
ax.set_xlim(20, 4000)
ax.set_ylim(30, 72)
ax.set_xticks([25, 50, 100, 200, 400, 800, 1600, 3200])
ax.set_xticklabels([25, 50, 100, 200, 400, 800, 1600, 3200])
ax.set_xlabel("decode speed, tok/s (runtime model, batch 1, ctx 4k)")
ax.set_ylabel("predicted quality (mean of 8 targets)")
ax.set_title("A · How the Pareto front moved during the search")
ax.legend(loc="lower left", ncol=2)
ax.text(0.99, 0.97, f"grey density = all {len(A) / 1e3:.0f}k feasible designs", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)

# B: convergence
ax = fig.add_subplot(gs[1, 3:6])
x = np.arange(1, len(A) + 1)
for s in SPEEDS:
    y = np.maximum.accumulate(np.where(A.tok_s.values >= s, A.q.values, -np.inf))
    ok = np.isfinite(y)
    ax.plot(x[ok], y[ok], color=SPC[s], lw=2, label=f"≥ {s} tok/s")
    ax.text(len(A) * 1.02, y[-1], f"{y[-1]:.1f}", color=INK, fontsize=8.5, va="center", weight="semibold")
    # 99 % of final gain reached at
    gain = y - y[N_INIT - 1]
    i99 = int(np.argmax(gain >= 0.99 * gain[-1]))
    ax.scatter([x[i99]], [y[i99]], s=36, color=SPC[s], edgecolor=SURF, linewidth=1.5, zorder=5)
ax.axhline(Q0, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(len(A) * 0.99, Q0 + 0.5, "Qwen3.5-4B (43.4)", ha="right", fontsize=8, color=MUTED)
ax.axvspan(1, N_INIT, color="#1e1e1d", zorder=0)
ax.text(N_INIT * 1.1, 45.5, "random\ninit", fontsize=8, color=MUTED, va="bottom")
ax.set_xscale("log")
ax.set_xlim(1000, len(A) * 1.12)
ax.set_ylim(40, 66)
ax.set_xlabel("feasible designs evaluated (log)")
ax.set_ylabel("best predicted quality so far")
ax.set_title("B · Convergence: best design at each speed target")
ax.legend(loc="upper left", ncol=4)
ax.text(0.99, 0.03, "dot = 99 % of the post-init gain reached", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
# C: quality decomposition of picks
ax = fig.add_subplot(gs[2, 0:2])
labels = ["dense params", "memory/MoE storage", "depth (d/L)", "loops (K)", "streams (P)"]
cols = [S1, S3, S4, S2, S7]
ys = np.arange(len(SPEEDS))[::-1]
for yi, s in zip(ys, SPEEDS):
    parts, qq = decompose(pd.Series(picks[str(s)]))
    left_p, left_n = 0.0, 0.0
    for lab, c in zip(labels, cols):
        v = parts[lab]
        if v >= 0:
            ax.barh(yi, v, left=left_p, color=c, height=0.58, edgecolor=SURF, linewidth=1.5, label=lab if s == 194 else None)
            left_p += v
        else:
            ax.barh(yi, v, left=left_n, color=c, height=0.58, edgecolor=SURF, linewidth=1.5, label=lab if s == 194 else None)
            left_n += v
    ax.text(left_p + 0.3, yi, f"+{qq - Q0:.1f}", va="center", fontsize=8.5, color=INK, weight="semibold")
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(ys)
ax.set_yticklabels([f"≥{s} tok/s" for s in SPEEDS])
ax.grid(axis="y", visible=False)
ax.set_xlabel("predicted points over Qwen3.5-4B")
ax.set_title("C · Where the predicted gain comes from")
ax.legend(loc="upper left", ncol=5, fontsize=7.6, handlelength=1.2, columnspacing=1.0)
ax.set_xlim(-6, 22)
ax.set_ylim(-0.6, 4.1)

# D: utilisation
ax = fig.add_subplot(gs[2, 2:4])
rowsD = [("Qwen3.5-4B", parent)] + [(f"≥{s}", picks[str(s)]) for s in SPEEDS]
w = 0.26
xi = np.arange(len(rowsD))
for j, (k, lab, c) in enumerate([("util_dram", "DRAM BW", S1), ("util_tensor", "tensor cores", S2), ("util_cuda", "CUDA cores", S3)]):
    vals = [r[k] * 100 for _, r in rowsD]
    ax.bar(xi + (j - 1) * w, vals, width=w - 0.03, color=c, label=lab, edgecolor=SURF, linewidth=1)
    for xx, v in zip(xi + (j - 1) * w, vals):
        if v >= 10:
            ax.text(xx, v + 1.2, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(xi)
ax.set_xticklabels([l for l, _ in rowsD])
ax.set_ylabel("% of peak (model)")
ax.set_ylim(0, 100)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=3)
ax.set_title("D · Hardware utilisation of the picks")
ax2 = ax.secondary_xaxis(-0.13)
ax2.set_xticks(xi)
ax2.set_xticklabels([f"R={int(r['R'])} · {r['power_w']:.0f} W" for _, r in rowsD], fontsize=7.5, color=MUTED)
ax2.spines["bottom"].set_visible(False)

# E: what the front is made of vs random init
ax = fig.add_subplot(gs[2, 4:6])
F = front_of(A)
F = F[(F.tok_s >= 150) & (F.tok_s <= 1000)]
I = A.iloc[:N_INIT]
feats = [("int8 weights", lambda d: d.wbits == 8), ("loops K ≥ 2", lambda d: d.K >= 2),
         ("streams P ≥ 2", lambda d: d.P >= 2), ("MTP drafts k ≥ 1", lambda d: d.k >= 1),
         ("memory layer", lambda d: d.mem >= 1), ("MoE FFN", lambda d: d.E > 0), ("attention 1-in-6", lambda d: d.k_attn == 6),
         ("d/L ≤ 40", lambda d: d.d / d.L <= 40)]
yy = np.arange(len(feats))[::-1]
for y_, (lab, fn) in zip(yy, feats):
    a, b = fn(I).mean() * 100, fn(F).mean() * 100
    ax.plot([a, b], [y_, y_], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    ax.scatter([a], [y_], s=60, color="#7d7c76", zorder=2, edgecolor=SURF, linewidth=1.5)
    ax.scatter([b], [y_], s=70, color=S1, zorder=3, edgecolor=SURF, linewidth=1.5)
    ax.text(b + (3 if b >= a else -3), y_, f"{b:.0f}%", va="center", ha="left" if b >= a else "right", fontsize=8, color=INK)
ax.scatter([], [], s=60, color="#7d7c76", label="random init (20k)")
ax.scatter([], [], s=70, color=S1, label=f"Pareto front 150–1000 tok/s ({len(F)})")
ax.set_yticks(yy)
ax.set_yticklabels([f[0] for f in feats])
ax.set_xlim(-5, 112)
ax.set_xlabel("share of designs with the feature, %")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, -0.36), ncol=2, fontsize=8)
ax.set_title("E · What the search selected for")

# F: runtime model accuracy
ax = fig.add_subplot(gs[3, 0:2])
names = [n for n, _, _ in sim]
err = [(p / m - 1) * 100 for _, m, p in sim]
yf = np.arange(len(sim))[::-1]
ax.axvspan(-5, 5, color="#1a2636", zorder=0)
ax.hlines(yf, 0, err, color=[POS if e > 0 else NEG for e in err], lw=3)
ax.scatter(err, yf, s=60, color=[POS if e > 0 else NEG for e in err], zorder=3, edgecolor=SURF, linewidth=1.5)
for y_, e_, (_, m, p) in zip(yf, err, sim):
    right = e_ > 0 or e_ < -12          # long negative bars: label on the right of zero (keeps tick labels clear)
    ax.text((max(e_, 0) + 1.2) if right else e_ - 1.2, y_, f"{e_:+.1f}%  ({p:.2f} vs {m:.2f} ms)", fontsize=7.8, color=INK,
            ha="left" if right else "right", va="center")
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(yf)
ax.set_yticklabels(names)
ax.set_xlim(-30, 30)
ax.set_xlabel("model vs measured decode step, %  (blue = model slower)")
ax.grid(axis="y", visible=False)
ax.set_title("F · Runtime model vs measured (3090 Ti, 1860 MHz)")
if RUN == "current":
    ax.text(0.0, -0.36, "Fit: 2 params (DRAM eff 0.905, per-kernel floor 7.25 µs) on these 6 points — in-sample.\n"
            "Out-of-sample: op-best plain predicted −3.4% before it was added. Row-batched passes R=1…128: −19…+10%.",
            transform=ax.transAxes, fontsize=7.8, color=MUTED, va="top")
else:
    ax.text(0.0, -0.36, "Picks: grouped harness on the runner's kernels, random routing, memory layers as FFN; never in any fit.\n"
            "≥194 (dense, 32 rows/pass) −19 %: v2 assumes a fused row path, today's is unfused (see runtime_gaps.png).",
            transform=ax.transAxes, fontsize=7.8, color=MUTED, va="top")

# G: capability predictor held-out
ax = fig.add_subplot(gs[3, 2:4])
rk = pd.read_csv(ROOT / "archdb/analysis/data/ranking.csv")
mods = [("M24", "M24 (used)", S1), ("M23", "M23", "#7d7c76"), ("M14", "M14", "#4f4e4a")]
splits = [("MAE_org5", "unseen labs"), ("MAE_time", "future models"), ("MAE_size", "larger models")]
xg = np.arange(len(splits))
for j, (key, lab, c) in enumerate(mods):
    r = rk[rk.model.str.startswith(key)].iloc[0]
    vals = [r[s] for s, _ in splits]
    ax.bar(xg + (j - 1) * 0.27, [v if v == v else 0 for v in vals], width=0.24, color=c, label=lab, edgecolor=SURF)
    for xx, v in zip(xg + (j - 1) * 0.27, vals):
        if v == v:
            ax.text(xx, v + 0.15, f"{v:.1f}", ha="center", fontsize=7.5, color=INK2)
rho = rk[rk.model.str.startswith("M24")].iloc[0]
ax.set_xticks(xg)
ax.set_xticklabels([f"{l}\nρ = {rho[s.replace('MAE', 'rho')]:.2f}" for s, l in splits])
ax.set_ylabel("MAE, benchmark points")
ax.set_ylim(0, 10.5)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=3)
ax.set_title("G · Capability predictor, held-out (783 real models)")
ax.text(0.0, -0.3, "ρ = Spearman of M24. Loops / streams / memory layers / depth beyond d/L 32 are NOT in this data —\n"
        "they enter as literature priors (Ouro, ParScale, PLT, Memory Layers).", transform=ax.transAxes, fontsize=7.8, color=MUTED, va="top")

# H: predictor on our own variants
ax = fig.add_subplot(gs[3, 4:6])
for v in vz:
    ax.scatter(pred[v] - p0, meas_zs[v] * 100, s=55, color="#7d7c76", edgecolor=SURF, linewidth=1.5, zorder=2)
for v in vh:
    ax.annotate("", (pred[v] - p0, meas_h[v] * 100), (pred[v] - p0, meas_zs[v] * 100),
                arrowprops=dict(arrowstyle="-|>", color=S1, lw=1, alpha=0.6, mutation_scale=8), zorder=1)
    ax.scatter(pred[v] - p0, meas_h[v] * 100, s=65, color=S1, edgecolor=SURF, linewidth=1.5, zorder=3)
for v in [v for v in vz if v in meas_h or v in ("4b_ffn6144", "4b_drop16-18,20", "4b_vocab64k")]:
    yv = meas_h.get(v, meas_zs[v]) * 100
    ax.text(pred[v] - p0 + 0.1, yv - 0.5 if v in meas_h else yv + 1.5, v.replace("4b_", ""), fontsize=7.2, color=INK2,
            ha="left", va="top" if v in meas_h else "bottom")
ax.scatter([], [], s=55, color="#7d7c76", label=f"zero-shot (n={len(vz)}, ρ={rho_zs:.2f})")
ax.scatter([], [], s=65, color=S1, label=f"healed 8M tok (n={len(vh)}, ρ={rho_h:.2f})")
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("predicted Δ MMLU-Pro vs parent (M24)")
ax.set_ylabel("measured Δ, mean gate ratio %")
ax.set_ylim(-48, 6)
ax.legend(loc="lower right")
ax.set_title("H · Predictor vs measured on our 4B variants")
ax.text(0.0, -0.3, "Pilot pass criterion: ρ ≥ 0.8. Loops predicted +0.1…+2.1; measured ≈ 0 after healing\n"
        "(no gain yet from re-using layers).", transform=ax.transAxes, fontsize=7.8, color=MUTED, va="top")

fig.savefig(OUT, dpi=150)
print(OUT, f"rho_zs={rho_zs:.3f} rho_h={rho_h:.3f}")
for s in SPEEDS:
    print(s, {k: round(v, 2) for k, v in decompose(pd.Series(picks[str(s)]))[0].items()})
