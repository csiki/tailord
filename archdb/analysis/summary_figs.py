"""Four summary posters: A data, B insights, C model performance, D is-it-useful.  -> analysis/fig/summary/*.png"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402,F401
from matplotlib.gridspec import GridSpec  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
import models as M  # noqa: E402

OUT = A / "fig/summary"
OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(A / "eda_stats.json"))

# ---------------- style (validated reference palette, light mode) ----------------
BG, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e8e7e3"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                                                         "#6250d6", "#e34948")
GRAY = "#a9a8a2"
SEQ = ["#b7d3f6", "#6da7ec", "#2a78d6", "#184f95", "#0d366b"]  # blue ramp 150..700
# entity colours, fixed across all posters
C_MODEL = {"M0": GRAY, "M14": BLUE, "M23": ORANGE, "M24": GREEN}
C_SCHEME = {"org5": AQUA, "time": VIOLET, "size": YELLOW}
SCHEME_LAB = {"org5": "unseen labs", "time": "future (≥ mid-2024)", "size": "larger (≥ 7B active)"}
plt.rcParams.update({
    "font.family": "Inter", "font.size": 9.5, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#c9c8c2", "axes.linewidth": .8, "axes.labelcolor": INK2, "axes.labelsize": 9,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8.5, "figure.dpi": 100,
})

LETTERS = iter("")


def head(ax, letter, title, sub=None):
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-2, 34 if sub else 20), textcoords="offset points",
                fontsize=10, fontweight="bold", color=BLUE, va="bottom")
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(14, 34 if sub else 20), textcoords="offset points",
                fontsize=11, fontweight="semibold", color=INK, va="bottom")
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(14, 18), textcoords="offset points", fontsize=8.6,
                    color=MUTED, va="bottom")


def poster(fig, title, sub):
    fig.text(.012, .985, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(.012, .945, sub, fontsize=10.5, color=INK2, va="top")


def save(fig, name):
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)
    print("wrote", OUT / name)


def nticks(ax, axis="x"):
    lab = {8: "100M", 9: "1B", 10: "10B", 11: "100B", 12: "1T"}
    (ax.set_xticks if axis == "x" else ax.set_yticks)(list(lab), list(lab.values()))


NAMES = {"oll2_mmlu_pro": "MMLU-Pro (OLL)", "oll2_bbh": "BBH", "oll2_gpqa": "GPQA", "oll2_math_l5": "MATH L5",
         "oll2_musr": "MuSR", "oll2_ifeval": "IFEval", "pool_mmlu": "MMLU (pooled)", "pool_mmlu_pro": "MMLU-Pro (pooled)"}
w = pd.read_parquet(A / "data/wide.parquet")
wm = M.load()
T = list(M.TARGETS)
Y = wm[T].values.astype(float)
P = np.load(A / "data/cv_preds.npy", allow_pickle=True).item()
R = pd.read_parquet(A / "data/cv_results.parquet")
R = R[R.mae < 100]
RK = pd.read_csv(A / "data/ranking.csv")
key = {"M0": "M0 size-only linear", "M14": "M14 ens(M9, M11, M13)", "M23": "M23 ens(M21, M11, M13)", "M24": "M24 avg(M14, V2a LayerCap head)"}
LBL = {"M0": "M0 size-only baseline", "M14": "M14 (any lab)", "M23": "M23 (known lab)", "M24": "M24 = M14 + v2 head (new)"}
PER_DEC = S["scaling_oll2_base"]["oll2_mmlu_pro"]["per_decade_N"]  # MMLU-Pro points per 10x params

# =====================================================================================================
# A  — THE DATA
# =====================================================================================================
fig = plt.figure(figsize=(17, 10.5))
gs = GridSpec(2, 3, figure=fig, left=.05, right=.985, top=.84, bottom=.07, hspace=.62, wspace=.28)
n_lab = w.org.nunique()
poster(fig, "A · The data", f"{len(w):,} open checkpoints from {n_lab} labs, architecture parsed from config.json  ·  "
       f"{len(wm)} have the benchmark scores used for modelling  ·  2021 → 2026")

# A1 models per year by kind
ax = fig.add_subplot(gs[0, 0])
yr = w.year.astype(int).clip(2021, 2026)
ct = pd.crosstab(yr, w.kind)[["base", "instruct", "reasoning"]]
bot = np.zeros(len(ct))
for k, c in zip(ct.columns, (BLUE, AQUA, ORANGE)):
    ax.bar(ct.index, ct[k], bottom=bot, color=c, width=.72, label=k, edgecolor=BG, linewidth=1.5)
    bot += ct[k].values
scored = wm.year.astype(int).clip(2021, 2026).value_counts().reindex(ct.index).fillna(0)
ax.scatter(ct.index, scored, marker="_", s=420, color=INK, linewidths=2, zorder=4, label="with scores")
ax.legend(loc="upper left", ncol=2)
ax.set_ylabel("checkpoints")
ax.grid(axis="x", visible=False)
head(ax, "A1", "Most checkpoints are 2024–25", "stacked by post-training; black tick = has benchmark scores")

# A2 size vs year, MoE highlighted
ax = fig.add_subplot(gs[0, 1])
d = w.dropna(subset=["logN_total", "year"])
dn, dm = d[~d.is_moe.astype(bool)], d[d.is_moe.astype(bool)]
ax.scatter(dn.year, dn.logN_total, s=9, color=BLUE, alpha=.35, linewidths=0, label=f"dense  (n={len(dn)})")
ax.scatter(dm.year, dm.logN_total, s=16, color=ORANGE, alpha=.85, linewidths=.5, edgecolors=BG, label=f"MoE, total params  (n={len(dm)})")
ax.scatter(dm.year, dm.logN_active, s=10, facecolors="none", edgecolors=ORANGE, linewidths=.7, alpha=.7, label="MoE, active params")
nticks(ax, "y")
ax.set_ylim(7.3, 12.4)
ax.set_xlabel("release date")
ax.set_ylabel("non-embedding parameters")
ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, framealpha=.95)
head(ax, "A2", "Sizes span 4 decades; MoE takes over the top end", "each dot = one checkpoint")

# A3 coverage
ax = fig.add_subplot(gs[0, 2])
aa_cols = [c for c in w.columns if c.startswith("aa_") and c != "aa_reasoning"]
cov = [("Open LLM Leaderboard v2 (6 tasks)", w.oll2_mmlu_pro.notna().sum(), BLUE),
       ("Open LLM Leaderboard v1 (6 tasks)", w.oll1_mmlu.notna().sum(), BLUE),
       ("MMLU-Pro, pooled sources", w.pool_mmlu_pro.notna().sum(), BLUE),
       ("MMLU, pooled sources", w.pool_mmlu.notna().sum(), BLUE),
       ("Artificial Analysis (frontier)", w[aa_cols].notna().any(axis=1).sum(), ORANGE),
       ("training tokens known", wm.logD.notna().sum(), GRAY)]
yy = np.arange(len(cov))[::-1]
ax.barh(yy, [c[1] for c in cov], color=[c[2] for c in cov], height=.62)
for y_, (lab, n, _) in zip(yy, cov):
    ax.text(n + 8, y_, f"{n}", va="center", fontsize=8.5, color=INK, fontweight="semibold") if n > 250 else None
    ax.text(8 if n > 250 else n + 12, y_, lab if n > 250 else f"{n}   {lab}", va="center", fontsize=8.5, color="white" if n > 250 else INK2)
ax.set_yticks([])
ax.set_xlabel("models")
ax.grid(axis="y", visible=False)
ax.annotate(f"= {wm.logD.notna().mean():.0%} of the {len(wm)} modelled", (cov[-1][1] + 60, 0), va="center", fontsize=8.5, color=MUTED)
head(ax, "A3", "Scores are plentiful; token counts are not", "number of checkpoints with each label")

# A4 architecture adoption
ax = fig.add_subplot(gs[1, 0])
at = pd.DataFrame(S["arch_trends"]).set_index("yr").loc[2022:2026]
ser = [("moe", "MoE", ORANGE), ("glu", "GLU activation", BLUE), ("tied", "tied embeddings", AQUA),
       ("hybrid", "hybrid linear/SSM", MAGENTA), ("mla", "MLA attention", VIOLET), ("qk_norm", "QK-norm", YELLOW)]
for c, lab, col in ser:
    ax.plot(at.index, at[c] * 100, color=col, lw=2, marker="o", ms=4.5, mec=BG, mew=1)
    pass
ends = sorted([(at[c].iloc[-1] * 100, lab) for c, lab, _ in ser])
ys = []
for v, lab in ends:
    y_ = max(v, ys[-1] + 4.2) if ys else v
    ys.append(y_)
    ax.text(2026.12, y_, lab, color=INK2, fontsize=8.3, va="center")
ax.set_xlim(2021.8, 2027.1)
ax.set_xticks(range(2022, 2027))
ax.set_ylabel("% of that year's checkpoints")
ax.set_ylim(-3, 100)
head(ax, "A4", "Architectures are diversifying fast", "share of new checkpoints using each feature")

# A5 target distributions
ax = fig.add_subplot(gs[1, 1])
for i, t in enumerate(T[::-1]):
    v = wm[t].dropna().values
    rng = np.random.default_rng(i)
    ax.scatter(v, i + rng.uniform(-.28, .28, len(v)), s=4, color=BLUE, alpha=.25, linewidths=0)
    q = np.percentile(v, [10, 50, 90])
    ax.hlines(i, q[0], q[2], color=INK, lw=1.4)
    ax.scatter(q[1], i, color=INK, s=26, zorder=4, marker="|", linewidths=2.2)
    ax.text(101, i, f"n={len(v)}", va="center", fontsize=7.8, color=MUTED)
ax.set_yticks(range(len(T)), [NAMES[t] for t in T[::-1]])
ax.set_xlim(-2, 112)
ax.set_xlabel("score  (OLL v2: 0 = chance, 100 = perfect;  pooled: raw accuracy %)")
ax.grid(axis="y", visible=False)
head(ax, "A5", "The 8 modelled targets", "dots = models; bar = 10–90th percentile, tick = median")

# A6 lab concentration
ax = fig.add_subplot(gs[1, 2])
oc = wm.org.value_counts()
top = oc.head(14)[::-1]
ax.barh(range(len(top)), top.values, color=[ORANGE if o == "Qwen" else BLUE for o in top.index], height=.66)
ax.set_yticks(range(len(top)), top.index)
for i, v in enumerate(top.values):
    ax.text(v + .8, i, str(v), va="center", fontsize=8, color=INK)
ax.set_xlabel("modelled checkpoints")
ax.grid(axis="y", visible=False)
head(ax, "A6", f"{oc.size} labs, long tail", f"top 10 labs = {oc.head(10).sum() / oc.sum():.0%} of rows → evaluate by holding out whole labs")
save(fig, "A_data.png")

# =====================================================================================================
# B  — INSIGHTS / RULES
# =====================================================================================================
fig = plt.figure(figsize=(17, 10.5))
gs = GridSpec(2, 3, figure=fig, left=.08, right=.985, top=.84, bottom=.07, hspace=.62, wspace=.5)
poster(fig, "B · What drives capability — rules found without a model",
       "all effects from cross-lab regressions with lab-bootstrap CIs; multipliers are 'worth N× more parameters'")

# B1 one factor
ax = fig.add_subplot(gs[0, 0])
O = ["oll2_mmlu_pro", "oll2_bbh", "oll2_math_l5", "oll2_gpqa", "oll2_musr", "oll2_ifeval"]
C = pd.DataFrame(S["oll2_corr"]).loc[O, O].values
im = ax.imshow(C, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f7fd"] + SEQ), vmin=0, vmax=1)
sh = [NAMES[o].replace(" (OLL)", "") for o in O]
ax.set_xticks(range(6), sh, rotation=35, ha="right")
ax.set_yticks(range(6), sh)
ax.grid(False)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[i, j] > .6 else INK)
for s in ax.spines.values():
    s.set_visible(False)
pv = S["oll2_pca_var"][0]
head(ax, "B1", f"One factor: a single 'g' explains {pv:.0%}", "correlation between OLL v2 benchmarks (511 models)")

# B2 scaling + time
ax = fig.add_subplot(gs[0, 1])
b = w[(w.kind == "base") & ~w.is_finetune][["oll2_mmlu_pro", "logN_active", "year"]].dropna()
coh = [("≤ 2023", b.year < 2024, SEQ[1]), ("2024", (b.year >= 2024) & (b.year < 2025), SEQ[2]), ("2025+", b.year >= 2025, SEQ[4])]
X = np.c_[np.ones(len(b)), b.logN_active, b.year]
beta = np.linalg.lstsq(X, b.oll2_mmlu_pro, rcond=None)[0]
xs = np.linspace(b.logN_active.min(), b.logN_active.max(), 50)
for lab, m, col in coh:
    ax.scatter(b.logN_active[m], b.oll2_mmlu_pro[m], s=14, color=col, alpha=.75, linewidths=0, label=f"{lab}  (n={m.sum()})")
    yr_ = b.year[m].mean()
    ax.plot(xs, beta[0] + beta[1] * xs + beta[2] * yr_, color=col, lw=2.2)
nticks(ax)
ax.set_xlim(7.9, 11.2)
ax.set_xlabel("active non-embedding parameters")
ax.set_ylabel("MMLU-Pro, OLL v2 (0 = chance)")
ax.legend(loc="upper left", title="release", title_fontsize=8.5)
sc = S["scaling_oll2_base"]["oll2_mmlu_pro"]
head(ax, "B2", f"+{sc['per_decade_N']:.1f} pts per 10× params, +{sc['per_year']:.1f} per year",
     "base models; newer recipes lift the whole curve")

# B3 exchange rates
ax = fig.add_subplot(gs[:, 2])
er = pd.read_csv(A / "data/exchange_rates.csv")
lowid = [f for f in ["mla", "mtp", "multimodal", "qk_norm", "k_reasoning"] if wm[wm[f] > 0].org.nunique() < 10]
er = er[~er.feature.isin(lowid + ["moe_alpha_active", "k_reasoning", "finetune"])].copy()
er["label"] = er.label.str.replace(" (halve d_model/layers)", "", regex=False).str.replace("10x training tokens", "10× training tokens (few known)")
er = er.sort_values("decades_N")
y = np.arange(len(er))
col = np.where(er.sig, np.where(er.decades_N > 0, BLUE, RED), GRAY)
ax.hlines(y, 10 ** er.ci_lo.clip(-1.3, 1.3), 10 ** er.ci_hi.clip(-1.3, 1.3), color=col, lw=2.4, alpha=.9)
ax.scatter(10 ** er.decades_N, y, color=col, s=38, zorder=3, edgecolors=BG, linewidths=1)
for yi, (_, r) in zip(y, er.iterrows()):
    ax.text(10 ** 1.42, yi, f"{10 ** r.decades_N:.2f}×", va="center", fontsize=8.6,
            color=INK if r.sig else MUTED, fontweight="semibold" if r.sig else "normal")
ax.axvline(1, color=INK, lw=.9)
ax.set_xscale("log")
ax.set_xlim(10 ** -1.3, 10 ** 1.62)
ax.set_xticks([.1, .3, 1, 3, 10], ["0.1×", "0.3×", "1×", "3×", "10×"])
ax.set_yticks(y, er.label)
ax.grid(axis="y", visible=False)
ax.set_xlabel("worth this many × parameters  (90% CI, bootstrap over labs)")
ax.text(.0, -.2, "blue/red = CI excludes 1×;  grey = no detectable effect\n* tokens known for few models → absorbed by release year",
        transform=ax.transAxes, fontsize=8, color=MUTED, va="top")
head(ax, "B3", "Exchange rates: design choice → parameters", "same params, same year, same post-training")

# B4 MoE alpha
ax = fig.add_subplot(gs[1, 0])
ma = pd.DataFrame(S["moe_alpha"]).T
ma["lo"], ma["hi"] = ma.ci90.map(lambda x: x[0]), ma.ci90.map(lambda x: x[1])
ma = ma.sort_values("alpha_active")
yy = np.arange(len(ma))
src = np.where(ma.index.str.startswith("aa_"), ORANGE, np.where(ma.index.str.startswith("oll2"), BLUE, AQUA))
ax.hlines(yy, ma.lo, ma.hi, color=src, lw=2.2)
ax.scatter(ma.alpha_active.astype(float), yy, color=src, s=34, zorder=3, edgecolors=BG)
nm = {**NAMES, "aa_gpqa_diamond": "GPQA-D", "aa_hle": "HLE", "aa_scicode": "SciCode", "aa_ifbench": "IFBench", "aa_aa_lcr": "LCR",
      "aa_tau2_bench_telecom": "τ²-bench", "aa_critpt": "CritPt", "aa_aa_omniscience_accuracy": "Omniscience", "aa_mmmu_pro": "MMMU-Pro", "aa_livecodebench": "LiveCodeBench", "aa_terminal_bench_hard": "Terminal-B.", "aa_aa_intelligence_index": "AA index"}
ax.set_yticks(yy, [nm.get(i, i) for i in ma.index], fontsize=8)
ax.set_xlim(-.05, 1.05)
ax.set_xticks([0, .5, 1], ["0\ntotal params", ".5", "1\nactive params"])
ax.grid(axis="y", visible=False)
for c, l in ((BLUE, "OLL v2 (2023–25)"), (AQUA, "pooled MMLU"), (ORANGE, "AA frontier (2025–26)")):
    ax.scatter([], [], color=c, label=l)
ax.legend(loc="lower right", fontsize=8)
head(ax, "B4", "MoE: frontier scores track TOTAL params", "α in N_eff = N_act^α · N_tot^(1−α), 90% CI")

# B5 post-training + data recipe
ax = fig.add_subplot(gs[1, 1])
pt = pd.DataFrame(S["posttrain_delta_oll2"]).T.loc[O]
xx = np.arange(len(O))
ax.bar(xx, pt["median"], color=[AQUA if v > 2 else GRAY for v in pt["median"]], width=.62)
ax.errorbar(xx, pt["mean"], yerr=pt["std"], fmt="none", ecolor=INK2, elinewidth=1, capsize=0, alpha=.6)
for x_, v in zip(xx, pt["median"]):
    ax.text(x_ + .34, max(v, 0) + .8, f"{v:+.1f}", ha="left", fontsize=8.5, color=INK, fontweight="semibold")
ax.set_xticks(xx, sh)
ax.axhline(0, color=INK, lw=.8)
ax.set_ylabel("instruct − base (points)")
ax.grid(axis="x", visible=False)
dd = S["datadecide"]
head(ax, "B5", "Post-training buys IFEval & math, not knowledge",
     f"median of {int(pt['count'].iloc[0])} base/instruct pairs; whisker = mean ± 1 sd")
ax.text(.02, .97, f"pre-training data matters too:\nbest vs worst of 25 corpora\n(DataDecide, same N & tokens)\n≈ {10 ** dd['corpus_range_in_decades_of_N']:.1f}× parameters",
        transform=ax.transAxes, va="top", fontsize=8.5, color=INK2, bbox=dict(boxstyle="round,pad=.5", fc="#f1f0ec", ec="none"))
save(fig, "B_insights.png")

# =====================================================================================================
# C  — MODEL PERFORMANCE
# =====================================================================================================
fig = plt.figure(figsize=(17, 11))
gs = GridSpec(2, 3, figure=fig, left=.155, right=.985, top=.85, bottom=.1, hspace=.62, wspace=.3, width_ratios=[1.15, 1, 1])
poster(fig, "C · How good are the predictors?",
       "mean absolute error in benchmark points, averaged over 8 targets  ·  only held-out schemes count; random CV leaks via fine-tunes")

# C1 ranking dumbbell
ax = fig.add_subplot(gs[:, 0])
rk = RK.sort_values("rank", ascending=False).reset_index(drop=True)
y = np.arange(len(rk))
for i, r in rk.iterrows():
    vals = [r[f"MAE_{s}"] for s in C_SCHEME if np.isfinite(r[f"MAE_{s}"])]
    ax.hlines(i, min(vals), max(vals), color=GRID, lw=3, zorder=1)
    for s, c in C_SCHEME.items():
        if np.isfinite(r[f"MAE_{s}"]):
            ax.scatter(r[f"MAE_{s}"], i, color=c, s=42, zorder=3, edgecolors=BG, linewidths=1)
    ax.scatter(r.MAE_random5, i, marker="x", color=MUTED, s=18, zorder=2, linewidths=1)
base_mae = RK.set_index("model").loc[key["M0"], ["MAE_org5", "MAE_time", "MAE_size"]].mean()
ax.axvline(base_mae, color=GRAY, ls=(0, (4, 3)), lw=1.2)
ax.text(base_mae + .08, len(rk) - .3, "size-only baseline\n(avg of 3 schemes)", fontsize=7.8, color=MUTED, va="top")
lab = [f"{int(r['rank'])}.  {r.model}" for _, r in rk.iterrows()]
ax.set_yticks(y, lab, fontsize=8.2)
for t, (_, r) in zip(ax.get_yticklabels(), rk.iterrows()):
    mk = r.model.split()[0]
    if mk in C_MODEL:
        t.set_color(C_MODEL[mk] if mk != "M0" else INK2)
        t.set_fontweight("bold")
ax.set_ylim(-.7, len(rk) - .3)
ax.set_xlabel("MAE (points)  ·  lower is better", labelpad=2)
ax.grid(axis="y", visible=False)
for s, c in C_SCHEME.items():
    ax.scatter([], [], color=c, s=42, label=SCHEME_LAB[s])
ax.scatter([], [], marker="x", color=MUTED, label="random 5-fold (leaky)")
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.045), ncol=2, fontsize=8.2)
head(ax, "C1", "Ranking of 25 models (M24 added 11-15)", "sorted by mean rank over the 3 honest schemes")

# C2 per-target, time split, M0 vs M14 vs M23
ax = fig.add_subplot(gs[0, 1])
g = R[R.scheme == "time"].set_index(["model", "target"]).mae
yy = np.arange(len(T))[::-1]
for mk, off in (("M0", -.3), ("M14", -.1), ("M23", .1), ("M24", .3)):
    v = [g[(key[mk], t)] for t in T]
    ax.barh(yy + off, v, height=.18, color=C_MODEL[mk], label=LBL[mk])
ax.set_yticks(yy, [NAMES[t] for t in T])
ax.set_xlabel("MAE on future models (points)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right", fontsize=8)
head(ax, "C2", "M24 lowers error on most targets", "time split: train < mid-2024, test after")


# C3 error CDF
def abs_err(k):
    p = P[k]
    m = np.isfinite(p) & np.isfinite(Y)
    return np.abs(p - Y)[m]


ax = fig.add_subplot(gs[0, 2])
tab = []
for mk in ("M0", "M14", "M23", "M24"):
    e = np.sort(abs_err(f"time|{key[mk]}"))
    ax.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=C_MODEL[mk], lw=2.2)
    w5 = (e <= 5).mean() * 100
    ax.scatter(5, w5, color=C_MODEL[mk], s=30, zorder=4, edgecolors=BG)
    tab.append((mk, w5, np.median(e)))
ax.axvline(5, color=INK, lw=.7, ls=(0, (2, 2)))
ax.text(29, 30, "within 5 pts   median", ha="right", fontsize=8.3, color=MUTED)
for i, (mk, w5, md) in enumerate(sorted(tab, key=lambda t: -t[1])):
    ax.scatter(14.6, 22 - i * 7, color=C_MODEL[mk], s=34)
    ax.text(15.6, 22 - i * 7, f"{mk:<4}", va="center", fontsize=8.6, color=INK, fontweight="semibold")
    ax.text(29, 22 - i * 7, f"{w5:.0f}%          {md:.1f}", va="center", ha="right", fontsize=8.6, color=INK)
ax.set_xlim(0, 30)
ax.set_ylim(0, 101)
ax.set_xlabel("|prediction − actual| (points)")
ax.set_ylabel("% of predictions")
head(ax, "C3", "Error distribution on future models", "cumulative, all 8 targets pooled")

# C4 pred vs actual
ax = fig.add_subplot(gs[1, 1])
j = T.index("pool_mmlu_pro")
p = P[f"org5|{key['M14']}"][:, j]
m = np.isfinite(Y[:, j])
yv, pv = Y[m, j], p[m]
ax.fill_between([0, 100], [-5, 95], [5, 105], color=BLUE, alpha=.07, linewidth=0)
ax.plot([0, 100], [0, 100], color=INK2, lw=.8)
ax.scatter(yv, pv, s=10, color=BLUE, alpha=.55, linewidths=0)
r2 = 1 - ((pv - yv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
ax.text(.04, .95, f"MAE {np.abs(pv - yv).mean():.1f}\nR² {r2:.2f}\nn {m.sum()}", transform=ax.transAxes, va="top", fontsize=8.6, color=INK2)
ax.text(78, 70, "±5 pts", color=BLUE, fontsize=8, alpha=.8)
ax.set_xlim(5, 90)
ax.set_ylim(5, 90)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("actual MMLU-Pro (pooled, %)")
ax.set_ylabel("predicted, lab never seen")
head(ax, "C4", "M14 on labs it never saw", "MMLU-Pro, leave-labs-out 5-fold")

# C5 leakage slope chart
ax = fig.add_subplot(gs[1, 2])
sel = ["M0 size-only linear", "M4 LightGBM", "M6 multi-task MLP", "M14 ens(M9, M11, M13)", "M23 ens(M21, M11, M13)"]
rk2 = RK.set_index("model")
labs5 = []
for s in sel:
    a, b_ = rk2.loc[s, "MAE_random5"], rk2.loc[s, "MAE_honest"]
    mk = s.split()[0]
    c = C_MODEL.get(mk, MAGENTA if mk == "M6" else AQUA)
    ax.plot([0, 1], [a, b_], color=c, lw=2.2, marker="o", ms=6, mec=BG)
    labs5.append((b_, {"M0": "M0 size-only", "M4": "M4 LightGBM", "M6": "M6 MLP", "M14": "M14 ensemble", "M23": "M23 lab-aware"}[mk]))
    ax.text(-.05, a, f"{a:.1f}", va="center", ha="right", fontsize=8, color=MUTED)
yl = -1
for v, lab in sorted(labs5):
    yl = max(v, yl + .3)
    ax.text(1.05, yl, f"{lab}  {v:.1f}", va="center", fontsize=8.2, color=INK2)
ax.set_xticks([0, 1], ["random 5-fold", "honest (mean of\nheld-out schemes)"])
ax.set_xlim(-.3, 1.75)
ax.set_ylabel("MAE (points)")
ax.grid(axis="x", visible=False)
head(ax, "C5", "Random CV flatters tree models by ~4 pts", "same model, two evaluation protocols")
save(fig, "C_models.png")

# =====================================================================================================
# D  — IS IT USEFUL?
# =====================================================================================================
fig = plt.figure(figsize=(17, 11.5))
gs = GridSpec(2, 2, figure=fig, left=.2, right=.975, top=.85, bottom=.07, hspace=.6, wspace=.3, height_ratios=[1.25, 1])
poster(fig, "D · Is it accurate enough to choose an architecture?",
       "what matters for design choice: can the model ORDER two candidates whose true gap equals a typical design effect?")

# pairwise within-lab ordering on the time split
def pairs(k, same_org=True):
    p = P[k]
    rows = np.where(np.isfinite(p).all(1))[0]
    org = wm.org.values
    out = []
    for j in range(len(T)):
        r = rows[np.isfinite(Y[rows, j])]
        for a_ in range(len(r)):
            for b_ in range(a_ + 1, len(r)):
                i1, i2 = r[a_], r[b_]
                if same_org != (org[i1] == org[i2]):
                    continue
                tg = Y[i1, j] - Y[i2, j]
                if abs(tg) < .5:
                    continue
                pd_ = p[i1, j] - p[i2, j]
                out.append((abs(tg), .5 if abs(pd_) < 1e-9 else float(np.sign(pd_) == np.sign(tg)), abs(pd_ - tg)))
    return pd.DataFrame(out, columns=["gap", "ok", "diff_err"])


BINS = [.5, 2, 5, 10, 20, 100]
BL = ["0.5–2", "2–5", "5–10", "10–20", "> 20"]
PW = {mk: pairs(f"time|{key[mk]}") for mk in ("M0", "M14", "M23", "M24")}

# D1 ruler
ax = fig.add_subplot(gs[0, :])
er_all = pd.read_csv(A / "data/exchange_rates.csv").set_index("feature")
mmlu_pro_t = T.index("pool_mmlu_pro")
items = [
    ("noise", "same model, two harnesses (MMLU-Pro, OLL vs paper, sd)", 1.7),
    ("noise", "same model, two harnesses (BBH, OLL vs paper, sd)", 7.0),
    ("effect", "2× deeper at same params", abs(er_all.loc["log_aspect", "decades_N"]) * PER_DEC),
    ("effect", "tied vs untied embeddings", abs(er_all.loc["tied", "decades_N"]) * PER_DEC),
    ("effect", "+1 year of recipe progress", abs(er_all.loc["yr", "decades_N"]) * PER_DEC),
    ("effect", "10× parameters", PER_DEC),
    ("model", "M0 baseline — error on future models", np.abs(PW["M0"].diff_err).mean() * 0 + R[(R.scheme == "time") & (R.model == key["M0"]) & (R.target == "pool_mmlu_pro")].mae.iloc[0]),
    ("model", "M14 — error on future models", R[(R.scheme == "time") & (R.model == key["M14"]) & (R.target == "pool_mmlu_pro")].mae.iloc[0]),
    ("model", "M23 — error on future models", R[(R.scheme == "time") & (R.model == key["M23"]) & (R.target == "pool_mmlu_pro")].mae.iloc[0]),
    ("model", "M24 — error on future models", R[(R.scheme == "time") & (R.model == key["M24"]) & (R.target == "pool_mmlu_pro")].mae.iloc[0]),
    ("model", "M24 — error on a within-lab DIFFERENCE (all targets)", PW["M24"].diff_err.median()),
]
grp_c = {"noise": GRAY, "effect": AQUA, "model": BLUE}
yy = np.arange(len(items))[::-1]
for y_, (gname, lab, v) in zip(yy, items):
    c = grp_c[gname]
    if "M0" in lab:
        c = GRAY
    if "M23" in lab:
        c = ORANGE
    if "M14" in lab:
        c = BLUE
    if "M24" in lab:
        c = GREEN
    ax.hlines(y_, 0, v, color=c, lw=6, alpha=.9 if gname != "noise" else .7)
    ax.text(v + .25, y_, f"{v:.1f}", va="center", fontsize=9, color=INK, fontweight="semibold")
ax.set_yticks(yy, [it[1] for it in items])
for t, it in zip(ax.get_yticklabels(), items):
    t.set_color({"noise": MUTED, "effect": INK, "model": INK}[it[0]])
ax.set_xlim(0, 14.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("MMLU-Pro points  (design effects converted at %.1f pts per 10× params; model rows: pooled MMLU-Pro MAE, last row: median)" % PER_DEC)
for yc, txt in ((9.5, "MEASUREMENT NOISE"), (6.5, "DESIGN EFFECTS"), (2.0, "PREDICTION ERROR")):
    ax.text(14.4, yc, txt, fontsize=8.5, color=MUTED, ha="right", va="center", fontweight="semibold")
for yb in (8.5, 4.5):
    ax.axhline(yb, color=GRID, lw=1)
head(ax, "D1", f"Absolute error: M14 {items[7][2]:.1f} → M24 {items[9][2]:.1f}; within-lab differences err ~{items[10][2]:.1f}",
     "one ruler for noise, design effects and model error")

# D2 pairwise ordering accuracy vs gap
ax = fig.add_subplot(gs[1, 0])
xb = np.arange(len(BL))
for mk, off in (("M0", -.3), ("M14", -.1), ("M23", .1), ("M24", .3)):
    d = PW[mk]
    d["bin"] = pd.cut(d.gap, BINS, labels=BL)
    acc = d.groupby("bin").ok.mean() * 100
    n = d.groupby("bin").size()
    ax.bar(xb + off, acc.values, width=.19, color=C_MODEL[mk], label={"M0": "M0 baseline", "M14": "M14", "M23": "M23", "M24": "M24 (new)"}[mk])
    if mk == "M24":
        for x_, a_ in zip(xb + off, acc.values):
            ax.text(x_, a_ + 1.2, f"{a_:.0f}", ha="center", fontsize=8, color=INK)
ax.axhline(50, color=INK, lw=.8, ls=(0, (2, 2)))
ax.text(-.45, 51.2, "coin flip", fontsize=8, color=MUTED, ha="left")
ax.axhline(80, color=GREEN, lw=.9, ls=(0, (4, 3)))
ax.text(-.45, 81.2, "reliable ≥ 80%", fontsize=8, color=GREEN)
ax.axvspan(.5, 2.5, color=AQUA, alpha=.08, lw=0)
ax.text(1.5, 103, "typical design effects", ha="center", fontsize=8.3, color=AQUA, fontweight="semibold")
ax.set_xticks(xb, BL)
ax.set_ylim(40, 108)
ax.set_xlabel("true score gap between two models of the same lab (points)")
ax.set_ylabel("% pairs ordered correctly")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0, .93))
ntot = len(PW["M23"])
acc23 = PW["M24"].assign(bin=pd.cut(PW["M24"].gap, BINS, labels=BL)).groupby("bin").ok.mean() * 100
acc0 = PW["M0"].assign(bin=pd.cut(PW["M0"].gap, BINS, labels=BL)).groupby("bin").ok.mean() * 100
head(ax, "D2", f"M24 at design-effect gaps: {acc23['2–5']:.0f}–{acc23['5–10']:.0f}% right — size alone {acc0['2–5']:.0f}–{acc0['5–10']:.0f}%", f"future-model test set, {ntot:,} within-lab pairs over 8 targets")

# D3 frontier
ax = fig.add_subplot(gs[1, 1])
ra = pd.read_parquet(A / "data/cv_results_aa.parquet")
ra = ra[ra.scheme == "org5"]
fm = {"M0 size-only linear": ("M0 baseline", GRAY), "M1 IRT-core (linear latent)": ("IRT-core (deployed)", BLUE),
      "M14 ens(M9, M11, M13)": ("M14", "#184f95"), "M4 LightGBM": ("LightGBM", MAGENTA)}
ga = ra[ra.model.isin(fm)].groupby("model")[["mae", "spearman"]].mean()
for mdl, (lab, c) in fm.items():
    r = ga.loc[mdl]
    ax.scatter(r.mae, r.spearman, s=110, color=c, edgecolors=BG, linewidths=1.2, zorder=3)
    ax.annotate(f"{lab}   MAE {r.mae:.1f}, ρ {r.spearman:.2f}", (r.mae, r.spearman), xytext=(9, -3), textcoords="offset points", fontsize=8.8, color=INK2)
ax.set_xlabel("MAE (points)  ←  better")
ax.set_ylabel("rank correlation  →  better")
ax.set_xlim(7, 21)
ax.set_ylim(0, 1)
head(ax, "D3", "Frontier (Artificial Analysis, 87 models)", "leave-labs-out; architecture adds nothing beyond size + date + reasoning")
save(fig, "D_useful.png")

# numbers for the chat summary
for mk, d in PW.items():
    d["bin"] = pd.cut(d.gap, BINS, labels=BL)
    print(mk, "n", len(d), "acc by bin", (d.groupby("bin").ok.mean() * 100).round(1).to_dict(), "median diff err", round(d.diff_err.median(), 2))
for y_, (gname, lab, v) in zip(yy, items):
    print(f"{lab}: {v:.2f}")
