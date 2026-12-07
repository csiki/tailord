"""Clean report figures (replaces the cluttered EDA drafts): 03 scaling, 06 MoE alpha, 13 ranking, 14 predicted vs actual."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
F = A / "fig"
S = json.load(open(A / "eda_stats.json"))
plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})
INK, MUTED = "#222831", "#7a828c"
C1, C2, C3, C4 = "#2a6fdb", "#e07b39", "#3a9d5d", "#8b5cf6"  # fixed categorical order

w = pd.read_parquet(A / "data/wide.parquet")

# ---- 03 scaling (base models), 2x3, short titles, stats in-panel
OLL2 = ["oll2_mmlu_pro", "oll2_bbh", "oll2_gpqa", "oll2_math_l5", "oll2_musr", "oll2_ifeval"]
NAMES = {"oll2_mmlu_pro": "MMLU-Pro", "oll2_bbh": "BBH", "oll2_gpqa": "GPQA", "oll2_math_l5": "MATH L5", "oll2_musr": "MuSR", "oll2_ifeval": "IFEval"}
base = w[(w.kind == "base") & ~w.is_finetune]
fig, ax = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for a, t in zip(ax.flat, OLL2):
    d = base[[t, "logN_active", "year"]].dropna()
    sc = a.scatter(d.logN_active, d[t], c=d.year, cmap="viridis", s=10, vmin=2021.5, vmax=2025.2, linewidths=0)
    r = S["scaling_oll2_base"][t]
    a.set_title(NAMES[t], loc="left", fontweight="bold", color=INK)
    a.text(.02, .97, f"+{r['per_decade_N']:.1f} / 10x N\n+{r['per_year']:.1f} / year\nR² {r['r2']:.2f}, n={r['n']}", transform=a.transAxes,
           va="top", fontsize=8, color=MUTED)
for a in ax[1]:
    a.set_xlabel("log10 non-embedding params")
for a in ax[:, 0]:
    a.set_ylabel("OLL v2 score (0 = chance)")
fig.colorbar(sc, ax=ax, label="release year", shrink=.8)
fig.suptitle("Scores rise with size, but newer recipes shift the whole curve up (base models)", x=.02, ha="left", fontsize=11)
plt.savefig(F / "03_scaling_oll2_base.png", bbox_inches="tight")
plt.close()

# ---- 06 MoE alpha: dot + 90% CI
ma = pd.DataFrame(S["moe_alpha"]).T
ma["lo"] = ma.ci90.map(lambda x: x[0])
ma["hi"] = ma.ci90.map(lambda x: x[1])
ma = ma.sort_values("alpha_active")
fig, a = plt.subplots(figsize=(7.5, 5))
y = np.arange(len(ma))
src = np.where(ma.index.str.startswith("aa_"), C2, np.where(ma.index.str.startswith("oll2"), C1, C3))
a.hlines(y, ma.lo, ma.hi, color=src, lw=2)
a.scatter(ma.alpha_active.astype(float), y, color=src, s=30, zorder=3)
a.set_yticks(y, [f"{i}  (MoE n={int(r.n_moe)})" for i, r in ma.iterrows()])
a.set_xlim(-.05, 1.05)
a.set_xlabel("α in N_eff = N_active^α · N_total^(1−α)\n0 = total params explain scores · 1 = active params do")
for c, l in ((C1, "OLL v2 (2023–25)"), (C3, "pooled MMLU (all eras)"), (C2, "Artificial Analysis (2025–26 frontier)")):
    a.scatter([], [], color=c, label=l)
a.legend(loc="lower right", fontsize=8, frameon=False)
a.set_title("MoE: active or total parameters? (90% CI)", loc="left")
plt.tight_layout()
plt.savefig(F / "06_moe_alpha.png")
plt.close()

# ---- 13 ranking: honest MAE by scheme for selected models
rk = pd.read_csv(A / "data/ranking.csv", index_col=0)
r = pd.read_parquet(A / "data/cv_results.parquet")
r = r[r.mae < 100]
g = r.groupby(["model", "scheme"]).mae.mean().unstack()
sel = ["M0 size-only linear", "M1 IRT-core (linear latent)", "M9 IRT-full, year clipped", "M11 LightGBM monotone",
       "M12 IRT-core(clip) + GBM residual", "M14 ens(M9, M11, M13)", "M23 ens(M21, M11, M13)"]
sel = [s for s in sel if s in g.index]
fig, a = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(sel))
for i, (sch, c, lab) in enumerate((("org5", C1, "leave-labs-out"), ("time", C2, "future (≥2024.5)"), ("size", C3, "larger (≥7B)"))):
    v = g.loc[sel, sch]
    a.bar(x + (i - 1) * .27, v, .25, color=c, label=lab)
a.set_xticks(x, [s.replace(" (linear latent)", "").replace(", year clipped", " clip") for s in sel], rotation=20, ha="right")
a.set_ylabel("MAE (score points, mean of 8 targets)")
a.legend(frameon=False, ncol=3, loc="upper right")
a.set_title("Honest validation: ensembles of a scaling prior + monotone trees win; M23 needs a known lab", loc="left")
plt.tight_layout()
plt.savefig(F / "13_ranking.png")
plt.close()

# ---- 14 predicted vs actual, M14 leave-labs-out
import models as M  # noqa: E402
wm = M.load()
P = np.load(A / "data/cv_preds.npy", allow_pickle=True).item()["org5|M14 ens(M9, M11, M13)"]
Y = wm[M.TARGETS].values
fig, ax = plt.subplots(2, 4, figsize=(13, 6.3))
for j, (a, t) in enumerate(zip(ax.flat, M.TARGETS)):
    k = np.isfinite(Y[:, j])
    a.scatter(Y[k, j], P[k, j], s=7, color=C1, alpha=.5, linewidths=0)
    lo, hi = np.nanmin(Y[k, j]), np.nanmax(Y[k, j])
    a.plot([lo, hi], [lo, hi], color=MUTED, lw=.8)
    e = P[k, j] - Y[k, j]
    r2 = 1 - (e ** 2).sum() / ((Y[k, j] - Y[k, j].mean()) ** 2).sum()
    a.set_title(t, loc="left", fontsize=9)
    a.text(.03, .95, f"MAE {np.abs(e).mean():.1f}\nR² {r2:.2f}\nn {k.sum()}", transform=a.transAxes, va="top", fontsize=8, color=MUTED)
    if j >= 4:
        a.set_xlabel("actual")
    if j % 4 == 0:
        a.set_ylabel("predicted (lab held out)")
fig.suptitle("M14 predictions for labs never seen in training (GroupKFold by org)", x=.02, ha="left")
plt.tight_layout()
plt.savefig(F / "14_pred_vs_actual.png")
plt.close()
print("ok")

# ---- 12 exchange rates (identifiable features only: present in >= 10 labs among target-bearing models)
er = pd.read_csv(A / "data/exchange_rates.csv")
wm2 = M.load()
lowid = [f for f in ["mla", "mtp", "multimodal", "qk_norm", "k_reasoning"] if wm2[wm2[f] > 0].org.nunique() < 10]
er = er[~er.feature.isin(lowid + ["moe_alpha_active", "yr", "k_instruct", "k_reasoning", "finetune"])].sort_values("decades_N")
fig, a = plt.subplots(figsize=(8.5, 5.5))
y = np.arange(len(er))
col = np.where(er.sig, C1, "#a7adb5")
a.hlines(y, 10 ** er.ci_lo.clip(-1.5, 1.5), 10 ** er.ci_hi.clip(-1.5, 1.5), color=col, lw=2.2)
a.scatter(10 ** er.decades_N, y, color=col, s=30, zorder=3)
for yi, (_, r) in zip(y, er.iterrows()):
    a.text(10 ** 1.62, yi, f"{10 ** r.decades_N:.2f}x", va="center", fontsize=8, color=INK if r.sig else MUTED)
a.axvline(1, color=INK, lw=.8)
a.set_xscale("log")
a.set_xlim(10 ** -1.5, 10 ** 1.9)
a.set_yticks(y, er.label)
a.set_xlabel("equivalent multiplier on parameter count (90% CI, bootstrap over labs)")
a.set_title("What an architecture choice is worth in parameters\n(blue = 90% CI excludes 1x; rare features omitted)",
            loc="left", fontsize=10)
plt.tight_layout()
plt.savefig(F / "12_exchange_rates.png")
plt.close()
print("lowid", lowid)
