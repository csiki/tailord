"""One-image summary: which runtime-model upgrades improve decode-step prediction, and where (held-out designs).

PYTHONPATH=archdb/.pylib .venv/bin/python scripts/hwopt/rt_figure.py [out.png]
Inputs: data/hwopt/rt/{eval.parquet, steps.parquet, kernels.parquet, holdout.json, rows_eval.json, extras.json}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
sys.path.insert(0, str(ROOT))
D_ = ROOT / "data/hwopt/rt"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else D_ / "runtime_model_upgrades.png"

SURF, INK, INK2, MUTED, GRID = "#161615", "#f0efec", "#c3c2b7", "#8d8c85", "#2c2c2a"
S1, S2, S3, S4, S7, RED = "#3987e5", "#d95926", "#199e70", "#c98500", "#9085e9", "#e66767"
TILE = "#222221"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
})

E = pd.read_parquet(D_ / "eval.parquet")
S = pd.read_parquet(D_ / "steps.parquet")
ladder = json.loads((D_ / "ladder.json").read_text())
LV = [k for k, _ in ladder]
LBL = dict(ladder)
hold = {p["name"]: p for p in json.loads((D_ / "holdout.json").read_text())}
if (D_ / "moe_sets.json").exists():
    for p in json.loads((D_ / "moe_sets.json").read_text()):
        if p["set"] == "holdout":
            hold[p["name"]] = dict(p, size="MoE" if "E" in p["design"] else "wide GDN", aligned=p["design"]["d"] % 512 == 0)
extras = json.loads((D_ / "extras.json").read_text()) if (D_ / "extras.json").exists() else {}


def err(e, c):
    return (e[c] / e.meas - 1) * 100


H = E[E.split == "holdout"].copy()
H["name"] = H.tag.str.replace("rt_", "").str.replace("_32k", "")
H["size"] = H.name.map(lambda n: hold.get(n, {}).get("size", "?"))
H["shape"] = H.name.map(lambda n: "aligned" if hold.get(n, {}).get("aligned") else "odd")
H["ctx"] = np.where(H.depth >= 32768, "32k", "4k")
mape = {c: err(H, c).abs().mean() for c in LV}
mx = {c: err(H, c).abs().max() for c in LV}
best = min(LV[1:], key=lambda c: mape[c])

fig = plt.figure(figsize=(21, 15.5))
gs = GridSpec(4, 12, figure=fig, height_ratios=[0.3, 1.15, 1.05, 1.0], hspace=0.62, wspace=1.6,
              left=0.1, right=0.98, top=0.905, bottom=0.06)
fig.text(0.1, 0.962, "Runtime model upgrades · RTX 3090 Ti decode · tested on unseen architectures", fontsize=19, weight="semibold")
nh = H.name.nunique()
fig.text(0.1, 0.937, f"{nh} held-out random designs ({len(H)} decode steps: plain + MTP-3, 4k and 32k context) never used in any fit · "
         f"training = {S[~S.tag.str.startswith('rt_')].tag.nunique()} captures ({S[S.tag.str.startswith('rtcal_')].tag.nunique()}-design calibration sweep + Qwen3.5 checkpoints, pilot variants, op-best)",
         fontsize=10.5, color=INK2)

# KPI tiles
k = [(f"{mape['M0']:.1f}%", "op-model today, held-out MAPE", f"max {mx['M0']:.0f}% · bias {err(H, 'M0').mean():+.1f}%"),
     (f"{mape[best]:.1f}%", f"best upgrade stack ({best}), MAPE", f"max {mx[best]:.0f}% · bias {err(H, best).mean():+.1f}%"),
     (f"{mape['M0'] / mape[best]:.1f}×", "error reduction on unseen designs", f"{LBL[best].lstrip('+ ')}"),
     (f"{err(H, best + '_asrun').abs().mean():.1f}%", "same, kernel configs as-run", "isolates config prediction"),
     (extras.get("rows_kpi", "–"), "row-batched passes R 16–128", extras.get("rows_kpi_sub", "")),
     (extras.get("acc_kpi", "–"), "MTP acceptance (tokens/cycle)", extras.get("acc_kpi_sub", ""))]
for i, (big, lab, sub) in enumerate(k):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=TILE, edgecolor="none", clip_on=False))
    ax.text(0.07, 0.64, big, fontsize=21, weight="semibold", transform=ax.transAxes, va="center")
    ax.text(0.07, 0.32, lab, fontsize=9.3, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.12, sub, fontsize=8, color=MUTED, transform=ax.transAxes, va="center")

# A: ladder
ax = fig.add_subplot(gs[1, 0:7])
x = np.arange(len(LV))
tr = E[E.split.isin(["train", "cal"])]
ax.bar(x - 0.2, [mape[c] for c in LV], 0.36, color=[MUTED if c == "M0" else S1 for c in LV], label="held-out (unseen designs)")
ax.bar(x + 0.2, [err(tr, c).abs().mean() for c in LV], 0.36, color="#3a3a37", label="training captures (in-sample)")
ax.scatter(x - 0.2, [mx[c] for c in LV], marker="_", s=260, color=S2, linewidth=2.2, zorder=4, label="held-out worst step")
asr = [err(H, c + "_asrun").abs().mean() if c + "_asrun" in H else np.nan for c in LV]
ax.scatter(x - 0.2, asr, s=46, facecolor="none", edgecolor=S4, linewidth=1.6, zorder=5, label="held-out, kernel configs as-run")
for xi, c in zip(x, LV):
    ax.text(xi - 0.2, max(mape[c], asr[list(LV).index(c)] if asr[list(LV).index(c)] == asr[list(LV).index(c)] else 0) + 2.2,
            f"{mape[c]:.1f}", ha="center", fontsize=8.5, weight="semibold")
ax.set_xticks(x)
SHORT = dict(M0="op-model\ntoday", M1="+ kernel\nlist", M2="+ family\nη, floor", M3="+ latency\n+ bandwidth", M4="+ waves /\ngrid fill",
             M5="+ mixer\nmodels", M6="+ GBDT\nresidual")
ax.set_xticklabels([f"{c}\n{SHORT.get(c, c)}" for c in LV], fontsize=8.3)
ax.set_ylabel("decode-step |error|, %")
ax.set_ylim(0, max(max(mx.values()), 10) * 1.12)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=2)
ax.set_title("A · Each upgrade, cumulative: mean |error| on unseen designs (bars) and worst case (–)")

# B: predicted vs measured
ax = fig.add_subplot(gs[1, 7:12])
cols = {"tiny": S3, "small": S1, "mid": S7, "large": S2, "MoE": S4, "wide GDN": RED}
for sz, c in cols.items():
    h = H[H["size"] == sz]
    ax.scatter(h.meas, h["M0"], s=28, facecolor="none", edgecolor=c, alpha=0.55, linewidth=1.1)
    ax.scatter(h.meas, h[best], s=34, color=c, edgecolor=SURF, linewidth=1, label=sz, zorder=3)
lim = [H.meas.min() * 0.8, H.meas.max() * 1.25]
xx = np.array(lim)
ax.plot(xx, xx, color=INK2, lw=1)
ax.fill_between(xx, xx * 0.9, xx * 1.1, color="#ffffff", alpha=0.05)
ax.fill_between(xx, xx * 0.95, xx * 1.05, color="#ffffff", alpha=0.06)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("measured decode step, ms")
ax.set_ylabel("predicted, ms")
ax.legend(title=None, loc="upper left", ncol=3)
ax.text(0.98, 0.04, f"hollow = M0 · filled = {best}\nbands ±5 %, ±10 %", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
ax.set_title("B · Predicted vs measured, held-out steps")

# C: heatmap by stratum
ax = fig.add_subplot(gs[2, 0:5])
strata = [("all held-out", H)] + [(f"size: {s}", H[H["size"] == s]) for s in ("tiny", "small", "mid", "large")] + \
         [("MoE (8–128 experts)", H[H["size"] == "MoE"]), ("GDN nv 48–64 (runner fixed)", H[H["size"] == "wide GDN"])] + \
         [("shape: aligned (512)", H[H["shape"] == "aligned"]), ("shape: odd", H[H["shape"] == "odd"]),
          ("plain decode", H[H.sc == "plain"]), ("MTP-3 cycle", H[H.sc == "k3"]), ("context 32k", H[H.ctx == "32k"]),
          ("train: Qwen + variants", E[E.split == "train"]), ("train: calibration sweep", E[E.split == "cal"])]
strata = [(n, d) for n, d in strata if len(d)]
M = np.array([[err(d, c).abs().mean() for c in LV] for _, d in strata])
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("e", ["#13324f", "#1c5cab", "#5598e7", "#e8b04a", "#e66767"])
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=max(20, np.nanpercentile(M, 95)), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8, color=INK)
ax.set_xticks(range(len(LV)))
ax.set_xticklabels(LV)
ax.set_yticks(range(len(strata)))
ax.set_yticklabels([f"{n}  (n={len(d)})" for n, d in strata], fontsize=8.5)
ax.grid(False)
ax.axhline(len(strata) - 2.5, color=SURF, lw=3)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7.5, colors=INK2)
ax.set_title("C · Mean |error| % by architecture group and model level")

# D: per kernel family, held-out, time-weighted
ax = fig.add_subplot(gs[2, 6:9])
fam = extras.get("fam_err", {})
if fam:
    names = list(fam)
    y = np.arange(len(names))[::-1]
    CAP = 60
    ax.barh(y + 0.18, [min(CAP, fam[n]["M1"]) for n in names], 0.34, color="#4a4a46", label="M1 global constants")
    ax.barh(y - 0.18, [min(CAP, fam[n]["best"]) for n in names], 0.34, color=S1, label=f"{fam[names[0]].get('best_name', best)}")
    for yi, n in zip(y, names):
        for v, dy in ((fam[n]["M1"], 0.18), (fam[n]["best"], -0.18)):
            ax.text(min(CAP, v) + 0.8, yi + dy, f"{v:.0f}" + ("›" if v > CAP else ""), va="center", fontsize=7.3, color=INK2)
    ax.set_xlim(0, CAP + 8)
    ax.set_yticklabels([])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}  ·  {fam[n]['share']:.0%}" for n in names], fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time-weighted |error| per kernel, %  (· share of step time)")
    ax.legend(loc="upper right", fontsize=7.5)
ax.set_title("D · Where the error lives: kernel families")

# E: calibration sweep + config decomposition
ax = fig.add_subplot(gs[2, 9:12])
bars = [("M5 without\nsweep", err(H, "M5_nosweep").abs().mean(), "#3a3a37"), ("M5 with\nsweep", mape["M5"], S1),
        ("M6 without\nsweep", err(H, "M6_nosweep").abs().mean(), "#3a3a37"), ("M6 with\nsweep", mape["M6"], S1)]
ax.bar(range(4), [b[1] for b in bars], color=[b[2] for b in bars], width=0.6)
for i, b in enumerate(bars):
    ax.text(i, b[1] + 0.3, f"{b[1]:.1f}", ha="center", fontsize=8.5, weight="semibold")
ax.set_xticks(range(4))
ax.set_xticklabels([b[0] for b in bars], fontsize=8)
ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out MAPE, %")
ax.set_ylim(0, max(b[1] for b in bars) * 1.25)
ax.set_title(f"E · Value of the {S[S.tag.str.startswith('rtcal_')].tag.nunique()}-design calibration sweep")

# F: rows
ax = fig.add_subplot(gs[3, 0:4])
rows = pd.DataFrame(json.loads((D_ / "rows_eval.json").read_text())) if (D_ / "rows_eval.json").exists() else pd.DataFrame()
rh = rows[rows["size"] != "train"] if len(rows) else rows
if len(rh):
    for m, c, lab in (("R0", MUTED, "R0 op-model today"), ("R1", RED, "R1 kernel model extrapolated"), ("R2", S4, "R2 η(R) table, 1 stack"),
                      ("R3", S1, "R3 shape-aware η(R), leave-one-out")):
        g = rh.assign(e=(rh[m] / rh.meas - 1).abs() * 100).groupby("R").e
        Rs = np.array(sorted(rh.R.unique()))
        ax.plot(Rs, g.mean().loc[Rs].clip(upper=78), color=c, lw=2.2, marker="o", ms=5, label=lab)
        if m == "R3":
            for r_, v in zip(Rs, g.mean().loc[Rs]):
                ax.text(r_, v - 4.5, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64, 128])
    ax.set_xticklabels([1, 4, 16, 32, 64, 128])
    if (D_ / "moe_rows_eval.json").exists():
        me = pd.DataFrame(json.loads((D_ / "moe_rows_eval.json").read_text()))
        g = me.groupby("R").err.apply(lambda x: x.abs().mean())
        ax.plot(g.index, g.values, color=S4, lw=2, ls=(0, (4, 2)), marker="s", ms=4, label="MoE experts, η(R) table, leave-one-out")
        ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(0, 80)
    ax.set_xlabel("rows per weight pass R (drafts × streams × loops)")
    ax.set_ylabel("mean |error| of the weight pass, %")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.98, 0.94, f"dense: {rh.name.nunique()} held-out stacks · MoE: 8 shapes · R1 clipped", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
ax.set_title("F · Row-batched passes (streams / loops / drafts)")

# G: what-ifs: fused stack + acceptance
ax = fig.add_subplot(gs[3, 4:8])
fu = extras.get("fused", [])
if fu:
    Rs = [f["R"] for f in fu]
    xi = np.arange(len(Rs))
    ax.bar(xi - 0.2, [f["old"] for f in fu], 0.36, color=MUTED, label="'fused' stack as assumed")
    ax.bar(xi + 0.2, [f["new"] for f in fu], 0.36, color=S1, label="+ measured dependency hop (8.6 µs)")
    ax.axhline(0, color=INK2, lw=0.8)
    for a, f in zip(xi, fu):
        ax.text(a - 0.2, f["old"] - 4, f"{f['old']:+.0f}", ha="center", fontsize=8, va="top")
        ax.text(a + 0.2, f["new"] + (2 if f["new"] >= 0 else -4), f"{f['new']:+.0f}", ha="center", fontsize=8, va="bottom" if f["new"] >= 0 else "top")
    ax.set_xticks(xi)
    ax.set_xticklabels([f"R={r}" for r in Rs])
    ax.set_ylim(-55, 20)
    ax.set_ylabel("error vs measured fused pass, %")
    ax.legend(loc="upper left", fontsize=8, ncol=1)
    ax.set_ylim(-55, 30)
    ax.grid(axis="x", visible=False)
ax.set_title("G · What-if stack: fused persistent weight pass")

# H: search impact
ax = fig.add_subplot(gs[3, 8:12])
sq = extras.get("search_q", [])
if sq:
    xi = np.arange(len(sq))
    ax.bar(xi - 0.2, [q["q_cur"] for q in sq], 0.36, color=MUTED, label="11-17 search (op-model today)")
    ax.bar(xi + 0.2, [q["q_v2"] or 0 for q in sq], 0.36, color=S1, label="re-run with v2 (15 min)")
    for a, q in zip(xi, sq):
        ax.text(a - 0.2, q["q_cur"] + 0.4, f"{q['q_cur']:.1f}", ha="center", fontsize=8)
        ax.text(a + 0.2, (q["q_v2"] or 0) + 0.4, f"{q['q_v2']:.1f}", ha="center", fontsize=8, weight="semibold")
        ax.text(a - 0.2, 44.5, f"really\n{q['real']:.0f}\ntok/s", ha="center", fontsize=8, color=SURF, weight="semibold", va="bottom")
    ax.set_xticks(xi)
    ax.set_xticklabels([f"≥{q['speed']} tok/s" for q in sq])
    ax.set_ylim(40, 68)
    ax.axhline(43.4, color=MUTED, lw=1, ls=(0, (4, 3)))

    ax.set_ylabel("best predicted quality at the speed")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("'really' = old pick re-scored by v2 · dashed = Qwen3.5-4B (43.4) · MoE routing ρ = 0.6 (35B)", fontsize=8, color=MUTED)
ax.set_title("H · What it changes in the architecture search")

fig.savefig(OUT, dpi=150)
print(OUT, {c: round(mape[c], 2) for c in LV}, "best", best)
