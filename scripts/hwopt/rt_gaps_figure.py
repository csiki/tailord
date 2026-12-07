"""Companion figure to runtime_model_upgrades.png: closing the runtime-model gaps (plan/RUNTIME_GAPS.md, 2026-11-21).

.venv/bin/python scripts/hwopt/rt_gaps_figure.py [out.png]
Inputs: data/hwopt/rt/{kcheck.json, group_eval_c.json, moe_rho.json, mem/*.json, mem_fit.json}, data/hwopt/acc/acc_fit.json,
        data/hwopt/opmodel/picks_{v2,v3,v3shared}.json
"""
import glob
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
D_ = ROOT / "data/hwopt/rt"
OP = ROOT / "data/hwopt/opmodel"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else D_ / "runtime_gaps.png"

SURF, INK, INK2, MUTED, GRID = "#161615", "#f0efec", "#c3c2b7", "#8d8c85", "#2c2c2a"
S1, S2, S3, S4, S7, RED = "#3987e5", "#d95926", "#199e70", "#c98500", "#9085e9", "#e66767"
TILE = "#222221"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 22, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
})


def sub(ax, s):
    ax.text(0, 1.012, s, transform=ax.transAxes, fontsize=8.4, color=MUTED, va="bottom")


Kc = pd.DataFrame(json.loads((D_ / "kcheck.json").read_text()))
G = pd.read_json(D_ / "group_eval_c.json")
acc = json.loads((ROOT / "data/hwopt/acc/acc_fit.json").read_text())
rho = json.loads((D_ / "moe_rho.json").read_text())
gh = G[(G.set == "holdout") & ((G.P > 1) | (G.K > 1))]

fig = plt.figure(figsize=(21, 15.5))
gs = GridSpec(4, 12, figure=fig, height_ratios=[0.3, 1.05, 1.05, 1.0], hspace=0.66, wspace=1.7,
              left=0.07, right=0.98, top=0.905, bottom=0.06)
fig.text(0.07, 0.962, "Closing the runtime-model gaps · loops, streams, draft depth, acceptance, MoE routing, memory layers",
         fontsize=19, weight="semibold")
fig.text(0.07, 0.937, "every number on held-out designs or checkpoints never used in the fit it tests · RTX 3090 Ti timing "
         "(acceptance / routing on the A6000: hardware independent)", fontsize=10.5, color=INK2)

kh = Kc[Kc.split == "holdout"]
k1 = kh[kh.sc == "k1"].M5_err.abs().mean()
lomo = pd.DataFrame(acc["lomo"])
lomo1 = lomo[lomo["T"] == 1.0]
mf = json.loads((D_ / "mem_fit.json").read_text()) if (D_ / "mem_fit.json").exists() else {}
tiles = [(f"39% → {k1:.0f}%", "MTP-1 cycles, held-out", "B = 2 GEMV family refit on today's kernels"),
         (f"11.6% → {gh.errc.abs().mean():.1f}%", "loops × streams, held-out", f"{len(gh)} grouped cycles, frontier designs"),
         (f"{lomo1.err_prior.abs().mean():.0f}% → {lomo1.err.abs().mean():.0f}%", "tokens/cycle at T = 1",
          "leave-one-model-out, 5 checkpoints"),
         (f"ρ {rho['4']['rho_draft']:.2f} / {rho['4']['rho_stream']:.2f}", "MoE routing, drafts / streams",
          "35B, 4 rows: correlated vs independent"),
         ("23% → 8%", "product-key memory layer", "4 shapes × 7 row counts, leave-one-shape-out"),
         ("+0.9%", "host gap per cycle", "11.5 µs + 0.27 %, 197 runs")]
for i, (big, lab, s) in enumerate(tiles):
    ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=TILE, edgecolor="none", clip_on=False))
    ax.text(0.07, 0.64, big, fontsize=19, weight="semibold", transform=ax.transAxes, va="center")
    ax.text(0.07, 0.32, lab, fontsize=9.3, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.12, s, fontsize=8, color=MUTED, transform=ax.transAxes, va="center")

# A: k-sweep
ax = fig.add_subplot(gs[1, 0:4])
order = ["plain", "k1", "k2", "k3", "k5", "k7"]
before = dict(plain=3.6, k1=42.1, k2=3.6, k3=3.2, k5=4.7, k7=5.5)       # first refit, before the B = 2 family fix (log)
after = kh.groupby("sc").M5_err.apply(lambda x: x.abs().mean()).reindex(order)
op = kh.groupby("sc").M0_err.apply(lambda x: x.abs().mean()).reindex(order)
x = np.arange(len(order))
ax.bar(x - 0.27, op.values, 0.26, color=MUTED, label="op-model today")
ax.bar(x, [before[o] for o in order], 0.26, color=S2, label="v2 before")
ax.bar(x + 0.27, after.values, 0.26, color=S3, label="v2 after")
for xi, v in zip(x, after.values):
    ax.text(xi + 0.27, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, ["plain", "MTP-1", "MTP-2", "MTP-3", "MTP-5", "MTP-7"])
ax.set_ylabel("held-out |error| %")
ax.set_title("A · draft depth: the MTP-1 blind spot")
sub(ax, f"{kh.tag.nunique()} held-out designs re-captured at 5 depths")
ax.legend(loc="upper right")

# B: grouped scatter
ax = fig.add_subplot(gs[1, 4:8])
lim = [0, max(gh.meas.max(), gh.v2c.max()) * 1.08]
ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
ax.fill_between(lim, [l * 0.9 for l in lim], [l * 1.1 for l in lim], color=GRID, alpha=0.5, lw=0)
for m, c in (("plt", S1), ("indep", S7)):
    q = gh[gh["mode"] == m]
    ax.scatter(q.meas, q.v2, s=22, facecolor="none", edgecolor=c, alpha=0.45, lw=0.8)
    ax.scatter(q.meas, q.v2c, s=26, color=c, label=f"{'shared' if m == 'plt' else 'per-loop'} state · {q.errc.abs().mean():.1f}%")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel("measured cycle ms (grouped harness)")
ax.set_ylabel("v2 predicted ms")
ax.set_title("B · loops × streams on frontier designs")
sub(ax, "open = kernel model alone · filled = + calibration-fitted correction · band ±10 %")
ax.legend(loc="upper left")

# C: rounds
ax = fig.add_subplot(gs[1, 8:12])
rounds = ["R1 harness\nartifacts", "R2 fixed\nharness", "R3 + frontier\ncalibration", "R3 + step\ncorrection"]
plt_v = [15.5, 11.1, 6.7, gh[gh["mode"] == "plt"].errc.abs().mean()]
ind_v = [22.0, 18.1, 10.5, gh[gh["mode"] == "indep"].errc.abs().mean()]
x = np.arange(4)
ax.bar(x - 0.18, plt_v, 0.34, color=S1, label="shared loop state (PLT)")
ax.bar(x + 0.18, ind_v, 0.34, color=S7, label="per-loop state (Inkling-2)")
ax.axhline(6, color=S3, lw=1, ls="--")
ax.text(3.45, 6.4, "keep ≤ 6 %", color=S3, fontsize=8, ha="right")
ax.axhline(10, color=RED, lw=1, ls=":")
ax.text(3.45, 10.4, "refit > 10 %", color=RED, fontsize=8, ha="right")
ax.set_xticks(x, rounds, fontsize=8.5)
ax.set_ylabel("held-out grouped |error| %")
ax.set_title("C · how the loop/stream model got there")
sub(ax, "R1: identical rows (MoE union = k), unbounded loop residual · R3: search region added to calibration")
ax.legend(loc="upper right")

# D/E: acceptance
tab = pd.DataFrame(acc["table"])
cols = {"0.8B": MUTED, "2B": S4, "4B": S2, "9B": S1, "35B": S7}
for j, T in enumerate((0.0, 1.0)):
    ax = fig.add_subplot(gs[2, 4 * j:4 * j + 4])
    for m, c in cols.items():
        q = tab[(tab.model == m) & (tab.temperature == T)].sort_values("k")
        if q.empty:
            continue
        ax.plot(q.k, q["mean"], color=c, lw=1.6, marker="o", ms=4, label=m)
        ax.fill_between(q.k, q.p10, q.p90, color=c, alpha=0.08, lw=0)
    cur = acc["pooled"][str(T)]["curve"]
    ks = np.arange(1, 8)
    pooled = [1 + sum(np.prod(cur[:i + 1]) for i in range(k)) for k in ks]
    prior = [sum(0.71 ** i for i in range(k + 1)) for k in ks]
    ax.plot(ks, pooled, color=INK, lw=2.4, label="pooled fit (used)")
    ax.plot(ks, prior, color=RED, lw=1.4, ls="--", label="old prior p = 0.71")
    ax.set_xlabel("drafts per cycle k")
    ax.set_ylabel("tokens per cycle")
    ax.set_title(f"{'D' if j == 0 else 'E'} · MTP acceptance, {'greedy' if T == 0 else 'T = 1 sampling'}")
    l = lomo[lomo["T"] == T]
    sub(ax, f"24 contexts × prose/code/math/chat, 4k + 32k · LOMO {l.err.abs().mean():.0f} % vs prior {l.err_prior.abs().mean():.0f} %")
    ax.set_ylim(1.4, 4.5)
    if j == 0:
        ax.legend(loc="upper left", ncol=2)

# F: routing
ax = fig.add_subplot(gs[2, 8:12])
ws = sorted(int(w) for w in rho)
ax.plot(ws, [rho[str(w)]["rho_draft"] for w in ws], color=S2, lw=2, marker="o", label="consecutive tokens (drafts)")
ax.plot(ws, [rho[str(w)]["rho_stream"] for w in ws], color=S1, lw=2, marker="o", label="different contexts (streams)")
for w in ws:
    L_ = rho[str(w)]["rho_draft_layers"]
    ax.plot([w, w], [min(L_), max(L_)], color=S2, alpha=0.35, lw=5)
ax.axhline(1, color=MUTED, lw=1, ls="--")
ax.text(8, 1.01, "independent", color=MUTED, fontsize=8, ha="right", va="bottom")
ax.set_ylim(0, 1.1)
ax.set_xlabel("rows sharing one expert pass")
ax.set_ylabel("ρ = extra experts / independent extra")
ax.set_title("F · MoE routing correlation (Qwen3.6-35B-A3B)")
sub(ax, "16 contexts × 128 tokens × 40 layers · bars = layer range")
ax.legend(loc="lower left")

# G: memory layer
ax = fig.add_subplot(gs[3, 0:4])
rows = []
for f in glob.glob(str(D_ / "mem/*.json")):
    for R, v in json.loads(Path(f).read_text()).items():
        rows.append(v)
M = pd.DataFrame(rows)
c = mf.get("coef", [105, 1.724, 0.813])
for (d, s), q in M.groupby(["d", "slots"]):
    q = q.sort_values("R")
    col = {896: S4, 1536: S3, 2304: S1, 3072: S7}[d]
    ax.plot(q.R, q.us, color=col, marker="o", ms=4, lw=1.6, label=f"d {d}, {s // 1024}k slots")
    ax.plot(q.R, c[0] + c[1] * q.key_mb + c[2] * q.R * q.d / 1e3, color=col, ls="--", lw=1)
ax.plot([1, 64], [158 + 1.8, 158 + 1.8 * 64], color=RED, lw=1.4, ls=":", label="old one-shape constant")
ax.set_xscale("log", base=2)
ax.set_xlabel("rows R")
ax.set_ylabel("µs per memory layer")
ax.set_title("G · product-key memory layer")
sub(ax, "solid = measured · dashed = fitted a + b·key MB + c·R·d")
ax.legend(loc="upper left", fontsize=7.8)

# H: search picks
ax = fig.add_subplot(gs[3, 4:8])
pv2 = json.loads((OP / "picks_v2.json").read_text())
p3 = json.loads((OP / "picks_v2_v3.json").read_text()) if (OP / "picks_v2_v3.json").exists() else {}
p3s = json.loads((OP / "picks_v2_v3shared.json").read_text()) if (OP / "picks_v2_v3shared.json").exists() else {}
sp = list(pv2)
x = np.arange(len(sp))
ax.bar(x - 0.27, [pv2[s]["q"] for s in sp], 0.26, color=MUTED, label="v2 search (11-20)")
if p3:
    ax.bar(x, [p3[s]["q"] for s in sp], 0.26, color=S3, label="v3 search · per-loop state (default)")
if p3s:
    ax.bar(x + 0.27, [p3s[s]["q"] for s in sp], 0.26, color=S1, label="v3 · shared loop state (sensitivity)")
lo = min([pv2[s]["q"] for s in sp] + [p3[s]["q"] for s in p3] + [p3s[s]["q"] for s in p3s]) - 3
for i, s in enumerate(sp):
    for off, P_ in ((0, p3), (0.27, p3s)):
        if s in P_:
            r = P_[s]
            lab = f"d{int(r['d'])}" + (f" E{int(r['E'])}" if r["E"] else "") + f"\nK{int(r['K'])} P{int(r['P'])} k{int(r['k'])}"
            ax.text(i + off, r["q"] + 0.15, lab, ha="center", fontsize=6.3, color=INK2)
ax.set_ylim(lo, None)
ax.set_xticks(x, [f"≥ {s} tok/s" for s in sp])
ax.set_ylabel("predicted capability q")
ax.set_title("H · 15-min search rerun with every gap closed")
sub(ax, "v3 = all fixes · predicted capability per speed target")
ax.legend(loc="upper right", fontsize=7.5)

# I: final picks, predicted vs measured
ax = fig.add_subplot(gs[3, 8:12])
pm = json.loads((D_ / "v3_picks_measured.json").read_text())
sp = list(pm)
x = np.arange(len(sp))
ax.bar(x - 0.2, [pm[s]["pred_tok_s"] for s in sp], 0.38, color=S1, label="search predicted")
ax.bar(x + 0.2, [pm[s]["proj_tok_s"] for s in sp], 0.38, color=S3, label="measured cycle (real routing)")
for i, s in enumerate(sp):
    tgt = int(s)
    ax.plot([i - 0.42, i + 0.42], [tgt, tgt], color=RED if pm[s]["proj_tok_s"] < tgt else INK2, lw=1.4, ls="--")
    e = pm[s]["proj_tok_s"] / pm[s]["pred_tok_s"] * 100 - 100
    ax.text(i + 0.2, pm[s]["proj_tok_s"] + 12, f"{pm[s]['proj_tok_s']:.0f}\n{e:+.0f}%", ha="center", fontsize=8,
            color=RED if pm[s]["proj_tok_s"] < tgt else INK)
ax.set_xticks(x, [f"≥ {s}" for s in sp])
ax.set_ylabel("tok/s (predicted tokens per cycle)")
ax.set_ylim(0, max(pm[s]["pred_tok_s"] for s in sp) * 1.18)
ax.set_title("I · final picks on the 3090 Ti")
sub(ax, "dashed = speed target · ≥194: dense, 32 rows/pass = unfused row path (v2 −19 %)")
ax.legend(loc="upper left", fontsize=8)

fig.savefig(OUT, dpi=150)
print(OUT)
