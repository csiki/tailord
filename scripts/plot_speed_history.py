#!/usr/bin/env python3
"""Qwen3.6-35B-A3B on the RTX 3090 Ti: decode speed per engine milestone -> docs/img/speed_history_35b.png.

Values are the measured numbers recorded in models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/REPORT.md,
docs/phase_b_qwen36_35b.md and docs/plan_2026-11-06.md (4k context, batch 1, GPU time). Milestones 1-4 ran at
boost clock; from 5 on the card is locked at 1860 MHz (the benchmark protocol), which costs ~10%.
Run with the system python3 (matplotlib).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/img/speed_history_35b.png"

for f in Path.home().joinpath(".local/share/fonts/brand").glob("Inter-*.ttf"):
    fm.fontManager.addfont(str(f))
FONT = "Inter" if any("Inter" in f.name for f in fm.fontManager.ttflist) else "DejaVu Sans"

# (short x label, greedy tok/s, T=1 tok/s, note)
M = [
    ("llama.cpp\nQ4_K_M", 155, 155, "baseline"),
    ("own engine\nCUDA graph +\nfused MoE GEMV", 260, 259, ""),
    ("MTP-3\nspeculative\ndecoding", 447, 346, ""),
    ("all-int4\ndense (GPTQ)", 571, 435, ""),
    ("clock lock\n1860 MHz\n(protocol)", 515, 370, ""),
    ("tensor-core\nMoE verify", 542, None, ""),
    ("exact spec.\nsampling\n(T > 0)", None, 438, ""),
    ("int4\nlm_head", 565, 457, ""),
    ("GDN replay2 +\nattention\npipelining", 591, None, ""),
    ("glue: combine,\nrouter, top-k,\nrow-split", 627, 470, ""),
    ("n-gram copy\ndrafts\n(OOPS_NGRAM=6)", 714, 464, ""),
]

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e7e6e2"
BLUE, ORANGE = "#2a78d6", "#eb6834"

mpl.rcParams.update({"font.family": FONT, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": MUTED, "text.color": INK})

fig = plt.figure(figsize=(14, 7.6), dpi=200, facecolor=SURF)
ax = fig.add_axes([0.065, 0.2, 0.80, 0.65], facecolor=SURF)
x = list(range(len(M)))

# boost-clock region
ax.axvspan(-0.5, 3.5, color="#f1f0ec", zorder=0, lw=0)
ax.text(1.5, 790, "boost clock (~2 GHz)", ha="center", va="top", fontsize=8.5, color=MUTED)
ax.text(7.0, 790, "locked 1860 MHz: every later step is a real kernel gain", ha="center", va="top", fontsize=8.5,
        color=MUTED)

# llama.cpp reference
ax.axhline(155, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(10.45, 160, "llama.cpp 155", ha="right", va="bottom", fontsize=8.5, color=MUTED)


def series(idx, color, label, dy, lab_every):
    pts = [(i, m[idx]) for i, m in enumerate(M) if m[idx] is not None]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=2.2, zorder=3, solid_capstyle="round", label=label)
    for i, y in pts:
        boost = i <= 3
        ax.scatter([i], [y], s=64, zorder=4, color=SURF if boost else color, edgecolor=color, linewidth=2)
        if (lab_every and not (dy < 0 and i == 0)) or i == len(M) - 1:
            ax.annotate(f"{y}", (i, y), xytext=(0, dy), textcoords="offset points", ha="center",
                        va="bottom" if dy > 0 else "top", fontsize=9, color=INK, fontweight="semibold")


series(1, BLUE, "greedy (T = 0), MTP-3", 9, True)
series(2, ORANGE, "sampling (T = 1), exact", -11, True)

# direct labels at the right end
ax.text(10.25, 714, "greedy", color=INK, fontsize=10, fontweight="semibold", va="center")
ax.text(10.25, 464, "T = 1", color=INK, fontsize=10, fontweight="semibold", va="center")
for y, c in ((714, BLUE), (464, ORANGE)):
    ax.plot([10.12, 10.22], [y, y], color=c, lw=2.2, solid_capstyle="round")

# step gains (greedy, locked segment)
for a, b in ((4, 5), (5, 7), (7, 8), (8, 9), (9, 10)):
    ya, yb = M[a][1], M[b][1]
    ax.annotate(f"+{(yb / ya - 1) * 100:.0f}%", ((a + b) / 2, (ya + yb) / 2), xytext=(0, 16),
                textcoords="offset points", ha="center", fontsize=8, color=BLUE)

ax.set_xlim(-0.5, 10.9)
ax.set_ylim(100, 800)
ax.set_xticks(x)
ax.set_xticklabels([f"{i + 1}\n{m[0]}" for i, m in enumerate(M)], fontsize=8.6, linespacing=1.15)
ax.tick_params(axis="x", length=0, pad=8)
ax.tick_params(axis="y", length=0, labelsize=9)
ax.set_yticks(range(100, 801, 100))
ax.grid(axis="y", color=GRID, lw=0.8)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.set_ylabel("decode tokens / s (batch 1, 4k context)", fontsize=9.5, color=INK2)
leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=9.5, handlelength=1.6)

# title + headline numbers
fig.text(0.065, 0.945, "Qwen3.6-35B-A3B on one RTX 3090 Ti: 155 → 714 tok/s", fontsize=17, fontweight="bold",
         color=INK)
fig.text(0.065, 0.905, "Decode speed after each engine milestone (int4 GPTQ, 4k context, batch 1). "
         "Hollow markers: boost clock; filled: locked 1860 MHz.", fontsize=10, color=INK2)

stats = [("4.6×", "llama.cpp, greedy"), ("3.0×", "llama.cpp, T = 1"), ("628", "tok/s greedy at 32k"),
         ("438", "tok/s at 128k (int8 KV)"), ("0.37 s", "time to first token, 4k")]
x0 = 0.885
for k, (v, lab) in enumerate(stats):
    y = 0.80 - k * 0.125
    fig.text(x0, y, v, fontsize=17, fontweight="bold", color=INK)
    fig.text(x0, y - 0.03, lab, fontsize=8.5, color=INK2)

fig.text(0.065, 0.025, "Sources: REPORT.md (35B), docs/phase_b_qwen36_35b.md, docs/plan_2026-11-06.md. "
         "Missing points were not measured at that milestone (the line joins the neighbours).\n"
         "Speculative decoding is exact: greedy output = plain greedy; T = 1 samples the target distribution. "
         "Step 11 (n-gram drafts, data/measurements/ngram_1111): FineWeb 4k; on agent replay +10% greedy / +12% T = 1.",
         fontsize=7.6, color=MUTED)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=SURF)
print(OUT)
