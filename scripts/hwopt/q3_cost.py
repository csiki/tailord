"""Cost / time of the retrofit healing DoE (q3_doe.py -> data/hwopt/q3/doe.json) on local and rented GPUs.

Throughput: local = measured (q3/throughput.json); cloud = peak bf16 dense x MFU (low / high band; small models feed big
GPUs poorly). FLOPs per run from the DoE (8 N_student x ops multiplier + 2 N_teacher per token, 200M tokens).
Overheads per run: quick-suite evals at 12.5 / 50 / 200M (zero-shot step-0 evals run locally for free), MTP head
retrain (+20M tokens body frozen ~ +4 % compute), checkpoint I/O + startup (~15 min).
Prices: RunPod community / secure cloud, captured 2026-11-19 (gpueconomy.com tracker); A100 40GB median of 14 providers.

    .venv/bin/python scripts/hwopt/q3_cost.py   -> data/hwopt/q3/cost.json + markdown table
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
Q3 = ROOT / "data/hwopt/q3"

# name: peak bf16 dense TFLOP/s, MFU low/high, memory GB, price community/secure $/h, which parents fit (fp32 AdamW)
HW = {
    "3090 Ti (local)": dict(meas=True, mem=24, price=(0.0, 0.0), fits=("0.8B",), note="electricity ~0.45 kW"),
    "A6000 (local)": dict(meas=True, mem=48, price=(0.0, 0.0), fits=("0.8B", "2B"), note="shared with other work"),
    "A100 40GB": dict(peak=312, mfu=(0.25, 0.40), mem=40, price=(1.10, 1.76), fits=("0.8B", "2B")),
    "A100 80GB": dict(peak=312, mfu=(0.25, 0.40), mem=80, price=(1.19, 2.09), fits=("0.8B", "2B", "4B")),
    "H100 SXM 80GB": dict(peak=989, mfu=(0.20, 0.35), mem=80, price=(2.69, 4.39), fits=("0.8B", "2B", "4B")),
    "H200 141GB": dict(peak=989, mfu=(0.22, 0.38), mem=141, price=(3.59, 5.29), fits=("0.8B", "2B", "4B")),
    "B200 192GB": dict(peak=2250, mfu=(0.15, 0.30), mem=192, price=(5.98, 7.99), fits=("0.8B", "2B", "4B")),
}
EVAL_MIN_A6000 = {"0.8B": 8.5, "2B": 14.0, "4B": 24.0}   # 0.8B measured 8.5 min (3090 Ti), 4B 22-24 min (A6000)
A6000_EVAL_TF = 40.0                       # eval is generation-bound; scale eval minutes by effective speed vs this
OVERHEAD_H = 0.25
CLOUD_CACHE_GAIN = 1.2      # teacher cache removes the 2 N_teacher / (8 N + 2 N) FLOP share (+25 %), minus the one-off
                            # fill per parent; conservative vs the measured local 1.65x (local also had a slow conv path)
MTP_FRAC = 0.04


def eff_tflops(hw, size, band):
    tp = json.loads((Q3 / "throughput.json").read_text())
    if hw.get("meas"):
        if "3090" in str(hw) or hw["mem"] == 24:
            return tp["3090ti_0.8B_cached"]["tflops_eff"]
        return 40.0 * tp["3090ti_0.8B_cached"]["tflops_eff"] / tp["3090ti_0.8B_plain"]["tflops_eff"]   # A6000 unshared est.
    lo, hi = hw["mfu"]
    m = lo if band == "low" else hi
    if size == "0.8B":
        m *= 0.75                           # small model: kernel overheads dominate on big GPUs
    return hw["peak"] * m * CLOUD_CACHE_GAIN


def run_hours(r, name, hw, band):
    tf = eff_tflops(hw, r["size"], band)
    train_h = r["pflop"] * 1e15 / (tf * 1e12) / 3600 * (1 + MTP_FRAC)
    ev_h = 3 * EVAL_MIN_A6000[r["size"]] / 60 * (A6000_EVAL_TF / max(tf, 1)) ** 0.7
    return train_h + ev_h + OVERHEAD_H


def main():
    R = json.loads((Q3 / "doe.json").read_text())
    waves = sorted({r["wave"] for r in R})
    out = {}
    cnt = {w: sum(r["wave"] == w for r in R) for w in waves}
    lines = ["| hardware | $/h (community / secure) | " + " | ".join(
        f"wave {w}: {R[[r['wave'] for r in R].index(w)]['size']} × {cnt[w]}" for w in waves) + f" | all {len(R)} runs |",
             "|---|---|---|---|---|---|"]
    for name, hw in HW.items():
        cells = []
        tot = {"low": [0.0, 0.0], "high": [0.0, 0.0]}
        for w in waves:
            rs = [r for r in R if r["wave"] == w]
            if any(r["size"] not in hw["fits"] for r in rs):
                cells.append("does not fit")
                continue
            hl = sum(run_hours(r, name, hw, "low") for r in rs)      # low MFU = slow = upper bound on time
            hh = sum(run_hours(r, name, hw, "high") for r in rs)
            c = hw["price"][0]
            cells.append(f"{hh:.0f}–{hl:.0f} GPU-h · ${hh * c:,.0f}–{hl * c:,.0f}" if c else f"{hh:.0f}–{hl:.0f} h")
            tot["low"][0] += hl
            tot["high"][0] += hh
            out.setdefault(name, {})[f"wave{w}"] = dict(gpu_h=(hh, hl), usd_community=(hh * hw["price"][0], hl * hw["price"][0]),
                                                         usd_secure=(hh * hw["price"][1], hl * hw["price"][1]))
        allfit = all(r["size"] in hw["fits"] for r in R)
        total = (f"{tot['high'][0]:.0f}–{tot['low'][0]:.0f} GPU-h · ${tot['high'][0] * hw['price'][0]:,.0f}–"
                 f"{tot['low'][0] * hw['price'][0]:,.0f}" if allfit and hw["price"][0] else
                 (f"{tot['high'][0]:.0f}–{tot['low'][0]:.0f} h" if allfit else "—"))
        price = f"{hw['price'][0]:.2f} / {hw['price'][1]:.2f}" if hw["price"][0] else "0 (own)"
        lines.append(f"| {name} | {price} | " + " | ".join(cells) + f" | {total} |")
    per_run = []
    for size in ("0.8B", "2B", "4B"):
        r = next(x for x in R if x["size"] == size and x["run"].endswith("ctrl"))
        row = [size]
        for name in ("3090 Ti (local)", "A6000 (local)", "A100 80GB", "H100 SXM 80GB", "B200 192GB"):
            hw = HW[name]
            if size not in hw["fits"]:
                row.append("—")
                continue
            hh, hl = run_hours(r, name, hw, "high"), run_hours(r, name, hw, "low")
            c = hw["price"][0]
            row.append(f"{hh:.1f}–{hl:.1f} h" + (f" (${hh * c:.0f}–{hl * c:.0f})" if c else ""))
        per_run.append(row)
    (Q3 / "cost.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))
    print("\nper 200M-token run (control):")
    print("| parent | 3090 Ti | A6000 | A100 80GB | H100 SXM | B200 |\n|---|---|---|---|---|---|")
    for row in per_run:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
