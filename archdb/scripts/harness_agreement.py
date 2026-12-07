"""Step 4: how much do harnesses disagree on the SAME model + SAME benchmark?
Groups evals by (model, benchmark), model = HF id when matched, else the canonical display-name key.
Per harness family keeps the best value (AA lists reasoning-effort variants separately; max = the model's best setting).
Output: build/harness_agreement.parquet (pairwise: n, mean diff, sd diff, pearson r, spearman rho) + analysis/harness_agreement.md
"""
from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "build"

FAMILY = [("oll_v2", "OLL v2 (lm-eval)"), ("oll_v1", "OLL v1 (lm-eval)"), ("artificial_analysis", "Artificial Analysis"),
          ("aa_provider", None), ("helm", "HELM"), ("livebench", "LiveBench"), ("livecodebench_board", "LCB board"),
          ("opencompass", "OpenCompass"), ("epoch_", "Epoch hub"), ("hfcard_", "HF card (self-reported)"),
          ("blog:", "lab blog (self-reported)")]
# same task, different ids across sources
SAME = {"gpqa": "gpqa_unspecified",  # paper tables: main vs diamond not stated
        "gpqa_diamond": "gpqa_diamond", "mmlu_pro": "mmlu_pro", "hle": "hle", "aime_2025": "aime_2025",
        "aime25": "aime_2025", "livecodebench": "livecodebench", "ifeval": "ifeval", "ifbench": "ifbench", "scicode": "scicode",
        "mmmu_pro": "mmmu_pro", "swe_bench_verified": "swe_bench_verified", "simpleqa_verified": "simpleqa_verified",
        "aa_lcr": "aa_lcr", "tau2_bench_telecom": "tau2_bench_telecom", "terminal_bench_2_1": "terminal_bench_2_1",
        "math_l5": "math_l5", "bbh": "bbh", "mmlu": "mmlu", "gsm8k": "gsm8k", "arc_c": "arc_c", "hellaswag": "hellaswag"}


def family(h):
    for k, v in FAMILY:
        if str(h).startswith(k):
            return v
    return None


def main():
    e = pd.read_parquet(B / "evals.parquet")
    e["fam"] = e.harness_id.map(family)
    e["source_kind_paper"] = e.source_kind.eq("paper_table")
    e.loc[e.source_kind_paper, "fam"] = "paper table (lab report)"
    e = e[e.fam.notna()]
    e["bench"] = e.benchmark.map(SAME)
    # HELM's GPQA is the main set, not Diamond; keep it separate
    e.loc[(e.fam == "HELM") & (e.benchmark == "gpqa"), "bench"] = "gpqa_main"
    e.loc[(e.fam == "OLL v2 (lm-eval)") & (e.benchmark == "gpqa"), "bench"] = "gpqa_main"
    e = e[e.bench.notna() & e.value.notna()]
    e["model"] = e.model_id.fillna("~" + e.model_canon.astype(str))
    g = e.groupby(["bench", "model", "fam"]).value.max().reset_index()
    w = g.pivot_table(index=["bench", "model"], columns="fam", values="value")
    out = []
    for b, d in w.groupby(level=0):
        for a, c in itertools.combinations(d.columns, 2):
            x = d[[a, c]].dropna()
            if len(x) < 3:
                continue
            diff = x[c] - x[a]
            out.append(dict(benchmark=b, harness_a=a, harness_b=c, n=len(x), mean_diff=diff.mean(), sd_diff=diff.std(),
                            mad=diff.abs().median(), pearson=x[a].corr(x[c]), spearman=x[a].corr(x[c], method="spearman")))
    r = pd.DataFrame(out).sort_values(["benchmark", "n"], ascending=[True, False])
    r.to_parquet(B / "harness_agreement.parquet")
    # spread of reported values per (model, benchmark) across all sources
    sp = g.groupby(["bench", "model"]).value.agg(["count", "min", "max"])
    sp = sp[sp["count"] >= 2]
    sp["range"] = sp["max"] - sp["min"]
    lines = ["# Harness agreement (same model, same benchmark)", "",
             f"Pairs with >= 3 shared models: {len(r)}. Value = best variant per harness (max over effort settings).", "",
             "| benchmark | A | B | n | mean(B-A) | sd | median abs | pearson | spearman |", "|---|---|---|---|---|---|---|---|---|"]
    for x in r.itertuples():
        lines.append(f"| {x.benchmark} | {x.harness_a} | {x.harness_b} | {x.n} | {x.mean_diff:+.1f} | {x.sd_diff:.1f} | {x.mad:.1f} | "
                     f"{x.pearson:.2f} | {x.spearman:.2f} |")
    lines += ["", "## Spread across sources per (model, benchmark)", "", "| benchmark | models with >=2 sources | median range | p90 range |",
              "|---|---|---|---|"]
    for b, d in sp.groupby(level=0):
        lines.append(f"| {b} | {len(d)} | {d['range'].median():.1f} | {d['range'].quantile(.9):.1f} |")
    (ROOT / "analysis/harness_agreement.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
