"""Measured uncertainties for the robust search (plan/QUALITY_V3.md §4) -> data/hwopt/q3/uncertainty.json

  runtime     log(pred/meas) on held-out designs, by regime: single steps (eval.parquet M5, dense / MoE), grouped
              cycles R <= 8 and R > 8 (group_eval_c.json, after the calibration-fitted correction), measured v3 picks
  tpc         tokens per cycle: spread across the 5 checkpoints (acc_fit.json table) and LOMO residual of the pooled curve
  eval        paired bootstrap (same items) of category ratios variant / base, pilot variants (zero-shot and 8M heal)
  predictor   archdb held-out MAE of M24 (from-scratch path)
  pilot       category ratios zero-shot / 8M-token heal for the 4B variants (prior data for qmodel3)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/hwopt/q3"
EV = ROOT / "data/hwopt/evals"
CATS = ("knowledge", "lm", "code_ll", "math", "code")
LOWER = ("lm", "code_ll")          # bits per byte: ratio = base / variant


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), bias=float(np.mean(x)), sd=float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
                p90_abs=float(np.percentile(np.abs(x), 90)))


def runtime():
    out = {}
    E = pd.read_parquet(ROOT / "data/hwopt/rt/eval.parquet")
    H = E[E.split == "holdout"].copy()
    H["lr"] = np.log(H.M5 / H.meas)
    moe = H.tag.str.contains("moe")
    out["step_dense"] = stats(H[~moe].lr)
    out["step_moe"] = stats(H[moe].lr)
    G = pd.read_json(ROOT / "data/hwopt/rt/group_eval_c.json")
    g = G[(G.set == "holdout") & ((G.P > 1) | (G.K > 1))].copy()
    g["lr"] = np.log(g.v2c / g.meas)
    out["grouped_R<=8"] = stats(g[g.R <= 8].lr)
    out["grouped_R>8"] = stats(g[g.R > 8].lr)
    f = ROOT / "data/hwopt/rt/v3_picks_measured.json"
    if f.exists():
        pm = json.loads(f.read_text())
        out["v3_picks"] = {s: float(np.log(v["matched_ms"] / v["meas_ms"])) for s, v in pm.items()}
    return out


def tpc():
    a = json.loads((ROOT / "data/hwopt/acc/acc_fit.json").read_text())
    t = pd.DataFrame(a["table"])
    t = t[t.model != "0.8B"]          # 0.8B MTP head collapses after depth 1: an outlier, not a design we would draft with
    out = {}
    for (T, k), g in t.groupby(["temperature", "k"]):
        out[f"T{T}_k{int(k)}"] = dict(cv_models=float(g["mean"].std(ddof=1) / g["mean"].mean()),
                                      cv_contexts=float(((g.p90 - g.p10) / 2.56 / g["mean"]).mean()))
    L = pd.DataFrame(a["lomo"])
    out["lomo_logerr_sd"] = {str(T): float(np.log(g.pred / g.meas).std(ddof=1)) for T, g in L.groupby("T")}
    return out


def cat_scores(r, idx=None):
    """Category scores of an eval json; idx: per-task item-index resample (paired bootstrap)."""
    tasks = r["tasks"]
    cs = {}
    for c in CATS:
        vals = []
        for tn in r["categories"][c]["tasks"]:
            it = tasks[tn]["items"]
            keys = list(it) if idx is None else idx[tn]
            v = np.array([it[k][0] for k in keys if k in it], float)
            w = np.array([it[k][1] for k in keys if k in it], float)
            vals.append(float((v * w).sum() / w.sum()))
        cs[c] = float(np.mean(vals))
    return cs


def ratios(rv, rb, idx=None):
    v, b = cat_scores(rv, idx), cat_scores(rb, idx)
    return {c: (b[c] / v[c] if c in LOWER else v[c] / b[c]) for c in CATS}


def eval_noise(n_boot=200):
    base = json.loads((EV / "4b_base_quick.json").read_text())
    rng = np.random.default_rng(0)
    out, pilot = {}, {}
    for f in sorted(EV.glob("4b_*.json")):
        if "progress" in f.name or f.stem == "4b_base_quick":
            continue
        rv = json.loads(f.read_text())
        point = ratios(rv, base)
        boots = []
        for _ in range(n_boot):
            idx = {tn: rng.choice(list(base["tasks"][tn]["items"]), size=len(base["tasks"][tn]["items"]))
                   for tn in base["tasks"]}
            boots.append(ratios(rv, base, idx))
        sd = {c: float(np.std([b[c] for b in boots])) for c in CATS}
        name = f.stem
        pilot[name] = dict(ratio=point, sd=sd)
        out[name] = sd
    mean_sd = {c: float(np.mean([v[c] for v in out.values()])) for c in CATS}
    return mean_sd, pilot


def predictor():
    rk = pd.read_csv(ROOT / "archdb/analysis/data/ranking.csv")
    r = rk[rk.model.str.startswith("M24")].iloc[0]
    return {k: float(r[k]) for k in ("MAE_org5", "MAE_time", "MAE_size") if k in r}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rt = runtime()
    tp = tpc()
    ev_sd, pilot = eval_noise()
    out = dict(runtime=rt, tpc=tp, eval_ratio_sd=ev_sd, predictor_mae=predictor(), pilot=pilot)
    (OUT / "uncertainty.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(runtime=rt, tpc={k: v for k, v in tp.items() if k.startswith("T0.0") or k == "lomo_logerr_sd"},
                          eval_ratio_sd=ev_sd, predictor_mae=out["predictor_mae"]), indent=1))
    print("pilot ratios (zero-shot / healed 8M), math & knowledge:")
    for n, v in pilot.items():
        print(f"  {n:22s} math {v['ratio']['math']:.3f}±{v['sd']['math']:.3f}  knowledge {v['ratio']['knowledge']:.3f}±{v['sd']['knowledge']:.3f}")


if __name__ == "__main__":
    main()
