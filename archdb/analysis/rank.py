"""Rank models on honest validation (org5 / time / size); random5 shown for reference (leaky: near-duplicate fine-tunes)."""
import numpy as np, pandas as pd
from pathlib import Path
A = Path(__file__).resolve().parent
r = pd.read_parquet(A / "data/cv_results.parquet")
r = r[r.mae < 100]  # drop exploded runs (unbounded MLP extrapolation, superseded by clipped rerun)
g = r.groupby(["model", "scheme"]).agg(mae=("mae", "mean"), sp=("spearman", "mean")).unstack("scheme")
t = pd.DataFrame({f"MAE_{s}": g["mae"][s] for s in ["random5", "org5", "time", "size"]})
for s in ["org5", "time", "size"]:
    t[f"rho_{s}"] = g["sp"][s]
honest = ["org5", "time", "size"]
# composite: mean rank over honest MAE and spearman (lower = better)
ranks = pd.concat([t[f"MAE_{s}"].rank() for s in honest] + [(-t[f"rho_{s}"]).rank() for s in honest], axis=1)
t["score"] = ranks.mean(1)
t["MAE_honest"] = t[[f"MAE_{s}" for s in honest]].mean(1)
t = t.sort_values("score")
t.insert(0, "rank", range(1, len(t) + 1))
t.round(3).to_csv(A / "data/ranking.csv")
print(t.round(2).to_string())
# per-target for the top-3 on org5
top = t.index[:3]
pt = r[(r.scheme == "org5") & r.model.isin(top)].pivot_table(index="target", columns="model", values=["mae", "r2", "spearman"]).round(2)
print(pt.to_string())
pt.to_csv(A / "data/per_target_top3.csv")
