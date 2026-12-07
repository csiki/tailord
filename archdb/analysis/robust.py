"""Robustness of shape effects: within-org (org fixed effects) and with logD control. Output analysis/robust.json"""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
A = Path(__file__).resolve().parent
w = pd.read_parquet(A / "data/wide.parquet")
F = ["log_aspect", "log_gqa", "log_vocab", "emb_frac", "log_context", "log_rope_theta", "ffn_ratio", "qk_norm", "hybrid", "is_moe", "tied", "head_dim"]
out = {}
for t in ["oll2_mmlu_pro", "oll2_bbh", "oll2_math_l5", "pool_mmlu", "pool_mmlu_pro"]:
    d = w[(w.kind == "base") & ~w.is_finetune & w[t].notna()].copy()
    res = {}
    for spec in ("orgFE", "orgFE+logD"):
        dd = d.dropna(subset=["logD"]) if "logD" in spec else d
        dd = dd[dd.groupby("org").model_id.transform("size") >= 2]  # orgs with >=2 models
        ctrl = ["logN_active", "logN_total", "year"] + (["logD"] if "logD" in spec else [])
        for f in F:
            x = dd[[t, f] + ctrl + ["org"]].dropna()
            x = x[np.isfinite(x[f])]
            if len(x) < 30 or x[f].std() == 0:
                continue
            # demean everything within org, then partial out controls
            dm = x.groupby("org")[[t, f] + ctrl].transform(lambda s: s - s.mean())
            C = np.c_[np.ones(len(dm)), dm[ctrl].values]
            ry = dm[t] - C @ np.linalg.lstsq(C, dm[t], rcond=None)[0]
            rx = dm[f] - C @ np.linalg.lstsq(C, dm[f], rcond=None)[0]
            if rx.std() < 1e-9:
                continue
            r = stats.spearmanr(rx, ry)
            res.setdefault(f, {})[spec] = dict(n=len(x), n_org=x.org.nunique(), rho=round(r.correlation, 3), p=float(f"{r.pvalue:.2g}"),
                                               slope=round(float(np.polyfit(rx, ry, 1)[0]), 3), within_sd=round(float(rx.std()), 3))
    out[t] = res
(A / "robust.json").write_text(json.dumps(out, indent=1))
for t, v in out.items():
    print("\n##", t)
    for f, s in v.items():
        print(f"  {f:15s}", "  ".join(f"{k}: rho={x['rho']:+.2f} p={x['p']:.1g} n={x['n']}/{x['n_org']}org" for k, x in s.items()))
