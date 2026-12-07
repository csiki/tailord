"""Gap 2 check: v2 (M5) and op-model (M0) step predictions on the k-sweep captures (tags rt_*_k, plain,k1,k2,k5,k7)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import rt_fit as F  # noqa: E402
import rtmodel as rt  # noqa: E402

S = pd.read_parquet(F.D_ / "steps.parquet")
Kd = pd.read_parquet(F.D_ / "kernels.parquet")
P = rt.load_params()
rows = []
for row in S[S.tag.str.endswith("_k") | S.tag.isin([t[:-2] for t in S.tag if t.endswith("_k")])].itertuples():
    rows.append(dict(split="cal" if row.tag.startswith("rtcal_") else "holdout", tag=row.tag, sc=row.sc, meas=row.step_ms, M0=F.step_pred(row, None, P, None),
                     M5=F.step_pred(row, set(rt.FEATURES[:5]), P, None)))
E = pd.DataFrame(rows)
for m in ("M0", "M5"):
    E[m + "_err"] = (E[m] / E.meas - 1) * 100
print(E.round(2).to_string())
print(E.groupby(["split", "sc"])[["M0_err", "M5_err"]].agg(lambda x: x.abs().mean()).round(1))
E.to_json(F.D_ / "kcheck.json", orient="records")
