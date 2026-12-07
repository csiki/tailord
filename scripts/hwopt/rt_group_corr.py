"""Gap 1: step-level correction of v2 for grouped cycles, fitted on calibration harness runs only (rtcal_g_*), applied
to held-out (rt_g_*). Additive ms terms (NNLS):
  f1 = L * R * (d + dff) / 1e6     if R > 8   (row-GEMM path: unfused epilogues, wide-GEMM inefficiency)
  f2 = L_moe                       if R > 8
  f3 = L_moe * union_extra(R)      MoE expert-union growth beyond the R <= 4 captures (E(1-(1-k/E)^R) - E(1-(1-k/E)^2))
-> data/hwopt/rt/group_corr.json (coef) and group_eval_c.json; rtmodel.cycle_v2 adds the same terms.
"""
import json
import sys
from pathlib import Path

import math

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import rt_group_eval as GE  # noqa: E402


def feats(des, R, P=1, K=1, k=0, mode="plt"):
    L, moe = des["L"], int(bool(des.get("E")))
    T = k + 1
    Gs, Rg = (P, K * T) if mode == "plt" else (P * K, T)
    n_gdn = L - L // des["k_attn"]
    gdn = n_gdn * des["nv"] * Gs * math.ceil(Rg / 8) / 1e4 if R > 8 else 0.0   # GDN state passes beyond the 8-row chunk
    ffw = 0 if moe else des["dff"]
    big = float(R > 8)
    ux = 0.0
    if moe:
        E, k = des["E"], des["topk"]
        ux = E * ((1 - k / E) ** 2 - (1 - k / E) ** min(R, 8))
    return [big * L * R * (des["d"] + ffw) / 1e6, moe * L * ux / 10, gdn]


def main():
    E = pd.read_json(GE.D_ / "group_eval.json")
    dd = {}
    moe_of = {}
    for f in sorted((GE.D_ / "group").glob("*.jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            dd[(r["label"], r["P"], r["K"], r["k"], r["mode"])] = GE.design_of(r["model"])
    # MoE at R > 8: the harness chunks 8 rows through the runner's MoE ops; v2 models the sparse rows kernel
    # (bench_moe_rows) -> not comparable; no frontier MoE design has R > 8. Excluded from fit and report.
    keep = [not (bool(dd[(r.label, r.P, r.K, r.k, r["mode"])].get("E")) and r.R > 8) for _, r in E.iterrows()]
    print(f"excluded MoE R > 8: {len(E) - sum(keep)} runs")
    E = E[keep].reset_index(drop=True)
    X = np.array([feats(dd[(r.label, r.P, r.K, r.k, r["mode"])], r.R, r.P, r.K, r.k, r["mode"]) for _, r in E.iterrows()])
    y = (E.meas - E.v2).values
    cal = (E.set == "cal").values
    w = 1 / E.meas.values
    c = nnls(X[cal] * w[cal, None], y[cal] * w[cal])[0]
    print("coef (ms):", dict(zip(["rowsgemm_epi", "moe_union", "gdn_state_chunks"], c.round(5))))
    E["v2c"] = E.v2 + X @ c
    E["errc"] = (E.v2c / E.meas - 1) * 100
    for s in ("cal", "holdout"):
        e = E[E.set == s]
        g = e[(e.P > 1) | (e.K > 1)]
        print(f"{s}: all {e.err.abs().mean():.1f} -> {e.errc.abs().mean():.1f} %, grouped {g.err.abs().mean():.1f} -> "
              f"{g.errc.abs().mean():.1f} % (bias {g.errc.mean():+.1f}, max {g.errc.abs().max():.1f}, n {len(g)})")
        for m in ("plt", "indep"):
            q = g[g["mode"] == m]
            print(f"   {m}: {q.err.abs().mean():.1f} -> {q.errc.abs().mean():.1f} % (bias {q.errc.mean():+.1f})")
    (GE.D_ / "group_corr.json").write_text(json.dumps(dict(coef=[float(x) for x in c], feats=["L*R*(d+dff)/1e6 if R>8",
                                                                                              "L_moe*union_extra/10", "n_gdn*nv*Gs*ceil(Rg/8)/1e4 if R>8"])))
    E.to_json(GE.D_ / "group_eval_c.json", orient="records")
    h = E[(E.set == "holdout") & ((E.P > 1) | (E.K > 1))]
    print(h[["name", "P", "K", "k", "mode", "R", "meas", "v2", "v2c", "errc"]].round(2).to_string())


if __name__ == "__main__":
    main()
