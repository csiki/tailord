"""Gap 3 (2026-11-21): MTP acceptance per draft depth from bench_spec runs labelled acc_* (A6000, hardware independent).

p_at[i] = conditional acceptance of draft i+1 given drafts 1..i accepted (verify_k stats). Per (model, temperature):
  pooled p_i over contexts (cycle-weighted), from the k = 7 runs (all depths) checked against k = 1..5 runs;
  tokens/cycle tpc(k) = 1 + sum_j prod_{i<=j} p_i, its spread over contexts (10-90 %).
Model: p_1(T, model) and a geometric decay p_i = p_1 * r^(i-1) floored ... fitted per temperature, pooled over models;
leave-one-model-out test on tpc(k). Writes data/hwopt/acc/acc_fit.json (curves + bands for rtmodel / opmodel).
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/hwopt/acc"
SIZE = {"0.8B": 0.8, "2B": 2, "4B": 4, "9B": 9, "35B": 35}


def load():
    fs = []
    for f in sorted(glob.glob(str(ROOT / "data/measurements/spec_decode/2026112*.parquet"))):
        d = pd.read_parquet(f)
        if "source" in d and d.precision.str.contains("acc_").any():
            fs.append(d)
    D = pd.concat(fs, ignore_index=True)
    D["model"] = D.precision.str.extract(r"acc_([0-9.]+B)")[0]
    D = D.sort_values("run_id").drop_duplicates(["model", "depth", "context", "temperature", "config"], keep="last")
    D["ctxlen"] = D.depth
    D["k"] = D.config.str[1:].astype(int)
    D["p"] = D.p_at.map(lambda s: [x if x == x else np.nan for x in json.loads(s.replace("NaN", "null").replace("null", "NaN"))]
                        if isinstance(s, str) else s)
    return D


def tpc_of(p, k):
    out, c = 1.0, 1.0
    for i in range(k):
        c *= p[i]
        out += c
    return out


def curve(par, n=7):
    p1, r, fl = par
    return [min(0.999, max(0.0, max(fl, p1 * r ** i))) if i else min(0.999, p1) for i in range(n)]


def main():
    D = load()
    print(D.groupby(["model", "ctxlen", "temperature"]).size().unstack())
    res = {}
    # measured tokens per cycle by model, T, k (mean and 10-90 % over contexts)
    tab = D.groupby(["model", "temperature", "k"]).tok_per_cycle.agg(mean="mean", p10=lambda x: x.quantile(.1),
                                                                      p90=lambda x: x.quantile(.9)).reset_index()
    print(tab.round(2).to_string())
    # conditional depth curves from k = 7 runs
    k7 = D[D.k == 7]
    curves = {}
    for (m, T), g in k7.groupby(["model", "temperature"]):
        P = np.array([x[:7] for x in g.p], float)
        curves[(m, T)] = np.nanmean(P, 0)
    for (m, T), c in sorted(curves.items()):
        print(m, T, np.round(c, 3))

    def fit(rows):
        def resid(par):
            c = curve(par)
            return [tpc_of(c, k) / t - 1 for k, t in rows]
        return least_squares(resid, [0.8, 0.5, 0.05], bounds=([0, 0, 0], [1, 1.5, 1])).x
    # pooled per temperature, leave one model out
    lomo = []
    for T in sorted(D.temperature.unique()):
        tT = tab[tab.temperature == T]
        models = sorted(tT.model.unique())
        par = fit([(r.k, r["mean"]) for _, r in tT.iterrows()])
        res[str(T)] = dict(par=[float(x) for x in par], curve=curve(par))
        for m in models:
            tr = tT[tT.model != m]
            if tr.empty:
                continue
            pm = fit([(r.k, r["mean"]) for _, r in tr.iterrows()])
            for _, r in tT[tT.model == m].iterrows():
                lomo.append(dict(T=T, model=m, k=int(r.k), meas=float(r["mean"]), pred=tpc_of(curve(pm), int(r.k)),
                                 prior=tpc_of([0.71] * 7, int(r.k)), p10=float(r.p10), p90=float(r.p90)))
    L = pd.DataFrame(lomo)
    if len(L):
        L["err"] = (L.pred / L.meas - 1) * 100
        L["err_prior"] = (L.prior / L.meas - 1) * 100
        print(L.round(2).to_string())
        print("LOMO |err| by T:", L.groupby("T").err.apply(lambda x: x.abs().mean()).round(1).to_dict(),
              " prior p=0.71:", L.groupby("T").err_prior.apply(lambda x: x.abs().mean()).round(1).to_dict())
    # size trend of p_1 (k = 1 runs)
    k1 = D[D.k == 1].groupby(["model", "temperature"]).tok_per_cycle.mean().reset_index()
    k1["size_b"] = k1.model.map(SIZE)
    print(k1.sort_values(["temperature", "size_b"]).round(3).to_string())
    out = dict(pooled=res, table=tab.to_dict("records"), lomo=L.to_dict("records") if len(L) else [],
               curves={f"{m}|{T}": [float(x) for x in c] for (m, T), c in curves.items()},
               by_source=D.groupby(["source", "temperature", "k"]).tok_per_cycle.mean().reset_index().to_dict("records"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "acc_fit.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
