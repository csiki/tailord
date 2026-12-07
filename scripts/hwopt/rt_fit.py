"""Fit the kernel-level runtime model (rtmodel.py) on training captures and ablate its upgrades on held-out designs.

    PYTHONPATH=archdb/.pylib .venv/bin/python scripts/hwopt/rt_fit.py

Training = real Qwen3.5 checkpoints, pilot variants, op-best (TRAIN) + the calibration sweep (data/gpuviz/rtcal_*).
Held-out = data/gpuviz/rt_* (stratified random designs, never used in any fit).
-> data/hwopt/rt/rtmodel_params.json, resid.txt (LightGBM), eval.parquet (step-level predictions per ladder level).
All fits minimise time-weighted squared log error (big kernels dominate a step, as they should).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
sys.path.insert(0, str(ROOT))
import opmodel as om  # noqa: E402
import rtmodel as rt  # noqa: E402
from rt_dataset import TRAIN  # noqa: E402

D_ = ROOT / "data/hwopt/rt"
F = ["kernels", "family", "additive", "waves", "mixer", "resid"]
LADDER = [("M0", "op-model today (stage roofline, 2 global constants)", None),
          ("M1", "+ explicit kernel list", set(F[:1])),
          ("M2", "+ per-family efficiency & floor", set(F[:2])),
          ("M3", "+ latency + bandwidth (additive)", set(F[:3])),
          ("M4", "+ waves / grid fill, size-dependent floor", set(F[:4])),
          ("M5", "+ mixer & MoE models (GDN, attention, experts)", set(F[:5])),
          ("M6", "+ bounded GBDT residual", set(F[:6]))]


def _i(v):
    return 0 if v is None or v != v else int(v)


def dims_of(row) -> rt.Dims:
    return rt.Dims(d=int(row.d), nq=int(row.nq), nkv=int(row.nkv), hd=int(row.hd), nv=int(row.nv), nk=int(row.nk), dff=int(row.dff),
                   vocab=int(row.vocab), tied=bool(row.tied), layer_types=json.loads(row.layer_types),
                   E=_i(getattr(row, "E", 0)), topk=_i(getattr(row, "topk", 0)), de=_i(getattr(row, "de", 0)), ds=_i(getattr(row, "ds", 0)))


def design_of(row, sc):
    types = json.loads(row.layer_types)
    n_att = max(1, types.count("attn"))
    return om.Design(d=int(row.d), L=len(types), k_attn=max(1, round(len(types) / n_att)), nq=int(row.nq), nkv=int(row.nkv), hd=int(row.hd),
                     nv=int(row.nv), dff=int(row.dff), vocab=int(row.vocab), tied=bool(row.tied), wbits=8, P=1, K=1,
                     k=0 if sc == "plain" else int(sc[1:]), ctx=int(row.depth))


def meas_key(r):
    return r.op + "_reduce" if "reduce" in r.kernel else r.op


def as_run(x, r):
    """Use the kernel path and CTA count that actually ran (old captures predate later config changes)."""
    if x.fam in rt.GEMV_FAMS:
        x.ncta = int(r.ncta)
        if x.fam in ("gemv_cc", "gemv_ccB", "gemv_tc"):
            x.fam = "gemv_tc" if "mma" in r.kname else ("gemv_cc" if x.B == 1 else "gemv_ccB")


def grouped(Kd, tag, sc):
    m = Kd[(Kd.tag == tag) & (Kd.sc == sc)]
    return m.assign(key=[meas_key(r) for r in m.itertuples()]).groupby("key").agg(
        us=("dur_us_clean", "sum"), ncta=("ncta", "max"), byt=("bytes", "sum"), kname=("kernel", "first"))


def pairs(S, Kd):
    out = []
    for row in S.itertuples():
        g = grouped(Kd, row.tag, row.sc)
        for x in rt.kernels(dims_of(row), row.sc, int(row.depth)):
            if x.op in g.index:
                r = g.loc[x.op]
                as_run(x, r)
                if x.fam == "gemv_ccB" and not row.tag.startswith("rt"):
                    continue    # pre-11-17 multi-row CUDA-core path (B = 2..4, slow); today only B = 2 (MTP-1) runs it
                out.append((x, float(r.us)))
    return out


def werr(p, y):
    return float(np.sum(y * np.log(p / y) ** 2) / np.sum(y))


def fit(tp):
    P = dict(fam={}, fam_add={}, small={}, cps={}, wv={}, mixer={}, crate_fam={}, crate_fam_add={})
    byfam = {}
    for x, us in tp:
        byfam.setdefault(x.fam, []).append((x, us))
    effs, t0s = np.linspace(0.4, 1.05, 27), np.linspace(0.5, 15, 59)
    for fam, L in byfam.items():
        if fam == "small":
            continue
        b = np.array([x.bytes for x, _ in L])
        fl = np.array([x.flops for x, _ in L])
        y = np.array([u for _, u in L])
        crates = [rt.CRATE0.get(fam, 63.0) * m for m in (0.25, 0.4, 0.6, 0.8, 1.0, 1.3, 1.7)] if fam in rt.GEMV_FAMS else [1e9]
        for tab, add in (("fam", False), ("fam_add", True)):
            best = None
            for cr in crates:
                ttc = fl / (cr * 1e12) * 1e6
                for e in effs:
                    w = np.maximum(b / (e * rt.BW) * 1e6, ttc)
                    for t0 in t0s:
                        err = werr(t0 + w if add else np.maximum(t0, w), y)
                        if best is None or err < best[0]:
                            best = (err, e, t0, cr)
            P[tab][fam] = dict(eff=float(best[1]), t0=float(best[2]), n=len(L))
            if fam in rt.GEMV_FAMS:
                P["crate_" + tab][fam] = float(best[3])
    sm = {}
    for x, us in byfam.get("small", []):
        sm.setdefault(x.op.split(".")[-1], []).append((x.bytes / 1e6, us))
    P["small"]["_default"] = dict(a=float(np.median([u for v in sm.values() for _, u in v])), b=0.0)
    for k, v in sm.items():
        a = np.array(v)
        if np.ptp(a[:, 0]) > 0.01 and len(a) > 3:
            c = np.linalg.lstsq(np.c_[np.ones(len(a)), a[:, 0]], a[:, 1], rcond=None)[0]
            P["small"][k] = dict(a=float(max(c[0], 0.5)), b=float(max(c[1], 0.0)))
        else:
            P["small"][k] = dict(a=float(np.median(a[:, 1])), b=0.0)
    return P, byfam


def fit_waves(P, byfam, Kd):
    med = Kd.groupby("family").ctas_per_sm.median().to_dict()
    for f, g in {"gemv_cc": "dense_proj", "gemv_ccB": "dense_proj", "gemv_tc": "dense_proj", "lm_head": "lm_head", "draft_head": "draft"}.items():
        P["cps"][f] = float(med.get(g, 4))
    feats = set(F[:4])
    for fam in ("gemv_cc", "gemv_ccB", "gemv_tc", "lm_head", "draft_head"):
        L = byfam.get(fam, [])
        if not L:
            continue
        y = np.array([u for _, u in L])
        base = P["fam_add"][fam]
        best = None
        for al in (0.0, 0.5, 1.0):
            for be in (0.0, 0.5, 1.0):
                for sl in (0.0, 0.15, 0.3, 0.5):
                    for e in np.linspace(max(0.4, base["eff"] - 0.2), min(1.1, base["eff"] + 0.2), 9):
                        for t0 in np.linspace(max(0.3, base["t0"] - 3), base["t0"] + 3, 13):
                            P["wv"][fam] = dict(alpha=al, beta=be, s=sl, eff=float(e), t0=float(t0))
                            err = werr(np.array([rt.k_time(x, feats, P) for x, _ in L]), y)
                            if best is None or err < best[0]:
                                best = (err, dict(P["wv"][fam]))
        P["wv"][fam] = best[1]
    return P


def fit_mixer(P, byfam):
    from scipy.optimize import nnls
    for fam in ("gdn", "attn", "attn_reduce"):
        L = byfam.get(fam, [])
        A = np.array([rt.mixer_feats(x) for x, _ in L], float)
        y = np.array([u for _, u in L])
        w = 1 / np.sqrt(y)                    # time-weighted relative least squares
        c = nnls(A * w[:, None], y * w)[0]
        P["mixer"][fam] = [float(v) for v in c]
    return P


def fit_moe(P, byfam):
    from scipy.optimize import nnls
    P["moe"] = {}
    for fam in rt.MOE_FAMS:
        L = byfam.get(fam, [])
        if len(L) < 8:
            continue
        A = np.array([rt.moe_feats(x) for x, _ in L], float)
        y = np.array([u for _, u in L])
        w = 1 / np.sqrt(y)
        P["moe"][fam] = [float(v) for v in nnls(A * w[:, None], y * w)[0]]
    return P


def fit_resid(P, tp):
    import lightgbm as lgb
    feats = set(F[:5])
    X = rt.feature_matrix([x for x, _ in tp])
    y = np.array([math.log(us / rt.k_time(x, feats, P)) for x, us in tp])
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
    m.fit(X, y, sample_weight=np.array([us for _, us in tp]))
    return m


def build(S_train, Kd):
    tp = pairs(S_train, Kd)
    P, byfam = fit(tp)
    P = fit_waves(P, byfam, Kd[Kd.tag.isin(S_train.tag)])
    P = fit_mixer(P, byfam)
    P = fit_moe(P, byfam)
    return P, fit_resid(P, tp), len(tp)


def step_pred(row, feats, P, resid, g=None):
    if feats is None:
        return om.cycle(design_of(row, row.sc), "current")["cycle_us"] / 1e3
    ks = rt.kernels(dims_of(row), row.sc, int(row.depth))
    if g is not None:
        for x in ks:
            if x.op in g.index:
                as_run(x, g.loc[x.op])
    ts = np.array([rt.k_time(x, feats, P) for x in ks])
    if "resid" in feats:
        ts = ts * np.exp(np.clip(resid.predict(rt.feature_matrix(ks)), -0.3, 0.3))
    return ts.sum() / 1e3


def main():
    S = pd.read_parquet(D_ / "steps.parquet")
    Kd = pd.read_parquet(D_ / "kernels.parquet")
    is_cal = S.tag.str.startswith("rtcal_")
    tr_old = S[S.tag.isin(TRAIN)]
    tr_all = S[S.tag.isin(TRAIN) | is_cal]
    P, resid, n = build(tr_all, Kd)
    print(f"train: {len(tr_all)} steps ({is_cal.sum()} calibration-sweep), {n} kernels")
    rt.PARAMS.write_text(json.dumps(P, indent=1))
    resid.booster_.save_model(str(D_ / "resid.txt"))
    P_old, resid_old, _ = build(tr_old, Kd) if is_cal.any() else (P, resid, n)
    rows = []
    for row in S.itertuples():
        g = grouped(Kd, row.tag, row.sc)
        split = "train" if row.tag in TRAIN else ("cal" if row.tag.startswith("rtcal_") else "holdout")
        r = dict(tag=row.tag, sc=row.sc, depth=row.depth, meas=row.step_ms, split=split)
        for key, _, feats in LADDER:
            r[key] = step_pred(row, feats, P, resid)
            if feats is not None:
                r[key + "_asrun"] = step_pred(row, feats, P, resid, g)
        r["M5_nosweep"] = step_pred(row, set(F[:5]), P_old, resid_old)
        r["M6_nosweep"] = step_pred(row, set(F[:6]), P_old, resid_old)
        rows.append(r)
    E = pd.DataFrame(rows)
    E.to_parquet(D_ / "eval.parquet")
    (D_ / "ladder.json").write_text(json.dumps([[k, n] for k, n, _ in LADDER]))
    for split in ("train", "cal", "holdout"):
        e = E[E.split == split]
        if e.empty:
            continue
        print(f"\n{split}: {len(e)} steps")
        for c in [c for c in E.columns if c.startswith("M")]:
            err = e[c] / e.meas - 1
            print(f"  {c:12s} MAPE {err.abs().mean() * 100:5.1f}%  median {err.abs().median() * 100:5.1f}%  max {err.abs().max() * 100:5.1f}%  bias {err.mean() * 100:+5.1f}%")


if __name__ == "__main__":
    main()
