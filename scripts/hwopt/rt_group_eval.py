"""Gap 1: v2 runtime model vs the grouped-cycle harness (scripts/hwopt/group_bench.py, data/hwopt/rt/group/*.jsonl).

Prediction = rtmodel kernels with R = P*K*T rows through every weight GEMM, head rows T, mixer state groups
Gs = P (plt) or P*K (indep), MoE union at the as-run rho (random weights -> 1), no host term (the harness times
back-to-back graph replays). Prints per-run errors and MAPE by set / mode / R band; writes group_eval.json.
"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
sys.path.insert(0, str(ROOT))
import opmodel as om  # noqa: E402
import rtmodel as rt  # noqa: E402

D_ = ROOT / "data/hwopt/rt"


def design_of(model_dir: str):
    v = json.loads((Path(model_dir) / "variant.json").read_text())
    des = v.get("design")
    if des is None:
        for f in ("holdout.json", "sweep.json", "moe_sets.json", "group_sets.json"):
            p = D_ / f
            if p.exists():
                for r in json.loads(p.read_text()):
                    if Path(model_dir).name == r["name"]:
                        des = r["design"]
    return des


def predict(des: dict, ctx, P, K, k, mode, P_=None, feats=frozenset(rt.FEATURES[:5])):
    P_ = P_ or rt.load_params()
    D = om.Design(**{**{f: des[f] for f in des if f in om.Design.__dataclass_fields__}, "P": P, "K": K, "k": k, "ctx": ctx})
    dm = rt.Dims.from_design(D)
    T = k + 1
    R = P * K * T
    Gs = P if mode == "plt" else P * K
    rho0, rt.MOE_RHO = rt.MOE_RHO, 1.0
    try:
        ks = rt.kernels(dm, "plain" if k == 0 else f"k{k}", ctx, k=max(k, 1), rows_main=R, head_rows=T, streams=Gs)
    finally:
        rt.MOE_RHO = rho0
    t, *_ = rt._cycle_sum(D, copy.deepcopy(ks), R, P_, feats, set(), D.wbits / 8, 1.0)
    return t * 1e3


def main():
    P_ = rt.load_params()
    rows = []
    for f in sorted((D_ / "group").glob("*.jsonl")):
        if f.stem.startswith("dev"):
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            des = design_of(r["model"])
            if des is None:
                continue
            pr = predict(des, r["ctx"], r["P"], r["K"], r["k"], r["mode"], P_)
            rows.append(dict(label=r["label"], name=Path(r["model"]).name, set="cal" if r["label"].startswith("rtcal") else "holdout",
                             P=r["P"], K=r["K"], k=r["k"], mode=r["mode"], R=r["R"], gemm=r["gemm"], meas=r["step_ms"], v2=pr))
    E = pd.DataFrame(rows)
    if E.empty:
        print("no runs")
        return
    E["err"] = (E.v2 / E.meas - 1) * 100
    E["Rband"] = pd.cut(E.R, [0, 1, 8, 16, 32, 128], labels=["1", "2-8", "9-16", "17-32", "33-128"])
    print(E.round(2).to_string())
    for keys in (["set", "mode"], ["set", "Rband"], ["mode", "K"]):
        print(E.groupby(keys, observed=True).err.agg(mape=lambda x: x.abs().mean(), bias="mean", n="count").round(1))
    E.to_json(D_ / "group_eval.json", orient="records")


if __name__ == "__main__":
    main()
