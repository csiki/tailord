"""Row-batched weight passes (R = 1..128 rows through every weight GEMM of a design): runtime-model ladder.

Training: the op-best stack (data/hwopt/rows_stack.json, 2026-11-17). Held-out: data/hwopt/rt/rows_<name>.json.
Measured value per R = the best available kernel (gemv / rows_gemm / w8a8 / int_mm / kn) — what the runner would pick.

  R0  op-model today: per GEMM max(DRAM, tensor at 45 % mma, 7.25 us floor) + 0.5 x overlap penalty
  R1  kernel model (rtmodel M4: GEMV tensor-core family, fitted on B <= 4 captures) extrapolated to R rows
  R2  + measured eta(R) table (Tier B): per-R effective bandwidth from one calibration stack, per-GEMM floor
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
sys.path.insert(0, str(ROOT))
import opmodel as om  # noqa: E402
import rtmodel as rt  # noqa: E402

D_ = ROOT / "data/hwopt/rt"
OPBEST = dict(d=2944, L=96, k_attn=6, nq=8, nkv=1, hd=128, nv=4, dff=4352, vocab=65536)


def shapes(D):
    nk = max(1, D.nv // 2)
    s = []
    for i in range(D.L):
        if (i + 1) % D.k_attn == 0:
            s += [(2 * D.nq * D.hd + 2 * D.nkv * D.hd, D.d), (D.d, D.nq * D.hd)]
        else:
            s += [(2 * nk * 128 + 2 * D.nv * 128 + 2 * D.nv, D.d), (D.d, D.nv * 128)]
        s += [(2 * D.dff, D.d), (D.d, D.dff)]
    s.append((D.vocab, D.d))
    return s


def best(js):
    out = {}
    for k, v in js.items():
        R = int(k.split("|")[0])
        out[R] = min(out.get(R, 1e18), v["us"])
    return out


def r0(D, R):
    t = 0.0
    for N, K in shapes(D):
        tb = N * K / (0.905 * om.HW["dram"])
        tt = 2 * R * N * K / (0.45 * om.HW["tc"])
        t += max(tb, tt, 7.25e-6) + 0.5 * min(tb, tt)
    return t * 1e6


def r1(D, R, P):
    feats = {"kernels", "family", "additive", "waves"}
    t = 0.0
    for N, K in shapes(D):
        x = rt.gemv("w", N, K, min(R, 128))
        t += rt.k_time(x, feats, P)
    return t


def fit_eta(meas_train, D, t0):
    n, byt = len(shapes(D)), sum(N * K for N, K in shapes(D))
    return {R: byt / max(1e-9, (us - n * t0) * 1e-6) for R, us in meas_train.items()}


def r2(D, R, eta, t0):
    Rs = sorted(eta)
    bw = np.exp(np.interp(np.log(R), np.log(Rs), np.log([eta[r] for r in Rs])))
    return len(shapes(D)) * t0 + sum(N * K for N, K in shapes(D)) / bw * 1e6


def feats3(D):
    sh = shapes(D)
    return np.array([len(sh), sum(N * K for N, K in sh) / 1e6, sum(np.ceil(N / 64) * np.ceil(K / 256) for N, K in sh) / 1e3])


def fit3(stacks, R):
    """R3: per-GEMM floor + per-MB + per-1k-tiles (64 x 256) coefficients at R rows, time-weighted NNLS."""
    from scipy.optimize import nnls
    A = np.array([feats3(D) for D, m in stacks if R in m])
    y = np.array([m[R] for D, m in stacks if R in m])
    w = 1 / y
    return nnls(A * w[:, None], y * w)[0]


def main():
    P = rt.load_params()
    Dt = om.Design(**OPBEST)
    train = best(json.loads((ROOT / "data/hwopt/rows_stack.json").read_text()))
    t0 = P["fam_add"].get("gemv_tc", {}).get("t0", 4.0)
    eta = fit_eta(train, Dt, t0)
    P["eta_R"], P["eta_t0"] = {str(R): float(v) for R, v in eta.items()}, float(t0)
    rt.PARAMS.write_text(json.dumps(P, indent=1))
    rows = []
    stk = {"opbest (train)": (Dt, train)}
    for f in sorted(p for p in D_.glob("rows_*.json") if p.stem != "rows_eval"):
        name = f.stem[5:]
        hd = [p for p in json.loads((D_ / "holdout.json").read_text()) if p["name"] == name][0]
        stk[name] = (om.Design(**hd["design"]), best(json.loads(f.read_text())))
    for name, (D, m) in stk.items():
        if name == "opbest (train)":
            continue
        hd = [p for p in json.loads((D_ / "holdout.json").read_text()) if p["name"] == name][0]
        others = [v for k, v in stk.items() if k != name]          # leave-one-stack-out
        for R, us in m.items():
            r3 = float(feats3(D) @ fit3(others, R))
            rows.append(dict(name=name, size=hd["size"], R=R, meas=us, R0=r0(D, R), R1=r1(D, R, P), R2=r2(D, R, eta, t0), R3=r3))
    P["rows3"] = {str(R): [float(v) for v in fit3(list(stk.values()), R)] for R in (1, 4, 16, 32, 64, 128)}
    mr = moe_rows()
    if mr:
        P["moe_rows"] = mr
    rt.PARAMS.write_text(json.dumps(P, indent=1))
    for R, us in train.items():
        rows.append(dict(name="opbest (train)", size="train", R=R, meas=us, R0=r0(Dt, R), R1=r1(Dt, R, P), R2=r2(Dt, R, eta, t0),
                         R3=float(feats3(Dt) @ fit3([v for k, v in stk.items() if k != "opbest (train)"], R)) if R != 8 else float("nan")))
    (D_ / "rows_eval.json").write_text(json.dumps(rows, indent=1))
    import pandas as pd
    E = pd.DataFrame(rows)
    for m in ("R0", "R1", "R2", "R3"):
        E[m + "_err"] = (E[m] / E.meas - 1) * 100
    print(E.round(1).to_string())
    h = E[E["size"] != "train"]
    if len(h):
        print(h.groupby("R")[[m + "_err" for m in ("R0", "R1", "R2", "R3")]].apply(lambda g: g.abs().mean()).round(1))


def moe_rows():
    """MoE grouped GEMV at R rows (bench_moe_rows, int8, independent routing, 8 shapes): per R fit t = a + b * MB +
    c * (union + 1); leave-one-shape-out error; coefficients -> P['moe_rows']."""
    from scipy.optimize import nnls
    f = ROOT / "data/measurements/moe_rows/rt_moe_rows.jsonl"
    if not f.exists():
        return None
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    rows = []
    for r in recs:
        us = min(v["us"] for k, v in r.items() if k in ("sparse", "dense") and isinstance(v, dict))
        rows.append(dict(shape=f"{r['E']},{r['F']},{r['D']},{r['K']}", R=r["R"], us=us, mb=(r["union"] + 1) * r["expert_mb"],
                         slots=r["union"] + 1, sol=r["sol_us"]))
    import pandas as pd
    df = pd.DataFrame(rows)
    out, coef = [], {}
    for R, g in df.groupby("R"):
        A = np.c_[np.ones(len(g)), g.mb, g.slots]
        y = g.us.values
        w = 1 / y
        coef[str(R)] = [float(v) for v in nnls(A * w[:, None], y * w)[0]]
        for i in range(len(g)):
            m = np.ones(len(g), bool)
            m[i] = False
            c = nnls(A[m] * w[m, None], y[m] * w[m])[0]
            out.append(dict(R=int(R), shape=g["shape"].iloc[i], meas=float(y[i]), loo=float(A[i] @ c),
                            bw_naive=float(g.sol.iloc[i] / 0.905)))
    E = pd.DataFrame(out)
    E["err"] = (E.loo / E.meas - 1) * 100
    E["err_naive"] = (E.bw_naive / E.meas - 1) * 100
    print("MoE rows LOO |err| by R:", E.groupby("R").err.apply(lambda x: x.abs().mean()).round(1).to_dict())
    print("MoE rows bytes-only |err| by R:", E.groupby("R").err_naive.apply(lambda x: x.abs().mean()).round(1).to_dict())
    (D_ / "moe_rows_eval.json").write_text(E.to_json(orient="records"))
    return coef


if __name__ == "__main__":
    main()
