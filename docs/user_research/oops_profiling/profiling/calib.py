"""Calibrate + validate the simulator against measured megakernel runs (and end-to-end anchors).

Levels (each must pass before the next is trusted):
  L1 primitives   fit_hw.py residuals: stream/task/issue fits rms log error < 5 %
  L2 synthetic    mk_proto on GEMV chains (1..32 layers, lanes 1..4, page 0/32K/64K): sim vs measured MAPE < 8 %
  L3 model graphs mk_proto on real OOpS graphs (lite, main; ctx 4k..128k): MAPE < 10 %, Spearman > 0.9 across variants
  L4 end-to-end   real decoder tok/s vs prediction (when the production megakernel exists); llama.cpp anchors for the
                  kernel-per-op baseline (existing validate.py)
Residual model: log(t_meas / t_sim) ~ ridge(features of the graph + knobs). Applied on top of sim3 in the search
only if it lowers leave-one-out error; otherwise we fix the simulator instead (residuals are a smell, not a feature).

Usage: python calib.py            -> prints gate table, writes results/calib.json and residual.json
"""
import glob, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = ["lanes", "page_k", "log_tasks", "gemv_frac", "stream_frac", "alu_frac", "log_bytes_per_task"]


def features(s):
    n = max(1, s.get("n_tasks", 1))
    by = max(1, s.get("bytes", 1))
    g, st, al = s.get("gemv_n", 0), s.get("stream_n", 0), s.get("alu_n", 0)
    return [s.get("lanes", 3), s.get("page", 0) / 65536, math.log(n), g / n, st / n, al / n, math.log(by / n)]


def ridge(X, y, lam=1.0):
    X1 = np.hstack([X, np.ones((len(X), 1))])
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[-1, -1] -= lam
    return np.linalg.solve(A, X1.T @ y)


def loo(X, y, lam=1.0):
    err = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        w = ridge(X[m], y[m], lam)
        err.append(y[i] - np.append(X[i], 1) @ w)
    return np.array(err)


def resim(runs):
    """Re-run sim3 for each measured run with the CURRENT hw_measured constants (after a refit)."""
    from hw import measured
    from sim3 import simulate3
    import mk_proto
    G = measured()
    for s in runs:
        tag = s["tag"]
        kv = {p[0]: p[1:] for p in tag.split("_")[1:]}
        if tag.startswith("syn"):
            ops = mk_proto.synthetic_chain(int(tag.split("_")[0][3:]))
        else:
            ops, _ = mk_proto.ops_for(tag.split("_")[0], s.get("ctx") or 131072, tile=int(kv.get("T", 32768)),
                                      cap=int(kv.get("C", 336)), parallel="S" not in kv,
                                      n_units=int(kv["U"]) if "U" in kv else None)
        s["t_sim_s"] = simulate3(ops, G, K=s["lanes"], page=s["page"])["time"]
        s["ratio"] = s["t_meas_s"] / s["t_sim_s"]
    return runs


def main(refresh=False):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS, "mk_*.json")))]
    if not runs:
        print("no mk_*.json runs yet: run mk_proto.py first")
        return
    if refresh:
        runs = resim(runs)
    r = np.array([math.log(s["t_meas_s"] / s["t_sim_s"]) for s in runs])
    mape = float(np.mean(np.abs(np.exp(r) - 1)) * 100)
    from scipy.stats import spearmanr
    rho = float(spearmanr([s["t_meas_s"] for s in runs], [s["t_sim_s"] for s in runs])[0]) if len(runs) > 2 else float("nan")
    syn = [abs(math.exp(x) - 1) * 100 for x, s in zip(r, runs) if s["tag"].startswith("syn")]
    mdl = [abs(math.exp(x) - 1) * 100 for x, s in zip(r, runs) if not s["tag"].startswith("syn")]
    gates = dict(L2_synthetic_mape=(float(np.mean(syn)) if syn else None, 8.0),
                 L3_model_mape=(float(np.mean(mdl)) if mdl else None, 10.0), L3_spearman=(rho, 0.9))
    out = dict(n_runs=len(runs), mape_all=mape, spearman=rho, gates=gates, bias=float(np.exp(r.mean())))
    if len(runs) >= len(FEATS) + 3:
        X = np.array([features(s) for s in runs])
        e_res = loo(X, r)
        e_raw = r - r.mean()                                   # baseline: constant bias only
        out["residual_loo_rms"] = float(np.sqrt(np.mean(e_res ** 2)))
        out["bias_only_rms"] = float(np.sqrt(np.mean(e_raw ** 2)))
        w = ridge(X, r)
        use = out["residual_loo_rms"] < 0.8 * out["bias_only_rms"]
        json.dump(dict(features=FEATS, w=w.tolist(), use=bool(use), bias=float(r.mean())),
                  open(os.path.join(RESULTS, "residual.json"), "w"), indent=1)
        out["residual_model_used"] = bool(use)
    json.dump(out, open(os.path.join(RESULTS, "calib.json"), "w"), indent=1)
    print(f"{'run':40s} {'meas us':>9s} {'sim us':>9s} {'ratio':>6s}")
    for s in runs:
        print(f"{s['tag']:40s} {s['t_meas_s']*1e6:9.1f} {s['t_sim_s']*1e6:9.1f} {s['t_meas_s']/s['t_sim_s']:6.3f}")
    for k, (v, thr) in gates.items():
        if v is None or (isinstance(v, float) and math.isnan(v)):
            print(f"{k:22s}  n/a")
        else:
            okk = v >= thr if "spearman" in k else v <= thr
            print(f"{k:22s} {v:7.2f}  (gate {thr})  {'PASS' if okk else 'FAIL'}")
    return out


def corrected_time(t_sim, s_like):
    """Apply residual model (if accepted) to a sim time. s_like: dict with the same fields as a mk summary."""
    p = os.path.join(RESULTS, "residual.json")
    if not os.path.exists(p):
        return t_sim
    m = json.load(open(p))
    if not m["use"]:
        return t_sim * math.exp(m["bias"])
    return t_sim * math.exp(np.append(features(s_like), 1) @ np.array(m["w"]))


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
