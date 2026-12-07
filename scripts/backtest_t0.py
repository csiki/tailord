"""Historical backtests of the T0 expressivity prior.

(a)  fit on DENSE models released before 2024 (+ no anchors newer than 2023)  -> predict MoE models
     variants: a_lit   = MoE term from literature priors (NOTE: the EL prior is taken from Ling 2025, so this
                         is not strictly causal),
               a_naive = MoE leverage switched off (N_eff = N_active), i.e. what a pre-2024 dense law would say
               a_all   = dense models of ALL years -> MoE
(b)  fit on dense + MoE (+ SWA variants) of all years, anchors published <= 2024 -> predict 2025-26 hybrids
     (linear-attention / SSM / short-conv / parallel hybrids) and the 2025-26 mixer anchors.

Metrics (test set only):
  * pairwise decision accuracy on anchor pairs (strict pairs and tie pairs reported separately)
  * pairwise accuracy on same-lab DB pairs (test model vs train models of the same lab released within 18
    months; label = order of observed log N_eff, i.e. benchmark-implied, token-adjusted)
  * Spearman ρ of n_eff/N (observed vs predicted multiplier) within N_active buckets
  * 80% CI coverage of observed log N_eff, RMSE, and the same metrics for a no-architecture baseline
Writes expressivity/data/backtest_results.json and prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.expressivity import fit as F  # noqa: E402
from oops.expressivity.t0 import arch_log_mult, feature_matrix  # noqa: E402

BUCKETS = [(0, 1e9), (1e9, 3e9), (3e9, 10e9), (10e9, 30e9), (30e9, 1e15)]
Z80 = 1.2816


def is_moe(m):
    return m.is_moe.astype(str).isin(["True", "1"])


def is_hybrid(m):
    return m.arch_class.str.startswith("hybrid")


def anchors_filter(anchors, max_year=None, min_year=None, axes=None):
    out = []
    for a in anchors:
        y = int(a.get("year", 2026))
        if max_year is not None and y > max_year:
            continue
        if min_year is not None and y < min_year:
            continue
        if axes is not None and a.get("axis") not in axes:
            continue
        out.append(a)
    return out


def pair_metrics(pairs, p):
    strict = [pr for pr in pairs if not pr["tie"]]
    ties = [pr for pr in pairs if pr["tie"]]
    s_ok = [F.pred_pair(pr, p) > 0 for pr in strict]
    t_ok = [abs(F.pred_pair(pr, p)) <= max(pr["tol"], 0.1) for pr in ties]
    detail = [{"anchor": pr["anchor"], "A": pr["A"], "B": pr["B"], "tie": pr["tie"],
               "pred": round(F.pred_pair(pr, p), 3),
               "target": None if pr["target"] is None else round(pr["target"], 3)} for pr in pairs]
    return {"strict_acc": float(np.mean(s_ok)) if s_ok else None, "n_strict": len(s_ok),
            "tie_acc": float(np.mean(t_ok)) if t_ok else None, "n_tie": len(t_ok), "pairs": detail}


def score_space(res: F.FitResult, test, s_all, pr):
    """Predict each test row's score from the split fit; returns per-model mean obs / pred / 80% CI."""
    from oops.expressivity.t0 import law_loss
    p = res.params
    X = feature_matrix(F.summaries(test))
    logD = dict(zip(test.model_id, X["log_D"]))
    rows = []
    for mid, g in s_all[s_all.model_id.isin(test.model_id) & s_all.benchmark.isin(p.links)].groupby("model_id"):
        mu, sd = pr.pred_logN[mid], pr.pred_sd[mid]
        h = np.array([res.harness.get(x, 0.0) for x in g.harness_id])
        hs = np.where([x in res.harness for x in g.harness_id], 0.0, F.SIG_H)

        def sc(n, hh):
            L = law_loss(n, logD[mid], p.law)
            k = np.array([p.links[b]["k"] for b in g.benchmark]); L0 = np.array([p.links[b]["L0"] for b in g.benchmark])
            f = np.array([p.links[b]["floor"] for b in g.benchmark])
            return 100 * (f + (1 - f) / (1 + np.exp(-(k * (L0 - L) + hh))))
        pred = sc(mu, h).mean()
        lo = sc(mu - Z80 * sd, h - Z80 * hs).mean() - Z80 * F.SIGMA_SCORE / np.sqrt(len(g))
        hi = sc(mu + Z80 * sd, h + Z80 * hs).mean() + Z80 * F.SIGMA_SCORE / np.sqrt(len(g))
        rows.append({"model_id": mid, "obs_score": g.value.mean(), "pred_score": pred, "lo": lo, "hi": hi, "n_rows": len(g)})
    return pd.DataFrame(rows).set_index("model_id")


def evaluate(res: F.FitResult, m_all, s_all, test_mask, train_ids, test_anchor_pairs, label, obs_full):
    p = res.params
    test = m_all[test_mask].copy()
    obs = obs_full[obs_full.index.isin(test.model_id)]
    pr = F.predict_logneff(test, p).set_index("model_id")
    d = pr.join(obs.rename("obs"), how="inner")
    # baseline: no architecture terms (pred minus arch multiplier)
    d["pred_base"] = d.pred_logN - d.arch_logmult
    d["obs_mult"] = d.obs - d.log_nact
    d["pred_mult"] = d.pred_logN - d.log_nact
    d["base_mult"] = d.pred_base - d.log_nact
    d["nact"] = np.exp(d.log_nact)
    out = {"label": label, "n_test_models": int(len(d)), "n_train_models": int(len(train_ids))}
    ss = score_space(res, test, s_all, pr)
    if len(ss):
        e = ss.obs_score - ss.pred_score
        out["score_rmse_pts"] = float(np.sqrt(np.mean(e ** 2)))
        out["score_bias_pts"] = float(e.mean())
        out["ci80_coverage_score"] = float(np.mean((ss.obs_score >= ss.lo) & (ss.obs_score <= ss.hi)))
        out["mean_ci80_width_pts"] = float((ss.hi - ss.lo).mean())
    if len(d):
        out["mean_pred_sd_logneff"] = float(d.pred_sd.mean())
        rhos, ws, rb = [], [], []
        for lo, hi in BUCKETS:
            b = d[(d.nact >= lo) & (d.nact < hi)]
            if len(b) >= 4 and b.pred_mult.std() > 1e-6:
                r = spearmanr(b.obs_mult, b.pred_mult).correlation
                r0 = spearmanr(b.obs_mult, b.base_mult).correlation if b.base_mult.std() > 1e-6 else np.nan
                rhos.append(r); ws.append(len(b)); rb.append(r0)
                out[f"spearman_bucket_{lo/1e9:g}-{hi/1e9:g}B"] = {"rho": float(r), "rho_baseline": float(r0), "n": int(len(b))}
        if rhos:
            out["spearman_weighted"] = float(np.average(rhos, weights=ws))
            rb_ok = [(r, w) for r, w in zip(rb, ws) if r == r]
            out["spearman_weighted_baseline"] = float(np.average([r for r, _ in rb_ok], weights=[w for _, w in rb_ok])) if rb_ok else None
        # same-lab DB pairs
        train = m_all[m_all.model_id.isin(train_ids)]
        obs_tr = obs_full[obs_full.index.isin(train.model_id)]
        pr_tr = F.predict_logneff(train, p).set_index("model_id")
        ok, okb, n = [], [], 0
        era = m_all.set_index("model_id").era.astype(float)
        lab = m_all.set_index("model_id").lab
        for t in d.index:
            for q in obs_tr.index:
                if lab[t] != lab[q] or abs(era[t] - era[q]) > 1.5:
                    continue
                dobs = d.obs[t] - obs_tr[q]
                if abs(dobs) < 0.1:
                    continue
                dpred = d.pred_logN[t] - pr_tr.pred_logN[q]
                dbase = d.pred_base[t] - (pr_tr.pred_logN[q] - pr_tr.arch_logmult[q])
                ok.append(np.sign(dobs) == np.sign(dpred))
                okb.append(np.sign(dobs) == np.sign(dbase))
        out["db_pair_acc"] = float(np.mean(ok)) if ok else None
        out["db_pair_acc_baseline_noarch"] = float(np.mean(okb)) if okb else None
        out["n_db_pairs"] = len(ok)
        out["per_model"] = d[["log_nact", "obs", "pred_logN", "pred_sd", "arch_logmult"]].round(3).reset_index().to_dict("records")
    out["anchors"] = pair_metrics(test_anchor_pairs, p)
    return out


def run(label, m_all, s_all, train_mask, test_mask, train_anchors, test_anchors, obs_full, prior_overrides=None):
    tr = m_all[train_mask]
    res = F.fit_two_stage(tr, s_all, train_anchors or None, prior_overrides=prior_overrides)
    pairs = F.anchor_pairs(test_anchors, res.params) if test_anchors else []
    out = evaluate(res, m_all, s_all, test_mask, list(res.models.model_id), pairs, label, obs_full)
    out["fit_arch"] = {k: round(v, 4) for k, v in res.params.arch.items()}
    out["train_score_rmse"] = res.diagnostics["score_rmse"]
    return out


def main():
    m, s = F.load_db()
    anchors = F.load_anchors()
    date = pd.to_datetime(m.release_date)
    moe, hyb = is_moe(m), is_hybrid(m)
    dense = ~moe & ~hyb
    results = []
    # measurement model: full fit on all models + anchors. Its per-model benchmark-implied log N_eff (1-D fit of
    # each model's scores through the fitted links/harness offsets, no architecture terms) is the LABEL for the
    # rank/pair metrics, so labels do not depend on the split. Also saved as the production T0 fit.
    full = F.fit_two_stage(m, s, anchors)
    full.params.meta["fit_id"] = "t0-full-" + pd.Timestamp.now().strftime("%Y%m%d")
    full.params.to_json(ROOT / "expressivity/data/t0_fit.json")
    obs_full = F.observed_logneff(m, s, full.params, full.harness)
    obs_full = obs_full[(obs_full > 10.5) & (obs_full < 39.5)]  # drop unidentified (floor/ceiling) models

    moe_test = moe & ~hyb
    moe_anchors = anchors_filter(anchors, axes={"moe"})
    pre24_anchors = anchors_filter(anchors, max_year=2023)
    dense_pre24 = dense & (date < "2024-01-01")
    results.append(run("a_lit: dense<2024 -> MoE (EL prior from literature)", m, s, dense_pre24, moe_test,
                       pre24_anchors, moe_anchors, obs_full))
    results.append(run("a_naive: dense<2024 -> MoE (no MoE leverage: e1=0)", m, s, dense_pre24, moe_test,
                       pre24_anchors, moe_anchors, obs_full,
                       prior_overrides={"e1": (0.0, 1e-3, -1e-2, 1e-2), "e3": (0.0, 1e-3, 0.0, 1e-2)}))
    results.append(run("a_all: dense (all years) -> MoE", m, s, dense, moe_test,
                       anchors_filter(anchors, axes={"gate", "precision", "shape", "sparse_attn"}), moe_anchors, obs_full))
    hyb_test = hyb & (date >= "2025-01-01")
    mixer25 = anchors_filter(anchors, min_year=2025, axes={"mixer"})
    results.append(run("b: dense+MoE (all years, anchors<=2024) -> 2025-26 hybrids", m, s, ~hyb, hyb_test,
                       anchors_filter(anchors, max_year=2024), mixer25, obs_full))
    results.append(run("b_noanchor: dense+MoE, no anchors -> 2025-26 hybrids (mixer terms = literature priors)", m, s,
                       ~hyb, hyb_test, [], mixer25, obs_full))
    # in-sample reference: all models + all anchors (how well anchors are reproduced; NOT a backtest)
    results.append(run("in-sample: all models + all anchors", m, s, m.model_id.notna(), m.model_id.notna(),
                       anchors, anchors, obs_full))

    (ROOT / "expressivity/data/backtest_results.json").write_text(json.dumps(results, indent=1, default=float))
    for r in results:
        print("\n==", r["label"])
        keys = ["n_train_models", "n_test_models", "score_rmse_pts", "score_bias_pts", "ci80_coverage_score",
                "mean_ci80_width_pts", "mean_pred_sd_logneff", "spearman_weighted", "spearman_weighted_baseline", "db_pair_acc",
                "db_pair_acc_baseline_noarch", "n_db_pairs"]
        print("  " + "  ".join(f"{k}={r.get(k):.3f}" if isinstance(r.get(k), float) else f"{k}={r.get(k)}" for k in keys))
        for k, v in r.items():
            if k.startswith("spearman_bucket"):
                print(f"  {k}: rho={v['rho']:.2f} (baseline {v['rho_baseline']:.2f}) n={v['n']}")
        an = r["anchors"]
        print(f"  anchors: strict acc={an['strict_acc']} (n={an['n_strict']}), tie acc={an['tie_acc']} (n={an['n_tie']})")
        for pr in an["pairs"]:
            if not r["label"].startswith("in-sample"):
                print(f"     {pr['anchor'][:36]:36s} {pr['A'][:16]:>16s} vs {pr['B'][:14]:14s} tie={pr['tie']!s:5} pred={pr['pred']:+.3f} target={pr['target']}")


if __name__ == "__main__":
    main()
