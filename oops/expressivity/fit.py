"""Hierarchical (MAP) fit of the T0 prior on the public-model DB + matched-ablation anchors.

Model (per base-model score row r of model i, benchmark b, reporting table h):

    log N_eff,i = log N_act,i + archmult(x_i; θ) + u_family(i) + u_year(i) + τ·(t_i − 2024) + ε_i
    L_i         = E + A·N_eff,i^−α + B·D_i^−β                          (Besiroglu-refit Chinchilla law, fixed)
    s_r         = 100·[f_b + (1 − f_b)·σ(k_b·(L0_b − L_i) + h_h)] + noise(σ_s)

Random effects u_family ~ N(0, σ_f²), u_year ~ N(0, σ_y²), h_h ~ N(0, σ_h²), ε_i ~ N(0, σ_ε²) are ridge
(Gaussian-prior) terms, so data quality / lab recipe / harness differences are not credited to architecture.
Architecture coefficients θ carry literature priors (``t0.ARCH_PRIORS``). Anchors (same-lab ablations) enter
as extra residuals  (Δ log N_eff predicted − Δ log N_eff implied by the anchor) / σ_anchor.

Solved with scipy.optimize.least_squares (trf, sparse Jacobian). Parameter covariance of θ from the
Gauss-Newton approximation (JᵀJ)⁻¹ restricted to θ.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.optimize import least_squares, brentq

from . import t0
from .t0 import ARCH_NAMES, ARCH_PRIORS, T0Params, arch_log_mult, feature_matrix, law_loss, dL_dlogN

DATA = Path(__file__).resolve().parents[2] / "expressivity/data"
FLOORS = {"MMLU": 0.25, "MMLU-Pro": 0.10, "BBH": 0.20, "GSM8K": 0.0, "HumanEval": 0.0, "MATH": 0.0,
          "ARC-C": 0.25, "HellaSwag": 0.25, "MBPP": 0.0, "GPQA": 0.25, "EvalPlus": 0.0}
FIT_BENCHES = ["MMLU", "MMLU-Pro", "BBH", "GSM8K", "HumanEval", "MATH", "ARC-C", "HellaSwag", "MBPP"]
SIGMA_SCORE = 4.0          # points; per-row noise (contamination, prompt format, harness quirks)
SIG_FAM, SIG_YEAR, SIG_H, SIG_EPS = 0.5, 0.2, 0.4, 0.3
ANCHOR_WEIGHT = 1.0
SUMMARY_COLS = ["n_active_nonemb", "n_total_nonemb", "d_model", "n_layers", "n_mixer_layers", "n_dense_ffn_layers",
                "n_moe_layers", "frac_global", "frac_local", "frac_linear", "frac_conv", "linear_types",
                "swa_window", "is_moe", "moe_act_ratio", "moe_granularity", "output_gate", "n_parallel_hybrid",
                "train_tokens"]


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def load_db(models_path=DATA / "models.parquet", scores_path=DATA / "scores.parquet", include_derived=False):
    m = pd.read_parquet(models_path)
    if not include_derived:
        m = m[m.derived.isna()]
    s = pd.read_parquet(scores_path)
    s = s[s.in_model_list.astype(str).isin(["True", "true", "1"]) & s.benchmark.isin(FIT_BENCHES)].copy()
    s = s[s.model_id.isin(m.model_id)]
    # drop near-duplicate rows (same model/bench/harness)
    s = s.groupby(["model_id", "benchmark", "harness_id"], as_index=False).agg(value=("value", "mean"),
                                                                              source_url=("source_url", "first"))
    return m, s


def summaries(m: pd.DataFrame) -> list[dict]:
    out = []
    for _, r in m.iterrows():
        d = {c: (None if (isinstance(r[c], float) and np.isnan(r[c])) else r[c]) for c in SUMMARY_COLS if c in r}
        d["is_moe"] = bool(d.get("is_moe")) and str(d.get("is_moe")) not in ("False", "0")
        d["output_gate"] = str(d.get("output_gate")) in ("True", "1")
        out.append(d)
    return out


def load_anchors(path=DATA / "anchors.yaml") -> list[dict]:
    return yaml.safe_load(open(path))["anchors"]


def _num(v):
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def arm_summary(anchor: dict, arm: str) -> dict:
    d = {k: _num(v) for k, v in anchor.get("base", {}).items()}
    d.update({k: _num(v) for k, v in anchor["arms"][arm].get("spec", {}).items()})
    d.setdefault("frac_global", 1.0 - (d.get("frac_local") or 0) - (d.get("frac_linear") or 0) - (d.get("frac_conv") or 0))
    d.setdefault("n_total_nonemb", d.get("n_active_nonemb"))
    return d


# ----------------------------------------------------------------------------------------------
# anchors -> target Δ log N_eff
# ----------------------------------------------------------------------------------------------
def _pred_logneff(summ: dict, p: T0Params) -> float:
    X = feature_matrix([summ])
    return float(X["log_nact"][0] + arch_log_mult(X, p.arch, p)[0])


def _slope_score(bench: str, level: float | None, logN: float, logD: float, p: T0Params) -> float:
    """d score / d log N_eff for a benchmark link, at the score level (if given) else at the predicted point."""
    lk = p.links.get(bench) or p.links.get("MMLU")
    f = lk["floor"]
    if level is not None and 100 * f + 1 < level < 99:
        q = (level / 100 - f) / (1 - f)
        L = lk["L0"] - math.log(q / (1 - q)) / lk["k"]
        # find logN at which law gives L
        try:
            logN = brentq(lambda n: law_loss(n, logD, p.law) - L, 10, 40)
        except ValueError:
            pass
    L = float(law_loss(logN, logD, p.law))
    sg = 1 / (1 + math.exp(-lk["k"] * (lk["L0"] - L)))
    ds_dL = -100 * (1 - f) * lk["k"] * sg * (1 - sg)
    return ds_dL * float(dL_dlogN(logN, p.law))


def anchor_pairs(anchors: list[dict], p: T0Params, only_fit: bool = False) -> list[dict]:
    """Expand anchors into pairs with target Δlog N_eff (A − B) where derivable."""
    out = []
    for a in anchors:
        if only_fit and not a.get("use_in_fit"):
            continue
        for pr in a.get("pairs", []):
            A, B = pr[0], pr[1]
            tie = len(pr) > 2 and pr[2] == "tie"
            sA, sB = arm_summary(a, A), arm_summary(a, B)
            nB = _pred_logneff(sB, p)
            logD = math.log(sB.get("train_tokens") or 1e12)
            target = None
            claim = a.get("claim")
            metric = a.get("metric")
            vA = a["arms"][A].get(metric) if metric else None
            vB = a["arms"][B].get(metric) if metric else None
            if claim == "scores" and vA is not None and vB is not None:
                bench = a.get("score_benchmark", metric)
                if bench not in p.links:
                    bench = "MMLU"
                level = a.get("score_level", (vA + vB) / 2)
                slope = _slope_score(bench, level, nB, logD, p)
                target = (vA - vB) / slope if abs(slope) > 1e-6 else None
            elif claim == "loss" and vA is not None:
                LA = math.log(vA) if "ppl" in metric else vA
                LB = math.log(vB) if "ppl" in metric else vB
                target = (LA - LB) / float(dL_dlogN(nB, p.law))
            elif claim in ("data_eff", "compute_eff"):
                k = float(a["factor"])
                law = p.law
                Dm = math.exp(logD)
                if claim == "data_eff":
                    rhs = law["A"] * math.exp(-law["alpha"] * nB) + law["B"] * Dm ** -law["beta"] * (k ** -law["beta"] - 1)
                else:
                    rhs = law["A"] * math.exp(-law["alpha"] * (nB + 0.5 * math.log(k))) + \
                        law["B"] * Dm ** -law["beta"] * (k ** (-0.5 * law["beta"]) - 1)
                if rhs > 0:
                    target = -math.log(rhs / law["A"]) / law["alpha"] - nB
            elif claim == "neff_ratio":
                target = math.log(float(a["factor"]))
            elif claim == "tie":
                target = 0.0
            sigma = float(a.get("tol", a.get("sigma", 0.15))) if (claim == "tie") else float(a.get("sigma", 0.15))
            out.append({"anchor": a["id"], "axis": a.get("axis"), "year": a.get("year"), "A": A, "B": B, "tie": tie,
                        "sA": sA, "sB": sB, "target": target, "sigma": sigma, "use_in_fit": bool(a.get("use_in_fit")),
                        "controlled": a.get("controlled", True), "tol": float(a.get("tol", 0.1))})
    return out


def pred_pair(pr: dict, p: T0Params) -> float:
    return _pred_logneff(pr["sA"], p) - _pred_logneff(pr["sB"], p)


# ----------------------------------------------------------------------------------------------
# the fit
# ----------------------------------------------------------------------------------------------
@dataclasses.dataclass
class FitResult:
    params: T0Params
    models: pd.DataFrame          # with u_family, u_year, eps, pred columns
    harness: dict
    diagnostics: dict


def fit(m: pd.DataFrame, s: pd.DataFrame, anchor_list: list[dict] | None = None, verbose: int = 0,
        init: T0Params | None = None, max_nfev: int = 200, prior_overrides: dict | None = None) -> FitResult:
    priors = dict(ARCH_PRIORS)
    priors.update(prior_overrides or {})
    m = m.reset_index(drop=True).copy()
    s = s[s.model_id.isin(m.model_id)].copy()
    has = set(s.model_id)
    m = m[m.model_id.isin(has)].reset_index(drop=True)
    X = feature_matrix(summaries(m))
    nM = len(m)
    fams = sorted(m.family.unique())
    years = sorted(m.year.dropna().astype(int).unique())
    benches = [b for b in FIT_BENCHES if b in set(s.benchmark)]
    hars = sorted(s.harness_id.unique())
    fam_idx = m.family.map({f: i for i, f in enumerate(fams)}).to_numpy()
    yr_idx = m.year.astype(int).map({y: i for i, y in enumerate(years)}).to_numpy()
    tt = (m.era.astype(float).fillna(2024.0) - 2024.0).to_numpy()
    mid = {k: i for i, k in enumerate(m.model_id)}
    r_m = s.model_id.map(mid).to_numpy()
    r_b = s.benchmark.map({b: i for i, b in enumerate(benches)}).to_numpy()
    r_h = s.harness_id.map({h: i for i, h in enumerate(hars)}).to_numpy()
    r_v = s.value.to_numpy(float)
    floors = np.array([FLOORS[b] for b in benches])
    p0 = init or T0Params()

    # parameter layout
    nA, nB, nF, nY, nH = len(ARCH_NAMES), len(benches), len(fams), len(years), len(hars)
    o_a, o_k, o_L = 0, nA, nA + nB
    o_f = o_L + nB
    o_y, o_h, o_e = o_f + nF, o_f + nF + nY, o_f + nF + nY + nH
    o_c = o_e + nM  # global intercept of log N_eff (data-recipe level of the DB average)
    nP = o_c + 1
    x0 = np.zeros(nP)
    lo, hi = np.full(nP, -np.inf), np.full(nP, np.inf)
    for i, k in enumerate(ARCH_NAMES):
        x0[o_a + i] = priors[k][0] if (prior_overrides and k in prior_overrides) else p0.arch.get(k, priors[k][0])
        lo[o_a + i], hi[o_a + i] = priors[k][2], priors[k][3]
        x0[o_a + i] = np.clip(x0[o_a + i], lo[o_a + i] + 1e-6, hi[o_a + i] - 1e-6)
    for j, b in enumerate(benches):
        lk = p0.links.get(b, {"k": 12.0, "L0": 2.05})
        x0[o_k + j], x0[o_L + j] = math.log(lk["k"]), lk["L0"]

    pairs = []
    if anchor_list:
        # targets are computed with links from a DB-only pass (or init links); fixed during this fit
        pairs = [pr for pr in anchor_pairs(anchor_list, p0 if p0.links else _links_default(benches, p0), only_fit=True)
                 if pr["target"] is not None]
    XA = feature_matrix([pr["sA"] for pr in pairs]) if pairs else None
    XB = feature_matrix([pr["sB"] for pr in pairs]) if pairs else None
    tgt = np.array([pr["target"] for pr in pairs]) if pairs else np.zeros(0)
    sig = np.array([pr["sigma"] for pr in pairs]) if pairs else np.zeros(0)
    logD = X["log_D"]
    prior_mu = np.array([priors[k][0] for k in ARCH_NAMES])
    prior_sd = np.array([priors[k][1] for k in ARCH_NAMES])

    def unpack_arch(x):
        return {k: x[o_a + i] for i, k in enumerate(ARCH_NAMES)}

    def resid(x):
        a = unpack_arch(x)
        am = arch_log_mult(X, a, p0)
        logN = X["log_nact"] + am + x[o_f + fam_idx] + x[o_y + yr_idx] + a["tau_time"] * tt + x[o_e:o_e + nM] + x[o_c]
        L = law_loss(logN, logD, p0.law)
        k = np.exp(x[o_k + r_b])
        z = k * (x[o_L + r_b] - L[r_m]) + x[o_h + r_h]
        f = floors[r_b]
        pred = 100 * (f + (1 - f) / (1 + np.exp(-z)))
        r_scores = (r_v - pred) / SIGMA_SCORE
        r_prior = (x[o_a:o_a + nA] - prior_mu) / prior_sd
        r_re = np.concatenate([x[o_f:o_y] / SIG_FAM, x[o_y:o_h] / SIG_YEAR, x[o_h:o_e] / SIG_H, x[o_e:o_c] / SIG_EPS])
        r_link = np.concatenate([(x[o_k:o_L] - math.log(12)) / 1.5, (x[o_L:o_f] - 2.05) / 0.5, [x[o_c] / 0.3]])
        if pairs:
            pa = XA["log_nact"] + arch_log_mult(XA, a, p0)
            pb = XB["log_nact"] + arch_log_mult(XB, a, p0)
            r_anc = ANCHOR_WEIGHT * ((pa - pb) - tgt) / sig
        else:
            r_anc = np.zeros(0)
        return np.concatenate([r_scores, r_prior, r_re, r_link, r_anc])

    # Jacobian sparsity
    nR_s = len(r_v)
    rows, cols = [], []
    for rr in range(nR_s):
        i = r_m[rr]
        for c in (o_k + r_b[rr], o_L + r_b[rr], o_f + fam_idx[i], o_y + yr_idx[i], o_h + r_h[rr], o_e + i, o_c):
            rows.append(rr)
            cols.append(c)
        rows.extend([rr] * nA)
        cols.extend(range(o_a, o_a + nA))
    base = nR_s
    for j in range(nA):
        rows.append(base + j); cols.append(o_a + j)
    base += nA
    for j in range(nF + nY + nH + nM):
        rows.append(base + j); cols.append(o_f + j)
    base += nF + nY + nH + nM
    for j in range(2 * nB):
        rows.append(base + j); cols.append(o_k + j)
    rows.append(base + 2 * nB); cols.append(o_c)
    base += 2 * nB + 1
    for j in range(len(pairs)):
        rows.extend([base + j] * nA); cols.extend(range(o_a, o_a + nA))
    nR = base + len(pairs)
    sparsity = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nR, nP)).tocsr()

    res = least_squares(resid, x0, bounds=(lo, hi), jac_sparsity=sparsity, method="trf", x_scale="jac",
                        max_nfev=max_nfev, verbose=verbose)
    x = res.x
    a = unpack_arch(x)
    # covariance of arch coefficients (Gauss-Newton)
    J = res.jac.tocsc() if sp.issparse(res.jac) else sp.csc_matrix(res.jac)
    JtJ = (J.T @ J).toarray()
    try:
        cov_full = np.linalg.pinv(JtJ)
        cov = cov_full[o_a:o_a + nA, o_a:o_a + nA]
    except np.linalg.LinAlgError:
        cov = None
    links = {b: {"k": float(np.exp(x[o_k + j])), "L0": float(x[o_L + j]), "floor": FLOORS[b]} for j, b in enumerate(benches)}
    am = arch_log_mult(X, a, p0)
    m["arch_logmult"] = am
    m["u_family"] = x[o_f + fam_idx]
    m["u_year"] = x[o_y + yr_idx]
    m["trend"] = a["tau_time"] * tt
    m["eps"] = x[o_e:o_e + nM]
    m["c0"] = x[o_c]
    m["logN_fit"] = X["log_nact"] + am + m.u_family + m.u_year + m.trend + m.eps + x[o_c]
    sc = resid(x)[:nR_s] * SIGMA_SCORE
    params = dataclasses.replace(p0, arch={k: float(v) for k, v in a.items()}, links=links,
                                 arch_cov=cov.tolist() if cov is not None else None)
    harness = {h: float(x[o_h + j]) for j, h in enumerate(hars)}
    params.meta = {
        "families": {f: float(x[o_f + j]) for j, f in enumerate(fams)},
        "years": {int(y): float(x[o_y + j]) for j, y in enumerate(years)},
        "harness": harness,
        "envelope": {"log_nact": (float(X["log_nact"].min()), float(X["log_nact"].max())),
                     "log_D": (float(X["log_D"].min()), float(X["log_D"].max())),
                     "linear_types": sorted({t for v in m.linear_types.dropna() for t in str(v).split(",") if t})},
        "c0": float(x[o_c]),
        "n_models": int(nM), "n_score_rows": int(nR_s), "n_anchor_pairs": len(pairs),
    }
    diag = {"cost": float(res.cost), "score_rmse": float(np.sqrt(np.mean(sc ** 2))), "nfev": int(res.nfev),
            "status": int(res.status), "anchor_resid": (((arch_pair_pred(pairs, params)) - tgt) / sig).tolist() if pairs else []}
    _empirical_sigmas(m, params)
    return FitResult(params, m, harness, diag)


def arch_pair_pred(pairs, p):
    return np.array([pred_pair(pr, p) for pr in pairs])


def _links_default(benches, p0: T0Params) -> T0Params:
    return dataclasses.replace(p0, links={b: {"k": 12.0, "L0": 2.05, "floor": FLOORS[b]} for b in FIT_BENCHES})


def _empirical_sigmas(m: pd.DataFrame, p: T0Params):
    """Predictive scatter of log N_eff: seen family (eps only) and unseen family (family + eps)."""
    p.sigma_model = float(np.sqrt(np.mean(m.eps ** 2) + 1e-6))
    p.sigma_family = float(np.sqrt(np.mean((m.u_family + m.eps) ** 2)))
    p.sigma_year = float(np.sqrt(np.mean(m.u_year ** 2) + 1e-6))


def fit_two_stage(m, s, anchors=None, verbose=0, max_nfev=200, prior_overrides=None) -> FitResult:
    """Stage 1: DB only (learn benchmark links). Stage 2: DB + anchors (targets use stage-1 links)."""
    r1 = fit(m, s, None, verbose=verbose, max_nfev=max_nfev, prior_overrides=prior_overrides)
    if not anchors:
        return r1
    r2 = fit(m, s, anchors, verbose=verbose, init=r1.params, max_nfev=max_nfev, prior_overrides=prior_overrides)
    r2.diagnostics["stage1_score_rmse"] = r1.diagnostics["score_rmse"]
    return r2


# ----------------------------------------------------------------------------------------------
# evaluation helpers (backtests)
# ----------------------------------------------------------------------------------------------
def observed_logneff(m: pd.DataFrame, s: pd.DataFrame, p: T0Params, harness: dict) -> pd.Series:
    """Per-model log N_eff that best explains its scores given fitted links/harness offsets (1-D fit each)."""
    out = {}
    X = feature_matrix(summaries(m))
    for i, r in enumerate(m.itertuples()):
        rows = s[(s.model_id == r.model_id) & s.benchmark.isin(p.links)]
        if rows.empty:
            continue
        b = rows.benchmark.to_numpy()
        v = rows.value.to_numpy(float)
        h = np.array([harness.get(x, 0.0) for x in rows.harness_id])
        k = np.array([p.links[x]["k"] for x in b])
        L0 = np.array([p.links[x]["L0"] for x in b])
        f = np.array([p.links[x]["floor"] for x in b])
        logD = X["log_D"][i]

        def r_(n):
            L = law_loss(n[0], logD, p.law)
            return (v - 100 * (f + (1 - f) / (1 + np.exp(-(k * (L0 - L) + h))))) / SIGMA_SCORE
        sol = least_squares(r_, x0=[X["log_nact"][i]], bounds=([10.0], [40.0]))
        # skip models whose scores are all at the floor (unidentifiable)
        if np.all(v <= 100 * f + 3):
            continue
        out[r.model_id] = float(sol.x[0])
    return pd.Series(out)


def predict_logneff(m: pd.DataFrame, p: T0Params, use_family: bool = True) -> pd.DataFrame:
    """Predicted log N_eff (with seen-family / seen-year effects and time trend) and its sd."""
    X = feature_matrix(summaries(m))
    am = arch_log_mult(X, p.arch, p)
    fam = p.meta.get("families", {})
    yrs = p.meta.get("years", {})
    tt = (m.era.astype(float).fillna(2024.0) - 2024.0).to_numpy()
    uf = np.array([fam.get(f, 0.0) if use_family else 0.0 for f in m.family])
    seen = np.array([f in fam for f in m.family]) & use_family
    uy = np.array([yrs.get(int(y), 0.0) if y == y else 0.0 for y in m.year])
    yseen = np.array([int(y) in yrs if y == y else False for y in m.year])
    pred = X["log_nact"] + am + uf + uy + p.arch["tau_time"] * tt + p.meta.get("c0", 0.0)
    g = np.stack([_grad_rows(X, p, k) for k in ARCH_NAMES], axis=1)
    cov = np.asarray(p.arch_cov) if p.arch_cov is not None else np.zeros((len(ARCH_NAMES),) * 2)
    pvar = np.einsum("ij,jk,ik->i", g, cov, g)
    var = pvar + np.where(seen, p.sigma_model ** 2, p.sigma_family ** 2) + np.where(yseen, 0.0, p.sigma_year ** 2)
    return pd.DataFrame({"model_id": m.model_id.values, "pred_logN": pred, "pred_sd": np.sqrt(var),
                         "arch_logmult": am, "log_nact": X["log_nact"], "family_seen": seen}, index=m.index)


def _grad_rows(X, p, k, eps=1e-4):
    a2 = dict(p.arch)
    a2[k] += eps
    g = (arch_log_mult(X, a2, p) - arch_log_mult(X, p.arch, p)) / eps
    if k == "tau_time":
        g = g * 0
    return g
