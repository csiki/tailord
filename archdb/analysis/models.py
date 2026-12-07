"""Architecture -> capability predictors. Several model families, 4 validation schemes, ranking.

Targets (multi-task, masked): OLL v2 (6, one harness, baseline-normalized 0-100) + pooled MMLU / MMLU-Pro.
Features: scale (N_active, N_total, N_emb), data (D + missing flag, tokens/param), time (year), architecture shape /
mixer / MoE / attention details, post-training kind.

Models
  M0  size-only linear (logN_active) per target                                  floor
  M1  IRT-core: shared latent g = linear(core: logN_act, logN_tot, year, logD, kind); y_j = lo_j + (100-lo_j)σ(a_j(g-b_j))
  M2  IRT-full: same but g = linear(all features), L2
  M3  Ridge per target, all features (+ logN spline)
  M4  LightGBM per target, all features
  M5  IRT-core prior + LightGBM on residuals (all features)                       physics prior + learned correction
  M6  multi-task MLP (shared trunk, 8 heads, masked loss)
  M7  kNN (k=7) on standardized features
  M8  IRT-MLP: g = MLP(all features) through the IRT link                         nonlinear latent
Validation
  random5   random 5-fold
  org5      GroupKFold by org (leave-labs-out: no lab recipe leakage)
  time      train year < 2024.5, test >= 2024.5
  size      train logN_active < 9.85 (≈7B), test larger (size extrapolation)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")
torch.set_num_threads(8)
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A.parent / ".pylib"))
import lightgbm as lgb  # noqa: E402

TARGETS = ["oll2_mmlu_pro", "oll2_bbh", "oll2_gpqa", "oll2_math_l5", "oll2_musr", "oll2_ifeval", "pool_mmlu", "pool_mmlu_pro"]
LO = {"pool_mmlu": 25.0, "pool_mmlu_pro": 10.0}  # chance floors (raw %); OLL v2 values are already baseline-normalized
CORE = ["logN_active", "logN_total", "yr", "logD_imp", "D_missing", "k_instruct", "k_reasoning", "finetune"]
ARCH = ["logN_emb", "emb_frac", "log_aspect", "log_layers", "log_d_model", "log_gqa", "head_dim", "ffn_ratio", "log_vocab", "tied",
        "log_context", "log_rope_theta", "frac_global", "frac_local", "frac_linear", "frac_conv", "hybrid", "is_moe", "log_sparsity",
        "moe_experts", "moe_top_k", "moe_shared", "mla", "qk_norm", "mtp", "glu_act", "multimodal", "log_tpp"]
ALL = CORE + ARCH
# size-invariant architecture descriptors (ratios / flags): extrapolate in N without re-encoding size through d_model, layers ...
ARCH_INV = ["emb_frac", "log_aspect", "log_gqa", "head_dim", "ffn_ratio", "log_vocab", "tied", "log_context", "log_rope_theta",
            "frac_global", "frac_local", "frac_linear", "frac_conv", "hybrid", "is_moe", "log_sparsity", "moe_top_k", "moe_shared",
            "mla", "qk_norm", "mtp", "glu_act", "multimodal"]
INV = CORE + ARCH_INV


def load():
    w = pd.read_parquet(A / "data/wide.parquet")
    w = w[w[TARGETS].notna().any(axis=1)].reset_index(drop=True)
    w["yr"] = w.year - 2024
    w["k_instruct"] = (w.kind == "instruct").astype(float)
    w["k_reasoning"] = (w.kind == "reasoning").astype(float)
    if TARGETS[0].startswith("aa_") and "aa_reasoning" in w:  # frontier targets: AA's own reasoning-mode flag
        w["k_reasoning"] = np.maximum(w.k_reasoning, w.aa_reasoning.fillna(0))
    w["finetune"] = w.is_finetune.astype(float)
    w["D_missing"] = w.logD.isna().astype(float)
    # impute logD from (logN_active, year) on known rows: tokens/param drifted up over time
    k = w.logD.notna()
    X = np.c_[np.ones(k.sum()), w.logN_active[k], w.yr[k]]
    b = np.linalg.lstsq(X, w.logD[k], rcond=None)[0]
    w["logD_imp"] = w.logD.fillna(pd.Series(np.c_[np.ones(len(w)), w.logN_active, w.yr] @ b))
    for c in ("moe_experts", "moe_top_k", "moe_shared"):
        w[c] = np.log2(w[c].fillna(0) + 1)
    return w


class Prep:
    """median-impute + standardize; NaN kept for LightGBM."""

    def fit(self, X):
        self.med = np.nanmedian(X, 0)
        self.med = np.where(np.isfinite(self.med), self.med, 0)
        Z = np.where(np.isfinite(X), X, self.med)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9
        return self

    def __call__(self, X):
        return (np.where(np.isfinite(X), X, self.med) - self.mu) / self.sd


# ------------------------------------------------------------------ models (fit(Xdf, Y) / predict(Xdf) -> (n, T))
class M0:
    name = "M0 size-only linear"

    def fit(self, d, Y):
        self.b = []
        for j in range(Y.shape[1]):
            m = np.isfinite(Y[:, j])
            X = np.c_[np.ones(m.sum()), d.logN_active.values[m]]
            self.b.append(np.linalg.lstsq(X, Y[m, j], rcond=None)[0])
        return self

    def predict(self, d):
        return np.stack([b[0] + b[1] * d.logN_active.values for b in self.b], 1)


class IRT:
    """y_j = lo_j + (100 - lo_j) * sigmoid(a_j * (g - b_j)),  g = f(x).  Masked MSE, Adam."""

    def __init__(self, feats, hidden=0, l2=1e-3, epochs=1500, lr=0.02, name=None, seed=0, year_mode="linear"):
        self.feats, self.hidden, self.l2, self.epochs, self.lr, self.seed = feats, hidden, l2, epochs, lr, seed
        self.name, self.year_mode = name, year_mode

    def _yr(self, d):
        """year handling: linear (extrapolates the trend), clip (no progress beyond the last training date),
        log (diminishing returns: log of years since 2019)."""
        if self.year_mode == "linear" or "yr" not in self.feats:
            return d
        d = d.copy()
        if self.year_mode == "clip":
            d["yr"] = d.yr.clip(upper=self.ymax)
        elif self.year_mode == "log":
            d["yr"] = np.log(np.maximum(d.yr + 5, 0.5))
        return d

    def _net(self, p):
        if self.hidden:
            return torch.nn.Sequential(torch.nn.Linear(p, self.hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(self.hidden, self.hidden), torch.nn.GELU(), torch.nn.Linear(self.hidden, 1))
        return torch.nn.Linear(p, 1)

    def fit(self, d, Y):
        torch.manual_seed(self.seed)
        self.ymax = d.yr.max()
        d = self._yr(d)
        X = d[self.feats].values.astype(float)
        self.pp = Prep().fit(X)
        X = torch.tensor(self.pp(X), dtype=torch.float32)
        T = Y.shape[1]
        self.lo = torch.tensor([LO.get(t, 0.0) for t in TARGETS[:T]])
        y = torch.tensor(np.nan_to_num(Y), dtype=torch.float32)
        mk = torch.tensor(np.isfinite(Y), dtype=torch.float32)
        sd = torch.tensor(np.nanstd(Y, 0), dtype=torch.float32)
        self.f = self._net(X.shape[1])
        self.a = torch.nn.Parameter(torch.ones(T))
        self.b = torch.nn.Parameter(torch.zeros(T))
        opt = torch.optim.Adam(list(self.f.parameters()) + [self.a, self.b], lr=self.lr, weight_decay=0)
        for ep in range(self.epochs):
            self.f.train()
            opt.zero_grad()
            g = self.f(X)
            p = self.lo + (100 - self.lo) * torch.sigmoid(self.a * (g - self.b))
            loss = ((((p - y) / sd) ** 2) * mk).sum() / mk.sum() + self.l2 * sum((q ** 2).sum() for q in self.f.parameters())
            loss.backward()
            opt.step()
        return self

    def latent(self, d):
        d = self._yr(d)
        self.f.eval()
        with torch.no_grad():
            return self.f(torch.tensor(self.pp(d[self.feats].values.astype(float)), dtype=torch.float32)).numpy()[:, 0]

    def predict(self, d):
        d = self._yr(d)
        self.f.eval()
        with torch.no_grad():
            g = self.f(torch.tensor(self.pp(d[self.feats].values.astype(float)), dtype=torch.float32))
            return (self.lo + (100 - self.lo) * torch.sigmoid(self.a * (g - self.b))).numpy()


class OrgIRT(IRT):
    """IRT + per-lab random offset on the latent g (L2-shrunk = partial pooling). Unknown lab -> offset 0."""

    def __init__(self, feats, lam=0.05, **kw):
        super().__init__(feats, **kw)
        self.lam = lam

    def fit(self, d, Y):
        torch.manual_seed(self.seed)
        self.ymax = d.yr.max()
        d = self._yr(d)
        Xn = d[self.feats].values.astype(float)
        self.pp = Prep().fit(Xn)
        X = torch.tensor(self.pp(Xn), dtype=torch.float32)
        orgs = d.org.fillna("?").values
        self.orgs = {o: i for i, o in enumerate(sorted(set(orgs)))}
        oi = torch.tensor([self.orgs[o] for o in orgs])
        T = Y.shape[1]
        self.lo = torch.tensor([LO.get(t, 0.0) for t in TARGETS[:T]])
        y = torch.tensor(np.nan_to_num(Y), dtype=torch.float32)
        mk = torch.tensor(np.isfinite(Y), dtype=torch.float32)
        sd = torch.tensor(np.nanstd(Y, 0), dtype=torch.float32)
        self.f = self._net(X.shape[1])
        self.u = torch.nn.Parameter(torch.zeros(len(self.orgs)))
        self.a = torch.nn.Parameter(torch.ones(T))
        self.b = torch.nn.Parameter(torch.zeros(T))
        opt = torch.optim.Adam(list(self.f.parameters()) + [self.a, self.b, self.u], lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            g = self.f(X)[:, 0] + self.u[oi]
            p = self.lo + (100 - self.lo) * torch.sigmoid(self.a * (g[:, None] - self.b))
            loss = ((((p - y) / sd) ** 2) * mk).sum() / mk.sum() + self.l2 * sum((q ** 2).sum() for q in self.f.parameters()) \
                + self.lam * (self.u ** 2).mean()
            loss.backward()
            opt.step()
        return self

    def offset(self, d):
        return torch.tensor([float(self.u[self.orgs[o]]) if o in self.orgs else 0.0 for o in d.org.fillna("?").values])

    def latent(self, d):
        return super().latent(d) + self.offset(d).numpy()

    def predict(self, d):
        d2 = self._yr(d)
        self.f.eval()
        with torch.no_grad():
            g = self.f(torch.tensor(self.pp(d2[self.feats].values.astype(float)), dtype=torch.float32))[:, 0] + self.offset(d)
            return (self.lo + (100 - self.lo) * torch.sigmoid(self.a * (g[:, None] - self.b))).numpy()


class PerTarget:
    def __init__(self, make, feats, nan_ok=False, name=None):
        self.make, self.feats, self.nan_ok, self.name = make, feats, nan_ok, name

    def fit(self, d, Y):
        X = d[self.feats].values.astype(float)
        self.pp = Prep().fit(X)
        Xp = X if self.nan_ok else self.pp(X)
        self.m = []
        for j in range(Y.shape[1]):
            k = np.isfinite(Y[:, j])
            self.m.append(self.make().fit(Xp[k], Y[k, j]))
        return self

    def predict(self, d):
        X = d[self.feats].values.astype(float)
        Xp = X if self.nan_ok else self.pp(X)
        return np.stack([m.predict(Xp) for m in self.m], 1)


def lgbm():
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=8)


class Ridge3(Ridge):
    """ridge with a quadratic + cubic term on logN_active (column 0)."""

    def _aug(self, X):
        return np.c_[X, X[:, :1] ** 2, X[:, :1] ** 3]

    def fit(self, X, y):
        return super().fit(self._aug(X), y)

    def predict(self, X):
        return super().predict(self._aug(X))


class PriorPlusGBM:
    name = "M5 IRT-core + LightGBM residual"

    def __init__(self, year_mode="linear", prior_feats=None):
        self.year_mode, self.prior_feats = year_mode, prior_feats or CORE

    def fit(self, d, Y):
        self.prior = IRT(self.prior_feats, name="prior", year_mode=self.year_mode).fit(d, Y)
        R = Y - self.prior.predict(d)
        self.res = PerTarget(lambda: lgb.LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.0,
                                                       verbose=-1, n_jobs=8), ALL, nan_ok=True).fit(d, R)
        return self

    def predict(self, d):
        return self.prior.predict(d) + self.res.predict(d)


class MTMLP:
    name = "M6 multi-task MLP"

    def __init__(self, hidden=64, epochs=800, seed=0):
        self.h, self.ep, self.seed = hidden, epochs, seed

    def fit(self, d, Y):
        torch.manual_seed(self.seed)
        X = d[ALL].values.astype(float)
        self.pp = Prep().fit(X)
        X = torch.tensor(self.pp(X), dtype=torch.float32)
        self.mu, self.sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
        y = torch.tensor(np.nan_to_num((Y - self.mu) / self.sd), dtype=torch.float32)
        mk = torch.tensor(np.isfinite(Y), dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.h), torch.nn.GELU(), torch.nn.Dropout(0.2),
                                       torch.nn.Linear(self.h, self.h), torch.nn.GELU(), torch.nn.Linear(self.h, Y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(self.ep):
            self.net.train()
            opt.zero_grad()
            loss = (((self.net(X) - y) ** 2) * mk).sum() / mk.sum()
            loss.backward()
            opt.step()
        return self

    def predict(self, d):
        self.net.eval()
        with torch.no_grad():
            p = self.net(torch.tensor(self.pp(d[ALL].values.astype(float)), dtype=torch.float32)).numpy()
        return np.clip(p * self.sd + self.mu, 0, 100)


def lgbm_mono(feats):
    mono = {"logN_active": 1, "logN_total": 1, "logD_imp": 1, "yr": 1, "logN_emb": 1}
    return lambda: lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=8, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=8,
                                     monotone_constraints=[mono.get(f, 0) for f in feats], monotone_constraints_method="advanced")


class Ens:
    def __init__(self, makers, weights=None):
        self.makers, self.w = makers, weights

    def fit(self, d, Y):
        self.ms = [mk().fit(d, Y) for mk in self.makers]
        return self

    def predict(self, d):
        P = np.stack([m.predict(d) for m in self.ms])
        w = np.ones(len(P)) / len(P) if self.w is None else np.array(self.w)
        return np.tensordot(w, P, 1)


def factories():
    return {
        "M0 size-only linear": lambda: M0(),
        "M1 IRT-core (linear latent)": lambda: IRT(CORE, name="M1"),
        "M2 IRT-full (linear latent)": lambda: IRT(ALL, l2=3e-3, name="M2"),
        "M3 Ridge+cubic logN": lambda: PerTarget(lambda: Ridge3(alpha=3.0), ["logN_active"] + [c for c in ALL if c != "logN_active"]),
        "M4 LightGBM": lambda: PerTarget(lgbm, ALL, nan_ok=True),
        "M5 IRT-core + LightGBM residual": lambda: PriorPlusGBM(),
        "M6 multi-task MLP": lambda: MTMLP(),
        "M7 kNN(7)": lambda: PerTarget(lambda: KNeighborsRegressor(7, weights="distance"), ALL),
        "M8 IRT-MLP (nonlinear latent)": lambda: IRT(ALL, hidden=32, l2=1e-4, epochs=1200, lr=0.01, name="M8"),
        # ---- round 2: fixes for extrapolation
        "M9 IRT-full, year clipped": lambda: IRT(ALL, l2=3e-3, name="M9", year_mode="clip"),
        "M10 IRT-full, log year": lambda: IRT(ALL, l2=3e-3, name="M10", year_mode="log"),
        "M11 LightGBM monotone": lambda: PerTarget(lgbm_mono(ALL), ALL, nan_ok=True),
        "M12 IRT-core(clip) + GBM residual": lambda: PriorPlusGBM(year_mode="clip"),
        "M13 IRT-full(clip) + GBM residual": lambda: PriorPlusGBM(year_mode="clip", prior_feats=ALL),
        "M14 ens(M9, M11, M13)": lambda: Ens([lambda: IRT(ALL, l2=3e-3, year_mode="clip"), lambda: PerTarget(lgbm_mono(ALL), ALL, nan_ok=True),
                                                lambda: PriorPlusGBM(year_mode="clip", prior_feats=ALL)]),
        "M15 ens(M9, M13)": lambda: Ens([lambda: IRT(ALL, l2=3e-3, year_mode="clip"), lambda: PriorPlusGBM(year_mode="clip", prior_feats=ALL)]),
        # ---- round 3: size-invariant prior
        "M16 IRT-inv (clip)": lambda: IRT(INV, l2=3e-3, name="M16", year_mode="clip"),
        "M17 IRT-inv(clip) + GBM residual": lambda: PriorPlusGBM(year_mode="clip", prior_feats=INV),
        "M18 ens(M16, M11, M17)": lambda: Ens([lambda: IRT(INV, l2=3e-3, year_mode="clip"), lambda: PerTarget(lgbm_mono(ALL), ALL, nan_ok=True),
                                                 lambda: PriorPlusGBM(year_mode="clip", prior_feats=INV)]),
        "M19 ens(M16, M17)": lambda: Ens([lambda: IRT(INV, l2=3e-3, year_mode="clip"), lambda: PriorPlusGBM(year_mode="clip", prior_feats=INV)]),
        # ---- round 4: lab-aware (known lab -> shrunken lab offset on g)
        "M21 OrgIRT-full(clip)": lambda: OrgIRT(ALL, l2=3e-3, year_mode="clip"),
        "M22 OrgIRT-core(clip)": lambda: OrgIRT(CORE, year_mode="clip"),
        "M23 ens(M21, M11, M13)": lambda: Ens([lambda: OrgIRT(ALL, l2=3e-3, year_mode="clip"), lambda: PerTarget(lgbm_mono(ALL), ALL, nan_ok=True),
                                                 lambda: PriorPlusGBM(year_mode="clip", prior_feats=ALL)]),
        "M20 ens(M12, M11, M17)": lambda: Ens([lambda: PriorPlusGBM(year_mode="clip"), lambda: PerTarget(lgbm_mono(ALL), ALL, nan_ok=True),
                                                 lambda: PriorPlusGBM(year_mode="clip", prior_feats=INV)]),
    }


# ------------------------------------------------------------------ validation
TIME_CUT = 2024.5


def splits(w, scheme):
    idx = np.arange(len(w))
    if scheme == "random5":
        return list(KFold(5, shuffle=True, random_state=0).split(idx))
    if scheme == "org5":
        return list(GroupKFold(5).split(idx, groups=w.org.fillna("?")))
    if scheme == "time":
        tr = w.year < TIME_CUT
        return [(idx[tr], idx[~tr])]
    if scheme == "size":
        tr = w.logN_active < 9.85
        return [(idx[tr], idx[~tr])]
    raise ValueError(scheme)


def metrics(Y, P):
    out = {}
    for j, t in enumerate(TARGETS):
        k = np.isfinite(Y[:, j]) & np.isfinite(P[:, j])
        if k.sum() < 5:
            continue
        e = P[k, j] - Y[k, j]
        out[t] = dict(n=int(k.sum()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                      r2=float(1 - (e ** 2).sum() / ((Y[k, j] - Y[k, j].mean()) ** 2).sum()),
                      spearman=float(stats.spearmanr(P[k, j], Y[k, j]).correlation))
    return out


def run(schemes=("random5", "org5", "time", "size"), models=None, tag=""):
    w = load()
    Y = w[TARGETS].values.astype(float)
    F = factories()
    if models:
        F = {k: v for k, v in F.items() if any(k.startswith(m) for m in models)}
    res, preds = [], {}
    for sch in schemes:
        sp = splits(w, sch)
        for name, mk in F.items():
            t0 = time.time()
            P = np.full_like(Y, np.nan)
            for tr, te in sp:
                m = mk().fit(w.iloc[tr], Y[tr])
                P[te] = m.predict(w.iloc[te])
            mt = metrics(Y, P)
            preds[(sch, name)] = P
            for t, v in mt.items():
                res.append(dict(scheme=sch, model=name, target=t, **v))
            mae = np.mean([v["mae"] for v in mt.values()])
            sp_ = np.mean([v["spearman"] for v in mt.values()])
            print(f"{sch:8s} {name:34s} MAE {mae:6.2f}  spearman {sp_:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    r = pd.DataFrame(res)
    old = A / f"data/cv_results{tag}.parquet"
    if old.exists():  # merge with earlier rounds (replace re-run (scheme, model) pairs)
        o = pd.read_parquet(old)
        o = o[~o.set_index(["scheme", "model"]).index.isin(r.set_index(["scheme", "model"]).index)]
        r = pd.concat([o, r], ignore_index=True)
    r.to_parquet(old)
    pf = A / f"data/cv_preds{tag}.npy"
    allp = np.load(pf, allow_pickle=True).item() if pf.exists() else {}
    allp.update({f"{k[0]}|{k[1]}": v for k, v in preds.items()})
    np.save(pf, allp, allow_pickle=True)
    return r


if __name__ == "__main__":
    args = sys.argv[1:]
    sch = tuple(a[2:] for a in args if a.startswith("--")) or ("random5", "org5", "time", "size")
    run(schemes=sch, models=[a for a in args if not a.startswith("--")] or None)
