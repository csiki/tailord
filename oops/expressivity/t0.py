"""T0 analytic expressivity prior (µs per evaluation).

    L̂ = E + A / N_eff^α + B / D^β
    log N_eff = log N_active_nonemb + log M_shape + log M_moe + log M_mixer + log M_gate + log M_prec

Multipliers (all in natural-log space; coefficients live in :class:`T0Params`, fitted by
``oops.expressivity.fit``; defaults are literature priors):

* M_shape  = exp(-c_shape · log²(AR / AR*(N)))       AR = d_model / n_blocks, AR*(N) = ar0·(N/1e9)^ar_gamma
             (Kaplan/Bian: flat basin; only extreme aspect ratios are penalised)
* M_moe    = Efficiency leverage (Ling, arXiv:2507.17702) re-parameterised:
             log EL = e1·(−log a)·(1 + e2·(log10 C − 22)) − e3·(log G − log G*)²
             a = activation ratio over expert params, G = granularity, C = 6·N_act·D.
             Soft-capped by total params: N_eff ≤ κ·N_total (harmonic soft-min).
* M_mixer  = Σ_t f_t · [β_t − δ_t · exp(−f_glob/τ)]   for t ∈ {delta, lightning, mamba, conv, swa}
             f_t = fraction of mixer layers of type t; f_glob = fraction of global softmax attention layers.
             β_t: gain once enough global attention is present (Qwen3.8/Kimi Linear/Waleffe hybrids beat
             full attention); δ_t: penalty that saturates away as f_glob grows (pure-linear deficits,
             Kimi 15:1 < 7:1 < 3:1). SWA penalty also scales with (2048/window)^½.
             + β_par · frac_parallel (Falcon-H1/Hymba parallel SSM heads next to attention)
* M_gate   = exp(g_gate) if sigmoid output gate on softmax attention (Qwen gated attention).
* M_prec   = Kumar-2024-style effective-parameter factor (1 − exp(−bits/γ_mode)) / (1 − exp(−16/γ_mode)),
             γ separately for QAT and PTQ (fitted on the QAT/PTQ ladder anchors).

Separate outputs (NOT folded into L̂):
* ``recall_score`` ∈ (0,1): heuristic in-context-recall capacity from global-attention count, SWA windows
  and recurrent state size. Uncalibrated except for pairwise anchor checks (MiniMax SWA vs lightning,
  Kimi KDA vs GDN vs MLA, Olmo Hybrid RULER, Waleffe phonebook).
* ``n_eff``: dense-equivalent parameters of a reference dense GQA Transformer with the SAME data recipe and
  token count (family/era random effects are excluded by construction).

Inputs: an ArchSpec dict (see :mod:`oops.expressivity.archspec_compat`), an ``oops.ir.archspec`` object
(if that module exists), or an already-summarised flat dict with keys
``n_active_nonemb, n_total_nonemb, d_model, n_layers, frac_global, frac_local, frac_linear, frac_conv,
linear_types, swa_window, is_moe, moe_act_ratio, moe_granularity, output_gate, precision_bits,
precision_mode, train_tokens``.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .archspec_compat import as_spec_dict, summarize

DEFAULT_FIT_PATH = Path(__file__).resolve().parents[2] / "expressivity/data/t0_fit.json"

# Besiroglu et al. 2024 Chinchilla refit (arXiv:2404.10102)
LAW = dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)

MIXER_GROUPS = ("delta", "lightning", "mamba", "conv", "swa")
_LIN_GROUP = {"gdn": "delta", "kda": "delta", "jet": "delta", "lightning": "lightning", "linear": "lightning",
              "mamba1": "mamba", "mamba2": "mamba", "shortconv": "conv"}

# Arch coefficient names (order matters for the fitter); value = (prior mean, prior sd, lower, upper)
ARCH_PRIORS: dict[str, tuple[float, float, float, float]] = {
    "c_shape": (0.05, 0.05, 0.0, 1.0),
    "e1": (0.55, 0.20, 0.0, 2.0),          # log EL ≈ 0.55·(−log a): EL≈7 at a=3.4% (Ling-mini-beta)
    "e2": (0.05, 0.05, -0.3, 0.5),         # EL grows with compute
    "e3": (0.10, 0.10, 0.0, 1.0),          # granularity U-shape
    "log_kappa": (0.0, 0.5, -2.0, 2.0),    # N_eff soft cap vs total params
    "beta_delta": (0.10, 0.20, -1.5, 1.5), "delta_delta": (0.40, 0.40, 0.0, 3.0),
    "beta_lightning": (0.0, 0.20, -1.5, 1.5), "delta_lightning": (0.50, 0.40, 0.0, 3.0),
    "beta_mamba": (0.05, 0.20, -1.5, 1.5), "delta_mamba": (0.40, 0.40, 0.0, 3.0),
    "beta_conv": (0.0, 0.20, -1.5, 1.5), "delta_conv": (0.50, 0.40, 0.0, 3.0),
    "beta_swa": (0.0, 0.15, -1.5, 1.5), "delta_swa": (0.20, 0.30, 0.0, 3.0),
    "beta_par": (0.05, 0.20, -1.5, 1.5),
    "g_gate": (0.05, 0.10, -0.5, 1.0),
    "gamma_qat": (1.2, 0.6, 0.2, 6.0),     # bits scale of QAT effective-param factor
    "gamma_ptq": (2.0, 1.0, 0.2, 8.0),
    "tau_time": (0.30, 0.30, -1.0, 2.0),   # data-recipe improvement per year (log N_eff), fit-only nuisance
}
ARCH_NAMES = list(ARCH_PRIORS)


@dataclasses.dataclass
class T0Params:
    arch: dict = dataclasses.field(default_factory=lambda: {k: v[0] for k, v in ARCH_PRIORS.items()})
    law: dict = dataclasses.field(default_factory=lambda: dict(LAW))
    ar0: float = 100.0
    ar_gamma: float = 0.15
    G_star: float = 10.0
    tau_glob: float = 0.10
    # uncertainty model (log N_eff sd): parameter covariance of arch coefs + random-effect variances
    arch_cov: list | None = None
    sigma_family: float = 0.35
    sigma_model: float = 0.20
    sigma_year: float = 0.15
    # benchmark links: {bench: {"k": .., "L0": .., "floor": ..}}
    links: dict = dataclasses.field(default_factory=dict)
    meta: dict = dataclasses.field(default_factory=dict)

    def to_json(self, path=DEFAULT_FIT_PATH):
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=1, default=float))

    @classmethod
    def from_json(cls, path=DEFAULT_FIT_PATH) -> "T0Params":
        d = json.loads(Path(path).read_text())
        return cls(**d)


_CACHED: T0Params | None = None


def default_params() -> T0Params:
    """Fitted parameters if expressivity/data/t0_fit.json exists, else literature priors."""
    global _CACHED
    if _CACHED is None:
        _CACHED = T0Params.from_json() if DEFAULT_FIT_PATH.exists() else T0Params()
    return _CACHED


# ----------------------------------------------------------------------------------------------
# feature matrix (vectorised so the fitter can evaluate hundreds of models per call)
# ----------------------------------------------------------------------------------------------
FEATURES = ["log_nact", "log_ntot", "log_D", "is_moe", "neg_log_a", "log_G", "log10C", "x_shape",
            "f_glob", "f_delta", "f_lightning", "f_mamba", "f_conv", "f_swa", "swa_scale", "f_par",
            "gate", "bits", "is_qat", "is_ptq"]


def features(s: dict) -> dict:
    """Flat T0 features from a summary dict (missing keys -> dense full-attention defaults)."""
    s = dict(s)
    nact = float(s.get("n_active_nonemb") or s.get("n_total_nonemb"))
    ntot = float(s.get("n_total_nonemb") or nact)
    D = float(s.get("train_tokens") or 20 * nact)
    d = float(s.get("d_model") or 128 * round((nact / 12 / 32) ** 0.5 / 128 + 1))
    nb = s.get("n_blocks") or max(int(s.get("n_mixer_layers") or 0),
                                  int((s.get("n_dense_ffn_layers") or 0) + (s.get("n_moe_layers") or 0))) \
        or int(s.get("n_layers") or 32)
    fg = s.get("frac_global")
    fl = float(s.get("frac_local") or 0.0)
    flin = float(s.get("frac_linear") or 0.0)
    fconv = float(s.get("frac_conv") or 0.0)
    if fg is None:
        fg = max(0.0, 1.0 - fl - flin - fconv)
    lt = [t for t in str(s.get("linear_types") or "").split(",") if t]
    groups = {g: 0.0 for g in MIXER_GROUPS}
    lin_groups = [_LIN_GROUP.get(t, "lightning") for t in lt if t != "shortconv"]
    if flin > 0:
        if not lin_groups:
            lin_groups = ["lightning"]
        for g in lin_groups:
            groups[g] += flin / len(lin_groups)
    groups["conv"] += fconv
    groups["swa"] += fl
    w = s.get("swa_window") or 4096
    is_moe = bool(s.get("is_moe")) and (s.get("moe_act_ratio") or 1.0) < 1.0
    a = float(s.get("moe_act_ratio") or 1.0)
    G = float(s.get("moe_granularity") or 1.0)
    AR = d / nb
    bits = float(s.get("precision_bits") or 16)
    mode = s.get("precision_mode") or "native"
    npar = s.get("n_parallel_hybrid") or 0
    return {
        "log_nact": math.log(nact), "log_ntot": math.log(max(ntot, nact)), "log_D": math.log(D),
        "is_moe": float(is_moe), "neg_log_a": -math.log(a) if is_moe else 0.0, "log_G": math.log(G) if is_moe else 0.0,
        "log10C": math.log10(6 * nact * D), "x_shape": math.log(AR) - (math.log(100.0) + 0.15 * math.log(nact / 1e9)),
        "f_glob": float(fg), "f_delta": groups["delta"], "f_lightning": groups["lightning"], "f_mamba": groups["mamba"],
        "f_conv": groups["conv"], "f_swa": groups["swa"], "swa_scale": min(1.0, (2048.0 / max(w, 1)) ** 0.5),
        "f_par": npar / max(nb, 1), "gate": float(bool(s.get("output_gate"))),
        "bits": bits, "is_qat": float(mode == "qat" and bits < 16), "is_ptq": float(mode == "ptq" and bits < 16),
    }


def feature_matrix(summaries) -> dict[str, np.ndarray]:
    rows = [features(s) for s in summaries]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in FEATURES}


def arch_log_mult(X: dict[str, np.ndarray], a: dict, p: T0Params | None = None, parts: bool = False):
    """log(N_eff / N_active) from architecture only (no family / era terms). Vectorised over rows of X."""
    p = p or default_params()
    out = {}
    out["shape"] = -a["c_shape"] * X["x_shape"] ** 2
    logEL = a["e1"] * X["neg_log_a"] * (1 + a["e2"] * (X["log10C"] - 22)) \
        - a["e3"] * (X["log_G"] - math.log(p.G_star)) ** 2 * X["is_moe"]
    # soft cap by total params: 1/Neff = 1/(Nact·EL) + 1/(κ·Ntot)
    log_moe_raw = logEL
    lcap = a["log_kappa"] + X["log_ntot"] - X["log_nact"]
    out["moe"] = np.where(X["is_moe"] > 0, -np.logaddexp(-log_moe_raw, -lcap), 0.0)
    sat = np.exp(-X["f_glob"] / p.tau_glob)
    mix = np.zeros_like(X["f_glob"])
    for g in MIXER_GROUPS:
        dscale = X["swa_scale"] if g == "swa" else 1.0
        mix = mix + X[f"f_{g}"] * (a[f"beta_{g}"] - a[f"delta_{g}"] * dscale * sat)
    out["mixer"] = mix + a["beta_par"] * X["f_par"]
    out["gate"] = a["g_gate"] * X["gate"]
    gq, gp = a["gamma_qat"], a["gamma_ptq"]

    def kf(b, g):
        return np.log1p(-np.exp(-b / g)) - math.log1p(-math.exp(-16.0 / g))
    out["prec"] = X["is_qat"] * kf(X["bits"], gq) + X["is_ptq"] * kf(X["bits"], gp)
    total = sum(out.values())
    return (total, out) if parts else total


def law_loss(log_neff, log_D, law=None):
    law = law or LAW
    return law["E"] + law["A"] * np.exp(-law["alpha"] * log_neff) + law["B"] * np.exp(-law["beta"] * log_D)


def dL_dlogN(log_neff, law=None):
    law = law or LAW
    return -law["alpha"] * law["A"] * np.exp(-law["alpha"] * log_neff)


# ----------------------------------------------------------------------------------------------
# recall / long-context heuristic
# ----------------------------------------------------------------------------------------------
def recall_score(spec: Any, context: int = 32768) -> float:
    """Heuristic in-context recall capacity in (0, 1). Separate objective, not folded into L̂.

    capacity (in "global-attention-layer equivalents") =
        n_global + n_swa·min(1, window/context) + Σ_linear state_quality·n_linear / 8
    where state_quality: delta-rule/KDA 1.0, gdn-like jet 1.0, lightning 0.4, mamba 0.5, shortconv 0.
    score = sigmoid(1.5·(log2(1 + capacity) − 1.5)).
    """
    s = summarize(as_spec_dict(spec)) if not _is_summary(spec) else dict(spec)
    nm = s.get("n_mixer_layers") or s.get("n_layers") or 32
    ng = (s.get("frac_global") if s.get("frac_global") is not None else 1.0) * nm
    nl = (s.get("frac_local") or 0.0) * nm
    nlin = (s.get("frac_linear") or 0.0) * nm
    w = s.get("swa_window") or 4096
    lt = [t for t in str(s.get("linear_types") or "").split(",") if t]
    q = {"gdn": 1.0, "kda": 1.0, "jet": 1.0, "lightning": 0.4, "linear": 0.4, "mamba1": 0.4, "mamba2": 0.5}
    qual = np.mean([q.get(t, 0.4) for t in lt if t != "shortconv"]) if [t for t in lt if t != "shortconv"] else 0.4
    cap = ng + nl * min(1.0, w / context) + qual * nlin / 8.0
    return float(1 / (1 + math.exp(-1.5 * (math.log2(1 + cap) - 1.5))))


def _is_summary(spec) -> bool:
    return isinstance(spec, dict) and "layers" not in spec


# ----------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------
def predict(spec: Any, train_tokens: float | None = None, params: T0Params | None = None,
            context: int = 4096, z: float = 1.2816) -> dict:
    """T0 estimate for one architecture.

    Returns dict: loss_hat, loss_ci (80%), n_eff, n_eff_ci, n_eff_ratio (n_eff/N_active), log_mult parts,
    recall_score, long_ctx_penalty, task_scores_hat (if links fitted), ood (list of warnings),
    tier_used=0, provenance.
    """
    p = params or default_params()
    s = summarize(as_spec_dict(spec)) if not _is_summary(spec) else dict(spec)
    if train_tokens is not None:
        s["train_tokens"] = train_tokens
    X = feature_matrix([s])
    total, parts = arch_log_mult(X, p.arch, p, parts=True)
    lm = float(total[0])
    log_neff = X["log_nact"][0] + lm
    # uncertainty on log N_eff: arch-coef covariance (delta method) + unexplained per-model scatter
    var = p.sigma_model ** 2
    if p.arch_cov is not None:
        g = _grad_arch(X, p)
        var += float(g @ np.asarray(p.arch_cov) @ g)
    ood = _ood_flags(s, X, p)
    var *= (4.0 if ood else 1.0)
    sd = math.sqrt(var)
    L = float(law_loss(log_neff, X["log_D"][0], p.law))
    Llo = float(law_loss(log_neff + z * sd, X["log_D"][0], p.law))
    Lhi = float(law_loss(log_neff - z * sd, X["log_D"][0], p.law))
    out = {
        "loss_hat": L, "loss_ci": (Llo, Lhi),
        "n_eff": math.exp(log_neff), "n_eff_ci": (math.exp(log_neff - z * sd), math.exp(log_neff + z * sd)),
        "n_eff_ratio": math.exp(lm), "log_n_eff_sd": sd,
        "log_mult": {k: float(v[0]) for k, v in parts.items()},
        "recall_score": recall_score(s, context=max(context, 4096)),
        "long_ctx_penalty": 1.0 - recall_score(s, context=131072),
        "ood": ood, "tier_used": 0, "provenance": p.meta.get("fit_id", "literature-prior"),
    }
    if p.links:
        out["task_scores_hat"] = {b: float(link_score(L, b, p)) for b in p.links}
    return out


def n_eff(spec: Any, train_tokens: float | None = None, params: T0Params | None = None) -> float:
    return predict(spec, train_tokens, params)["n_eff"]


def link_score(L, bench: str, p: T0Params, harness_offset: float = 0.0):
    lk = p.links[bench]
    return 100 * (lk["floor"] + (1 - lk["floor"]) / (1 + np.exp(-(lk["k"] * (lk["L0"] - L) + harness_offset))))


def _grad_arch(X, p: T0Params, eps: float = 1e-4) -> np.ndarray:
    base = arch_log_mult(X, p.arch, p)[0]
    g = np.zeros(len(ARCH_NAMES))
    for i, k in enumerate(ARCH_NAMES):
        a2 = dict(p.arch)
        a2[k] += eps
        g[i] = (arch_log_mult(X, a2, p)[0] - base) / eps
    return g


def _ood_flags(s: dict, X, p: T0Params) -> list[str]:
    env = p.meta.get("envelope", {})
    flags = []
    if env:
        for k in ("log_nact", "log_D"):
            lo, hi = env.get(k, (-1e9, 1e9))
            if not lo - 0.5 <= X[k][0] <= hi + 0.5:
                flags.append(f"{k} outside calibrated range")
        seen = set(env.get("linear_types", []))
        for t in str(s.get("linear_types") or "").split(","):
            if t and t not in seen:
                flags.append(f"mixer '{t}' unseen in calibration")
    if X["bits"][0] < 3:
        flags.append("precision < 3 bits: only ParetoQ/BitCPM anchors")
    return flags
