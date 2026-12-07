"""Bootstrap CIs. Items carry (score, weight); a task's score is the weighted mean sum(s*w)/sum(w)."""
from __future__ import annotations

import numpy as np

N_BOOT = 2000


def wmean(s, w) -> float:
    s, w = np.asarray(s, float), np.asarray(w, float)
    return float((s * w).sum() / w.sum())


def bootstrap_ci(s, w=None, n_boot: int = N_BOOT, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    s = np.asarray(s, float)
    w = np.ones_like(s) if w is None else np.asarray(w, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    est = (s[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return float(np.quantile(est, alpha / 2)), float(np.quantile(est, 1 - alpha / 2))


def paired_resample_means(s_a, s_b, w_a, w_b, n_boot: int = N_BOOT, seed: int = 0):
    """Same item indices for parent (a) and child (b). Returns (n_boot,) arrays of weighted means for each."""
    s_a, s_b, w_a, w_b = (np.asarray(x, float) for x in (s_a, s_b, w_a, w_b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s_a), size=(n_boot, len(s_a)))
    ma = (s_a[idx] * w_a[idx]).sum(1) / w_a[idx].sum(1)
    mb = (s_b[idx] * w_b[idx]).sum(1) / w_b[idx].sum(1)
    return ma, mb
