from __future__ import annotations

import pandas as pd

from ..harness import measure

SMS = 84  # RTX 3090 Ti (full GA102)


def run_sweep(configs: list[dict], make, **measure_kw) -> pd.DataFrame:
    """Build one fn per config with make(**cfg), measure all interleaved, return a tidy frame."""
    fns = {str(i): make(**c) for i, c in enumerate(configs)}
    res = measure(fns, **measure_kw)
    return pd.DataFrame([{**configs[int(k)], **r.row()} for k, r in res.items()])


def add_rate(df: pd.DataFrame, work, col: str, scale: float = 1.0) -> pd.DataFrame:
    """rate = work / time / scale, with 95% CI from the median CI and an SM-clock-normalized rate.

    `work` is a column name or a Series (per-call work: bytes, flops, ...).
    """
    w = df[work] if isinstance(work, str) else work
    df[col] = w / (df.median_ms * 1e-3) / scale
    df[col + "_lo"] = w / (df.ci_hi_ms * 1e-3) / scale
    df[col + "_hi"] = w / (df.ci_lo_ms * 1e-3) / scale
    df[col + "_smnorm"] = w / (df.median_smnorm_ms * 1e-3) / scale
    return df
