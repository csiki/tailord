#!/usr/bin/env python
"""Q5 engine A/B table: bench_spec parquet rows labelled mtpsd_base / mtpsd_sd (mean over contexts) + replay JSONs."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
fs = sorted((ROOT / "data/measurements/spec_decode").glob("*.parquet"))
d = pd.concat([pd.read_parquet(f) for f in fs[-12:]])
d = d[d.precision.str.contains("mtpsd_")]
d["v"] = d.precision.str.extract(r"mtpsd_(\w+)")
g = d.groupby(["depth", "temperature", "config", "v"])[["tok_s", "tok_per_cycle"]].mean().unstack("v")
g[("gain", "tok_s%")] = 100 * (g[("tok_s", "sd")] / g[("tok_s", "base")] - 1)
g[("gain", "tpc%")] = 100 * (g[("tok_per_cycle", "sd")] / g[("tok_per_cycle", "base")] - 1)
print(g.round(2).to_string())
for v in ("base", "sd"):
    p = ROOT / f"data/measurements/mtp_sd/replay_{v}.json"
    if p.exists():
        print(v, "replay:", p.read_text()[:1500])
