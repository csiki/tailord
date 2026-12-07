"""Fit the T0 prior on the full DB + all anchors and write expressivity/data/t0_fit.json."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.expressivity import fit as F  # noqa: E402


def main():
    m, s = F.load_db()
    anchors = F.load_anchors()
    r = F.fit_two_stage(m, s, anchors)
    r.params.meta["fit_id"] = "t0-full-" + pd.Timestamp.now().strftime("%Y%m%d")
    r.params.to_json(ROOT / "expressivity/data/t0_fit.json")
    sd = np.sqrt(np.diag(np.asarray(r.params.arch_cov))) if r.params.arch_cov else [np.nan] * len(r.params.arch)
    print(f"models={r.params.meta['n_models']} score_rows={r.params.meta['n_score_rows']} "
          f"anchor_pairs={r.params.meta['n_anchor_pairs']} score_rmse={r.diagnostics['score_rmse']:.2f} pts")
    for (k, v), e in zip(r.params.arch.items(), sd):
        print(f"  {k:16s} {v:+.3f} ± {e:.3f}")
    print("  c0", round(r.params.meta["c0"], 3), " sigma_model", round(r.params.sigma_model, 3),
          " sigma_family", round(r.params.sigma_family, 3))
    for b, lk in r.params.links.items():
        print(f"  link {b:10s} k={lk['k']:.2f} L0={lk['L0']:.3f} floor={lk['floor']}")


if __name__ == "__main__":
    main()
