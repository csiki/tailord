"""Frontier (Artificial Analysis) benchmarks as targets: best effort variant per open-weight model with architecture.
Same model families as models.py; validation leave-labs-out (org5) and time (< 2026.0 -> later)."""
import sys
from pathlib import Path
import pandas as pd
A = Path(__file__).resolve().parent
sys.path.insert(0, str(A))
import models as M

M.TARGETS = ["aa_gpqa_diamond", "aa_hle", "aa_aa_lcr", "aa_critpt", "aa_ifbench", "aa_tau2_bench_telecom", "aa_terminal_bench_hard",
             "aa_scicode", "aa_aa_intelligence_index"]
M.LO = {"aa_gpqa_diamond": 25.0}
M.TIME_CUT = 2026.0
if __name__ == "__main__":
    w = M.load()
    print("AA models:", len(w), "orgs", w.org.nunique(), "MoE", int(w.is_moe.sum()), "hybrid", int(w.hybrid.sum()), "reasoning-kind",
          int(w.k_reasoning.sum()), "years", round(w.year.min(), 2), round(w.year.max(), 2), "| time test n", int((w.year >= M.TIME_CUT).sum()))
    M.run(schemes=("org5",), models=["M0 ", "M1 ", "M2 ", "M4 ", "M9 ", "M11 ", "M12 ", "M14 ", "M20 "], tag="_aa")
