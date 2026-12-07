"""What does 'everything busy' cost? From an op-model archive: per speed target, the best predicted quality overall and
among designs whose lowest normalised utilisation (DRAM/0.95, tensor/0.77, CUDA/0.70) reaches 0.5 / 0.7 / 0.9, plus the
best two-resource (DRAM + tensor) balance.
    python scripts/hwopt/opmodel_report.py [mega|current]
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
st = sys.argv[1] if len(sys.argv) > 1 else "mega"
df = pd.read_parquet(ROOT / f"data/hwopt/opmodel/archive_{st}.parquet")
cols = ["tok_s", "q", "R", "tpc", "util_dram", "util_tensor", "util_cuda", "power_w", "N", "N_active", "d", "L", "k_attn", "nv", "dff",
        "vocab", "wbits", "P", "K", "k", "b", "E", "topk", "de", "mem", "memM"]
out = {}
for s in (194, 393, 600, 800):
    sub = df[df.tok_s >= s]
    row = {"best": sub.sort_values("q", ascending=False).iloc[0][cols].to_dict()}
    for th in (0.5, 0.7, 0.9):
        t3 = sub[sub.balance3 >= th]
        row[f"all3>={th}"] = t3.sort_values("q", ascending=False).iloc[0][cols].to_dict() if len(t3) else None
        t2 = sub[sub.balance >= th]
        row[f"dram+tc>={th}"] = t2.sort_values("q", ascending=False).iloc[0][cols].to_dict() if len(t2) else None
    row["max_balance3"] = sub.sort_values("balance3", ascending=False).iloc[0][cols + ["balance3"]].to_dict()
    out[s] = row
    print(f"\n=== >= {s} tok/s ({st}, {len(sub)} designs)")
    for k, r in row.items():
        if r is None:
            print(f"  {k:14s} none")
            continue
        print(f"  {k:14s} q {r['q']:5.1f}  tok/s {r['tok_s']:6.0f}  DRAM {r['util_dram']:.0%} tensor {r['util_tensor']:.0%} CUDA {r['util_cuda']:.0%}  "
              f"{r['power_w']:.0f} W  R {int(r['R'])}  N {r['N'] / 1e9:.1f}B (act {r['N_active'] / 1e9:.1f})  d {int(r['d'])} L {int(r['L'])} "
              f"attn/{int(r['k_attn'])} nv {int(r['nv'])} w{int(r['wbits'])} P{int(r['P'])} K{int(r['K'])} k{int(r['k'])} b{int(r['b'])} "
              f"E{int(r['E'])}/{int(r['topk'])}x{int(r['de'])} mem{int(r['mem'])}x{int(r['memM'])}")
(ROOT / f"data/hwopt/opmodel/report_{st}.json").write_text(json.dumps(out, indent=1, default=float))
