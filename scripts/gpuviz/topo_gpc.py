#!/usr/bin/env python
"""Decide the smid -> GPC map by crossbar-port saturation: L2 read BW of the 12 SMs of each hypothesised GPC vs
12-SM sets spread over all GPCs. Writes data/gpuviz/topo/gpc_test.json (+ layout.json when a hypothesis wins)."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/gpuviz"))
import numpy as np, torch
from topo import median_bw
from oops.bench.gpu_lock import gpu_lock

HYP = {"tpc_rr": lambda s: (s // 2) % 7, "sm_mod7": lambda s: s % 7, "consec12": lambda s: s // 12,
       "tpc_block": lambda s: (s // 2) // 6}
out = {}
with gpu_lock():
    x = torch.randint(0, 100, (1 << 18,), dtype=torch.int32, device="cuda")
    for _ in range(3):
        median_bw(x, list(range(84)), 8, reps=1)
    for name, f in HYP.items():
        groups = [[s for s in range(84) if f(s) == g] for g in range(7)]
        out[name] = {"groups": groups, "bw": [median_bw(x, g, 64, reps=5) for g in groups]}
    rng = np.random.default_rng(0)
    out["random12"] = [median_bw(x, sorted(rng.choice(84, 12, replace=False).tolist()), 64, reps=5) for _ in range(7)]
    out["one_per_tpc_12"] = median_bw(x, [2 * i for i in range(0, 42, 3)][:12], 64, reps=5)
(ROOT / "data/gpuviz/topo/gpc_test.json").write_text(json.dumps(out))
for k, v in out.items():
    print(k, np.round(v["bw"] if isinstance(v, dict) else v, 0))
