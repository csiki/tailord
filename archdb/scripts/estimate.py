"""First-order knowledge / reasoning capacity estimates from curated/capacity_laws.yaml (transparent, cited formulas).

knowledge_bits  = 2 bit/param (2404.05405 R5, saturated: >=1000 exposures; 1 bit/param at 100)
                  x N_nonemb_total x f_moe x f_quant
  f_moe   = 1/1.3 for fine-grained MoE (R9: 32 experts lose only 1.3x vs dense at equal total params)
  f_quant = 1 for >= int8 (R8); 0.35 (= 0.7/2) for int4 in the synthetic setting (R8) -- our GPTQ-int4 gate (-1.25%
            pooled) says real PTQ-int4 loses far less: report both.
reasoning_neff  = N_active_nonemb_once + r^phi * N_active_rec   (2604.21106: phi = 0.46 val loss, 0.71 reading,
                  0.58 knowledge); MoE reasoning tracks ACTIVE params (2410.19034).
memorization_upper = 3.6 bit/param x N_total (2505.24832, random data)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from oops.expressivity.archspec_compat import count_params, hf_to_archspec  # noqa: E402

PHI = {"val_loss": 0.46, "knowledge": 0.58, "reading": 0.71}


def est(name, cfg, quant_bits=16, loop_r=1, loop_frac=0.0, expert_mult=1.0):
    spec = hf_to_archspec(cfg)
    c = count_params(spec)
    tot, act = c["n_total_nonemb"], c["n_active_nonemb"]
    moe = tot > 1.5 * act
    if expert_mult != 1.0 and moe:
        tot = act + (tot - act) * expert_mult
    f_moe = 1 / 1.3 if moe else 1.0
    f_q = 1.0 if quant_bits >= 8 else 0.35
    kbits = 2.0 * tot * f_moe * f_q
    rec = act * loop_frac
    neff = {k: (act - rec) + loop_r ** p * rec for k, p in PHI.items()}
    return dict(model=name, total_nonemb_B=tot / 1e9, active_nonemb_B=act / 1e9, moe=moe, quant_bits=quant_bits,
                loops=loop_r, loop_frac=loop_frac, knowledge_Gbit=kbits / 1e9, knowledge_Gbit_int4_if_real_ptq=2.0 * tot * f_moe / 1e9,
                memorization_upper_Gbit=3.6 * tot / 1e9,
                reasoning_neff_B={k: round(v / 1e9, 3) for k, v in neff.items()})


def main():
    hf = ROOT / "models/hf"
    rows = []
    c35 = json.loads((hf / "Qwen3.6-35B-A3B/config.json").read_text())
    c4 = json.loads((hf / "Qwen3.5-4B-Base/config.json").read_text())
    c27 = json.loads((hf / "Qwen3.8-27B/config.json").read_text())
    rows.append(est("Qwen3.6-35B-A3B bf16", c35))
    rows.append(est("Qwen3.6-35B-A3B int4", c35, quant_bits=4))
    rows.append(est("Qwen3.6-35B-A3B + middle-half loop x2", c35, loop_r=2, loop_frac=0.5))
    rows.append(est("Qwen3.6-35B-A3B + 1.5x experts (384)", c35, expert_mult=1.5))
    rows.append(est("Qwen3.5-4B bf16", c4))
    rows.append(est("Qwen3.5-4B + full loop x3", c4, loop_r=3, loop_frac=1.0))
    rows.append(est("Qwen3.8-27B bf16", c27))
    for r in rows:
        print(json.dumps(r))
    (ROOT / "archdb/build/estimates_example.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
