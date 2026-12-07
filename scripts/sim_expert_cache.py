"""Flash-Next vs Qwen3.6-35B-A3B vs Qwen3.8-27B on our 3090 Ti (PCIe gen3 x4): expert-cache simulation (CPU only).

Steps (all printed, also written to data/measurements/expert_cache_sim.json):
  1. fit check: synthetic routing (oops.perf.expert_cache.AGENT_ROUTING) vs Strata's measured coverage anchors;
  2. calibration: the per-layer overhead of Strata's engine, fitted to the RTX 3090 Ti z840 run (IQ3_S, 7,911 slots,
     PCIe 3.0 x16, warm 89-99 tok/s), cross-checked on the RTX 3090 Thunderbolt eGPU run (~x4, IQ2_XS, 101-112 tok/s);
  3. prediction for our box (host 49 GB/s measured, PCIe 3.3 GB/s) for Strata's engine and for a lean engine of ours;
  4. prefill (prompt read) estimates.

    .venv/bin/python scripts/sim_expert_cache.py [--tokens 4096]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from oops.perf.expert_cache import (AGENT_ROUTING, FLASHNEXT_COVERAGE_ANCHORS, WARM_REPEAT_ROUTING,  # noqa: E402
                                    CachePolicy, Machine, SyntheticRouting, expert_slots, flash_next, prefill_tok_s,
                                    qwen36_35b_a3b, qwen38_27b, simulate, static_coverage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--out", default=str(ROOT / "data/measurements/expert_cache_sim.json"))
    a = ap.parse_args()
    out = {}

    agent = SyntheticRouting(**AGENT_ROUTING)
    prof = agent.generate(2048, seed=1)
    ev_agent = agent.generate(a.tokens, seed=2)
    ev_warm = SyntheticRouting(**WARM_REPEAT_ROUTING).generate(a.tokens, seed=3)

    print("== 1. coverage fit (static cache, profile != eval)")
    fr = [f for f, _ in FLASHNEXT_COVERAGE_ANCHORS]
    cov = static_coverage(prof, ev_agent, 512, fr)
    for (f, meas), sim in zip(FLASHNEXT_COVERAGE_ANCHORS, cov):
        print(f"  held {f:5.1%}: measured {meas:5.1%}  synthetic {sim:5.1%}")
    out["coverage_fit"] = [dict(frac=f, measured=mv, synthetic=s) for (f, mv), s in zip(FLASHNEXT_COVERAGE_ANCHORS, cov)]

    pol = CachePolicy(max_swaps=64)
    kw = dict(profile_routes=prof, policy=pol, rows_per_window=4, warmup_windows=256)

    print("== 2. calibrate Strata-engine per-layer overhead on the z840 RTX 3090 Ti run (IQ3_S, 7,911 slots)")
    z840 = Machine(name="z840_3090ti_x16", pcie_bw=12.4e9, host_bw=50e9, eff_cpu=0.7, pcie_split=True)
    target = 95.0                      # warm decode, median of 89.0 / 94.9 / 98.8 / 90.1
    fit = None
    for t_fixed in np.arange(0.02e-3, 0.60e-3, 0.01e-3):
        h = replace(z840, t_fixed=float(t_fixed), t_draft=5.8e-3 * 0.5)   # Strata's MTP draft: 5.8 ms on the R9700
        r = simulate(flash_next("IQ3_S"), h, ev_warm, slots=7911, tokens_per_window=3.0, **kw)
        if r.tok_s <= target:
            fit = (float(t_fixed), r)
            break
    t_fixed_strata, r = fit
    strata_over = dict(t_fixed=t_fixed_strata, t_draft=2.9e-3)
    r_agent = simulate(flash_next("IQ3_S"), replace(z840, **strata_over), ev_agent, slots=7911,
                       tokens_per_window=2.6, **kw)
    print(f"  fitted t_fixed = {t_fixed_strata * 1e6:.0f} us/layer (Strata's own split model: ~0.4-0.5 ms/layer)")
    print("  warm  :", r.row())
    print("  agent :", r_agent.row(), " (measured 56-80 tok/s at 76-85% hit)")
    out["calibration"] = dict(t_fixed_us=t_fixed_strata * 1e6, warm=asdict(r), agent=asdict(r_agent))

    egpu = replace(Machine(name="egpu_3090_tb3", pcie_bw=2.8e9, host_bw=45e9, eff_cpu=0.8, pcie_split=False),
                   **strata_over)
    m = flash_next("IQ2_XS", vram_fixed=6.3e9 + 1.3e9)          # vision encoder loaded
    r_e = simulate(m, egpu, ev_warm, tokens_per_window=3.0, **kw)
    r_e2 = simulate(m, egpu, ev_agent, tokens_per_window=2.6, **kw)
    print("  cross-check eGPU (x4-like, IQ2_XS; measured 101-112 short-gen, 81 streamed):")
    print("   warm :", r_e.row())
    print("   agent:", r_e2.row())
    out["cross_check_egpu"] = dict(warm=asdict(r_e), agent=asdict(r_e2))

    print("== 3. our box: 3090 Ti, PCIe gen3 x4 3.3 GB/s, host 49 GB/s (measured), i9-12900 AVX2")
    ours = Machine.ours()
    strata_ours = replace(ours, name="strata_engine_on_our_box", eff_cpu=0.8, pcie_split=True, **strata_over)
    lean = replace(ours, name="lean_engine_ours", pcie_split=True)
    rows = []
    for pack in ("Q2_0", "IQ2_XS", "IQ3_S", "UD-Q4_K_XL"):
        for eng, mach, dense in (("strata", strata_ours, "q8"), ("lean", lean, "int4")):
            md = flash_next(pack, dense=dense)
            for wl, ev, tpw in (("agent", ev_agent, 2.6), ("warm", ev_warm, 3.0)):
                r = simulate(md, mach, ev, tokens_per_window=tpw, **kw)
                rows.append(dict(engine=eng, workload=wl, **asdict(r)))
                print(f"  [{eng:6s} {wl:5s}]", r.row())
    # bases that fit: every expert resident
    for md, tpw in ((qwen36_35b_a3b(), 1.9), (qwen38_27b(), 2.7)):
        ev = SyntheticRouting(n_layers=md.n_layers, n_experts=max(md.n_experts, 1), top_k=max(md.top_k, 1),
                              **{k: v for k, v in AGENT_ROUTING.items()}).generate(1024, seed=4) if md.n_experts else None
        for eng, mach in (("lean", lean),):
            r = simulate(md, mach, ev, tokens_per_window=tpw, rows_per_window=2 if md.n_experts else 4,
                         profile_routes=ev, policy=pol)
            rows.append(dict(engine=eng, workload="any", **asdict(r)))
            print(f"  [{eng:6s} any  ]", r.row(), f"(vram fixed {md.vram_fixed / 1e9:.1f} GB)")
    out["predictions"] = rows

    print("== 3b. sensitivity (lean engine, Q2_0, agent): link and host bandwidth")
    sens = []
    for lab, mach in (("x4 gen3 (now)", lean), ("x16 gen4 25 GB/s", replace(lean, pcie_bw=25e9)),
                      ("host 70 GB/s (DDR5)", replace(lean, host_bw=70e9)),
                      ("t_sync 100 us", replace(lean, t_sync=100e-6)), ("no MTP (tpw 1, T 1)", lean)):
        T, tpw = (1, 1.0) if "no MTP" in lab else (4, 2.6)
        r = simulate(flash_next("Q2_0", dense="int4"), mach, ev_agent, tokens_per_window=tpw,
                     **{**kw, "rows_per_window": T})
        sens.append(dict(case=lab, **asdict(r)))
        print(f"  {lab:22s}", r.row())
    out["sensitivity"] = sens

    print("== 4. prefill (prompt read), chunk 8192, lean engine, agent routing")
    pf = []
    for md in (flash_next("Q2_0", dense="int4"), flash_next("IQ3_S", dense="int4")):
        for lab, mach in (("x4", lean), ("x16 gen4", replace(lean, pcie_bw=25e9))):
            for n in (1024, 4096, 16384, 32768):
                v = prefill_tok_s(md, mach, n, 8192, ev_agent)
                pf.append(dict(model=md.name, link=lab, prompt=n, tok_s=v))
            print(f"  {md.name:36s} {lab:9s} " + "  ".join(f"{d['prompt']:>6d}: {d['tok_s']:6.0f}" for d in pf[-4:]))
    print("  (Qwen3.6-35B-A3B all resident: llama.cpp pp512 measured 4,502 tok/s; no PCIe traffic)")
    out["prefill"] = pf
    print("  slots on our box:", {p: expert_slots(flash_next(p, dense="int4"), lean) for p in ("Q2_0", "IQ3_S", "UD-Q4_K_XL")})

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
