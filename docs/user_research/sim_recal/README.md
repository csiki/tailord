# sim_recal: user's 3090 Ti simulator re-run with our measured constants

These scripts back `../critique_simulator.md`. They run on CPU only and never touch a GPU. They import the user's code (`../oops_profiling/`) and monkey-patch it; the user's files are not modified. Run everything from a **scratch copy**, because the scripts write `out/`, `log_*` and `profiling/results/`:

```bash
W=$(mktemp -d)/sim                     # or your scratchpad
cp -r /u/proj/oops/docs/user_research/oops_profiling $W
cp -r /u/proj/oops/docs/user_research/sim_recal/* $W/
cd $W && export CUDA_VISIBLE_DEVICES=""
PY="/u/proj/oops/.venv/bin/python -I"  # -I: each script adds its own dir to sys.path
```

| Script | What it does | Run | Time |
|---|---|---|---|
| `repro.py`, `r2.py` | Reproduce the report.html winner: 1,132 without pre-gating, **1,240** with it (also via sim_v1); surrogate fit | `$PY repro.py; $PY r2.py` | <1 min |
| `scen.py` | Scenario runner. `GPU` presets `MEAS4` / `MEASALL` / `INSITU` (our measured constants) plus patch knobs in class `P`: `page`, `attn_eff`, `verify` (GEMV ladder penalty for n>1), `moe_eff`, `dec3` (3-bit dequant flop-eq), `a1` / `decay` (MTP acceptance), `union_corr`, `crit_us`, `force` (genome overrides). Re-runs the winner (8k) and Lite / main / XL / Pool / Deep at 128k: 1 agent (sim3), + n-gram (spec.py, with the id-cache bug cleared), 8 agents (mix.py), and the batch-8 VRAM fit. Writes `out/<name>.json` | `$PY scen.py S4_anchor '{"gpu":["INSITU",{"eta_stream":0.88}],"P":{"page":0,"attn_eff":0.87,"verify":1.5}}' [main,Pool]` | 1–4 min each |
| `launch.sh` | All scenarios from the critique (S0–S6 plus one-at-a-time sensitivities around S4), run in parallel (~23 processes) | `./launch.sh` | ~10 min on 24 cores |
| `anchor.py` | Their sim3 on **Qwen3.5-4B int4 + int8 head** vs our measured fast path (279 / 436 tok/s), for their / measured / in-situ constants, with prefetch on and off | `$PY anchor.py` | ~3 min |
| `cal.py` | Fits the S4 anchor: effective eta (→ 0.88) to 278.9 tok/s at 4k without MTP, then the verify factor (→ 1.5) to 435.8 tok/s with MTP-1 at acceptance 0.88; checks 0k / 32k as held out | `$PY cal.py` | ~3 min |
| `ours.py` | llama.cpp check: their kernel mode (`validate.kernel_ops`) vs our measured Qwen3.5-4B and MiniCPM4.1-8B Q4_K_M / Q8_0 / F16 at 0 / 4k / 32k; also sim.py megakernel mode vs the fast path | `$PY ours.py` | ~1 min |
| `chk.py` | Design facts: VRAM at batch 1 and batch 8 × 128k, state residency, acceptance, parameter counts | `$PY chk.py` | seconds |
| `mixchk.py` | Whether mix.py ("8 agents") is decode- or prefill-bound at A = 1/2/4/8, under S0 and S4 | `$PY mixchk.py` | ~1 min |
| `sensrun/run.py` | Their own `profiling/mk_opt.py sens` with their constants or ours (temporarily writes `profiling/results/hw_measured.json`) | `$PY sensrun/run.py theirs main 2; $PY sensrun/run.py measured main 2` | ~2 min each |

`results/` holds the outputs behind the critique's tables: scenario JSONs `S*_*.json` / `s_*.json` and `sens_*_main_u2.json`.

Constant sources: `hw/3090ti/constants.yaml`, `hw/3090ti/dram_vs_ctas_run/constants.yaml`, `data/measurements/megakernel_traces/des_params.json` (in-situ t_signal / dispatch / act / epilogue), `data/measurements/gemv` (B-row GEMV ladder, int3 efficiency), `data/measurements/attn_gdn`, `docs/fast_decode_3090ti.md`, `docs/baselines_3090ti.md`.
