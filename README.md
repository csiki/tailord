# 👔 Tailord

Plan: `plan/PLAN.md`. Research notes: `docs/research/`.

## Measurement harness and microbenchmarks (P0/P1)

Use the project venv. The 3090 Ti is nvidia-smi index 1, so always set
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (the scripts set this by default).

```bash
.venv/bin/pip install -e .              # package `oops` (Tailord's Python package: bench harness + microbench)
.venv/bin/python -m pytest -q           # harness/guard tests (seconds; spawns a short child GPU process)
```

**Harness** (`oops/bench/`)
- `gpu_guard.GpuGuard`: NVML guard for the target GPU. `is_exclusive()` checks for foreign compute
  processes, device utilization and per-process SM utilization. `with guard.monitor() as m:` samples
  SM/mem clock, power, temperature, utilization and throttle reasons in a background thread; `m.verdict`
  says whether the window was contaminated and why. `lock_clocks()` (`nvidia-smi -lgc`, needs root) is
  optional and never called implicitly. Without it the **unlocked protocol** applies: clocks are logged
  per sample and times are normalized per sample (`median_smnorm_ms` to 1860 MHz SM, `median_memnorm_ms`
  to max mem clock).
- `harness.measure(fn | {name: fn}, warmup=10, reps>=30, flush_l2=True, use_cuda_graph=False, inner=1,
  interleave=True)`: CUDA-event timing with a 64 MB L2 flush between reps and random interleaving of
  configs. It returns a `Result` with median, p10/p90, CV, bootstrap 95% CI, per-rep clocks, a telemetry
  summary and a contamination flag. `env_fingerprint()` records driver, torch, triton, GPU, clocks and
  power limit.
- `store.append(df, bench)` writes `data/measurements/<bench>/<run_id>.parquet`.
  `store.query("select ... from m where not contaminated")` queries all of them through DuckDB.
- CUDA-event resolution is about 1 µs. To time kernels shorter than ~20 µs, use `inner=N` or
  `use_cuda_graph=True`. The constants sheet reports `res_rel` next to `ci_rel` for this reason.

**Microbenchmarks** (`oops/bench/microbench/`; each is `fn(quick, reps) -> DataFrame`): DRAM
read/write/copy vs size and vs CTAs and bytes in flight; L2 bandwidth vs footprint; pointer-chase
latency; `tl.dot` mma throughput for fp16-acc16/acc32, bf16, tf32 and int8; FFMA/HFMA; eager launch vs
CUDA-graph per-node cost; flag ping-pong between two CTAs; cooperative grid barrier; persistent
interpreter dispatch; PCIe H2D/D2H.

```bash
# smoke run (~10 s of GPU time); writes hw/3090ti/constants_quick.yaml
.venv/bin/python scripts/run_microbench.py --quick --allow-shared --out hw/3090ti/
# real characterization; refuses unless the GPU is exclusive; writes hw/3090ti/constants.yaml
.venv/bin/python scripts/run_microbench.py --full --out hw/3090ti/
# block until GPU 1 has had no foreign process and <5% util for 5 min, then print one line
.venv/bin/python scripts/wait_for_gpu.py --index 1 --minutes 5 --interval 60
```
`--allow-shared` tags every row `contaminated=True`; `guard_contaminated` keeps the guard's own verdict.
`--only mma,launch` runs a subset. In the sheet, `meta.valid` is true only for an uncontaminated
`--full` run.

Hardware note: PCIe H2D/D2H on GPU 1 measures only about 3.3 GB/s (pinned memory). `nvidia-smi` reports
max link gen 3 and gen1 x4 at idle, so the link is downtrained or in an x4 slot. Check this before P7.

## Decode GEMV kernels (P3, first cut)

`oops/kernels/gemv.py` (Gluon, sm_86): `gemv(x, qw, bias=, residual=, gate=, norm_w=)` for B = 1..8,
weights fp16 / int8 (per-channel) / int4 / int3 / int2 (group 128, sym or asym) from
`oops/kernels/quant.py` (RTN quantizer + packing; the formats and the Marlin-style nibble order plus
the block interleave of K are documented in its docstring). CUDA-core path (f16x2 dot per word) for
small B, an in-register `mma.m16n8k16` path for int4/int3/int2 at B >= 3 and int8 at B > 4,
single-kernel split-K with a self-resetting last-CTA fix-up. References: `oops/ref/gemv.py`.
```bash
.venv/bin/python -m pytest -q tests/test_gemv.py     # correctness (NaN-poisoned outputs, random seeds)
.venv/bin/python scripts/bench_gemv.py                # sweep -> data/measurements/gemv, prints % SOL
```

## Inner evaluation suite (monotone acceptance, PLAN §3/§5)

`oops/eval/` + `scripts/run_inner_eval.py`: decides in ≤ 20 min on the 3090 Ti whether a transformed
model keeps ≥ 97% of its parent's quality per category. Backends implement the `Model` protocol in
`oops/eval/model.py` (`loglikelihood`, `loglikelihood_rolling`, `generate`, `fingerprint`); `HFModel`
is the transformers implementation, and the Tailord runner can plug in the same way. `OOpSLM`
(`oops/eval/lm_eval_adapter.py`) exposes any backend to lm-evaluation-harness for finalist evals.

```bash
.venv/bin/python scripts/prepare_inner_eval_data.py      # once: frozen, revision-pinned data (~50 MB)
.venv/bin/python scripts/run_inner_eval.py models/hf/Qwen3.5-4B-Base --out data/evals/qwen35_4b_base_bf16.json
.venv/bin/python scripts/run_inner_eval.py <child> --out data/evals/child.json --compare data/evals/qwen35_4b_base_bf16.json
.venv/bin/python scripts/run_inner_eval.py --compare parent.json --child-report child.json   # no GPU
```
Tasks: bits/byte on FineWeb-Edu (1.5 M chars) and Python code (0.6 M chars); MMLU-Pro 1,000 stratified
(1-shot, letter loglik); ARC-Challenge 1,172 (acc_norm); GSM8K 250 (8-shot CoT); HumanEval+ 164
(base+plus tests, sandboxed: no network, rlimits); NIAH single/multi-key and variable tracking at 8k
(20 each) and 32k (12 each); 2-hop QA at 2k/4k (30 each); IFEval 100 (optional for base models).
`compare(parent, child, floor=0.97)` (`oops/eval/suite.py`) re-derives all scores from per-item records
and accepts a category iff mean-task-score ratio ≥ floor and no task with n ≥ 200 drops below 0.90. It
reports a paired-bootstrap CI and P(ratio < floor), and rejects if the suite fingerprint (data sha256 +
task configs + eval source) or the item sets differ. Model outputs are cached per (weights hash,
request) in `data/evals/cache/`. The FineWeb-Edu held-out docs are the tail of `sample/10BT/013_00000.parquet`
(ids in `data/evals/datasets/ppl_fineweb_edu.jsonl`); exclude them from KD data.

## Persistent megakernel v0 (P4, first cut)

`oops/megakernel/` (Gluon, sm_86): `schedule.py` ScheduleIR (task types, fixed-width int32
descriptors, dependency counters with on-device generation, per-CTA static queues, list / cost-
weighted round-robin scheduler, validator: deadlock-freedom, counter consistency, RAW coverage,
single assignment), `interp.py` cooperative persistent interpreter (GEMV fp16/int4 tiles with fused
RMSNorm / SwiGLU / residual + producer-side sum of squares, RMSNorm, residual add, SwiGLU;
weight loads issued before the acquire-spin; spin watchdog -> `MegaKernelError`), `trace.py`
(%clock64 per task -> pandas / Perfetto), `chain.py` (synthetic MLP chain + baselines).
`oops/perf/des.py`: discrete-event simulation over the same IR (shared-DRAM fluid model from the
measured BW-vs-CTAs curve, signal latency, dispatch), `calibrate()` on traced runs.
```bash
.venv/bin/python -m pytest -q tests/test_megakernel.py
timeout 3500 .venv/bin/python scripts/bench_megakernel.py --trace   # eager / CUDA graph / megakernel
timeout 3500 .venv/bin/python scripts/calibrate_des.py              # DES fit + held-out error
```
