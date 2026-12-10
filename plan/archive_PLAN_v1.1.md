# Tailord — Hardware-Specific LLMs: Master Plan

*Version 1.1 — 2026-10-28. First target: RTX 3090 Ti. Research basis: `docs/research/01–05`. v1.1 addresses `plan/REVIEW.md` (3 critical, 9 major, 8 minor; see change log at the end).*

> Premise: training is getting cheap while inference stays expensive, so every piece of hardware should get its own model.
> `Tailord_<gpu>_<modality>[_<variant>]`, e.g. `Tailord_3090ti_txt` = the text LLM whose architecture *and kernels* were jointly optimized for one RTX 3090 Ti; `Tailord_3090ti_txt_ram` = the later variant that also uses host RAM as a parameter store.

---

## 0. What we are building

Five pieces, connected through one shared representation:

1. **Hardware model (`hw/`, `perf/`)**: a measured, layered runtime model of the GPU. It can predict the time of *any* operator in our catalog, any fused group, any sequence and any megakernel schedule, step by step, and every prediction can be checked against a real run.
2. **Kernel and megakernel stack (`kernels/`, `megakernel/`)**: Triton/Gluon kernels and a persistent interpreter megakernel generated from the same IR. The model never predicts something we cannot run.
3. **Expressivity tool (`expressivity/`)**: given an architecture *and its deployed precision*, returns a calibrated relative-quality number (dense-equivalent parameters `n_eff`), plus a recall/long-context score, a state-tracking score and the predicted MTP acceptance. It is backtested against the history of LLMs.
4. **Global optimizer (`search/`)**: a multi-objective search over architecture × precision × on-chip placement × kernel schedule, per GPU and per model family. Outputs a Pareto front of (expressivity, speed).
5. **Model factory (`train/`, `models/`)**: turns the winning architecture into weights. The default is retrofit/distillation from a chosen parent; pretraining from scratch needs rented compute. The weights are then measured on the real card.

### Definitions
- **Model family** (the brief: "best architecture for a given GPU in a given family"): a named set of constraints on the genome. Built-in families: `dense`, `moe`, `hybrid-linear`, `hybrid-moe`, plus `retrofit:<parent>`, which only allows what can be derived from a given pretrained parent. A family can also pin modality (`txt`) and size class. *(To confirm with user.)*
- **Speed objective:** see D7.
- **"SRAM for compute, HBM for caching" on this card:** the 3090 Ti has ~37 MB on-chip (6 MB L2 + ~8.4 MB usable SMEM + ~21 MB registers) and 24 GB of GDDR6X, which plays the role of HBM. We treat on-chip placement as an explicit optimization variable: weights stream through SMEM; recurrent states, router weights and hot small tensors may stay resident on-chip across decode steps inside the persistent megakernel; VRAM caches the working set; and in P7, host RAM holds the cold set. *(Interpretation — to confirm with user.)*

---

## 1. Key decisions (and why)

| # | Decision | Rationale (research doc §) |
|---|---|---|
| D1 | **GPU model depth = tile-level analytic + measured residual + discrete-event simulation (DES) for megakernels.** No cycle-level simulation. | Cycle-level (Accel-Sim) gets ~14% error on Ampere and is far too slow for search. Pure roofline is ≥2× off on small decode kernels. Pure learned models fail out of distribution, which is exactly where search goes. Tile + residual is the only class with published low single-digit kernel errors (preprints: KernelSight-LM 3.8%, GPU-Tile-Sim 1.2–8.7%). **Our own accuracy targets are set after the P1 pilot, not taken from these papers.** 01 §5.6 |
| D2 | **We model only kernels we generate** (a finite template set + megakernel task types). Library kernels count as templates with recorded configs. | This makes "complete" achievable: the op set is closed, so every op has a model *and* a runnable kernel. 01 §5.1 |
| D3 | **One IR stack, executable and simulatable:** `ArchSpec → OpGraph → KernelGraph → ScheduleIR`. Every level has (a) a PyTorch reference executor, (b) a generated-kernel executor, (c) a simulator. | This is the "simulation-valid representation": the simulator consumes *exactly* what the GPU executes, so it can be checked op by op and step by step. 03 §6.2 |
| D4 | **Megakernel = persistent Triton/Gluon interpreter** (ByteDance `mega_triton_kernel` pattern: per-SM task queues, fixed-width descriptors, tile scoreboard with release/acquire, weight prefetch ahead of dependencies). A CUDA reference path serves as the escape hatch. | Triton 3.6.x has Gluon Ampere `async_copy`/`mbarrier`/`mma_v2`, and `launch_cooperative_grid` has been available since 3.3. Avoid `grid.sync`: a hobby worklog found it 1.65× slower than CUDA graphs. 03 §1.6, §3 |
| D5 | **Expressivity := predicted loss at a fixed train budget *at deployed precision*, expressed as `n_eff`**, plus *separate* recall/long-context, state-tracking and MTP-acceptance outputs. 4 tiers: T0 analytic → T1 synthetic probes → T2 proxy pretraining (incl. low-bit QAT) → T3 retrofit. | Comparable across dense/MoE/hybrid; matches the densing law, the Ling EL law and Bian et al. The separate recall score is mandatory because of the MiniMax-M2 lesson: linear hybrids pass perplexity and fail multi-hop at scale. 04 §6, 02 §5 |
| D6 | **Search = uncertainty-penalized NSGA-II on (T0, fast perf path) → T1 → qNEHVI BO picks T2 runs → T3 on the top 1–3.** It is bi-level only at the end: the fast path uses precomputed best schedules per layer type, and the full inner schedule search (DES-scored) runs on the top ~100. | 10⁵ evaluations cannot each run a schedule search. The uncertainty penalty + trust region stop the search from exploiting T0 errors. Same structure as Puzzle (NVIDIA made a 4090-specific variant) and LFM2. 04 §3 |
| D7 | **Primary speed objective = end-to-end latency on recorded agentic traces** (TTFT with prefix-cache hits + decode). **Secondary:** decode tok/s at batch 1 at 4k/32k/128k (with *and* without MTP), prefill tok/s, batch-4–8 throughput, tok/J. | Agentic workloads are prefill-heavy (a 20B model at 32k prompt ≈ 1.3 PFLOP ≈ 5–16 s on this card), so decode-only would optimize the wrong thing. Decode on Ampere is bandwidth-bound and prefill is compute-bound; the trace mix decides the balance. 05 §6 |
| D8 | **Precision is a search variable, calibrated early.** Weights {2, 2.5, 3, 4, 8, 16} b with group scales; INT8 activations for prefill; KV {2–16} b; FP16-accumulate where numerically safe. Higher precision for embeddings/head/router. | GeForce FP16→FP32-accumulate is half rate (80 vs 160 TFLOPS); the card has no FP8/FP4. ParetoQ: 2–3 b beats 4 b on the size/accuracy frontier, but quality at 2 b must be *measured* by our QAT ladder (P4), not extrapolated from ≥4 b laws. 01 §1, 05 §2 |
| D9 | **Two search tracks, parent chosen first.** Track A, *retrofit-reachable* (family `retrofit:<parent>`): the genome is the parent's block-variant library (keep width/tokenizer; per-layer mixer swap, FFN pruning, MoE upcycling, attention placement, precision, MTP heads). This is the product we can build. Track B, *unconstrained*: reported as the from-scratch target with its compute bill. | Retrofitting keeps the parent's width, tokenizer and depth, so a free-genome optimum may be unbuildable. The predicted optimum (5–20B active) is above local compute. MiniMax's failed SWA retrofits show retrofit limits are real, so they are measured in T3. |
| D10 | **Agentic kernel optimization only behind a frozen, hardened evaluator** (hidden multi-distribution inputs, NaN-poisoned outputs, speed-of-light gate, sanitizers, schedule validation). | Re-tests cut claimed agent speedups heavily (Sakana median 1.13×→0.82×, KernelBench-Verified best 1.43×→0.88×). 03 §4 |
| D11 | **MTP/speculation is modeled, never assumed.** Acceptance τ is a predicted quantity (by size, bits, number of heads, task), and verification is lowered as a real (k+1)-token OpGraph including MoE expert *union* and linear-layer state checkpoint/rollback. | τ=1.8 comes from the 671B DeepSeek-V3. For MoE, verification reads the union of experts; for GDN/Mamba it needs state rollback; acceptance drops for small and 2-bit models. |

---

## 2. System architecture

```
                 ┌────────────────── search/ (uncertainty-penalized NSGA-II + qNEHVI BO) ─────────────┐
                 │ family constraints + genome ─► ArchSpec                                            │
                 │             │                                                                      │
  expressivity/ ◄┼─ T0..T3 ◄───┤                                    hw oracle (latency, tok/s, VRAM, J) ─┼─► Pareto front
                 │             ▼                                                   ▲                  │
                 │   ir/ lower(ArchSpec, phase∈{prefill, decode, verify(k)}, B, L, prec)                │
                 │             ▼                                                   │                  │
                 │   OpGraph  (typed ops w/ shapes, dtypes, FLOPs, bytes; edges = tensors; one       │
                 │             graph per step = one decode step / prefill chunk / MTP verify)         │
                 │             ▼  fuse/partition + on-chip placement (schedule optimizer)             │
                 │   KernelGraph (template τ + config c per fused node)  ──► perf/ L1–L3 ───┤        │
                 │             ▼  tile/task decomposition                          │                  │
                 │   ScheduleIR (per-SM task queues, deps, prefetch distance,     │                  │
                 │               SMEM/L2-resident tensors)          ─► perf/ L4 DES ─┘                │
                 └────────────────────────────────────────────────────────────────────────────────────┘
                               │ same IR executed by ▼                      ▲ measurements (bench/)
                kernels/ (Triton/Gluon templates)  megakernel/ (persistent interpreter)  ref/ (PyTorch)
```

**Per-step throughput view** (the brief: "throughput at each step"). For any (ArchSpec, schedule), `perf.timeline()` returns a table with one row per op/task, in order: start/end per SM, bytes moved per memory level, FLOPs, achieved GB/s and TFLOP/s, bottleneck label (DRAM / L2 / SMEM / tensor / CUDA-core / issue / sync / launch / PCIe), and slack. It is exported to Perfetto. The real megakernel emits the same table via `%globaltimer` traces, so predicted and measured timelines can be diffed row by row.

### Repository layout (`/u/proj/oops`)

```
docs/research/        01–05 research reports + op catalog YAML (done)
plan/                 PLAN.md, TRACEABILITY.md, REVIEW.md
hw/<gpu>/             constants.yaml (L0), microbench results, env fingerprint
bench/                measurement harness: clock lock or NVML normalization, L2 flush, contamination guard, parquet store
ir/                   ArchSpec schema, family constraints, OpGraph, KernelGraph, ScheduleIR, lowering, validators
ref/                  PyTorch reference implementations (numerics ground truth)
kernels/              Triton/Gluon templates per op family
megakernel/           interpreter kernel, task bodies, scheduler, tracer, torch VM diff-tester
perf/                 L0–L5 runtime model, calibration, active-learning sampler, timeline API
expressivity/         T0 law + fit, T1 probes, T2 proxy trainer + QAT ladder, T3 retrofit, public-model DB, backtests
search/               genome, families, NSGA-II, BO, objective, trace replay, experiment tracking
train/                QAT, distillation, data pipelines
traces/               recorded agentic workloads (prompt/response lengths, prefix reuse)
models/Tailord_3090ti_txt/   final arch, weights, kernels, measured report card
.claude/skills/       Tailord skills (§7)
.venv/                pinned toolchain (Triton 3.6.x + matching PyTorch)
```

---

## 3. Search space (genome) — first pass for the 3090 Ti

From the operator catalog (`docs/research/02_op_catalog.yaml`, 54 operators):

- **Macro:** depth, d_model, vocab (32k–256k), tied embeddings, MTP heads (0–3), layer-pattern period.
- **Token mixer per layer slot:** GQA (kv heads, head_dim), MLA (latent dim, rope dim), SWA (window), DSA-style sparse (top-k), Gated DeltaNet, KDA, Mamba2, short-conv (LFM2), no-op. Plus placement of full-attention layers (PostNAS-style) and QK-norm / gating / partial RoPE / NoPE flags.
- **Channel mixer:** SwiGLU ratio; MoE (E, top-k, granularity G, shared experts, zero-compute experts); dense-first-k layers.
- **Precision per tensor class:** weight bits, group size, activation bits, KV bits, accumulate type (see D8).
- **On-chip placement:** which tensors stay resident in SMEM/L2 across steps (recurrent states, router, norms, small heads), with an L2 persistence window. Capacity is a hard constraint taken from L0.
- **Kernel/schedule (inner loop, not genome):** fusion grouping, tile configs, split-K, megakernel task granularity, SM assignment, prefetch distance, page size.
- **Hard constraints:** VRAM ≤ 24 GB − workspace at max context; recall score ≥ r_min at target context; optional state-tracking gate; trainability (no known-unstable combos); family constraints.

**Shape priors** come from measurement (e.g. CTA counts that are multiples of 84 — 84 = 2²·3·7, so wave quantization is harsh — and dims that are multiples of 64/128).

### Back-of-envelope design space (estimate — the hardware model replaces this)
At ~75% of 1008 GB/s ≈ 750 GB/s effective (dense; measured MoE efficiency is only 35–55%), one decode forward pass costs ≈ (active weight bytes + KV/state bytes + head bytes) / effective BW. If MTP accepts ≈1.8 tokens per forward (to be predicted per model, D11):
- 200 tok/s → ≈ 110 forwards/s → ≤ ~6.8 GB read per forward → e.g. ~20B dense at 2.5 b, but that leaves only ~0.5 GB/step for KV/state at long context, so long-context targets push toward fewer full-attention layers.
- 400 tok/s → ≤ ~3.4 GB per forward → e.g. ~10B dense at 2.5 b.

So the interesting region for track B is **≈ 5–20B active params at 2–3 bits, hybrid mixers (~3:1 linear:full)**. For track A, the parent fixes the scale (e.g. Qwen3-4B/8B-class). Prefill (compute-bound, INT8 tensor cores) and the trace mix may shift the optimum toward smaller/sparser models.

---

## 4. Phases, deliverables and exit gates

Durations assume one engineer plus Claude agents. **GPU budget** (owned by P0): the 3090 Ti is exclusive during measurement windows (≈ 40% of P1–P3 calendar time, ≈ 10% afterwards for active calibration); the A6000 is the training box (P4 T1/T2 ≈ 6–8 GPU-weeks total, P6 local KD), and it is a measurement target only in P8. Both are currently 98% busy with another process, so this budget needs to be agreed first.

### P0 — Environment & foundations (week 1) — *blockers first*
- **Toolchain:** `.venv` with **Triton 3.6.x** (bundled ptxas 12.8) + matching PyTorch (cu126). **Verified 2026-10-28** (`scripts/smoke_toolchain.py`, torch 2.10+cu126, Triton 3.6.0, bundled ptxas 12.8, driver 530): kernels compile and run, `tl.dot` emits `mma.sync`, a cooperative 84-CTA persistent grid with a global spin barrier works, and the Gluon Ampere module (`async_copy`, `mbarrier`, `mma_v2`) loads. Still to test: a full Gluon kernel. Fallback if that fails: `TRITON_PTXAS_PATH` → a local 12.x ptxas. Driver upgrade (≥ 580) only if both fail. *(Triton main bundles ptxas 13.4 and needs driver r580+: do not use it.)*
- **Blockers needing the user:** GPU time windows; `sudo` for `nvidia-smi -lgc` (otherwise use the unlocked protocol: NVML-logged clocks, per-sample clock normalization, wider CIs); **storage: ≥ 1 TB on another volume** for token shards, parents/teachers and checkpoints (`/u` has 133 GB free).
- `bench/` harness, experiment tracker (parquet + DuckDB), skills 1–4 (§7).
- **Gate G0:** `bench/` reproduces a cuBLAS GEMM and a copy kernel with < 2% run-to-run CV (locked) or < 4% (unlocked, normalized); the contamination guard detects a foreign process and rejects the run.

### P1 — Hardware characterization: `hw/3090ti/constants.yaml` (weeks 1–2)
Microbenchmarks (01 §5.4, 03 §6.3): mma per dtype/accumulator; FFMA/HFMA2; ldmatrix and cp.async rates; DRAM BW vs size, bytes-in-flight per SM and active CTAs; L2 BW/latency/effective capacity and persistence-window behavior; SMEM capacity/BW for resident tensors; launch floor in eager mode and per-node gap in CUDA graphs; global flag-sync ping-pong latency; `grid.sync` cost; interpreter dispatch overhead; sustained clock and power under tensor load (→ tok/J); PCIe H2D/D2H BW/latency (for P7).
- **Pilot:** calibrate L1/L2 on 3 templates (fp16 GEMV, int4 GEMV, decode attention) → **set the G2/G3 accuracy targets from the measured noise floor and pilot error.**
- **Gate G1:** constants have CI < 3%; they sanity-check against published numbers (e.g. FP32-accumulate ≈ ½ FP16-accumulate); targets for G2/G3 written down.

### P1.5 — Roofline screen (week 2)
- Run the search once with T0 + pure roofline (no kernels needed) over all families → rank catalog ops by how often they appear near the front.
- **Output:** a build list of ~15 op families for P2. The other catalog ops stay "roofline-only, flagged high-uncertainty" and get built on demand when the search pushes into them.

### P2 — Op library + op-level model (L1/L2) (weeks 2–6)
- `ref/` + `kernels/` + `perf/` L1 tile model + L2 bounded residual (in-grid interpolation, monotone GBDT out of grid, ensemble for uncertainty) for the P1.5 build list. Likely set: fp16/int8/low-bit (2–4 b) dequant-fused GEMV/GEMM (Marlin-style), decode attention (GQA/MLA/SWA, paged), prefill flash attention, Gated DeltaNet/KDA chunked scan + recurrent step (port from `fla`), short conv, norms/RoPE/residual epilogues, MoE router + grouped GEMV, sampling, MTP head + verify.
- Active-learning calibration: sample shapes where ensemble disagreement is highest (~10⁴–10⁵ points, a few GPU-hours per sweep).
- **Gate G2:** held-out kernel error within the P1 targets (expected ≈ 5% in-grid, ≈ 10% out-of-grid, P90 reported); every built op has ref + kernel + model; numerics match ref within tolerance on hidden inputs.

### P3 — Sequences, megakernel, DES (L3/L4) (weeks 4–10)
- L3: kernel-sequence model (CUDA-graph gaps, L2 carry-over via reuse distance).
- `megakernel/`: v0 = GEMV + RMSNorm tasks + scoreboard on a synthetic 16-layer chain (target ≥ 75% DRAM BW); v1 = full Llama-1B-class decode (7 fused task types); v2 = hybrid layers (GDN/KDA step with **on-chip-resident state**), MoE tasks, MTP verify with state checkpoint/rollback. Torch VM diff-tester. `%globaltimer` tracer → Perfetto.
- L4 DES over the *same* ScheduleIR: weight phase (dependency-free) + gated compute phase, processor-sharing DRAM BW from the measured saturation curve, per-edge signal latency, SMEM/L2 residency.
- Schedule optimizer (inner loop): greedy + local search, DES-scored, confirmed by measurement. Skills 5–7.
- **Gate G3:** end-to-end step time within target (≈ 5%) for ≥ 5 reference architectures (dense 0.5B/1B/3B, a GDN hybrid, a small MoE) in eager, graph and megakernel modes, **and Kendall τ > 0.8 / MAPE within target among ≥ 30 measured candidates that are within ±15% of each other** (near-front, not random); the megakernel beats CUDA graphs on ≤ 1B and matches or beats Lucebox/MegaQwen-class 3090 megakernels on the same model.

### P4 — Expressivity tool (weeks 3–14, in parallel; A6000)
- **Public-model DB:** configs + scores for ~200 open models across eras (dense → MoE → hybrid), including Chinese families; hierarchical Bayesian fit with family/era effects.
- **T0** analytic prior (04 §6.2) with literature anchors; out-of-envelope candidates get wide CIs.
- **T1** probes: MAD, MQAR (state-normalized), parity/S5/mod-arith length generalization, selective copy, NIAH 4k–8k, **multi-hop retrieval**.
- **T2** proxy trainer: μP, 3-point LR sweep, WSD with 2 cooldowns, FineWeb-Edu/DCLM/code mix, likelihood-based evals, RULER-lite. **Low-bit QAT ladder:** each reference arch also at 2/3/4 b → fits `M_prec` for our regime and the per-mixer sensitivity to low bits. **MTP head** trained on proxies → acceptance-τ model.
- **Calibration ladder:** ~12 reference archs × 4 sizes × 3 token multiples, plus the QAT ladder (≈ 4–6 A6000-weeks).
- **Backtests:** fit on dense-only data and predict MoE wins; fit on dense+MoE and predict the 2025–26 hybrids.
- **Gate G4:** pairwise decision accuracy ≥ 0.8 on same-lab ablation pairs; Spearman ≥ 0.85 for `n_eff/N` within size bucket; 80% CI coverage 0.75–0.85; T0→T2 rank correlation reported; the QAT ladder predicts held-out 2–3 b losses within CI.

### P4.5 — Parent selection & block library (weeks 10–12)
- Choose the parent family + size class for track A from the P1.5/P4 results and the VRAM class (candidates: Qwen3-4B/8B, Qwen3-30B-A3B, SmolLM3-3B, LFM2/Jet-Nemotron-class). The choice is *measured*: parent PTQ'd to 2–3 b on our kernels sets the bar to beat.
- Build the parent's block-variant library (BLD, Puzzle-style), **scored QAT-aware** (on a quantized parent), with per-block latency from the hardware model.

### P5 — Global search for `Tailord_3090ti_txt` (weeks 12–15)
- **Track A** (product): family `retrofit:<parent>`. Uncertainty-penalized NSGA-II → T1 → BO-selected T2 → full inner schedule search on the top ~100 (report rank drift fast path vs full) → measured end-to-end latency for the top ~10.
- **Track B** (target): unconstrained families, same pipeline up to T2; output the from-scratch target arch with its compute bill.
- **Gate G5 (track A):** the selected arch is on the *measured* Pareto front and beats, at matched predicted quality, all runnable baselines on the 3090 Ti:
  1. **the best existing model PTQ'd to 2–3 b** (EXL3/QTIP, ik_llama IQ2/IQ3) — *the key test of the Tailord thesis*;
  2. Qwen3-4B/8B, Qwen3-30B-A3B at 4 b, gpt-oss-20b, LFM2, Jet-Nemotron-2B (llama.cpp / exllama);
  3. Lucebox/MegaQwen-class megakernels.
  If Tailord does not beat (1), the report says so explicitly.

### P6 — Weights: build `Tailord_3090ti_txt` (weeks 14–22+)
- **Track A (default):** block replacement via MIP on measured latencies → PostNAS attention placement → global KD → QAT to the target bits (ParetoQ-class 2-bit needs on the order of 10B+ tokens) → MTP heads. Local if the student is ≤ ~4B (A6000, ~1B KD tokens ≈ 2 days); larger parents need rented GPUs.
- **Track B (optional):** pretrain on rented compute. Estimates: 20B-class retrofit with 50B KD tokens ≈ 6–9k H100-hours; 3B-active/1T-token pretrain ≈ 12k+ H100-hours ≈ $25–40k.
- **Eval suite** (contamination-resistant): MMLU-Pro (likelihood + gen), LiveCodeBench, BFCL/tool-use, IFEval, RULER 4k–128k, multi-hop retrieval, plus agentic trace replay for latency.
- **Gate G6:** measured latency/tok/s within target of prediction; quality at deployed precision within the T2/T3 CI; beats the G5 baselines on the eval suite at equal or better latency.

### P7 — RAM caching: `Tailord_3090ti_txt_ram` (after G6)
- Extend L0 with PCIe and CPU nodes; extend the DES with a host-side queue and a VRAM cache simulator (expert/page cache, prefetch, eviction).
- Genome additions: Engram n-gram tables in RAM (allocation ratio to verify from the primary paper), large-total MoE with early/pre-attention routing, consistency-trained routing, CPU-computed cold experts, cache size ≈ 2× active experts.
- **Gate G7:** cache hit rate and tok/s predicted within 10% on recorded routing traces.

### P8 — Next GPUs (repeatable pipeline)
- **A6000 first:** same GA102 die and 84 SMs, but 48 GB, 768 GB/s, full-rate FP32 accumulate (~155 TFLOPS dense) and a 300 W cap. A clean test that the pipeline produces *different* optima when the hardware differs.
- Per GPU: P1 microbench (≈ 2 days) → P2/P3 recalibration with transfer (only residuals refit) → P5 → P6. Hopper/Blackwell need new template backends (TMA/wgmma/tcgen05).
- **Gate G8:** a new GPU's hardware model reaches G2/G3 accuracy with ≤ 20% of the 3090 Ti measurement effort.

---

## 5. Validation summary

| Claim | Evidence required |
|---|---|
| Hardware model is "simulation-valid" | Same ScheduleIR runs and simulates; per-task timeline diff and per-step error within target (G3) |
| Model covers every op and combination *in the catalog* | CI check: every OpGraph node type is either built (ref + kernel + model + calibration) or explicitly flagged roofline-only; near-front ranking test (G3) |
| Expressivity number is meaningful | Backtests on history + same-lab ablations + QAT ladder (G4); T3 results close the loop |
| Optimization is global within a family | Multi-objective search over the full family genome + inner schedule search on finalists; front verified by measurement (G5) |
| The Tailord thesis holds | Beats the best existing model PTQ'd to the same bits on the same card (G5 (1), G6) |

---

## 6. Requirements traceability

`plan/TRACEABILITY.md` maps every sentence of the original brief → plan section → gate.

---

## 7. Claude skills to author (`.claude/skills/`)

None of the existing skills (HF kernels, agent-gpu-skills, fla-org triton→gluon, AKO4ALL, GEAK) cover sm_86 or megakernels (03 §5).

*P0:*
1. `write-triton-kernel-sm86`: templates, no TMA/wgmma, cp.async stages, FP16-acc rules, 84-SM wave sizing.
2. `verify-kernel-correctness`: the frozen evaluator, hidden inputs, NaN poisoning, tolerances vs `ref/`.
3. `benchmark-kernel`: the `bench/` protocol (clock lock/normalize, L2 flush, ≥ 30 reps, contamination guard).
4. `profile-kernel-ncu`: counters only, never timings.

*P3:*
5. `megakernel-add-task`: task type + descriptor + scoreboard deps + VM diff test.
6. `megakernel-trace`: globaltimer → Perfetto → diff vs DES.
7. `megakernel-schedule-check`: static deadlock/race validation of the ScheduleIR.

*P2/P5:*
8. `perf-model-calibrate`: active-learning sweep, refit, accuracy report.
9. `add-arch-op`: extend the catalog with ref + kernel + perf model + expressivity features in one go.
10. `run-arch-search`: launch/resume a search with family, budget and constraints.

---

## 8. Limitations & risks

**L1 — Training compute is the binding constraint.** The plan finds the best 3090 Ti architecture within reach locally (track A) and specifies the unconstrained target (track B), but building track B at the likely optimum size (5–20B active) requires rented compute (≈ $15–40k). The premise "training becomes cheap" holds at datacenter scale, not on these two shared cards.

**L2 — Expressivity is predicted, not measured, at the target scale.** T0–T2 are calibrated on ≤ 150M proxies, public models and literature anchors. Known blind spots: short proxies under-rate MoE; long-context/multi-hop ability (the MiniMax-M2 failure) shows up only at scale; data quality is confounded with architecture in public models. Mitigations: separate recall score, era/family effects, QAT ladder, the T3 closing loop. A remaining ~±10–20% error in `n_eff` is realistic.

**L3 — "Complete" means complete over our catalog and templates.** The hardware model covers kernels Tailord generates, not arbitrary third-party CUDA. Initially only ~15 op families get kernels; the rest are roofline-only and flagged. A new op type needs one calibration sweep (the `add-arch-op` skill).

**L4 — Triton megakernel limits on sm_86:** one `num_warps` for all tasks; registers sized for the worst task; no warp specialization; `tl.dot` needs M ≥ 16 (batch-1 GEMV runs on CUDA cores); plain Triton cannot keep SMEM pages across tasks (Gluon can). The expected megakernel gain is modest for larger models (estimated ≈ 1.1–1.25× over CUDA graphs at 1–8B, ≈ 1.5× under 0.5B). The CUDA escape hatch stays.

**L5 — Environment blockers (need the user):** both GPUs are 98% busy with another process; clock locking needs sudo (an unlocked fallback exists but widens CIs); the driver is 530 (Triton pinned to 3.6.x because main needs r580+; 3.6.0 verified working); `/u` has 133 GB free (≥ 1 TB needed elsewhere).

**L6 — Physical prediction limits.** GDDR6X thermals/power drift clocks; memory-clock locking often doesn't work on GeForce. We model locked and unlocked modes; deployment numbers may differ by a few %.

**L7 — Source quality.** Several 2026 facts (DeepSeek-V4, MiniMax-M3, Kimi K3, some megakernel speedups, the Engram allocation ratio) and the modeling-accuracy evidence (KernelSight-LM, GPU-Tile-Sim) are preprints or secondary sources. They inform priors and method choice; our targets and decisions come from our own P1 pilot and P4 ladder.

**L8 — The search is global within a family, not over all conceivable architectures.** New operators enter only via the catalog. An LLM-driven "propose a new op" loop is a possible extension, not part of the core.

**L9 — The thesis can fail.** If the best existing model PTQ'd to 2–3 b on our kernels matches Tailord track A (G5 (1)), the gain comes from the kernels, not the architecture. The plan measures this explicitly instead of assuming it.

**L10 — Timeline.** ≈ 5–6 months to G6 for track A, assuming the GPU budget in §4 is granted; track B depends on the compute decision.

---

## 9. Immediate next steps

1. Resolve the L5 blockers (GPU windows, sudo or the unlocked protocol, storage) and confirm the open questions: the "SRAM/HBM" interpretation, the definition of "family", and the agentic trace mix for D7.
2. P0: toolchain smoke test (Triton 3.6.x on driver 530), `bench/` harness, contamination guard, skills 1–4.
3. P1: microbench suite + pilot → `hw/3090ti/constants.yaml` + accuracy targets.
4. P1.5 roofline screen → P2 build list. In parallel on the A6000 when free: public-model DB and the T0 fit.
5. Megakernel v0 (GEMV chain ≥ 75% DRAM BW) as the first end-to-end check of IR → kernel → DES.

---

## Change log v1.0 → v1.1 (from REVIEW.md)
C1 → D9 two tracks + P4.5 parent-first · C2 → Triton 3.6.x pin + smoke test · C3 → D11 MTP modeled · M1 → QAT ladder in P4, QAT-aware block scoring · M2 → D7 trace-based latency objective · M2b → P1.5 roofline screen, ~15 ops built · M3 → uncertainty penalty / trust region · M4 → near-front G3 · M5 → D6 clarifies the fast path · M6 → PTQ + megakernel baselines in G5 · M7 → on-chip placement in genome + interpretation note · M8 → GPU budget + unlocked protocol · m1 skills by phase · m2 family definition · m3 tok/J + eval suite · m4 targets from pilot · m5 compute ×2 · m6 KV note + MoE BW · m7 A6000 300 W · m8 storage as P0 blocker.
