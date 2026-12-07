# Fused one-launch MoE decode layer on the RTX 3090 Ti (Qwen3.6-35B-A3B shape)

Measured 2026-11-01/02 on GPU 1 (RTX 3090 Ti, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`), torch 2.10 / Triton 3.6 Gluon.
**clock_mode = locked** (SM 1860 MHz, set by the user; NVML read 1860 in every sample). Every timed run held
`oops.bench.gpu_lock`. SOL = (router bf16 (E+1)×d + (union + shared) × expert bytes) / 930 GB/s.
Shape (checked against the HF `Qwen/Qwen3.6-35B-A3B` config): E = 256, f = 512, d = 2048, top-8, shared expert f = 512
with `sigmoid(shared_expert_gate)`, softmax → top-k → renormalise (`Qwen3_5MoeTopKRouter`, unconditional).

**Bottom line: the goal (≥ 80% SOL at n = 1, ≥ 75% at n = 2–4) is NOT reached.**

| case | fused | graph path (current best) |
|---|---|---|
| int4 n = 1, pre-gated | **27.1 µs, 64% SOL** | 30.2 µs (1.11×) |
| int4 n = 1, no pre-gate | 31.2 µs (parity) | 30.2 µs |
| int8 n = 1 | 44.4 / 43.5 µs (71 / 73%), no pre-gate / pre-gated | 45.6 µs |
| int4 n = 2 indep, pre-gated | 43.0 µs, 74% | 49.9 µs |
| int8 n ≥ 2 indep, pre-gated | 77–79% | about 7% faster |
| n ≥ 3, and all correlated-token cases | slower | 6–20% faster |

Recommendation: fused + pre-gate for batch-1 decode, the `moe_gemv` graph path for verify n ≥ 3.

## 1. Design (`oops/kernels/moe_fused.py`)

One Gluon kernel per MoE block. Inputs: h (the residual stream after attention, fp16). Output: h + MoE(RMSNorm(h)).
Inside the launch:

| tickets | task | depends on |
|---|---|---|
| NR = 65 | **router**: fp32 logits of 256 routing rows + the shared-gate row (bf16 weights, fp32 x' = h·rstd·(1+w), HF order). Task 0 also writes x' (fp16) once. The **last router CTA** (acq_rel arrival counter) runs **top-k** (exact int64 key: monotone fp32 bits ‖ index, ties → lowest id, per-token reductions inside one warp), renormalised gates, the n-token **union** (slots ascending by id, slot 0 = shared), sigmoid shared gate, then releases the routing flag (32 copies on separate 128-B lines) | — |
| NU = 128 | **shared-expert gate/up** + SwiGLU (RMSNorm inline) → h[0] | — (overlaps the router) |
| ND = 64 | **shared-expert down** → fp32 partial P[0] | h[0] complete |
| (S−1)·NU | **routed gate/up** of slot s (expert id read on device) | routing flag |
| (S−1)·ND | **routed down** of slot s, × gate → P[s]; per column tile, the **last of the S slots** sums P[0..S) in fixed slot order + residual → out (deterministic) | h[s] complete |

- **Persistent ticket scheduler.** grid = 672 CTAs (8/SM). Each CTA loops `t = atomicAdd(ticket)` and runs task t.
  A task only waits on lower tickets, which are held by running CTAs, so it is deadlock-free for any grid size and
  residency (no cooperative launch, no grid barrier).
- **Generation counters.** Every counter is int64 and never reset. A launch consumes exactly PER = tasks + G tickets,
  so `gen = ticket // PER` and all waits are gen-relative. There is no "last CTA resets" step, and the kernel is
  CUDA-graph replayable.
- **Waits** are volatile polls + `nanosleep` + one `fence.acq_rel` on success, with a watchdog (MAX_SPIN polls →
  ERR flag, `check()` raises). Signals are a single predicated `red.release.gpu` (no returning atomic, no CTA broadcast).
- **Union (n > 1).** Each slot's weights stream once for all n tokens (zero gate where a token did not pick the expert).
  Top-k pre-arrives the empty slots on the column counters, so the combine does not wait for empty-slot tasks.
- **Pre-gating option** (`set_pregate(next_layer)`). The router rows 0..E−1 are the next layer's. Top-k fills the
  next layer's ids/gates, so the routed tasks of this launch start on ids from the previous launch. Speed only;
  quality is not assessed here.
- **Weights.** Current int4 g128 (lop3 dequant, block-interleaved K) and int8 per-channel formats, stacked
  [(E+1)·f, d] / [(E+1)·d, f] as in `moe_gemv`; the router is bf16 (exactly the model's dtype).
  The PTX building blocks are copied from `gemv.py` (that file is not imported).
- **Spill gate** (DeepGEMM F2). The first launch records `n_regs`/`n_spills` and refuses a spilling config
  (`allow_spills=True` to override). All defaults are spill-free.

The 3-launch variant (router+top-k / grouped gate_up / down+combine) was not built separately. Its pieces are the
existing `moe_gemv` kernels: router 4.1 + top-k 3.8 + gate_up 13.6 + down 8.4 + combine 2.8 µs isolated
(`docs/user_research/measured_moe_3090ti.md`). This bounds it at ≈ 27–30 µs at n = 1.

## 2. Correctness (`tests/test_moe_fused.py`, reference `oops/ref/moe_qwen35.py`)

The reference is the transformers `Qwen3_5MoeSparseMoeBlock` + `Qwen3_5MoeRMSNorm` modules themselves, loaded with the
kernel's weights (int4/int8 dequantized, bf16 router), run in fp32 on the CPU. A bf16 reference makes the selection
itself rounding-dependent; the parent bf16 model does not fit the card anyway.

- **87 test cases pass, 2 are skipped** (`pytest tests/test_moe_fused.py`; several run 2 launches), at the Qwen3.6 shape and a small shape:
  - int4/int8 × n = 1–4;
  - input distributions gaussian, ×40, 100× outlier channels, heavy-tailed, correlated, identical tokens;
  - tile configs, the tensor-core tiles, task orders 0/1/2, pre-gating, graph-replay bit-determinism, the watchdog (a missing arrival → ERR, no hang).
- Outputs, h, partials and logits are NaN-poisoned before each step.
- **Top-k expert sets are identical to HF in every case.** Gates match to 1e-5, and the union/slot layout is checked.
- Outputs are within 1% of max|MoE output| plus fp16 rounding of the residual sum (observed max error ≈ 1 fp16 ulp of |out|).

## 3. Results

Per layer, L = 4 distinct layers chained in one CUDA graph (`scripts/bench_moe_fused.py`, data in
`data/measurements/moe_fused/{final,F1F2,F3,F4,sweep_*}.jsonl`). The baseline is the `moe_gemv` 5-launch graph path
(fp16 router, no shared gate row), measured in the same runs.

| fmt | n | routing | union | MB/layer | SOL µs | graph path µs (%SOL) | **fused µs (%SOL)** | **fused + pre-gate µs (%SOL)** | best vs graph |
|---|---|---|---:|---:|---:|---|---|---|---:|
| int4 | 1 | - | 8.0 | 16.1 | 17.3 | 30.2 (57%) | 31.2 (55%) | 27.1 (64%) | 1.11× |
| int4 | 2 | indep | 16.0 | 29.5 | 31.7 | 49.9 (63%) | 48.9 (65%) | 43.0 (74%) | 1.16× |
| int4 | 2 | corr | 8.8 | 17.3 | 18.7 | 32.8 (53%) | 38.4 (49%) | 34.0 (56%) | 0.96× |
| int4 | 3 | indep | 23.2 | 41.6 | 44.7 | 68.4 (63%) | 77.1 (58%) | 72.7 (61%) | 0.94× |
| int4 | 3 | corr | 9.2 | 18.2 | 19.6 | 41.0 (42%) | 50.3 (39%) | 46.3 (41%) | 0.88× |
| int4 | 4 | indep | 30.5 | 53.7 | 57.7 | 85.0 (66%) | 100.4 (58%) | 95.7 (60%) | 0.89× |
| int4 | 4 | corr | 9.8 | 19.0 | 20.4 | 46.1 (39%) | 56.8 (36%) | 55.6 (34%) | 0.83× |
| int8 | 1 | - | 8.0 | 29.4 | 31.6 | 45.6 (69%) | 44.4 (71%) | 43.5 (73%) | 1.05× |
| int8 | 2 | indep | 16.0 | 54.6 | 58.7 | 72.7 (80%) | 80.1 (73%) | 74.5 (79%) | 0.98× |
| int8 | 2 | corr | 9.2 | 33.4 | 35.9 | 48.4 (69%) | 55.8 (64%) | 51.5 (70%) | 0.94× |
| int8 | 3 | indep | 23.2 | 77.5 | 83.3 | 100.6 (80%) | 127.7 (65%) | 108.5 (77%) | 0.93× |
| int8 | 3 | corr | 9.5 | 34.1 | 36.7 | 55.0 (61%) | 75.9 (48%) | 62.5 (57%) | 0.88× |
| int8 | 4 | indep | 30.5 | 100.3 | 107.9 | 130.0 (80%) | 165.5 (65%) | 139.5 (77%) | 0.93× |
| int8 | 4 | corr | 9.5 | 34.1 | 36.7 | 62.8 (53%) | 82.2 (45%) | 69.1 (52%) | 0.91× |

- "corr" means synthetic correlated tokens (shared hidden state + 5% noise). Real MTP-verify union statistics are still to be recorded.
- **Run-to-run noise** is about ±1 µs: the baseline read 29.95 µs in most runs and 30.2–31.2 µs in others, from
  other agents' jobs on the same GPU between lock windows.
- **Default configs** (`default_fused_config`):
  - n = 1: 2 warps, up (1,4,2,16), down (2,4,8,4), RR 2.
  - n ≥ 2: 4 warps, RR 1, loop-form tiles; down (2,4,4,8) for int8.
  - All are spill-free (n_regs 160–207).
  - A tuned config was kept only if it was ≥ 3% faster (`docs/benchmark_protocol.md`). The full sweeps are in `sweep_int4_n1.jsonl` and `sweep_n.jsonl`.

## 4. Where the time goes

In-kernel globaltimer trace (1 µs resolution), int4 n = 1:

- **Routing: 9 µs.** The router runs 0 → 6 µs and top-k 6 → 9 µs. This is the critical path without pre-gating.
  Isolated, the router task is 3.4 µs and top-k 3.1 µs (0.25 µs per selection step + 1.4 µs base).
- **Routed gate/up: 15 µs** (9 → 24.6 µs, ≈ 570 GB/s). The down tail runs to ≈ 30 µs.
- **Expert streaming alone** (pre-gate, fixed ids, no router compute) takes 24.3 µs, i.e. ≈ 70% SOL inside this kernel.
  The same gate/up tile in a plain grid launch matches `moe_gemv` (13.2 µs for 9 experts).
  So the loss is the dataflow, not the tile: each persistent CTA serialises ticket → id load → weight latency →
  compute → store → release, with 6–8 CTAs/SM (168–172 registers, set by the router/top-k branch).
  The plain graph path instead keeps ~16 small CTAs/SM all loading at once.

Measured dead ends (all in the data files):
- **Sync skeleton.** With no compute it takes 10 µs/layer with one-shot CTAs + a done/reset atomic. With
  generation counters + red signals it is lower.
- **L2 hotspots.** All counters on one line, a single flag line polled by ~1000 warps, and `.cg` x' loads (every
  task reading the same 4 KB from L2: +14 µs) were each a large regression. Fixed with padded lines, 32 flag copies,
  and L1-cached reads after the acquire fence.
- **ld.acquire polls** were slower than volatile polls + one fence.
- **Next-task L2 prefetch: +5 µs.**
- **DeepGEMM-derived (`docs/research/08_deepgemm_lessons.md`), each measured:**
  - **F1** (weight loads before the dependency spin): up +3.6 µs under pre-gate (27.1 → 30.7), down +1.5 / +5.4 µs. Rejected: early down loads steal DRAM slots and CTAs from the critical-path up tasks.
  - **F2a** (spill gate): the n ≥ 2 defaults spilled (255 regs). The spill-free 4-warp / RR = 1 / loop-form config is 1.2–1.6× faster at n ≥ 2 (n = 2 corr 60.7 → 38.4 µs, n = 3 95 → 77.6). Kept.
  - **F2b** (constexpr S/NR/NU/ND/G/B): n = 3 18% faster (94.7 → 77.6), pre-gate 2% faster, int4 n = 1 neutral, int8 n = 1 9% slower (42.8 → 47.0). Kept, because it helps the n ≥ 2 rows most.
  - **F3** (union-compacted routed tickets, `ord=2`): n = 1 +12%, n ≥ 2 +1–5%, pre-gate equal. Rejected (< 3% gain anywhere).
  - **F4** (all up before all down, `ord=1`): neutral to +7%. Rejected.
  - **F5** (per-K-chunk readiness) and the Strata smem activation staging: not tried. The trace shows that neither h-readiness granularity nor activation reuse is the limiter (the down tail is ≈ 5 µs, and activations are L1-resident).
- **Tensor-core tiles** (mma.m16n8k16 B-fragment-as-loaded, from gemv.py) are correct but spill at BB = 2–4. They were 5–15% faster than CUDA-core at n = 3 before the spill-free CUDA-core config existed, and are slower than it now.

## 5. Projected full-model decode step, Qwen3.6-35B-A3B

Non-MoE per-token costs come from the measured stack (fast-path GEMV efficiencies at these shapes, attention and GDN
per layer from `data/measurements/{fast_ops,attn_gdn,gemv}`, ~0.8 µs per graph node), with int4 attention/GDN
projections and an int4 lm_head:

| component | µs/token |
|---|---|
| projections (682 MB at int4) | 869 |
| lm_head | 288 |
| GDN steps (30 layers) | 183 |
| embed + argmax + node gaps | 104 |
| attention (10 layers) at 4k / 32k / 128k | 220 / 900 / 3050 |
| MoE | 40 × the measured layer time |

MTP-1 verify (n = 2, independent-routing union, acceptance 0.88):
- non-MoE GEMVs ×1.18, GDN ×1.53, attention ×1.2 at 4k (×1.07 at 32k/128k);
- plus the MTP block: fc, one attention layer, one MoE, the 107 MB int4 draft head, prep.

| MoE path | ctx | plain step µs | plain tok/s | MTP-1 verify step µs | MTP-1 tok/s |
|---|---|---:|---:|---:|---:|
| graph path (moe_gemv) | 4k | 2872 | 348 | 4156 | 452 |
| graph path (moe_gemv) | 32k | 3552 | 282 | 4923 | 382 |
| graph path (moe_gemv) | 128k | 5702 | 175 | 7438 | 253 |
| fused, no pre-gate | 4k | 2912 | 343 | 4117 | 457 |
| fused + pre-gate (n = 1 and n = 2) | 4k | 2748 | **364** | 3877 | **485** |
| fused + pre-gate | 32k | 3428 | **292** | 4644 | **405** |
| fused + pre-gate | 128k | 5578 | **179** | 7159 | **263** |

- For reference, llama.cpp Q4_K_M measures 155 / 141 / 106 tok/s at 4k / 32k / 128k, so the projection is 2.3–2.9×
  llama.cpp with MTP-1.
- MoE is ≈ 40% of the plain 4k step. At the 80% target (21.6 µs/layer) it would save ≈ 0.22 ms/token at n = 1
  (4k plain → ≈ 395 tok/s).
- Pre-gating's quality effect is not measured, and the projection is not a measured end-to-end run.

## 6. Next bottleneck / what would reach 80%

1. **Routing latency (9 µs) on the critical path.** Pre-gating removes it (−3 to −4 µs measured). Without it, the router must be split much finer (≥ 256 one-row tasks) and the top-k must stop being a single CTA after an arrival counter (a redundant per-consumer top-k, F6).
2. **Per-CTA serial task chain.** Each persistent CTA has one task's loads in flight. To beat the graph path, a CTA must overlap task i+1's weight stream with task i's compute (register/cp.async double buffering across tasks; L2 prefetch measured slower). It also needs ≤ 96 registers so that ≥ 10 CTAs/SM are resident: move the router/top-k branch to fewer, register-light tasks.
3. **n ≥ 2.** The union multiplies tasks (S = 1 + n·k slots, ~70% empty at n = 4 corr), and BB = 2–4 doubles registers. The graph path is 15–30% faster today, so the verify step should use `moe_gemv` until (2) is done.

## 7. Commands

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
.venv/bin/python -m pytest -q tests/test_moe_fused.py
.venv/bin/python scripts/bench_moe_fused.py --fmt int4,int8 --n 1,2,3,4 --corr 0,1 --pregate 0,1 --baseline --tag final
.venv/bin/python scripts/bench_moe_fused.py --fmt int4 --n 1 --corr 0 --cfg '{"ord": 2}' --tag dev   # variants
```

## 8. Exact v2 path (2026-11-03): fewer launches, bit-identical to the graph path

**Goal:** raise the *exact* MoE layer (same experts, gates and outputs as the `moe_gemv` graph path) toward 75% SOL.
**Result: not reached.** Best exact layer: int4 T = 1 **27.9 µs = 62% SOL** (graph path 30.7 µs = 56%, −9%).
T = 2: −2% (indep) / −8% (corr). T = 4: parity. Opt-in: `FastMoE(..., moe_path="v2")` or `OOPS_MOE_PATH=v2`. The default stays `"graph"`.

### 8.1 What v2 is (`oops/kernels/moe_v2.py`)

`add_rmsnorm` | **`moe_route_kernel`** | routed gate/up (`moe_gemv`, slots 1..S−1) | grouped down | combine. That is 5 launches instead of 6.

`moe_route_kernel` does three things in one launch:
- **Router GEMV, bit-identical to `gemv_kernel`.** It uses the same tile layout and the same split-K partial order. Each CTA computes all 4 K-splits of its row tile itself (`INCTA`), so there is no workspace round trip or arrival atomic.
- **Top-k + union + shared gate.** These run in the last router CTA, after an arrival counter. The gates are bit-identical: the softmax denominator is summed in the exact fp32 tree of `topk_union_kernel`'s `tl.sum`. I read that tree from its TTGIR/PTX (`_gate_tree_axes`: within-thread, `shfl.bfly` 16..1, then the 4 warp partials xor 2, 1) and verified it on random logits.
- **Shared expert gate/up** as extra CTAs. These need no routing, so they overlap the router → top-k chain.

Router CTAs use 1 / 2 / 4 warps at T = 1 / 2–3 / ≥4. The warp count only changes rows per CTA, never the per-row arithmetic.

**Exactness** (tests below): logits, ids, slot layout, gates, h and the layer output are **bit-identical** to the graph path for int4/int8, T = 1..8, indep/corr/identical tokens and exact fp16 logit ties.

### 8.2 Measured (`scripts/bench_moe_v2.py`, run6/run5 in `data/measurements/moe_v2/`)

Setup: L = 4 distinct layers chained in one CUDA graph (norm included), with old and new graphs replayed interleaved. All runs held `gpu_lock` + `wait_gpu_free`. Clock **unlocked** (NVML 1860–2040 MHz). Run-to-run noise is ±1 µs. Union = mean over the 4 layers.

| fmt | T | routing | SOL µs | graph path µs (%SOL) | **v2 exact µs (%SOL)** | Δ |
|---|---|---|---:|---|---|---:|
| int4 | 1 | — | 17.3 | 30.7 (56%) | **27.9 (62%)** | −9% |
| int4 | 2 | indep | 31.7 | 47.1 (67%) | 46.1 (69%) | −2% |
| int4 | 2 | corr | 19.1 | 35.8 (53%) | 32.8 (58%) | −8% |
| int4 | 4 | indep | 56.4 | 84.2 (67%) | 84.2 (67%) | 0 |
| int4 | 4 | corr | 20.0 | 44.0 (45%) | 45.1 (44%) | +2% |
| int8 | 1 | — | 31.6 | 46.3 (68%) | 45.1 (70%) | −3% |

Component times at int4 T = 1 (each kernel alone, L = 4 per graph, µs):

| graph path | µs | v2 | µs |
|---|---:|---|---:|
| norm | 2.6 | norm | 2.6 |
| router | 4.4 | route (router + top-k + shared gate/up) | **6.9** |
| top-k | 3.8 | | |
| gate/up (9 slots) | 13.6 | gate/up (8 routed slots) | 12.3 |
| down | 8.2 | down (unchanged) | 8.2 |
| combine | 3.1 | combine (unchanged) | 3.1 |

### 8.3 Tried and measured, not kept as default (all still opt-in, all exact unless noted)

- **One-launch layer / two-launch (`moe_layer_kernel`, `launch=1/2`).** Router → routed gate/up → down in one launch: atomic tickets (deadlock-free), in-launch flags, and down CTAs that issue their weight loads before waiting on the h counters. Bit-identical, but **slower**: int4 T = 1 35–39 µs (+8 µs), T ≥ 2 1.5–2.5×. A blockIdx-order variant without tickets was no better. Same lesson as §4: waiting CTAs and the max-register branch cost more than the launch gaps they remove.
- **Fused add_rmsnorm in the route launch (`norm=` / `moe_cfg {"v2.fuse_norm": True}`).** Bit-identical: it emulates `_add_rmsnorm_kernel`'s fma chain and warp tree. But every CTA must recompute it, so the route grows 6.9 → 9.7 µs (T = 1) and 48 µs (T = 4). It is a net loss.
- **Down + combine in one kernel (`moe_down_combine`, `down={"OLD": 0}`).** All slots of a column tile per CTA, loads issued up front. To be bit-identical even when the fp32 sum of the fp16 slot terms is inexact, it reproduces `combine_kernel`'s SP = 16 tree (`TREE16`). That costs 11.8 µs vs 11.3 for down + combine. Without the tree it is 9.5 µs, and the layer **27.6 µs**, but not guaranteed bitwise. At T ≥ 2 it is 1.5–3× slower than the grouped down.
- **Gate/up config** (PF register prefetch, R = 2, 4 warps): within noise.

### 8.4 Why 75% is still out of reach

At T = 1 the exact chain is norm 2.6 → route 6.9 → gate/up 12.3 → down 8.2 → combine 3.1 µs, each latency-bound plus a graph node. Against SOL:
- the router + top-k critical path is ≈ 5 µs, against a 1.1 µs SOL for its weights;
- the routed gate/up runs at ~690 GB/s;
- the int4 down runs at ~570 GB/s.

Next levers, not done:
- (a) a gate/up / down tile with more bytes in flight per CTA (cp.async ring), without the register cost of the merged kernel;
- (b) the norm fused into the previous `out_proj` epilogue, which changes rounding, so it needs a quality sign-off;
- (c) the pre-gated / speculative routing of §1, which is not exact.

### 8.5 Tests and commands

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
.venv/bin/python -m pytest --noconftest -q tests/test_moe_v2.py        # kernels vs graph path, bitwise
cd tests && ../.venv/bin/python -m pytest --noconftest -q test_fast_moe_v2.py   # FastMoE E=256 d=2048 tiny model
.venv/bin/python scripts/bench_moe_v2.py --fmt int4 --T 1,2,4 --corr 0,1 --tag dev   # holds the GPU lock
.venv/bin/python scripts/check_moe_v2_e2e.py --paths graph,v2   # real 35B int4: tokens equal + tok/s (needs 22 GiB)
```

`tests/test_fast_moe_v2.py` covers plain, MTP-1/3/5, and switching paths on one model (`FastMoE.set_moe_path`). For v2 / v2+fused norm / launch-2 / launch-1, the greedy tokens and step logits are identical to the graph path.

**Pending on the GPU lock:** the real-model e2e A/B. `data/measurements/moe_v2/queue_e2e.sh` (detached) waits for the eval pipeline and queue_k5. It then runs:
- `check_moe_v2_e2e.py` (token equality + tok/s, plain / k1 / k3 at 4k, 4 contexts);
- `bench_spec.py` int4 plain / k1 / k3 at 4k with `OOPS_MOE_PATH=graph` and `=v2`.

Logs: `data/measurements/moe_v2/{e2e_int4_4k,bench_spec_int4_moe_*}.log`. Expected from §8.2: about −0.1 ms/token at T = 1 (40 layers × 2.8 µs), i.e. plain 4k ≈ 320 → ~330 tok/s.

## 9. Wide verifies T = 5..8 without the power-of-two cliff (2026-11-03): tensor-core grouped GEMV

**Problem.** `moe_gemv_kernel` pads the T verify rows to BB = next_pow2(T) and does one CUDA-core f16x2 dot per
weight word *per padded row* (4 HFMA2 + 2 cvt + 2 fadd ≈ 9 issue slots), with BB × R × V fp32 accumulators per
thread. Compile stats (int4, default configs, no spills): gate/up **110 regs at BB = 4 → 190 at BB = 8**, down
127 → 173, i.e. 16 → ~10 one-warp CTAs/SM, and ~85 instead of ~50 issue slots per int4 word. So T = 5 costs like
T = 8, and T = 8 costs ~2× T = 4 at the same union (int4 corr: 84 vs 43 µs/layer; components at T = 8 corr:
up 35.8, down 19.3, combine 15.4, top-k 7.9 µs). The combine is the third problem: `combine_kernel` runs
d / 128 = 16 CTAs that each loop all 8 rows over all S_MAX = 65 slot rows (mostly empty) → 15–19 µs at T = 8.

**Fix (`oops/kernels/moe_mma.py`, opt-in).**
- `moe_mmaa_kernel`: the weights-as-A mma scheme of the dense verify GEMV (`gemv.gemv_mmaa_kernel`, §"Verify
  GEMV, weights as A" in `docs/fast_decode_3090ti.md`) on the grouped (column tile, slot) grid of `moe_gemv`.
  A = 16 dequantized weight rows × k16 as they sit in registers, B = x' (k16 × **8 batch columns**, the mma N
  dimension), fp32 accumulate; device-side expert id → stacked rows, per-slot x / y strides, SwiGLU and the
  routing-weight epilogue as in `moe_gemv`. T = 5..8 cost the same issue slots (≈ 1 dequant + 1 mma per word per
  lane); registers: **96 (gate/up) / 69 (down)** at any T ≤ 8, no spills. Knobs: R, V, WK (warps along K),
  num_warps, PF (register prefetch); R / num_warps / PF are bit-identical to each other (tested).
- `combine_rows_kernel`: grid (d / 256, T), sums only the used slots (prefix of ids ≥ 0) in 16-slot chunks, fp32,
  fixed slot order.
- `FastMoE(moe_cfg={"mma": T_min})` or env `OOPS_MOE_MMA=<T_min | JSON {"T", "up", "down", "combine"}>`; graph
  path only, T ≥ T_min only (default T_min = 5, so T ≤ 4 stays bit-identical to today). `FastMoE.set_mma(cfg)`
  switches on a loaded model. With it on, `auto_k_max = FastMoE.auto_k_max_mma` (provisionally 5, see below).
  **Default unchanged** (`mma_cfg = None`): the eval pipeline and every existing test see the old path.

**Exactness.** Router, top-k, union and gates are untouched → same experts, slots and gates by construction. The
expert dots differ by rounding only, and the mma is the *more* accurate one (exact fp16 products, fp32 sums; the
CUDA-core path sums 4 fp16 products in fp16 first). Max relative error of h vs an fp32 reference (random int4 /
int8 weights, E = 256 shape): int4 T = 5: mma 0.85e-3 vs graph 1.25e-3; T = 8: 0.95e-3 vs 1.05e-3; int8 T = 5:
0.45e-3 vs 0.82e-3; T = 8: 0.44e-3 vs 0.70e-3. Layer output vs the graph path: ≤ 1 fp16 ulp of |h| (max |Δ| 2e-3
at |h| ≈ 2–4). Rows are batch-independent (row 0 of a T = 8 launch is bit-identical to the same row alone).
Tests (all `--noconftest`, small):
- `tests/test_moe_mma.py` (59): int4/int8 × T ∈ {1, 3..8} × indep/corr/identical tokens vs graph path + fp32
  reference (h, yd per slot, layer output within fp16 rounding, mma error ≤ graph error), batch invariance, 8
  config variants × 2 formats (bitwise where expected), combine_rows vs combine_kernel bitwise on exact sums.
- `tests/test_fast_moe_mma.py` (8): FastMoE E = 256 / d = 2048 tiny model, `mma = 3`: T < 3 untouched (plain and
  MTP-1 tokens identical), greedy MTP-2/4/5/7 tokens identical to the graph path on 2 prompts each, verify logits
  within fp16 rounding, `set_mma` on/off round trip.
- Regression: `test_moe_v2.py -k equals_graph` 92 passed, `test_fast_moe_v2.py` passed (default path unchanged).

**Measurements: QUEUED, not yet run.** The GPU is held by the v3t eval pipeline (unit `oops-v3t`) for many more
hours; no timed run was made (an unlocked smoke run only checked that the bench runs). Unit `oops-moe-mma`
(`data/measurements/moe_mma/queue.sh`, log `queue.log`) waits for `oops-v3t`, then:
1. per-layer sweep, int4 T = 1..8 × corr 0/1, 13 mma knob variants + v2 (`scripts/bench_moe_v2.py --tag mma_sweep`,
   variants named `mma*` run the graph chain with `moe_mma` + `combine_rows`) → `select_cfg.py` → `best_cfg.json`
   (a knob kept only if ≥ 2% faster over T ≥ 5; T_min = smallest T in 3..5 from which mma is ≥ 3% faster);
2. final before/after (graph vs `mma_best` vs v2), int4 T = 1..8 corr 0/1 with components, int8 T = 4, 5, 8
   (`data/measurements/moe_v2/mma_final*.jsonl`, logs `data/measurements/moe_mma/final*.log`);
3. real 35B int4: greedy tokens graph vs mma for MTP-3/4/5 on 4 × 4k contexts, first divergence + top-2 margin
   (`scripts/check_moe_mma_e2e.py` → `e2e_int4_4k.json`);
4. `bench_spec.py` (the command of the brief: 4k + 32k, 4 contexts, temps 0/1, k3, k4, k5, auto), mma path then
   graph path, each under `gpu_lock` + `wait_gpu_free(22)` (`bench_spec_int4_{mma,graph}.log`).
Unit `oops-moe-mma-sum` then writes `data/measurements/moe_mma/summary.md` (the per-layer, component and e2e
tables for this section). **To do after it:** paste the tables here; set `FastMoE.auto_k_max_mma` to the best
measured k_max (3 if k4/k5 still lose); if mma wins, consider making `{"T": 5}` the default once oops-v3t is done.

Expected (from the dense weights-as-A GEMV, 75–81% SOL at B = 5..8): int4 corr T = 8 ≈ 45–50 µs/layer
(target ≤ 55), indep T = 8 ≈ 140–150 µs (target ≤ 150), roughly flat in T for T = 5..8 at a fixed union.
