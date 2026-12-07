# Exact bound-pruned output layer (`head="pruned"`, idea "A")

Status 2026-11-04: implemented (opt-in), exact on unit tests + real-head check; e2e and speed runs queued
(section 6). Code: `oops/kernels/head_pruned.py`, `FastModel(head="pruned")` / `FastMoE(head="pruned")` /
env `OOPS_HEAD=pruned` (proxy format: env `OOPS_HEAD_PROXY`, default `int4g256+int2g256`). Default is unchanged.

## 1. Goal

Decode is DRAM-bound. The int8 lm_head (vocab V = 248320) is read in full every step:
4B d = 2560 → 636 MB (~14% of bytes/token); 35B d = 2048 → 509 MB (15-25% of active bytes).
Replace it (opt-in) with a cheap proxy head + a rigorous per-row error bound + exact recompute of the rows that can
still win, so that **the emitted token is bit-identical to the current full-head path** (greedy, MTP verify rows
T = 2..8, Gumbel-coupled sampling).

## 2. Plan (as written before implementation)

1. Offline study (CPU, real final-norm hidden states) of proxy format × bound type → candidate-set sizes and
   bytes/token; pick the best.
2. Math: bound the *kernel's* fp32 pre-rounding value, compare in the fp16 / Gumbel-score domain via monotonicity.
3. Kernels: proxy GEMV(s) → bound + per-CTA max → select (compact list, one atomic per CTA, -inf fill) → exact
   recompute with the head GEMV's own arithmetic → unchanged argmax / sample kernels. CUDA-graph safe.
4. Opt-in integration; MTP drafter head unchanged.
5. Tests: synthetic + real head, T = 1..8, ties / near-ties, sampling; e2e token equality.
6. Speed: `scripts/bench_spec.py` full vs pruned.

## 3. Math

Notation (one verify row; drop the row index t). h = fp16 residual, g = fp16 final-norm gain. The exact reference
vector is the real-valued x*_k = h_k · rstd* · g_k, rstd* = (mean h² + eps)^-1/2 (no rounding). W = the int8 head as
the kernel uses it (w_ik = scale_i · q_ik), P¹, P² = the proxy rows as the proxy kernels use them
(fp16(q·s + b), one rounding, as `fma.rn.f16x2`), R = W − P¹ − P² (computed in fp64, exact).

**Kernel values.** a_i = the fp32 value the head GEMV computes before its fp16 store; the logit is ℓ_i = fp16(a_i)
(round-to-nearest, *monotone non-decreasing*). The proxy logit is pl_i = fp16(fp16(a¹_i) + a²_i) (second GEMV adds the
first as its `residual`).

**Input rounding θ.** Every kernel multiplies by x̂_k = x*_k(1 + θ_k) with |θ_k| ≤ θ = 1.6e-3: the RMSNorm prologue
rounds rstd to fp16 (2^-11) and forms fp16(fp16(h·r)·g) (2 × 2^-11), rstd itself is fp32 (< 1e-4 relative); the
`XR` variants round only h·g and apply the fp32 rstd at the end (smaller).

**Arithmetic γ (per kernel config, `gamma_of`).** |a − Σ w x̂| ≤ γ Σ|w x̂|:
- CUDA-core (`gemv_kernel`): f16x2 products in chains of ≤ min(P,4) FMAs per half (P = f16x2 lanes per word:
  int8 2, int4 4, int2 8), then fp32: γ = m·2^-11/(1 − 4·2^-11) + 2e-4 (int8: 1.18e-3; int4/int2: 2.15e-3).
- tensor-core fp32-accumulate (`gemv_mma_kernel`, WA without ACC16): products exact, ≤ 2^-23 per aligned add:
  γ = 1.2e-3 (generous).
- weights-as-A with fp16 accumulate (`ACC16`, CH tiles per fp16 chunk): each mma rounds its fp16 accumulator
  (assume round-toward-zero: 2·2^-11 per step) over CH·P/2 steps: γ = CH·(P/2)·2^-10 + 2e-4 (4B/35B int8 T ≥ 2-3
  configs: CH = 4, P = 2 → 4.1e-3). Range: like the current kernel we assume no fp16 overflow inside a chunk.
- Subnormal products / accumulators: absolute ≤ 2^-25 per operation → ABS = 2e-3 covers K ≤ 8192 generously.

**Bound.** With Σ|w x*| ≤ ‖w‖‖x*‖ (Cauchy–Schwarz):

|a_i − pl_i| ≤ ‖x*‖ · c_i + 2^-10 |pl_i| + ABS,
c_i = r_i + α‖w_i‖ + β(‖p¹_i‖ + ‖p²_i‖),
r_i = ‖R_i‖₂, α = 1.25 (θ + γ_head(1+θ)), β = 1.25 (θ + γ_proxy(1+θ)) + 1.01·2^-11

(the 2^-10|pl| and 1.01·2^-11‖p¹‖ terms are the two fp16 roundings of the stacked proxy output; 1.25 = safety factor
on all floating-point terms). c_i is stored fp32 rounded up, one array per (γ_head, γ_proxy) pair (1 MB); ‖x*‖ is
recomputed in fp32 by every CTA from h and g and inflated by 1e-4. Proxy GEMV configs with ACC16 are rejected.

**Greedy selection.** lo_i = fp16(pl_i − e_i), hi_i = fp16(pl_i + e_i), threshold L = max_j lo_j; candidates
C = {i : ¬(hi_i < L)} (NaN → candidate). For j* = argmax lo: ℓ_j* = fp16(a_j*) ≥ fp16(lo_j*) = L. For i ∉ C:
ℓ_i = fp16(a_i) ≤ hi_i < L ≤ ℓ_j*, i.e. **strictly** below a candidate. All candidates get their exact ℓ_i (same
kernel arithmetic), every other column is −∞ → the max and the lowest-index tie-break of `_argmax_*` are unchanged.

**Gumbel sampling.** `sample_partial` scores s_i = fp32(ℓ_i)·invT + g(seed, p, i), monotone non-decreasing in ℓ_i
(both with and without fma contraction). We use S⁺(hi_i) = hi·invT + g + δ and S⁻(lo_j) = lo·invT + g − δ with the
same `_gumbel` function and δ = 2^-16(|hi·invT| + |g| + 1) for evaluation differences (fma contraction, log
implementation). Candidate iff ¬(S⁺_i < max_j S⁻_j). Same argument → the sampled id is unchanged. The bound is not
divided by τ explicitly: it is applied to ℓ before the score map.

**Verify rows.** Per-row thresholds; candidates = union over the T rows (the exact kernel computes all T rows of a
candidate row anyway).

**Exact recompute.** `exact_rows` = persistent copies (`exact_cc_kernel`, `exact_mma_kernel`, `exact_mmaa_kernel`) of
the three GEMV kernels with a row indirection (candidate slot → physical row for the weight / scale loads and the
store). Same layouts, same `@gluon.jit` helpers (`_dot`, `_wa_step`, `_flush16`, `_wa_reduce`, `_rstd`, `_stage_x`,
`_epilogue`), same per-tile accumulation order, same prologue choice (KP / KTP / XR), SPLIT_K = 1 only (all head
configs). Load-scheduling options (PF, PD, STAGES, PS) change only how the same words reach the registers and are
not reproduced. Bitwise equality is tested for every head config in use (`tests/test_head_pruned.py`). The grid is
fixed (84 × 12 CTAs) and loops over ceil(|C| / BN) tiles read from a device counter: **no cap and no fallback
launch is needed** — if every row is a candidate the kernel is a full head (cost ≈ proxy + full head). A skipped
full-head launch as fallback was rejected: 62k empty CTAs cost ~41 µs per step on their own (measured).

## 4. Offline study (CPU, `scripts/head_pruned_study.py`)

Hidden states: `data/calib/ref_hidden_val.pt` (fp16 parent, after the final norm, 64 × 2048 FineWeb-Edu + code);
test = 512 random positions of the even sequences, subspace fit = 4096 positions of the odd ones. W = RTN int8 head
of Qwen3.5-4B. Bytes/token = proxy + metadata + mean|C| × 2562 B. Full head = 636.2 MB. fp slack in the study:
γ·(‖w‖+‖p‖)‖x‖ with γ = 4e-3 (logs `data/measurements/head_pruned/study_*.log`, json alongside).

Diagnostics (128 tokens): ‖x‖ ≈ 156, ‖w_i‖ ≈ 0.66, ‖w‖‖x‖ ≈ 103; int4-g128 residual ‖R_i‖/‖w_i‖ = 10.5%:
CS bound r‖x‖ ≈ 10.8 logits, while the *actual* proxy error is 0.15 median / 1.0 at p99.99 / 1.5 max. Logit gaps
(top − k-th): 1.6 (k=1), 5.1 (10), 9.6 (100), 13.3 (1000), 17.2 (10k). A rigorous bound is ~√d looser than the
typical error (worst-case alignment), so **an int4-only proxy cannot work**:

| proxy | bound | mean \|C\| | p50 | p90 | p99 | max | bytes/tok vs full |
|---|---|---:|---:|---:|---:|---:|---:|
| int4 g128 | CS | 160k | 194k | 247k | 248k | 248k | 1.18 |
| int4 g128 | per-group CS | 143k | 165k | 244k | 248k | 248k | 1.14 |
| int4 g128 | Hölder per group | 227k | 248k | — | — | 248k | 1.48 (n=256) |
| int4 g128 | subspace k=64 + CS | 18k | 5.5k | 51k | 205k | 248k | 0.66 (p99 ≈ full) |
| int4 g128 | subspace k=256 + CS | 6.3k | 1.3k | 11k | 107k | 243k | 0.76 |
| int3 / int2 | any | ≈ V | | | | | > 1.2 |
| **int4 + int2 (residual)** | CS | 282 | 87 | 672 | 2.9k | 7.0k | 0.815 |
| int4 + int2 | per-group CS | 234 | 73 | 554 | 2.4k | 5.7k | 0.844 |
| int4 + int2 | subspace k=64 | 70 | 22 | 154 | 748 | 2.1k | 0.864 |
| int4 + int2 g256 | CS | 326 | 98 | 778 | 3.2k | 7.5k | 0.799 |
| int4 + int2 g512 | CS | 405 | 135 | 919 | 3.9k | 9.2k | 0.792 |
| **int4 g256 + int2 g256** | CS | 420 | 136 | 967 | 4.5k | 8.4k | **0.784** |
| int3 + int2 | CS | 23k | 10k | 65k | 211k | 242k | 0.78 |
| int3 + int2 | subspace k=64 | 2.2k | 536 | 4.2k | 21k | 150k | 0.75 |
| int3 + int3 g256 | CS | 248 | 74 | 581 | 2.5k | 6.1k | 0.799 |
| int2 + int2 | any | > 100k | | | | | > 1.2 |

(γ = 1e-3 halves |C| for int4+int2: mean 134, p99 1.3k.) Per-group CS and the subspace correction shrink |C| but
their metadata (20 × 4 B or 2k B per row) costs more than the rows they save. Choice: **int4 g256 + int2 g256 with
the global CS bound** (498 MB proxy + 1 MB coefficients = 0.78 of the full head). Expected saving ≈ 137 MB/token:
~3% of the 4B int8 step and ~3.5-4% of the 35B int4 step — not the +6-7% / +8-12% hoped for, which assumed an
int4-only proxy (infeasible with a rigorous bound, see the first rows).

## 5. Correctness

- `tests/test_head_pruned.py` (synthetic heads, < 1 GB, `pytest --noconftest`): `exact_rows` bitwise equal to
  `gemv` on 3001 random rows for every lm_head config in the tuning table (CUDA-core B1/B2 K2560, B1 K2048, mma,
  weights-as-A ACC16 XR=2) × B ∈ {1,2,3,4,8} and the default heuristic (30 cases); pruned greedy argmax and Gumbel
  sample == full head for T ∈ {1,2,3,4,5,8} × 3 configs, rows aimed at exact duplicate rows (tie → lowest index) and
  near-duplicates (one int8 step in 3 entries) (18 cases); model integration on the tiny random MoE checkpoint of
  `tests/test_fast_moe.py`: `generate`, `generate_spec` k = 0/1/3 greedy and k = 1/3 at T = 1 give identical tokens
  with `set_head("pruned")` and `set_head("full")` (6 cases). 54/54 pass (~16 s).
- Real 4B head (`scripts/check_head_pruned.py`, 256 tokens, real hidden states, tuned head configs per T, greedy +
  sampling): **0 mismatches** for T = 1..8; observed max |ℓ − pl| / bound = 0.10 (the bound is ~10× the worst
  observed error, as expected for a worst-case bound). Candidate union |C|:

  | T | mean | p50 | p90 | p99 | max |
  |---|---:|---:|---:|---:|---:|
  | 1 | 572 | 193 | 1317 | 4746 | 13117 |
  | 2 | 1027 | 552 | 2197 | 6819 | 14259 |
  | 4 | 2346 | 1520 | 5397 | 12710 | 19308 |
  | 8 | 2699 | 1780 | 6020 | 11817 | 13748 |

  (larger than the study: the real bound adds the ACC16 γ for T ≥ 3, θ and the 1.25 safety factor). Even 20k
  candidate rows are only 51 MB of exact reads.
- e2e (`scripts/e2e_head_pruned.py`): queued, section 6.

## 6. Measurements (queued 2026-11-04 03:07, unit `oops-head-queue`, log `data/measurements/head_pruned/queue.log`)

1. `check_head_pruned.py --n 2048 --tune --time`: proxy GEMV tuning (→ `data/tuning/head_pruned_gemv.json`),
   2048-token real-head check, head µs full vs pruned per T → `check_4b.{log,json}`.
2. e2e token equality full vs pruned: 4B int8, 4B gptq_int4_head8 (3 contexts FineWeb/code/FineWeb × 4k, legacy,
   plain, k1, k3, k5, greedy + T=1) and 35B gptq_int4 (2 contexts, plain/k1/k3) → `e2e_*.{log,json}`.
3. `bench_spec.py` with `OOPS_HEAD=full|pruned`: 4B int8 plain/k1/k3/auto @ 4k/32k; 35B int4 plain/k1/k3 @ 4k
   → `bench_*_{full,pruned}.log`.

Results: (pending)
