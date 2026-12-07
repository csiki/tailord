# 09 — Strata: what we take (2026-11-01)

Source: **Strata** local inference engine, `Niko1221/Strata`, MIT ("Copyright (c) 2026 Niko1221 and the Strata
contributors"), local copy `third_party/ext/strata/` at commit `c62d5e3` (2026-10-31). Paths below are relative to that
folder unless they start with `oops/`, `scripts/` or `docs/research`. Earlier notes: 07 (recipes-27B, llama.cpp
prefetch PR, GenerelSchwerz MoE cache) and 08 (DeepGEMM). Items already covered there are marked "dup 07 #n" and are
not repeated.

**Integrated in this pass (new files only):**
- `oops/spec/ngram.py`: suffix-match drafter + cost-aware MTP-vs-lookup policy (port of `src/spec/suffix_drafter.cpp`,
  `src/spec/draft_policy.cpp`). Test: `tests/test_spec_ngram.py` (CPU). Offline replay: `scripts/eval_ngram_replay.py`.
- `oops/perf/expert_cache.py`: expert residency / cache simulator with CPU-computed misses, adaptive tier, PCIe budget,
  Strata trace reader, synthetic routing fitted to Strata's measured hit rates, prefill estimate. Test:
  `tests/test_expert_cache.py` (CPU). Scenarios: `scripts/sim_expert_cache.py` → `data/measurements/expert_cache_sim.json`.
- `docs/benchmark_protocol.md`: the benchmark rules we adopt from `docs/BENCHMARK_PROTOCOL.md`.

## 1. What Strata is and how its engine works

A C++/CUDA (also HIP, SYCL, Metal) engine plus app/server that runs **Qwen3.8-Flash-Next** (48 layers × 512 routed
experts, top-10, n_embd 2560, expert f = 640, i.e. 24,576 experts ≈ 121B routed params; GDN + "QSA" sparse attention;
hyper-connections; a 28.8 GB n-gram/PLE table) and **DeepSeek V4.1-Flash** on 12–32 GB consumer GPUs, plus
Qwen3.6-35B-A3B on a separate engine path (`src/qwen35/q36_engine.cu`). It reuses ggml kernels for i-quants.

Decode (`docs/HOW_IT_WORKS.md`, `docs/DETAILS.md` "How it works"):
- **VRAM:** mixers, routers, shared experts, head, MTP layer, the hot part of KV, and an **expert cache** filling the
  rest of VRAM (~700 experts per GB at 2–3 bits). Initial content from a shipped ranking (`data/expert-profile.bin`),
  then an **adaptive tier** swaps hot misses in (decay 0.97/window, `--adapt-swaps`, lag 2, async on sm_86).
- **RAM:** every expert, pinned. **Misses are computed by the CPU in place** (AVX2/AVX-512 pool, 84–100% of RAM BW
  at 1 token), concurrently with the GPU's cached experts; optionally a share of misses is uploaded over PCIe
  (`--pcie-frac`, auto rule `L/(L+1.85R)`). The layer cannot finish before the CPU part, so every layer with misses
  has a GPU→CPU→GPU round trip.
- **SSD:** the n-gram table, a few rows per token (`--ple-io direct`).
- **Speculation:** MTP drafts up to 3–4 tokens (2.4–3.2 tokens/pass), plus a suffix-lookup drafter chosen per round by
  a cost model.
- **Prefill:** chunks up to 8,192 tokens; the experts a chunk needs are streamed over PCIe in a ring; chunks under
  1,024 tokens share experts with the CPU pool.
- Where a decode window goes (`docs/QUANTS.md`, R9700, UD-Q4_K_XL, 34.3 ms/window, 2.0 tok/window): the bandwidth bound
  is ~12.5 ms; decode runs at **35–40% of bound for every file**. The rest is "per-window latency of the small kernels
  and the draft" (MTP draft alone 5.8 ms). Their layer-split model prices a 3090 layer at ~0.5 ms per window
  (`src/program/generate.cpp` ~L5203). Our calibration below gives 280 µs/layer fixed overhead.
- **Defaults that are not exact:** `STRATA_ROUTE_TAIL_SKIP=7` is **on by default** on CUDA: a non-resident expert
  that every row of a window routes at rank ≥ 7 is skipped (unless ≥ 90% of experts are cached). Strata's default
  speed numbers on small cards therefore include approximate routing (dup 07 #15). `STRATA_ROUTE_PRIOR` was reverted
  (repetition loops, weaker agent results). KVA is approximate and off.

## 2. Measured numbers on 3090 / 3090 Ti-class GPUs vs ours

| Hardware (link, host) | Model / pack | Decode tok/s | Prompt tok/s | Notes | Source |
|---|---|---:|---:|---|---|
| **RTX 3090 Ti**, PCIe 3.0 ×16 (12.4 GB/s), 2× E5-2699 v3, DDR4-2133 | Flash-Next IQ3_S, 7,911 experts in VRAM (32%) | **89–99 warm** (hit 90.6–92.3%), 67 cold (82.4%), **56–80 real agent traffic** (76–85%) | 1,239–1,304 (5K); ~1,900 (13.5K agent prompt) | MTP spec 4, accept 77–85%, `--pcie-frac 0.20` best (0.55 default −11%), `--spec-min-p 0.70` +9% | `bench/results/2026-10-03-community-z840-rtx3090ti/README.md` |
| RTX 3090, **Thunderbolt 3 eGPU (~×4)**, i7-11800H, 64 GB DDR4 | Flash-Next IQ2_XS | **101–112** (short gens), 81 streamed | **188 (1.7K), 560 (6.5K), 618 (27K)** | calibration chose `--pcie-frac 0.00` | `bench/results/2026-10-06-community-rtx3090-egpu-64gb/README.md` |
| same | Flash-Next IQ3_XXS | 60–81 | 128 / 421 / 468 | TTFT 3.6 s short prompt | same |
| RTX 3090, Zen 2 EPYC (AVX2) | Flash-Next **Gyro-S** (trellis TQ, 15,756 cached) | **31.8** prose, 42–45 JSON/code/copy | 1,402 (4K), 1,863 (16K) | llama.cpp `-ncmoe 10`: 16 tok/s; predates Strata's trellis CPU kernels | `docs/GYRO.md:356` |
| RTX 3090 | Gyro-M (11,811 cached) | 27.8–39.4 | 1,363 / 1,910 | | `docs/GYRO.md:357` |
| RTX 3090 | Flash-Next **Q2_0** | **~128 / ~140** (1K / 4K) | ~355 / ~491 | **estimated, not measured** (scaled from a 5070, pre-0.1.13, ±20%) | `docs/DETAILS.md:1373` |
| RTX 3090, 2× Xeon Gold 6226, PCIe 3.0 | Flash-Next IQ4_XS, 262K | 52.6–59.3 | — | ~25% of experts on the CPU; NUMA split +9.7% | `docs/DETAILS.md:1456-1458` |
| RTX 3090 + 5600X | Flash-Next | ×1.07–1.11 with `--adapt-async 1` | +5–7% with `PIN_BY_NEED` | | `docs/DETAILS.md:1393` |
| RTX 5070 12 GB (reference card), Ryzen 5 7600, DDR5-5200 | Q2_0 / IQ2_XS / IQ3_XXS / IQ3_S | 93 / 79 / 62 / 53 @4K; Q2_0 74 @128K | 1,299 / 1,256 / 1,007 / 913 @4K | | `docs/DETAILS.md:43-80` |
| R9700 32 GB, EPYC 7452 | Qwen3.6-35B-A3B UD-Q4_K_XL | **117.8** (llama.cpp 82); batch 8 aggregate 325 (llama 208) | 6,220 (pp4096) | all experts in VRAM | `docs/QWEN36.md:121-190` |
| RTX 3060 12 GB, hybrid | Qwen3.6-35B-A3B UD-Q4_K_XL | 59.7–64 (llama.cpp 41) | — | most experts on the CPU | `docs/MODELS.md:282-285` |

**Ours (3090 Ti, gen3 ×4, SM 1860 MHz locked):** Qwen3.6-35B-A3B llama.cpp Q4_K_M **158.5 / 155.3 / 140.9 / 105.6**
tok/s at 0 / 4k / 32k / 128k, pp512 4,502 (`docs/user_research/measured_moe_3090ti.md`); our fast path on Qwen3.5-4B
int4 + MTP 484 tok/s @4k (`docs/fast_decode_3090ti.md`); plan v3 target for `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps`
≈ 500–600 tok/s with MTP. Strata has **no 3090/3090 Ti Qwen3.6-35B-A3B number**; on the R9700 it reaches 118 tok/s,
below the plan's target and our llama.cpp anchor scaled for bandwidth.

Quality of the Flash-Next packs against **Q8_0** (`docs/QUANTS.md:73-81`, 4,995 positions, top-1 agreement / mean KL /
perplexity, Q8_0 = 4.052): **Q2_0 80.6% / 0.315 / 4.475 (+10.4%)**, IQ3_XXS 84.5% / 0.202 / 4.119, IQ3_S 87.7% / 0.144 /
4.097, UD-IQ4_XS 88.9% / 0.101 / 4.120, **UD-Q4_K_XL 93.1% / 0.056 / 4.068 (+0.4%)**, UD-Q6_K_XL 94.6% / 0.033.

## 3. Techniques

"Applies" is for our 3090 Ti on PCIe gen3 ×4 (3.3 GB/s), 125 GB RAM, i9-12900 (8P + 8E cores, AVX2/VNNI, no AVX-512),
host read **49 GB/s measured** (2026-11-01, torch fp32 sum, 16 threads; DIMM type not readable without sudo).

| # | Technique | What it does | Evidence (Strata) | Applies? | Our action |
|---|---|---|---|---|---|
| 1 | **CPU computes misses in place** | All experts pinned in RAM; GPU computes cached experts while the CPU pool computes the misses of the same layer | eGPU ×4 3090: IQ2_XS 101–112 tok/s with `--pcie-frac 0` (link unused for misses) | **Yes, for decode.** This removes the "×4 kills offload" objection of 07 #11/#12: misses cost host BW (49 GB/s), not PCIe | **Simulator built** (`oops/perf/expert_cache.py`); D4 study input |
| 2 | **Adaptive residency tier** | Per-pair score decays 0.97/window, +1 per use; up to N swaps/window of hot misses vs cold residents, landing 2 windows later, async | z840 hit 82.4% cold → 90.6–92.3% warm; `--adapt-async` ×1.07–1.11; `RAM_ADAPT` +16.5% | Yes, but the swap budget is the ×4 link: 3.3 GB/s × ~10 ms ≈ 14–24 experts per window | In the simulator (`CachePolicy`) |
| 3 | **Measured coverage curve** | Hit rate vs held fraction: 23.6% → 69.2%, 58.8% → 89.8–92.2%, 81.4% → 99.4%; "follows the held count and almost nothing else" | `src/program/generate.cpp` (coverage-curve comment) | Yes (model property) | Synthetic routing fitted to it (rmse ~1.2 pts) |
| 4 | Offline expert ranking profile | Ranking of all 24,576 pairs; `tools/make_profile.py` from `--dump-routing` traces | — | dup 07 #14 | Trace reader `read_strata_trace` |
| 5 | PCIe share of misses | `L/(L+1.85R)` from the CPU's time per miss, kept in 0.10–0.60 | 3090 Ti ×16: 0.20 best, 0.55 costs 11%; eGPU ×4: 0.00 | On ×4: ~0–7% (our optimum s = t_cpu / (t_cpu + t_pcie) ≈ 7%) | `Machine.pcie_split` |
| 6 | Route tail skip (approx) | Skip non-resident rank ≥ 7 experts | +7–55% decode on small cards | dup 07 #15; never in `maxtps` | — |
| 7 | Disjoint expert cache (2 GPUs) | Helper-GPU experts excluded from primary promotion | +15.5% gen on 2× 3080 20 GB | No (single GPU) | — |
| 8 | **EXPDEC** (`docs/EXPERTDEC.md`) | Grouped verify-window experts: stage the group's q8_1 activations in smem in a bank-conflict-free 2-plane layout, R rows per lane, `rb` rows per block so staging amortizes over 35–140 KB; codebooks in smem | Per-entry cost 1.26 → 0.64 µs (2080 Ti); gate/up −11…−23% at T = 1–4; end-to-end +1.1% (experts are ~20% of their window) | **Yes for our fused MoE verify (n = 2–4)**: our union-of-rows MoE runs 1.13–1.42× n = 1; per-row activation re-reads are part of that. Not covered by 08 | Proposal to the `moe_fused.py` owner (P2): activations of all rows once per CTA in smem, per-row cost target ≤ 0.3 µs |
| 9 | Batched DMA (`cudaMemcpyBatchAsync`) | One submission for a group's expert uploads | Submission −83%, transfer −1.3%, no tok/s gain | No (CUDA 13.0+, our driver 530 / cu126; no gain) | — |
| 10 | Exchange buffer rotation | The evicted expert's host staging buffer becomes the resident slot: no host memcpy per swap | +8.1% (RTX PRO 6000), +14–16% (5090), +5.2% (3060) | Only in a hybrid engine | D4 design note |
| 11 | KV prefetch (streamed KV, prefill) | Next attention layer's KV upload on a side stream | Prefill −4…−5% time at 32–64K; no decode change | No: our KV stays in VRAM | — |
| 12 | KVA (approx late-layer state) | Late layers build only recurrent/KV state during long prompts | +12–28% prompt, decode −11%, agent quality losses at split 24 | Not for `maxtps` | — |
| 13 | **GDN contract** (`docs/GDN_CONTRACT.md`) | Exact tensor/state contract + FP64-oracle harness; numerical tiers (bitwise / reordered FP32 / mixed precision with floors 2e-3 output, 1e-4 state); decline before touching state; pad-column sentinels; head map `vh % HK` (FLA groups the other way) | Harness catches wrong readings as parity failures | **Yes (test discipline)** for our GDN step/prefill kernels and any GGUF-derived weights | Adopt the 3 tiers + sentinel pad check in our GDN tests (P2); check head mapping when importing GGUF Flash-Next/Qwen3.6 weights |
| 14 | **MMVQ interleave table** (`docs/MMVQ_IL_TABLE.md`) | Rows per warp for 2–8-token mat-vec by (type, ncols, row class); per-arch tables; emit rule: a cell is non-default only if ≥ 3% faster, shapes in a class that disagree → default, bit-exact variants only | Q5_K head @5 tokens 899 → 491 µs (sm_120) | Partly: our `fast_gemv.json` tuning already does per-shape search (dup 07 #4); the **≥ 3% + class-agreement emit rule** is new | Proposal for `scripts/tune_fast_gemv.py` owner: adopt the emit rule to avoid noise-chosen configs (P2) |
| 15 | QSA_ROWS | Verify rows' queries kept in registers; 6 + 3 shuffles instead of 20 per block | Per-row cost 18 → 6 µs (2080 Ti); +3.2% e2e | Lesson for our `attn_step` T = 2–4 (per-row slope); QSA itself is Flash-Next-only | Note for the `step.py` owner (P3) |
| 16 | Prefill head alias | Lend LM-head VRAM to prefill buffers, reload head before first token | 8 GB card: chunk 768 → 2,048, prefill 387 → 667 tok/s | Small: we have headroom at 35B-A3B int4 | P3 |
| 17 | **Prompt-cache tail + message-boundary checkpoints** | Save a state at the previous turn boundary (prefix ≥ 8K, tail ≤ 1K) and near the prompt tail; hybrids cannot truncate GDN state, so reuse needs checkpoints | First edited-turn time −33% (combined with chunk change); hot decode unchanged | **Yes for Phase C (`ma`/`m4`)** agent serving on GDN hybrids | Runtime design input for Phase C (P1) |
| 18 | Logit bias | Dense bias vector, applied in verify; draft unbiased | Functional | API feature | Later |
| 19 | Batch slots | B conversations share dense/expert reads per window | Qwen3.6 R9700: 84 → 325 tok/s aggregate at B = 8 (llama 208) | Yes, Phase C evidence | Phase C target cross-check |
| 20 | **Suffix drafter + draft policy** | Trigram index (4 ways), longest backward match ≥ 3; lookup window chosen when expected tokens/ms beats MTP by 5%; `--lookup-chain` continues after the MTP draft | Code edits +6–11%, other text unchanged | **Yes**, model-agnostic, CPU-only | **Integrated** `oops/spec/ngram.py`; measured on our agent replay (below) |
| 21 | Draft vocab subsets | — | — | dup 07 #2 | — |
| 22 | `--spec-min-p` (draft confidence cut) | Stop extending a draft when the draft head's probability < p | 0.50 → 0.70: +9% on the 3090 Ti z840 | Yes: a cheap addition to our adaptive MTP-k (07 #1) | Proposal for the spec-stack owner (P1) |
| 23 | **Quant formats** | Q2_0 (ISTA-DASLab GSQ-RCO, ~2.25 bpw), IQ2/IQ3 i-quants, Gyro trellis TQ (Hadamard-rotated, ~1.5–2 bpw), NVFP4 | Quality table in §2; Gyro-S 31.8 tok/s on a 3090 (slow decode) | Q2_0/IQ2 **fail `maxtps`** (top-1 80–85% vs Q8_0). Gyro trellis = our "trellis decoder ≤ 10 ops/weight" research item, but its decode is slow. NVFP4: no FP4 on sm_86 | Use as capacity-tier data only |
| 24 | **Benchmark protocol** | Frozen fixtures with hashes, engine-timed rates, no pooling, report failures, warm-up excluded, seeds fixed | — | Yes | `docs/benchmark_protocol.md` |
| 25 | sm_86 bitwise defaults | Set of bit-exact speed switches on for RTX 30 | Identity gate passes | Informational | — |
| 26 | Prefill with streamed experts | 8K chunks, PCIe ring, CPU share below 1K tokens, idle-GPU help | eGPU ×4: 188–618 tok/s vs ×16 1,300–1,900 | **×4 is the prefill bottleneck** for any base that does not fit | Simulator `prefill_tok_s` |
| 27 | Window cost model | `layers × layer_ms + 190 ms × missed mass`, per-stage link scaling | Fits 5080 + 3090 sweeps | Yes as a sanity check | Our simulator replaces it with a per-layer max(GPU, CPU + sync) model |

## 4. Offline n-gram (suffix) drafting on our agent replay

`scripts/eval_ngram_replay.py --turns 120` (OpenHands SWE-Gym sessions, the same workload as `replay_bench.py`, Qwen3.5
tokenizer, reference turns teacher-forced, max_k 5, min_match 3; `data/measurements/ngram_replay.json`):

- 11,356 generated tokens, 6,650 rounds: **1.71 tokens per round with lookup only** (no MTP); a proposal exists in
  29% of rounds; 50% of proposed tokens are accepted. Per turn p10 / p50 / p90: 1.35 / 2.10 / 5.14 tokens per round.
- Accept per proposed token by match length: 3–5 tokens **0.35**, 6–11 **0.59**, 12–23 **0.79**, ≥ 24 **0.75**.
  Strata's priors (0.75 / 0.88 / 0.93 / 0.96, a per-token continuation rate) are optimistic for short matches on
  this workload; the policy's decayed counts correct them online, but our seeds should start lower.
- Reading: our MTP-1 already gives ~1.9 tokens per round. Lookup pays where the match is ≥ 12 tokens (≈ 8% of rounds,
  ~3.8 of 5 accepted): file edits, quoted tool output. Expected gain on agent sessions is of the order Strata reports
  (+6–11% on code edits), larger for copy-heavy turns, ~0 on prose. Wire it into the fast path's adaptive-k loop
  (owner of `oops/model/fast.py`): `DraftPolicy.choose(t_mtp, len(lookup), match)` per round, `observe()` after.

## 5. Flash-Next vs Qwen3.6-35B-A3B vs Qwen3.8-27B on our box (simulator)

Model (`oops/perf/expert_cache.py`): per verify window of T = 4 rows, per layer
`t = t_dense + t_fixed + max(t_hit_GPU, t_miss_CPU/PCIe + t_sync·[miss])`; adaptive tier with the PCIe swap budget;
synthetic routing fitted to Strata's coverage anchors (§3 #3).

**Calibration (Strata engine):** fitted per-layer fixed overhead **280 µs** on the z840 3090 Ti run (IQ3_S, 7,911
slots, warm): simulated 93.6 tok/s at 90.3% hit (measured 89–99 at 90.6–92.3%); the agent-routing preset gives 67.0 tok/s
at 81.8% (measured 56–80 at 76–85%). **Cross-check, not fitted:** the ×4 Thunderbolt 3090, IQ2_XS: simulated 106.6 tok/s
warm / 80.4 agent vs measured **101–112 / 81 streamed**. The model reproduces both rigs within ~5%.

Predictions for our box (host 49 GB/s, PCIe 3.3 GB/s; `scripts/sim_expert_cache.py`). "Strata engine": Q8 dense,
280 µs/layer. "Lean": our int4 dense path, 12 µs router/top-k/combine (measured), **t_sync = 35 µs estimated** (see
below); an upper bound, not a validated number.

| Model / pack | VRAM experts (held) | Hit agent / warm | Strata engine tok/s (agent / warm) | Lean engine tok/s (agent / warm) | Quality vs Q8_0 |
|---|---:|---|---:|---:|---|
| Flash-Next Q2_0 | 12,432–13,950 (51–57%) | 91–94% / 96–98% | **89 / 112** | 269 / 381 | top-1 80.6%, ppl +10.4% |
| Flash-Next IQ2_XS | 11,907–13,361 | 90–93% / 96–97% | 86 / 111 | 253 / 369 | between Q2_0 and IQ3_XXS |
| Flash-Next IQ3_S | 8,448–9,479 (34–39%) | 83–86% / 91–93% | 67 / 94 | 143 / 253 | 87.7%, +1.1% |
| Flash-Next UD-Q4_K_XL | 5,490–6,160 (22–25%) | 73–75% / 85–87% | **43 / 67** | **68 / 127** | 93.1%, +0.4% |
| Qwen3.6-35B-A3B int4 (all resident) | all | 100% | — (Strata R9700: 118) | **514** (plan: 500–600) | the `maxtps` base |
| Qwen3.8-27B dense int4 | — | — | — | **146** (recipe: 147 on a 5070 Ti) | dense base |

Sensitivity (lean, Q2_0, agent): PCIe ×16 gen4 instead of ×4 → +11% (269 → 299); host 70 GB/s → +11%;
**t_sync 100 µs → −23% (208)**; no MTP → 153. **Prefill** (upper bound, chunk 8,192, experts streamed over the link,
GPU at 50 TFLOPS): Q2_0 on ×4 **334 / 1,051 / 2,101 tok/s** at 1K / 4K / ≥ 16K tokens (×16 gen4: 2,508 / 4,069);
IQ3_S on ×4 141 / 483 / 967. Measured on the ×4 eGPU (IQ2_XS): 188 / 560 / 618, so the real ×4 penalty is worse than
the bound. Qwen3.6-35B-A3B prefill needs no link: llama.cpp pp512 4,502 measured.

The one unmeasured parameter that decides the lean column is the per-layer GPU→CPU→GPU round trip. A short check on
GPU 1 (torch, 4×2560 fp16 D2H + host op + H2D + next kernel, under `gpu_lock`) gives **32.1 µs per round trip (33.8 µs with a host op), against 6.1 µs for a GPU-only launch-bound step** (median
of 5×1,000; this includes torch/Python launch overhead, so a C++ pinned-flag path should be lower). The 35 µs
assumption in the lean column is therefore realistic, not optimistic, for the sync itself. Still unvalidated: the
CPU expert kernels at 85% of 49 GB/s on the i9-12900, and the GPU staying busy between layer segments.

## 6. Answer: is Flash-Next (or a Q2_0 / IQ2 / Gyro pack) a better first product than Qwen3.6-35B-A3B or Qwen3.8-27B?

**No.** Keep `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps` as the first product. Reasons, with numbers:

1. **Speed.** With Strata's engine, Flash-Next on our box decodes at **~89–112 tok/s (Q2_0)** and **~43–67 tok/s
   (UD-Q4_K_XL)** in the calibrated simulation; the closest measured rigs agree (3090 Ti ×16 IQ3_S 56–99, ×4 3090
   IQ2_XS 81–112). Gyro-S is slower still (31.8–45 on a 3090). Qwen3.6-35B-A3B already does 155 tok/s in stock
   llama.cpp on this card and is simulated at ~514 with our kernels + MTP: **3–6× faster** than Flash-Next at the same
   time-to-ship. Even an optimistic lean hybrid engine of ours (unbuilt, t_sync assumed) reaches 269 tok/s at Q2_0 and
   68–127 at 4 bits.
2. **Quality gate.** `maxtps` means ≥ base on every category. Strata's recommended low-bit packs are far from their own
   Q8_0: Q2_0 top-1 80.6%, perplexity +10.4%; IQ2_XS/IQ3_XXS ~84–85%. Only ≥ UD-Q4_K_XL (93.1%, +0.4%) is a
   plausible `maxtps` candidate, and that is the slowest row (43–68 tok/s agent). Low-bit Flash-Next is a capacity
   tier (`…-60tps` / `…-100tps`), not `maxtps`.
3. **The ×4 link.** It is *not* the decode bottleneck (misses run on the CPU; ×16 would add ~11%), so the old "no
   offload on ×4" rule was too strict for decode. But it caps the adaptive tier (14–24 swaps per window) and makes
   **prefill 3–8× slower** than on ×16: ~0.3–1.1k tok/s for 1–4K agent tool outputs (measured ×4 rig: 188–560),
   against ~4.5k for 35B-A3B. Agent workloads (Phase C) are prefill-heavy, so this hurts exactly where `ma` lives.
4. **Host dependence.** A Flash-Next product's speed is set by the host CPU/RAM (49 GB/s here; ±11% per ±20 GB/s)
   and the per-layer sync, not only by the 3090 Ti. That conflicts with "same name = same hardware" unless the host
   is part of the spec.
5. **Qwen3.8-27B** (dense, ~14 GB int4, ~146 tok/s simulated with MTP, no host or link dependence) is the simpler
   capacity tier; it stays the second product. Flash-Next stays in D4 as a research track, now with numbers: it is
   worth building a hybrid engine only if a measured per-layer round trip is ≤ ~40 µs and the lean engine reaches
   ≥ 150 tok/s at ≥ IQ3_S. Its 51B n-gram tables remain the evidence for D1 (Engram tables in RAM).

## 7. Follow-ups (owners in parentheses)
- P1: `spec-min-p` confidence cut and `DraftPolicy` lookup rounds in the adaptive MTP-k loop (fast-path owner).
- P1: Phase C runtime: message-boundary and near-tail state checkpoints for GDN hybrids.
- P2: EXPDEC-style smem activation staging for n = 2–4 verify in the fused MoE kernel (`moe_fused.py` owner).
- P2: GDN test tiers + pad sentinels; `≥ 3%` emit rule for GEMV tuning tables.
- D4 (only if pursued): record a real Flash-Next routing trace (`--dump-routing` format is readable by
  `read_strata_trace`), measure the per-layer round trip in C++/CUDA (not torch), re-run `scripts/sim_expert_cache.py`.
