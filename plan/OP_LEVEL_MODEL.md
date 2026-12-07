# Op-level co-design: how a decoder turns bytes and FLOPs into capability, and how to fill the 3090 Ti (2026-11-17)

Code: `scripts/hwopt/opmodel.py` (`calibrate`, `search --stack mega|current`, `explain`). Results: `data/hwopt/opmodel/`.
Earlier layers of the same question: `plan/ARCH_SEARCH.md` (v1 shapes, v2 rows), `plan/QUALITY_MODEL_V2.md` (predictor).

## 1. What the literature says a decoder's operations buy

| operation-level quantity | what it buys | evidence |
|---|---|---|
| unique weight parameters | **knowledge**: ~2 bits per parameter once each fact was seen ~1000×, unchanged by int8 | [Allen-Zhu & Li, Physics of LMs 3.3](https://arxiv.org/abs/2404.05405) |
| FFN weights in particular | key→value memories; lower layers shallow patterns, upper layers semantic | [Geva et al. 2021](https://arxiv.org/abs/2012.14913) |
| serial depth (dependent nonlinear blocks per token) | **multi-step reasoning**; a 4-layer model with width 1920 fails grade-school math that deeper models solve | [Physics of LMs 2.1](https://arxiv.org/abs/2407.20311), [MobileLLM](https://arxiv.org/abs/2402.14905) (deep-thin wins below 1B) |
| depth beyond ~log₃(width) | diminishing efficiency vs width | [Levine et al. 2020](https://arxiv.org/abs/2006.12467) |
| constant depth without extra steps | bounded to TC⁰; extra serial steps (CoT, loops, log-depth) add power | [Merrill & Sabharwal](https://arxiv.org/abs/2310.07923), [log-depth transformers](https://arxiv.org/abs/2503.03961) |
| re-using the same weights for more steps (loops) | reasoning ≈ a model as deep as layers × loops (synthetic tasks); real LMs: 4 loops ≈ 2–3× params, knowledge storage unchanged | [Saunshi et al. 2025](https://arxiv.org/abs/2502.17416), [Ouro](https://arxiv.org/abs/2510.25741) |
| loops without serial latency | loop l of token t with loop l+1 of token t−1 in one pass; keeps most of the gain | [PLT](https://arxiv.org/abs/2510.24824) |
| parallel streams through the same weights | ≈ params × (1 + k ln P), k = 0.33 (text) … 0.39 (code); reasoning gains most | [ParScale](https://arxiv.org/abs/2505.10475) |
| recurrent state size (linear attention / GDN) | exact recall over the context ∝ state size; hybrids with some full attention recover recall (3:1–6:1) | [Based / Arora et al.](https://arxiv.org/abs/2402.18668), [hybrid analysis](https://arxiv.org/abs/2507.06457) |
| width | features per dimension via superposition; sparse features pack many-per-dimension | [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/) |
| training tokens | loss = E + A/N^α + B/D^β (α ≈ 0.34, β ≈ 0.28; refit 0.35/0.37) | [Chinchilla](https://arxiv.org/abs/2203.15556), [Epoch replication](https://arxiv.org/abs/2404.10102) |
| hardware at batch 1 | decode is memory-bound; launch bubbles cost 30–50 % until fused into a persistent megakernel | [Hazy Research, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) |

## 2. The intelligence production model (IPM)

Two latent skills (as in Sloth / our IRT head), each expressed as equivalent parameters relative to Qwen3.5-4B:
- **Knowledge** = log₁₀(unique params) + log₁₀(loop × stream multipliers on knowledge: 1 + 0.32 ln K, 1 + 0.33 ln P).
  No depth term: storage depends on parameters, not shape.
- **Reasoning** = log₁₀(unique params) + log₁₀(depth at fixed params) + log₁₀(loops: 1 + 0.97 ln K, ≤4 trained) +
  log₁₀(streams: 1 + 0.39 ln P). Depth: halving d/L at fixed params ≈ 2.69× params (our archdb exchange rate, CI 1.3–4.5),
  capped at d/L = 32 (beyond the data and MobileLLM's deep-thin optimum).
- Score = 43.4 (M24 for Qwen3.5-4B) + Σ_targets weight × points-per-decade × Δskill, with the predictor's own slopes on
  the Qwen3.5 family (knowledge 22.3, reasoning 15.5, IFEval 17.5 points per decade). int4 weights −1.2 % (our gates).
- Not modelled: training data quality, tokens beyond the Qwen recipe, long-context recall (constraint instead: at least
  one full-attention layer per 6).

## 3. The hardware model at operation level

A decode cycle is a chain of dependent stages (per layer: mixer, FFN; then LM head; then k drafts). In a warp-specialised
persistent kernel each stage overlaps its three resources: producer warps stream int8 weight tiles DRAM → shared memory
(cp.async ring), MMA warps run `mma.sync m16n8k16` against R activation rows held in registers, and CUDA-core warps do the
dequantisation, GDN state updates, softmax and norms. Stage time = max(DRAM, tensor, CUDA, t_min).

| resource | rate | per SM per clock |
|---|---|---|
| DRAM | 930 GB/s sustained | 5.95 B |
| tensor (fp16 mma, fp32 acc) | 141 TFLOP/s, 74 % achieved | 1024 FLOP |
| CUDA cores fp32 | 40 TFLOP/s | 256 FLOP |
| on-chip storage | registers 21.5 MB + shared 8.4 MB (+ 6 MB L2 cache) | 256 KB + 100 KB |

Balance condition: the weight stream and the tensor cores finish together when rows per weight pass
R* = 0.74 · 141 T / (2 · 0.92 · 930 G) ≈ **61 rows for int8 weights, 30 for int4**. Rows come from MTP drafts (k+1), parallel
streams (P) and cross-loop-parallel loops (K): R = (k+1)·P·K. CUDA cores are the third resource: they carry dequant
(once per weight, not per row), the GDN recurrence (8·n_v·128² FLOP per row per layer) and softmax; the search can raise
their share through the GDN state size and stream count. GDN states that fit on-chip (≤ 60 % of 29.9 MB) stop costing DRAM.

Calibration (`current` stack = our kernels today, fitted DRAM efficiency 0.89, per-stage floor 19.5 µs): 0.8B +0.4 %,
2B −5.5 %, 4B +3.9 %, 4B MTP-3 +2.4 % vs measured steps. `mega` stack = PTX-level megakernel: 2 µs per dependent stage,
92 % DRAM efficiency (Hazy reports 78 % on H100; our decode reaches 85–92 % of DRAM SOL already).

## 4. From model to kernels (PTX level)

The design that fills the card is a single persistent kernel per decode cycle:
1. 84 CTAs, one per SM, warp-specialised: 1 producer warp (cp.async 128-B lines, 4–6-stage shared-memory ring of int8
   weight tiles), 4–8 MMA warps (ldmatrix + dequant in registers + mma.sync over R rows; R = 64 → 4 m16 tiles),
   2–4 CUDA-core warps (GDN state update from shared memory, softmax, norms).
2. Grid barrier between dependent stages (~2 µs); next stage's weight prefetch starts before the barrier (weights do not
   depend on activations), so DRAM never idles.
3. Rows layout: [drafts × streams × loop stages] stacked into the M dimension of every weight GEMM; LM head on the
   aggregated k+1 rows.
This is the kernel the model's `mega` stack assumes; building it is the implementation step after the design is chosen.

## 5. Results (2026-11-17, 15-min searches, ~420–470k designs each)

First run let int4 win everywhere (R = 32, the int4 balance point) because int4 only cost −1.2 %. Physics of LMs 3.3:
int4 storage drops to 0.7 bits/param (int8 keeps 2) → added as 0.35× knowledge params, 0.59× reasoning params. Rerun:
int8 wins, R = 64 (int8 balance point 61).

| target speed | stack | pred. quality | params | shape | rows (k+1·P·K) | DRAM | tensor (of 141 T peak) | CUDA |
|---|---|---|---|---|---|---|---|---|
| 194 tok/s (today plain) | mega | 63.4 | 9.6 B | d 2304, 96 L, attn 1/6 (4q/1kv×128), GDN 4 heads, FFN 6×, vocab 64k untied, int8 | 4·4·4 = 64 | 88 % | 67 % | 3 % |
| 393 tok/s (today MTP-3) | mega | 57.4 | 4.5 B | d 1664, 84 L, same pattern | 64 | 89 % | 64 % | 3 % |
| 393 tok/s | current kernels | 56.9 | 5.0 B | d 1536, 94 L | 8·2·4 = 64 | 87 % | 57 % | 5 % |
| 600 tok/s | mega | 53.8 | 2.8 B | d 1280, 88 L | 64 | 89 % | 62 % | 4 % |
| 800 tok/s | mega | 51.2 | 2.0 B | d 1408, 52 L | 64 | 89 % | 58 % | 3 % |

Today's Qwen3.5-4B: 393 tok/s (MTP-3), quality 43.4, DRAM 89 %, tensor 4 %, CUDA 2 %.

Reading: DRAM and tensor cores run together at ~88–90 % of what each can achieve (tensor 64 % of peak = 87 % of the 74 %
achievable). The gap to 100 % is stage mix: attention stages are KV-bound, FFN stages tensor-bound, LM head and drafts run
at few rows. CUDA cores stay at 3–5 %: no operation in the IPM earns capability on them, and cheaper weight formats that
they could decompress lose more knowledge than they save bandwidth (int4 → 0.7 bit/param). All quality numbers are
literature priors on top of the predictor; nothing here is trained.

## 6. "100 % on everything" (2026-11-17, v3: MoE, product-key memory layers, draft trees, measured power + issue limits)

Measured on the idle 3090 Ti at 1860 MHz (`scripts/hwopt/concurrency_bench.py` → `data/hwopt/concurrency.json`,
`data/hwopt/rows_power.json`):
- one weight pass × 1 row: 915 GB/s, 253 W; × 128 rows: 852 GB/s **and** 109 TFLOP/s (77 % of mma peak) at 385 W;
  × 256 rows: compute-bound, 103 TFLOP/s.
- alone: GEMM 130 TFLOP/s at 403 W (peaks 460 W, at the limit); FP32 FMA burn 39 TFLOP/s at 194 W; 1 GiB copy 903 GB/s at 211 W.
- separate kernels on separate streams do not add up (they split SMs): T+C+M gave 94 TFLOP/s + 5.8 TFLOP/s + 185 GB/s.
  Co-use needs one warp-specialised kernel.
- all three at full ≈ 730 W of demand against the 450 W board limit → impossible; FP32 at full rate also needs every issue slot.

Model additions: power = 38 + 0.234·GB/s + 2.8·TFLOP/s − 0.79·min(DRAM part, tensor part) + 4.0·FP32 TFLOP/s, clock scaled
down when > 450 W; issue slots (3 per mma, 1 per FFMA warp-instruction, 90 % of 4/clk/SM); MoE with expert union over the R
rows; product-key memory layers (knowledge at MoE efficiency, no bandwidth); draft trees (per-level acceptance
1 − 0.29^(b^0.35), ~4–5 tokens/round at 15–29 nodes, EAGLE-2 range).

Results (`scripts/hwopt/opmodel_report.py`, `data/hwopt/opmodel/report_{mega,current}.json`):

| constraint (megakernel stack) | 393 tok/s: best quality | utilisation DRAM / tensor / CUDA | power |
|---|---|---|---|
| none (quality only) | **61.3** | 92 % / 62 % / 3 % | 332 W |
| DRAM ≥ 90 % of 0.95, tensor ≥ 90 % of 0.77 | 60.4 | 91 % / 70 % / 3 % | 361 W |
| all three ≥ 50 % of achievable | 53.3 (at 678 tok/s) | 51 % / 73 % / 41 % | 414 W |
| all three ≥ 70 % | 38.1 (at 3,949 tok/s) | 69 % / 73 % / 51 % | 438 W |
| all three ≥ 90 % | none exists | – | – |

Conclusion: DRAM + tensor can both run near their achievable ceilings (≈ 92 % and ≈ 70 % of peak = 90 % of the 77 %
measured) for a ~1 point quality cost. Adding the CUDA cores costs 8–23 points: the only work they can do (recurrent state,
softmax, routing, dequant) earns little capability per watt compared with tensor work, and the 450 W cap means every
CUDA-core watt slows the tensor cores. Quality-optimal designs: int8, 64–128 rows per pass (4 streams × 4–8 loops × 4 drafts),
1 full attention per 6 layers, tiny GDN state, and from 393 tok/s up MoE (8 experts) + 1–4 product-key memory layers
(16–19 B total params, 2–4 B active). All capability numbers are literature priors on the predictor.

## 7. Measured on the card (2026-11-17): the op-best shape, random weights, today's kernels

`scripts/hwopt/make_random_arch.py` → `models/hwopt/rand_opbest` (random_init variant: no checkpoint needed);
captures `data/gpuviz/hw_rand_opbest{,_mma}`; comparison `data/hwopt/opmodel/opbest_measured.json`; fixes
`data/hwopt/opmodel/fixes.json`; shown in the Decode Scope artifact. Streams, loops and the memory layer are not in the
runner, so both sides use the base shape (96 × 2944, attention every 6, 8q/1kv × 128, GDN 4 heads, FFN 4352, vocab 64k).

| | predicted (today's kernels) | measured | after GEMV fix |
|---|---|---|---|
| plain decode | 6.56 ms | 6.79 ms (−3.4 %) | 6.79 ms |
| MTP-3 cycle | 7.50 ms | 15.16 ms | 8.80 ms (−15 %) |

The 2× miss at MTP-3 was a runtime gap, not a model gap: the 4-row GEMVs had no tuned config for the new shapes and
d = 2944 is not a multiple of the 512-element tensor-core tile, so they ran on CUDA cores at 330 GB/s. Hand-set
tensor-core configs (`OOPS_GEMV_EXTRA`, tile widths dividing K) fixed it. Remaining −15 %: small GDN layers (32-CTA
recurrence, under-filled projections), attention prologue at 32 query rows, under-split down projection; the model
over-estimates drafts. Ranked list in the artifact and `fixes.json`.

## 8. Fixes measured, model corrected (2026-11-17 evening, idle 3090 Ti, `logs/hwopt/fixes.log`)

| change | measured effect (op-best shape) | kept |
|---|---|---|
| tensor-core GEMV default for 3–128 rows, tile width dividing K, tuner covers MTP-3 keys | MTP-3 cycle 15.16 → 8.41 ms | yes (`gemv.py` wa3, `fast.py` tune) |
| attention row chunks for 1–2 kv heads at G·T ≥ 32 | attention 372 → 217 µs per cycle | yes (OOPS_ATTN_SMALLKV) |
| GDN replay narrower value blocks for few heads | **worse**: 499 → 721 µs (plain) | reverted (block 16) |
| best combination | plain 6.79 ms, MTP-3 **8.28 ms** (first run 15.16) | |

Row-batched weight pass, full op-best stack (385 int8 GEMMs, 4.52 GB): R = 1 / 4 / 8 / 16 / 32 / 64 / 128 rows →
5.63 / 6.42 / 6.61 / 6.79 / 9.44 / 11.86 / 19.08 ms (best of gemv, new `rows_gemm`, new W8A8 kernel). Rows are nearly
free up to 16, not up to 64: our int8 row GEMMs reach ~45 % of mma peak (49 TFLOP/s at 64 rows; cuBLAS fp16 reached
77 % on one large matrix). Product-key memory layer (12.3 GB table): 160 / 167 / 273 µs at 4 / 16 / 64 rows (model had ≈ 0).

Model corrections (`opmodel.py`): per-kernel latency floor inside each stage (byte-share split; 7.25 µs fitted), today's
stack tensor efficiency 0.45 with 0.5 memory/compute overlap, measured memory-layer cost, draft bytes from captures.
Fit: 0.8B +4.0 %, 2B +1.9 %, 4B +5.8 %, 4B MTP-3 −3.4 %, op-best plain +1.6 %, op-best MTP-3 −9.4 %; row passes R = 1…128
within −19…+10 %. The `mega` stack (2 µs/stage, 95 % DRAM, 77 % mma) stays hypothetical: no megakernel was built.

## 9. Search on the corrected model and what the remaining kernel work is worth (2026-11-17)

Best predicted quality at each speed; "today" = measured-calibrated current kernels, the others add one fix at a time
(`--stack rows75|fused|mega`, 10–15-min searches, `data/hwopt/opmodel/report_*.json`):

| kernels | 194 tok/s | 393 tok/s | 800 tok/s | design at 393 tok/s |
|---|---|---|---|---|
| today (measured model) | 62.4 | **58.8** | 54.7 | d 1920, 62 L, attn 1/6, 2 memory layers, 32 rows (2 streams × 4 loops × 4) |
| + row GEMM at 75 % of mma peak | 64.1 | 60.3 | 55.8 | same shape, 64 rows |
| + one fused kernel per stage (no per-kernel floors) | 64.1 | 60.8 | 57.4 | d 1664, 86 L, 32 rows |
| megakernel (both, 95 % DRAM) | 65.2 | 61.3 | 58.5 | d 2944, 96 L, 64 rows |

Today's Qwen3.5-4B: 393 tok/s, 43.4. The remaining kernel work is worth ≤ 2.5 predicted points at 393 tok/s; fusion is
worth slightly more than the faster row GEMM. The ≈ 15-point gap between today's model and every row above rests on the
literature priors (parallel streams, loops, memory layers, depth at d/L ≥ 32) — the next real uncertainty is the
capability side, not the runtime.

## 10. K-major row GEMM (2026-11-17)
`oops/kernels/rows_gemm.py: rows_gemm_kn` (weights repacked [K, N]; fp16 or int8 activations), tuned per shape
(`scripts/hwopt/rows_gemm_kn_tune.py` -> `data/hwopt/rows_gemm_kn_tune_3090ti.json`). Single-kernel microbench gains
(8704x2944: 32 rows 50.6 -> 36.9 µs; 128 rows int8 105 -> 63 µs) mostly vanish in the full 385-GEMM stack pass:

| rows | old rows_gemm | kn (fp16, lossless) | kn8 (W8A8, lossy) | DRAM/tensor ideal |
|---|---|---|---|---|
| 16 | 6.80 ms | 7.57 | 8.16 | 5.38 |
| 32 | 9.55 | **8.58** | 9.22 | 5.38 |
| 64 | 11.83 | 12.18 | **11.60** | 5.33 |
| 128 | 21.18 | 21.04 | **16.95** | 10.67 |

Gap to ideal is per-kernel tails / launch boundaries across 385 small GEMMs, not the tile loop. Next lever = one
persistent (stream-K) kernel per layer stage, i.e. the "fused" stack in §9 (+2 q). Not built.

## 11. Fused persistent weight pass (2026-11-18, in progress)
`oops/kernels/fused_pass.py`: one launch for all 385 weight GEMMs of the op-best decoder (mixer in/out, FFN gate-up/down,
LM head), dataflow between GEMMs (per-tile ready flags, no grid barriers), fused epilogues (scale, folded RMSNorm,
SiLU-gate, residual + sum of squares), L2 prefetch of the next task's weights before waiting, atomic task queue.
Correct vs torch reference (rel err ~1e-3, 1-100 rows). Bugs found on the way (each cost a measured slowdown or wrong
result): runtime META sizes need `tl.multiple_of` + N padded to 16 or Triton emits byte loads and no cp.async pipeline;
the last-split read of the fp32 accumulator must be an atomic exchange (a `.cg` load returned stale rows at >1 CTA/SM);
static round-robin tasks deadlock when not every CTA is resident -> atomic queue. Timing waits for an idle 3090 Ti
(`scripts/queues/fused_pass_when_idle.sh` -> `logs/fused_pass_bench.log`, `data/hwopt/fused_pass.json`; also logs SM/mem
clock, temperature, throttle reasons). Not yet in: mixer cores (GDN / attention) as CUDA-core tasks in the same kernel.

### 11b. Measured on the idle 3090 Ti (2026-11-18 04:37, 1860 MHz, 61-74 °C, no throttle flags)
Whole op-best weight pass (385 GEMMs, 4.52 GB), ms:

| rows | fused, no waits (ceiling) | fused, dataflow (best cfg) | fused, weights preloaded | unfused 385 kernels (kn) | gemv path | DRAM ideal |
|---|---|---|---|---|---|---|
| 1 | **5.29** (856 GB/s) | 9.56 | 8.61 | 6.94 | 5.63 | 4.86 |
| 16 | 6.50 | 11.67 | 11.93 | 7.57 | 7.19 | 4.86 |
| 32 | 10.71 | 13.60 | 15.97 | **8.60** | 11.54 | 4.86 |
| 64 | 17.69 | 19.80 | 32.18 | **12.21** | 22.2 | 5.33 |

Per-hop latency, chain of 385 tiny dependent GEMMs: CUDA-graph kernels 3.2-3.4 µs/hop (2 kernels each); fused dataflow
4.4-9.0 µs/hop (~6-8 serial L2 round trips: poll, fence, input load, partial atomics, split counter, read-back, flag).
**Conclusion: on this card, in-kernel dataflow between dependent GEMMs is slower than CUDA-graph kernel boundaries; the
op model's "fused" stack (+2 q) is not realisable this way.** At 1 row the whole remaining gap is 0.8 ms (5.63 vs 4.86).
At >= 32 rows the gap is the GEMM tile itself (fused with no waits is also slow): tensor and DRAM do not overlap in
Triton's skinny split-K tiles. Known fix: a Marlin-style hand kernel (cp.async multi-stage, mma.sync, weights
pre-shuffled to the mma fragment layout, L2-aware stripe partitioning); needs CUDA C++ (nvcc 13.5 -> cubin, loaded via
the driver API since torch is cu126 and no CUDA-12 nvcc is installed).

## 12. Runtime model v2: kernel-level, validated on unseen architectures (2026-11-19)

Code: `scripts/hwopt/rtmodel.py` (model + op-model stack `v2` = `cycle_v2`), `rt_fit.py` (fits + ablation ladder),
`rt_rows.py` (row-batched passes), `rt_extras.py`, `rt_figure.py` → `data/hwopt/rt/runtime_model_upgrades.png`.
Data: `rt_dataset.py` → `data/hwopt/rt/{kernels,steps}.parquet` from GPU·viz clean captures (aligned fallback when the
builder's program/graph length check fails). Queues `scripts/queues/hwopt_rt_{holdout,cal}.sh`.

Validation set: 24 stratified random designs (`rt_holdout.py`; sizes tiny/small/mid/large × d,dff aligned to 512 or odd;
`models/hwopt/rt`, random_init) captured plain + MTP-3 at 4k, 7 also at 32k → 62 decode steps never used in any fit.
Training: 19 earlier captures (Qwen3.5 0.8/2/4B, pilot variants, op-best) + a 30-design calibration sweep
(`models/hwopt/rtcal`, 6–16 layers, diverse mixers, contexts 2k–32k). Runner limit found: GDN with nv ≥ 48 asserts (clamped to 32).

| level (cumulative) | held-out MAPE | worst | within ±5 % |
|---|---|---|---|
| M0 op-model today (stage roofline, 2 global constants) | 14.2 % | 81 % | 35 % |
| M1 + explicit kernel list | 14.2 % | 82 % | |
| M2 + per-family efficiency & floor (max form) | 10.9 % | 63 % | |
| M3 + latency + bandwidth (t0 + bytes/BW) | 6.2 % | 24 % | 52 % |
| M4 + waves / grid fill + size-dependent floor | 5.5 % | 25 % | 60 % |
| **M5 + mixer models (GDN, attention)** | **3.4 %** | **15 %** | **82 %** |
| M6 + bounded GBDT residual (±30 %) | 3.6 % | 14 % | 74 % |

Where: tiny models (d ≤ 640) 35.6 → 4.4 %, plain decode 18.7 → 4.1 %, MTP-3 9.6 → 2.8 %, 32k 11.3 → 2.3 %.
Kernel families: GEMV 1 row 16 → 6 %, GEMV 3+ rows 14 → 6 %, attention 15 → 4 %, LM head 11 → 2 %, GDN 20 → 15 %
(weakest; the GDN kernel's grid depends on head count in ways the linear model only partly catches).
Calibration sweep: M5 3.6 → 3.4 %, M6 4.4 → 3.6 %; without it the GDN mixer fit (3 configs) generalised worse than
no mixer model. Kernel configs: predicting GEMV configs from the default heuristic is as good as using the tuned
configs that ran (as-run 4.0 % vs 3.4 %). Per-kernel log-error fits were misleading: time-weighted fits and splitting
families by regime (1-row CUDA-core / multi-row CUDA-core / tensor-core GEMV) were required.

Row-batched passes R = 1…128 (8 held-out stacks + op-best, leave-one-stack-out): op-model 20/13/10/10/24/40 % →
shape-aware η(R) (per-GEMM floor + per-MB + per-1k 64×256 tiles at each R) 1.4/1.5/1.5/7.5/14/14 %. A single η(R)
table from one stack fails at R ≥ 64 for small shapes; extrapolating the B ≤ 4 kernel model to R ≥ 16 is off 50–280 %.
Fused what-if: the `fused` stack was 37–44 % optimistic; adding the measured dependency hop (8.6 µs per dependent GEMM)
gives −16…+6 %. MTP acceptance: the p = 0.71 prior is unbiased for greedy but ±14 % per run (max 58 %) over 18 real
runs; T = 1 sampling gives ~1.9 tokens/cycle vs 2.6 — tok/s needs a sampling-temperature input.

Consequence for the 11-17 search: re-scored with v2, the picks at R = 32–48 rows are 23–48 % slower than the op-model
claimed (the 393 tok/s pick → ~280 tok/s); Qwen3.5-4B itself is unchanged (406 vs 410). GDN beyond 8 rows is an
extrapolation (the runner's replay kernel stops at T = 8).
v2 search (10 min, 200k designs, `--stack v2`, after closing three exploits found by a first run: no physical bound in
the R > 8 table, MoE tiles not scaled with experts, no power cap): best predicted quality at ≥194/393/600/800 tok/s
62.0/56.9/55.2/53.7 (11-17 claimed 62.4/58.8/56.4/54.7); winners move to R = 6–12 rows and 128-expert top-1 MoE — the
MoE path in v2 is not calibrated (dense GEMV with expert-union bytes) and one pick uses nv = 64, which the runner cannot run.

### 12b. MoE calibration, runner fix, full v2 search (2026-11-20)
- Runner bug fixed (`oops/model/fast.py`, `fast_moe.py`): the mixer-output buffer was max(attn width, 4096), so GDN with
  nv ≥ 48 (nv·128 > 4096) asserted. Now sized to the widest mixer; nv 48/64 run (validated: 4 held-out designs, 2.0 % error).
- MoE in v2: kernel list of the MoE runner (add+RMSNorm, fp16 router, top-k union, grouped expert GEMVs over union+shared
  slots, combine); per-family NNLS on floor/MB/slots/rows. `FastMoE` gained a random-weight checkpoint
  (`RandomCheckpoint`, variant `random_init`), `make_random_arch.py` writes MoE dirs; sets `rt_moe_sets.py`
  (16 calibration + 10 held-out MoE, 4 + 4 dense nv 48/64; queue `hwopt_rt_moe.sh`).
- Held-out MoE (10 designs, 20 steps): op-model 26.0 % → v2 4.2 % (worst 10 %). All held-out (38 designs, 90 steps):
  15.9 % → 3.5 % (worst 81 → 15 %). Without the 50-design calibration sweep: 6.9 %.
- Routing: real 35B verify (4 rows) touches 18–22 experts vs 30.5 for independent routes → union = k + ρ (independent − k),
  ρ ≈ 0.6 used in the search (random-weight validation designs route independently, ρ = 1).
- MoE beyond 8 rows: `bench_moe_rows.py --shape` (8 int8 shapes, R 1–128) → per-R table, leave-one-shape-out 4–20 %
  (bytes-only 40–48 %).
- Full 15-min v2 search (253k designs, nv ≤ 64 allowed, MoE calibrated): best predicted quality at ≥194/393/600/800 tok/s
  61.4 / 57.0 / 55.0 / 53.5 (11-17 claimed 62.4 / 58.8 / 56.4 / 54.7; those picks really run 155 / 281 / 315 / 609 tok/s).
  ≥393: d 896, 32 L, attn 1/6, 128 experts top-4 (de 1792), 3 loops × MTP-1 = 6 rows; ≥194: dense d 2304, 76 L, FFN 6×,
  4 loops × MTP-5 = 24 rows, 1 memory layer. MoE at 128 experts is inside the calibrated range (E 8–128).

## 12c. Runtime gaps closed (2026-11-21) — details plan/RUNTIME_GAPS.md §8, figure data/hwopt/rt/runtime_gaps.png

- MTP-1 cycles: held-out 39 % -> 5.3 % (B = 2 GEMV family had been fitted on the pre-11-17 slow path); k2-k7 2.6-5 %.
- Loops x streams (grouped harness scripts/hwopt/group_bench.py, folded-head mixers on the runner's kernels): held-out
  frontier designs 11.6 % -> 6.0 % (shared state 6.7, per-loop 5.2) after frontier-region calibration + a step-level
  correction fitted on calibration only. Dense R > 8 remains ~15 % optimistic vs today's unfused row path.
- Acceptance: pooled curve p .92/.57/.45... (greedy); LOMO 13/8/6 % at T 0/0.7/1 vs prior 13/14/18 %.
- MoE routing (35B): drafts rho .59 (4 rows), streams .96 -> union by row source. Memory layer 23 -> 8 %. Host +0.9 %.
- 15-min search rerun (picks_v2_v3.json; shared-KV sensitivity picks_v2_v3shared.json): q unchanged within 0.3 at
  every speed; picks move to K4 loops and MTP-3 + P2 (>=194: d1664 L62 nv64 P2 K4 k3 mem2, R 32); MoE picks E128 top-1/2
  K3-4 k1. Loop-KV choice (shared vs per-loop) does not change q at any speed.
