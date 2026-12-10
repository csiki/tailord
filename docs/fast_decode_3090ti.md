# Tailord fast decode path — Qwen3.5-4B-Base on the RTX 3090 Ti (2026-10-29)

Code: `oops/model/fast.py` (FastModel), `oops/kernels/step.py` (T-token attention / GDN step with double-buffered
state, MTP prep, argmax + device bookkeeping), `oops/model/eval_backend.py` (Model protocol), `scripts/bench_fast.py`,
`tests/test_fast_qwen35.py` (35 pass). GEMV tuning table: `data/tuning/fast_gemv.json`.
Data: `data/measurements/{fast_decode,fast_ops}/*.parquet`, logs `data/measurements/bench_fast_*.log`.

Design: RTN weights (int4 = g128 asym, int8 = per-channel), embeddings fp16, fp16 activations; fused GEMVs
(GDN in_proj [qkv|z|b|a], attn [q|k|v], SwiGLU gate+up, RMSNorm prologues, residual epilogues); one CUDA graph per
step, self-feeding (token, pos, draft, emitted tokens on GPU). Prefill = reference runner (torch/FLA) on the
dequantized weights. MTP: verify [x, draft] as one T=2 step, accept on GPU, GDN rollback = flip of a double
buffer (no copy), conv ring of 5 slots, MTP draft head over token ids < 98304 (99.5% of text tokens, 40% of lm_head
bytes); output is greedy-exact (verification uses the full head).

## Decode tok/s (batch 1, guard-clean, harness median of 128 steps; MTP = (1+accept)/step)

Current (2026-11-01, **SM clock locked at 1860 MHz**, `clock_mode=locked`; log
`data/measurements/bench_fast_main_v2.log`). "before" = the 2026-10-29 run (unlocked, ~2.03 GHz SM), same script.

| config | MTP | d=0 | d=4k | d=32k | before d=0 / 4k / 32k | accept (0/4k/32k) | % SOL (4k) |
|---|---|---:|---:|---:|---|---|---:|
| int8 all (lm_head int8) | no | 201.2 | 195.3 | 163.8 | 195.4 / 189.0 / 158.8 | | 91% |
| int8 all | yes | 313.4 | 331.6 | 280.6 | 299.1 / 320.9 / 270.9 | .78/.94/.95 | 94% |
| int4 linear + int8 lm_head | no | 303.8 | 291.9 | 226.0 | 291.7 / 278.9 / 215.3 | | 83% |
| int4 linear + int8 lm_head | yes | 424.5 | 448.4 | 369.0 | 414.5 / 435.8 / 355.4 | .71/.88/.96 | 86% |
| int4 all | no | 334.9 | 319.9 | 243.7 | 316.7 / 304.6 / 228.8 | | 81% |
| int4 all | yes | 461.5 | 483.8 | 401.7 | 437.5 / 461.8 / 377.5 | .64/.80/.93 | 80% |
| llama.cpp Q4_K_M | no | 193.1 | 188.1 | 156.1 | | | |
| llama.cpp Q8_0 | no | 144.7 | 141.6 | 122.9 | | | |

SOL = oops.perf.sol roofline with the same per-class bits (MTP SOL uses a full-vocab draft head, so MTP % SOL is
slightly flattering). d=0 starts from one EOS token (low, unrepresentative MTP acceptance); d>0 continues FineWeb-Edu.
(The d=32k int4all and int8-MTP rows were flagged `contaminated` by the guard: another process touched the GPU.)

### Kernel changes (2026-11-01)
* **GEMV RMSNorm prologue staged in shared memory** (`gemv_kernel` `KTP`, default on for fused-norm, split-K 1):
  one gather pass of x per CTA computes rstd *and* x' = x * rstd * g into smem; the main loop reads x' from smem.
  Before, every CTA read x twice (rstd pass with K/RCH serial L2 round trips + per-tile x and g loads) — at small
  BN the x traffic from L2 exceeded the weight bytes (ratio ~ 4B/BN). Also: first weight tile issued before the
  prologue (`PF=1`), optional L2 prefetch one tile ahead (`PD`, tuned per shape), one-shot rstd (`KP`).
* **Re-tuned GEMV table** with `scripts/tune_fast_gemv.py` (rotating >= 96 MB weight copies so nothing is
  L2-resident, interleaved timing, tile x split-K x PD joint search; num_warps 8 now a candidate). FastModel.tune
  used one weight copy, so 5-10 MB matrices looked L2-resident and the B=2 configs were badly chosen.
  int8 B=2 in_proj 76-79% -> 89-91%, gate_up 86% -> 92%.
* **Attention** (`attn_step`): RoPE cos/sin evaluated once per token ([D] vectors) instead of per padded query row
  ([16, D] libdevice sin+cos per CTA); 16 splits per kv head (64 CTAs) instead of up to 84
  (`attn_nsplit`, more splits only add prologue/partials). Per layer @4k: 33.8 -> 26.1 us (T=1), 40.8 -> 28.5 us
  (T=2); @32k 86% -> 94% SOL. A fused last-CTA merge (`fused=True`) exists but is slower (serial merge, +4 us).
* Tried and rejected (measured slower): L2 prefetch of the *next* graph node's weights from the tail of a GEMV
  (+1-4 us/layer), K/V L2 prefetch before the attention prologue, tensor-core (mma, M padded to 16) path for B=2
  int4 (62-68% vs 72-80%: the GeForce fp32-accumulate mma rate makes it slower than f16x2 FMA at B <= 2).

Tools: `scripts/bench_step_gemv.py` (step GEMV shapes x configs, interleaved), `scripts/bench_attn_step.py`,
`scripts/bench_gdn_step.py`, `scripts/tune_fast_gemv.py`.

## MTP-k speculative decoding (2026-11-02)

Ideas from the feveromo/recipes-qwen3.8-27b-5070ti llama.cpp recipe (README + `cuda-kernels.patch`; the repo has no
license, so nothing is copied: everything below is our own Triton/PyTorch implementation) plus two from the Strata
analysis (docs/research/09_strata_lessons.md §7). Code: `FastModel.generate_spec` / `program_spec` / `AdaptiveK`
(`oops/model/fast.py`), kernels in `oops/kernels/step.py` (`gdn_step_replay`, `verify_k`, `sample_partial`,
`draft_finalize`, `gather_row`, attention for T <= 8), GEMV skip flag + MMA L2 prefetch in `oops/kernels/gemv.py`.
Tests: `tests/test_spec_qwen35.py` (44 pass, incl. legacy `tests/test_fast_qwen35.py` 35 pass).
Benches: `scripts/bench_spec.py` (FineWeb depth table), `scripts/replay_bench.py` (agent-session replay),
`scripts/tune_gemv_wide.py` (verify widths), `scripts/build_draft_vocab.py`.

Cycle = one CUDA graph per (verified drafts kv, next drafts kd, greedy|sampled, draft head), captured on first use
(per-width graph cache): verify [y, d1..dkv] (T = kv+1 rows) -> accept longest matching prefix a on GPU -> MTP
catch-up over all T rows (writes the MTP KV of every verified row; row a is gathered and continues: "K/V-only"
for the others) -> draft d1 -> kd-1 autoregressive MTP steps -> next cycle. Self-feeding, host syncs once per chunk
(8 cycles).

* **GDN rollback by replay**: one fp32 state + a 16-slot ring of per-token prepared inputs (l2-normed k, v after
  conv+silu, decay, beta; fp32). The step kernel replays the `rep` accepted tokens of the previous verify, stores the
  state, then runs the T new tokens (outputs only). State traffic: read + write once per step for any T (the
  double buffer wrote T+1 copies). One `_gdn_update` definition is shared by step and replay -> **bit-identical**
  to stepping the accepted tokens one at a time (`test_gdn_replay_bitexact`, 60 random cycles, T 1..8).
  Conv ring 12 slots.
* **Reduced-vocabulary draft head**: top 16384 ids ranked over our KD pool (`data/qad/pool.pt`, 32M tokens of
  FineWeb-Edu/DCLM/code/OWM/MetaMath; held-out coverage 91%) + 8192 slots for ids seen in the prompt / generated
  text (round-robin, refreshed per chunk). 63 MB per draft step vs 252 MB for the old id < 98304 prefix head.
  Verification is full-vocab, so output is unaffected.
* **Chained MTP hidden**: draft i >= 2 feeds the MTP block's residual output through the *main* final norm
  (P(accept) at draft 1..5 = .86/.64/.42/.40/.35) — the vLLM/EAGLE convention (MTP's own norm) gave
  .86/.55/.45/.33/.07, no norm .88/.33/.14/0.
* **Adaptive k** (`AdaptiveK`): per chunk, k = argmax E(k)/cost(k), E from decayed per-position conditional
  acceptance counts, cost = measured GPU ms per cycle of width k (EMA, linear extrapolation), upward exploration
  every 6th decision. Per-chunk (not per-cycle) because the graph stream is self-feeding.
* **Gumbel-coupled sampling** (T > 0): y = argmax(logit/T + g(seed, position, id)), with g a 2-round integer hash;
  the drafter uses the same g for the position it predicts. Every emitted token is an exact sample of the target
  softmax (the output equals plain sampling with the same seed); `test_gumbel_sampler_is_exact` (chi-square, 32k
  samples, p = 0.45), `test_gumbel_kernel_matches_torch`, `test_spec_sampled_matches_plain_sampling`. No top-k/top-p.
* **Draft-confidence cut-off** (Strata spec-min-p, `pmin`): the drafter's softmax probability is computed in the
  draft argmax; below `pmin` the chain stops (later chain steps skip their weight and KV streams via a device flag
  read by the GEMV / attention kernels) and the cut drafts are not verified-accepted.
* **n-gram override** (`ngram=12`, `oops/spec/ngram.py` SuffixDrafter): host sync every cycle; when the suffix
  match is >= 12 tokens its continuation (<= 7 tokens) replaces the MTP drafts of the next verify.

Exactness: every emitted token is the verifier's greedy / Gumbel-max choice given the accepted prefix, by
construction. Speculative vs plain greedy tokens: identical for 256 tokens at 4k FineWeb (k = 0..5, auto, also vs
the legacy path) and on all test prompts (k = 1..5, auto, pmin, n-gram); on the replay workload 23-24 of 24 turns
(see the table: the T-row verify GEMVs round differently from T = 1, so an fp near-tie can flip — the current
MTP-1 path has the same property).

### Verify-width GEMV (scripts/tune_gemv_wide.py, DRAM-cold, sum over the main model's GEMVs, int4 + int8 head)

| B (verify rows) | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms (SOL 2.66) | 3.09 | 3.23 | 3.87 | 3.92 | 3.95 | 4.00 | 4.13 |
| % SOL | 86% | 83% | 69% | 68% | 67% | 67% | 65% |

B >= 3 uses the tensor-core (mma) variant; int8 lm_head reaches 92-94% there (its B = 3/4 default had been the
CUDA-core path at 34% — the reason MTP-2 first measured *slower* than MTP-1), int4 linears only 57-69% (an L2
prefetch option for the mma kernel, `PD`, helps gate_up by 5 points, nothing else). The int4 mma GEMV is the
largest remaining lever for MTP-k (~0.7 ms per cycle vs 83%). -> Done 2026-11-02: weights-as-A kernel, 80-82%
at B = 3..8 (next section).

### Verify GEMV, weights as A (2026-11-02: `gemv_mmaa_kernel`, config `WA=1`)

The old mma variant put x' in the A operand (rows 8..15 zero) and the weights in B, so half of every m16n8k16 was
padding: per weight it issued 2x the mma (f32-accumulate mma is half rate on GA102, ~75% tensor-pipe busy at the
DRAM rate) and 2x the x loads. `gemv_mmaa_kernel` puts the dequantized weights in **A** (lane (g, t) holds rows
16 mb + g and + 8, words v + V t, dequantized in registers as they sit) and x' in **B** (8 batch columns), same
format, same K reorder; D lands as y[batch 2t, 2t+1][row]. Config keys (all optional, defaults = old behaviour):

| key | effect | verdict (int4, B = 4) |
|---|---|---|
| `WA=1` | weights-as-A kernel | in_proj 62 -> 73%, gate_up 71 -> 77%, down 67 -> 74% |
| `XR=2` | rstd from the x the loop streams (sum x^2 in fp32 alongside the x * g loads), applied to the fp32 result; no RMSNorm prologue (needs SPLIT_K = 1). `XR=1`: prologue rstd, applied after the loop | +4..8 points on every RMSNorm shape (the prologue's L2 round trip + CTA reduction delayed the first weight load); int8 lm_head 94 -> 98% |
| `WK` | warps along K (each covers 4V adjacent words of the same 16 rows), cross-warp sum in the epilogue | +3..5 on down / out_proj / mtp.fc |
| `GP=1` | int4 group promotion: A = exact (q - z) (z = rint(-b/s), integer by construction of the format), the V words of a tile chain into one accumulator, group scale applied once per tile; 9 instead of 15 ALU ops per word | +0..1 (ALU is not the limit); output differs from q*s + b by b's fp16 rounding (~1e-3 rel) |
| `ACC16=1` (+`CH`) | fp16 mma accumulate over CH tiles, fp32 across chunks (full rate on GeForce) | +1..2; tuner uses it only for RMSNorm inputs (normalized x); unnormalized outlier x can exceed 5e-3 |
| `STAGES` | cp.async ring | never won (smem occupancy) |
| `PF`, `PS` | register prefetch of the next tile / L2 prefetch of the sz rows | never won |

A constexpr switch for the accumulate type is `ACC16` (kept for the pending gpu-unlock, where f16-acc32 becomes full
rate: then `ACC16=0` costs nothing). Also tried and removed: a coalesced cp.async copy layout (warp = one 512 B row
run) with swizzled smem + CTA barriers (2-8 points slower).

Where the remaining gap is (down, B = 4, each piece removed in a debug build): full kernel 73-75%; without x loads
74%, without dequant 73%, without mma 71%, without the sz loads 77-79%, weight words only (xor-accumulate) 80-83%;
the CUDA-core B = 1 kernel on the same shape 86%. So the int4 verify GEMV is no longer ALU- or tensor-bound: what
is left is the memory side of the 16-row fragment tiling plus the fixed per-node ramp/tail (~2-3 us, 15-25% of a
5-26 us op), and at the locked 1860 MHz a few points of issue on the RMSNorm shapes (in_proj measures ~80% at
~2 GHz, ~73-79% at 1860).

% SOL per op (scripts/tune_gemv_wide.py, DRAM-cold, CUDA graph x copies; previous table -> new table; same run;
log `data/measurements/tune_gemv_wide_wa.log`, `data/measurements/gemv_wide_wa.json`; **clock_mode = unlocked**:
the SM clock lock was lost in the 01:09 reboot, readings 1860-2025 MHz during the session):

| shape (SOL us) | B=1 | B=2 | B=3 | B=4 | B=5 | B=6 | B=7 | B=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B in_proj (17.7) | 85 | 78 | 62 -> **79** | 62 -> **79** | 60 -> **79** | 59 -> **78** | 50 -> **78** | 57 -> **78** |
| 4B qkv(attn) (14.6) | 81 | 73 -> **78** | 68 -> **78** | 67 -> **77** | 67 -> **77** | 66 -> **77** | 59 -> **77** | 58 -> **76** |
| 4B out_proj (5.9) | 77 | 73 | 61 -> **65** | 59 -> **65** | 59 -> **65** | 58 -> **65** | 56 -> **65** | 56 -> **65** |
| 4B gate_up (26.3) | 88 | 81 | 74 -> **82** | 71 -> **81** | 71 -> **81** | 71 -> **81** | 55 -> **80** | 63 -> **80** |
| 4B down (13.2) | 86 | 83 | 67 -> **78** | 67 -> **77** | 67 -> **76** | 67 -> **75** | 59 -> **75** | 66 -> **75** |
| 4B mtp.fc (7.3) | 81 | 73 | 62 -> **70** | 61 -> **71** | 61 -> **70** | 60 -> **66** | 54 -> **67** | 59 -> **65** |
| 4B lm_head int8 (669) | 92 | 98 | 95 -> **98** | 94 -> **98** | 96 | 95 | 95 -> **97** | 95 |
| 4B draft head 24k int8 (66) | 94 | 91 | 82 -> **89** | 82 -> **88** | 82 -> **88** | 81 -> **87** | 79 -> **88** | 80 -> **87** |
| 4B draft head 98k int8 (265) | 98 | 97 | 94 | 94 | 93 | 93 -> **96** | 92 -> **96** | 92 -> **95** |
| 35B in_proj (14.1) | 79 -> **84** | 71 -> **80** | 55 -> **79** | 55 -> **79** | 53 -> **78** | 52 -> **78** | 51 -> **78** | 49 -> **78** |
| 35B qkv(attn) (10.5) | 75 -> **81** | 67 -> **76** | 56 -> **76** | 56 -> **76** | 55 -> **75** | 54 -> **74** | 53 -> **74** | 53 -> **73** |
| 35B out_proj (4.7) | 71 -> **74** | 65 -> **68** | 56 -> **60** | 56 -> **60** | 56 -> **60** | 55 -> **59** | 56 -> **60** | 55 -> **59** |
| 35B mtp.fc (4.7) | 68 -> **74** | 65 -> **69** | 57 -> **62** | 56 -> **61** | 56 -> **61** | 55 -> **58** | 55 -> **57** | 55 -> **58** |
| 35B lm_head int8 (535) | 91 | 98 -> **99** | 76 -> **98** | 75 -> **98** | 96 -> **98** | 96 -> **98** | 96 -> **97** | 95 -> **97** |

(35B "previous" = the default heuristic: there was no table entry. A new config replaces a kept one only if >= 3%
faster in the same interleaved run.) Whole verify GEMV set per step (count-weighted, experts excluded):

| B | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B ms (SOL 2.661) | 3.071 | 3.183 | **3.227** | **3.240** | 3.262 | 3.281 | 3.295 | 3.309 |
| 4B % SOL, previous -> new | 87 | 83 -> 84 | 73 -> **82** | 72 -> **82** | 72 -> **82** | 71 -> **81** | 62 -> **81** | 67 -> **80** |
| 35B-A3B non-expert % SOL (SOL 1.251 ms) | 82 -> 85 | 79 -> 84 | 63 -> **82** | 62 -> **82** | 67 -> **81** | 66 -> **81** | 65 -> **81** | 64 -> **81** |

Target was >= 85% at B = 3..8: reached 80-82% (from 62-73%); the verify step is now within ~5% of the B = 1 cost
(3.23 vs 3.07 ms at B = 3, was 3.65). Numerics: tests/test_gemv.py `test_gemv_weights_as_a` (all formats, all
fusions, outlier x, every knob, < 5e-3 of max|y|); tests/test_fast_qwen35.py + tests/test_spec_qwen35.py pass with
the new table (real hidden states through the tuned XR=2 / ACC16 / GP configs).

End to end, A/B in one session (same binary; "before" = `OOPS_GEMV_TUNE=data/tuning/fast_gemv.before_wa.json`, the
previous table), gptq_int4_head8, GPU-time tok/s, **clock_mode = unlocked** (SM ~1980 MHz under load). Logs
`data/measurements/{bench_spec,replay_bench}_wa_{before,after}.log`, `replay_bench_wa_*.json`:

| tok/s (before -> after) | 4k T=0 | 4k T=1 | 32k T=0 | 32k T=1 | replay T=0 | replay T=1 | replay turns == plain T0 / T1 |
|---|---:|---:|---:|---:|---:|---:|---|
| plain | 289 -> 290 | 289 -> 289 | 224 -> 225 | 224 -> 225 | 272 -> 272 | 268 -> 269 | 24 / 24 |
| MTP-1 | 507 -> 510 | 413 -> 425 | 389 -> 391 | 312 -> 302 | 452 -> 456 | 429 -> 428 | 24 / 22 |
| MTP-3 fixed | 618 -> **676** | 401 -> **440** | 461 -> **495** | 278 -> **327** | 465 -> **512** | 407 -> **449** | 24 / 22 |
| adaptive 1..5 | 596 -> **656** | 399 -> **437** | 458 -> **485** | 288 -> **324** | 466 -> **505** | 425 -> **456** | 24 / 21 |
| adaptive + n-gram (>= 12) | | | | | 585 -> **639** | 456 -> **505** | 24 / 21 |

MTP-3 / adaptive / n-gram gain +7..18% (the B >= 3 verify is ~0.42 ms cheaper per cycle); MTP-1 and plain are
unchanged (B <= 2 keeps the CUDA-core path). With the cheaper verify, MTP-3 now beats MTP-1 also when sampling
(4k T=1 440 vs 425, replay T=1 449 vs 428) and adaptive + n-gram is the best agent-replay config at both
temperatures. (T=1 tok/cycle varies run to run: the T-row verify rounds differently from T = 1, so a near-tie
Gumbel draw can flip; 32k T=1 k3 before measured 1.78 tok/cycle, after 1.94.)

### Verify GEMV for the int8 build (2026-11-03, `tailord-Qwen3.5-4B-3090ti-sa-maxtps` = int8 RTN)

**Cause.** The int8 RTN build had tuning entries only at B = 1/2 for its linears (plus the int8 lm_head and draft heads). At 3–8 verify rows, `default_config` ran:
- the CUDA-core kernel at B = 3–4 (`int8 B <= 4`), at 29–42% of DRAM SOL;
- the padded `gemv_mma_kernel` at B = 5–8, at 65–76%.

So a T = 4 verify (MTP-3) cost about 2× a T = 2 verify, and MTP-3 measured *slower* than MTP-1 (284 vs 355 tok/s at 4k).

**Fix.** The fix is table-only, and the kernel is unchanged. `scripts/tune_gemv_wide.py` gained `--model 4b8` (the int8 shapes and counts) and `--acc16 {norm,0,both}`. The command was `--model 4b8 --B 3,4,5,6,7,8 --acc16 0`. It selects `gemv_mmaa_kernel` (WA = 1):
- **A operand:** exact int8 q via the prmt/sub dequant.
- **B operand:** fp16 x (with norm, x·g and the in-loop rstd, XR = 2).
- **Accumulate:** fp32 (ACC16 = 0).
- **Scale:** the per-channel scale is applied in the epilogue.

**Accumulate choice.** fp16 accumulate (ACC16 = 1) won only on gate_up, and only by ≤ 2%. It was excluded: q reaches ±127, so un-normalized x·g can overflow fp16. The `--acc16 both` dry run is in `data/measurements/int8wa/profile_dry.log`.

**3% rule.** Entries less than 3% faster than the default were dropped: out_proj at B = 3/4 and down at B = 5–7.

**Numerics.** B = 1/2 are unchanged, so plain decode and MTP-1 (the eval's generation path) are untouched, and the v3 certification needs no re-run. Tests passed with the new table: `tests/test_gemv.py` (incl. `test_gemv_weights_as_a[int8-*]`), `tests/test_fast_qwen35.py` and `tests/test_spec_qwen35.py`.

**Per-op results.** % SOL per op, DRAM-cold, CUDA graph × copies, **clock_mode = unlocked**. The previous table is default → new; the int4 column is the int4 WA result at B = 4 from the table above. Logs: `data/measurements/int8wa/{tune,profile_dry}.log`, `gemv_wide_int8.json`.

| int8 shape (SOL us) | B=2 | B=3 | B=4 | B=5 | B=6 | B=7/8 | int4 B=4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| in_proj 12352 (33.3) | 91 | 33 -> **87** | 31 -> **87** | 68 -> **87** | 65 -> **87** | 65 -> **86-87** | 79 |
| qkv(attn) 10240 (27.6) | 90 | 31 -> **85** | 28 -> **85** | 76 -> **85** | 75 -> **85** | 73 -> **85** | 77 |
| out_proj 2560x4096 (11.0) | 83 | 76 (kept) | 76 (kept) | 73 -> **76** | 73 -> **76** | 73 -> **76** | 65 |
| gate_up 2x9216 (49.6) | 91 | 42 -> **89** | 40 -> **89** | 70 -> **88** | 70 -> **88** | 69 -> **88** | 81 |
| down 2560x9216 (24.8) | 90 | 82 -> **86** | 80 -> **86** | 84 (kept) | 83 (kept) | 83 / 81 -> 84 | 77 |
| mtp.fc 2560x5120 (13.8) | 85 | 74 -> **80** | 73 -> **80** | 75 -> **80** | 73 -> **79** | 73 -> **80** | 71 |
| lm_head int8 248k (669) | 98 (B=2 CUDA-core) | 98 | 98 | 96 | 95 | 95-97 | — |

**Whole set.** The 32-layer int8 linear set, excluding lm_head, at SOL 3.753 ms:

| B | default / previous | new |
|---|---|---|
| 2 | 90% (unchanged) | 90% |
| 3 | 8.40 ms (45%) | 4.34 ms (**86%**) |
| 4 | 8.78 ms (43%) | 4.35 ms (**86%**) |
| 5–8 | 71–73% | **85%** |

int8 sits higher than int4 (80–82%) because it streams 2× the bytes per element through the same fragment loop.

**What remains.** The 85% target is met at B = 3–8 except for the two small ops: out_proj (11 µs, 76%) and mtp.fc (14 µs, 80%). Both are per-node ramp/tail-bound, and their B = 1 numbers are similar (85% / 85%).

**End to end.** A/B with the same binary (`OOPS_GEMV_TUNE=data/tuning/fast_gemv.before_int8wa.json`), clean (`contaminated = False`), **clock_mode = unlocked**. Logs: `data/measurements/int8wa/`.

| int8 tok/s, before -> after | 4k T=0 | 4k T=1 | 32k T=0 | 32k T=1 | replay T=0 | replay T=1 |
|---|---:|---:|---:|---:|---:|---:|
| plain | 195 -> 195 | 195 -> 195 | 163 -> 163 | 163 -> 163 | 185 -> 185 | 186 -> 186 |
| MTP-1 | 356 -> 356 | 294 -> 294 | 297 -> 297 | 241 -> 241 | 327 -> 327 | 306 -> 306 |
| MTP-2 | 259 -> 442 | 186 -> 315 | 238 -> 348 | 165 -> 261 | | |
| MTP-3 | 285 -> **479** | 176 -> **312** | 245 -> **408** | 150 -> **260** | 228 -> **378** | 198 -> **325** |
| adaptive 1..5 | 414 -> 461 | 261 -> 293 | 356 -> 372 | 210 -> 250 | 305 -> 374 | 258 -> 327 |
| adaptive + n-gram 12 | | | | | 375 -> **432** | 285 -> **344** |

**Turns matching plain.** Greedy replay turns equal to plain: 23/24 for k3, auto and auto + n-gram, and 22/24 for MTP-1, whose kernels are unchanged. These are the known near-tie flips of the multi-row verify.

**Adaptive vs fixed k.** Adaptive k is now 4–9% below the best fixed k on FineWeb because it explores k = 4/5. A per-model `k_max` = 3 would recover that, but it was not changed here.

### FineWeb-Edu continuation (scripts/bench_spec.py, gptq_int4_head8, 2 contexts x 512 tokens, GPU-time tok/s)
Log `data/measurements/bench_spec_v1.log`, `data/measurements/spec_decode/*.parquet`. SM 1860 MHz locked.
"MTP-1 (current)" = the original T=2 double-buffer path with the id<98304 draft head.

| config | 4k T=0 | 4k T=1 | 32k T=0 | 32k T=1 | tok/cycle 4k T=0 |
|---|---:|---:|---:|---:|---:|
| plain (no MTP) | 285 | 279 | 223 | 223 | 1.00 |
| MTP-1 current (legacy graph) | 472 | — | 371 | — | 1.98 |
| MTP-1, replay GDN + ranked head | 497 | 394 | 386 | 310 | 1.98 |
| MTP-1, replay GDN + prefix head | 472 | 389 | 371 | 299 | 1.98 |
| MTP-2 fixed | 536 | 391 | 437 | 283 | 2.56 |
| MTP-3 fixed | **600** | 390 | **455** | 274 | 3.09 |
| MTP-4 fixed | 543 | 356 | 406 | 239 | 3.06 |
| MTP-5 fixed | 518 | 342 | 439 | 240 | 3.09 |
| adaptive (1..5), ranked head | 588 | 386 | 449 | 301 | 3.08 |
| adaptive, prefix head (no reduced vocab) | 499 | 373 | 401 | 282 | 2.74 |
| adaptive + pmin 0.1 | 563 | 331 | 440 | 224 | 3.06 |

Per-position conditional acceptance (4k, T=0, MTP-5, ctx 0/1): .99/.60/.45/.48/0 and .98/.74/.42/.55/.15;
T=1 (Gumbel-coupled): ~.62/.35/.37/.43/.11. Width costs (4k): T=2 4.0 ms, T=4 5.2 ms, T=5 5.6 ms, T=6 6.0 ms
per cycle (T=5 is the first width with 32 attention query rows per kv head).

### Agent-session replay (scripts/replay_bench.py)
Workload: 24 assistant turns from 9 OpenHands/SWE-Gym trajectories (`SWE-Gym/OpenHands-SFT-Trajectories`, 10 MB
parquet in `data/replay/openhands_sft/`; tool calls, code, tool outputs), history rendered as ChatML, 1.8k-23k
prompt tokens (225k total), each turn regenerated for <= 256 tokens (stop at <|im_end|>), one prefill shared by
all configs. Log `data/measurements/replay_bench_v1.{log,json}`.

| config | T=0 tok/s | tok/cycle | P(acc) d1/d2/d3 | T=1 tok/s | tok/cycle | turns == plain (T0 / T1) |
|---|---:|---:|---|---:|---:|---|
| plain | 270 | 1.00 | | 267 | 1.00 | 24 / 24 |
| MTP-1 (replay GDN, ranked head) | 448 | 1.88 | .88 | **425** | 1.80 | 23 / 22 |
| MTP-1 (prefix head, ~current) | 440 | 1.93 | .93 | 410 | 1.82 | 23 / 23 |
| MTP-3 fixed | 458 | 2.46 | .90/.51/.28 | 401 | 2.18 | 23 / 24 |
| adaptive 1..5 | 454 | 2.43 | .90/.51/.28 | 413 | 2.09 | 23 / 23 |
| adaptive, prefix head | 430 | 2.40 | .93/.49/.30 | 393 | 2.01 | 24 / 22 |
| adaptive + pmin 0.1 | 447 | 2.46 | | 391 | 2.13 | 23 / 22 |
| adaptive + pmin 0.3 | 436 | 2.40 | | 374 | 2.09 | 24 / 23 |
| **adaptive + n-gram (>= 12)** | **570** | 3.31 | | **446** | 2.48 | 23 / 24 |
| adaptive + n-gram + pmin 0.1 | 559 | 3.33 | | 401 | 2.47 | 24 / 21 |

n-gram overrides: 18% of cycles at T=0 (9% at T=1) with 6.2 (5.1) accepted drafts per such cycle.
"turns == plain": the few differing turns are the known fp effect of the T-row verify GEMVs (B >= 2 GEMV paths
round differently from B = 1); the current MTP-1 (prefix head, T = 2) shows the same, so this is not new.

### What helped / what didn't
* Helped: replay rollback (+5% on MTP-1 alone: no T+1 state copies), reduced ranked draft head (+5% MTP-1, +18% for
  adaptive vs the prefix head: 4x fewer head bytes per draft step), main-final-norm chaining (deep acceptance x2-5),
  tuning the B = 3..6 GEMVs (int8 head 34% -> 94%), MTP-k on FineWeb greedy (MTP-3 +27% over current MTP-1 at 4k,
  +23% at 32k), n-gram override on agent turns (+26% over adaptive MTP-k at T=0, +8% at T=1).
* Did not help: k >= 3 on agent turns / sampled (deep MTP acceptance ~.5/.28 and coupled sampling ~.4/.2 do not pay
  the T >= 3 verify, which runs at ~67% SOL), draft-confidence cut-off pmin (-1..-10% everywhere: our verify width is
  fixed per graph, so a cut only saves ~0.1 ms chain steps while losing drafts; Strata's gain comes from shrinking the
  verify per round, which needs a per-cycle host decision), adaptive vs the best fixed k (within -2..+3% of it; it
  helps where the best k varies, e.g. 32k sampled), L2 prefetch in the mma GEMV.
* Next: (int4 mma verify GEMV done 2026-11-02: 67-73% -> 80-82% SOL, MTP-3 +7..18%, section "Verify GEMV, weights
  as A"; the rest of its gap is per-node ramp/tail and the 16-row fragment memory pattern, i.e. megakernel
  territory), a per-cycle width choice when the host syncs
  anyway (n-gram mode), top-k/top-p for coupled sampling.

## Per-op gap (int4 + int8 head, d=4k; each op alone in a CUDA graph x20, SOL = bytes / 951 GB/s)
Log `data/measurements/bench_fast_ops_int4_v2.log`. No MTP: step 3.426 ms vs SOL 2.85 ms (was 3.586); sum of
isolated ops 3.33 ms -> ~0.10 ms launch/tail bubbles (~170 graph nodes).

| op (count) | us | % SOL | gap us | before % SOL / gap | T=2 (MTP verify) % SOL / gap |
|---|---:|---:|---:|---|---|
| gate_up int4 (32) | 958 | 88% | 115 | 83% / 174 | 82% / 180 |
| in_proj int4 (32) | 638 | 85% | 98 | 82% / 118 | 78% / 157 |
| down int4 (32) | 494 | 85% | 72 | 86% / 69 | 81% / 97 |
| attention (8) | 209 | 67% | 68 | 52% / 129 | 62% / 87 (was 43% / 185) |
| GDN step (24) | 158 | 67% | 52 | 72% / 41 | 66% / 80 |
| out_proj (32) | 199 | 94% (partly L2) | 12 | 99% / 1 | 79% / 50 |
| lm_head int8 (1) | 669 | 100% | 1 | 100% / 1 | 91% / 69 |

Remaining gap is mostly a fixed ~2-3 us per GEMV node (launch, DRAM ramp, tail; it does not shrink with prefetch
tricks) and, for int4 at T=2, the f16x2 dequant+dot issue rate at the locked 1860 MHz clock. Per-node overhead
would need a persistent megakernel that overlaps one op's tail with the next op's weight stream; the v0 megakernel
was only on par with CUDA graphs for large fused GEMVs, so it remains the next step for the last ~10%.

## Quality (inner eval vs bf16 parent, floor 0.97)
int8 RTN: ACCEPT (lm 1.002, knowledge 1.003, math 1.000, code 1.014, long_context 0.998; IFEval optional 0.81).
int4 RTN g128: REJECT (lm 0.973, knowledge 0.955, math 0.970, code 0.887, long_context 0.965, IFEval 0.84) —
needs GPTQ/AWQ or QAT. Reports: `data/evals/qwen35_4b_base_oops_{int8,int4}_rtn.{json,compare.json,log}`.
