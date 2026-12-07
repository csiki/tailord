# Fast quantized prefill (opt-in) — plan, implementation, results

*2026-11-04. Status: implemented + unit-tested (52 tests, tiny shapes); all timed measurements QUEUED (unit
`oops-prefill-q`, after `oops-v3t`; logs `data/measurements/prefill_fast/`). §5 is filled from
`data/measurements/prefill_fast/summary.md` when the queue finishes.*

## 1. Problem

Prefill (= TTFT, and most of a long-context eval request) runs the reference model (`FastMoE.ref`, an `OopsModel`
whose linears are `QTensor`s) chunk by chunk (eval child: 2048 tokens):

* every linear **dequantizes its whole weight matrix per chunk** (`QTensor.dense`: unpack + fp32 dequant + cast) and
  then calls cuBLAS;
* the MoE block loops over the experts hit in the chunk in Python (≤ 257 per layer), dequantizing each expert's
  gate/up/down and running three small GEMMs + `index_add_` per expert;
* attention is the "memeff" SDPA (cutlass mem-efficient backend with a materialized `[256, L]` mask per query
  sub-block, GQA through stride-0 expanded K/V).

Measured by the eval pipeline: Qwen3.6-35B-A3B int4 child ~95 s per 32k request, 128k prefill ~15–30 min.

## 2. Plan

| # | Piece | Design |
|---|---|---|
| 1 | dense quantized GEMM | Triton `tl.dot` (mma.sync m16n8k16, fp16 operands, fp32 accumulate), cp.async multi-stage pipeline (`num_stages`); int4 g128 asym / int8 per-channel / fp16 weights dequantized in registers per tile. **K order trick:** the packed formats store K block-interleaved (and int4 nibbles permuted); since a GEMM only reduces over K, the *activation* is permuted into the packed order once (`to_phys`, one `index_select`, cached so q/k/v and the GDN qkv/z/b/a views share it) and the kernel unpacks word w nibble i to tile column 8w+i — no in-kernel shuffles. int4 dequant `(q·s + b)` in fp32 → fp16 = bit-identical to the reference's dense weight (option DQ16: fp16 FMA). int8: codes exact in fp16, per-channel scale applied to the fp32 accumulator. Tiles swept per (fmt, N, K, M-bucket) on the unlocked card → `data/tuning/qgemm.json`. |
| 2 | MoE prefill | Routing on the whole chunk with *the same calls* as `ref_ops.moe` (router GEMM, fp32 softmax, top-k, renormalise, cast) → identical expert ids and gates. Rows sorted by expert (stable argsort); the shared expert is expert E over all tokens (row scale = sigmoid(shared gate)). Launch 1: grouped **SwiGLU gate+up** (both weight tiles in one CTA, x rows gathered in-kernel via a row index, output columns written in the down projection's packed K order). Launch 2: grouped **down** × routing weight (fp16 product as the reference). Launch 3: combine = per token sum of its k+1 rows in fp32 (reference: fp16 `index_add_` in expert order). Tile → (expert, row range) tables built on the device without a host sync (fixed-size, empty tiles skip the K loop). |
| 3 | attention prefill | Triton flash attention against the KV cache: GQA-packed M dimension (row = t·G + g: one K/V tile serves all G = 8 query heads of a KV head), bottom-right causal (query t sees keys ≤ s0 + t) with an unmasked phase for fully visible key blocks, online softmax in fp32 (exp2), P → fp16 for the PV mma. head_dim 256, partial rotary is applied before (unchanged). |
| 3b | GDN prefill | Already the flash-linear-attention chunked kernel (`fla.ops.gated_delta_rule.chunk_gated_delta_rule`, used by the reference): kept. Its time is measured in the per-layer table to decide whether a custom kernel is worth it. |
| 4 | chunk size | Fast mode picks the largest of 8192 / 4096 / 2048 tokens whose estimated temporaries (`prefill_fast.chunk_bytes_per_token`, from the model dims) fit the free VRAM (+ allocator cache) with 1.5× margin; override `prefill_chunk_fast=` / env `OOPS_PREFILL_CHUNK`. The reference path keeps `prefill_chunk`. |

Opt-in, default unchanged: `FastMoE(..., prefill="fast")`, `FastDense(..., prefill="fast")`,
`FastModel(..., prefill="fast")` or env `OOPS_PREFILL=fast`. The fast mode runs the *same* reference model under
`R.use(linear="fast", moe="fast", attn_prefill="fast", lm_head="fast")` (`oops.model.prefill_fast.fast_ops`), so
everything else (norms, rope, conv, GDN, MTP prefill, state hand-off to the decode kernels) is shared code. Any input
the kernels don't cover (non-QTensor weights, int2/int3, fp32 activations, unaligned batch rows) falls back to the
reference op. Only prefill is switched; eval likelihood scoring (`eval_backend._score` → `ref(...)`) is untouched.

Numerics (not bit-identical, by design): fp32 accumulation in a different order; int8 scale on the accumulator
instead of on the rounded weight; MoE combine in fp32; flash softmax. Routing decisions are computed exactly like the
reference *from the same input*, but the input itself differs by fp16 rounding, so near-tie expert choices can flip.

## 3. Files

* `oops/kernels/qgemm.py` — `qgemm` (dense), `qgemm_grouped` (+ `make_tiles`, `to_phys`, `perm_k`, `inv_perm_k`), tuning lookup.
* `oops/kernels/attn_prefill.py` — `attn_prefill` (tuning `data/tuning/attn_prefill.json`).
* `oops/model/prefill_fast.py` — registry impls "fast" (linear, lm_head, moe, attn_prefill), `fast_ops()`, `chunk_bytes_per_token`.
* `oops/model/fast.py` / `fast_moe.py` / `fast_dense.py` — `prefill=` kwarg (+ `prefill_chunk_fast`), `_prefill_mode`, `FastMoE._fast_chunk`; default path byte-for-byte the same calls.
* `tests/test_prefill_fast.py` — qgemm vs dense (3 formats, 4 shapes, 7 tile configs incl. WT / DQ16), K permutation vs `deinterleave_k`/`unpack_q`, attention vs `ref_ops._attention` (fp32) incl. chunked s0 > 0, GQA G = 1..8, D = 64..256, MoE vs `ref_ops.moe` (fp32 reference error no worse than the fp16 reference's ×2; int4/int8/mixed, n = 1..300, 3 tile configs), routing bit-identical, x-permutation cache invalidation, tiny FastMoE end to end (fast chunk 128 and 4096 vs ref: same first token + MTP draft, GDN/KV state rel. err < 2%, greedy continuation equal), script smoke tests. `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 pytest --noconftest tests/test_prefill_fast.py` (52 pass).
* `scripts/prefill/tune_qgemm.py` (kernel sweeps + per-layer µs/TFLOPS), `bench_prefill.py` (TTFT, profile, correctness), `summarize.py`, `queue.sh`.

Tiny-model check (random 8-layer MoE, d 512, 512-token prompt): per-layer hidden error fast vs ref max 0.98% vs the
ref's own chunk-boundary noise (chunk 256 vs 128) max 0.65%; teacher-forced argmax agreement 98.5%, KL 1e-3 (random
weights, near-uniform logits); greedy continuations equal (2/2). Not a timing: everything below is queued.

## 4. Measurement protocol (queued: `scripts/prefill/queue.sh`, unit `oops-prefill-q`)

Each step takes the GPU lock (< 44 min each), waits for free VRAM, records clocks (SM clock currently **unlocked**).
1. `k_dense_int4/int8`: phase 1 = all candidate tiles on 3 representative shapes at M = 4096; phase 2 = per shape
   (35B: GDN qkv/z/out, attn q/kv/o; 27B: GDN qkv/z/out, attn q/kv, FFN gate/up/down) the top 10 (+ DQ16 twins) →
   top 4 at M = 512..8192; µs, TFLOPS, % of the measured 8192³ fp16 cuBLAS peak, cuBLAS fp16 on the same shape, and
   the activation-permutation cost.
2. `k_grouped`: grouped gate/up (SwiGLU) and down configs at n = 4096 tokens (35B dims, skewed synthetic routing),
   then the whole `moe_fast` layer at n = 512..8192 and `ref_ops.moe` at n = 2048.
3. `k_attn`: attention configs at T = 4096 (s0 = 0 / 28672), then T 4096/8192/2048 at s0 up to 126976 vs memeff; FLA GDN at T = 512..8192.
4. `e2e35_ttft`: 35B int4 build (`runs/gptq_int4/qweights_head8_mtpq.pt`): TTFT (prefill + MTP prefill + first
   token) at 4k / 32k (ref chunk 2048 and fast) and 128k (fast); CUDA-time profile of a fast 32k prefill.
5. `e2e35_check`: per-layer hidden error on a 4k prompt (fast vs ref, both chunk 2048; noise floor: ref chunk 2048
   vs 1024); teacher-forced PPL / argmax agreement / KL on 32,768 FineWeb-Edu tokens (ref chunk 2048 vs fast auto
   chunk, paired block-bootstrap CI of ΔNLL); greedy 64-token continuations after prefill on 7 × 4k + 1 × 32k
   prompts, with the reference's top-2 margin at any divergence (near-tie classification).
6. `e2e35_ref128k`: the reference path at 128k (one sample).
7. `e2e4b`: 4B int8 maxtps build (FastModel: the reference holds dense fp16 weights, so "fast" = flash attention
   only; its linears are already cuBLAS), TTFT 4k/32k + correctness.
8. `summarize.py` → `data/measurements/prefill_fast/summary.md` (TTFT table, projected 32k-task saving).

Acceptance: dense qgemm ≥ 60–70% of the fp16 peak at M ≥ 1024; PPL Δ within the bootstrap noise; greedy equal except
documented near-ties; per-layer error ≲ the reference's chunk-boundary noise.

## 5. Results

*Pending (queue). Fill from `data/measurements/prefill_fast/summary.md`.*

## 6. Follow-ups

* If the activation permutation shows up (> 3%) in the profile: write activations in the packed order from the
  producing op (rmsnorm / gated norm epilogue), or unpack weights in-kernel to logical order.
* Opt-in fast scoring for the eval's likelihood path (`ref(...)` outside prefill), bounded by `loglik_token_budget`.
* If FLA GDN dominates at large chunks: a chunked-scan kernel specialized for d_k = d_v = 128, fp16 I/O.
* Make `prefill="fast"` the eval child default only after the e2e check passes and the user agrees (it changes
  eval numerics within fp16 noise; fingerprint would need a bump).
