# Phase B: `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps` (work log)

*Started 2026-11-02. GPU 1 (RTX 3090 Ti) only, every job under `oops.bench.gpu_lock` and `oops.bench.gpu_wait`
(the job waits for foreign processes, such as the user's other project, and for free memory). Model card and
artifacts: `models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/` (REPORT.md).*

## 1. Parent weights
- **Parent:** `Qwen/Qwen3.6-35B-A3B` @ `995ad96eacd98c81ed38be0c5b274b04031597b0`.
  - No `-Base` variant exists on the Hub (404 on 2026-11-02), so the released (post-trained) model is the parent.
  - It is 71.9 GB including the vision tower, which we do not load.
  - /u had 210 GB free (above the 110 GB rule), so it was downloaded to `models/hf/Qwen3.6-35B-A3B`
    (`data/weights_source.json`).
- **Tokenizer:** the vocabulary and encodings are identical to Qwen3.5-4B (200/200 FineWeb docs tokenize identically), so `data/calib`
  and the ranked draft vocabulary are reused. The EOS differs: 3.6 uses `<|im_end|>` (248046).
- **Shape:** 40 layers (30 GDN + 10 gated attention, head_dim 256, 2 KV heads); MoE E = 256, top-8, f = 512, plus a
  shared expert with f = 512 and a sigmoid gate; 1 MTP layer (attention + MoE); vocab 248320; d = 2048.

## 2. Reference runner (oops/model), MoE extension
- **`layers.MoE`, stacked layout** shared with the decode kernels:
  - router `[E+1, d]`, where row E = `shared_expert_gate`;
  - gate/up `[E+1, f, d]` and down `[E+1, d, f]`, where expert E = the shared expert.
- **`ref_ops.moe`:** transformers' rule.
  - Router logits in the activation dtype, softmax in fp32, top-k, renormalise, cast back.
  - Eager expert loop in ascending id order with `index_add_`.
  - Shared expert × sigmoid(gate) added last.
- **`qtensor.QTensor`:** a quantized weight that the reference ops dequantize on use, so a ~19 GB int4 model has a full
  reference / prefill / scoring path on the 24 GB card.
- **`OopsModel.stream()`:** blocks live in host RAM and move to the GPU per block (bf16 parent, ~21 s per full pass).
- **Verification:**
  - **MoE block alone vs `Qwen3_5MoeSparseMoeBlock`:** bit-exact in bf16, and equal in fp32 (`tests/test_moe_ref.py`).
  - **Full 35B bf16:** HF (accelerate offload, eager experts) vs ours (streamed), `scripts/verify_ref.py`,
    data in `data/verify_ref/`:

    | prompt | T | top-1 agreement | logits max abs (mean) | greedy 8 tokens |
    |---|---:|---:|---|---|
    | "The capital of France is" | 5 | 1.000 | 0.69 (0.06) | 7/8 equal (last differs) |
    | fibonacci docstring | 15 | 1.000 | 0.89 (0.06) | equal |
    | 571-token marbles | 571 | 0.998 | 18.9 (0.29) | — |

  - **Teacher-forced per block** (`scripts/verify_layers.py`: HF hidden_j into our block j vs HF hidden_{j+1}):
    - relative error 0.09–0.22% at every one of the 40 layers, which is 0.2–0.7% of the block's own update;
    - no outlier layer and no growth with depth;
    - the larger chained drift on the 571-token prompt is bf16 rounding accumulating through the recurrence and the 40 blocks.
  - **MTP head:** top-1 agreement with the text 0.94 on the long prompt (no HF implementation to compare against).
  - **max |hidden| ≈ 34:** fp16 activations are safe.

## 3. Quantization (layer-streaming GPTQ)
- **Script:** `scripts/gptq_moe.py` with the resumable driver `scripts/gptq_loop.sh` (chunks ≤ 42 min, X activations
  checkpointed per chunk).
- **Memory:** one bf16 block (1.7 GB) on the GPU at a time, plus the 256 × 2048 calibration activations (2.1 GB fp16).
- **Order:** true-sequential in → out → experts gate/up → experts down → Y.
- **Experts:**
  - per-expert Hessians from the routed tokens, about 16k each on average;
  - **batched GPTQ** over experts (act-order + static groups + diag(H)-weighted clipping), bit-identical to
    `scripts/quant/gptq.py` per matrix;
  - experts with fewer than 256 tokens get clipping-RTN.
- **Builds:**
  - `gptq_mix` (primary, per the lead's int8-where-possible note): experts GPTQ int4, attention/GDN projections int8
    RTN, lm_head int8, router/norms fp16/fp32, MTP block RTN with int4 experts.
  - `gptq_int4`: everything GPTQ int4 except the int8 lm_head.
  - An int4-lm_head variant via `--finalize --head int4`.
- **Bug found:** the clipping search clamped the scale at 1e-8, which is 0 in fp16. All-zero 128-groups in some experts then
  gave NaN, so the clamp is now 1e-7, which stays a nonzero fp16 subnormal.

## 4. Fast path (`oops/model/fast_moe.py`, `FastMoE(FastModel)`)
- **MoE layer = the `moe_gemv` graph path** (exact routing rule; fused + pre-gate would change routing). Launches:
  1. out_proj GEMV;
  2. `add_rmsnorm` (residual + post-attention norm → x');
  3. router GEMV over [257, 2048] fp16;
  4. `topk_union_kernel(SG=True)` (top-k, union of the T verify rows, sigmoid shared gate);
  5. grouped gate/up;
  6. grouped down (× gate);
  7. combine (+ residual, in place).
- **Unchanged from FastModel:** everything else (CUDA graph per step / per MTP-k width, GDN replay rollback, ranked
  draft head, adaptive k, n-gram override).
- **Prefill:** chunked (4096) through the QTensor reference.
- **Benches:** `scripts/bench_spec.py` / `scripts/replay_bench.py` take `--model`, and now wrap every timed sample in
  `gpu_guard` and re-run contaminated samples.

## 5. Speed (details in REPORT.md)

GPU-time tok/s, greedy, FineWeb continuation; `gpu_guard` showed 0 contaminated windows.

| build | 4k: plain / MTP-1 / MTP-3 | 32k: plain / MTP-1 / MTP-3 |
|---|---|---|
| gptq_mix (int8 projections) | 260 / 394 / 447 | 224 / 355 / 426 |
| gptq_int4 | 320 / 489 / 571 | 267 / 414 / 502 |
| llama.cpp Q4_K_M | 155 | 141 |

- 128k and replay are queued (`scripts/queue_*.sh`).
- **128k fit:** about 0.1–0.3 GiB of headroom with int8 projections. Fixes made for this: light snapshots, the memory-efficient chunked prefill attention (`attn_prefill` impl `memeff`), MTP prefill per chunk, and lm_head dequant in 8k-row chunks.

## 6. Quality reference (parent)
- **The bf16 parent does not fit in VRAM.** `oops/model/parent_backend.py`: everything except the experts lives on the GPU in bf16
  (~5 GB); the expert stacks stay in host RAM.
  - Big token batches (scoring, prefill) copy a layer's experts to the GPU (~0.5 s per layer).
  - Decode steps compute the touched experts on the CPU (bf16).
- **Measured CPU bf16 expert throughput:** ~145 GFLOP/s (i9-12900, no AVX-512/AMX). Batched decode is therefore ~10–20 tok/s.
- **Likelihood categories** (lm, code_ll, knowledge: no generation) run in streaming mode: ~20 s per 64k-token forward, about 1 h in total.
  They are queued in `scripts/queue_eval.sh`: one task per lock chunk, cached, then the gate `maxtps_a2` restricted to those categories.
- **Generation categories** (gsm8k 1319, HE+/MBPP+/LCB, long_context n=100 × 8):
  - estimated ≥ 20 h for the parent with CPU experts;
  - LCB alone is ~640k generated tokens;
  - this is not schedulable in ≤ 45-min lock chunks without making the suite runner resumable inside a task.
    ParentMoEModel already caches per generation group (`data/evals/cache/partial_<fp>.sqlite`).
- **Options for the lead:**
  - (a) An overnight exclusive window for the full parent run.
  - (b) A faster CPU expert path (fp32 sgemm on dequantized experts, expert-parallel threads; est. 3–5×).
  - (c) Rent a 48–80 GB GPU once for the bf16 parent references (~2–3 h).
  - (d) Use the Qwen-published scores only as a sanity check. This is weak: a different harness, and no paired bootstrap is possible.
