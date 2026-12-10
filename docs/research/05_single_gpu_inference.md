# 05 — Single-GPU Inference on RTX 3090 / 3090 Ti: State of the Art and Implications for Architecture Co-Design

*Tailord research note, compiled 2026-10-28. Target hardware: RTX 3090 Ti (24 GB GDDR6X, ~1008 GB/s, sm_86, FP16/BF16/INT8/INT4 tensor cores, no FP8/FP4). Later phase: 125 GB host RAM, PCIe 4.0 x16, 24 CPU cores.*

Confidence tags used below: **[P]** primary source (paper, official repo, or maintainer-run benchmark); **[C]** community measurement (llama-bench tables, review sites, forum posts); **[E]** my own derivation or estimate. Treat **[C]** numbers as ±15%, because they depend on build, driver, power limit, and context length.

---

## 0. TL;DR for the architecture team

1. **Batch-1 decode on a 3090/3090 Ti is a bandwidth problem, and good kernels reach about 60–77% of peak DRAM bandwidth for dense models.** On a 3090 Ti, llama.cpp runs Llama-2-7B Q4_0 at 172 tok/s, which works out to about 65% of 1008 GB/s. Dense 14–32B Q4_K models reach 69–77%. Small MoE models (3B active) reach only about 35–45%. Section 1 has the table.
2. **Small and fine-grained MoE wastes much of the roofline at batch 1 on the GPU.** Qwen3-30B-A3B decodes at about 154 tok/s, while its byte count predicts about 300 tok/s or more. Per-expert GEMVs are tiny, so kernel launches, routing, and gather overhead dominate. If we choose MoE, we want **fewer, larger experts and fused grouped-GEMV kernels**, or else we design for batch>1.
3. **Precision on Ampere.** Ampere has no FP8/FP4. The practical choices are **INT4 weights with FP16 activations (Marlin, llama.cpp Q4)**, which are mature and close to 4x over FP16, or **native low-bit (2–3 bit or ternary) trained with QAT** using a *simple uniform grid* that dequantizes cheaply. Trellis/VQ codes such as QTIP and AQLM give the best quality per bit, but they become compute-bound on Ampere: QTIP 2-bit reaches only about 26% of bandwidth on a 3090. ParetoQ finds that ternary, 2-bit, and 3-bit sit roughly on the same size-accuracy Pareto front and all beat 4-bit, with 2-bit the most hardware-friendly. **Recommendation: train the model natively at about 2–3 bits per weight (W2/W3 with group scales, or ternary), use INT8 activations for prefill (mma.s8), and budget kernel work so dequantization stays below memory time.**
4. **Decode amplification.** MTP or EAGLE-style drafting gives about 1.8–2.4x at batch 1 (DeepSeek-V3 MTP: 85–90% second-token acceptance, 1.8x TPS; EAGLE-3 on H100: 2.36x). It is nearly free on a bandwidth-bound GPU, because verifying k tokens costs about the same as decoding 1. **Build MTP heads into the architecture.** Diffusion LLMs are a credible long-term alternative but are immature for exact-KV, long-context agentic work.
5. **KV cache dominates at long context.** Qwen3-8B on a 3090 falls from 115 tok/s at 4k context to 28 tok/s at 128k. Hybrid and linear-attention or sliding-window models (gpt-oss, Gemma-4, Qwen3.5) degrade much less. **Target ≤ ~16–32 KB/token of KV** through MLA, hybrid linear attention, or sliding-window with few global layers, plus INT8/INT4 KV.
6. **RAM offload (phase 2).** PCIe 4.0 x16 gives about 25 GB/s in practice. At 30 tok/s, that is only about 0.8 GB of fresh weights per token. The winning designs either **compute cold experts on the CPU** (KTransformers, Fiddler, llama.cpp `--n-cpu-moe`) or **make GPU-cached experts hit often** (routing locality, pre-attention routers as in SmallThinker, prefetchable deterministic lookups as in Engram). **Engram-style hashed N-gram memory is the cleanest "parameters in RAM" mechanism.** Addresses depend only on the input tokens, so they can be prefetched one or more layers ahead. DeepSeek reports less than 3% throughput loss with a 100B-parameter table in host memory.

---

## 1. Measured single-GPU decode speeds and implied effective bandwidth

**Method [E].** Effective bandwidth = tok/s × bytes read per token. Bytes per token ≈ quantized linear weights read in a decode step (input embedding excluded, since only one row is read; LM head included) plus the KV cache read at that context length. Peak bandwidth is 936 GB/s for the 3090, 1008 GB/s for the 3090 Ti, and 1008 GB/s for the 4090. Byte counts are approximate (GGUF file size minus the embedding table) and should be read as ±10%.

| GPU | Model / quant | Engine | Ctx | Decode tok/s | ≈Bytes/token | Implied BW | % of peak | Src |
|---|---|---|---|---|---|---|---|---|
| 3090 | Llama-2-7B Q4_0 (3.56 GiB) | llama.cpp CUDA, FA on | tg128 | 161.9 | 3.8 GB | ~615 GB/s | ~66% | [P/C] [1] |
| 3090 Ti | Llama-2-7B Q4_0 | llama.cpp CUDA, FA on | tg128 | 172.3 | 3.8 GB | ~655 GB/s | ~65% | [P/C] [1] |
| 4090 | Llama-2-7B Q4_0 | llama.cpp CUDA, FA on | tg128 | 189.0 | 3.8 GB | ~720 GB/s | ~71% | [P/C] [1] |
| 3090 | Llama-2-7B QTIP 2-bit | QTIP kernels | bs=1 | 127 | ~1.9 GB | ~240 GB/s | ~26% | [P] [2] |
| 3090 | Llama-2-7B QTIP 3-bit | QTIP kernels | bs=1 | 119 | ~2.7 GB | ~320 GB/s | ~34% | [P] [2] |
| 3090 | Llama-2-7B QTIP 4-bit | QTIP kernels | bs=1 | 109 | ~3.5 GB | ~380 GB/s | ~41% | [P] [2] |
| 3090 | Llama-2-7B FP16 | QTIP baseline | bs=1 | 52.5 | ~13.5 GB | ~710 GB/s | ~76% | [P] [2] |
| 3090 | Llama-2-70B QTIP 2-bit | QTIP kernels | bs=1 | 15.3 | ~17.5 GB | ~270 GB/s | ~29% | [P] [2] |
| 3090 Ti | Llama 7B GPTQ 4-bit g128 | exllamav2 (old README) | short | ~175–177 | ~3.9 GB | ~690 GB/s | ~68% | [C] [3] |
| 3090 Ti | Llama 13B GPTQ 4-bit | exllamav2 | short | ~105 | ~7.3 GB | ~765 GB/s | ~76% | [C] [3] |
| 3090 Ti | Llama 33B GPTQ 4-bit | exllamav2 | short | ~45 | ~17 GB | ~765 GB/s | ~76% | [C] [3] |
| 3090 | Qwen3-8B Q4_K | llama.cpp CUDA, FA | 4k | 115.3 | ~4.7 GB W + 0.6 GB KV | ~610 GB/s | ~65% | [C] [4] |
| 3090 | Qwen3-8B Q4_K | llama.cpp | 64k | 46.6 | ~4.7 + 9.4 GB KV | ~650 GB/s | ~70% | [C] [4] |
| 3090 | Qwen3-14B Q4_K | llama.cpp | 4k | 70.0 | ~8.6 + 0.67 GB | ~650 GB/s | ~69% | [C] [4] |
| 3090 | Qwen3-32B Q4_K | llama.cpp | 4k | 35.1 | ~19.4 + 1.07 GB | ~720 GB/s | ~77% | [C] [4] |
| 3090 | Qwen3.5-27B Q4_K (hybrid attn) | llama.cpp | 4k / 64k | 33.5 / 28.8 | ~16.5 GB | ~550 GB/s | ~59% | [C] [4] |
| 3090 | Qwen3-30B-A3B Q4_K (MoE, 3.3B act.) | llama.cpp | 4k | 153.6 | ~1.9 + 0.4 GB | ~350 GB/s | ~37% | [C] [4] |
| 3090 | gpt-oss-20b MXFP4 (MoE, 3.6B act.) | llama.cpp | 4k | 147.5 | ~2.5–3.5 GB | ~370–515 GB/s | ~40–55% | [C] [4][5] |
| 3090 | gpt-oss-20b MXFP4 | llama.cpp | 131k | 62.2 | — | — | — | [C] [5] |
| 3090 | Gemma-4 26B Q4_K | llama.cpp | 4k / 256k | 119.4 / 64.4 | (MoE, arch unverified) | — | — | [C] [4] |
| 3090 Ti | Qwen2.5-32B Q4_K_M | LM Studio (llama.cpp) | short | 21.8 → **45.2 with 0.5B draft** | ~19 GB | ~415 GB/s (base) | ~41% | [P] [6] |
| 3090 | gpt-oss-120b MXFP4, experts partly on CPU (`--n-cpu-moe 25`) | llama.cpp | short | ~32 | GPU+DDR mix | — | — | [C] [7] |
| 3090 | gpt-oss-120b, 64 GB DDR4-3200, early build | llama.cpp | various | 1.4–1.8 | — | — | — | [C] [8] |
| 3090 (vLLM) | Llama-3-8B, 16 concurrent requests | vLLM 0.6.3 | — | 267 aggregate | — | — | — | [C] [9] |

**Notes on the table.**
- The llama-bench CUDA scoreboard [1] is the cleanest cross-GPU reference. Prefill (pp512) for 7B Q4_0 is 5,560 tok/s on the 3090, 6,924 on the 3090 Ti, and 14,770 on the 4090. Decode differs much less across these cards (162 / 172 / 189 tok/s) because decode is bandwidth-bound and prefill is compute-bound.
- In the QTIP paper's own table [2], 4-bit on a 3090 is *slower* (109 tok/s) than llama.cpp Q4_0 (162 tok/s), and 2-bit is only 17% faster than 4-bit. Trellis decoding is ALU-bound on Ampere. The same QTIP kernels on the RTX 6000 Ada reach 188 tok/s at 2-bit [2]. ExLlamaV3 (EXL3, which is QTIP-based) has an older README note saying its kernels are near memory-bound on the 4090 but still need work on Ampere. The current README does not repeat this, so treat it as unverified [10].
- In the dense range, efficiency *rises* with model size: 65% at 7B, 77% at 32B. Larger GEMVs amortize launch and sync overhead better. Per-token fixed overhead is roughly 1–1.5 ms [E].
- MoE models at batch 1 use only about 35–55% of bandwidth (Qwen3-30B-A3B, gpt-oss-20b). This matters for an architecture whose job is tok/s on one GPU (Section 5).
- Context matters a lot. Qwen3-8B at 64k reads about twice as many KV bytes as weight bytes, and tok/s drops 2.5x. The hybrid/sliding-window models (Qwen3.5-27B, Gemma-4-26B, gpt-oss-20b) lose much less [4].

**Kernels for INT4×FP16 on Ampere.** Marlin (IST-DASLab) is the reference FP16×INT4 kernel for sm_80/86. It reaches close to the ideal 4x over FP16 up to batch 16–32, falls toward 1.5x at batch 128, and gives up to 2.8x end-to-end in vLLM. Sparse-Marlin (2:4) reaches up to 3.2x [11]. Machete is Hopper-only (wgmma), so it does not apply to us. In vLLM on Ampere, the `awq_marlin` and `gptq_marlin` paths are the mature low-bit options. One user report finds Marlin efficiency drops to about 60% of peak bandwidth at higher batch [11]. TensorRT-LLM and MLC also support INT4 AWQ on Ampere, but I did not find clean 3090 batch-1 numbers that beat llama.cpp or exllamav2. **Anchor for "good": about 65–77% of peak bandwidth for dense batch-1 decode.**

**BitNet / ternary on GPU.** Microsoft's bitnet.cpp GPU W2A8 kernel (ternary packed 4 per int8) is 1.38x faster than BF16 on a 2560×2560 GEMV on an A100. On large shapes (3200×10240, 20480×3200) it is 3.1–3.6x faster. An independent study measured 1.6–2.1x on small shapes, up to 3.9x on large ones, and about 300 tok/s end-to-end for BitNet-2B on an A100 [12][13]. Ternary at about 1.6–2 bits only pays off when matrices are large enough, and per-token overhead (norms, attention, launches) becomes the bottleneck at small model sizes [E].

---

## 2. Quantization-aware architecture and native low-bit training

| Approach | Result | Relevance |
|---|---|---|
| **BitNet b1.58 2B4T** [12] | Native ternary weights and 8-bit activations, trained on 4T tokens. Competitive with 2B full-precision models. The report notes that commodity GPUs are not optimized for 1-bit models. | Proves native ternary works at 2B/4T scale. GPU kernels are W2A8, packing 4 ternaries per int8. |
| **ParetoQ** (Meta, NeurIPS'25) [14] | Unified QAT comparison from 1 to 4 bits. **Ternary, 2-bit, and 3-bit have comparable size-accuracy trade-offs and generally beat 4-bit and binary.** There is a learning transition between 2 and 3 bits: at ≥3 bits weights stay near the pretrained distribution, and at ≤2 bits they reorganize. 2-bit is the most hardware-friendly. | Directly answers "what precision": **2-bit (or ternary) with QAT** sits on the frontier, and 2-bit packs and dequantizes more cheaply than ternary or 3-bit. |
| **Scaling Laws for Precision** (Kumar et al., ICLR'25) [15] | Low-precision training lowers the effective parameter count. PTQ degradation *grows with training tokens*, so heavily overtrained models quantize worse post hoc. | Our model will be overtrained (small model, many tokens), which argues for **QAT or native low-bit rather than PTQ**. |
| **Gemma 3 QAT** [16] | About 5k QAT steps using the bf16 model's probabilities as targets. Cuts the Q4_0 perplexity *drop* by 54%. | Cheap QAT at the end of training recovers about half the PTQ loss. Good as a minimum. |
| **gpt-oss MXFP4** [17] | MoE weights in MXFP4 (4.25 bits/param), with attention and other weights in BF16. The model card says **post-training quantization**, not QAT. 120B fits in 80 GB. | MXFP4 has no Ampere hardware path. llama.cpp dequantizes it in software, which is fine for bandwidth-bound decode. Shows that "quantize only the experts" is a valid split. |
| **QTIP / AQLM / QuIP#** [2] | Best quality per bit at 2–3 bits (incoherence processing plus trellis/VQ). | Decode is ALU-bound on Ampere (26–41% of bandwidth on 3090). Only worth it when capacity, not speed, is the binding constraint, for example fitting a 70B model in 24 GB. |
| **HQQ, AWQ, GPTQ** | Calibration-light or calibration-based 4-bit PTQ. Marlin-compatible. | The baseline PTQ path for open-weight comparisons. |

**Precision recommendation for the 3090 Ti [E].**
- **Weights.** Train natively at **2-bit with a uniform or SEQ-style grid and a group scale (group 64–128)**. This works out to about 2.25–2.5 bits including scales. Ternary is an alternative. Dequantization is a few ALU ops per weight, so it stays memory-bound on Ampere if done in registers with LOP3 tricks, as Marlin does. The expected decode gain over Q4 is about 1.6–1.8x for the same parameter count, once fixed per-token overheads are counted. Use the freed bytes for a *larger* model, which is the ParetoQ argument.
- **Activations.** Use INT8 activations (A8) so prefill can use Ampere's INT8 tensor cores (mma.sync.s8, about 2x FP16 throughput). This mirrors BitNet's W2A8. Ampere also has INT4 tensor cores (mma.s4) for W4A4 prefill, but A4 hurts quality; treat it only as an experiment.
- **Keep high precision** for embeddings, the LM head (a large vocab LM head can be 10–20% of bytes per token for small models), norms, and the router. Quantize the head to 4-bit only after measuring.
- **Avoid** FP8 or FP4 *as compute formats*, since there is no hardware for them. As *storage* formats, MXFP4 and NVFP4 are fine if they decode cheaply, but INT plus scale is simpler on sm_86.

---

## 3. Decoding speedups

### 3.1 Why speculation is nearly free here
At batch 1, a forward pass over k+1 tokens costs about the same as one token, because weights are read once. The 3090 has about 71 TFLOPS of FP16 tensor compute against about 1 TB/s, a ridge point near 70 FLOPs/byte. Q4 weights give about 4 FLOPs per byte per token, so verifying up to roughly 8–16 tokens is close to free on a 7B model [E]. Speculative decoding therefore turns spare compute into tok/s.

| Method | Reported batch-1 speedup | Source |
|---|---|---|
| Draft model (Qwen2.5-0.5B → 32B, Q4_K_M, 3090 Ti, LM Studio/llama.cpp) | 21.8 → 45.2 tok/s (2.07x) | [6] |
| EAGLE-3 (Llama-3.1-8B, H100, SGLang, MT-bench) | 158 → 373 tok/s (2.36x). EAGLE-2: 244. Gain shrinks to about 1.3–1.4x at batch 64. | [18] |
| EAGLE (independent, Llama-3.1-8B GSM8K) | 1.73x at batch 1 → 1.21x at batch 128 | [19] |
| DeepSeek-V3 MTP (1 extra token) | 85–90% acceptance of the 2nd token, 1.8x TPS | [20] |
| Diffusion: Fast-dLLM on LLaDA (A100, bs=1) | up to 27.6x over vanilla LLaDA. Absolute numbers are about 13–54 tok/s, still at or below a good AR 8B. | [21] |
| Diffusion: Mercury Coder Mini / Small (H100) | 1,109 / 737 tok/s (vendor plus Artificial Analysis) | [22] |
| Diffusion: Gemini Diffusion | 1,479 tok/s sampling (vendor). About 857 tok/s observed by a third party. | [23] |

**Architecture interactions [E].**
- **Build MTP into the model.** One or two MTP modules (DeepSeek-V3 style) give a training-signal benefit and a self-draft with no separate model or tokenizer issues. With 2 draft tokens at about 85% acceptance, expected accepted tokens per step ≈ 1 + 0.85 + 0.72 = 2.6, and the extra layer costs about 1/L of the weights. EAGLE-3 heads can be added after training for deeper trees.
- **KV size limits speculation depth at long context.** Verification also reads the KV cache, which is shared across the k tokens and so amortized, but tree attention adds compute. Small KV keeps long-context speculation cheap.
- **Agentic / multi-sample workloads** (best-of-n, parallel tool calls, sub-agents). Batched decode at B=4–16 shares the weight read, so aggregate throughput scales almost linearly until KV bytes dominate. vLLM on a 3090 reports 267 tok/s aggregate for Llama-3-8B at 16 concurrent requests [9], and a 27B AWQ model went from 41 tok/s at concurrency 1 to 136 tok/s at concurrency 4 [9]. **Implication:** for MoE, batching raises the number of distinct experts per step, which hurts. For dense or low-bit models, batching is close to free. Small KV per token directly sets the maximum B.
- **Diffusion LLMs** are compute-parallel and suit a bandwidth-bound GPU. Open dLLMs (LLaDA, Dream) still need approximate KV caching and lose quality when many tokens are decoded in parallel [21]. Treat them as a *Phase-3 research bet*. **MTP plus speculative AR captures most of the batch-1 benefit with mature tooling.** A middle path worth tracking is block-diffusion or "AR-diffusion hybrids" (block-wise causal with parallel in-block denoising), which keep an exact KV cache across blocks.

---

## 4. KV cache on 24 GB

KV bytes per token = 2 (K and V) × n_layers_with_KV × n_kv_heads × head_dim × bytes. For MLA, it is (d_c + d_rope) × layers × bytes.

| Design | Example | KV per token (FP16) | 128k ctx | Notes |
|---|---|---|---|---|
| MHA | Llama-2-7B (32L, 32H×128) | 512 KiB | 64 GiB | does not fit |
| GQA 8 KV heads | Llama-3-8B / Qwen3-8B (32–36L, 8×128) | 128–144 KiB | 16–18 GiB | Qwen3-8B tok/s ÷4 at 128k [4] |
| GQA 4 KV heads | Qwen3-30B-A3B (48L, 4×128) | 96 KiB | 12 GiB | |
| GQA 8 KV heads ×64, half sliding (128 window) | gpt-oss-20b (24L) | ~24 KiB (global layers) | ~3 GiB | 147 → 62 tok/s at 4k → 131k [5] |
| MLA | DeepSeek-V3 (61L, 512+64) | ~70 KiB (bf16) | ~8.6 GiB | absorbed-matmul decode reads latent only |
| Hybrid linear 3:1 (KDA/GDN + MLA) | Kimi Linear 48B-A3B | ~25% of MLA | — | KV −75%, up to 6.3x TPOT vs MLA at 1M [24] |
| Sliding-local 5:1 (+global) | Gemma 3/4 family | ~1/6 of full | — | Gemma-4-26B keeps 54% of tok/s at 256k [4] |
| NoPE-global / RoPE-local hybrid | SmallThinker [25] | reduced | — | designed for local deployment |

**KV quantization.** KIVI quantizes keys per-channel and values per-token, with a full-precision residual window. It reaches 2-bit with little loss, 2.6x lower peak memory, and 2.35–3.47x throughput [26]. KVQuant adds pre-RoPE key quantization, non-uniform datatypes, and dense-and-sparse outliers. It reports under 0.1 PPL loss at 3 bits and 1M context for LLaMA-7B on one A100-80GB [27]. llama.cpp supports q8_0 and q4_0 K/V caches, and exllamav3 supports 2–8 bit cache quantization [10].

**Paging.** vLLM-style PagedAttention matters for multi-sample and agentic batches with prefix sharing (shared system prompt and tool schema). For batch-1 it is irrelevant beyond fragmentation.

**Design target [E].** For 128k context at batch 1 with ≤ 25% of bytes per token spent on KV for a model that reads about 3–5 GB of weights per token, we need roughly **≤ 8–12 KB/token at 8-bit KV, averaged across layers**. That points to a **hybrid: about 3/4 linear-attention or sliding layers plus about 1/4 MLA or low-head-GQA global layers, with INT8 KV**. The measured curves for Qwen3-8B, Gemma-4, and gpt-oss [4] show the difference: dense-GQA throughput collapses with context, while hybrids hold.

---

## 5. CPU-RAM offload for MoE and memory layers (phase 2)

### 5.1 Hardware budget [E]
- PCIe 4.0 x16: 32 GB/s theoretical, about 22–26 GB/s practical host→device with pinned memory.
- Host DRAM: depends on platform, which needs measuring (STREAM). Dual-channel DDR4-3200 gives about 45 GB/s; quad/8-channel or DDR5 gives 80–300 GB/s. With 24 cores, CPU GEMV on INT4/INT8 experts can probably use most of DRAM bandwidth via AVX2/AVX-512 (AMX only on Sapphire Rapids+).
- **Rule:** at a target of T tok/s, the bytes per token that miss the GPU must satisfy `miss_bytes/token ≤ min(PCIe_BW, CPU_DRAM_BW)/T`. For T=50 that is about 0.5 GB/token over PCIe. **Computing on the CPU instead moves only activations (KBs)**, which is why compute-on-CPU wins for batch-1 decode (Fiddler, KTransformers, llama.cpp `-ot`/`--n-cpu-moe`), while transfer-to-GPU wins for prefill and large batches.

### 5.2 Systems landscape

| System | Idea | Key result |
|---|---|---|
| **llama.cpp `--n-cpu-moe` / `-ot exps=CPU`** | Attention, shared parts, and KV on GPU; routed experts of N layers computed on CPU | gpt-oss-120b on one 3090: about 32 tok/s gen, about 1,680 tok/s prefill with `-ub 4096` (May 2026 report) [7]. An early test with DDR4-3200 got 1.4–1.8 tok/s [8]. |
| **KTransformers** (SOSP'25) [28][29] | CPU/GPU hybrid. AMX kernels for prefill (>4 tokens/expert), AVX-512 for decode. Tile-aware weight layout. "Expert deferral" overlaps CPU experts with GPU attention. | Prefill 4.62–19.74x and decode 1.25–4.09x over prior systems (reported). Baseline DeepSeek-V3 on A100 + 2 Xeons: 4.68 tok/s decode. Integrated into SGLang. |
| **Fiddler** (ICLR'25) [30] | Run non-resident experts on CPU, ship only activations. Pre-load the most popular experts (by calibration frequency). Latency model picks CPU vs GPU per layer. | Mixtral-8x7B fp16 (90 GB) on a single GPU. CPU wins for small inputs, GPU-transfer wins for large batches. |
| **Mixtral-offloading** (Eliseev & Mazur) [31] | LRU expert cache on GPU plus speculative expert prefetch using the next layer's gate on the current hidden state, with mixed quantization | Mixtral-8x7B on desktop/Colab GPUs |
| **MoE-Lightning** [32] | CGOPipe CPU–GPU–I/O pipelining, paged weights, hierarchical roofline for placement | up to 10.3x throughput over offloading baselines for Mixtral-8x7B on a T4. Aimed at *throughput / batch*. |
| **PowerInfer** (SOSP'24) [33] | Hot/cold neuron split from power-law activation (ReLU sparsity). Hot neurons on GPU, cold on CPU. Online predictors. | 4090: average 13.2 tok/s (INT4), up to 11.69x over llama.cpp (Falcon-40B ReLU). Only 18% below an A100. |
| **PowerInfer-2** [34] | Neuron-cluster granularity, segmented neuron cache, I/O pipelining from flash | TurboSparse-Mixtral-47B at 11.68 tok/s on a phone |
| **SmallThinker** [25] | *Model designed for offload.* Pre-attention router (route before attention so experts are prefetched during attention), ReGLU experts (neuron sparsity inside experts), NoPE/RoPE hybrid attention | Natively trained 4B-A0.6B / 21B-A3B for local deployment, with experts offloaded to SSD |

### 5.3 Routing locality and cache-friendliness
- **Local routing consistency** (Liang et al., ICLR'26) [35]. Across 20 MoE LLMs, models with **MoE on every layer and no shared experts** have the highest segment-level routing consistency. Shared experts *reduce* it. A GPU expert cache of about **2x the active expert count** balances hit rate and memory.
- **Temporal locality is weak by default** in modern MoEs, so LRU thrashes. Adding a *cache-aware bias to the router* at inference, training-free, gave about 2x on mobile [36]. Better eviction policies (workload-aware DALI [37], learned FlashMoE [38], Least-Stale [39] with 88–92% hit rates) help but only patch a model that was not trained for locality.

### 5.4 Memory layers: parameters that live in RAM cheaply
- **Engram (DeepSeek, Jan 2026)** [40][41]. Hashed N-gram embedding tables (multi-head hashing into prime-sized tables, tokenizer canonicalization that shrinks the effective vocab by 23%), followed by a context-aware scalar gate and a short causal conv, added through a residual. Inserted at only a few layers (layers 2 and 15 in Engram-27B). A U-shaped allocation law puts the best split at **about 20–25% of the sparse parameter budget in Engram and 75–80% in MoE experts**. Engram-27B beats an iso-param, iso-FLOP MoE-27B (MMLU +3.0, BBH +5.0, HumanEval +3.0, multi-query NIAH 84.2 → 97.0). **Systems:** indices depend only on input tokens, so lookups are **prefetched from host RAM over PCIe while earlier layers compute**. A 100B-param table offloaded cost 1.9% (4B dense) and 2.8% (8B dense) of throughput on an H800, *without* any hot-N-gram GPU caching. Per-token traffic is small: a few layers × K heads × N-gram orders × d bytes, roughly tens of KB per token [E].
- **Memory Layers at Scale** (Meta, ICML'25) [42]. Product-key memory (two sub-key halves give top-k over millions of slots), scaled to 128B memory params against 8B base models. Large factual-QA gains at no FLOP cost. Unlike Engram, the address depends on the hidden state, so it **can only be prefetched after the query is computed**. That works if memory is in early layers and computed one layer ahead, or if the value tables are on the GPU and only cold rows are fetched.
- **DeepSeek V4** (released April 2026, per secondary sources) is reported to include Engram, mHC, and DeepSeek Sparse Attention. I did not find the primary V4 technical report, so treat these details as unverified [43].

### 5.5 "SRAM for compute, HBM (VRAM) as cache of RAM": design rules [E]
1. **Tier 0 (SRAM/L2, 6 MB L2 on GA102):** no meaningful weight residency. Fused kernels keep activations, KV tiles, and dequant LUTs on-chip.
2. **Tier 1 (24 GB VRAM):** all dense and shared parameters (attention, norms, MTP heads, router, shared expert if any), the KV cache, and a **cache of hot experts and hot memory rows** sized to about 2x+ the active set.
3. **Tier 2 (125 GB RAM):** cold experts, executed on the CPU for batch-1 decode or streamed to the GPU for prefill/batches, plus Engram tables (deterministically prefetchable).
4. **Architectural levers for a high hit rate:**
   - *Route early*. A pre-attention router (SmallThinker), or a router at layer ℓ that predicts experts for ℓ+1/ℓ+2, gives one or more layers of prefetch slack, about 1 ms per layer at our speeds.
   - *Train for locality*. Add a routing-consistency or "sticky" auxiliary loss, such as a penalty on expert switches across consecutive tokens or segment-level routing (one expert set per k tokens), and avoid shared experts if we rely on caching [35].
   - *Coarser experts at batch 1*. Fewer, larger experts (e.g. top-2 of 16–32) give better GPU GEMV efficiency (Section 1) and bigger cache units with fewer PCIe transactions. Fine-grained top-8-of-128 maximizes quality per FLOP but is poor for both the GPU kernel and the cache.
   - *Put "knowledge" capacity in Engram-style tables* (token-addressed, prefetchable, CPU-resident) and keep "reasoning" compute in GPU-resident dense or MoE layers. This follows the Engram U-curve.
   - *Quantize cold tiers harder* (2-bit experts in RAM, as HOBBIT-style mixed precision suggests). This halves PCIe and DRAM bytes, and the CPU decodes them for free relative to DRAM time.

---

## 6. Defining the objective

Decode at batch 1 has a simple roofline model [E]:

```
t_tok(L) ≈ [ W_gpu_active + KV(L) ] / (η_gpu·BW_gpu)  +  W_cpu_active / (η_cpu·BW_dram)  +  t_fixed
tok/s(L) ≈ τ / t_tok(L),   τ = accepted tokens per step (MTP/spec, ≈1.8–2.6)
```
Here η_gpu ≈ 0.65–0.77 for dense (Section 1), 0.35–0.55 for current MoE kernels, and t_fixed ≈ 0.5–1.5 ms (launches, sampling, norms). CUDA Graphs and kernel fusion attack t_fixed, which matters a lot once W/BW is around 2–3 ms.

**Proposed primary metrics.**
1. **Decode tok/s at batch 1** at L = 4k, 32k, and 128k, with speculation/MTP on (report τ separately). Weight these 0.4 / 0.4 / 0.2 for agentic coding-style use.
2. **Prefill tok/s** at 8k and 32k prompts. This is compute-bound, so INT8 tensor cores and FlashAttention-2 apply. Agentic loops re-prefill tool outputs constantly, and llama.cpp 3090 prefill for an 8B model falls from about 4k tok/s at 4k context to about 1.7k tok/s at 32k [4].
3. **Batched aggregate decode** at B = 4 and 8 (best-of-n, parallel sub-agents) at 32k context. This exposes KV size and MoE expert-union costs.
4. **Quality** on a fixed suite (e.g. code, math, knowledge, long-context retrieval), all measured at the *deployed* precision.
5. **Summary score:** the Pareto frontier of quality vs. the harmonic mean of (1)–(3). As a single number: *quality at ≥ X tok/s at 32k, batch 1*.

**Workload mix assumption.** Interactive agentic use is roughly 5–20 prefill tokens per decoded token (long tool outputs and file reads, short actions). End-to-end latency is often prefill-dominated, so **prefill speed and prefix-cache reuse deserve equal billing with decode tok/s**.

---

## 7. Open questions and suggested experiments
1. Measure the *actual* 3090 Ti numbers ourselves: llama-bench (Q4_0, Q4_K, IQ2, TQ1/TQ2 ternary types), exllamav2/v3, and vLLM Marlin on 1B/3B/8B/14B/32B. Fill in η and t_fixed per engine.
2. Write a microbenchmark of a 2-bit uniform-grid GEMV (LOP3 dequant to FP16 mma, or to INT8 with A8) on sm_86 and check that it reaches ≥70% of bandwidth for shapes 2k–8k.
3. Measure host DRAM bandwidth (STREAM) and the PCIe pinned H2D rate, then run a CPU INT4 expert GEMV on 24 cores. This decides whether phase 2 is "CPU experts" or "GPU-cached experts".
4. Ablate a sticky-routing loss against expert cache hit rate and quality at small scale (≤1B active).
5. Compare Engram tables against product-key memory at equal RAM bytes for our target size.

---

## References
1. ggml-org/llama.cpp Discussion #15013, "Performance of llama.cpp on Nvidia CUDA" (llama-bench scoreboard, Llama-2-7B Q4_0). https://github.com/ggml-org/llama.cpp/discussions/15013
2. Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing," arXiv:2406.11235 (Tables 4, 17). https://arxiv.org/html/2406.11235v4
3. turboderp, exllama/exllamav2 README performance tables (mirrors). https://github.com/turboderp/exllama/discussions/16 ; https://github.com/VldmrB/exllamav2
4. Hardware Corner, RTX 3090 LLM benchmarks (llama.cpp, multi-context). https://www.hardware-corner.net/gpu-llm-benchmarks/rtx-3090/
5. Hardware Corner, "I Tested gpt-oss 20B on an RTX 3090." https://www.hardware-corner.net/guides/gpt-oss-20b-gpu-benchamrks/
6. LM Studio 0.3.10 blog, speculative decoding (3090 Ti, Qwen2.5-32B + 0.5B draft). https://lmstudio.ai/blog/lmstudio-v0.3.10
7. r/LocalLLaMA snapshot (May 2026), gpt-oss-120b on a 3090 with `--n-cpu-moe`. https://reddit.sentinel-team.org/posts/1tany5t/snapshots/2026-05-15T23%3A40%3A01.25497Z
8. Hardware Corner, "GPT-OSS 120B: Offloading MoE Layers to CPU." https://www.hardware-corner.net/guides/gpt-oss-offloading-moe-layers/
9. computingforgeeks, "Ollama vs vLLM vs llama.cpp" (3090, 16 concurrent); friendli.ai Qwen3.8-27B AWQ concurrency data. https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp/ ; https://friendli.ai/models/avyukth/Qwen3.8-27B-AWQ-INT4
10. turboderp-org/exllamav3 README. https://github.com/turboderp-org/exllamav3
11. Frantar et al., "MARLIN: Mixed-precision auto-regressive parallel inference on LLMs," arXiv:2408.11743; IST-DASLab/marlin; vLLM forum. https://arxiv.org/html/2408.11743v1 ; https://github.com/IST-DASLab/marlin ; https://discuss.vllm.ai/t/why-i-feel-cuda-kernel-marlin-run-not-fast/2197
12. Ma et al., "BitNet b1.58 2B4T Technical Report," arXiv:2504.12285; microsoft/BitNet gpu/README. https://arxiv.org/pdf/2504.12285
13. "Pushing the Envelope of LLM Inference with Ultra-Low-Bit Quantized Models," arXiv:2508.06753. https://arxiv.org/pdf/2508.06753
14. Liu et al., "ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization," NeurIPS 2025, arXiv:2502.02631; PyTorch blog. https://arxiv.org/html/2502.02631v2 ; https://pytorch.org/blog/paretoq-scaling-laws-in-extremely-low-bit-llm-quantization/
15. Kumar et al., "Scaling Laws for Precision," ICLR 2025, arXiv:2411.04330. https://arxiv.org/abs/2411.04330
16. Google Developers Blog, "Gemma 3 QAT Models." https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/
17. OpenAI, "gpt-oss-120b & gpt-oss-20b Model Card," arXiv:2508.10925. https://arxiv.org/pdf/2508.10925
18. Li et al., "EAGLE-3," arXiv:2503.01840. https://arxiv.org/pdf/2503.01840
19. "Speculative Decoding: Performance or Illusion?" arXiv:2601.11580. https://arxiv.org/pdf/2601.11580
20. DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437; "Insights into DeepSeek-V3," arXiv:2505.09343. https://arxiv.org/pdf/2412.19437
21. Wu et al., "Fast-dLLM," ICLR 2026, arXiv:2505.22618. https://arxiv.org/abs/2505.22618v1
22. Inception Labs, "Mercury: Ultra-Fast Language Models Based on Diffusion," arXiv:2506.17298. https://arxiv.org/abs/2506.17298
23. Simon Willison on Gemini Diffusion (2025-05-21); Gigazine. https://simonwillison.net/2025/May/21/gemini-diffusion ; https://gigazine.net/gsc_news/en/20250522-google-gemini-diffusion
24. Moonshot AI, "Kimi Linear: An Expressive, Efficient Attention Architecture," arXiv:2510.26692. https://hyper.ai/en/papers/2510.26692
25. "SmallThinker: A Family of Efficient LLMs Natively Trained for Local Deployment," arXiv:2507.20984. https://arxiv.org/html/2507.20984v2
26. Liu et al., "KIVI," ICML 2024, arXiv:2402.02750. https://arxiv.org/html/2402.02750v2
27. Hooper et al., "KVQuant," NeurIPS 2024, arXiv:2401.18079. https://arxiv.org/abs/2401.18079v4
28. Chen et al., "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models," SOSP 2025. https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
29. LMSYS blog, "Accelerating Hybrid Inference in SGLang with KTransformers CPU Kernels" (2025-10-22). https://lmsys.org/blog/2025-10-22-KTransformers
30. Kamahori et al., "Fiddler: CPU-GPU Orchestration for Fast Inference of MoE Models," ICLR 2025, arXiv:2402.07033. https://arxiv.org/html/2402.07033v3
31. Eliseev & Mazur, "Fast Inference of Mixture-of-Experts Language Models with Offloading," arXiv:2312.17238. https://arxiv.org/abs/2312.17238
32. Cao et al., "MoE-Lightning," arXiv:2411.11217. https://arxiv.org/html/2411.11217v1
33. Song et al., "PowerInfer," SOSP 2024, arXiv:2312.12456. https://arxiv.org/html/2312.12456v2
34. Xue et al., "PowerInfer-2," arXiv:2406.06282. https://arxiv.org/html/2406.06282v3
35. Liang et al., "Not All Models Suit Expert Offloading: On Local Routing Consistency of MoE Models," ICLR 2026, arXiv:2505.16056. https://arxiv.org/abs/2505.16056
36. "Cache-aware routing for MoE on memory-constrained devices," arXiv:2412.00099. https://arxiv.org/html/2412.00099v1
37. "DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs," arXiv:2602.03495. https://arxiv.org/pdf/2602.03495
38. "FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement," arXiv:2601.17063. https://arxiv.org/html/2601.17063v1
39. Least-Stale expert caching, arXiv:2602.03921. https://www.arxiv.org/pdf/2602.03921
40. DeepSeek-AI & PKU, "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs" (Engram), arXiv:2601.07372. https://arxiv.org/html/2601.07372v1
41. deepseek-ai/Engram repository. https://github.com/deepseek-ai/Engram
42. Berges et al., "Memory Layers at Scale," ICML 2025, arXiv:2412.09764. https://arxiv.org/abs/2412.09764v2
43. Secondary coverage of DeepSeek V4 (unverified): https://www.atlascloud.ai/blog/guides/what-is-deepseek-v4 ; https://www.verdent.ai/guides/what-is-deepseek-v4
