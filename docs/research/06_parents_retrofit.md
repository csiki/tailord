# 06 — Parent Models, Retrofit/Distillation Methods, KD Data and Local Evals for `Tailord_3090ti_txt`

*Research note, 2026-10-28. Companion to `02_llm_architectures.md` (operator vocabulary), `05_single_gpu_inference.md` (runtimes) and `plan/PLAN.md` §P4.5/P6 (track A = retrofit from a parent). Local hardware: one **RTX 3090 Ti** (24 GB, 1008 GB/s, ~80 TFLOPS bf16 with FP32 accumulate) and one **RTX A6000** (48 GB, 768 GB/s, ~155 TFLOPS bf16 dense at full rate, 300 W cap). Both are shared, so every cost below is in **exclusive GPU-hours** and wall-clock time must be scaled by the share we actually get.*

**Tags:** **[primary]** = checked in this pass against the paper, the official model card, or the official HF `config.json` (configs were downloaded with `curl` from `huggingface.co/<repo>/resolve/main/config.json`, and licenses came from the HF API). **[secondary]** = blog, aggregator, or author's prior knowledge not re-checked in this pass; verify before using it as a hard constraint. **[estimate]** = our own arithmetic, with assumptions stated.

---

## 0. TL;DR

1. **The 2026 parent landscape has already moved toward 3090 Ti-friendly architectures.** The Qwen3.5/3.6 family (Apache-2.0, base checkpoints released for 0.8B/2B/4B/9B/35B-A3B) uses a **3:1 Gated DeltaNet : gated-attention hybrid** with only 2–4 KV heads at head_dim 256, plus MTP heads. Nemotron-3-Nano-4B is a Mamba-2 hybrid with only 4 attention layers out of 42. Gemma 4 uses 5:1 to 6:1 SWA plus KV sharing. **A retrofit for the 3090 Ti therefore mostly *reshapes* an already-efficient parent** (widths, per-layer mixer choice, vocab/LM head, quantization, MTP) rather than converting a pure-attention model from scratch. The pure-attention → hybrid conversion (Jet-Nemotron, HALO, LoLCATs) remains the best-documented method family and is the right **pipeline-validation track**.
2. **Measured RTX 3090 decode (llama.cpp, Q4, 4K context)** [primary: hardware-corner]: Qwen3-30B-A3B 154 tok/s, gpt-oss-20b 148, Gemma-4-26B-A4B 119, Qwen3.5-35B-A3B (MXFP4) 111, Qwen3-8B 115, Qwen3.5-27B 34. Jet-Nemotron-2B runs at **684 tok/s vs 105 for Qwen2.5-1.5B at 64K context on an RTX 3090** [primary: Jet-Nemotron paper]. At long context, hybrids win by 5–10×. At 4K, MoE-A3B models are the quality-per-tok/s leaders.
3. **Retrofit methods in order of cost.** LoLCATs (~40M tokens, LoRA) < Liger (0.02% of pretraining tokens) < RADLADS (350–700M tokens; a 72B model for < $2k) < HALO (2.3B tokens, Qwen3 → hybrid) < X-EcoMLA (3.6–7B tokens, 70–140 MI300 GPU-h for 1B) < TransMLA (6B) < Zebra-Llama (7–11B) < Puzzle GKD (0.7–45B, plus 1B tokens per BLD block variant) < Minitron/Nemotron-Elastic (~100–200B) < Jet-Nemotron (400B tokens + 10k H100-h search, ≈ 18.3k H100-h total). **Methods demonstrably runnable on ≤ 2 GPUs:** LoLCATs (LoRA updates "doable on a single 40GB GPU"), Liger, MHA2MLA/X-EcoMLA at 1B scale, RAD, and HALO/RADLADS at ≤ 2B. Puzzle's BLD stage is embarrassingly parallel, so it is feasible block-by-block. Full Jet-Nemotron PostNAS and Minitron-scale KD are **not** feasible locally (≈ 2 years of A6000 time).
4. **Local KD throughput [estimate].** One A6000 trains a ~3B student with online-teacher KD at ≈ 2.5–3.5k tok/s, so **1B KD tokens ≈ 3.5–4.5 exclusive A6000-days**. This is about 2× the "~2 days" in `PLAN.md` §P5 track A. Precomputing teacher top-k logits on the 3090 Ti recovers ~30%. Practical local budgets are therefore **0.5–3B tokens per retrofit**, which is the HALO/Puzzle-reduced-GKD regime (Puzzle: 97.8% retention at 0.72B GKD tokens, 98.5% at 2.9B).
5. **Ranked parents and costed recipes (§5):**
   **#1 Qwen3.5-4B (teacher Qwen3.5-9B).** Puzzle-style heterogeneous reshaping, LM-head/vocab trimming, INT4 QAD and MTP. About 2–3 exclusive weeks on A6000 + 3090 Ti.
   **#2 Qwen3.5-35B-A3B-Base / Qwen3.6-35B-A3B.** Expert pruning to fit 24 GB at 4 bits with KV headroom, router/LoRA self-KD and quantization-aware healing. About 1–1.5 weeks. Highest quality ceiling (MMLU-Pro 85, LCB v6 75–80).
   **#3 Qwen3-1.7B/4B-Base (dense).** Jet-Nemotron/HALO-style hybrid conversion as the pipeline-validation track, with published comparators (Jet-Nemotron-2B, HypeNet). About 1 week (1.7B) or 2–2.5 weeks (4B).
   **Alternates:** Nemotron-3-Nano-4B (NVIDIA Open Model License), Gemma-4-E4B (Apache, PLE + SWA + KV sharing), LFM2.5-8B-A1B (restrictive `lfm1.0` license).

---

## 1. Candidate parent and baseline models

### 1.1 Architecture/config table (all from official `config.json` unless tagged)

Notation: L = layers, d = hidden, H/KV = query/KV heads, hd = head_dim, f = FFN (or per-expert) width, E/k = routed experts/active (+shared), V = vocab. "Mixer layout" gives the count of each layer type. "Base?" means a pretrained-only checkpoint is on HF.

| Model | Total / active params | L × d | Mixer layout | H/KV × hd | FFN / MoE | V (tied?) | Ctx | License | Base? |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-0.8B** | 0.8B | 24 × 1024 | 18 GDN + 6 gated-attn (3:1) | 8/2 × 256 | f 3584 | 248,320 (tied) | 262K | Apache-2.0 | yes [primary] |
| **Qwen3.5-2B** | 2B | 24 × 2048 | 18 GDN + 6 attn; GDN 16 QK/16 V heads × 128 | 8/2 × 256 | f 6144 | 248,320 (tied) | 262K | Apache-2.0 | yes |
| **Qwen3.5-4B** | ~4.5B incl. emb | 32 × 2560 | 24 GDN (16 K-heads, 32 V-heads, 128-d, conv 4) + 8 attn | 16/4 × 256 | f 9216 | 248,320 (tied) | 262K | Apache-2.0 | yes |
| **Qwen3.5-9B** | ~9–10B | 32 × 4096 | 24 GDN + 8 attn; MTP | 16/4 × 256 | f 12288 | 248,320 | 262K (1M YaRN) | Apache-2.0 | yes |
| **Qwen3.5-35B-A3B** | 35B / ~3B | 40 × 2048 | 30 GDN + 10 attn | 16/2 × 256 | E 256, k 8 + 1 shared, f_e 512 | 248,320 (untied) | 262K | Apache-2.0 | yes |
| **Qwen3.6-35B-A3B** | 35B / 3B | 40 × 2048 | same as 3.5 (10 × [3 GDN + 1 attn]) | 16/2 × 256 | same | 248,320 | 262K | Apache-2.0 | base not public (HF 401) |
| **Qwen3.6-27B** (dense) | 27B | 64 × 5120 | 48 GDN + 16 attn | 24/4 × 256 | f 17408 | 248,320 | 262K | Apache-2.0 | — |
| Qwen3-4B | 4B | 36 × 2560 | 36 full attn | 32/8 × 128 | f 9728 | 151,936 (tied) | 40K (128K YaRN) | Apache-2.0 | yes (Qwen3-4B-Base) |
| Qwen3-30B-A3B | 30.5B / 3.3B | 48 × 2048 | 48 full attn | 32/4 × 128 | E 128, k 8, f_e 768 | 151,936 | 40K | Apache-2.0 | yes |
| gpt-oss-20b | 21B / 3.6B | 24 × 2880 | 12 SWA(128) + 12 full, alternating, attn sinks | 64/8 × 64 | E 32, k 4, f_e 2880 | 201,088 (o200k_harmony) | 131K | Apache-2.0 | **no** (MXFP4 post-trained only) |
| Gemma-4-E4B | 4.5B eff. (8B with PLE) | 42 × 2560 | 35 SWA(512) + 7 global; 18 KV-shared layers; PLE 256/layer | 8/2 × 256 | f 10240 | 262,144 (tied) | 128K | Apache-2.0 | yes |
| Gemma-4-26B-A4B | 25.2B / 3.8B | 30 × 2816 | 25 SWA(1024) + 5 global | 16/8 × 256 | E 128, k 8 + 1 shared, f_e 704 (+ dense f 2112) | 262,144 | 256K | Apache-2.0 | yes |
| Gemma-4-31B / 12B | 30.7B / 11.95B | 60 / 48 | SWA(1024) + global | — | dense | 262K | 256K | Apache-2.0 | see card [primary card] |
| Nemotron-3-Nano-4B | ~4B | 42 × 3136 | 21 Mamba-2 (96 heads) + 4 attn + 17 MLP | 40/8 × 128 | f 12544 | 131,072 | 262K | NVIDIA Nemotron Open Model License (commercial OK) | parent = Nano-9B-v2(-Base) |
| Nemotron-Nano-9B-v2 | 8.9B | 56 × 4480 | 27 Mamba-2 + 4 attn + 25 MLP | 40/8 × 128 | f 15680 | 131,072 | 128K | NVIDIA Open Model License | yes |
| Nemotron-3-Nano-30B-A3B | 30B / 3.5B | 52 | 23 Mamba-2 + 23 MoE + 6 GQA | — | E 128, k 6 + 1 shared | — | 1M | NVIDIA Nemotron OML | yes [primary card] |
| Jet-Nemotron-2B | ~2B | 28 × 1536 | 24 JetBlock + 2 full (L15, L20) + 2 SWA(1152) | 12/2 | f 8960 | 151,936 (tied) | 128K | **NVIDIA NC (`ncslv1`), non-commercial** | built from Qwen2.5-1.5B |
| LFM2.5-1.2B | 1.2B | 16 × 2048 | 10 gated short-conv + 6 GQA | 32/8 | f 12288 | 65,536 | 128K | `lfm1.0` (custom) | yes |
| LFM2.5-8B-A1B | 8.3B / ~1.5B | 24 × 2048 | 18 conv + 6 GQA | 32/8 | E 32, k 4, f_e 1792 | 128,000 (tied) | 128K | `lfm1.0` (custom) | yes |
| SmolLM3-3B | 3.1B | 36 × 2048 | full attn, NoPE every 4th layer [secondary] | 16/4 | f 11008 | 128,256 (tied) | 64K (128K YaRN) | Apache-2.0, **fully open data/recipe** | yes |
| Falcon-H1-3B / 7B | 3B / 7B | 32 × 2560 / 44 × 3072 | parallel attn + Mamba-2 in every layer | 10/2 / 12/2 × 128 | f 6144 / 12288 | 65,536 / 130,048 | 128K / 256K | Falcon-LLM license (custom) | yes |
| MiniCPM4/4.1-8B | 8B | 32 × 4096 | full attn + InfLLM-v2 trainable sparse attn [secondary] | 32/2 | f 16384 | 73,448 | 32K / 64K | Apache-2.0 | — |
| Phi-4-mini | 3.8B | 32 × 3072 | full attn | 24/8 | f 8192 | 200,064 (tied) | 128K | MIT | no |
| OLMo-3-7B | 7.3B | 32 × 4096 | 24 SWA(4096) + 8 full | **32/32 (MHA)** | f 11008 | 100,278 | 64K | Apache-2.0, **fully open data/checkpoints** | yes |
| MiMo-7B-Base | 7.8B | 36 × 4096 | full attn + MTP | 32/8 × 128 | f 11008 | 151,680 | 32K | MIT | yes |
| ERNIE-4.5-0.3B | 0.36B | 18 × 1024 | full attn | 16/2 × 128 | f 3072 | 103,424 (tied) | 128K | Apache-2.0 | yes |
| ERNIE-4.5-21B-A3B | 21B / 3B | 28 × 2560 | full attn | 20/4 | MoE f_e 1536 (+ shared) | 103,424 | 128K | Apache-2.0 | yes |
| Ling-mini-2.0 | 16.3B / 1.4B [secondary] | 20 × 2048 | full attn | 16/4 × 128 | E 256, k 8, f_e 512 | 157,184 | 32K | MIT | yes |
| Hunyuan-4B / 7B | 4B / 7.5B | 36 × 3072 / 32 × 4096 | full attn | 32/8 × 128 | f 8192 / 14336 | 120,818 / 128,166 (tied) | 256K | Tencent Hunyuan community license (territory-restricted) [secondary] | yes (`-Pretrain`) |
| GLM-4-9B-0414 | 9.4B | 40 × 4096 | full attn | 32/2 × 128 | f 13696 | 151,552 | 32K | MIT | — |
| GLM-Edge-4B | 4B | 40 × 3072 | full attn | 24/6 × 128 | f 8192 | 59,264 | 8K | GLM-Edge license [secondary] | — |
| Llama-3.2-1B/3B, 3.1-8B | 1.2/3.2/8B | 16/28/32 | full attn | GQA 8 KV | — | 128,256 | 128K | Llama community license (gated) | yes [secondary] |

Sources (configs/cards): [Qwen3.5-4B config](https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/config.json), [Qwen3.5-9B card](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3.5-2B card](https://huggingface.co/Qwen/Qwen3.5-2B), [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [Gemma-4-E4B card](https://huggingface.co/google/gemma-4-E4B-it), [Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16), [Nemotron-3-Nano-4B blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B), [Jet-Nemotron-2B](https://huggingface.co/jet-ai/Jet-Nemotron-2B), plus the other repos named in the table (`huggingface.co/<org>/<name>`).

**Tokenizer note (important for decode bytes).** The Qwen3.5/3.6 vocab is 248,320. For **Qwen3.5-0.8B the tied embedding/LM head is 1024 × 248,320 = 254M params, about 30% of the model**. For Qwen3.5-4B it is 2560 × 248,320 = 636M (~14%) [estimate from config]. The LM head is read on every decode step, so **vocab trimming or a factorized/clustered LM head is a first-order retrofit lever for sub-4B parents on the 3090 Ti**. For KD, the teacher and student must share a tokenizer for logit KD. Qwen3.5 ≠ Qwen3 tokenizer (248K vs 152K), so Qwen3.5-9B cannot logit-distill into a Qwen3-based student without cross-tokenizer KD (ULD/DSKD-style; weaker) [secondary].

### 1.2 Benchmarks (vendor-reported, post-trained models; T = thinking mode)

| Model | MMLU-Pro | GPQA-D | LiveCodeBench | IFEval | BFCL | Long ctx | Src |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 29.7 (non-T) / 42.3 T | 11.9 T | n/r | 52.1 / 44.0 T | v4 25.3 T | LongBench-v2 26.1 | [primary card] |
| Qwen3.5-2B | 55.3 / 66.5 T | 51.6 T | n/r | 61.2 / 78.6 T | v4 43.6 T | LongBench-v2 38.7, AA-LCR 25.6 | [primary] |
| **Qwen3.5-4B** | 79.1 | 76.2 | v6 55.8 | 89.8 | v4 50.3 (v3 71.1 per Liquid's table) | AA-LCR 57.0, LongBench-v2 50.0 | [primary] |
| **Qwen3.5-9B** | 82.5 | 81.7 | v6 65.6 | 91.5 | v4 66.1 | AA-LCR 63.0, LongBench-v2 55.2 | [primary] |
| **Qwen3.5-35B-A3B** | 85.3 | 84.2 | v6 74.6 | 91.9 | v4 67.3 | AA-LCR 58.5, LongBench-v2 59.0 | [primary] |
| Qwen3.5-27B | 86.1 | 85.5 | v6 80.7 | 95.0 | v4 68.5 | AA-LCR 66.1 | [primary] |
| **Qwen3.6-35B-A3B** | 85.2 | 86.0 | v6 80.4 | n/r | n/r | n/r (SWE-V 73.4) | [primary] |
| Gemma-4-E2B / E4B | 60.0 / 69.4 | 43.4 / 58.6 | v6 44.0 / 52.0 | 82.9 / 87.7 (Liquid table) | v3 56.4 / 57.3 (Liquid table) | MRCR-v2 128K 19.1 / 25.4 | [primary card] |
| Gemma-4-12B / 26B-A4B / 31B | 77.2 / 82.6 / 85.2 | 78.8 / 82.3 / 84.3 | 72.0 / 77.1 / 80.0 | — / 91.4 / — | — | MRCR 43.4 / 44.1 / 66.4 | [primary card] |
| Nemotron-3-Nano-4B | n/r | 53.2 T | 51.8 T | 82.8 / 87.9 T (prompt) | v3 61.1 | RULER-128K 91.1 | [primary card] |
| Nemotron-3-Nano-30B-A3B | 78.3 | 73.0 | v6 68.3 | n/r (IFBench 71.5) | v4 53.8 | RULER-100 92.9 @256K, 86.3 @1M | [primary card] |
| Nemotron-Nano-9B-v2 | ~74 T | ~64 T | ~71 T | ~90 | v3 ~67 | RULER-128K ~79 | [secondary] |
| LFM2.5-8B-A1B | n/r | ~51 (aggregator) | n/r | 91.8 | v3 64.4 | n/r | [primary card]/[secondary] |
| gpt-oss-20b (high) | MMLU 85.3 | 71.5 | n/r | 86.7 (Liquid table) | n/r | — | [secondary] |
| Qwen3-30B-A3B-Thinking-2507 | ~80.9 | ~73.4 | v6 ~66 | ~88.9 (90.8 in Liquid table) | v3 ~72–73 | — | [secondary] |
| Qwen3-4B-Thinking-2507 | ~74 | ~66 | ~55 | ~87 | v3 ~71 | — | [secondary] |
| Jet-Nemotron-2B / 4B (base-style eval) | 39.0 / 44.2 | — | code avg 59.5 / 63.5 | — | — | LongBench avg 41.1 / 43.9 | [primary paper] |
| SmolLM3-3B, Phi-4-mini, MiMo-7B, MiniCPM4-8B, Falcon-H1-3B/7B, OLMo-3-7B, ERNIE-4.5, Ling-mini-2.0, Hunyuan-4B/7B, GLM-4-9B, Llama-3.x | all clearly below Qwen3.5 at matched size on MMLU-Pro/GPQA/LCB in 2026 cards and aggregators; not re-tabulated here | | | | | | [secondary] |

RULER is rarely reported for 2026 cards. Most use AA-LCR, LongBench-v2 or MRCR-v2. **Tailord must run RULER itself** (§4).

### 1.3 RTX 3090 / 3090 Ti decode speed

**Measured** (llama.cpp CUDA, mostly `-fa 1`, RTX 3090, token generation at the given context depth) — [hardware-corner RTX 3090 page](https://www.hardware-corner.net/gpu-llm-benchmarks/rtx-3090/) [primary measurement, build not stated]:

| Model (quant) | 4K | 32K | 128K |
|---|---|---|---|
| Qwen3-30B-A3B Q4_K | 153.6 | 87.2 | — |
| gpt-oss-20b MXFP4 | 147.5 | 112.6 | 62.2 |
| Gemma-4-26B-A4B Q4_K | 119.4 | 107.5 | 83.0 (64.4 @256K) |
| Qwen3-8B Q4_K | 115.3 | 67.9 | 28.1 |
| Qwen3.5-35B-A3B MXFP4 | 111.2 | 101.2 | 79.4 |
| Qwen3-14B Q4_K | 70.0 | 38.6 | — |
| Gemma-4-31B Q4_K | 34.7 | 31.4 | — |
| Qwen3.5-27B Q4_K | 33.5 | 31.0 | — |

Other data points:
- Jet-Nemotron-2B vs Qwen2.5-1.5B on an **RTX 3090 at 64K context: 684 vs 105 tok/s (6.5×)** [primary, [arXiv 2508.15884](https://arxiv.org/html/2508.15884v2)].
- 3090 megakernels: Qwen3.5-0.8B at 413 tok/s (Lucebox) vs 267 for llama.cpp; Qwen3-0.6B at 527 tok/s (MegaQwen) [secondary, see `03_megakernels_triton.md`].
- Qwen3.5-35B-A3B on a **3090 Ti**: ~54 tok/s on a TurboQuant fork, ~80–90 tok/s with MTP drafting [secondary, community smoke test; page now 401].

Hybrid/SWA models (Qwen3.5, Gemma 4) lose only ~10–30% from 4K to 128K. Full-attention models (Qwen3-8B, Qwen3-30B-A3B) lose 60–75%.

**Bandwidth ceiling estimate** for the rest [estimate]: tok/s ≤ 750 GB/s ÷ (active bytes per token at ~4.5 bpw). Measured Qwen3-8B (115) vs ceiling (~160) implies llama.cpp reaches **~70% of ceiling** for dense 4–9B models and **~30–40% for fine-grained MoE** (256 × 512-wide experts give poor GEMV efficiency). That MoE gap is a direct opportunity for Tailord kernels.

| Model | active B/token @4.5 bpw | ceiling tok/s | ×0.7 practical (dense) |
|---|---|---|---|
| Qwen3.5-0.8B | ~0.48 GB | ~1550 (overhead-bound in practice) | 400–550 with megakernel |
| Qwen3.5-2B | ~1.25 GB | ~600 | ~420 |
| Qwen3.5-4B | ~2.6 GB | ~290 | ~200 |
| Qwen3.5-9B | ~5.4 GB | ~140 | ~100 |
| Nemotron-3-Nano-4B | ~2.3 GB | ~330 | ~230 |
| Gemma-4-E4B (PLE off-GPU) | ~2.6 GB | ~290 | ~200 |
| LFM2.5-8B-A1B | ~0.85 GB | ~880 | MoE: ~300–400 |
| Qwen3.5-35B-A3B | ~1.7 GB (+ router/shared) | ~440 | measured 111 (25%) |

---

## 2. Retrofit / distillation methods: results and costs

H100-hour → local conversion [estimate]: H100 SXM ≈ 989 TFLOPS dense bf16 at ~40% MFU ≈ 400 TFLOPS effective. A6000 ≈ 155 TFLOPS at ~40% ≈ 60 effective. 3090 Ti ≈ 80 (FP32-acc) at ~40% ≈ 32 effective. **1 H100-h ≈ 6.5 A6000-h ≈ 12 3090Ti-h. Both local cards together ≈ 0.23 H100.**

| Method | What it does | Parent → result | Tokens | Compute reported | Quality retention | Speedup | ≤ 2 GPUs? | Source |
|---|---|---|---|---|---|---|---|---|
| **Puzzle** (NVIDIA) | Blockwise local distillation (BLD) of per-layer variants (GQA 8/4/2/1 KV, linear, no-op; FFN 100…10%, linear, no-op), then MIP selection under a measured hardware cost, then global KD (cosine hidden + KL logits) | Llama-3.1-70B → Nemotron-51B; Llama-3.3-70B → Super-49B; **Llama-3.1-8B → RTX 4090-optimized variant** | BLD 1B per block variant (0.25–0.5B tested; diminishing returns); GKD 45B (51B model); **3.7B → 98.8%, 0.72B → 97.8%** | not reported | 98.4% (51B) | 2.17× H100 FP8. **4090 variant: 5856 vs 3385 throughput for the 8B parent (1.73×), accuracy 73.98 vs 76.40 (96.8%); beats Llama-3.2-3B (70.36 at 5737)** | BLD is per-block → yes, block by block; GKD at 8B needs ≥ 2× A6000-class | [primary, arXiv 2411.19146v5](https://arxiv.org/html/2411.19146v5) |
| Puzzle extensions | Nemotron-Labs-3-Puzzle-75B-A9B (from Nemotron-3-Super), gpt-oss-puzzle-88B (from gpt-oss-120B) | MoE parents | — | — | — | — | no | [secondary, search results] |
| **Minitron** | Width/depth pruning by activation importance + logit-only KD | Nemotron-15B → 8B/4B; Llama-3.1-8B → 4B | ~94B (40× fewer than from scratch) | ~thousands H100-h | MMLU +16% vs from-scratch at 4B | ~2× vs parent | no | [secondary: arXiv 2407.14679, 2408.11796] |
| **Nemotron Elastic** | Router-learned multi-axis pruning (Mamba heads, d, FFN, depth) of a hybrid | Nano-9B-v2 → **Nemotron-3-Nano-4B** | 63B @8K + 150B @49K | not stated | IFEval 87.9 T, RULER-128K 91.1 | ~2× on Jetson Orin Nano (18 tok/s Q4) | no | [primary blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-4b) |
| **Jet-Nemotron PostNAS** | Freeze MLPs; search full-attn placement (once-for-all supernet), linear block (→ JetBlock = GDN + dynamic conv on V), then hardware-aware head/dim search; re-train | Qwen2.5-1.5B → Jet-2B; Qwen2.5-3B → Jet-4B | search 4 × 50B; final 50B + 350B | **10,168 H100-h search + 8,160 H100-h training** (≈ 120k A6000-h) | Beats parents (MMLU-Pro 39.0 vs 28.9) thanks to 400B extra tokens of math/code data | 47× decode @64K H100; **6.5× on RTX 3090 @64K** | **no** (search alone ≈ 66k A6000-h) | [primary](https://arxiv.org/html/2508.15884v2) |
| **HALO / HypeNet** | Convert to 25% attn + 75% Lightning-Attention RNN, new HyPE position scheme; hidden alignment → KD → long-ctx FT | **Qwen3-1.7B/4B/8B** | **2.3B** (1B KD + 1B long-ctx + stage-1) FineWeb-Edu | not stated | CSR 55.9 vs 58.5 teacher (95.6%); NIAH weaker ≤64K, much better ≥128K | 3.0× decode / 3.4× prefill @512K (A800) | **plausibly (1.7B)** | [primary, arXiv 2601.22156](https://arxiv.org/html/2601.22156) |
| **RADLADS** | Attention → RWKV-variant linear attn: weight transfer, hidden alignment, KL, short FT | Qwen2.5-7B/32B/72B | **350–700M** | 72B for < $2,000 | "close to teacher" | linear-time | yes for ≤ 7B [estimate] | [primary abstract, arXiv 2505.03005](https://arxiv.org/abs/2505.03005) |
| KL-guided layer selection | Pick which layers keep softmax attention via importance from a short training run, then RADLADS pipeline | various | small | — | better than uniform interleave | — | yes | [primary abstract, arXiv 2512.20569](https://arxiv.org/abs/2512.20569) |
| **LoLCATs** | Attention transfer (MSE to softmax outputs) + LoRA; sliding window + linear hybrid | Llama-3-8B, Mistral-7B, 3.1-70B/405B | **~40M** (8B) | 70B: 18 h on 8×H100 (~144 GPU-h); 405B: ~450 GPU-h | MMLU 52.8 vs 66.6 (Llama-3-8B), i.e. 79%; closes 78% of the gap at 70B/405B | linear decode | **yes** ("doable on a single 40GB GPU") | [primary, arXiv 2410.10254](https://arxiv.org/html/2410.10254) |
| **Liger** | Reuse K-projection to build gates (no new params) + LoRA; intra-layer hybrid "Liger attention" | 1B–8B (Llama-3) | **0.02% of pretraining tokens** (~0.02B) | small | ~93% | linear | **yes** | [primary abstract, arXiv 2503.01496](https://arxiv.org/abs/2503.01496) |
| **Mamba-in-the-Llama** | Init Mamba from attention projections, progressive distillation + SFT/DPO; spec-decoding for hybrids | Llama-3-8B-Instruct → 50%/25% attn hybrids | ~20B [secondary] | "academic GPU resources" (~8×A100, days) [secondary] | AlpacaEval-LC 29.6, MT-Bench 7.35, near-perfect NIAH at 20× train length | — | marginal | [primary abstract, arXiv 2408.15237](https://arxiv.org/abs/2408.15237) |
| **Llamba / MOHAWK** | 3-stage MOHAWK (matrix mixer alignment → hidden alignment → KD) into pure Mamba-2 | Llama-3.x 1B/3B/8B → Llamba | **< 0.1% of pretraining data** (~8–12B [secondary]) | — | "comparable" | higher throughput, edge-optimized | no for 8B | [primary abstract, arXiv 2502.14458](https://arxiv.org/abs/2502.14458) |
| **M1** | Distill reasoning transformer into Mamba hybrid, then SFT + RL | Llama-3.2-3B-class [secondary] | ~8B [secondary] | — | matches R1-distill models at same scale on AIME/MATH | >3× vs same-size transformer (vLLM) | no | [primary abstract, arXiv 2504.10449](https://arxiv.org/abs/2504.10449) |
| **RAD** | Use self-speculative decoding to find redundant attention layers → replace with SSM → targeted self-distillation | small transformers | small | small | student *exceeds* parent on math/code ("born-again") | — | **yes** | [primary, arXiv 2505.22135](https://arxiv.org/abs/2505.22135) |
| **X-EcoMLA** | Upcycle attention into MLA via SVD init + KD | Llama-3.2-1B-Instruct | **3.6B (6.4× KV) / 7B (10.6×)** | **70 / 140 MI300 GPU-h** | 100% / > 99.9% | KV ÷ 6.4–10.6 | **yes** (~1–2 weeks on one A6000 [estimate]) | [primary abstract, arXiv 2503.11132](https://arxiv.org/abs/2503.11132) |
| **MHA2MLA** | Partial-RoPE removal + joint SVD of K/V → MLA | Llama-2-7B, others | 0.3–0.6% of pretraining data | — | −0.5% LongBench at −92% KV | KV ÷ 12.8 | 7B marginal; 1–2B yes | [primary abstract, arXiv 2502.14837](https://arxiv.org/abs/2502.14837) |
| **TransMLA** | GQA → MLA conversion (DeepSeek-compatible) | Llama-2-7B | **6B** FT | — | recovers to original | 10.6× @8K (KV −93%) | no for 7B | [primary abstract, arXiv 2502.07864](https://arxiv.org/abs/2502.07864) |
| **Zebra-Llama** | MLA + Mamba-2 hybrid via SVD/projection init → layer-wise alignment → KD (8B teacher) → SFT/DPO | Llama-3.2-1B/3B, 3.1-8B | **7–11B** | not stated (AMD MI300) | +7% few-shot vs Minitron-8B with 8× fewer tokens | KV ÷ 25/50/36; 1.4–3.3× vs MambaInLlama | 1B: borderline | [secondary, arXiv 2505.17272](https://arxiv.org/pdf/2505.17272v2); code [AMD-AGI/AMD-Hybrid-Models](https://github.com/AMD-AGI/AMD-Hybrid-Models) |
| Upcycling dense → MoE | Copy FFN into experts (+ fine-grained splitting), continue pretraining | Qwen-1.8B → Qwen1.5-MoE-A2.7B; Nemotron-4-15B → 8E2 MoE | **~1T** (NVIDIA) | very large | MMLU 65.3 → 67.6 (NVIDIA) | — | **no**; and the wrong direction for a 24 GB card | [secondary, arXiv 2410.07524] |
| Hymba | Parallel attn + SSM heads, meta tokens | trained from scratch (1.5T) | — | — | — | — | no; not a retrofit | [secondary, arXiv 2411.13676] |
| Expert pruning (REAP etc.) | Router-weighted expert-activation pruning, one-shot (+ optional healing) | Qwen3-30B-A3B, GLM-4.5-Air, Qwen3-Coder-480B | calibration only (~10–100M) | GPU-hours | near-lossless at 25%; degrades at 50% esp. on coding | memory ÷ 1.3–2; decode bytes ~unchanged | **yes** | [secondary, arXiv 2510.13999] |

**Methods with published ≤ 2-GPU results:** LoLCATs (LoRA stage on one 40 GB GPU), Liger, RAD, X-EcoMLA at 1B (70 MI300-h ≈ 1 GPU × 3 days), and RADLADS at 7B (cost implies a few GPU-days) [estimate]. None of these publish a 3090/A6000 run. **Puzzle's own 4090 variant** (8B parent) is the closest published analogue to Tailord track A. It shows **~1.7× throughput at ~97% retention** from block reshaping alone, with no change of mixer type.

**Lessons for Tailord:**
1. Weight-reusing initialization is mandatory: attention → linear via Q/K/V/O reuse, SVD → MLA, pruned widths by importance.
2. Hidden-state alignment before KD saves most of the token budget.
3. Puzzle ablation: **LM loss hurts; cosine hidden + KL logits is best.**
4. Freezing MLPs (Jet-Nemotron) makes ≥ 4B students trainable in 48 GB.
5. Converted hybrids are weakest on short-context retrieval and NIAH ≤ 64K (HALO) and on MMLU-style knowledge (LoLCATs −14 MMLU at 40M tokens). Budget long-context and retrieval evals explicitly.
6. Quality *gains* beyond the parent (Jet-Nemotron, RAD) come from extra domain data, not from the architecture.

---

## 3. Distillation data and KD recipe

### 3.1 Open corpora

| Dataset | Size | License | Use | Source |
|---|---|---|---|---|
| FineWeb-Edu | 1.3T tok (score ≥ 3); 5.4T (≥ 2) | ODC-By | Main KD text; HALO used its 10B subset | [secondary, HF `HuggingFaceFW/fineweb-edu`] |
| DCLM-baseline | ~4T tok | CC-BY-4.0 | General web diversity | [secondary, arXiv 2406.11794] |
| Nemotron-CC (v1/v2) + Nemotron-CC-Math, Nemotron pretraining datasets | 6.3T (v1: 4.4T real + 1.9T synthetic); later releases add math/code | NVIDIA data agreement / CC terms | Jet-Nemotron stage 1 used Nemotron-CC + Redstone-QA | [primary via Jet paper]/[secondary] |
| Puzzle "Distillation Mix" | 224B from FineWeb, Dolma, Buzz-V1.2 | mixed | Template for a KD mix | [primary Puzzle] |
| MegaMath, SmolLM-Corpus (FineMath, Stack-Edu, Cosmopedia) | 100s of B | ODC-By / mixed | Math/code share (Jet stage 2) | [primary via Jet paper] |
| SmolTalk / SmolTalk2 | ~1M+ convs | Apache-2.0 | Chat-format KD | [secondary] |
| Tulu 3 SFT mix | ~939k | ODC-By | IF / chat / tool | [secondary] |
| OpenThoughts3 | 1.2M reasoning traces | Apache-2.0 | Thinking-mode transfer (sequence-KD) | [secondary] |
| Nemotron-Post-Training v1–v3 | millions of samples incl. tool use | CC-BY-4.0 (mostly) | Matches how Nemotron-3-Nano-4B was distilled (stage 1 = 70% post-training data) | [primary blog]/[secondary] |

### 3.2 Recipe best practices

1. **Same-tokenizer logit KD, forward KL, temperature 1, no CE term** for retrofits (Puzzle ablation [primary]; the Minitron "logit-only KD" finding [secondary]). Add a **cosine hidden-state loss** at block outputs during early GKD, and **MSE on mixer outputs** for the attention → linear stage (LoLCATs/RADLADS/HALO stage 1).
2. **Offline sparse logits.** Store the teacher's top-k (k = 32–128) log-probs plus the residual mass. Use the randomly sampled variant to avoid top-k bias ("Sparse Logit Sampling", arXiv 2503.16870 [secondary]). Storage ≈ k × 6 B/token, so **k = 64 → ~384 GB per 1B tokens** [estimate]. This lets the 3090 Ti act as a teacher-logit server while the A6000 trains.
3. **Data matches the target use.** Instruct/thinking parents need ~30–70% chat/reasoning data in the KD mix, or the student loses post-training behaviors (Nemotron-3-Nano-4B stage 1: 70% post-training / 30% pretraining [primary]). Then run a short **sequence-level KD / SFT** on teacher generations (OpenThoughts3-style traces regenerated by the teacher) for thinking mode.
4. **Length curriculum.** Stage 1 at 2–4K tokens, then a ~0.5–1B-token long-context stage at 16–64K (HALO stage 3; Nemotron Elastic stage 2 at 49K) to restore NIAH/RULER.
5. **Teacher choice.** Use one size up within the same family (Qwen3.5-9B → 4B student). The capacity-gap literature says students learn worse from much larger teachers at small token budgets ("distillation scaling laws", arXiv 2502.08606 [secondary]). Self-distillation (teacher = unmodified parent) is the default for structural retrofits.
6. **QAT/QAD last.** Distill into the target bit-width (INT4 g128 or INT8 for the 3090 Ti) with the bf16 parent as teacher, for 0.1–0.5B tokens. ParetoQ-class 2-bit needs ≥ 10B (PLAN M1).

---

## 4. Evaluation harnesses: what runs locally on one GPU

Runtimes [estimate] assume a 4B model served by vLLM or SGLang in bf16 on the 3090 Ti or A6000 at ~1.5–3k generated tok/s (batch 32–64), with thinking budgets capped at 8K. GDN/Mamba models need FLA/causal-conv Triton kernels, which run on sm_86. Check vLLM version support for `qwen3_5` and `nemotron_h` before relying on it.

| Harness | Tasks for Tailord | Local cost (4B) | Notes |
|---|---|---|---|
| **lm-evaluation-harness** (EleutherAI) | MMLU, MMLU-Pro, ARC, HellaSwag, PIQA, Winogrande, GSM8K, IFEval, LongBench, RULER task group, NIAH | Log-likelihood suite (CSR + MMLU) ≈ 15–30 min. MMLU-Pro 5-shot CoT (12k q) ≈ 1–2 h. IFEval (541) ≈ 5 min | `--model vllm` backend; the standard for base-model retention tracking |
| **lighteval** (HF) | Same plus GPQA, AIME, MATH-500, LCB (code gen) with SmolLM3-style configs | GPQA-D (198 q, thinking) ≈ 15–30 min; AIME ≈ 30 min | Good for post-trained/thinking evals; vLLM backend |
| **EvalPlus** | HumanEval+, MBPP+ | ≈ 10–20 min | Sandboxed exec; cheap code sanity check |
| **LiveCodeBench** (official repo) | LCB v5/v6 code generation | ≈ 1–3 h (subset by date window: 2–4 h total with thinking) | Pin the date window to avoid contamination drift |
| **RULER** (NVIDIA) | 13 tasks × lengths 4K–128K | 100 samples/task: 4–32K ≈ 1–2 h; 64K ≈ 2 h; 128K ≈ 3–6 h (prefill-bound; 4B bf16 at 128K fits in 24 GB only for hybrids) | Run 4K/16K/64K by default and 128K for finalists only |
| **BFCL** (gorilla) | v3 AST/exec categories (~4.4k) | ≈ 30–60 min | v4 web-search/memory categories need external APIs; use v3 + v4 offline subsets |
| IFBench / tau2 | optional | minutes / needs a user-simulator LLM | skip in the inner loop |

**Recommended inner-loop gate (≤ 45 min on one GPU):** lm-eval log-likelihood CSR + MMLU (5-shot), GSM8K (CoT, 500), IFEval, HumanEval+, RULER-NIAH/VT at 4K/16K/32K (50 samples), and a held-out KD-loss/perplexity check.

**Finalist gate (≈ 1 GPU-day):** MMLU-Pro, GPQA-D, LCB v6 window, BFCL v3, full RULER to 128K, and AIME/MATH-500 in thinking mode.

---

## 5. Ranked shortlist for `Tailord_3090ti_txt` and costed local retrofit recipes

**Cost model [estimate].**
- Training FLOPs per token ≈ 6·N_trainable-path + 2·N_teacher (online teacher). Frozen layers still cost ~4·N for backward-through-activations, so 6·N_student is used throughout.
- A6000 at 60 TFLOPS effective; 3090 Ti at 32 TFLOPS effective for training, or used as the teacher-logit server.
- Tokens per day: a 3B student with a 4B online teacher costs (18 + 8) GFLOP/token, giving 60e12/26e9 ≈ **2.3k tok/s ≈ 200M tok/day on the A6000**. With offline teacher logits from the 3090 Ti it reaches ≈ **3.3k tok/s ≈ 290M tok/day**.
- All figures are exclusive-use. Scale by the actual share; both cards were 98% busy at plan time (PLAN §P0).

### Rank 1 — **Qwen3.5-4B (student parent) with Qwen3.5-9B as teacher**

*Why:*
- Apache-2.0, base and instruct released [primary], and it is the best quality per decode byte in the ≤ 5B class (MMLU-Pro 79.1, GPQA 76.2, LCB 55.8, IFEval 89.8).
- Already hybrid (24 GDN + 8 attention, 4 KV heads), so KV is small (8 layers × 2 × 4 × 256 × 2 B ≈ **32 KB/token** → 128K context ≈ 4 GB at bf16 [estimate]).
- MTP head included.
- Same tokenizer as the teacher.

*What to retrofit:*
- The 248K-vocab LM head (14% of bytes).
- Per-layer FFN widths and GDN head counts (Puzzle search space adapted to GDN).
- Which of the 8 attention layers become SWA, GDN, or no-op.
- INT4/INT8 mixed precision from the 3090 Ti cost model.
- MTP depth.

| Step | What | Tokens | A6000-h | 3090 Ti-h | Notes |
|---|---|---|---|---|---|
| 0 | Baselines: Qwen3.5-4B/2B/9B at bf16/INT8/INT4 on the 3090 Ti (llama.cpp, vLLM, Tailord megakernel); inner + finalist evals | — | 4 | 30 | Defines the Pareto front to beat |
| 1 | Vocab trim / LM-head factorization (keep tokens covering ≥ 99.99% of the KD mix; ~100–150K) + short heal | 0.1B | 10 | — | ~5–8% decode-byte saving at 4B, ~15–20% at 2B [estimate] |
| 2 | BLD library: for each of 32 layers, ~5 variants (FFN 100/75/50/25%, GDN heads 32→16, attn → SWA/GDN/no-op), trained in parallel off one teacher forward per layer group | 0.25B per variant | ~150 | (teacher fwd) 20 | Puzzle used 1B; 0.25–0.5B showed diminishing-return curves [primary] |
| 3 | MIP / Tailord search on 3090 Ti *measured* block latencies (persistent-kernel costs, INT4/INT8 per block) | — | CPU | 20 (block microbench) | Targets: 1.5× decode at ≥ 97% retention, or matched speed at higher quality |
| 4 | GKD, cosine + KL, teacher = Qwen3.5-4B (self) for the first 0.5B, then Qwen3.5-9B logits (offline top-64, generated on the 3090 Ti at INT8) | 1.5–2B (incl. 30–50% chat/reasoning + 0.3B at 32K) | 120–170 | 100–150 (logit gen) | Puzzle: 97.8% at 0.72B, 98.5% at 2.9B |
| 5 | QAD to INT4 g128 (W4A16) with bf16 teacher; MTP head re-fit | 0.3B | 30 | — | |
| 6 | Finalist evals + 3090 Ti measurements | — | 4 | 30 | Gate G5 |
| **Total** | | **~2.3–2.8B** | **~320–370 (13–15 days)** | **~200–250** | **≈ 2.5–3 weeks wall clock if both cards are exclusive; ~USD 0 cash; ≈ 55 H100-h equivalent** |

*Memory:* a 3–4B student with bf16 weights + bf16 grads + 8-bit AdamW is ≈ 6–8 B/param, i.e. 24–32 GB plus activations with checkpointing, which fits the A6000. Alternatively freeze FFNs as Jet-Nemotron does.

*Expected* [estimate]: 1.3–1.8× decode tok/s over Qwen3.5-4B-INT4 on the 3090 Ti at 95–98% benchmark retention. This is consistent with Puzzle-4090 (1.73× at 96.8%).

*Risks:*
- Puzzle has not been published for GDN layers, so BLD for recurrent blocks needs state-carrying chunks: train on sequences, not single-token blocks.
- Thinking-mode quality is sensitive to the KD data mix.

### Rank 2 — **Qwen3.5-35B-A3B-Base (+ Qwen3.6-35B-A3B as teacher/behavior target)**

*Why:*
- Highest quality that runs on the card: 3.6-A3B scores MMLU-Pro 85.2, GPQA 86.0, LCB v6 80.4 [primary].
- Already 3:1 GDN hybrid with 2 KV heads (~20 KB/token KV over 10 layers [estimate]).
- Measured 111 tok/s on a 3090 at 4K, still 79 at 128K [primary measurement].
- But 35B at 4.5 bpw ≈ 19.7 GB leaves only ~3 GB for KV, activations and CUDA context, and llama.cpp reaches only ~25% of the bandwidth ceiling.
- The retrofit is about **fitting at higher precision / longer context, and making the MoE kernel-friendly**.

| Step | What | Tokens | A6000-h | 3090 Ti-h | Notes |
|---|---|---|---|---|---|
| 0 | Baselines (llama.cpp MXFP4/Q4_K, vLLM AWQ, Tailord MoE GEMV); evals | — | 4 | 40 | |
| 1 | Expert-usage + REAP-style saliency on a mixed calibration set; load 4-bit NF4 on the A6000 (~20 GB) | 0.05–0.1B fwd | 15 | — | |
| 2 | Prune 256 → 160–192 experts/layer (−25–37%), optionally merge low-saliency experts; optionally reduce top-k 8 → 6 with router re-calibration | — | 2 | — | Fits ~13–15 GB at 4 bits → room for INT8 attention/GDN/shared expert and 128K KV |
| 3 | Healing self-KD: frozen 4-bit experts, train routers + norms + LoRA (r 64) on attention/GDN/shared expert; teacher = unpruned Qwen3.6 (offline top-64 logits on the 3090 Ti at 4-bit) | 0.3–0.5B | 50–80 | 60–100 | ~18 GFLOP/token through 3B active [estimate] |
| 4 | Mixed-precision QAD (hot experts and shared expert INT8, cold INT4/INT3) | 0.1–0.2B | 20 | — | Bit allocation from the 3090 Ti cost model |
| 5 | Evals + measurements | — | 4 | 40 | |
| **Total** | | **~0.5–0.8B** | **~95–125 (4–5 days)** | **~140–180** | **≈ 1–1.5 weeks; ≈ 18 H100-h equivalent** |

*Expected* [estimate]: 97–99% retention at −25% experts (REAP-class results [secondary]); decode speed set mostly by Tailord MoE kernels (target 2–3× over llama.cpp's 111 tok/s, given that it runs at 25% of ceiling).

*Caveats:*
- Qwen3.6 has no public base checkpoint (HF 401), so prune Qwen3.5-35B-A3B-Base for structure and use the 3.6 instruct model only as the logit teacher. Both share the tokenizer and architecture [primary config].
- Alternatively prune 3.6 instruct directly and heal on chat data.
- Architectural search freedom is limited (expert count, top-k, precision, MTP depth, attention-layer mixer). This is a **"quality ceiling" baseline**, not the place to explore new mixers.

### Rank 3 — **Qwen3-1.7B-Base → Qwen3-4B-Base dense: PostNAS/HALO-style hybrid conversion (pipeline-validation track)**

*Why:*
- Full-attention dense parent (Apache-2.0, base released) with **published conversion comparators on the same lineage**: HALO/HypeNet (Qwen3-1.7B/4B/8B, 2.3B tokens [primary]) and Jet-Nemotron (Qwen2.5-1.5B/3B [primary], 6.5× on a 3090 at 64K).
- This is where an Tailord-chosen mixer layout (GDN / JetBlock / SWA / full placement per the 3090 Ti cost model) can be shown to beat a known recipe at a known cost.
- Weakness: absolute quality is below Qwen3.5 at the same size. Qwen3.5-2B-Base can replace Qwen3-1.7B as a second instance (convert its 6 attention layers and re-tune GDN dims).

| Step | What | Tokens | A6000-h (1.7B / 4B) | 3090 Ti-h | Notes |
|---|---|---|---|---|---|
| 0 | Baselines incl. Jet-Nemotron-2B (NC license, eval only) and HypeNet if released | — | 3 | 20 | |
| 1 | Layer selection replacing PostNAS supernet: KL-guided importance (arXiv 2512.20569) or RAD self-spec redundancy, scored with 3090 Ti latency; keep 2–4 full-attn layers, + SWA | 0.05B | 10 / 25 | 10 | Replaces 808 H100-h of once-for-all search with ~hours |
| 2 | Init GDN/JetBlock from Q/K/V/O (Mamba-in-Llama/LoLCATs style); freeze MLPs; stage-1 mixer-output MSE + hidden alignment | 0.2B | 12 / 30 | — | |
| 3 | KD (KL, top-64 offline logits from the unmodified parent on the 3090 Ti), MLPs unfrozen in the last 30% | 1B | 60 / 150 | 30 / 70 | HALO stage 2 |
| 4 | Long-context FT at 16–64K | 0.5–1B | 40 / 100 | — | HALO stage 3; NIAH ≤ 64K is the known weak spot |
| 5 | INT4/INT8 QAD + evals | 0.2B | 15 / 35 | 30 | |
| **Total** | | **~2–2.5B** | **~140 (6 d) / ~340 (14 d)** | **~90 / ~130** | **1.7B ≈ 1 week, 4B ≈ 2.5 weeks; ≈ 22 / 52 H100-h eq.** |

*Expected* [estimate]: 93–97% retention on CSR/MMLU (HALO 95.6% CSR), better than parent beyond 64K, and 3–6× decode at ≥ 32K on the 3090 Ti (Jet-Nemotron 6.5× at 64K). Short-context gains are smaller (1.1–1.5×) because MLP bytes dominate at 4K.

### Alternates (not ranked)

- **Nemotron-3-Nano-4B.** Mamba-2 hybrid with only 4 attention layers, RULER-128K 91.1, permissive NVIDIA license [primary]. A good second hybrid parent with fully released Nemotron data. Drawback: weaker GPQA/LCB than Qwen3.5-4B.
- **Gemma-4-E4B.** Apache, 35 SWA(512) + 7 global, 18 KV-shared layers, PLE (embeddings can live in host RAM: relevant to `Tailord_3090ti_txt_ram`) [primary]. Its 262K vocab has the same LM-head problem.
- **LFM2.5-8B-A1B.** 1.5B active, conv hybrid, IFEval 91.8 [primary], but the custom `lfm1.0` license.
- **gpt-oss-20b.** Strong, 148 tok/s on a 3090, but no base checkpoint and MXFP4-only weights.
- **SmolLM3 / OLMo-3.** Fully open data, so the right **from-scratch proxy** references for P4 calibration, not parents.

### Not recommended

- Dense ≥ 9B parents for local retrofit (Qwen3.5-9B, GLM-4-9B, MiMo-7B, Nemotron-Nano-9B-v2): a 9B student is ~2.3× the cost of rank 1, and full fine-tuning does not fit 48 GB.
- Dense → MoE upcycling (≈ 1T tokens).
- Full Jet-Nemotron PostNAS reproduction (≈ 120k A6000-h).
- 27–31B dense models: ~34 tok/s on a 3090; bandwidth-bound by construction.

---

## 6. Open items / verification to-dos

1. Confirm vLLM/SGLang/llama.cpp support and sm_86 kernel performance for `qwen3_5`, `qwen3_5_moe` and `nemotron_h` on the 3090 Ti, and pin versions.
2. Pull exact Qwen3.5 *base* benchmark tables (only post-trained numbers were checked here) and run our own base-model lm-eval baselines. Vendor numbers use thinking mode and are not comparable to base-model KD tracking.
3. Read the full HALO paper for GPU-hours, and the REAP and Zebra-Llama papers for token/GPU costs. Their entries above are partly [secondary].
4. Measure actual A6000 KD throughput with FLA GDN kernels: Triton GDN chunked kernels on Ampere may run well below 60 TFLOPS effective, which would lengthen all schedules.
5. Check the Jet-Nemotron `ncslv1` terms (non-commercial: eval/reference only) and the Falcon / LFM / Hunyuan license terms before any derivative release.
6. Re-measure the hardware-corner 3090 numbers on our 3090 Ti with a pinned llama.cpp build (`llama-bench -fa 1 -ngl 99 -d 4096,32768,131072`).
