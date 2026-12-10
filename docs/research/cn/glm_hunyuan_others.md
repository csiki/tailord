# Chinese LLM architectures II: Zhipu GLM, Tencent Hunyuan, Baidu ERNIE, Xiaomi MiMo, Meituan LongCat, OpenBMB MiniCPM, InternLM, Baichuan, Yi/01.AI, iFlytek

Compiled 2026-10-28 for Tailord (target: RTX 3090 Ti, 24 GB, sm_86, ~1008 GB/s, no FP8). Companion operator file: `glm_hunyuan_others_ops.yaml`.

**Method.** I downloaded the arXiv PDFs and converted them to text with `pdftotext`, then read the architecture and ablation sections directly. I pulled `config.json` from Hugging Face for every open checkpoint discussed (44 configs, fetched 2026-10-28) and also read the tech-report PDFs on GitHub and Baidu.

**Tags.**
- **[primary]** means read from the paper, config, or report itself.
- **[secondary]** means it comes from model cards, aggregators, or memory and was not re-checked.
- **[estimate]** means my own arithmetic.

Unless noted, KV/state sizes are bf16 per token, summed over all layers.

---

## 0. Executive summary

1. **Best small parents for a 24 GB GPU:**
   - **MiniCPM4/4.1-8B**:
     - GQA 32q/2kv, so the KV cache is only 32 KB/token.
     - Trained with μP, WSD and 8T tokens.
     - InfLLM-v2 sparse attention with measured RTX 4090 speedups.
     - Full recipe published.
   - **MiniCPM-SALA (9B)**: a sparse + linear hybrid. Primary evidence shows 1M-token context on an RTX 5090.
   - **MiMo-7B-Base**: 25T tokens, a ready MTP draft head with about 90% acceptance, and the strongest reasoning base at 7B.
   - **GLM-4-9B-0414**: GQA 32/2.
   - **Hunyuan 0.5/1.8/4/7B**: GQA + QK-norm, 256K context.
   - **ERNIE-4.5-0.3B**: a draft model.
   - **MoE models that fit in 24 GB at 4 bit**:
     - GLM-4.7-Flash (30B-A3B, MLA)
     - ERNIE-4.5-21B-A3B
2. **New operators vs `02_op_catalog.yaml`:**
   - InfLLM-v2 dense↔sparse switchable block attention
   - IndexCache/IndexShare (reuse DSA top-k across layers)
   - N-gram hashed embedding as a sparsity axis (LongCat-Flash-Lite)
   - Shortcut-connected MoE (ScMoE) as a standalone op
   - K/V temporal short conv (Baichuan-M1)
   - HyPE (RoPE on the linear layers, NoPE on the sparse layers)
   - SimpleGDN (parameter-free linearization)
   - MLA-256 (head_dim 256, fewer heads; better decode cost)
   - Weight-shared multi-step MTP (GLM-5)
   - Elastic depth/width/top-k MoE (ERNIE 5)
   - CCQ 2-bit weight format
   - BitCPM ternary QAT
   - Gated MLA + DSA + iHC hyper-connections (Hy4)
   - Hunyuan recycle routing and expert-specific LR (training-only)
3. **Corrections to `02_llm_architectures.md` §3.5–3.7** (details in §9):
   - GLM-5 layer count: the report says 80, the config says 78.
   - Hy4 is now config-verified. It is MLA (gated) + DSA + IndexCache + iHC (4 streams) + learnable sink.
   - Hunyuan-A13B and the small Hunyuan models **do not use CLA** (`use_cla: false`). Only Hunyuan-Large does.
   - TurboS layer split is exact: 57 Mamba2 + 7 attention + 64 FFN.
   - MiMo-V2-Flash has 39 SWA + 9 GA layers, not "5:1 with first global" counted naively.
   - Each LongCat-Flash "layer" holds 2 MLA blocks, 2 dense FFNs and 1 ScMoE.
   - ERNIE 2-bit quantization is "near-lossless", not "lossless". The −2.25 avg on DeepSeek-V3 at 2.06 bpw is measured.

---

## 1. Zhipu AI / Tsinghua (GLM)

### 1.1 ChatGLM / GLM-4-9B (Jun 2024)

- **Paper.** "ChatGLM: A Family of LLMs from GLM-130B to GLM-4 All Tools", arXiv:2406.12793. https://arxiv.org/abs/2406.12793. Verified Y.
- **Recipe [primary].**
  - No bias except QKV.
  - RMSNorm + SwiGLU.
  - RoPE extended to a 2D form for GLM's blank-infilling.
  - GQA.
  - GLM-4 pretrained on about 10T tokens (mostly zh/en).
- **GLM-4-9B-0414 config [primary].**
  - 40 layers, d = 4096, 32q / 2kv heads, head_dim 128, FFN 13696.
  - `partial_rotary_factor` 0.5, `attention_bias` true, vocab 151552.
- **[estimate]**
  - KV = 2·2·128·2 B·40 = **40 KB/token**.
  - Weights ≈ 9.4B → 18.8 GB bf16, about 53 tok/s ceiling at batch 1 on the 3090 Ti; about 5 GB at int4, about 190 tok/s ceiling.
- **Relevance:** a solid dense baseline with very low KV. GLM-Z1-9B (reasoning) shares this backbone [secondary].

### 1.2 GLM-Edge (Nov 2024)

- **Source.** HF configs `THUDM/glm-edge-{1.5b,4b}-chat`. No paper. Verified config only.
- **1.5B [primary]:** 28 layers, d = 2048, 16q/4kv, FFN 6144, tied embeddings, vocab 59264, full RoPE, 8K context.
- **4B [primary]:** 40 layers, d = 3072, 24q/6kv, FFN 8192, untied.
- **Assessment:** plain Llama-style models. The small vocabulary (59K) is notable for edge use. Low architectural novelty.

### 1.3 GLM-4.5 / 4.5-Air / 4.6 / 4.7 (Jul–Dec 2025)

- **Paper.** "GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models", arXiv:2508.06471. https://arxiv.org/abs/2508.06471. Verified Y.

**Table 1 [primary]:**

| | GLM-4.5 | GLM-4.5-Air |
|---|---|---|
| total / active | 355B / 32B | 106B / 12B |
| dense / MoE / MTP layers | 3 / 89 / 1 | 1 / 45 / 1 |
| hidden d | 5120 | 4096 |
| dense FFN / expert FFN | 12288 / 1536 | 10944 / 1408 |
| head_dim, #heads, #KV heads | 128, **96**, 8 | 128, **96**, 8 |
| experts / active / shared | 160 / 8 / 1 | 128 / 8 / 1 |
| QK-norm | yes | no |

**Design claims [primary]:**
- "Reduce the width (hidden dimension and number of routed experts) … and increase its height (number of layers), as we found that deeper models exhibited better reasoning capacity."
- 2.5× more heads (96 at d = 5120) "does not improve training loss … [but] consistently improves performance on reasoning benchmarks such as MMLU and BBH." No numeric table is given.
- GQA with partial RoPE (config: 0.5), loss-free balance routing, sigmoid gates, and one MoE MTP layer.
- Pretraining: 23T tokens.
- Optimizer: Muon (momentum 0.95, update RMS 0.2) on everything except embeddings, biases and RMSNorm weights.
- Routing bias update rate 0.001 for the first 15T tokens, then 0.0.
- MTP loss weight 0.3 for the first 15T tokens.

**GLM-4.6 / 4.7 [primary, config]:** identical architecture to GLM-4.5. Only the context changes (`max_position_embeddings` 202752).

**GLM-4.7-Flash [primary, config] (`Glm4MoeLiteForCausalLM`):**
- MoE with **MLA**: 47 layers, d = 2048, 20 heads, q_lora 768, kv_lora 512, qk_nope 192, rope 64, v_head 256.
- Experts: 64 routed (f_e = 1536), top-4, 1 shared, 1 dense first layer, 1 MTP layer.
- About 30B-A3B according to the GLM-5 report ("a 30B-A3B MoE model", IndexCache §4).

**Relevance:**
- GLM-4.7-Flash at int4 is about 15–16 GB [estimate] and fits in 24 GB.
- With about 3B active, bandwidth allows roughly 150–250 tok/s [estimate].
- MLA KV = (512 + 64)·2 B·47 = **54 KB/token** [estimate].
- It is the only small Zhipu MoE with MLA.

### 1.4 GLM-5 / 5.1 / 5.2 (Feb–2026)

- **Paper.** "GLM-5: from Vibe Coding to Agentic Engineering", arXiv:2602.15763 (v2 24 Feb 2026). https://arxiv.org/abs/2602.15763. Verified Y.

**Scale [primary]:**
- 744B total / 40B active, 256 experts.
- The report says it "reduces its layer count to 80". The **HF config says `num_hidden_layers: 78`** plus 1 MTP layer and `first_k_dense_replace: 3`. The discrepancy is unexplained; use the config.
- 28.5T tokens.
- Mid-training context stages: 32K (1T tokens), 128K (500B), 200K (50B).

**MLA + Muon Split [primary, Table 1].** These are evaluations of a smaller model trained with Muon:

| variant | HellaSwag | MMLU | C-Eval | RACE | BBH | GSM8K | HumanEval |
|---|---|---|---|---|---|---|---|
| GQA-8 | 77.3 | 61.2 | 60.0 | 79.6 | 53.3 | 47.6 | 38.5 |
| MLA (576-d latent) | 77.3 | 61.5 | 59.7 | 77.8 | 48.9 | 46.2 | 33.5 |
| MLA + Muon Split | 77.8 | 62.5 | 62.1 | 79.9 | 51.8 | 45.0 | 36.7 |
| MLA-256 + Muon Split | 77.4 | 62.0 | 59.9 | 79.6 | 51.3 | 47.5 | 36.6 |

- **Muon Split:** orthogonalize the up-projections W_UQ, W_UK and W_UV *per head* instead of as whole matrices. With it, "attention logits … remain stable … without any clipping".
- **MLA-256:** head_dim raised from 192 to 256 and heads cut by 1/3 (DeepSeek's 96-head layout → 64). Training FLOPs and params are unchanged but decode compute drops. It matches MLA quality.
- **Config:** 64 heads, qk_head_dim 256 (nope 192 + rope 64), v_head 256, q_lora 2048, kv_lora 512.

**Weight-shared MTP [primary, Table 2]:**
- Three MTP steps share one set of parameters during training.
- Accept length with 4 speculative steps: **2.76 vs 2.55 for DeepSeek-V3.2**.

**DSA [primary, Table 3]:**
- Adopted by continued pre-training: 1000-step indexer warm-up (14 × 202,752-token sequences, LR 5e-3), then 20B tokens of sparse adaptation, versus 943.7B for DeepSeek-V3.2.
- MLA → DSA results:
  - MQ-NIAH-128k: 100 → 100
  - MV-NIAH: 95.5 → 97.0
  - SQuAD-128k: 79.7 → 86.0
  - HotpotQA-128k: 66.3 → 63.0
- Claimed "roughly 1.5–2×" attention compute reduction on long sequences.

**Efficient-attention ablation on GLM-9B [primary, Tables 4–5].** This is directly useful to Tailord:
- Baseline: 40-layer GQA with 128K context.
- **Training-free** 1:1 SWA (window 4096), RULER 4K→128K:
  - full: 95.19 / 93.67 / 92.01 / 91.09 / 85.35 / 75.28
  - fixed interleave: 94.87 / 54.02 / 25.89 / 12.61 / 8.32 / 6.51
  - **beam-searched SWA pattern** (searched at 16K only; beam 8, 2 layers per step, about 10 steps): 95.78 / 92.54 / 88.92 / 82.52 / 70.23 / 53.95
  - Searched pattern: `SFSSFFSSSFFFFSSFSFFFFFFSFSFSSFSSFSFSSFSSS`
- **After 190B tokens at 64K** (1:1 efficient:full), RULER 64K/128K in the order the table lists:
  - SWA-interleave 65.94 / 44.93
  - SWA-pattern 83.72 / 69.59
  - GDN 76.76 / 64.00
  - SimpleGDN 81.76 / 67.03
  - Full baseline: 85.35 / 75.28
- **RepoQA@128K:**
  - Full: 65.83
  - Others, in table order: 39.33 / 51.17 / 56.17 / 58.50
- **HELMET-ICL@128K:** SimpleGDN 81.84 beats full (77.36).
- **SimpleGDN** is a new operator: GDN with the conv1d and explicit gates removed, reusing the pretrained Q/K/V projections directly.
- **Conclusion [primary]:** all of these "incur an inherent accuracy gap" on fine-grained retrieval, while DSA is "lossless by construction".
- Caveat: the pdftotext table layout makes the row order slightly uncertain. The order above follows the table header.

**DSA on GLM-4.7-Flash (30B-A3B, MLA) [primary, Table 6], RULER 4K→128K:**
- Base: 97.44 / 96.72 / 95.83 / 92.96 / 85.34 / 79.21
- Indexer-warmup only: 79.21 → 71.35 at 128K
- After 150B joint tokens: 96.77 / 96.25 / 96.69 / 93.45 / 87.06 / **78.86**

**RL notes [primary]:**
- The indexer is frozen during RL.
- `torch.topk` (deterministic) is preferred over the non-deterministic CUDA top-k for RL stability.

**GLM-5.1 [primary, config]:** identical architecture to GLM-5.

**GLM-5.2 [primary, config]:**
- Adds `index_topk_freq: 4`, `index_skip_topk_offset: 3`, `indexer_types`: **21 "full" + 57 "shared"** (pattern `FFFsssFsss…`) and `index_share_for_mtp_iteration: true`.
- `max_position_embeddings` 1,048,576 and `head_dim` 192.
- This is **IndexCache** in production.
- "GLM-5.3" appears only in rankings [secondary, unverified].

### 1.5 IndexCache (Mar 2026)

- **Paper.** "IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse", Bai et al. (Tsinghua + Z.ai), arXiv:2603.12201. https://arxiv.org/abs/2603.12201. Verified Y.
- **Findings [primary]:**
  - Adjacent DSA layers share 70–100% of their top-k indices.
  - Keeping indexers on 1/4 of layers (Full) and reusing on the rest (Shared) removes 75% of indexer compute.
  - On a 30B DSA model (GLM-4.7-Flash + DSA) at 200K context: **1.82× prefill, 1.48× decode**, with negligible quality loss.
  - GLM-5 (744B): at least 1.3× speedup, about 1.2× end-to-end.
- **Two variants:**
  - Training-free: greedy layer selection by calibration LM loss. It beats uniform interleaving at the same ratio.
  - Training-aware: a multi-layer distillation loss on the retained indexers, under which even uniform interleaving matches full.

---

## 2. Tencent Hunyuan

### 2.1 Hunyuan-Large (Nov 2024)

- **Paper.** "Hunyuan-Large: An Open-Source MoE Model with 52B Activated Parameters", arXiv:2411.02265. https://arxiv.org/abs/2411.02265. Verified Y, paper and config.
- **Architecture [primary]:**
  - 389B total / 52B active, 64 layers, d = 6400, 80 heads / 8 KV.
  - 1 shared + 16 specialized experts, top-1. FFN 18304 per config.
  - SwiGLU, vocab 128K.
  - **7T tokens, of which about 1.5T are synthetic.**
- **KV compression [primary]:** GQA (8 KV groups) + **CLA every 2 layers** (`use_cla: true`, `cla_share_factor: 2`). This gives "nearly 95%" KV saving vs MHA. No quality ablation of CLA is reported in the paper; quality evidence for CLA comes from Brandon et al. arXiv:2405.12981.
- **Recycle routing [primary]:** tokens dropped by capacity overflow are re-routed to random under-loaded experts. Capacity factor in config is 1.0. This is training-only.
- **Expert-specific LR [primary]:**
  - Based on the Adam optimal-LR vs batch-size relation, each specialized expert sees B/16 tokens.
  - Specialized-expert LR = shared-expert LR × **0.31**.
- **MoE scaling law [primary]:**
  - C ≈ 9.59·N·D + 2.3e8·D, with N = active params.
  - Fitted from 10M–1B-active models trained on 10–100B tokens: N_opt = 5.9e-3·C^0.5305 → 58.1B active (they chose 52B); D_opt = 3.2·C^0.50 → 5.6T (they chose 7T).

### 2.2 Hunyuan-TurboS / T1 (May 2025)

- **Paper.** "Hunyuan-TurboS: Advancing LLMs through Mamba-Transformer Synergy and Adaptive Chain-of-Thought", arXiv:2505.15431 (v3 Jul 2025). https://arxiv.org/abs/2505.15431. Verified Y. Weights not open.
- **Architecture [primary]:**
  - 560B total / 56B active.
  - **128 layers = 57 Mamba2 + 7 Attention + 64 FFN** (FFN 50%, attention 5.5%, Mamba2 44.5%).
  - Interleaved "AMF" (Attn→Mamba2→FFN) and "MF" (Mamba2→FFN) blocks.
  - d = 5120.
  - Attention: GQA 64 q / 8 KV with QK-norm.
  - Mamba2: 64 heads, SSM groups 16, d_state 128, chunk 128.
  - MoE: 32 specialized + 1 shared, top-2 + shared, expert FFN 17,024, capacity factor 1.5.
  - 16T tokens (seq 4096), context 4K → 32K → 256K with NTK-aware RoPE. Vocab 128K.
- **Systems [primary]:**
  - fp32 Mamba state "to improve long-text generation quality".
  - 1.8× inference speedup vs Hunyuan-Turbo (a pure-Transformer MoE).
  - No layer-ratio ablation numbers are given, only the qualitative claim that the "ratio of Attention layers significantly impacts" quality and KV.
- **Relevance:** the largest production hybrid with only 7 attention layers out of 64 mixer layers (about 11%). This is evidence that a very low attention ratio works at 56B-active scale.

### 2.3 Hunyuan-A13B (Jun 2025)

- **Report.** `report/Hunyuan_A13B_Technical_Report.pdf` at github.com/Tencent-Hunyuan/Hunyuan-A13B. Verified Y, report and config.
- **Architecture [primary]:**
  - 80B / 13B active, 32 layers, d = 4096, GQA 32q/8kv, head_dim 128, QK-norm.
  - 1 shared + 64 fine-grained experts, top-8, all with f = 3072.
  - Tied embeddings, vocab 128,167.
  - `use_cla: false`, so **no CLA, despite Hunyuan-Large**.
  - 20T tokens (13.5T at constant LR before decay), 300B fast anneal, 256K context.
- **Ablation (qualitative) [primary]:** "models without any shared expert tend to underperform … increasing the number of shared experts beyond one yields diminishing returns."
- **Relevance:** 80B is too large for 24 GB even at 2 bit, about 20 GB weights [estimate], marginal.

### 2.4 Hunyuan dense 0.5B / 1.8B / 4B / 7B (Jul 30 2025)

- **Source.** github.com/Tencent-Hunyuan/Hunyuan-7B and HF configs. Verified Y, config.

| model | layers | d | heads q/kv | FFN | vocab | tied | ctx |
|---|---|---|---|---|---|---|---|
| 0.5B | 24 | 1024 | 16/8 | 3584 | 120818 | Y | 256K |
| 1.8B | 32 | 2048 | 16/4 | 6144 | 120818 | Y | 256K |
| 4B | 36 | 3072 | 32/8 | 8192 | 120818 | Y | 256K |
| 7B | 32 | 4096 | 32/8 | 14336 | 128167 | Y | 32K (config) / 256K (README) |

- All use head_dim 128, QK-norm, and `use_cla: false`.
- Quantized releases: FP8-static, GPTQ/AWQ W4A16 via AngelSlim.
- Training tokens are not disclosed. The README says only "strategies similar to A13B" [primary].
- KV for the 7B = 2·8·128·2·32 = **128 KB/token** [estimate], about 4× MiniCPM4-8B.

### 2.5 Hy3-preview and Hy4-preview (2026)

**Hy3-preview [primary, config only]:**
- `HYV3ForCausalLM`: 80 layers, d = 4096, GQA 64q/8kv, head 128, QK-norm.
- Experts: 192 routed + 1 shared, top-8, f_e = 1536, sigmoid router with expert bias, 1 dense first layer, 1 MTP layer.
- About 295B total per press [secondary].

**Hy4-preview (Aug 2026) [primary, config + model card]:**
- 770B / 49B active, plus an MTP layer of 10B total / 0.7B active.
- 78 layers (first dense, 77 MoE), d = 6144.
- Experts: 256 routed + 1 shared, top-8, f_e = 2048, `swiglu_limit` 10.
- Attention:
  - `use_mla` + `gated_mla` (gating_type "elementwise") + `use_dsa`.
  - 64 heads, q_lora 2048, kv_lora 512, qk 192 + 64, v 256.
  - DSA indexer: 32 heads × 128, top-k 2048.
  - **IndexCache: 21 full / 57 shared indexers** (pattern `FFsssFsss…`).
- `learnable_sink: true`.
- **`enable_ihc: true`, `hc_mult: 4`**: identity Hyper-Connections with 4 residual streams.
- fp32 LM head, 1M context.
- No technical report; the card cites DeepSeek-V3.2 and IndexCache.
- Correction: the existing note's "Gated DSA + IndexCache" is now confirmed, plus MLA, iHC and sink.

---

## 3. Baidu ERNIE

### 3.1 ERNIE 4.5 (Jun 29 2025)

- **Report.** ERNIE 4.5 Technical Report. https://ernie.baidu.com/blog/publication/ERNIE_Technical_Report.pdf. Verified Y, report and configs.
- **Family:** 10 variants, including the 300B-A47B and 21B-A3B LLMs, VL variants 424B-A47B and 28B-A3B, and a 0.3B dense model.
- **Configs [primary]:**
  - **0.3B:** 18 layers, d = 1024, 16q/2kv, head 128, FFN 3072, tied, vocab 103,424.
  - **21B-A3B:** 28 layers, d = 2560, 20q/4kv, 64 experts top-6 + **2 shared**, f_e = 1536, MoE from layer 1 (first dense), 1 MTP layer, aux-loss coefficient 1e-3.
  - **300B-A47B:** 54 layers, d = 8192, 64q/8kv, 64 experts top-8, **0 shared**, f_e = 3584, MoE from layer 3.
- **Heterogeneous multimodal MoE [primary]:**
  - Text experts, vision experts and shared experts.
  - Modality-isolated routing.
  - Vision experts have **1/3 the intermediate dim** of text experts.
  - No visual experts in the final layer.
  - Vision experts can be added late and skipped for text-only inference.
- **Router orthogonalization loss [primary, App. A.1]:**
  - Tested on a 21B-A3B model, coefficient 1e-2.
  - Mean of 10 benchmarks: **50.2 → 53.1**. Training loss is about the same.
- **Training:** FP8 mixed precision; 47% MFU on the largest LLM.
- **Inference:** 56K input / 18K output TPS per H800 node with PD disaggregation.
- **2-bit CCQ [primary]:** "nearly lossless", 80% size reduction. 300B-A47B fits on one 141 GB H20.

### 3.2 CCQ — Convolutional Code Quantization (Jul 2025)

- **Paper.** "CCQ: Convolutional Code for Extreme Low-bit Quantization in LLMs", arXiv:2507.07145. https://arxiv.org/abs/2507.07145. Verified Y.
- **Method [primary]:**
  - Scalar quantization with a convolutional-code (trellis, QTIP-inspired) *lookup-free* codebook.
  - Codes are stored in INT8/INT16 and dequantized with bit-shift and mask.
  - "Hybrid encoding" turns 4-bit scalar into 2.75 bpw and 3-bit into 2.5 bpw. A "code cluster" step reaches about 2.06 bpw.
- **DeepSeek-V3-0324 results [primary]:**

| bpw | memory | avg (GSM8K, C-Eval, MMLU, …) |
|---|---|---|
| 8 | 642 GB | 90.01 |
| 4 (GPTQ) | 346 GB | 90.04 |
| 2.75 | 230 GB | 88.67 |
| 2.5 | 212 GB | 88.26 |
| 2.06 | 184 GB | **87.76** (−2.25) |

  - 2-bit RTN collapses.
  - ERNIE-4.5-300B shrinks to 89 GB.
- **3090 Ti relevance:**
  - The dequant is integer shift/mask/FMA with no codebook gather, so it is Ampere-friendly.
  - At 2.06 bpw, a 20B-parameter model is about 5.2 GB, roughly a 190 tok/s bandwidth ceiling [estimate].
  - Kernel availability outside Paddle is unknown.

### 3.3 ERNIE 5.0 (Feb 4 2026)

- **Paper.** "ERNIE 5.0 Technical Report", arXiv:2602.04705. https://arxiv.org/abs/2602.04705. Verified Y. Weights not open.
- **Architecture [primary]:**
  - Unified autoregressive model across text, image, video and audio with "next-group-of-tokens" prediction.
  - Ultra-sparse MoE with **modality-agnostic** shared routing (a reversal of 4.5's isolated routing).
  - Activation rate **below 3%**, trillion-parameter scale.
- **Elastic training [primary]:** one pre-training run samples sub-models over depth, width (number of experts) and sparsity (top-k). Small-MoE ablation:
  - Elastic width {64, 32}: val loss 1.957 → 1.964 at 64 experts; 2.218 when run with 32.
  - Elastic top-k ∈ [1, 8] (baseline k = 8, loss 1.945) is reported.
  - On ERNIE 5.0, cutting routing top-k to 25% at inference gives "over 15% decoding speedup with only minor accuracy loss".
- **Training [primary]:** WSD schedule, peak LR 1e-4, batch ramp 14M → 56M tokens, RoPE base 1e6 from the 8K stage.
- **Relevance:** elastic top-k is a cheap decode knob for MoE on the 3090 Ti, since bytes read scale with k.

---

## 4. Xiaomi MiMo

### 4.1 MiMo-7B (May 2025)

- **Paper.** "MiMo: Unlocking the Reasoning Potential of Language Model – From Pretraining to Posttraining", arXiv:2505.07608. https://arxiv.org/abs/2505.07608. Verified Y.
- **Architecture [primary, paper + config]:**
  - Llama/Qwen-style GQA with pre-RMSNorm, SwiGLU, RoPE.
  - 36 layers, d = 4096, 32q/8kv, head 128, FFN 11008, QKV bias.
  - Vocab 151,680, RoPE θ 640,000, 32K context.
  - About **25T tokens**.
- **MTP [primary]:**
  - One MTP layer during pretraining: "multiple MTP layers yield no further improvement".
  - After pretraining it is replicated, and 2 extra MTP layers are fine-tuned with the main model frozen.
  - Acceptance on AIME24: **about 90% for MTP-1** and **above 75% for MTP-3**.
- **[estimate]** KV = 2·8·128·2·36 = 144 KB/token, the same as Qwen3-8B.

### 4.2 MiMo-V2-Flash (Dec 2025) and MiMo-V2.5 (2026)

- **Paper.** "MiMo-V2-Flash Technical Report", arXiv:2601.02780. https://arxiv.org/abs/2601.02780. Verified Y.
- **Architecture [primary]:**
  - 309B / 15B active, 48 layers, d = 4096.
  - **39 SWA + 9 GA layers.** The first layer is GA with a dense FFN, followed by 8 blocks of (5 SWA + 1 GA). Config `hybrid_layer_pattern` has 9 zeros.
  - SWA window **128**, 64q / 8kv. GA has 64q / 4kv.
  - qk head 192, v head 128, partial RoPE 0.334 (64 dims), `attention_value_scale` 0.707.
  - Learnable sink bias on SWA layers only.
  - 256 experts top-8, **no shared expert**, sigmoid router, noaux_tc.
  - 27T tokens in FP8, native 32K context.
- **MTP [primary]:**
  - 3 MTP blocks of 0.33B each, using SWA + dense FFN.
  - Accept length up to 3.6, **2.6× decode speedup**.
- **Sink / window ablation on a 32B dense model [primary, Tables 2–4].** Pre-train 250B tokens, extend 40B tokens to 32K. Compared: All-GA vs hybrid SWA W = 128 without sink, W = 128 with sink, and W = 512 with sink.
  - General MMLU: 57.3 / 54.9 / **58.3** / 58.3. Without the sink, everything drops.
  - Long-context, All-GA vs W128 vs W512:
    - GSM-Inf: 12.3 / **17.3** / 17.2
    - NoLiMa: 49.7 / **51.2** / 38.5
    - RULER-32k: 89.4 / 89.4 / 84.7
    - MRCR: 32.5 / **34.4** / 19.6
  - Reasoning average after SFT: All-GA 42.4 vs W128 **46.3**.
  - **Smaller window (128) beats 512 and beats all-global.**
- **MiMo-V2.5 [primary, config]:**
  - Same layout (`MiMoV2ForCausalLM`), fused QKV.
  - `max_position_embeddings` 1,048,576 with global RoPE θ 1e7.
- **Relevance:**
  - Strongest scale-proven evidence that **W = 128 SWA + sink** is better than larger windows.
  - On the 3090 Ti, SWA layers have a constant 128-token KV.
  - An 8B-scale MiMo-V2-style dense model would carry only 9/48 of GQA KV.

---

## 5. Meituan LongCat

### 5.1 LongCat-Flash (Sep 2025)

- **Paper.** "LongCat-Flash Technical Report", arXiv:2509.01322. https://arxiv.org/abs/2509.01322. Verified Y, paper and config.
- **Architecture [primary]:**
  - **28 layers, each with 2 MLA blocks + 2 dense FFNs + 1 ScMoE block.** So there are 56 attention blocks.
  - d = 6144.
  - MLA: 64 heads × 128, kv_lora 512, q_lora 1536, rope 64, plus scale-correction factors α_q and α_kv.
  - Dense FFN 12288; 512 FFN experts (f_e = 2048) + **256 zero (identity) experts**, top-12, routed scaling 6.0.
  - 560B total; 18.6–31.3B active (about 27B mean).
  - More than 20T tokens in 30 days.
  - Vocab 131,072.
  - MTP is a single dense layer with >90% acceptance.
- **Zero-computation experts [primary, Fig. 3a]:**
  - Matched-compute ablation: baseline top-8 fixed 6B active vs zero-expert top-12 with 4.2–7.0B dynamic active (expected 8 FFN experts).
  - The zero-expert variant shows "consistent loss reduction". The exact delta is only shown in the figure.
  - A PID-style per-expert bias controller keeps the expected FFN-expert count. It converges after about 20B tokens with <1% fluctuation, and per-token std of active experts is about 3.
- **ScMoE [primary, Fig. 4]:**
  - Loss curves are "virtually indistinguishable" from the baseline at 2.4B-16B (MLA), 3B-20B (MHA) and 15B-193B (GQA).
  - It enables single-batch overlap, with about 50% theoretical TPOT reduction vs DeepSeek-V3.
  - Non-overlapped communication falls from 25.3% to 8.4%.
  - Its benefit is *systems* (expert-parallel communication); on a single GPU it only reorders compute.
- **Training-stability suite [primary]:**
  - Hyperparameter transfer.
  - Model-growth init (layer stacking).
  - Variance compensation for expert init.
- **Thinking variants (2509.18883; LongCat-Flash-Thinking-2601) [primary, config]:** same backbone; context raised to 983,040.
- **Omni (2511.00279):** same backbone plus encoders [primary title/abstract only].

### 5.2 LongCat-Flash-Lite and N-gram embedding (Jan 2026)

- **Paper.** "Scaling Embeddings Outperforms Scaling Experts in Language Models", arXiv:2601.21204 (v2 Feb 11 2026). https://arxiv.org/abs/2601.21204. Verified Y, paper and config.
- **Model [primary]:**
  - 68.5B total, about 2.9–4.5B active.
  - **31.4B (46%) in n-gram embeddings.**
  - 14 ScMoE layers, d = 3072, 256 FFN + 128 zero experts, top-12, MLA.
  - Config: `ngram_vocab_size_ratio: 78`, `emb_neighbor_num: 4` (N-gram order), `emb_split_num: 4` (K sub-tables).
  - 256K context via YaRN.
- **Operator [primary]:**
  - Base embedding plus, for each n = 2..N and k = 1..K, a polynomial-rolling-hash sub-table E_{n,k} with dim D/((N−1)K), projected by W_{n,k} ∈ R^{D × D/((N−1)K)}, then averaged.
- **Findings [primary, from 280M/790M/1.3B-active models on 300B tokens]:**
  1. Introduce N-gram embedding only once expert count is past its "sweet spot". At low sparsity, adding experts is better.
  2. Allocate **at most 50%** of total params to N-gram embedding.
  3. The N-gram vocab size must avoid integer multiples of the base vocab, to prevent hash collisions.
  4. Wider models benefit more.
  5. Deeper models benefit less.
- **3090 Ti relevance [estimate]: the most interesting new operator for a VRAM-limited GPU.**
  - Each token reads only about D·b_w bytes of embedding rows, about 6 KB.
  - So the 31B embedding table can live in **host RAM** and be gathered over PCIe at negligible cost: 6 KB/token ≪ 25 GB/s.
  - That turns "total params" into a CPU-RAM resource instead of a VRAM one.

---

## 6. OpenBMB / Tsinghua MiniCPM (highest relevance)

### 6.1 MiniCPM (Apr 2024)

- **Paper.** "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies", arXiv:2404.06395. https://arxiv.org/abs/2404.06395. Verified Y.
- **Contributions [primary]:**
  - **WSD** (warmup-stable-decay) LR schedule, which allows continuous training and cheap scaling-law fits.
  - Tensor-Program / μP hyperparameter transfer ("LR shift becomes minimal").
- **The μP constants persist in every later MiniCPM config [primary]:** `scale_emb` 12, `scale_depth` 1.4 (residual scaled by 1.4/√L), `dim_model_base` 256 (logit/width multiplier). MiniCPM4 adds `mup_denominator` 32.

### 6.2 MiniCPM3-4B (Sep 2024)

- **Source.** HF config. Verified config.
- **[primary]**
  - **MLA** in a 4B dense model: 62 layers (deep-narrow), d = 2560, 40 heads.
  - q_lora 768, kv_lora 256, qk_nope 64, rope 32, FFN 6400, vocab 73,448.
- **[estimate]** KV = (256 + 32)·2·62 = 35.7 KB/token.
- This is evidence that MLA works at about 4B scale. No paper ablation is available.

### 6.3 MiniCPM4 / 4.1 (Jun / Sep 2025)

- **Paper.** "MiniCPM4: Ultra-Efficient LLMs on End Devices", arXiv:2506.07900. https://arxiv.org/abs/2506.07900. Verified Y.
- **Configs [primary]:**
  - **8B:** 32 layers, d = 4096, **32q / 2kv**, FFN 16384, vocab 73,448, untied, μP constants.
  - **0.5B:** 24 layers, d = 1024, 16q/2kv, FFN 4096.
  - MiniCPM4.1-8B is the same architecture with 64K context and LongRoPE.
- **Training [primary]:**
  - 7T stable (LR 7e-3) + 1T anneal at 4K context.
  - 20B tokens at 32K with LongRoPE; YaRN extends to 128K.
  - UltraClean data filtering. The claim is parity with Qwen3-8B (36T tokens) using 8T.
- **Head-group constraint [primary]:** for InfLLM-v2, "a query group must contain at least 16 heads to ensure hardware is fully utilized" (tensor-core MMA M = 16). This explains the **g = 16** (32/2) GQA.
- **[estimate]** KV = 2·2·128·2·32 = **32 KB/token**: 1M tokens is 32 GB, 128K tokens is 4 GB.
- **Speed [primary]:**
  - About 7× decode vs Qwen3-8B on Jetson AGX Orin at long context.
  - RTX 4090 prefill/decode figures are included in Fig. 1 (graph values not tabulated).
- **BitCPM4 [primary]:**
  - Ternary weights (activations not quantized), trained by QAT from an FP8 checkpoint using about 2× the decay-phase tokens.
  - 0.5B and 1B sizes. BitCPM4-0.5B beats Qwen3-0.6B on knowledge tasks.
- **Inference [primary]:** CPM.cu, FR-Spec (frequency-ranked vocabulary-pruned speculative drafting), P-GPTQ, and an EAGLE-style speculative head trained after SFT.

### 6.4 InfLLM-v2 (Sep 2025)

- **Paper.** "InfLLM-V2: Dense-Sparse Switchable Attention for Seamless Short-to-Long Adaptation", arXiv:2509.24663. https://arxiv.org/abs/2509.24663. Verified Y.
- **Operator [primary]:**
  - Block-sparse attention that **reuses the dense K/V projections**, so it adds no parameters.
  - Dense below a length threshold, sparse above it.
  - **Stage 1:** "semantic kernels" are mean-pooled keys with size 32 and stride 16. Relevance is max over the kernels intersecting each 64-token block, and scores are averaged across the heads of a GQA group (shared top-k per group).
  - **Stage 2:** attention over the selected blocks: 1 initial + top-k + local window.
  - **LSE approximation:** a coarse kernel (size 128, stride 64) cuts stage-1 overhead from 2× to 1.25×.
  - It drops NSA's three branches and output gate.
- **Settings [primary]:**
  - 8B model (d = 4096, 32q/2kv), 8T tokens at 4K.
  - Sparse fine-tuning on 5B tokens at 0–32K.
  - |I| = 96 blocks (1 init + 63 top-k + 32 local) × 64 = 6K visible tokens.
  - The MiniCPM4-8B/SALA `sparse_config` uses top-k 64, window 2048, block 64, kernel 32/16, `dense_len` 8192.
- **Quality [primary]:** retains **98.1%** (long-context understanding) and **99.7%** (CoT reasoning) of dense. NSA fine-tuned the same way underperforms and "destabilizes training".
- **Speed [primary]:**
  - Kernel with 16 selected blocks: **9.3× over FlashAttention on RTX 4090**, 7.4× on A100. NSA reaches 3.5×.
  - End-to-end 8B, W4A16, 6K visible tokens: **2.13× prefill, 2.32× decode**.
- **3090 Ti relevance:** directly applicable, with measured speedups on Ada consumer silicon. The decode win appears only once t ≫ 6K.

### 6.5 MiniCPM-SALA (Feb 2026)

- **Paper.** "MiniCPM-SALA: Hybridizing Sparse and Linear Attention for Efficient Long-Context Modeling", arXiv:2602.11761. https://arxiv.org/abs/2602.11761. Verified Y, paper and config.
- **Architecture [primary]:**
  - 32 layers: **8 InfLLM-v2 (sparse, NoPE) + 24 Lightning Attention (linear, with RoPE)**.
  - The sparse layers are at indices 0, 9, 16, 17, 22, 29, 30, 31, chosen by the HALO layer-selection algorithm. First and last layers are kept as softmax attention.
  - QK-norm everywhere.
  - Output gates on both mixer types: "significantly improves model stability and performance".
  - Lightning: 32 heads × 128.
  - Sparse layers keep GQA 32/2.
  - About 9B params, 524,288 positions in config.
- **HyPE [primary]:** RoPE on the linear layers, NoPE on the sparse layers.
- **Conversion recipe [primary]:**
  - Start from the MiniCPM4 7T checkpoint.
  - HALO conversion uses 1.3B tokens at seq 512 with only the linear layers trainable.
  - Then 314.6B tokens at 4K, a 1T decay stage, long-context stages of 102.2B / 62.9B / 50.6B tokens at 32K / 160K / 520K, and SFT.
  - Total about 2T tokens, about 25% of from-scratch.
- **Results [primary]:**
  - RULER 64K / 128K: **92.65 / 89.37** vs Qwen3-8B 80.53 / 71.74 and Nemotron-Nano-v2-9B 88.77 / 68.01.
  - 3.5× Qwen3-8B speed at 256K on an A6000D.
  - **1M context runs on an RTX 5090 (32 GB)**, where Qwen3-8B OOMs.
- **[estimate] 3090 Ti:**
  - Linear state is 24 × 32 × 128 × 128 × 4 B ≈ 50 MB.
  - Sparse-layer KV is 8 × 2 × 2 × 128 × 2 B = 8 KB/token, so 1M tokens = 8 GB.
  - Weights at int4 are about 5 GB. **1M context fits in 24 GB at int4.**

### 6.6 MiniCPM-V 4.5

MiniCPM-V 4.5 is built on Qwen3-8B with a 3D-resampler [secondary]. It adds nothing new to the LLM backbone.

---

## 7. InternLM / Shanghai AI Lab

- **InternLM2 (Mar 2024)** [arXiv:2403.17297, verified Y]:
  - Llama-like with GQA, fused `wqkv`, dynamic-NTK RoPE.
  - Long-context pretraining up to 32K.
- **InternLM3-8B [primary, config]:**
  - 48 layers, d = 4096, 32q/**2kv**, head 128, FFN 10240.
  - Vocab 128,512, RoPE θ 5e7.
  - "4T tokens" is from the model card [secondary].
  - KV = 2·2·128·2·48 = 48 KB/token [estimate].
- **Intern-S1 (Aug 2025)** [arXiv:2508.15763, verified Y]:
  - 241B total / 28B active: Qwen3-235B-A22B + InternViT, with 5T continued pretraining (2.5T scientific).
  - New piece: a **dynamic tokenizer** for scientific strings (SMILES, FASTA, …).
  - Intern-S1-mini = Qwen3-8B + ViT (config: `Qwen3ForCausalLM`, 36 layers, 32q/8kv).
- **Assessment:** no backbone novelty. InternLM3-8B is a reasonable low-KV dense baseline.

## 8. Baichuan, Yi / 01.AI, iFlytek

### Baichuan-M1-14B (Feb 2025)

- **Paper.** arXiv:2502.12671. https://arxiv.org/abs/2502.12671. Verified Y, paper and config.
- **Architecture [primary]:**
  - 40 layers, d = 5120, alternating global / SWA. The 20 SWA layers are the odd indices.
  - **Global layers:** 20 heads × head_dim **256**, 2 KV heads.
  - **SWA layers:** 40 heads × 128, 8 KV heads, window 8192.
  - **Temporal short conv on K and V** (`conv_window` 2).
  - RoPE base 1e6, vocab 133,120.
  - 20T tokens (12T + 6T + 2T anneal), Adaptive Gradient Clipping.
- **Ablation [primary, Table 2]:** 1.5B model, 200B tokens, SWA 2K, seq 8K.

| variant | Wiki ppl ↓ | LAMBADA ppl ↓ | avg acc (8 tasks) ↑ | NIAH ↑ |
|---|---|---|---|---|
| Baichuan (full design) | 15.39 | 14.93 | **62.54** | **93.6** |
| head dim 128 (global) | 15.72 | 15.67 | 60.63 | 92.3 |
| 75% SWA | 15.43 | 14.87 | 62.57 | 89.4 |
| w/o SWA (all global) | 17.18 | 16.28 | 60.93 | 93.3 |
| **w/o K/V conv** | **17.97** | **16.96** | **59.73** | **88.4** |
| RoPE base 1e4 | 15.67 | 15.03 | 62.02 | 91.2 |

  - Removing the K/V conv costs 2.6 ppl, −2.8 avg and −5.2 NIAH. This is the largest single effect in the table.
  - Mixing in SWA *improves* short-context quality relative to all-global.

### Baichuan-M2-32B (Sep 2025)

- arXiv:2509.02208.
- Qwen2.5-32B backbone (config `Qwen2ForCausalLM`, 64 layers, 40q/8kv) [primary].
- Medical RL with a verifier system. No architecture novelty.

### Yi (Mar 2024) and Yi-Lightning (Dec 2024)

- **Yi:** arXiv:2403.04652, verified Y.
  - GQA used even at 6B, SwiGLU, RoPE-ABF, vocab 64K, 3.1T tokens.
  - Yi-9B was made by depth upscaling of Yi-6B [primary TOC].
  - Yi-1.5-9B config: 48 layers, d = 4096, 32q/4kv [primary].
- **Yi-Lightning:** arXiv:2412.01253, verified Y.
  - MoE with fine-grained expert segmentation.
  - **3 SWA : 1 full** hybrid attention, plus **cross-layer KV reuse between consecutive full-attention layers**, for an "up to 82.8%" memory reduction.
  - Weights not open.

### iFlytek Spark (X1 / 4.0 Turbo)

- No architecture paper or open config was found.
- The iFlytekSpark-13B open release (2024) is reported as a standard dense Transformer [secondary, not verified].
- **Excluded from the operator file.**

---

## 9. Corrections to `02_llm_architectures.md` §3.5–3.7

| existing claim | status | correction / addition |
|---|---|---|
| GLM-4.5 "96 heads at d = 5120" | ✔ [primary] | GLM-4.5-Air also uses 96 heads at d = 4096 and has **no** QK-norm. GLM-4.5 has 92 layers (3 dense + 89 MoE) + 1 MTP. 23T tokens. |
| GLM-5 78 layers (NVIDIA docs) | ✔ config / ✗ report | The report says "80 layers"; the config says 78 + 1 MTP. 744B/40B, 28.5T tokens. MLA-256 (64 heads × 256) + Muon Split; 3-step weight-shared MTP (accept 2.76). |
| GLM-5.2 IndexShare | ✔ [primary] | Config: `index_topk_freq` 4, 21 full / 57 shared indexers, 1M context. Paper: IndexCache arXiv:2603.12201. |
| Hunyuan-Large CLA + GQA ~95% | ✔ [primary] | The paper has no CLA quality ablation. Add expert LR ratio 0.31, scaling law (58.1B active opt, 5.6T tokens), 7T tokens incl. 1.5T synthetic. |
| TurboS "~560B/56B" | ✔ [primary] | Exact: 128 layers = 57 M + 7 A + 64 F; 32 experts top-2 + 1 shared; Mamba2 d_state 128, 16 groups, 64 heads; 16T tokens; fp32 state; 1.8× vs Hunyuan-Turbo. |
| A13B "80B/13B GQA" | ✔ | Add: 32 layers, 64 experts top-8 + 1 shared, 20T tokens, **no CLA**. |
| Hy4 "~770B, Gated DSA + IndexCache" [secondary] | ✔ now [primary config] | 770B/49B, **gated MLA** + DSA + IndexCache (21/57) + **iHC (4 streams)** + learnable sink + 10B MTP, 1M context. |
| ERNIE 4.5 "4-bit/2-bit lossless" | ✗ wording | "near-lossless" (CCQ). DeepSeek-V3 at 2.06 bpw: avg 87.76 vs 90.01 at 8-bit. 21B-A3B uses **2 shared experts**; 300B uses **0**. Router-orth loss +2.9 avg. |
| Baichuan-M1 mixed SWA + K/V conv | ✔ | Add: conv kernel 2; global head_dim 256 with 2 KV heads; ablation numbers above. |
| MiMo-7B MTP | ✔ | 25T tokens; acceptance about 90% (layer 1), >75% (layer 3). |
| MiMo-V2-Flash 5:1, W = 128, sink | ✔ | Exact count 39 SWA / 9 GA; GA 4 KV heads, SWA 8 KV heads; qk 192 / v 128; no shared expert; 27T FP8 tokens. Ablation: W = 128 beats W = 512 and All-GA on long-context and reasoning. |
| LongCat-Flash ZCE + ScMoE + MLA | ✔ | Each of the 28 layers has 2 MLA + 2 dense FFN + ScMoE. 512 + 256 zero experts, top-12. ScMoE is quality-neutral at 3 scales. |
| InternLM / Intern-S1 | ✔ | Intern-S1 = Qwen3-235B + ViT, 5T CPT, dynamic tokenizer. InternLM3-8B GQA 32/2. |
| Yi-Lightning "is MoE" | ✔ + | Also 3:1 SWA:full + cross-layer KV reuse (82.8% memory reduction). |
| (missing) | add | MiniCPM3/4/4.1/SALA, InfLLM-v2, IndexCache, N-gram embedding (LongCat-Flash-Lite), GLM-4.7-Flash (MLA 30B-A3B), ERNIE 5.0 elastic MoE, CCQ, BitCPM4, Hy3. |

---

## 10. Strongest scale-proven components (by max scale with primary evidence)

| component | max scale trained | evidence |
|---|---|---|
| MLA + DSA (lightning indexer, top-k 2048) | 744B/40B, 28.5T tokens (GLM-5); 770B/49B (Hy4) | GLM-5 Tab. 3/6 |
| IndexCache (1/4 full indexers) | 744B GLM-5, Hy4 production configs | 2603.12201: 1.82× prefill / 1.48× decode at 30B |
| SWA W = 128 + learnable sink, 5:1 | 309B/15B, 27T tokens (MiMo-V2-Flash) | 32B ablation Tab. 2–4 |
| Hybrid Mamba2 (11% attention) | 560B/56B, 16T tokens (TurboS) | production, no ablation numbers |
| Zero-computation experts + ScMoE | 560B, >20T tokens (LongCat-Flash) | Fig. 3a / 4 |
| N-gram embedding (46% of params) | 68.5B/~3B (LongCat-Flash-Lite) | 2601.21204 |
| GQA + CLA | 389B/52B, 7T tokens (Hunyuan-Large) | KV only |
| Deep-narrow + many heads (96) | 355B/32B, 23T tokens (GLM-4.5) | qualitative |
| Weight-shared MTP / multi-layer MTP | 744B (GLM-5); 7B, 25T tokens (MiMo) | accept 2.76; 90%/75% |
| InfLLM-v2 | 8–9B, 8T + 2T tokens (MiniCPM4 / SALA) | 98.1%/99.7% retention; 9.3× kernel on 4090 |
| Sparse + linear hybrid (1:3) | 9B, ~2T conversion (MiniCPM-SALA) | RULER-128K 89.4 |
| K/V short conv | 14B, 20T tokens (Baichuan-M1) | 1.5B ablation −2.8 avg without it |
| Router orthogonalization loss | 300B (ERNIE 4.5) | 21B-A3B ablation +2.9 |
| Elastic depth/width/top-k | ~1T (ERNIE 5.0) | top-k 25% → >15% faster decode |

## 11. Best ≤10B Chinese parents and baselines for a 24 GB 3090 Ti (batch-1 decode)

| model | params | KV/token [estimate] | why |
|---|---|---|---|
| **MiniCPM4.1-8B** | 8.2B | 32 KB | g = 16 GQA, μP + WSD (clean HP transfer for derived NAS children), InfLLM-v2 switchable sparse, documented 8T recipe, 4090 speed data. **Top parent.** |
| **MiniCPM-SALA** | ~9B | 8 KB (sparse layers) + 50 MB fixed state | long-context parent; 1M context on a 32 GB GPU [primary]; ~2T-token conversion recipe is reusable for converting other parents. Needs Lightning (Triton) + InfLLM-v2 kernels. |
| **MiMo-7B-Base / RL** | 7.8B | 144 KB | best reasoning per parameter at 7B; MTP draft (~90% accept) gives a ~2× speculative multiplier on a bandwidth-bound GPU. KV-heavy. |
| **GLM-4-9B-0414** | 9.4B | 40 KB | GQA 32/2, partial RoPE; also the base of Zhipu's efficient-attention ablations (Tab. 4–5) — a reproducible reference point. |
| **Hunyuan-7B / 4B / 1.8B / 0.5B** | 0.5–7.5B | 128 / 144 / 64 / 96 KB | uniform family with QK-norm and 256K context; useful for size-scaling baselines. |
| **InternLM3-8B** | 8.8B | 48 KB | low-KV dense baseline. |
| **ERNIE-4.5-0.3B / MiniCPM4-0.5B** | 0.36B / 0.5B | 18 / 12 KB | draft models and cheap proxy-NAS targets. |
| GLM-4.7-Flash (30B-A3B) / ERNIE-4.5-21B-A3B | 30B / 21B (>10B) | 54 KB / 56 KB | MoE parents that fit at int4 (~16 / ~11 GB); ~3B active → high tok/s. |

**Rule of thumb [estimate].** At 1008 GB/s the batch-1 decode ceiling is about 1008 / (weight bytes + KV bytes·t) tok/s. At 32K context:
- MiniCPM4-8B int4: about 4.4 GB weights + 1 GB KV.
- MiMo-7B int4: about 4 GB + 4.7 GB KV.

So low-KV parents win by about 1.6× at long context.
