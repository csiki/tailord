# DeepSeek: a primary-source review of architectures, 2024 to Oct 2026

*Tailord research note, cn/deepseek. Compiled 2026-10-28. Companion file: `deepseek_ops.yaml`.*

**Tag legend**
- **[primary]**: I read the claim in the paper PDF, the HF `config.json`, the HF inference code, or the GitHub README cited next to it.
- **[secondary]**: taken from third-party coverage and not confirmed in a primary source.
- **[estimate]**: my own arithmetic or inference from primary numbers.

**Scope.** I extracted every arXiv paper below with `pdftotext` and read the relevant sections in full. Configs came from `huggingface.co/deepseek-ai/<model>/raw/main/config.json`. Code came from `.../resolve/main/inference/model.py` (V3.2, V4-Pro). The arXiv API query `au:"DeepSeek-AI"` returns 8 group-authored reports. Six more individually-authored DeepSeek papers were added: DeepSeekMoE, Aux-loss-free balancing, NSA, Insights-V3, mHC, Engram and DSpark.

---

## 0. Executive summary for Tailord (3090 Ti, 24 GB, sm_86, about 1 TB/s, batch-1 decode)

1. **The newest DeepSeek generations are not in the current notes.**
   - **DeepSeek-V4.1-Flash**: arXiv:2609.19969, 17 Sep 2026; minor update -1017 released 17 Oct 2026. Sizes are 552B backbone, 196B Engram, 8B active at prefill and 16B at decode, 45T tokens. [primary]
   - V4.1-Flash introduces:
     - **Causal Encoder-Decoder (CED)**, a YOCO-style design.
     - **CSA2**, which shares KV across layers plus reuses Index results.
     - A **Hierarchical Sparse Indexer**.
     - **Single-Pass mHC**.
     - **Engram in production**.
     - The **DSpark** drafter.
     - An **FP4 main KV cache**.
   - Global KV is **890 B/token** for the whole 40-layer model, 437× below DeepSeek-V1. [primary]
2. **Scale-proven at trillion-parameter or >30T-token scale** (DeepSeek-trained, primary). Each operator is listed with its largest DeepSeek run.

   | Operator | Largest run |
   |---|---|
   | DeepSeekMoE (fine-grained + 1 shared) | V4-Pro, 1.6T total / 49B active, 33T tokens |
   | Aux-loss-free bias balancing | V4-Pro, 33T; V4.1, 45T |
   | MTP (depth 1) | V4-Pro, 33T |
   | mHC (n=4) | V4-Pro, 33T |
   | CSA / HCA | V4-Pro, 33T |
   | Lightning indexer | V4-Pro, 33T |
   | Shared-KV MQA, head_dim 512 | V4-Pro, 33T |
   | Grouped low-rank O-projection | V4-Pro, 33T |
   | Attention sink | V4-Pro, 33T |
   | Hash-routed MoE (first 3 layers) | V4-Pro, 33T |
   | SwiGLU clamp ±10 | V4-Pro, 33T |
   | Muon | V4-Pro, 33T |
   | MLA | V3 / V3.1 / V3.2, 671B / 37B, about 16.6T cumulative |
   | FP8 (E4M3, 1×128 / 128×128 blockwise) training | V3 onward |
   | Engram | V4.1, 45T |
   | CSA2, CED, Single-Pass mHC | V4.1, 45T |

3. **Not scale-proven by DeepSeek.**
   - **NSA**: only 27B total / 3B active, 270B tokens. DeepSeek never shipped it and chose DSA instead.
   - **DSA as a from-scratch mechanism**: in V3.2 it was added by continued pre-training of 943.7B tokens on a dense checkpoint. Sparse-from-early training was proven only later, inside V4's CSA and V4.1's CSA2.
4. **Lessons for the 3090 Ti** [estimate]:
   - **Hardware fit:**
     - DeepSeek's kernels (FlashMLA, DeepGEMM) are SM90/SM100 only, and FlashMLA dropped Hopper in 2026-09. **No sm_86 code exists.** We must write Triton/CUDA ourselves.
     - NSA is the only DeepSeek sparse attention benchmarked on Ampere (8×A100).
     - FP8/FP4 KV can still be used as *storage* with dequantize-on-load. V4.1 explicitly designs FP4 KV this way "without requiring native matrix-multiplication support".
   - **Head count:**
     - V4's single-KV-head MQA with c=512 and 64 query heads has a decode arithmetic intensity of about 4·64·512 FLOP per 584 B, i.e. about 224 FLOP/B.
     - That is above the 3090 Ti ridge (about 160 FLOP/B fp16-acc, about 80 FLOP/B fp32-acc). At batch 1 it would be **compute-bound**.
     - Small Tailord models should use n_h of about 8–16 with c=512, or MLA-absorbed with few heads.
   - **Use host memory:** **Engram** and **hash-routed MoE** have token-ID-deterministic addressing. Their parameters can live in host DRAM and be prefetched over PCIe.
     - V4.1-scale Engram reads 2 modules × 3 orders × 2048 dims × 1 B, about 12 KB/token. That is about 0.5 µs at PCIe4 rates.
     - These are the cheapest "free capacity" operators for a 24 GB card.
   - **MTP/DSpark are decode-speed levers.**
     - MTP-1: 85–90% acceptance, 1.8× TPS on V3.
     - DSpark on Qwen3-4B/8B/14B targets reaches accepted length τ of about 3.3–6.2. DeepSeek released drafters for 4B–14B targets.

---

## 1. Paper and model inventory, 2024 to Oct 2026

| # | Title | Date | ID / URL | Read? | Arch content |
|---|---|---|---|---|---|
| 1 | DeepSeekMoE | 2024-01-11 | arXiv:2401.06066 https://arxiv.org/abs/2401.06066 | Y | fine-grained + shared experts |
| 2 | DeepSeek LLM (67B) | 2024-01-05 | arXiv:2401.02954 | N (pre-scope dense baseline) | dense Llama-like |
| 3 | DeepSeek-V2 | 2024-05-07 | arXiv:2405.04434 https://arxiv.org/abs/2405.04434 | Y | MLA, DeepSeekMoE at 236B, device-limited routing |
| 4 | DeepSeek-Coder-V2 | 2024-06-17 | arXiv:2406.11931 | N (same arch as V2, continued pretraining) | — |
| 5 | Auxiliary-Loss-Free Load Balancing | 2024-08-28 | arXiv:2408.15664 https://arxiv.org/abs/2408.15664 | Y | bias-based balancing |
| 6 | DeepSeek-V3 | 2024-12-27 | arXiv:2412.19437 https://arxiv.org/abs/2412.19437 | Y | MTP, sigmoid router, aux-free, FP8 training |
| 7 | DeepSeek-R1 | 2025-01-22 | arXiv:2501.12948 https://arxiv.org/abs/2501.12948 | Y (arch sections) | V3 arch; GRPO; distillation |
| 8 | Native Sparse Attention | 2025-02-16 | arXiv:2502.11089 https://arxiv.org/abs/2502.11089 | Y | NSA |
| 9 | Insights into DeepSeek-V3 (ISCA'25) | 2025-05-14 | arXiv:2505.09343 https://arxiv.org/abs/2505.09343 | Y (partial) | HW co-design, KV sizes, LogFMT |
| 10 | DeepSeek-V3.1 / -Terminus (model card) | 2025-08-21 / 09-22 | https://huggingface.co/deepseek-ai/DeepSeek-V3.1 | Y | UE8M0 scales; long-context extension |
| 11 | DeepSeek-V3.2-Exp (model + code) | 2025-09-29 | https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp | Y | DSA |
| 12 | DeepSeek-V3.2 | 2025-12-02 | arXiv:2512.02556 https://arxiv.org/abs/2512.02556 | Y | DSA training recipe |
| 13 | mHC: Manifold-Constrained Hyper-Connections | 2025-12-31 (v2 2026-01-05) | arXiv:2512.24880 https://arxiv.org/abs/2512.24880 | Y | mHC |
| 14 | Engram: Conditional Memory via Scalable Lookup (ACL'26) | 2026-01-12 (v2 2026-07-12) | arXiv:2601.07372 https://arxiv.org/abs/2601.07372, https://github.com/deepseek-ai/Engram | Y | Engram |
| 15 | DeepSeek-V4 | 2026-04-24 (HF), arXiv 2026-04-26 | arXiv:2606.19348 https://arxiv.org/abs/2606.19348 | Y | CSA, HCA, mHC, hash routing, Muon, FP4 QAT |
| 16 | DSpark | 2026-07-06 | arXiv:2607.05147 https://arxiv.org/abs/2607.05147, https://github.com/deepseek-ai/DeepSpec | Y | speculative drafter |
| 17 | DeepSeek-V4.1-Flash | 2026-09-17 | arXiv:2609.19969 https://arxiv.org/abs/2609.19969 | Y | CED, CSA2, HSI, Single-Pass mHC, Engram, DSpark, FP4 KV |
| 18 | DeepSeek-V4.1-Flash-1017 | 2026-10-17 | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 | Y | **identical config** to V4.1-Flash (diffed) |
| — | DeepSeek-OCR / OCR-2, Janus, VL2, Prover, Math-V2 | 2024–2026 | GitHub/HF | N | not LM-backbone operators |

**Correction to a third-party claim.** arXiv:2610.35671, an external safety evaluation, says V4.1-Flash-1017 "departs from V4 with a new architecture". The 1017 `config.json` is byte-identical to V4.1-Flash. The *new architecture* is V4.1's relative to V4, not 1017's relative to V4.1. [primary]

---

## 2. Per-model detail

### 2.1 DeepSeekMoE (arXiv:2401.06066) [primary]
- **Operators:**
  - Fine-grained segmentation: split each FFN into m smaller experts and activate mK of them.
  - K_s isolated always-on shared experts.
- **Scale and results:**
  - 2B scale: matches GShard 2.9B, which has 1.5× expert params and compute.
  - 16B, trained on 2T tokens: about equal to LLaMA2-7B at about 40% of the compute.
  - 145B preliminary run: comparable to DeepSeek-67B at 28.5% (maybe 18.2%) of the compute.
- **Config `deepseek-moe-16b-base`:** d=2048, 28 layers, 16 heads MHA, 64 routed + 2 shared, top-6, f_e=1408, first layer dense (f=10944), softmax router.

### 2.2 DeepSeek-V2 (arXiv:2405.04434) [primary]
- **Sizes:** 236B total / 21B active, **8.1T tokens**.
- **Config:** d=5120, 60 layers, 128 heads, `kv_lora_rank`=512, `q_lora_rank`=1536, `qk_nope`=128, `qk_rope`=64, v_head=128.
  - MoE: 160 routed + 2 shared, top-6, f_e=1536, first layer dense, softmax router, `group_limited_greedy`, n_group=8, topk_group=3, `routed_scaling_factor`=16.
  - Vocab 102400; YaRN ×40 from 4K.
- **MLA KV per token per layer** = d_c + d_r = 576 elements. In bf16 that is 1152 B.
- **Balance losses:** device-limited routing with M=3 devices; α1=0.003 (expert), α2=0.05 (device), α3=0.02 (comm); device-level token dropping during training.
- **Ablations (App. D):**
  - **Table 8:** 7B dense on 1.33T tokens. MHA beats GQA-8, which beats MQA.
    - BBH 37.0 / 35.6 / 33.2.
    - MMLU 45.2 / 41.2 / 37.9.
    - C-Eval 42.9 / 37.7 / 30.0.
  - **Table 9:** MLA vs MHA in MoE.
    - Small, 15.7B / 2.4B on 1.33T tokens: KV 15.6K vs 110.6K elements; BBH 39.0 vs 37.9; MMLU 50.0 vs 48.7.
    - Large, 247B / 21.5B on 420B tokens: KV 34.6K vs 860.2K; BBH 50.7 vs 46.6; MMLU 59.0 vs 57.5.
  - So **MLA ≥ MHA at 4–14% of the KV**.
- **Efficiency:** vs DeepSeek-67B, 42.5% lower training cost (172.8K vs 300.6K H800-h per T tokens), KV −93.3%, max generation throughput 5.76×.
- **V2-Lite config:** d=2048, 27 layers, 16 heads, no q-LoRA, 64 routed + 2 shared, top-6, f_e=1408. This is a useful small MLA+MoE reference point.

### 2.3 Auxiliary-Loss-Free Load Balancing (arXiv:2408.15664) [primary]
- **Mechanism:** a per-expert bias b_i is added to the affinity *only for top-k selection*. After each step, b_i ← b_i + u·sign(ē − e_i). Gate weights use the unbiased scores.
- **Scale:** 1B on 100B tokens and 3B on 200B tokens.
- **Results, aux-loss baseline (α=0.001) vs loss-free:**
  - Validation perplexity 9.56 → 9.50 (1B), 7.97 → 7.92 (3B).
  - MaxVio_global 0.72 → 0.04 and 0.52 → 0.04.
  - Best u=0.001.

### 2.4 DeepSeek-V3 (arXiv:2412.19437) [primary]
- **Sizes:** 671B / 37B, **14.8T tokens**, 2.788M H800-h, 180K H800-h per T tokens.
- **Config:**
  - Shape: d=7168, 61 layers, 128 heads; MLA d_c=512, d_r=64, d_n=128, d_v=128, q-LoRA 1536; vocab 129280.
  - MoE: 256 routed + 1 shared, f_e=2048, top-8; **sigmoid** router with top-k normalisation, `routed_scaling_factor` 2.5; `noaux_tc`, n_group=8, topk_group=4; ≤4 nodes.
  - First 3 layers dense (f=18432); MTP depth 1.
  - Extra RMSNorm after latents plus scaling at width bottlenecks.
- **Training hyperparameters:**
  - AdamW β=(0.9, 0.95), wd 0.1, LR 2.2e-4 → 2.2e-5 cosine → 7.3e-6, gradient clip 1.0.
  - Batch ramp 3072 → 15360 sequences (4K length).
  - Aux-free bias speed γ=0.001 for the first 14.3T tokens, then 0.
  - Sequence-wise balance loss α=1e-4.
  - MTP loss weight 0.3 for the first 10T tokens, then 0.1.
- **MTP ablation (Table 4):**
  - Small: 15.7B / 2.4B, 1.33T tokens. HumanEval 20.7 → 26.8, GSM8K 25.4 → 31.4, MMLU 50.0 → 53.3, MATH 10.7 → 12.6.
  - Large: 228.7B / 20.9B, 540B tokens. HumanEval 44.5 → 53.7, GSM8K 72.3 → 74.0; MMLU 67.5 → 66.6 (−0.9).
  - The MTP module is discarded at inference, so inference cost is identical.
- **Aux-free ablation (Table 5):**
  - Small: Pile BPB 0.727 → 0.724, GSM8K 27.1 → 29.6.
  - Large: 228.7B on 578B tokens. BPB 0.656 → 0.652, HumanEval 40.2 → 46.3, GSM8K 70.7 → 74.5, MMLU 68.3 → 67.2.
- **Batch-wise vs sequence-wise balance:**
  - 1B validation loss: 2.258 (sequence aux) vs 2.253 (aux-free) vs 2.253 (batch-wise aux).
  - 3B: 2.085 vs 2.080 vs 2.080.
  - So the gain comes from the **batch-level scope**, not the bias mechanism per se.
- **MTP speculative decoding:** 2nd-token acceptance 85–90% gives **1.8× TPS**.
- **FP8 training recipe:**
  - E4M3 on all GEMM tensors.
  - Tiles: 1×128 for activations, 128×128 for weights.
  - Promotion to FP32 on CUDA cores every N_C=128 elements, because Hopper FP8 accumulation keeps only about 14 bits.
  - Activation scales after attention are powers of 2.
  - BF16 optimizer states.
  - Relative loss error vs BF16 below **0.25%**, validated at V2-Lite and V2 scale on about 1T tokens.
- **Insights paper (arXiv:2505.09343):**
  - KV per token: V3 (MLA) 70.272 KB vs Qwen2.5-72B 327.68 KB vs LLaMA-3.1-405B 516.1 KB.
  - Compute per token: V3 about 250 GFLOPs vs 72B dense 394 GFLOPs.
  - It argues MoE suits single-user PC deployment, at "nearly 20 TPS" on AI-SoC PCs.

### 2.5 DeepSeek-R1 (arXiv:2501.12948) [primary]
- **Architecture:** identical to V3 (`config.json` identical apart from the name).
- **Contribution:** GRPO RL, plus distillation of 800K samples into Qwen2.5 and Llama 1.5B–70B (2–3 epochs, LR 1e-4 to 2e-5).
- **Relevance to Tailord:** the long-decode regime, and distillation as the small-model recipe.

### 2.6 NSA, Native Sparse Attention (arXiv:2502.11089) [primary]
- **Three branches with per-head sigmoid gates, each with independent K/V:**
  - Compressed: block l=32, stride d=16, intra-block MLP with positional encoding.
  - Selected: block l′=64, n=16 blocks, including 1 initial + 2 local blocks always on.
  - Sliding window: w=512.
- **Backbone:** 27B total / 3B active; 30 layers, d=2560; GQA with 4 groups and 64 heads; d_q=d_k=192, d_v=128; DeepSeekMoE 72 routed + 2 shared, top-6; first layer dense "to ensure training stability".
- **Training:** 270B tokens at 8K length, then 32K extension with YaRN. (The abstract says 260B; §4.1 says 270B.)
- **Results:**
  - General average 0.456 vs 0.443 for full attention; DROP +4.2, GSM8K +3.4.
  - LongBench average 0.469 vs 0.437.
  - Perfect needle-in-a-haystack (NIAH) at 64K.
- **Speed:**
  - **Measured on 8×A100 (Ampere!)** with Triton: forward 9.0×, backward 6.0× at 64K.
  - **The decode "11.6×" is not measured.** It is the *expected* speedup from memory-access volume (Table 4: 5632 vs 65536 tokens loaded at 64K).
  - **Correction:** the existing notes present it as a measured decode speedup.

### 2.7 DeepSeek-V3.1 / V3.1-Terminus [primary, HF card + config]
- **Architecture:** identical to V3.
- **Long-context extension:** the 32K phase was increased to 630B tokens (10×) and the 128K phase to 209B tokens (3.3×).
- **UE8M0 FP8 scale format** (power-of-2 scales, MX-compatible) on weights and activations. The config gains `scale_fmt: ue8m0`.
- **Hybrid think / non-think** chat template.

### 2.8 DeepSeek-V3.2-Exp / V3.2: DSA (arXiv:2512.02556; HF code) [primary]
- **Only architectural change vs V3.1-Terminus:** DSA added through continued pre-training. Config adds `index_n_heads`=64, `index_head_dim`=128, `index_topk`=2048.
- **Lightning indexer, from the code:**
  - The query reuses the MLA q-LoRA latent: `wq_b`: 1536 → 64×128.
  - The key is a **single shared 128-d head** from `wk`: d → 128, followed by LayerNorm.
  - Partial RoPE on 64 dims (non-interleaved).
  - **Hadamard rotation** of q and k before FP8 quantisation.
  - Score I_{t,s} = Σ_j w_{t,j}·ReLU(q_{t,j}·k_s), with w = `weights_proj`(x)·H^-0.5.
  - The FP8 K cache costs 128 B + 4 B scale per token per layer.
- **Main attention:** MLA in **MQA (absorbed) mode** over the top-2048 tokens. FlashMLA V3.2 KV format is **656 B/token** (512 FP8 NoPE + 4×fp32 scales + 64 bf16 RoPE).
- **Training, which is CPT rather than from scratch:**
  - (1) Dense warm-up: main model frozen. The indexer is trained with KL(sum-over-heads attention distribution ‖ softmax(I)), LR 1e-3, 1000 steps × 16 × 128K = **2.1B tokens**.
  - (2) Sparse stage: LR 7.3e-6, top-2048, 15000 steps × 480 × 128K = **943.7B tokens**.
  - The indexer input is **detached**. The indexer learns only from the KL loss (restricted to the selected set); the main model learns only from the LM loss.
- **Quality:**
  - Standard benchmarks: no substantial degradation vs V3.1-Terminus.
  - Chatbot Arena Elo closely matched.
  - AA-LCR +4 points in reasoning mode (third-party, cited in the paper).
- **Inference:** core attention O(L·k). The indexer is still O(L²) but cheap. Short prefill uses a masked-MHA simulation of DSA.
- **Per-token state [estimate]:** 656 + 132 = 788 B/layer, × 61 layers = 48 KB/token.

### 2.9 mHC (arXiv:2512.24880) [primary]
- **Mechanism:**
  - The residual stream X ∈ R^{n×d}.
  - Update: X_{l+1} = B_l X_l + C_l F_l(A_l X_l).
  - B_l is projected onto **doubly-stochastic matrices** via Sinkhorn-Knopp on exp(B̃), with t_max=20. This gives spectral norm ≤ 1, and the set is closed under products.
  - A = σ(Ã) and C = 2σ(C̃).
  - Coefficients are dynamic: RMSNorm(vec X)·W plus static bias, with gates α initialised small.
- **Unconstrained HC instability:** at 27B the composite-mapping gain magnitude peaks at about **3000**, confirming the secondary report.
- **Experiments:** 3B, 9B and 27B MoE models built on the V3 template.
  - 27B: **4.14B active, 262B tokens**.
  - A separate 3B model on 1T tokens.
- **27B results, baseline → HC → mHC:**

  | Benchmark | Baseline | HC | mHC |
  |---|---|---|---|
  | BBH | 43.8 | 48.9 | 51.0 |
  | DROP | 47.0 | 51.6 | 53.9 |
  | GSM8K | 46.7 | 53.2 | 53.8 |
  | MMLU | 59.0 | 63.0 | 63.4 |
  | MATH | 22.0 | 26.4 | 26.0 |

  - Final loss −0.021 vs baseline.
  - The gain persists from 3B to 27B with "only marginal attenuation".
- **Cost:**
  - **6.7% wall-time overhead** at n=4, after fused kernels, selective recompute and DualPipe changes.
  - Residual-stream memory traffic for HC per layer is (5n+1)C reads and (3n+1)C writes, vs 2C/C for a plain residual (Table 2).

### 2.10 Engram (arXiv:2601.07372; github.com/deepseek-ai/Engram) [primary]
- **Mechanism:**
  - Tokenizer compression: an NFKC/lowercase canonical-ID map that shrinks a 128K vocabulary by 23%.
  - Suffix N-grams (n=2..N), with K hash heads per order. Each head is a multiplicative-XOR hash into a table of prime size.
  - e_t = concatenation of the looked-up rows.
  - Gate: α = σ(RMSNorm(h)·RMSNorm(W_K e)/√d); output α·W_V e.
  - Then a depthwise causal conv (k=4, dilation = max N) with SiLU, added residually.
  - With mHC (M=4 branches): one table and one W_V, M separate W_K. These fuse into one FP8 GEMM.
- **Main result:** 30 layers, d=2560, MLA 32 heads, mHC, Muon; **262B tokens**; all models at 3.8B active.
  - MoE-27B: 2 shared + 72 routed, top-6.
  - Engram-27B: 2 + 55 routed + 5.7B Engram, iso-params and iso-FLOPs, ρ=74.3% of inactive params kept in MoE. Engram at layers 2 and 15; N≤3; 8 heads; dim 1280.
  - Engram-40B: 18.5B Engram.
  - MoE-27B → Engram-27B: Pile loss 1.960 → 1.950; MMLU 57.4 → 60.4; BBH 50.9 → 55.9; ARC-C 70.1 → 73.8; HumanEval 37.8 → 40.8; MATH 28.3 → 30.7; GSM8K 58.4 → 60.6.
  - Long context, multi-query NIAH: 84.2 → 97.0.
- **Sparsity allocation:** loss is U-shaped in ρ. Re-allocating about **20–25%** of the inactive (sparse) parameter budget from experts to Engram is optimal at 2e20 and 6e20 FLOPs. This confirms the secondary claim.
- **Ablations:** 3B MoE with 0.56B active, 100B tokens, +1.6B Engram.
  - Validation loss 1.808 → 1.768.
  - Best single insertion layer is 2 (1.770). Splitting into layers 2 and 6 gives 1.768.
  - Biggest losses on removal: multi-branch fusion, gating, tokenizer compression.
  - Removing the conv costs little. 4-grams are slightly worse at fixed budget.
- **System:** a 100B-param Engram table fully in host DRAM, prefetched over PCIe on an H800.
  - 4B-dense: 9031.6 → 8858.3 tok/s.
  - 8B-dense: 6315.5 → 6140.0 tok/s (**−2.8%**).
- **Optimiser:** Adam on embeddings with LR ×5, no weight decay. Conv initialised to zero.

### 2.11 DeepSeek-V4 (arXiv:2606.19348; HF code) [primary]
- **Sizes:**
  - **Pro:** 1.6T / 49B, 61 layers, d=7168, **33T tokens**.
  - **Flash:** 284B / 13B, 43 layers, d=4096, **32T tokens**.
  - Both 1M context; both MIT-licensed, released 2026-04-22/24.
- **MoE:**
  - Pro: 384 routed + 1 shared, f_e=3072, top-6.
  - Flash: 256 routed + 1 shared, f_e=2048, top-6.
  - **sqrt(softplus) router** (was sigmoid) with normalised top-k; `route_scale` 2.5 (Pro) / 1.5 (Flash).
  - **The node-limit is removed.**
  - **The dense FFN in the first 3 layers is replaced by Hash-routed MoE:** a fixed `tid2eid`[vocab, k] table, so token ID → experts. All layers are MoE.
  - Aux-free bias speed 0.001; sequence balance loss 1e-4.
- **CSA (Compressed Sparse Attention), m=4:**
  - Two KV/score series (a, b). Each compressed entry is a softmax(Z + learned positional bias B)-weighted sum over **2m overlapping tokens**, so the sequence is reduced 4×.
  - A lightning indexer on compressed indexer keys (its own compressor, Hadamard rotation, FP4 QK in post-training QAT; index scores BF16 give a 2× faster top-k at 99.7% recall).
  - Top-k: **1024 (Pro) / 512 (Flash)**, vs 2048 in V3.2.
- **HCA (Heavily Compressed Attention), m′=128:** non-overlapping gated pooling and dense attention over all compressed entries. No indexer.
- **Shared-KV MQA:**
  - One KV head, c=**512**, used as both K and V.
  - n_h = 128 (Pro) / 64 (Flash).
  - Query LoRA d_c = 1536 / 1024, shared with the indexer query.
- **Grouped low-rank output projection:** g = 16 / 8 groups; each group (n_h·c/g dims) → d_g=1024, then g·1024 → d.
- **Normalisation:** per-head **RMSNorm on q** (unweighted in code) and on the KV entry. Because of this, **QK-Clip is not needed** with Muon.
- **Partial RoPE** on the last 64 dims of q and KV. **Inverse RoPE (position −i) on the output** so that V carries relative position. The compressed branch uses `compress_rope_theta`=160000 with YaRN ×16 from 64K; SWA uses θ=1e4.
- **Every CSA/HCA layer has an SWA branch** with n_win=**128** raw tokens.
- **Learned per-head attention sink.**
- **Layer layout (config `compress_ratios`):**
  - Pro: [128, 128, then alternating 4/128 …, MTP=0], i.e. **layers 0–1 HCA**.
  - Flash: [0, 0, 4, 128, …, MTP=0], i.e. **layers 0–1 pure SWA**.
  - The MTP layer is pure SWA in both.
  - **Correction:** existing notes say "layers 0–1 HCA" for V4 generally. That holds only for Pro.
- **KV storage:**
  - Main KV: FP8 NoPE with UE8M0 scales per 64 dims, plus BF16 RoPE, = **584 B/entry**.
  - Indexer: FP4.
  - The state cache keeps SWA plus uncompressed tail tokens, treated "as an SSM-like fixed state".
- **Efficiency vs V3.2 at 1M (Fig. 1):** Pro 27% FLOPs / 10% KV; Flash about 10% FLOPs / about 7% KV. KV is about 2% of a BF16 GQA-8 / d_h=128 baseline.
- **mHC:** n_hc=4, Sinkhorn 20, used on both sublayers of every block. Coefficients come from a (2+n)·n = 24-output linear on the 4d stream. Wall-time overhead 6.7% of the 1F1B stage.
- **Optimiser:**
  - Muon for most matrices: hybrid Newton-Schulz, 8 steps (3.4445, −4.7750, 2.0315) + 2 steps (2, −1.5, 0.5); Nesterov; update RMS rescaled to 0.18; wd 0.1; momentum 0.95.
  - AdamW for embedding, head, RMSNorm and mHC biases/gates.
  - Peak LR 2.7e-4 (Flash) / 2.0e-4 (Pro). Batch up to 75.5M / 94.4M tokens.
- **Sparse schedule:**
  - Sequence length 4K → 16K → 64K → 1M.
  - **Dense attention for the first 1T tokens** (longer for Pro).
  - Then a short indexer warm-up and sparse training from 64K onward.
- **Stability (§4.2.3), where spikes were tied to MoE outliers:**
  - **Anticipatory Routing:** routing indices are computed with θ_{t−Δt}. It is triggered automatically on spikes, costs about 20% overhead only while active, and the run reverts afterwards.
  - **SwiGLU clamping:** linear part clamped to [−10, 10], gate capped at 10, used throughout pretraining.
- **FP4 QAT (post-training only):**
  - MXFP4 expert weights and indexer QK.
  - FP4 → FP8 dequant is lossless when the sub-block scale ratio is bounded.
  - STE back-propagation; RL rollouts use native FP4.
- **Base results:**
  - V4-Flash-Base (13B active) beats V3.2-Base (37B active) on most benchmarks, e.g. MMLU-Pro 68.3 vs 65.5 and LongBench-V2 44.7 vs 40.2.
  - Pro: MMLU-Pro 73.5, LongBench-V2 51.5.
- **No per-component ablation (CSA vs MLA, mHC on/off) is reported in V4.** Component evidence comes from the mHC, Engram and V3.2 papers.

### 2.12 DSpark (arXiv:2607.05147; github.com/deepseek-ai/DeepSpec) [primary]
- **Design:**
  - Semi-autoregressive drafter: a parallel transformer backbone conditioned on target hidden states from several target layers, plus a low-rank **Markov head** (V×r·r×V transition bias, r=256) for intra-block dependency.
  - A **confidence head** predicts per-position acceptance.
  - A **scheduler** picks the verification length from prefix-survival probability and engine throughput curves.
- **Offline accepted length τ, block 7 (Table 1):**
  - Qwen3-4B: GSM8K 6.11 vs Eagle3 5.14 and DFlash 5.40; MT-Bench 3.64.
  - Qwen3-8B: 6.17 on GSM8K.
  - Macro gain vs Eagle3: +30.9% (4B), +26.7% (8B), +30.0% (14B). Vs DFlash: +16–18%.
- **Production (V4):** vs MTP-1, per-user speed +60–85% at matched throughput.
- **Released drafters:** `dspark_qwen3_{4b,8b,14b}_block7` and `dspark_gemma4_12b_block7`; e.g. 5 layers, d=4096, target layers [1, 9, 17, 25, 33] for Qwen3-8B. V4-Flash/Pro-DSpark attach the drafter to the same checkpoints.

### 2.13 DeepSeek-V4.1-Flash (arXiv:2609.19969; HF config) [primary]
- **Overview:**
  - Multimodal: DeepSeek-ViT with 32 layers, d=1024, 2D-RoPE and 3×3 pixel-unshuffle.
  - 552B backbone + 196B Engram; 8B active at prefill, 16B at decode.
  - 40 layers, d=5120; MoE 384 routed + 1 shared, f_e=2304, top-6, sqrtsoftplus, route_scale 1.5, SwiGLU clamp 10.
  - Attention: 64 heads, c=512, q-LoRA 1280, 8 output groups × 1024, n_win=128.
  - **45T tokens**, batch 100.6M tokens, peak LR 2.6e-4. Trained **sparse from scratch at 64K**, extended to 1M at 34T tokens, "with no instability".
- **CED (Causal Encoder-Decoder, inspired by YOCO):**
  - Layers 0–19 form the encoder, 20–39 the decoder.
  - Decoder *global* KV is projected from H_{L/2}, the final encoder hidden state, with per-layer weights.
  - Decoder SWA KV stays layer-local.
  - Prefill only runs the encoder, plus a bounded n_win-token decoder replay, which **nearly halves prefill** "while maintaining performance comparable to the baseline".
  - Decode still runs all 40 layers, which is why active parameters are 8B at prefill and 16B at decode.
- **CSA2:**
  - Compressor simplified: no overlap, no absolute-position bias.
  - The indexer K is *projected from the main KV entry*, not from a separate compressor.
  - Three static modes:
    - **Full**: own KV, indexer and top-k.
    - **Reindex**: reuse KV and indexer-K, own indexer-Q, new top-k.
    - **Reuse**: reuse KV and top-k; only Q and SWA are new.
  - **Layout from config:** layers 0–1 SWA-only. Encoder layers 2–19 use m=2 in 3 groups of 6 (Full + 5 Reuse); `kv_source_layer_ids` = [2, 8, 14, 20]. Decoder layers 20–39 use m=1 (uncompressed) in 5 groups of 4. Group 1 is Full + 3 Reuse; groups 2–5 are Reindex + 3 Reuse; `index_source_layer_ids` = [2, 8, 14, 20, 24, 28, 32, 36].
  - Indexer: 32 heads × 128; top-k 512.
- **Hierarchical Sparse Indexer:**
  - The first Full decoder layer scores all positions, then selects 2048 blocks × 8 positions = **16,384-position candidate pool**.
  - Later Reindex layers score only that pool, so per-query indexer cost is **constant in context length**.
  - It is introduced in post-training, with the train-time restriction identical to inference.
- **FP4 main KV:**
  - E2M1 with one E4M3 scale per 16 channels, NVFP4-like but with no global scale.
  - Quantised after RoPE. QAT in post-training.
  - SWA KV stays FP8 because it is "sensitive".
  - Formats from FlashMLA: V4.1 FP8 = 528 B/entry (all 512 dims FP8 + 16 UE8M0 scales per 32 dims); FP4 = **288 B/entry**.
- **Global KV = 890 B/token** for the whole model, about ¼ of V4-Flash and 1/437 of V1.
  - [estimate] check: 3 encoder Full layers × (288 + ~68)/2 + 1 decoder Full layer × (288 + ~68) ≈ 534 + 356 = 890 ✓.
- **Decode FLOPs:** grow only about +25% from 4K to 1M context (Fig. 2).
- **SWA Bounded Replay:** on a prefix-cache hit with SWA miss, recompute only the last n_win tokens instead of L·n_win. "Negligible" degradation, and replay is simulated during post-training. Persistent KV becomes 1/8 of V4.
- **Single-Pass mHC:**
  - The input mix uses the *previous* block's A_{l−1} (X_{l+1} = B_l X_l + C_l F_l(A_{l−1} X_l)), so one tiled pass can do residual update, input mix and coefficient prediction.
  - **Mega-mHC** kernel: (2n+2)d activation traffic vs (4n+4)d originally (halved). "Negligible" quality cost. Pretraining still uses the multi-kernel form.
- **Engram in production:**
  - 2 modules at layers 1 and 14, 98B each; N-gram orders {2, 3, 4}; 8 heads; 2048 dims per order.
  - Table size about 16M-entry primes per head (`engram_num_embeddings` about 384M rows per module).
  - FP8 tables and projections. **The short conv is dropped.**
  - Prefetched over RDMA from host.
  - Optimised with momentum + **Sinkhorn-balanced updates** (alternating row/column ℓ2 normalisation, K=11, γ=0.18), also used for token embedding and head. Engram LR ×5.
- **DSpark replaces MTP:**
  - No MTP during pretraining; DSpark is trained afterwards with the backbone frozen.
  - 3 blocks, SWA 128, block 5, Markov rank 256, drafter MoE with 128 experts top-3. Target layers 37–39.
- **Head-wise Muon** for Q/K: "outperforms vanilla Muon".
- **Multimodal aux-free balancing:** separate per-modality bias vectors.
- **Kernel count:** reuse-mode layers run in **11 kernels at decode** (15 at prefill).
- **Base results vs V4-Pro-Base (49B active):**
  - MMLU-Pro 74.1 vs 73.5; HumanEval 79.4 vs 76.8; LongBench-V2 45.2 vs 51.5 (lower); SimpleQA 42.3 vs 55.2 (lower).
  - Comparison is against V4-Flash-Base: better on most benchmarks.
  - **Caveat:** V4.1 also changed data and added multimodality, so there is no clean per-component ablation.

---

## 3. Kernel and system repositories (insights only) [primary]

- **FlashMLA** (github.com/deepseek-ai/FlashMLA):
  - Dense MLA decode on H800: 3000 GB/s memory-bound, 660 TFLOPS compute-bound.
  - Sparse FP8 decode: 410 TFLOPS on H800.
  - As of 2026-09-30: **SM100 + Ascend 950 only, Hopper and V3/V3.2/V4.0 support removed** (old commit `ba89a34` keeps SM90).
  - A fused Q-norm + Q-RoPE + attention + O-RoPE(conj) + FP8-cast kernel.
  - KV entry formats per model: V3.2 656 B, V4 584 B, V4.1 528 B (FP8) or 288 B (FP4).
  - **No Ampere support at any point.**
- **DeepGEMM:**
  - SM90/SM100 only.
  - FP8/FP4/BF16 GEMMs, "Mega MoE" (EP dispatch + GEMM1 + SwiGLU + GEMM2 + combine in one kernel), FP8/FP4 MQA-logits for the indexer, Mega-mHC, Mega-Gate.
  - UE8M0 packed scales on SM100.
  - Up to 1550 TFLOPS on H800.
- **DeepEP / 3FS / DualPipe / EPLB / LPLB:** multi-node expert-parallel infrastructure, irrelevant for a single GPU. Their lesson is that FP8 dispatch and BF16 combine are acceptable.
- **DeepSelect:** top-k kernels for DSA. **TileKernels:** TileLang kernels.
- **Implication [estimate]:** Tailord must implement on sm_86, in Triton or CUDA:
  - the sparse gather-attention;
  - the indexer (FP16/INT8 instead of FP8/FP4 MMA; KV can be *stored* FP8/FP4 and dequantised in registers);
  - Sinkhorn mHC fused residual;
  - Engram gather.

  NSA's Triton kernels are the only DeepSeek sparse-attention kernels shown to run on Ampere.

---

## 4. Verification of the existing notes (02_llm_architectures.md §3.1)

| Existing claim | Verdict |
|---|---|
| V2 236B/21B, d_c=512, d_r=64, 576 elem/token, absorbed decode, KV −93.3%, 5.76× throughput | ✔ [primary] |
| "MLA > MHA while MQA/GQA < MHA" | ✔ [primary], but these are two separate experiments (7B dense; 16B and 250B MoE) |
| V2 2 shared + 160 routed top-6 device-limited | ✔ (M=3 devices) [primary] |
| V3 671B/37B, 61 layers, d=7168, 128 heads, q-LoRA 1536, 1+256 f_e=2048 top-8 sigmoid, ≤4 nodes | ✔ [primary] |
| Aux-free "tiny sequence-wise aux loss kept" | ✔ α=1e-4 [primary] |
| MTP 85–90% acceptance, ~1.8× TPS | ✔ [primary] |
| V3.1 UE8M0, arch unchanged | ✔ [primary]; add 630B + 209B extension tokens |
| NSA l=32, stride 16, 64-token blocks, n=16, window 512 | ✔; n=16 *includes* 1 initial + 2 local blocks |
| NSA "~11.6× decode speedup" | ✖ **Expected** from memory volume (Table 4), not measured. Measured: 9.0× forward / 6.0× backward at 64K on A100 |
| DSA: 64 × 128 FP8 ReLU indexer, top-2048, MLA-MQA, dense warm-up then sparse | ✔. Add: single shared indexer key (128-d), Hadamard rotation, KL-to-attention distillation with detached input, 2.1B + 943.7B CPT tokens |
| DSA "benchmark parity" | ✔ "no substantial degradation" [primary] |
| V4 sizes, 1M ctx, CSA 4× gated pooling + positional bias, FP4 indexer, SWA | ✔. Indexer FP4 QK is stated as post-training QAT (§5.2.1) [primary]. The pretraining indexer precision is not stated; FP8 as in V3.2 is likely [estimate] |
| V4 "Layout: layers 0–1 HCA" | ✖ **Pro only**. Flash layers 0–1 are pure SWA (config) |
| V4 "MTP block uses SWA only" | ✔ (compress_ratio 0 for the MTP layer) |
| V4 "KV mostly FP8, RoPE dims bf16" | ✔ 584 B/entry (V4.0). V4.1 quantises RoPE dims too, and uses FP4 for compressed KV |
| mHC "doubly-stochastic", builds on HC arXiv:2409.19606 | ✔ [primary] |
| V4 Muon, FP4 experts | ✔ [primary]; FP4 via MXFP4 QAT in post-training only |
| V4 1M: Pro 27% FLOPs / 10% KV, Flash ~10% / ~7% | ✔ (Fig. 1: 3.7×, 9.8×, 9.5×, 13.7×) |
| Catalog CSA_HCA `confidence: secondary` | → upgrade to primary; MRCR claim "8-needle >0.82 to 256K" not found in V4 paper (not verified) |
| Catalog HyperConnections_mHC params "~n²+2nd" | ✖ The dynamic version is n·d·(n²+2n) + n²+2n static + 3 gates **per sublayer**, i.e. 96d per sublayer, 192d per block at n=4 |
| Catalog MLA decode intensity "~240 for n_h=128" | ✔ order-of-magnitude [estimate] |
| *Missing entirely* | V4.1 (CED, CSA2, HSI, Single-Pass mHC, FP4 KV), Engram, DSpark, hash routing, sqrt-softplus router, grouped O-projection, output inverse-RoPE, SwiGLU clamp, Anticipatory Routing |

---

## 5. Scale-evidence matrix (max DeepSeek-trained scale per component)

| Component | Max total / active params | Tokens | Trained from scratch? | Source |
|---|---|---|---|---|
| DeepSeekMoE (fine-grained + shared) | 1.6T / 49B (V4-Pro) | 33T | yes | 2606.19348 |
| Aux-loss-free bias | 1.6T / 49B; 552B / 16B | 33T; 45T | yes | 2606.19348, 2609.19969 |
| Sigmoid router | 671B / 37B | 14.8T | yes | 2412.19437 |
| sqrt(softplus) router | 1.6T / 49B | 33T | yes | 2606.19348 |
| Hash-routed MoE (first 3 layers) | 1.6T / 49B | 33T | yes | 2606.19348 |
| MLA | 671B / 37B | 14.8T + 0.84T + 0.94T | yes | 2412.19437 |
| DSA (MLA + lightning indexer) | 671B / 37B | 0.94T CPT | **no (CPT)** | 2512.02556 |
| CSA + HCA + SWA + sink + shared-KV MQA c=512 | 1.6T / 49B | 33T (dense for the first ~1T) | yes, dense warm-up | 2606.19348 |
| CSA2 + CED + HSI | 552B / 16B | 45T (HSI only in post-training) | yes | 2609.19969 |
| FP4 KV (QAT) | 552B / 16B | post-training only | no | 2609.19969 |
| MTP depth 1 | 1.6T / 49B | 33T | yes | 2606.19348 |
| DSpark | drafter on 552B target | post-pretraining | n/a | 2609.19969 |
| mHC (n=4) | 1.6T / 49B; 552B | 33T; 45T | yes | 2606.19348 |
| Single-Pass mHC | 552B / 16B | 45T (the shift is trained, per the paper) | yes | 2609.19969 |
| Engram | 196B table + 552B backbone | 45T | yes | 2609.19969 |
| NSA | 27B / 3B | 270B | yes | 2502.11089 |
| FP8 training (E4M3, blockwise) | 1.6T | 33T | yes | 2412.19437, 2606.19348 |
| Muon (+ head-wise) | 1.6T / 49B | 33T | yes | 2606.19348 |
| SwiGLU clamp ±10 | 1.6T / 49B | 33T | yes | 2606.19348 |

---

## 6. Relevance to a single 24 GB GPU at batch 1 [estimate unless tagged]

**Per-token, per-layer decode bytes at context t**, using DeepSeek's own storage formats. Each B figure is a per-token *read* at decode.

| Operator | Per-token cache growth | Decode read at t | Decode attention FLOPs |
|---|---|---|---|
| MLA bf16 (d_c=512, d_r=64) | 1152 B | 1152·t | ≈ 2·n_h·(2·512+64)·t |
| MLA FP8 (V3.2 format) | 656 B | 656·t | same |
| DSA (V3.2) | 656 + 132 B | 132·t + 656·2048 | indexer 2·64·128·t + MLA on 2048 |
| CSA (V4, m=4, k=512) | 584/4 + 68/4 ≈ 163 B | 17·t + 584·(512+128) | indexer 2·H_I·128·t/4 + 4·n_h·512·640 |
| HCA (V4, m′=128) | 584/128 ≈ 4.6 B | 4.6·t + 584·128 | 4·n_h·512·(t/128+128) |
| CSA2-Reuse (V4.1) | 0 (shares) | 288·512 + 528·128 | 4·n_h·512·640 |

**Takeaways:**
- **Compute side:**
  - At n_h=64 and c=512, attention costs about 131 kFLOP per selected entry read (about 584 B) → about 224 FLOP/B. The 3090 Ti ridge is about 80 FLOP/B (fp32-acc HMMA) or about 160 FLOP/B (fp16-acc).
  - So V4-style attention **is compute-bound on a 3090 Ti at batch 1** unless n_h ≤ about 16–24.
  - With DSpark/MTP verification (s_q = 5–7), the problem gets worse.
  - **Pick n_h for intensity ≈ ridge.**
- **Memory side:**
  - With HCA/CSA, the per-token cache is tiny. A 32-layer small model at 128K context needs only about 0.3–0.7 GB of KV.
  - The SWA state (128 × 584 B × L) is fixed.
  - This frees VRAM for MoE experts.
- **MoE at batch 1:**
  - Bandwidth scales with active parameters; VRAM scales with total parameters.
  - With Engram, 20–25% of the "inactive" budget can move to host DRAM at about 3% throughput cost (H800 measurement).
  - On PCIe4 x16 (~25 GB/s) at batch 1, a V4.1-size Engram fetch is about 12 KB/token, which is negligible.
  - Hash-routed early-layer experts are also token-deterministic and can be prefetched.
- **Speculative decoding:** MTP-1 (85–90% acceptance) and DSpark (τ ≈ 3.5–6) turn idle compute into tokens. **However**, they compete with the compute-bound attention noted above. Joint design is required.
- **Kernels:** none of DeepSeek's kernels run on sm_86. The ops are still all expressible as gather + small-GEMM, and NSA's Triton design was demonstrated on A100.

---

## 7. Trainability tricks used by DeepSeek (checklist for Tailord training)

1. **QK normalisation:** RMSNorm on q per head and on the KV entry (V4). Muon then needs no QK-Clip. [primary]
2. **SwiGLU clamp:** up-projection to [−10, 10], gate ≤ 10 (V4, V4.1). Removes outliers that trigger MoE loss spikes. [primary]
3. **Anticipatory Routing:** route with stale parameters θ_{t−Δt}, only after a detected spike. [primary]
4. **mHC Sinkhorn:** 20 iterations; gates α initialised small; A, C passed through sigmoid. [primary]
5. **Aux-free bias:** u=0.001, plus a sequence loss at 1e-4. Freeze the bias (u=0) for the final 500B tokens (V3). [primary]
6. **Dense first:**
   - First layer(s) dense, or a dense FFN at layer 0 "for stability" (NSA, V2, V3).
   - V4 replaces these with hash-routed MoE.
   - Dense attention for the first 1T tokens before sparse (V4). [primary]
7. **Indexer training:** KL to summed main-attention scores, detached input (V3.2). [primary]
8. **Engram:** conv initialised to zero (identity at start); LR ×5; no weight decay; Sinkhorn-balanced or Adam updates. [primary]
9. **FP8:** fine-grained 1×128 / 128×128 scales, FP32 promotion every 128 MACs, power-of-2 (UE8M0) scales. On the 3090 Ti this is moot: there is no FP8 MMA, so use BF16/FP16. [primary / estimate]
10. **MTP loss weight:** 0.3 → 0.1 at LR decay. [primary]

---

## References (all primary unless noted)
- DeepSeekMoE: https://arxiv.org/abs/2401.06066 · config https://huggingface.co/deepseek-ai/deepseek-moe-16b-base
- DeepSeek-V2: https://arxiv.org/abs/2405.04434 · https://huggingface.co/deepseek-ai/DeepSeek-V2 · DeepSeek-V2-Lite config
- Aux-loss-free balancing: https://arxiv.org/abs/2408.15664
- DeepSeek-V3: https://arxiv.org/abs/2412.19437 · https://huggingface.co/deepseek-ai/DeepSeek-V3
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- NSA: https://arxiv.org/abs/2502.11089
- Insights into DeepSeek-V3: https://arxiv.org/abs/2505.09343
- DeepSeek-V3.1: https://huggingface.co/deepseek-ai/DeepSeek-V3.1
- DeepSeek-V3.2(-Exp): https://arxiv.org/abs/2512.02556 · https://huggingface.co/deepseek-ai/DeepSeek-V3.2 (inference/model.py)
- mHC: https://arxiv.org/abs/2512.24880
- Engram: https://arxiv.org/abs/2601.07372 · https://github.com/deepseek-ai/Engram
- DeepSeek-V4: https://arxiv.org/abs/2606.19348 · https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro (config.json, inference/model.py) · https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash
- DSpark: https://arxiv.org/abs/2607.05147 · https://github.com/deepseek-ai/DeepSpec · https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7
- DeepSeek-V4.1-Flash: https://arxiv.org/abs/2609.19969 · https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash · -1017
- Kernels: https://github.com/deepseek-ai/FlashMLA (incl. commit ba89a34 README) · https://github.com/deepseek-ai/DeepGEMM · DeepEP, 3FS, DeepSelect, TileKernels READMEs
- [secondary, not relied on] arXiv:2610.35671 (third-party V4.1-1017 safety eval); SCMP/Introl coverage of mHC/Engram
