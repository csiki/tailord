# Qwen (Alibaba), Ant Group (inclusionAI) and ByteDance Seed: architecture review, 2024 to Oct 2026

Compiled 2026-10-28 for Tailord. The target is an RTX 3090 Ti: 24 GB, sm_86, about 1 TB/s, no FP8, and batch-1 decode that is bandwidth-bound.

Tags:

- **[primary]** means the claim was checked against the primary source in this pass: an arXiv abs or html page, an HF `config.json` or model card, a GitHub tech-report PDF, or the reference modeling code in transformers.
- **[secondary]** means it comes from search snippets or third parties, or the primary source was not fetched.
- **[estimate]** means it is our own arithmetic.

HF configs were pulled raw from `https://huggingface.co/<repo>/raw/main/config.json`.

This file supersedes §3.2 (Qwen) and the Ant and ByteDance bullets of §3.7 in `../02_llm_architectures.md`. Corrections are listed in §4.

---

## 0. Executive summary

1. **Qwen3.8-Flash-Next (Aug 2026), described as the "Qwen4 architecture preview", is the most important new primary source** [primary: HF card, `tech_report.pdf` on GitHub, transformers `modular_qwen4_exp.py`].
   - Size: 125B total, 6B active, plus 51B n-gram embedding tables held off-accelerator.
   - It adds four components on top of the Qwen3.5 GDN/gated-attention hybrid:
     - **Qwen Sparse Attention (QSA)**: a block-compressed DSA-style indexer, r=4, budget 2048 tokens.
     - **Gated Residual (GR)**: 4-branch widened residual stream with an elementwise sigmoid read gate from a low-rank bottleneck, a per-branch scalar write, and no H_res. It replaces pre-norm.
     - **Hashed bigram/trigram n-gram embedding**: Engram-like, injected once at layer 2 and prefetched from host RAM.
     - **Muon** with a refitted batch-size and LR law.
   - Result: it matches the 397B-A17B previous flagship on 8 of 14 base benchmarks, at 1/3 the active parameters, 1/3 the tokens and about 1/9 the FLOPs.
   - Every component has a numeric ablation in the report (§1.9).
2. **The Qwen family is now uniformly a 3:1 GDN : gated-attention hybrid** [primary, configs].
   - Covered: Qwen3-Next, Qwen3-Coder-Next, Qwen3.5 (0.8B to 397B), Qwen3.6 (27B, 35B-A3B), Qwen3.8 (27B, 2.4T-A95B, Flash-Next).
   - Attention side: head_dim 256, partial RoPE of 64 dims, θ=1e7, 2 or 4 KV heads.
   - Recurrent side: GDN 16 QK heads × 128, with V heads ∈ {16, 32, 48, 64, 128}.
   - Recurrent state is fp32 (`mamba_ssm_dtype: float32`).
3. **The Qwen3.8 report has a primary-source scale-matched ablation for the GDN hybrid.**
   - Setup: 25B-A3B, 400B + 80B tokens; full attention vs SWA-128 3:1 hybrid vs GDN 3:1 hybrid.
   - Benchmark average: 49.87 / 51.15 / **53.81**.
   - This is the strongest evidence that GDN hybrids beat full attention at fixed active compute.
4. **Ant (Ling 2.0 to 3.1)** [primary, mostly via the delegated sweep]:
   - MoE: 1/32-activation (256 experts, top-8, +1 shared, sigmoid aux-free, group routing), MTP, QK-norm, partial RoPE 0.5.
   - Scale: trained to 1T total / 51B active on 20T tokens.
   - Linear-attention lineage: Lightning (fixed decay) 1:4 or 1:7 hybrids in Ring-linear-2.0, then MLA + Lightning 1:7 (Ling 2.5/2.6), then MLA + KDA 1:7 (Ling-3.1-flash, 560B-A25B).
   - The "efficiency leverage" law (2507.17702) is primary-verified, with exact fits. The headline is that a 17.5B-A0.85B MoE matches a 6.1B dense model trained on 1T tokens.
5. **ByteDance Seed** [primary, via the delegated sweep]: the strongest architecture work is residual widening and sparse memory/embedding.
   - Residual widening: HC n=4 (7B, 500B tokens), Frac-Connections (7B MoE, 3T tokens), VWN (A3.3B, about 3T tokens, 2.5× token efficiency).
   - Sparse memory/embedding: UltraMemV2 (120B total / 2.5B active, matches MoE after CT), Over-Encoding (OE) n-gram input vocab (26B embedding params).
   - Model disclosures are thin: Seed-OSS-36B (dense GQA, **QKV bias**) and Seed-Coder-8B (Llama, 32L). Seed1.5 is 200B/20B MoE; Seed2.0 has no architecture disclosure.

**Best fits for a single 24 GB GPU at batch-1 decode** [estimate]:

- **GDN 3:1 hybrid.** O(1) state of 1–2 MiB per layer in fp32, and 2–4 KV heads × 256 on the 1-in-4 attention layers.
- **N-gram or over-encoded embeddings.** About 5 KB of host reads per token for 51B of parameters.
- **Gated attention output gate.** Parameter cost is d×n_h·d_h, with consistent PPL/MMLU gains and stability.
- **Small-expert, high-sparsity MoE.** It only pays off if the total parameters fit in VRAM at 4-bit, or with expert offload.
- **GR widening.** It costs about 10% extra parameters at r=d/8, while its activation traffic at batch 1 is negligible.

---

## 1. Qwen (Alibaba)

### 1.1 Qwen2.5 (Dec 2024): arXiv:2412.15115 [primary: abs + configs]

- **Data:** 18T tokens (up from 7T).
- **Architecture:** Llama-like with GQA, QKV bias, SwiGLU, RMSNorm, RoPE θ=1e6. The small sizes use tied embeddings.
  - 0.5B: 24L, d=896, 14q/2kv, f=4864, V=151,936, tied.
  - 7B: 28L, d=3584, 28q/4kv, f=18,944, untied, V=152,064.
  - Both from configs [primary].
- **MoE variants:** Qwen2.5-Turbo/Plus are API-only MoE [primary, abs].
- **Long context:** YaRN + DCA; the 1M models used sparse prefill [secondary].

### 1.2 Qwen3 (Apr/May 2025): arXiv:2505.09388 [primary]

- **Data:** 36T tokens, 119 languages.
  - S1: more than 30T @ 4K.
  - S2: about 5T reasoning-heavy @ 4K.
  - Long-context stage: hundreds of billions @ 32K, with RoPE base 1e4 → 1e6, plus YaRN + DCA for 4× extrapolation.
- **Architecture changes:** QKV bias removed and **QK-Norm** added. MoE has 128 experts, top-8, **no shared expert**, and a **global-batch load-balancing loss** (arXiv:2501.11873, up to 42.8B on 400B tokens [primary, abs]). Vocab is 151,669 (padded to 151,936).

| model | L | d | f | q/kv | head dim | tied | ctx |
|---|---|---|---|---|---|---|---|
| 0.6B | 28 | 1024 | 3072 | 16/8 | 128 | Y | 32K |
| 1.7B | 28 | 2048 | 6144 | 16/8 | 128 | Y | 32K |
| 4B | 36 | 2560 | 9728 | 32/8 | 128 | Y | 128K |
| 8B | 36 | 4096 | 12288 | 32/8 | 128 | N | 128K |
| 30B-A3B | 48 | 2048 | moe 768 ×128, top-8 | 32/4 | 128 | N | 128K |

- **Small models:** the dense models from 0.6B to 14B and 30B-A3B are trained by **strong-to-weak distillation** (off-policy, then on-policy logit KL). For 8B this is about 1/10 the GPU-hours of RL.
- **Ablations:** the report has no architecture ablations [primary].
- **Relevance:** the Qwen3-0.6B/1.7B shape (d=1024/2048, 28L, head_dim 128 with 16q/8kv) is the scale-proven small dense baseline. Its KV cache is 4 KB/token/layer in bf16, which is 112 KB/token for 28 layers [estimate].

### 1.3 Gated Attention paper: arXiv:2505.06708 (May 2025; NeurIPS 2025 oral per secondary) [primary: abs + html tables]

- **Setup:** 30 variants. The MoE model is "15A2B" (15B total, 2.54B active), with ablations at 400B tokens. The dense model is 1.7B, run at 400B, 1T and 3.5T tokens.
- **MoE results (400B tokens):**
  - Baseline: PPL 6.026, MMLU 58.79, GSM8K 52.92.
  - **SDPA-output elementwise sigmoid gate (G1)**: PPL **5.761**, MMLU **60.82**, GSM8K **55.27**, Hellaswag 74.64 vs 73.07, for +201M params.
  - Headwise G1 (+1.6M params): PPL 5.792, MMLU 60.05. This is almost as good at about 1/100 the parameters.
  - Value gate G2: 5.820.
  - Key or query gates: no gain (6.016 and 5.981).
  - Dense output gate G5: 6.017.
  - Additive SiLU: 5.821.
  - Adding params instead of a gate gives about 5.95–5.98 (more KV heads, q heads, or 4 more experts).
- **Dense 1.7B results:**
  - At 3.5T tokens: PPL 6.180 → 6.130, MMLU 59.10 → 59.61, HumanEval 34.15 → 37.80.
  - 48L at 1T tokens: the baseline **diverges at LR 8e-3**, while the gated model trains and reaches MMLU 56.47 (vs 54.44 for the baseline at its best LR).
- **Attention sink:** first-token attention share falls from 0.467 to 0.048, and max activation from 1053 to 94.
- **Long context (RULER with YaRN):** 64k goes 37.51 → 66.60 and 128k goes 31.65 → 58.82.
- **Latency:** under 2% wall-clock.
- **Relevance:** cheap at decode. The headwise variant adds only n_h·d parameters. It also removes massive activations, which matters for **INT4/INT8 weight-activation quantization** on Ampere, a point the later sinks paper makes too (§1.8).

### 1.4 Qwen3-Next-80B-A3B (Sep 2025) [primary: HF card + config]

- **Data and claims:** 15T pretraining tokens. Under 10% of Qwen3-32B's training cost, with better base results and more than 10× throughput beyond 32K context.
- **Shape:** 48L, d=2048, layout 12 × (3 × (GDN → MoE) + 1 × (GatedAttn → MoE)).
- **GDN:** 16 QK heads, 32 V heads, d_k = d_v = 128, conv K=4.
- **Attention:** 16q/2kv, head_dim 256, partial RoPE 0.25 (64 dims), θ=1e7.
- **MoE:** 512 experts, top-10 + 1 shared, f_e = f_s = 512, `norm_topk_prob`, router aux coefficient 1e-3.
- **Other:** vocab 151,936, untied. Zero-centered, weight-decayed norm; MTP.
- **Qwen3-Coder-Next (Jan 2026):** identical shape, θ=5e6 [primary config].

### 1.5 Qwen3.5 (Feb 2026), Qwen3.6 (Apr 2026), Qwen3.8-27B / 2.4T-A95B (Aug 2026) [primary: configs + cards]

- **No tech report:** Qwen3.5's pretraining token count is undisclosed [secondary: search found none]. The blog says early-fusion native multimodal.
- **Shared settings across all models below:**
  - Vocab 248,320. `attn_output_gate: true`. Partial RoPE 0.25 (64 of 256 dims), θ=1e7.
  - Interleaved mRoPE with sections [11,11,10]. Context 262,144 native, 1M with YaRN. 1 MTP layer (multi-step trained). GDN conv K=4. fp32 SSM state.

| model | L | d | FFN / MoE | attn q/kv ×256 | GDN qk/v heads ×128 | tied | GDN state (fp32) [est] | KV bf16 / token [est] |
|---|---|---|---|---|---|---|---|---|
| 3.5-0.8B | 24 | 1024 | f=3584 | 8/2 | 16/16 | Y | 18 MiB | 12 KB |
| 3.5-2B | 24 | 2048 | f=6144 | 8/2 | 16/16 | Y | 18 MiB | 12 KB |
| 3.5-4B | 32 | 2560 | f=9216 | 16/4 | 16/32 | Y | 48 MiB | 32 KB |
| 3.5-9B | 32 | 4096 | f=12288 | 16/4 | 16/32 | N | 48 MiB | 32 KB |
| 3.5/3.6/3.8-27B | 64 | 5120 | f=17408 | 24/4 | 16/48 | N | 144 MiB | 64 KB |
| 3.5/3.6-35B-A3B | 40 | 2048 | 256e top-8 +1sh, 512 | 16/2 | 16/32 | N | 60 MiB | 20 KB |
| 3.5-122B-A10B | 48 | 3072 | 256e top-8 +1sh, 1024 | 32/2 | 16/64 | N | – | – |
| 3.5-397B-A17B | 60 | 4096 | 512e top-10 +1sh, 1024 | 32/2 | 16/64 | N | – | – |
| 3.8-2.4T-A95B | 92 | 8192 | 512e top-10 +1sh, 2048 | 64/4 | 16/128 | N | – | – |

For comparison, Qwen3-8B (pure GQA) needs **144 KB/token**, while Qwen3.5-9B needs 32 KB/token plus a 48 MiB constant. The break-even is about 380 tokens [estimate].

- **Quantized releases:** official FP8 (block) and GPTQ-Int4 checkpoints of Qwen3.5 and 3.6. **No official QAT release was found** [secondary: search]; the INT4 Qwen3.6 checkpoints on HF are third-party (AutoRound, AWQ).
- **Qwen3.8 GDN output gate:** 27B and 2.4T configs set `output_gate_type: "swish"`, while Flash-Next uses `"sigmoid"`. The report says sigmoid "consistently improves" over SiLU [primary].
- **Qwen3.7:** Qwen3.7-Plus appears only as an API model. The Qwen3.8 report gives its base as 397B / 17B active [primary: Tab. 11].
- **Scale evidence:** the 3:1 GDN hybrid is now trained up to 2.4T total / 95B active [primary card]. Token counts for that model are not disclosed.

### 1.6 ParScale: "Parallel Scaling Law for Language Models", arXiv:2505.10475 (May 2025) [primary: abs + html]

- **Method:** P learnable prefixes (prefix-tuning, so effectively P KV caches) run P parallel streams. A dynamic weighted aggregation MLP adds about 0.2% parameters per stream.
- **Scaling law:** L = (A / (N·(k·log P + 1)))^α + E, with k = 0.39 (Stack-v2 Python) and 0.33 (Pile).
- **Scale:**
  - Scaling sweeps up to 4.7B parameters at 42B tokens.
  - 1.8B trained on 1T tokens, followed by 20B tokens of ParScale training.
  - P=1 → 8: GSM8K 28.7 → 38.4, math average +7.3%, code +4.3%, general +2.6%.
- **Cost:** at batch 1, ParScale uses 22× less extra memory and adds 6× less extra latency than parameter scaling for the same gain (1.6B model, P=8).
- **Relevance:** directly targets the batch-1, bandwidth-bound regime. It turns idle tensor FLOPs into quality, since P streams reuse the same weights, so the weight bytes per token are unchanged.
  - The cost is P× the KV/state. For GDN hybrids that means P× the 18–48 MiB state.
  - On a 3090 Ti at batch 1 (ridge about 80–160 FLOP/B), P=4–8 is nearly free in FLOPs [estimate].
  - Not adopted in any shipped Qwen model, so its scale evidence is weak.

### 1.7 Qwen3.8-Flash-Next (Aug 2026): "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability"

Sources [primary]:

- Card: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- Tech report: https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf
- Reference code: transformers `models/qwen4_exp/modular_qwen4_exp.py` (model_type `qwen4_exp_text`)

**Config:**

- 48L, d=2560, layout 12 × (3 × (GDN → MoE) + 1 × (QSA → MoE)).
- GDN: 16 QK and 48 V heads × 128, sigmoid output gate.
- QSA: 24q/2kv × 256, rope dim 64.
  - Indexer: MQA with 4 q heads + 1 k head × 128, partial RoPE 64/128, compress ratio r=4, budget 2048 tokens (512 blocks) plus the tail of the incomplete block.
- MoE: 512 experts, top-10 + 1 shared, f_e = 640.
- GR: `hc_count` 4, `hc_lowrank` 320 (= d/8).
- N-gram: n=3 (bigram + trigram), `heads_per_ngram` 8, so 16 hash heads.
  - Each head has a prime-sized table of about 20M rows (`ngram_vocab_size_base` 2e7), with per-head dim = 2560/16 = 160.
  - 16 × 20M × 160 = **51.2B params**, which checks out [estimate].
  - Injected only at layer 2 (`ple_layer_ids [2]`).
- MTP: 1 layer, which also uses QSA and reuses its top-k indices.
- Tokens: about 1/3 of Qwen3.7-Plus's, which is not disclosed. QSA continued pretraining (CPT): 2B indexer warm-up tokens + about 200B sparse tokens at 256K context.

### 1.8 "A Unified View of Attention and Residual Sinks: Outlier-Driven Rescaling is Essential for Transformer Training", arXiv:2601.22966 (Jan 2026) [primary: abs]

- **Claim:** attention sinks and residual sinks act as rescaling factors through softmax and RMSNorm.
- **Evidence:** removing normalization removes the outliers but hurts stability. Clipping the outliers hurts performance.
- **Fix:** explicit gated rescaling, the **GatedNorm** of the Qwen3.8 report:

  `GatedNorm(u) = RMSNorm(u) ⊙ σ(W2·SiLU(W1·RMSNorm(u)))`, with low-rank W1 and W2.

  It gives about +2 points on average, and about 1.2 points of degradation under W4A4 (vs larger degradation for the baseline).
- **Qwen3.8 stress test at 3× the optimal LR, with AdamW:** spikes fall from 32.0 to 3.2 per 10k steps, and clip crossings from 256 to 20 [primary].
- **Relevance:** better W4A4/W8A8 robustness matters on Ampere, which has INT8/INT4 tensor cores but no FP8.

### 1.9 Qwen3.8 report: component ablations [primary, tables transcribed]

**GDN hybrid vs alternatives** (Tab. 1). Setup: 28-layer 25B-A3B MoE, 400B tokens @ 4K + 80B @ 32K. Both hybrids are 3:1, and the SWA window is 128.

| arch | MMLU | MMLU-Pro | MATH | GSM8K | BBH | MMMLU | EvalPlus | MultiPL-E | avg (9) |
|---|---|---|---|---|---|---|---|---|---|
| full attention | 62.65 | 37.59 | 49.40 | 75.13 | 63.78 | 47.74 | 51.01 | 39.73 | 49.87 |
| SWA hybrid | 66.30 | 40.67 | 45.48 | 74.22 | 65.88 | 51.33 | 52.12 | 41.93 | 51.15 |
| GDN hybrid | 66.26 | 42.82 | 53.98 | 77.07 | 68.72 | 54.83 | 49.71 | 47.48 | **53.81** |

Other GDN and attention findings:

- NoPE in the full-attention layers matches RoPE during pretraining but causes **far more endless generations after post-training**. Qwen therefore keeps RoPE [primary].
- The GDN uses a sigmoid output gate on a zero-centered RMSNorm output: `o = W_o[σ(W_z x) ⊙ RMSNorm(y)]`, with q and k L2-normalized after SiLU(ShortConv).
- `α_t = exp(−exp(A)·softplus(W_α x + b_α))`.
- FlashQLA (TileLang) runs 2–3× faster forward and about 2× faster backward than the FLA Triton kernels (github.com/QwenLM/FlashQLA).

**QSA vs full attention** (Tab. 2–4, Flash-Next CPT):

- Short-context average: 75.9 → **76.8**.
- RULER 512K–1M: 90.08 → 93.00. MRCR-8needle @1M: 20.71 → 26.44.
- MTP acceptance with 4-step speculation: 4.06 → 4.07.
- LM-loss gap: about 1e-4.
- Ablations at 35B-A3B:
  - Compression r=4 matches full attention at 0.25× the indexer latency.
  - Cross-layer IndexShare stays below the baseline even at 0.5×.
  - 4 indexer q heads are enough.
- Kernel speed @1M context vs FlashInfer paged GQA: **7.6× prefill, 4.9× decode**. Speedups only start at 64K or more.
- Batch-1 relevance: QSA does **nothing** below about 64K context. It is a long-context feature only.

**Residual designs** (Tab. 5). Setup: 25B-A3B, 560B tokens, n_r = 4.

| residual | loss | avg (9 bench) |
|---|---|---|
| pre-norm | 1.617 | 50.91 |
| mHC static (≈ AltUp-style, zero matmuls) | 1.596 | 52.49 |
| mHC dynamic | 1.594 | 54.47 |
| **GR** | **1.590** | **54.66** |

- Simplified AltUp widening alone, with no matmuls, gives loss −0.01 at 25B-A3B on 400B tokens.
- Mixing operator H_res: adds nothing once the read and write are expressive.
- Sigmoid vs tanh: sigmoid is better than tanh in both loss and stability.
- Read granularity: an elementwise read helps, while an elementwise write does not.
- Normalization: group-RMSNorm per branch helps.
- **Sparse top-2 branch reads:** fine in pretraining but **degrade after post-training**, so they were rejected.
- **Residual stored in FP8:** about 0 quality loss, halving residual bytes.
- **AttnRes comparison** (Tab. 6, 28L):
  - Pre-norm: 1.789.
  - Block AttnRes: 1.773 (S=4) and 1.770 (S=2).
  - Full AttnRes 1.762 = GR 1.762.
  - GatedNorm adds −0.002 to −0.005 everywhere.
  - At 48L: Block AttnRes S=4 reaches 1.711, GR reaches 1.707.
- **Mechanism:** one branch becomes a long-range carrier (layer-0 output to the attention layers, typical skip about 10.9 layers), while the other three stay local.
- **GR equations** (from code):
  - `Rn = groupRMSNorm(R)`
  - `G = σ(W_u·SiLU(W_d·vec(Rn)/n))`
  - `x = mean_i(G_i ⊙ Rn_i)`
  - `s = 2σ(W_w·vec(Rn)/n)`
  - `R_i ← R_i + s_i·F(x)`
  - Separate GR modules for attention and MLP. No pre-norm. The final norm before the LM head is also a gated read.
- **Parameter cost** [estimate]: 2·n·d·r + n·n·d per GR.
  - Flash-Next: 6.6M per GR × 96 GRs = **0.63B params**, about 10% of the 6B active.
  - For a d=2048 small model: 4.2M per GR, 8.4M per layer.

**N-gram embedding** (Tab. 7–9). Setup: 300 tokens per active parameter.

- Without n-gram: loss 1.585, avg 45.44. Placing a single layer at layer 2: loss 1.541, avg **47.94**.
- Placement at layers 1–25 makes little difference, and multiple layers give no gain.
- Vocabulary scale (multiples of the 250K base vocab), with MoE held fixed:

  | n-gram vocab | loss |
  |---|---|
  | none | 1.585 |
  | 20× | 1.553 |
  | 50× | 1.541 |
  | 100× | 1.534 |
  | 200× | 1.526 |

  Benchmarks saturate around 50×, though Chinese benchmarks keep rising.
- At a fixed total parameter budget (experts traded for n-gram tables), the loss optimum is at 10× / 25%, but benchmarks show **no gain over MoE-only**. The authors conclude that n-gram tables and experts play different roles.
- Hashing (code):
  - `id = (t0·m0 XOR t1·m1 [XOR t2·m2]) mod p_head`, with distinct primes per head, plus an EOS-aware shift.
  - The 16 rows of dim 160 are concatenated into a 2560-dim embedding.
  - Then `key_proj` (2560 → 4·2560) and `value_proj` (2560 → 2560).
  - Gate per branch: σ(signed-sqrt(⟨RMSNorm(k_i), RMSNorm(h_i)⟩/√d)).
  - Then a dilated depthwise conv (K=4, dilation 3) + SiLU, added to all 4 residual branches.
- Optimizer note: the n-gram table uses Adam with no weight decay.
- **Decode cost** [estimate]:
  - 16 × 160 × 2 B = **5 KB per token** of host→GPU reads, plus a 33M-param projection.
  - On a 3090 Ti over PCIe 4.0 x16 (about 25 GB/s), 5 KB per token is irrelevant. The table could even sit in host RAM at int8.

**Optimizer and hyperparameters:**

- Muon (Polar-Express coefficients, 8 Newton–Schulz steps, update RMS-matched at 0.2·√max(A,B)) on the linear maps.
- AdamW for embeddings, LM head, router, GR low-rank projections, gates, and the per-head decay/β vectors.
- Fused parameters are split per head before orthogonalization.
- Refitted law: larger batch and LR.
  - 10.8B-A0.89B on 4T tokens: B = 25.2M is better than 12.6M by 7.2e-3 loss.
  - Batch-size warm-up gives no gain and costs 18.8% more steps.
- Stress test at 4× LR: AdamW + Qwen3.5 has 183 spikes per 10k steps; Muon + GR has **0**.
- Production loss at 276B tokens: −0.026 (GR) and −0.058 (full recipe) vs Qwen3.5 + Muon.

**Base results** (Tab. 11): Flash-Next-Base vs Qwen3.8-27B-Base vs Qwen3.7-Plus-Base (397B-A17B).

| benchmark | Flash-Next-Base | 3.8-27B-Base | 3.7-Plus-Base |
|---|---|---|---|
| MMLU | 90.36 | 87.51 | 90.43 |
| MMLU-Pro | 73.23 | 68.60 | 70.90 |
| MATH | 72.78 | 60.54 | 74.38 |
| SWEBench-Pretrain | 50.99 | 41.66 | 49.24 |

---

## 2. Ant Group / inclusionAI

Primary verification for this section was done by a delegated sweep, which fetched arXiv html/abs pages, HF configs and cards. Items marked [secondary] were not fetched.

### 2.1 Ling 1.0: "Every FLOP Counts", arXiv:2503.05139 (Mar 2025) [primary: abs + Ling-lite config]

- Sizes: Ling-Lite is 16.8B / 2.75B active; Ling-Plus is 290B / 28.8B active.
- Ling-lite config:
  - 28L, d=2048, 16q/4kv.
  - 64 experts, top-6, **2 shared**, f_e = 1408.
  - Vocab 126,464, θ=600k, NormHead.
- This is the coarse-grained, older generation, at about 16% activation.

### 2.2 "Towards Greater Leverage: Scaling Laws for Efficient MoE LLMs", arXiv:2507.17702 (Jul 2025, v4 Oct 2025) [primary]

- **Definition:** efficiency leverage EL = C_dense / C_MoE at equal loss. Fit over 300+ models up to 28B.
- **Hyperparameter laws:** η_opt = 1.1576·C^−0.1529 and B_opt = 0.0694·C^0.3644.
- **Allocation laws:**
  - Dense: M_opt = 0.0655·C^0.5422.
  - MoE: M_opt = 0.1915·C^0.5095 and D_opt = 5.2232·C^0.4905. MoE wants more data per parameter.
- **Unified law:** EL(A,G,C) = Â^(α + γ(log G)² + β·log G), with α = a + d·log C.
  - a = 1.23, d = −7.61e-2, γ = 1.67e-2, β = −1.17e-1.
  - Â is a saturating transform of A (A_start = 1.63e-2, A_max = 5.28e16).
  - The sign of d is inconsistent between the text and the table.
- **Findings:**
  - Lower activation ratio is always better (tested from 0.8% to 100%).
  - Loss is U-shaped in granularity G, with the optimum around **G ≈ 8–12**.
  - **One shared expert**: about 8.3% shared ratio at high compute.
  - 0–3 leading dense layers.
  - Attention at 30–40% of FLOPs.
- **Validation (Ling-mini-beta):**
  - 17.5B total / 0.85B active: 20L, d=2048, 384 experts × 384, top-12 + 1 shared, A ≈ 3.4%.
  - It matches a 6.1B dense model on 1T tokens: loss gap under 0.01, avg 45.5 vs 44.0. That is **about 7× EL**.

### 2.3 Ling 2.0: "Every Activation Boosted", arXiv:2510.22115 (Oct 2025) [primary]

- **Shared design:**
  - 256 experts, top-8, +1 shared (about 3.5% active).
  - Sigmoid router, aux-loss-free bias (γ=1e-3), group routing (8 groups, top-4), routed scale 2.5, fp32 router.
  - MTP with weight 0.1. GQA with head_dim 128, QK-Norm, partial RoPE 64/128, θ=600k.
  - Vocab 157,184, untied. Init std 0.006.

| model | L | d | q/kv | f_e | dense f | dense layers | total / active |
|---|---|---|---|---|---|---|---|
| Ling-mini-2.0 | 20 | 2048 | 16/4 | 512 | 5120 | 1 | 16B / 1.4B |
| Ling-flash-2.0 | 32 | 4096 | 32/4 | 1024 | 9216 | 1 | 103B / 6.1B |
| Ling-1T | 80 | 8192 | 64/8 | 2048 | 18432 | 4 | 1T / 51B |

- **Data:** 20T tokens @ 4K, then 150B to 32K, then YaRN to 128K, plus 600B tokens of CoT "pre-activation".
- **WSM:** checkpoint merging instead of LR decay, worth +1–2 points (arXiv:2507.17634).
- **FP8 training:** 1×128 / 128×128 blocks, loss within 0.25% of BF16 after 900B tokens.
- **"Wind tunnel" ablations:** 500M–8B runs predict the final loss within 0.01.
- **Ring-1T** (arXiv:2510.18855): the same backbone with RL only [secondary].

### 2.4 Ring-linear-2.0: "Every Attention Matters", arXiv:2510.19338 (Oct 2025) [primary]

- **Linear operator:** Lightning-style fixed-decay linear attention, `kv_t = λ·kv_{t−1} + k_tᵀ v_t`.
  - **Per-head power-law decay** schedule: loss −0.04 vs a linear schedule.
  - Sigmoid output gate, grouped RMSNorm, QK-norm, RoPE on half the dims inside the linear layers (loss −0.004).
- **Hybrid ratio:** linear : softmax-GQA is **4:1 for mini** and **7:1 for flash**.
- **Sizes:** mini is 16.4B / about 1.6B active, flash is 104B / about 7.4B active.
- **Conversion:** from Ling 2.0 bases with +600B / +1T CPT tokens; GQA → MHA for the linear layers.
- **Decode:** more than 2× Ring-2.0 at 64K output (SGLang, batch 64).
- **FP8 kernel library "linghe":** +50% training throughput.

### 2.5 Ling 2.5 / 2.6 (2026): MLA + Lightning hybrid [primary: Ling-2.5-1T card; arXiv:2606.15079]

- **Conversion:** Ling 2.0 base converted into MLA + Lightning at **1:7**, with group size 8. Group size 16 degraded.
- **Ling-2.5-1T:** 63B active, 29T total tokens (9T CPT).
- **Ling-2.6:** MLA via TransMLA conversion (q_lora 1536, kv_lora 512, qk 128 nope + 64 rope).
  - Recovery takes about 9.6T tokens.
  - FP8 from pretraining through SFT on the routed experts; the LM head runs in FP32 (about +2 reward).
- **Decode speed (flash, 4×H20, batch 32, 64K output):** 2.4× Qwen3.5-122B-A10B and 1.3× Nemotron-3-Super.

### 2.6 Ling-3.1-flash (Oct 2026): MLA + KDA [primary: HF config/card; no paper]

- **Shape:** 560B / 25B active. 72L, d=4096, 64 heads.
- **Attention:** **63 KDA + 9 gated-MLA** layers (7:1).
  - KDA: conv K=4, gate lower bound −5, "safe_gate".
- **MoE:** 512 experts, top-8, +1 shared, f_e = 1280, 4 dense layers.
- **Other:** MLA q 1536 / kv 512; ships in FP8 (128×128 blocks); MTP used for 3-token speculation; SwiGLU clamp of 10 on the last 8 layers.
- **Caveat:** one config field set was fetched under a garbled repo id, so re-check it.
- **Lineage:** Ant has moved from Lightning (fixed decay) to KDA (delta rule). This independently confirms that delta-rule linear attention beats fixed-decay linear attention at scale.

### 2.7 Diffusion and multimodal

- **LLaDA-MoE** (arXiv:2509.24389, 7B-A1B, about 20T tokens) [secondary].
- **LLaDA2.0** (arXiv:2512.15745, Dec 2025) [primary abs]: mini 16B and flash 100B. AR → diffusion conversion from Ling 2.0 via block-size warm-up then decay; the config is identical to Ling-mini-2.0.
- **Ming-Omni** (arXiv:2506.09344) [secondary]: Ling MoE backbone with per-modality routers. Ming-flash-omni is 100B-A6.1B.

### 2.8 Relevance to the 3090 Ti

- **Ling-mini-2.0 shape (16B / 1.4B active):** about 8–9 GB at 4-bit, with about 0.75 GB read per token. That gives a theoretical ceiling of about 1,300 tok/s at batch 1 [estimate]. In practice, 8 scattered 512×2048 expert GEMVs per layer will be launch- and latency-bound.
- **Design rules from the EL paper:** A ≈ 3%, G ≈ 8–12, 1 shared expert, 0–1 dense layers, sigmoid aux-free routing, MTP-1.

---

## 3. ByteDance Seed

Primary verification for this section was done by a delegated sweep, which fetched arXiv html/PDF pages and HF raw configs. arXiv HTML strips equations, so a few symbols could not be recovered (noted where they matter).

### 3.1 Residual and width family (Seed Foundation Model team)

**Hyper-Connections (HC)**, arXiv:2409.19606 (Sep 2024, ICLR 2025) [primary]

- **Mechanism:** n copies of the residual stream, with a learnable read (A_m), write (B) and mixing (A_r).
  - Static variant (SHC): learned scalars.
  - Dynamic variant (DHC): weights predicted from the input, with tanh.
- **Expansion rate n** (OLMo-1B, 500B tokens, V2 eval loss / downstream avg):

  | variant | V2 eval loss | downstream avg |
  |---|---|---|
  | baseline | 2.811 | 62.5 |
  | DHC×1 | 2.819 | – |
  | DHC×2 | 2.802 | – |
  | DHC×4 | 2.781 | 63.8 |
  | DHC×8 | 2.778 | 62.8 |
  | DHC×4 without tanh | 2.779 | **64.4** |

  So **n=4 is the sweet spot**, and n=1 gives nothing.
- **Static vs dynamic:** SHC×4 2.791 vs DHC×4 2.781.
- **OLMo-7B DHC×4:** V2 loss −0.022, downstream 70.1 → 71.0, FLOPs 13.36 → 13.38 G/token.
- **OLMoE-1B-7B:** 1.8× faster convergence; ARC-C 41.8 → 47.8.
- **Training memory:** +9.7% to +28%.
- **Max scale:** 7B, 500B tokens.
- **Comparison:** Qwen3.8's ablation (§1.9) shows that **H_res adds little once the read is elementwise**, and that sigmoid beats tanh.

**Frac-Connections**, arXiv:2503.14125 (Mar 2025) [primary]

- Splits the hidden state into m fractions instead of copying it n times. With m=1 it reduces to HC.
- Overhead: +0.014% params and +0.044% FLOPs at OLMo2-1B.
- DFC2 gives a clear gain over baseline; DFC4 is marginal (about −0.014 train loss on OLMoE-1.3B).
- Max scale: 7B MoE, 3T tokens.
- **The cheapest residual widening for batch-1 decode**, because the residual stream gets no wider.

**Virtual Width Networks (VWN)**, arXiv:2511.11238 (Nov 2025) [primary]

- **Mechanism:** an r·D-wide embedding (optionally low-rank) feeds a D-wide backbone through "Generalized Hyper-Connections", combined with MTP.
- **MoE-A0.8B, 500B tokens:**

  | variant | NTP loss | next-2 loss | accuracy |
  |---|---|---|---|
  | VWN×2 | −0.020 | – | +3.2 |
  | VWN×4 | −0.028 | – | +3.5 |
  | VWN×8 | −0.035 | −0.058 | +4.16 |

  Loss falls roughly log-linearly in r.
- **MoE-A3.3B VWN×8:** reaches the baseline loss with 2.5× fewer tokens, and +2.16 accuracy at about 3T tokens.
- **Cost:** I/O on the r·D hidden state, mitigated by fused kernels.

**KEEL ("Post-LayerNorm Is Back")**, arXiv:2601.19895 (Jan 2026) [primary, partial]

- Post-LN with a highway residual. It beats Pre-LN from 64 to 1024 layers (tested up to 3B params, 40B tokens).
- Deep-narrow designs are bad for batch-1 latency [estimate].

**Mixture-of-Depths Attention (MoDA)**, arXiv:2603.15619 (Mar 2026, HUST + Seed) [primary abs]

- Heads also attend to the same-position KV pairs of earlier layers.
- 1.5B models: PPL −0.2, +2.11% downstream, +3.7% FLOPs.

### 3.2 Sparse memory and embeddings

**UltraMem**, arXiv:2411.12364 (Nov 2024, ICLR 2025) [primary]

- **Structure:** PKM-style 2-D product-key memory with these changes:
  - **TDQKR** (Tucker-decomposed query-key retrieval)
  - **Multi-Core Scoring**
  - **IVE** (implicit value expansion: virtual blocks with per-block projectors)
  - skip-layer placement
  - half the value dim with 2× the values
  - q/k LayerNorm
  - a value LR that starts 10× higher and decays
- **Ablation** (151M dense ×10, 500B tokens): PKM 2.828 → 2.736 overall.
  - IVE −0.017
  - TDQKR −0.008
  - MCS −0.003
  - value-LR decay −0.022
- **Results:** UltraMem-1.6B×12 (21.4B total, 3.5 GFLOPs/token) reaches loss 2.24 / avg 48.26.
  - MoE-1.6B-2in34: 2.30 / 45.07.
  - Dense-6.5B: 2.30 / 46.19.
- **Speed:** up to 6× faster inference than MoE at equal parameters. Its memory access only matches MoE's at batch about 131K.
- **Caveat:** UltraMemV2 says v1 only matches a 2-expert MoE.

**UltraMemV2**, arXiv:2508.18756 (Aug 2025) [primary]

- **Changes vs v1:**
  - a memory layer in **every** block, alongside the FFN
  - single-linear IVE, with separate queries per Tucker rank
  - **PEER-style values**: 1-inner-dim FFNs with no activation
  - principled initialization
  - memory at about **17% of compute** (12–27.5% swept)
  - 1 head beats 2; top-M ≤ 128
- **Configs:**

  | model | layers | d | knum | kdim | top-M | vdim | pre-vdim | active | total |
  |---|---|---|---|---|---|---|---|---|---|
  | 227M/1.2B | 20 | 768 | 360 | 192 | 32 | 192 | 192 | 225M | 1.18B |
  | 1B/7B | 16 | 2048 | 528 | 512 | 128 | 768 | 384 | 1.079B | 6.70B |

  The 1B/7B model is about on par with OLMoE-1B/7B (eval loss 2.628 vs 2.631).
- **Largest:** 2.5B active / 120B total and 2.5B/60B, trained on 3.9T tokens + 500B tokens of 32K CT.
  - After CT it matches SeedMoE-2.5B/30B (OpenBench 70.7 = 70.7; HardBench 31.7 vs 30.3).
  - It is **weaker than MoE right after pretraining**.
  - Long-context: +6.2 multi-round, +7.9 ICL.
- **Bytes per token** [estimate]: dense weights + L·top-M·(vdim + pre-vdim)·b_w + keys. For 1B/7B at bf16 that is 16 × 128 × 1152 × 2 ≈ **4.7 MB/token** for values, vs 13.4 GB for the full table.

**Over-Tokenized Transformer / Over-Encoding (OE)**, arXiv:2501.16975 (Jan 2025, ICML 2025) [primary]

- **Mechanism:** decouples input and output vocabularies. The input side is a sum of hashed 1-, 2- and 3-gram tables, sliced along the dimension.
- **Results:** loss falls log-linearly in input vocabulary size.
  - OLMo2-400M + OE-12.8M ≈ the 1B baseline.
  - OLMo2-1B: loss −0.12 at 400B tokens, −0.14 at 1T (about 5.7× train-loss speedup).
  - OLMoE-7B with 26.3B embedding params: loss −0.076.
  - In-house MoE 0.4B/4B with a "36M" vocab, 600B tokens: MMLU 54.8 → 57.9, TriviaQA 39.7 → 49.0.
- **Ablations:** removing the 1-gram table hurts; 1+2+3-gram beats 1+3; splitting tables along the dimension helps.
- **Cost:** under 5% training overhead; tables can be offloaded to CPU.
- **Lineage:** this is the direct ancestor of Qwen3.8's n-gram embedding (which cites it).

**ConceptMoE**, arXiv:2601.21420 (Jan 2026, ICML 2026) [primary abs]

- A learned chunker merges adjacent tokens into concepts (ratio R). The backbone runs on the shorter sequence, and the output is de-chunked.
- Matched total parameters and FLOPs: +0.9 on language pretraining, +2.3 on long context.
- Speed: prefill up to 175% and decode up to 117%.
- Scale: up to 60B (A2.5B) and 90B CT.

### 3.3 Seed model configs and reports

**Seed-OSS-36B** (Aug 2025) [primary config + README]

| field | value |
|---|---|
| layers | 64 |
| d | 5120 |
| heads | 80q / 8kv × 128 |
| FFN | 27,648 SwiGLU |
| vocab | 155,136 |
| θ | 1e7 |
| max positions | 524,288 |
| embeddings | untied |
| **attention_bias** | **true** (QKV bias); o-bias false |
| norm | RMSNorm |

- Training: 12T tokens.
- KV cache: 256 KB/token in bf16 [estimate].

**Seed-Coder-8B** (arXiv:2506.03524) [primary config]

| field | value |
|---|---|
| architecture | LlamaForCausalLM |
| layers | **32** (the paper text says 36; the parameter count matches 32) |
| d | 4096 |
| heads | 32 / 8 |
| FFN | 14,336 |
| vocab | 155,136 |
| θ | 5e5 |
| context | 32K |

- Training: 6T tokens.

**Seed models without an architecture disclosure:**

- **Seed1.5-Thinking** (arXiv:2504.13914) [primary]: MoE with 20B active / 200B total. No layer or expert counts.
- **Seed1.5-VL** (arXiv:2505.07062) [primary]: 532M SeedViT + MoE LLM with about 20B active.
- **Seed1.6**: no primary architecture disclosure; 230B/23B is [secondary, unverified].
- **Seed2.0 model card** (arXiv:2607.00248, Jun 2026) [primary]: **no architecture disclosure** (no MoE, parameter or layer details).

**Seed Diffusion Preview** (arXiv:2508.02193) [primary]

- Dense discrete-diffusion code LM: mask → edit curriculum, on-policy speed training, block-wise semi-AR sampling.
- 2,146 tokens/s on H20. Size undisclosed.
- MBXP 72.6 vs 75.3 for Seed-Coder-8B-Instruct.

**Ouro / LoopLM** (arXiv:2510.25741, Oct 2025) [primary]

| field | Ouro-1.4B | Ouro-2.6B |
|---|---|---|
| layers | 24 | 48 (upcycled) |
| d | 2048 | 2048 |
| heads | 16 MHA × 128 | 16 MHA × 128 |
| FFN | 5632 | 5632 |
| loop steps | 4 | 4 |

- Other: sandwich RMSNorm, 7.7T tokens. It matches dense models up to 12B.
- **KV cache:** keeping only the last loop's cache gives GSM8K 78.85 vs 78.92, with 4× less memory. Keeping only the first loop's cache collapses (18.73).
- **Batch-1 cost:** 4 loops mean 4× weight reads per token [estimate]. That is a direct 4× decode slowdown unless the weights fit in L2 or SMEM, which they do not on a 6 MB L2.

**SMELT** (arXiv:2609.01343, Sep 2026, Tsinghua + Seed) [primary abs]

- MoE that loops the middle half of its layers ×2 at matched FLOPs, parameters and KV.
- Up to 54B non-embedding params; 6.8–18% training-FLOP savings.

**AHN (Artificial Hippocampus Networks)** (arXiv:2510.07318) [primary]

- A 32K SWA cache plus an RNN (Mamba2, DeltaNet or GDN) that compresses evicted tokens.
- Self-distilled onto frozen Qwen2.5-3B/7B/14B with 1B tokens.
- 3B: +0.4% params, −40.5% FLOPs, −74% cache at 128K.

**PolyCom** (arXiv:2411.03884) [primary]

- PolyNorm, an order-3 polynomial activation.
- 1B dense: loss 2.19 → 2.17, avg 57.47 → 58.68 vs SwiGLU.
- OLMoE: val loss 2.41 → 2.39.
- Risk: fp16 overflow at higher orders.

**Systems papers** (no new operators):

- Comet (arXiv:2502.19811): MoE overlap.
- MegaScale-MoE (arXiv:2505.11432): 352B MoE on 1,440 Hopper GPUs.

**Other 2026 Seed-affiliated items:**

- [primary affiliation]: In-Place TTT (arXiv:2604.06169), Dynamic Linear Attention (arXiv:2606.10650).
- [secondary]: FlashMorph, PISA, Fast Weight Attention.

**Not ByteDance despite earlier attribution:**

- arXiv:2510.04800 (hybrid systematic analysis): Meta.
- MoM (arXiv:2502.13685) and NHA (arXiv:2510.07019): no Seed affiliation found.

### 3.4 Relevance to a 24 GB GPU at batch 1 [estimate]

1. **Hashed n-gram / over-encoded input embeddings** (OE, then Qwen3.8). Parameter capacity at about KB/token host bandwidth.
2. **UltraMemV2-style memory layers.** About 5 MB/token of value reads for a 7B table, so most parameters can stay in host RAM or VRAM while reading about 1B dense.
3. **Frac-Connections, or HC/GR with n=4.** About +1 point.
4. **VWN.**

Looping (Ouro, SMELT) and deep-narrow designs (KEEL) multiply weight reads per token and hurt batch-1 latency, unless loop weights are cached on-chip.

---

## 4. Corrections to `02_llm_architectures.md` §3.2 / §3.7 and `02_op_catalog.yaml`

**§3.2 Qwen**

- **Gated Attention:**
  - "~0.2 PPL" → actual −0.265 PPL (6.026 → 5.761) and **MMLU +2.03** on the 15A2B MoE at **400B tokens**. The ablations are at 400B tokens; 3.5T tokens is only the 1.7B dense run (MMLU +0.51).
  - "NeurIPS 2025 oral" is unconfirmed by arXiv (v1, cs.CL); keep it as [secondary].
  - Add: the headwise gate (+1.6M params) gets about 90% of the gain.
- **Qwen3-Next:** layout, head counts and MoE are confirmed. Add 15T tokens [primary], θ=1e7, f_e = f_s = 512 (the shared expert is gated), and `norm_topk_prob`.
- **Qwen3.5 corrections:**
  - The 9B has **untied** embeddings; 0.8B, 2B and 4B are **tied**.
  - The **0.8B/2B use 8q/2kv and GDN 16/16 heads**, not 16/32.
  - **122B-A10B** is 48L, d=3072, 256 experts top-8, f_e=1024.
  - **397B-A17B** is 60L, d=4096, 512 experts top-10, f_e=1024, GDN 16/64.
  - **35B-A3B** is 40L, d=2048, **256** experts top-8 (not 512).
  - Pretraining tokens are **undisclosed**.
- **Qwen3.6:** a primary config exists. 27B is identical to Qwen3.5-27B (64L, d=5120, 24q/4kv, GDN 16/48); 35B-A3B is identical to 3.5. Retag from [secondary] to [primary].
- **"Qwen 3.8 [unverified]":** now **verified**.
  - Qwen3.8-27B: same shape as 3.6-27B, GDN gate set to swish in config.
  - Qwen3.8-2.4T-A95B: 92L, d=8192, 512 experts top-10, f_e=2048, GDN 16/128, attention 64q/4kv.
  - **Qwen3.8-Flash-Next** (125B-A6B + 51B n-gram): new architecture with QSA, GR, n-gram embedding and Muon (§1.7–1.9).
  - Qwen3.7-Plus is API-only (397B-A17B per the Qwen3.8 report).
- **Missing from §3.2:** ParScale (2505.10475), global-batch LBL (2501.11873), the sinks/GatedNorm paper (2601.22966), Qwen3-Coder-Next (θ=5e6), and FlashQLA.

**§3.7 Ant**

- "Ling 2.0 … 256 experts, top-8 + 1 shared" is confirmed. Add: group routing, routed scale 2.5, and vocab 157,184.
  - Sizes: mini **16B/1.4B**, flash **103B/6.1B** (the card says 100B), 1T/**51B**.
  - Tokens: 20T.
- "Efficiency leverage ~7×" is confirmed, but as a 17.5B-A0.85B vs 6.1B-dense validation at 1T tokens, not a closed-form 7×. The closed-form law is EL(A,G,C), with an optimal granularity around 8–12.
- "Ring-linear-2.0 hybrid lightning + softmax" is confirmed [primary]: 4:1 (mini) and 7:1 (flash), with per-head power-law decay.
- **Missing:**
  - Ling 2.5/2.6 (MLA + Lightning 1:7, 1T-A63B, 29T tokens).
  - **Ling-3.1-flash** (560B-A25B, **KDA + MLA 7:1**).
  - LLaDA2.0 (diffusion conversion).
  - Ling 1.0 (2 shared experts, 64 experts).

**§3.7 ByteDance**

- Seed-OSS-36B: "80q/8kv, 64L, 512k" is confirmed. Add: **QKV bias = true**, head_dim 128, FFN 27,648, vocab 155,136, θ=1e7, 12T tokens.
- "Seed1.5/1.6 ~200B/20B": **Seed1.5-Thinking 200B/20B is primary**; Seed1.6 is unverified (230B/23B [secondary]).
- "UltraMem (… low memory access)" is correct, but UltraMem v1 only matches about a 2-expert MoE. **UltraMemV2** (memory in every layer, PEER values, about 17% compute share) is the version that matches MoE, scaled to 120B total / 2.5B active, but only after CT.
- Missing: Frac-Connections, VWN, ConceptMoE, Ouro/LoopLM, SMELT, AHN, PolyCom, MoDA, KEEL, Seed Diffusion, and the Seed2.0 card (no architecture disclosure).

**`02_op_catalog.yaml`**

- `GatedAttentionOutputGate.quality`:
  - "~-0.2 PPL, ~+2 MMLU on 15B MoE (3.5T tok)" → "−0.27 PPL, +2.0 MMLU on 15A2B MoE at 400B tok; 1.7B dense 3.5T tok MMLU +0.5, HumanEval +3.7".
  - Headwise params = n_h·d (MoE: 1.6M).
- `GatedDeltaNet.notes`: add n_v ∈ {16, 32, 48, 64, 128} across the family, fp32 state, and the sigmoid (Flash-Next) vs swish output-gate variants. Add the Qwen3.8 Tab.1 result: GDN hybrid 53.81 vs full attention 49.87 at 25B-A3B.
- `HyperConnections_mHC.confidence`: secondary → primary (HC numbers above). Add a GR entry (new) and note H_res ≈ useless (Qwen3.8 Tab.5).
- `InputEmbedding.notes`: add hashed n-gram tables (OE; Qwen3.8 51B @ 5 KB/token).

---

## 5. Sources

**Qwen**

- https://arxiv.org/abs/2412.15115 (Qwen2.5)
- https://arxiv.org/abs/2505.09388 (Qwen3)
- https://arxiv.org/abs/2505.06708 (Gated Attention)
- https://arxiv.org/abs/2505.10475 (ParScale)
- https://arxiv.org/abs/2501.11873 (global-batch LBL)
- https://arxiv.org/abs/2601.22966 (attention/residual sinks, GatedNorm)
- https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modular_qwen4_exp.py
- https://github.com/QwenLM/FlashQLA
- HF configs/cards:
  - Qwen/Qwen2.5-{0.5B,7B}
  - Qwen/Qwen3-{0.6B,1.7B,4B,8B,30B-A3B}
  - Qwen/Qwen3-Next-80B-A3B-Instruct
  - Qwen/Qwen3-Coder-Next
  - Qwen/Qwen3.5-{0.8B,2B,4B,9B,27B,35B-A3B,122B-A10B,397B-A17B}
  - Qwen/Qwen3.6-{27B,35B-A3B}
  - Qwen/Qwen3.8-{27B,2.4T-A95B,Flash-Next}

**Ant**

- https://arxiv.org/abs/2503.05139 (Ling 1.0)
- https://arxiv.org/abs/2507.17702 (efficiency leverage)
- https://arxiv.org/abs/2510.22115 (Ling 2.0)
- https://arxiv.org/abs/2510.19338 (Ring-linear-2.0)
- https://arxiv.org/abs/2606.15079 (Ling/Ring 2.6)
- https://arxiv.org/abs/2510.18855 (Ring-1T)
- https://arxiv.org/abs/2512.15745 (LLaDA2.0)
- https://arxiv.org/abs/2509.24389 (LLaDA-MoE)
- https://arxiv.org/abs/2506.09344 (Ming-Omni)
- https://arxiv.org/abs/2507.17634 (WSM)
- HF inclusionAI: Ling-lite, Ling-{mini,flash}-2.0, Ling-1T, Ling-2.5-1T, Ling-2.6-flash, Ling-3.1-flash-1019, Ring-{mini,flash}-linear-2.0

**ByteDance Seed**

- https://arxiv.org/abs/2409.19606 (Hyper-Connections)
- https://arxiv.org/abs/2503.14125 (Frac-Connections)
- https://arxiv.org/abs/2511.11238 (VWN)
- https://arxiv.org/abs/2601.19895 (KEEL)
- https://arxiv.org/abs/2603.15619 (MoDA)
- https://arxiv.org/abs/2411.12364 (UltraMem)
- https://arxiv.org/abs/2508.18756 (UltraMemV2)
- https://arxiv.org/abs/2501.16975 (Over-tokenized)
- https://arxiv.org/abs/2601.21420 (ConceptMoE)
- https://arxiv.org/abs/2504.13914 (Seed1.5-Thinking)
- https://arxiv.org/abs/2505.07062 (Seed1.5-VL)
- https://arxiv.org/abs/2607.00248 (Seed2.0 card)
- https://arxiv.org/abs/2508.02193 (Seed Diffusion)
- https://arxiv.org/abs/2510.25741 (Ouro)
- https://arxiv.org/abs/2609.01343 (SMELT)
- https://arxiv.org/abs/2510.07318 (AHN)
- https://arxiv.org/abs/2411.03884 (PolyCom)
- https://arxiv.org/abs/2506.03524 (Seed-Coder)
- https://arxiv.org/abs/2502.19811 (Comet)
- https://arxiv.org/abs/2505.11432 (MegaScale-MoE)
- HF ByteDance-Seed/Seed-OSS-36B-Base and Seed-Coder-8B-Base configs
