# Moonshot (Kimi), MiniMax, StepFun — primary-source architecture review (2024 → Oct 2026)

Generated 2026-10-28 for Tailord (target: RTX 3090 Ti, 24 GB, sm_86, ~1 TB/s, no FP8).
Companion: `kimi_minimax_step_ops.yaml`. Supersedes/corrects `02_llm_architectures.md` §3.3, §3.4, §3.7 (Step-3 part).

How claims are tagged:
- **[primary]**: read directly from the arXiv PDF (pdftotext), HF `config.json`, an official model card, or an official blog/GitHub.
- **[secondary]**: from third-party coverage only.
- **[estimate]**: our own arithmetic.

All vendor benchmark numbers are vendor-reported.

---

## 0. TL;DR for Tailord

1. **Scale-proven linear hybrid.** The only scale-proven linear-attention hybrid in this set that has *not* been abandoned is **KDA + NoPE-MLA at 3:1**.
   - Kimi Linear: 48B-A3B, 1.4T and 5.7T tokens.
   - **Kimi K3: 2.78T-A104B, 69 KDA + 24 Gated MLA, 1M context** [primary: HF config + K3 report].
   - This is the strongest evidence anywhere that a 3:1 linear:global hybrid survives frontier scale.
2. **MiniMax abandoned the 7:1 lightning hybrid.**
   - MiniMax went 7:1 lightning (01/M1) → full GQA (M2, M2.1, M2.5, M2.7) → **GQA + MSA block-sparse** (M3, 428B-A23B) [primary: configs, M2 blog, MSA paper].
   - Their stated reasons: multi-hop reasoning deficits at scale, low-precision state sensitivity, prefix caching and speculative decoding.
   - They also report a **failed SWA retrofit via CPT**.
3. **StepFun went from MFA to SWA+full and then to SWA+sparse.**
   - Step-3: MFA (1 KV head, dim 256).
   - Step-3.5-Flash / 3.7-Flash: **SWA(512) : full = 3:1 with head-wise output gates and 96 SWA query heads**, trained from scratch.
   - Step-5-Preview (Oct 2026, config only): 72 SWA + 23 full layers, with the full layers getting a CSA-style block indexer (top-512) [primary config].
   - StepFun explicitly rejected linear attention because of speculative-decoding verification and missing evidence.
4. **Hybrid safety rules distilled** (details in §4):
   - Hybrids must be **trained from scratch** (or the global layers chosen by data, which MiniMax says is infeasible).
   - Keep **≥1 global layer per 4** (ratios 7:1 and 15:1 already lose in Kimi's ablation).
   - Use **sigmoid output gates** on every mixer.
   - Make the **last layer global**.
   - Use **NoPE on global layers** when the local or recurrent layers carry position.
   - Evaluate on multi-hop and long-context retrieval (MRCR, RULER), not MMLU.
5. **3090 Ti batch-1 decode.**
   - KV for M2-style full GQA-8 (62 layers) is 248 KiB/token, i.e. 32 GB at 128k: impossible.
   - Kimi-Linear-style 3:1 KDA/MLA needs 8 KB/token plus 40 MiB fixed state [estimate], about 1 GB at 128k. This is the right shape for a 24 GB card.
   - MSA's kernel is **SM100-only**, and FlashKDA is CUTLASS (FLA Triton KDA runs on Ampere), so Tailord must write its own sm_86 kernels for both.

---

## 1. Moonshot AI (Kimi)

### 1.1 Kimi k1.5 — arXiv:2501.12599 (Jan 2025) [primary]

- **What it is:** an RL recipe, not an architecture contribution.
  - Online policy mirror descent: no PRM, value function or MCTS.
  - 128k RL context.
  - **Partial rollouts**: unfinished trajectories carry over to the next iteration.
  - Length penalty `λ = 0.5 − (len−min)/(max−min)`.
  - long2short: merging, shortest-rejection sampling, DPO, and short RL.
- **Relevance:** none on operators. Its long-CoT budget motivates decode-efficient mixers.

### 1.2 Moonlight / "Muon is Scalable" — arXiv:2502.16982 (Feb 2025) [primary; HF config primary]

**Model**
- Moonlight-16B-A3B: 27 layers, d = 2048, MLA (16 heads, kv_lora 512, no q-lora).
- MoE: 64 experts, top-6, 2 shared, expert width 1408, first layer dense.
- 5.7T tokens, 8K context, no MTP (App. C: MTP "has not shown significant benefits to pretraining").

**Muon recipe**
- Newton–Schulz uses 5 steps with (3.4445, −4.7750, 2.0315), in bf16. Momentum is 0.95.
- **Update RMS matching**: `W ← W − η(0.2·O·√max(A,B) + λW)`, so AdamW's LR and weight decay transfer directly.
- Weight decay is required. Weight decay on RMSNorm γ is "crucial for stability".
- AdamW is kept for embeddings, norms and the LM head.

**Scaling law**
- Muon needs **~52% of AdamW FLOPs** to reach compute-optimal loss (≈2×).
- Fits: Muon 2.506·C^−0.052 vs AdamW 2.608·C^−0.054.

**Optimizer mismatch** (1.2T-token ckpts, Table 6)

| Pretrain → SFT | MMLU | GSM8K |
|---|---|---|
| Muon → Muon | 55.7 | 68.0 |
| Muon → AdamW | 50.2 | 64.9 |
| AdamW → AdamW | 52.0 | 64.6 |

- Rule: use the same optimizer for pretraining and SFT.

**Stability**
- Max attention logit exceeds 100 early in some layers. This is the precursor to MuonClip.

### 1.3 MoBA — arXiv:2502.13189 (Feb 2025) [primary]

**Mechanism**
- Blocks of size B. Gate `s_i = ⟨q, meanpool(K_blk_i)⟩` with no parameters; take top-k.
- The current block is always selected and causally masked.
- Implemented with FlashAttention varlen.

**Scaling** (568M–2.1B models, 10.8–36.9B tokens, B = 512, top-3)
- 8K context (81% sparse): LM-loss gap to full attention is **< 1e-3**.
- 32K context (95.3% sparse): trailing-token loss is slightly worse (1.546·C^−0.108 vs 1.464·C^−0.097), and the gap narrows with scale.
- Trailing tokens explain most of the gap.

**Granularity**
- At 75% sparsity, finer blocks are better: 2/8 is about 1e-2 worse than 32/128.

**Failure: MoBA in every layer → poor SFT**
- Cause: sparse gradients under prompt-loss masking.
- Fix: **the last 3 layers use full attention**.
- Llama-3.1-8B-1M: 29 MoBA + 3 full layers, B = 4096, top-12.

| Metric | MoBA | Full |
|---|---|---|
| RULER@128k | 0.7818 | 0.7849 |
| LongBench@32K | 0.4828 | 0.4821 |
| MMLU | 0.4903 | 0.4904 |

**Speed**
- 6.5× prefill at 1M, 16× at 10M.
- Decode in their eval uses **full** attention. MoBA was used for prefill only.

**3090 Ti relevance**
- Batch-1 decode attention is bandwidth-bound, so block selection would cut KV reads by about k·B/t.
- MoBA's evidence is prefill-side. Decode quality with MoBA is unproven.

### 1.4 Kimi K2 — arXiv:2507.20534 (Jul 2025; v2 Feb 2026) [primary; HF config primary]

**Architecture**
- 1.04T total / 32.6B active, 61 layers, d = 7168.
- MLA with **64 heads**: q_lora 1536, kv_lora 512, nope 128, rope 64, v 128.
- MoE: 384 experts, top-8, 1 shared, expert width 2048, 1 dense layer.
- Router: sigmoid, `noaux_tc`, routed scale 2.827.
- Vocab 163,840. YaRN ×32 from 4k → 128k. No MTP.

**Sparsity law** (8 active + 1 shared, fixed active FLOPs)
- Sparsity tested: {8, 16, 32, 48, 64}. Loss falls monotonically.
- Sparsity 48 needs **1.69× / 1.39× / 1.15× fewer FLOPs** than sparsity 8 / 16 / 32 to reach val loss 1.5.
- 64 was rejected for infrastructure reasons.

**Heads**
- 128 vs 64 heads: only **0.5–1.2% lower val loss**, but **+83% inference FLOPs at 128k**. They chose 64.

**MuonClip**
- Per-head QK-Clip runs after each optimizer step.
  - `γ_h = min(1, τ/S_max^h)`.
  - MLA q^C and k^C are scaled by √γ_h, q^R by γ_h, and the shared k^R is untouched.
- τ = 100.
  - 12.7% of heads triggered within the first 70k steps; none triggered afterwards (self-deactivating).
  - τ = 30 on a 3B MoE gave no loss impact.
- Result: 15.5T tokens with **zero loss spikes**.
- Why it is needed: vanilla Muon on a 53B MoE reached logits above 1000 with spikes. Logit soft-cap does not fix it, and QK-norm is not usable with MLA because K is never materialised.

**Training**
- WSD schedule: 10T tokens at 2e-4, then 5.5T cosine down to 2e-5.
- Weight decay 0.1, batch 67M tokens.
- FP8 only for **stored activations**. FP8 compute was rejected as a degradation risk.

### 1.5 Kimi K2-Thinking (Nov 2025) and K2.5 / K2.6 (2026) [primary: configs + model card]

- **Backbone:** all three have the same backbone as K2 (configs: 61 layers, 64 heads, 384×top-8). K2.5/2.6 wrap it in `KimiK25ForConditionalGeneration` with vision.
- **Context:** K2-Thinking has 256k context (YaRN ×64).
- **K2-Thinking INT4:**
  - **INT4 weight-only QAT on routed MoE experts only**: group 32, symmetric. Attention, shared experts and dense MLP are excluded.
  - Applied in post-training.
  - Claimed "lossless" with ~2× generation speed in low-latency mode.
- **K2.5 report:** arXiv:2602.02276 [secondary pointer] covers multimodal continued training and agent swarm. It has no operator changes.

### 1.6 Kimi Linear / KDA — arXiv:2510.26692 (Oct 30 2025) [primary; HF config primary]

**KDA recurrence**
- `S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ`, `o_t = S_tᵀ q_t`.
- `α_t ∈ [0,1]^{d_k}` is channel-wise, where GDN uses a scalar.
- q, k = L2Norm(Swish(ShortConv(Wx))). v = Swish(ShortConv(W_v x)). β = sigmoid(W_β x), one per head.
- Decay gate is low-rank (rank = head dim).
- Output: `W_o(sigmoid(W_g↑W_g↓x) ⊙ RMSNorm_head(o))`, with a low-rank sigmoid gate.
- d_k = d_v = 128, chunk C = 64.

**Kernel**
- Constrained DPLR (a = βk, b = k⊙α) → **~2× faster than general DPLR** (batch 1, 16 heads, ≤64k).
- FLOPs per head: KDA `6T·d_h² + 3T·C·d_h + T·C²` vs full attention `2T²·d_h`.

**Architecture (48B-A3B, config)**
- 27 layers, d = 2304.
- KDA: 32 heads × 128, conv K = 4.
- Full MLA at layers 4, 8, 12, 16, 20, 24, **27** (1-indexed, so the last layer is global). That is **20 KDA + 7 MLA**.
- MLA: **NoPE** (`mla_use_nope=true`), 32 heads, kv_lora 512, no q-lora.
- MoE: 256 experts, top-8, 1 shared, f_e = 1024. First layer dense (9216).
- Vocab 163,840. Max length 1M.

**Ablation** (Table 1; 653M-active-scale model, train/valid PPL)

| Variant | Train | Valid |
|---|---|---|
| 3:1 (chosen) | 9.23 | **5.65** |
| 0:1 (pure MLA) | 9.45 | 5.77 |
| 1:1 | 9.29 | 5.66 |
| 7:1 | 9.23 | 5.70 |
| 15:1 | 9.34 | 5.82 |
| no output gate | 9.25 | 5.67 |
| swish output gate | 9.43 | 5.81 |
| no short conv | 9.29 | 5.70 |

- *Correction to 02 §3.3:* the sweep is now verified primary. There is no pure-KDA (1:0) row and no scalar-vs-channel gate ablation in the paper.

**Scaling law**
- Five sizes, 653M–1.7B active (MoE 8/64), 38.8B–128B tokens.
- MLA 2.3092·C^−0.0536 vs Kimi Linear 2.2879·C^−0.0527, i.e. **≈1.16× compute efficiency**.
- MLA's hyperparameters were tuned; KDA reused them.

**1.4T-token fair comparison** (MLA / GDN-H / Kimi Linear)

| Benchmark | MLA | GDN-H | Kimi Linear |
|---|---|---|---|
| MMLU-Pro | 47.2 | 47.9 | 51.0 |
| MMLU | 71.6 | 72.2 | 73.8 |
| GPQA-D (SFT) | 57.1 | 58.6 | 62.1 |
| 128k long-context avg | 52.2 | **51.2** | **54.5** |
| RULER | 81.3 | 80.5 | 84.3 |
| MRCR | 22.6 | 23.9 | 29.6 |
| RepoQA | 63.0 | 63.0 | 68.5 |

- **GDN-H (scalar gate) falls below MLA on long context while beating it on short context.**
- The KDA hybrid with **RoPE** in MLA averages 51.8 on long context vs 54.5 with NoPE.
- Kimi Linear loses on LongBench v2 (35.0 vs 36.1), Frames (58.8 vs 60.5) and EvalPlus.

**Synthetic tasks**
- Palindrome, MQAR, Stack: KDA is best and Mamba2 fails all three.

**Speed**
- Prefill: 2.3× faster at 512k, 2.9× at 1M.
- Batch-1 TPOT: about 2.2–2.3× faster at 1M.
- Large-batch TPOT: 6.3× faster at 1M (1.84 vs 11.48 ms). This comes from the bigger batch allowed by 75% less KV.
- *Correction:* the 6.3× is a larger-batch number. For Tailord batch 1, use ~2×.

**Released checkpoint**
- **5.7T tokens**.
- Instruct: RULER@1M 94.8, MMLU-Pro 72.7, AIME25 58.6.

**3090 Ti, Kimi-Linear-48B shape** [estimate]
- MLA cache: 7 × 576 × 2 B = 8.06 KB/token, i.e. 1.06 GB at 128k.
- KDA state: 20 × 32 × 128 × 128 × 4 B = 40 MiB fp32 (20 MiB bf16), fixed.
- Decode bytes/token are dominated by weights (3B active) at short context.

### 1.7 Attention Residuals — arXiv:2603.15031 (Mar 16 2026) [primary]

**Formulation**
- `h_l = Σ_i softmax_i(w_lᵀ RMSNorm(v_i)) · v_i` over the embedding plus all earlier sublayer outputs.
- w_l ∈ R^d is a static, **zero-initialised** pseudo-query, so training starts as uniform averaging. Zero-init is "essential".

**Block AttnRes**
- Sum within each block of S layers, then attend over N block summaries plus the partial current block.
- Memory O(N·d). N ≈ 8 recovers most of the gain.

**Overhead**
- Training: <4% under pipeline parallelism, negligible otherwise.
- Inference latency: <2%, via two-phase batched inter-block attention plus online-softmax merge.
- I/O per layer: 5.5d for Block vs 3d for a standard residual.

**Scaling** (194M–528M active, 38.7–119B tokens)
- Block AttnRes = **1.25× compute**: at 5.6 PF-days, loss 1.692 vs 1.714.
- Full AttnRes is slightly better than Block.
- mHC-lite is roughly equal to Block.

**Ablations** (436M model; baseline 1.766)

| Variant | Loss |
|---|---|
| Full AttnRes | 1.737 |
| + input-dependent query | 1.731 |
| sigmoid instead of softmax | 1.741 |
| no key RMSNorm | 1.743 |
| scalar mixing | 1.749 |
| DenseFormer | 1.767 (no gain) |
| depth-SWA | 1.764 |

- Block size S = 2/4/8 all give about 1.746.

**Kimi Linear 48B** (1T WSD + 0.4T mid-training; 54 layers, 6 per block, 10 sources)

| Benchmark | Baseline | AttnRes |
|---|---|---|
| GPQA-D | 36.9 | 44.4 |
| MATH | 53.5 | 57.1 |
| HumanEval | 59.1 | 62.2 |
| BBH | 76.3 | 78.0 |
| MMLU | 73.5 | 74.6 |
| MMLU-Pro | 52.2 | 52.2 (no gain) |

- *Correction to 02 §3.3:* the numbers are now primary. Kimi Linear here has 54 sublayers, and "N ≈ 8" is the rule of thumb.

**3090 Ti relevance**
- Block AttnRes at batch 1 needs N·d extra reads/writes per layer (activations, tiny). The cost is a fusion problem, not bandwidth.

### 1.8 Low-Rank AttnRes — arXiv:2607.09694 (Jul 2026; independent author, not Moonshot) [primary]

**Method**
- Route on the RMSNorm of the last r coordinates of each source.

**0.5B model** (24 layers, d = 1024, 10B tokens)
- N = 8, r = 128 gives 2.944 vs full-width AttnRes 2.973 vs baseline 2.997.
- AttnRes FLOPs drop 44%.

**Larger models**

| Model | AttnRes | LR-AttnRes |
|---|---|---|
| 1B | 2.800 | 2.780 |
| 4B | 2.738 | 2.706 |

**Note**
- It also reads K3's checkpoint. K3's folded queries have an effective dimension of ~603/7168.
- It cites the K3 report as arXiv:2607.24653 [secondary pointer].

### 1.9 Kimi K3 — K3 technical report (GitHub MoonshotAI/Kimi-K3, Jul 2026) + HF config [primary]

**Size**
- **2.78T total / 104.2B active**, 93 layers, d = 7168, 96 heads, 1 dense layer.
- Vocab 160K. 1M training context. 1 MTP layer, fine-tuned into an EAGLE-3 drafter.

**Attention**
- Blocks of [3 KDA + 1 Gated MLA] × 23, plus a final Gated MLA, giving **69 KDA + 24 MLA**.
  - Config `full_attn_layers` = 4, 8, …, 92, 93.
  - The last layer is always global.
- KDA: 96 heads × 128, conv K = 4.
- **KDA changes vs Kimi Linear:**
  - **Lower-bounded decay**: `g = g_min·sigmoid(e^A z)` with g_min = −5, where Kimi Linear used an unbounded `−e^A softplus(z)`.
    - This gives α > e^−5, so 16-token tile cumulative decays stay inside BF16 range.
    - That lets the diagonal tiles use tensor cores as well.
  - **Full-rank sigmoid output gate** (`use_full_rank_gate=true`).
- **Gated MLA:**
  - NoPE, q_lora 1536, kv_lora 512.
  - Element-wise **full-rank sigmoid output gate** `W_o[σ(W_g x) ⊙ o]`.
  - Attention output kept in FP32 during training to remove FlashAttention rounding bias.

**AttnRes**
- Block AttnRes with `attn_res_block_size = 12` layers, i.e. 8 blocks, 9 sources.

**Stable LatentMoE**
- `y = Σ shared(x) + W↑·RMSNorm(Σ_topk p_i E_i(W↓x))`, with latent 3584 = d/2.
- 896 routed experts (expert width 3072), top-16, 2 full-width shared experts. Sparsity 56.
- Without the RMSNorm, the 4-matmul routed chain "produces exploding internal activations" at 2.8T. That is the failure the norm fixes.

**SiTU-GLU**
- `β1·tanh(gate/β1)·σ(gate) ⊙ β2·tanh(up/β2)` with β1 = 4, β2 = 25. Output bounded by 100.
- Chosen over a hard clamp to avoid outliers in low precision.

**Router and optimizer**
- **Quantile Balancing**: the router bias is set from a quantile of a histogram (1000 bins). This replaces the sign-step aux-free update, which oscillates at about 10³ experts.
- **Per-head Muon**: Newton–Schulz per head block of Q/K/V. K2 QK-clip is retained.

**Schedule and quantisation**
- Cosine schedule beat WSD after separate hyperparameter searches.
- Context curriculum 8K → 64K → 256K → 1M, NoPE throughout.
- Pretraining token count **not disclosed**.
- MXFP4 weights / MXFP8 activations QAT on experts, from SFT onward.

**Efficiency claim**
- "~2.5× scaling efficiency vs K2", combining architecture, data and recipe. **No per-component ablation numbers.**

**Serving failures and fixes**
- KDA state snapshots forced 1024–6144-token physical blocks, which made prefix caching "nearly useless".
  - Fix: 512-token hashes, with state checkpointed only at turn boundaries.
- KDA state can't roll back for speculative decoding.
  - Fix: cache projected inputs and replay accepted tokens in a fused kernel.

**3090 Ti relevance** [estimate]
- KDA fp32 state = 69 × 96 × 128² × 4 = 434 MB fixed. MLA = 24 × 1152 B = 27.6 KB/token.
- The recipe (bounded gate, full-rank gates, NoPE global, last-layer global, SiTU-GLU, Block AttnRes) all transfers to small models.

---

## 2. MiniMax

### 2.1 MiniMax-01 (Text-01) — arXiv:2501.08313 (Jan 2025) [primary; HF config primary]

**Shape**
- 456B / 45.9B active, 80 layers, d = 6144, 64 heads × 128.
- Softmax layers at indices 7, 15, …, 79 (0-indexed), i.e. **7 lightning : 1 softmax, last layer softmax**.
- Softmax layers use **GQA with 8 KV heads** and RoPE on half the head dim (rotary_dim 64, θ = 1e7).
- **Post-norm with DeepNorm-style α = 3.5566** on every sublayer.
- MoE: 32 experts, top-2, f_e = 9216, no shared expert.
- Vocab 200,064. 1M training / 4M inference context.

**Lightning scaling study** (70M–7B, up to 300B tokens, 8k context)

| Arch | L(C) |
|---|---|
| Softmax | 3.7087·C^−0.0798 |
| Lightning | 3.5391·C^−0.0768 |
| Hybrid-lightning (1 softmax per 8) | 3.4797·C^−0.0763 |

- Pure lightning matches softmax on commonsense tasks but **fails NIAH**.
- "Linear attention… falls short in retrieval tasks, rendering it unsuitable for LLMs."

**Hybrid comparisons** (1B, Table 3)

| Hybrid | NIAH | TGS |
|---|---|---|
| Hybrid-cosformer2 | 43.6 | 23.3K |
| Hybrid-hgrn2 | 91.8 | 29.5K |
| Hybrid-lightning | 95.7 | 33.4K |

**SWA hybrids** (Table 4; SWA + 1 full layer per 8, window 256 / 512 / 1024)

| Model | Window | NIAH | CSR |
|---|---|---|---|
| 1B | 256 / 512 / 1024 | 46.8 / 25.7 / 53.9 | ~48.6 / 47.7 / 48.0 |
| 1B | Hybrid-lightning | 95.7 | 49.55 |
| 3B | 256 / 512 / 1024 | 40.9 / 57.9 / 41.6 | — |
| 3B | Hybrid-lightning | 98.0 | — |

- **Small-window SWA at 7:1 is much worse than linear at 7:1 on retrieval.**
- *Caveat:* this is a 7:1 ratio, pretraining at ≤3B scale, with no sinks or gates. Contrast Step-3.5's 3:1 SWA with gates (§3.3).

**Module ablations** (Table 5)
- 28B-A5B MoE, 1T tokens, hybrid-lightning vs softmax:
  - BBH 32.2 vs 28.2, MATH 6.8 vs 4.6.
  - Slightly worse on CMMLU and GSM8K.
- 60B-A9.3B MoE, 48 layers, 500B tokens: **PostNorm (DeepNorm) beats PreNorm**.
  - MMLU 50.2 vs 43.9, GSM8K 16.8 vs 12.2.

**Lightning block and training**
- Block: SiLU on q/k/v, RMSNorm, sigmoid output gate.
- Decay exists only in the kernels, not in the paper's equations.
- Block size 256.
- Training: ~11.4T tokens [estimate: sum of stages]. LR was cut after late gradient-norm anomalies.
- MoE needed a GShard aux loss (0.01) plus a "global router" after routing collapse appeared at scale.
- Stated limitation (§7): they want to remove the remaining 1/8 softmax layers.

### 2.2 MiniMax-M1 — arXiv:2506.13585 (Jun 2025) [primary]

**Architecture**
- Same as Text-01. Continued pretraining for **7.5T tokens**.
- 40k/80k thinking budgets.

**FLOPs**
- ~**50% of DeepSeek-R1's FLOPs at 64k** generation and **~25% at 100k**.

**Precision failure in RL**
- Training-mode and inference-mode token probabilities were poorly correlated.
- Root cause: high-magnitude activations in the **LM head**. Fix: **FP32 LM head**.
- The M2 blog later says this experience exposed lightning attention's numerical-convergence issues.

**RL**
- CISPO (clips importance-sampling weights rather than token updates).

**Hybrid-specific failures**
- Extending context too aggressively → **sudden gradient explosions**.
  - Their explanation: early lightning layers (different decay, local focus) lag behind later layers.
  - Fix: a smoother 4-stage 32K → 1M extension.
- Pearson correlation of training vs inference token probabilities: 0.987 → 0.997 after the fp32 head.
- GRPO clipping of "fork" tokens was "particularly pronounced in our hybrid-architecture model".

**Step-3 analysis of M1** (§3.3)
- Its 10 GQA layers in BF16 plus fp32 lightning state already move **more KV bytes per token than all of Step-3**: 9.23e8 vs 2.56e8 B at 8K.
- So the 7:1 hybrid was not decode-cheap on H800/H20 at ≤32K.

### 2.3 MiniMax-M2 / M2.1 / M2.5 / M2.7 (Oct 2025 → 2026) [primary: configs; blog]

**Shape** (identical across all four configs)
- 230B / 10B active, **62 layers, all full attention**.
- d = 3072, 48 query heads, 8 KV heads × 128.
- **Per-layer QK-norm**, partial RoPE (rotary_dim 64, θ = 5e6).
- MoE: 256 experts, top-8, f_e = 1536, no shared expert. Sigmoid router with routing bias.
- **3 MTP modules**. FP8 weights (block 128).
- Context 196,608 (M2.7: 204,800).

**Blog** "Why did M2 end up as a full attention model?" (minimax.io/news, Nov 2025, by M2 pretraining lead Haohai Sun) [primary]
- **Evaluation trap.**
  - The lightning + full hybrid looked equal on MMLU, BBH, MATH and LongBench at small scale.
  - "The price paid became obvious at a larger scale: the model had clear deficits in complex, multi-hop reasoning tasks."
  - They built proxy metrics and iterated until the hybrid "seemed to match MHA", but couldn't verify that this held at larger scale.
- **Cost of knowing.**
  - The compute needed for statistically significant signal on hard tasks "grows astronomically".
  - Optimisation issues surface only at scale (e.g. the M1 RL precision bug).
- **Infrastructure.**
  - Linear kernels are memory-bound even in training.
  - The theoretical crossover is "a few thousand tokens".
  - Unsolved: **low-precision state storage** ("far more sensitive to numerical precision"), **prefix caching**, **speculative decoding**.
- **SWA addendum (failure).**
  - "We tried adapting CPT into a Hybrid SWA, testing both inter & intra-layer mixing… neither worked. Performance degraded noticeably as context length grew."
  - Their reason: retrieval and induction heads form **early in pretraining** and "CPT can hardly adjust those patterns afterwards".
  - Keeping the right heads full via data probes is "nearly impossible" to do from human priors.
  - "This issue isn't related to attention sinks."
  - They point to GPT-OSS, CWM and Gemma as from-scratch SWA designs.
- *Correction to 02 §3.4:* the six blog points are confirmed. The 01-era benchmark list is MMLU/BBH/MATH/LongBench. The remark "lightning kernel memory-bound even in training" applies to linear attention generally.

**3090 Ti** [estimate]
- KV = 62 × 2 × 8 × 128 × 2 B = **248 KiB/token**, i.e. 32 GB at 128k. Full GQA at this depth is infeasible beyond about 30k tokens with weights resident.

### 2.4 MiniMax Sparse Attention (MSA) / MiniMax-M3 — arXiv:2606.13392 (Jun 11 2026) + HF config/card [primary]

**M3 shape**
- **~428B / ~23B active** (model card). *This resolves the 02 §3.4 conflict; 230B/10B is M2.*
- 60 layers, d = 6144, **64 q heads / 4 KV heads** × 128.
- Partial RoPE 0.5 (θ = 5e6), per-head QK-norm, Gemma-style norm.
- MoE: 128 experts, top-4, 1 shared (3072), first 3 layers dense (12288). SwiGLU-OAI (α = 1.702, limit 7).
- 7 MTP modules. 1M context. Native multimodal.
- **MSA on layers 3–59. Layers 0–2 use dense attention** (config `sparse_attention_freq`).
  - In the paper's 109B model, every attention layer is MSA, and "3 dense" refers to the FFN.

**MSA method**
- An **Index Branch** adds two projections: one index query head per GQA group (4) and one shared index key, dim 128.
- It scores visible tokens and **max-pools** them into blocks of B_k = 128.
- It picks **top-k = 16 blocks per GQA group**, i.e. 2048 tokens per group, independently per group.
  - The final recipe forces only the current incomplete block. Forced sink and local blocks were ablated as unnecessary.
- The Main Branch runs exact GQA over the selected blocks.
- **Training**
  - KL loss aligns the index distribution with the detached, group-averaged main attention.
  - Gradient detach on the indexer input.
  - **Indexer warmup of 40B tokens with dense attention**, then sparse.
  - An index "value head" proved unnecessary once warmup is used.

**109B-A6B experiments**
- Setup: 41 layers, d = 3072, 64q/4kv, 128 experts top-4, 3T token budget.
- **MSA-PT** = from scratch with 40B warmup. **MSA-CPT** = 2.6T tokens dense, then 400B sparse.

| Benchmark | Full | MSA-PT | MSA-CPT |
|---|---|---|---|
| MMLU | 67.0 | 67.2 | 66.8 |
| BBH | 67.7 | 66.6 | 66.1 |
| GSM8K | 76.2 | 77.7 | 73.7 |
| HumanEval | 61.0 | 64.0 | 57.9 |
| RULER-8K | 79.8 | 84.2 | 77.2 |
| RULER-32K | 75.0 | 77.5 | 75.7 |

- **From-scratch sparse ≥ dense. CPT conversion is mildly worse** on math, code and short retrieval.
- This echoes the M2 SWA-CPT lesson, but with a learned selector the CPT loss is small.

**Block size ablation** (same total selected tokens)

| Block | RULER-8K | RULER-32K |
|---|---|---|
| 32 | 72.5 | 66.1 |
| 64 | 72.8 | 65.3 |
| 128 | 73.8 | 64.6 |

- PPL is unchanged.

**Other ablations** (10.5B-A1.47B pilot)
- Forced sink + local window: **RULER-32K 65.8 forced vs 61.5 not forced**. The authors still call it "comparable" and dropped forcing.
- A FLOP-matched sliding-window selector (first block + local window) had **worse agent PPL than MSA throughout training**.
- KL without detach → LM-loss divergence or slow self-distillation regression.
- No dense warmup → main-attention entropy collapse.
- The paper has **no comparison vs linear attention**.

**Index cost**
- `F_MSA = H_kv·d_idx·N² + 4·H_q·d_h·N·k·B_k`. The indexer stays quadratic.

**Speed**
- 28.4× less attention compute per token at 1M.
- 14.2× prefill and 7.6× decode wall-clock vs GQA on H800 (paper).
- M3 card: 9× prefill and 15× decode vs M2 at 1M.

**Kernel**
- The released MSA kernels (github MiniMax-AI/MSA) are **SM100-only** (CuTe-DSL/CUTLASS). Nothing runs on Ampere.

**3090 Ti relevance**
- Batch-1 decode reads per layer: index keys `t·128·2 B`, plus 16 × 128 tokens × 4 KV heads × 256 B.
  - At 128k that is ~32 MB of index keys vs ~134 MB for full KV per layer, about 4× less [estimate].
- The index scan is still O(t). At small t it is not a win.

---

## 3. StepFun

### 3.1 MFA — arXiv:2412.19255 (Dec 2024) [primary]

**Definition**
- `O = Σ_c softmax(x S_q Q_c (x S_k)ᵀ/√d) x S_v O_cᵀ`.
- Shared S_q, S_k, S_v ∈ R^{H×C}. Per-head Q_c, O_c ∈ R^{C×C}.
- KV cache is **2C per token**, independent of head count. Works with plain RoPE.

**MFA-KR (key reuse)**
- `S_v = (I + diag(α)N)S_k` with α initialised to 0. Halves KV again.

**7B MoE** (1.2B active, 24 layers, 1T tokens)

| | MHA | MFA | MFA-KR |
|---|---|---|---|
| KV/token | 196.6K | 24.6K (−87.5%) | 12.3K (−93.7%) |
| Avg accuracy | 49.0 | 49.9 | 48.0 |

**1B ablations**
- MFA: KV 20K, PPL 6.35. MHA: KV 163K, PPL 6.41.
- Key-reuse variants:

| Variant | PPL |
|---|---|
| vanilla key reuse | 6.55 |
| + extra value projection | 7.88 (unstable) |
| gated (= MFA-KR) | 6.45 |

### 3.2 Step-3 — arXiv:2507.19427 (Jul 25 2025) [primary; HF config primary]

**Shape**
- 321B VLM (316B LLM) / 38B active, 61 layers, d = 7168.
- **MFA**: 64 query heads; shared Q down-projection 7168 → 2048, norm, then up to 64 × 256. **1 KV head of dim 256**.
- MoE: layers 4–59. 48 experts, top-3, f_e = 5120, plus a 5120 shared expert (config). Sparsity ≈ 0.08.
- 65,536 context.

**Decode-cost analysis** (the template for Tailord)

| Attention | Arithmetic intensity (8-bit KV) |
|---|---|
| MFA | 128 |
| MLA | 512 |
| GQA | 32 |

- KV bytes per token at 8K: Step-3 2.56e8 vs DSv3 2.88e8 vs **MiniMax-M1 9.23e8** vs Qwen3-MoE 7.89e8.
- Attention decode cost per 1M tokens on A800: Step-3 $0.040 vs DSv3 $0.114.
- Attention layer latency at 8K on A800 (4 GPUs, batch 256): MFA 531 µs vs GQA 791 µs.

**AFD (serving only)**
- Target TPOT 50 ms; 2A2F FP8 reaches 4039 tok/GPU/s vs DSv3's 2324.
- Uneven hybrid layers (linear vs full) cause **pipeline bubbles under AFD**. The paper argues for "every-layer-same" designs.

**3090 Ti** [estimate]
- KV = 61 × 512 B (bf16) = 31 KB/token, i.e. 4 GB at 128k.
- Arithmetic intensity is 2·n_h/b = 64 FLOP/B at bf16, below the 3090 Ti ridge (~80–160). So it is still bandwidth-bound, but uses about 8× fewer bytes than GQA-8.

### 3.3 Step 3.5 Flash — arXiv:2602.10604 (Feb 2026) + HF config [primary]; Step-3.7-Flash config [primary]

**Shape**
- 196B / 11B active (198B / 13B with MTP-3). 45 layers, d = 4096.
- Layers: 1 full, then 11 × [3 SWA + 1 full]. Config `layer_types` has 48 entries, including the 3 MTP layers.
- **SWA window 512**. GQA-8 × 128.
  - **64 q heads in full layers, 96 in SWA layers.**
  - **Head-wise sigmoid output gate** `σ(w_gᵀx)` per head, equivalent to an input-dependent sink.
- RoPE: full layers partial 0.5 with θ = 5e6; SWA layers full rotary with θ = 1e4.
- Zero-centred RMSNorm. 3 dense + 42 MoE layers (288 experts, top-8, + shared, f_e = 1280).
- **MTP-3**: each head is SWA + dense FFN, 0.81B parameters.
- `swiglu_limits` = 7 / 16 on 2 late layers.
- **Step-3.7-Flash: identical text backbone** (config), plus vision.

**Layout ablation** (30B-A3B, 1.4T tokens + SFT, W = 512)

| Layout | Rel. decode FLOPs | Pretrain avg | SFT avg | LongCtx |
|---|---|---|---|---|
| FFFF | 2.68 | 54.1 | 33.2 | 28.8 |
| S1F1 | 1.58 | 54.6 | 34.1 | 29.6 |
| S3F1 | 1.00 | 53.6 | 32.5 | 27.5 |
| **S3F1 + more SWA heads (48 vs 32)** | 1.01 | **55.7** | 32.9 | 28.2 |

- Naive S3F1 loses 4.3 on BBH. Extra SWA query heads recover it at about 1–2% decode cost, because SWA stays IO-bound with a q:kv ratio of 12.

**Gate vs sink** (100B-A10B, 250B tokens)
- Head-wise gate 64.4 vs sink token 62.5 average (BBH 73.7 vs 70.6).

**Why not linear attention**
- Linear state complicates draft-tree speculative verification.
- No robust evidence that linear is better for agentic long-context work.

**Weakness**
- MRCR-8needle 28.8 vs GPT-5.2 88.2 and Kimi K2.5 36.5.
- **A 3:1 SWA(512) hybrid shows weak multi-needle long-context recall** even when trained from scratch.

**Training**
- 17.6T tokens (17.2T in the intro), Muon with weight decay 0.1, 4096 H800s.

**Instabilities**
- (a) Polar-Express Newton–Schulz in bf16 spiked → run in fp16.
- (b) Dead experts → global-batch load-balancing loss.
- (c) Activation blow-up in 1–2 experts in the deepest layers, invisible in the loss.
  - Fixed by **activation clipping of the SwiGLU intermediate** (the config swiglu_limits). Weight clipping only delayed it.

**3090 Ti** [estimate]
- Full-layer KV = 12 × 4 KB = 48 KB/token.
- SWA KV = 36 × 512 × 4 KB = 75 MB fixed.

### 3.4 Step-5-Preview (Sep–Oct 2026) [primary: HF config + card; no tech report found]

**Shape**
- 600B / 27B active, 92 layers (95 `layer_types` including 3 MTP), d = 4096.
- **72 SWA (window 512) + 23 full layers**. GQA: 64 q / 4 KV heads, **head dim 192**.
- Partial RoPE 1/3 on full layers (θ = 1e7). Head-wise gate. fp32 residual. SwiGLU limit 7 everywhere.

**Sparse full layers**
- Full layers carry `sparse_config`: a **CSA-block-compressed indexer** (16 index heads, 1 index-K head, proxy dim 256, rope 32, ssmax), **top-512 tokens**, region block 8, `sparse_gqa`.
- This is DeepSeek-V4-CSA-like [interpretation from config field names: secondary].

**Other**
- MoE: 352 experts, top-8 + shared, f_e = 1536. MTP-3. 1M context.

**Takeaway**
- StepFun kept 3:1 SWA:global, deepened the model, and made the global layers sparse.

---

## 4. Hybrid failure lessons (what defines a "safe" hybrid)

| # | Evidence | Lesson for Tailord search space |
|---|---|---|
| F1 | MiniMax-01 1–3B: pure lightning fails NIAH; hybrid fixes it [primary] | Never pure linear; include softmax/global layers. |
| F2 | M2 blog: 7:1 lightning hybrid → multi-hop reasoning deficits at scale, invisible on MMLU/BBH/MATH/LongBench [primary, no numbers] | Don't trust short-context leaderboards; 7:1 ratio is unsafe; evaluate multi-hop/MRCR. |
| F3 | Kimi Linear Table 1: 7:1 (5.70) and 15:1 (5.82) worse than 3:1 (5.65) and 1:1 (5.66) [primary] | Linear:global ≤ 3:1. |
| F4 | Kimi Linear: scalar-gate GDN-H < MLA on 128k long-context (51.2 vs 52.2); channel-wise KDA > MLA (54.5) [primary] | Fine-grained (channel) decay matters for long context. |
| F5 | Kimi Linear: RoPE in global layers worse at long context than NoPE (51.8 vs 54.5) [primary]; K3 keeps NoPE to 1M | Global layers NoPE when local/recurrent layers exist. |
| F6 | M2 blog: SWA retrofit by CPT (inter- and intra-layer) degraded with context; retrieval/induction heads fixed early; not sink-related [primary] | Never retrofit local/linear layers into a trained dense model; train the hybrid from scratch. |
| F7b | M1: aggressive context extension of the lightning hybrid → gradient explosions; MSA pilot: FLOP-matched SWA selector worse than learned block selection [primary] | Hybrids need gentle context curricula; learned selection > fixed local windows at equal FLOPs. |
| F7 | MSA-CPT (400B tokens) slightly < MSA-PT and Full on math/code [primary] | Even learned sparse conversion loses some; prefer from-scratch. |
| F8 | MiniMax-01: SWA(256–1024) 7:1 hybrids NIAH 26–58 vs lightning 96–98 [primary] | Small-window SWA at high ratio is the worst option for retrieval. |
| F9 | Step-3.5: S3F1 SWA-512 costs BBH −4.3 unless SWA heads ↑ and head-wise gates; MRCR-8needle 28.8 [primary] | SWA 3:1 is viable for reasoning but weak on multi-needle recall. Add q-heads to SWA layers and use output gates. |
| F10 | MoBA everywhere → bad SFT; last 3 layers full fixes it [primary] | Keep the final layer(s) global (also K3 and MiniMax-01 do this). |
| F11 | Kimi Linear: removing output gate +0.02 PPL, swish gate +0.16 [primary]; Step-3.5 gate > sink [primary]; K3 gates on all mixers | Sigmoid output gates on every mixer. |
| F12 | M1 RL: LM-head precision mismatch; M2 blog: linear attention precision-sensitive; K3: bounded decay g ≥ −5 to keep BF16 tiles safe [primary] | Keep recurrent state in fp32 (or bound decay); fp32 LM head logits. |
| F13 | K3: KDA state blocks broke prefix cache; spec-decode rollback needs replay kernels [primary] | Not a batch-1 issue, but MTP/spec decode on a 3090 needs a state-replay design. |
| F14 | Step-3 §4.3: M1's 10 BF16 GQA layers + fp32 states > Step-3 KV bytes at ≤32K [primary] | Linear hybrids only pay off when global layers are few *and* compressed (MLA/MFA/NoPE-MQA) or context is long. |

**Safe set (scale-proven, from scratch):**
- (a) KDA:NoPE-MLA 3:1 with gates, last layer global (K3: 2.8T, 1M).
- (b) SWA-512:full 3:1 with head-wise gates and more SWA heads (Step-3.5: 196B, 17.6T tokens; Step-5: 600B).
- (c) Full GQA + MSA block-sparse after 3 dense layers (M3: 428B).
- (d) MFA single-KV-head (Step-3: 321B).

**Unsafe:**
- 7:1 linear (lightning).
- 7:1 SWA with small windows.
- Any CPT retrofit.
- Pure linear.

---

## 5. Corrections to `02_llm_architectures.md`

| § | Corrections |
|---|---|
| §3.3 | Ratio sweep and KDA numbers now primary. MLA is 32 heads, not stated in 02. Full layers at 4…24 and 27 (last layer global). 6.3× TPOT is a large-batch figure; batch-1 is ~2.2×. Released ckpt trained on 5.7T, comparisons at 1.4T. |
| §3.3 | AttnRes numbers now primary: GPQA-D +7.5, MATH +3.6, HumanEval +3.1; 1.25× compute. |
| §3.3 | **K3 verified [primary]**: 2.78T/104B, 93 layers, 69 KDA + 24 Gated MLA, 896×top-16 latent MoE, SiTU-GLU, Block AttnRes (12-layer blocks), MXFP4 QAT. |
| §3.3 | K2: activated 32.6B; 128→64 heads costs only 0.5–1.2% loss vs +83% FLOPs. MuonClip τ = 100. K2-Thinking INT4 is experts-only, group 32. |
| §3.4 | MiniMax-01 softmax layers are GQA-8 with half-dim RoPE plus DeepNorm post-norm (α 3.557). 32 experts top-2 confirmed. Linear head counts 64 × 128. |
| §3.4 | M1: FLOPs are 25% of R1 at 100k (and ~50% at 64k). 7.5T CPT tokens. |
| §3.4 | M2: 62 layers, 48q/8kv, QK-norm, partial RoPE, 256×top-8, 3 MTP modules. M2.1/2.5/2.7 have the same architecture. |
| §3.4 | **M3 is 428B/23B (card)**, 60 layers, 64q/4kv. MSA top-16 blocks × 128 per KV group, max-pooled index, KL-trained, 40B-token dense warmup, first 3 layers dense. |
| §3.4 | "Parameter counts conflict" is resolved. "Full attention in both branches for the first 40B tokens" is correctly the indexer warmup. |
| §3.7 | Step-3 MFA: Q low-rank 2048 is correct. MoE is 48 experts top-3 + shared (config). |
| §3.7 | Add MFA-KR, Step-3.5-Flash (SWA 3:1, 96 SWA heads, head-wise gate, MTP-3), Step-3.7-Flash (same backbone), and Step-5-Preview (SWA + sparse global). |

---

## 6. Source list (all opened 2026-10-28)

**Papers**
- Kimi k1.5: https://arxiv.org/abs/2501.12599
- Moonlight: https://arxiv.org/abs/2502.16982
- MoBA: https://arxiv.org/abs/2502.13189
- Kimi K2: https://arxiv.org/abs/2507.20534
- Kimi Linear: https://arxiv.org/abs/2510.26692
- AttnRes: https://arxiv.org/abs/2603.15031
- LR-AttnRes: https://arxiv.org/abs/2607.09694
- K3 report: https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf
- MiniMax-01: https://arxiv.org/abs/2501.08313
- M1: https://arxiv.org/abs/2506.13585
- MSA: https://arxiv.org/abs/2606.13392
- MFA: https://arxiv.org/abs/2412.19255
- Step-3: https://arxiv.org/abs/2507.19427
- Step 3.5 Flash: https://arxiv.org/abs/2602.10604

**Blogs and code**
- M2 blog: https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model
- MSA kernels: https://github.com/MiniMax-AI/MSA
- KDA kernels: https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda

**HF configs** (`https://huggingface.co/<repo>/raw/main/config.json`)
- moonshotai: Kimi-K2-Instruct, Kimi-K2-Thinking, Kimi-K2.5, Kimi-K2.6, Moonlight-16B-A3B, Kimi-Linear-48B-A3B-Instruct, Kimi-K3
- MiniMaxAI: MiniMax-Text-01, MiniMax-M1-80k, MiniMax-M2, MiniMax-M2.1, MiniMax-M2.5, MiniMax-M2.7, MiniMax-M3
- stepfun-ai: step3, Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview

**Secondary pointers**
- K2.5 report arXiv:2602.02276
- K3 arXiv:2607.24653 (cited by LR-AttnRes)
