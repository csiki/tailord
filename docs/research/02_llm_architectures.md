# 02 — LLM Architectures: History, Operator Vocabulary, and Speed/Quality Evidence

Project Tailord · research note 02 · compiled 2026-10-28
First hardware target: **RTX 3090 Ti** (GA102, 24 GB GDDR6X, ~1008 GB/s, FP16 tensor ~160 TFLOPs dense *with FP16 accumulate* / ~80 TFLOPs with FP32 accumulate, INT8 ~320 TOPS, **no native FP8/FP4**, 6 MB L2).

Companion machine-readable file: `02_op_catalog.yaml` (same operator set, formulas in a fixed notation).

> **Confidence legend.** Items marked **[primary]** were checked against a paper, tech report, or the official HF `config.json` during this research pass. Items marked **[secondary]** come from blogs or aggregators and should be re-verified before they are used as hard constraints. Items with no tag are well-established (pre-2026 literature in the author's background knowledge, cross-checked where possible).

---

## 0. Executive summary (what matters for Tailord)

1. **Single-stream decode on a 3090 Ti is memory-bandwidth-bound.** At batch 1, every weight GEMV has an arithmetic intensity (AI) of about 1 FLOP/byte (bf16) against a ridge point of about 80–160 FLOP/byte. Per-token latency ≈ (bytes of *active* weights + bytes of KV/state read) / ~0.8·1008 GB/s. The operator choices that matter most are therefore the ones that shrink **bytes per token**: active parameters (MoE, quantization), KV-cache reads (GQA/MQA/MLA, sliding windows, linear/recurrent layers, sparse attention), and the LM head/embeddings in small models.
2. **Industry convergence (2025–2026).** The 2025–26 frontier settled on a recognizable recipe: pre-RMSNorm, SwiGLU, RoPE (often partial or with NoPE layers), QK-norm, no biases, fine-grained MoE with 0–2 shared experts and sigmoid/aux-loss-free routing, MTP heads for speculative decoding, and **one of three long-context strategies**:
   - (a) **Hybrid linear + full attention, about 3:1.** Qwen3-Next/3.5/3.6 (Gated DeltaNet), Kimi Linear (KDA), Olmo Hybrid (GDN), Nemotron-H/3 (Mamba-2), Falcon-H1 (parallel Mamba-2), Jet-Nemotron (JetBlock), LFM2 (short convs).
   - (b) **Local/global sliding-window attention, 3:1 to 5:1.** Gemma 2/3/4, gpt-oss (1:1, window 128), MiMo-V2-Flash (5:1, window 128), OLMo 3.
   - (c) **Learned sparse or compressed full attention.** DeepSeek NSA → DSA (V3.2) → CSA/HCA (V4); GLM-5 (MLA+DSA); MiniMax M3 (MSA); MoBA.
3. **Strongest cautionary evidence.** MiniMax went from a 7:1 lightning-attention hybrid (MiniMax-01/M1) back to full attention for M2. Their reasons were multi-hop reasoning deficits that appeared only at scale, numerical-precision sensitivity of linear-attention state, immature infrastructure (prefix caching, speculative decoding), and failed SWA retrofits, because retrieval and induction heads form early in pretraining. In mid-2026 MiniMax moved to *sparse* attention (M3/MSA), not back to linear attention [secondary].
4. **The best "speed vs. expressivity" datasets for a search model** are Jet-Nemotron PostNAS, Kimi Linear ratio sweeps, the systematic hybrid study arXiv:2507.06457, Falcon-H1 channel-allocation sweeps, NVIDIA's Mamba-2-Hybrid study, Gemma 3 local/global ablations, the Qwen gated-attention paper, Olmo Hybrid scaling fits, LFM2's hardware-in-the-loop search, and the MiniMax M2 negative result. Details are in §5.
5. **Key Jet-Nemotron insight for Tailord.** For long-context throughput, **KV-cache/state size, not parameter count, is the dominant factor**. At a fixed cache budget, more parameters can be added almost for free. On a 24 GB card this decouples into a VRAM budget (total parameters + cache) and a bandwidth budget (active parameters + cache read per token).

---

## 1. Notation used throughout (matches the YAML)

| Symbol | Meaning |
|---|---|
| `d` | model (residual) width |
| `L` | number of layers |
| `n_h`, `n_kv` | query heads, key/value heads; `g = n_h/n_kv` (GQA group size) |
| `d_h` | head dim (q/k); `d_v` value head dim if different |
| `f` | FFN intermediate width (per expert for MoE: `f_e`; shared expert: `f_s`) |
| `E, k, s` | routed experts, active routed experts per token, shared experts |
| `V` | vocab size |
| `t` | current position during decode (context length so far); `T` prefill length |
| `W` | sliding-window size |
| `b` | bytes per cache element (2 = bf16, 1 = fp8/int8); `b_w` bytes per weight; `b_s` bytes per recurrent-state element (usually 4, fp32) |
| `d_c, d_r` | MLA latent KV rank and decoupled RoPE dim |
| `d_k, d_v` (linear attn) | per-head key/value dims; state per head `d_k×d_v` |
| `N` | SSM state size (Mamba), `P` Mamba-2 head dim, `K` conv kernel width |

Conventions: FLOPs are forward-only, 1 multiply-add = 2 FLOPs, per token per layer. "Projection FLOPs" ≈ 2 × (matmul params). "Context FLOPs" are the extra attention/state FLOPs that depend on `t`. Training FLOPs ≈ 3× forward.

**Decode arithmetic intensity (AI)** is FLOPs per byte moved from DRAM for one decode step at batch `B`:
- Dense weight GEMV: `AI ≈ 2B / b_w`. That is 1 FLOP/B for bf16 at B=1, and 4 FLOP/B for int4 weights dequantized on the fly.
- 3090 Ti ridge ≈ 160e12 / 1.008e12 ≈ **159 FLOP/B** (fp16-accumulate HMMA) or **≈ 79 FLOP/B** (fp32 accumulate). Everything at batch 1 is far left of the ridge. Up to B ≈ 40–80 with 4-bit weights, decode stays bandwidth-bound. This is the regime where speculative decoding/MTP and multi-token verification are "free" compute.

---

## 2. History of architectures and the effect of each component

### 2.1 Foundations (2017–2022)

| Model | Key components | Effect on quality/speed |
|---|---|---|
| **Transformer** (Vaswani et al., 2017) [arXiv:1706.03762] | Post-LN, MHA, ReLU FFN (4d), sinusoidal PE, enc-dec | Baseline. Post-LN is unstable when deep and needs warmup. |
| **GPT-2** (2019) | Decoder-only, **pre-LN**, learned absolute PE, GELU, 50k BPE, tied embeddings | Pre-LN made deep stacks trainable without careful warmup. |
| **GPT-3** (2020) [arXiv:2005.14165] | GPT-2 + alternating dense / locally-banded sparse attention, 175B | Scaling laws era; established in-context learning. |
| **MQA** (Shazeer, 2019) [arXiv:1911.02150] | 1 KV head shared by all query heads | KV cache ÷ `n_h`, much faster decode, small quality loss. |
| **T5 / PaLM** (2022) [arXiv:2204.02311] | PaLM: **SwiGLU**, **parallel attn+FFN block**, MQA, **RoPE**, no biases, shared in/out embeddings, z-loss | Parallel block gave ~15% faster training at scale with negligible loss at 62B+. SwiGLU [arXiv:2002.05202] became universal. |
| **Chinchilla** (2022) | compute-optimal ~20 tokens/param | Shifted toward smaller models trained longer. For inference-optimal design (Tailord), "overtraining" small models is now standard (Llama 3 8B used 15T tokens). |

### 2.2 The LLaMA lineage and Western open models (2023–2026)

- **LLaMA 1** (Feb 2023) [arXiv:2302.13971]: pre-**RMSNorm** [arXiv:1910.07467], **SwiGLU** (f = 8/3·d), **RoPE** [arXiv:2104.09864], no biases. This became the template.
- **Llama 2** (Jul 2023) [arXiv:2307.09288]: **GQA** [arXiv:2305.13245] on 34B/70B, 4k context. GQA reaches near-MHA quality at near-MQA speed.
- **Llama 3 / 3.1** (2024) [arXiv:2407.21783]: GQA (8 KV heads) on all sizes, 128k vocab (better compression means fewer tokens, which is a hidden speed lever), RoPE θ = 500k, then Llama-3.1 frequency-scaled RoPE to 128k. 15T tokens on dense models.
- **Llama 4** (Apr 2025) [Meta blog]: MoE (Scout 109B/17B-active with 16 experts; Maverick 400B/17B with 128 experts + shared expert, alternating dense/MoE layers).
  - **iRoPE**: 3 of every 4 layers use RoPE with *chunked* local attention (8k chunks); every 4th layer is global with **NoPE**, plus inference-time attention temperature scaling for length generalization.
  - Early-fusion multimodality.
  - Reception was mixed, so it is a weak data point for quality claims.
- **Meta "Muse Spark Open"** (reported Oct 2026, ~816B/42B MoE, 1M context) [secondary, unverified].
- **Mistral 7B** (2023) [arXiv:2310.06825]: GQA + **sliding-window attention (W = 4096)** with a rolling-buffer KV cache. **Mixtral 8×7B** [arXiv:2401.04088]: top-2 of 8 experts, 47B total / 13B active. This was the first widely used open MoE.
- **Gemma 1** (2024) [arXiv:2403.08295]: MQA (2B), GeGLU with very wide FFN, head dim 256, 256k vocab, tied embeddings, embedding scaled by √d.
- **Gemma 2** (2024) [arXiv:2408.00118]:
  - 1:1 alternating **local SWA (4096) / global** attention.
  - **Logit soft-capping**: attention logits capped at 50, final logits at 30 via `c·tanh(x/c)`. This broke early FlashAttention support.
  - **Sandwich norm**: RMSNorm both before and after each sublayer.
  - GQA, and knowledge distillation for the small models.
- **Gemma 3** (Mar 2025) [arXiv:2503.19786]:
  - **5:1 local/global**, local window **1024**, so KV memory is dominated by the global layers.
  - **QK-norm replaces soft-capping**.
  - RoPE base 10k for local layers and 1M for global layers.
  - The report's ablations show that changing the local:global ratio (1:1 → 7:1) and window size (down to 1024) has *minimal perplexity impact* while cutting KV memory from ~60% to <15% of inference memory at 32k context.
- **Gemma 3n** (2025): on-device. **MatFormer** nested FFNs (elastic width), **Per-Layer Embeddings (PLE)** cached off-accelerator, AltUp, and KV-cache sharing across the upper layers. All of these are relevant ops for a memory-bound device.
- **Gemma 4** (Apr 2026) [secondary]:
  - 5:1 local/global (4:1 on E2B), windows of 512 (small models) or 1024 (large models), and the last layer is always global.
  - Global layers use more aggressive GQA (8:1) and **K = V tying** (keys equal values in global layers).
  - **p-RoPE** (proportional/partial RoPE) on global layers.
  - Lineup includes a 26B-A4B MoE and a 31B dense model.
- **Phi** (Microsoft):
  - Phi-1/1.5/2 used parallel attn+MLP and partial rotary.
  - Phi-3 [arXiv:2404.14219] is Llama-like; Phi-3-small used block-sparse attention + GQA.
  - Phi-4 (14B) [arXiv:2412.08905] is data-centric.
  - Phi-4-mini [arXiv:2503.01743]: 200k vocab, GQA, tied embeddings.
  - **Phi-4-mini-flash-reasoning / SambaY** [arXiv:2507.06607]: a decoder-hybrid-decoder. A self-decoder (Mamba + SWA) is followed by a cross-decoder that reuses a single KV cache via **Gated Memory Units (GMU)**. Reported up to ~10× decode throughput on long generations.
- **OLMo 2** (2025) [arXiv:2501.00656]:
  - **Reordered norm**: `x + RMSNorm(Attn(x))`, i.e. norm on the sublayer *output*, a post-norm variant inside the residual branch.
  - **QK-norm**, z-loss, no biases.
  - These were adopted explicitly for training stability (loss-spike elimination).
- **OLMo 3** (late 2025): adds **SWA in 3 of 4 layers** (window 4096).
- **Olmo Hybrid** (Mar 2026) [primary, allenai.org/blog/olmohybrid]: replaces Olmo 3's SWA layers with **Gated DeltaNet** at 3 GDN : 1 MHA. See §5 for its controlled comparison.
- **SmolLM2/3** (HF): deep-thin Llama-like, tied embeddings.
  - **SmolLM3-3B** uses **NoPE in every 4th layer** (RoPE removed). HF ablations found this improved long-context performance with no short-context regression [HF blog "smollm3"].
  - GQA with 4 groups.
- **MobileLLM** [arXiv:2402.14905]: for sub-1B models, **depth > width**, embedding sharing, GQA, and immediate block-wise weight sharing (repeat a layer twice: zero extra parameters, more compute, and the weights stay in cache).
- **gpt-oss** (Aug 2025) [arXiv:2508.10925; HF config, primary]. Both sizes fit on single GPUs, so this is very relevant for Tailord.
  - **20b**: 24 layers, d = 2880, 64 q-heads / 8 KV heads, head dim 64, **alternating full / banded-window (W = 128)** attention, 32 experts **top-4**, 21B total / 3.6B active.
  - **120b**: 36 layers, 128 experts top-4, 117B total / 5.1B active.
  - **Attention sinks**: a learned per-head logit in the softmax denominator.
  - SwiGLU with clamp (`swiglu_limit = 7`) and a residual-style gate.
  - **MXFP4** expert weights.
  - YaRN ×32 to 131k context, 201k vocab.

### 2.3 Recurrent / state-space / linear-attention lineage

- **RetNet** (2023) [arXiv:2307.08621]: retention with a **fixed per-head exponential decay** γ (multi-scale). Has parallel, recurrent, and chunkwise forms. Its weakness is data-independent decay.
- **GLA** (2023) [arXiv:2312.06635]: **data-dependent diagonal (per-key-channel) gates**, with a hardware-efficient chunkwise kernel (flash-linear-attention).
- **Mamba** (Dec 2023) [arXiv:2312.00752]: selective SSM with input-dependent Δ, B, C. Diagonal state N = 16 per channel, expand 2, causal conv K = 4. Uses a scan kernel and no tensor cores.
- **Mamba-2 / SSD** (2024) [arXiv:2405.21060]: scalar-per-head decay, so the computation becomes structured masked attention and runs as chunked matmuls on tensor cores. Larger N (64–256), head dim P = 64. Roughly 2–8× faster training than Mamba-1.
- **NVIDIA "An Empirical Study of Mamba-based LMs"** [arXiv:2406.07887]: an 8B **Mamba-2-Hybrid** with ~43% Mamba-2, **~7% attention (4 of 56 layers)** and 50% MLP *beat* an equally trained 8B Transformer on 12 standard tasks (+2.65 avg). It was predicted to be up to 8× faster at generation. Pure Mamba lagged on in-context recall and copying (MMLU 5-shot, phonebook).
- **Zoology / Based** [arXiv:2312.04927, 2402.18668]: formalized the **recall vs. state-size trade-off** (MQAR). Recall quality of fixed-state models scales with state size, so short convs plus a few attention layers or SWA fix most recall gaps.
- **DeltaNet** [arXiv:2406.06484] and **Gated DeltaNet** (GDN) [arXiv:2412.06464, ICLR 2025]:
  - DeltaNet uses the delta rule `S_t = S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`, i.e. online regression (error-correcting writes).
  - GDN adds a scalar forget gate α_t (Mamba-2 style).
  - GDN beat Mamba-2 and DeltaNet on LM and recall. Hybrids with SWA or full attention were best.
- **RWKV-7 "Goose"** (2025) [arXiv:2503.14456]: generalized delta rule with **vector-valued decay**, a vector in-context learning rate, and relaxed value replacement. Head size 64, state 64×64 per head. Claims expressivity beyond TC⁰ (can recognize all regular languages). Uses a ReLU² channel-mix FFN.
- **Lightning Attention** (TransNormer-LLM / Lightning-2) [arXiv:2401.04658]: linear attention with decay, computed as intra-block (masked quadratic) + inter-block (recurrent) tiles. It is the core of MiniMax-01.
- **Griffin / Hawk / RecurrentGemma** [arXiv:2402.19427, 2404.07839]: **RG-LRU** (real gated diagonal linear recurrence) + local MQA (window 2048) in a **2 recurrent : 1 attention** pattern. Gives constant-size state and higher throughput at long sequences.

### 2.4 Hybrid models (2024–2026)

| Model | Pattern | Notes |
|---|---|---|
| **Jamba / 1.5** (AI21) [arXiv:2403.19887] | 1 attention : 7 Mamba-1, MoE (16E top-2) every other layer, **no positional encoding** | First production hybrid; 256k context. |
| **Zamba / Zamba2** (Zyphra) [arXiv:2405.16712] | Mamba backbone + **one or two *shared* attention+MLP blocks** re-applied every ~6 layers (Zamba2 adds LoRA per invocation) | Parameter-efficient global mixing. KV only for shared-block invocations. |
| **Hymba** (NVIDIA, 1.5B) [arXiv:2411.13676] | **Parallel** attention and SSM heads in the *same* layer, 128 learnable **meta tokens**, cross-layer KV sharing, SWA in most layers (3 global) | Ablations: parallel fusion > sequential stacking. Reported ~11.7× smaller cache and ~3.5× throughput vs Llama-3.2-3B. |
| **Nemotron-H** (8B/47B/56B) [arXiv:2504.03624] | ~92% Mamba-2 + FFN, **~8% attention** layers | Up to ~3× inference speedup vs similar-size Transformers at matching accuracy. 47B obtained by MiniPuzzle pruning/distillation of 56B. |
| **Nemotron Nano 2** (9B) [arXiv:2508.14444] | Mamba-2 hybrid, few attention layers | Reasoning model with high long-generation throughput. |
| **Nemotron 3 Nano** (30B-A3B, Dec 2025) [arXiv:2512.20848, primary search] | 52 layers, d = 2688. Groups like `[Mamba2, MoE, Mamba2, MoE, Mamba2, Attn, MoE]`. GQA 32 q / 2 KV. 128 routed experts top-6 + 2 shared. 31.6B / 3.2B active | Reported 3.3× throughput vs Qwen3-30B-A3B; 1M context. Super/Ultra add **LatentMoE** (experts operate in a projected lower-dim latent) and MTP [arXiv:2512.20856]. |
| **Falcon-H1** (TII, 0.5–34B) [arXiv:2507.22448] | **Parallel** attention + Mamba-2 heads in each block, followed by MLP. Channel split SSM : attn : MLP ≈ **2 : 1 : 5** | μP-tuned. Ablations: a small attention fraction suffices; more attention channels hurt [secondary]. 34B claims parity with 70B dense. |
| **LFM2** (Liquid AI, 2025) [HF config primary; tech details secondary] | 1.2B: 16 layers = **10 double-gated short-conv (LIV) blocks** (kernel 3) + **6 GQA** blocks (32 q / 8 KV) | Architecture found by **hardware-in-the-loop search** over GQA, short conv, linear attention, S4, Mamba, Mamba-2, scored on quality, latency, and memory on CPUs/NPUs. Conclusion: with a few GQA layers, cheap gated short convs are as good as or better than SSMs/linear attention. LFM2-8B-A1B and LFM2-24B-A2B are MoE variants. |
| **Jet-Nemotron** (NVIDIA/MIT, Aug 2025) [arXiv:2508.15884] | **PostNAS** from Qwen2.5 (frozen MLPs): searched placement of 2–3 full-attention layers + SWA; the rest are **JetBlock** (GDN-like, with **dynamic causal conv** kernels generated from the input) | 2B: 47× decode throughput vs Qwen3-1.7B at 64k on H100 (up to 53.6×), 6.1× prefill, accuracy ≥ baselines. Details in §5. |
| **Qwen3-Next / Qwen3.5 / 3.6** | 3 Gated DeltaNet : 1 gated attention | §3.2. |
| **Kimi Linear** | 3 KDA : 1 MLA (NoPE) | §3.3. |
| **MiniMax-01 / M1** | 7 lightning : 1 softmax | §3.4. |
| **Hunyuan-TurboS / T1** | Mamba-2 + attention + MoE hybrid | §3.6. |
| **Olmo Hybrid** | 3 GDN : 1 MHA | §5. |

---

## 3. Chinese models in depth

### 3.1 DeepSeek

**DeepSeek-V2** (May 2024) [arXiv:2405.04434]: 236B total / 21B active.
- **Multi-head Latent Attention (MLA)**:
  - K and V are reconstructed from a shared latent `c_KV ∈ R^{d_c}` with `d_c = 512`, plus a decoupled shared RoPE key of `d_r = 64`.
  - **Cache per token per layer = (512 + 64) elements = 576**, vs 2·128·128 = 32,768 for 128-head MHA.
  - At decode, the up-projections are *absorbed* into Q and O, so attention runs as "MQA with 576-dim keys and 512-dim values".
  - Paper ablation: MLA > MHA in quality while MQA/GQA < MHA. KV cache reduced 93.3% and max generation throughput 5.76× vs DeepSeek 67B.
- **DeepSeekMoE** [arXiv:2401.06066]: *fine-grained* experts (split each FFN into m smaller experts and activate m× more) plus *shared* (always-on) experts. V2 uses 2 shared + 160 routed, top-6, with device-limited routing.

**DeepSeek-V3** (Dec 2024) [arXiv:2412.19437]: 671B / 37B active, 61 layers, d = 7168, 128 heads.
- MLA as in V2, with q-LoRA 1536.
- 1 shared + 256 routed experts (f_e = 2048), top-8, **sigmoid** affinities, node-limited (≤ 4 nodes).
- **Auxiliary-loss-free balancing** [arXiv:2408.15664]: a per-expert bias is added only for top-k *selection* and is adjusted ±γ by load. It replaces aux losses, which hurt quality; a tiny sequence-wise aux loss is kept.
- **MTP** (depth 1): an extra sequential transformer block predicting token t+2, sharing embedding and head. It improves training signal, and at inference it serves as a speculative draft with **85–90% second-token acceptance, ~1.8× TPS**.
- First 3 layers are dense. FP8 training.

**DeepSeek-R1** (Jan 2025) [arXiv:2501.12948]: same architecture as V3; RL (GRPO) for reasoning. This made long *decode* lengths (thousands of tokens) the dominant inference regime, which is decisive for Tailord: the decode-time KV read grows with t.

**V3.1** (Aug 2025): hybrid thinking modes, UE8M0 FP8 scale format; architecture unchanged.

**Native Sparse Attention (NSA)** (Feb 2025, ACL 2025 best paper) [arXiv:2502.11089]: three parallel branches gated per head.
1. **Compressed**: block-pooled keys (block l = 32, stride 16) via a small MLP.
2. **Selected**: top-n blocks (64-token blocks, n = 16) chosen using compressed-branch scores.
3. **Sliding window** (512).

It is natively trainable, GQA-group-consistent block selection makes it kernel-friendly, it matches or beats full attention on LongBench/needle tests, and gives up to ~9× forward and ~11.6× decode speedup at 64k.

**DeepSeek-V3.2-Exp / V3.2** (Sep–Dec 2025) [HF config, primary]: **DeepSeek Sparse Attention (DSA)**.
- A **lightning indexer** (64 heads × 128 dim, FP8, ReLU-scored dot products, per-head weights) scores every past token cheaply.
- Top-**2048** tokens are selected, and MLA (MQA mode) attends only to those.
- Introduced by continued training from V3.1 (dense warm-up of the indexer, then sparse).
- Decode cost per token becomes `O(indexer·t + 2048·576)`. Benchmark parity with V3.1 and large long-context cost cuts.

**DeepSeek-V4** (Apr 24 2026) [HF blog + model card, primary; details partly secondary]: Pro 1.6T/49B active, Flash 284B/13B active, 1M context.
- **CSA (Compressed Sparse Attention)**: KV compressed 4× along the sequence by softmax-gated pooling with learned positional bias, then a lightning indexer (FP4) selects top-k compressed blocks, plus a sliding-window branch over recent raw tokens.
- **HCA (Heavily Compressed Attention)**: 128× compression, dense MQA over all compressed blocks + SWA branch.
- Layout: layers 0–1 HCA, then CSA/HCA alternate; the MTP block uses SWA only.
- KV mostly FP8, RoPE dims bf16.
- **mHC** (Manifold-Constrained Hyper-Connections) replaces the plain residual: multiple residual streams with mixing matrices constrained to a manifold (doubly-stochastic) for stability. It builds on ByteDance's Hyper-Connections [arXiv:2409.19606].
- Muon optimizer; FP4 experts in instruct checkpoints.
- Reported at 1M tokens: V4-Pro uses ~27% of single-token FLOPs and ~10% of KV memory of V3.2; V4-Flash ~10% FLOPs and ~7% KV.

### 3.2 Qwen (Alibaba)

- **Qwen2 / 2.5** [arXiv:2412.15115]: Llama-like, GQA, **QKV bias**, SwiGLU, RMSNorm, tied embeddings for small sizes, 151k vocab, YaRN + Dual Chunk Attention for long context. Qwen2.5-Turbo/1M used sparse attention for prefill.
- **Qwen3** (Apr 2025) [arXiv:2505.09388]:
  - Removes QKV bias and adds **QK-norm**.
  - Dense 0.6–32B; MoE 30B-A3B and 235B-A22B (128 experts, top-8, **no shared expert**, global-batch load balancing).
  - Hybrid thinking.
- **Gated Attention paper** (Qiu et al., NeurIPS 2025 oral) [arXiv:2505.06708]:
  - Covers 30 variants, 15B-MoE and 1.7B-dense models trained on 3.5T tokens.
  - A **head-specific, elementwise sigmoid gate on the SDPA output** (`o = SDPA(q,k,v) ⊙ σ(x W_g)`) consistently improves perplexity (~0.2 PPL) and MMLU (~+2 points on the MoE) [approximate].
  - It also allows larger learning rates, removes the **attention sink** and massive activations, and improves length extrapolation.
  - Gate placement on the SDPA output is best (vs Q/K/V gating). Multiplicative > additive; head-specific > shared.
- **Qwen3-Next-80B-A3B** (Sep 2025) [HF config, primary; Qwen blog]:
  - 48 layers, d = 2048.
  - **Layout `3×(Gated DeltaNet → MoE) + 1×(Gated Attention → MoE)`**, repeated 12×.
  - GDN: 16 QK heads + 32 V heads, d_k = d_v = 128, conv K = 4.
  - Gated attention: 16 q / **2 KV**, head dim **256**, **partial RoPE 25%**, θ = 10M.
  - MoE: **512 experts, top-10 + 1 shared**, f_e = 512 (ultra-sparse: ~3.7% active).
  - **Zero-centered, weight-decayed LayerNorm** for stability; MTP for speculative decoding; vocab 151,936, untied.
  - Claims: <10% of Qwen3-32B training cost with better downstream results, and >10× throughput vs Qwen3-32B at >32k context.
- **Qwen3.5** (Feb 2026) [HF config Qwen3.5-9B, primary]:
  - The hybrid is applied to the *whole* family, including dense small models (0.8B–27B) and MoE (35B-A3B, 122B-A10B, 397B-A17B).
  - 9B: 32 layers, d = 4096, f = 12288. GDN 16 K-heads / 32 V-heads × 128. Full attention every 4th layer: 16 q / 4 KV, head dim 256, partial rotary 0.25, interleaved mRoPE.
  - Vocab **248,320**, untied, 1 MTP layer. Native multimodal.
- **Qwen3.6** (2026) [secondary]: 27B dense with the same hybrid linear attention backbone. "Qwen 3.8" is mentioned by aggregators [unverified].

### 3.3 Moonshot (Kimi)

- **Moonlight / Muon** [arXiv:2502.16982]: Muon optimizer at scale (~2× compute efficiency vs AdamW).
- **MoBA** (Feb 2025) [arXiv:2502.13189]: Mixture of Block Attention. Keys are partitioned into blocks, a parameter-free gate (query · mean-pooled block key) picks top-k blocks, and the current block is always included. It can switch between full and sparse attention and was deployed for Kimi long-context.
- **Kimi K2** (Jul 2025) [arXiv:2507.20534]: 1.04T / 32B active, 61 layers, d = 7168.
  - MLA with **64 heads** (half of V3's 128, chosen for inference cost at long context with small loss).
  - **384 experts top-8 + 1 shared** (sparsity 48).
  - Their sparsity scaling law: at fixed active parameters, increasing total experts keeps lowering loss.
  - **MuonClip** (QK-clip rescales W_q/W_k when max logit exceeds a threshold) gave zero loss spikes over 15.5T tokens.
  - K2-Thinking (Nov 2025) adds INT4 QAT.
- **Kimi Linear** (Oct 2025) [arXiv:2510.26692; HF config primary]:
  - 48B / 3B active, 27 layers, d = 2304.
  - **KDA layers at all but every 4th layer** (20 KDA + 7 MLA). KDA: 32 heads × 128, conv K = 4.
  - MLA layers use **NoPE** (kv_lora 512, nope 128, rope 64 configured but `mla_use_nope = true`).
  - 256 experts top-8 + 1 shared, f_e = 1024.
  - **KDA** = Gated DeltaNet with a **channel-wise (per-key-dim) forget gate** instead of a scalar. This is a constrained DPLR transition, implemented with a chunkwise kernel roughly 2× faster than general DPLR.
  - Results (vendor-reported): beats full MLA on short, long, and RL benchmarks under identical training (1.4T tokens); up to 75% less KV cache; **6.3× faster TPOT at 1M** (1.84 ms vs 11.48 ms); 2.3–2.9× faster prefill at 512k–1M.
  - Ratio sweep (validation PPL) [secondary transcription]:

    | KDA : MLA | 0:1 | 1:1 | 3:1 | 7:1 | 15:1 |
    |---|---|---|---|---|---|
    | PPL | 5.77 | 5.66 | **5.65** | 5.70 | 5.82 |

  - Ablations also show the output gate and short convs both matter.
- **Attention Residuals (AttnRes)** (Mar 2026) [arXiv:2603.15031]: replaces fixed residual summation with **softmax attention over earlier layer outputs** (depth-wise). A Block AttnRes variant attends over ~8 block summaries. Reported large gains on GPQA/HumanEval on Kimi Linear 48B [secondary numbers].
- **Kimi K3** (2026) is reportedly built on KDA + AttnRes at ~2.8T parameters [secondary, unverified].

### 3.4 MiniMax

- **MiniMax-01** (Jan 2025) [arXiv:2501.08313]: 456B / 45.9B active, 80 layers. **7 lightning-attention : 1 softmax attention** per 8 layers. 32 experts top-2. Head dim 128, 64 heads. 1M train / 4M inference context. Scaling-law experiments showed the hybrid matched softmax and pure linear underperformed on retrieval.
- **MiniMax-M1** (Jun 2025) [arXiv:2506.13585]: same backbone as a reasoning model. Uses ~25% of DeepSeek-R1's FLOPs at 100k generation length. CISPO RL. Precision issues in the LM head and state (fp32 head fix).
- **MiniMax-M2** (Oct 2025) [MiniMax blog "Why did M2 end up as a full attention model?", primary]: 230B / 10B active, **full GQA attention**. Reasons given:
  1. The lightning hybrid matched full attention on MMLU/BBH/MATH/LongBench at small scale but showed **clear deficits in complex multi-hop reasoning at scale**.
  2. Proxy metrics were unreliable, and the compute needed for a statistically significant eval signal rises steeply for hard tasks.
  3. Linear attention is **more sensitive to low-precision state/KV storage**.
  4. Linear kernels are memory-bound even in training.
  5. Prefix caching and speculative decoding infrastructure is immature for linear backbones.
  6. Retrofitting **SWA** via continued pretraining (inter- and intra-layer mixing) failed. Performance degraded with context because retrieval/induction heads form early in pretraining and can barely move in CPT. Attention sinks were ruled out as the cause.
- **MiniMax-M3** (Jun 2026) [secondary]: **MiniMax Sparse Attention (MSA)**. A GQA backbone plus a lightweight index branch that selects KV *blocks*, with full attention in both branches for the first 40B training tokens before switching to sparse. Reported >9× prefill and >15× decode vs M2 at 1M context. Parameter counts conflict between sources (428B/23B vs 230B/10B).

### 3.5 Zhipu GLM

- **GLM-4.5 / 4.5-Air** (Jul 2025) [arXiv:2508.06471]: 355B/32B and 106B/12B MoE.
  - Chose **deeper and narrower** (more layers, smaller d) and **2.5× more attention heads** (96 heads at d = 5120). More heads didn't lower training loss but improved reasoning benchmarks.
  - Partial RoPE, QK-norm, loss-free balancing + sigmoid gates, MTP layer for speculative decoding, Muon.
- **GLM-4.6** (Sep 2025): same architecture, 200k context.
- **GLM-5 / 5.1 / 5.2** (2026) [NVIDIA NeMo docs, secondary]:
  - `GlmMoeDsaForCausalLM`: **MLA + DSA**, 256 experts top-8, 78 layers, d = 6144, kv_lora_rank 512, 3 initial dense layers, ~200k context.
  - GLM-5.2 adds **IndexShare** (shared DSA layers reuse the previous full layer's top-k selection), which amortizes the indexer.
  - GLM-5.3 is reported in Oct 2026 rankings [secondary].

### 3.6 Tencent Hunyuan

- **Hunyuan-Large** (Nov 2024) [arXiv:2411.02265]: 389B / 52B active.
  - 1 shared + 16 routed experts, top-1, "recycle routing".
  - **Cross-Layer Attention (CLA)** [arXiv:2405.12981]: adjacent layer pairs share K/V, combined with GQA for ~95% KV saving vs MHA.
  - Expert-specific learning rates.
- **Hunyuan-TurboS** (2025) [arXiv:2505.15431]: **hybrid Transformer-Mamba-2 MoE** (~560B / 56B active). Interleaved "AMF/MF" blocks (Attention, Mamba-2, FFN/MoE). Adaptive long/short CoT. **Hunyuan-T1** is the reasoning model on TurboS: the first production-scale hybrid Mamba reasoner.
- **Hunyuan-A13B** (2025): 80B/13B MoE (GQA) for single-node deployment.
- **Tencent Hy4 preview** (Aug 2026) [secondary]: ~770B MoE with **Gated DSA** + "IndexCache".

### 3.7 Baidu, StepFun, Baichuan, InternLM, Yi, Xiaomi, Meituan, Ant, ByteDance

- **ERNIE 4.5** (Jun 2025) [ERNIE 4.5 tech report, github.com/PaddlePaddle/ERNIE]:
  - **Heterogeneous multimodal MoE**: separate text and vision expert groups plus shared experts, modality-isolated routing, router-orthogonal loss.
  - 300B-A47B and 21B-A3B LLMs plus a 0.3B dense model.
  - Trained in FP8; 4-bit/2-bit lossless quantization for inference.
- **Step-3** (StepFun, Jul 2025) [arXiv:2507.19427]: 321B / 38B active.
  - **Multi-Matrix Factorization Attention (MFA)**: 64 query heads with a low-rank Q (rank ~2048) sharing **one KV head of dim 256**. The KV cache is smaller than GQA, and arithmetic intensity is tuned to sit near the ridge of cheaper accelerators.
  - **Attention-FFN Disaggregation (AFD)**: attention and FFN run on separate GPU pools (a serving technique, not an operator).
  - Their decode cost analysis is a good template for Tailord ("model-system co-design").
- **Baichuan 2** [arXiv:2309.10305]: ALiBi (13B), **NormHead** (normalize LM-head rows), max-z loss.
- **Baichuan-M1** [arXiv:2502.12671]: mixed SWA/global layers plus **short convolutions on K and V** (temporal mixing before attention) to strengthen induction heads.
- **InternLM2/2.5/3** [arXiv:2403.17297]: Llama-like with GQA and fused `wqkv`, dynamic NTK RoPE. **Intern-S1** builds on a Qwen3 MoE.
- **Yi** [arXiv:2403.04652]: Llama-like GQA, 64k vocab. Yi-Lightning is MoE.
- **MiMo-7B** (Xiaomi, 2025) [arXiv:2505.07608]: dense GQA model with MTP layers used as a speculative draft (high acceptance on reasoning).
- **MiMo-V2-Flash** (Dec 2025) [arXiv:2601.02780, primary search]: 309B / 15B active.
  - **5 SWA : 1 global, window 128**, with **learnable attention-sink bias** to compensate for the tiny window. The first layer is global + dense FFN.
  - ~6× KV and attention-compute reduction at long context.
  - **3-layer MTP** (0.33B/block, SWA + dense FFN): acceptance length up to 3.6, **2.6× decode speedup**.
- **LongCat-Flash** (Meituan, Sep 2025) [arXiv:2509.01322]: 560B total, 18.6–31.3B active (mean ~27B).
  - **Zero-computation (identity) experts**: 512 FFN experts + 256 zero experts, so easy tokens use less compute. A PID-style bias controller keeps the expected active count.
  - **Shortcut-connected MoE (ScMoE)**: the MoE branch reads from an earlier point in the block, so the dense-path computation overlaps expert-parallel communication.
  - MLA.
  - **LongCat-Flash-Thinking** and later variants keep the same backbone.
- **Ling 2.0 / Ring** (Ant Group inclusionAI, Oct 2025) [Ling 2.0 report; HF inclusionAI]:
  - **1/32 activation ratio** MoE: 256 experts, top-8 + 1 shared. Sizes: mini 16B/1.4B, flash 100B/6.1B, 1T.
  - MTP, QK-norm, partial RoPE, aux-loss-free sigmoid routing.
  - "Ling scaling laws" derive an "efficiency leverage" of about 7× over dense at that sparsity.
  - **Ring-linear-2.0** (mini/flash) is a **hybrid linear (lightning-style) + softmax attention** variant for long reasoning [secondary detail].
- **ByteDance Seed**:
  - **Seed-OSS-36B** (Aug 2025): dense GQA (80 q / 8 KV, 64 layers), 512k context, "thinking budget".
  - Seed1.5/1.6 are proprietary MoE (~200B/20B).
  - Research ops relevant to Tailord: **Hyper-Connections** [arXiv:2409.19606], **UltraMem** (large sparse memory layers with low memory access), and **Over-tokenized Transformer** (huge input-only n-gram vocab; input embedding is a free lookup so input vocab can scale cheaply).

---

## 4. Operator catalog

The full formulas are in `02_op_catalog.yaml`. Summary table (per layer, per token; decode at position `t`):

### 4.1 Token mixers — softmax attention family

| Op | Params | Projection FLOPs | Context FLOPs (decode @t) | KV bytes / token / layer | Decode AI of attention core (bf16 KV) | Prefill | Quality notes | Hyperparams |
|---|---|---|---|---|---|---|---|---|
| **MHA** | `d·n_h·d_h·2 + 2·d·n_h·d_h` (Q,O + K,V) | 2·params | `4·n_h·d_h·t` | `2·n_h·d_h·b` | ≈ **1** | `O(T²)`, compute-bound, FlashAttention | Reference quality | n_h, d_h |
| **MQA** | `2·d·n_h·d_h + 2·d·d_h` | 2·params | `4·n_h·d_h·t` | `2·d_h·b` | ≈ **n_h** | same | Small loss vs MHA, sometimes unstable | n_h, d_h |
| **GQA** | `2·d·n_h·d_h + 2·d·n_kv·d_h` | 2·params | `4·n_h·d_h·t` | `2·n_kv·d_h·b` | ≈ **g = n_h/n_kv** | same | Near-MHA at g ≤ 8 [GQA paper] | n_h, n_kv, d_h |
| **MLA** (absorbed decode) | `d·d_cq + d_cq·n_h(d_n+d_r) + d(d_c+d_r) + d_c·n_h(d_n+d_v) + n_h·d_v·d` | 2·params (train); absorbed decode adds `2·n_h·d_n·d_c + 2·n_h·d_c·d_v` | `2·n_h·(d_c+d_r)·t + 2·n_h·d_c·t` | `(d_c + d_r)·b` (576·b in DeepSeek) | ≈ **1.9·n_h** (~240 at n_h = 128) | Train/prefill in MHA form (192-dim QK); compute-heavy | ≥ MHA in DS-V2 ablation | d_c, d_r, d_cq, d_n, d_v, n_h |
| **MFA** (Step-3) | low-rank Q `d·r_q + r_q·n_h·d_h`, single KV head `2·d·d_h`, O | 2·params | `4·n_h·d_h·t` | `2·d_h·b` (d_h = 256) | ≈ n_h | like MQA | Better than MQA via larger head + low-rank Q | n_h, d_h, r_q |
| **CLA / KV sharing** (Hunyuan, Gemma 3n, YOCO) | K,V projections only in "producer" layers | — | unchanged | ÷ sharing factor | × factor (reuse) | — | Small loss at factor 2 | share factor, which layers |
| **SWA / local** | same as base | same | `4·n_h·d_h·min(t,W)` | stored ≤ W tokens: `2·n_kv·d_h·b·min(t,W)/t` amortized | same AI, bounded bytes | `O(T·W)` | Pure SWA fails retrieval. 3:1–5:1 local:global ≈ lossless (Gemma 3, OLMo 3). Tiny windows (128) need sinks (gpt-oss, MiMo-V2) | W, ratio, placement |
| **Chunked local** (Llama 4) | same | same | `4·n_h·d_h·(t mod C)` | ≤ C | same | block-diagonal | Used with NoPE global layers | chunk C |
| **Attention sinks** (learned logit) | `n_h` | ~0 | ~0 | 0 | — | — | Stabilizes SWA/streaming [StreamingLLM 2309.17453, gpt-oss] | per-head bias |
| **Gated attention** (output gate) | `+ d·n_h·d_h` (elementwise) or `+ d·n_h` (headwise) | +2·d·n_h·d_h | 0 | 0 | — | — | ~−0.2 PPL, no sink, higher LR [2505.06708] | gate type, activation |
| **Logit softcap** | 0 | `~3·n_h·t` (tanh) | — | — | — | Hurts fused-kernel support | Gemma 2 only; replaced by QK-norm | cap c |
| **Differential attention** [2410.05258] | 2 Q/K sets | ~2× QK | `2×` QK part | 2× K | — | — | Less noise / hallucination in paper; rarely adopted | λ init |

### 4.2 Sparse / compressed attention

| Op | Selection mechanism | Decode reads per token per layer | Notes |
|---|---|---|---|
| **NSA** [2502.11089] | compressed (l = 32, s = 16) + top-n = 16 blocks of 64 + SWA 512, gated | `t/16` compressed + 1024 selected + 512 window tokens (× GQA group KV) | Trainable from scratch; GQA-group-shared selection |
| **DSA** (V3.2) | lightning indexer H_I = 64, d_I = 128, FP8 → top-k = 2048 tokens | `t·d_I·1B` (indexer keys) + `2048·576·b` | Indexer is still O(t) but tiny. Added via CPT |
| **CSA / HCA** (V4) | 4× compressed + FP4 indexer top-k + SWA; 128× compressed dense | `t/4` (sparse selected) or `t/128` (dense) + window | 1M context at ~10% of V3.2 KV |
| **MoBA** [2502.13189] | mean-pooled block keys, top-k blocks + current | `k·B` tokens | Parameter-free gate; switchable to full |
| **MSA** (MiniMax M3) | GQA + index branch, block-level top-k | blocks selected | Dense warm-up 40B tokens [secondary] |
| **IndexShare / IndexCache** (GLM-5.2, Hy4) | reuse top-k selection across layers | indexer cost ÷ share factor | [secondary] |

For a 3090 Ti, sparse attention only pays off when `t` is large enough that the KV read rivals the weight read. For a ~4B-active int4 model (~2 GB/token), that point is roughly when KV bytes/token ≈ 2 GB. At ~100 KB/token (GQA, d_h = 128, 8 KV heads, 36 layers in bf16: 2·8·128·2·36 = 147 KB), that happens at t ≈ 14k. Long-reasoning traces (32k+) cross it.

### 4.3 Linear attention / recurrent / SSM family (fixed-size state)

State is **constant in t**. Listed as bytes per layer. `b_s` = state precision (fp32 typical; MiniMax warns about low-precision state).

| Op | Recurrence | Params (typical) | Decode FLOPs / token | State bytes / layer | Prefill | Quality notes | Hyperparams |
|---|---|---|---|---|---|---|---|
| **RetNet** | `S = γS + vkᵀ`, γ fixed per head | ~`4d² + gate d²` | `~4·n_h·d_k·d_v` | `n_h·d_k·d_v·b_s` | chunkwise, matmul | Weak recall; data-independent decay | n_h, d_k, d_v, γ schedule |
| **GLA** | `S = diag(α_t)S + vkᵀ` | `+ low-rank gate` | `~4·n_h·d_k·d_v` | same | chunkwise (fla) | Better than RetNet; weaker than delta rules on recall | gate rank |
| **Lightning attn** (MiniMax) | linear attention with decay, intra/inter-block tiling | `~4d²` | `~4·n_h·d_k·d_v` | same | tiled, fast | 7:1 hybrid ok at small scale, multi-hop deficit at scale (M2 blog) | block size, decay |
| **DeltaNet** | `S = S(I−βkkᵀ) + βvkᵀ` | `~4d² + d·n_h` | `~6·n_h·d_k·d_v` | same | WY/UT-transform chunk | Strong recall, no forgetting | n_h, d_k, conv |
| **Gated DeltaNet** | `S = αS(I−βkkᵀ) + βvkᵀ` (scalar α) | Qwen3-Next: `d(2n_k d_k + 2n_v d_v + 2n_v) + conv + n_v d_v d` | `~6·n_v·d_k·d_v` | `n_v·d_k·d_v·b_s` (Qwen3-Next: 32·128·128·4 = 2 MB) | chunked, tensor cores | Best pure linear at 340M–1.3B [2507.06457]; workhorse of 2025–26 hybrids | n_k, n_v, d_k, d_v, conv K, output gate/norm |
| **KDA** (Kimi) | GDN with channel-wise α ∈ R^{d_k} | GDN + low-rank α projection | `~6·n_h·d_k·d_v` | `n_h·d_k·d_v·b_s` | specialized DPLR chunk kernel (~2× faster than general DPLR) | > GDN in Kimi ablations | same + gate rank |
| **RWKV-7** | generalized delta rule, vector decay w, in-context lr a | time-mix ~`4d²` + LoRAs; channel-mix `2·d·4d` (ReLU²) | `~6·d·64` | `(d/64)·64·64·b_s = 64·d·b_s` + token-shift `2d` | chunked | Competitive at ≤ 3B; expressive (beyond TC⁰) | head size 64, LoRA ranks |
| **Mamba-1** | selective diagonal SSM | `≈ 3·e·d² + e·d(r + 2N) + r·e·d` (e = 2) | `~ 2·e·d·(3N) + conv` | `e·d·N·b_s + e·d·(K−1)·b` | parallel scan (no tensor cores) | Weak recall; superseded by Mamba-2 | e, N = 16, K = 4, dt_rank |
| **Mamba-2 (SSD)** | scalar-decay per head, `h = a_t h + B_t x_tᵀ` | `d·(2e·d + 2G·N + H) + conv + e·d·d` | `~ 6·e·d·N` | `e·d·N·b_s + (e·d + 2GN)(K−1)·b` (e.g. d = 4096, N = 128: 4 MB fp32) | chunked matmul (SSD) | Nemotron-H/3, Falcon-H1, Jamba-style hybrids | e, N, P (head dim), G, K |
| **RG-LRU** (Griffin) | real diagonal gated recurrence | `~ 3·d·d_rnn + 2·d_rnn² /blocks` | `~ 10·d_rnn` | `d_rnn·b_s + conv` | scan | 2:1 with local MQA; competitive with Llama-2 at fewer tokens | d_rnn, conv K |
| **JetBlock** | GDN + dynamic (input-generated) conv on V; no static Q/K conv | GDN + kernel generator | ≈ GDN | ≈ GDN | ≈ GDN | > Mamba2/GDN at same data in PostNAS [2508.15884] | kernel size, heads, dims |
| **Short conv / LIV** (LFM2, Canon) | depthwise causal conv, double-gated `B ⊙ conv(C ⊙ x)` | `3·d² + d·K` (gated) or `d·K` (bare) | `6d² + 2dK` | `d·(K−1)·b` (tiny) | conv, trivially parallel | Strong cheap local mixer; Canon layers boost reasoning [2512.17351] | K (3–4), gating |
| **GMU** (SambaY) | gated memory readout reusing a previous layer's memory | `~2·d·d_m` | `~4d·d_m` | 0 (reuses) | — | ~10× decode throughput on long generations | which layer to share |

Arithmetic intensity of recurrent decode: the state (several MB/layer) must be read and written each token at batch 1. AI ≈ `6·d_k·d_v / (2·d_k·d_v·b_s)` ≈ 0.75 FLOP/B, which is bandwidth-bound like a GEMV, but its cost is **independent of t**. For Tailord, state bytes per layer should be compared with `KV_bytes_per_token × t_typical`. For example, a GDN layer's 2 MB fp32 state equals a GQA layer (8 KV heads × 128 × bf16 = 4 KB/token) at t ≈ 512 tokens. Below that context length, full attention is *cheaper* to read than the recurrent state. Batch amortizes nothing for state (it is per-sequence), unlike weights.

### 4.4 Channel mixers (FFN / MoE)

| Op | Params | FLOPs/token | Decode bytes at B = 1 | Notes |
|---|---|---|---|---|
| **MLP (GELU/ReLU)** | `2·d·f` | `4·d·f` | `2·d·f·b_w` | f = 4d classic |
| **SwiGLU / GeGLU** | `3·d·f` | `6·d·f` | `3·d·f·b_w` | f ≈ 8/3·d to 4d (iso-param); consistently better than ReLU/GELU [2002.05202]. gpt-oss adds clamp. |
| **ReLU² (RWKV, Primer)** | `2·d·f` | `4·d·f` | — | Activation sparsity exploitable |
| **MoE (top-k)** | `E·3·d·f_e + d·E` | `6·d·k·f_e + 2·d·E` | `k·3·d·f_e·b_w` at B = 1; union of experts grows with batch | Quality tracks total params with diminishing returns; fine-grained (small f_e, large E, k) better [2402.07871; DeepSeekMoE; K2 sparsity law; Ling EL ~7×] |
| **Shared expert(s)** | `s·3·d·f_s` | `6·d·s·f_s` | always read | Stabilizes routing; Qwen3 dropped it, Qwen3-Next/K2/V3/Ling kept it |
| **Routing variants** | softmax vs sigmoid gating; aux-loss vs aux-free bias; group-limited (n_group/topk_group) | — | — | Sigmoid + bias balancing is the 2025–26 default |
| **Zero-computation experts** (LongCat) | 0 | 0 for those slots | — | Adaptive compute per token |
| **ScMoE** (LongCat) | same | same | — | Systems overlap, no FLOP change |
| **LatentMoE** (Nemotron 3 Super/Ultra) | `d·ℓ + E·3·ℓ·f_e + ℓ·d` | `2dℓ·2 + 6ℓ·k·f_e` | reduced by ℓ/d | More/finer experts at the same bytes |
| **Dense-first layers** | — | — | — | DeepSeek/K2/GLM use 1–3 dense layers before MoE |
| **Mixture-of-Depths** [2404.02258] | router `d` | ~capacity fraction | — | Token-skipping; rarely in production |
| **MatFormer** nested FFN | — | elastic | elastic | Gemma 3n; free size ladder |
| **Memory layers / UltraMem** | huge table | small | sparse lookup | Params without bandwidth; table in VRAM or host |

**Single-GPU MoE trade-off (3090 Ti):** at batch 1, bandwidth cost ∝ **active** params, while VRAM cost ∝ **total** params + KV. With 24 GB and int4 weights (~0.55 B/param including scales), total ≈ 30–36B is the ceiling (e.g. 30B-A3B class). Decode then reads ~1.7 GB/token for 3B active, giving an upper bound of ~400–500 tok/s before KV, attention, and kernel overheads. Expert-offload to host RAM over PCIe 4.0 (~25 GB/s) is ~40× slower than VRAM, so experts must be resident or predicted.

### 4.5 Norms, residuals, positions, embeddings, heads

| Op | Params | FLOPs | Notes / quality evidence |
|---|---|---|---|
| **LayerNorm / RMSNorm** | `2d` / `d` | ~`5d` / ~`4d` | RMSNorm ≈ LN quality, cheaper. Memory-bound elementwise, so fuse. Zero-centered + weight-decayed (Qwen3-Next), Gemma's (1+w) |
| **Pre-norm** | — | — | Default since GPT-2 |
| **Sandwich / pre+post** (Gemma 2/3) | +`d` per sublayer | ~`4d` | Stability |
| **Reordered (output) norm** (OLMo 2) | `d` per sublayer | ~`4d` | Removes loss spikes |
| **QK-norm** | `2·d_h` (per head shared) | ~`4·(n_h+n_kv)·d_h` | Stabilizes logits; replaced softcap (Gemma 3), standard in Qwen3, OLMo 2, GLM-4.5, Ling. MuonClip is an alternative |
| **NormHead** (Baichuan 2) | 0 | `2V·d` normalization | Stable logits |
| **z-loss** | — | — | Training-only (PaLM, OLMo 2) |
| **Hyper-connections / mHC** | `n` streams, small mixing matrices | `~n²·d` | n× residual activation memory; DeepSeek V4 |
| **AttnRes** (Kimi) | `~d` per block query | `~L_b·d` | Depth-wise attention over block outputs |
| **Value residual / layer skip** | — | — | Research ops |
| **RoPE** | 0 | `~3·(n_h+n_kv)·d_r` | θ scaling for length; YaRN/NTK/LongRoPE extensions [2309.00071] |
| **Partial RoPE** | 0 | fraction | Qwen3-Next/3.5 25%, GLM, Ling, Phi-2. Frees dims for content matching |
| **Decoupled RoPE** (MLA) | `d·d_r`, `d_cq·n_h·d_r` | — | Needed because RoPE breaks absorption |
| **p-RoPE** (Gemma 4) | 0 | — | Pruned low frequencies on global layers [secondary] |
| **iRoPE / NoPE layers** | 0 | 0 | Llama 4 (1/4 NoPE), SmolLM3 (1/4 NoPE), Kimi Linear MLA (all NoPE; KDA provides position), Jamba (no PE). Improves length generalization [2305.19466] |
| **mRoPE** | 0 | — | Multimodal 3D positions (Qwen-VL / 3.5) |
| **ALiBi** | 0 | `n_h·t` | Legacy (BLOOM, Baichuan 13B) |
| **Embedding (input)** | `V·d` | lookup (0 FLOPs) | Read only 1 row per token, so **input vocab is ~free at decode** (Over-tokenized, PLE) |
| **LM head** | `V·d` (0 if tied) | `2·V·d` | **Full read every token.** For Qwen3.5-0.8B-class (V = 248k, d = 1024) that is 254M params, comparable to the whole trunk. Tie or shrink V for small models; can be quantized |
| **Tied embeddings** | saves `V·d` | — | Standard ≤ 3–4B (Gemma, SmolLM, Llama 3.2 1B/3B, Qwen ≤ 4B) |
| **Embedding scaling** | 0 | — | Gemma √d, μP multipliers (Falcon-H1) |
| **MTP head (DeepSeek-style)** | `2d·d (proj) + 1 block + norms` (shares emb/head) | 1 extra block/token at train | Inference: speculative decoding. DS-V3 85–90% acceptance (1.8×); MiMo-V2 3 layers, 3.6 accepted, 2.6×; Qwen3-Next/3.5, GLM-4.5, Ling, Nemotron 3 |
| **Medusa/EAGLE heads** | small | — | Post-hoc alternatives to MTP |
| **Meta tokens** (Hymba) | `M·d` (M = 128) | prefill +M | Learned prefix; acts as sink/memory |

---

## 5. Speed/quality ablations useful for an expressivity model

The list is ordered roughly by usefulness for Tailord. Each entry gives what was varied and what was learned.

1. **Jet-Nemotron / PostNAS** [arXiv:2508.15884]
   - **Varied**: full-attention layer placement, choice of linear block (RWKV7, RetNet, Mamba2, GLA, DeltaNet, GDN), JetBlock design, and K/V dims & heads under a **fixed KV-cache budget**, measured on H100.
   - **Findings**:
     - Placement is task-specific: retrieval and MMLU want *different* layers. Searching "once-for-all" with a frozen-MLP supernet is cheap.
     - GDN was the best linear block. Dynamic convs (JetBlock) beat Mamba2/GDN.
     - **KV-cache size is the dominant determinant of long-context throughput; parameter count matters little**, so spend parameters to buy accuracy at constant cache.
   - **Data**: 2B = 47× decode at 64k vs Qwen3-1.7B, with higher MMLU-Pro. Code at github.com/NVlabs/Jet-Nemotron.
   - **Tailord mapping**: this is literally the search we want, with the H100 swapped for a 3090 Ti.
2. **Kimi Linear** [arXiv:2510.26692]: identical-recipe comparisons of MLA vs GDN-hybrid vs KDA-hybrid on 1.4T tokens. Ratio sweep (3:1 best; 7:1 and 15:1 degrade), output-gate and conv ablations, and TPOT/prefill vs context to 1M.
3. **Systematic hybrid study** [arXiv:2507.06457]: 6 linear mixers × ratios 24:1–3:1 at 340M/1.3B.
   - Standalone linear rank does **not** predict hybrid rank.
   - LM metrics are flat across ratios, but **RULER recall rises monotonically with attention fraction**.
   - 3:1–6:1 matches Transformer recall with 4–7× less KV.
   - Gating + controlled forgetting are what matter.
4. **Falcon-H1** [arXiv:2507.22448]: sweeps of SSM/attention/MLP channel allocation and block arrangement (parallel vs sequential) at 300M–1.5B proxies, giving 2:1:5. Also μP multipliers and data sweeps. Rich table data on loss vs throughput.
5. **NVIDIA Mamba-2-Hybrid study** [arXiv:2406.07887]: 8B pure Mamba/Mamba-2/hybrid/Transformer on the same 3.5T data. **~7% attention** suffices for parity or better. Recall failures in pure SSMs are quantified.
6. **Qwen gated attention** [arXiv:2505.06708]: 30 variants (gate placement, granularity, activation) on 1.7B dense / 15B MoE at 3.5T tokens. Clean PPL/MMLU deltas, plus long-context extrapolation.
7. **Qwen3-Next blog**: hybrid ratio choice (3:1), gated attention, partial RoPE, ultra-sparse MoE. Training cost (<10% of Qwen3-32B) and >10× throughput beyond 32k context. Fewer controlled ablations are published.
8. **Olmo Hybrid** [allenai.org/blog/olmohybrid]: a controlled 7B comparison against Olmo 3 on matched data and throughput.
   - **2× data efficiency on MMLU** (49% fewer tokens to parity) and 35% fewer tokens on Common Crawl.
   - RULER: trails at 4k, wins from 8k, **85.0 vs 70.9 at 64k**.
   - Scaling fits predict the token-saving factor grows from 1.3× (1B) to 1.9× (70B), though the CIs are wide.
9. **Gemma 3 report** [arXiv:2503.19786]: local:global ratio and window size vs PPL and KV memory. Nearly flat PPL from 1:1 to 7:1 and windows down to 1024. Its KV-memory-vs-context plots are a cheap prior for SWA ratios.
10. **LFM2** (Liquid AI): hardware-in-the-loop NAS on CPUs and NPUs measuring quality, latency, and memory. Conclusion: short convs + few GQA layers. A methodological template for Tailord (on-device benchmarks inside the loop).
11. **MiniMax M2 blog** (negative result): small-scale parity of a linear hybrid does **not** transfer to multi-hop reasoning at scale. SWA retrofits fail because retrieval/induction heads are formed early. Precision sensitivity of linear state. *Implication: the Tailord expressivity model must include long-context multi-hop/retrieval probes, not just PPL or MMLU, and should prefer training hybrids from scratch over CPT conversion. Jet-Nemotron's PostNAS is the counter-example that works at 2B–4B with targeted placement search.*
12. **DeepSeek-V2** (MLA vs MHA/GQA/MQA), **GQA paper** (group count vs quality), **Hymba** (parallel vs sequential, meta tokens, KV sharing), **SmolLM3** (NoPE 1/4), **GLM-4.5** (head count vs reasoning), **Kimi K2** (sparsity law, head count 64 vs 128 for inference), **Ling 2.0** (efficiency leverage vs sparsity/granularity), **MoE granularity scaling laws** [arXiv:2402.07871].
13. **Physics of Language Models 4.1: Canon layers** [arXiv:2512.17351]: synthetic-task-controlled evidence that cheap short causal convolutions ("Canon layers") inserted at several points substantially raise reasoning depth/breadth for Transformers *and* linear models. NoPE + Canon ≈ RoPE. This is a clean expressivity probe methodology.
14. **Zoology / Based** [2312.04927, 2402.18668]: the MQAR recall-vs-state-size frontier. A direct analytic handle for a fixed-state mixer's recall capacity.

### 5.1 Suggested feature set for the Tailord expressivity model

Derived from the above:
- Per-layer mixer type and its **effective memory**: KV tokens visible × d_kv, or recurrent state size `n·d_k·d_v`.
- Fraction and **placement** of global-attention layers (early/middle/late; Jet-Nemotron and the RULER sensitivity).
- Gating present (output gate, decay gate granularity: none / scalar / channel-wise).
- Delta rule vs additive update; short conv presence and kernel size.
- Positional scheme per layer (RoPE fraction, θ, NoPE).
- FFN total params, active params, granularity (E, k, f_e), shared experts.
- Depth vs width; head count and head dim.
- Training tokens (data efficiency differs by architecture, e.g. Olmo Hybrid's 1.3–1.9× token savings).
- Evaluation targets should be split into **(i) LM/knowledge** (tracks params/tokens), **(ii) in-context recall/retrieval** (tracks attention fraction and state size), and **(iii) multi-hop reasoning at long context** (the MiniMax failure mode).

---

## 6. Architecture timeline cheat-sheet

| Date | Model | Mixer | FFN | Notable |
|---|---|---|---|---|
| 2017-06 | Transformer | MHA | ReLU | post-LN |
| 2019-02 | GPT-2 | MHA | GELU | pre-LN, learned PE |
| 2020-05 | GPT-3 | MHA + local sparse | GELU | 175B |
| 2022-04 | PaLM | MQA | SwiGLU | parallel block, RoPE |
| 2023-02 | LLaMA | MHA | SwiGLU | RMSNorm, RoPE |
| 2023-07 | Llama 2 / RetNet | GQA / retention | SwiGLU | |
| 2023-09 | Mistral 7B | GQA + SWA 4k | SwiGLU | |
| 2023-12 | Mamba / Mixtral | SSM / GQA | — / MoE 8×top-2 | |
| 2024-02 | Gemma / Griffin | MQA / RG-LRU + local | GeGLU | |
| 2024-03 | Jamba | 1:7 attn:Mamba | MoE | no PE |
| 2024-05 | DeepSeek-V2 / Mamba-2 | MLA / SSD | DeepSeekMoE | |
| 2024-07 | Gemma 2 / Llama 3.1 | 1:1 local/global, softcap | | sandwich norm |
| 2024-11 | Hunyuan-Large / Hymba | GQA+CLA / parallel heads | MoE top-1+shared | |
| 2024-12 | DeepSeek-V3 / Gated DeltaNet | MLA | 256E top-8 +1 | aux-free, MTP, FP8 |
| 2025-01 | MiniMax-01 / R1 / OLMo 2 | 7:1 lightning | MoE | reordered norm, QK-norm |
| 2025-02 | NSA / MoBA | sparse | | |
| 2025-03 | Gemma 3 / RWKV-7 | 5:1 local/global, QK-norm | | |
| 2025-04 | Llama 4 / Qwen3 / Nemotron-H | iRoPE chunked+NoPE / GQA+QK-norm / Mamba2 hybrid | MoE | |
| 2025-05 | Hunyuan-TurboS | Mamba2+attn | MoE | |
| 2025-06 | MiniMax-M1 / ERNIE 4.5 | 7:1 lightning / GQA | MoE / hetero-MoE | |
| 2025-07 | Kimi K2 / GLM-4.5 / Step-3 / Falcon-H1 / LFM2 / SmolLM3 | MLA 64h / GQA 96h / MFA / parallel SSM / short conv / NoPE 1/4 | MoE | |
| 2025-08 | gpt-oss / Jet-Nemotron / Seed-OSS | 1:1 SWA-128 + sinks / JetBlock / GQA | MoE top-4 MXFP4 | |
| 2025-09 | Qwen3-Next / DS-V3.2-Exp / LongCat-Flash | 3:1 GDN + gated attn / DSA / MLA | 512E top-10 / zero-experts | |
| 2025-10 | Kimi Linear / MiniMax-M2 / Ling 2.0 | 3:1 KDA+MLA / full GQA / GQA | MoE 1/32 | |
| 2025-12 | Nemotron 3 / MiMo-V2-Flash / DS-V3.2 | Mamba2 hybrid / 5:1 SWA-128 / DSA | LatentMoE / MoE + 3-MTP | |
| 2026-02 | Qwen3.5 | 3:1 GDN, all sizes | dense & MoE | 248k vocab |
| 2026-03 | AttnRes / Olmo Hybrid | depth attention / 3:1 GDN | | |
| 2026-04 | DeepSeek-V4 / Gemma 4 | CSA+HCA+SWA, mHC / 5:1 SWA, K=V global, p-RoPE | MoE FP4 | |
| 2026-06 | MiniMax-M3 [sec.] | MSA block-sparse | MoE | |
| 2026 H2 | GLM-5.x (MLA+DSA, IndexShare), Hy4 (Gated DSA) [sec.], Kimi K3 (KDA+AttnRes) [sec.], Meta Muse Spark Open [sec.], Nemotron 3.5 [sec.] | | | |

---

## 7. Implications for the 3090 Ti search space (first pass)

1. **Decode cost model.**

   `t_token ≈ [Σ_layers (W_active_bytes + cache_read_bytes(t) + state_rw_bytes) + LM_head_bytes] / (η·1008 GB/s) + launch/sync overhead`

   - η ≈ 0.7–0.85 for good GEMV kernels.
   - Per-kernel launch overhead (~3–5 µs each) is not negligible for small models with many layers. Use CUDA graphs and fuse norms, rotaries, and gates.
   - Compute only matters for prefill and for speculative verification batches.
2. **Precision.** Ampere has no FP8/FP4 tensor cores. Weight-only int4/int8 (dequant in the GEMV) is the sweet spot. FP8 KV is *storage-only* (dequant to fp16). Recurrent states should stay fp32 or bf16 (MiniMax precision warning).
3. **Mixers worth including:**
   - GQA / MQA / MLA with tunable `n_kv` and `d_h`
   - SWA with tunable W and ratio, plus sinks
   - Gated DeltaNet / KDA (fla kernels support Ampere)
   - Mamba-2
   - Short conv / LIV
   - Optional DSA-style indexer for very long reasoning traces
   - Output gate and partial RoPE / NoPE as cheap expressivity knobs
4. **FFN**: SwiGLU dense vs fine-grained MoE (E, k, f_e, shared), constrained by 24 GB total. MTP head (1–3 layers) for speculative decoding: ~1.8–2.6× effective tok/s in reported systems.
5. **Small-model levers**: tied embeddings, smaller vocab or a factorized LM head, deep-thin, block weight sharing (MobileLLM), and Canon/short convs.

---

## References

Primary and near-primary sources. "sec." marks secondary sources used where primaries were not accessible.

- Vaswani et al., *Attention Is All You Need*, arXiv:1706.03762
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), OpenAI 2019
- Brown et al., *GPT-3*, arXiv:2005.14165
- Shazeer, *Fast Transformer Decoding (MQA)*, arXiv:1911.02150
- Chowdhery et al., *PaLM*, arXiv:2204.02311
- Shazeer, *GLU Variants Improve Transformer*, arXiv:2002.05202
- Zhang & Sennrich, *RMSNorm*, arXiv:1910.07467
- Su et al., *RoFormer (RoPE)*, arXiv:2104.09864
- Kazemnejad et al., *NoPE length generalization*, arXiv:2305.19466
- Peng et al., *YaRN*, arXiv:2309.00071
- Ainslie et al., *GQA*, arXiv:2305.13245
- Touvron et al., *LLaMA* arXiv:2302.13971; *Llama 2* arXiv:2307.09288; Llama Team, *Llama 3* arXiv:2407.21783; Meta, *Llama 4* blog (ai.meta.com/blog/llama-4-multimodal-intelligence)
- Jiang et al., *Mistral 7B* arXiv:2310.06825; *Mixtral* arXiv:2401.04088
- Gemma Team, *Gemma* arXiv:2403.08295; *Gemma 2* arXiv:2408.00118; *Gemma 3* arXiv:2503.19786; Gemma 4 (sec.): newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4, aman.ai/primers/ai/gemma-4
- Abdin et al., *Phi-3* arXiv:2404.14219; *Phi-4* arXiv:2412.08905; *Phi-4-mini* arXiv:2503.01743; *SambaY / Phi-4-mini-flash* arXiv:2507.06607
- OLMo Team, *2 OLMo 2 Furious* arXiv:2501.00656; Ai2, *Olmo Hybrid* allenai.org/blog/olmohybrid
- Hugging Face, *SmolLM3* blog huggingface.co/blog/smollm3
- Liu et al., *MobileLLM* arXiv:2402.14905
- OpenAI, *gpt-oss-120b & gpt-oss-20b model card* arXiv:2508.10925; huggingface.co/openai/gpt-oss-20b (config)
- Xiao et al., *StreamingLLM (attention sinks)* arXiv:2309.17453
- Sun et al., *RetNet* arXiv:2307.08621
- Yang et al., *GLA* arXiv:2312.06635; *DeltaNet (parallelizing)* arXiv:2406.06484; *Gated DeltaNet* arXiv:2412.06464
- Gu & Dao, *Mamba* arXiv:2312.00752; Dao & Gu, *Mamba-2* arXiv:2405.21060
- Waleffe et al., *An Empirical Study of Mamba-based Language Models* arXiv:2406.07887
- Peng et al., *RWKV-7 Goose* arXiv:2503.14456
- Qin et al., *Lightning Attention-2* arXiv:2401.04658
- De et al., *Griffin* arXiv:2402.19427; Botev et al., *RecurrentGemma* arXiv:2404.07839
- Arora et al., *Zoology* arXiv:2312.04927; *Based* arXiv:2402.18668
- Lieber et al., *Jamba* arXiv:2403.19887
- Glorioso et al., *Zamba* arXiv:2405.16712
- Dong et al., *Hymba* arXiv:2411.13676
- NVIDIA, *Nemotron-H* arXiv:2504.03624; *Nemotron Nano 2* arXiv:2508.14444; *Nemotron 3* arXiv:2512.20856; *Nemotron 3 Nano* arXiv:2512.20848
- TII, *Falcon-H1* arXiv:2507.22448
- Liquid AI, LFM2: huggingface.co/LiquidAI/LFM2-1.2B (config); sec.: lilting.ch/en/articles/lfm-hybrid-architecture
- Gu et al., *Jet-Nemotron* arXiv:2508.15884; github.com/NVlabs/Jet-Nemotron
- Chou et al. (sec. summary), *A Systematic Analysis of Hybrid Linear Attention* arXiv:2507.06457
- Allen-Zhu, *Physics of Language Models Part 4.1: Canon Layers* arXiv:2512.17351
- DeepSeek-AI, *DeepSeekMoE* arXiv:2401.06066; *DeepSeek-V2* arXiv:2405.04434; *DeepSeek-V3* arXiv:2412.19437; *DeepSeek-R1* arXiv:2501.12948; *NSA* arXiv:2502.11089; *DeepSeek-V3.2-Exp* github.com/deepseek-ai/DeepSeek-V3.2-Exp + HF config; *DeepSeek-V4* huggingface.co/deepseek-ai/DeepSeek-V4-Pro (DeepSeek_V4.pdf), huggingface.co/blog/deepseekv4
- Wang et al., *Auxiliary-Loss-Free Load Balancing* arXiv:2408.15664
- Gloeckle et al., *Multi-token prediction* arXiv:2404.19737
- Zhu et al. (ByteDance), *Hyper-Connections* arXiv:2409.19606; DeepSeek, *mHC: Manifold-Constrained Hyper-Connections* (Dec 2025/Jan 2026)
- Qwen Team, *Qwen2.5* arXiv:2412.15115; *Qwen3* arXiv:2505.09388; Qiu et al., *Gated Attention for LLMs* arXiv:2505.06708; Qwen3-Next blog (qwen.ai) + huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct (config); huggingface.co/Qwen/Qwen3.5-9B (config)
- Kimi Team, *Kimi K2* arXiv:2507.20534; *Kimi Linear* arXiv:2510.26692 + huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct (config); Lu et al., *MoBA* arXiv:2502.13189; Liu et al., *Muon is Scalable (Moonlight)* arXiv:2502.16982; *Attention Residuals* arXiv:2603.15031
- MiniMax, *MiniMax-01* arXiv:2501.08313; *MiniMax-M1* arXiv:2506.13585; *Why Did M2 End Up as a Full Attention Model?* huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model; M3 (sec.): arxiviq.substack.com/p/minimax-sparse-attention, rits.shanghai.nyu.edu/ai/minimax-m3-frontier-coding-1m-context-and-sparse-attention
- GLM Team, *GLM-4.5* arXiv:2508.06471; GLM-5 (sec.): docs.nvidia.com/nemo/automodel/latest/model-coverage/llm/thudm/glm5-moe-dsa.html
- Tencent, *Hunyuan-Large* arXiv:2411.02265; *Hunyuan-TurboS* arXiv:2505.15431; Brandon et al., *Cross-Layer Attention* arXiv:2405.12981; Hy4 (sec.): intuitionlabs.ai/pdfs/tencent-hy4-preview-analysis.pdf
- Baidu, *ERNIE 4.5 Technical Report* (github.com/PaddlePaddle/ERNIE)
- StepFun, *Step-3 is Large yet Affordable* arXiv:2507.19427
- Baichuan, *Baichuan 2* arXiv:2309.10305; *Baichuan-M1* arXiv:2502.12671
- InternLM, *InternLM2* arXiv:2403.17297; 01.AI, *Yi* arXiv:2403.04652
- Xiaomi, *MiMo* arXiv:2505.07608; *MiMo-V2-Flash* arXiv:2601.02780
- Meituan, *LongCat-Flash* arXiv:2509.01322; lmsys.org/blog/2025-09-01-sglang-longcat-flash
- inclusionAI (Ant), *Ling 2.0* tech report & HF inclusionAI/Ling-*, Ring-*-linear-2.0
- ByteDance Seed, *Seed-OSS-36B* github.com/ByteDance-Seed/seed-oss
- Krajewski et al., *Scaling Laws for Fine-Grained MoE* arXiv:2402.07871
- Raposo et al., *Mixture-of-Depths* arXiv:2404.02258
- Ye et al., *Differential Transformer* arXiv:2410.05258
- Sun et al., *YOCO* arXiv:2405.05254
- Devvrit et al., *MatFormer* arXiv:2310.07707
- Secondary aggregators used for late-2026 items: latent.space (DeepSeek V4), magazine.sebastianraschka.com ("Beyond Standard LLMs"), pasqualepillitteri.it (Oct 2026 open-weight roundup), kaitchup.substack.com (Kimi Linear critique)
