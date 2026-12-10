# arXiv sweep: efficient-LLM components from Chinese universities and labs (2025-01 to 2026-10)

Generated 2026-10-28 for Tailord (target: RTX 3090 Ti, 24 GB, sm_86, ~1008 GB/s, no FP8).
Companion file: `arxiv_sweep_ops.yaml` (operator records in the `02_op_catalog.yaml` notation).

## Method and caveats

- Sweep by keyword (WebSearch, abstract pages and secondary indexes) over the families listed in the brief. Flagship model reports (DeepSeek, Qwen, Kimi, MiniMax, GLM) are covered by other agents. They appear here only when a component paper overlaps.
- **Verified = Y** means this session confirmed the arXiv ID, title, and the headline claims from the arXiv listing or abstract (via search results). **N** means the entry comes from prior knowledge and was not re-checked. Treat N numbers as approximate and check them before using them in a design decision.
- I could not open full PDFs for most papers. Numbers are the authors' own claims from abstracts or abstract-level summaries.
- Some papers in scope are not Chinese (MIT, NVIDIA, Google, NAVER, AMD). They are included as **[ref]** because the brief names them as keyword anchors (DeltaProduct, PaTH, log-linear, MesaNet, X-EcoMLA, Peri-LN). They do not count toward the CN total.
- A paper posted in late 2024 but published at a 2025 venue (ICLR/ICML 2025) is included and flagged "(2024 preprint)".

### Ranking keys

- **Scale (S):** A = trained at 7B+ parameters or 1T+ tokens, or shipped in a production model. B = 1-7B parameters or 100B+ tokens. C = under 1B, or training-free/inference-only with no pretraining evidence.
- **Decode relevance (D)** to batch-1, bandwidth-bound decode within 24 GB. H = directly reduces bytes read per generated token or raises tokens per weight pass. M = indirect (quality per parameter, stability, cheaper conversion). L = prefill-only or training-systems only.

## 1. Master table (108 entries: 96 CN or CN-co-authored, 12 [ref])

| # | Paper (short) | arXiv | Date | Affiliation | Family / component | Largest scale | Headline result (authors' claim) | Code | Ver | S | D |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Sparse attention (trainable or decode-time)** |||||||||||
| 1 | InfLLM-V2: Dense-Sparse Switchable Attention | 2509.24663 | 2025-09 | Tsinghua / OpenBMB | Trainable block-sparse attention, zero extra params, reuses dense KV | MiniCPM4/4.1 8B | 4x faster than dense; retains 98.1% (long-ctx) and 99.7% (CoT) of dense quality; ICLR'26 | Y | Y | A | H |
| 2 | MiniCPM4: Ultra-Efficient LLMs on End Devices | 2506.07900 | 2025-06 | OpenBMB / Tsinghua | InfLLM v2 + BitCPM ternary + spec decode (CPM.cu) | 0.5B, 8B; ~8T tokens (N) | Large long-context prefill/decode speedups vs Qwen3-8B on Jetson/4090 (paper: ~7x decode at 128K, N) | Y | Y | A | H |
| 3 | MiniCPM-SALA | 2602.11761 | 2026-02 | OpenBMB / Tsinghua | Hybrid: InfLLM-V2 sparse + Lightning linear, 1:3 ratio, layer-selection algorithm | 9B, continual-trained | ~75% lower training cost than from scratch | Y | Y | A | H |
| 4 | NSA (in catalog) | 2502.11089 | 2025-02 | DeepSeek + PKU | Compressed + selected + sliding branches | 27B MoE, 260B tok | Matches full attention; 11.6x decode at 64K | Y | Y(cat) | A | H |
| 5 | MoBA (in catalog) | 2502.13189 | 2025-02 | Moonshot / Tsinghua | Block MoE-style attention | Kimi production | ~6.5x at 1M prefill | Y | N | A | M |
| 6 | SeerAttention-R | 2506.08889 | 2025-06 | MSRA (+HKU, N) | Self-distilled AttnGate for decode, GQA-shared block selection | Qwen3 4-14B adapters, 0.4B tok distill | Near-lossless AIME with a 4K-token budget; up to 9x over FA3 at 90% sparsity (H100) | Y | Y | B | H |
| 7 | SeerAttention (2024 preprint) | 2410.13276 | 2024-10 | MSRA | Learnable block gate (prefill) | 8B post-train | 5.67x at 128K prefill (N) | Y | N | B | L |
| 8 | Twilight: hierarchical top-p sparsity | 2502.02770 | 2025-02 | Tsinghua + MIT | Adaptive top-p budget on top of any sparse attention (inference) | 8B models | Prunes up to 98% of tokens; 15.4x attention kernel, 3.9x end-to-end per token; NeurIPS'25 | Y | Y | C | H |
| 9 | Rectified Sparse Attention (ReSA) | 2506.04108 | 2025-06 | MSRA | Group block-sparse decode + periodic dense KV "rectification" | ~1.5-7B evals | Near-lossless; 2.42x end-to-end at 256K (INT4), 3.77x in ACL version | Y | Y | B | H |
| 10 | SpargeAttn | 2502.18137 | 2025-02 | Tsinghua (+Berkeley) | Training-free two-stage block filter on SageAttention kernels | Any model (LLM, video) | 2.5-5x faster than dense; 1.83x on Mochi (L40); ICML'25 | Y | Y | C | L |
| 11 | XAttention | 2503.16428 | 2025-03 | MIT + Tsinghua/SJTU co-authors | Antidiagonal block scoring (prefill) | Llama-3.1-8B, video | Up to 13.5x attention at 256K; ICML'25 | Y | Y | C | L |
| 12 | FlexPrefill | 2502.20766 | 2025-02 | ByteDance + PKU (N) | Per-head JS-divergence pattern choice + cumulative-mass block selection | 8-9B evals | ICLR'25; prefill-only speedups | Y | Y | C | L |
| 13 | Trainable Dynamic Mask Sparse Attention (DMA) | 2508.02124 | 2025-08 | SmallDoges (CN open-source group; affiliation N) | Value-derived content mask + position-aware skip; trainable | 1.7B | Beats MHA, SWA, MLA, NSA on perplexity under Chinchilla settings; flash-dmattn | Y | Y | B | M |
| 14 | AttentionPredictor | 2502.04077 | 2025-02 | USTC + Huawei Noah | Learned attention-score predictor for KV prefetch/eviction | 7-8B inference | 13x KV compression, 5.6x decode vs FA2 with offload | Y | Y | C | H |
| 15 | RetroInfer | 2505.02922 | 2025-05 | MSRA (N) | Vector-index (wave index) KV retrieval + GPU/CPU buffer | 8B inference | Up to 4.5x over full attention at GPU memory limit (N) | Y | N | C | H |
| 16 | RAMba / hierarchical sparse attention for Mamba | 2504.16795 | 2025-04 | Ant / HKU? (N) | Hardware-aligned hierarchical sparse attention (HSA) added to Mamba | ~0.4-1B (N) | 64M passkey from 4K pretraining (N) | Y | N | C | M |
| 17 | AnchorAttention | 2505.23520 | 2025-05 | CN (N) | Stripe-granular difference-aware sparse prefill | 8B inference | Beats FlexPrefill on recall/speed (N) | ? | N | C | L |
| 18 | PQCache (2024 preprint, SIGMOD'25) | 2407.12820 | 2024-07 | PKU | Product-quantized KV retrieval | 7-8B inference | ~4-6% gain over prior at 1/5 tokens (N) | Y | N | C | H |
| **Linear attention, delta rule, and state expansion** |||||||||||
| 19 | Comba | 2506.02475 | 2025-06 | SH AI Lab / HKUST-GZ / Griffith | Scalar-plus-low-rank (SPLR) transition with state and output feedback (bilinear RNN) | 1.3B | Beats GDN and RWKV-7 at 340M/1.3B; Triton chunk kernel faster than GDN; NeurIPS'25 | Y | Y | B | H |
| 20 | MoM: Mixture-of-Memories | 2502.13685 | 2025-02 | SH AI Lab, Tsinghua, Fudan, HKUST-GZ, CUHK | Routed multiple linear-RNN memories + shared memory | 1.3B / 100B tok (N) | Beats linear baselines, near-Transformer on recall tasks; ICLR'26 | Y | Y | B | H |
| 21 | SSE: Sparse State Expansion | 2507.16577 | 2025-07 | ByteDance Seed + CASIA + PolyU | Partitioned state with write-read gate and top-k partition selection | 2B hybrid (SSE-H) | 2B hybrid: AIME24 64.5, AIME25 50.2; ICLR'26 | Y | Y | B | H |
| 22 | NHA: Native Hybrid Attention | 2510.07019 | 2025-10 | Tsinghua, SH AI Lab, HKUST-GZ | Intra- and inter-layer hybrid: linear-RNN KV slots + SWA tokens under one softmax | ~1.3B (N) | Beats Transformer and hybrids on recall and commonsense; ACL'26 | Y | Y | B | H |
| 23 | Liger: Linearizing LLMs to gated recurrent | 2503.01496 | 2025-03 | SH AI Lab | Reuse key projection as gate; Liger Attention = SWA + GLA intra-layer | 1-8B conversions, 0.02B tok | Recovers 93% of Llama-3-8B with LoRA; ICML'25 | Y | Y | B | H |
| 24 | LASP-2 | 2502.07563 | 2025-02 | SH AI Lab | Sequence parallelism for linear and hybrid attention (AllGather) | Linear-Llama3, 2048K ctx | +15.2% over LASP, +36.6% over Ring Attention | Y | Y | B | L |
| 25 | Linear-MoE | 2503.05447 | 2025-03 | SH AI Lab (N) | Linear sequence modelling + MoE system and model zoo | A0.3B-2B MoE (N) | Training and inference framework | Y | N | B | M |
| 26 | Every Attention Matters (Ring-linear 2.0) | 2510.19338 | 2025-10 | Ant Ling team | Hybrid: Lightning-style linear attention + GQA, 1:4 (mini) and 1:7 (flash) | 104B total / 6.1B active | 1/10 inference cost vs a 32B dense model; 128K ctx | Y | Y | A | H |
| 27 | A Systematic Analysis of Hybrid Linear Attention | 2507.06457 | 2025-07 | UCSC + CN co-authors (mixed, N) | 72-model hybrid-ratio study | 1.3B / 100B tok | Recall improves sharply below 3:1 linear:full; recommends HGRN-2 or GDN at 3:1 to 6:1 | Y | Y | B | H |
| 28 | RWKV-7 "Goose" (in catalog) | 2503.14456 | 2025-03 | RWKV Foundation (CN-led) | Generalized delta rule, vector gate | 2.9B, 5.6T tok | SoTA 3B multilingual at fewer tokens (N) | Y | N | A | H |
| 29 | MiniMax-01 Lightning (in catalog; flagship) | 2501.08313 | 2025-01 | MiniMax | Lightning attention 7:1 hybrid | 456B / 45.9B active | 4M ctx | Y | N | A | H |
| 30 | Rodimus (2024 preprint, ICLR'25) | 2410.06577 | 2024-10 | Ant (N) | Data-dependent tempered selection (DDTS) linear RNN + SW-shared-key attention | 1.6B (N) | Beats Mamba-2 at 1.6B (N) | Y | N | B | H |
| 31 | Gated Slot Attention (2024, NeurIPS'24) | 2409.07146 | 2024-09 | Soochow + MIT + others | Two-pass GLA with softmax over m slots | 2.7B (N) | Strong recall and T2R | Y | Y | B | H |
| 32 | Kimi Linear / KDA (in catalog; flagship) | 2510.26692 | 2025-10 | Moonshot | Channel-wise gated delta | 48B / 3B active, 5.7T | Beats full MLA at 3:1 | Y | N | A | H |
| 33 | STILL (intra-layer hybrid linearization) | 2602.02180 | 2026-02 | affiliation unclear | Salient tokens via softmax, rest via linear; NP-Map | 7-8B conversion (N) | NeurIPS'26 poster | ? | Y | B | H |
| 34 | [ref] Gated DeltaNet-2 | 2605.22791 | 2026-05 | NVIDIA | Decoupled channel-wise erase and write gates | 1.3B / 100B tok | Beats Mamba-2, GDN, KDA, Mamba-3 | Y | Y | B | H |
| 35 | [ref] DeltaProduct | 2502.10297 | 2025-02 | Freiburg / ELLIS | n_h Householder steps per token | ~1.3B (N) | Better state tracking and length extrapolation | Y | N | B | H |
| 36 | [ref] PaTH attention | 2505.16381 | 2025-05 | MIT / IBM | Data-dependent Householder position encoding | 760M-1.3B (N) | Beats RoPE and FoX on state tracking | Y | N | B | M |
| 37 | [ref] Log-linear attention | 2506.04761 | 2025-06 | MIT et al. | Fenwick-tree multiscale states, O(log t) state | ~800M (N) | Improves Mamba-2 and GDN | Y | N | C | M |
| 38 | [ref] MesaNet | 2506.05233 | 2025-06 | Google / ETH | Optimal in-context regression layer (CG solver) | 1B (N) | Beats GDN on recall | ? | N | B | M |
| **KV compression and attention-head factorization** |||||||||||
| 39 | TransMLA | 2502.07864 | 2025-02 | PKU (+Xiaomi, Tencent) | GQA to MLA conversion; FreqFold RoPE; DeepSeek-compatible | LLaMA/Qwen/Mixtral 7-8B, ~6B tok | Matches original with ~6B tok; up to 10.6x vLLM speedup | Y | Y | A | H |
| 40 | MHA2MLA | 2502.14837 | 2025-02 | Fudan (+SH AI Lab) | Partial-RoPE pruning + joint SVD to MLA | 135M-7B, 0.3-1% of data | Llama2-7B: -92.19% KV, -1% LongBench; ACL'25 | Y | Y | A | H |
| 41 | [ref] X-EcoMLA | 2503.11132 | 2025-03 | AMD | Upcycle attention to MLA with distillation | 1-8B (N) | 6.4x compression, Llama-3.2-1B (N) | Y | N | B | H |
| 42 | TPA / T6: Tensor Product Attention | 2501.06425 | 2025-01 | Tsinghua IIIS + UCLA + SH Qi Zhi | Contextual low-rank tensor factorization of Q, K, V; RoPE-compatible | up to ~1.5B, 100B tok FineWeb-Edu (N) | Matches or beats MHA/GQA/MLA ppl with ~10x smaller KV; NeurIPS'25 | Y | Y | B | H |
| 43 | GTA: Grouped-head latenT Attention | 2506.17286 | 2025-06 | CASIA + UCL (N) | Shared attention map across head groups + nonlinear latent value decoder | ~1B (N) | -62.5% attention FLOPs vs GQA, -70% KV, ~2x end-to-end | ? | Y | B | H |
| 44 | Value Residual Learning (ResFormer / SVFormer) | 2410.17897 | 2024-10 (ACL'25) | Westlake Univ (+others, N) | Layer-1 value residual into all layers; SVFormer shares layer-1 V | 82M-468M (N) | ResFormer = Transformer with ~16% fewer params (N); SVFormer halves KV | Y | Y | C | M |
| 45 | MFA (in catalog) | 2412.19255 | 2024-12 | StepFun | Multi-matrix factorization attention | Step-3 (321B) | -93.7% KV vs MHA (N) | N | N | A | H |
| 46 | Step-3 AFD (attention-FFN disaggregation) | 2507.19427 | 2025-07 | StepFun | MFA + AFD system co-design | 321B / 38B active | Decode cost below DSv3 (N) | N | N | A | M |
| 47 | [ref] Hardware-Efficient Attention: GTA/GLA | 2505.21487 | 2025-05 | Princeton | Grouped-tied and grouped-latent attention | 1.5B (N) | Grouped-tied matches GQA at ~1/2 KV | Y | Y | B | H |
| 48 | Self-Indexing KVCache | 2603.14224 | 2026-03 | affiliation unclear | Compressed keys index which values to load at decode | inference | 5x KV memory, 2x end-to-end vs FA2 | ? | Y | C | H |
| **MoE routing and sparse-parameter layers** |||||||||||
| 49 | Pangu Pro MoE (MoGE) | 2505.21411 | 2025-05 | Huawei | Mixture of Grouped Experts: equal top-k per device group | 72B / 16B active, 13T tok, 4K Ascend | 1148 tok/s/card (1528 with spec); beats GLM-Z1-32B, Qwen3-32B | Y (openPangu) | Y | A | M |
| 50 | Pangu Ultra MoE | 2505.04519 | 2025-05 | Huawei | Simulation-driven MoE config on Ascend; DSSN + TinyInit | 718B / 39B active | Ascend training at scale | Y (V1.1) | Y | A | M |
| 51 | MoH: Mixture-of-Head Attention (2024 preprint) | 2410.11842 | 2024-10 (ICML'25) | PKU + Skywork + NUS | Heads as experts, per-token top-k heads + shared heads | LLaMA3-8B continue-tuned | Beats MHA using 50-90% of heads | Y | Y | A | L |
| 52 | ReMoE: ReLU routing (2024 preprint) | 2412.14711 | 2024-12 (ICLR'25) | Tsinghua | ReLU router + adaptive L1 sparsity, variable k | ~1B active, 30B tok (N) | Scales better with E than TopK | Y | Y | B | M |
| 53 | MoE++: zero-computation experts (2024 preprint) | 2410.07348 | 2024-10 (ICLR'25 oral) | PKU + Skywork | Zero, copy, and constant experts | 7B / 1T tok (N) | 1.1-2.1x expert throughput | Y | Y | A | M |
| 54 | AdaMoE: null experts (2024) | 2406.13233 | 2024-06 | CN (N) | Null experts in top-k, adaptive true-expert count | Mixtral-8x7B FT | -14.5% FLOPs, +1.7% ARC (N) | Y | Y | B | M |
| 55 | Autonomy-of-Experts (AoE) | 2501.13074 | 2025-01 | Tencent + RUC (N) | Router-free; experts self-select by activation norm via low-rank pre-compute | 700M-4B | Beats MoE at comparable efficiency; ICML'25 | Y | Y | B | L |
| 56 | Mixture of Lookup Experts (MoLE) | 2503.15798 | 2025-03 | PKU + Huawei Noah (N) | Experts on embedding output, converted to per-token-ID lookup tables after training | 160M-1B | Dense-like speed, MoE-like quality; offloadable LUT; ICML'25 | Y | Y | C | H |
| 57 | Mixture of Lookup Key-Value Experts | 2512.09723 | 2025-12 | CN (N) | Context-aware MoLE | small | WIP | ? | Y | C | H |
| 58 | UltraMemV2 | 2508.18756 | 2025-08 | ByteDance Seed | Memory layer in every block, PEER-style FFN values, product keys | 120B total / 2.5B active | Matches 8-expert MoE at equal compute and params with much lower memory access; ICLR'26 | ? | Y | A | H |
| 59 | UltraMem (2024 preprint, ICLR'25) | 2411.12364 | 2024-11 | ByteDance | Ultra-sparse memory layer | 20M values (N) | Up to 6x faster inference than MoE at same params (N) | ? | N | B | H |
| 60 | Grove MoE (adjugate experts) | 2508.07785 | 2025-08 | Ant / inclusionAI + ZJU (N) | Heterogeneous expert groups with shared adjugate expert, dynamic activation | 33B / 3.14-3.28B active (N) | Matches larger SOTA OSS (N) | Y | Y | A | M |
| 61 | Global-batch load balancing | 2501.11873 | 2025-01 | Qwen / Alibaba | LBL computed over global batch | up to 43B (N) | Better specialization and ppl | N | N | A | L |
| 62 | Towards Greater Leverage (Ling MoE scaling) | 2507.17702 | 2025-07 | Ant Ling | Efficiency-leverage scaling law for MoE config | Ling-mini-beta 17.5B / 0.85B active, 1T (N) | Matches 6.1B dense with 7x less compute (N) | N | N | A | M |
| 63 | LongCat-Flash ZC experts (in catalog; flagship) | 2509.01322 | 2025-09 | Meituan | Zero-computation experts, dynamic active params | 560B / 18.6-31.3B active | - | N | N | A | M |
| 64 | Uni-MoE-2.0-Omni (null experts, top-p) | 2511.12609 | 2025-11 | HIT-Shenzhen | Null experts + top-p routing in omni MoE | ~26B (N) | - | Y | Y | B | L |
| 65 | Dynamic routing: "Harder tasks need more experts" (2024) | 2403.07652 | 2024-03 | PKU + others (N) | Top-p (confidence-threshold) routing | ~2B MoE (N) | +0.7% with <90% params (N) | Y | Y | B | M |
| 66 | Pangu Light | 2505.20155 | 2025-05 | Huawei | Structured width/depth pruning + weight re-init + Post-RMSNorm absorption | 38B to 32B | 81.6 avg, 2585 tok/s vs Qwen3-32B 80.9 / 2225 | N | Y | A | M |
| **Residual, normalization, and width** |||||||||||
| 67 | mHC: Manifold-Constrained Hyper-Connections | 2512.24880 | 2025-12 | DeepSeek | Residual mixing projected to doubly stochastic (Sinkhorn), sigmoid in/out maps | 27B (3B, 9B, 27B) | Stable vs HC (unconstrained HC showed ~3000x signal gain, secondary); ~6.7% overhead (secondary) | N | Y | A | M |
| 68 | Hyper-Connections (2024 preprint, ICLR'25) | 2409.19606 | 2024-09 | ByteDance Seed | n-stream residual with learned depth and width connections | 7B dense, 7B MoE | Faster convergence (OLMoE ~1.8x, N) | N | Y | A | M |
| 69 | Frac-Connections | 2503.14125 | 2025-03 | ByteDance Seed | Split hidden into m fractions instead of widening | 7B MoE, 3T tok | Keeps part of HC gains at no memory widening | N | Y | A | M |
| 70 | Virtual Width Networks | 2511.11238 | 2025-11 | ByteDance Seed | Wider embedding (virtual width) + Generalized HC, fixed backbone width | MoE, multi-T tok (N) | Roughly log-linear loss gain vs virtual width; ~2-3x token efficiency at 8x width (N) | N | Y | A | M |
| 71 | MUDDFormer | 2502.12170 | 2025-02 | BUPT + ColorfulClouds Tech | Multiway (Q, K, V, R) dynamic dense cross-layer connections | 2.8B (Pythia), 6.9B ref | MUDDPythia-2.8B = Pythia-6.9B; 1.8-2.4x compute-equivalent; +0.23% params, +0.4% FLOPs; ICML'25 | Y | Y | B | M |
| 72 | HybridNorm | 2503.04598 | 2025-03 | PKU + ByteDance Seed | QKV-Norm in attention + Post-Norm FFN | 1.2B dense, 7B MoE (N) | Beats Pre/Post-Norm; NeurIPS'25 | Y | Y | A | M |
| 73 | SeeDNorm | 2510.22777 | 2025-10 | ByteDance Seed + Beihang | Input-dependent rescaling of RMSNorm gain (keeps norm info) | OLMoE-scale MoE (N) | Beats RMSNorm, LN, and DyT; ICLR'26 | ? | Y | B | M |
| 74 | The Curse of Depth: LayerNorm Scaling | 2502.05795 | 2025-02 | Westlake / Emory / Oxford / Surrey (mixed) | Scale LN output by 1/sqrt(layer index) | 130M-7B | Consistent pretraining gains; NeurIPS'25 | Y | Y | A | M |
| 75 | Mix-LN (2024 preprint, ICLR'25) | 2412.13795 | 2024-12 | Surrey / Oxford / CN co-authors | Post-LN for first ~25% of layers, Pre-LN after | 70M-7B | Better deep-layer use | Y | Y | B | M |
| 76 | Pangu Ultra (dense): Depth-scaled sandwich norm | 2504.07866 | 2025-04 | Huawei | Sandwich norm + depth-scaled gamma init; TinyInit | 135B dense, 94 layers, 13.2T tok (N for tokens) | Loss-spike-free training at 135B | N | Y | A | M |
| 77 | [ref] Peri-LN | 2502.02732 | 2025-02 | NAVER (KR) | LN on input and output of each sublayer | 3.2B | Fewer spikes, better variance; ICML'25 | N | Y | B | M |
| 78 | Pangu Embedded | 2505.22375 | 2025-05 | Huawei | 7B dual-system (fast/slow) reasoner; Pangu Ultra recipe | 7B, ~19T tok (openPangu card, secondary) | Beats Qwen3-8B and GLM4-9B on AIME24, GPQA, LCB | Y (openPangu) | Y | A | L |
| **Depth recurrence and latent computation** |||||||||||
| 79 | Ouro: Scaling Latent Reasoning via Looped LMs | 2510.25741 | 2025-10 | ByteDance Seed + UCSC + others | Weight-tied looped stack (R=4) + entropy-regularized learned exit | 1.4B and 2.6B, 7.7T tok | 1.4B R4 is about as good as 4B; 2.6B R4 matches or beats 8B on math and science | Y (HF) | Y | A | H |
| 80 | Parallel Loop Transformer (PLT) | 2510.24824 | 2025-10 | ByteDance Seed | Cross-loop parallelism + loop-1 KV shared by later loops + gated SWA | MoE in-house (N) | Looped-model accuracy at near non-looped latency and KV | N | Y | A | H |
| 81 | LoopCoder-v2 | 2606.18023 | 2026-06 | CN (N) | PLT analysis: loop 2 does most refinement; "loop once" | code LM | - | ? | Y | B | H |
| 82 | Inner Thinking Transformer (ITT) | ACL'25 (arXiv 2502.13842, N) | 2025-02 | Baidu + CAS-IIE | Adaptive token routing + residual thinking connections | 162M-466M | 162M matches 96.5% of 466M | ? | Y | C | M |
| 83 | PonderLM | 2505.20674 | 2025-05 | LUMIA group (SJTU, N) | Feed back probability-weighted embedding for k ponder steps | up to ~1.4B (N) | Equal to vanilla with 2x params; ICLR'26 | Y | Y | B | M |
| 84 | [ref] Mixture-of-Recursions | 2507.10524 | 2025-07 | KAIST + Google | Token-level recursion depth routing + recursion-wise KV | 1.7B (N) | Better ppl at equal FLOPs | Y | N | B | H |
| **Multi-token prediction and self-speculation** |||||||||||
| 85 | FastMTP | 2509.18362 | 2025-09 | Tencent | One shared-weight MTP block reused across draft depths; self-distilled | Qwen2.5-7B | Acceptance 81/56/36% at depths 1/2/3; 2.03x lossless | Y | Y | A | H |
| 86 | L-MTP: Leap multi-token prediction | 2505.17505 | 2025-05 | CN (N) | Non-adjacent (leap) token heads | ~7B FT (N) | Faster decode (N) | ? | N | B | H |
| 87 | Pangu Ultra MoE / openPangu MTP | 2505.04519 | 2025 | Huawei | MTP head for spec decode | 718B | - | - | N | A | H |
| **Diffusion LMs and block diffusion** |||||||||||
| 88 | LLaDA | 2502.09992 | 2025-02 | Renmin Univ (GSAI) + Ant | Masked diffusion LM from scratch | 8B, 2.3T tok, 0.13M H800-h | Beats LLaMA2-7B on most of 15 tasks, close to LLaMA3-8B | Y | Y | A | M |
| 89 | LLaDA 1.5 (VRPO) | 2505.19223 | 2025-05 | Renmin + Ant | Variance-reduced preference optimization for dLLMs | 8B | Gains on math and code (N) | Y | N | A | L |
| 90 | LLaDA-MoE | 2509.24389 | 2025-09 | Renmin + Ant | MoE masked diffusion from scratch | 7B / 1.4B active, ~20T tok | SoTA among dLLMs | Y | Y | A | H |
| 91 | LLaDA2.0 | 2512.15745 | 2025-12 | Ant + Renmin + others | AR-to-dLLM conversion, 3-phase block-level WSD, confidence loss | 100B MoE (flash), 16B (mini) | Largest dLLM; parallel decoding with little quality loss | Y | Y | A | H |
| 92 | Dream 7B | 2508.15487 | 2025-08 | HKU + Huawei Noah | AR-initialized masked diffusion, context-adaptive token noise rescheduling | 7B (Qwen2.5 init), 580B tok (N) | Best open dLLM at release; arbitrary order and infill | Y | Y | A | M |
| 93 | Dream-Coder 7B | 2509.01142 | 2025-09 | HKU + Huawei Noah | Code dLLM | 7B | Competitive with AR coders (N) | Y | Y | A | M |
| 94 | SDAR | 2510.06303 | 2025-10 | SH AI Lab + universities | AR pretrain then lightweight block-diffusion adaptation | 1.7B-30B (dense and MoE), block 4-64 | 30B MoE beats AR on GPQA/ChemBench; theoretical speedup over 5x, 2.3x wall-clock on H200 | Y | Y | A | H |
| 95 | D2F: Discrete Diffusion Forcing | 2508.09192 | 2025-08 | SJTU (Deng lab) | Block-causal dLLM with inter-block pipelined parallel decoding and KV cache | 7B (Dream, LLaDA distilled) | 2.5x faster than LLaMA3-8B on GSM8K; over 50x vs vanilla dLLM; ICLR'26 | Y | Y | A | H |
| 96 | Seed Diffusion Preview | 2508.02193 | 2025-08 | ByteDance Seed + Tsinghua AIR | Code block-diffusion with two-stage curriculum and on-policy trajectory learning | undisclosed | 2146 tok/s on H20 | N | Y | A | H |
| 97 | Fast-dLLM | 2505.22618 | 2025-05 | NVIDIA + HKU + MIT | Approximate block KV cache + confidence-threshold parallel decode (training-free) | LLaDA/Dream 7-8B | Up to 27.6x throughput; ICLR'26 | Y | Y | C | H |
| 98 | Fast-dLLM v2 | 2509.26328 | 2025-09 | NVIDIA + HKU (N) | Block-diffusion fine-tune of AR (~1B tok) | 7B | ~2.5x over AR (N) | Y | N | A | H |
| 99 | iLLaDA (Improved LLaDA) | 2606.25331 | 2026-06 | Renmin + Ant (N) | Improved bidirectional MDM from scratch | 8B | - | ? | Y | A | M |
| 100 | dKV-Cache | 2505.15781 | 2025-05 | NUS (CN authors) | Delayed KV cache for dLLMs | 7-8B | 2-10x (N) | Y | N | C | M |
| 101 | openPangu-7B-Diffusion | (HF only) | 2025 | Huawei | Block-diffusion 7B | 7B | - | weights | N | A | H |
| **Extra component papers found in the sweep** |||||||||||
| 102 | Gated Attention for LLMs (in catalog; Qwen) | 2505.06708 | 2025-05 | Qwen / Alibaba + univs | Head-specific sigmoid output gate after SDPA | 15B MoE, 3.5T tok | Removes attention sink; better stability; NeurIPS'25 best paper | Y | N | A | M |
| 103 | DeepSeek MTP / aux-free LB (catalog) | 2412.19437 | 2024-12 | DeepSeek | - | 671B | - | Y | N | A | H |
| 104 | Native Sparse + MLA: DSA (catalog) | V3.2 report | 2025-09 | DeepSeek | Lightning indexer top-k | 671B | - | Y | N | A | H |
| 105 | BitCPM4 / ternary (in MiniCPM4) | 2506.07900 | 2025-06 | OpenBMB | QAT ternary weights | 0.5B, 1B | ~1.58-bit weights (N) | Y | N | B | H |
| 106 | Linear Predictability of Attention Heads | 2603.13314 | 2026-03 | non-CN (N) | QKV of a head predicted from peer heads; halves KV | ~1B | -50% KV | ? | Y | C | H |
| 107 | Dynamic Sparse Attention access-pattern study | 2603.13430 | 2026-03 | unclear | L2-reservation for top-k KV | hardware study | - | ? | Y | C | M |
| 108 | UNIQUE: Universal top-k sparse attention | 2605.27740 | 2026-05 | unclear | Top-k sparse attention, training-free and sparsity-aware training | ? | - | ? | Y | C | H |

Count: 108 entries. 12 are [ref] or non-CN and 4 have unclear affiliation, which leaves 92 that are clearly CN or CN-co-authored. Verified Y: 75 (some are "Y(cat)" catalog cross-refs).

Gaps where I searched and found no strong CN paper (2026): a Gated DeltaNet successor from a CN lab (the 2026 successor I found is NVIDIA's GDN-2), and a new MoE router from a CN lab (2026 router papers I found were Max Planck and of unclear affiliation). Another agent covering flagships should check Qwen3.5 / DeepSeek V4 / Kimi K3 internals.

---

## 2. Top-20 deep notes (ranked for Tailord: decode relevance first, then scale evidence)

The 3090 Ti target means batch-1 decode is about `bytes_read_per_token / 1.0 TB/s`. Useful components therefore (i) read fewer weight bytes per token (sparse params, lookup tables), (ii) read fewer KV/state bytes per token (sparse attention, latent KV, recurrence), or (iii) produce more tokens per weight pass (block diffusion, MTP, loop-parallel tricks that turn spare FLOPs into tokens). The 3090 Ti has about 80-160 TFLOPS of fp16 against ~1 TB/s, so the hardware ridge is near 80-160 FLOP/B. A batch-1 GEMV runs at ~1 FLOP/B. That leaves about 50x of idle compute per weight byte, and (iii) is the cheapest way to use it.

### 1. SDAR: block diffusion via cheap AR-to-diffusion adaptation (2510.06303, SH AI Lab) [S=A, D=H]
- **Component:** Train a normal AR model, then run a short adaptation that makes each block of B tokens (4-64) bidirectional within the block and causal across blocks. At inference, blocks are generated AR (exact KV cache across blocks) and the tokens inside a block are denoised in parallel with confidence thresholding.
- **Scale:** 1.7B-30B, dense and MoE. The 30B MoE beats its AR counterpart on GPQA and ChemBench.
- **Speed:** over 5x theoretical tokens per forward; 2.3x wall-clock on H200 in the latency regime. Larger models tolerate more aggressive thresholds.
- **Why it matters for Tailord:** At batch 1, a forward pass over B=16 tokens costs about the same weight bytes as one token. Tokens per forward of ~2.5-5 is a direct 2.5-5x decode multiplier on a bandwidth-bound GPU. The architecture is unchanged (block-causal mask only), so it composes with any token mixer that supports chunked prefill. Recurrent and linear layers need chunk-parallel forms within the block, and GDN/Lightning already have them.
- **Risks:** Quality drops at high parallelism on open-ended text. Gains are largest on structured tasks (math, code). Open code: JetAstra/SDAR. Models: JetLM on HF.

### 2. InfLLM-V2 (2509.24663) + MiniCPM4 (2506.07900): switchable dense/sparse attention [S=A, D=H]
- **Component:** Block-sparse attention that **reuses the dense GQA K/V projections with zero new parameters**, unlike NSA's three branches and gates. Keys are mean-pooled into block representatives, each query group picks its top-k blocks plus initial and local blocks, and the model can switch to dense for short inputs. Pretraining stays short and dense; long-context SFT switches sparsity on.
- **Scale:** MiniCPM4-8B and 4.1-8B, trained on ~8T tokens (N).
- **Results:** 4x faster than dense, retaining 98.1% (long-context understanding) and 99.7% (CoT) of dense quality.
- **Tailord:** For long contexts on a 24 GB GPU, decode KV reads go from t to ~t/stride + k*B. The KV still has to be stored, so this addresses bandwidth but not capacity. It is the cheapest drop-in to retrofit because it adds no parameters. Kernel: CUDA in CPM.cu (open). Porting to sm_86 should be straightforward since no FP8 is needed.

### 3. MiniCPM-SALA (2602.11761): sparse + linear hybrid at 1:3 [S=A, D=H]
- InfLLM-V2 sparse layers mixed with Lightning (linear) layers, with layer placement chosen by an algorithm. 9B, built by continual training from a dense checkpoint, about 75% cheaper than from scratch.
- **Tailord:** This addresses both KV capacity (75% of layers have a fixed state) and bandwidth (the 25% softmax layers are sparse). It is the closest published template to a "24 GB long-context" design. The paper reports the ratio and the conversion recipe.

### 4. Ring-linear 2.0 (2510.19338, Ant Ling): linear + GQA hybrid MoE [S=A, D=H]
- Groups of M linear-attention blocks followed by one GQA block: 1:4 in mini (16B / 957M active), 1:7 in flash (104B / 6.1B active), with 128K context. Claims 1/10 the inference cost of a 32B dense model, and uses FP8 fused kernels (linghe) for training.
- **Tailord:** Ring-mini-linear (16B, A0.96B) is the most relevant: it fits in 24 GB at 8 bits, and its active-byte budget gives very high batch-1 tok/s. It is good evidence that 1:4 to 1:7 hybrids hold quality at production scale.

### 5. UltraMemV2 (2508.18756, ByteDance Seed): memory layers instead of MoE [S=A, D=H]
- A product-key memory layer in every block. Values are small PEER-style FFNs. It reaches parity with 8-expert MoE at the same compute and parameters, **with significantly lower memory access**, and +1.6 / +6.2 / +7.9 on long-context memorization, multi-round memorization, and ICL. Scale: 120B total / 2.5B active.
- **Tailord:** Bytes read per token depend on top-m value rows, not on k whole experts, so it suits batch-1 decode well. The value table can live in host RAM if retrieval is latency-hidden (PCIe 4 x16 is ~25 GB/s, enough for roughly a few MB per token at 100 tok/s). This is a strong candidate for "more parameters than 24 GB allows". The authors' finding that activation density matters more than total sparse parameters limits how far that goes.

### 6. Mixture of Lookup Experts, MoLE (2503.15798) [S=C, D=H]
- Routed experts take the **embedding output** (not the hidden state), so after training each expert's output is a pure function of token ID and the whole expert bank collapses into a lookup table [V x E x d]. Inference cost is one row gather per token.
- Scale is small (160M-1B). The paper reports dense-like speed and MoE-like quality.
- **Tailord:** This is the ultimate offloadable parameter: the LUT can sit in CPU RAM or on NVMe, and per-token transfer is E*d*b bytes, e.g. 32*2048*2 = 128 KB. It is a cheap add-on for capacity. Its expressiveness is limited (context-free), similar to an n-gram embedding. Scale is unproven.

### 7. Ouro looped LM (2510.25741, ByteDance Seed) [S=A, D=H]
- A weight-tied stack looped R=4 times, with a learned early-exit gate (entropy-regularized). 1.4B and 2.6B trained on 7.7T tokens. 1.4B R4 is about as good as 4B dense, and 2.6B R4 matches or beats 8B on reasoning. Knowledge capacity stays at ~2 bits/param, while knowledge manipulation improves.
- **Tailord:** At batch 1, looping re-reads the same weights R times. If the weights fit in L2/SMEM-resident tiles that is cheap, but at 1.4B it is still DRAM-bound, so naive looping costs R times the bytes. The win comes from (a) parameter savings (2.6B in 24 GB with headroom) and (b) a megakernel that keeps layer weights resident across loops for one token, which is only possible for small blocks. KV grows R times unless shared (see PLT). vLLM ignores adaptive exit.

### 8. Parallel Loop Transformer, PLT (2510.24824, ByteDance Seed) [S=A, D=H]
- Fixes Ouro's latency and KV problems: loop l for token t runs in the same forward as loop l+1 for token t-1 (cross-loop pipelining), and later loops reuse loop-1's KV plus a gated sliding window. The result is looped-model accuracy at near non-looped latency and KV.
- **Tailord:** This directly converts idle FLOPs into depth at batch 1. Each forward does R x compute over the same weights in one pass, which raises arithmetic intensity without raising weight bytes. It is a strong fit for the 3090 Ti's ~50x compute slack. Follow-up LoopCoder-v2 (2606.18023) finds loop 2 does most of the refinement.

### 9. FastMTP (2509.18362, Tencent) [S=A, D=H]
- One MTP block with shared weights reused recursively for draft depths 1..3, trained by self-distillation on the model's own outputs. Acceptance is 81/56/36% at depths 1/2/3, and speed is 2.03x lossless on Qwen2.5-7B.
- **Tailord:** This is the cheapest decode multiplier: one extra layer of parameters (~2-3% for a 7B model), exact output. Stacks with any mixer. The baseline it beats is "vanilla MTP reuse" from DeepSeek-V3-style heads.

### 10. LLaDA2.0 (2512.15745) / LLaDA-MoE (2509.24389) [S=A, D=H]
- LLaDA-MoE: 7B / 1.4B active, ~20T tokens, MoE masked diffusion from scratch. LLaDA2.0: converts AR checkpoints to dLLM with a 3-phase block-level WSD schedule and an auxiliary confidence loss, at 16B and 100B MoE.
- **Tailord:** Together with SDAR this is the strongest scale evidence for block diffusion (100B). A low-active-parameter MoE combined with parallel decoding is attractive for batch-1, since many tokens per pass come from few active bytes. MoE expert reads, though, are the union over the B tokens in a block, so per-pass bytes grow with block size. Model that union with expected-unique-experts math.

### 11. D2F: Discrete Diffusion Forcing (2508.09192, SJTU) [S=A, D=H]
- Block-causal dLLM trained (distilled from Dream/LLaDA) so that block i+1 can start denoising while block i is still partially masked. This pipelines blocks with an exact KV cache. Claims 2.5x faster than LLaMA3-8B-Instruct on GSM8K and over 50x faster than vanilla dLLMs.
- **Tailord:** It shows that dLLMs can actually beat AR on wall-clock at batch 1, the regime Tailord cares about. It has the same architectural requirement as SDAR.

### 12. TPA / T6: Tensor Product Attention (2501.06425, Tsinghua IIIS + UCLA) [S=B, D=H]
- Q, K, V for all heads at a position are sums of R contextual rank-1 outer products a_r(x) ⊗ b_r(x), with a in R^{n_h} and b in R^{d_h}. The cache stores (a, b) factors: (R_K + R_V)(n_h + d_h) per token per layer instead of 2*n_kv*d_h. RoPE is applied to the b factors, so it is RoPE-compatible, unlike MLA's absorb trick.
- **Scale:** up to ~1.5B on FineWeb-Edu-100B (N). It matches or beats MHA, MQA, GQA, and MLA on perplexity and downstream evals with ~10x smaller KV. NeurIPS'25. Code: tensorgi/T6.
- **Tailord:** With n_h=32, d_h=128, R_K=R_V=2, the cache is 640 elements per token per layer, vs GQA-8's 2048 or MLA's 576. KV is similar to MLA, but decode can compute q·k in factored form, giving higher arithmetic intensity. It is small-scale only, so treat it as a candidate to ablate.

### 13. TransMLA (2502.07864, PKU) and MHA2MLA (2502.14837, Fudan) [S=A, D=H]
- Both convert a pretrained GQA/MHA model to MLA. TransMLA uses key replication, a k_proj rewrite, and FreqFold for RoPE, and needs ~6B tokens of fine-tuning to recover. It reports up to 10.6x in vLLM. MHA2MLA uses partial-RoPE pruning plus joint SVD; Llama2-7B KV drops 92.19% for a 1% LongBench loss using 0.6-1% of the pretraining data.
- **Tailord:** This is the path to taking an existing open 7-8B GQA model and cutting decode KV bytes about 4-10x without pretraining. MLA's latent-absorbed decode has high arithmetic intensity (~2*n_h FLOP/B), which suits GEMV-bound GPUs. MLA decode kernels (FlashMLA) target Hopper, so an sm_86 Triton kernel is needed.

### 14. SSE: Sparse State Expansion (2507.16577, ByteDance + CASIA) [S=B, D=H]
- The linear-attention state is split into N partitions with shared Q/K/V parameters. A write-read gate picks the top-k partitions per token (and softmax picks rows within them). Capacity grows N-fold while compute grows k-fold. A 2B hybrid (SSE-H) scores AIME24 64.5 and AIME25 50.2, above comparable softmax transformers.
- **Tailord:** At decode, state bytes read are k/N of the total, which decouples memory capacity from bandwidth. Total state per layer is N times larger but fixed in t. Good fit.

### 15. Comba (2506.02475, SH AI Lab) [S=B, D=H]
- Transition matrix S_t = S_{t-1}(α_t − β_t k_t k_tᵀ) + β_t v_t k_tᵀ (scalar-plus-low-rank), plus output correction o_t = S_t(q_t − d·k_t). This is a closed-loop control view of DeltaNet-family models. 340M and 1.3B; beats Gated DeltaNet in ppl and recall with a faster Triton chunk kernel. NeurIPS'25.
- **Tailord:** Same state size and decode cost as GDN (d_k x d_v per head), so it is a drop-in successor candidate. Small scale only.

### 16. MoM: Mixture-of-Memories (2502.13685, SH AI Lab) [S=B, D=H]
- M independent linear-RNN memories with token routing to top-k plus a shared memory, mixed by router weights. Only routed memories are updated, which reduces interference. 1.3B (N). ICLR'26.
- **Tailord:** Decode reads (k+1) memories, but all M must stay resident. Total state is M times larger, but bytes per token are only (k+1) times. Compare against SSE, which is the more parameter-efficient variant.

### 17. NHA: Native Hybrid Attention (2510.07019) [S=B, D=H]
- Long-term context lives in m key/value slots maintained by a linear RNN (GSA-like). Short-term context is a sliding window of W tokens. **One softmax runs over [slots ∪ window]**, so no fusion gate is needed. W interpolates between linear (W=0) and full attention (W=∞). ACL'26. Code: JusenD/NHA.
- **Tailord:** Decode reads a fixed (m + W)*2*d_h per kv-head, so cost is constant in t. This is a clean single-op hybrid, which is useful for megakernel fusion: one attention kernel instead of two mixers.

### 18. mHC: Manifold-Constrained Hyper-Connections (2512.24880, DeepSeek) [S=A, D=M]
- n-stream residual (HC) with residual mixing projected onto doubly stochastic matrices via Sinkhorn-Knopp, which restores identity-mapping stability. Tested at 3B, 9B, and 27B with ~6.7% overhead (secondary source). Already in the catalog (HyperConnections_mHC), so it is listed for completeness.
- **Tailord:** At batch 1 the residual stream widens by n (n*d activations per token), which is negligible against weight bytes. It is a quality-per-parameter play. Frac-Connections (2503.14125) and VWN (2511.11238) from ByteDance are the cheaper and wider siblings.

### 19. Depth-scaled sandwich norm + TinyInit (Pangu Ultra 2504.07866, Pangu Ultra MoE 2505.04519, Huawei) [S=A, D=M]
- Pre-norm plus post-norm on every sublayer. The post-norm γ is initialized to c / sqrt(L) (paper constants c_attn = 0.283, c_mlp = 0.432; check the exact form in the paper). TinyInit uses small std scaled by width and depth. This gave spike-free training of a 135B, 94-layer dense model and a 718B MoE.
- **Tailord:** Zero inference cost beyond one extra RMSNorm per sublayer (d reads, negligible). It is the most scale-proven stabilizer in the CN set for deep, narrow designs. Deep and narrow is attractive at batch 1 because bytes are fixed and depth adds latency only.

### 20. MUDDFormer (2502.12170, BUPT + ColorfulClouds) [S=B, D=M]
- Each layer's Q, K, V, and residual inputs are separate dynamic, per-position weighted sums of **all previous layer outputs**. The weights come from a small MLP on the current hidden state ("depth-wise multi-head attention"). MUDDPythia-2.8B matches Pythia-6.9B in ppl and downstream tasks with +0.23% params and +0.4% compute. ICML'25.
- **Tailord:** At batch 1 the extra state is the L hidden vectors of the current token (L*d*2 bytes ≈ 0.5 MB for L=32, d=4096), which is negligible. A ~2x parameter-efficiency claim maps directly into "fit a smarter model in 24 GB". Scale above 2.8B is not shown.

### Honourable mentions (just below the top 20)
- **SeerAttention-R** (2506.08889): best evidence for *decode-time* trainable sparse KV on reasoning models. A cheap distilled gate (0.4B tokens), AIME near-lossless at a 4K budget.
- **Twilight** (2502.02770): top-p KV budget instead of a fixed k; prunes up to 98%. Useful as an inference policy on top of any sparse-KV op.
- **MoGE / Pangu Pro MoE** (2505.21411): the grouped top-k router guarantees per-device balance. On a single GPU it matters for CPU/GPU expert-split offload (one group per tier).
- **GTA** (2506.17286): shared attention maps + latent V gives -70% KV and -62.5% attention FLOPs vs GQA. Small scale.
- **HybridNorm, LayerNorm Scaling, SeeDNorm:** all add zero decode cost. LNS is free and validated to 7B.
- **MoE++ / AdaMoE / ReMoE:** variable compute per token. On a bandwidth-bound GPU, zero/copy experts save weight reads proportionally, which makes them a natural fit with Tailord's LMHead/expert byte accounting.

## 3. Summary judgements for Tailord

1. **Tokens per weight pass is the best lever for batch-1 on a 3090 Ti.** The CN literature now has scale-proven routes: block diffusion (SDAR to 30B, LLaDA2.0 to 100B, D2F at 7B), shared-head MTP (FastMTP, 2x), and loop-parallel depth (PLT, Ouro at 7.7T tokens).
2. **For KV/state bytes,** hybrids are scale-proven (Ring-linear 104B at 1:7, MiniCPM-SALA 9B at 1:3, MiniMax/Kimi in the catalog). Sparse softmax layers without new parameters (InfLLM-V2) are proven at 8B. New recurrences (Comba, MoM, SSE, NHA) are only proven at 1-2B.
3. **For weight bytes beyond 24 GB,** lookup-style sparse parameters (UltraMemV2 at 120B total, MoLE small) beat MoE on memory access per token and can be offloaded.
4. **Stability:** depth-scaled sandwich norm (135B and 718B) and mHC (27B) are the scale-proven options. LNS and HybridNorm are free add-ons proven at 1-7B.
