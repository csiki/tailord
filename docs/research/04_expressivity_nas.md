# 04 — Expressivity Measurement & Architecture Search for Tailord

*Research report, 2026-10-28. Scope: how to score an LLM architecture's "expressivity" (quality per parameter and per FLOP) cheaply enough to sit inside a per-GPU architecture search, and how to check that score against real model history.*

> **Confidence legend.** Claims marked **[V]** were checked against the primary source (arXiv abstract or paper) during this research pass. Claims marked **[M]** come from well-known papers cited from memory; the arXiv IDs are given so they can be checked. Claims marked **[E]** are our own estimates.

---

## 0. TL;DR

1. Do not try to compute "expressivity" from first principles. Treat it as a **predicted loss (and from that, benchmark score) at a fixed training budget**: `Q(arch, D) = L̂(arch, N_active, N_total, D)`. Every serious group (DeepSeek, Ant Ling, Moonshot, NVIDIA, Liquid, Bian et al.) does some version of this, and it is the only version that has been checked against real models.
2. Build the tool as a **4-tier cascade** with rising cost and accuracy:
   - **T0 Analytic prior** (μs): a Chinchilla-form law with architecture multipliers (MoE efficiency leverage, a hybrid-mixer discount, a depth/width shape penalty, a KV/recall penalty).
   - **T1 Synthetic probes** (GPU-minutes): MAD + MQAR + state-tracking. Use these mainly as a **filter and a long-context/recall correction term**, not as the main ranking signal.
   - **T2 Proxy pretraining** (GPU-hours): 30–150M-active models with μP, 0.5–3B tokens of FineWeb-Edu/DCLM, WSD schedule. Rank by loss, then extrapolate along a small model ladder.
   - **T3 Retrofit/distillation** (GPU-days): Puzzle/Minitron/PostNAS-style block substitution into an existing pretrained parent. This is the cheapest way to get a deployable model, and the best final check for a single GPU target.
3. **Calibrate** T0 against published configs and scores (Pythia, OLMo 1/2, SmolLM 1/2/3, Qwen2.5/3, Llama 3.x, DeepSeek-V2/V3, Nemotron-H, Falcon-H1, LFM2, Jet-Nemotron, Kimi Linear, Qwen3-Next, Ling 2.0) using the densing-law and observational-scaling setups. Calibrate T1/T2 against controlled ladders that we run ourselves.
4. The key evidence that small-scale rankings transfer: MAD reports synthetic scores that correlate with compute-optimal perplexity across 70M–7B **[V]**. DataDecide finds that the ranking at 150M predicts the 1B winner about 80% of the time when continuous (likelihood) metrics are used **[V]**. Bian et al. fit an architecture-conditional law on 80M–3B models and transfer it to 3B **[V]**. Ranking at small scale is reliable for loss and **unreliable for emergent benchmarks and long-context retrieval**, which is why T1 exists.
5. For search, use **multi-objective evolutionary/BO search over a block-level genome** (STAR / HAT / Puzzle-MIP style) with a measured tok/s oracle per GPU. Use **MIP/knapsack** when a per-block quality table already exists (the Puzzle approach).

---

## 1. Scaling laws: the backbone of the analytic prior

### 1.1 Dense baselines
| Law | Form / finding | Use in Tailord |
|---|---|---|
| Kaplan et al. 2020 (arXiv:2001.08361) [M] | `L(N,D)` power laws; shape (depth/width/heads) matters little within a wide band at fixed N (non-embedding). | Justifies the "shape matters only second order" prior, within limits. |
| Hoffmann et al. 2022, Chinchilla (arXiv:2203.15556) [M] | `L = E + A/N^α + B/D^β`, α≈0.34, β≈0.28, ~20 tok/param compute-optimal. Refit by Besiroglu et al. (arXiv:2404.10102) [M]. Porian et al. (arXiv:2406.19146) [M] reconcile Kaplan vs Chinchilla (embedding counting, warmup, LR tuning). | **Functional form of T0.** Count non-embedding params the Chinchilla way. |
| Sardana et al., *Beyond Chinchilla-Optimal* (arXiv:2401.00448) [M] | Adds inference demand to the objective; when inference volume is high, train smaller models longer. | Tailord is inference-dominated, so the target is the over-trained regime (100–1000+ tok/param). The law must stay accurate far from compute-optimal. Gadre et al. (arXiv:2403.08540) [M] show reliable extrapolation in the over-trained regime. |
| Muennighoff et al., data-constrained (arXiv:2305.16264) [M] | Repeating data up to ~4 epochs is nearly free; it decays after that. | Matters for proxy training (small corpora) and for the "D" term if data is capped. |
| Hägele et al. (arXiv:2405.18392) [M] | WSD / constant-LR plus cooldown matches cosine. One run gives many D points via cooldowns. | Makes T2 ladders cheap: one run, many checkpoints with cooldown. |
| Kumar et al., precision scaling (arXiv:2411.04330) [M] | Low-precision training/PTQ acts like a reduced "effective N". Over-trained models are more fragile under PTQ. | Needed because Tailord deploys quantized models per GPU. Add `N_eff = N·f(bits)`. |

### 1.2 Architecture-aware / inference-aware laws (most relevant)
- **Bian et al., *Scaling Inference-Efficient Language Models* (arXiv:2501.18107)** [V]: same-size models can differ by up to 3.5× in latency purely from shape. They extend Chinchilla to co-optimize N, D and shape using 63 models (80M–1B, 1.6–30B tokens), and release Morph-1B (1.8× lower latency at matched accuracy).
- **Bian et al., *Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs* (arXiv:2510.18245, ICLR 2026)** [V]: a **conditional scaling law** that adds architecture variables (hidden size, MLP-to-attention ratio, GQA) to Chinchilla, plus a search framework. They trained >200 models (80M–3B params, 8–100B tokens). The searched 3B model gets up to 42% higher throughput than Llama-3.2-3B with better accuracy. **This is the closest published template for Tailord T0.** Use their parameterization: loss multiplier as a function of `d_model/N^γ` and `r_mlp = d_ff/d_attn`, and GQA group count.
- **Sun et al., PLAS / *Hardware Co-Design Scaling Laws via Roofline Modelling for On-Device LLMs* (arXiv:2602.10377)** [V]: models loss as an explicit (polynomial-in-log) function of architecture hyperparameters and latency via **roofline**, then takes the Pareto frontier. They screened 1,942 candidates and trained 170 models at 10B tokens each, on Jetson Orin. At equal latency to Qwen2.5-0.5B they report 19.4% lower WikiText-2 perplexity. **This is almost exactly the Tailord loop for one device.** Copy the methodology, but with a measured (not roofline-only) latency oracle.
- **Depth vs width.** Levine et al. (arXiv:2006.12467) [M] give the depth-to-width interplay, with optimal depth growing ~log(width). MobileLLM (arXiv:2402.14905) [M] shows deep-and-thin wins at <1B. Petty et al. (arXiv:2310.19956) [M] find depth helps compositional generalization, with diminishing returns. Takeaway for T0: a shape penalty `φ(depth, width)` that is flat in a broad basin, with depth preferred at small N. Decode on one GPU is latency-bound per layer, which pushes the other way (fewer, wider layers), so this trade-off is a core Tailord axis.

### 1.3 MoE scaling laws
- **Clark et al., *Unified Scaling Laws for Routed Language Models* (arXiv:2202.01169)** [M]: loss is bilinear in log N and log E. The benefit of experts shrinks with size (later contradicted with better recipes).
- **Krajewski et al., *Scaling Laws for Fine-Grained MoE* (arXiv:2402.07871, ICML 2024)** [V]: adds granularity `G = d_ff/d_expert` (N_experts = G·E). Finer experts help, with an optimal G that grows with budget. MoE beats dense at every scale once G is tuned.
- **DeepSeekMoE (arXiv:2401.06066)** [M]: fine-grained plus shared experts. DeepSeek-V3 (arXiv:2412.19437) [M]: 671B/37B active, 256 routed + 1 shared, aux-loss-free balancing.
- **Ludziejewski et al., *Joint MoE Scaling Laws: MoE Can Be Memory Efficient* (arXiv:2502.05172, ICML 2025)** [V]: a joint law over active params, D and E (>280 runs, up to 2.7B active / 5B total). At fixed memory **and** compute, MoE can beat dense. **Directly relevant: on a single GPU, VRAM is the binding constraint.**
- **Ant Ling team, *Towards Greater Leverage: Scaling Laws for Efficient MoE* (arXiv:2507.17702)** [V]: **Efficiency Leverage (EL)** = dense compute ÷ MoE compute at equal loss. EL follows power laws in **activation ratio** and **compute budget**. Granularity is a non-linear modulator with an optimal band. Shared experts and layer arrangement matter only secondarily. They predicted, and confirmed with Ling-mini-beta, >7× EL at 3.1% activation, G=12, 1e22 FLOPs. Ling 2.0 (arXiv:2510.22115) [V] reuses the law up to 1T params. **EL is the natural T0 multiplier for MoE**: `C_dense_equiv = EL(a, G, C)·C_moe`.
- **Liew et al. (arXiv:2601.08215)** [V]: under fixed **memory and inference** constraints, total params and active params do not determine quality by themselves. Prefer more total params, higher top-k and **fewer** experts. Too many experts shrink depth and width under a memory cap.
- **Wan et al., *Holistic Scaling Laws for Optimal MoE Architecture Optimization* (arXiv:2603.21862, NeurIPS 2026)** [V]: separates FLOPs/token, active params and total params as three constraints (compute, weight access, storage). Reduces an O(n^16) config space to a two-phase O(n^3)+O(n^2) search (>670 models, 1e18–3e20 FLOPs). The near-optimal band widens with scale, so at our small scales the optimum is *sharper* and a search pays off more.
- Also: *Towards a Comprehensive Scaling Law of MoE* (arXiv:2509.23678) [V, abstract] with 446 runs: an expert-size threshold exists. *Scaling Laws Across Model Architectures: Dense vs MoE* (arXiv:2410.05661) [V, title]. Kimi K2 (arXiv:2507.20534) [M]: at fixed active params, loss keeps falling as total experts rise (the "sparsity scaling law"), so they chose 384 experts.

### 1.4 Linear-attention / hybrid scaling evidence
- Shen et al., *Scaling Laws for Linear Complexity LMs* (arXiv:2406.16690) [M]: linear models follow similar power laws on loss but are weaker on retrieval.
- Waleffe et al., *Empirical Study of Mamba-based LMs* (arXiv:2406.07887) [M]: pure Mamba-2 at 8B lags on MMLU and in-context retrieval. A Mamba-2 hybrid with ~7–8% attention layers beats the Transformer.
- **Nemotron-H (arXiv:2504.03624)** [V]: ~8% attention layers (4 of 52 in 8B), the rest Mamba-2 + FFN. MiniPuzzle compresses 56B→47B with 63B tokens and runs 20% faster.
- **MiniMax-01 (arXiv:2501.08313)** [V via summary]: lightning (linear) attention + softmax at a 7:1 ratio. Pure linear was not adequate.
- **Systematic analysis of linear attention in hybrids (arXiv:2507.06457)** [V via summary]: recommends GatedDeltaNet/HGRN-2 at **3:1–6:1 linear:full**.
- **Ring-linear / *Every Attention Matters* (arXiv:2510.19338)** [V via summary]: hybrid scaling-law curves beat pure softmax. Larger layer groups (M=7) do well at high budgets.
- **Kimi Linear (arXiv:2510.26692)** [V via summary]: KDA (gated delta) + MLA at 3:1. Reports ~1.16× compute efficiency over the MLA baseline in a scaling-law study.
- **Qiao et al., *Rethinking the Role of Efficient Attention in Hybrid Architectures* (arXiv:2606.15378)** [V]: the choice of efficient mixer mainly changes **how fast** long-context ability emerges, not its asymptote. Full-attention layers do the retrieval. "Large-window laziness": big SWA windows slow retrieval-head formation. NoPE on the full-attention layers helps. **Implication for Tailord:** for short-context quality, the hybrid mixer type is roughly a constant-factor term. For long context, short proxy runs will **under-rate** some hybrids, so T1 should carry a separate long-context term.
- **HydraHead (arXiv:2606.20097)** [V via summary]: head-level hybridization instead of layer-level. Worth adding to the genome later.
- Gated DeltaNet (arXiv:2412.06464) [M] and Qwen3-Next (GDN + gated attention 3:1, 2025) [M] are the current default "linear mixer + few full-attention" designs.

### 1.5 Laws that span many models (for calibration)
- **Observational scaling laws** (Ruan, Maddison, Hashimoto; arXiv:2405.10938) [M]: about 100 public models. Benchmark scores live in a low-rank "capability" space (PC1 ≈ general ability), which is a log-linear function of compute **within a family**, with family-specific efficiency offsets. **This is how to calibrate the tool on public models without training them:** the family offset *is* the "expressivity" of that family's architecture plus data recipe.
- **Densing law** (Xiao et al.; arXiv:2412.04315, *Nature Machine Intelligence* 2025, doi:10.1038/s42256-025-01137-0) [V]: capability density = (params of a reference model with equal capability) ÷ (actual params). Maximum density doubles about every 3.3–3.5 months. **Warning:** this conflates data and architecture. The Tailord tool must split them by holding the data recipe fixed in T2, or by using a family offset in calibration.
- Task-score prediction: Llama 3 two-step (compute → NLL on benchmark answers → accuracy) [M]; Bhagia et al., *model ladders* (arXiv:2412.04403) [M]; Brandfonbrener et al., *loss-to-loss prediction* (arXiv:2411.12925) [M]. Use these to map predicted loss to benchmark accuracy with a sigmoid per task.

---

## 2. Cheap proxies for architecture quality

### 2.1 Synthetic capability probes
- **MAD — Mechanistic Architecture Design** (Poli et al., arXiv:2403.17844, ICML 2024) [V]: six token-manipulation tasks (in-context recall, fuzzy recall, noisy recall, selective copy, compression, memorization). Aggregate MAD scores **correlate with compute-optimal perplexity** across >500 models (70M–7B). Striped hybrids found with MAD reach lower perplexity than strong baselines. Code: `athms/mad-lab`. **Best-validated synthetic proxy.**
- **Zoology / MQAR** (Arora et al., arXiv:2312.04927) [M]: multi-query associative recall explains most of the gated-conv vs attention perplexity gap. **Based** (arXiv:2402.18668) [M]: a **recall–memory trade-off**, where recall is bounded by recurrent state size. Use MQAR accuracy against state bytes as a hard signal for linear/SSM layers.
- **State tracking.** Merrill, Petty & Sabharwal, *The Illusion of State in SSMs* (arXiv:2404.08819) [M]: transformers and diagonal SSMs are in TC0 and cannot track S5 permutation composition at fixed depth. Grazzi et al. (arXiv:2411.12537) [M]: negative eigenvalues / DeltaNet-style products extend linear RNN expressivity. Merrill & Sabharwal (arXiv:2207.00729) [M]: log-precision transformers are in uniform TC0. **Probes:** parity, modular arithmetic, S3/S5 word problems, at lengths beyond training length.
- **Long-context**: RULER-style NIAH and multi-key retrieval at 4–16k, run on T2 proxies (not from scratch in T1).
- **STAR** (Liquid AI, *Synthesis of Tailored Architectures*, arXiv:2411.17800) [M]: evolves a hierarchical "genome" of LIV operators, scored on proxy-pretraining quality plus size and cache. LFM-style hybrids came out of this line of work.

### 2.2 Zero-cost and training-free proxies
- **LiteTransformerSearch / LTS** (Javaheripi et al., arXiv:2203.02094) [M]: for autoregressive Transformers, **decoder non-embedding param count** has high rank correlation with final perplexity across a homogeneous search space. **Good T0 baseline. It fails across heterogeneous mixers**, where param count does not capture the attention-vs-linear difference.
- Generic zero-cost NAS proxies (synflow, NASWOT, grad-norm; Abdelfattah et al. arXiv:2101.08134 [M]) are weak for LLMs. Do not rely on them.
- HAT (Hardware-Aware Transformers, arXiv:2005.14187) [M]: SuperTransformer weight-sharing + evolutionary search + a latency predictor per device. The original hardware-specialized Transformer NAS. **This is the Tailord idea at 2020 scale.**

### 2.3 Small-scale proxy pretraining
- **μP** (Yang et al., Tensor Programs V, arXiv:2203.03466) [M] lets the proxy share HPs across widths, which removes "unequal tuning" as a confound. MoE/hybrid HP scaling is less settled; see *Hyperparameter Scaling Laws Across MoE Sparsity* (arXiv:2609.08690) [V title] and Ludziejewski's LR-vs-experts rule.
- **Transfer evidence**:
  - DataDecide (Magnusson et al., arXiv:2504.11393, ICML 2025) [V]: a single small scale (150M) predicts which of two candidates wins at 1B in about 80% of comparisons. Continuous likelihood metrics make MMLU/ARC/HellaSwag/code more than 80% predictable at ~0.01% of the compute. Multi-scale line fits did **not** beat single-scale ranking. (This is about *data* recipes, but the statistics carry over.)
  - *Can Small Training Runs Reliably Guide Data Curation?* (arXiv:2512.24503) [V]: proxy–target rank correlation went from below 0.75 to above 0.92 when the proxy LR was lowered. **Proxy HPs can flip rankings.** Use μP and a small HP sweep per arch family.
  - rBridge (arXiv:2509.21013) [V]: aligning the proxy's eval with the pretraining objective and the target task makes ≤1B proxies predictive of 1–32B reasoning.
  - Primer (So et al., arXiv:2109.08668) [M]: primitives found at small scale (squared ReLU, depthwise conv on Q/K/V) kept their gains up to multi-billion scale. Historical evidence that **architecture rankings found on loss transfer**.
  - Wortsman et al. (arXiv:2309.14322) [V]: instabilities show up in small models at high LR. Run an LR-sensitivity sweep in T2 to flag unstable architectures cheaply.
- **Takeaway:** small-scale loss rankings transfer well when candidates are compared at matched (active) params **and** matched tokens/param, with tuned HPs. They transfer poorly for (a) retrieval/long-context abilities that emerge later (Qiao et al. 2026), (b) MoE, where EL grows with compute (Ling), and (c) benchmarks evaluated as accuracy rather than likelihood.

### 2.4 Retrofit / distillation-based NAS (most relevant to Tailord)
- **Minitron** (Muralidharan et al., arXiv:2407.14679) [M]: activation-based importance for pruning depth, width, heads and MLP, then KD with only ~1–3% of the original tokens. Gives Nemotron 8B→4B models and later Nemotron-Nano-2 (12B→9B) [V].
- **Puzzle** (Bercovich et al., arXiv:2411.19146, ICML 2025) [V]: (1) **blockwise local distillation (BLD)**: train alternative variants for every block in parallel (attention: GQA ratio / linear / no-op; FFN: reduced width / no-op) to mimic the parent's block output. (2) Score every block variant (replace-1-block KL or LM loss). (3) **Mixed-integer programming** chooses one variant per layer to maximize total quality subject to **measured** throughput/latency/memory on the target GPU. (4) Global KD. Results: Llama-3.1-Nemotron-51B from 70B, 2.17× throughput, fits one H100, keeps 98.4% of capability. Also Llama-3.3-Nemotron-49B-Super, and a Llama-8B derivative **tuned for RTX 4090**. **This is the existence proof for "per-GPU architecture".** MiniPuzzle (Nemotron-H) [V] combines the Minitron and Puzzle approaches.
- **Flextron** (Cai et al., arXiv:2406.10260) [M]: an elastic, many-in-one nested network with a router that picks sub-networks per latency target. This is once-for-all for LLMs.
- **Jet-Nemotron / PostNAS** (Gu et al., arXiv:2508.15884, NeurIPS 2025) [V]: start from a pretrained full-attention model, **freeze the MLPs**, then (1) train a once-for-all supernet over "which layers keep full attention" and beam-search placement (task-specific: retrieval needs different layers than MMLU), (2) pick the linear-attention block (GDN won), (3) design a new block (JetBlock, dynamic conv), (4) hardware-aware hyperparameter search where **KV-cache size, not param count, drives decode throughput**. Jet-Nemotron-2B beats Qwen3-1.7B-Base on MMLU-Pro with ~47× generation throughput at 64K on H100.
- **Distillation into hybrids:** KL-guided layer selection (Li et al., arXiv:2512.20569, ICLR 2026) [V] and Distill-then-Replace (arXiv:2601.11667) [V] do greedy, validation-driven replacement of full attention with linear attention after blockwise distillation. Also MambaInLlama, LoLCATs and RAD (arXiv:2505.22135) [V title].
- **LFM2** (Liquid AI, arXiv:2511.23404) [V]: **hardware-in-the-loop architecture search** under edge latency and peak-memory constraints, measured on real devices (Snapdragon CPUs). Result: gated short convolutions + a few GQA blocks. 350M–2.6B dense and 8.3B/1.5B-active MoE, up to 2× faster prefill and decode on CPU than similar models. The search's main lesson: once a few GQA layers exist, **cheap short convolutions beat fancier SSM/linear layers on quality per latency**.

### 2.5 LLM-driven architecture discovery (context)
EvoPrompting (arXiv:2302.14838) [M], Genesys / *Language Modeling by Language Models* (arXiv:2506.20249) [M] and ASI-Arch (arXiv:2507.18074) [M] use LLM agents to propose block code, scored with proxy pretraining. Possible later add-on for proposing new mixers. The scoring inside them is still T1/T2-style, so they need the tool we are designing.

---

## 3. Joint hardware–quality optimization methods

| Method | Who used it | Pros/cons for Tailord |
|---|---|---|
| **MIP / knapsack over per-block quality table** | Puzzle [V] | Exact, fast (seconds) once block scores and per-GPU block latencies exist. Assumes additive per-block quality, which holds approximately for small changes from a parent. **Best fit for T3.** |
| **Evolutionary search (NSGA-II style) + predictors** | HAT, STAR, LTS, Bian 2025 | Handles discrete, heterogeneous genomes and multiple objectives. Needs a cheap fitness, i.e. T0/T1. Default for T0–T2. |
| **Bayesian optimization (multi-objective, qNEHVI / qParEGO)** | common in NAS | Sample-efficient for costly T2 evaluations (~tens of runs). Use over a low-dim *continuous* relaxation (width, depth, ratio, top-k, G). |
| **Supernet / once-for-all + beam/evolutionary** | OFA (arXiv:1908.09791) [M], Flextron, Jet-Nemotron PostNAS | One training amortizes many sub-architectures. Weight-sharing bias is real but less of an issue when used inside a retrofit (PostNAS). |
| **Differentiable NAS (DARTS-like)** | FBNet (arXiv:1812.03443) [M] | Unstable for LLM mixers and biased toward parameter-free ops. Not recommended except for continuous knobs. |
| **Scaling-law-driven grid + Pareto** | PLAS [V], Bian 2025 [V], Wan 2026 [V] | Fit `L(arch)` once, then enumerate thousands of configs analytically. **This is T0's job.** |

**Hardware objective.** The latency/tok-s oracle should be **measured** per GPU (the Tailord kernel/hw workstreams) for each block type × (d_model, heads, KV, state size, batch, context). Fall back to a roofline estimate (PLAS) only for unmeasured shapes. Jet-Nemotron's finding that **decode throughput ≈ f(KV-cache/state bytes)** and LFM2's on-device measurements both say that param count is a poor latency proxy.

---

## 4. Validation data: public model families with configs and scores

| Source | What it gives | Use |
|---|---|---|
| **Pythia** (arXiv:2304.01373) [M] | 70M–12B, same data/order, 154 checkpoints each | Dense reference ladder. Fit E, A, B, α, β with a fixed recipe. |
| **OLMo 1/2/3** (arXiv:2501.00656 for OLMo 2) [M] | Configs, data, checkpoints, evals | Modern dense recipe reference. |
| **DataDecide** (arXiv:2504.11393) [V] | 30k checkpoints, 4M–1B, 25 corpora | Noise floor and rank-transfer statistics between proxy sizes. |
| **SmolLM / SmolLM2 (arXiv:2502.02737) / SmolLM3** [M] | 135M–3B over-trained to 2–11T tokens | Over-trained small dense reference, the Tailord regime. |
| **Qwen2.5/3, Llama 3.x, Gemma 2/3** | Configs (HF `config.json`) and reported scores | Dense + GQA + SWA (Gemma) family offsets. |
| **MoE**: DeepSeek-V2/V3, Qwen3-MoE, OLMoE (arXiv:2409.02060) [M], Ling 2.0, Kimi K2 | Active/total, G, top-k, shared experts | Fit and check the EL multiplier against real MoE vs dense pairs from the same lab. |
| **Hybrids**: Nemotron-H, Falcon-H1, Jamba, Zamba2, Hymba (arXiv:2411.13676), LFM2, Jet-Nemotron, Kimi Linear, Qwen3-Next, MiniMax-01, RecurrentGemma | Mixer ratio, placement, state sizes | Fit the hybrid discount and the long-context term. Several labs publish **matched ablations** (Nemotron-H vs Transformer, Kimi Linear vs MLA, Waleffe 8B) that serve as clean labels. |
| **Open LLM Leaderboard v2** (HF, archived 2025) [M] | Standardized evals (MMLU-Pro, BBH, GPQA, MATH-hard, IFEval, MuSR) for thousands of models | Large but noisy, with fine-tunes and contamination. Use base models only. |
| **Epoch AI** — "Notable/Large-scale AI models" datasets and the Benchmarking Hub [M] | Params, training compute, dataset size, benchmark scores | Covariates for observational-scaling fits (compute, D). |
| **Densing-law reference set** (arXiv:2412.04315) [V] | Two-step N → loss → score reference curves | Converts any model's scores to an "effective parameter count". The ratio to actual params is the target label. |

### How to fit the predictor
1. **Label:** for each public base model *i*, compute `N_eff,i` = the reference-curve params needed to reach its score vector (densing law), or a PC1 capability score (observational scaling).
2. **Features:** `log N_active`, `log N_total`, `log D`, data-recipe era/family (a random effect, which absorbs data quality and the densing time trend), architecture descriptors (mixer fractions, attention-layer count, KV bytes/token, state size, depth, width, d_ff/d_model, GQA group, MoE activation ratio, G, shared experts, positional scheme), and precision.
3. **Model:** a hierarchical Bayesian log-linear model, `log N_eff/N = f_arch(x) + u_family + u_era + ε`, with monotone or shape priors on the architecture terms. Report posterior intervals. This is how to separate "architecture expressivity" from "this lab had better data". **Do not fit a free-form GBM on about 200 models.** It will learn lab identity.
4. **Check against history** with a leave-one-era-out backtest: train on ≤2023 dense models and predict 2024 MoEs, then train on ≤2024 and predict 2025–26 hybrids. Metrics: Spearman ρ on N_eff within a size bucket, and pairwise decision accuracy for same-lab ablation pairs.

---

## 5. Practical budget on one 3090 Ti / A6000

**Compute.** BF16 dense tensor throughput: RTX 3090 Ti ≈ 80 TFLOPS (GeForce: FP32-accumulate at half rate), RTX A6000 ≈ 155 TFLOPS [E, from NVIDIA Ampere whitepaper figures, from memory]. Reference: llm.c trained GPT-2-124M on 10B tokens in ~90 min on 8×A100 [V], which is ≈230k tok/s per A100 (312 TFLOPS). Scaling by peak gives:

| Model (active, non-emb) | 3090 Ti tok/s [E] | A6000 tok/s [E] | 2B tokens on A6000 |
|---|---|---|---|
| 30M | ~200k | ~350k | ~1.6 h |
| 60M | ~110k | ~200k | ~2.8 h |
| 125M | ~55k | ~100k | ~5.5 h |
| 350M | ~20k | ~35k | ~16 h |

(Assumes ~40% MFU with torch.compile + FlashAttention-2, seq 1–2k. Linear-attention/SSM kernels such as fla, mamba-ssm and causal-conv1d reach lower MFU at small widths, so expect 0.6–0.9× these numbers. Measure before planning.) A 3090 Ti has 24 GB, so MoE proxies with many experts must stay under ~1B total params, which is fine at proxy scale.

**Datasets.** **FineWeb-Edu** (arXiv:2406.17557) [M] gives the fastest-moving small-scale signal on knowledge benchmarks (MMLU/ARC). **DCLM-baseline** (arXiv:2406.11794) [M] is more general. A 50/50 mix, or FineWeb-Edu plus ~10% code (The Stack v2 / StarCoder data), plus a fixed **held-out eval shard per domain**. Pre-tokenize once with the target tokenizer (proxy embedding cost dominates below ~50M, so use a 32k–50k vocab and count non-embedding params).

**Budget plan [E].** T2 "rung": 60M active × 1.2B tokens (20 tok/param) plus a 20% cooldown branch at 2.4B. That is about 2–3 GPU-h on an A6000, so **~8–10 candidates per GPU-day**. For the calibration ladder (Section 6.3): 4 sizes (20/40/80/160M) × 3 token multiples via WSD cooldowns × ~12 reference architectures ≈ 2–3 GPU-weeks per GPU, once.

**Noise.** Seed-to-seed loss std at 60M/1B tokens is roughly 0.005–0.01 nats [E; consistent with DataDecide noise analyses]. Differences below ~0.01 nats are not decisions. Use 2 seeds for finalists.

---

## 6. Proposed design: the Tailord expressivity tool (`oops/expressivity`)

### 6.1 Interface
```python
score = expressivity(arch: ArchSpec, budget: TrainBudget, tier: int = 0,
                     context: int = 4096) -> Estimate
# Estimate: {loss_hat, loss_ci, n_eff (dense-equivalent params), task_scores_hat{mmlu,..},
#            recall_score, state_tracking_score, long_ctx_penalty, tier_used, provenance}
```
`ArchSpec` is a per-layer list of `{mixer: attn|gqa|mla|swa(w)|gdn|mamba2|shortconv|..., heads, kv_heads, head_dim, state_dim, ffn: dense(d_ff)|moe(E,k,G,shared), norm, pos}` plus d_model, vocab and precision. It is the same genome the search and the hw latency oracle use.

**Primary quantity:** `n_eff` = the param count of a **reference dense GQA Transformer with the same data recipe and tokens** that reaches the same predicted loss. It is dimensionless when divided by `N_active` ("expressivity ratio"), it is comparable across MoE and hybrids, and it matches how the densing law, EL and the Bian conditional law are stated.

### 6.2 Tiers

**T0 — Analytic prior (µs/eval; used for every search candidate)**
```
L̂ = E + A / N_eff^α + B / D^β
N_eff = N_active_nonemb · M_shape · M_moe · M_mixer · M_prec
  M_shape = exp(-c1·(log(d/d*(N)))^2 - c2·(log(L/L*(N)))^2 - c3·(log(r_mlp/r*))^2)   # Bian-2025-style basin
  M_moe   = EL(activation_ratio, G, C) ^ (1/(1+α/β·…))    # from Ling EL law, converted from compute to params
            with a memory-cap correction per Liew 2026 / Ludziejewski 2025
  M_mixer = Π_layers w(mixer_type, state_bytes)  ~  (1 - Σ f_t·δ_t)                     # linear/SSM discount
            + saturation: δ shrinks once ≥1 full-attn layer per ~6–8 layers present (Waleffe, Nemotron-H, 2507.06457)
  M_prec  = Kumar-2024 effective-param factor for deploy bits
Long-context / recall term (separate output, not merged into L̂):
  R = σ(a·log(KV_bytes_full_attn_layers) + b·log(state_bytes_linear) + c·n_full_attn + …)
```
Initial coefficients come from the literature (Chinchilla refit, EL law, Bian's conditional law). Then **recalibrate on our own T2 ladder** (6.3) and the public-model hierarchical fit (§4). T0 must never be trusted outside its calibrated envelope. Return a large CI when a genome feature is out of distribution (for example, a mixer type never seen in calibration). That makes the search escalate the candidate to T1/T2.

**T1 — Synthetic probes (2–20 GPU-min/eval; top ~5–10% of T0 candidates)**
- MAD suite (6 tasks, fixed small d_model≈128, 2–4 layers per *motif*, using the genome's layer *pattern* tiled down). MQAR at several (keys, seq-len) with **state-size-normalized** accuracy. State tracking: parity, S5, mod-arith at 2× training length. Selective copy / NIAH at 4k–8k.
- Output: `recall_score`, `state_tracking_score` and `mad_score`. These enter as (i) **hard filters** (for example, reject if MQAR < threshold at the target context, a capability gate) and (ii) a **learned correction** `ΔL = g(mad_score − mad_pred(T0))`, fitted on the T2 ladder. MAD's validated correlation is with compute-optimal perplexity [V]. We use it only as a correction because mixing MAD rank with hardware rank is otherwise uncalibrated.

**T2 — Proxy pretraining (2–6 GPU-h/eval; top ~20–50 candidates per GPU target)**
- Width-scaled version of the candidate at 30–150M active with the **same depth pattern / mixer ratios / MoE activation ratio and G**. Hold depth fixed when depth itself is being searched, and scale width only (μP). μP init + a 3-point LR sweep (fixes the 2512.24503 failure mode). WSD schedule with 2 cooldown points (≈20 and ≈80 tok/param) to get the D-slope. Data: frozen FineWeb-Edu/DCLM/code mix and a fixed eval shard.
- Metrics: val loss (primary), per-domain loss, **likelihood-based** MMLU/ARC/HellaSwag (DataDecide: continuous metrics transfer, accuracy does not), RULER-lite at 4k.
- Extrapolate: fit `L(N, D)` with a **shared exponent** (α, β from the calibration ladder) and **arch-specific scale**, i.e. fit only the multiplier `N_eff/N` per candidate. One or two sizes suffice once α and β are pinned (DataDecide: single-scale ranking is as good as multi-scale fits).
- For MoE, report EL at proxy compute and extrapolate with the Ling EL compute-exponent, since EL grows with compute and naive proxies under-rate MoE.

**T3 — Retrofit / distillation (1–5 GPU-days; final 1–3 candidates per GPU)**
- Parent: a strong open base (for example Qwen3-1.7B/4B, Llama-3.2-3B, SmolLM3-3B) that fits the target GPU's VRAM class.
- **Puzzle-style**: BLD-train block variants (GQA k/v ratios, SWA, GDN, short-conv, FFN widths, MoE-ify via upcycling, no-op), score each variant by replace-one KL on a calibration set, then solve a **MIP with the measured per-GPU block latency table** as the constraint. **PostNAS-style**: once-for-all supernet over full-attention placement, scored on retrieval + MMLU-likelihood. Then global KD on 1–10B tokens. At this scale, KD tokens/s on an A6000 for a 3B student with teacher forward is ~5–8k tok/s [E], so 1B tokens ≈ 2 days. Use LoRA/partial-unfreezing to stretch the budget.
- Output: real benchmark numbers, which become **new calibration labels** for T0–T2 (close the loop).

### 6.3 Calibration plan
1. **Reference ladder (one-time, ~2–3 GPU-weeks):** ~12 canonical architectures (dense MHA, dense GQA-4/8, MLA-lite, SWA+global 5:1, GDN:attn 3:1, Mamba2:attn ~10:1, shortconv:GQA LFM2-like, MoE {E=8,k=2}, {E=64,k=4 G=8 + shared}, MoE+GDN hybrid, deep-thin, shallow-wide) × 4 sizes × 3 token multiples. Fit α, β, E and the T0 multipliers. Check T1→T2 correction fits.
2. **Literature anchors:** constrain fits so T0 reproduces published *matched* comparisons within CI. Examples: Kimi Linear ~1.16× compute vs MLA [V], Ling EL ~7× at 3.1% activation / G=12 / 1e22 [V], Nemotron-H-8B ≈ Transformer-8B at matched tokens [V], Waleffe hybrid > Transformer at 8B [M], Morph/Bian 3B vs Llama-3.2-3B [V], Jet-Nemotron-2B vs Qwen3-1.7B [V].
3. **Public-model hierarchical fit (§4)** for the large-N/large-D regime that we cannot reach, with family/era random effects.
4. **Backtest against history:** (a) dense-era only, predict MoE wins (DeepSeek-V2/V3, OLMoE vs OLMo); (b) dense+MoE, predict 2025–26 hybrids (Nemotron-H, Falcon-H1, Qwen3-Next, Kimi Linear, LFM2). Acceptance targets [E]: pairwise decision accuracy ≥ 0.8 on same-lab ablation pairs, Spearman ρ ≥ 0.85 on `N_eff/N` within size bucket, calibrated 80% CIs (coverage 0.75–0.85).
5. **Online recalibration:** every T2/T3 result is appended. Refit T0 nightly. Track per-tier rank correlation with the next tier (T0→T2, T2→T3) as the tool's health metric.

### 6.4 How the search uses it (per GPU)
```
for gpu in targets:
   lat = hw_oracle[gpu]                     # measured per-block decode/prefill tok/s, VRAM
   P0 = NSGA-II over genome, fitness=(T0.n_eff or L̂, lat.tok_s), constraints: VRAM, R≥r_min   # ~1e5 evals
   P1 = T1 on Pareto-front ∪ high-uncertainty points          # ~100–300 evals
   P2 = qNEHVI-BO picks T2 runs from P1 (objectives: L̂_T2, tok_s)   # ~20–50 runs
   P3 = T3 Puzzle-MIP retrofit on best 1–3 (or train from scratch if budget allows)
   append results → recalibrate
```
The uncertainty-aware escalation (T0 CI too wide → T1 → T2) is what keeps cost bounded while handling novel mixers.

### 6.5 Known pitfalls
- **Data vs architecture confounding** in public-model fits. Mitigate with the family/era random effects and same-lab ablation pairs.
- **Long-context and emergent skills** do not show up in short proxies (Qiao 2026). Keep `R` as a separate objective/constraint and do not fold it into loss.
- **MoE under-rated at small compute** (EL grows with C). **Hybrids possibly under-rated on retrieval at short training**, over-rated if only short-context loss is measured.
- **Proxy HPs** (LR) can flip rankings. Always use μP plus a mini LR sweep.
- **Over-training regime:** Tailord models deploy at hundreds of tok/param. Check that α/β fitted near 20 tok/param still hold at 200+ (Gadre 2024), and prefer fitting the ladder at 20–100 tok/param.
- **Quantization interacts with architecture.** Over-trained and outlier-heavy blocks degrade more. Include `M_prec` and evaluate T3 at deploy precision.

---

## 7. References (arXiv IDs)
Scaling laws: Kaplan 2001.08361 · Hoffmann 2203.15556 · Besiroglu 2404.10102 · Porian 2406.19146 · Sardana 2401.00448 · Gadre 2403.08540 · Muennighoff 2305.16264 · Hägele 2405.18392 · Kumar 2411.04330 · Bian 2501.18107 · Bian 2510.18245 · Sun (PLAS) 2602.10377 · Levine 2006.12467 · MobileLLM 2402.14905 · Petty 2310.19956 · Clark 2202.01169 · Krajewski 2402.07871 · DeepSeekMoE 2401.06066 · DeepSeek-V3 2412.19437 · Ludziejewski 2502.05172 · Ling EL 2507.17702 · Ling 2.0 2510.22115 · Liew 2601.08215 · Wan 2603.21862 · Comprehensive MoE law 2509.23678 · Dense vs MoE 2410.05661 · MoE HP scaling 2609.08690 · Kimi K2 2507.20534 · Shen linear scaling 2406.16690 · Waleffe 2406.07887 · Nemotron-H 2504.03624 · MiniMax-01 2501.08313 · Linear-attn hybrids 2507.06457 · Ring-linear 2510.19338 · Kimi Linear 2510.26692 · Qiao 2606.15378 · HydraHead 2606.20097 · Gated DeltaNet 2412.06464 · Ruan 2405.10938 · Densing law 2412.04315 · Bhagia 2412.04403 · Brandfonbrener 2411.12925.

Proxies/NAS: MAD 2403.17844 · Zoology 2312.04927 · Based 2402.18668 · Illusion of State 2404.08819 · Grazzi 2411.12537 · Merrill & Sabharwal 2207.00729 · STAR 2411.17800 · LTS 2203.02094 · Zero-cost proxies 2101.08134 · HAT 2005.14187 · OFA 1908.09791 · FBNet 1812.03443 · μP 2203.03466 · DataDecide 2504.11393 · Proxy LR 2512.24503 · rBridge 2509.21013 · Primer 2109.08668 · Wortsman 2309.14322 · Minitron 2407.14679 · Puzzle 2411.19146 · Flextron 2406.10260 · Jet-Nemotron 2508.15884 · KL-guided hybrid distill 2512.20569 · Distill-then-Replace 2601.11667 · RAD 2505.22135 · LFM2 2511.23404 · Hymba 2411.13676 · EvoPrompting 2302.14838 · Genesys 2506.20249 · ASI-Arch 2507.18074.

Data/models: Pythia 2304.01373 · OLMo 2 2501.00656 · OLMoE 2409.02060 · SmolLM2 2502.02737 · FineWeb 2406.17557 · DCLM 2406.11794 · Epoch AI data hub (epoch.ai/data) · Open LLM Leaderboard v2 (huggingface.co/spaces/open-llm-leaderboard).
