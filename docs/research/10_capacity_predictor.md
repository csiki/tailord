# 10 — Learned Capacity Predictor (graph → capacity, knowledge, benchmarks)

*Research and plan, 2026-11-02. CPU/web only (no GPU used). Builds on `04_expressivity_nas.md` (T0–T3 cascade), `02_llm_architectures.md` §5, the T0 prior and fit (`oops/expressivity/{t0,fit}.py`, `expressivity/data/*`), the IR (`oops/ir/{archspec,opgraph,catalog}.py`, 116 ops) and `docs/user_research/critique_quality.md`.*

> **Confidence legend.** **[V]** checked this pass against the arXiv abstract/HTML or the primary data endpoint. **[S]** seen only in a search-result snippet or a secondary summary; check before quoting. **[M]** well-known paper cited from memory (ID given). **[O]** our own measurement or file in this repo. **[E]** our estimate.

---

## 0. TL;DR

1. **The goal is sound, but the public-model route alone cannot reach it.** Across released LLMs, recipe effects are 3–10× in compute terms: data filtering, data mix, mid-training, distillation and post-training. Architecture effects inside the modern design space are about 1.1–2×. MoE leverage is the one large exception. Our own T0 fit puts the recipe trend at **τ ≈ 1.02 log-N_eff per year (≈ 2.8×/yr)** and family scatter at σ ≈ 0.35–0.5 log units [O]. Typical architecture terms are 0.1–0.6 log units. That is why T0 reaches **in-sample ρ = 0.96 but held-out ρ = 0.50–0.70**, no better than a params-only baseline (0.45–0.75) [O, `backtest_results.json`]. No graph encoder fixes an identification problem. More flexible models on ~240 confounded points will learn lab identity instead.
2. **So the predictor has to be trained mostly on clean labels**, and the public data is used for what it can identify:
   - **(a) clean labels:** our own controlled proxy ladder (same data, tokenizer, tokens and μP; 150–400 runs total);
   - **(b) published controlled sweeps:** Bian 2025 >200 models, PLAS 170, Gemstones >4,000 checkpoints, LLMForge 2,053, DataDecide, the 2507.06457 hybrid grid, plus the same-lab ablation anchors (25 → 60+);
   - **(c) public observational data**, ~240 → 600–1,000 base models. It is used only through a hierarchical model with recipe, lab and era random effects. It pins the large-N/large-D end and the score links, not the architecture terms.
3. **Model = physics prior + learned residual + calibrated uncertainty:**
   `log N_eff = log N_act + T0(x) + g_θ(G) + u_recipe + u_lab + u_era + ε`.
   - `g_θ` is a small encoder over a **schedule-free capacity graph** lowered from `ArchSpec`/`OpGraph`. Node features are **op descriptors** computed from the catalog formulas (params, FLOPs, state/KV bytes, mixing class, receptive field, gating, precision), not one-hot op IDs, so it can extrapolate to unseen ops.
   - Uncertainty comes from a deep ensemble, then split-conformal calibration per size bucket and arch class.
   - Outputs:
     - proxy-budget loss;
     - `n_eff`;
     - per-domain scores (knowledge, math, code, long-context recall, state tracking) through per-domain link functions;
     - an epistemic/aleatoric split for active learning.
4. **Capacity is invariant to schedule; numerics are not.** A megakernel, fusion or tiling variant must map to the *same* capacity-graph hash; this is enforced by unit tests. Precision, accumulation width, state dtype and approximate nonlinearities are explicit node attributes, each with a fitted per-tensor-class N_eff factor anchored on our own GPTQ/RTN/QAT measurements.
5. **Joint loop:**
   - **search:** NSGA-II over the genome, with sim3 time as an exact-ish objective and the predictor as the capacity objective.
   - **proxy-run selection:** a cost-aware multi-fidelity qNEHVI acquisition picks which candidates get real proxy training (T1 probes → 30–60M → 150M → 400M). The predictor's epistemic σ drives the choice.
   - **local budget:** ≈ 2–3 A6000-h per 60M × 1.2B-token run [04 §5], so 150–300 runs ≈ 3–6 GPU-weeks on two shared GPUs.
   - **cloud alternative:** the same work costs roughly $300–1,000 on rented H100s [E]. Recommended for the calibration ladder.
6. **Realistic acceptance gates.**
   - **Clean labels** (our own ladder, held-out architectures): within-bucket Spearman ≥ 0.85 and pairwise ≥ 0.8 on pairs separated by > 2σ_seed.
   - **Same-lab anchors** (held out): pairwise ≥ 0.8.
   - **Public time-split backtest** (2025-07 → 2026-10 releases): ≥ 0.85 within bucket *is likely above the noise ceiling*. The gate there is "beat params+tokens+year by ≥ 0.05 ρ with 80% CI coverage 0.75–0.85". The 0.85 figure is reported as a stretch target, alongside a measured noise ceiling.

---

## 1. Why T0 failed at ranking, in numbers

| Backtest (from `expressivity/data/backtest_results.json`) [O] | n test | ρ weighted | ρ baseline (params+tokens) | pair acc. (DB pairs) | CI80 coverage |
|---|---|---|---|---|---|
| dense < 2024 → MoE (literature EL prior) | 34 | 0.50 | 0.45 | 1.00 (n = 9) | 0.79 |
| dense (all years) → MoE | 34 | 0.54 | 0.57 | 0.97 (n = 162) | 0.82 |
| dense+MoE → 2025–26 hybrids | 20 | 0.70 | 0.75 | 0.85 (n = 85) | 0.80 |
| in-sample (all) | 183 | 0.96 | 0.92 | — | 0.89 |

Reading:
- Calibration is fine (coverage ≈ 0.8). Ranking is not: the CI is ±1 log unit, wider than the architecture effects being ranked.
- Pairwise accuracy on same-lab pairs is high (0.85–1.0). Same-lab differencing removes most of the recipe, so this is where architecture signal is identifiable.
- The 10–30B MoE bucket (ρ ≈ 0.48) and the >30B bucket (ρ ≈ 0.2–0.3) are where recipe and post-training dominate.

**Effect-size comparison (literature).**

| Factor | Size of effect | Source |
|---|---|---|
| Data filtering (DCLM) | Choice of filter model alone moves 7B MMLU 35 → 44% at fixed compute. DCLM-7B reaches +5 pp MMLU vs Llama-2-7B at ≈ 7× less compute. | DCLM 2406.11794 [S] |
| Data filtering (FineWeb-Edu) | Matches Matrix's MMLU with ≈ 10× fewer tokens. | FineWeb 2406.17557 [S] |
| Benchmark-targeted selection (BETR) | ≈ 2.1× compute multiplier over DCLM-baseline, 4.7× over unfiltered. | [S] |
| Pretraining data vs other factors | Data sets the loss-to-loss trend. Architecture (Llama vs Mamba), tokenizer and HPs have "limited impact". | Mayilvahanan et al. 2502.12120 [V] |
| Cross-release progress | Capability density doubles every ≈ 3.3–3.5 months (mostly recipe). | Densing law 2412.04315 [V in 04] |
| Algorithmic progress, 2012–23 | Compute-equivalent gain ≈ 22,000× [S], with the Transformer ≈ 2 years of progress. Small-scale ablations of later innovations explain < 10×; most is the scale-dependent LSTM → Transformer shift. | Ho et al. (Epoch 2024) [S]; Gundlach et al. 2511.21622 [S] |
| Hybrid mixers | Kimi Linear ≈ 1.16× compute vs MLA. Olmo Hybrid 1.3–1.9× tokens (2× on MMLU). | [V in 04] |
| Layout and shape | Gemma 3 local:global PPL is flat from 1:1 to 7:1. Shape is a flat basin (Kaplan; Bian: same accuracy, up to 3.5× latency spread). | [V in 04] |
| MoE | EL ≈ 7× at 3.1% activation (Ling). Strongly scale-dependent. | [V in 04] |
| Benchmark noise | Contamination: GSM8K → GSM1k drops up to 8% (NeurIPS) / 13% (v1) for some families. Harness and prompt offsets: our fit uses σ_h = 0.4 logits, σ_score = 4 pts. | Zhang et al. 2405.00332 [V]; [O] |

**Conclusion.**
- Across public models, the architecture signal-to-noise ratio is ≈ 0.2–1 per model.
- Ranking 13 MoEs inside one size bucket needs SNR ≫ 1. That only comes from (i) controlled pairs (differencing) or (ii) our own controlled training.
- Downstream scaling is itself unreliable in 61% of tasks (Lourie et al. 2507.00885 [V]: only 18/46 tasks scale smoothly). Benchmark-level targets therefore need per-domain links and wide CIs; loss is the primary target.

---

## 2. Literature

### 2.1 Table

| Paper (ID) | Year | Method | Data size | Reported accuracy | Relevance to us |
|---|---|---|---|---|---|
| **NAS-style predictors** | | | | | |
| Wen et al., Neural Predictor (1912.00848) [M] | 2019 | GCN regressor on cell DAG; cascade filter | 172 labels (NB-101) | Matches regularized evolution with far fewer samples | Few-label regime is our regime; GCN over op DAG |
| BANANAS (1910.11858) [M] | 2019 | Path encoding + MLP ensemble + Thompson/ITS BO | NB-101/201 | SOTA BO at the time; ensembles give usable σ | Ensembles for uncertainty; path features |
| GATES (2004.08514) [M] | 2020 | Gated encoder that models information flow (ops as transforms on flow) | NB-101/201 | Higher Kendall τ than GCN/LSTM encoders at small label counts | Flow-aware encoding of residual stream |
| BRP-NAS (2007.08668) [M] | 2020 | GCN, binary-relation (pairwise) ranking + latency predictor, transfer | NB-201, ~100s labels | Ranking loss beats regression for top-k | Use a pairwise loss; anchors are pairs |
| White et al., How powerful are predictors (2104.01177) [V] | 2021 | Benchmark of 31 predictors (LCE, weight sharing, supervised, zero-cost) | NB-101/201/301, NLP | Best family depends on init/query budget; combinations win | Our cascade = combine T0 + probes + LCE + learned |
| NAS-Bench-Suite-Zero (2210.03230) [S] | 2022 | 13 zero-cost proxies × 28 tasks | — | Proxies are inconsistent across spaces; #params/FLOPs is a strong baseline | Do not use ZC proxies as capacity |
| TA-GATES (NeurIPS 2022) [V title] | 2022 | Encoding that mimics training dynamics of parameterized ops | NB-101/201/301 | Better than GATES (paper tables) | Idea: "training-analogous" message passing |
| NAR-Former (2211.08024) / V2 (2306.10792) [V/S] | 2023 | Tokenized op+topology, transformer encoder; V2 universal | NB-101/201 | NB-201 Kendall ≈ 0.90 (aggregator, [S]) | Sequence encoder of layer tokens |
| FlowerFormer (2403.12821) [V] | 2024 | Flow-aware graph transformer (forward + backward passes) | NB-101/201/301/ASR/Graph | Beats NAR-Former/TA-GATES in its tables | Candidate L2 encoder |
| NN-Former (2507.00880) [S] | 2025 | Revisits graph structure (sibling nodes) for accuracy+latency | NB + latency sets | Improves accuracy and latency prediction | Joint accuracy/latency encoder idea |
| ONNX-Net / ONNX-Bench (2510.04938) [V] | 2025 | Text description of any ONNX graph → LLM-based surrogate; zero-shot across spaces | > 600k (arch, acc) pairs | "Strong zero-shot" (no number in abstract) | Universal descriptor idea; vision-only labels |
| ZeroLM (2503.18646) [S] | 2025 | Weight-statistics proxy for Transformer LMs | FlexiBERT, GPT-2 spaces | ρ 0.76 / τ 0.53; prior ZC proxies < #params on Transformers | Confirms ZC proxies fail on LMs |
| **LLMForge / Forge-Former (2605.17653)** [V] | 2026 | Transformer encoder, one token per layer, L1 on val loss; NSGA-II with HW models | **2,053 archs × 655M tokens** (1,642 train / 411 test), attention-variant space | **Spearman 0.754, Kendall 0.582** (RF 0.538, MLP 0.345) | **Closest modern analogue.** Even 1.6k clean labels in a narrow space give ρ ≈ 0.75 on random pairs: structure matters and priors are needed |
| **LLM-specific: laws and regressors** | | | | | |
| Bian et al., conditional scaling law (2510.18245) [V in 04] | 2025 | Chinchilla + d_model/N^γ, r_mlp, GQA terms; search | > 200 models, 80M–3B, 8–100B tok | 3B searched model: +42% throughput vs Llama-3.2-3B at better accuracy | Template for shape terms; clean sweep data |
| PLAS (2602.10377) [V] | 2026 | Loss as explicit function of arch HPs + roofline latency; Pareto | 1,942 screened, **170 trained × 10B tok** | −19.4% WikiText PPL at Qwen2.5-0.5B latency | Same loop as ours on Jetson Orin |
| Wan et al., holistic MoE laws (2603.21862) [V in 04] | 2026 | 3-constraint MoE law, two-phase search | > 670 models | — | MoE term structure |
| Ling EL (2507.17702) [V in 04] | 2025 | Efficiency leverage power laws | ~300 runs | EL ≈ 7× predicted and confirmed | Current T0 MoE term |
| Gemstones (2502.06857) [S] | 2025 | Width × depth suite; convex-hull fits | > 4,000 ckpts, ≤ 2B | Prescriptions sensitive to shape/LR/cooldown choices | Free clean labels for shape terms |
| Observational scaling (2405.10938) [V] | 2024 | Low-rank capability space; family-specific compute efficiency | ~100 models | Predicts emergent/agentic from simpler benchmarks | Family efficiency = our u_family |
| Sloth (2412.06540, NeurIPS 2025) [V] | 2024–25 | Latent skills; family-specific efficiency; 1 model per new family | 12 benchmarks, OLL v1/v2 | Lower MAE than FLOPs laws (summary [S]) | Multi-output skill head; family random effects |
| Cai et al., latent-variable scaling (2512.06553) [V] | 2025–26 | Hierarchical latent family variable + observables; identifiable estimator | OLL v1/v2, 12 benchmarks | n/r in abstract | Statistically grounded version of our fit |
| Choshen et al., Hitchhiker's guide (2410.11840) [S] | 2025 | Meta-analysis of scaling-law estimation | many public families (count not checked) | A single model of a new family + others' exponents predicts well; intermediate checkpoints improve fits; one bad model can wreck a fit | Use checkpoints; robust losses |
| Wang et al., From Parameters to Performance (2509.18136, EMNLP 2025) [V] | 2025 | RF/GBM/kNN on HF config fields + date | ~160k configs, **~6k with scores** | RF R²: MMLU 0.81, ARC 0.75, GSM8K 0.70, TruthfulQA 0.58 | Largest config↔score DB (HF `DX0369/LLM-Structure-Performance-Dataset`). R² is mostly size + date, not arch |
| Wu & Tang, Performance Law (2408.09895) [V] | 2024 | Closed-form MMLU from layers, width, d_ff, tokens | Small (≈ 10 models) [S] | "Quite accurate" (no metric in abstract) | Anti-pattern: tiny-N fit |
| Owen (Epoch), predictability (2401.04757) [S] | 2024 | Compute-based benchmark forecasting | Many public models | Aggregates are predictable; single tasks noisy | Predict aggregates/domains, not single tasks |
| Lourie et al. (2507.00885, EMNLP-F 2025) [V] | 2025 | Meta-analysis of downstream scaling | 46 tasks | Only 39% scale predictably | Loss first; wide CIs on tasks |
| Mayilvahanan et al., LLMs on the line (2502.12120, ICML 2025) [V] | 2025 | Loss-to-loss laws vs data/arch/tokenizer/HPs | Many trained models | Data dominates; architecture limited | Explains our confounding |
| DataDecide (2504.11393) [V in 04] | 2025 | 25 corpora × 4M–1B, 30k ckpts | 30k | 150M ranks the 1B winner ≈ 80% | Noise floor + proxy transfer stats |
| Snell et al., emergence via finetuning (2411.16035) [M] | 2024 | Predict emergence from finetuned small models | — | Predicts emergence point a few × earlier | Optional finetune-probe fidelity |
| Brandfonbrener (2411.12925), Bhagia ladders (2412.04403) [M] | 2024 | Loss → task links, model ladders | — | Two-step loss → accuracy works for many tasks | Link functions per domain |
| **LLMs as predictors** | | | | | |
| LLM-PP (2310.16712, ACL-F 2024) [V] | 2023 | GPT-4 prompted with arch + demos; distilled to MLP | MT archs (HAT space) | SOTA MAE, slightly worse rank corr. | Cold-start prior only |
| EvalCast (2509.20645) [V] | 2025 | LLM predicts scores from text descriptions | 2,290 pairs | Regression "remains challenging"; pairwise OK in matched settings | LLMs are weak rankers of arch |
| ArchPilot (2511.03985) [S] | 2025 | LLM-agent arch generation + proxy eval, ridge-combined proxies | — | — | Proposal generator; scoring is still proxy training |
| **Learning curves and multi-fidelity** | | | | | |
| LC-PFN (2310.20447, NeurIPS 2023) [V] | 2023 | PFN transformer for Bayesian learning-curve extrapolation | 10M synthetic curves; 20k real | ≈ MCMC quality, 10,000× faster; 2–6× early-stopping speedups | Early-stop proxy runs |
| ifBO / FT-PFN (2404.16795, ICML 2024) [V] | 2024 | In-context freeze-thaw BO | HPO benchmarks | 10–100× faster than DGP/ensembles; SOTA | Pause/resume proxy runs |
| Hägele (2405.18392), multi-power law (2503.12811) [M] | 2024–25 | WSD cooldowns; loss-curve law across LR schedules | — | Predict final loss from partial runs | Many D points per run |
| Klein et al. (2003.10865) [M]; MOBO latency NAS (2106.11890) [S]; ADMIRE-BayesOpt (2508.11551) [S] | 2020–25 | Multi-fidelity / multi-objective BO; MF-BO over proxy sizes (1M–7B) for data mixtures | ADMIRE: 460 runs released | — | Template for cost-aware acquisition |
| **Weights and spectra** | | | | | |
| Spectral signatures (2607.03377) [V] | 2026 | HT-SR weight spectra as data-free capability proxy | Large corpus (n/r) | Tracks broad trends (no numbers in abstract) | Optional feature for public models (needs weights → disk) |

### 2.2 What carries over
1. **Pairwise or ranking losses beat regression for selection** (BRP-NAS, FlowerFormer/LLMForge training objectives). Our anchors are pairs, so the loss is a mix: regression on clean ladder losses, pairwise logistic on anchors, ordinal on public within-family orderings.
2. **Encoders over op graphs help, but only within a well-sampled space.** Published τ ≈ 0.6–0.9 comes from 10³–10⁵ labels in one space. With 10² labels across heterogeneous spaces, a prior (T0) plus a low-capacity residual is the safer design. The encoder earns its keep only as clean labels accumulate.
3. **Zero-cost proxies fail on Transformers** (ZeroLM: worse than param count). Excluded.
4. **LLM-as-predictor ranks poorly** (LLM-PP, EvalCast). It is used only for (i) proposing priors and descriptors for a new op before any data exists, and (ii) mutation proposals in the search.
5. **Family efficiency is the dominant latent factor** (observational scaling, Sloth, Cai et al.). Model it as a random effect with an informative prior, never as fixed effects (≈ 1 parameter per 2–5 models otherwise).
6. **Learning-curve extrapolation plus WSD cooldowns** makes each proxy run worth several labels (multiple D points). Freeze-thaw lets the loop stop losers early.

---

## 3. Data: sources, assembly and realistic size

### 3.1 Structure (CPU only, no weight downloads)
- **HF `config.json`** via `oops/ir/hf.py` / `archspec_compat.hf_to_archspec`. These cover 241 models today. Extend the adapters to the families the catalog already knows: Mamba2/NemotronH, Falcon-H1, LFM2, Jamba, Zamba2, GLM, Hunyuan, MiniMax, DeepSeek-V2/V3/V3.2-DSA, Kimi Linear, Qwen3-Next/3.5/3.6/3.8, Ling 2.0, Gemma 3/4, Phi, SmolLM3, OLMo 3/Hybrid.
- **safetensors headers.** Use an HTTP range request for the first 8 bytes plus the JSON header, so each model costs kilobytes. This gives exact per-tensor shapes and dtypes. Use it to check parameter counts by tensor class (`param_check_ratio` already exists), to detect tied embeddings, MTP heads, shared experts and n-gram tables, and to record the release precision.
- **Canonicalization.** Map every model to `ArchSpec` and then to the capacity graph (§4). Reject a model if the parameter-count check fails by more than 3%.

### 3.2 Labels

| Source | What | Realistic yield (base models with known structure) | Notes |
|---|---|---|---|
| Our DB (`scores.parquet`) [O] | 5,256 rows, 152 harness IDs, 14 benchmarks | 241 models (183 fit-usable) | Tech-report tables with harness IDs: keep as the core |
| Open LLM Leaderboard v2 `open-llm-leaderboard/contents` [V] | 4,576 rows, one harness (IFEval, BBH, MATH-L5, GPQA, MuSR, MMLU-Pro) | ~300–600 *pretrained* base models after filtering type = pretrained, no merges/fine-tunes, config resolvable [E] | Single harness is valuable: removes h_h noise. Leaderboard archived |
| OLL v1 archive (`open-llm-leaderboard-old`) [S] | ARC/HellaSwag/MMLU/TQA/Wino/GSM8K, older models | +200–400 base models (2023–24) [E] | Saturated/contaminated; low weight |
| Epoch AI Benchmarking Hub + AI-models DB [S] | Epoch-run and external evals, CC-BY; params, training compute, dataset size | Covariates (D, C) for most notable models; few small bases | Best source for `train_tokens`/compute |
| Wang et al. HF dataset (2509.18136) [V] | ~6k config+score entries | Overlaps OLL; dedupe | Quick bootstrap; check provenance |
| OpenCompass, HELM, LiveBench, LMArena, Artificial Analysis [M] | Mostly chat/instruct and frontier models; AA and LiveBench are post-trained | Use for the *post-training head* only | Post-training confound; API terms |
| Controlled sweeps: Pythia, OLMo 1–3, DataDecide, Gemstones, Bian, PLAS, LLMForge, Falcon-H1 tables, 2507.06457 hybrid grid, MAD-lab | Same-recipe families | 10³–10⁴ clean (arch, D, loss) points, mostly dense/shape; few hybrids/MoE | **Most valuable public data.** Release status of Bian/PLAS checkpoints to be checked |
| Anchors (`anchors.yaml`) [O] | 25 same-lab ablation sets (≈ 41 pairs) | Grow to 60–80 pairs from tech reports (Kimi, Qwen, MiniMax, NVIDIA, Ant, Olmo, Falcon, StepFun, Xiaomi) | Labels are *differences*: recipe cancels |

**Expected v2 dataset:** ≈ 600–1,000 base models with structure, ≈ 10–20k score rows, ≈ 60–80 anchor pairs, ≈ 10⁴ public sweep points, plus our own ladder (§7). Observational labels will still be ≈ 70% dense attention. Hybrids and MoE stay thin (≈ 100–150 models).

### 3.3 Metadata to encode (recipe descriptors)
- **tokens:** `train_tokens`, with `tokens_known` ∈ {reported, estimated, unknown}. Unknown is modeled as a latent variable with a prior from era/lab.
- **data lineage tags:**
  - public corpus ∈ {Pile, RedPajama, Dolma, FineWeb, FineWeb-Edu, DCLM, Nemotron-CC, proprietary};
  - code/math fraction if reported;
  - synthetic fraction;
  - mid-training/annealing flag;
  - long-context extension tokens;
  - distillation from a larger teacher (logit or synthetic);
  - pruned/derived-from (`derived` column).
- **tokenizer:** vocab size and tokenizer family. Loss is not comparable across tokenizers, so bits-per-byte is used for our own runs.
- **post-training:** none / SFT / RLHF / RL-reasoning. The base-model head is trained only on base rows; a separate offset head handles post-trained rows.
- **release precision** and whether the published scores were run at that precision.
- **harness:** `harness_id`, shots, CoT flag. Keep the existing h_h random effect.

### 3.4 Label noise and contamination handling
- Per-row σ_score (≈ 4 pts) plus a harness random effect.
- Heavy-tailed likelihood (Student-t) so that single outliers do not dominate. Choshen et al. show one bad model can wreck a fit.
- Down-weight contamination-prone benchmarks (GSM8K, HumanEval, MMLU after 2024). Prefer MMLU-Pro, BBH, MATH-L5 and GPQA from OLL v2 (one harness).
- **Family contamination effect:** a per-family-per-benchmark random slope, so that "Mistral/Phi overfit GSM8K" [V] does not leak into architecture coefficients.
- **Primary label on public data:** a *latent capability per domain* (Sloth-style factor model), not single benchmarks.

---

## 4. Representation

### 4.1 Three levels, all derived from `ArchSpec` (one source of truth with the simulator)
1. **L0, summary vector.** The current T0 `features()`: about 20 features (log N_act, log N_tot, log D, MoE a and G, mixer fractions, f_glob, SWA scale, gate, bits, mode). These are the baseline inputs and the prior mean.
2. **L1, layer-token sequence.** One token per layer slot, each the concatenation of:
   - mixer descriptor + channel-mixer descriptor;
   - depth fraction ℓ/L;
   - residual/parallel flag;
   - precision of each tensor class.

   Encoder: a 2–4 layer transformer (LLMForge/NAR-Former style) with mean+attention pooling. This is cheap, captures placement (Jet-Nemotron: placement matters per task) and handles variable depth.
3. **L2, capacity graph.** Lower with `opgraph.lower(spec, Step("prefill", tokens=T))`. Prefill is used because decode-specific nodes are schedule artifacts.
   - **Collapse:** pure layout nodes (reshape, cast, KV-write) are removed. Per-expert nodes merge into one MoE node with attributes (E, k, f_e, shared), which gives expert-permutation invariance.
   - **Edges:** data flow plus explicit residual-stream edges.
   - **Encoder:** flow-aware GNN (GATES/FlowerFormer style: messages follow the residual stream, so a node's contribution is a transform on the flowing representation).
   - **Use:** L2 is used only if it beats L1 on the clean ladder. With ≤ 300 clean labels L1 will probably suffice [E].

### 4.2 Op descriptors (generalization to unseen ops)
Each catalog op (116 ops in `ir/catalog.yaml`) gets a fixed-length descriptor computed from its formulas at the node's hyperparameters, normalized by d_model. **The encoder never sees the op name.** An optional learned op-ID embedding is applied with ≥ 50% dropout, so that a new op falls back to its descriptor.

| Group | Fields |
|---|---|
| Size | params/d², active_params/d², FLOPs/token/d² at t ∈ {1k, 32k} |
| Memory | cache bytes/token/d (KV), fixed state bytes/d² (recurrent), effective memory = min(t, W)·d_kv or n·d_k·d_v |
| Mixing class | one-hot over {softmax-global, softmax-local, sparse-topk, linear-additive, linear-delta, SSM-diagonal, conv, identity, channel-only} |
| Receptive field | log(window or ∞); recurrent decay type {none, scalar, channel}; delta-rule flag; negative-eigenvalue flag |
| Gating and positional | output gate, input gate, qk-norm, RoPE fraction/θ, NoPE |
| Expressivity class flags | TC0-bounded vs can-track-S5 (Grazzi/Merrill), from the catalog `quality`/`evidence` notes; manual, ~10 bits |
| Routing | E, k, f_e/d, shared, granularity G, activation ratio, zero-experts |
| Numerics | weight bits per tensor class, mode {bf16, PTQ-RTN, PTQ-GPTQ, QAT}, group size, accumulation {fp16, fp32}, state dtype, approximations (exp LUT, fast rsqrt) |

**Out-of-distribution handling:**
- Every prediction carries an OOD score: Mahalanobis distance of the descriptor and pooled embedding to the training set, plus ensemble disagreement.
- Above a threshold, the search escalates the candidate to T1/T2 (as in 04 §6.2). The predictor's mean is never trusted there.

### 4.3 Invariances and what is *not* capacity
- **Schedule invariance.** Megakernel vs CUDA graph, fusion, tiling, pre-gated routing (computed earlier, mathematically identical) and expert residency must all give one capacity hash.
  - Test: `capacity_hash(lower(spec_a)) == capacity_hash(lower(spec_b))` for every schedule variant the simulator enumerates.
  - Pre-gating that *changes the math* (the router reads the previous layer) is an architecture change and gets a node.
- **Numerics are capacity.** Instruction-level variants that change arithmetic are modeled; all others are ignored:
  - int4 vs int8 weights;
  - fp16-acc16 vs fp32 accumulation;
  - fp16 vs fp32 GDN state;
  - LUT-3b dequant;
  - approximate softmax/exp.

  Model: `log N_eff += Σ_classes w_c · φ_mode(bits_c)`, where w_c is the tensor class's share of sensitivity. This is Kumar-style (2411.04330 [M]) per class rather than global.
  - Initial coefficients come from our measurements [O]: GPTQ-int4 Qwen3.5-4B ΔNLL +0.021 ≈ ×0.77 effective params; RTN-int4 fails; int8 passes; int4 LM head lowers MTP acceptance 0.88 → 0.80. T0 has γ_qat = 1.99 and γ_ptq = 2.68.
  - The ablate-the-parent tables (PLAN v3 §2.6) give per-layer sensitivities for retrofit candidates.
  - **Over-training interaction:** PTQ damage grows with tokens/param (Kumar [M]; "low-bit favors undertrained" 2411.17691 [M]), so φ takes log(D/N) as an input.
- **Width-scale equivariance.** Descriptors are normalized by d and d². μP proxies keep HPs transferable, so a width-scaled proxy shares the residual g_θ (only N changes). This is what makes proxy → target transfer a single shared function.

### 4.4 Retrofit candidates (T3 link)
For candidates derived from a parent (Track A), the most informative feature is the parent's measured capacity plus the sum of per-block deltas from ablation/BLD (Puzzle). The predictor takes `parent_neff` and `Σ Δ_block` as inputs, with a learned correction for non-additivity. That correction is fit on our own retrofit results as they arrive.

---

## 5. Model

### 5.1 Structure
```
z_i       = log N_act,i + T0(x_i; θ_T0) + g_φ(G_i) + u_recipe(r_i) + u_lab(l_i) + u_era(t_i) + ε_i      (latent log N_eff)
L_i(D)    = E + A·exp(-α z_i) + B·D_eff,i^-β ,  D_eff = D · ρ(recipe)                                     (loss at budget)
c_i,k     = a_k·z_i + b_k·log D_i + h_k(G_i)        k ∈ {knowledge, math, code, recall, state}           (domain capabilities)
s_r       = floor_b + (1-floor_b)·σ(κ_b·c_i,k(b) + h_harness + v_family×bench)                             (benchmark rows)
```
- **g_φ:** residual encoder (L1 or L2), heavily regularized: weight decay, small width, output scale prior N(0, 0.3²).
  - Trained so that `g ≈ 0` when evidence is absent (residual-on-prior).
  - The analytic T0 keeps its role as the prior mean, so the model degrades gracefully to T0.
- **h_k:** domain-specific heads. Recall uses descriptor aggregates (global-attention count, KV width, state bytes) and the existing `recall_score`. State tracking uses the expressivity-class flags. Knowledge leans on total params; Kimi K2 / Engram evidence says knowledge tracks total/table params, reasoning tracks active.
- **Random effects:** partial pooling (Gaussian priors with the current σ_family = 0.35–0.5, σ_year = 0.15–0.2, σ_h = 0.4 as starting values).
  - At prediction time, *our own* candidates get `u_recipe = u_ours`, estimated from our ladder.
  - Public-model random effects are nuisance terms and are never transferred to candidates.
- **Fit:** MAP/variational with JAX or PyTorch on CPU. ~10³ models and ~10⁴ rows fit in minutes.
  - Losses: Gaussian/Student-t on ladder losses; Bernoulli-logit pairwise on anchors (difference of z); ordinal on within-family size orderings; binomial on benchmark rows.
- **Baselines** (each must be beaten, or the more complex model is dropped):
  - B0 params + tokens + year;
  - B1 current T0 fit;
  - B2 TabPFN-v2 on L0 features (strong small-tabular regressor with native uncertainty; Hollmann et al., *Nature* 2025 [M]);
  - B3 GBM on L0 with group-by-lab CV.

### 5.2 Uncertainty and calibration
- **Epistemic:** a deep ensemble of 5–10 members over (g_φ, random seeds, bootstrap by lab), plus T0 parameter covariance (`arch_cov` already exists).
- **Aleatoric:** σ_seed for ladder losses (≈ 0.005–0.01 nats [E]), σ_score, σ_harness.
- **Calibration:** split-conformal on held-out groups. Mondrian per (size bucket × arch class × fidelity) gives a coverage guarantee under exchangeability within each cell. Report CI80 and CI95.
- **Active learning** uses epistemic σ only; aleatoric noise cannot be reduced by training a candidate.

### 5.3 Validation protocol (no leakage)
- **CV design:** group k-fold by lab and by family. Time-split for public data. Leave-one-anchor-set-out for anchors. Leave-one-arch-class-out for OOD tests (e.g., train without any Mamba models and predict Mamba).
- **Metrics:** within-bucket Spearman, pairwise accuracy on pairs with |Δ| > 2σ_noise (ties scored separately), MAE in nats/points, CI coverage, and **regret@k**: the true rank of the predictor's top-k among proxy-trained candidates.
- **Noise ceiling:** for each test set, estimate the best achievable ρ given label noise (simulate labels from the noise model around the truth). Gates are reported against the ceiling.
- **Pre-registered prospective test:** before a new base model's scores are published (or before we evaluate it), log the prediction with a timestamp in `expressivity/data/prereg.jsonl`. This is the only fully honest backtest.

---

## 6. Joint optimization loop with the simulator

```
genome g ──► ArchSpec ──► validate (VRAM, rules) ──┬─► sim3/perf: t_decode, t_prefill, VRAM, tps(ctx, N agents)   [µs–ms, ±7–13%]
                                                  └─► capacity graph ─► predictor: μ, σ_epi, σ_ale, OOD per output  [ms]
NSGA-II over g (objectives: tps ↑, μ_capacity ↑ (or LCB), constraints: recall ≥ r_min, VRAM)   ~1e5 evals/round
        │
        ▼  candidate pool P = near-front (within 2σ of the front) ∪ high-σ_epi ∪ OOD
cost-aware MF-qNEHVI picks a batch (8–16) over fidelities:
        T1 probes (MQAR/S5/MAD, GPU-min)  →  T2a 30–60M × 1–2B tok  →  T2b 150M × 3B  →  T2c 400M × 8B (cloud)
        acquisition = ΔHV(front | sample) / cost(fidelity),  using the predictor's multi-fidelity correlation
        │
        ▼  run (LC-PFN early stop / freeze-thaw), harvest WSD cooldown points  →  append labels  →  refit (minutes, CPU)
repeat until: predictor ρ vs held-out proxy truth ≥ gate, and HV gain per round < 2%
```

**Notes:**
- **Speed objective.** The simulator is the speed objective as-is (PLAN v3 gate: ≤ 8% end-to-end, rank ρ ≥ 0.9 near the front). Capacity is the uncertain axis, so acquisition concentrates there.
- **Goodhart guard.** The optimizer will find regions where g_φ is wrong. Mitigations:
  - optimize a lower confidence bound (μ − 1σ) during exploitation;
  - limit search to a trust region of descriptor space covered by labels (OOD score);
  - require that no candidate is *accepted* without a measured proxy.
- **Joint arch × megakernel.**
  - Capacity is schedule-invariant, so the search factorizes: for each architecture, sim3 searches schedules (megakernel partition, fusion, precision placement under Δt ≤ 2%).
  - Only numerics choices feed back into capacity, through the precision attributes.
  - This makes the inner schedule search a pure speed problem and the outer search a two-objective problem.
- **Multi-fidelity correlation.** The predictor has a fidelity input (proxy N, D). Its cross-fidelity structure is learned from ladder rungs evaluated at several sizes.
  - μP plus shared exponents (04 §6.2) means most candidates need only the cheapest rung.
  - MoE (EL grows with compute) and long-context/recall (emerges late, Qiao 2026) need a higher rung before acceptance.

### 6.1 How many proxy runs, and what they cost [E]
- **Cost per run.** 60M-active × 1.2B tokens ≈ 4.3e17 FLOPs ≈ 2–3 h on the A6000 (≈ 40% MFU; 04 §5). On the 3090 Ti it is ≈ 1.7× slower stock, ≈ par if gpu-unlock lands. Linear/SSM kernels run at 0.6–0.9× that speed.
- **Calibration ladder (Phase P3):** 12 reference architectures × 4 sizes (20/40/80/160M) × 3 D points via WSD cooldowns, plus 2 seeds on 4 architectures. That is ≈ 60 runs-equivalent ≈ 2–3 GPU-weeks on one GPU (04 §6.3).
- **Random/Sobol space-filling set:** 60–100 architectures at 30–60M (the clean training set for g_φ) ≈ 1.5–2.5 GPU-weeks.
- **Active-learning rounds:** 3–5 rounds × 12–24 runs ≈ 50–120 runs ≈ 1.5–3 GPU-weeks.
- **Total:** ≈ 150–300 proxy runs, ≈ 5–8 GPU-weeks. On two GPUs where the A6000 is shared and the 3090 Ti is mostly busy with kernel work, that is ≈ 2–3 calendar months.
- **Cloud option (recommended for P3 + Sobol):**
  - A 60M × 1.2B run is ≈ 0.4–0.6 H100-h, so 300 runs ≈ 150 H100-h ≈ $300–450 at $2–3/h.
  - 10 transfer runs at 400M × 8B (≈ 13 H100-h each) ≈ $260–400.
  - The whole clean-label program fits in roughly **$1k** of rented compute, which is small compared with the 2–3 months of local GPU time it frees.
- **Label-count expectation:** LLMForge reached ρ ≈ 0.75 with 1.6k random labels and no prior. With the T0 prior, active learning (labels where the front is) and descriptor sharing, we expect ρ ≥ 0.85 on near-front pairs at 150–300 labels. This is a hypothesis; gate G2 measures it.

---

## 7. Phased implementation plan

| Phase | Work | Compute | Effort | Acceptance |
|---|---|---|---|---|
| **P0 Data v2** | Extend HF adapters, safetensors-header crawler (range requests), OLL v2/v1 ingest (base models only), Epoch covariates, Wang et al. dataset dedupe, recipe descriptors (§3.3), anchors 25 → 60+ pairs, public sweeps (Pythia, OLMo, DataDecide, Gemstones, Bian/PLAS/LLMForge tables, 2507.06457) into `expressivity/data/v2/` | CPU, ≈ 2 GB disk | 1.5–2 wk | ≥ 600 base models with param check ≤ 3%; ≥ 60 anchor pairs with source/table refs; provenance per row; dedupe report |
| **P1 Capacity graph** | `oops/expressivity/graph.py`: ArchSpec → L0/L1/L2 tensors; op descriptors from catalog formulas for all 116 ops; precision attributes; capacity hash; OOD score | CPU | 1 wk | Tests: schedule variants hash-equal; expert-permutation invariant; every catalog op yields a finite descriptor; round-trip for all v2 models |
| **P2 Predictor v1 (public + sweeps)** | Hierarchical model §5 with T0 prior + L1 residual; baselines B0–B3; ensemble + Mondrian conformal; noise-ceiling estimator; pre-registration log | CPU (minutes per fit) | 1.5–2 wk | Beats B0 and B1 by ≥ 0.05 within-bucket ρ on the time-split; anchor leave-one-out pairwise ≥ 0.8; CI80 coverage 0.75–0.85 per Mondrian cell; reports noise ceiling |
| **P3 Clean ladder** (needs GPU scheduling or cloud approval) | μP proxy trainer (FineWeb-Edu/DCLM + code, frozen tokenizer, bpb), 12 reference archs × 4 sizes × 3 D, + 60–100 Sobol archs; T1 probes on all | 4–5 GPU-wk local or ≈ $600 cloud | 2 wk eng + run time | Seed noise measured; held-out-arch within-bucket ρ ≥ 0.85, pairwise ≥ 0.8 for pairs > 2σ_seed, MAE ≤ 0.02 nats; leave-one-arch-class-out ρ ≥ 0.7 |
| **P4 Loop** | NSGA-II + sim3 + predictor; MF-qNEHVI (BoTorch) with cost model; LC-PFN early stop; nightly refit | 3–5 rounds × 12–24 runs | 1.5 wk eng | Per round: predictor ρ on the new batch (prospective) ≥ 0.8; HV of the measured front rises; regret@5 ≤ 2 ranks |
| **P5 Scale transfer** | 6–10 runs at 400M × 8B (and 1–2 at 1B × 20B) on the predicted front; compare with extrapolation; MoE/recall corrections | ≈ $0.5–1.5k cloud | 1 wk | Rank of front points preserved (ρ ≥ 0.8); loss within CI80; recall/state-tracking heads directionally right on all pairs |
| **P6 Retrofit link + maintenance** | Parent-delta features from ablate-the-parent / BLD; monthly ingest of new releases with pre-registered predictions | CPU | ongoing | Prospective public ρ beats B0; retrofit predictions within CI on our T3 results |

Gate summary against the targets in the brief:
- Spearman ≥ 0.85 within size bucket: required on clean labels (P3). A stretch target on public data, reported with its noise ceiling.
- Pairwise ≥ 0.8 on held-out same-lab ablations: required in P2.
- Calibrated CIs (coverage 0.75–0.85): required in P2 onward.
- Backtest on 2025–26 releases: the P2 time-split, plus prospective pre-registration from P2 on.

---

## 8. Risks and limitations

1. **Recipe confound is not removable from public data.** Random effects absorb it only on average. A new lab's recipe is unknown at prediction time, so **public-model rankings will stay near the params+tokens baseline**. This is accepted: the predictor's job is ranking *our* candidates under *our* recipe, which the ladder identifies.
2. **Small-scale transfer.** Loss rankings at 30–150M transfer reasonably (DataDecide ≈ 80%). The following do not:
   - emergent and long-context abilities (Qiao 2026; MiniMax M2 negative result);
   - MoE leverage, which grows with compute.

   Mitigations: separate recall/state heads with probe inputs, and P5 transfer runs before any capacity claim above proxy scale.
3. **Proxy hyperparameters flip rankings** (2512.24503: proxy–target ρ 0.75 → 0.92 by lowering LR). Use μP plus a 3-point LR sweep per arch family, and treat LR sensitivity as a label.
4. **Label scarcity for exotic ops.** Descriptor sharing helps but cannot invent evidence. The OOD score must force escalation; the gate is a leave-one-arch-class-out test.
5. **Goodhart on the predictor** in the joint loop: LCB objective, trust region, measured acceptance (§6).
6. **Benchmark noise and contamination:** per-family-per-benchmark effects, heavy tails, a single-harness subset (OLL v2), and latent domain capabilities rather than raw benchmarks.
7. **Tokenizer and loss comparability:** our own runs use bits-per-byte. Public losses are not used, only scores.
8. **Post-training:** base-only training set. Post-trained scores sit in a separate offset head that is not used for architecture ranking.
9. **Compute contention:** the A6000 is shared and the 3090 Ti is on the kernel critical path. The cloud option for P3/P5 needs user approval (cost ≈ $1–2k total).
10. **Disk:** `/u` is ≈ 99% full. P0 must not download weights (header-only range requests). Spectral weight features (2607.03377) are deferred until disk is freed.
11. **Precision model scope:** per-tensor-class factors are fitted on Qwen3.5-4B and a few literature ladders. MoE-expert QAT at 2–3 b is unproven (critique 2d), so the predictor must flag it as OOD.

---

## 9. References (IDs)
- **Predictors / NAS:** 1912.00848 · 1910.11858 · 2004.08514 · 2007.08668 · 2104.01177 · 2210.03230 · TA-GATES (NeurIPS 2022) · 2211.08024 · 2306.10792 · 2403.12821 · 2507.00880 · 2510.04938 · 2503.18646 · 2605.17653.
- **LLM laws / regressors:** 2510.18245 · 2602.10377 · 2603.21862 · 2507.17702 · 2502.06857 · 2405.10938 · 2412.06540 · 2512.06553 · 2410.11840 · 2509.18136 · 2408.09895 · 2401.04757 · 2507.00885 · 2502.12120 · 2504.11393 · 2411.16035 · 2411.12925 · 2412.04403 · 2412.04315 · 2411.04330 · 2411.17691 · 2512.24503.
- **LLM-as-predictor:** 2310.16712 · 2509.20645 · 2511.03985.
- **Curves / BO:** 2310.20447 · 2404.16795 · 2405.18392 · 2503.12811 · 2003.10865 · 2106.11890 · 2508.11551.
- **Data and confounds:** DCLM 2406.11794 · FineWeb 2406.17557 · GSM1k 2405.00332 · Epoch algorithmic progress (epoch.ai/blog/algorithmic-progress-in-language-models) · 2511.21622 · 2607.03377.
- **Datasets:** `open-llm-leaderboard/contents` (4,576 rows, checked via datasets-server 2026-11-02) · `open-llm-leaderboard-old/*` · Epoch AI Benchmarking Hub (epoch.ai/benchmarks/use-this-data, CC-BY) · HF `DX0369/LLM-Structure-Performance-Dataset`.
