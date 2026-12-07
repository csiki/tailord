# archdb report (2026-11-13, updated: HF token, leaderboards, MLPerf, lab blogs)

## What this is
A dataset that links an LLM's exact architecture, training data and recipe, post-training, and quantization to its measured quality and throughput. It also collects every controlled comparison found in ~500 papers on what a single architecture or recipe change does. Everything comes from primary sources and keeps its source; nothing was filled from memory. It lives in `archdb/build/archdb.sqlite` (474 MB), plus parquet per table. `README.md` describes the tables; `DESIGN.md` gives the schema and plan.

## Coverage

| part | size | sources |
|---|---|---|
| Checkpoints | 2,306 HF repos (3 renamed-repo duplicates removed), 2,126 LLMs, 173 model types | HF API + config.json + safetensors headers |
| Full architecture | 2,126 configs verbatim; 80,030 per-layer rows; 360,020 folded tensor rows (exact shapes / dtypes) | |
| Parameter check (architecture vs tensors) | 1,489 / 1,765 within 3% | Outliers are real: partial expert subsets (ESFT), draft heads (DSpark/DFlash), packed ternary weights (BitNet / Falcon-E), VLM towers, full MTP layers |
| Mix | 1,518 base / 512 instruct / 64 reasoning; 388 MoE; 150 hybrid / linear-mixer | |
| Evals | 90,869 rows, 597 benchmark ids; 949 HF checkpoints have evals | Open LLM Leaderboard v2 + v1 (one fixed lm-eval harness each); Artificial Analysis (283 models × 39 benchmarks, plus the index per provider endpoint); OpenCompass V3 (25 models, 6 dimensions + 25 sub-dimensions); HELM Capabilities (68); LiveBench (35); LiveCodeBench (28); Qwen 3.5 / 3.6 / 3.7 / 3.8-Omni blog tables (1,264 values, self-reported); Epoch AI hub; paper tables; HF cards |
| Arch + single-harness scores (cleanest pairs) | 502 models on OLL v2 (290 base); 295 on OLL v1 | |
| LMArena | 11,175 rows, 29 categories | |
| Training | 2,136 Epoch language models (compute 899, hardware 714, tokens 846); 127 official training configs verbatim (Pythia, OLMo 1/2, OLMo-core, SmolLM, DCLM, TinyLlama, MobileLLM, LLM360, OpenELM); 6,957 extracted training facts from 439 papers, each with its sentence; 32 curated family recipes (pretrain + SFT / RM / PPO / DPO / GRPO stages; 5 from lab blogs: Llama 4, Gemma 3n, Qwen3.5, Qwen3.6-27B, Mistral Large 4) | |
| Training curves | 1,068,578 points: Pythia (21 runs × 87 tasks) + DataDecide (1,050 runs: 25 corpora × 14 sizes × seeds, OLMES tasks) | HF (token) |
| Papers | 500 papers, 4,338 tables verbatim, 235,921 cells, 30,472 fact sentences | |
| Effects | 156,840 rows: 27,992 from 369 hand-annotated tables, 128,848 auto (flagged) | |
| Capacity laws | 24 quantitative rules with quotes | |
| Throughput | 4,230 rows: llama.cpp CUDA / Metal / Vulkan scoreboards (215 chips); paper tables (A100, H100, RTX 3090 / 4090 …); **MLPerf Inference v6.1** (354 system × LLM × scenario rows with chip, count, software, quantization); **API endpoints** (AA: 520 provider × model tok/s + TTFT + price; OpenCompass speed) | |
| Catalogs | 50 benchmarks (item counts from HF datasets-server, incl. gated GPQA / HLE / Paloma), 36 training corpora (license / size), 21 techniques | |

The hand-annotated effects cover these axes: looping, MoE, mixers (SSM / linear / hybrid), attention, shape, MTP / speculative, quantization, distillation, data, optimizer, post-training and eval protocol.

## What the papers say: first-order capacity rules
All from `curated_capacity_laws`; table pointers are in the file.
- **Knowledge storage.** About 2 bits/param at saturation (1,000 exposures per fact) and 1 bit/param at 100 exposures. int8 is lossless; int4 drops to 0.7 bit/param in the synthetic setting (2404.05405). Raw memorization caps at 3.6 bits/param (2505.24832).
- **MoE.**
  - Knowledge tracks total params: 32 experts lose only 1.3× versus dense at the same total (2404.05405 R9). Reasoning tracks active params and saturates as experts are added (2410.19034).
  - Controlled pairs show the same split. DeepSeekMoE 16B (2.8B active) beats DeepSeek 7B on TriviaQA (64.8 vs 59.7) and NQ (25.5 vs 22.2) but loses on MMLU (45.0 vs 48.2). Ling 17B-A0.8B vs Dense-6.1B: MATH 29.8 vs 23.7, but BBH 35.7 vs 48.0.
- **Looping.**
  - Effective params N_eff = N_once + r^φ·N_rec, with φ = 0.46 for loss, 0.58 for knowledge and 0.71 for reading comprehension (2604.21106).
  - At iso-depth, loops hurt knowledge (+0.081 nats) and help reasoning primitives slightly.
  - The compute-optimal setting is 2 loops: about 30% fewer params at equal loss (2610.26030).
  - Retrofit works: an OLMo-2-1B retrofit gets GSM8K 51.6 vs 35.3 for an equally continued dense model, with MMLU about flat (2511.07384).
  - Looped MoE at matched training compute stays below the larger MoE: 46.9 vs 50.2 (2609.40316).
  - Decode needs only the last loop's KV (2510.25741).
- **Hybrid mixers beat pure attention at equal data.**
  - 8B Mamba-2-Hybrid (7% attention): average 55.8 vs 53.2 for the Transformer (3.5T tokens, 2406.07887).
  - Kimi Linear vs MLA at 1.4T tokens: MMLU-Pro 51.0 vs 47.2 (2510.26692).
- **MTP as a training objective helps code and math at small scale.** HumanEval 20.7 → 26.8; at 228B total, 44.5 → 53.7 (DeepSeek-V3 ablation, 2412.19437).
- **Distillation.** A 2B model trained on 500B tokens scores 67.7 distilled vs 60.3 from scratch (Gemma 2).
- **RLVR** raises pass@1 (9.9 → ~28) but not pass@256: it sharpens sampling rather than adding capability (2504.13837).
- **Shape.** Deeper beats wider at small scale (MobileLLM; Gemma 2 9B: 52.0 vs 50.8). GQA costs nothing versus MHA (50.8 vs 50.3).

The estimator `scripts/estimate.py` applies these rules to our models (`build/estimates_example.json`):

| model | knowledge capacity | reasoning N_eff |
|---|---|---|
| Qwen3.6-35B-A3B | ~52 Gbit (MoE-discounted 33.6B) | 2.4B active |
| Qwen3.8-27B dense | ~49 Gbit | 24B |
| 35B-A3B + middle-half loop ×2 | unchanged | 2.9–3.2B (+19–32%) |
| 35B with 384 experts | +46% | unchanged |

- **What this means:** our MoE tier is knowledge-rich and reasoning-thin. Looping, or more active compute, is the reasoning lever; more experts is the knowledge lever.
- **Caveat:** the synthetic int4 penalty contradicts our own GPTQ-int4 gate result (−1.25% pooled). Real PTQ-int4 loses far less, so the file reports both.

## Cross-harness agreement (same model, same benchmark)
Source: `scripts/harness_agreement.py` → `harness_agreement` table and `analysis/harness_agreement.md`. The model key is the HF id where matched, otherwise the canonical display name. For each harness it takes the model's best effort setting.
- **Static knowledge MCQ agrees closely across sources.**
  - MMLU: OLL v1 vs lab tables differ by +0.2 on average (sd 1.7, r 1.00). Per model, the range across all sources has a median of 0.5 and a p90 of 4.0.
  - MMLU-Pro: median range 0.0, p90 4.4. HELM (CoT) scores 4.4 below OLL v2 (5-shot) on 8 models.
- **Generative and math tasks disagree much more.**
  - GSM8K: lab tables are +8.5 above OLL v1 (sd 9.3); Epoch is −11.9 vs OLL v1. Per-model p90 range is 19.6.
  - ARC-C: p90 range 21.8. IFEval: HELM vs OLL v2 sd 15.4, p90 range 21.2.
  - Harness choice (shots, CoT, answer extraction) moves these by 5–20 points.
- **Frontier benchmarks agree well, but the overlap is small.**
  - GPQA-Diamond: AA vs Epoch −3.1 (sd 3.9, r 0.99, n 14); lab blogs are +2–3 above AA / Epoch.
  - HLE and MMMU-Pro overlap on only 3 models.
- **What this means for the predictor.** For knowledge-type targets, pooling sources is fine. For GSM8K, ARC, IFEval and BBH, harness is a first-order term: fit within one harness (OLL v1 / v2, AA), or add a harness fixed effect. Self-reported numbers (cards, blogs, lab tables) run about +2 to +8 above independent harnesses on generative tasks.
- **Name matching.**
  - Leaderboard names are matched to HF ids by order-free token keys, a unique-superset rule (dates, dtype and org tags ignored) and `curated/model_aliases.yaml`.
  - Match rates: AA 122 / 283 models (most of the rest are closed), OpenCompass 12 / 25, HELM 18 / 68, LiveBench 9 / 35, LCB 4 / 28, blogs 11 / 37.
  - Unmatched names are listed in `analysis/unmatched_models.md`.

## Known limits
- **Recipe confounding.** Recipe effects across released models are 3–10× in compute terms, larger than most architecture effects (docs/research/10). Use the effects table (controlled pairs) and the single-harness leaderboard rows for architecture terms, and treat lab / era as random effects.
- **Auto-annotated effects** (`kind=auto`) are verbatim cells with a caption-level description and no arm semantics. The hand-annotated 28k rows are the curated set.
- **Paper-table parsing** handles colspan, rowspan, multi-level headers, sections and transposed tables. A few LaTeX-only tables (pre-2023 papers) may still mis-split cells. The raw rows are kept for checking.
- **Gated repos.** All licensed repos are now fetched except 2 (facebook/DepthLM, upstage/solar-pro-preview-pretrained). 8 repos are deleted, and about 28 ship only `.bin` / `.pth`, so they get a config-only architecture with no tensor check.
- **Training facts** are regex extractions (match + sentence kept); the 27 curated families are the checked subset.
- **Throughput** comes in three regimes that must not be mixed: llama.cpp single-GPU decode (mostly Llama-2-7B Q4_0); MLPerf system throughput (multi-GPU, batched, per-system tok/s; `extra.tok_s_per_accel` normalizes it); and hosted-API tok/s (AA / OpenCompass, provider stack unknown).
- **Blog tables** are self-reported and often compare against closed models; they are stored with `verified=secondary`. 91 architecture / training sentences are in `blog_facts`; the substantive ones are curated into `curated_families`.

## Analysis and predictor (done 2026-11-13)
See `analysis/ANALYSIS.md`: EDA (15 figures), rules found in the data, 23 model variants under 4 validation schemes, a ranking, and the predictor CLI `analysis/predict.py`. The best model is M14 for unknown labs: MAE 6.1 leave-labs-out. M23 is the lab-aware variant.

## Next steps (proposed, not done)
1. Extend aliases for the larger unmatched open models (Hermes 4, Jamba 1.7, Ministral 3 instruct, MiMo-V2.6).
2. Fit the baseline predictor: params + tokens + year, then a T0 prior plus a residual on the effects pairs. Evaluate with lab-grouped cross-validation, using the plan in docs/research/10.
3. Expand hand annotation: about 40 high-value auto papers, including Hybrid Architectures (2510.04800), Joint MoE laws (2502.05172), Distillation laws (2502.08606), Parallel Scaling (2505.10475), Memory Layers (2412.09764) and Scaling Embeddings (2601.21204).
