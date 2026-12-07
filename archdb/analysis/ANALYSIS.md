# archdb analysis: what drives LLM capability, and a predictor (2026-11-13)

Everything here can be regenerated with the scripts in `analysis/` (order: `build_dataset.py` → `eda.py` → `robust.py` → `models.py` → `frontier.py` → `insights.py` → `rank.py` → `final_figs.py` → `predict.py fit`). Figures are in `analysis/fig/` and statistics in `eda_stats.json`, `robust.json` and `data/*.csv`. All numbers below were read from those outputs.

## 1. Data used
- **Models.** 2,063 HF LLM checkpoints with parsed architecture. 794 of them have at least one of the 8 main targets; 87 have frontier (Artificial Analysis) targets.
- **Training tokens D.** Known for 639 checkpoints: README mining 299, Epoch 132, inherited via `base_model` 136, flops/6N 65, repo name 7. Only 286 of the target-bearing models have D, which is the main data gap.
- **Targets.** I chose targets where the harness-agreement analysis showed the numbers can be trusted:
  - OLL v2: 6 benchmarks, one fixed harness, baseline-normalized so 0 = chance; 511 models.
  - Pooled MMLU (484) and MMLU-Pro (610), median over sources. Sources agree within 0.5 pt median, so pooling is safe.
  - Artificial Analysis: 9 benchmarks, best effort variant per model; 87 models.
- **Controlled data.** DataDecide: 25 corpora × 14 sizes, plus the 156k-row paper effects table.

## 2. What the data shows without modeling

### 2.1 Architecture trends (fig 01, base checkpoints by release year)
| | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| MoE share | 0 | 0.4% | 9.8% | 27% | 44% |
| hybrid / linear-mixer share | 0 | 0.4% | 3.3% | 8.1% | 24% |
| median q/kv head ratio | 1 | 1 | 4 | 5 | 4 |
| median vocab | 50k | 49k | 68k | 131k | 131k |
| median trained context | 2k | 4k | 8k | 128k | 256k |
| median d_model / layers | 85 | 128 | 110 | 102 | 80 |
| median dense d_ff / d_model | 4.0 | 3.5 | 3.5 | 3.4 | 3.4 |
| median log10 tokens/param | 1.7 | 2.3 | 2.7 | 3.1 | 2.9 |
| MoE median log2(total/active) | – | 1.9 | 2.8 | 3.4 | 4.2 |

Models are getting deeper (aspect falling since 2023), sparser (total/active from 3.7× to 18×), more hybrid, and wider in vocabulary. Tokens per parameter rose from about 50 to about 1,300.

### 2.2 One factor dominates the benchmarks (fig 02)
- On OLL v2 the first principal component explains **72%** of the variance; on OLL v1 it explains **80%**.
- MMLU-Pro correlates with BBH at ρ 0.96, MATH 0.85, GPQA 0.82, IFEval 0.71 and MuSR 0.63.
- So a single latent "capability g" with per-benchmark difficulty curves (an IRT model) is a sound structure. IFEval and MuSR carry the most benchmark-specific variance.

### 2.3 Scale and time (fig 03, 04; OLL v2 base models, score ~ logN + year)
| benchmark | per 10× N | per year | R² | ρ(logN) |
|---|---|---|---|---|
| MMLU-Pro | +11.1 | +4.9 | 0.51 | 0.72 |
| BBH | +11.7 | +4.5 | 0.51 | 0.75 |
| GPQA | +3.5 | +1.6 | 0.39 | 0.60 |
| MATH L5 | +4.5 | +2.8 | 0.29 | 0.59 |
| MuSR | +2.4 | +0.5 | 0.16 | 0.41 |
| IFEval | +6.1 | +3.1 | 0.20 | 0.40 |

- **Rule 1: recipe progress is worth about 2.4–4.2× parameters per year** for base models in 2022–25. The per-benchmark figures are MMLU-Pro 2.8×, BBH 2.4×, GPQA 3.0×, MATH 4.2× and IFEval 3.2×.
- On pooled MMLU (390 base models, all eras) the rates are +13.3 per 10× N and **+12.2 per year**, so a year is worth almost a decade of N. That figure includes the 2022–23 data-quality jump.
- Below about 1B active parameters, OLL v2 scores sit at chance. Capability then rises roughly linearly in log N. This is the sigmoid floor the IRT link models.

### 2.4 Training tokens (fig 05)
- With logN and year controlled (n = 104 base models with known D), 10× more tokens adds +3.1 MMLU-Pro and +2.8 BBH.
- For pooled MMLU (n = 159) it adds +7.2; the comparable size effect is +15.4 per 10× N.
- Without year in the model, D carries 34% of the scale weight on OLL v2 and 49% on MMLU, versus N. **Rule 2: D and year are largely the same signal**: newer models are trained on more and better tokens. The two cannot be separated with only 286 D-labeled targets.

### 2.5 Data recipe vs size, controlled (DataDecide, fig 09)
- At equal size and equal tokens, the spread between the best and worst of 25 corpora at ≥300M params is 0.073 macro accuracy. That equals **0.81 decades of N (about 6.5× params)**.
- Best at 1B: DCLM-Baseline QC 20% and Falcon+CC QC 10%. Worst: Dolma 1.6++ and Dolma 1.7.
- **Rule 3: corpus choice is worth up to about 6× parameters**, which is the same order as one or two years of recipe progress. This is the causal backing for Rule 1.

### 2.6 MoE: total or active parameters? (fig 06)
The fit is score ~ log(N_act^α · N_tot^(1−α)) + year, with α chosen by grid search and a bootstrap CI.

| | n MoE | α |
|---|---|---|
| OLL v2: MMLU-Pro / BBH / GPQA / MATH | 25 | 0.65 / 0.70 / 0.73 / 0.83 (CIs about 0.15–1.0) |
| pooled MMLU | 49 | 0.43 (0.22–0.60) |
| AA frontier: GPQA-D / HLE / LCR / terminal-bench / τ² | 26–40 | 0.0 (upper CI 0.2–0.45) |
| AA SciCode / IFBench / CritPt | 27–40 | 0.22 / 0.05 / 0.10 |

**Rule 4: in 2023–25 era MoEs, scores track something between active and total parameters, around α ≈ 0.4–0.8. At the 2025–26 frontier, scores track total parameters (α ≈ 0).** The frontier also has confounds: the biggest-total MoEs are flagship recipes with the most RL and tokens. The direction agrees with the knowledge result in the papers (knowledge ∝ total params, 2404.05405).

The papers' "reasoning tracks active parameters" (2410.19034) is **not visible** in the frontier data. Post-training and RL scale with total size there, which masks it. In the frontier set, AA index vs logN_total has ρ 0.65; vs logN_active, ρ 0.29; vs year, ρ 0.79.

### 2.7 Shape and components (fig 07, robustness in `robust.json`)
These are partial correlations of the residual (score ~ logN_act + logN_tot + year) with each feature, on base models. Each was re-tested **within lab** (org fixed effects) and with logD.

| feature | naive ρ (MMLU-Pro) | within lab | within lab + logD | verdict |
|---|---|---|---|---|
| deeper at same N (lower d_model/layers) | −0.31 | −0.12 | **−0.34** (BBH −0.41) | **robust: deeper is better** |
| higher q/kv head ratio (GQA) | +0.30 | +0.29 | +0.29 | holds within lab, but controlled papers find GQA neutral (50.8 vs 50.3) → recipe-generation marker |
| embedding share / vocab | +0.22 | +0.32 | +0.38 | **robust: more embedding capacity helps** |
| tied embeddings | – | −0.21 | **−0.29** (MATH −0.36) | **robust: tying costs capacity** |
| longer trained context | +0.22 | +0.17 | +0.24 | weak, likely era marker |
| RoPE θ | +0.25 | +0.06 | +0.23 | not robust |
| MoE flag, hybrid flag, QK-norm, head_dim | small | ≈0 | ≈0 | **no effect beyond parameter counts** |

**Rule 5: at fixed parameters and tokens, depth helps. Halving d_model/layers is worth about 2.7× parameters (fig 12, 90% CI 1.3–4.5×).** This matches MobileLLM and Gemma-2 in the controlled-effects table.

**Rule 6: tied input/output embeddings cost about 3.5× in effective parameters (0.28×, CI 0.10–0.79×).**

**Rule 7: MoE and hybrid mixers act only through their parameter counts.** Once N_act, N_tot and year are in the model, the MoE flag gives 0.62× (CI 0.22–1.8×) and the hybrid flag 0.81× (CI 0.16–34×). Neither is distinguishable from 1. At these sample sizes, Gated DeltaNet hybrids neither gain nor lose capability per parameter. Their measured benefit is speed (Qwen3.5 blog: 8.6–19× decode throughput at 32k–256k vs Qwen3-Max).

### 2.8 Post-training (fig 08; 22 instruct/base pairs on OLL v2)
| | median Δ instruct − base |
|---|---|
| IFEval | **+26.0** |
| MATH L5 | +3.9 |
| BBH | +2.0 |
| MMLU-Pro | +0.9 |
| GPQA | +0.6 |
| MuSR | −0.3 |

**Rule 8: post-training buys instruction following and math, not knowledge.** The gain grows with size for MATH (ρ 0.72) and IFEval (ρ 0.64), and shrinks slightly for MMLU-Pro and GPQA. This is consistent with RLVR "sharpening rather than adding" (2504.13837).

### 2.9 Throughput rules
- **API speed is decoupled from architecture.** AA median tok/s vs active params gives a log-log slope of −0.14 (ρ −0.37, n = 59); vs total params, ρ 0.03. Hosted speed is set by provider stack and hardware: active params matter weakly, total params not at all.
- **MLPerf v6.1 offline tok/s per accelerator (llama2-70B):** B200 21.8k, GB300 16.5k, B300 14.6k, MI355X 13.3k, GB200 12.4k, MI350X 10.5k, RTX PRO 6000 3.3–3.8k.
- **8B vs 70B per accelerator:** 1.5–2.1× on datacenter parts, against 8.75× fewer params. Big-batch serving is not linear in N.

## 3. Models

### 3.1 Design
All models predict 8 targets jointly: OLL v2 ×6 plus pooled MMLU and MMLU-Pro.
- **Feature groups:**
  - Core (8): logN_active, logN_total, year, logD (imputed from N and year when missing) plus a missing flag, post-training kind, fine-tune flag.
  - Architecture (28): shape, attention, mixers, MoE, embeddings, activations, context, RoPE.
- **IRT link:** y_j = lo_j + (100 − lo_j)·σ(a_j·(g − b_j)), with a shared latent g. This encodes the one-factor structure (§2.2) and the chance floor (§2.3).

| id | model | idea |
|---|---|---|
| M0 | size-only linear | floor |
| M1 / M2 | IRT, linear g on core / all features | interpretable scaling-law prior |
| M3 | ridge + cubic logN | |
| M4 / M11 | LightGBM / LightGBM monotone in N, D, year | |
| M5 / M12 / M13 | IRT prior + GBM on residuals | prior extrapolates, trees correct |
| M6 | multi-task MLP | |
| M7 | kNN | |
| M8 | IRT with MLP latent | |
| M9 / M10 | IRT-full with year clipped / log year | stop extrapolating the time trend |
| M14 | ensemble of M9 + M11 + M13 | |
| M16–M20 | size-invariant priors + ensembles | |
| M21 / M22 | IRT + shrunken per-lab offset | partial pooling for known labs |
| M23 | ensemble of M21 + M11 + M13 | |

### 3.2 Validation (honest schemes only; random CV leaks through near-duplicate fine-tunes)
- **org5:** GroupKFold by lab, so each test fold contains only labs never seen in training.
- **time:** train before 2024.5, test after.
- **size:** train below about 7B active, test above.

### 3.3 Ranking (MAE in points, mean of 8 targets; `data/ranking.csv`, fig 13)
| rank | model | leave-labs-out | future | larger | ρ (org5 / time / size) |
|---|---|---|---|---|---|
| 1* | **M23 lab-aware ensemble** | – (needs a known lab) | **7.74** | **8.37** | – / 0.74 / 0.67 |
| 2 | **M14 ensemble** | **6.08** | 7.84 | 8.90 | 0.74 / 0.71 / 0.67 |
| 3 | M20 ensemble | 6.25 | 8.29 | 8.44 | 0.72 / 0.71 / 0.67 |
| 4 | M18 ensemble | 6.40 | 8.16 | 8.60 | 0.74 / 0.70 / 0.67 |
| 6 | M12 IRT-core + GBM residual | 6.35 | 9.46 | 8.72 | |
| 7 | M4 LightGBM | 6.29 | 8.26 | 9.65 | |
| 12 | M9 IRT-full (clip) | 6.69 | 9.53 | 11.93 | |
| 16 | M1 IRT-core | 7.12 | 11.53 | 9.91 | |
| 19 | M0 size-only | 8.92 | 10.61 | 12.63 | 0.59 / 0.71 / 0.34 |

Lessons from the four rounds:
- Trees can't extrapolate in N: LightGBM is −10 pts biased on the size split.
- A linear year term over-extrapolates progress: +12 bias on the time split. Clipping year fixes part of it.
- A scaling-law prior plus monotone trees in an ensemble is the best combination.
- When the lab is known, a shrunken lab offset is the single largest gain. On AA random folds, where labs are mostly seen, IRT-core goes from MAE 8.6 / ρ 0.74 to MAE 6.9 (M23) and ρ 0.83 (M21).

Per target (M14, labs held out; fig 14), MAE / R²:
- MMLU-Pro 5.6 / 0.71
- pooled MMLU-Pro 5.9 / 0.78
- BBH 5.8 / 0.69
- pooled MMLU 8.0 / 0.70
- MATH 5.8 / 0.51
- GPQA 2.4 / 0.51
- MuSR 3.0 / 0.37
- IFEval 12.1 / 0.38

IFEval and MuSR are post-training- or benchmark-specific and only weakly predictable from architecture.

**Frontier (AA, 87 models, leave-labs-out):**
- Size alone is useless: ρ 0.20, MAE 15.6.
- IRT-core (size, year, D, reasoning mode) reaches ρ 0.74, MAE 9.0. The full architecture model is no better (0.70).
- **At the frontier, architecture details add nothing measurable beyond scale, time and reasoning mode.**
- Per target (IRT-core): SciCode ρ 0.83, LCR 0.79, intelligence index 0.78, GPQA-D 0.78, CritPt 0.77, HLE 0.76, terminal-bench-hard 0.74, IFBench 0.68, τ²-telecom 0.49.

### 3.4 Schedule (deployment and development order, by rank)
1. **Production now:**
   - `predict.py --org <lab>` → M23 (general and frontier) when the lab has other models in archdb. This covers our use case: Qwen-derived architectures.
   - Unknown lab → M14 (general) and IRT-core (frontier).
2. **Fallback / sanity check:** M12 (IRT-core prior + residual). It is the most stable under size extrapolation (8.72) and the easiest to inspect.
3. **Explanations:** the M9 / M2 linear-latent IRT. It is used for exchange rates (§4) and not for point predictions.
4. **Next development, in expected-gain order:**
   - (a) Raise D coverage: tech-report token counts for the 508 target models without D. D and year are entangled, and better D is the only way to separate them.
   - (b) Use controlled paper effects as Bayesian priors on the exchange rates. There are 28k hand-annotated effect rows, and they would pin down GQA, depth and MoE causally.
   - (c) Model the source as a fixed effect, so all eval sources (Epoch, paper tables, HF cards) can join with a harness fixed effect. That would give about 3× more targets.
   - (d) Train within-run curve models on DataDecide and Pythia for the D axis.
   - (e) A sequence or GNN model over `arch_layers`. Lowest priority: per-layer detail showed no signal beyond the summary features.

## 4. How architecture drives capacity: synthesis
Exchange rates come from the linear-latent IRT over 8 targets, bootstrapped over labs (60 resamples; `data/exchange_rates.csv`, fig 12). Each is expressed as the parameter multiplier with the same effect on g.

| choice | ≈ parameter multiplier | 90% CI | confidence |
|---|---|---|---|
| 2× deeper at the same N | **2.7×** | 1.3–4.5× | robust within lab; matches controlled papers |
| +64 head_dim | 1.8× | 1.3–2.6× | significant; little controlled evidence |
| GLU-family activation | 3.1× | 1.5–13× | significant, but confounded with era (non-GLU median 2023.3 vs GLU 2024.5) |
| 2× vocab | 1.8× | 0.9–3.6× | borderline; robust in the within-lab partials |
| tied embeddings | **0.28×** | 0.10–0.79× | significant, robust within lab |
| 2× q/kv ratio, 2× context, RoPE θ, sliding-window share, d_ff ratio | 0.9–1.1× | span 1 | no effect |
| MoE flag / hybrid mixer (beyond param counts) | 0.6× / 0.8× | span 1 | no effect beyond the parameter counts |
| MLA, MTP, QK-norm, multimodal, reasoning-tuned | – | – | present in fewer than 10 labs: not identifiable from this data |
| +1 year of recipe | 4.8× | 2.4–10× | (time, not architecture) |
| instruct-tuned (vs base) | 1.8× | 1.2–3.2× | on the 8-target mix; mostly IFEval / MATH |

Putting it together:
1. **Capability is mostly scale × recipe.** Size explains about half of the variance within one harness. Recipe progress adds the equivalent of 2.4–4.8× params per year, and corpus choice alone is worth up to about 6× (DataDecide, controlled).
2. **Architecture moves things at the 1.5–3× parameter level.** The robust levers are depth over width and untied, larger embeddings. These match the capacity laws: knowledge is about 2 bit/param, and embeddings are cheap extra storage.
3. **MoE turns total parameters into capability,** more efficiently at the frontier than older MoEs did (α from ~0.7 to ~0). The reasoning-tracks-active result from controlled papers is masked in released models by co-scaled post-training.
4. **Linear-attention and SSM hybrids are capability-neutral per parameter** in released models. Their payoff is throughput and long context. That makes them a free speed lever, as long as the parameter budget is kept.
5. **Looping is not in the data:** no released looped LLMs carry targets. The only evidence is the controlled papers: N_eff = N_once + r^φ·N_rec with φ 0.46–0.71, and 2 loops compute-optimal. The predictor cannot speak to it.

What-if on Qwen3.5-4B, lab-aware M23 (`data/whatif_qwen35_4b.txt`):

| variant | MMLU-Pro (pooled) | BBH |
|---|---|---|
| baseline | 61.4 | 45.0 |
| 48 layers × 2048, about the same N | **65.7** | 48.0 |
| 20 layers × 3328 | 54.3 | 37.7 |
| untied embeddings | 61.7 | 46.3 |
| all full attention | 57.1 | 40.6 |
| 2× params via 2× layers | 71.2 | 55.7 |

The "all full attention" drop is inside the hybrid flag's wide CI; don't trust it. The 2× tokens case shows no change, because D's effect is absorbed by year (§2.4).

## 5. Limits
- **Observational data.** The within-lab and logD controls remove the main confounds, but not all of them. The exchange rates are associations calibrated against controlled papers where those exist.
- **Era coverage.** OLL v2 ends in early 2025, so modern MoE and hybrid evidence comes from 87 AA models. Frontier conclusions have wide CIs.
- **Extrapolation.** It degrades error from about 6 points (new lab) to about 8–9 (future or larger models). Predictions far outside the training range (more than 1T active, or after 2027) are not supported.
- **Training tokens.** D is known for only 36% of target models. Effects that need D, such as data-efficiency architectures, cannot be resolved.

## 6. Usage
```
PYTHONPATH=archdb/.pylib:archdb/analysis .venv/bin/python archdb/analysis/predict.py fit
PYTHONPATH=archdb/.pylib:archdb/analysis .venv/bin/python archdb/analysis/predict.py models/hf/Qwen3.6-35B-A3B/config.json \
    --tokens 36e12 --year 2026.3 --kind reasoning --org Qwen [--set num_hidden_layers=48]
```
The output has:
- predicted OLL v2, MMLU and MMLU-Pro, and the 9 AA benchmarks;
- the latent g;
- the paper capacity rules (knowledge Gbit, reasoning N_eff);
- the 5 nearest architectures in archdb.
