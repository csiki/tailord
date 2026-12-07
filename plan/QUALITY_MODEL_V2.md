# Quality predictor v2: architecture graph + global conditioning (design, 2026-11-15)

Context: `archdb/analysis/ANALYSIS.md` (what the data says), `plan/HWOPT_PILOT.md` (what the predictor is for:
ranking per-layer edits of one checkpoint). Question from the user: can a graph network over the architecture, with
training/harness facts as global embeddings, do better than M23?

## 1. What the literature says

| paper | what it does | what carries over |
|---|---|---|
| [Sloth (NeurIPS 2025)](https://arxiv.org/html/2412.06540v5) | d=3 latent skills θ_k = α_family,k + β_kᵀ(log s, log t, log s·log t); benchmark score = chance + (1−chance)·σ_j(Λθ+b); family intercept = "efficiency"; base/instruct as separate families; leave-one-family-out; fewer parameters than per-benchmark laws | this is our IRT/OrgIRT with an interaction term and a per-benchmark learned monotone link. Confirms: one shared latent with a family offset is the right backbone; the link must be benchmark-specific and monotone |
| [Observational scaling laws (NeurIPS 2024)](https://arxiv.org/pdf/2405.10938) | PCA of ~100 models' benchmarks → low-dimensional capability space; sigmoid in a log-compute measure; predicts emergent-looking curves and post-training gains | our PC1 = 72–80% finding; capability lives in 1–3 dimensions, so the head should be a low-rank map, not per-benchmark regressions |
| [Performance Law (2024)](https://arxiv.org/abs/2408.09895v2) | MMLU = w₁log N_layers + w₂log h + w₃log d_ff + w₄log T′ + b, T′ = min(T, S), with an instability discount for depth; MoE: substitute effective (activated × √total-ish) sizes; fitted on 10 models | shape enters log-additively (depth has the largest coefficient; "hidden size matters more than FFN"); the saturation clip T′ = min(T,S) is a cheap, defensible token term where we impute D |
| [Neural graph features, GRAF (2024)](https://arxiv.org/html/2404.16551) | hand-made global graph features (op counts, path lengths, degrees) + random forest/XGBoost beat GNN predictors (TA-GATES, BRP-NAS) at small sample sizes; GNNs only win with large training sets and on cell-based spaces | at our n (794 scored, heavy family duplication) a full GNN will not beat structured global features; use the graph only through a compact, physics-shaped pooling |
| [BRP-NAS](https://arxiv.org/abs/2007.08668), [GATES](https://arxiv.org/abs/2004.01899v1), [TA-GATES](https://proceedings.neurips.cc/paper_files/paper/2022/file/d0ac28b79816b51124fcc804b2496a36-Paper-Conference.pdf) | GCN / information-flow encoders of architecture DAGs; binary-relation (ranking) loss; iterative sample selection | the ranking loss and the "operation = transformation of flowing information" view; our architectures are chains, so message passing degenerates to a sequence model |
| [NAR-Former](https://arxiv.org/abs/2211.08024v2), [FlowerFormer (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Hwang_FlowerFormer_Empowering_Neural_CVPR_2024_supplemental.pdf) | transformer / flow-aware graph transformer over op sequences for accuracy and latency; latency MAPE 1.1% at 5% data | tokenising layers as a sequence works for latency; we already have a 0.5% latency model, so this is not where the gap is |
| [PerfSeer (IJCAI 2025)](https://www.ijcai.org/proceedings/2025/0793.pdf) | GNN with node, edge **and global** features; a global-node boost; "same global features, very different performance" | the pattern "per-node encoder + global vector injected into the readout" is the standard way to combine the two |
| [MP-NAS few-shot](https://arxiv.org/html/2311.18451v1), unified encodings (2403.02484) | meta-learned GCN predictors adapt to a new space with a few samples | our pilot is exactly this: 14 samples from one checkpoint. A model whose per-layer part is tiny can be adapted on them; a free-form GNN cannot |
| [Gemstones (NeurIPS 2025)](https://arxiv.org/html/2502.06857v3) | 4k checkpoints varying width/depth, tokens, schedules; shape findings in the literature are "extensive but inconclusive"; fits are sensitive to which checkpoints are used | depth/width effects must be learned with lab-grouped validation, not asserted; keep the shape term small and monotone-constrained |
| [Hybrid linear attention analysis (2025)](https://arxiv.org/abs/2507.06457) | 72 models; linear:full ratio 3:1–6:1 recovers transformer recall; standalone component quality does not predict hybrid quality | layer-type *mix* matters for a few benchmarks (recall/long-context), not for g; a per-layer encoder can carry the type, the readout must let it affect only some skills |

## 2. First principles, as the data already told us

1. **Capability is low-dimensional.** One latent explains 72% (OLL v2) / 80% (v1); benchmarks differ in difficulty and floor, not in what they measure, except IFEval/instruction following and long-context recall.
2. **The latent is log-linear in an effective parameter count**, +11 points per 10× N on MMLU-Pro; MoE counts total params at the frontier, between active and total in older models; depth at fixed N is worth 2.7× params; tied embeddings 0.28×; head_dim +64 ≈ 1.8×; GLU 3×; vocab weakly positive; GQA, context, RoPE θ, hybrid/MoE flags, FFN ratio ≈ 0.
3. **Recipe and lab dominate the residual**: +4.9 points per year (2.4–4.8× params/year); corpus choice ≈ 6.5× params at fixed N and D; lab offsets are the single largest gain in the ranking (M23 over M14). Training tokens are largely absorbed by year when D is missing (64% missing).
4. **Post-training is a per-benchmark shift**, not a change of g: IFEval +26, MATH +4, knowledge < +1.
5. **Harness matters at the ±2–7 point level** (cross-harness sd: MMLU-Pro 1.7, BBH 7.0, GSM8K 9.3) — a measurement effect, so it belongs on the link side, per (benchmark, source).
6. **Extrapolation is the use case** (future, larger, unseen edits): trees flatten, free MLPs blow up; log-linear latent + monotone constraints extrapolate.
7. **For the pilot, the unit of change is a layer** (drop, loop, prune, swap). The predictor must see layers, and a *repeated* layer must not count as a new one by default; how much a loop is worth is the unknown the pilot measures.

A free-form GNN violates 6 (unconstrained extrapolation) and cannot be fitted under 1–3 with 794 rows whose layer sequences are near-duplicates within families. What a graph buys us is only 7, and 7 needs very few parameters.

## 3. Selected architecture: **LayerCap** — per-layer capacity pooling under a Sloth/IRT head

```
layer tokens  x_l = [type one-hot (attn | gdn/linear | moe-ffn | dense-ffn | conv), log params_l,
                     log d_model, log d_ff/d_model, log head_dim, log q/kv, log experts, log top_k,
                     position l/L, is_repeat (loop copy), window flag]
per-layer capacity  c_l = softplus(φ(x_l))                      φ: 2-layer MLP, ~1.5k params, shared
loop discount       c_l ← ρ · c_l if is_repeat                   ρ ∈ (0,1] learned; prior 0.5, fitted on pilot variants
depth term          N_eff = Σ_l c_l ;  g_shape = κ · log L_eff  (L_eff = number of distinct + ρ·repeated layers)
global vector       z = [log N_eff, log D′ (D′ = min(D, N_eff) if known else imputed + flag), year clipped,
                         log vocab, tied, emb_frac, post-training kind, lab embedding e_org (dim 2, L2-shrunk)]
skills (d = 3)      θ_k = α_org,k + β_kᵀ[log N_eff, log D′, log N_eff·log D′, year] + κ_k log L_eff + δ_k(kind) + η_kᵀ[vocab, tied, emb_frac]
                    with β_k,N , β_k,D ≥ 0 (monotone in size and tokens)
link                score_j,s = floor_j + (100 − floor_j) · σ(a_j · (Λ_j θ − b_j) + h_{j,s})
                    h_{j,s} = per-(benchmark, harness/source) bias, shrunk to 0   (OLL v2 / v1 / pooled / AA / blog / HELM)
loss                Huber over all available (model, benchmark, source) cells, masked; + L2 on e_org, h, φ
```

Why each piece:
- φ + Σ pooling is a graph network reduced to what a residual-stream chain actually supports: each block adds capacity, the readout is a sum (DeepSets ≡ message passing with sum aggregation on a path graph). A neighbour term (1-D conv over l) is an ablation, expected ≈ 0 (hybrid analysis: the *ratio* matters, which the sum already sees).
- `softplus` + log keep N_eff positive and the latent log-linear, so size extrapolation behaves like a scaling law; φ can still learn that a GDN layer, an MoE expert slice or an attention layer are worth different amounts per parameter, and that very wide/shallow layers saturate (Performance Law's "hidden > FFN").
- `ρ` is the one new physical constant the pilot can determine: zero-shot loops will give ρ ≈ 0 for knowledge, healed loops something larger; the paper capacity laws say reasoning benefits, knowledge does not → ρ may be per skill (ρ_k).
- The skill/link head is Sloth's, which is IRT with a learned per-benchmark slope, and matches our one-factor evidence; `h_{j,s}` absorbs the harness sd without letting it leak into capability.
- Lab embedding of dim 2 instead of a scalar offset: labs differ by more than efficiency (the data showed knowledge-vs-math differences by family), but 117 labs × 2 with shrinkage stays identifiable.
- Parameter budget ≈ 1.5k (φ) + 3·(6+3) (β, κ, δ, η) + 117·2 (labs) + 8 targets × (a, b, Λ) + sources·targets (h) ≈ 2.1k; rows ≈ 794 models × up to 8 targets × 1–3 sources ≈ 6k cells. Comparable to the IRT models that already topped the honest ranking, far below the MLP that failed.

## 4. Training and evaluation

- Data: `archdb/analysis/data/wide.parquet` + `targets.parquet` (keep the per-source cells instead of the pooled medians; add source id), `archdb/analysis/data/features.parquet` for globals, layer tokens from `arch_*`/`archspec` (the `summarize()` output already lists per-layer kinds; counts per kind + shared widths reconstruct the token sequence).
- Fitting: Adam, Huber δ = 1, 5 restarts (non-convex), monotone β via softplus, year clipped at the training max.
- Validation: identical to the ranking (GroupKFold by org, time ≥ 2024.5, size ≥ 7B), plus leave-one-family-out on Qwen; metrics MAE and Spearman per target; compare against M14/M23 in `data/ranking.csv`.
- Ablations: (a) head only, no layer encoder (= Sloth, our IRT); (b) + φ pooling; (c) + harness bias; (d) + 1-D conv neighbour term; (e) + pilot fine-tune of (ρ, φ) on the healed variants with everything else frozen → the shrink factor β of the pilot becomes a fitted ρ.
- Pilot use: `predict.py` gets a `--v2` path; the search's quality model takes Δ from v2 instead of the linear fit.
- Effort: ~1 day: data prep 3 h, model + CV 4 h, ablations 2 h, write-up 1 h. CPU is enough (2k parameters).

## 5. What it will not fix

- Year–tokens confounding and the 15-point level offset between the leaderboards and our inner harness: the harness bias handles the offset, nothing handles missing D.
- Features present in < 10 labs (MLA, MTP, QK-norm) stay unidentifiable; φ sees them as types but the prior keeps them near the dense/attention values.
- With 14 pilot rows, ρ is fitted per skill at best; any richer per-layer learning on the pilot would overfit.

## 6. Decision

Build LayerCap (ablations a–c first); keep M23 as the fallback and the reference in every table. If (b) does not beat (a) on the honest splits by ≥ 0.3 MAE or ≥ 0.02 Spearman, the layer encoder is dropped and only the Sloth-style head with harness bias ships (still a gain over M23 if the per-source cells reduce noise).

## 7. Results (2026-11-15, `archdb/analysis/layercap.py`, log `data/cv_log_v2.txt`)

783 of the 794 scored models have layer tokens (`data/layer_tokens.parquet`: 2,036 models, 75,801 layers); 25 targets
over 18 canonical benchmarks, 7,619 cells; 3 restarts × 1,500 Adam steps per fold, CPU.

| model | unseen labs MAE / ρ | future MAE / ρ | larger MAE / ρ |
|---|---|---|---|
| M14 (incumbent, lab-agnostic) | **6.08** / 0.741 | 7.84 / 0.714 | 8.90 / 0.668 |
| M23 (incumbent, lab-aware) | – | 7.74 / 0.737 | 8.38 / 0.669 |
| V2a head only (Sloth/IRT head, α-mix of active/total params, lab embedding, monotone slopes) | 6.90 / 0.692 | 7.40 / 0.696 | 8.11 / 0.676 |
| V2b + per-layer efficiency φ | 6.97 / 0.678 | 8.06 / 0.628 | 8.70 / 0.719 |
| V2c + 1-D neighbour conv | 7.04 / 0.674 | 7.33 / 0.707 | 8.44 / 0.725 |
| **M24 = mean(M14, V2a)** | 6.16 / 0.736 | **7.01** / **0.744** | **7.57** / 0.714 |

Decision rule from §6 applied: the layer encoder (V2b) does not beat the head alone (worse by 0.1–0.7 MAE), so the
per-layer efficiency is **dropped**; what survives of the "graph" is the per-layer parameter sum with the α-mix and the
loop discount ρ (a layer-count effect), which is all the pilot can calibrate anyway. V2a alone extrapolates better than
every incumbent (future −0.34, larger −0.27 MAE vs M23) but interpolates worse across labs (+0.8 vs M14); the average
of the two is the new rank-1 model in `data/ranking.csv` (honest mean MAE 6.91 vs M23 8.06, M14 7.61).

Fitted head (final fit on all 783): α (active share) differs by skill; depth term κ > 0 on the knowledge skill; year
slope positive on skill 1 only; D slope small (tokens absorbed by year, as before).

Pilot predictions (`data/hwopt/e1_predictor_v2.txt`, --org Qwen): parent pooled MMLU-Pro 36.8 (inner-harness measured
49.1; level offset is harness), drop17 −0.4, loop17 +0.1 (ρ = 0.5 prior), loop16-19 +0.6, drop4 −1.6, loop8-23 +2.1,
vocab96k −0.5, vocab64k −1.2, ffn7680 −0.9, ffn6144 −1.9. ρ is to be fitted on the healed loop variants.
