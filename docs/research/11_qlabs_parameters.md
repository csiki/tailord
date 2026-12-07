# 11 — Q Labs "Quadrillion-parameter transformers and how to train them" (qlabs.sh/research/parameters)

*2026-11-03. CPU/web only, no GPU used. Sources: the post, the paper behind it (Baron et al., arXiv:2610.37842, "Improving Data-Constrained Scaling with Hyperparameter Transfer and Ensembling"), its code repo, the Q Labs index, Slowrun, q0 (2606.03938), the depth post, and Kim et al. 2509.14786. We read these pages as data.*

> **Legend.** **[V]** we checked it on the primary page (post, arXiv abstract/HTML, or repo listing) in this pass. **[A]** the author claims it and we could not check it (extrapolation, or no released data). **[M]** from memory, ID given. **[O]** our own repo or measurement. **[E]** our estimate.

---

## 0. TL;DR

1. **The title misleads for our purposes.** The post does not cover bits per parameter, knowledge capacity, or parameter allocation. It is about **data-constrained pretraining**: with fixed unique data U and growing compute, how to set model size N, epochs R, weight decay and LR, and when to spend compute on an **ensemble** of M models. "Quadrillion parameters" is an extrapolation of the summed parameters over every model in an ensemble at 10²⁹ FLOPs on 5T tokens [A].
2. **Main evidence [V].** 29.9M–398M-param GPT-style models (Muon) on 25M–400M FineWeb tokens, 2–64 epochs (a few at 128–256), and ensembles of M ≤ 4–8. A fitted five-term scaling law plus power laws for weight decay and LR. On 100M tokens the method beats the prior recipe (Lovelace 2026) by more than 0.15 nats, about 14% in perplexity. The HP prescription holds at 16× the fit compute, and the ensemble allocation at 12× (10²⁰ FLOPs).
3. **For tailord: mostly not useful.** Our parents are trained on ~36T tokens at roughly 1 epoch, so the law's overfitting term is 0. Our objective is tok/s at batch 1, and an ensemble of M models costs M× decode bytes, which is the opposite of `maxtps`. The paper does not discuss quantization, inference cost, knowledge capacity, MoE, or embeddings [V].
4. **What carries over is small:**
   - (i) **HP transfer.** Weight-decay and LR power laws, plus an "eLR = η·λ" sweep convention, for our *own* proxy ladder (capacity predictor P3, native Phase E) **if** that ladder runs multi-epoch on a small frozen corpus.
   - (ii) **Distill an ensemble into one student** (Kim et al. 2509.14786: an 8× smaller student keeps 83% of the ensemble gain [V, abstract]). This is a teacher option for the int4 heal, but the cheaper version (a bigger parent as teacher) is already in our QAD plan.
   - (iii) **A warning for the proxy ladder.** Fixed WD/LR across sizes can *invert* rankings under repetition. This adds to our existing "proxy HPs flip rankings" risk (10 §8.3).
5. **Neither the post nor the paper explains our int4 gap**, and neither offers a recipe for it. The relevant primary sources are listed in §2b.

---
## 1. What the post claims

### 1.1 Claims and numbers
| # | Claim | Status |
|---|---|---|
| C1 | Motivation: Chinchilla uses ≈ 20 tokens/param (≈ 1.5T params for 30T tokens). The post estimates a human at ≈ 100T "params" and ≈ 200M tokens. Data, not compute, will be the constraint. | Framing; the human numbers are rough [A] |
| C2 | Loss law **L(U,N,R,M) = E + A/N^α + B/(UR)^β + P·(R−1)^δ·(N/U^γ)^κ − F/(N^ν U^ε R^ρ)·(1−1/M)^μ**. The terms are irreducible loss, a size term, a tokens-seen term, an overfitting penalty (zero at R = 1, grows with N and R) and an ensemble gain. | Form [V]. Constants in the paper [V]: E 2.18, A 165, α 0.298, B 1759, β 0.408, P 117, δ 0.0791, κ 0.162, γ 3.04, F 192, μ 1.12, ν 0.224, ε 0.137, ρ 0.263 (units as in the paper's code; we did not refit) |
| C3 | Optimal weight decay "grows steeply" with epochs and model size. Fits (coupled WD, p ← p − ηλp): **λ\* ≈ 108·U^−0.870·N^0.398·R^0.660** and **eLR\* = (ηλ)\* ≈ 3.95e4·U^−1.014·N^0.273·R^0.120**. Baseline: η = 1.0, λ = 0.1. | Formulas [V] (paper HTML). Near-optimal at 16× fit compute, "within 0.01 nats on every axis" [A; the 16× run is U = 100M, N = 398M, R = 32] |
| C4 | Ensembling becomes compute-optimal once C ≫ data. M\* ≥ 2 at C ≳ 1.4e4·U^1.9 and M\* = 3 at ≈ 4.8e4·U^1.9; past that, M\* grows ~linearly with C. Snapshot ensembling (a cyclic LR in the second half with 1-epoch cycles, R/2 snapshots) comes "free" in training compute. Members are combined by **averaging probabilities**. | [V] paper. C counted as 6UNRM, so inference cost is ignored |
| C5 | On 100M tokens the prior recipe bottoms out at 3.35 nats (~1e19 FLOPs) and then *gets worse* with compute. The new recipe reaches 3.27 at 1e19 and < 3.20 at 1e20 (≈ 8% / 14% perplexity, > 0.15 nats). | [V] paper text; we did not rerun it |
| C6 | Extrapolated to 5T tokens at 10²⁹ FLOPs: the compute-optimal *total* parameter count is ~7,000× Chinchilla's, > 300 params/token summed over the ensemble. Hence "about 4 orders of magnitude larger" networks. | **[A] extrapolation** of more than 10 orders of magnitude in compute from ≤ 1e20 FLOP fits. The data range is U ≤ 400M and N ≤ 398M (≤ 1.17B for extrapolation checks) |
| C7 | A second model gives ≈ 0.040 nats (U = 25M, N ≈ 101M, R = 128), against ≈ 0.006 from re-tuning eLR/λ. The ensemble effect is ~7× larger than further HP tuning. | [V] paper |

### 1.2 Method [V]
- **Model:** decoder-only; depth d, width 64d, d heads × 64, MLP 256d (4×); squared ReLU; QK-norm; RoPE; 3:1 sliding window 1024 : global 2048; value-embedding tables every other layer (excluded from N); untied head; tanh logit cap. This is the modded-nanogpt / Slowrun lineage.
- **Training:** d = 6–19 gives N = 29.9M–398M. GPT-2 tokenizer, FineWeb (Slowrun stream). Batch 491,520 tokens. Muon (LR 0.08, momentum 0.95) on matrices; AdamW on embeddings, head and scalars.
- **Selection and code:** a separate 2.1M-token calibration set picks ensemble members and weights. Code: `github.com/qlabs-eng/data-constrained-scaling` (`train.py`, `score.py`, `fit_scaling_law.py`; defaults sized for an 80 GB H100; **no license file and no released run CSVs** [V]).

### 1.3 Limitations (our assessment)
1. **Scale.** Fits stop at ≤ 0.4B params, ≤ 0.4B unique tokens and ≤ 1e20 FLOPs. C6 extrapolates ~9 orders of magnitude. The paper itself says the HP-transfer loss "tends to drift away from the predicted loss with scale" [V].
2. **One corpus, one tokenizer, one architecture family.** Loss only (nats on FineWeb val); no downstream evals in this paper. Kim et al. 2509.14786 report downstream +9% for a similar recipe [V, abstract].
3. **Inference cost is ignored.** C = 6UNRM, and an M-member ensemble costs M× at inference. "Quadrillion parameters" are spread across members, not held in one servable model.
4. **Comparison base.** The main baseline (fixed HPs, M = 1) is weak by construction. Kim et al. 2509.14786 already showed ~30× larger WD plus ensembles [V, abstract], so the novelty is the *fitted transfer laws* and the *compute-allocation rule*.
5. **No knowledge or capacity measure, no quantization, no MoE** [V].
6. **No confidence intervals on the fitted exponents** are given on the post. The paper reports fit quality against alternatives (App. D.4), which we did not audit.

### 1.4 Related Q Labs pages (read; mostly context)
- **Slowrun** (qlabs.sh/slowrun, repo `qlabs-eng/slowrun`): a leaderboard for 100M FineWeb tokens with unlimited compute. Ingredients: Muon, multi-epoch with reshuffle, very large models, WD up to 16× standard, dropout, ensembles. The repo reports 2.4× → 5.5× data efficiency over modded-nanogpt [A].
- **q0 / hyper-epoch (2606.03938):** cyclic anti-correlated LR/WD, chain distillation, and a learned prior that picks members for a given inference budget. It matches a 256-epoch ensemble in ~56 epochs at 1.8B on 100M tokens [V, abstract]. The parameters paper tried chain distillation and found it "did not meaningfully improve" [V].
- **Depth post (qlabs.sh/research/depth):** depth as a scaling axis, using model growth and a "boundary operator" that re-injects an earlier block. Claims 1.6× compute efficiency at 1e20 [A]. It does not compare depth with width at fixed parameters and does not discuss throughput [V]. This is the opposite direction from `maxtps`: depth is serial latency at batch 1.

---

## 2. Usefulness for tailord

### 2a. Capacity / knowledge predictor (10_capacity_predictor.md)
- **No bits-per-parameter or knowledge-capacity content.** The "parameters" in the title count model size in a data-limited regime, not information stored per weight. The post measures "capacity" only as validation loss in nats on one corpus.
- **Repetition is a recipe axis the predictor does not encode yet.** The law makes loss depend on unique tokens U and epochs R separately; Muennighoff 2305.16264 [M] already covers this and is in 04's references. For public parents (R ≈ 1, trillions of tokens) the overfitting term is 0, so it adds nothing to T0 on public data. It matters only if our **own proxy ladder (P3)** repeats a small frozen corpus.
- **The useful part is a guard on proxy hyperparameters.**
  - With fixed WD/LR, bigger models get *worse* under repetition: the prior recipe's loss rises with compute [V].
  - A ladder that holds λ fixed across sizes can therefore rank sizes and architectures wrongly. This is the same failure as 10 §8.3 (2512.24503), with a second cause.
  - The fitted λ\*(U,N,R) and eLR\*(U,N,R) give a starting prescription. Exponents fit on Muon + modded-nanogpt architecture do **not** transfer to our hybrids without a 3-point check.
- **The knowledge-capacity science we actually want is elsewhere.** Allen-Zhu & Li, *Physics of LMs 3.3* (2404.05405):
  - ≈ 2 bits/param of factual knowledge, preserved under int8 [V, abstract];
  - int4 reportedly drops to ≈ 0.7 bits/param, and MoE and junk data effects are reported in the body [M, body not checked this pass].
  - This is the right source for a **knowledge head** and for the per-class `φ_mode(bits)` term in 10 §4.3.

### 2b. Quantization / precision (int4 vs int8 gap)
- **The post and paper do not explain or predict our gap.** They contain no quantization content [V].
- **Better explanations already in our docs.**
  - **Kumar 2411.04330:** PTQ damage grows with tokens/param. Qwen3.5-4B is at roughly ~9,000 tokens/param [E], deep in the fragile regime (lowbit_trainability.md A.1).
  - **Allen-Zhu 3.3:** int8 keeps knowledge, while int4 loses stored bits [V/M]. Its direction matches where our int4 loss concentrates (knowledge −1.2 to −1.5%, code pass@1 −3 to −4%; REPORT.md).
- **Indirect recipe ideas:**
  - **(i) Ensemble teacher for QAD.** Average the probabilities of bf16 4B and bf16 9B, with teacher logits precomputed offline. Kim et al. 2509.14786 distil an ensemble into an 8× smaller student and keep 83% of the ensemble gain [V, abstract]. In our case the "ensemble gain" means teacher quality above the 4B parent, which is the direction qad_B (9B teacher) tried; it was mixed: code_ll up, math/code down. An averaged teacher may be more stable than 9B alone [E]. This is the only actionable idea from this cluster for int4, and it does not address the main limit, which is the QAT token budget (REPORT: ~20M tokens; the next step is ≥ 0.2B).
  - **(ii) Checkpoint averaging.** Snapshot/cyclic-LR ideas suggest an EMA or average of the Block-AP latent fp32 weights before the final rounding. This is cheap and standard (LAWA/EMA), not from Q Labs [E].
  - **(iii) Weight decay as a robustness lever.** High WD shrinks weight norms and could make weights easier to quantize. The paper does not test this [V]. It applies only to models we train from scratch.

### 2c. Architecture search (maxtps / Ntps)
- **Nothing on parameter allocation** (embeddings, experts, attention vs FFN, depth vs width) at fixed N or fixed tok/s. The architecture is a fixed nanogpt ladder [V].
- **The thesis runs against our objective.** "Spend compute on more total parameters across M models" costs M× bytes per token at decode. The depth post's "more layers" adds serial latency at batch 1. Neither is a speed/capacity trade a 3090 Ti `maxtps`/`Ntps` model can use.
- **One small item: value-embedding tables** (vocab × d lookups added to V in alternating layers), excluded from N.
  - Their cost is a token-ID row gather per layer: prefetchable, with ~KB/token of bandwidth.
  - That makes them an off-active-path capacity lever in the same family as Engram (PLAN §2.4, D1), usable for a native Phase E search space.
  - Slowrun later replaced them with learned projections [A], so their value is uncertain.

### 2d. Evaluation methodology
- **Selection set apart from the eval set.** They choose ensemble members and weights on a separate 2.1M-token calibration set, held apart from the 10M-token val split [V].
  - This matches our gate discipline.
  - Worth checking: QAD/QAT variant selection (qad_C, run D) must not have been tuned on the v3 suite that gates it. If it was, that is a winner's-curse bias toward ACCEPT.
- **No synthetic knowledge probes.** For those, use the Allen-Zhu bioS-style probe [M] (synthetic biographies, bits-per-param readout). It would give clean int4/int8 knowledge-bit labels on proxies.

### 2e. MoE (Qwen3.6-35B-A3B) and engram / memory layers
- **Nothing on MoE.**
- **An ensemble is not an MoE.** It is all-members-active output averaging, so the per-token cost is M×.
- **For engram:** only the value-embedding observation in §2c, plus the general point that "parameters off the compute path are cheap capacity," which we already hold (PLAN §2.1, §2.4).

---

## 3. Ranked actions

Overall verdict: **low value for tailord.** No action blocks or changes Phases A–D. Items 1–2 are worth a small amount of work; the rest are notes.

| Rank | Action | Where | Effort | Expected value |
|---|---|---|---|---|
| 1 | **Proxy-ladder HP guard:** for P3/Phase E proxies, sweep eLR = η·λ and λ per size (3 points), seeded by the λ\*/eLR\* power laws. If the ladder repeats data (R ≥ 2), record U and R as recipe descriptors and *never* hold λ fixed across sizes. | `docs/research/10_capacity_predictor.md` §8 risk 3 and P3; proxy trainer config | 0.5 day doc; ~0 extra GPU if folded into the planned 3-point LR sweep | Medium for P3 validity (prevents rank inversion); zero for Phases A–D |
| 2 | **Synthetic knowledge-capacity probe** (Allen-Zhu 3.3 bioS-style; *not from Q Labs*). Measure bits/param for int8 vs int4 g128 vs QAT on 2–3 small proxies. Feeds the knowledge head and `φ_mode(bits)` per tensor class. | `oops/expressivity` T1 probes; 10 §4.3, §5.1 | 2–3 days (CPU data generation + a few GPU-hours) | Medium: clean labels for the int4 knowledge penalty that public data cannot identify |
| 3 | **Ensemble teacher for the int4 heal:** average probabilities of bf16 4B + 9B, teacher logits cached. Try it only together with the larger (≥ 0.2B-token) Block-AP budget already listed as the next step. | `scripts/qad/`; REPORT.md "Next steps" | 1–2 days + the planned QAT run | Low–medium. Unlikely to close the 1.6% pooled gap alone [E] |
| 4 | EMA/average of Block-AP latent weights before final rounding | `scripts/qad/blockap.py` | < 1 day | Low; cheap to try in the same run as #3 |
| 5 | Note value-embedding tables as an off-path capacity op for the native search space (catalog entry, token-ID gather cost) | `oops/ir/catalog`, 02_op_catalog.yaml; Phase E | 0.5 day | Low, speculative |
| — | **Not useful:** inference-time ensembles or snapshot ensembles (M× decode cost); depth scaling and model growth for batch-1 latency tiers; the quadrillion/7,000× extrapolation; Q Labs code (no license, H100 defaults, no released run data). | — | — | — |

## 4. Sources
- Post: https://qlabs.sh/research/parameters [V]
- Baron, Berman, Satheesh, Vegesna, Dahal, Wilson, arXiv:2610.37842 (2026-10-27) [V, abstract + HTML]
- Code: https://github.com/qlabs-eng/data-constrained-scaling [V, file listing]
- Slowrun: https://qlabs.sh/slowrun/ · https://github.com/qlabs-eng/slowrun [V page]
- q0, Mandal et al., arXiv:2606.03938 [V, abstract]
- Depth post: https://qlabs.sh/research/depth/ [V]
- Kim, Kotha, Liang, Hashimoto, *Pre-training under infinite compute*, arXiv:2509.14786 [V, abstract]
- Allen-Zhu & Li, *Physics of LMs 3.3*, arXiv:2404.05405 [V, abstract; int4/MoE details M]
- Also cited by the post, not read: Chinchilla 2203.15556, Villalobos 2211.04325, Snapshot Ensembles 1704.00109, Muennighoff 2305.16264, Lovelace 2605.01640, μP/TP-V 2203.03466, Wang & Aitchison 2405.13698 (AdamW WD as an EMA timescale), Bergsma 2505.13738, Qiu 2512.05620, Lakshminarayanan 1612.01474, Garipov 1802.10026.
