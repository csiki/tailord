# Hardware-aware architecture optimisation: pilot design (2026-11-13)

Related: `archdb/analysis/ANALYSIS.md` (capability predictor, figs in `archdb/analysis/fig/summary/`),
`docs/gpuviz.md` §3 (3090 Ti simulator), `plan/LOOPING.md` (L0–L2), `plan/FINETUNE.md` (KD trainer),
`plan/STATE.md` §1 (gate). Nothing here is launched; this is the design for the user's decision.

## 0. Verdict on the predictors, as they stand

| surrogate | what it predicts | honest accuracy today | enough to optimise on? |
|---|---|---|---|
| 3090 Ti sim (`oops/gpuviz/sim.py`) | decode step / MTP cycle / prefill per kernel | same model, held-out context: 0.1–1% step, 1–2% kernel wMAPE; **model never captured: −2% step, 7% kernel wMAPE decode, +7% MTP-3, prefill −37% before the host-sync term** | yes for decode; prefill needs a capture of the new op mix |
| capability predictor (`archdb/analysis/predict.py`, M23 lab-aware) | MMLU-Pro, BBH, MATH, GPQA, MuSR, IFEval, MMLU | 8-point MAE on future models; two same-lab designs 2–10 points apart are ordered right 67–74% of the time (size alone: 66–74%) | **no, not alone.** Its rules are usable (depth 2.7×, tied 0.28×, head_dim 1.8×, MoE → total params), its point predictions are not |

So the pilot is not "optimise with the predictor". It is: **build a small set of real variants cheaply, measure both
surrogates against them, recalibrate both on the fly, and see whether the calibrated surrogates can order the next
variants.** If they can, run the search; if not, we learn which surrogate failed and by how much.

## 1. Goal and success criteria

Goal: a variant of Qwen3.5-4B (the certified int8 maxtps build) that beats the current build on the gate
**at equal or higher measured tok/s** on the 3090 Ti, found by a loop in which both surrogates were consulted before
each build.

Pilot succeeds if, after ~10 variants:
1. **Sim:** decode step error on a variant *before* its capture ≤ 3%, MTP-3 cycle ≤ 5%, with the error trend going
   down as captures accumulate (learning curve logged per variant).
2. **Capability:** rank correlation ≥ 0.8 between predicted Δ (variant − parent) and measured Δ (gate ratios),
   over variants whose measured gap exceeds the gate's noise (δ = 0.5% on likelihood categories).
3. **Search:** at least one variant Pareto-dominates the current build (quality at equal tok/s), or a clear negative
   result with the measured frontier.

## 2. Lego pieces: what we optimise over

Only edits that reuse the parent's weights and heal with ≤ 50M tokens of KD from the bf16 parent (the existing
`oops/qad` trainer, 1,270 tok/s on the A6000 for the 4B → 50M tokens ≈ 11 h; 20M ≈ 4.4 h). Anything that needs
pre-training (d_model, head_dim, activation, vocabulary design) stays predictor-only and out of the pilot.

| piece | granularity | moves | heal needed | sim risk | predictor coverage |
|---|---|---|---|---|---|
| **drop a block** | per layer (32 blocks: 24 GDN + 8 full-attn) | depth − 1 | light (scale-only KD, 10–20M tok) | none: same kernels, fewer launches | depth rule (−), N (−) |
| **loop a block** (K = 2, serial) | per layer or contiguous span | depth + K·span at 0 extra bytes | medium (20–50M tok; the LOOPING L2 arms) | low: same kernels re-issued; readout kernel new | depth rule (+) at constant N: the rule says 2× deeper ≈ 2.7× params, loops are the cheapest test of it |
| **full-attn → GDN swap** | per full-attn layer (8) | KV cache −, long-context risk | medium (new GDN weights initialised from a neighbour, KD) | low: fewer attention kernels | hybrid flag only (no effect found) |
| **KV heads 4 → 2** | per full-attn layer | attention decode bytes − | light | low: attention class exists for 1- and 4-query shapes | GQA ratio (no effect found) |
| **FFN width 9216 → w** (structured prune by activation norm) | per block | N − , GEMV bytes − | medium (scale-only + KD 20–50M) | low: same GEMV kernels, smaller N | N rule (−11.1 pts per 10× N) |
| **vocab trim** (248k → tokens seen in the eval mix) | global | lm_head GEMV bytes −, tied embedding − | none to light | low: one GEMV shrinks | vocab rule (+1.78×, not significant) |
| **MTP head k / union drop τ_u** (35B only) | global serving knob | tok/s | none (already measured) | measured | — (serving, not architecture) |

Not in the pilot: head_dim, d_model, activation, untying embeddings, MoE expert count. These are the predictor's
strongest rules, but no cheap heal exists; they are the follow-up if the pilot validates the loop.

Search space for the pilot: a 32-slot per-layer action vector in {keep, drop, loop2, swap→GDN, kv2, ffn w} plus two
global knobs (vocab trim on/off, MTP k). Constraint: int8 weights + KV for 32k context ≤ 24 GB.

## 3. The loop

```
candidate (config + action vector)
  ├─ sim.predict      : synthesise the launch list from the parent capture (edit grid/bytes per changed layer),
  │                     simulate decode plain / k3 at 4k + 32k, prefill at 4k. Log pred.
  ├─ cap.predict      : predict.py --org Qwen on the variant config → Δ vs parent per target; shrink by the
  │                     factor fitted so far (§4). Log pred.
  ├─ build            : apply actions to the bf16 parent (oops/model), export int8 fast build.
  ├─ 3090 Ti measure  : bench (plain/k3, 4k/32k, clock locked) + capture (nsys + PTX trace, ~4 min)
  │                     → sim error logged, sim refitted on all captures so far (train-tag = all previous).
  ├─ heal (A6000)     : scale-only / LoRA KD from the bf16 parent, 20M tok default, 50M for loop/swap variants.
  ├─ eval (A6000)     : quick suite (§4) → gate ratios; full v3 only for Pareto candidates.
  └─ log              : data/hwopt/<variant>/{pred.json, bench.json, sim_report.json, eval.json}
```

Both GPUs run continuously: the 3090 Ti works through a capture/bench queue (`oops-hwopt-bench`), the A6000 through a
heal/eval queue (`oops-hwopt-heal`). The sim recalibration is a step in the bench queue, so every new capture
improves the next prediction; the capability shrink factor is refitted after every eval. Candidate selection
(§5, E6) reads the logs and writes the next candidate; before E6 it is a fixed list.

Sim calibration specifics:
- Held-out protocol per variant: fit on all captures except this one, predict, then refit with it. The sequence of
  held-out errors is the learning curve (success criterion 1).
- New kernel classes (readout for loops, GDN at new layer positions) get their Tier-B correction from the first
  capture that contains them; until then they fall back to physics (flagged in pred.json so the error is attributable).
- `shapes.py` microbench on every new GEMV shape (FFN width, vocab trim) so aten GEMM time comes from measurement.

## 4. Cheap quality measurement

The gate (`maxtps_a2`, suite v3, 54 min) stays the final arbiter. For the loop, a quick suite ordered by cost:

| tier | content | time (A6000) | detects |
|---|---|---|---|
| Q-lik | lm bpb (FineWeb-Edu + code shards), code_ll (HE+/MBPP+) | ~6 min | any damage ≥ 0.3% (likelihood categories, δ = 0.5%) |
| Q-know | MMLU-Pro 1000-item fixed subset + ARC-C | ~10 min | knowledge; the predictor's main target |
| Q-gen | GSM8K 300, HE+ 164, NIAH-8k 50 | ~15 min | math / code / long-context regressions |
| full v3 | the gate | 54 min | final acceptance |

Every variant gets Q-lik + Q-know (16 min); Q-gen when Q-lik passes; full v3 only for Pareto candidates. All paired
against the bf16 parent on the same items, so the ratios are comparable to the gate.

Capability predictor comparison: predicted Δ for MMLU-Pro and MMLU (its targets) vs measured Δ on Q-know; predicted
MATH Δ vs GSM8K; predicted BBH/MuSR vs nothing (not in the suite; report but do not score). The shrink factor
β in measured Δ ≈ β · predicted Δ is fitted after each eval (expected β < 1: a healed edit cannot reach what a
from-scratch model of that shape would).

## 5. Experiments

| id | what | training | 3090 Ti | A6000 | what it tests | risk |
|---|---|---|---|---|---|---|
| **E0 anchors** | Qwen3.5-0.8B / 2B / 4B / 9B bf16 (all in archdb): predictor vs Q-know, sim (cross-model, no capture) vs measured decode, then capture each | none | 4 × (bench + capture) ≈ 1 h | 4 × Q-lik+Q-know+Q-gen ≈ 2 h | both surrogates on real models of one family; sets β and the sim's cross-model error before any variant | none; 9B int8 ≈ 9 GB, fits |
| **E1 depth** | 4B: drop {1, 2, 4} middle GDN blocks; loop {1 block, 4-block span} K = 2; 6 variants | 20M (drop) / 50M (loop) KD | 6 × 10 min | 6 × (4–11 h heal + 16 min) ≈ 2 days | the depth rule in both directions at fixed N; loop cost vs sim (LOOPING L0/L2 folded in) | loops may not heal in 50M tok → reported as negative, still a sim data point |
| **E2 vocab trim** | 4B: lm_head/embedding restricted to tokens occurring in the eval mix + 10% margin | 0–10M | 10 min | 1 h | near-free tok/s (lm_head GEMV is a large decode kernel at 248k vocab); predictor says vocab ≈ no effect | tokenizer coverage on code; measured by Q-lik code shard |
| **E3 FFN width** | 4B: structured prune 9216 → 7680 / 6144 on all blocks, and 6144 on middle half only; 3 variants | 20–50M KD | 3 × 10 min | 3 × 5–11 h | the N rule at fixed depth (the predictor's strongest term); sim on resized GEMVs | prune damage may exceed heal; that is the measurement |
| **E4 attention** | 4B: full-attn interval 4 → 8 (swap 4 of 8), KV heads 4 → 2 on all full-attn layers; 2 variants | 50M / 20M KD | 2 × 10 min | 2 × 5–11 h | long-context cost of fewer attention layers; sim attention classes at new shapes | long_context category likely fails; useful for the Pareto anyway |
| **E5 served-k points** | 35B: τ_u 0.08 / 0.10 / 0.12 and k3/k4 already measured | none | 0 | 0 | free calibration rows for the sim (MoE) and for the Pareto plot | none |
| **E6 search** | 8–10 candidates picked by a simple acquisition (expected gate ratio at ≥ current tok/s, from the calibrated surrogates), one per loop iteration | 20M each | 10 × 10 min | 10 × 5 h ≈ 2 days | the actual optimisation: does the calibrated loop find a dominating variant? | only meaningful if E0–E3 give β > 0 and ρ ≥ 0.8 |

Costs assume the A6000 at the 4B student's 1,270 tok/s; E0 needs its 11.8 GB currently held by another job to be
free or shared.

## 6. Ranking (information per GPU-hour, then dependency order)

| rank | id | GPU-days (A6000 / 3090 Ti) | decides | run when |
|---|---|---|---|---|
| 1 | E0 anchors | 0.1 / 0.05 | whether either surrogate tracks reality at all; sets β | first, no approval beyond GPU use |
| 2 | E2 vocab trim | 0.05 / 0.01 | a likely free win; first "variant" through the whole loop (plumbing test) | with E0 |
| 3 | E1 depth | 2 / 0.05 | the depth rule and loop cost; the pilot's main scientific result | after E0 |
| 4 | E3 FFN width | 1.2 / 0.03 | the N rule; the knob a search will use most | after E1 (shares the trainer) |
| 5 | E4 attention | 0.8 / 0.02 | long-context trade; least likely to pass the gate | after E3 |
| 6 | E6 search | 2 / 0.1 | the pilot's claim: surrogate-guided search works | only if E0–E3 meet criteria 1–2 |
| — | E5 served-k | 0 | adds rows | log now |

Total: ≈ 6 A6000-days, < 1 3090 Ti-day of timing (the 3090 Ti is otherwise idle and keeps the calibration queue).

## 7. Needs the user's decision

- GPU allocation: A6000 for ≈ 6 days of heal/eval (currently 11.8 GB used by another job), 3090 Ti bench/capture queue.
- Every variant is a lossy model change: the pilot measures them but adopts nothing; adoption still goes through the full gate and the user's OK.
- Quick suite Q-know uses a fixed 1000-item MMLU-Pro subset: a new suite fingerprint, pilot-only, never a gate.
