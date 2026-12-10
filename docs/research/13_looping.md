# 13 — Looped (recurrent-depth) transformers for tailord (2026-11-05)

Papers: `docs/research/papers/looping/*.pdf` (+ `ouro.txt`). Code (reference only, not run):
`third_party/looping/{mixture_of_recursions, retrofitting-recurrence, recurrent-pretraining}`.
Earlier notes: `cn/arxiv_sweep.md` #79–81 (Ouro, PLT, LoopCoder-v2), `cn/qwen_ant_bytedance.md` (Ouro, SMELT),
`user_research/critique_quality.md` 7a/7b (LOOP_GAIN 2.0 → ~1.1), `plan/PLAN.md` Phase D ("loops: not pursued
without new evidence"). Simulator knob: `docs/user_research/oops_profiling/arch_v2.py` (`loops`, `loop_frac`).

## 1. How looping works (one decode token)

| step | what happens | variants / best known choice |
|---|---|---|
| 1 Split | layers → prelude P (once) · core C (looped) · coda D (once) | full-stack loop (Ouro), middle block (Huginn, Hyperloop, SMELT: middle half), per-layer local loop (UpLoop), mixer-only loop (MixerLoop: GDN mixer looped, FFN once) |
| 2 Init state | h⁰ = P(x) (Huginn: random s⁰ + concat with e) | retrofit: identity-preserving first loop = original model |
| 3 Iterate | hʳ = C(hʳ⁻¹ [+ e]) for r = 1..R | re-inject input e each loop; gated / scaled residual (UpLoop gates init 0.3; "Looping Beyond Twice" scaling); per-loop router for MoE; hyper-connections after each loop (Hyperloop: φ 0.46 → 0.65) |
| 4 Attention / KV in loops | each loop's attention needs K/V for that loop | per-loop KV (R× memory; needed in prefill, Ouro: >10 pt loss if shared); decode: last-loop KV only (Ouro GSM8K 78.85 vs 78.92), first-loop KV collapses (18.7); PLT: loop-1 global KV + 64-token gated SWA for later loops (+1.4% KV) |
| 5 Readout | choose which hʳ goes to coda/head | last state (most); halting gate + Q-exit CDF ≥ q (Ouro); KL(step r‖r−1) < 5e-4 (Huginn, training-free); ‖Δh‖ < ε (Ouro: within 1–2% of trained gate); soft mixture of states (ACT, InfiLoop, Mixture-of-Looks) |
| 6 Training | unroll R, backprop through loops | random R per step (Huginn: log-normal Poisson, truncated BPTT); fixed R + Σₜ p(t)·Lₜ + entropy reg. to uniform prior (Ouro stage I), then gate-only BCE on loss improvement (stage II); full BPTT > truncation (Truncate-or-Not, ~600 runs); retrofit: curriculum of increasing R (McLeish) |

## 2. What it buys (capacity)

| source | result | translate to us |
|---|---|---|
| Ouro 1.4B/2.6B ×4, 7.7T tok, scratch | 1.4B R4 ≈ Qwen3-4B on BBH/GSM8K/MATH500 (71.0 / 78.9 / 82.4); MMLU 67 vs 73 | reasoning ≈ 2.5–3× params; **knowledge storage unchanged (~2 bit/param)** |
| How much is one recurrence worth (2604.21106) | N_eff = N_once + r^φ·N_rec, **φ = 0.46** (truncated BPTT 0.38, +hyper-conn 0.65) | r=2 → 1.38×, r=3 → 1.66×, r=4 → 1.89× on the looped part (loss-based) |
| Truncate or Not (2610.26030) | compute-optimal = **2 loops**; −27% params at equal loss, +8% train compute | 2 loops is the sweet spot |
| Looped-MoE scaling law (2609.40316) | recurrence ≈ 2× total-param efficiency on reasoning; sparsity × recurrence compose | applies to 35B-A3B-style |
| SMELT (MoE, middle half ×2) | 6.8–18% training-FLOP savings | modest |
| LoopCoder-v2 (7B PLT, 18T) | loop-2 best (SWE-bench V 43.0 → 64.4); ≥3 loops regress | more loops ≠ better |
| Ouro per-depth tables | peaks at trained T (3–5); extrapolation degrades (2.6B AIME24: 70.3 @T3, 39.0 @T8) | **overthinking is real → readout matters** |
| UpLoop retrofit (Qwen3-4B, ~13B tok) | +6.17% avg over 20 benchmarks at R=3; gated local loops | closest retrofit evidence to our 4B |
| Closing the Loop (Qwen3-1.7B retrofit) | one input-mix scalar + smoothed exit loss; beats equally continued dense on all benches | cheap recipe |
| McLeish retrofit (Llama-3.2-1B/OLMo/TinyLlama) | beats post-training base on GSM8K/MATH at equal compute; scratch needs ~950B tok to match | init from pretrained ≫ scratch |

Rule of thumb for Tailord capacity bookkeeping: **knowledge ×1.0, reasoning/math/code ×(1 + 0.2…0.6) for a 2–3 loop
retrofit of half the stack**; gate categories expected to move: math, code > code_ll, lm > knowledge ≈ 0,
long_context unknown (KV per loop!).

## 3. What it costs on the 3090 Ti (batch-1 decode, bandwidth-bound)

Measured anchors: 4B int8 verify-width cycle 4k: T=2 4.0, T=4 5.2, T=5 5.6, T=6 6.0 ms; dense GEMV rows B=1→8 only
3.09 → 4.13 ms (fast_decode_3090ti.md). MoE rows are expensive (expert union): 35B plain 3.23 ms, k3 5.66 ms.

| execution mode | weight bytes | 4B, half the stack ×2, est. | trainable by retrofit? |
|---|---|---|---|
| serial loop (Ouro/UpLoop/McLeish) | +bytes(core)·(R−1) | +~45–50% step → **−30–35% tok/s** | yes (evidence 1–4B) |
| serial + per-token early exit | saves a pass only if *all* T verify rows exit | ~0 gain with MTP-k (same problem as batching, 2610.32246) | yes |
| PLT cross-loop parallelism (loop l of t with loop l+1 of t−1 in one pass) | +0 bytes, +rows | k3: looped layers T=4→8 rows ≈ **−10–15% tok/s**; plain: ≈ −5–10% | **no retrofit evidence** (needs shifted-state training) |
| weights-stationary persistent loop (core weights in regs/SMEM, grid barrier per loop) | +0 bytes | only if core ≤ ~25–30 MB on-chip: GDN mixer projections of 4B int4 (~15 MB) fit, an FFN does not; ~5–10 µs × #layers per extra loop ⇒ +4–8% [estimate] | MixerLoop-style; persistent kernels measured 1.2–2× slower so far (analysis #14) |

**Key conflict:** looping spends the same compute slack (extra rows per weight pass) that MTP-k / spec sampling
already spends (27B k3 = 2.6× plain). PLT-2 at k3 doubles the rows of the looped layers. So loops are an `Ntps`
capacity lever, not a `maxtps` add-on (≤ 2% step), unless the weights-stationary mixer loop lands ≤ 2%.
Synergy option: LoopAhead (2610.21594) drafts from early-loop states and verifies with deeper loops (lossless,
up to 7.8×) → loops and speculation become one mechanism.

## 4. Adaptive depth: who decides the loop count

| method | decider | cost predictability | evidence |
|---|---|---|---|
| ACT / UT (1603.08983, 1807.03819) | halting unit, ponder cost; output = **halting-weighted mean of states** | variable | old, small |
| PonderNet / Ouro | per-step λₜ → exit distribution; Q-exit threshold q | variable, q tunable at deploy | Ouro MMLU: trained gate 66% @ 2.5 avg loops vs static |
| Huginn | KL between successive steps' outputs | variable, training-free | zero-shot per-token exits |
| MoR (2507.10524) | router: expert-choice (each depth keeps top-k tokens → **fixed compute**) or token-choice | expert-choice = fixed budget | 2.06× throughput with depth-wise batching (batch ≫ 1) |
| Think-at-Hard, TaH2, T-LoopFormer | MLP decider / router for hard tokens | variable | 2025–26 |
| fixed-point / stability halting (2606.18206, 2607.14427) | ‖Δh‖ convergence | variable, training-free | ≈ learned router |
| caveats | 2610.32246: heads trained on mixtures barely stop early; batched decoding until slowest token ≈ no-head cost. 2607.20519: post-hoc confidence readouts ≈ learned gates; the failure is the trajectory, not the gate | | |

For us (batch 1 + T verify rows + CUDA graphs): a variable count saves a weight pass only when every row of the
verify exits, and needs a graph per depth (we already keep a per-width graph cache and sync each cycle, so
mechanically cheap). Expected gain small; fixed depth is the safe default.

## 5. The user's idea: fixed K loops + attention readout over {h⁰ … hᴷ}

Per token, run K loops always (static graph, predictable tok/s), then a small readout
`h* = Σᵣ softmax(q·W hʳ)ᵣ · hʳ` (or argmax/selection) feeds the coda. h⁰ = no thinking.

Prior art (pieces exist, exact combo for LLM decode not found):
- **ACT**: output is already a weighted mean over iteration states (weights = halting probs).
- **Ouro stage I**: loss = Σₜ p(t|x)·Lₜ is a learned per-token mixture over exits at training time.
- **InfiLoop / Loop-Native Attention Residuals (2610.11570)**: content-weighted + decayed aggregation of past loop
  states, motivated by "latent overthinking" (later loops overwrite correct states); 7M model, Sudoku-Extreme 97.9%,
  keeps improving to 20k+ steps.
- **Mixture-of-Looks (LoopLook 2610.30824)**: token-wise merge across loops; +8.6% MMStar, TTFT +5–6%.
- **Hyperloop / hyper-connections**, **"Looping Beyond Twice" looping residual**: learned cross-loop mixing.
- Non-looped analogues: **DenseFormer** DWA (weighted average of all past block outputs), **MUDDFormer** dynamic
  per-token dense connections (≈ 1.8–2.4× compute-equivalent; Pythia-2.8B ≈ 6.9B ppl).

Will it work? Likely yes, with caveats:
1. Fixes overthinking (Ouro/LoopCoder show later loops can hurt) and gives an identity escape (pick h⁰).
   In a retrofit h⁰ = original model, so init the readout to h⁰ ⇒ start exactly at parent quality (gate-friendly).
2. Every hʳ must be a valid readout: needs per-loop supervision (Ouro T=1 is bad: MMLU 40% vs 67%, because only
   deep states were useful). Train with the mixture loss + entropy term, or dense per-loop CE.
3. Cost: (K+1)·d dot products per token per readout ≈ µs; negligible vs weight passes. Does **not** save compute;
   on our card compute isn't the constraint, weight passes and verify rows are.
4. KV: which state writes the next-loop / coda KV? Use the mixed h* for coda; per-loop KV inside the core (or PLT
   sharing). Selection is per token and causal, so MTP/spec verify stays exact.
5. Bonus: the readout weights are a free difficulty signal (exit predictor for the CDB-style scheduler 2608.09444,
   or to pick MTP-k per cycle).

## 6. Recommended measurement (if pursued)

Metric = gate (maxtps_a2 categories + pooled) **at iso tok/s** on the 3090 Ti: a looped build is useful only if it
beats the best non-looped build at the same measured tok/s (the `Ntps` tier definition). Report knowledge vs
math/code separately (loops should move only the latter).

1. Cost first (no training): run the 4B fast path with a fake K=2 loop over the middle half (repeat layer calls,
   random readout) in serial and in PLT-row mode; measure tok/s at plain / k3. ~0.5 day.
2. Proxy retrofit (A6000): small Qwen-family model, UpLoop-style gated local loops R=2 + readout over {h⁰,h¹,h²},
   readout init = h⁰; compare (a) last-state, (b) readout, (c) dense continued training at equal tokens.
3. Full 4B retrofit needs ≈ 13B tokens (UpLoop) ≈ 4B·13B·6·R≈3 ≈ 1e21 FLOP ≈ months on the A6000, ~3 days on
   8×H100 → rented compute; decide after 1–2.
