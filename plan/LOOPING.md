# Looping track (L0–L6): plan, 2026-11-05

Research basis: `docs/research/13_looping.md` (papers in `docs/research/papers/looping/`, reference repos in
`third_party/looping/`, not run). This replaces the PLAN.md Phase D line "loops: not pursued without new evidence"
with a staged, evidence-gated track.

## Why
- The goal is to use the whole card for capacity. On batch-1 decode the cost is weight passes and verify rows,
  not ALU. Looping is the only lever that adds *reasoning* capacity without adding weight bytes.
- Looping does **not** add knowledge (Ouro: ~2 bit/param either way). Expected gate movement: math, code > lm,
  code_ll > knowledge ≈ 0; long_context unknown (KV per loop).
- Evidence: φ = 0.46 per recurrence (N_eff = N_once + r^φ·N_rec); 2 loops is compute-optimal; retrofits work at
  1–4B (UpLoop Qwen3-4B, ~13B tokens: +6.17% avg on 20 benchmarks at R=3; Closing the Loop, Qwen3-1.7B).
- **MTP stays.** It is exact (no quality cost) and measured at 1.7–2.7× speed. Looping competes with MTP for the
  same verify-row slack, so the target is MTP + loops together. A looped build is an `Ntps` capacity tier, not a
  `maxtps` add-on, unless L4 brings the cost to ≤ 2% step time.

## Success metric
Gate (`maxtps_a2` categories + pooled, suite v3/v3t) **at equal measured tok/s** on the 3090 Ti. A looped build is
useful only if it beats the best non-looped build at the same speed. Always report knowledge separately from
math/code.

## Execution modes (what a loop costs)
| mode | extra weight bytes | needs | est. cost (4B, middle half ×2) |
|---|---|---|---|
| S: serial loop | bytes(core)·(R−1) | any looped model | −30–35% tok/s |
| P: cross-loop rows (PLT: loop l of t + loop l+1 of t−1 in one pass) | 0, +rows | PLT-style training (shifted states); no retrofit evidence | −10–15% at k3 |
| W: weights-stationary persistent loop | 0 | core ≤ ~25–30 MB on-chip (GDN mixer projections fit, FFN does not) | +4–8% [estimate] |

## Steps

### L0: cost probe (no training; GPU 1; ~1 day)
- 4B int8 fast path (and 27B int4): fake K = 2/3 loops over {middle half, per-layer local, GDN-mixer-only},
  random weights reuse = re-call the same layers.
  - Mode S: re-run the layers serially.
  - Mode P emulation: run the looped layers with 2T rows (T = verify width).
  - Add a readout kernel (L3 shape: K+1 scores per token) and time it.
- Measure tok/s plain / k1 / k3 at 4k and 32k, clock locked or labelled.
- Output: `data/measurements/loop_cost/summary.md`, a cost table per (mode, core, K, k).
- **Decision:** which modes fit which tok/s tiers. If S costs > 40% even at K = 2, drop mode S for decode builds.

### L1: zero-shot loop probe on real parents (no training; A6000; ~0.5 day)
- Repeat single layers / blocks of Qwen3.5-4B at test time ("Skip a layer or loop it?" style). Measure lm/code bpb
  and a GSM8K-300 subset per looped position.
- Purpose: find which layers tolerate repetition (layer choice for L2) and get a no-training baseline. Expect mostly
  degradation.

### L2: proxy retrofit (A6000, ~3 days per arm at ~1–2B tokens on a ≤ 1B Qwen-family model)
Same base checkpoint, same tokens (web + code + math mix, ~1–2B), same eval:
- (a) dense continued training (control);
- (b) UpLoop-style gated local loops, R = 2, last-state readout;
- (c) (b) + **L3 readout** over {h⁰, h¹, h²};
- (d) middle-block loop with one input-mix scalar + smoothed exit loss (Closing the Loop);
- (e) GDN-mixer-only loop (MixerLoop), as the candidate for mode W.

Compute: ~0.8B × 2B tok × 6 × ~1.5 ≈ 1.4e19 FLOP ≈ 3 days per arm at ~35% MFU on the A6000.
Eval: lm/code bpb, GSM8K, HE+/MBPP+, MMLU-Pro subset, NIAH-8k.
- **Decision:** continue only if (b)/(c)/(d) beats (a) on math/code beyond the noise and does not lose lm/knowledge.

### L3: the user's idea, fixed K loops + learned readout over all loop states
Run K loops for every token (static graph, predictable tok/s). A per-token readout picks or mixes
{h⁰ (no loop), h¹, …, hᴷ} before the coda:
`h* = Σᵣ αᵣ hᵣ, α = softmax(s(hᵣ, h⁰))`, with s = a small linear/MLP score on RMS-normed states.

- **Why it makes sense:**
  - It fixes overthinking: Ouro 2.6B AIME24 is 70.3 at T=3, 64.7 at T=4 and 39.0 at T=8; LoopCoder regresses at
    ≥ 3 loops.
  - It gives an identity escape: in a retrofit h⁰ = the parent, so initialising α on h⁰ starts at parent quality.
  - It costs µs, against ms-scale weight passes.
  - It is per token and causal, so MTP/spec verification stays exact.
- **Prior art:** ACT's halting-weighted mean of states; Ouro's mixture loss Σ p(t)·Lₜ; InfiLoop content-weighted
  loop residuals; Mixture-of-Looks; DenseFormer/MUDDFormer across layers. No paper found with this exact combination
  for LM decode.
- **Training:**
  - loss = CE(h*) + λ·Σᵣ CE(hᵣ) (dense per-loop CE keeps every state a valid readout; Ouro's 1-loop output is bad,
    MMLU 40 vs 67) + β·entropy(α) against collapse.
  - Soft α during training. At inference, evaluate both soft and hard argmax.
- **KV:** per-loop KV inside the core (last-loop-only in decode as an ablation); the coda sees h*.
- **Diagnostics:**
  - α histogram, share of tokens choosing h⁰;
  - correlation of α with per-token loss (difficulty);
  - "rescued" tokens, where a state before hᴷ is right and hᴷ is wrong.
- **Side use:** α is a free difficulty signal, e.g. to choose MTP-k per cycle or as an exit predictor.
- **Success:** (c) ≥ (b) on math/code by more than the noise at equal tok/s, and (c) ≥ (a) overall.

### L4: weights-stationary GDN-mixer loop kernel (GPU 1; only if L2 arm (e) retains a gain)
- Persistent kernel: mixer projection tiles held in registers/SMEM across loops, a grid barrier (~0.6 µs) per
  loop, GDN state on-chip.
- Target: ≤ 2% step time per extra loop, which makes it `maxtps`-eligible.
- Risk: persistent kernels have measured 1.2–2× slower than graphs so far (analysis #14).

### L5: merge loops with speculation (LoopAhead-style)
- Early-loop states draft and deeper loops verify (lossless; up to 7.8× reported), so loops pay for themselves in
  speed.
- Only after a looped model exists (L2 or L6).

### L6: full retrofit of a tier model (needs rented compute, user approval)
- 4B: ~13B tokens ≈ 1e21 FLOP ≈ ~3 days on 8×H100 (~$2–3k). Then gate at equal tok/s vs the 4B maxtps build and
  vs the 27B tier.
- 27B/35B: only after a 4B win.

## Order and gates
L0 + L1 (now, cheap, in parallel on the two GPUs) → decide modes and layers → L2 (a–e) → if a win, L3 is already
arm (c); L4 if (e) wins → L6 on approval → L5.
