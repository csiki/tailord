# Notes: "The Ultimate MoE Training Handbook" (HF, 2026-11-05) — what applies to Tailord

Source: https://huggingface.co/spaces/huggingface/moe-blogpost (iframe; content at
https://huggingface-moe-blogpost.hf.space/, plain text at `/llms.txt`). Authors: Tazi, von Werra, Wolf. A
Megatron-LM training handbook (chapters 2–3: cluster tests, routing, balancing, expert shape, MTP, systems)
plus a serving chapter (4). Read 2026-11-06. I read the full text and looked at the figure posters
(`/viz/posters/<name>.webp`; the interactive versions are JS). Figures I looked at: serving-smaller-k (4.1),
low-bit-experts (4.2), router-precision (3.1.4), shared-expert-weight (3.4.5), variable-compute-experts,
mtp-layer.

Most of it is about training at cluster scale, and none of that applies to our single-GPU decode. These
sections do not apply: EP/all-to-all, FSDP, EFA, wide-EP decode (4.3) and attention-FFN disaggregation (4.4).
The parts below do apply.

## 1. Serving a smaller top-k (§4, Fig. 4.1). Directly about our 35B. **Tested 11-06; see §6. Union-level gate drop is best; awaiting the user's call.**

- The handbook's measurements are on **Qwen3.6-35B-A3B** (Chen & Yao 2026, Table 5), our model: 256 routed
  experts, trained top-8.
  - The router is *flat*: on WikiText the top-8 hold on average only 0.182 of the softmax mass.
  - With renormalization (`norm_topk_prob`), serving fewer experts inflates each survivor's gate, so the
    *denominator* of the gate matters.
- Their rule: keep the top-k1 experts and divide each gate by the softmax mass of the top-k2
  (k2 ≥ k1, chosen at serve time, no training).
  - k2 = k1 is the usual renormalization.
  - k2 = k (trained) keeps each expert's trained gate.
  - k2 = 2k shrinks every gate (×0.68 at the example token).
- MMLU change vs native top-8 (81.65%):

  | served | k2 = k1 (renorm) | k2 = 8 | k2 = 16 | no renorm |
  |---|---|---|---|---|
  | top-4 | −4.65 | −3.10 | **−0.35** (n.s., p = 0.66) | — |
  | top-6 | — | best PPL | best MMLU | −27.45 |

  - Top-4 halves the activated routed parameters per token (1.006B → 0.503B).
  - Perplexity and MMLU can rank the denominators differently, so score both.
- **Why it matters for us:** experts are the biggest decode family. They take 2150 µs of the 5.8 ms k3 cycle
  (36.8%, at 29% of the bandwidth limit, SOL). The verify reads the *union* of the experts picked by its
  T = 4 tokens, so k1 = 4 roughly halves the slots per layer.
  - It also shrinks prefill expert work (~91 ms of the 4k prefill) and the MTP layer's MoE.
- **Status (2026-11-06):** implemented as an opt-in env, off by default and bit-exact when unset:
  `OOPS_MOE_K` = k1, `OOPS_MOE_KDEN` = k2.
  - `ref_ops.served_k`, `ref_ops.moe` and `prefill_fast.moe_route`.
  - In decode: `topk_union_kernel(KDEN=...)` (extra max-reductions for the denominator) and
    `fast_moe` `L.k/L.kden` (graph path only).
  - Test: `tests/test_served_k.py`.
  - Experiment: `scripts/served_k/quality.py` (teacher-forced NLL/KL vs native top-8) and
    `scripts/queues/served_k_1106.sh`. Results in §6.
  - **This is a lossy build change.** Adopting it needs the quality gate (inner eval) and the user's OK.
    The speed and PPL screen here is only the go/no-go for proposing it.

## 2. Low-bit experts (§4, Fig. 4.2). We already do this

- The handbook recommends routed experts in 4-bit with the rest wider, as gpt-oss, Kimi K3, Qwen3.5-GPTQ-Int4
  and DeepSeek-V4 do. Our 35B build is int4 experts plus int8/int4 dense, which matches.
- Their figure's point: once the experts are 4-bit, batch-1 reads are dominated by the non-expert weights
  (attention, unembedding). Our profile agrees: dense_proj 1.0 ms, lm_head 0.53 ms and draft head 0.22 ms
  together are bigger than the experts' *bytes*.
  - Those families already run at 72–100% of SOL. More gain there needs fewer bytes (int4 dense or lm_head),
    which is a quality question; the 35B QAD decision is still pending with the user.
- QAT for experts happens in post-training (Kimi K3, DeepSeek-V4, GLM-5). This is relevant to the QAD plan.
  Their suggested diagnostic: plot each expert's quantization error against its token count, since rarely
  routed experts may suffer most. That is cheap to add to our GPTQ calibration report.

## 3. Router precision (§3.1, Fig. 3.1.4)

- bf16 router logits flip the top-8 for about 4–5% of tokens vs fp32, from ties under the bf16 spacing.
  DeepSeek-V3.2, GLM-4.5 and Kimi K2.5 compute the router in fp32 at inference. HF Qwen3/Qwen3.5 compute it in
  x.dtype.
- Ours: the router dot is fp32 and the logits are stored in **fp16** (10-bit mantissa, 8× finer than bf16),
  matching HF's fp16 path. Ties resolve to the lowest id and this is exact vs the reference.
- With served k < 8, the k1-th vs (k1+1)-th gap matters instead. Same mechanism, no change needed.
- Note for later: if a chosen expert flips, the result differs from HF but is not "worse". Keep matching the
  reference.

## 4. Variable compute per token (§3.4, Fig. 3.4.x)

- LongCat-Flash (zero-computation experts) and MoDSE/HMoE (heterogeneous widths): compute per token varies at
  a fixed mean. GroveMoE is about 30% slower at inference because of extra kernels.
- The serving analogue for us is **adaptive k per token**: serve experts until the gate mass reaches a
  threshold ("top-p routing"), at fixed weights. In a T-token verify, the cost is the union, so a per-token
  cut only pays if it shrinks the union.
- Follow-up idea after §1 lands: k1 per token = min{k : top-k mass ≥ τ·top-8 mass}, with the k2 = 16
  denominator. The kernel already has every needed piece: sorted max-reductions and the mass.

## 5. Other notes

- **MTP (§3.6, Fig. mtp-layer).** This is the DeepSeek-V3 wiring we use as the draft: hidden-state norm plus
  embedding norm, concat, 2d→d projection, one block, shared head. Megatron's default
  `--mtp-loss-scaling-factor` is 0.1–0.3. Nothing new for serving.
- **Shared experts (§3.4, Fig. 3.4.5).** Qwen3.5/3.6 use a *gated* shared expert, sigmoid(w·x), which takes
  0–50% of each token's output weight. Under served k < 8 with k2 = 16, the routed sum shrinks (Σgates < 1)
  while the shared expert keeps its gate, so the shared share rises. That is part of why k2 = 16 is a mild
  change.
- **Batch-invariant kernels / RL routing replay (§4).** Not relevant to decode speed. If we ever generate RL or
  distillation rollouts with our engine, our graph-captured kernels are batch-*variant* across T
  (verify vs plain). Record routing if needed.
- **Expert load/redundancy (§3.7, EPLB).** Single GPU, not applicable. Our expert-cache simulation
  (`scripts/sim_expert_cache.py`) is the single-GPU analogue.

## 6. Results, 2026-11-06 (data/measurements/served_k/)

**Quality.** 35B int4 build, fast prefill, 65,536 FineWeb tokens (2 × 32k), teacher-forced against native
top-8.
- KL is computed on 2048 positions.
- Noise floor for comparison: fast vs ref prefill gives dNLL ≈ 0.0002 (CI ±0.0005).

| served | mean k | PPL | dNLL [95% CI] | KL mean | argmax agree |
|---|---|---|---|---|---|
| native top-8 | 8 | 9.080 | — | — | — |
| k7, ÷top-8 | 7 | 9.109 | +0.0032 [0.0020, 0.0043] | 0.0069 | 96.1% |
| k7, ÷top-16 | 7 | 9.563 | +0.0519 | 0.0704 | 87.2% |
| k6, ÷top-8 | 6 | 9.189 | +0.0120 [0.0102, 0.0138] | 0.0163 | 93.9% |
| k6, ÷top-6 (renorm) | 6 | 9.290 | +0.0229 | 0.0267 | 91.9% |
| k6, ÷top-16 | 6 | 9.678 | +0.0638 | 0.0845 | 86.1% |
| k5, ÷top-16 | 5 | 9.885 | +0.0849 | 0.1078 | 84.5% |
| k4, ÷top-8 | 4 | 9.588 | +0.0544 [0.0503, 0.0593] | 0.0646 | 87.8% |
| k4, ÷top-4 (renorm) | 4 | 10.264 | +0.1226 | 0.1325 | 82.0% |
| k4, ÷top-16 | 4 | 10.252 | +0.1215 | 0.1470 | 82.1% |
| **τ 0.04** (drop gates < τ, ÷top-8) | 7.95 | 9.078 | −0.0002 [−0.0006, 0.0003] | 0.0015 | 98.6% |
| **τ 0.05** | 7.85 | 9.086 | +0.0008 [0.0002, 0.0014] | 0.0022 | 98.1% |
| **τ 0.06** | 7.60 | 9.086 | +0.0008 [−0.0000, 0.0016] | 0.0040 | 97.4% |
| **τ 0.08** | 6.39 | 9.134 | +0.0060 [0.0043, 0.0076] | 0.0120 | 95.1% |
| **τ 0.10** | 4.64 | 9.288 | +0.0227 [0.0199, 0.0258] | 0.0356 | 91.5% |

Findings:
- **On PPL, the top-16 denominator is the worst choice on our build at every k.** It shrinks every gate by
  about 0.68×, and the gated shared expert keeps its gain, which shifts the output. The handbook's MMLU-only
  result (k4 ÷16: −0.35 points) hides a +13% PPL increase, with argmax agreement at 82%. Plain
  renormalization is in between. **The trained top-8 mass is best:** it keeps each served expert's trained
  gate. The handbook also notes that PPL and MMLU rank the denominators differently.
- **Per-token τ-drop dominates any fixed k**:
  - τ 0.10 serves 4.64 experts on average at +0.023 dNLL, vs fixed k4 at best +0.054.
  - τ 0.08 serves 6.4 at +0.006, vs fixed k6 at +0.012.
  - τ ≤ 0.06 is near-free: about 0.4 fewer experts at +0.0008.
  - The low-gate experts carry little; the 8th expert of a peaked token matters more than the 6th of a flat
    one.

**Speed.** 3090 Ti at 1860 MHz, 35B int4, MTP k3. Columns are tok/s with tokens per cycle in parentheses.
Cycle time = tokens per cycle ÷ tok/s, averaged over T0 and T1. Acceptance from 3 contexts × 256 tokens is
noisy, and routing changes the trajectory, so compare **cycle cost**.

| served | 4k T0 | 4k T1 | 32k T0 | 32k T1 | cycle ms 4k / 32k | Δ cycle |
|---|---|---|---|---|---|---|
| native | 627 (3.12) | 470 (2.31) | 532 (3.09) | 417 (2.39) | 4.94 / 5.77 | — |
| k7 ÷8 | 613 (2.91) | 535 (2.54) | 566 (3.18) | 453 (2.53) | 4.75 / 5.60 | −4.0% / −2.9% |
| k6 ÷8 | 644 (2.94) | 491 (2.25) | 598 (3.26) | 448 (2.42) | 4.57 / 5.43 | −7.5% / −5.9% |
| k6 ÷16 | 724 (3.42) | 542 (2.52) | 620 (3.43) | 480 (2.62) | 4.68 / 5.50 | −5.3% / −4.6% |
| k4 ÷8 | 778 (3.31) | 522 (2.20) | 646 (3.26) | 473 (2.38) | 4.24 / 5.04 | −14.3% / −12.6% |
| k4 ÷16 | 840 (3.66) | 537 (2.31) | 658 (3.39) | 477 (2.44) | 4.33 / 5.13 | −12.5% / −11.0% |

- Fewer experts save less than the expert share of the cycle suggests. Halving k (8 → 4) saves only about
  13% of the cycle, although experts are 37% of it.
  - The verify reads the union over T = 4 tokens, and the grouped GEMVs are latency-bound at 29% of SOL.
  - Per-slot cost is not linear in the slot count.
- The ÷16 rows show *higher* greedy acceptance (3.4–3.7 tokens per cycle). That is not a gain: the weakened
  model is simply easier for its own MTP draft to predict.

**Per-token τ-drop, decode speed:**

| τ | cycle ms 4k / 32k | Δ cycle |
|---|---|---|
| 0.06 | 4.87 / 5.75 | −1.4% / −0.3% |
| 0.08 | 4.73 / 5.58 | −4.3% / −3.3% |
| 0.10 | 4.38 / 5.24 | −11.3% / −9.2% |

- Good quality per expert dropped, but the verify cost follows the *union* over its 4 tokens. Dropping one
  token's weak expert rarely removes that expert from the union.

### Union-level drop (`OOPS_MOE_TAU_U`). Best so far.

- Rule: an expert in the verify union stays, for every token that picked it, only if *some* token of the group
  gives it a gate ≥ τ_u (trained top-8 denominator), or if it is some token's top-1. Dropped experts are
  removed from the union, so their slot is not computed.
- Quality screen: prefill rows are grouped in fours to stand in for the k3 verify
  (`prefill_fast.moe_route`, env `OOPS_MOE_TAU_G` = 4). Decode uses `topk_union_kernel(TAU_U=...)` over the
  T verify tokens; T = 1 draft steps reduce to per-token τ.
  - The prefill emulation drops a low-gate expert for tokens other than the one it is top-1 for, while the
    kernel keeps it for them, so the screen is slightly pessimistic.

| config | union slots / 4 tokens | dNLL [95% CI] | KL | argmax agree | cycle ms 4k / 32k | Δ cycle |
|---|---|---|---|---|---|---|
| native k8 | 19.97 | — | — | — | 4.94 / 5.77 | — |
| fixed k7 ÷8 | 17.67 | +0.0032 | 0.0069 | 96.1% | 4.75 / 5.60 | −4.0% / −2.9% |
| fixed k6 ÷8 | 15.35 | +0.0120 | 0.0163 | 93.9% | 4.57 / 5.43 | −7.5% / −5.9% |
| fixed k4 ÷8 | 10.67 | +0.0544 | 0.0646 | 87.8% | 4.24 / 5.04 | −14.3% / −12.6% |
| τ_u 0.06 | 18.98 | +0.0007 [0.0001, 0.0014] | 0.0031 | 97.8% | — | — |
| **τ_u 0.08** | 16.17 | +0.0015 [0.0004, 0.0026] | 0.0080 | 96.0% | 4.66 / 5.57 | −5.7% / −3.5% |
| **τ_u 0.10** | 12.14 | +0.0069 [0.0050, 0.0090] | 0.0226 | 93.2% | 4.38 / 5.28 | −11.3% / −8.5% |
| **τ_u 0.12** | 8.86 | +0.0282 [0.0249, 0.0318] | 0.0516 | 89.4% | 4.12 / 4.97 | −16.6% / −13.9% |
| τ_u 0.15 | 5.68 | +0.1300 | 0.1697 | 81.4% | — | — |
| τ_u 0.20 | 3.50 | +0.3583 | 0.4273 | 72.2% | — | — |

- At equal cycle cost, the union drop costs about **¼–½ the dNLL** of fixed k:
  - τ_u 0.10 matches fixed k ≈ 5 on speed at +0.007 (fixed k5 would be about +0.03).
  - τ_u 0.12 is faster than fixed k4 at half its damage.
- There is a cliff past 0.12.
- Candidates for the quality gate:
  - **τ_u 0.08**: ≈ +6% tok/s, dNLL +0.0015, about 7× the prefill-noise floor.
  - **τ_u 0.10**: ≈ +10–12% tok/s, dNLL +0.007.
  - The gain assumes acceptance stays the same. The greedy acceptance seen here is within the noise of
    3 × 256-token runs.
- **Not adopted.** This is a lossy model change: it needs the user's OK and the inner-eval gate (A6000).
  The env stays unset everywhere; unset, the code paths are unchanged (tests: `tests/test_served_k.py`,
  96 MoE/prefill tests pass).

**Next if approved:**
1. Inner eval (v3 mix) of the int4 build at τ_u 0.08 and 0.10 vs native. The fast prefill reads the same env,
   so set it for the child.
2. A longer acceptance measurement (contexts ≥ 8, n-new 512) at τ_u 0.10.
3. Lossless variant, *estimated not worth it*: apply the drop only to the MTP draft layer's MoE, since the draft
   affects acceptance only. That MoE runs about 3 T = 1 calls per k3 cycle, roughly 100 µs (2%), so the saving
   would be under 1% and would cost acceptance.
