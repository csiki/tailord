# Quality-side audit of the user's RTX 3090 Ti designs

*2026-11-01. Scope: the capacity/expressivity side only. That covers knowledge numbers, quantization, MTP acceptance, heal cost, retrofit feasibility, Engram, looping and the long-context rule. Speed/simulator claims are not audited here.*
*Inputs audited:*
- `Tailord 3090 Ti Designs.md`, `oops_profiling/final.html`, `report.html`;
- `quality.py` (= `quality_v3.py`), `inherit.py`, `sens_quality.py`, `final_table.py`;
- `final_two.json`, `v5_J.json`, `best_mix.json`, `v5_B400.json`, `search_result*.json`.

*Our side:*
- `docs/research/{02,04,05,06}`, `docs/research/cn/*`;
- the T0 prior `oops/expressivity/t0.py` with `expressivity/data/t0_fit.json` (fit `t0-full-20261028`);
- `data/evals/*compare.json`, `data/quant/proxy_*.json`, `docs/fast_decode_3090ti.md`.

**Confidence:** H = measured by us, or a primary source with a matching setup. M = primary source with a different setup, or our calibrated T0. L = extrapolation or no direct evidence.

---

## 0. Bottom line

1. **The backbone capacity numbers are roughly consistent with our T0. The headline "Knowledge" numbers are not.**
   - Without Engram, the user's model and T0 at 3-bit QAT agree to within ±15%:

     | | Lite | main | XL | Pool | Deep |
     |---|---|---|---|---|---|
     | user | 11.1 | 18.6 | 20.3 | 18.9 | 23.3 |
     | T0 | 11.7 | 21.2 | 21.4 | 20.4 | 20.6 |

   - The agreement is partly a cancellation:
     - T0 gives MoE more leverage than the user's model does. At bf16, T0 gives 26–27B for the 512-expert designs, versus 20–22B from the user's model.
     - But T0's fitted 3-bit QAT factor is 0.78, versus the user's 0.94.
   - The headline numbers then add Engram (+26% for main, +39–40% for XL/Pool/Deep) and, for Deep, a ×2.23 "bench-eq" loop/core multiplier. Neither credit is supported at that size, especially in a retrofit.
2. **T0 cannot rank these designs.**
   - Its 80% CI is roughly ±50%.
   - Its MoE ranking skill in the 10–30B bucket is ρ≈0.48–0.50, no better than the parameter-count baseline (0.50).
   - main, XL and Pool (backbones 20.4–21.4B) are therefore indistinguishable. Their table differences come almost entirely from the assumed Engram value.
3. **Alternative MoE-leverage laws cut the 512-expert designs by 1.7–2.7×.**
   - Ling-style EL ∝ a^−0.55 gives main 12.1B.
   - √(active·total) gives main 7.9B.
   - Under these laws, main ≈ Qwen3.5-35B-A3B run at int4 (12.0B / 7.1B under the same laws). So most of the design's advantage is speed, not knowledge.
4. **Lite is below its own parent run at int4.**
   - Lite: 11.7B (T0).
   - Qwen3.5-35B-A3B: 15.6B with GPTQ-int4, 17.4B with QAT-int4, and it fits in 18.5 GiB with 128k 8-bit KV.
   - Lite is a speed tier, never "maxtps".
5. **XL, Pool and Deep cannot be derived from any named parent, even by the user's own `inherit.py`.**
   - They grow GDN d_k (to 192/256), expert width (to 768/1024), the shared expert (to 1024) or d_model (to 2560).
   - Lite, main and the report winner also fail `inherit.py`, because fs=1024 > the parent's 512. main also changes the tokenizer (100,352 vocab).
   - Only the report's "Next-80B child" passes.
   - The 50–400B heal-token and $1k–$20k figures are hand-entered in final.html, not computed by any code. They sit at the optimistic corner: ~40% MFU, $2/H100-h, one successful run.

---

## 1. Recomputed capacity

Dense-equivalent non-embedding params, in billions. Column definitions:

- **user**: their `quality.py` as it now stands (ParetoQ-anchored Q tables, v3 Engram).
- **T0 bf16 / T0 q3**: `oops.expressivity.t0.predict` with D = 25T. q3 is 3-bit QAT (γ_qat = 1.99, so ×0.778). The 80% CI is for q3.
- **Ling**: N_act·a^−0.55, capped at N_total, then ×0.778.
- **geo**: √(N_act·N_tot)·0.778.

Neither T0 nor the alternative laws model Engram, loops, head dims or state size.

| model | layers / ratio / experts | total / active (B) | user (no-Engram) | user Knowledge | T0 bf16 | T0 q3 [80% CI] | Ling q3 | geo q3 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B (ref, bf16) | 48L dense-attn, 128e/top-8 | 29.9 / 2.73 | 14.6 | 14.6 | 13.7 | – | 12.5 (bf16) | 9.0 (bf16) |
| Qwen3.5-35B-A3B (parent, bf16) | 40L 3:1, 256e/top-8 | 33.6 / 2.44 | 15.0 | 15.0 | 20.1 | int4-GPTQ ≈ 15.6, QAT4 ≈ 17.4 | 15.4 (bf16) | 9.1 (bf16) |
| Qwen3-Next-80B (parent, bf16) | 48L 3:1, 512e/top-10 | 79.1 / 3.25 | 29.1 | 29.1 | 42.8 | – | 26.9 (bf16) | 16.0 (bf16) |
| Qwen3.8-Flash-Next (bf16, excl. n-gram) | 48L 3:1, 512e/top-10, d2560 | 123.8 / 5.34 | 60.4 (incl. 51B n-gram) | – | 69.6 | – | 44.2 (bf16) | 25.7 (bf16) |
| **Lite** | 35L 4:1, 256e/top-8 | 29.1 / 1.76 | 11.1 | **11.1** | 15.1 | **11.7** [7.9, 17.4] | 8.2 | 5.5 |
| **main** | 35L 4:1, 512e/top-8 | 57.3 / 1.78 | 18.6 | **23.5** | 27.3 | **21.2** [14.0, 32.2] | 12.1 | 7.9 |
| **XL** | 24L 3:1, 512e/top-10, f1024 | 58.7 / 1.86 | 20.3 | **28.1** | 27.6 | **21.4** [14.1, 32.6] | 12.0 | 8.2 |
| **Pool** | 36L 5:1, 256e/top-4, d2560 | 55.3 / 1.80 | 18.9 | **26.4** | 26.2 | **20.4** [13.5, 30.8] | 11.8 | 7.8 |
| **Deep** | 24L 2:1, 512e/top-16 + loops | 58.6 / 2.39 | 23.3 | **32.3** (bench 72.1) | 26.5 | **20.6** [13.6, 31.0] | 12.1 | 9.2 |
| Report winner (v1 model said 17.3) | 35L 4:1, 512e/top-8, vocab 100k | 57.2 / 1.66 | 15.4 | 15.4 | 26.2 | 20.4 | 11.3 | 7.5 |
| Report "Next-80B child" (said 18.0) | 35L 4:1, 512e/top-10 | 57.0 / 1.77 | 16.0 | 16.0 | 26.1 | 20.3 | 11.4 | 7.8 |

Notes on the table:

- **Report vs current model.** The report's 17.3B and 18.0B were produced by the v1 `quality.py` (3-bit = 0.88). Under the current code the same genomes score 15.4B and 16.0B. So report.html and final.html sit on different capacity scales, and the report text still describes the QTIP 0.80 scale, which no longer exists in the code.
- **Main vs Lite.** "Twice Lite's knowledge" depends on the law:

  | | ratio | Engram |
  |---|---|---|
  | user | 2.1× | included |
  | user | 1.68× | excluded |
  | T0 | 1.81× | excluded |
  | Ling | 1.48× | excluded |
  | geo | 1.42× | excluded |

  Doubling experts at fixed active params is worth roughly 1.4–1.8×, which is consistent with the Kimi K2 sparsity law and Ling EL (direction certain, size uncertain).
- **T0 out of sample.** In the held-out dense→MoE backtests, T0's log-N residual (pred − obs) averaged +0.38 to +0.84, so T0 tends to over-credit MoE out of sample. The individual Qwen3-30B-A3B residual is small (−0.03 to +0.33).

Reproduction: the T0 summaries were built from each genome with the user's `arch.counts` (act-ratio and G as in `archspec_compat`: shared expert counted as fs/f experts, G = 4d/f), then `t0.predict(summary)`.

---

## 2. Claims table

| # | Claim (where) | Their number | Our estimate | Evidence | Conf. |
|---|---|---|---|---|---|
| 1a | Lite knowledge (final.html) | 11.1B | 8–12B, central 11.7B (T0); 5.5B (geo law) | §1 table; T0 CI [7.9, 17.4] | M |
| 1b | main knowledge | 23.5B | 12–23B: backbone 21.2B (T0) or 12.1B (Ling), plus Engram 0–25% if it heals as a retrofit | §1; §2 row 6a | L–M |
| 1c | XL knowledge | 28.1B | 13–24B: backbone 21.4B (T0) / 12.0B (Ling), plus Engram 0–15% | §1; Engram saturation (Qwen3.8 Tab. 8) | L |
| 1d | Pool knowledge | 26.4B | 12–22B, plus a long-context risk penalty (5:1) | §1; Kimi Linear F3 | L |
| 1e | Deep knowledge / bench-eq | 32.3B / 72.1B | knowledge 13–23B; bench-eq ≈ 1.05–1.3 × knowledge ≈ 15–30B | §1; SMELT; Ouro | L |
| 1f | "Twice Lite's knowledge at the same speed" | 2.1× | 1.4–1.8× without Engram | §1 | M |
| 1g | Winner 17.3B; Next-80B child 18.0B (report) | 17.3B / 18.0B | 11–20B (T0 20.3–20.4B; the current user code gives 15.4B / 16.0B) | §1 | M |
| 1h | Capacity anchors: 30B-A3B ≈ 13.2B, Next-80B ≈ 31.2B | 2 points, 1 fitted parameter | T0 (183 models, 36 pairs) gives 13.7B and 42.8B; MoE ranking ρ≈0.5 in 10–30B | `backtest_results.json` | M |
| 1i | MoE leverage (1/a)^0.74, 2% clamp | EL 17–18 at a≈2% | T0 effective EL ≈ 10 for main (e1 = 0.71 with total-param soft cap κ = 0.73); Ling ≈ 8.7; geo ≈ 5.7 | `t0_fit.json`; Ling EL 2507.17702 | M |
| 2a | 3-bit QAT quality (current code) | ×0.93 (int) / ×0.94 (LUT); with head/KV/pregate ×0.92–0.94 | ×0.78 (T0 fitted QAT, γ = 1.99); ParetoQ converted with the Llama-3 1B→8B slope gives ×0.63–0.81 | `lowbit_trainability.md` §A.2: ParetoQ 3-bit −0.8 (1B) / −1.8 (8B) pts | M |
| 2b | Report: 3-bit anchored on QTIP Llama-2 = 0.80 | 0.80 (report text) | The code no longer uses it; final designs use 0.93–0.94. Report and final are on different scales. | `quality.py` vs `quality_v2.py` | H |
| 2c | Implied PTQ baseline | int4 0.97 | Our int4 RTN on Qwen3.5-4B fails the gate (code 0.887, knowledge 0.955, multihop-4k 0.69, ΔNLL +0.046). GPTQ-int4 passes (lm 0.984, knowledge 0.987, ΔNLL +0.021 ≈ ×0.77 effective params at the Chinchilla slope, which matches T0's PTQ-4 factor of 0.776). int8 passes. | `data/evals/*compare.json`, `data/quant/proxy_*.json` | H |
| 2d | 3-bit QAT of 256–512-expert MoE heals in 10B extra tokens | +10B tokens | Unproven. No public 2–3-b QAT of MoE experts at 5–20B active. Each expert sees only K/E ≈ 1.6–3% of QAT tokens (≈0.2–0.6B per expert for 10–30B tokens), vs ParetoQ's 10B for every weight. "Experts mostly frozen" (final.html) contradicts 3-bit QAT unless only scales/LUTs train (EfficientQAT E2E-QP is weaker). | `lowbit_trainability.md` §C gaps | L |
| 2e | 4-bit LM head costs 1% | ×0.99 | Larger. Our int4 head drops MTP-1 acceptance from 0.88 to 0.80 (4k). Our rule is LM head ≥8b. | `fast_decode_3090ti.md`; lowbit §A.4 | H (acceptance), M (quality) |
| 2f | bf16 DeltaNet state costs 1% | ×0.99 | Unmeasured. Qwen ships fp32 state; our rule is fp16/fp32 storage with fp32 accumulation (MiniMax/K3 precision lessons F12). | `kimi_minimax_step.md` §4 | L |
| 2g | 3-bit beats 4-bit unless 3-bit loses >30% | robust | Agree in direction: T0 q3/q4 ≈ 0.90, so 3-bit still wins on capacity per byte. Absolute numbers are ~17% high. | T0 | M |
| 3a | MTP acceptance: first draft 0.85×0.97, decay 0.92 per depth | MTP-2 2.45, MTP-3 2.89 tok/step | First draft 0.72–0.85 (central 0.78; 0.74 with a 4-bit head), conditional 0.69 / 0.64 (FastMTP). MTP-2 2.1–2.5 (central 2.3); MTP-3 2.4–2.9 (central 2.6). That is −5 to −15% tok/s. | Measured Qwen3.5-4B MTP-1: 0.94 int8, 0.88 int4 + int8 head, 0.80 int4-all (4k); 0.63–0.74 at d=0. FastMTP 81/56/36% cumulative. DeepSeek-V3 85–90% (bf16). Qwen3.8 Flash-Next 4-step τ = 4.06 (bf16, in-house). | M |
| 3b | MTP heads for depth 2–3 need +3B tokens each | 3–6B | Plausible for the head (FastMTP self-distillation is cheap). Acceptance after pruning plus 3-bit is the unknown: drafts must match the *pruned 3-bit* target, so measure after QAT. | FastMTP; our MTP-1 data | M |
| 4a | Heal tokens: Lite 50B, main 180B, XL 250B, Pool 300B, Deep 400B | hand-entered (no code produces them) | Lite: 50–200B (6 axes changed plus 3-bit QAT plus 128k heal; Nemotron Elastic needed 63B + 150B at 49K for RULER-128K). main: 180B only if derived from Next-80B with vocab trimming; Engram retrofit unknown; via Qwen3.5 the 256→512 experts is upcycling-class (~1T). XL/Pool/Deep: not derivable (§3), so from-scratch-class, ≥1–2T tokens. | Puzzle 45B (70B→51B); Minitron ~94B; Nemotron Elastic 213B; Jet-Nemotron 400B + 10k H100-h search; upcycling ~1T; our 06 plan for 35B-A3B expert pruning 0.5–0.8B | M |
| 4b | H100 cost: Lite $1k, main $4k, XL $6k, Pool $8k, Deep $20k | – | At their tokens: Lite $1.5–4k, main $6–15k, XL $8–21k, Pool $13–32k, Deep $30–90k (15–25% MFU realistic for d=2048, f=512 fine-grained MoE with QAT plus a teacher forward; $2–3/h). Their figures equal ~40% MFU at $2/h. Add ×1.5–3 for ablations and failed runs. | FLOPs = (4.5–6)·N_act + 2·N_teacher per token; Deep ×2.4 for loop plus core | M |
| 4c | Report: Next-80B child, 52B tokens ≈ 2k H100-h | 2k H100-h | 52B × 17 GFLOP/token = 8.9e20 FLOPs, which is 0.6k H100-h at 40% MFU or 2.4k at 10%. That is internally inconsistent with final.html's $1k for 50B (≈450 H100-h). | arithmetic | H |
| 4d | "8× (4×A100-40GB)" wall times | 2–38 days | They imply ~37% MFU on A100. A 57B-total student plus an 80B teacher does not fit one 4×40 GB node in bf16, so it needs cross-node expert parallelism (or offline top-k teacher logits) and MFU drops. Expect ×1.5–3 longer. | arithmetic | M |
| 5a | "All derive from the Qwen3.5/3.6-35B-A3B layer family"; Lite "parent layout kept", evidence "solid" | – | Lite changes 6 axes vs Qwen3.5-35B-A3B: 40→35 layers, ratio 3:1→4:1 (10→7 global), attention 16q/2kv×256 → 8q/1kv×128 (4× smaller), GDN v-heads 32→16, shared expert 512→1024 (grows), and vocab 248k→152k (no logit KD). Not "solid". | `inherit.py` returns None for Lite vs every parent; §3 | H |
| 5b | Layer dropping and global-attention removal heal | implicit | Depth pruning heals in dense models (Minitron) and hybrids (Nemotron Elastic). Removing *global* layers from a trained hybrid is the risky part: retrieval heads sit in few layers (PostNAS shows placement matters per task). | 06 §2; 04 §2.4 | M |
| 5c | Attention head and head-dim pruning (16×256 → 8×128, 2→1 KV) | in heal | Partial evidence: MHA2MLA/TransMLA/X-EcoMLA (KV compression at ≤8B dense, 0.3–7B tokens); K2 128→64 heads costs 0.5–1.2% loss (from scratch). None at hybrid MoE scale or to MQA-128 at 128k. | 06 §2; kimi doc §5 | L–M |
| 5d | GDN changes: v-heads halved, d_k 128→64 (winner), 128→192/256 (Pool/XL/Deep) | in heal | Head pruning has a Mamba-head precedent (Nemotron Elastic). Shrinking d_k changes the L2-normalized key space (no precedent). *Growing* d_k cannot be inherited: it means new GDN layers (PostNAS-class retraining). Puzzle has never been published for GDN. | 06 §1 risk note | L |
| 5e | Expert count/width changes | in heal | Pruning: REAP is near-lossless at −25% and degrades at −50%, especially on code. Lite from Next-80B is −50%; Pool from Next/Flash-Next is −50% *and* top-K 10→4. Growing (main via Qwen3.5: 256→512; XL/Deep f 512→1024; fs 512→1024) is upcycling, ~1T tokens of evidence. XL's MoE (512×f1024, top-10) matches only Qwen3.5-397B-A17B, which would need a 6.7× Minitron-style prune (d 4096→1536, 60→24 layers); Minitron evidence is ~2×. | 06 §2 REAP, upcycling rows | M |
| 5f | Tokenizer change (main/winner vocab 100,352) | vocab ≥100k → no penalty | Breaks logit distillation from any Qwen parent unless it is a strict trim of the 151k vocab. Qwen3.5/3.8 use 248k, so trimming to 100k drops 60% of tokens. Cross-tokenizer KD is weaker. | 06 §1 tokenizer note | M |
| 5g | MiniMax SWA lesson applies? | used for the "≥6 global" rule | MiniMax M2's failed SWA retrofit via CPT (F6) says do not retrofit local or linear layers into a trained model. Raising the linear ratio from 3:1 to 4:1/5:1 by deleting global layers is a milder version of the same move. | `kimi_minimax_step.md` F6, F7 | M |
| 5h | "Parallel blocks, negative-eigenvalue DeltaNet ... at no cost" | free | Not free in a retrofit. Sequential→parallel blocks changes every layer's function. Negative-eigenvalue β∈[0,2] changes the GDN transition. No retrofit evidence for either in our docs. | 04 §2.1 (Grazzi: trained from scratch) | L |
| 6a | Engram 25B adds +26% dense-equivalent (main) | +26% | +0–25% if trained jointly; unknown as a retrofit. Engram-27B (5.7B swapped from experts) gave loss −0.010, MMLU +3, BBH +5, HumanEval +3, NIAH 84→97. Qwen n-gram (additive, one layer at L2): loss −0.044, avg +2.5, with benchmarks saturating at ~50× vocab (~30B params at d2560 [est.]). At iso-total, n-gram vs experts showed no benchmark gain. All evidence trains tables from scratch. | `deepseek.md` §2.10; `qwen_ant_bytedance.md` §1.9 Tab. 7–9 | M (from scratch), L (retrofit) |
| 6b | Engram 50B adds +39–40% (XL/Pool/Deep); "past tested size" | +39% | In absolute size, 50B is shipped: Qwen3.8 Flash-Next 51B, DeepSeek V4.1 196B. The untested parts are (i) table/backbone ratio 0.85 vs production 0.36–0.41 (only Engram-40B at ~0.86, small scale) and (ii) retrofit. Benchmark saturation means 25B→50B adds ≈0–10%, not +13%. | same | M |
| 6c | Engram × MTP interaction | not modeled | Compatible: Flash-Next ships n-gram plus MTP with 4-step τ = 4.06. Costs: (i) drafted tokens need their own n-gram rows. Those lookups are known only after drafting, so they sit on the verify critical path: one PCIe round trip (~5–10 µs) plus 3–4 × ~5 KB per step. That is ≤1% of a ~1.8 ms step but is not prefetchable as in the Engram paper. (ii) The MTP drafter sees n-gram information only through the trunk's hidden state. (iii) n-gram drafting and Engram both exploit repetition, so their gains are not independent. | Qwen3.8 §1.7, §1.9 | M |
| 7a | Looping ×4 ≈ 2× bench (Ouro discounted from 3×) | LOOP_GAIN 2.0 | Ouro's 3× is for 4 loops over the *whole* dense model trained from scratch on 7.7T tokens, on reasoning only (knowledge unchanged). SMELT (MoE, middle half looped ×2, from scratch) reports only 6.8–18% training-FLOP savings. LoopCoder-v2: loop 2 does most of the refinement. No retrofit evidence. | `qwen_ant_bytedance.md` (Ouro, SMELT); `arxiv_sweep.md` #79–81 | M |
| 7b | Deep: 2× loop on half the model plus a 30M core × 8 iterations | ×2.23 bench (loop ×1.29, core supplies x=4.0 of 4.5) | ×1.05–1.3. The core term counts each iteration of a 30M block as a full layer of depth (min(1, 30M/(12d²)) = 1 at d = 1536), adding ~96 "layers". No published evidence for tiny-core recurrence. | `quality.py` `n_bench` | L |
| 8a | Long context: "≥6 global attention layers" (from MiniMax M2) | hard rule | Our rule is a ratio, linear:global ≤3:1 (`trainability_rules.yaml` allows ≤4). Evidence: Kimi Linear 7:1 and 15:1 worse than 3:1; MiniMax 7:1 multi-hop deficits invisible on MMLU; the Qwen family is uniformly 25% global. Lite/main/winner (4:1) violate ≤3:1; Pool (5:1) violates both; XL (3:1) and Deep (2:1) pass. | `kimi_minimax_step.md` F2, F3; YAML | M |
| 8b | 6–7 global layers hold retrieval at 128k (flagged by the user as "to measure") | assumed | Higher risk than the count suggests. Global KV width is 1 KV head × 128 (MQA), so 6–8 layers carry 768–1024 KV dims/token vs 5120 (Qwen3.5-35B) and 6144 (Next-80B), 5–7× less. Our int4-RTN multihop-4k fell to 0.69 (GPTQ 0.92), so multi-hop is the most quantization-sensitive metric we have. Expect MRCR/multi-hop regressions at 3-bit. T0's recall score does not see head width. | `data/evals`; Step-3.5 F9; Qiao 2606.15378 | M |
| 9 | Naming "tailord-<base>-3090ti-…-maxtps" | – | See §4: only Qwen3.5/3.6-35B-A3B and Qwen3.8-27B fit unpruned. Lite/main are speed tiers, not maxtps. | §4 | H (fits), M (tiers) |

---

## 3. Per-design notes

**Lite.**
- Backbone numbers are fine; the 11.1B claim is plausible (T0 11.7B).
- But it is **below Qwen3.5-35B-A3B at GPTQ/QAT int4** (15.6–17.4B T0; fits in 18.5 GiB with 128k 8-bit KV under the user's own memory model).
- Lite therefore buys speed with capacity. Its tier is a speed tier (e.g. `…-1000tps`), not maxtps.
- Its tokenizer (151,936) is Qwen3/Next, not Qwen3.5. Its shared expert (1024) exceeds both parents' (512).
- Build-first value as a pipeline test still holds. Use fs = 512 and the parent's own vocab so it is a genuine prune.

**main ("Tailord-3090Ti").**
- Structurally this is "Qwen3-Next-80B pruned to 35 layers with MQA-128 attention".
- It is derivable only from Next-80B, and only after fixing fs to 512 and keeping (or strictly trimming) the 151k vocab.
- Its knowledge edge over Lite is 1.4–1.8× before Engram.
- The Engram credit (+26%) has zero retrofit evidence.
- Ratio 4:1 violates our ≤3:1 rule.

**XL.**
- Not derivable from any named parent: GDN d_k 256, experts f1024, fs 1024, d 1536.
- The "Engram past tested size" label is outdated in absolute terms (51B and 196B tables ship), but valid on ratio and retrofit.
- Its backbone equals main's under T0, so its claimed +20% over main is all Engram.

**Pool.**
- Not derivable: d 2560 > 2048 for Next/Qwen3.5. Versus Flash-Next, it needs d_k 192, f 768 and fs 1024 to grow, −50% experts, and top-K 10→4.
- 5:1 is the least safe ratio in the set.
- It is the strongest candidate to drop or re-search under the ≤3:1 constraint.

**Deep.**
- Knowledge is ≈ the others. The bench-eq of 72.1B rests on an invented core-depth term.
- 437 tok/s (2.7× slower than XL) for an evidence-backed gain of ≤30%: dominated.
- The user's own "proxy run first" gate is correct.

**Report winner / Next-80B child.**
- The child is the only genome that passes `inherit.py` (52B tokens).
- Our cost for it: 0.6–2.4k H100-h at 10–40% MFU (the report says 2k).
- Risks:
  - d_k 128→64 GDN state shrink (no precedent);
  - attention 16×256 → 8×128 with 2 KV heads;
  - 12 → 7 global layers (4:1).
- This should be the first real retrofit target, after re-search at ≤3:1.

---

## 4. Base models implied by the naming

Fits use the user's `arch.memory` at 128k context with 8-bit KV, 8-bit head and MTP-1, against 22 GiB usable.

| base | shape | 3-bit (int g128) | 4-bit | pruning to fit 22 GiB | tiers that make sense |
|---|---|---|---|---|---|
| Qwen3.5/3.6-35B-A3B | 40L d2048, 256e/top-8 f512, 10 global ×(2kv×256), vocab 248k | 14.5 GiB | 18.5 GiB | none | **maxtps**: int4 GPTQ/QAT + MTP + n-gram drafting (our gate passes at int4-GPTQ on 4B). Speed tiers: Lite-like prunes. |
| Qwen3-Next-80B-A3B | 48L d2048, 512e/top-10 f512, vocab 152k | 31.8 GiB | 41.0 GiB | ≥34% of experts at 3-bit (E≈336), 50% at 4-bit (E≈256). REAP: 25% near-lossless, 50% degrades on code. | No true maxtps: the base never fits, so define the baseline as the best fitting prune. Speed tiers: main, winner, child. |
| Qwen3.8-27B (dense) | 64L d5120, 16 global ×(4kv×256), vocab 248k | 14.7 GiB (10.5 weights + 4.0 KV) | 17.5 GiB | none | **maxtps only.** Raw decode ≈ 65 (4b) to 85 (3b) tok/s, ≈ 120–150 with MTP. 500/200 tps tiers would need MoE-ification (upcycling, ~1T tokens). |
| Qwen3.8-Flash-Next | 48L d2560, 512e/top-10 f640, 24q/2kv×256 QSA, GR 4-branch, 51B n-gram tables | 49.1 GiB | 63.5 GiB | ~59% of experts at 3-bit (E≈208), ~70% at 4-bit (E≈152): beyond REAP evidence | The only base whose n-gram/Engram memory is **pretrained**: 51B tables ≈ 51 GB at fp8 in host RAM; bf16 (102 GB) is tight in 128 GB. Active 5.3B gives ≲400 tok/s raw at 3-bit. Any 24 GB tier is a heavy prune. QSA only helps beyond 64k. |

**What "maxtps" (strictly improve base quality without slowing) can actually use, with evidence:**
- Low-bit can only *lose* quality. int8 passes our gate, but on a 24 GB card int8 fits only for Qwen3.8-27B-class at ≤~20 GB, and 27B int8 = 27 GB does not fit.
- So maxtps on a 3090 Ti has to define its baseline as "the parent at the best precision that fits".
- Gains must come from:
  - KD from a stronger teacher (Jet-Nemotron beat its parents with 400B tokens of extra data);
  - MTP and n-gram drafting (speed);
  - possibly Engram tables (retrofit unproven; native in Flash-Next).
- "Fill idle VRAM with experts" is upcycling (~1T tokens of evidence), not a heal.

---

## 5. What to fix or measure first

1. **Put `quality.py` on one scale.** Either adopt T0's QAT factor (3-bit 0.78, 4-bit 0.87) or justify 0.94 with a measurement. Regenerate final.html and report.html from the same code. Make `inherit.py` produce the heal-token and cost columns. Today they are hand-entered and disagree with each other by ~4×.
2. **Add hard constraints to the search:**
   - linear:global ≤3:1, or a ratio-scaled global-KV-width floor rather than "≥6 layers";
   - LM head ≥8b;
   - fp32 or fp16 GDN state;
   - the parent's vocab;
   - no growing dims (d, d_k, f, fs, E) when a parent is claimed.
3. **Run the cheapest decisive measurements on our stack:**
   - (a) GPTQ-3 and QAT-3 on Qwen3.5-4B through the existing gate (compare to the int4 0.984/0.987);
   - (b) MTP-1/2/3 acceptance after 3-bit plus a 4-bit vs 8-bit head (extends `fast_decode_3090ti.md`);
   - (c) REAP-style 25/50% expert pruning of Qwen3.5-35B-A3B through the gate, including multihop-4k and 32k.
   All three are inference-only, or nearly so, on the A6000/3090 Ti.
4. **Engram:** treat it as 0 in the objective until a proxy retrofit shows gains. Run a 1–3B MoE proxy, pretrain, then add tables during a short continued-pretraining phase, vs tables from the start. If the gain only appears from scratch, Flash-Next is the only base for Engram tiers.
5. **Loops/core:** set LOOP_GAIN by the SMELT result (≈ +10%) until a proxy shows more. Drop the core-depth term.
