# tailord — Hardware-Tailored LLMs: Plan v3

*2026-11-01. Supersedes v2 (`plan/archive_PLAN_v2.md`). Merges our measured stack with the user's independent research (`Tailord 3090 Ti Designs.md`, `Tailord RTX 3090 Ti profiling plan.md`, `docs/user_research/oops_profiling/`). Audits: `docs/user_research/critique_simulator.md`, `critique_quality.md`, `measured_moe_3090ti.md`, `sim_recal/`.*

---

## 1. Naming and product definition

`tailord-<base>-<hw>-<agents>-<tier>`

- **base:** the parent model (`Qwen3.6-35B-A3B`, `Qwen3.5-4B`, `Qwen3.8-27B`, …), or `native` for a from-scratch architecture.
- **hw:** e.g. `3090ti`. The same name on different hardware is a different model.
- **agents:** `sa` (1 agent, batch-1 decode), `ma` (pool of agents; the default design point is 8), or `mN` (exactly N concurrent agents). The objective changes with N, because N decides the MoE expert union, the KV budget per agent and the prefill share.
- **tier:** the throughput-vs-capacity trade-off.
  - **`maxtps`:** the fastest model that is **≥ the base model's quality on every eval category** (monotone acceptance, measured). *Gate (rule A, final 2026-11-02):* (1) per category, non-inferior: P(child < (1−δ)·parent) < 0.10 (paired bootstrap, eval suite v3), δ = 0.5% for lm, knowledge, math, code_ll and 2% for code pass@1 and long_context; (2) pooled mean ratio across these six categories ≥ 1.000. IFEval optional for base models.
  - **`<N>tps`** (e.g. `500tps`, `200tps`, `100tps`): the highest-capacity model whose measured per-agent decode speed is ≥ N on the reference workload. Milestones are targets, not contracts: if the frontier point lands at 80 instead of 100, it ships as `80tps`.

**Reference workload** (defines tps): decode tok/s per agent at 32k context, greedy, MTP/drafting on, reported also at 4k and 128k. For `ma`/`mN` it is per-agent tok/s with N agents decoding concurrently, plus measured TTFT for tool-output prefill on recorded agent traces.

Examples in scope: `tailord-Qwen3.5-4B-3090ti-sa-maxtps` (pipeline proof), `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps` (first real product), `tailord-Qwen3.6-35B-A3B-3090ti-m4-maxtps`, `tailord-Qwen3.8-27B-3090ti-sa-maxtps` (capacity tier), `tailord-native-3090ti-sa-500tps` (needs rented training compute).

---

## 2. What we take from the user's research

1. **The core thesis is right, and our measurements confirm the direction.** On this card, capacity lives in VRAM (inactive experts are nearly free in time), speed lives in the active path, and idle tensor cores should be spent on verifying several tokens per weight pass.
2. **Simulator structure (`sim3`, per-SM fluid-flow event simulation) is sound.** Ported to our measured constants it predicts llama.cpp and our fast path within 6.9% mean / 12.9% worst error. We adopt it as the fast inner-loop model, replacing its flat efficiency constants with our per-shape measured tables.
3. **Search findings worth keeping:**
   - the speed/capacity frontier is flat from ~150 to ~1,000 tok/s and falls off past ~1,300;
   - fill VRAM with inactive experts;
   - a shared expert is the cheapest active capacity;
   - pre-gated routing;
   - ≥ 6–7 global attention layers for 128k retrieval;
   - head dim ≥ 128 (head dim 64 decodes badly).
4. **Engram / n-gram tables in host RAM are the right "free capacity" lever.** They are prefetchable from token IDs alone and cost < 1% even on our gen3 ×4 PCIe link. They also ship at 51B in Qwen3.8-Flash-Next, so the size is proven.
5. **The profiling plan and acceptance gates** (curves, not points; fit primitives first and compose; never call a fitted number validated) are adopted as-is.
6. **The ablate-the-parent method** (per-layer/head/expert loss deltas, inference-only) and probe batteries replace multiplicative quality guesses. This is exactly the measurement our T0 lacks.
7. **The naming scheme and tier semantics** (above).

---

## 3. Critique (evidence in the audit docs)

**Speed side**
- **The headline speeds are 13–29% optimistic** once anchored on our measured fast path:

  | Design | Original claim (tok/s) | Anchored on our measurements |
  |---|---|---|
  | Report winner | 1,240 | ~906 |
  | Lite | 1,153 | 872 |
  | main | 1,190 | 891 |
  | XL | 1,101 | 833 |
  | Pool | 828 | 724 |
  | Deep | 437 | 347 |

  A stacked pessimistic case is −45%.
- **The biggest measured miss is fine-grained MoE at batch 1:**
  - a full MoE layer runs at 57–68% of SOL in int4 (Qwen3.6-35B-A3B shape: 30.0 µs vs 17.3 µs SOL);
  - the experts alone run at 71–78%;
  - router + top-k + combine cost a fixed 11–17 µs per layer.

  The designs assume near-SOL.
- **The megakernel premise is unproven on this card.** Ours is v0 ≈ CUDA graph; a persistent MoE megakernel is 1.2–2.0× *slower* than the graph; the user's `mk_proto` runs 11–13× slower than `sim3` predicts. cp.async rings and L2 prefetch measured slower. The report's "megakernel worth 1.9–2.9×" compares against a slow kernel-per-op baseline. Against CUDA graphs of fused kernels the gain is ~0–10%.
- **3-bit LUT weights are not yet viable.** The user's LUT3 GEMV reaches 8.5–16% of SOL, and our int3 only 54–62%. Every design assumes fast 3-bit decode.
- **MTP verify costs ~3× more in reality than in the model** (+0.36 vs +0.11 ms); MTP-2/3 acceptance is ~5–15% high (our measured MTP-1 is 0.88–0.91).
- **The 8-agent column is prefill-bound** (5 prefill tokens per generated token assumed). Main, XL and Deep don't fit 8 × 128k in 22 GiB, and "register-resident state" is inactive in all designs (14 MiB > 13.75 MiB).
- **The profiling suite has invalid primitives:**
  - L2 BW reads 9 TB/s;
  - the row gather exceeds DRAM peak;
  - the pointer chase never leaves L2;
  - `t_sync` equals the 1,024 ns timer resolution;
  - `t_task` fits negative;
  - the MoE bench crashes.

  The default `--lanes 3` also fails its own residency check.

**Quality side**
- **The capacity numbers are within ±15% of our T0 without Engram,** but only because errors cancel: their MoE credit is lower and their 3-bit factor higher (0.93–0.94 in code vs ~0.63–0.81 implied by ParetoQ). T0's own 80% CI is ±50%, so **main, XL and Pool cannot be ranked by any current model.** Their gaps come from the assumed Engram value.
- **Lite has lower capacity than its parent:** Qwen3.5-35B-A3B at int4 fits 18.5 GiB with 128k context. Lite is a speed tier, not `maxtps`, and its "solid" evidence label is wrong because it changes 6 axes.
- **XL, Pool and Deep fail the user's own `inherit.py`** (they grow dimensions). Heal costs are hand-entered, inconsistent (~4×) with the report's 2k H100-hours, and assume ~40% MFU. Realistic cost is 2–4× higher; XL/Pool/Deep are effectively from-scratch (≥ 1–2T tokens).
- **Long-context rule conflict:** Lite, main, the winner (4:1) and Pool (5:1) violate the ≤ 3:1 linear:global evidence (MiniMax, Kimi). The single 128-dim KV head gives 5–7× less global KV width than the parents.
- **Loop credit (Deep) rests on one anchor;** SMELT reports +7–18%.
- **Base-model fit:**
  - Qwen3.5/3.6-35B-A3B and Qwen3.8-27B fit unpruned at 3–4 b.
  - Qwen3-Next-80B needs 34–50% of its experts pruned.
  - Qwen3.8-Flash-Next needs 59–70% pruned, which is beyond the REAP evidence. It is still the only base with pretrained n-gram tables.

**Where the user's plan and ours agree after correction:** batch-1 decode of a Qwen3.6-35B-A3B-class model on this card should reach roughly **3–4× llama.cpp** (≈ 450–600 tok/s at 4k with MTP, vs 155 measured), *if* the fused MoE kernel reaches ~80% of SOL. That is the critical path.

---

## 4. Measured facts this plan is built on (3090 Ti)

| | Value |
|---|---|
| DRAM read | 951 GB/s peak; ~930 sustained at ≥ 32 streaming CTAs; 53 GB/s per lone CTA |
| Sync | 0.43–0.9 µs flag; 0.6 µs 84-CTA barrier; 0.17–0.56 µs task dispatch |
| Tensor | fp16-acc16 150 / fp16-acc32 76 TFLOPS, int8 227 TOPS @ 1,860 MHz (locked) |
| PCIe | gen3 ×4: 3.3 GB/s → expert offload infeasible; token-ID lookups fine |
| GEMV % SOL, B = 1 | fp16 88–98, int8 79–94, int4 67–91 (small shapes lowest); int3 54–62 |
| Attention % SOL, B = 1 | 65 / 89 / 99 at 4k / 32k / 128k (fp16 KV); GDN step 62% |
| MoE layer % SOL | int4 57–68, int8 66–83 (experts alone 71–78 / 77–93) |
| Our fast path, Qwen3.5-4B | int8 + MTP 321 tok/s @ 4k (quality ACCEPT); int4 + MTP 436–462 (RTN REJECT; GPTQ passes proxy NLL, full gate pending) |
| llama.cpp | Qwen3.5-4B Q4_K_M 188 @ 4k; Qwen3.6-35B-A3B Q4_K_M 159 / 155 / 141 / 106 @ 0 / 4k / 32k / 128k |

---

## 5. The development plan

### Phase A — `tailord-Qwen3.5-4B-3090ti-sa-maxtps` (pipeline proof, ~1–2 weeks)
1. Finish int4 GPTQ + mixed int4/int8 precision allocation; full inner-eval gate vs bf16.
2. Close kernel gaps: 2-token verify GEMV ≥ 88% SOL, attention @ 4k ≥ 80%, fewer graph nodes.
3. Vocab trim / int4 lm_head (lm_head ≈ 30% of int4 decode bytes).
- **Exit:** ACCEPT on every category, measured tok/s ≥ 450 @ 4k (vs 188 llama.cpp), report card in `models/tailord/`.

### Phase B — `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps` (first real product, ~3–5 weeks)
1. **Fused MoE decode kernel (critical path):**
   - router GEMV + top-k fused into the previous op's epilogue (or pre-gated from the previous layer, user's idea);
   - grouped gate_up + down with combine fused into down;
   - shared expert in the same launch.

   Target ≥ 80% layer SOL at n = 1 and ≥ 75% at n = 2–4 verify (now 57–68%).
2. int4 for the attention/GDN projections. llama.cpp keeps them at Q8_0: 1.37 GB of its 2.57 GB per token.
3. MTP-1 → MTP-2 (train an extra draft layer only if acceptance ≥ 0.7). The verify graph includes the expert union.
4. Quality reference: the parent bf16 does not fit 24 GB. Use an int8 reference via CPU-offload once (slow, one-time), plus published scores. Monotone acceptance vs that reference.
5. Speed-neutral capacity: precision upgrades for sensitive experts where Δt ≤ 2%; VRAM headroom (~5 GB at int4, 32k) for KV int8 at 128k.
- **Expected:** ≈ 380–450 tok/s plain @ 4k, ≈ 500–600 with MTP; ≈ 250–330 @ 128k (vs 155 / 106 llama.cpp).
- **Exit:** ACCEPT + ≥ 3× llama.cpp @ 4k and 32k.

### Phase C — `ma` / `m4` variants (~2 weeks, parallel to B)
- Batched kernels (B = 4–8): MoE union cost, KV per agent, continuous batching with tool pauses, chunked prefill interleaved with decode.
- Record real agent traces (prefill:decode ratio, n-gram match rate) — this replaces the assumed 5:1 prefill ratio.
- **Exit:** `tailord-Qwen3.6-35B-A3B-3090ti-m4-maxtps`, measured per-agent tps and TTFT.

### Phase D — capacity tiers by retrofit (evidence-bounded)
- **D1. Engram/n-gram tables in host RAM.** First a controlled small-scale test of adding tables to a *trained* model (Qwen3.5-4B + 1–5B-param tables, short continued pretraining), because post-hoc addition is untested. Measure Δquality per table size and the ≤ 2% speed cost (PCIe ×4 is enough at KB/token). If it works, it is a time-neutral `maxtps` add-on for Phase B.
- **D2. Expert growth into VRAM headroom:** upcycle / add experts (256 → 320–384) with continued training. Gated on ablate-the-parent evidence (per-expert utility) and REAP-style pruning data.
- **D3. Qwen3.8-27B dense as a capacity-tier base:** fits at 3–4 b; ~60–80 tok/s plain. Becomes `…-100tps` if MTP/drafting lifts it.
- **D4. Qwen3.8-Flash-Next:** research track only. It requires 59–70% expert pruning, beyond published evidence; first measure expert-utility distribution by ablation.
- **Not pursued without new evidence:** changing the linear:global ratio beyond 3:1 by retrofit, shrinking global KV width to one 128-dim head, growing model width by retrofit.
- **D5. Looping (2026-11-05, new evidence: retrofits at 1–4B, φ = 0.46 per recurrence):** staged track L0–L6 in
  `plan/LOOPING.md` (cost probe → zero-shot probe → proxy retrofits incl. fixed-K loops + learned readout over all
  loop states → kernel → rented 4B retrofit on approval). MTP stays; looped builds are `Ntps` tiers.

### Phase E — `tailord-native-3090ti-*` (from-scratch, needs rented compute)
- The search uses the user's `sim3` (recalibrated, per-shape tables) + our IR/validator + measured kernels, scored by ablation-informed and proxy-trained (T2) quality, with the probe batteries for recall/state tracking.
- The proxy ladder runs locally (50–400M); the target-scale run needs ≈ 1–2T tokens (≥ $25–60k at realistic MFU).
- **Exit:** a costed spec with Pareto points at maxtps / 500 / 200 / 100 tps; trained only on user approval.

### Cross-cutting
- **Simulator merge:** port `sim3` into `oops/perf/` with our per-shape efficiency tables (GEMV, MoE, attention, GDN, verify curves). Fix the invalid primitives in the user's suite (L2 `.cg`, gather with L2 flush, pointer-chase chain, timer-resolution-aware `t_sync`, constrained `t_task` fit, MoE bench crash, `--lanes` residency default).
- **Gates:** per-op ≤ 10% held-out, end-to-end ≤ 8%, rank ρ ≥ 0.9 among near-front candidates.
- **3-bit decode research:** a tensor-core LUT GEMV or a trellis decoder ≤ 10 ops/weight. Without ≥ 80% SOL at 3 b, all designs stay at 4 b.
- **Megakernel:** pursued only for MoE layers once the fused multi-kernel path plateaus. The trace showed per-CTA single-task streaming (8–16 GB/s), so the next step is multi-task-in-flight per CTA.

---

## 6. Limitations

1. **Training compute:** native designs and large retrofits (expert growth, Flash-Next pruning) need rented GPUs. Locally we can do quantization, MTP heads, small Engram tests, KD of ≤ 4B students, and proxies.
2. **The parent bf16 reference for 35B-class models does not fit** our GPUs. The quality gate there uses an int8 reference and published scores, which is weaker than a bf16 comparison.
3. **Capacity predictions remain coarse (±50% CI)** until ablation and proxy data exist. Capacity tiers are decided by measured evals, not predictions.
4. **Hardware quirks:** the PCIe link is gen3 ×4 (move the card to a ×16 slot for any offload work). The A6000 is shared with another user. Disk is 79 GB free.
5. **The megakernel and 3-bit premises are unproven** on this card. The plan does not depend on them for Phases A–C.
6. **The `ma` objective depends on real agent traces** we have not recorded yet.

---

## 7. Status (carried from v2)
- **Done:** P0 toolchain + harness; P1 microbench; P2 IR/catalog (116 ops)/validator/SOL; baselines; GEMV/attention/GDN/MoE kernels; reference runner; fast path + MTP; inner eval; megakernel v0 + DES; expressivity DB + T0.
- **In progress / paused:** int4 GPTQ (proxy passes), kernel gap closing.
