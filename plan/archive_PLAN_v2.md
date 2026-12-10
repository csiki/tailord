# Tailord — Hardware-Specific LLMs: Master Plan v2

*2026-10-28. Supersedes v1.1 (`plan/archive_PLAN_v1.1.md`). Basis: `docs/research/01–06`, the primary-source sweep `docs/research/cn/*` (~200 sources: DeepSeek, Qwen/Ant/ByteDance, Kimi/MiniMax/StepFun, GLM/Hunyuan/ERNIE/MiMo/LongCat/MiniCPM, 108-paper arXiv sweep, low-bit + trainability rulebook), and the first measurements on our 3090 Ti (`hw/3090ti/`).*

`Tailord_<gpu>_<modality>[_<variant>]`: `Tailord_3090ti_txt` = text LLM whose architecture, precision and kernels are co-optimized for one RTX 3090 Ti.

---

## 0. What this plan guarantees — and what it does not

**Guaranteed, by construction:**

1. **The model works: it trains and stays expressive.** Two mechanisms:
   - *Monotone acceptance (track A, the product).* We start from a strong pretrained parent. Every transformation (prune, reshape, quantize, add draft heads) is **accepted only if measured quality on the eval suite stays ≥ the floor** (default 97% of parent at bf16, per category). The worst case is therefore "the parent, quantized to 4 bits, on our kernels", and that model certainly works.
   - *Proven envelope (track B, the from-scratch target).* Operators and combinations are restricted to ones with **primary-source evidence of training at ≥ 7B params and ≥ 1T tokens**, plus the trainability rulebook (`docs/research/cn/trainability_rules.yaml`). Every candidate must pass a proxy-ladder stability gate (no loss spikes, loss within CI of prediction) before it is recommended.
2. **The model is as fast as the hardware allows, measurably.** For every candidate we compute its **speed of light (SOL)**: the step time if every byte moved at the measured achievable DRAM bandwidth and every FLOP ran at the measured achievable tensor rate. We report achieved ÷ SOL per op and per step. The gate is **≥ 85% of SOL for the decode step** (§4 G3). "As fast as the hardware allows" thus becomes a number we test, not a claim.

**Not guaranteed:**
- That the gain over the best existing model quantized to the same bits is large. It is measured (gate G5); it could be small.
- Global optimality over *all conceivable* architectures. The search is optimal within the proven catalog, and the hardware model is exact only within its error bars.
- That track B gets trained: that needs rented compute (≈ $15–40k) and is the user's decision.

---

## 1. Measured hardware facts (3090 Ti, quick run 2026-10-28, unlocked clocks ≈ 2.03 GHz)

| Quantity | Measured | Spec | Consequence |
|---|---|---|---|
| DRAM read / write / copy | 851 / 898 / 874 GB/s | 1008 | Decode SOL uses ~870 GB/s; ≥ 168 CTAs (2/SM) needed for ≥ 90% |
| L2 BW (≤ 4 MB footprint) | ~2.2 TB/s | — | Cross-op L2 reuse matters only for small tensors |
| Latency L1 / L2 / DRAM | 31 / 140 / 267 ns | — | Sync and pointer chasing are cheap relative to the weight stream |
| Tensor fp16-acc16 / fp16-acc32 / bf16 | 143 / 75 / 75 TFLOPS | 160 / 80 / 80 | **2× for fp16-accumulate**: use it wherever it is numerically safe (split-K fp32 reduction) |
| Tensor int8 (Triton) | 217 TOPS | 320 | Prefill workhorse; tune or use CUTLASS for the last ~30% |
| Launch: Triton eager / CUDA-graph node | 5.6 / 0.63 µs | — | Eager is unacceptable; graph or megakernel only |
| Flag round trip / 84-CTA grid barrier | 0.75–0.92 / 0.60 µs | — | A 4B model with ~200 syncs/step pays ~0.15 ms out of ~2.3 ms: acceptable |
| Persistent-kernel task dispatch | 208 ns static, 564 ns dynamic | — | Static schedules preferred |
| **PCIe H2D / D2H** | **~3.3 GB/s** | ~25 | **Slot runs gen3 ×4.** RAM offload of experts is infeasible; only token-ID lookups (KB/token) can live in RAM. *Hardware fix needed for a real P7.* |

The full suite with confidence intervals is running now and writes `hw/3090ti/constants.yaml`.

---

## 2. The search space v2 (from the primary-source sweep)

### 2.1 Operator tiers
All per-lab YAMLs get merged into `ir/catalog.yaml` (≈ 120 operators after dedup). Each operator gets a tier:

- **Tier P (proven): allowed in every track.** Primary-verified, trained at ≥ 7B / ≥ 1T tokens:
  - *Mixers:* GQA with QK-norm and a sigmoid output gate; MLA (incl. NoPE-on-global / partial RoPE); SWA with a learnable sink (window 128–512); Gated DeltaNet; KDA (with bounded decay); Mamba2 (hybrid only).
  - *Sparse and compressed attention:* DSA / InfLLM-v2 / MSA-style top-k sparse attention for long context; IndexCache; cross-layer KV sharing (YOCO/CED-style).
  - *Channel mixers:* SwiGLU, with clamp. Fine-grained MoE with a shared expert, aux-loss-free balancing, a sigmoid / sqrt-softplus router and zero-computation experts.
  - *Residual and embedding:* mHC / gated residual streams; n-gram hashed embeddings (Engram / LongCat / Qwen); short conv on K/V.
  - *Decoding and training:* 1-layer MTP / shared-weight MTP; Muon + QK-clip; 4-bit QAT.
- **Tier E (experimental): track-B proxies only, flagged.** Small-scale evidence: TPA, Comba, MoM, looped / parallel-loop, value residual, MoH, ReMoE, PonderLM, ternary at > 2B, and so on.
- **Excluded:** pure linear attention; small-window SWA at high ratio without sink; training-free sparse policies as architecture.

### 2.2 Hard rules (rulebook + failure evidence; enforced by `ir/validate.py`)
- **Global attention:** linear:global ratio ≤ 3:1 (MiniMax 7:1 multi-hop deficit; Kimi 7:1 and 15:1 worse). At least one global layer; the last layer is global. Gate + QK-norm / QK-clip on all softmax attention.
- **Recurrent state:** fp32 recurrent state, or bounded decay. Router, embeddings, lm_head and norms stay ≥ 8 bit (lm_head fp16 at least).
- **Precision:** QAT at 4 b is the default. 3 b is allowed only if our QAT ladder shows ≤ 1.5 pt loss for that operator mix. 2 b and ternary are track-B experiments only. (Evidence: QAT 4 b ≈ −0–1.2 pt, 3 b −0.8–1.8, 2 b −1–4, ternary −3.5–13 on 1–10B models.)
- **Retrofit:** no mixer-type conversion of a trained model toward SWA or sparse attention by continued pretraining (MiniMax SWA retrofit and MSA-CPT evidence). Conversions to linear attention only within the proven retrofit recipes (Jet-Nemotron / HALO-style, ≤ 2–4B) and always through the monotone-acceptance gate.

### 2.3 Speed levers ranked for bandwidth-bound batch-1 decode (sweep consensus)
1. **More tokens per weight pass:**
   - MTP / shared-weight MTP: FastMTP 2.03×; DeepSeek 85–90% acceptance.
   - External drafters: DSpark drafters released for Qwen3-4B/8B/14B.
   - Block diffusion is a track-B experiment.
2. **Fewer weight bytes:** 4-bit QAT (Marlin-style W4A16 GEMV; measured ~3.9× vs fp16 on GA102); smaller vocab / lm_head (Qwen's 248K vocab = 14% of a 4B model's bytes).
3. **Fewer KV/state bytes at long context:** a 3:1 GDN/KDA hybrid, sparse global attention (InfLLM-v2: 2.3× end-to-end decode at 8B), cross-layer KV sharing, KV int8/int4.
4. **Fewer bubbles:** a persistent megakernel (expected 1.1–1.5×; launch is 5.6 µs eager vs 0.63 µs graph).
5. **Prefill:** INT8 tensor-core GEMMs and fp16-accumulate where safe.

---

## 3. Two tracks

### Track A — the product: `Tailord_3090ti_txt` (buildable on our hardware)

**Parent shortlist.** Every parent is measured on the 3090 Ti before choosing:

| Rank | Parent | Why | Retrofit recipe (06 §5) |
|---|---|---|---|
| 1 | **Qwen3.5-4B** (teacher Qwen3.5-9B) | Already a GDN 3:1 hybrid; Apache-2.0; base released | Vocab trim → Puzzle-style block library (FFN width, GDN/attn heads, no-op) → MIP on *measured* block latencies → GKD ~2B tokens → QAD 4 b → MTP / DSpark drafter |
| 2 | **MiniCPM4.1-8B** | InfLLM-v2 sparse attention, 32 KB KV/token, μP+WSD lineage, proven on RTX 4090 | Same, plus a sparse-attention kernel on sm_86 |
| 3 | **Qwen3.5-35B-A3B** | Highest quality ceiling; 3B active | Expert pruning 256→160–192 + LoRA heal → mixed-precision QAD; must fit 24 GB with KV |

**Allowed transforms:** width/FFN pruning, depth pruning, head pruning, expert pruning/merging, vocab trim, KV quantization, QAT/QAD, MTP and drafter heads, attention-layer placement changes only within the parent's own mixer types.

**Monotone acceptance:** after each transform, run the inner eval (fast: likelihood MMLU-Pro subset, GSM8K-200, HumanEval+, IFEval-200, RULER-8k/32k, NIAH, multi-hop QA); revert if below the floor.

### Track B — the target spec (from-scratch, unconstrained within tier P)
- A global search over tier-P genomes with the hardware model and the expressivity tool.
- Validated by a proxy ladder (50M–400M) on whatever GPU is free.
- **Output:** the architecture spec, predicted quality and speed, the compute bill, and the exact training recipe. It is trained only if the user decides to rent compute.
- It also serves as the scientific test: if track B predicts ≥ 1.3× better speed×quality than track A, the hardware-specific-architecture thesis holds even beyond what the parent allows.

---

## 4. Phases and gates (with what exists today)

| Phase | Content | Status | Gate |
|---|---|---|---|
| P0 | Toolchain (Triton 3.6 + torch 2.10 cu126, verified on driver 530), `bench/` harness, contamination guard, parquet store, tests | **done** | G0 ✔ (tests pass; guard detects foreign load) |
| P1 | Microbench suite → `hw/3090ti/constants.yaml` | **done** (DRAM read 951 GB/s, saturates at ≥32 streaming CTAs; fp16-acc16 164 / fp16-acc32 84 TFLOPS; int8 248 TOPS) | G1: CIs < 3%; FP32-acc ≈ ½ FP16-acc ✔ |
| P2 | `ir/` merged catalog + validator + ArchSpec → OpGraph lowering; `perf/` roofline + SOL; baselines measured | **done** (116 ops: 55 P / 56 E / 5 X; param counts exact for 6 parents; baselines in `docs/baselines_3090ti.md`: Qwen3.5-4B Q4_K_M 188 tok/s @4k = 66% of SOL 284) | G2a: SOL and roofline reproduce measured baseline tok/s within 25% (order-of-magnitude sanity) |
| P3 | `kernels/`: W4A16 GEMV (Marlin-style), INT8 GEMM, fused RMSNorm/RoPE, decode attention (GQA/MLA/sparse), GDN/KDA step + chunked prefill (port FLA), MoE grouped GEMV, lm_head + sampling, MTP verify. L1 tile models + L2 residual calibration | | G2: kernel error ≤ 5% in-grid / 10% out; each kernel ≥ 85% of its SOL at decode shapes |
| P4 | `megakernel/` persistent Triton interpreter for the parent's decode step; DES on the same ScheduleIR; tracer | | **G3: decode step ≥ 85% of SOL; DES error ≤ 5% per step; beats llama.cpp/exllama on the same weights** |
| P5 | `expressivity/`: public-model DB + T0 fit + T1 probes + T2 proxy trainer + QAT ladder | DB (241 models, 41 anchor pairs) + T0 **done; T0 fails G4 on ranking (Spearman 0.50–0.70)** → T0 is a coarse filter only; T1/T2 required for track B | G4: backtests (pairwise ≥ 0.8, Spearman ≥ 0.85), QAT ladder within CI |
| P6 | Track A: parent selection (measured), block library, MIP on measured latencies, KD, QAD, drafter. Monotone acceptance at every step | | **G5: ≥ 1.3× decode tok/s (or ≥ +2 pt quality at equal speed) vs the parent PTQ'd to 4 b on the best existing runtime, quality ≥ floor** |
| P7 | Track B: global search + proxy ladder → target spec + compute bill | parallel to P6 | G6: proxy-ladder stability ✔; prediction CI reported |
| P8 | RAM variant: token-ID-indexed parameters only (Engram / n-gram tables) because of the ×4 PCIe link | after G5 | G7: tok/s loss ≤ 5% with a table ≥ 10 GB in RAM |
| P9 | Next GPU (A6000: full-rate fp32-acc, 768 GB/s, 48 GB) | after G5 | G8: recalibration ≤ 20% of the 3090 Ti effort |

**Compute reality:**
- **3090 Ti:** free now. It is used for measurement, 4-bit KD/QAD of ≤ 4B students (with LoRA / partial unfreezing) and proxy training.
- **A6000:** busy with another user's job. Track-A KD throughput is ~0.2–0.3B tokens/day for a 3B student, so ~2B KD tokens ≈ 1–2 weeks of a free GPU.
- **Disk:** `/u` has 133 GB free. Enough for Qwen3.5-4B + 9B + KD shards; *not* enough for the 35B-A3B parent plus data. More storage is needed for rank 3.

---

## 5. Eval suite

- **Inner (≤ 20 min on the 3090 Ti):** as listed in track A, monotone acceptance.
- **Finalist:** MMLU-Pro, GPQA-diamond, LiveCodeBench (recent window), IFEval, BFCL, RULER 4k–128k, multi-hop QA, MRCR-style multi-needle.
- **Speed:** decode tok/s at 4k/32k/128k (with and without MTP/drafter), TTFT on agentic traces, prefill tok/s, tok/J, achieved/SOL per op.
- **Baselines on the same card:** the parent (bf16, INT8, 4-bit via llama.cpp and exllama), Qwen3-30B-A3B Q4, gpt-oss-20b, MiniCPM4.1-8B, Jet-Nemotron-2B (eval only).

---

## 6. Limitations (honest, v2)

1. **Track B weights need rented compute.** Locally we deliver track A (a parent-derived model) plus the track-B spec.
2. **Track A is bounded by its parent.** Expected 1.3–1.8× decode at 95–98% quality (Puzzle precedent: 1.73× at 96.8% on an RTX 4090 variant). Gains beyond that need track B.
3. **Expressivity predictions at the 5–20B scale carry ±10–20% error.** This only affects track B; track A is measured directly.
4. **The PCIe link is gen3 ×4 (~3.3 GB/s).** It kills expert offload; the RAM phase is limited to token-ID lookups until the card is moved to a full ×16 slot.
5. **No public run combines ≤ 3 b native weights with a linear hybrid or MoE at 5–20B.** Our QAT ladder measures it at small scale; we default to 4 b.
6. **Unlocked clocks (no sudo):** measurements are normalized via NVML. Expect ~1–2% extra noise.
7. **Public-model priors are weak.** T0 picks the better of two same-lab designs 81–100% of the time but cannot rank across labs (data recipes dominate). Track B decisions therefore rest on our own controlled proxy training (T2), which costs GPU time.
8. **A6000 availability:** shared with another user; the schedule assumes partial access.
