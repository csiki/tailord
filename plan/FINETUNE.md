# Fine-tuning track: 35B QAD and training for every lossy model change (plan, 2026-11-08)

Related: `plan/LOOPING.md` (looping L0–L6), `docs/moe_blogpost_notes.md` (served-k / union drop),
STATE §4.3 (4B QAD history), `scripts/qad/*` + `oops/qad/*` (existing 4B trainer: offline sparse teacher logits,
scale-only and Block-AP), REPORT.md of the 35B (gate tables).

## 0. Why one track

Every remaining speed or capacity lever changes the model, and each needs the same training step to recover the gate:

| Change | Speed / capacity | Quality cost today | Training that heals it |
|---|---|---|---|
| int4 experts (shipped speed tier) | baseline 627 tok/s | pooled 0.9875 (int4), 0.9943 (mix2s): REJECT | QAD (Q1–Q3) |
| Union expert drop τ_u 0.10 (§1 of the blog notes) | −11% cycle at 4k | dNLL +0.007; gate running (`oops-union-gate`) | drop-aware QAD: train with the drop active (Q4) |
| Looping (L3 readout over loop states) | +reasoning capacity at −x% tok/s | retrofit required | L2 proxy arms, then L6 (rented compute) |
| Smaller draft-acceptance gap | +~30% tok/s per extra accepted token per cycle | none (exact) | MTP-head self-distillation (Q5) |

**One trainer, one teacher store, one eval gate**, so each change can stack on the previous checkpoint.

## 1. Lessons from the 4B (do not repeat)

- Scale-only heal (int4 codes frozen, train per-group scale/offset + norms) moved pooled 0.982 → ~0.99. The best
  arm was C, a task-balanced mix. ~16 GPU-h.
- Full int4 QAT (Block-AP + end-to-end) reached only 0.984. Spending more did not help.
- **A bigger teacher (9B) hurt** math, code, long-context and IFEval. Use the model's own bf16 parent as the teacher.
- The knowledge (MMLU-Pro) loss is spread across all tensors. Selective int8 does not recover it; the 35B mix2s shows the same ~0.1–0.2% pooled per GB.
- Gap to close on the 35B is smaller than on the 4B: mix2s pooled 0.9943, int4 0.9875. The hard categories are
  knowledge (0.990) and long_context (0.983); code_ll and code already pass on mix2s.

## 2. Hardware fit (no cloud for Q0–Q4)

- **Teacher:** bf16 parent via `oops/model/parent_backend.py` (non-expert weights on GPU, experts streamed from page
  cache): ~20 s per 64k-token forward on the A6000 → 50M tokens ≈ 4.5 h. Store top-64 logits + logsumexp per
  token: 50M × 64 × 6 B ≈ 19 GB on disk.
- **Student on the A6000 (48 GB):**
  - int4 weights ~18 GB;
  - trainable per-group scale/offset for 34.7B / 128 ≈ 271M groups → 542M fp32 params; with grads and Adam ≈ 9 GB;
  - activations with per-layer checkpointing at 2k tokens/micro-batch: a few GB.
  - Fits. The 3090 Ti (24 GB) does not fit training; it keeps doing speed work and evals.
- **Throughput estimate:** ~3B active params, fwd + bwd ≈ 6 × 3B FLOP/token plus dequant and recompute → about
  1k tok/s on the A6000 → **50M tokens ≈ 14 h per run**. Q0 measures the real number before any long run.

## 3. Steps

### Q0: plumbing and a 1M-token smoke run (A6000, ~0.5 day; after the 27B chain releases it)
- Port `oops/qad/student` to the FastMoE int4 layout. Expert QWeights become trainable (s, b) per group; codes
  stay frozen. Grouped expert GEMM backward: dequantize per expert tile, ordinary bf16 matmul (correct first; speed
  later).
- Teacher store for the 35B: `scripts/qad/teacher_logits.py` with the parent backend, on pool C (task-balanced:
  web, code, math, long-doc, chat/IFEval, as the 4B arm C), 2k-token sequences.
- Check: trainable params at init reproduce the GPTQ build bit-exactly (same fingerprint outputs); 1M-token run
  lowers held-out KL to the teacher; measure tok/s and memory.

### Q1: scale-only QAD on int4 (A6000, ~1–2 days; needs the user's GPU approval)
- 50M tokens, KD loss = KL(teacher top-64 ‖ student) + 0.1 CE, lr as the 4B arm C, ckpt every 30 min (resumable chunks, `scripts/qad/loop.sh`).
- Gate: suite v3t child vs the bf16 parent (maxtps_a2), the same pipeline as the 35B gates. Report knowledge and
  long_context separately.
- Expectation from the 4B: +0.5…+1.0% pooled → int4 ~0.993–0.997, mix2s ~0.999–1.004.

### Q2: same on mix2s (only if Q1 int4 does not pass)
- mix2s is the quality tier (20.9 GB, int8 down in 3 layers + int8 shared expert). It starts 0.7% higher.

### Q3: expert-level extras (only if Q2 is still short)
- Train the router rows too (bf16, small) so routing adapts to quantized experts.
- Block-AP on the 10 worst layers by teacher KL. On the 4B, full QAT did not beat scale-only, so this is last.

### Q4: drop-aware QAD (stack on the Q1/Q2 checkpoint)
- Train with `OOPS_MOE_TAU_U` active, using the same 4-token union emulation as the eval (`ref_ops.served_drop`), so
  the model learns to work with the dropped experts. The gate drop of each token is non-differentiable; gates of
  kept experts and all scales are trained.
- Target: τ_u 0.10 (−11% cycle) at Q1-level quality, or τ_u 0.12 (−17%) if 0.10 heals fully.
- Input: the union-drop gate result now running on the 3090 Ti (native vs τ_u 0.10 / 0.08 at equal build).

### Q5: MTP-head self-distillation (exact: no gate needed, speed only)
- Train the MTP block (+ draft head) on the *quantized model's own* greedy/T=1 outputs, so drafts match what the
  verifier accepts. Today p(draft 1) is 0.88 at T=0 and ~0.6–0.7 at T=1.
- Small (MTP block ≈ 1 layer): fits the 3090 Ti or the A6000 in hours. Measure tok/cycle at T=0/1 at 4k/32k.
- Each +0.1 accepted per cycle ≈ +3% tok/s; T=1 has the most headroom.

### L-track hook (looping)
- Looping needs a retrofit, not a heal: L2 proxy arms (a–e, ~3 days each on the A6000 at 1–2B tokens on a ≤ 1B
  Qwen) use this trainer's data pool and KD store design. L3 (the user's readout over loop states) is arm (c).
- L6 (4B full retrofit, ~13B tokens, rented 8×H100 ~3 days, ~$2–3k) needs the user's cloud approval.

## 4. Order and decisions

| Step | GPU | Duration | Needs |
|---|---|---|---|
| Q0 plumbing + smoke | A6000 | ~0.5 day | A6000 free (27B chain done) |
| Q1 int4 QAD + gate | A6000 + 3090 Ti for eval | ~2 days | **user: multi-day A6000** |
| Q4 drop-aware QAD | A6000 | ~1 day | Q1 + union gate result |
| Q5 MTP self-distill | 3090 Ti | ~0.5 day | none (exact) |
| L0 loop cost probe | 3090 Ti | ~1 day | none |
| L1 zero-shot layer-repeat probe | A6000 | ~0.5 day | A6000 free |
| L2 proxy retrofit arms | A6000 | ~2 weeks | user |
| L6 full retrofit | cloud | ~3 days | **user: cloud spend** |

Q5 and L0 can start now on the 3090 Ti between eval chunks. Q0/Q1 wait for the A6000.


## Q5 result (2026-11-10): neutral, parked

- Data: `data/mtp_sd/v1`, 1280 samples (half OpenHands turns outside replay_bench's held-out 100, half poolM prefixes),
  1.85M tokens, generated by the served int4 engine (T=1, 25% greedy). Trainer `scripts/mtp_sd/train.py`, engine
  loader `OOPS_MTP_SD=<ckpt>` in `fast_moe.py`.
- Offline (val shard, generated positions): tpc_k3 T=1 2.706 → 2.754 (+1.8%), T=0 3.662 → 3.697 (+0.9%); int8 requant lossless.
- Engine A/B, same session, 1860 MHz (`data/measurements/mtp_sd/`, `scripts/mtp_sd/compare.py`):
  - replay (24 turns, ctx 1k–30k) tok/s base → sd: T0 k3 641.3 → 643.2, T0 k4 608.3 → 617.0, T1 k3 623.3 → 612.0,
    T1 k4 591.0 → 599.5. k3 stays fastest; net ≈ 0.
  - bench_spec (4 contexts): 4k T0 k3 630 → 591 (−6%), 4k T1 k3 474 → 501 (+6%), 32k within ±3%. Noisy, mixed.
- Verdict: the served MTP head is already near what one layer can learn from the int4 model; headroom is small
  (p(step 1) 0.87–0.90 on agent turns). Not shipped. Re-open only with a bigger draft (2-layer) or chain-5 training.
