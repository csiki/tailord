# Adversarial review of PLAN.md v1.0 (2026-10-28)

Each item: **Issue / Evidence / Fix.** Ordered by severity.

## Critical

**C1. The search optimum is unreachable by the default weight path.**
*Evidence:* P5 searches a free genome (d_model, vocab 32k–256k, MLA latent, MoE E/G, depth, mixers). P6 picks the parent *after* P5 (D9) and retrofits it with Puzzle/PostNAS. Retrofitting keeps the parent's width, tokenizer, depth and FFN basis. Research 02 records that MiniMax's "failed SWA retrofits" happened because retrieval heads form early in pretraining. The plan's own §3 puts the optimum at 5–20B active, which is above local compute (L1).
*Fix:* Choose the parent family and size class **before P5**, in a new step P4.5. Run two searches. (a) A **retrofit-reachable** search, whose genome is the parent's block-variant library, so this is the actual product. (b) An **unconstrained** search, reported as the from-scratch target with a compute bill. Gate G5 applies to (a).

**C2. The Triton "main" toolchain will not run on driver 530.**
*Evidence:* `cmake/nvidia-toolchain-version.json` on Triton main bundles **ptxas 13.4**. CUDA 13 cubins need an r580+ driver. Driver 530 supports CUDA 12.1 only, plus 12.x minor-version compatibility. Releases 3.5.x and 3.6.x bundle ptxas **12.8.93**. Release **3.6.x** already ships Gluon `nvidia.ampere.{async_copy, mbarrier, mma_v2}` (3.5.x lacks mma_v2). `launch_cooperative_grid` has been in `CUDAOptions` since 3.3.x. So "main" is unnecessary.
*Fix:* Pin Triton 3.6.x with the matching PyTorch wheel (cu126). On day 1, run a smoke test: a Gluon cp.async + mma_v2 kernel and a cooperative launch on driver 530. If minor-version compatibility fails, set `TRITON_PTXAS_PATH` to a 12.4 ptxas. Request the driver ≥ 580 upgrade only if both fail.

**C3. MTP and speculation are assumed to be free, but for the chosen region they are not.**
*Evidence:* §3 uses a fixed τ = 1.8 from DeepSeek-V3, a 671B model with bf16-class weights. For MoE, verifying k+1 tokens reads the **union** of their experts, so expert bytes grow by up to (k+1)×. For GDN/Mamba hybrids, rejection needs **state rollback** (per-draft state checkpoints). Research 02 lists "speculative decoding infra immature for linear backbones" as a reason MiniMax abandoned hybrids. Acceptance also falls with smaller and 2-bit models.
*Fix:* Make τ a predicted quantity, as a function of (size, bits, number of MTP heads, task), measured in T2/T3. Lower verification as a real k+1-token OpGraph that includes expert union and state checkpoint/restore. Report tok/s both with and without MTP.

## Major

**M1. Precision and quality are calibrated too late.** P5 searches precision (D8, 2–2.5 b) using `M_prec`, a Kumar et al. factor fitted mostly at ≥ 4-bit on small models. QAT appears only at the end of P6. P6's sequence (BLD → KL scoring → KD → QAT) scores blocks in bf16, and QAT can then reorder them. *Fix:* Add a low-bit QAT ladder to P4 (T2 at 2/3/4 b). Do BLD and KL scoring on a quantized parent, or do them QAT-aware. Budget QAT tokens: ParetoQ-class 2-bit needs roughly tens of billions of tokens.

**M2. The objective underweights prefill and misstates the workload.** D7 itself calls agentic workloads prefill-heavy. Yet the primary objective is batch-1 decode. A 20B model at 32k prompt costs about 1.3 PFLOP, roughly 5–16 s at 80–284 TOPS. *Fix:* Make the primary objective end-to-end latency for recorded agentic traces (TTFT + decode, with prefix-cache hits). Make decode tok/s secondary.

**M2b. P2 scope is infeasible.** G2 requires a kernel, a ref impl and a perf model for all 56 catalog ops (including NSA/DSA/MoBA/RWKV7/mHC and 2/2.5/3-bit GEMV) within about 4 weeks. *Fix:* Run a cheap T0 + roofline search in week 2 and build kernels only for ops on or near that front (about 15). Other ops stay "roofline-only, flagged".

**M3. NSGA-II will exploit T0 errors.** 10⁵ evaluations against an uncalibrated analytic prior pull the search toward whatever T0 overrates. *Fix:* Add an uncertainty penalty and a trust region tied to DB coverage. Require T1/T2 confirmation before any T0-only region enters the front.

**M4. G3 τ > 0.9 over random architectures is too easy to pass.** Random architectures span orders of magnitude in tok/s, so a high rank correlation proves little. *Fix:* Measure τ and MAPE among candidates within ±15% of each other on the predicted front.

**M5. The ~1 ms fast path is not bi-level.** It looks up precomputed per-layer-type megakernel results. The DES inner loop (about 1 ms per simulation × hundreds of local-search steps) runs only on finalists. *Fix:* State this explicitly. Measure the rank change between the fast path and the full inner loop on the top 100 candidates.

**M6. The most important baseline is missing.** The plan never compares against the best existing model PTQ'd to 2–3 b (EXL3/QTIP, ik_llama IQ2/IQ3), nor against the 3090 megakernels (Lucebox, MegaQwen). *Fix:* Add these baselines to G5 and G6. If PTQ of an existing model matches Tailord, the core thesis fails, and the plan should say so.

**M7. R2 is reinterpreted without asking the user.** The brief says "SRAM for attention/MLP, HBM for caching". The 3090 Ti has GDDR6X, not HBM, and about 37 MB on-chip (6 MB L2 + 10.5 MB SMEM/L1 + 21 MB registers). The genome has no on-chip residency variables (L2 persistence windows, SMEM-resident state/weights). *Fix:* Add on-chip placement to ScheduleIR and the genome. Confirm the intended meaning with the user.

**M8. Resource contention.** Both GPUs are 98% busy. The A6000 is the P4 trainer, the P6 KD box and the P8 target. G0 needs sudo clock locking and has no fallback. *Fix:* Write a GPU-time budget per phase. Add an unlocked-clock protocol (NVML clock normalization) as the fallback.

## Minor

- **m1.** P0 says to author all skills in §7, but skills 5–7 are megakernel skills, and §9 lists only skills 1–4. Move skills 5–7 into P3.
- **m2.** "Family of models" is defined only in TRACEABILITY.md, as genome constraints. The brief may mean size class or modality. Define it in PLAN and confirm with the user.
- **m3.** J/tok appears in the diagram but in no objective or gate. Add tok/J (the card draws 450 W). Agentic evals are also thin: add BFCL/tool-use, IFEval and LiveCodeBench. GSM8K and HumanEval are saturated and contaminated.
- **m4.** G2's < 5% target and D1's evidence rest on 2026 arXiv preprints (KernelSight-LM, HYMELL). This contradicts L7's statement that "nothing depends" on secondary sources. Set the targets after the P1 pilot.
- **m5.** Compute estimates are low. The calibration ladder at 160M × 3 token multiples × 12 archs is about 4–6 A6000-weeks, not 2–3. 20B retrofit with 50B KD tokens plus teacher forward is about 6–9k H100-hours, not up to 5k.
- **m6.** §3 math checks out: 750/111 ≈ 6.8 GB, 20B × 2.5/8 = 6.25 GB. But it leaves only about 0.5 GB for KV/state at 128k. It also assumes 75% bandwidth, while MoE measures 35–55% (05 §1).
- **m7.** D8/P8 claims are verified: GeForce FP16 → FP32 accumulate runs at half rate, and the A6000 reaches about 154.8 TFLOPS dense at full rate. Note the A6000's 300 W cap lowers sustained clocks.
- **m8.** Disk: 133 GB cannot hold a teacher, a parent and token shards at the same time. Make the alternate volume a P0 blocker, not "reserve".
