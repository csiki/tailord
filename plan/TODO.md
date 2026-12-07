# tailord TODO

## Blocked on user (reboot window, not before 2026-11-02 ~14:00)
- [x] **gpu-unlock on the 3090 Ti only** — ACTIVE since 2026-11-04 00:54 boot (kernel 6.8.0-138, driver 595.99.02, CUDA 13.4): fp16 mma 81 → 141, bf16 86 → 144 TFLOPS (torch 8192² matmul, unlocked clock); numerics fingerprint bit-identical (data/measurements/unlock/). Steps 4–5 (microbench into hw/3090ti_unlocked/, prefill/TTFT/training re-measure) still to do after the queued units. (`third_party/ext/gpu-unlock`, v2.0, GPL-2.0)
  - Lifts the GeForce half-rate cap on FP16/BF16/TF32 math with fp32 accumulation. Expect prefill/TTFT +25–55%, training +25–50%, decode ≈ unchanged.
  - The **user** installs it: Claude does not change boot or kernel settings.
  - Before the reboot, Claude checkpoints and pauses its GPU jobs. The reboot also interrupts the other user's A6000 job; coordinate with them.
  1. `cd /u/proj/oops/third_party/ext/gpu-unlock && make install-deb`
  2. Add `gpu_unlock.targets=0000:08:00.0` to `GRUB_CMDLINE_LINUX_DEFAULT`, then `sudo update-grub`. Target the 3090 Ti only; the A6000 is already full rate.
  3. Reboot, then `sudo nvidia-smi -i 1 -pm 1 && sudo nvidia-smi -i 1 -lgc 1860,1860`, then `journalctl -k -b | grep gpu_unlock`.
  4. Claude: re-run the P1 microbench into `hw/3090ti_unlocked/`. Expect mma fp16/bf16-acc32 ~76 → ~150 TFLOPS at 1860 MHz.
  5. Claude: re-measure prefill, TTFT, QAD and training throughput; recalibrate sim3 and the SOL model; add "unlocked" columns to the report cards; re-run the search for `ma` tiers on the unlocked profile.
  - Rollback: remove the cmdline param and reboot.
  - Policy: tailord models must never *require* the unlock. Publish stock and unlocked numbers separately.

## In progress
- [x] Phase A `maxtps` certified: int8 build passes maxtps_a2 on suite v3 (pooled 1.0033), 413 tok/s @4k (2026-11-02)
- [x] Full int4 QAT (Block-AP + E2E run D): pooled 0.9841 → fails maxtps_a2; 650tps tier stays a speed tier
- [x] Tune int8 3–8-row verify GEMV: maxtps MTP-3 285→479 tok/s @4k, 408 @32k (tuning only, numerics unchanged)
- [x] Cap adaptive k_max at 3 for int8 maxtps build (11-03: auto 461 → 480 @4k, = fixed MTP-3) (adaptive 4–9% below fixed MTP-3)
- [ ] Re-measure final speeds with SM clock locked
- [ ] Speculative stack in the fast path: adaptive MTP-k, reduced draft vocab, GDN replay rollback, coupled sampling, replay benchmark
- [ ] Exact speculative sampling at T > 0 (`sampling="spec"`, docs/spec_sampling.md; 11-04): kernels + tests done; benches queued (`oops-specs-4b`, `oops-specs-35b` → `data/measurements/spec_sampling/`). Then: fill the results table, decide the default for sampled decoding (if k3 T=1 ≥ 1.2× Gumbel: make "spec" the default at T > 0 behind a gate re-check of sampled outputs), top-k/top-p inside the residual pass
- [ ] Fused MoE decode kernel (DeepGEMM-derived fixes F1–F5)
- [ ] Qwen3.8-27B baseline (stock and recipe-patched llama.cpp on sm_86)

## Next
- [ ] Exact pruned lm_head (docs/head_pruned.md): read e2e/bench results of unit `oops-head-queue` (data/measurements/head_pruned/*.log); if e2e all-equal and ≥ +2% tok/s, consider default-on for int8 heads; possible tightening: per-T coefficient for CUDA-core T ≤ 2 already in, try int3+int3g256 proxy, a 6-bit plane-proxy GEMV (0.75 of the head, one launch)
- [ ] Fast prefill (`docs/prefill_fast.md`, opt-in `prefill="fast"` / `OOPS_PREFILL=fast`): read unit `oops-prefill-q` results (`data/measurements/prefill_fast/summary.md`, queue.log) → fill doc §5 + TTFT table in the 35B REPORT.md; if qgemm < 60% of peak at M ≥ 1024, iterate tiles / in-kernel unpack; if the 35B check passes (PPL Δ in noise, greedy equal except near-ties), ask the user before making it the eval-child default (changes eval numerics within fp16 noise → fingerprint bump)
- [ ] Lossless bf16 parent streaming (`docs/lossless_stream.md`): read `logs/lossless/queue.log` results (verify_gpu, bench_decode, bench_pass) → fill doc §6; if logits/scores equal and pass time drops ~30%, run the 27B parent v3t step with `OOPS_PARENT_LOSSLESS=1` (add the env to `queue_27b.sh` parent step; fingerprint unchanged)
- [ ] Phase B: `tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps`
- [ ] Phase C: `m4`/`ma` variants (batched kernels, real agent traces)
- [ ] Qwen3.8-27B as a base (`tailord-Qwen3.8-27B-3090ti-*`)
- [ ] Qwen3.8-Flash-Next study (research track): sim says ≤ 269 tok/s with our own hybrid engine at Q2_0 (fails quality), 68–127 at 4-bit; prefill 3–8× slower on ×4 link (docs/research/09_strata_lessons.md, oops/perf/expert_cache.py)
- [ ] Phase C: turn-boundary state checkpoints for multi-agent serving (Strata idea)
- [ ] GDN tests: precision tiers (Strata GDN_CONTRACT)
- [ ] Hardware: move the 3090 Ti to a PCIe ×16 slot (currently gen3 ×4, 3.3 GB/s)
- [ ] Disk: /u is 99% full (62 GB free). Prune GGUFs after the baselines

## Looping track (plan/LOOPING.md, research docs/research/13_looping.md, 2026-11-05)
Keep MTP; loops add reasoning (not knowledge) and compete for the same verify-row slack → `Ntps` tiers unless L4 ≤ 2%.
- [ ] L0 cost probe, no training (GPU 1): fake K=2/3 loops on 4B int8 + 27B int4 (middle half / local / GDN-mixer-only; serial vs 2T-row PLT emulation; readout kernel) at plain/k1/k3, 4k/32k → `data/measurements/loop_cost/summary.md`
- [ ] L1 zero-shot loop probe (A6000): repeat single layers/blocks of Qwen3.5-4B at test time, lm/code bpb + GSM8K-300 per position → which layers tolerate looping
- [ ] L2 proxy retrofit (A6000, ≤1B Qwen-family, ~1–2B tok/arm, ~3 d/arm): (a) dense control, (b) UpLoop gated local R=2, (c) (b)+L3 readout, (d) Closing-the-Loop middle block, (e) GDN-mixer-only loop
- [ ] L3 user's idea: fixed K loops + per-token readout over {h⁰…hᴷ} (init on h⁰ = parent; loss CE(h*) + λΣCE(hʳ) + β·entropy); diagnostics α histogram / difficulty correlation / rescued tokens (= arm L2c)
- [ ] L4 weights-stationary GDN-mixer loop kernel, only if L2e wins (target ≤2% step per loop → maxtps-eligible)
- [ ] L5 LoopAhead-style: early loops draft, deep loops verify (after a looped model exists)
- [ ] L6 full 4B retrofit (~13B tok, ~3 d 8×H100, ~$2–3k): **needs user approval**; gate at equal tok/s

## Capacity predictor (later)
Plan: `docs/research/10_capacity_predictor.md`. Learned capacity predictor = T0 prior + graph residual + calibrated CIs, trained mainly on clean (same-recipe) labels; public models only via random effects.
- [ ] P0 Data v2 (CPU, ~2 wk): HF adapters for all catalog families; safetensors-header crawler (range requests, no weights; /u is full); OLL v2 `contents` (4,576 rows) + v1 archive, base models only; Epoch covariates (tokens, compute); dedupe vs 2509.18136 dataset; recipe/post-training descriptors; anchors 25 → ≥60 pairs; public sweeps (Pythia, OLMo, DataDecide, Gemstones, Bian/PLAS/LLMForge, 2507.06457) → `expressivity/data/v2/`. Accept: ≥600 base models with param check ≤3%, provenance per row.
- [ ] P1 Capacity graph (CPU, ~1 wk): `oops/expressivity/graph.py` ArchSpec → L0/L1/L2; op descriptors from catalog formulas (all 116 ops); per-tensor-class precision attributes; capacity hash; OOD score. Accept: schedule/megakernel variants hash-equal, expert-permutation invariant, all ops give finite descriptors.
- [ ] P2 Predictor v1 (CPU, ~2 wk): hierarchical model (T0 mean + L1 residual + recipe/lab/era/harness random effects, domain heads); baselines B0 params+tokens+year, B1 T0, B2 TabPFN, B3 GBM; deep ensemble + Mondrian conformal; noise-ceiling estimate; pre-registration log `expressivity/data/prereg.jsonl`. Accept: time-split ρ beats B0/B1 by ≥0.05, leave-one-anchor-out pairwise ≥0.8, CI80 coverage 0.75–0.85.
- [ ] P3 Clean proxy ladder (GPU or cloud, needs user approval; ~4–5 GPU-wk or ≈$600): μP trainer, bpb, frozen data mix; 12 ref archs × 4 sizes × 3 WSD cooldowns + 60–100 Sobol archs; T1 probes. Accept: held-out-arch within-bucket ρ ≥0.85, pairwise ≥0.8 (pairs >2σ_seed), MAE ≤0.02 nats, leave-one-arch-class-out ρ ≥0.7.
- [ ] P4 Joint loop: NSGA-II (sim3 time × predictor LCB) + cost-aware MF-qNEHVI over T1/T2a/T2b; LC-PFN early stop; nightly refit; 3–5 rounds × 12–24 runs. Accept: prospective batch ρ ≥0.8, regret@5 ≤2, measured front HV rises.
- [ ] P5 Scale transfer (cloud ≈$0.5–1.5k): 6–10 runs at 400M×8B (+1–2 at 1B×20B) on the predicted front. Accept: front ranking ρ ≥0.8, loss within CI80, recall/state heads directionally right.
- [ ] P6 Retrofit link + maintenance: parent-delta features (ablate-the-parent / BLD); monthly ingest with pre-registered predictions.


## From "Formalizing PTX" (docs/research/12_formalizing_ptx.md, 2026-11-03)
- [x] Call `MoEV2Buffers.check()` (spin watchdog) for FastMoE `moe_path` v2l1/v2l2 after steps + in tests/test_fast_moe_v2.py; same for FusedMoE/MegaKernel before any becomes default (silent wrong tokens on spin timeout otherwise). *(2026-11-04: `FastMoE.check_watchdog()` (v2l1/v2l2 only; no-op on graph/v2), called after every `generate` / `generate_spec` (ERR is sticky, so one host read per call covers all steps); direct `run`/`run_spec` callers must call it. `test_watchdog_raises` + checks in test_fast_moe_v2.py; GPU run queued as unit `oops-watchdog-test` → `logs/watchdog_synclint_gpu_tests.log`. FusedMoE / MegaKernel / MoEMegaKernel: no model-level user; their tests/benches already call `.check()`.)*
- [x] CPU-only PTX sync-lint `tests/test_sync_lint.py` over cached PTX of every atomic-using kernel (bar.sync before release atomics, scalar atomic result broadcast via smem+bar, spin loops end in fence, no .nc reads of same-launch-written buffers, .cg partial reads after acquire). Guards Triton upgrades. *(2026-11-04: `oops/tools/ptx.py` (fake-driver compile capture, PTX CFG/def-use parser, rules R1-R5) + 15 kernel cases + mutation test; ~5 s warm / 20 s cold, no GPU. Found: moe_layer_kernel TREE16 down tiles read in-launch `IDS` with a plain (L1) load after the spin (sound under the PTX model since fence.acq_rel = MEMBAR+CCTL.IVALL, but inconsistent with the WAIT branch) → now `.cg` (moe_v2.py `_down_tile`, WAIT only). megakernel interp reads activations via L1 on purpose: R5 waived there (documented).)*
- [x] PTX reduction-tree extractor (fp32 add/fma/shfl.bfly order) to compare kernel variants for bit-exactness (replaces manual TTGIR reading: moe_v2 `_gate_tree_axes`, TREE16, fused-norm). *(2026-11-04: `oops/tools/ptx_tree.py` (lockstep SIMT slice interpreter, canonical fp32 add trees; `python -m oops.tools.ptx_tree`), tests/test_ptx_tree.py: moe_route_kernel GAX gate denominator == topk_union_kernel tl.sum tree for T = 1, 2, 4; plain gl.sum differs. TREE16 / fused-norm comparisons not done yet (fma chains are leaves today).)*
- [ ] Deadlock/co-residency argument per spin kernel + small scheduler sim (oops/perf/des.py); keep watchdogs.
- [ ] (optional) herd7/Dartagnan litmus tests for split-reduce self-reset, ticket+flags, GEN barrier, moe_layer_kernel reset.
- Not doing: Lean proofs, ptxlean port, Hopper/Blackwell parts.

## 2026-11-05 additions (resume session)
- [ ] GDN replay at T=4 (519 us/cycle, 25 % SOL, 9.7 % of the 35B k3 cycle): serial rep + T state updates (up to ~8);
      try a chunked WY/UT-form update of the T verify tokens inside the CTA (parallel over tokens), exactness vs fp32 ref.
- [ ] 27B suite protocol (preamble / indentation artifacts on multihop + HE+): needs user decision (gate change).
- [ ] 27B mix T=1 bench OOM (680 MB transient; 17 GB weights): fast prefill fixes T=0; check the T=1 path.
- [ ] Router GEMV tuned configs (<= 1 %, changes routing rounding) - parked.
- [ ] Pruned head tuning (`oops-head-queue` never ran; <= 3 % ceiling) - parked.
- [ ] Prefill elementwise fusion (TTFT -18 % est.), lm_head || MTP graph fork/join (+2-3 % est.).
- [ ] Capacity predictor P0-P2 (CPU, weeks) - not started.
