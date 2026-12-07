# Ideas to integrate from meshapplied/Goethe (parked 2026-11-16)

Source: https://github.com/meshapplied/goethe (Apache-2.0), cloned to `third_party/goethe` at commit `4284c15`.
Site: http://meshapplied.com/. Goethe = Rust control plane + SGLang/NInfer engines + nginx gateway; speed work lives in
`third_party/goethe/nvfp4-kernels/` (Qwen3.8-27B NVFP4 on RTX 5090, NInfer) and `third_party/goethe/ternary-kernels/`
(ternary MoE experts, SGLang patch). No architecture search, simulator or quality gate there; overlap with us is quantisation,
speculative decoding and decode kernels.

## 1. Draft-vocabulary shortlist must contain the control tokens (smallest, do first)

- Theirs: `nvfp4-kernels/README.md` §Patches and `RESULTS.md` §Patches — the `--lm-head-draft` shortlist lacked
  `<tool_call>` / `</tool_call>`, so every tool call cost rejected drafts; swapping 677 rows in gave **+3.47 %** tok/s
  on agent replay (95 % CI +0.2…+7.0), +2.1…+6.9 % on repos not used to build the list (`patches/apply_head.py`).
- Ours: `oops/model/fast.py` `draft_vocab` = token ids < 98304 (`scripts/bench_fast.py --draft-vocab 98304`; ranked-file
  support exists, `scripts/build_draft_vocab.py`). Qwen3.5 ids: `<|im_end|>` 248046, `<tool_call>` 248058,
  `</tool_call>` 248059, `<think>` 248068, `</think>` 248069 — all outside the prefix, so never drafted.
- Plan: build a ranked draft list = prefix 98304 minus the rarest ids + all special/control ids that occur in the agent
  replay; measure with `scripts/bench_spec.py` agent replay (4B and 35B), exact (verification unchanged).

## 2. Higher-acceptance drafter (biggest gap)

- Theirs: DFlash2 drafter in NInfer, K = 7 draft tokens: 4.0–4.15 tokens/round, single-stream 239–254 tok/s on the 5090
  (`nvfp4-kernels/RESULTS.md`, best K = 7; K = 9/12 add tokens but lose them in draft+verify cost). Per-position
  survival 0.83, 0.65, 0.50, 0.37, 0.28, 0.22, 0.17; conditional acceptance ≈ 0.77 flat from position 2.
- Ours: MTP-3, 2.58 tokens/cycle (4B), acceptance per draft ≈ 0.71 (`plan/STATE.md`, `models/tailord/*/REPORT.md`).
- Fit with the HWOPT rows analysis (`plan/ARCH_SEARCH.md` v2): K = 7 is 8 rows per weight pass, inside the measured
  free-rows region (`data/hwopt/rows_free.json`), so the verify cost barely grows. Look at NInfer's DFlash2
  (`nvfp4-kernels/NINFER_PIN` → github.com/Neroued/ninfer at 81c8ce09) and the MTP self-distillation step (Q5 in
  `plan/FINETUNE.md`).

## 3. Ternary + Hadamard experts for the 35B

- Theirs: `docs/pack.md` format `ternary-g128-hadamard-gptq`: {-1, 0, +1} × one fp16 scale per 128 inputs, in a block
  Walsh-Hadamard basis (R = H_b S / sqrt(b), b = min(1024, largest power of two dividing K), fixed ±1 signs, seed 0);
  activations get the same rotation at runtime. Kernels: `ternary-kernels/ternary_runtime/kernels.py` (block Hadamard
  rotation, grouped ternary GEMV for decode, dequant-to-fp16 chunked GEMM for prefill, `TERNARY_P_MAX` switch),
  `experts.py` (replaces FusedMoE), `loader.py`, `prefill.py`. Packing: 16 codes per int32.
- Ours: 35B experts int4 GPTQ (mix2s pooled 0.9943, REJECT at the gate) — `models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/REPORT.md`.
- Value: ~1.6 bit vs 4 bit → ~2.5× fewer expert bytes per token. Needs our own sm_86 decode kernel (no FP4 on Ampere;
  ternary unpack is ALU work, fine for decode) and the gate. Expect quality loss larger than int4 unless QAD
  (`plan/FINETUNE.md` Q1–Q4).

## 4. Smaller items

- Down-projection tile for ≤ 16 tokens: +1.4 %, bit-identical (`nvfp4-kernels/patches/ninfer-dn-sched.patch`); our
  equivalent is per-shape GEMV config tuning (`oops/kernels/gemv.py`), already tuned — check the T = 4 verify shapes.
- Benchmark method: replayed SWE-bench agent trajectories, decode batch taken from server logs, paired bootstrap
  (`RESULTS.md`). Similar to our agent replay; their 28k mean context is a good second operating point for our tables.
- NVFP4 (`nvfp4-kernels/`) is Blackwell-only (sm_120a): not applicable to the 3090 Ti; relevant if a 5090 joins.
