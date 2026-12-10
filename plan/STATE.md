# tailord — STATE & HANDOFF (read this first after a compaction)

*Last updated 2026-11-09 18:45 CET (served-k / MoE-handbook session; see the CURRENT STATUS blocks).*

Companion docs:
- `plan/PLAN.md`: v3 plan, tier definitions, the gate
- `plan/TODO.md`: checklist
- `plan/TRACEABILITY.md`: original brief → plan

Research index: §8. Per-model report cards:
- `models/tailord/qwen35_4b_3090ti_sa_maxtps/REPORT.md`
- `models/tailord/qwen36_35b_a3b_3090ti_sa_maxtps/REPORT.md`

---


> **CURRENT STATUS (2026-11-17 17:20): HWOPT op-model implementation** (`plan/OP_LEVEL_MODEL.md` §7). Kernel changes for
> new shapes: `oops/kernels/gemv.py` default_config(wa3) = weights-as-A tensor-core path for 3–128 rows with a tile width
> dividing K, row chunks generalised (H2 = n chunks, B ≤ 128); FastModel.tune covers MTP-3 keys + tensor-core candidates;
> GDN replay narrower value blocks for few heads (OOPS_GDN_BV); attention row chunks for 1–2 kv heads at G·T ≥ 32
> (OOPS_ATTN_SMALLKV, default on); new `oops/kernels/rows_gemm.py` (row-batched int8 GEMM, split-K) and
> `oops/kernels/pkm.py` (product-key memory). Random-weight timing models: variant.json `random_init`
> (`scripts/hwopt/make_random_arch.py`). Measurements queued on the 3090 Ti (`oops-hwopt-fixes`, waits for the
> track3 jobs). Tests: test_gemv 110 (ACC16 tolerance flaky on int2/int3, pre-existing), test_attn_gdn 48 pass.

> **CURRENT STATUS (2026-11-14 01:10): HWOPT pilot running** (`plan/HWOPT_PILOT.md`; memory `hwopt-pilot`). Units:
> `oops-hwopt-e0-eval` → `oops-hwopt-e1` (A6000: Qwen3.5 0.8B/2B/9B bf16 full v3 anchors, then quick suites of the
> depth variants `models/hwopt/4b_{drop17,loop17,drop17-18,loop16-19,drop16-18,20,loop8-23}` zero-shot, LoRA-KD heal
> 8M tok each, quick suites again); `oops-hwopt-e0-bench` → `oops-hwopt-e1-bench` (3090 Ti, held until 03:30 for
> another agent, idle-check before every step: int8 bench + GPU·viz capture of anchors and variants, cross-model sim
> builds). Predictions logged before measurement: `data/hwopt/e0_predictor.txt`, `e1_predictor.txt`, `e1_sim_pred.txt`.
> Variants need no weights on disk (`oops/model/variant.py`; `variant.json` + optional `lora.pt`).
> 07:30 update: E2 (`4b_vocab96k/64k`, top-K ids by pool frequency) and E3 (`4b_ffn7680/6144`, channel importance)
> queued as `oops-hwopt-e2/e3(-bench)`; `oops-hwopt-recap` re-captures the parent for a same-day baseline. Anchors:
> 0.8B/2B/9B full v3 done; 9B does NOT fit the 3090 Ti fast runner (fp16 ref + int8 copy > 24 GB: OOM), timing anchors
> are 0.8B/2B only. First result: pre-capture sim predictions of the variant plain step within +0.5% (4 variants).
> 10:20: heal round 1 DIVERGED (LoRA A-init 1/sqrt(r) 6x too large + lr 2e-4: val KL 0.04 -> 0.27); outputs moved to
> `data/hwopt/heal_broken_v1/`. Fixed (1/sqrt(fan_in), lr 5e-5, warmup 50; probe val KL 0.0376 -> 0.0293 in 60 steps);
> relaunched as `oops-hwopt-heal-r1` (8 variants x 8M tok + quick suite). Zero-shot quick suites of all 6 depth
> variants and all 3090 Ti captures are done: pre-capture sim within +0.4-0.6% on all 10 variants (plain step).
> `scripts/hwopt/search.py` (E6 scaffold) scores 10k candidates in 74 s; quality model refits as heals land.
> 11-15 01:30: quality predictor v2 (`archdb/analysis/layercap.py`, design+results `plan/QUALITY_MODEL_V2.md`): head-only
> V2a + M14 average = new rank 1 (future 7.01, larger 7.57 MAE); per-layer GNN-style encoder did not help and was dropped.
> Heal round 1b running (fixed recipe; earlier queue had a quoting bug: 12 h lost).

> **CURRENT STATUS (2026-11-09 18:45):** QAD parked (user). New throughput track `plan/THROUGHPUT_NEXT.md`
> (X1 deep-k + union cap, X2 multi-stream batching, X3 gate-weighted bit-plane experts, X4 draft/verify overlap).
> Union gate relaunched 18:11 (first launch crashed on a misplaced `@dataclass` in eval_backend.py, fixed). X1 queued
> as `oops-deepk` behind it (`scripts/queues/deepk_union_1109.sh` -> data/measurements/deepk_1109/).

> **CURRENT STATUS (2026-11-08 23:10):**
> - Fine-tuning plan written: `plan/FINETUNE.md`. It covers 35B QAD (Q0–Q3), drop-aware QAD (Q4), MTP self-distill (Q5), and the hook into the looping track.
> - Union-drop gate running: unit `oops-union-gate`, `scripts/queues/union_gate_1108.sh`. It tests τ_u 0.10, then 0.08, int4 head8 build, k3 decode via `OOPS_EVAL_SPEC_K=3`; parts go to `evals_v3t/parts/int4_tu*`.
> - Code changes for the gate:
>   - `ref_ops.served_drop` is shared by the reference and fast MoE, so likelihood scoring sees the drop.
>   - The eval fingerprint includes the served envs.
>   - `generate_spec(stop_fn=)` added.
> - The gate waits for 20 GiB free on the 3090 Ti; another project, `r7h_net.py`, holds about 5 GB.

> **CURRENT STATUS (2026-11-06 20:30): three throughput items closed, no code change** (details in
> `docs/plan_2026-11-06.md`).
> - 35B prefill expert GEMMs already run at 70–78% of mma peak (not dequant-bound). A magic-number int4 dequant
>   was bit-identical but 3% slower → reverted.
> - GDN replay2: about 9 µs of fixed serial latency per layer, and the config sweep and ablation found nothing
>   above 1% of the cycle.
> - 4B k4 / auto cap: within ±1% on the long run → cap stays 3.
> - Remaining levers are lossy (union expert drop, awaiting the user) or acceptance (draft quality).

> **CURRENT STATUS (2026-11-06 16:40): served-k experiments after the HF MoE handbook. Read
> `docs/moe_blogpost_notes.md`.**
> - Three opt-in serving envs on the 35B, unset by default, with unchanged code paths when unset. Tests:
>   `tests/test_served_k.py` plus 96 MoE/prefill tests pass.
>   - `OOPS_MOE_K/KDEN`: fixed k with the Chen–Yao denominator.
>   - `OOPS_MOE_TAU`: per-token gate drop.
>   - `OOPS_MOE_TAU_U`: union-level gate drop over the verify tokens.
> - On our int4 build, the handbook's top-16 denominator is the *worst* on PPL. Union-level drop dominates
>   fixed k.
>   - τ_u 0.08: cycle −5.7% (4k) / −3.5% (32k), dNLL +0.0015.
>   - τ_u 0.10: −11.3% / −8.5%, dNLL +0.007.
>   - τ_u 0.12: −16.6% / −13.9%, dNLL +0.028.
>   - Fixed k4 ÷8 for comparison: −14% at +0.054.
> - **Lossy: needs the user's OK plus the inner-eval gate before any adoption.** Still pending from earlier:
>   enable OOPS_NORM_FAST after the A6000 chain.

> **CURRENT STATUS (2026-11-06 07:30) — read `docs/plan_2026-11-06.md` (11-06 replan after GPU·viz, all results,
> summary table, ranked next steps) and `docs/session_2026-11-05.md` (gates, open decisions).** 11-06 decode stack
> (3090 Ti, 1860 MHz): GDN replay2 (hoisted, rolled), attention new-key dot tile + 3 stages + causal row-chunk split
> for G*T > 32 (fixes the 35B k4/k5 cliff), combine_rows 64/64/1, router configs, top-k 1 warp at T=1. 35B int4 plain
> 320 / k3 627 @4k (+11% vs 11-05), 268 / 533 @32k; int8 KV 192 / 438 @128k; 4B int8 195 / 482 @4k (k4 509).
> Prefill: Triton conv + 5 host syncs: 35B TTFT 0.445 / 4.47 / 37.9 s; `OOPS_NORM_FAST=1` (opt-in) → 0.370 / 4.27 /
> 35.6 s, to become default after the A6000 chain (child evals score with the fast prefill). A6000: 27B int4 child
> → parent → gate → mix eval running. Lesson: validate latency-bound kernels in situ (nsys); hot microbenches mislead.

> **RAM / launch rule (2026-11-03, after systemd-oomd killed the Claude app at 10:25):** every long job runs as its own
> systemd user unit with memory limits, never `setsid nohup` (that stays in the app's cgroup and oomd kills the
> whole app):
> `systemd-run --user --unit=oops-<name> --working-directory=/u/proj/oops -p MemoryMax=105G -p MemorySwapMax=0 --setenv=PATH=$PATH bash -c "exec bash <script> >> <log> 2>&1 < /dev/null"`
> Chain jobs with `while systemctl --user is-active --quiet oops-<prev>; do sleep 120; done`. Do NOT set MemoryHigh (its in-unit reclaim throttling raised user-slice pressure → oomd killed the unit 12:23). oomd fires on user-slice
> memory *pressure* > 50% for 20 s. The bf16 35B parent now maps its expert stacks from `data/cache/parent_experts/`
> (64 GB raw, page cache, reclaimable) instead of 64 GB private RAM per process.


> **2026-11-04 system change:** kernel 6.8.0-138, NVIDIA driver 595.99.02 (open module), CUDA 13.4 toolkit (venv still torch 2.10 cu126 + Triton 3.6: works). **gpu-unlock active on the 3090 Ti** (`gpu_unlock.targets=0000:08:00.0`): fp16/bf16 fp32-acc mma 81/86 → 141/144 TFLOPS; outputs bit-identical (fingerprint), so pre-unlock evals stay valid. Clock currently unlocked (boost ~2040 MHz); lock 1860 only for final benchmark tables.

> **2026-11-04 12:30:** 35B mix-child likelihood tasks (lm_*, cll_*, mmlu_pro) had OOM'd after the driver update (23.55 GiB usable vs 23.68); eval_v3_moe.py child loglik_token_budget 32768 → 16384. They are recomputed in the pipeline's final `--tasks $ALL` step.

> **2026-11-04 21:00 (user decision):** child evals use fast quantized prefill (`OOPS_PREFILL=fast`, set in eval_v3_moe.py; recorded as model_meta.prefill per part). 35B int4 TTFT 4k/32k/128k 13.3/104/453 s → 0.52/5.5/40 s; 32k FineWeb PPL 9.6116 vs 9.6117 (dNLL CI ±0.0005); greedy diverges only at near-ties. 35B mix child finished on the ref prefill; int4 child switches mid-run (generation tasks from niah_* onward). Eval scoring head chunk 1024 → 256 rows and loglik budget → 8192 (OOM fixes after driver 595).

> **2026-11-04 22:54 — 35B gptq_mix gate: REJECT** (maxtps_a2, v3t): pooled 0.9921. lm 1.0075 (accept), code_ll 0.9892 (P=0.999 reject), knowledge 0.9913, math 0.9960, code 0.9884, long_context 0.9807, ifeval 1.044 (optional). Same pattern as 4B int4: ~1% loss, code-likelihood worst → suspect GPTQ calibration (text-heavy) + int4 experts. int4 child still running (expected ≤ mix). Next: gptq_mix2 heal (calibration mix incl. code, more tokens/expert, int8 for most-sensitive expert classes within VRAM).

> **2026-11-05 00:25 — 35B gptq_int4 gate: REJECT** pooled 0.9875 (mix 0.9921). lm 0.9974 (mix 1.0075 → int8 dense buys ~+0.8% on lm), code_ll 0.9890 (= mix: the code-likelihood loss is the int4 experts), knowledge 0.9898, math 1.0008, code 0.9660, long_context 0.9817, ifeval 1.07. Both 35B candidates are speed tiers for now: int4 ≈ `…-sa-570tps`, mix ≈ `…-sa-450tps`. maxtps needs mix2 (expert bit allocation).

> **2026-11-05 06:00 — resume after the lead session died (weekly rate limit 11-04 23:44).** (1) The mix3 agent died
> mid-edit: `FastMoE.__init__` called a missing `_kv_mode` → every FastMoE job after 23:42 crashed (mix2 eval, 35B
> benches/profiles/replays). Fixed with a `_kv_mode` stub (fp16 only; int8 KV raises until plumbed). Part A of mix3
> (**int8 shared expert**, `moe_shared="int8"` / `OOPS_MOE_SHARED=int8`) was complete: new `tests/test_fast_moe_shared.py`
> 14/14 (graph/v2/mma). (2) **Real bug fixed in `oops/kernels/gemv.py::_workspace`**: growing the split-K workspace
> freed the old buffer while captured CUDA graphs still pointed at it (illegal access in test order; potential silent
> corruption when a model captures graphs for growing T). Old buffers are now retained. Combined suite 532 pass; the
> only failure is opt-in `v2l1` one-launch kernel (`test_v2_layer_kernel[1-int4-1-True]`), order-dependent, not used.
> (3) 27B GPTQ OOM'd on 24 GB → rerun on the **A6000 (GPU 0, user freed it 11-05)**, unit `oops-27b-gptq`.
> (4) Eval fingerprint/name now include the shared-expert mode. (5) `scripts/lossless/bench_pass.py` mean_lp fix.
> **GPU 0 = A6000 is now usable** (PCIe gen4 x16 ≈ 8x the 3090 Ti's link, same GA102/84 SM/sm_86): use it for
> quality-only work (GPTQ, child/parent evals); timing stays on GPU 1. Lock = `data/locks/gpu0.lock` (automatic via
> CUDA_VISIBLE_DEVICES=0).
> Units 11-05: `oops-rerun` (scripts/queues/rerun_1105.sh: moe_mma e2e+benches, 35B spec sampling, 35B profile,
> replays, 128k mix, lossless pass) → `oops-mix2s` (mix2 + int8 shared expert: check/bench/v3t child eval/gate);
> `oops-27b-gptq` (A6000) → `oops-a6000` (27B int4 child + bf16 parent v3t + gate) and `oops-27b-bench` (3090 Ti).
> Overnight results that did land: MoE mma sweep (T=5..8 −43..−52% per layer, T=3/4 −9..−11%;
> data/measurements/moe_mma/summary.md); 4B exact spec sampling T=1 4k 310→354 tok/s (+14%), agent replay with
> n-gram + spec 348→428 (+23%); 4B nsys profile 90% of SOL (dense_proj 92%, gdn 49%, attn 68%).

> **2026-11-05 results (35B int4 mtpq, 4k unless noted, clock 1860 locked):**
> - MoE mma (T >= 5): removes the k4/k5 cliff (4k k4 394 -> 524, k5 367 -> 507; 32k k5 394 -> 517 tok/s) but best-vs-best
>   only +2-3 % over k3 (515 / 502). T_min 3/4 bench queued (`oops-mma-tmin`).
> - Exact spec sampling: bench T=1 k3 370 -> 438 (+18 %), T=0.7 435 -> 458; agent replay T=1 k3 510 -> spec 547 ->
>   spec + n-gram 560 (T=0: k3 544, + n-gram 556). 4B int8: T=1 k3 310 -> 354, replay spec + n-gram 428.
> - nsys 35B plain: 3.23 ms, 67 % SOL, inter-node gaps ~0; latency kernels router 165 / topk 136 / combine 92 / norm 79 us.
>   k3 cycle 5.66 ms: experts 2.04 ms, GDN replay 519 us (25 %), attn 332, combine 298, router+topk 346.
> - GDN step config sweep: flat ~8 us (latency floor), no tuning win (`data/measurements/gdn_tune/`).
> - **2026-11-05 14:20 — 35B mix2s gate (mix2 + int8 shared expert): REJECT, pooled 0.9943** (mix 0.9921, int4 0.9875).
>   code_ll 0.9997 accept (mix 0.989), code 0.9987 accept, knowledge 0.9898 (MMLU-Pro 0.983), math 0.9984 (P 0.22, just
>   short), long_context 0.9835 (multihop 2k/4k 0.92/0.95), lm 0.9957 (lm_code 0.990). Best 35B build so far; weights
>   20.9 GB (+60 MB shared int8). Conclusion: PTQ in 24 GB gains ~0.1-0.2 % pooled per GB of promotions; pooled >= 1.000
>   is out of reach without training (QAD) -> 35B ships as speed tiers; mix2s is the quality-best tier.
> - **27B v3t protocol artifact (needs user decision before any suite change):** 27B int4 multihop 2k/4k = 0.36/0.30
>   (35B 0.91/0.89): outputs start with a preamble ("Based on the text provided:") and the one-line stop cuts the answer;
>   HE+ 0.51 (35B 0.82): failures are indentation ("'return' outside function"). Parent sees the same protocol, so the
>   paired gate stays consistent, but absolute 27B generation scores are protocol-bound. Option: a v3t-27b variant
>   (answer-line extraction, body re-indent) = gate change -> ask the user.
> - **Bug fixed (11-05 18:50): int8 GEMV fp16-accumulation overflow.** int8 weights stay unscaled (|q| <= 127) until
>   the epilogue; ACC16 tensor-core configs (tuned for speed, `fast_gemv.json` / 27B table) and the CUDA-core dot
>   (4 fp16 products per chain) overflow on large activations -> inf/NaN. Hit the 27B mix (L59.in_proj, |x'| 63) ->
>   illegal index in spec decode. Fix: `FastModel.int8_mma_safe` (True for FastDense) forces fp32-accumulating MMA for
>   non-head int8 GEMVs. lm_heads (int8, ACC16) measured finite on real final states for 35B and 27B (800 calls,
>   max |logit| 35-38). 4B/35B int8 dense numerics left as certified (no overflow observed; gates passed / ran).
> - **4B int8 + GPTQ int4 head gate (v3, maxtps_a2): REJECT, pooled 1.0001**: lm 1.0002 / code_ll 0.9983 / long 1.0044
>   accept; knowledge 0.9997 (P .17), math 0.9972 (P .38), code 1.0009 (P .16) fail non-inferiority (alpha .10).
>   Near-lossless speed tier (`models/tailord/qwen35_4b_3090ti_sa_maxtps/int8_head4/qweights.pt`, data/evals/v3/int8_head4.*).
> - nsys 35B int4 with 11-05 defaults (profiles/35b_int4_4k_1105): plain 3.23 ms (66 % SOL); **k3 cycle 5.34 ms** (was 5.66):
>   experts 1825 us (35 % SOL at T=4), dense 1006 (71 %), head 537 (100 %), **GDN replay 519 (25 %, next target)**, attn 332
>   (27 %), combine 206, router 185, topk 162, norm 80.
> - Router GEMV tune (fp16 257x2048, dry, data/measurements/gemv/router_tune_dry.log): 3.2 us B1 .. 4.0 us B4 vs ~4.1-4.6
>   in the profile -> <= 1 % step, changes routing-logit rounding (split-K) -> NOT applied.
> - 27B mix on the 3090 Ti: the reference prefill / scoring path dequantizes (680 MB transient) -> OOM at 17 GB weights;
>   bench reruns with OOPS_PREFILL=fast; evals run on the A6000.
> - 27B mix after the fix: check_fast greedy-exact k1/k2/k3/k5 (128 tok), ref 24/24; bench 4k ctx0 plain 50 / k3 158 /
>   auto 189 tok/s; T=1 bench OOM'd (680 MB alloc at 17 GB weights) -> open issue; T=0 full bench queued.
> - 27B gptq_mix built (A6000, select_mix 19.5 GB budget): 16.95 GB weights; eval + bench queued on GPU 1.
> - int4 GPTQ head on the 35B int4 build: lm_fineweb +0.2 % bpb, lm_code +0.45 %, cll HE+ -0.8 %, MBPP+ +0.1 % vs head8.
>   Tasks: ARC .5597 (head8 .5580), MMLU-Pro .6043 (.6057), GSM8K .934 (.937) -> within noise. **int4+head4 = fastest 35B
>   tier** (`runs/gptq_int4/qweights_head4_mtpq.pt`): plain +8.6 %, k3 cycle -6 %.
> - Shared-expert / mix2 isolation (bpb, lower = better; paired docs): lm_code parent .3381, mix .3297 (repro'd .3296
>   today: no drift), mix+sh8 .3316, int4 .3364, mix2 .3400, mix2s .3414; code_ll HE+ mix .2731 -> mix2s .2695, MBPP+
>   .3146 -> .3120 (code_ll was the failing category). `OOPS_EVAL_SALT` env forces recomputation (fingerprint salt).
> - **Default change (11-05 ~10:00): FastMoE MoE mma on for T >= 3** (`DEFAULT_MMA = {"up": {"V": 8}, "T": 3}`,
>   OOPS_MOE_MMA=0 disables): k3 4k 515 -> 542 (+5.2 %), 32k 502 -> 521 (+3.8 %), k2 +5 %; auto_k_max stays 3 unless mma
>   is set explicitly. 211 MoE tests pass. Runs started before 10:00 used the CUDA-core verify.
> - int8 KV vs fp16 (same run, 35B int4): plain 4k 315/315, 32k 270.5/263.8 (+2.5 %), 128k 183.7/169.2 (+8.6 %); k3 cycle
>   at 128k -6 %. Analysis had projected +12 / +29 % (over-estimate).
> - **int8 KV quality (35B int4, v3t KV-sensitive tasks, parts int4kv8_*)**: niah 8k/32k 1.00 (multikey-32k 0.99),
>   vt_8k .784 (int4 .760), vt_32k .632 (.628), multihop 2k/4k .89/.90 (.91/.89), lm +-0.3 % -> quality-neutral within
>   noise. Recommended for >= 32k contexts (and it frees ~1.3 GB at 128k for the mix builds).
> - v2 MoE path profile: plain 3.23 -> 3.11 ms (-3.6 %), k3 5.66 -> 5.64 ms (flat). Not made default (mma is graph-only).
> - **Default change:** T > 0 sampling now defaults to exact speculative sampling (`spec`; `gumbel` if the pruned head
>   is active; env OOPS_SAMPLING overrides). Tests pass (spec_sampling, fast_moe, ngram, shared: 39).
> - **11-05 ~23:00: 3090 Ti handed to another agent by the user** -> no Tailord jobs on GPU 1 until the user returns it
>   (next timing job: 27B int4 head4 bench, after its head GPTQ on the A6000).
> - **11-05 21:10: user asked to stop the A6000 runs -> `oops-a6000` (27B int4 child eval, stopped in vt_8k; 12/19 parts
>   done, resumable) and `oops-27b-mixeval` (not started) stopped. Do not use the A6000 until the user frees it again.** 22:3x: user freed it again -> both units restarted (UUID + share).
> - **11-05 20:40: the user's other projects (neural_interfaces track2 training, Blender renders) now use the A6000 and
>   the 3090 Ti.** OOPS_GPU_SHARE removed from the 27B mix eval: A6000 jobs wait for foreign processes to exit
>   (wait_gpu_free), benches on GPU 1 re-run contaminated samples.
> - **Parallel quality jobs on the A6000:** `CUDA_VISIBLE_DEVICES=GPU-c26fff4f-ef6e-e375-f140-9467471c41b7` (UUID -> its own
>   lock file) + `OOPS_GPU_SHARE=1` (wait_gpu_free ignores foreign pids, checks memory only). Used for the 35B head4
>   GPTQ finalize and a reverse-order mix2s eval (`scripts/queues/mix2s_a6000.sh`) next to the 27B chain.
> - **Tests on the A6000:** `CUDA_VISIBLE_DEVICES=0 OOPS_TEST_NOLOCK=1 pytest ...` (correctness only, lock-free) so test
>   runs are not starved by the GPU-1 bench queue.
> - Lossless (entropy-coded) 27B parent streaming: pass 16.3 -> 11.0 s (-32.5 %), logits and scores bit-identical.
> - 35B mix: replay k3 446 -> +n-gram 470; 128k plain 151 / k3 334 tok/s.
> - int8 KV implemented (docs/kv_int8.md, tests/test_kv_int8.py 88 pass); 35B speed + long-context quality queued (`oops-kv8`).
> - 27B: GPTQ int4 done on the A6000 (14.51 GB); check_fast greedy-exact k1..k5, **auto 119 tok/s, k5 113** (llama.cpp
>   recipe best ~94); FastDense was missing `_init_head` (fixed). int4 child v3t eval running on the A6000.
>   **27B int4 bench (tuned, 3090 Ti): 4k plain 59.4 / k1 103 / k3 150 / auto 162; 32k plain 53 / k3 150 / auto 168 tok/s**
>   (models/tailord/qwen38_27b_3090ti/logs/bench_int4.log) = 1.7x llama.cpp recipe; quality gate pending.

> **2026-11-05 — looping track planned (not started):** `plan/LOOPING.md` (L0–L6), research `docs/research/13_looping.md`,
> 21 PDFs in `docs/research/papers/looping/`, reference repos `third_party/looping/` (not run). Next cheap steps: L0 cost
> probe (GPU 1, no training) + L1 zero-shot layer-repeat probe (A6000). MTP stays (exact, 1.7–2.7×); loops target
> reasoning capacity in `Ntps` tiers. L6 (rented 4B retrofit) needs user approval.

> **FINAL SPEED TABLE 2026-11-05 (data/measurements/final_1105/, 1860 MHz locked, defaults: mma T>=3, spec sampling)**
>
> | build | ctx | plain | k3 T=0 | k3 T=1 |
> |---|---|---:|---:|---:|
> | 4B int8 (maxtps) | 4k / 32k | 194 / 163 | 474 / 371 | 343 / 296 |
> | 4B int8 + head4 (gate REJECT, pooled 1.0001) | 4k / 32k | 207 / 172 | 504 / 368 | 380 / 300 |
> | 35B int4 | 4k | 315 | 565 | 457 |
> | 35B int4 + head4 | 4k | 342 | 564 | 493 |
> | 35B int4 + kv8 | 32k / 128k | 270 / 184 | 519 / 424 | 407 / 264 |
> | 35B int4 + head4 + kv8 | 32k | 289 | 548 | 403 |  (128k rows contaminated by a Blender render -> invalid)
> | 35B mix2s | 4k | 251 | 436 | 331 |
> | 35B mix2s + kv8 | 32k / 128k | 221 / 159 | 416 / 346 | 303 / 224 |
> | 27B int4 | 4k / 32k | 59 / 53 | 147 / 143 (auto 158 / 157) | 124 / 106 |
> | 27B mix (16.95 GB, fast prefill) | 4k / 32k | 50 / 46 | 143 / 128 (auto 158 / 131) | - |
>
> Unlocked microbench (hw/3090ti_unlocked/constants.yaml, 11/11 clean): mma fp32-acc/fp16-acc 0.51 -> 1.057; rest unchanged.

## 0. Ground rules (must follow)

**GPU**
- **GPU 1 = RTX 3090 Ti.** Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.
- **GPU 0 (A6000): usable since 2026-11-05 (user).** Quality-only jobs; see the 11-05 note above.
- **Every GPU job holds `oops.bench.gpu_lock.gpu_lock()`** (or `flock /u/proj/oops/data/locks/gpu1.lock …`). Acquire it **before** CUDA init and hold it ≤ 44 min per chunk.
  - The lock is blocking (kernel flock queue) and re-entrant.
  - `tests/conftest.py` takes it for every GPU-visible test.
- **The user's other projects (e.g. Blender renders, `/fast/vortech/demo`) use GPU 1 without the lock.**
  - Speed runs go through `oops.bench.harness` / `gpu_guard`, and contaminated samples are re-run.
  - `data/measurements/int8wa/run_clean.py` waits for foreign processes inside the lock.

**Long runs**
- **Launch long runs fully detached:** `setsid nohup bash script.sh >> log 2>&1 < /dev/null & disown`. Then verify `ps -o sid` ≠ your shell's sid.
- **Claude-session crashes kill non-detached children.** This happened 3× (11-02 ~01:09 machine crash, 11-03 ~00:30 and ~04:30 session crashes).
- **Resume scripts skip tasks** whose `parts/*.json` exist.

**Environment**
- **Venv:** `/u/proj/oops/.venv` (torch 2.10+cu126, Triton 3.6.0; driver 530 / CUDA 12.1). Triton main needs driver r580+, so don't use it. System nvcc 12.1 builds llama.cpp for sm_86 fine.
- **No sudo for Claude.**
  - The user can run `sudo nvidia-smi -i 1 -pm 1 && sudo nvidia-smi -i 1 -lgc 1860,1860` on request.
  - The lock is lost on reboot. It is **currently unlocked** (~1.95–2.03 GHz boost), so label every measurement's clock mode.
- **PCIe link of the 3090 Ti is gen3 ×4 (~3.3 GB/s).** Expert offload is infeasible; token-ID lookups (Engram) are fine.
- **Disk:** `/u` has ~738 GB free (user cleaned up). `/data` has 2.5 TB free.
- **Deletions:** none without the user's OK, except clearly-junk artifacts this project created (the user allowed that once). Never touch the HF cache or other projects.
- **External code licenses:**
  - The `recipes-qwen3.8-27b-5070ti` repo has **no license**: re-implement its ideas, never copy code.
  - DeepGEMM, Strata and GenerelSchwerz llama.cpp are MIT; gpu-unlock is GPL-2.
- **Naming:** `tailord-<base>-<hw>-<sa|ma|mN>-<maxtps|Ntps>`.
  - `maxtps` = the fastest build that is ≥ base quality, adding only time-neutral extras (≤ 2% step time).
  - `Ntps` = the highest-capacity build at ≥ N tok/s per agent.

## 1. The quality gate (final, user-approved 2026-11-02)

`oops.eval.v2.gate.compare(mode="maxtps_a2", suite="v3")` (or `suite="v3t"` for thinking models). Paired item bootstrap, 10k draws.
1. **Each gating category is non-inferior:** P(child < (1−δ)·parent) < 0.10.
   - δ = 0.5% for lm, knowledge, math and code_ll; δ = 2% for code (pass@1) and long_context.
   - The 0.90 large-task floor also applies.
2. **The pooled equal-weight mean of the six category ratios is ≥ 1.000.**

IFEval is optional for base models.

**Suite v3** (`oops/eval/v3`, fingerprint `faf7a11a5395ab9bf956f9f4`; v1/v2 kept), ~54 min per run, runner `scripts/run_inner_eval_v3.py` (resumable, `--budget-min 44`):

| Category | Content |
|---|---|
| lm | bits/byte: FineWeb-Edu + code shards |
| code_ll | bits/byte of HE+ and MBPP+ reference solutions |
| knowledge | MMLU-Pro 3000 + ARC-C |
| math | GSM8K 1319 |
| code | HE+ 164 + MBPP+ 378 + all 1,055 LCB-lite |
| long_context | NIAH / multi-key / variable tracking at 8k/32k, multihop 2k/4k; n = 100 |

Power (minimum true ratio an int8-like child needs to pass at 80%): lm 1.000, knowledge 1.003, math 1.008, code ≈1.02, long ≈1.01.

**Suite v3t** (`oops/eval/v3t`): for **thinking** models only (e.g. Qwen3.6-35B-A3B):
- an empty think block is appended to generation prompts;
- leading `<think>…</think>` and markdown fences are stripped;
- the bare "\n\n" stop is dropped where a few-shot boundary exists;
- `<|im_end|>` / `<|endoftext|>` count as EOS, with a 96-token generation floor.

Applied identically to parent and children. Verified that 4B outputs are identical in v3 and v3t.

**Lessons:**
- The first gate drafts were wrong. A per-category "mean ≥ 1" makes equal models fail ~50% per category, and δ = 0.5% on small-n categories is untestable.
- Always run a power analysis before setting margins.

## 2. Hardware facts (3090 Ti, measured)

- **DRAM:** read 951 GB/s peak, ~930 sustained. Saturation needs ≥ 32 streaming CTAs; one CTA alone gets ~53 GB/s.
- **L2:** 2.6 TB/s.
- **Tensor cores** (at 1860 MHz locked): fp16-acc16 150, fp16-acc32 76 (GeForce half rate), int8 227 TOPS. Unlocked runs ~8% higher for compute-bound work.
- **Launch:** Triton eager 5.6 µs vs 0.63 µs per CUDA-graph node.
- **Sync:** flag round trip 0.43–0.9 µs; 84-CTA barrier 0.6 µs; persistent task dispatch 0.17–0.56 µs.
- **PCIe:** 3.3 GB/s (×4 slot).
- **Host:** RAM ~49 GB/s; 24 cores (i9-12900 class, AVX2, no AVX-512/AMX).
- **Files:** `hw/3090ti/constants.yaml`, `hw/3090ti/dram_vs_ctas_run/`.

## 3. What exists (code map)

- **Bench**
  - `oops/bench/`: harness (CUDA events / graph, L2 flush, guard), `gpu_guard`, `gpu_lock`, parquet store, microbench.
- **IR and performance model**
  - `oops/ir/`: catalog (`ir/catalog.yaml`, 116 ops: 55 proven / 56 experimental / 5 excluded, plus NoOp), ArchSpec, HF converters (Qwen3.5 dense/MoE, Qwen3, Llama, MiniCPM4), validator (hard rules), OpGraph.
  - `oops/perf/`:
    - `sol.py`: speed-of-light model.
    - `des.py`: megakernel DES.
    - `expert_cache.py`: Flash-Next-style expert-cache simulator, calibrated on Strata.
- **Kernels**
  - `oops/kernels/`:
    - `gemv.py`: Gluon GEMV fp16/int8/int4/int3/int2. Fused RMSNorm/SwiGLU/residual, split-K, and the weights-as-A mma verify kernel `gemv_mmaa_kernel` (config WA=1; XR=2, WK, GP, ACC16).
    - `quant.py`: packing.
    - `attn_decode.py`, `gdn_decode.py`, `step.py` (1–T token steps, replay rollback), `norm_rope.py`.
    - `moe_gemv.py`: exact grouped MoE, graph path.
    - `moe_fused.py`: one-launch fused MoE, optional pregate, which is NOT exact.
    - `qgemm.py` (quantized prefill GEMM, dense + grouped MoE), `attn_prefill.py` (flash causal GQA vs KV cache); used by `oops/model/prefill_fast.py` (opt-in `prefill="fast"`).
  - `oops/megakernel/`: persistent interpreter v0, ScheduleIR, tracer, MoE persistent kernel.
- **Model, eval and decoding**
  - `oops/model/`: reference runner (`OopsModel`, registry, Qwen3.5 dense + MoE, layer streaming), `fast.py` (FastModel dense: CUDA graph, MTP-k, ranked draft head, GDN replay, Gumbel coupling, n-gram), `fast_moe.py` (35B fast path), `qckpt.py`, `qtensor.py`, `parent_backend.py` (bf16 35B with streamed or CPU experts), `csrc/cpu_experts.cpp` (AVX2 bf16 experts, 99.8% bit-identical), `eval_backend.py`.
  - `oops/eval/`: v1/v2/v3/v3t suites, gates.
  - `oops/expressivity/`: T0 prior + public-model DB (`expressivity/data/`: 241 models, 5,256 scores, 41 anchor pairs).
  - `oops/spec/ngram.py`: suffix drafter.
- **Scripts** (`scripts/`):
  - benches: `bench_fast.py`, `bench_spec.py`, `replay_bench.py`, `bench_gemv.py`, `bench_moe*.py`, `tune_gemv_wide.py` (`--model 4b8 --acc16`);
  - quant: `scripts/quant/*` (GPTQ etc.);
  - heal: `scripts/qad/*`;
  - eval runners: `run_inner_eval_v{2,3}.py`;
  - other: `sol_report.py`, `bench_qwen38_27b/`.
- **Tuning:** `data/tuning/fast_gemv.json` (backups `fast_gemv.before_wa.json`, `fast_gemv.before_int8wa.json`).
- **Third-party:** `third_party/llama.cpp` (b11970) and `third_party/qwen38/llama.cpp-{stock,patched}` (recipe patch, local measurement only).

## 4. Experiment ledger (what ran, what we saw)

### 4.1 Infrastructure / hardware
| Exp | Result | Takeaway |
|---|---|---|
| Toolchain smoke | Triton 3.6 + torch 2.10 cu126 work on driver 530; Gluon Ampere available | Pin Triton 3.6.x |
| Microbench | See §2 | Decode SOL ≈ 930 GB/s |
| User profiling suite (QUICK run) | DRAM/launch/sync agree with ours within 1–3%. Invalid: L2 9 TB/s, gather > DRAM peak, pointer chase stays in L2, `t_sync` = timer resolution, `t_task` < 0. Their int4 GEMV 56% (ours 91%); LUT3 8–16% SOL | Use our constants (`docs/user_research/measured_moe_3090ti.md`) |
| User's sim3 audit | Structure sound: predicts llama.cpp + our fast path at 6.9% mean / 12.9% max error. Headline speeds 13–29% optimistic; verify cost ~3× underestimated | `docs/user_research/critique_simulator.md`, `sim_recal/` |
| Lossless bf16 streaming (idea B, 11-04, `docs/lossless_stream.md`) | Exponent entropy 2.57 bits (both models; context/chunk codebooks gain ≤ 0.015); per-tensor Huffman ≤ 12 bit + raw sign/mantissa → **ratio 0.6717** (27B 51.24 → 34.42 GB/pass; fixed 4-bit dict only 0.750). Triton decoder (128 lanes × 128 steps per group, refill + 2-level LUT) 130–190 GB/s on a contended GPU; CPU round trip sha256-verified for every segment at compress time | Opt-in `OOPS_PARENT_LOSSLESS=1` in parent_dense (27B) and parent_backend streamed-expert prefill (35B); default path unchanged, outputs bit-identical. Store `data/cache/parent_lossless/<model>/`. GPU verify + locked microbench + e2e pass A/B queued (unit `oops-ll-queue`, logs/lossless/) |

### 4.2 Kernels
| Exp | Result | Takeaway |
|---|---|---|
| GEMV B=1 | fp16 88–98%, int8 79–94%, int4 67–91% SOL; ~2.7 µs fixed cost per call | Small shapes are latency-bound |
| Attention decode | fp16 KV 65/89/99% SOL at 4k/32k/128k; int8 KV 43–87% | Long context gets near SOL |
| GDN step | 62–86% SOL; ~7 µs at B=1 | Latency-bound |
| Megakernel v0 (GEMV chains) | ≈ CUDA graph: int4 85.8 vs 86.7%; wins only on many small ops; cp.async ring and L2 prefetch slower; DES 2.6–7.7% held-out error | Default = CUDA graph of fused kernels |
| Kernel-gap pass | Step 3.59 → 3.43 ms vs SOL 2.85 ms (int4 4B @4k); fused-norm GEMV, attention splits | Remaining ~2–3 µs/node + dequant issue |
| Verify GEMV, weights-as-A | int4/int8 3–8 rows 62–73% → 80–82% SOL | Gap is memory pattern + per-launch ramp, not ALU |
| int8 verify tuning | int8 B3–8 had no table entries (CUDA-core 29–42%) → 85–86% SOL | MTP-3 on int8 285 → 479 tok/s |
| MoE decode (35B shape E256 f512 d2048 k8) | Layer 30 µs int4 = 58% SOL (experts 73%); router + topk + combine 11–17 µs/layer | MoE is the critical path |
| Fused MoE kernel | int4 n=1: 31.2 µs (55%); +pregate 27.1 (64%, routing NOT exact); n ≥ 3 slower than graph. DeepGEMM F1 (loads before wait) slower; spill gate + constexpr helped n ≥ 2 | Exact `maxtps` uses `moe_gemv` graph path |
| Persistent MoE megakernel | 1.2–2.0× slower than graph (one task in flight per CTA) | Needs multi-task-in-flight per CTA |
| Exact MoE v2 (`oops/kernels/moe_v2.py`, 11-03) | Router + top-k + shared gate/up in one launch, all **bit-identical** to the graph path (logit/gate summation trees copied from the Triton kernels). int4 T=1 30.7 → **27.9 µs (56 → 62% SOL)**, T=2 −2/−8%, T=4 parity. One-launch layer (tickets), fused norm, and down+combine kernel are all exact but slower | Opt-in `FastMoE(moe_path="v2")` / `OOPS_MOE_PATH=v2`; e2e A/B queued (`data/measurements/moe_v2/queue_e2e.sh`); 75% not reached (docs/moe_fused_3090ti.md §8) |
| Exact pruned lm_head (`oops/kernels/head_pruned.py`, 11-04) | Rigorous bounds are ~√d looser than the real proxy error: int4-only proxy → \|C\| ≈ V (useless). int4 g256 + int2 g256 residual proxy (498 MB vs 636 MB) + CS bound: 4B real head \|C\| mean 572 (T=1) / 2.3k (T=4), p99 4.7k / 12.7k; 0 mismatches greedy + Gumbel T=1..8; exact rows via persistent row-indirect copies of the 3 GEMV kernels (bitwise tested), no cap/fallback needed | Opt-in `head="pruned"` / `OOPS_HEAD=pruned`; expected ~+3% (not +6–7%); e2e + bench_spec queued (unit `oops-head-queue`, docs/head_pruned.md §6) |
| Exact speculative sampling (11-04, `docs/spec_sampling.md`) | Opt-in `generate_spec(sampling="spec"\|"spec1")` / `OOPS_SAMPLING`: Leviathan/Chen verify (accept `min(1, p/q)`, residual `norm(max(0, p − q))` by Gumbel-max over masked log-residuals, bonus sample) in 3 graph kernels (`spec_stats`, `spec_residual`, `verify_spec`) + per-draft q over the 24k head (`draft_q`, 98 KB/draft); "spec1" = one-hot drafter. Default Gumbel path and greedy graphs untouched. Kernel chain test: output histograms == softmax at every row (chi-square, 24k trials, T 1 / 0.7), acceptance == Σ min(p,q) to 1e-3; synthetic one-hot acceptance 0.29 vs 0.70 for draft-q at T = 1 | Benches queued (`oops-specs-4b`: model tests + 4B int8 bench_spec 4k/32k T 1/0.7 + replay T=1; `oops-specs-35b`: 35B int4 4k) → `data/measurements/spec_sampling/`; target k3 T=1 p1 ≥ .85, tok/s ≥ 1.2× Gumbel |
| Fast quantized prefill (11-04, `docs/prefill_fast.md`) | Opt-in prefill path: Triton tensor-core qgemm (int4 g128 / int8 / fp16, in-register dequant, activations permuted into the packed K order instead of unpacking weights), grouped MoE (same routing calls as ref; sorted rows, fused SwiGLU gate/up + down × gate + fp32 combine, no host sync), GQA-packed causal flash attention vs the KV cache (D 256), FLA GDN kept, auto chunk 8192/4096/2048 by free VRAM. 52 unit tests (tiny shapes) pass; tiny-model per-layer err 0.98% vs ref chunk-noise 0.65%, greedy equal. No timings yet (GPU held) | `prefill="fast"` on FastMoE/FastDense/FastModel or `OOPS_PREFILL=fast`; default unchanged. Tile sweeps → `data/tuning/qgemm.json`, attn_prefill.json; 35B int4 TTFT 4k/32k/128k old vs new, PPL 32k + greedy check, 4B int8: QUEUED unit `oops-prefill-q` (after oops-v3t; `data/measurements/prefill_fast/`, summary.md) |

### 4.3 Qwen3.5-4B (Phase A) — DONE
| Exp | Result |
|---|---|
| Baselines (llama.cpp b11970) | Q4_K_M 193/188/156 tok/s (0/4k/32k); Q8_0 145/142/123; HF bf16 ~61 |
| int8 RTN | v3 gate **ACCEPT**, pooled 1.0033 → **`tailord-Qwen3.5-4B-3090ti-sa-maxtps`** |
| int4 RTN | Fails clearly (code 0.887) |
| GPTQ int4 + int8 head (`gptq_int4_head8`) | v3 pooled 0.9816 → speed tier **`…-sa-650tps`** |
| QAD scale-only heal: 4B self-distill (sw_s3), 9B teacher (B), mixed int8 (b85/b137/b220), task-balanced (C) | Best C pooled ~0.99; 9B teacher **hurt** math/code/long/IFEval; knowledge loss is spread across tensors, so mixed int8 doesn't recover MMLU-Pro |
| Full int4 QAT (Block-AP + E2E, run D) | Pooled 0.9841: fails. ~28 h wall / 16 GPU-h / ~28M tokens spent on int4 healing in total |
| Spec stack (MTP-k, adaptive, ranked 16k + 8k draft head, GDN replay rollback, Gumbel coupling, n-gram ≥ 12) | int4 4k greedy 600 → 676; agent replay adaptive + n-gram 652; T=1 ~440–505 |
| Draft confidence cutoff (p_min) | −1 to −10%: dropped |
| Adaptive k on int8 | 4–9% below fixed MTP-3 (explores k = 4/5): cap k_max = 3 |

Current speeds (SM unlocked):

| Build | plain | MTP-1 | MTP-3 | adaptive | agent replay | Notes |
|---|---|---|---|---|---|---|
| **maxtps (int8)**, 4k | 195 | 356 | **479** | 461 | 432 (adaptive + n-gram) | 3.4× llama.cpp Q8_0 at equal quality |
| maxtps (int8), 32k | 163 | 297 | **408** | — | — | |
| **650tps (int4)**, 4k | 290 | 511 | **676** | 656 | 652 | |
| 650tps (int4), 32k | 225 | 392 | **495** | — | — | |

**Lesson:** for this 4B, 4-bit loses ~1.6–1.8% capacity that cheap healing can't recover. That is consistent with ~2 bits/param knowledge storage (Allen-Zhu 3.3) and precision scaling laws.

### 4.4 Qwen3.6-35B-A3B (Phase B) — IN PROGRESS
- **Parent:** `Qwen/Qwen3.6-35B-A3B@995ad96`, a post-trained **thinking** model (no Base released). bf16 in `models/hf/`.
- **Reference runner:** MoE bit-exact vs HF in bf16. Full model top-1 agreement 99.8–100%, per-layer error 0.09–0.22%. MTP head top-1 0.94.
- **GPTQ (layer streaming, ~19 min per build).** Expert error vs RTN: gate .0023 vs .0058, up .0037 vs .0092, down .0069 vs .0100.
  - `gptq_mix`: int4 experts, int8 attention/GDN, int8 head. 20.0 GB weights; 128k headroom only 0.1–0.3 GiB.
  - `gptq_int4`: all int4, int8 head. 19.4 GB.
  - Both are in `runs/<name>/qweights_head8_mtpq.pt`. Fixed bug: fp16 scale underflow → NaN for all-zero groups (`oops/kernels/quant.py rtn_group`).
- **Speeds** (moe_gemv exact graph path; llama.cpp Q4_K_M 158/155/141/106 at 0/4k/32k/128k):

  | Build | Context | plain | MTP-1 | MTP-3 |
  |---|---|---|---|---|
  | `gptq_mix` | 4k | 260 | 394 | 447 |
  | `gptq_mix` | 32k | 224 | 355 | 426 |
  | `gptq_int4` | 4k | 320 | 489 | **571** |
  | `gptq_int4` | 32k | 267 | 414 | 502 |
  | `gptq_int4` | 128k | 170 | 280 | 366 |

  - k ≤ 3: attention verify supports ≤ 32 q rows per KV head.
  - MTP acceptance: mix ≈ int4 on matched contexts (tok/cycle at k=3: 3.19 vs 3.24). The earlier "0.75 vs 0.93" was one context; see §5.1.
- **Quality: the v3t parent reference is running now**, detached: `scripts/overnight_v3t.sh`, sid 1517272, log `logs/overnight_v3t.log`, parts in `data/evals_v3t/parts/`.
  - Hybrid backend: streamed experts for prefill/likelihood; CPU experts (AVX2) for batched decode.
  - **Parent ETA ~16:00–17:00 11-03.** Children (mix, int4) and the `maxtps_a2` gate after that: **ETA ~21:00–23:00.** Replay / n-gram / mix@128k benches follow in the same script.
  - Parent likelihood so far (sane): lm_fineweb 0.637 bpb, lm_code 0.338, code_ll HE+ 0.274 / MBPP+ 0.308; v3 MMLU-Pro 0.619, ARC-C 0.556.
  - v3 children likelihood results may also exist in the cache.

- **MoE T = 5..8 cliff (2026-11-03, opt-in, measurements QUEUED):** `oops/kernels/moe_mma.py` = tensor-core (weights-as-A mma, 8 batch cols) grouped gate/up + down + used-slot combine; `FastMoE(moe_cfg={"mma": 5})` / `OOPS_MOE_MMA=5`, default path unchanged. Cause of the cliff: CUDA-core kernel at BB = 8 = 190/173 regs and ~85 issue slots per int4 word (vs 110/127, ~50 at BB = 4) + a 16-CTA combine over all 65 slots; mma kernel 96/69 regs at any T. Same experts/gates; h within fp16 rounding (closer to fp32 than the graph path); tests `test_moe_mma.py` (59) + `test_fast_moe_mma.py` (8, greedy MTP-2..7 tokens equal). Unit `oops-moe-mma` waits for oops-v3t, then sweep → final per-layer → 35B token check → bench_spec k3/k4/k5/auto 4k+32k (graph vs mma); `oops-moe-mma-sum` writes `data/measurements/moe_mma/summary.md`. Then: fill docs/moe_fused_3090ti.md §9, set `FastMoE.auto_k_max_mma` (provisional 5).

### 4.5 Qwen3.8-27B baseline (for a future capacity tier)
- **Builds:** patched llama.cpp (recipe v3) builds unmodified with nvcc 12.1 for sm_86. Best public result on our card: **~93–95 tok/s with MTP** (Q4_K_M with fixed 3-token draft + recipe flags; IQ3_S plain 3-token MTP 94.5). Stock is 57–68.
- **What the patch gives:**
  - **Runs on sm_86:** q4_0 FA, replay rollback, fusions, reduced-vocab drafting.
  - **Blackwell-only, gated off:** the 2–8-column verify mat-vec, warp-specialized MMQ, INT8 attention. Our WA verify GEMV is therefore a real advantage.
  - The recipe's adaptive draft length *hurts* on sm_86.
- **Files:** `models/gguf/Qwen3.8-27B-unsloth/{UD-IQ3_S,UD-Q4_K_M}.gguf`; doc `docs/baselines_qwen38_27b_3090ti.md`.
- **Our pipeline (11-03, `models/tailord/qwen38_27b_3090ti/README.md`):**
  - Reference runner is bit-exact vs HF on layers 0–3 and 63; mrope ≡ rope for text.
  - New opt-in code: `oops/model/{st_mmap,fast_dense,parent_dense}.py`. FastDense = meta ref + QTensor views. The parent is exact bf16, streamed from mmap, ~15.5 s/pass, with draft verification.
  - Scripts: GPTQ `gptq_dense.py` (probes + `select_mix.py`, 19.5 GB budget), `check_fast` / `tune_27b` / `bench_27b`, `eval_v3t_27b.py`.
  - Small smoke tests pass. Full-model work is queued as unit `oops-27b` (`scripts/queue_27b.sh`, waits for `oops-v3t`): GPTQ int4 → checks/tune/bench → int4 child v3t → parent v3t (est. 13–22 h) → mix.

### 4.6 Research conclusions (docs/research/*)
1. **Hybrid rules:** linear:global ≤ 3:1; last layer global; gated attention + QK-norm; fp32 / bounded state. No mixer-type retrofit toward SWA/sparse via continued pretraining (MiniMax evidence).
2. **Speed levers on bandwidth-bound decode:**
   1. more tokens per weight pass (MTP/drafting);
   2. fewer weight bytes (int4/int8, vocab/lm_head);
   3. fewer KV/state bytes at long context;
   4. fewer bubbles (graph/megakernel).
3. **First product = Qwen3.6-35B-A3B.** Flash-Next stays a research track (Strata-calibrated simulator: ≤ 269 tok/s own engine at Q2_0, which fails quality; 4-bit 68–127; prefill 3–8× slower on the ×4 link). Qwen3.8-27B is the capacity tier.
4. **Capacity prediction from public models is confounded by data recipes (3–10×) versus architecture (1.1–2×).** T0 ranking ρ 0.50–0.70. A learned predictor needs clean same-recipe proxy labels (plan in doc 10; P3 needs ~4–8 GPU-weeks or $1–2k cloud; the user hasn't approved compute yet).
5. **gpu-unlock** (removes the GeForce fp16/bf16-acc32 half rate): decode ≈ unchanged; prefill +25–55%, training +25–50%. Optional for users, never required. **Waiting on the user's reboot window.**
6. **qlabs/Baron et al.:** user said to ignore it (2026-11-03). No actions from it.

## 5. Open issues / anomalies
1. **35B MTP acceptance — RESOLVED 2026-11-03, not a real effect.** Matched contexts (logs/bench_spec_mix.log vs bench_spec_int4_mtpq.log, T=0, k=3): tokens/cycle mix 2.68/3.37/3.23/3.47 vs int4 3.08/3.23/3.07/3.58 (means 3.19 vs 3.24); p(draft1) at k=1: mix 0.80/0.88/0.875/0.95 vs int4 0.92/0.95/0.86/0.97. The 0.75 came from one context (4k ctx0), where the greedy continuations differ between builds; n=256 tokens per context → per-context acceptance noise of ±0.05–0.1. Mix is slower than int4 because of weight bytes (int8 dense), not acceptance. Use --contexts ≥ 8 for any future acceptance comparison.
2. **35B mix build has only 0.1–0.3 GiB headroom at 128k.** Consider int8 KV or a smaller workspace.
3. **Adaptive k on a tiny synthetic model diverges from plain when k shrinks 3 → 1.** Not seen on real models, but find the cause (possible rollback bug).
4. **k ≤ 3 limit** from attention verify (≤ 32 q rows per KV head). Lifting it would allow MTP-4/5 for the 35B.
5. **Clock is unlocked.** Re-measure the final numbers with the clock locked and label them.
6. **`bench_fast.py`** was fixed once after the fast.py API change. Keep the stats API stable.

## 6. Schedule — what to do next (in order) — rewritten 2026-11-06 01:40

**Running (A6000 only; the 3090 Ti is lent to another agent of the user until returned):**
- unit `oops-a6000` (`models/tailord/qwen38_27b_3090ti/scripts/a6000_chain.sh`): 27B int4 v3t child (14/19 parts in
  `.../data/evals_v3t/parts/int4_*`, resumable) → check_parent → bf16 parent v3t per task (44-min chunks, rc 3 =
  resume) → `parent.json` → int4 report + `maxtps_a2` gate (`int4.json --compare parent.json`).
- unit `oops-27b-mixeval` (`.../scripts/mix_eval_a6000.sh`): starts when `int4_lcb.json` exists; 27B mix child v3t
  (3 tries per task) → `mix.json` gate vs parent.json (needs parent.json; rerun the final compare if it ran first).
- If either unit died: relaunch the same `systemd-run` line (STATE §0 RAM rule); parts are skipped.

**Next, in order:**
1. **27B gates** when parent.json lands: int4 + mix verdicts → `models/tailord/qwen38_27b_3090ti/README.md`, a
   report card, memory. Expect the protocol artifact (§ 11-05 notes): compare paired ratios, not absolute scores.
2. **When the 3090 Ti is returned:**
   - 27B int4 + GPTQ int4 head: `gptq_dense.py --run runs/gptq_int4 --finalize --head int4` needs ~25 GB, so run
     the finalize on the A6000. Then check_fast + bench on the 3090 Ti (`scripts/queues/q27_head4.sh`, edit the
     finalize device).
   - 27B mix T=1 bench (OOM'd at 680 MB; try `OOPS_PREFILL=fast` + the T=1 path).
3. **GDN replay kernel at T=4** (519 µs, 25 % SOL, 9.7 % of the 35B k3 cycle; also the 4B/27B): chunked WY/UT-form
   update of the T verify tokens inside the CTA. Exact vs the fp32 reference. Est. -300 µs/cycle = +5-6 % at k3.
4. **Speed tiers to name/ship** (no gate needed): 35B int4+head4 (`…-sa-560tps`), +kv8 for >= 32k; 35B mix2s =
   quality tier (`…-sa-430tps`); 4B int8+head4 (pooled 1.0001, near-lossless) as `…-4B-…-500tps`.
5. **Smaller levers** (measured ceilings): lm_head || MTP graph fork/join (+2-3 % est.), prefill elementwise fusion
   (TTFT -18 % est.), router GEMV tune (<= 1 %, not exact), pruned head (<= 3 %), n-gram drafter default for agent
   use (+2-10 % on replays).
6. **Needs user approval:** (a) a v3t-27b protocol variant (answer-line extraction, body re-indent) = gate change;
   (b) 35B QAD heal toward pooled >= 1.000 (multi-day GPU); (c) looping track L6 (`plan/LOOPING.md`); cloud spend.
7. **Looping track** (planned by another session, not started): L0 cost probe (GPU 1, no training), L1 zero-shot
   layer-repeat probe (A6000) — `plan/LOOPING.md`, `docs/research/13_looping.md`.
8. **Research (approval for compute):** capacity predictor P0-P2 (CPU) → P3; native architecture search; Flash-Next.

<details><summary>Previous schedule (pre-11-05, kept for history)</summary>

### (old) Schedule

**Now (automatic, detached):** the v3t parent → children → gate → benches run in the 35B pipeline. The Phase B agent may be resumable via SendMessage. Otherwise just monitor `logs/overnight_v3t.log`; if the run died, relaunch `scripts/overnight_v3t.sh` with `setsid nohup` (it skips finished parts).

1. **When the 35B gate is in (~21–23h, 11-03):**
   - If `gptq_mix` (or `gptq_int4`) passes `maxtps_a2` on v3t, it is **`tailord-Qwen3.6-35B-A3B-3090ti-sa-maxtps`**. Update REPORT.md and memory, and send the report card to the user.
   - If only mix passes, int4 becomes the speed tier `…-sa-570tps`.
   - If neither passes, try int8 for the most sensitive expert groups within VRAM, plus a GPTQ'd MTP. The 4B lesson: int4 loses ~1.5–2%. MoE experts may be more robust, since there are many experts and each is lightly used.
2. **Cheap speed items:**
   1. Cap k_max = 3 for adaptive on the int8 4B — done 11-03 (`FastModel.auto_k_max`): auto now = fixed MTP-3 (always picks 3): 4k T0 480 / T1 313, 32k T0 409 / T1 260 tok/s (data/measurements/kcap/bench_spec.log); was auto 461 @4k.
   2. ~~35B mix MTP acceptance anomaly~~ resolved: context noise (§5.1).
   3. Lift the attention verify row limit (> 32 q rows per KV head) to allow MTP-4/5 — done 11-03: `attn_step` takes ≤ 64 rows (exact vs ref for T ≤ 8, G = 8: data/measurements/attn64/check.py); FastMoE.k_limit → 7. Real-model check + k3/k4/k5/auto benches queued after the pipeline (scripts/queue_k5.sh → logs/check_fast_k5_int4.log, bench_spec_{int4,mix}_mtpq_k5.log).
     - Result 11-03: k4/5/7 greedy-exact (divergences only at logit near-ties, margin 0–0.016) but **slower**: 35B int4 4k k3 558 / k4 475 / k5 406 tok/s (cycle 5.5 → 8.5 ms). Cause: MoE GEMVs pad T to a power of two (T=8 corr 84 µs vs T=4 43 µs per layer). FastMoE.auto_k_max = 3 until fixed (agent working on it → docs/moe_fused_3090ti.md §9).
     - MoE exact v2 path e2e (real 35B int4, 4k, 4 contexts): all tokens equal to graph path; plain 320 → 331, k1 480 → 485, k3 530 → 531 tok/s. **TODO after the gate run:** make `moe_path="v2"` the FastMoE default.
   4. Run the n-gram drafter on the 35B.
3. **MoE critical path:**
   - Multi-task-in-flight per CTA in the persistent/fused MoE kernel (stream task i+1's weights during task i).
   - A lighter router / top-k branch, so ≥ 10 CTAs fit per SM.
   - Target ≥ 75% layer SOL exact. Then re-measure the 35B (projection: >600 tok/s @4k with MTP-3).
   - 11-03: exact v2 path done (62% at T=1, see the ledger and docs/moe_fused_3090ti.md §8). Merged one-launch and multi-wait designs measured slower. Remaining levers: deeper per-CTA load pipelines in gate/up and down (cp.async ring), fusing the norm into out_proj (changes rounding).
4. **After the user's reboot window:** gpu-unlock (TODO steps), then re-measure microbench → `hw/3090ti_unlocked/`, prefill/TTFT, and training throughput. Re-lock clocks. Final speed tables.
5. **Phase C (`ma`/`m4`):** batched B=4–8 kernels, MoE expert union, continuous batching with tool pauses, chunked prefill; record real agent traces. Turn-boundary state checkpoints (Strata idea).
6. **Qwen3.8-27B tier:** our fast path for dense Qwen3.8-27B (same architecture family as Qwen3.5, 64 layers, 48 GDN + 16 attention) with WA verify and MTP-3. Beat ~94 tok/s; target ≥ 150.
   - 11-03: HF weights downloading to `models/hf/Qwen3.8-27B` @1d4bf0f (55.6 GB bf16; `Qwen3_5ForConditionalGeneration`, hidden 5120, FFN 17408, GDN HK 16 / HV 48, attention 24 Q / 4 KV heads (G = 6 → T ≤ 10 fits the 64-row verify), head_dim 256, vocab 248k, 1 MTP layer). Post-trained thinking model → eval suite v3t.
   - Builds: gptq_int4 (~14.5 GB + int8 head 1.3 GB; plain SOL ≈ 60 tok/s, MTP-3 ≈ 150–180) and gptq_mix (sensitive groups int8, ≤ ~21 GB). int8 (27 GB) does not fit → maxtps only if a mix passes the gate, else speed tier `…-sa-150tps`.
   - Parent eval: bf16 does not fit; RAM is 125 GB (35B parent currently holds ~70 GB) → run after the 35B gate. Likelihood tasks: streamed-layer batched backend as for the 35B prefill. Generative tasks: large-batch layer streaming (×4 PCIe, ~17 s per decode step per batch) or CPU; estimate wall time before launching.

7. **Research and long-term (needs user approval for compute):**
   - capacity predictor P0–P2 (CPU-only, can start any time) → P3 proxy ladder (GPU / cloud);
   - native architecture search (Phase E);
   - Flash-Next study.


</details>

## 7. User preferences learned
- Wants honest, compact status. Hates fluff; "just answer" when asking a direct question.
- Uses caveman-lite style output (hook).
- Accepts recommendations quickly ("go with your recommendation"), but must be asked for: gate/rule changes, deletions, reboot-dependent actions, cloud spend.
- Often away for long periods. Long jobs should run unattended, resumable and detached.
- Shares GPU 1 with their own projects sometimes, with a heads-up.

## 8. Doc index
| Topic | File |
|---|---|
| GPU perf modeling | `docs/research/01_gpu_perf_modeling.md` |
| Architectures + op catalog | `docs/research/02_*`, `ir/catalog.yaml` |
| Megakernels / Triton / skills | `docs/research/03_megakernels_triton.md` |
| Expressivity / NAS | `docs/research/04_expressivity_nas.md` |
| Single-GPU inference | `docs/research/05_single_gpu_inference.md` |
| Parents / retrofit | `docs/research/06_parents_retrofit.md` |
| External projects (recipe, PR 21067, GenerelSchwerz MoE cache) | `docs/research/07_external_projects.md` |
| DeepGEMM lessons | `docs/research/08_deepgemm_lessons.md` |
| Strata lessons | `docs/research/09_strata_lessons.md` |
| Capacity predictor plan | `docs/research/10_capacity_predictor.md` |
| qlabs / Baron et al. | `docs/research/11_qlabs_parameters.md` |
| Chinese-lab sweep + trainability rules | `docs/research/cn/*` |
| User research critique | `docs/user_research/critique_{simulator,quality}.md`, `measured_moe_3090ti.md`, `sim_recal/` |
| Baselines | `docs/baselines_3090ti.md`, `docs/baselines_qwen38_27b_3090ti.md` |
| Fast decode / MoE fused / Phase B log | `docs/fast_decode_3090ti.md`, `docs/moe_fused_3090ti.md`, `docs/phase_b_qwen36_35b.md` |
| Benchmark protocol | `docs/benchmark_protocol.md` |
| Exact pruned lm_head (bounds, study, kernels) | `docs/head_pruned.md` |
| Fast quantized prefill (qgemm, grouped MoE, flash attention) | `docs/prefill_fast.md` |
| Exact speculative sampling at T > 0 (design, exactness, tests, benches) | `docs/spec_sampling.md` |
| Re-analysis 2026-11-04: per-build budgets, MTP economics, bottleneck ledger, ranked plan; nsys profiler `scripts/profile_decode.py` (profiles queued: unit `oops-profile-q` → `data/measurements/profiles/`) | `docs/analysis_2026-11-04.md` |
| **Session 2026-11-05: fixes, new defaults, final speed table, gates, decisions** | `docs/session_2026-11-05.md` |
| int8 KV cache | `docs/kv_int8.md` |
| GPU·viz: 3090 Ti structure (measured SM→GPC map, 447 GB/s GPC port, dispatch order, L2 2 halves × ≈24 slices / 256 B interleave), per-CTA PTX tracer, SASS analysis, exact aten shapes + microbench, cross-validated simulator (v2 11-06: 4B kernel wMAPE 1–4%), SM detail panel, 4B + 35B MoE bundles, optimisation-target export (`scripts/gpuviz/opportunities.py` → `docs/gpuviz_opportunities.md`, `data/gpuviz/<tag>/opportunities.json`), web app (unit `oops-gpuviz-web`, http://127.0.0.1:8765/) | `docs/gpuviz.md` |
