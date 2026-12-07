# Measured: fine-grained MoE decode on the RTX 3090 Ti (and a check of the user profiling suite)

Measured 2026-11-01 on GPU 1 (RTX 3090 Ti, PCI 08:00.0, driver 530.30.02, torch 2.10.0+cu126, Triton 3.6.0).
**Clock mode: locked.** The user set `nvidia-smi -lgc 1860,1860` before any run in this doc. NVML showed SM = 1860 MHz in
every sample and memory clock 10251–10501 MHz. `hw/3090ti/constants.yaml` was measured **unlocked** (~2025–2040 MHz),
so compute-bound constants there are ~9% higher than at 1860 MHz. DRAM-bound numbers are not affected. All timed work held
the GPU-1 lock (`oops.bench.gpu_lock` or `flock data/locks/gpu1.lock`). GPU 0 was not touched. SOL = bytes / 930 GB/s
(measured DRAM read saturation) unless noted.

## TL;DR

1. **The claim "batch-1 fine-grained MoE decode runs near DRAM speed of light" is not supported by these measurements.**
   One MoE layer (router + top-k + gather of k experts' gate/up/down + shared expert + combine) with our best kernels runs at
   **57–68% of SOL with int4** and **66–83% with int8** at n = 1. The expert GEMVs alone reach 71–78% (int4) and
   77–93% (int8). The remaining loss is a fixed **~11–17 µs per layer** for router GEMV, top-k and combine
   (isolated times; each includes a CUDA-graph node gap). For 40 layers that is about 0.5 ms per token on top of the weight stream.
   Example: Qwen3.6-35B-A3B's own shape (E=256, f=512, d=2048, top-8 + shared) costs **30.0 µs/layer int4** against a 17.3 µs SOL,
   i.e. 1.20 ms per token for 40 MoE layers before any attention/GDN/lm_head work.
2. **Small experts hurt int4 more than int8.** An int4 expert matrix is only 0.5–0.8 MB (down: K = f = 512–640 → 64–80 int32
   words per row). Each CTA has very little work, so the fixed per-CTA and dequant costs show. int8 moves 2× the bytes with
   the same overheads, so its % SOL is higher, but its absolute time is still 1.6× int4 (48.1 vs 30.0 µs).
3. **n = 3 verify tokens:** with independent routing the union is ≈ 2.8–3.0·k experts. Time is 2.1–2.5× the n = 1 time
   (int4 61–75% SOL, int8 79–89%). With correlated tokens (union ≈ 1.1–1.2·k) time is **1.13–1.42× the n = 1 time**
   (int4 45–56% SOL). The fixed costs grow with n (top-k and combine double), and the CUDA-core dot cost grows with n.
4. **Persistent megakernel (new MoE-task kernel, one launch for 4 chained layers) does not beat the CUDA graph yet.**
   It is at parity for int8 n = 1 (0.98–1.08× graph time) and slower elsewhere: int4 n = 1 1.16–1.30×, n = 3 1.6–2.0×.
   A trace shows why: each CTA streams one task at a time (8–16 GB/s per CTA at 1–2 CTAs/SM), the router phase takes ~8 µs and
   the single-CTA top-k ~3 µs on the critical path. The CUDA-graph kernels hide DRAM latency with thousands of small CTAs.
   L2 prefetch of the routed experts' slabs made it slower (−5 to −30%).
5. **End-to-end anchor, llama.cpp Qwen3.6-35B-A3B Q4_K_M:** decode at depth 0 / 4k / 32k / 128k is **158.5 / 155.3 / 140.9 / 105.6 tok/s**,
   pp512 = 4,502 tok/s. That is 45% / 45% / 50% / 60% of DRAM BW. Per-token bytes are 2.57 GB of weights,
   of which routed experts are only 0.57 GB (22%). The Q8_0 attention/GDN projections are 1.37 GB, the lm_head 0.42 GB,
   the shared experts 0.13 GB and the fp32 router 0.08 GB. Q3_K_M was **not run**: Q4_K_M (20.4 GB) plus Q3_K_M (17.1 GB) is
   more than the 25 GB download budget.
6. **User profiling suite (QUICK, no sudo):** the DRAM/launch/sync/PCIe primitives agree with ours within 1–3%.
   Several results are wrong or contaminated: L2 BW (9 TB/s), row gather (1,000 GB/s, above DRAM peak), the `.cg` pointer
   chase (flat 256 cycles at every footprint), the fitted `t_sync` (= the globaltimer resolution) and `t_task` (negative).
   micro_cuda needed a 1-line fix to build. micro_ops' MoE bench crashed with an illegal address, and the mk_proto real-graph runs
   failed their own residency guard at the default `--lanes 3`. With those fixed or rerun, their int3/LUT3 GEMVs reach only 8.5–16% of SOL
   at 16384×4096 (int3 105 GB/s, LUT3 gather 145, LUT3 select 79). Their int4 reaches 56% (518 GB/s); our int4 reaches 91% at 4096×12288. The megakernel prototype runs **11–13× slower than their simulator predicts**
   (calib MAPE 692%, gates L2/L3 fail). So `sim3`/`mk_opt` conclusions for 3-bit LUT + megakernel are not calibrated.

## 1. User profiling suite: QUICK run and comparison with our constants

**Setup.** `docs/user_research/oops_profiling/` was copied to `third_party/user_profiling/` (original untouched).
Before running, every script was read or grepped. They only benchmark: Triton/CUDA kernels, NVML sampling, JSON output under
`results/` and `traces/`, `nvidia-smi -q` (read-only) and `ptxas`/`nvdisasm`. There are no network calls and no file deletion outside
`/tmp/oops_selftest_results`. `env_setup.sh` needs sudo **and defaults to `GPU=0` (the A6000)**, so it was not run.
Patches in the copy:
- `common.py`: NVML handle index 0 → `NVML_IDX` (default 1). NVML ignores `CUDA_VISIBLE_DEVICES`, so unpatched it would have logged the A6000's clocks.
- `micro_cuda.py`: `data_ptr<long long>()` → `(long long*)data_ptr<int64_t>()`. torch 2.10 does not instantiate `long long`, so the
  extension failed to import (`undefined symbol …data_ptrIxE…`).
- New `run_quick_nosudo.sh` (= `run_all.sh` with `QUICK=1`, no env_setup, `CUDA_VISIBLE_DEVICES=1`, timeouts). Step 9 (ncu/nsys) is skipped
  because `RmProfilingAdminOnly: 1` and there is no sudo. New `run_fixups.sh` reruns micro_cuda after the fix, and the real-graph `mk_proto` with
  `--lanes 2` and `--lanes 1`. At the default `--lanes 3`, every real-graph run and every `--lanes 3` synthetic run is refused by
  the suite's own guard ("only 2 CTAs/SM resident (212–216 regs) < lanes=3").
- `micro_ops.py` crashed in `run_moe` (illegal memory access, first n = 4 / dot config at int4 f=256 k=8). That killed the process
  before `attn`/`deltanet`, which were then run separately with `--only attn,deltanet --quick`.

Logs: `third_party/user_profiling/profiling/{run_quick,run_fixups,run_attn_delta}.log`. Results: `…/profiling/results/*.jsonl`,
`hw_measured.json`, `calib.json`, `mk_*.json`.

| primitive | user suite (QUICK, locked 1860 MHz) | ours (`constants.yaml`, unlocked ~2025 MHz) | verdict / why |
|---|---|---|---|
| DRAM read stream | 928 GB/s (P=56–84 CTAs, 32 KB blocks) → fit `eta_stream` 0.918 | 951.5 GB/s | agree (−2.5%). Their Triton stream kernel is slightly less saturating. Memory-bound, so the clock lock does not matter |
| DRAM write | 912 GB/s | 939.6 GB/s | agree (−3%) |
| random row gather | **1,001 GB/s** (16 KB rows) | — | **invalid: above the 951 GB/s peak.** `flush=False` + graph reps, so rows come from L2 |
| L2 read BW | **9.04 TB/s** (5 MB working set) | 2.62 TB/s | **invalid.** About 3.5× the L2 limit, so this is L1/register reuse, not L2 (the kernel has no `.cg`). Do not use `l2_bw_by_ws` |
| L1 hit latency | 38.9 cyc = 20.9 ns | 22.3 ns | agree |
| DRAM latency (`.ca` chase, 1 GB) | 515.6 cyc = 277 ns | 264.6 ns (`.cg`) | agree (+5%) |
| `.cg` pointer chase | **flat 255–266 cyc (137–143 ns) from 4 KB to 1 GB** | 129 ns (16 KB) → 264.6 ns (512 MB) | **broken.** It never leaves L2 (chain shorter than footprint, or it revisits lines). Their sim's "Little's-law in-flight" constants inherit this |
| launch, eager / graph (Triton noop) | 5.85 / 0.67 µs (grid 1), 5.47 / 0.93 µs (grid 336) | 5.42 / 0.63 µs | agree. Their fitted `t_launch` = 5.85 µs is the *eager* cost; a CUDA-graph baseline pays ~0.7–0.9 µs/node |
| ring hop (flag) | 0.42–0.47 µs per hop | 0.87 µs atomic round trip (= 2 hops) | agree |
| grid barrier | 0.60 µs (84 CTAs) | 0.57 µs (84), 0.65 (168) | agree |
| fitted `t_sync` | 1.024 µs | 0.43–0.6 µs measured | **artifact:** exactly the 1,024 ns globaltimer resolution |
| fitted `t_task` | **−75 ns** | interp 173 ns static / 533 ns dynamic per task per CTA | **degenerate fit** (negative) |
| mma f16→f32 / bf16→f32 | 69.7 TFLOPS | 83.8 @2040 → 76.4 @1860 | theirs −9% at equal clock. QUICK uses only 4–16 warps/SM |
| mma f16→f16 | 122.3 TFLOPS | 164.4 @2040 → 149.9 @1860 | theirs −18% (same reason) |
| mma s8 | 244.7 TOPS | 248.5 @2040 → 226.5 @1860 | theirs +8% at equal clock (probably an ILP difference between the two loops) |
| FFMA fp32 / HFMA2 | 26.0 / 33.6 TFLOPS | 37.4 / 43.5 @2040 → 34.1 / 39.7 @1860 | theirs −24% / −15%: warps capped at 16 in QUICK. Their fit `cuda_flops` = 26 T is too low by ~1.3× |
| PCIe H2D | 3.33 GB/s | 3.33 GB/s | agree (gen3 x4 link) |
| SM clock / timer | 1.860 GHz, globaltimer 1,024 ns | 1,024 ns | agree (and confirms the lock) |
| GEMV bf16 / fp16, 16384×4096 | 932 GB/s (100%) | fp16 0.93–0.98 of SOL | agree |
| GEMV int8 | 853 GB/s (92%) | 0.90–0.94 | agree |
| GEMV int4 | **518 GB/s (56%)** | 0.84–0.91 (4096×4096, 4096×12288) | theirs is ALU-bound (Triton `_decode`); ours uses Gluon + lop3 magic-number dequant |
| GEMV int3 / LUT3 gather / LUT3 select | **105 / 145 / 79 GB/s (11 / 16 / 8.5%)** | int3 0.54–0.62 | theirs is far from SOL. 3-bit LUT decode is the format the designs assume, and here it is the slowest |
| MoE gather (int4, k=8, f=256) | 86 GB/s, then crash | 71–78% of SOL expert phase (§2) | theirs is unusable as a constant |
| flash-decode, 2 kv heads, bf16 KV | 297 / 728 / 867 GB/s at 4k / 32k / 128k | our attn kernel (its own shape, B = 1) 65% / 89% / 99% of SOL at 4k / 32k / 128k | same trend: short contexts are launch/split-bound |
| DeltaNet step, dk=128, fp32 state, 16 heads | 2.2–3.6 µs per call (585–620 GB/s on 1 MB state) | — | launch-bound at this size |
| **mk_proto megakernel vs sim3** | measured **11–13× slower** than sim (e.g. main ctx 128k U2: 7.9 ms vs 0.68–0.70 ms), 57–82 GB/s | our interp v0 ≈ CUDA graph | **sim uncalibrated:** calib MAPE 692% (gate L2 < 8%, L3 < 10% fail); Spearman 0.94 passes |

Consequence: `fit_hw.py` folds the bad L2/latency/t_sync/t_task values into `hw_measured.json`. `mk_opt` then predicts a 2.05 ms
full-model step (`results/mkopt_main.json`), but the measured prototype is ~11× slower. Until int3/LUT3 decode and the
prototype's per-task streaming are fixed, design rankings from `sim3` that depend on 3-bit decode or megakernel efficiency
should not be trusted.

## 2. MoE decode primitives, multi-kernel path (CUDA graph)

**New code:** `oops/kernels/moe_gemv.py` (gemv.py unchanged). The step uses 5 launches:
1. `gemv` fp16 router (existing kernel, SPLIT_K = 8).
2. `topk_union_kernel` (1 CTA). Top-k over the fp16 logits uses k max-reductions of an exact packed key (monotone fp16 bits << 16 | (0xFFFF − e)). Gates are the softmax over the k selected (= `norm_topk_prob`). The n tokens' experts are unioned into compacted slots, slot 0 = the shared expert.
3. `moe_gemv_kernel` gate+up. A Gluon grouped GEMV over (row tiles × slots) reuses gemv.py's dequant/dot building blocks. Expert id → stacked row offset is resolved on device; the epilogue is fused SwiGLU.
4. `moe_gemv_kernel` down. Per-slot input h[s], with the routing-weight epilogue.
5. `combine_kernel` (sum over slots + residual).

Weights are int4 (g128, our format) or int8 (per-channel), with fp16 activations. Experts are stacked [(E+1)·f, d] / [(E+1)·d, f].
Unused slots exit early, so the grid is static and graph-safe. Tile configs come from a sweep at E=512/f=640/d=2560/k=10
(`default_moe_config`). Correctness: `tests/test_moe_gemv.py` (12 cases vs fp32 reference; routing ids exact).

**Method:** `scripts/bench_moe.py` captures L = 4 distinct layers chained (x_{l+1} = layer_l(x_l)) in one CUDA graph and reports
time/L. 4 × active bytes ≫ 6 MB L2, so experts stream from DRAM. Components are timed the same way, each alone in a graph.
Bytes = fp16 router + (union + 1 shared) × expert bytes (weights + scales). Routing is random (router and x random). "corr" =
the n tokens share a hidden state plus 5% noise, so their routing overlaps. Data: `data/measurements/moe_decode.jsonl`.

Headline rows (full 96-row table in the appendix):

| shape (E, f, d, k) | fmt | n | union | MB/layer | SOL µs | **layer µs** | layer %SOL | router / topk / gate_up / down / combine µs (isolated) | experts %SOL |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| 256, 512, 2048, 8 (= Qwen3.6-35B-A3B) | int4 | 1 | 8 | 16.1 | 17.3 | **30.0** | 58% | 4.1 / 3.8 / 13.6 / 8.4 / 2.8 | 73% |
| 256, 512, 2048, 8 | int4 | 3 indep | 22.5 | 40.3 | 43.4 | **70.5** | 61% | 4.9 / 4.4 / 35.6 / 21.0 / 6.7 | 75% |
| 256, 512, 2048, 8 | int4 | 3 corr | 8.2 | 16.5 | 17.7 | **39.4** | 45% | 6.7 / 6.7 / 17.4 / 11.0 / 5.4 | 58% |
| 256, 512, 2048, 8 | int8 | 1 | 8 | 29.4 | 31.6 | **48.1** | 66% | 4.1 / 3.8 / 23.7 / 13.8 / 3.1 | 81% |
| 256, 512, 2048, 8 | int8 | 3 indep | 22.5 | 75.1 | 80.8 | **100.6** | 80% | 6.7 / 6.7 / 57.6 / 31.7 / 6.7 | 89% |
| 512, 512, 2048, 8 | int4 | 1 | 8 | 17.1 | 18.4 | **32.5** | 57% | 5.6 / 4.2 / 13.6 / 8.4 / 3.1 | 73% |
| 512, 640, 2560, 10 | int4 | 1 | 10 | 31.3 | 33.7 | **49.9** | 68% | 6.4 / 6.9 / 25.3 / 14.1 / 3.1 | 78% |
| 512, 640, 2560, 10 | int4 | 3 indep | 29.5 | 82.3 | 88.5 | **122.4** | 72% | 6.7 / 7.9 / 65.5 / 36.9 / 6.7 | 84% |
| 512, 640, 2560, 10 | int4 | 3 corr | 10.8 | 33.3 | 35.8 | **64.5** | 56% | 6.7 / 7.9 / 30.5 / 18.6 / 6.4 | 67% |
| 512, 640, 2560, 10 | int8 | 1 | 10 | 56.8 | 61.0 | **73.5** | 83% | 6.1 / 6.9 / 40.4 / 22.0 / 3.1 | 93% |
| 512, 640, 2560, 10 | int8 | 3 indep | 29.2 | 151.5 | 162.9 | **184.1** | 89% | 6.5 / 7.9 / 110.1 / 58.9 / 6.7 | 95% |
| 512, 640, 2560, 10 | int8 | 3 corr | 11.2 | 62.9 | 67.7 | **94.5** | 72% | 6.7 / 7.9 / 51.5 / 27.1 / 6.7 | 83% |

Ranges over all 32 shapes (E ∈ {256, 512}, f ∈ {512, 640}, d ∈ {2048, 2560}, k ∈ {8, 10}):

| fmt | n | layer %SOL | experts-only %SOL (gate_up + down) | router + topk + combine (isolated sum) | megakernel %SOL | megakernel / graph time |
|---|---|---|---|---|---|---|
| int4 | 1 | 57–68% | 71–78% | 10.8–16.6 µs | 45–57% | 1.16–1.30 |
| int4 | 3 indep | 61–75% | 75–85% | 15.9–21.5 µs | 35–44% | 1.69–1.97 |
| int4 | 3 corr | 45–56% | 58–69% | 17.7–21.2 µs | 25–34% | 1.59–2.00 |
| int8 | 1 | 66–83% | 77–93% | 11.0–16.4 µs | 65–83% | 0.98–1.08 |
| int8 | 3 indep | 79–89% | 89–96% | 19.7–21.5 µs | 60–74% | 1.18–1.40 |
| int8 | 3 corr | 60–73% | 72–87% | 17.7–21.2 µs | 43–57% | 1.27–1.49 |

Observations:
- **Routing latency.** The router GEMV (fp16, 1.05–2.6 MB) takes 4–7 µs, 28–45% of SOL: N = E rows is too few rows for our gemv, even with split-K.
  Top-k takes 3.8–7.9 µs. A first version with iterative argmax over softmax took 3.5–21 µs; the packed-key version is 1.2–2.2× faster.
  Combine takes 3–7 µs. At n = 1 these three are ~35–45% of the layer. Ideas, not tried: fuse top-k into the router's last-CTA
  epilogue, fold combine into the down kernel with fp32 atomics, and use an int8 router.
- **int4 down projection (K = f = 512–640)** is the worst GEMV: 64–73% of SOL. Each row is 64–80 words. The best tiles are 16-word columns with
  2–4 rows per thread, so each CTA does very little work.
- **int4, n = 3:** the CUDA-core dot cost scales with n. The tensor-core GEMV variant in gemv.py was not ported to the grouped kernel.
- Tile-config sweep (`default_moe_config`), E=512 f=640 d=2560 k=10. Best gate_up / down %SOL: int4 n=1 88% / 77%, int4 n=3 88% / 78%,
  int8 n=1 96% / 88%, int8 n=3 98% / 92% (each kernel alone in a graph of 4).

## 3. Same step inside a persistent megakernel

**New code:** `oops/megakernel/moe_persistent.py` (interp.py unchanged; it imports interp's `_wait1` / `_fence` / timers).
It runs L chained MoE layers in **one cooperative launch** with interp's protocol: generation counters, acquire spins with a watchdog, and in-order
per-CTA execution of a topologically ordered task list (deadlock-free with all CTAs resident). Tasks are implicit, not table-driven.
Per layer they are:
1. router tiles;
2. shared-expert gate_up tiles, which don't depend on routing and overlap the router;
3. top-k, a Gluon port of the packed-key kernel run by one CTA;
4. routed gate_up tiles, which wait on top-k (cached per CTA) and read the expert id on device;
5. down tiles, which wait on a per-slot counter;
6. combine chunks.

The next layer waits on combine. Router and shared-expert weights get `prefetch.global.L2` before their wait, as interp does.
Correctness: `tests/test_moe_megakernel.py` (8 cases, 3 launches each: ids identical to the multi-kernel path, outputs within 1e-2).
Data: `data/measurements/moe_megakernel.jsonl` (same shapes, L = 4, timed as one graph node; per-layer = launch/4).

Results: see the last two columns of the range table above and the appendix. It is at parity for int8 n = 1 and 1.2–2× slower otherwise.
Knobs tried at E=512/f=640/d=2560/k=10 int4 n=1 (graph µs/layer): first cut 100 → K-loop unrolled 89 → bigger tasks
(32-row gate_up, 128-row down; 800 instead of 1,460 tasks/layer) **59.6** vs graph 49.9. The following did not help:
L2 prefetch of the routed slabs (own: 67, own + next task: 79–82; next-task prefetch over-subscribes the 6 MB L2), 8 warps,
more than 84–168 CTAs (n = 3 hits 1 CTA/SM at 227–255 regs, so 252+ CTAs cannot launch cooperatively), and skipping the top-k wait (±2 µs).

In-kernel trace (globaltimer, 84 CTAs, int4 n=1, E=512 f=640 d=2560 k=10, 32-row gate_up / 128-row down tasks), one layer ≈ 60 µs:
router phase 0–8 µs (128 tasks, 4.3 µs each, ≈ 5 GB/s per CTA) → top-k ready at 12.3 µs (4 µs wait + 3 µs compute in one CTA) →
routed gate_up 12–45 µs (200 tasks, 10.3 µs each = 82 KB per task, 8 GB/s per CTA, ~500 GB/s aggregate) → down 32–55 µs → combine 50–57 µs.
The limit is memory-level parallelism per CTA: one task's loads in flight × 1–2 CTAs/SM. The graph path instead runs thousands of 1–2-warp CTAs.
To beat the graph, a persistent design needs a deep cp.async ring that streams across task boundaries. It also needs the router and top-k off the critical path:
for example the router computed by all CTAs, or speculative expert prefetch from the previous token's routing.

## 4. End-to-end anchor: llama.cpp, Qwen3.6-35B-A3B Q4_K_M

Model: `ggml-org/Qwen3.6-35B-A3B-GGUF` / `Qwen3.6-35B-A3B-Q4_K_M.gguf` (20.42 GB; arch `qwen35moe`: 40 layers = 30 GDN + 10 full-attention
with 2 KV heads × 256, d = 2048, 256 experts × f = 512, top-8 + 1 shared expert of f = 512). The file uses Q4_K experts, Q8_0
attention/GDN/shared-expert projections, an fp32 router and a Q6_K lm_head. llama.cpp b11970 (5220213), `-ngl 99 -fa on`, f16 KV, defaults
`-b 2048 -ub 512`. SM 1860 MHz locked, mem 10251–10501 MHz, power ≤ 338 W. The GGUF was deleted after measuring.

| test | tok/s (mean ± sd, 5 reps; 128k: 2 reps) | bytes/token | effective BW | % of 951.5 GB/s | BW floor tok/s |
|---|---:|---:|---:|---:|---:|
| pp512 | 4,502 ± 55 | — | — | — | — |
| tg128 @ d=0 | **158.5 ± 0.2** | 2.696 GB | 427 GB/s | 45% | 353 |
| tg128 @ d=4096 | **155.3 ± 0.7** | 2.780 GB | 432 GB/s | 45% | 342 |
| tg128 @ d=32768 | **140.9 ± 0.3** | 3.368 GB | 475 GB/s | 50% | 283 |
| tg128 @ d=131072 | **105.6 ± 0.7** | 5.381 GB | 568 GB/s | 60% | 177 |

Bytes/token = W + S + KV·(d + 64):
- W = 2,569.3 MB of weights, from the GGUF tensor sizes: routed experts × 8/256 = 566.2, shared experts 134.0, router 83.9 (fp32),
  attention + GDN projections 1,367.3 (Q8_0), lm_head 417.2, norms 0.7; one embedding row ≈ 0.
- S = GDN fp32 state read + write = 2 × 30 × 32 × 128 × 128 × 4 B = 125.8 MB.
- KV = 10 × 2 × 2 × 256 × 2 B = 20 KiB/token.

**Reading:** llama.cpp spends 6.3 ms per token at d = 0, against a 2.83 ms bandwidth floor.
For this model the routed experts are only 22% of the bytes. The FFN-MoE part at our measured speed (int4 graph path, 30.0 µs × 40 layers = 1.20 ms;
llama.cpp reads 19.6 MB/layer of MoE weights there vs our 16.1 MB int4-everything) would leave ~5 ms in llama.cpp's other ops.
So most of llama.cpp's gap is outside the expert GEMVs (Q8 projections, GDN, launch count).
Q3_K_M (bartowski, 17.12 GB) was **not downloaded**: with the Q4_K_M it would total 37.5 GB, more than the 25 GB budget.

## 5. Files and exact commands

New files: `oops/kernels/moe_gemv.py`, `oops/megakernel/moe_persistent.py`, `tests/test_moe_gemv.py`,
`tests/test_moe_megakernel.py`, `scripts/bench_moe.py`, `scripts/bench_moe_megakernel.py`, `third_party/user_profiling/` (patched copy +
`profiling/run_quick_nosudo.sh`, `profiling/run_fixups.sh`). Data: `data/measurements/moe_decode.{jsonl,log}`,
`data/measurements/moe_megakernel.{jsonl,log}`, `data/baselines/raw/qwen36_35b_a3b_q4km_{pp,tg,tg128k}.jsonl` (+ `.err`, `qwen36_q4km_nvml.csv`).

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1          # GPU 1 only; clocks locked by the user (1860 MHz)
# 1. user suite (copy, patched; no sudo)
cp -a docs/user_research/oops_profiling/. third_party/user_profiling/
cd third_party/user_profiling/profiling
flock /u/proj/oops/data/locks/gpu1.lock ./run_quick_nosudo.sh  > run_quick.log  2>&1
flock /u/proj/oops/data/locks/gpu1.lock ./run_fixups.sh        > run_fixups.log 2>&1
NVML_IDX=1 flock /u/proj/oops/data/locks/gpu1.lock taskset -c 2 /u/proj/oops/.venv/bin/python micro_ops.py --only attn,deltanet --quick
cd /u/proj/oops
# 2. MoE primitives (each script takes the GPU lock itself)
.venv/bin/python -m pytest -q tests/test_moe_gemv.py tests/test_moe_megakernel.py
.venv/bin/python scripts/bench_moe.py --corr 0,1                 # -> data/measurements/moe_decode.jsonl
.venv/bin/python scripts/bench_moe_megakernel.py --corr 0,1      # -> data/measurements/moe_megakernel.jsonl
# 3. llama.cpp anchor
.venv/bin/python -c "from huggingface_hub import hf_hub_download as h; h('ggml-org/Qwen3.6-35B-A3B-GGUF','Qwen3.6-35B-A3B-Q4_K_M.gguf',local_dir='models/gguf_dl_q36')"
B=third_party/llama.cpp/build/bin/llama-bench; M=models/gguf_dl_q36/Qwen3.6-35B-A3B-Q4_K_M.gguf
flock data/locks/gpu1.lock $B -m $M -p 512 -n 0 -d 0                -ngl 99 -fa on -r 5 -o jsonl --delay 2
flock data/locks/gpu1.lock $B -m $M -p 0 -n 128 -d 0,4096,32768     -ngl 99 -fa on -r 5 -o jsonl --delay 2
flock data/locks/gpu1.lock $B -m $M -p 0 -n 128 -d 131072           -ngl 99 -fa on -r 2 -o jsonl --delay 2
rm -rf models/gguf_dl_q36
```

## Appendix: all MoE rows (graph path; megakernel in the last two columns)

Router/topk/gate_up/down/combine are isolated times, each alone in a graph of 4 calls, including the graph-node gap. They overlap in
the full step, so they sum to more than the layer time. "experts %SOL" = (gate_up + down bytes) / 930 GB/s / (gate_up + down time).

| E | f | d | k | fmt | n | routing | union | MB/layer | SOL µs | graph µs | graph %SOL | GB/s | router | topk | gate_up | down | combine | experts %SOL | megakernel µs | mk %SOL |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 2048 | 8 | int4 | 1 | - | 8.0 | 16.1 | 17.3 | **30.0** | 58% | 537 | 4.1 | 3.8 | 13.6 | 8.4 | 2.8 | 73% | 37.6 | 46% |
| 256 | 512 | 2048 | 8 | int4 | 3 | indep | 22.5 | 40.3 | 43.4 | **70.5** | 61% | 572 | 4.9 | 4.4 | 35.6 | 21.0 | 6.7 | 75% | 126.2 | 36% |
| 256 | 512 | 2048 | 8 | int4 | 3 | corr | 8.2 | 16.5 | 17.7 | **39.4** | 45% | 419 | 6.7 | 6.7 | 17.4 | 11.0 | 5.4 | 58% | 69.4 | 25% |
| 256 | 512 | 2048 | 8 | int8 | 1 | - | 8.0 | 29.4 | 31.6 | **48.1** | 66% | 611 | 4.1 | 3.8 | 23.7 | 13.8 | 3.1 | 81% | 47.1 | 67% |
| 256 | 512 | 2048 | 8 | int8 | 3 | indep | 22.5 | 75.1 | 80.8 | **100.6** | 80% | 747 | 6.7 | 6.7 | 57.6 | 31.7 | 6.7 | 89% | 139.0 | 62% |
| 256 | 512 | 2048 | 8 | int8 | 3 | corr | 8.2 | 30.2 | 32.5 | **54.3** | 60% | 557 | 6.7 | 6.7 | 27.9 | 15.4 | 6.4 | 72% | 77.8 | 43% |
| 256 | 512 | 2048 | 10 | int4 | 1 | - | 10.0 | 19.4 | 20.9 | **36.1** | 58% | 538 | 6.7 | 6.5 | 16.9 | 9.5 | 3.1 | 75% | 41.7 | 50% |
| 256 | 512 | 2048 | 10 | int4 | 3 | indep | 28.2 | 49.9 | 53.7 | **82.7** | 65% | 604 | 6.7 | 6.7 | 42.5 | 24.8 | 6.9 | 78% | 155.4 | 36% |
| 256 | 512 | 2048 | 10 | int4 | 3 | corr | 11.5 | 21.9 | 23.6 | **49.5** | 48% | 443 | 5.9 | 6.7 | 20.5 | 13.3 | 6.7 | 66% | 82.6 | 27% |
| 256 | 512 | 2048 | 10 | int8 | 1 | - | 10.0 | 35.7 | 38.4 | **51.2** | 75% | 698 | 6.7 | 6.7 | 27.4 | 15.4 | 3.1 | 87% | 51.7 | 74% |
| 256 | 512 | 2048 | 10 | int8 | 3 | indep | 28.2 | 93.2 | 100.3 | **120.2** | 83% | 776 | 6.7 | 6.7 | 69.9 | 37.9 | 6.7 | 92% | 164.9 | 63% |
| 256 | 512 | 2048 | 10 | int8 | 3 | corr | 10.2 | 36.5 | 39.3 | **62.7** | 63% | 582 | 6.7 | 6.9 | 35.1 | 17.7 | 6.7 | 72% | 93.4 | 47% |
| 256 | 512 | 2560 | 8 | int4 | 1 | - | 8.0 | 20.1 | 21.6 | **34.6** | 63% | 582 | 4.4 | 3.8 | 16.4 | 9.7 | 3.1 | 77% | 42.0 | 52% |
| 256 | 512 | 2560 | 8 | int4 | 3 | indep | 22.5 | 50.4 | 54.2 | **79.9** | 68% | 631 | 6.7 | 6.7 | 43.1 | 24.6 | 6.7 | 78% | 139.9 | 40% |
| 256 | 512 | 2560 | 8 | int4 | 3 | corr | 9.8 | 23.8 | 25.6 | **49.2** | 52% | 484 | 6.7 | 6.7 | 23.0 | 14.6 | 6.7 | 64% | 80.3 | 29% |
| 256 | 512 | 2560 | 8 | int8 | 1 | - | 8.0 | 36.8 | 39.5 | **55.8** | 71% | 659 | 6.9 | 3.8 | 30.7 | 16.5 | 3.1 | 81% | 54.8 | 72% |
| 256 | 512 | 2560 | 8 | int8 | 3 | indep | 22.5 | 93.9 | 101.0 | **120.3** | 84% | 780 | 6.7 | 6.9 | 69.9 | 37.9 | 6.7 | 92% | 155.1 | 67% |
| 256 | 512 | 2560 | 8 | int8 | 3 | corr | 10.0 | 44.6 | 48.0 | **68.4** | 70% | 653 | 6.7 | 4.4 | 35.8 | 19.7 | 6.7 | 84% | 87.0 | 50% |
| 256 | 512 | 2560 | 10 | int4 | 1 | - | 10.0 | 24.3 | 26.1 | **42.2** | 62% | 575 | 6.9 | 4.1 | 21.6 | 11.3 | 3.1 | 75% | 52.5 | 50% |
| 256 | 512 | 2560 | 10 | int4 | 3 | indep | 28.0 | 61.9 | 66.5 | **93.2** | 71% | 664 | 6.7 | 6.7 | 51.2 | 29.2 | 6.7 | 81% | 164.9 | 42% |
| 256 | 512 | 2560 | 10 | int4 | 3 | corr | 11.2 | 26.9 | 28.9 | **55.8** | 52% | 482 | 6.7 | 6.8 | 25.1 | 15.1 | 6.7 | 68% | 95.0 | 30% |
| 256 | 512 | 2560 | 10 | int8 | 1 | - | 10.0 | 44.6 | 48.0 | **60.2** | 80% | 742 | 4.4 | 4.1 | 33.3 | 18.2 | 3.1 | 91% | 62.0 | 77% |
| 256 | 512 | 2560 | 10 | int8 | 3 | indep | 28.0 | 115.6 | 124.2 | **143.4** | 87% | 806 | 6.7 | 6.7 | 85.0 | 45.8 | 6.7 | 94% | 185.3 | 69% |
| 256 | 512 | 2560 | 10 | int8 | 3 | corr | 11.8 | 51.5 | 55.4 | **79.9** | 69% | 645 | 6.7 | 6.7 | 40.2 | 21.9 | 6.4 | 87% | 106.2 | 50% |
| 256 | 640 | 2048 | 8 | int4 | 1 | - | 8.0 | 19.8 | 21.3 | **36.6** | 58% | 542 | 6.9 | 3.8 | 18.2 | 9.7 | 3.1 | 72% | 42.8 | 50% |
| 256 | 640 | 2048 | 8 | int4 | 3 | indep | 22.2 | 49.6 | 53.4 | **84.0** | 64% | 591 | 6.7 | 6.9 | 42.8 | 25.3 | 6.7 | 77% | 153.5 | 37% |
| 256 | 640 | 2048 | 8 | int4 | 3 | corr | 8.2 | 20.4 | 21.9 | **44.8** | 49% | 455 | 6.7 | 4.4 | 20.5 | 13.1 | 6.7 | 62% | 78.3 | 28% |
| 256 | 640 | 2048 | 8 | int8 | 1 | - | 8.0 | 36.5 | 39.2 | **52.2** | 75% | 699 | 6.5 | 3.8 | 27.6 | 16.4 | 2.8 | 87% | 52.2 | 75% |
| 256 | 640 | 2048 | 8 | int8 | 3 | indep | 22.5 | 93.6 | 100.7 | **120.3** | 84% | 778 | 6.7 | 6.7 | 70.4 | 38.7 | 6.7 | 91% | 165.1 | 65% |
| 256 | 640 | 2048 | 8 | int8 | 3 | corr | 9.0 | 40.4 | 43.5 | **66.0** | 66% | 612 | 6.7 | 6.7 | 34.6 | 18.2 | 6.4 | 80% | 86.3 | 47% |
| 256 | 640 | 2048 | 10 | int4 | 1 | - | 10.0 | 24.0 | 25.8 | **40.7** | 63% | 590 | 6.9 | 6.7 | 20.5 | 11.3 | 3.1 | 78% | 50.4 | 51% |
| 256 | 640 | 2048 | 10 | int4 | 3 | indep | 27.8 | 61.1 | 65.7 | **95.2** | 69% | 642 | 6.7 | 6.7 | 51.5 | 30.0 | 6.7 | 79% | 185.0 | 38% |
| 256 | 640 | 2048 | 10 | int4 | 3 | corr | 10.8 | 25.6 | 27.5 | **56.3** | 49% | 454 | 6.7 | 6.7 | 24.1 | 15.9 | 6.7 | 66% | 96.8 | 29% |
| 256 | 640 | 2048 | 10 | int8 | 1 | - | 10.0 | 44.4 | 47.7 | **60.2** | 79% | 738 | 6.7 | 6.7 | 33.0 | 18.4 | 2.8 | 91% | 60.2 | 79% |
| 256 | 640 | 2048 | 10 | int8 | 3 | indep | 28.0 | 115.3 | 124.0 | **143.6** | 86% | 803 | 6.7 | 6.7 | 85.8 | 46.6 | 6.9 | 93% | 201.2 | 65% |
| 256 | 640 | 2048 | 10 | int8 | 3 | corr | 10.8 | 47.3 | 50.9 | **75.5** | 67% | 627 | 6.7 | 6.7 | 42.8 | 21.0 | 6.7 | 78% | 102.7 | 49% |
| 256 | 640 | 2560 | 8 | int4 | 1 | - | 8.0 | 24.8 | 26.7 | **40.7** | 66% | 610 | 6.7 | 6.3 | 21.0 | 11.5 | 3.1 | 78% | 48.1 | 55% |
| 256 | 640 | 2560 | 8 | int4 | 3 | indep | 23.0 | 64.0 | 68.8 | **95.5** | 72% | 670 | 6.7 | 6.7 | 51.7 | 29.4 | 6.7 | 83% | 161.8 | 43% |
| 256 | 640 | 2560 | 8 | int4 | 3 | corr | 9.2 | 28.1 | 30.2 | **56.6** | 53% | 496 | 6.7 | 6.7 | 27.1 | 17.2 | 6.5 | 65% | 90.1 | 32% |
| 256 | 640 | 2560 | 8 | int8 | 1 | - | 8.0 | 45.6 | 49.1 | **64.8** | 76% | 704 | 6.7 | 3.8 | 36.6 | 20.0 | 3.1 | 84% | 63.5 | 77% |
| 256 | 640 | 2560 | 8 | int8 | 3 | indep | 22.5 | 117.0 | 125.8 | **144.9** | 87% | 807 | 6.5 | 6.7 | 85.6 | 46.3 | 6.7 | 94% | 181.1 | 71% |
| 256 | 640 | 2560 | 8 | int8 | 3 | corr | 9.5 | 53.0 | 57.0 | **78.3** | 73% | 677 | 6.7 | 6.7 | 43.8 | 23.8 | 6.4 | 82% | 104.2 | 52% |
| 256 | 640 | 2560 | 10 | int4 | 1 | - | 10.0 | 30.0 | 32.3 | **48.1** | 67% | 624 | 6.9 | 6.4 | 25.3 | 14.1 | 3.1 | 78% | 56.6 | 57% |
| 256 | 640 | 2560 | 10 | int4 | 3 | indep | 28.5 | 78.3 | 84.2 | **112.1** | 75% | 699 | 4.6 | 6.7 | 62.5 | 35.2 | 6.7 | 85% | 194.6 | 44% |
| 256 | 640 | 2560 | 10 | int4 | 3 | corr | 10.8 | 32.0 | 34.4 | **60.9** | 56% | 525 | 6.7 | 6.1 | 29.7 | 17.9 | 6.7 | 69% | 106.5 | 34% |
| 256 | 640 | 2560 | 10 | int8 | 1 | - | 10.0 | 55.5 | 59.6 | **71.4** | 83% | 777 | 6.7 | 4.1 | 40.7 | 22.0 | 3.1 | 93% | 71.7 | 83% |
| 256 | 640 | 2560 | 10 | int8 | 3 | indep | 28.2 | 145.3 | 156.2 | **175.4** | 89% | 829 | 6.7 | 6.7 | 105.0 | 56.6 | 6.9 | 96% | 215.9 | 74% |
| 256 | 640 | 2560 | 10 | int8 | 3 | corr | 10.8 | 59.2 | 63.6 | **88.3** | 72% | 670 | 6.7 | 6.7 | 50.4 | 26.4 | 6.7 | 81% | 115.7 | 57% |
| 512 | 512 | 2048 | 8 | int4 | 1 | - | 8.0 | 17.1 | 18.4 | **32.5** | 57% | 527 | 5.6 | 4.2 | 13.6 | 8.4 | 3.1 | 73% | 41.2 | 45% |
| 512 | 512 | 2048 | 8 | int4 | 3 | indep | 23.0 | 42.2 | 45.4 | **74.8** | 61% | 565 | 6.1 | 7.7 | 35.8 | 21.4 | 6.7 | 75% | 133.4 | 35% |
| 512 | 512 | 2048 | 8 | int4 | 3 | corr | 9.2 | 19.2 | 20.7 | **45.1** | 46% | 427 | 6.1 | 7.7 | 18.4 | 11.8 | 6.7 | 61% | 82.9 | 26% |
| 512 | 512 | 2048 | 8 | int8 | 1 | - | 8.0 | 30.5 | 32.8 | **49.4** | 66% | 617 | 5.6 | 6.9 | 25.3 | 14.3 | 3.1 | 77% | 50.4 | 65% |
| 512 | 512 | 2048 | 8 | int8 | 3 | indep | 23.0 | 77.7 | 83.6 | **105.5** | 79% | 737 | 5.9 | 7.7 | 58.1 | 32.0 | 6.7 | 90% | 145.7 | 60% |
| 512 | 512 | 2048 | 8 | int8 | 3 | corr | 9.2 | 34.4 | 37.0 | **60.4** | 61% | 569 | 5.9 | 7.7 | 29.2 | 16.1 | 6.7 | 77% | 84.2 | 43% |
| 512 | 512 | 2048 | 10 | int4 | 1 | - | 10.0 | 20.5 | 22.0 | **37.9** | 58% | 541 | 5.9 | 6.9 | 17.9 | 10.0 | 3.1 | 71% | 44.8 | 49% |
| 512 | 512 | 2048 | 10 | int4 | 3 | indep | 29.0 | 52.2 | 56.2 | **84.5** | 66% | 618 | 5.9 | 7.9 | 43.0 | 24.8 | 6.7 | 79% | 165.8 | 35% |
| 512 | 512 | 2048 | 10 | int4 | 3 | corr | 11.5 | 23.0 | 24.7 | **50.4** | 49% | 456 | 5.9 | 7.9 | 21.5 | 13.6 | 6.7 | 64% | 96.3 | 26% |
| 512 | 512 | 2048 | 10 | int8 | 1 | - | 10.0 | 36.8 | 39.5 | **52.6** | 75% | 699 | 5.4 | 6.7 | 27.4 | 15.6 | 2.9 | 87% | 55.3 | 71% |
| 512 | 512 | 2048 | 10 | int8 | 3 | indep | 28.5 | 95.1 | 102.2 | **124.4** | 82% | 764 | 6.1 | 7.9 | 70.7 | 38.4 | 6.7 | 92% | 172.5 | 62% |
| 512 | 512 | 2048 | 10 | int8 | 3 | corr | 11.5 | 41.5 | 44.6 | **71.7** | 62% | 579 | 6.1 | 7.9 | 35.6 | 18.7 | 5.4 | 78% | 102.1 | 45% |
| 512 | 512 | 2560 | 8 | int4 | 1 | - | 8.0 | 21.4 | 23.0 | **36.4** | 63% | 589 | 6.1 | 6.7 | 16.4 | 9.7 | 2.8 | 77% | 47.2 | 49% |
| 512 | 512 | 2560 | 8 | int4 | 3 | indep | 23.8 | 54.3 | 58.4 | **86.3** | 68% | 630 | 6.7 | 7.7 | 44.5 | 25.6 | 5.6 | 79% | 153.9 | 38% |
| 512 | 512 | 2560 | 8 | int4 | 3 | corr | 9.2 | 24.0 | 25.8 | **51.5** | 50% | 467 | 6.7 | 7.7 | 22.3 | 14.1 | 6.4 | 63% | 93.4 | 28% |
| 512 | 512 | 2560 | 8 | int8 | 1 | - | 8.0 | 38.1 | 40.9 | **57.6** | 71% | 661 | 6.4 | 6.9 | 30.7 | 16.4 | 3.1 | 81% | 60.7 | 67% |
| 512 | 512 | 2560 | 8 | int8 | 3 | indep | 23.8 | 100.1 | 107.7 | **136.7** | 79% | 732 | 6.7 | 7.7 | 73.2 | 39.7 | 6.7 | 93% | 165.6 | 65% |
| 512 | 512 | 2560 | 8 | int8 | 3 | corr | 9.2 | 43.0 | 46.2 | **69.4** | 67% | 620 | 6.7 | 7.7 | 34.8 | 19.2 | 6.4 | 80% | 97.8 | 47% |
| 512 | 512 | 2560 | 10 | int4 | 1 | - | 10.0 | 25.6 | 27.5 | **44.0** | 63% | 581 | 6.4 | 6.9 | 21.8 | 11.8 | 3.1 | 74% | 56.6 | 49% |
| 512 | 512 | 2560 | 10 | int4 | 3 | indep | 29.8 | 66.9 | 71.9 | **101.1** | 71% | 661 | 6.7 | 7.9 | 53.2 | 30.2 | 6.9 | 83% | 179.7 | 40% |
| 512 | 512 | 2560 | 10 | int4 | 3 | corr | 11.0 | 27.7 | 29.8 | **56.1** | 53% | 494 | 6.7 | 7.9 | 25.9 | 15.9 | 6.7 | 65% | 112.4 | 28% |
| 512 | 512 | 2560 | 10 | int8 | 1 | - | 10.0 | 46.0 | 49.4 | **62.0** | 80% | 742 | 6.1 | 6.7 | 33.3 | 18.2 | 3.1 | 91% | 66.9 | 74% |
| 512 | 512 | 2560 | 10 | int8 | 3 | indep | 29.8 | 123.8 | 133.1 | **153.6** | 87% | 806 | 6.7 | 7.9 | 88.3 | 47.6 | 6.9 | 96% | 194.0 | 68% |
| 512 | 512 | 2560 | 10 | int8 | 3 | corr | 11.2 | 50.9 | 54.7 | **81.2** | 67% | 627 | 6.7 | 7.9 | 41.7 | 22.5 | 6.7 | 81% | 119.0 | 50% |
| 512 | 640 | 2048 | 8 | int4 | 1 | - | 8.0 | 20.9 | 22.5 | **38.1** | 59% | 548 | 5.9 | 4.4 | 18.3 | 10.2 | 3.1 | 71% | 46.1 | 49% |
| 512 | 640 | 2048 | 8 | int4 | 3 | indep | 23.0 | 52.2 | 56.2 | **87.4** | 64% | 597 | 6.4 | 7.7 | 43.3 | 25.6 | 6.7 | 78% | 162.6 | 36% |
| 512 | 640 | 2048 | 8 | int4 | 3 | corr | 9.2 | 23.5 | 25.3 | **50.4** | 50% | 466 | 6.4 | 7.7 | 21.8 | 13.6 | 6.7 | 65% | 93.2 | 27% |
| 512 | 640 | 2048 | 8 | int8 | 1 | - | 8.0 | 37.5 | 40.4 | **53.5** | 75% | 702 | 5.4 | 6.7 | 27.6 | 16.1 | 2.8 | 87% | 56.3 | 72% |
| 512 | 640 | 2048 | 8 | int8 | 3 | indep | 23.0 | 96.6 | 103.9 | **127.6** | 81% | 757 | 5.9 | 7.7 | 71.2 | 38.9 | 6.7 | 92% | 171.4 | 63% |
| 512 | 640 | 2048 | 8 | int8 | 3 | corr | 9.0 | 41.5 | 44.6 | **69.1** | 65% | 600 | 5.9 | 7.7 | 36.1 | 19.2 | 6.7 | 77% | 101.8 | 46% |
| 512 | 640 | 2048 | 10 | int4 | 1 | - | 10.0 | 25.1 | 27.0 | **42.2** | 64% | 594 | 5.9 | 6.8 | 20.5 | 11.8 | 3.1 | 77% | 53.5 | 50% |
| 512 | 640 | 2048 | 10 | int4 | 3 | indep | 29.0 | 64.8 | 69.6 | **99.1** | 70% | 654 | 6.1 | 7.9 | 52.2 | 30.2 | 6.9 | 82% | 194.8 | 37% |
| 512 | 640 | 2048 | 10 | int4 | 3 | corr | 11.2 | 27.7 | 29.8 | **58.4** | 51% | 474 | 5.9 | 7.9 | 25.3 | 16.4 | 6.4 | 66% | 112.1 | 29% |
| 512 | 640 | 2048 | 10 | int8 | 1 | - | 10.0 | 45.4 | 48.8 | **61.4** | 79% | 739 | 5.4 | 6.7 | 33.3 | 18.4 | 3.1 | 90% | 64.1 | 76% |
| 512 | 640 | 2048 | 10 | int8 | 3 | indep | 28.8 | 119.3 | 128.3 | **150.7** | 85% | 792 | 6.1 | 7.9 | 87.3 | 47.1 | 5.6 | 94% | 206.8 | 65% |
| 512 | 640 | 2048 | 10 | int8 | 3 | corr | 11.5 | 51.3 | 55.2 | **81.9** | 67% | 627 | 6.1 | 7.9 | 44.0 | 22.3 | 6.7 | 80% | 111.9 | 47% |
| 512 | 640 | 2560 | 8 | int4 | 1 | - | 8.0 | 26.1 | 28.1 | **42.5** | 66% | 615 | 6.1 | 4.4 | 21.0 | 11.5 | 2.8 | 78% | 53.0 | 53% |
| 512 | 640 | 2560 | 8 | int4 | 3 | indep | 23.5 | 66.6 | 71.6 | **100.4** | 71% | 664 | 6.7 | 7.7 | 54.0 | 30.7 | 6.7 | 81% | 177.9 | 41% |
| 512 | 640 | 2560 | 8 | int4 | 3 | corr | 9.2 | 29.4 | 31.6 | **58.6** | 54% | 501 | 6.7 | 7.7 | 26.6 | 17.2 | 6.5 | 66% | 107.8 | 30% |
| 512 | 640 | 2560 | 8 | int8 | 1 | - | 8.0 | 46.9 | 50.5 | **66.8** | 76% | 702 | 6.4 | 4.1 | 36.6 | 20.0 | 3.1 | 84% | 70.1 | 72% |
| 512 | 640 | 2560 | 8 | int8 | 3 | indep | 23.8 | 124.5 | 133.8 | **164.6** | 81% | 756 | 6.7 | 7.4 | 90.4 | 48.6 | 6.7 | 94% | 194.0 | 69% |
| 512 | 640 | 2560 | 8 | int8 | 3 | corr | 9.5 | 54.3 | 58.4 | **82.9** | 70% | 655 | 6.7 | 7.7 | 43.3 | 23.0 | 6.7 | 84% | 118.4 | 50% |
| 512 | 640 | 2560 | 10 | int4 | 1 | - | 10.0 | 31.3 | 33.7 | **49.9** | 68% | 628 | 6.4 | 6.9 | 25.3 | 14.1 | 3.1 | 78% | 61.4 | 55% |
| 512 | 640 | 2560 | 10 | int4 | 3 | indep | 29.5 | 82.3 | 88.5 | **122.4** | 72% | 672 | 6.7 | 7.9 | 65.5 | 36.9 | 6.7 | 84% | 211.7 | 42% |
| 512 | 640 | 2560 | 10 | int4 | 3 | corr | 10.8 | 33.3 | 35.8 | **64.5** | 56% | 516 | 6.7 | 7.9 | 30.5 | 18.6 | 6.4 | 67% | 121.6 | 32% |
| 512 | 640 | 2560 | 10 | int8 | 1 | - | 10.0 | 56.8 | 61.0 | **73.5** | 83% | 773 | 6.1 | 6.9 | 40.4 | 22.0 | 3.1 | 93% | 77.8 | 78% |
| 512 | 640 | 2560 | 10 | int8 | 3 | indep | 29.2 | 151.5 | 162.9 | **184.1** | 89% | 823 | 6.5 | 7.9 | 110.1 | 58.9 | 6.7 | 95% | 233.2 | 71% |
| 512 | 640 | 2560 | 10 | int8 | 3 | corr | 11.2 | 62.9 | 67.7 | **94.5** | 72% | 666 | 6.7 | 7.9 | 51.5 | 27.1 | 6.7 | 83% | 129.3 | 54% |
