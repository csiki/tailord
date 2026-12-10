# 01 — GPU Runtime Modeling for Tailord (target: RTX 3090 Ti, GA102, sm_86)

*Research note, 2026-10-28. Scope: what the 3090 Ti actually is, which performance-modeling approaches exist and how accurate/fast they are, how to model sequences/graphs/megakernels, how to measure, and a concrete proposed design for the Tailord cost model.*

Conventions: "peak" = datasheet/whitepaper arithmetic at boost clock; "achievable" = what microbenchmarks/good kernels reach. Where a number is my derivation or an estimate not directly found in a source, it is marked **(derived)** or **(estimate — measure)**. Anything marked "measure" should be the first thing our microbenchmark suite pins down.

---

## 0. TL;DR

1. **The 3090 Ti is a GeForce GA102 with the full 84 SMs at ~1.86 GHz boost, 6 MB L2 and 1008 GB/s GDDR6X.** Its two most model-relevant quirks: (a) tensor-core FP16/BF16 **with FP32 accumulate runs at half rate** (80 TFLOPS dense) versus FP16 accumulate (160 TFLOPS dense) — confirmed both in NVIDIA's GA102 whitepaper and by microbenchmarks on a sibling GA10x part; (b) the compute:bandwidth ridge is high (~79 FLOP/B at FP32-acc, ~159 at FP16-acc) while L2 is small (6 MB), so batch-1 decode is purely bandwidth+overhead bound and small-batch prefill sits right on the ridge.
2. **No single published model is validated on sm_86 GeForce for LLM kernels.** The best accuracy for GEMM/attention/decode kernels in 2025–2026 comes from *hybrid* models: **roofline/tile-level analytical structure × a learned efficiency factor**, calibrated on the target GPU (KernelSight-LM Tier B: ~3.8% mean per-kernel MAPE; NeuSight: ~9% cross-GPU; GPU-Tile-Sim tile-graph simulation: 1.2–8.7% MAPE on A100/H100). Pure analytical (roofline) is off by 2x+ for small/irregular kernels; pure learned models extrapolate badly; cycle-level simulators (Accel-Sim) are ~14–15% MAPE and 10^4–10^6x too slow for search.
3. **Because Tailord generates both the architecture and its kernels, we can do better than generic predictors**: model *our own kernel templates* at tile granularity (CTA tile → waves → kernel), with a measured efficiency residual per template, a discrete-event "SM-slot" simulator for fused/persistent megakernels, and a cached/tabulated fast path for the search loop. Target: <5% per-kernel MAPE inside the calibrated region, <10% outside, <5% end-to-end tok/s.
4. **Measurement on a GeForce card needs care**: clock locking (`-lgc`) usually works on Ampere GeForce but memory-clock locking often doesn't; Nsight Compute locks clocks to *base* by default; L2 must be flushed between timed reps; and the GPU may be shared, so every measurement must be tagged with NVML clocks/power/other-process state and rejected when contaminated.

---

## 1. RTX 3090 Ti microarchitecture

### 1.1 Primary facts

From NVIDIA's GA102 whitepaper ([PDF](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)):

- Full GA102 = 7 GPCs, 42 TPCs, **84 SMs**. The 3090 Ti is the full die (the 3090 has 82 SMs). [Guru3D](https://www.guru3d.com/news-story/geforce-rtx-3090-ti-specs-include-1tbs-memory-speed.html), [AnandTech](https://www.anandtech.com/show/17334)
- SM = 4 partitions, each with **64 KB register file** (so 256 KB = 64K×32-bit regs per SM), one warp scheduler, one dispatch unit, **one 3rd-gen tensor core** (4 per SM).
- FP32: each partition has a 16-wide FP32 datapath plus a 16-wide FP32-or-INT32 datapath → **128 FP32 FMA/clk/SM** (or 64 FP32 + 64 INT32). Non-tensor FP16 (HFMA2) runs at the *same* rate as FP32 on GA10x (Table 9: 35.6 TFLOPS FP16 = FP32 on the 3090).
- **128 KB unified L1/shared per SM**, compute carveouts: 128/0, 120/8, 112/16, 96/32, 64/64, **28 KB L1 + 100 KB shared**. (Max dynamic shared memory per block on sm_86 is 99 KB; per SM 100 KB — CUDA Programming Guide compute-capability table.)
- **L2 = 6144 KB**, 512 KB per 32-bit memory controller (12 controllers, 384-bit bus).
- 3090 (Table 9) tensor peaks, dense/sparse: FP16-acc **142/284**, FP16 w/ FP32-acc **71/142**, BF16 (FP32-acc) **71/142**, TF32 **35.6/71**, INT8 **284/568**, INT4 **568/1136**. Note the explicit 2:1 ratio between FP16-accumulate and FP32-accumulate — this is the GeForce half-rate FP32-accumulate, also discussed on [NVIDIA forums](https://forums.developer.nvidia.com/t/rtx-3090-peak-performance/198049).
- Per-SM tensor rate implied: 142e12 / (82 × 1.695e9) ≈ **1024 FLOP/clk/SM** FP16-acc (512 FMA), **512 FLOP/clk/SM** FP32-acc, **2048 OP/clk/SM** INT8, **4096** INT4. (derived)

3090 Ti specifics: 10,752 CUDA cores, **boost 1860 MHz** (FE; base ~1560–1670 MHz depending on source), **21 Gbps GDDR6X** on 384-bit → **1008 GB/s**, **450 W TGP**, PCIe 4.0 x16. [Guru3D](https://www.guru3d.com/news-story/geforce-rtx-3090-ti-specs-include-1tbs-memory-speed.html), [CG Channel](https://www.cgchannel.com/?p=135122), [AnandTech](https://www.anandtech.com/show/17334) (AnandTech lists 160 TFLOPS FP16 tensor / 320 sparse, and 40 TFLOPS FP32).

**Microbenchmark confirmation of the half-rate FP32 accumulate.** Sun et al., "Dissecting Tensor Cores via Microbenchmarks" (TPDS 2023, [arXiv 2206.02874](https://arxiv.org/html/2206.02874v3), code: [sunlex0717/DissectingTensorCores](https://github.com/sunlex0717/DissectingTensorCores)) measured `mma` on an **RTX 3070 Ti** (GA104, same GA10x SM):

| `mma` m16n8k16 (3070 Ti) | completion latency | peak FMA/clk/SM | warps×ILP to reach peak |
|---|---|---|---|
| FP16 in, **FP32** acc | 33 cycles | ~253 (≈ 506 FLOP) | 8×1 (4×1 → 248) |
| FP16 in, **FP16** acc | 24 cycles | ~509 (≈ 1018 FLOP) | 4×2 or 8×1 |
| INT8 m16n8k32 | 24.3 cycles | ~1023 MAC (≈ 2046 OP) | 8×1 |

The A100, by contrast, reaches ~1004 FMA/clk/SM regardless of accumulator type. Practical guidance from the paper: ≥4 warps per SM (multiple of 4, one per tensor core), ideally 8 warps with ILP ≥ 2. Shared memory: 32 banks × 4 B = 128 B/clk/SM; `ld.shared` latency ~23 cycles conflict-free, +~2 cycles per conflict way; `ldmatrix.x4` ~29 cycles, ~127 B/clk/SM (measured on A100; GA10x SM is expected to be the same — measure).

### 1.2 Table — RTX 3090 Ti numbers (peak vs. achievable)

| Quantity | Peak / spec | Achievable / measured | Notes & source |
|---|---|---|---|
| SMs / tensor cores | 84 / 336 | — | full GA102 |
| Clock | 1860 MHz boost (FE) | Sustained under tensor load typically somewhere ~1.7–1.95 GHz depending on power/thermals **(estimate — measure)** | GeForce boost is opportunistic; all peaks below scale with actual clock |
| FP32 (CUDA cores) | 128 FMA/clk/SM → **40.0 TFLOPS** | ~50–70% in real FP32 kernels since 2nd datapath is shared with INT32 | whitepaper; ratio (derived) |
| FP16 non-tensor (HFMA2) | **40 TFLOPS** (same as FP32 on GA10x) | — | whitepaper Table 9 |
| FP16 tensor, FP16 acc | **160 TFLOPS** dense (320 sparse 2:4) | mma µbench: 99.5% of per-SM peak (3070 Ti) | whitepaper ratio; Sun et al. |
| FP16 tensor, FP32 acc | **80 TFLOPS** dense (160 sparse) | mma µbench ~99%; cuBLAS large GEMM typically ~85–90% of this **(estimate — measure)** | half rate on GeForce |
| BF16 tensor (FP32 acc only) | **80 TFLOPS** dense | as above | no BF16-accumulate path |
| TF32 tensor | **40 TFLOPS** dense | — | |
| INT8 tensor | **320 TOPS** dense (640 sparse) | mma µbench ~99.9% | 4× the FP16/FP32-acc rate |
| INT4 tensor | **640 TOPS** dense | — | `mma.m8n8k32.s4`, poorly supported in libraries |
| FP8 | **none** (Ada/Hopper+) | — | |
| Ridge point (DRAM) | FP32-acc: 79 FLOP/B; FP16-acc: 159; INT8: 317 OP/B | lower with achievable BW | (derived) |
| Registers | 64K×32b = 256 KB/SM, 21.0 MB total; ≤255 regs/thread | — | whitepaper |
| L1 / shared | 128 KB/SM; shared ≤100 KB/SM, ≤99 KB/block | smem 128 B/clk/SM ≈ 20 TB/s aggregate at 1.86 GHz | whitepaper; CUDA guide; Sun et al. |
| Occupancy limits | 1536 threads = 48 warps/SM; 16 CTAs/SM; 4 schedulers | — | CUDA guide (CC 8.6) |
| L2 | 6 MB (12 × 512 KB slices) | bandwidth not found in literature for GA102; expect roughly 2–3× DRAM **(estimate — measure)**; L2-hit latency ~140 ns | whitepaper; [Chips and Cheese](https://chipsandcheese.com/p/gpu-memory-latencys-impact-and-updated-test) (Ampere L2 ≈ 15 ns closer than RDNA2 Infinity Cache's ~156 ns) |
| DRAM | **1008 GB/s** (21 Gbps × 384 b) | well-written stream/copy kernels: 80–95% ([NVIDIA forum](https://forums.developer.nvidia.com/t/gpu-bandwidth/289510)) → ~850–930 GB/s **(measure)**; llama.cpp Q4 decode on 3090 ≈ 64% of peak (derived from [bestllmfor](https://bestllmfor.com/guide/llm-rtx-3090/)) | the decode-speed ceiling |
| DRAM latency | — | ~400–500 ns-class pointer chase (C&C measured Ampere VRAM ≈ RDNA2's) **(measure)** | [Chips and Cheese](https://old.chipsandcheese.com/2021/04/16/measuring-gpu-memory-latency/) |
| `mma` latency | — | 24 cyc (FP16 acc), 33 cyc (FP32 acc) | Sun et al. |
| PCIe | 4.0 x16: 31.5 GB/s/dir | ~24–26 GB/s pinned H2D **(estimate — measure)** | irrelevant if weights resident |
| Power | 450 W TGP | tensor-dense GEMMs hit power limit → clock drops; must be modeled or clocks locked | |
| Kernel launch | — | graph replay: ~2.5 µs + ~1 ns/node CPU on Ampere; device-side inter-kernel gap reduced up to 60 ns/node for straight-line graphs; eager launch ≈ 3–10 µs effective | [NVIDIA blog](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements), [CUDA Graphs blog](https://developer.nvidia.com/blog/cuda-graphs) |

### 1.3 Features present / absent on sm_86 (what kernels can use)

- **Present:** `mma.sync` (m16n8k16 FP16/BF16, m16n8k8 TF32, m16n8k32 INT8, m8n8k32 / m16n8k64 INT4, sparse `mma.sp`), `ldmatrix` (x1/x2/x4, `.trans`), **`cp.async`** (LDGSTS, 4/8/16 B, `.cg` bypasses L1 for 16 B) with commit/wait groups, `mbarrier`-based async barriers, L2 access-policy windows (persistence; CC ≥ 8.0, works on 8.6 — [CUDA guide L2 control](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)), L2 prefetch hints / eviction priority on loads, `__reduce_*_sync`, cooperative groups grid sync.
- **Absent (Hopper/Blackwell only):** TMA (`cp.async.bulk.tensor`), `wgmma`, thread-block clusters / distributed shared memory, FP8, TMEM/`tcgen05`. Consequence: on sm_86 the producer/consumer pipeline is built from `cp.async` multi-stage buffers + `ldmatrix` + `mma.sync`, and **operand delivery (address generation, ldmatrix issue, register pressure) is part of the critical path** — unlike Hopper where TMA/wgmma offload it. Tile-level models must therefore count *issue slots* too, not only FLOPs and bytes.
- **L2 persistence on a 6 MB L2 is of limited value** (forum report: same hit rate with a 1 MB window on a 3090; [thread](https://forums.developer.nvidia.com/t/wanted-to-know-about-setting-aside-l2-cache-memory/289936)). Useful for KV-cache/activation pinning in small megakernels; not a big lever. Persisting lines outlive the kernel and reduce L2 for others — model as reduced effective L2.

### 1.4 Implications for Tailord architecture design (worth flagging now)

- **FP16-accumulate GEMMs are 2× faster than FP32-accumulate on this card** — a first-class design axis (numerics risk; maybe usable for some projections with K-splitting / periodic FP32 promotion). INT8 is another 2× on top (4× vs BF16).
- Batch-1 decode time ≈ (bytes of weights + KV read per token) / ~0.9 TB/s + per-kernel overheads. With ~100 kernels/token at ~3–5 µs each, overhead is 0.3–0.5 ms/token — comparable to streaming ~300–450 MB of weights. This is why megakernels/CUDA graphs matter: a recent study finds batch-1 decode is "memory-bound but not bandwidth-limited", with CUDA graphs giving 1.26× on H100 but only 1.03× on a slow-memory L4 ([arXiv 2605.30571](https://arxiv.org/abs/2605.30571)). The 3090 Ti sits in between.
- Shape choices matter a lot: tile quantization (dims not multiple of tile), wave quantization (CTAs not a multiple of 84×occupancy), alignment (multiples of 16 B / 128 B) ([NVIDIA Matrix Multiplication Background Guide](https://docs.nvidia.com/deeplearning/performance/pdf/Matrix-Multiplication-Background-User-Guide.pdf)); "efficient shapes" alone gave up to 39% throughput in Anthony et al. ([arXiv 2401.14489](https://arxiv.org/abs/2401.14489)). 84 SMs = 2²·3·7 — a factor of 7 in the SM count means power-of-two tile grids quantize poorly (e.g. 128 CTAs at 1 CTA/SM → 2 waves at 76% efficiency). The search should know this.

---

## 2. Performance-modeling approaches: accuracy vs. speed

### 2.1 Taxonomy

| Class | Examples | Granularity | Reported accuracy | Cost / query | Fit for Tailord |
|---|---|---|---|---|---|
| Roofline | classic, hierarchical roofline (L1/L2/DRAM ceilings) | op | Often >2× off for small/irregular kernels; naive roofline >95% error on some kernels ([arXiv 2605.04178](https://arxiv.org/abs/2605.04178)) | ns | upper bound / feature only |
| Analytical GPU models | MWP-CWP (Hong & Kim), GPUMech, microbenchmark-driven per-arch models | kernel/warp | 1.3% MAE on B200 for 21 hand-modeled kernels ([2605.04178](https://arxiv.org/abs/2605.04178)) — but requires per-kernel modeling effort | µs | good when we own the kernels |
| Tile-level analytical simulators | LLMCompass ([ISCA'24](https://arxiv.org/pdf/2312.03134)), GPU-Tile-Sim/GTSim ([MICRO'26, arXiv 2607.11262](https://arxiv.org/abs/2607.11262)), TileFlow | tile / CTA | LLMCompass ~10.4% per operator, ~4.1% LLM inference (A100/MI210/TPUv3); **GTSim 1.22–8.71% MAPE** on GEMM, attention, end-to-end (A100/H100), models overlap via a warp-level tile dependency graph | ms–s per kernel | **closest to what we need** for fusions/megakernels |
| LLM/system analytical | Calculon (SC'23), GenZ ([arXiv 2406.01698](https://arxiv.org/html/2406.01698v2), ≤5.8% geomean), Splitwise sim, ASTRA-sim, LLMServingSim 2.0 ([arXiv 2602.23036](https://www.alphaxiv.org/abs/2602.23036)) | layer/system | 1–6% on aggregate metrics; coarse per op | µs–ms | system level only; too coarse for kernel design |
| Profiling + interpolation | Vidur ([MLSys'24](https://arxiv.org/pdf/2405.05465), random forest over profiled points, <5–9%), AIConfigurator | op shape | good in-distribution, can't extrapolate to unmeasured kernels/GPUs; 436% TPOT error when execution mode mismatches (per KernelSight-LM) | µs | useful pattern: tables + interpolation |
| Learned cost models | TVM Ansor/TenSet, TLP, Habitat (wave scaling + MLP, ~11.8% cross-GPU, [ATC'21](https://www.usenix.org/conference/atc21/presentation/yu)), nn-Meter (edge), PerfSAGE (GNN), GNN kernel predictors, LLM-based (Omniwise [2506.20886](https://arxiv.org/abs/2506.20886)) | kernel/schedule | rank-accurate (for autotuning) but often 10–30% absolute error; poor OOD | µs (batched) | residual corrector only |
| Hybrid: physics bound × learned efficiency | **NeuSight** ([ASPLOS'25, arXiv 2407.13853](https://arxiv.org/abs/2407.13853): tile decomposition, ML predicts achieved utilization, bounded by roofline laws; 8.9% vs 60–140% for baselines on unseen GPUs), **KernelSight-LM** ([arXiv 2606.28565](https://arxiv.org/html/2606.28565v2): t = max(t_roof·η, t₀)), HYMELL ([2608.06723](https://arxiv.org/html/2608.06723v1), 1.9–6.3% block-level on H100, 6.7–9.4% on RTX A6000), WattGPU ([2607.02391](https://arxiv.org/abs/2607.02391)), WaveTune ([2604.10187](https://arxiv.org/abs/2604.10187): analytical wave-aware bilinear model for autotuning) | kernel/tile | **3–13% per kernel**, best in class | µs | **base design** |
| Cycle-level simulators | GPGPU-Sim / Accel-Sim ([ISCA'20](https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020)), improved core model ([arXiv 2503.20481](https://arxiv.org/abs/2503.20481): 13.98% MAPE on RTX A6000, Accel-Sim worse, up to 543% outliers); Accel-Sim 2.0 ~13–15% MAPE on A100/H100 | instruction | 10–15% MAPE, heavy tails | minutes–hours per kernel | offline validation/what-if only |

### 2.2 Detailed notes on the most relevant work

**KernelSight-LM (2026)** — the most directly reusable recipe. Per kernel: `t = max(t_roofline · η, t₀)` where `t_roofline` comes from datasheet peaks, `η` (≥1, an "inefficiency factor") is learned per *kernel family* from dimensionless features (arithmetic intensity / ridge, per-SM work, occupancy, **wave count**, **L2 residency**), and `t₀` is a hard launch floor applied *after* η. Labels are measured inside CUDA-graph bodies (removes host noise). Two tiers: (A) zero-shot from datasheet; (B) one microbenchmark sweep on the target → interpolate measured η grid inside the region, fall back to learned model outside. **Tier B per-kernel MAPE on GB200: GEMM 2.6%, decode attention 3.6%, prefill attention 9.4%, elementwise 2.7–3.8%; mean 3.8%.** Tier A (zero-shot) mean 12.1% vs NeuSight 22.0%. Weak spot: attention η transfers poorly across generations — measure attention on the target. Step-level aggregation reproduces real vLLM to ~2% given measured per-step times; host overhead modeled separately (overlap term + serial tail).

**NeuSight (ASPLOS'25)** — decomposes kernels into tiles (the CTA output tiles of a library GEMM), predicts per-tile *achieved utilization* with small MLPs over hardware+tile features, bounds it by peak FLOPs/BW, and multiplies by number of waves. 8.9% average error on unseen GPUs/models (V100/A100/H100/MI100/MI250) vs 60–140% for MLP/roofline baselines. Code: [sitar-lab/NeuSight](https://github.com/sitar-lab/NeuSight). Lesson: **impose physical laws and predict utilization, not latency directly**; wave count structure is explicit.

**GPU-Tile-Sim / GTSim (MICRO'26)** — models a kernel as a *warp-level tile graph*: nodes are tile ops (load tile, mma tile, store), edges are data/ordering deps; a graph-driven simulator resolves overlap. Key claim: LLM kernel performance is governed by the **dependency structure that controls overlap**, not instruction latencies. 1.22–8.71% MAPE on A100/H100 GEMM/attention/E2E. This is the right abstraction for our *megakernels* and multi-stage `cp.async` pipelines.

**LLMCompass (ISCA'24)** — tile-by-tile simulation with a mapper that searches tilings; ~10% per operator, ~4% end-to-end; GPT-3-175B on 4×A100 simulated in 16 min including 26,400 mapper steps (too slow per architecture for a global search unless cached). [GitHub](https://github.com/PrincetonUniversity/LLMCompass).

**Habitat (ATC'21)** — "wave scaling": time scales with number of waves × per-wave time, transferred across GPUs by bandwidth/clock ratios; MLPs for kernels that don't fit. Useful conceptual piece for wave quantization.

**Vidur (MLSys'24)** — profile ops at sampled shapes; random forest chosen over MLP (data-hungry) and polynomial (misses tile/wave quantization). Lesson: the latency surface is *rugged* (step functions), so smooth regressors fail; see also "From Roofline to Ruggedness" ([arXiv 2605.29752](https://arxiv.org/abs/2605.29752)): adjacent GEMM shapes differing by one 128-step can differ by ~30% throughput; roughness decomposes into tile, sub-group, cache-line, DRAM-channel effects; an "ideal landscape" can be derived from datasheet values.

**Cycle-level (Accel-Sim etc.)** — 13–15% MAPE with heavy tails (100%+ outliers), and orders of magnitude too slow. Not useful in the loop; not even clearly better than calibrated hybrids for our kernel classes.

### 2.3 Which is most accurate for sm_86 GEMM / attention / decode?

There is **no published validation on GA102 GeForce for LLM kernels** — every method must be re-calibrated on our card. Ranking by evidence on similar (Ampere A100/A6000/A10G) hardware:

1. **Calibrated hybrid (roofline/tile structure × measured η, interpolated in-region)** — ~3–5% per kernel for GEMM/decode-attention/elementwise; ~9% prefill attention. Cheap.
2. **Tile-graph simulation (GTSim-style)** — 1–9%, and the only family that natively handles intra-kernel overlap and fusion; moderately expensive but cacheable.
3. Tile-level ML (NeuSight) — ~9–13% cross-GPU zero-shot; less needed once we can measure the target.
4. Cycle-level — ~14% on A6000, too slow.

For **decode** specifically, the dominant errors are not the GEMV math but (i) achieved DRAM BW as a function of bytes-in-flight per SM (small kernels can't saturate GDDR6X), (ii) launch/sync floors, (iii) KV-cache access pattern (paged vs contiguous), (iv) L2 carry-over between back-to-back kernels. These are best handled with measured curves, not learned blackbox.

### 2.4 Effects any model must include

- **Tile quantization**: executed work = Σ over ceil(M/Tm)·ceil(N/Tn) tiles of full-tile work.
- **Wave quantization / tail**: waves = ceil(#CTAs / (84 · CTAs_per_SM)); last wave partially occupied. With persistent/Stream-K scheduling the tail shrinks ([Colfax Stream-K tutorial](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/)); split-K trades tail for reduction cost ([arXiv 2402.00025](https://arxiv.org/pdf/2402.00025)).
- **Occupancy** from registers (64K/SM), smem (≤100 KB/SM), threads (1536), CTAs (16); occupancy changes both latency hiding and wave size.
- **Pipeline prologue/epilogue**: k-loop of S stages has fill/drain cost ~ (S−1)·stage_time + epilogue store; dominates for small K.
- **Bandwidth ramp**: achieved DRAM BW vs total bytes and bytes-in-flight (Little's law: BW × latency ≈ 1 TB/s × ~500 ns ≈ 0.5 MB in flight needed → ~6 KB per SM outstanding).
- **L2 hit fraction** for re-read operands (A/B panel reuse across CTAs depends on rasterization/swizzle), and across kernels.
- **Launch floor** `t₀` (device-side ~2–4 µs for a minimal kernel incl. ramp-up/drain; host-side per-launch cost in eager mode) and CUDA-graph per-node costs.
- **Clock/power**: tensor-heavy kernels drop clock under the 450 W limit; time scales ~1/f for compute-bound, ~not at all for DRAM-bound.

---

## 3. Modeling sequences, graphs and megakernels

### 3.1 Sequence of separate kernels

`T_seq = Σ_i [ t_i(ctx_i) ] + Σ_i gap_i`, where:

- `gap_i`: eager-launch host gap (if host is the bottleneck: max(GPU time, host time) per step, as KernelSight-LM's overlap/tail terms) vs CUDA-graph device gap (~sub-µs to ~1 µs per node on Ampere; measure on our card). Also the **ramp-up/drain** of each kernel: the last wave of kernel i and the first wave of kernel i+1 don't overlap (unless PDL — programmatic dependent launch — which is Hopper+; not on sm_86). That drain bubble is ≈ one tail-wave of underutilization per kernel boundary.
- `ctx_i` = cache state left by predecessors: if producer i−1 wrote an output of size S ≤ ~L2_eff (≈ 4–5 MB effective of 6 MB), consumer i reads it at L2 rather than DRAM bandwidth and the write-back may be partially absorbed. Model as `hit_frac = clamp((L2_eff − other_live_bytes)/S, 0, 1)` with an LRU-ish reuse-distance calculation over the op graph; calibrate L2_eff by measurement.

### 3.2 Fused kernels

A fused op (e.g. RMSNorm+QKV GEMM+RoPE, or GEMM+SwiGLU epilogue) is one kernel whose CTA tile does a fixed sequence of tile ops. Model per CTA as a small **tile dependency graph** (load A/B stages via cp.async → ldmatrix → mma → epilogue math → store), with resource-constrained times on: DRAM/L2 port share, smem bandwidth (128 B/clk), tensor pipe (512 or 1024 FLOP/clk/SM), FP32/SFU pipes, issue slots (4 schedulers × 1 instr/clk). Per-CTA time = critical-path/throughput bound of that graph under steady state + prologue/epilogue. This is the GTSim abstraction and lets us predict the value of fusion directly (fewer bytes, extra registers/smem → lower occupancy).

### 3.3 Persistent megakernels

Megakernels (Hazy Research's Llama-1B "no bubbles" megakernel on ThunderKittens with an on-device instruction interpreter; Mirage MPK compiler [arXiv 2512.22219](https://arxiv.org/html/2512.22219v1), 1.0–1.7× over vLLM/SGLang; reported ~78% of H100 bandwidth for 1B decode — [summary](https://mlops.substack.com/p/one-megakernel-to-rule-llama-1b)) remove launch gaps and let memory loads of task j+1 overlap compute of task j across SMs. Model them as a **discrete-event simulation over SM slots**:

- Inputs: task DAG (each task = a tile op sequence on one SM, e.g. "GEMV rows r0..r1 of W_q"), per-task resource demand (bytes from DRAM/L2, FLOPs per pipe, smem), dependency edges with sync cost (global-memory flag/counter polling: ~1–2 µs-class round trip through L2 — **measure**), static or dynamic schedule (per-SM queues).
- Shared resources: DRAM bandwidth modeled as processor-sharing among SMs currently in load phases (achieved total ≤ BW_eff(bytes in flight)); L2 bandwidth likewise; per-SM pipes private.
- Per-SM intra-task overlap: if a task's loads are pipelined (cp.async multi-buffer) then time ≈ max(load, compute) + fill; otherwise sum.
- Output: makespan, per-SM idle (bubbles), achieved BW. Cost: O(#tasks · log #SMs) — a few thousand tasks per token → ~1 ms in C++/numba, fast enough, and it is per *architecture*, cacheable by layer type.

### 3.4 Pipeline / stage modeling

For a full decode step: `T_step = T_megakernel_or_graph + T_host_serial` (sampling, scheduling, sync). For prefill/chunked prefill, the same machinery with GEMM tasks. For multi-stream overlap (e.g. attention ‖ MLP of different microbatches), extend the event simulator with two task queues sharing SMs — same model.

---

## 4. Measurement methodology

### 4.1 Timing tools

- **CUDA events / CUDA-graph replay** for latency labels: capture N back-to-back launches of the kernel (or a whole step) into a graph, replay R times, time with events; per-kernel = total/(N·R) for throughput-mode and single-launch event pairs for latency-mode. Labels for the model should be in the *same execution mode* as deployment (KernelSight-LM measures in CUDA-graph bodies; Vidur's mismatch caused 436% TPOT error).
- **CUPTI Activity API** (kernel start/end GPU timestamps, no instrumentation overhead in the kernel) for capturing whole-model traces and inter-kernel gaps; **Nsight Systems** for visual timeline of gaps; note the profiler itself adds launch overhead ([CUDA Graphs blog](https://developer.nvidia.com/blog/cuda-graphs)).
- **Nsight Compute (ncu)** for counters, not for latency labels. Important: ncu by default uses `--clock-control base` (locks to *base* clock) and flushes caches (`--cache-control all`) — so its durations are systematically slower than boosted runs. Useful metrics: `gpu__time_duration.sum`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__bytes_read.sum`/`write`, `dram__throughput`, `lts__t_sector_hit_rate.pct`, `lts__t_bytes.sum`, `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active`, `sm__warps_active.avg.pct_of_peak_sustained_active` (achieved occupancy), `smsp__inst_executed.sum`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`, `launch__waves_per_multiprocessor`, `sm__cycles_active.avg`, stall reasons (`smsp__pcsamp_*`). These give the *features* and sanity checks for the analytical model (e.g. bytes moved must match our byte model).
- **In-kernel `%globaltimer` / `clock64()`** instrumentation for megakernel per-task timing (validates the event simulator task by task).

### 4.2 Noise control

- **Clocks**: `nvidia-smi -lgc <f>,<f>` usually works on Ampere GeForce (needs root); `-lmc` often doesn't on GeForce; verify actual clocks under load via NVML — "lock" sometimes behaves as a cap ([forum](https://forums.developer.nvidia.com/t/can-not-to-lock-gpu-clock-rtx-4090/286603), [NVIDIA blog on stable clocks](https://developer.nvidia.com/blog/advanced-api-performance-setstablepowerstate)). Recommendation: calibrate at a **locked, sustainable SM clock** (pick one the card holds at 450 W under dense INT8/FP16 GEMM — e.g. ~1.7–1.8 GHz; determine empirically) so the model is deterministic, plus a second calibration at "free boost" to learn the clock-vs-activity curve for deployment-mode predictions. Reset with `-rgc` afterwards.
- **Power/thermal**: log `power.draw`, `clocks.sm`, `clocks.mem`, `temperature.gpu`, memory-junction temp if exposed, `clocks_throttle_reasons.*` per measurement; discard runs with throttle reasons other than the expected one. Keep the power limit at stock 450 W (changing it is a system setting — only with the user's approval).
- **Caches**: flush L2 before cold-cache measurements by writing a ≥ 4×L2 (e.g. 64 MB) buffer; measure both cold and warm variants since inter-kernel L2 reuse is part of the model.
- **Statistics**: warmup ≥ 10 reps / ≥ 50 ms (to reach steady clocks), median of ≥ 30 reps, report p10/p90; reject if CV > 2%; interleave configurations randomly so drift doesn't correlate with configuration; periodically re-run a fixed "canary" kernel set to detect drift.
- **Shared GPU**: before each batch, check NVML for other compute processes (`nvmlDeviceGetComputeRunningProcesses`), SM utilization, and memory use; if another process is active, pause/requeue. Display/desktop compositors also steal time — a headless card is preferable. Never rely on single measurements; tag every label with the environment snapshot so contaminated data can be pruned later.
- **Determinism of kernels**: pin library versions (CUDA, cuBLAS, Triton), and record the *actual kernel selected* (cuBLAS heuristics change kernels across shapes — a source of "ruggedness" that should be modeled as a lookup of selected tile config, or avoided by using our own templated kernels).

---

## 5. Recommendation: the Tailord GPU runtime model

### 5.1 Design principles

1. **Model what we control.** Tailord emits its own kernels from a finite set of templates (GEMM/GEMV with tile configs, split-K, flash-style attention fwd/decode, norms/elementwise epilogues, megakernel task types). Model *templates at tile level*, not arbitrary CUDA. Library kernels (cuBLAS) are handled as templates whose selected config we record.
2. **Physics first, learn only the residual.** Structure: analytical tile/wave/roofline model gives `t_phys`; learned η corrects it multiplicatively, bounded (`η ≥ 1` against hard roofline; `t ≥ t₀`). This is what makes NeuSight/KernelSight generalize, and it keeps the model honest outside the calibrated region.
3. **Measure the target heavily.** We have the exact GPU; Tier-B-style calibration (dense microbenchmark sweeps, interpolate inside, learned fallback outside) is the most accurate known recipe (~3–4% mean per kernel).
4. **Two speeds.** A fast evaluator for the search loop (memoized tables, µs per op), and a slower, higher-fidelity tile-graph/event simulator for fused kernels and megakernels, used to fill the tables and to validate finalists.

### 5.2 Layered architecture

```
L0  HW constant sheet (measured, at locked clock f):
    peak/achievable per pipe: mma FP16acc/FP32acc/BF16/INT8/INT4, FFMA, HFMA2, SFU
    DRAM BW curve BW(bytes, bytes_in_flight/SM, read/write mix), L2 BW & hit latency, L2_eff
    smem BW, ldmatrix rate, cp.async rate, atomics/flag-sync latency, grid-sync cost
    launch floor t0 (eager, graph), per-node graph gap, kernel ramp/drain
    power→clock curve f(activity) for unlocked mode
L1  Tile model per kernel template τ with config c (tile Tm×Tn×Tk, stages S, warps W, split-K):
    occupancy(c) from regs/smem/threads
    per-CTA steady-state time per k-step = max(tensor, smem/ldmatrix, L2/DRAM share, issue)
    CTA time = prologue(S) + k_steps·step + epilogue
    kernel time = waves·CTA_time adjusted for tail (+ Stream-K/persistent variant)
    → t_phys(τ, c, shape, cache_ctx)
L2  Residual: t = max(t_phys · η(features), t0)
    η: in-region = interpolation over measured grid (exact shapes Tailord uses are measured directly);
       out-of-region = small monotone GBDT / bounded MLP on dimensionless features
       (AI/ridge, waves, tail fraction, occupancy, per-SM bytes, L2 residency, K-steps, stages)
L3  Graph/sequence model: Σ kernels + gaps + L2 carry-over (reuse-distance over op DAG)
L4  Megakernel event simulator: per-SM task queues, DAG deps with measured sync costs,
    processor-sharing DRAM/L2 bandwidth, intra-task load/compute overlap
L5  Step model: decode step / prefill chunk = L3 or L4 + host terms; tok/s = batch / T_step
```

### 5.3 How it sits inside architecture search

- **Fast path (search inner loop):** architecture → list of (template, shape) ops per layer → look up/compute `t` from a memoized table keyed by (template, config, shape, cache-ctx bucket) → choose best config per op (argmin over a small config set, also memoized) → sum + graph/megakernel overhead term from a precomputed per-layer-type megakernel result. Target ≤ 1 ms per full architecture evaluation; millions of candidates feasible.
- **Differentiable path (if gradient-based / relaxed NAS is used):** replace step functions with smooth relaxations (softplus-ceil for tiles/waves with temperature annealing, log-sum-exp for max), or distill the fast evaluator into a small MLP over continuous architecture hyperparameters. Use the relaxed model only for gradients; always re-score discrete candidates with the exact evaluator, since real latency is rugged ([2605.29752](https://arxiv.org/abs/2605.29752)) and smooth surrogates will otherwise steer into wave-quantization cliffs.
- **Active calibration loop:** when search proposes shapes outside the measured region (high η-model uncertainty, e.g. ensemble disagreement), enqueue real measurements on the 3090 Ti, update tables, and re-rank. Finalists always get full measured end-to-end runs.
- **Shape priors:** expose wave/tile efficiency directly as a feature to the search (e.g. CTA counts that are multiples of 84 or 168, dims multiples of 64/128).

### 5.4 Calibration dataset (initial)

1. µbench suite (L0): mma per dtype/accumulator × warps × ILP; FFMA; ldmatrix; cp.async; DRAM read/write/copy BW vs size (4 KB–1 GB) and vs #CTAs/bytes-in-flight; L2 BW/latency vs footprint (pointer chase); launch floor eager vs graph; global flag-sync latency; grid-sync; clock under sustained tensor load.
2. Kernel sweeps (L1/L2): our GEMM templates over M ∈ {1..8192} (dense at small M for decode/GEMV), N, K ∈ multiples of 64 up to 16K, each config; attention decode over (heads, head_dim ∈ {64,96,128,256}, KV len, GQA ratio, page size); attention prefill; norms/elementwise/RoPE/sampling. ~10⁴–10⁵ points, a few GPU-hours at locked clocks.
3. Sequence/megakernel validation: real decode steps of a few reference architectures (e.g. Llama-style 1B/3B/8B at INT8/FP16) in eager, CUDA-graph and megakernel forms.

### 5.5 Accuracy targets & validation protocol

- Per kernel, held-out shapes inside region: MAPE < 5%; outside region: < 10% (report P90 too, not only mean).
- End-to-end decode tok/s and prefill time: < 5% for reference models; ranking fidelity (Kendall τ > 0.9) across a set of ≥ 50 candidate architectures measured for real.
- Re-validate weekly / after driver/CUDA updates using the canary set.

### 5.6 Why this depth

- Pure roofline: too optimistic for small/irregular kernels and blind to waves/launch overhead — fails the <10% target for decode and small-batch prefill.
- Pure learned: fails out of distribution, exactly where a search will push.
- Cycle-level: ~14% error and far too slow.
- Tile-level analytical + measured residual + event simulation for megakernels is the only combination with published evidence of 1–5% error at tile/kernel granularity (KernelSight Tier B, GTSim, HYMELL) *and* µs-per-query cost once tabulated.

### 5.7 Open questions to resolve by measurement (first sprint)

1. Sustained SM clock under dense FP16/INT8 GEMM at 450 W; which `-lgc` value holds.
2. Achievable DRAM BW (read-only, copy, write) and the bytes-in-flight needed to saturate.
3. L2 bandwidth and effective capacity for cross-kernel reuse on GA102.
4. cuBLAS/CUTLASS achieved fraction of 80/160/320 T(FL)OPS across shapes; how often FP16-accumulate is usable.
5. Launch floor and CUDA-graph per-node gap on this host/driver; global-memory flag-sync latency for megakernels.
6. Whether `-lmc` works on this card; memory-junction temperature behavior under long runs.

---

## References (primary)

- NVIDIA, *Ampere GA102 GPU Architecture whitepaper v2*: https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- AnandTech, RTX 3090 Ti launch: https://www.anandtech.com/show/17334 ; Guru3D specs: https://www.guru3d.com/news-story/geforce-rtx-3090-ti-specs-include-1tbs-memory-speed.html ; CG Channel: https://www.cgchannel.com/?p=135122
- Sun et al., *Dissecting Tensor Cores via Microbenchmarks* (TPDS'23): https://arxiv.org/html/2206.02874v3 ; code https://github.com/sunlex0717/DissectingTensorCores
- Abdelkhalik et al., *Demystifying the Nvidia Ampere Architecture through Microbenchmarking* (HPEC'22): https://arxiv.org/pdf/2208.11174
- Chips and Cheese, GPU memory latency: https://old.chipsandcheese.com/2021/04/16/measuring-gpu-memory-latency/ , https://chipsandcheese.com/p/gpu-memory-latencys-impact-and-updated-test
- NVIDIA forum, RTX 3090 peak performance: https://forums.developer.nvidia.com/t/rtx-3090-peak-performance/198049 ; GPU bandwidth: https://forums.developer.nvidia.com/t/gpu-bandwidth/289510
- CUDA Programming Guide, L2 cache control: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
- NVIDIA, Matrix Multiplication Background User Guide: https://docs.nvidia.com/deeplearning/performance/pdf/Matrix-Multiplication-Background-User-Guide.pdf
- NVIDIA blogs: CUDA Graphs https://developer.nvidia.com/blog/cuda-graphs ; constant-time graph launch https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements ; stable clocks https://developer.nvidia.com/blog/advanced-api-performance-setstablepowerstate
- Lee, Phanishayee, Mahajan, *NeuSight* (ASPLOS'25): https://arxiv.org/abs/2407.13853 ; https://github.com/sitar-lab/NeuSight
- *KernelSight-LM* (2026): https://arxiv.org/html/2606.28565v2
- Ding et al., *GPU-Tile-Sim* (MICRO'26): https://arxiv.org/abs/2607.11262
- Zhang et al., *LLMCompass* (ISCA'24): https://arxiv.org/pdf/2312.03134
- *HYMELL* (2026): https://arxiv.org/html/2608.06723v1
- *WattGPU* (2026): https://arxiv.org/abs/2607.02391
- *WaveTune* (2026): https://arxiv.org/abs/2604.10187
- *From Roofline to Ruggedness* (2026): https://arxiv.org/abs/2605.29752
- *Microbenchmark-Driven Analytical Performance Modeling Across Modern GPU Architectures* (2026): https://arxiv.org/abs/2605.04178
- *Memory-Bound but Not Bandwidth-Limited* (2026): https://arxiv.org/abs/2605.30571
- Yu et al., *Habitat* (ATC'21): https://www.usenix.org/conference/atc21/presentation/yu
- Agrawal et al., *Vidur* (MLSys'24): https://arxiv.org/pdf/2405.05465
- Bambhaniya et al., *GenZ*: https://arxiv.org/html/2406.01698v2
- Isaev et al., *Calculon* (SC'23): https://sc23.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap552.html
- Cho et al., *LLMServingSim* / 2.0: https://arxiv.org/pdf/2408.05499 , https://www.alphaxiv.org/abs/2602.23036
- Khairy et al., *Accel-Sim* (ISCA'20): https://engineering.purdue.edu/tgrogers/publication/khairy-isca-2020 ; Huerta et al., *Analyzing Modern NVIDIA GPU cores*: https://arxiv.org/abs/2503.20481
- Omniwise (LLM-based kernel perf prediction): https://arxiv.org/abs/2506.20886
- Anthony et al., *The Case for Co-Designing Model Architectures with Hardware*: https://arxiv.org/abs/2401.14489
- Mirage Persistent Kernel: https://arxiv.org/html/2512.22219v1 ; megakernel summary: https://mlops.substack.com/p/one-megakernel-to-rule-llama-1b
- Colfax, Persistent kernels and Stream-K: https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/ ; SplitK: https://arxiv.org/pdf/2402.00025
