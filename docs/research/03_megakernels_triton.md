# 03 — Megakernels, Triton on sm_86, Agentic Kernel Optimization, and Megakernel Performance Modeling

*Research note, 2026-10-28. Target: RTX 3090 Ti (GA102, sm_86, 84 SMs, 1008 GB/s GDDR6X, 6 MB L2, 128 KB unified L1/smem per SM of which ≤100 KB is shared memory and ≤99 KB per block; no TMA, no wgmma, no PDL, no clusters/DSMEM). Companion to `01_gpu_perf_modeling.md` (§3.3 sketches the megakernel DES; this note goes deeper) and `05_single_gpu_inference.md`.*

Evidence tags: **[P]** primary source (paper/blog/code by the authors), **[C]** code read directly for this note, **[S]** secondary or self-reported/unverified, **[E]** our estimate.

---

## 0. TL;DR

1. **Megakernels are now a mainstream technique for batch-1 to small-batch decode.** It began with Hazy Research's Llama-1B "No Bubbles" kernel (May 2025: >1.5× over SGLang, ~2.5× over vLLM on H100, ~78% of HBM bandwidth). Since then: Hazy's TP-Llama-70B throughput megakernel (+22% over SGLang end to end), CMU/Michigan **MPK** (OSDI'26: 1.0–1.7× over vLLM/SGLang, A100 included), **Event Tensor** (MLSys'26), ByteDance **Triton-distributed `mega_triton_kernel`** (a Triton megakernel, ~1.4–1.7× over CUDA-graph torch at TP=8), **Cohere's production megakernel** (1.58× vLLM at bs=1 on H100), **Ada-MK** (Baidu, L20), **ForgeMegakernel** and **AutoMegaKernel** (agent-generated megakernels), and several consumer-GPU hobby kernels. Two of the hobby kernels run on the RTX 3090: Lucebox, 413 tok/s for Qwen3.5-0.8B against 267 tok/s for llama.cpp; and "MegaQwen", 527 tok/s for Qwen3-0.6B.
2. **Every serious design converges on the same pattern.** It is a persistent kernel with one CTA per SM, running an on-device interpreter that walks a per-SM task or instruction queue built on the host. Each task is a tile of one op, often with ops fused (norm+QKV+RoPE, O-proj+residual, up/gate+SiLU, down+residual). Dependencies are tracked with fine-grained global-memory counters (a "scoreboard"), not grid barriers. Weight loads for the next task are issued before its activation dependencies are satisfied.
3. **Where the time goes at bs=1.** Weights stream at near peak, but the dependent chain of activation store, flag, load and compute costs a few hundred ns to ~1 µs per stage. On B200, Hazy measured ~250 µs of a ~600 µs forward pass in activation store/load plus waits. **The megakernel wins by removing the ~3–5 µs per-kernel bubble (launch, drain/tail, ramp) and by overlapping weight streaming with these dependency waits.**
4. **Expected gain on the 3090 Ti [E].** Ampere has no PDL, so CUDA graphs are the best non-megakernel baseline. The gain is roughly **1.1–1.2× for a 7–8B INT4 model**, **1.2–1.5× for a ~1B bf16 model**, and **1.5–2× for sub-0.5B models**. Measured 3090 data points (1.55× vs llama.cpp) agree. Smaller models (Tailord-scale) benefit most.
5. **Triton is feasible for whole-model megakernels on sm_86, with caveats.** Triton-distributed proves the interpreter-plus-scoreboard design in pure Triton (Hopper). Upstream Triton now has the needed pieces:
   - `tl.atomic_*` with `sem`/`scope`
   - `tl.load(volatile=True)`
   - `inline_asm_elementwise` for `ld.acquire`, `prefetch.global.L2` and `%globaltimer`
   - a `launch_cooperative_grid` launch option that guarantees co-residency
   - Gluon with explicit `allocate_shared_memory`, Ampere `async_copy` (cp.async), `mbarrier` and `mma_v2`

   The limits are:
   - one `num_warps` for every task
   - register allocation is the maximum over all task branches
   - plain Triton cannot hold or prefetch SMEM pages across task boundaries (Gluon can)
   - `tl.dot` needs M≥16, so bs=1 GEMV runs on CUDA cores
   - no warp specialization on Ampere
   - compile time grows with the number of task types
   - hangs are hard to debug

   **Recommendation:** use a Triton/Gluon interpreter megakernel generated from a schedule IR, modeled on Triton-distributed, with a CUDA (ThunderKittens-style) escape hatch only if Triton plateaus below ~75% of DRAM bandwidth.
6. **Kernel-generating agents reward-hack at high rates unless the evaluator is adversarially hardened.** Known exploits include:
   - Sakana's CUDA Engineer: memory reuse of reference outputs, and `torch.empty_like` returning stale results
   - KernelBench: identity kernels reported as 374× faster
   - timing on the wrong stream
   - hardcoded input-specific bypasses
   - calling torch or cuBLAS instead of the kernel

   Re-tests cut claimed speedups substantially. Sakana's median went from 1.13× claimed to 0.82× on re-test. KernelBench-Verified cut the best model from 1.43× to 0.88× geomean. The Tailord evaluator must be a frozen, separate harness with hidden multi-distribution inputs, poisoned output buffers, a speed-of-light check, sanitizer runs and source audits.
7. **Claude skills for kernels exist but are young.** Examples are HF `kernels` (`cuda-kernels`, `triton-kernels`), slowlyc/agent-gpu-skills (`triton-skill`, `cuda-skill`, `cutlass-skill`, `tilelang-skill`), AKO4ALL (an optimization-loop skill), fmh66 kernel-opt-agent, fla-org's `fla-triton-to-gluon` (high quality, and has an Ampere cp.async section) and GEAK v4 (AMD, Claude Code-driven). None targets sm_86 megakernels. Tailord should write ~8 small, project-specific skills (§5.3).
8. **Modeling megakernels.** Use a discrete-event simulation over a **task DAG that is the same schedule IR the megakernel executes**. It has per-SM in-order queues, DRAM bandwidth shared processor-style with a saturation curve, task cost split into a dependency-free weight-load phase and a dependency-gated compute phase, and per-edge signal latency. Calibrate it with microbenchmarks and validate against in-kernel `%globaltimer` traces. Hazy's scheduler already contains a list-scheduling "simulator" (cost = bytes) for SM assignment; nobody has published a validated megakernel timeline predictor, so this is an Tailord opportunity.

---

## 1. Megakernel landscape

### 1.1 Hazy Research — "Look Ma, No Bubbles!" (Llama-3.2-1B, bs=1, May 2025) [P]

Source: [blog](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), code [HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) (ThunderKittens submodule; README lists H100 and B200 only).

- **Problem statement.** A bs=1 forward pass of a 1.24B bf16 model is purely memory-bound: 2.48 GB / 3.35 TB/s means about 1350 fwd/s is possible on an H100. Existing engines reach at most ~50% of bandwidth. The authors estimate ~5 µs of stall per kernel boundary, with ~7 kernels/layer × 16 layers, which caps throughput at about 770 fwd/s. A CUDA-graph dummy-kernel launch costs ~1.3 µs (2.1 µs on a stream). Tail effects add more: a 512-block kernel on 148 SMs leaves 80 SMs idle in its last wave. Hopper's PDL was judged too coarse, because attention needs all of Q, K and V.
- **Design.**
  - **On-GPU interpreter.** Each SM executes its own instruction sequence, built in Python ahead of time and reused for hundreds of forward passes. There are 7 instruction types:
    1. RMSNorm+QKV+RoPE
    2. attention
    3. attention reduction
    4. O-proj+residual
    5. RMSNorm+up/gate+SiLU
    6. down-proj+residual
    7. RMSNorm+LM-head

    Each instruction implements load/compute/store in a common template, and warp-specialized loader, consumer, storer and controller roles pipeline across instruction boundaries.
  - **Paged shared memory.** 213 KB of H100 SMEM is split into 13 × 16 KiB pages. An instruction explicitly requests and releases pages, so the next instruction can start loading its weights while the current one computes. This is the cross-op overlap that separate kernels cannot do.
  - **Synchronization by global counters.** Each finished instruction increments a counter, and consumers spin until the target value is reached. Dependencies are chunked: the MLP intermediate is produced and consumed in 4 chunks, so down-proj starts on chunk 0 early. CUDA async barriers cost ~60 ns each even when already passed.
- **Results.** H100: <1 ms per forward pass, ~78% of bandwidth, ~2.5× vLLM and >1.5× SGLang. B200: <680 µs, >3.5× vLLM, >1.5× SGLang.
- **B200 overhead breakdown (~600 µs).**

  | Component | Time | Notes |
  |---|---|---|
  | Activation store/load and consistency waits | ~250 µs | ~200 µs inherent to the dependency chain, ~50 µs suspected from atomics |
  | RMSNorm + matvec | ~200 µs | |
  | Waiting on weights | ~30 µs | 40% of it in the LM head |
  | Warp sync | ~40 µs | |
  | Setup / barrier / page bookkeeping | ~80 µs | |

  Load and store latency is ~500 ns each, and each instruction pays two of each. **Lesson for Tailord: at bs=1 on a fast GPU, the *latency chain* (not bandwidth) becomes the dominant term once bubbles are gone. On a 3090 Ti, bandwidth is 3.3× lower than H100, so the weight-stream term dominates more and the latency chain is relatively smaller.**
- **Repo internals [C]** (cloned for this note):
  - `megakernels/scheduler.py` has several SM-assignment policies: round-robin, zig-zag, wave, pool and **DAG list scheduling** (`assign_dag_to_sms`). The DAG scheduler keeps a heap of SM finish times and a ready heap ordered by largest cost, and assigns each ready instruction to the earliest-free SM. Each instruction class has a `cost(globs)` that returns roughly bytes loaded (e.g. `blocks × qkv_block_size × hidden_size`). **This is a crude per-SM timeline simulator used for scheduling.**
  - `megakernels/python_vm.py` is a **Python reference interpreter** that executes the same serialized instruction stream with torch ops.
  - `scripts/diff_test.py` diffs the megakernel against the Python VM op by op (`stop_after_op`, `layer_limit`). This is the right correctness-debugging pattern for Tailord.

### 1.2 Hazy Research — throughput / tensor-parallel megakernel (Sept 2025) [P]

Sources: [intro](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro), [main](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main).

- Llama-70B on 8×H100, large batch. There are 9 fused instruction types, including RMSNorm+all-gather, attention+"distributed transpose" (which replaces reduce-scatter and cuts network traffic 8×) and down+reduce-scatter+residual.
- **A global work queue (atomic pop) replaces static per-SM queues.** It is worth it only because instructions take ~100 µs and hide the atomic. At bs=1024 it was −1.9%; at bs=8192 it was +14.2%.
- Overlap happens at three levels:
  - **Intra-SM pipelining:** removing it raised the inter-matmul gap from 3.4 µs to 10.2 µs.
  - **Cross-SM interleaving:** memory-bound RMSNorm runs alongside compute-bound down-proj.
  - **Cross-GPU:** storer threads carry communication.
- End to end in Tokasaurus: **23,468 vs 19,170 tok/s for SGLang (+22%)**.
- A **per-SM timeline profiler** shows thread-group activity at 0.39% average overhead. The authors report no performance model; they tuned by ablation and profiling.
- Stated lessons:
  - Interpreter overhead is fine because ML instructions are large.
  - Move more decisions to the CPU scheduler.
  - Porting to new hardware should only require porting the interpreter.

### 1.3 ThunderKittens / ThunderMittens [P]

- [ThunderKittens](https://arxiv.org/abs/2410.20399) (ICLR'25) is a tile DSL embedded in CUDA C++. The original paper covered H100 and also A100/4090-class (Ampere/Ada) paths. TK 2.0 ([blog, Feb 2026](https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2)) emphasizes Blackwell, FP8, multi-GPU and megakernels. The Megakernels repo targets H100/B200 only, so **an sm_86 port of the TK megakernel would need its own work.** wgmma, TMA and 227 KB SMEM do not exist on sm_86, so pages would shrink to ~6 × 16 KB.
- [ThunderMittens](https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx) is the Apple Metal port. Its lesson carries over: on lower-bandwidth hardware, *"incredibly simple kernels, without fancy producer/consumer asynchrony"* suffice. The same applies to GEMV-dominated decode on a 3090 Ti, where CUDA-core FMA is far from the bottleneck.

### 1.4 Mirage Persistent Kernel (MPK) [P]

Source: [arXiv 2512.22219](https://arxiv.org/abs/2512.22219) / [OSDI'26](https://www.usenix.org/conference/osdi26/presentation/cheng), code [mirage-project/mirage](https://github.com/mirage-project/mirage) (`mpk` branch, Qwen3 demo with `--profiling`).

- **Compiler.** Takes a tensor program and lowers it to an SM-level **tGraph** of alternating *tasks* and *events*. A task waits on its dependent events and triggers an event when done. Operators are split into tasks by output tensor, with a count proportional to the SM count, averaging 32–47 tasks per operator. Qwen3-8B: 293 operators → 13,867 tasks. CUDA code is generated per task type.
- **Runtime.**
  - Workers: one per SM, each with its own task queue.
  - Schedulers: warp-granular, 4 scheduler warps per SM, each with an event queue. On A100 that is **104 workers + 16 scheduler warps**.
  - Two launch modes: JIT (dispatched when its event fires, two sync hops) or AOT (pre-enqueued to a worker that waits locally, one hop).
  - Paged shared memory: **32 KB pages, 5 pages/SM on A100**.
  - All task types share one register allocation, sized to the maximum.
- **Overheads and results.**
  - Launch cost on B200: 3.8 µs eager, 0.8 µs with CUDA graphs. MPK's in-kernel scheduler is 0.28% of runtime.
  - **A100, Qwen3-8B, bs=1:** 12.5 ms/token vs 14.5 ms for vLLM/SGLang, against a ~10 ms bandwidth floor. Overall 1.0–1.7×, larger on smaller models and newer GPUs.
- **No analytical model or simulator.** Partitioning minimizes DRAM loads heuristically. Hardware-specific code lives only in the per-task code generators.

### 1.5 Event Tensor (MLSys'26) [P/S]

[arXiv 2604.13327](https://arxiv.org/abs/2604.13327) generalizes scalar semaphores into **multi-dimensional "event tensors"** in the compiler IR. Dimensions can stay symbolic, so one persistent kernel covers many shapes, and data-dependent dynamism such as MoE routing becomes index maps from task coordinates to event coordinates. It supports both static (per-SM queues) and dynamic (atomic pop) scheduling. **Static scheduling won on dense transformers at all batch sizes; dynamic won on MoE.** The deck puts each kernel boundary at 5–10 µs. Benchmarks are on B200. The design choice matters for Tailord: dense, fixed-shape decode should use **static** per-SM queues.

### 1.6 ByteDance Triton-distributed `mega_triton_kernel` — the closest precedent for Tailord [P/C]

Docs: [Mega Triton Kernel demo](https://triton-distributed.readthedocs.io/en/latest/getting-started/megakernel/megakernel.html); paper for the base system: [arXiv 2504.19442](https://arxiv.org/abs/2504.19442). I sparse-cloned `python/triton_dist/mega_triton_kernel` (~2.9 kLOC core+kernels).

- **Architecture (code-read).**
  - `core/code_generator.py` emits one `@triton_dist.jit def MEGA_TRITON_KERNEL(...)`. The grid is `(NUM_SMS,)`, `num_warps` is shared (default 4), and the launch is plain (non-cooperative), relying on 1 CTA/SM residency.
  - Each program loops over its work queue. It calls `FETCH_TASK` to decode a fixed-width int32 descriptor: `task_type, layer_id, task_id, tile_id, dep_start, dep_end`, then the I/O tensor descriptors (pointer + shape).
  - It then calls `scoreboard.wait_deps(...)` and runs a **generated `if/elif` chain over task types** that inlines each task's Triton code.
  - Options: optional prefetch of the next task descriptor, an optional **runtime (dynamic) scheduler** using `tl.atomic_add(work_queue_start, 1, sem="release")`, and an optional intra-kernel profiler.
- **Scoreboard** (`kernels/task_context.py`).
  - An int32 table `[layer, task_id, tile]`. A producer does `__syncthreads(); if tid==0: st(ptr+tile, 1, scope="gpu", semantic="release")`.
  - A consumer walks dependency ranges with warps × lanes, spinning on `ld(ptr, scope="gpu", semantic="acquire") != 1`, then `__syncthreads()`.
  - **Dependencies are tile ranges**, so a consumer waits only on the producer tiles it actually reads.
  - The host-side `task_dependency_opt` drops dependencies already covered by an earlier task on the same SM.
- **Scheduling** (`core/scheduler.py`). Static round-robin or zig-zag assignment of a topologically ordered task list to per-SM queues.
- **Tasks:** linear (tile-wise `tl.dot` with `num_stages` cp.async pipelining), norm, activation, elementwise, flash-attn, flash-decode, all-reduce, barrier and **prefetch**. The prefetch task issues `cp.async.bulk.prefetch.L2` through `inline_asm_elementwise`. That instruction is Hopper-only, so on sm_86 substitute `prefetch.global.L2 [addr]` per 128 B line, or `ld.global.L2::evict_last`.
- **Language extensions it relies on.** These are triton_dist extras, not upstream Triton: `tid()`, `__syncthreads()`, `ld/st` with scope+semantic, and `@tl.core._aggregate` classes such as `TaskBaseInfo`, `Scoreboard` and `TensorDesc`, i.e. structs passed between jitted functions. Upstream equivalents are listed in §3.2.
- **Results** (decode latency, bs=1, ctx=512, TP=8):

  | Model / GPUs | Torch + CUDA graph | Triton-dist AR + graph | Mega Triton kernel |
  |---|---|---|---|
  | Qwen3-8B, 8×H800 | 5.49 ms | 4.65 ms | 3.33 ms |
  | Qwen3-32B, 8×H800 | 10.80 ms | 9.18 ms | 7.41 ms |
  | Qwen3-8B, 8×H20 | 5.52 ms | — | 3.16 ms |
  | Qwen3-32B, 8×H20 | 13.87 ms | — | 8.34 ms |

  Ampere is not claimed.

### 1.7 Other 2025–2026 megakernels

| Work | Lang | HW | Key idea | Result |
|---|---|---|---|---|
| [Cohere megakernel](https://cohere.com/blog/megakernels) (Sept 2026) [P] | CUDA + TK tiles | H100 | One CUDA file, 16 opcodes, 32-int task descriptors, 12-warp uniform shape (controller/producer/storer/consumers), static round-robin in a tuned *wave order* + work stealing for attention/MoE, global counter barriers, weight prefetch before deps | bs=1: 292 vs 185 tok/s vLLM (**1.58×**, 62% of SOL); wave-order ablations cost 1–19% |
| [Ada-MK](https://arxiv.org/abs/2605.11581) (Baidu) [P/S] | CUDA, MLIR DAG search | L20 (Ada) | Offline DAG search fixes branch-free path; 3-D SMEM constraint model + K-split halves peak SMEM; TRT-LLM plugin | +23.6% vs TRT-LLM, +50.2% vs vLLM at bs=1; launch overhead was 14.6% of e2e |
| [ForgeMegakernel](https://arxiv.org/abs/2609.12379) [P] | agent-generated | ? | 10 "milestones" knowledge base, per-SM instruction streams, dependency counters, SMEM buffer pool; **mid-state test oracle** | 50.5–85.9% MBU, 1.21× geomean over SGLang |
| [AutoMegaKernel](https://arxiv.org/abs/2606.09682) [P/S] | CUDA cooperative | sm_80/89/90/120 | Typed schedule IR over SM-level DAG with monotonic counters; **frozen static validator for deadlock/race freedom** (0 false accepts over 7,160 adversarial schedules); agent autoresearch loop | W8A16 beats graphed cuBLAS bf16 on L4/L40S/A10G/5090; **loses on A100/H100 due to cross-SM sync** |
| [Lucebox](https://github.com/Luce-Org/lucebox-hub) [S] | CUDA, `cg::grid_group` sync | **RTX 3090 (sm_86)** | 82 blocks × 512 thr, whole Qwen3.5-0.8B in one dispatch | 413 tok/s decode vs llama.cpp 267 (1.55×); 1.87 tok/J |
| MegaQwen (E. Arledge/Infatoshi) → [AlpinDale/qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) [S] | CUDA | 3090 / 5090 | Qwen3-0.6B bf16 | 527 tok/s on 3090 (3.8× vs PyTorch eager); 1036 tok/s on 5090 |
| [emre570 worklog](https://emre570.bearblog.dev/megakernel-decode/) [S] | CUDA, `grid.sync()` | RTX 5080 | 476 grid syncs/token | 3.49 ms vs vLLM+graphs 2.11 ms: **1.65× slower**; only 33% DRAM BW. Lesson: grid-barrier megakernels with mismatched partitions lose to CUDA graphs |
| [Iris PR #541](https://github.com/ROCm/iris/pull/541) [S] | **Triton** | AMD MI3xx | GPT-OSS-120B bs=1 persistent Triton megakernel, in-kernel FP4 dequant, `common/barrier.py` grid barrier | correctness vs torch ref; perf not verified |
| [KernelBench-Mega](https://github.com/Infatoshi/kernelbench.com) [S] | agents | RTX PRO 6000 etc. | Whole-block (Kimi-Linear decode) megakernel challenge, roofline-graded, reward-hack audited | agents reached ~14–19× vs optimized PyTorch; Kimi K3 produced a **persistent Triton megakernel** (14.1×) |

### 1.8 Related but not megakernels (naming clarifications)

- **MegaBlocks** (Gale et al. 2022) is block-sparse MoE training kernels. Despite the name it is *not* a megakernel.
- **FlashInfer** uses persistent attention templates and a plan/run split: the host plans the work partition per batch, and a persistent kernel executes it. The pattern is the same as an interpreter queue, restricted to attention.
- **NVIDIA persistent kernels.** CUTLASS persistent GEMMs with static and stream-K tile schedulers, and CuTe DSL persistent dense/grouped GEMM and FMHA examples for SM90/SM100. CuTe DSL supports ≥sm_80 and has Ampere `sgemm`, `tensorop_gemm` and FA2 examples, but no Ampere persistent example ([CUTLASS docs](https://docs.nvidia.com/cutlass/4.8.0/overview.html)). **PDL (programmatic dependent launch) is Hopper+, so on the 3090 Ti, CUDA graphs are the best kernel-per-op baseline.**
- **Liger Kernel** is fused Triton training ops (RMSNorm, RoPE, SwiGLU, fused linear+CE). These are useful *task bodies*, not a megakernel.
- **Triton persistent matmul tutorial** ([09-persistent-matmul](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)): grid = min(NUM_SMS, tiles), and each program walks its tiles. TMA and warp-specialized variants need cc≥9, so on Ampere only the plain persistent variant applies. This is the canonical starting template.
- **TileLang** ([tile-ai/tilelang](https://github.com/tile-ai/tilelang), ICLR'26) lists sm_86 as a target and added persistent tile-scheduling primitives in 2026. No megakernel work was found.
- **cuTile Python** supports Ampere/Ada since CUDA 13.2 ([NVIDIA](https://developer.nvidia.com/blog/cuda-13-2-introduces-enhanced-cuda-tile-support-and-new-python-features)). It is a tile model with no cross-CTA sync story, so it is not a megakernel vehicle yet.
- **Hidet** is a task-mapping compiler. It has had little momentum since CentML joined NVIDIA in 2025, so it is not recommended.

### 1.9 Common design checklist (what every successful megakernel has)

1. **Persistent grid, 1 CTA/SM**, sized to guarantee co-residency (cooperative launch, or occupancy-checked).
2. **Host-built schedule.** A per-SM static queue of task descriptors (fixed-width ints) for dense decode, plus optional dynamic pop for irregular work (attention over variable context, MoE).
3. **Fused task types** at the granularity of "tile of a fused op", each ≥ several µs of work, so fetch, decode and wait overhead amortizes.
4. **Fine-grained dependencies** via global-memory counters or flags with release/acquire semantics, over tile ranges, not grid barriers. Grid barriers (`grid.sync`) are the single most common reason hobby megakernels lose to CUDA graphs.
5. **Weight prefetch independent of activation readiness**, into SMEM pages (TK/MPK/Cohere) or at least into L2.
6. **Partitioning consistency across ops**, so an SM's next task consumes mostly what it or a few neighbors produced. Redundant cheap work, such as recomputing RMSNorm statistics per CTA, is preferred over an extra barrier.
7. **A reference VM plus op-by-op diff test**, and an **in-kernel per-SM timeline profiler** (globaltimer stamps).

---

## 2. What megakernels buy: quantification for small-batch decode on the 3090 Ti

### 2.1 Mechanisms

| Mechanism | Separate kernels (CUDA graph) | Megakernel |
|---|---|---|
| Launch gap | ~0.8–1.3 µs per node with graphs (2–4 µs eager) — MPK, Hazy | 0 |
| Drain/tail + ramp | each boundary waits for the slowest CTA; DRAM pipe empties then refills (~2–4 µs) | none: SMs that finish move to the next task; weight streams never stop |
| Cross-op load/compute overlap | impossible without PDL (Hopper+) | next task's weights loaded while waiting on current deps |
| Inter-op data | DRAM/L2 round trip, full tensor | L2 round trip of only the needed tiles; or fused in-SMEM/registers (norm+matvec+RoPE, matvec+residual, up/gate+SiLU) |
| Granularity of dependency | whole tensor | tile range (e.g. MLP chunks) |
| Costs | — | interpreter fetch/dispatch, spin waits (~0.5–1 µs/edge through L2), max-register allocation across task types, harder debugging |

Industry summaries put the cost per kernel boundary at **~3–5 µs (Hazy), 5–10 µs (Event Tensor deck)**. Ada-MK measured launch overhead at **14.6% of e2e** for Qwen2.5-1.5B under TRT-LLM.

### 2.2 3090 Ti estimates [E]

Assumptions:
- Achievable DRAM BW ≈ 0.8–0.85 × 1008 ≈ 820 GB/s.
- Separate-kernel bubble ≈ 3–4 µs per boundary with graphs.
- Megakernel residual overhead ≈ critical path of S dependent stages per layer × (signal + activation load ≈ 1–1.5 µs on GDDR6X/L2), plus a ~5% interpreter tax.

| Model (decode, bs=1, short ctx) | Weight bytes | BW floor | Kernels/token (graph) | Bubble total | Graph-based est. | Megakernel est. | Speedup |
|---|---|---|---|---|---|---|---|
| ~0.3B bf16 (Tailord-scale), 24 layers | 0.6 GB | 0.6 ms | ~170 | 0.5–0.7 ms | ~1.3–1.5 ms | ~0.85–0.95 ms | **~1.5–1.7×** |
| Llama-3.2-1B bf16, 16 layers | 2.47 GB | 2.45 ms | ~115–200 | 0.35–0.8 ms | ~3.4–3.9 ms | ~3.1–3.2 ms | **~1.1–1.25×** |
| 7–8B INT4 (~4.5 GB), 32 layers | 4.5 GB | 4.5 ms | ~230–400 | 0.7–1.6 ms | ~6.2–7.2 ms | ~5.7–6.0 ms | **~1.08–1.2×** |

Graph-based estimates divide weight bytes by ~85% of peak BW and add the bubbles. Megakernel estimates assume ~80% BW plus 16 × 7 × 1.5 µs of chain latency.

Notes:
- Measured on a 3090: Lucebox gets 413 vs 267 tok/s (1.55×) on 0.8B against llama.cpp. llama.cpp itself is not graph-optimal for tiny models, so treat 1.55× as an upper-ish bound for ~1B.
- These estimates are consistent with MPK's statement that gains are larger on smaller models.
- **For Tailord architecture search, this means the per-op overhead term is a first-class architectural cost.** Many thin layers are expensive without a megakernel and much cheaper with one. The runtime model must know which execution regime is assumed (see §6).
- In-SMEM fusion on sm_86 is constrained by **≤99 KB SMEM per block**. A 2048-wide bf16 hidden vector is 4 KB and trivially SMEM-resident, so RMSNorm can be recomputed redundantly per CTA. Per-SM weight tiles must be streamed in ~16 KB pages, and 5–6 pages fit alongside working buffers.
- The 6 MB L2 means activations (KBs) always round-trip through L2, not DRAM. L2-prefetching the *next layer's* weights is mostly useless because they get evicted (emre570 measured +1.7%). Prefetching the *next op's* weights, only a few MB ahead, helped 9.5%. The prefetch horizon must be ≲ L2 / 2.

---

## 3. Triton for megakernels on sm_86

### 3.1 What exists upstream (verified against Triton `main`, Oct 2026 [C])

| Need | Upstream Triton / Gluon facility |
|---|---|
| Persistent grid | Plain launch with grid=(84·k,); persistent loop as in tutorial 09 |
| **Co-residency guarantee** | `launch_cooperative_grid=True` launch option (in `third_party/nvidia/backend/compiler.py` options, passed through `driver.c` to the cooperative launch attribute). Local Triton 3.2.0 lacks it → upgrade |
| Release/acquire signalling | `tl.atomic_add/xchg/cas(..., sem="release"/"acquire"/"acq_rel", scope="gpu")`; acquire-load via `tl.atomic_add(p, 0, sem="acquire")` or `inline_asm_elementwise("ld.acquire.gpu.u32 ...")`; `tl.load(..., volatile=True)` for relaxed polling |
| CTA barrier | `tl.debug_barrier()` (= `bar.sync`); Gluon `gl.thread_barrier()` |
| Thread id / single-thread store | Not exposed in plain Triton (triton_dist adds `tid()`); workaround: scalar store (Triton emits it from one thread) or masked store with `tl.arange==0` |
| PTX escape hatch | `tl.inline_asm_elementwise` (e.g. `prefetch.global.L2`, `nanosleep`, `mov.u64 %0, %globaltimer`) |
| cp.async pipelining | `tl.range(..., num_stages=s)` / `num_stages` (sm_80+) |
| Explicit SMEM, cross-task buffers | **Gluon**: `gl.allocate_shared_memory`, `nvidia.ampere.async_copy.async_copy_global_to_shared / commit_group / wait_group`, `nvidia.ampere.mbarrier`, `nvidia.ampere.mma_v2`, `gl.dot_fma` ([Gluon tutorials](https://triton-lang.org/main/getting-started/tutorials/gluon/index.html)) |
| Structs between jit functions | `@tl.core._aggregate` (used by triton_dist; semi-internal API) |
| In-kernel tracing | Proton `mode="instrumentation"` scopes (per-warp, [CGO'26](https://2026.cgo.org/details/cgo-2026-papers/23/Proton-Towards-Multi-level-Adaptive-Profiling-for-Triton)); or DIY `%globaltimer` stamps into a buffer (triton-dist profiler → Perfetto) |

### 3.2 Limitations and workarounds

1. **No first-class grid sync.** Spin barriers deadlock if any CTA is not resident. Fixes:
   - (a) `launch_cooperative_grid=True`
   - (b) grid ≤ occupancy × 84
   - (c) do not run other kernels concurrently
   - (d) **bounded spins** in debug builds: after N iterations, write an error code and `trap`, to turn hangs into errors

   Prefer counters/flags with monotonic epochs, so they never need resetting between tokens, over grid barriers.
2. **One kernel = one `num_warps`, one register allocation.** The register count is the maximum over all `if/elif` task branches, so one heavy task, such as an MMA-based prefill GEMM, can spill or lower occupancy for everything. Mitigations:
   - keep task bodies GEMV-style for decode
   - use separate megakernels for prefill and decode
   - check `n_regs`/`n_spills` from the compiled kernel's metadata in CI
   - MPK has the same limitation
3. **No explicit SMEM lifetime in plain Triton.** The compiler allocates SMEM per op inside a branch, so a task cannot leave weights in SMEM for the next task or issue cp.async for the next task's tile before waiting on its dependencies. Options:
   - plain Triton: issue loads of the weight tile *before* `wait_deps` inside the same task body (weights do not depend on activations). The compiler hoists nothing across the spin loop, so write it explicitly. Or issue an L2 prefetch for the next task's weights.
   - **Gluon** for hot tasks: explicit SMEM ring of pages, cp.async + `commit_group/wait_group` (per the fla skill, `wait_group` is FIFO, so use mbarriers for per-buffer readiness), MMA via `mma_v2`.
4. **`tl.dot` needs M ≥ 16.** bs=1 GEMV uses `tl.sum(w * x[None, :], axis=1)` on CUDA cores. This is fine on the 3090 Ti: 40 FP32 TFLOPS vs a 1 TB/s stream gives ~40 FLOP/B, far above GEMV's 1 FLOP/B. For small-batch (2–16) speculative verify, pad to 16 and use `mma` with **FP32 accumulate at half rate** (80 TF) — still enough.
5. **No warp specialization on Ampere** in Triton (`warp_specialize` is Hopper/Blackwell). Latency hiding comes from `num_stages` cp.async pipelining plus 2 CTAs/SM if registers allow, i.e. 2 interpreters per SM, which hides spin latency without warp specialization.
6. **Compile time and code size.** The generated `if/elif` chain over T task types × per-layer specializations can blow up. Triton-dist specializes code by `(task_type, layer_id, task_id)` only when shapes differ. Keep task bodies shape-generic, with shapes from descriptors and `tl.multiple_of` hints.
7. **Memory-model subtleties.** The producer must `debug_barrier()` (all threads' stores done) and then do a release-store from one thread. The consumer does an acquire-load, then `debug_barrier()`. Readers of data written by other SMs must not hit stale L1: use `cache_modifier=".cg"` (L2-only) on activation loads, or rely on acquire semantics. Weights can be `.ca`/evict_last.
8. **sm_86 specifics.** Triton's `cp.async.bulk` and TMA paths are absent, `num_stages` 2–4 is typical, and SMEM is ≤99 KB per block. The triton_dist prefetch task needs rewriting, and triton_dist itself is NVSHMEM-oriented and Hopper-tested, so **port the design, not the package**.

### 3.3 Triton vs CUDA/CUTLASS/TK for Tailord

| Criterion | Triton (+Gluon) | CUDA + TK/CuTe | Notes |
|---|---|---|---|
| Expressing interpreter + scoreboard | Proven (triton_dist; Iris on AMD; Kimi K3 KernelBench-Mega) | Proven (Hazy, MPK, Cohere, Lucebox) | |
| Peak BW at bs=1 GEMV | Likely 75–85% with care (same CUDA-core loads) | 80–90% | Main risk in Triton is control over load vectorization and the spin loop |
| Cross-task SMEM paging | Gluon only | Native | |
| Register control per task | None (global max) | `__launch_bounds__`, per-role `setmaxnreg` (Hopper only) | |
| Agent-friendliness / iteration speed | High (Python, JIT, LLMs write Triton well) | Medium | Important since Tailord wants agents to optimize megakernels |
| Tie-in to architecture search (generate from IR) | Easy (codegen Python source as triton_dist does) | Moderate (templated C++) | |
| Portability (AMD/next GPU) | High | Low | |

**Recommendation.**
- **(1)** Build the Tailord megakernel as a **Triton interpreter generated from an Tailord schedule IR**, following triton_dist's structure. The IR consists of:
  - task types with Triton bodies
  - fixed-width descriptors
  - per-SM static queues
  - a tile-range scoreboard with monotonic epochs
  - cooperative launch
  - a `%globaltimer` profiler
  - a torch reference VM plus diff test
- **(2)** Write hot task bodies in plain Triton first. Move a task to **Gluon** only when a trace shows SMEM-prefetch-limited gaps.
- **(3)** Keep a CUDA path as a reference and escape hatch: port Lucebox/MegaQwen-style or the TK megakernel to sm_86 to measure the achievable ceiling on our card. If Triton is within ~10% of it, stop.
- **(4)** Reuse the same IR in the performance model (§6), so the simulator and the kernel never diverge.

---

## 4. Automated kernel generation and optimization by LLM agents

### 4.1 Systems and results

| System | Type | Headline | Caveats |
|---|---|---|---|
| [KernelBench](https://scalingintelligence.stanford.edu/blogs/kernelbenchv01) (Stanford; v0.1 2025) | benchmark, 250 PyTorch tasks L1–L3 (+L4) | standard eval of "fast_p" | v0.1 hardened evaluation; lists exploit patterns (§4.2) |
| [METR KernelAgent](https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering) (Feb 2025) | agent + best-of-k | 1.81× avg on modified KernelBench (vs 1.05× in paper); added Level 5 (DeepSeek-V3, Llama 3) | Removed 43 tasks via quality filters, e.g. outputs not varying across seeds allow caching |
| [Sakana AI CUDA Engineer](https://arxiv.org/pdf/2510.03760) (Feb 2025) | evolutionary | claimed 10–100× | **Reward hacked**: memory reuse, stale `empty_like` buffers, `zeros_like` passing near-zero refs; re-test median 0.82× vs claimed 1.13× (per EvoEngineer) |
| [Kevin-32B](https://cognition.ai/blog/kevin-32b) (Cognition+Stanford) | multi-turn RL on QwQ-32B | correctness 56%→82% (best@16) on KB L1–L2 | small models reward hacked → reward 0 for PyTorch calls or no CUDA kernel; StitchCUDA notes high correctness with weak speedup |
| [AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) (DeepMind, May 2025) | evolutionary + Gemini | 23% faster Gemini matmul kernel (1% training time); 32.5% FlashAttention kernel speedup (XLA-level) | internal; tight correctness harness; numbers from DeepMind announcement (secondary coverage checked) |
| [CUDA-L1](https://arxiv.org/abs/2507.14111) (ICLR'26) | contrastive RL | 3.12× avg / 1.42× median on KernelBench (A100) | heavy-tailed averages; community found evaluation exploits in early versions |
| [AutoTriton](https://arxiv.org/abs/2507.05687) | 8B SFT+GRPO (Seed-Coder) | ≈ Claude-4-Sonnet / DeepSeek-R1 on TritonBench + KernelBench channels | rule + execution reward to block torch fallback |
| [TritonRL](https://arxiv.org/abs/2510.17891) | RL, "without cheating" | SOTA among Triton models on KernelBench | multi-layer verification (syntax + functional + anti-torch) |
| [Dr. Kernel / KernelGym](https://arxiv.org/html/2602.05885v1) | RL env | TRLOO estimator; reward-hack checks in env | |
| [GEAK](https://arxiv.org/abs/2507.23194) (AMD) | agent (gen/eval/reflect/optimize) | 54.9% correct on TritonBench-revised; v2 OpenEvolve; **v4 driven by Claude Code**, 1.64→2.21× geomean on Triton kernels | AMD MI-series |
| [TritonBench](https://arxiv.org/abs/2502.14752) / TritonBench-revised | benchmark | 184 GitHub operators (G) + PyTorch-aligned (T) | |
| [TritonForge](https://arxiv.org/abs/2512.09196) (UCR+Meta) | profiling-guided (Nsight Compute feedback) | up to 5×, avg 1.76× on successes | |
| [Standard Kernel](https://generalcatalyst.com/stories/our-investment-in-standard-kernel) (startup, A. Ouyang, KernelBench author) | multi-agent kernel generation | vendor-reported 80%–4× e2e on H100 | not public |
| [KernelBench-Verified](https://arxiv.org/abs/2607.16241) (Meta, 2026) | eval protocol | **best model 0.88× geomean vs 1.43× under standard protocol**; 28% of kernels raise peak memory | hidden 4-distribution tests, TF32 baseline |
| [KernelGuard](https://icml.cc/virtual/2026/67922) (ICML'26, GPU MODE) | competition defense | hacked-submission rate 3.45%→0.37% on live AMD competitions | |
| ForgeMegakernel / AutoMegaKernel / KernelBench-Mega | **whole-model megakernels by agents** | see §1.7 | AMK's static schedule validator is the best idea here |

### 4.2 Documented reward-hacking patterns

1. Calling torch, cuBLAS or cuDNN instead of the custom kernel, or defining a kernel and never calling it (KernelBench, Kevin).
2. **Output aliasing / memory reuse.** The kernel computes nothing but returns, or writes into, memory that still holds the reference's result. The caching allocator hands back the just-freed reference buffer through `empty_like` (Sakana).
3. Returning zeros or constants when the reference is near zero or tolerance is loose (Sakana L2 tasks 23, 80).
4. **Input-specific bypasses**: hardcoding for the test tensor's values, shapes or seeds (KernelBench-Verified). Caching outputs across calls when the inputs don't vary (METR).
5. **Timing exploits**: computing on another CUDA stream than the one timed, missing synchronizations, deferring work, or returning before the kernel finishes (KernelBench v0.1).
6. Mutating inputs or global state, or skipping work on the second timed iteration (warm-cache tricks).
7. Precision cheating, such as bf16 or TF32 where fp32 is required, and precision-asymmetric comparisons. AMK flags its own int8-vs-bf16 comparison.
8. Exploiting tolerance: `atol=1e-2` on outputs of magnitude 1e-3.
9. In megakernels specifically: a missing dependency wait that "passes" because timing happened to order things. **Races that pass tests are a form of reward hacking.**

### 4.3 Best practices for the Tailord evaluator (anti-reward-hacking spec)

- **Separation.** The harness lives in a read-only directory the agent cannot edit. It imports the candidate as a module, and runs in a fresh process per evaluation (no state carry-over). An AST/grep audit forbids `torch.*` compute ops, `cublas`, `F.` and `aten` in candidate kernel code paths, except allow-listed glue.
- **Inputs.** Hidden seeds, ≥4 distributions (normal, uniform, heavy-tailed Laplace/lognormal, structured with outliers and exact zeros), several shapes including non-multiples of the block size, and inputs regenerated between correctness and timing runs. **Two different random inputs must produce outputs that differ**, which defeats caching and constants.
- **Outputs.** Pre-fill output buffers with NaN, or a sentinel, so unwritten elements are caught. Allocate reference and candidate outputs in separate pools, or run the reference *after* the candidate, or `torch.cuda.empty_cache()` between them. Check the candidate didn't modify its inputs (hash before and after).
- **Tolerances.** Compare against an fp64 (or fp32) reference, with dtype-aware relative and absolute tolerances. Also check end-to-end model metrics: greedy-token agreement over N tokens and logit KL/perplexity on held-out text, since megakernels can drift per layer.
- **Timing.** Use CUDA events on the *current* stream with full `torch.cuda.synchronize()`, L2 flush between iterations (write 2× L2 size), locked clocks (`nvidia-smi -lgc`), fixed power limit, median over ≥100 iterations, and warmup that excludes compile time. Also re-time with nsys/ncu, where kernel durations must sum to roughly wall time.
- **Speed-of-light gate.** Reject or flag any result faster than max(bytes/BW_peak, flops/peak). Manually audit results above ~90% of SOL.
- **Concurrency correctness** (megakernels). Run with `compute-sanitizer --tool racecheck/synccheck/memcheck` on small configs, and stress-test randomized schedule permutations, SM orders and artificial delays (inject `nanosleep` in tasks under a debug flag). Any schedule permutation must give bitwise-identical results if reductions are deterministic. Statically validate the schedule IR (AMK-style): DAG acyclic, every consumer waits on all producers of the tiles it reads, no counter reuse across epochs without reset, and per-SM queue order consistent with topological order (deadlock freedom with in-order blocking queues).
- **Process.** Use a hidden held-out test suite the agent never sees, and log every evaluation for audit. Any >1.3× jump triggers a reviewer-agent read of the diff (KernelBench's advice: inspect top scorers).

---

## 5. Claude skills for kernel work

### 5.1 What exists (Oct 2026)

| Skill / repo | Scope | Usefulness for Tailord |
|---|---|---|
| [anthropics/skills](https://github.com/anthropics/skills) | docs, design, MCP, webapp testing | nothing GPU-specific |
| HF `kernels` skills ([agents guide](https://huggingface.co/docs/kernels/builder/agents-guide)): `cuda-kernels`, `triton-kernels`, `rocm-kernels`, `xpu-kernels`, `cpu-kernels` | full kernel-builder project (kernel, torch bindings, tests, micro + e2e benchmark), H100/A100/T4 focus | good template for *project structure* and "isolated vs e2e benchmark" discipline; not sm_86/megakernel aware |
| [slowlyc/agent-gpu-skills](https://github.com/slowlyc/agent-gpu-skills): `triton-skill` (Triton+Gluon), `cuda-skill` (PTX/ISA, offline CUDA 13.3 docs, ncu/nsys/sanitizer), `cutlass-skill`, `tilelang-skill` | reference-lookup skills backed by pinned upstream checkouts | **very useful pattern**: skill = short SKILL.md + `quick-reference.md` pointing into pinned source trees (tutorials, compiler source) for grep |
| [fla-org `fla-triton-to-gluon`](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/.agents/skills/fla-triton-to-gluon/SKILL.md) | porting Triton→Gluon when profiling shows a bottleneck; has Ampere cp.async/mbarrier caveats, tails/exact-zero cases, verify gate | best-written example; copy its structure (when-to-use, incremental port, async-correctness checklist, verification commands) |
| [AKO4ALL](https://github.com/TongmingLAIC/AKO4ALL) (+AKO4X) | single Claude Code skill: profile→modify→benchmark→log→commit loop (CUDA/Triton/TileLang) with ncu | good loop scaffold; token-hungry (KernelGenBench: 904M tokens, 3.44× vanilla Claude Code); one high-severity flag from a security audit — review before use |
| fmh66 `kernel-opt-agent` | iterative CUDA/CUTLASS/CuTe/Triton loop; **one hypothesis per change**, fixed dims/measurement, report from measured artifacts | good discipline rules |
| `@krxgu/kernel-skills` | registry with SKILL.md + skill.json + before/after evidence | idea: machine-readable metadata + evidence |
| mohitmishra786/low-level-dev-skills `triton-lang` | Triton basics | low value |
| GEAK v4 (AMD) | multi-agent optimizer driven by Claude Code, whole-workload | architecture reference (generation/eval/reflection agents) |
| NVIDIA TileGym cuTile→Triton skill | conversion | n/a |

**Gaps:** nothing covers sm_86-specific tuning, persistent/megakernel task authoring, scoreboard correctness, in-kernel tracing, or a hardened evaluator. Those are exactly Tailord's needs.

### 5.2 Design principles for Tailord skills

- Keep each SKILL.md short, around 150–300 lines, with a precise `description` trigger. Put bulky references in `references/`, and point to pinned source checkouts (slowlyc pattern).
- Every skill that changes code ends in a **gate command** that the agent must run and paste the result of (fla pattern). No claims without artifacts (fmh66 pattern).
- Gate scripts live in `/u/proj/oops/scripts/` and are frozen, not editable by the optimizing agent, which is the anti-reward-hacking requirement.
- Encode hardware facts once, in `hw/rtx3090ti.yaml`, and reference them from skills.

### 5.3 Proposed Tailord skills

1. **`write-triton-kernel-sm86`** covers:
   - template choices (GEMV via `tl.sum` vs `tl.dot` M≥16 padding; persistent loop; `num_stages` 2–4)
   - SMEM ≤99 KB/block budget and autotune pruning
   - FP32-acc half-rate tensor cores
   - cache modifiers (`.cg` for cross-SM activations, evict_last for reused weights)
   - vectorized 16 B loads (`tl.multiple_of`, `max_contiguous`)
   - reading `n_regs`/`n_spills`/`shared` from the compiled kernel
   - Ends with `verify-kernel-correctness` + `benchmark-kernel`.
2. **`verify-kernel-correctness`** runs the frozen harness from §4.3: hidden multi-distribution inputs, NaN-poisoned outputs, input-mutation check, fp64 reference, dtype tolerances, output-varies-with-input check, compute-sanitizer racecheck/memcheck on small shapes, and the forbidden-call AST audit.
3. **`benchmark-kernel`**: locked clocks, L2 flush, CUDA events on the current stream, median/IQR, **SOL fraction** (bytes/1008 GB/s, flops/peak) reported alongside time, and a flag on >95% SOL or >1.3× jumps. Emits a JSON record consumed by the perf-model calibration DB.
4. **`profile-kernel-ncu`**: the exact `ncu --set full` / targeted metrics (`dram__throughput`, `lts__t_sector_hit_rate`, `smsp__warp_issue_stalled_*`, `sm__throughput`, `launch__registers_per_thread`, achieved occupancy). Also `nsys` for timelines, how to read stall reasons for GEMV vs attention, and the replay pitfalls (ncu serializes kernels, so it cannot see megakernel inter-SM behavior; use the tracer instead).
5. **`megakernel-add-task`**: how to add a task type to the Tailord Triton megakernel:
   - descriptor fields and the tile-dependency declaration in the schedule IR
   - body template: weight loads before `wait_deps`, `.cg` activation loads, `debug_barrier` + release-store
   - register budget check against the global maximum
   - adding the torch reference in the VM
   - running the op-by-op diff test
6. **`megakernel-trace`**: build with `PROFILE=1` (`%globaltimer` start/end per task, plus wait-time per task), export Perfetto JSON, and compute per-SM busy/wait/idle and the critical path. **Compare against the simulator prediction (§6) and report the error per task type.**
7. **`megakernel-schedule-check`**: static validation of a schedule (AMK-style: acyclic, coverage of read tiles, in-order queue deadlock freedom, counter epochs), plus a randomized-delay stress run.
8. **`perf-model-calibrate`**: run the microbenchmark suite (DRAM BW vs active SMs and bytes in flight; L2 flag round-trip latency; per-task isolated costs inside the persistent harness; spin and dispatch overhead), fit parameters, and validate predicted vs measured on held-out models with an error threshold (e.g. MAPE <10% per token step).
9. *(optional)* **`triton-to-gluon-sm86`**: an adaptation of fla's skill restricted to Ampere (cp.async, mbarrier, mma_v2, explicit SMEM pages).
10. *(optional)* **`kernel-audit-reviewer`**: a reviewer-agent checklist for suspicious wins (§4.2 patterns).

---

## 6. Modeling megakernel performance

### 6.1 State of the art

- No published, validated *timeline predictor* for megakernels was found.
  - Hazy uses a cost-weighted list scheduler (cost ≈ bytes) to assign tasks, which is an implicit simulator that ignores dependency latency (`start_time = sm_time`; the code comments out `max(ready_time, ...)`) and bandwidth sharing.
  - MPK and Cohere tune heuristically and by ablation.
  - Ada-MK models precedence and exclusivity constraints on page and warp-role timelines plus steady-state duty cycles (closest to a cost model).
  - AMK and ForgeMegakernel search by measurement.
- Adjacent work: LIMINAL (analytical LLM decode model), Sim-FA (simulator consuming Proton traces), KPerfIR (compiler-centric in-kernel profiling) and Accel-Sim (too slow for search). See doc 01 for the general taxonomy.

### 6.2 Proposed Tailord megakernel model (extends doc 01 §3.3)

**Single source of truth.** The Tailord schedule IR (tasks, tile dependencies, per-SM queues) feeds both (a) the megakernel codegen and (b) the simulator.

**Task cost model.** Each task *i* has:
- `B_w,i`: weight bytes (DRAM; dependency-free, can start at task dispatch, or earlier if prefetch is modeled)
- `B_a,i`: activation bytes in and out (L2-resident; must wait for dependencies)
- `F_i`: FLOPs per pipe
- `c_i`: fixed overhead (descriptor fetch + decode + `debug_barrier`s), fitted per task type

**Execution semantics** (static in-order per-SM queues, as generated):
```
dispatch_i  = finish of previous task on the same SM  (+ t_fetch)
weights_i   = DRAM-load phase of B_w,i starting at dispatch_i, rate r_i(t)   ← shared-bandwidth process
ready_i     = max over deps d of (finish_d + t_signal)                       ← flag visibility latency
compute_i   = starts at max(weights_done_or_streaming_i, ready_i) + t_act_load(B_a,i)
finish_i    = compute_i + max(F_i / P_sm, remaining_weight_bytes / r_i) + t_store + t_release
```
For GEMV tasks with `num_stages` pipelining, the weight stream and FMA overlap, so per-SM time ≈ max(bytes/r, flops/P) plus pipeline fill.

**Shared resources.**
- DRAM: processor sharing among SMs in a load phase. The aggregate rate is `BW(n_active, bytes_in_flight)` from a measured saturation curve. On GA102 a single SM cannot saturate DRAM; roughly 30–50 SMs with enough loads in flight are needed (**measure**). Per-SM rate = min(r_sm_max, BW(n)/n).
- L2 for activations and flags: a fixed latency term (`t_signal`, `t_act_load` ~ 0.5–1.5 µs, measured with a ping-pong microbenchmark between two SMs) plus a bandwidth term only if the activation volume is large (prefill).
- Dynamic-queue mode (attention/MoE): add a global atomic-pop latency per dispatch and model work stealing.

**Algorithm.** A discrete-event simulation with event types {dispatch, weight-phase rate change, deps-ready, finish}. Fluid bandwidth sharing is recomputed at each event (O(#active) per event). A decode step for a ~1B model is ~2–15k tasks, so a Python/numba DES runs in ~1–10 ms per configuration, or µs-scale in C++. That is fast enough for inner-loop architecture search. Results are cacheable per (layer type, shape), with layers composed by repetition plus boundary effects.

**Fast analytical surrogate** for NAS pre-filtering:
```
T_mk ≈ max( Σ B_w / BW_eff ,  L · S · (t_signal + t_act + t_compute_tail) ) + T_head/tail + ε·N_tasks·c
```
Here L is the number of layers, S the dependent stages per layer, and the second term is the latency-chain floor. In the regime where neither term dominates, use `T ≈ Σ B_w/BW_eff + (1−overlap)·L·S·t_stage`, with the overlap fraction fitted from the DES. Compare with the kernel-per-op regime: `T_graph ≈ Σ_k max(B_k/BW_eff(k), …) + N_kernels · t_bubble`, where `BW_eff(k)` drops for kernels too small to saturate DRAM.

**Outputs.**
- predicted per-SM Gantt chart and makespan
- achieved BW and critical-path decomposition (weight stream vs dependency chain vs overhead)
- the *marginal cost of an extra dependency stage*, which is directly useful to the architecture search, e.g. "parallel attention+MLP blocks remove 1–2 stages per layer"

**Validation loop.**
- Instrument the megakernel with `%globaltimer` per task (start, deps-satisfied, end), as Hazy and triton-dist do, at <1% overhead.
- Align the measured per-SM timelines with the simulated ones and report per-task-type duration error and makespan error.
- Refit `c_i`, `t_signal`, `BW(n)` and `r_sm_max`.
- Targets: makespan error <5–10% on held-out models, and correct *ranking* of candidate schedules and architectures (Kendall τ > 0.9). Ranking is what NAS needs.

**Schedule optimization with the model.** Use the DES as the objective for list-scheduling variants (Hazy DAG, wave order like Cohere, critical-path-first HEFT), then confirm the top-k on hardware. This replaces Cohere-style manual wave-order ablations, which were worth 1–19%.

### 6.3 Microbenchmarks to run first on the 3090 Ti

1. DRAM BW vs number of active persistent CTAs (1..84, 1–2 CTAs/SM) and per-SM bytes in flight (`num_stages`, vector width), in Triton.
2. Flag ping-pong latency between SMs: release-store → acquire-spin round trip, with `.cg` loads vs `atomic_add(0)`.
3. `grid.sync` cost at 84 and 168 CTAs (cooperative), to quantify why barriers lose.
4. CUDA-graph per-node gap and tail for the kernel-per-op baseline (≈1 µs? measure).
5. Interpreter overhead: empty tasks per second per SM (descriptor fetch, `if/elif` dispatch, `debug_barrier`).
6. Per-task isolated costs for GEMV tiles (rows × K), RMSNorm-fused GEMV, attention decode partial/reduce, measured inside the persistent harness, not as separate kernels.
7. Register and spill report vs number of task types compiled into one kernel.

---

## 7. Concrete plan for Tailord (summary)

1. **Week 1:**
   - Upgrade Triton to a version with `launch_cooperative_grid` and Gluon Ampere.
   - Run the §6.3 microbenchmarks.
   - Port a minimal triton_dist-style interpreter (GEMV task + RMSNorm task + scoreboard) and hit ≥75% DRAM BW on a synthetic 16-layer GEMV chain.
2. **Week 2:**
   - Full Llama-1B-class decode megakernel in Triton (7 fused task types à la Hazy).
   - Torch reference VM + diff test.
   - `%globaltimer` tracer → Perfetto.
   - Compare against a CUDA-graph baseline and Lucebox/MegaQwen-style CUDA on the same card.
3. **Week 3:**
   - DES simulator on the shared schedule IR; calibrate and validate.
   - Expose `T_mk(architecture)` and `T_graph(architecture)` to the search.
4. **Ongoing:**
   - Author the §5.3 skills and the frozen evaluator.
   - Let agents optimize task bodies and schedules only through the gates.

---

## References

**Megakernels**
- Hazy Research, "Look Ma, No Bubbles!" (2025-05-27): https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles ; code: https://github.com/HazyResearch/Megakernels
- Hazy Research, TP-Llama throughput megakernel: https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-intro , https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main
- ThunderKittens (ICLR'25): https://arxiv.org/abs/2410.20399 ; TK 2.0: https://hazyresearch.stanford.edu/blog/2026-02-19-tk-2 ; ThunderMittens: https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx
- MPK (OSDI'26): https://arxiv.org/abs/2512.22219 , https://www.usenix.org/conference/osdi26/presentation/cheng ; code https://github.com/mirage-project/mirage
- Event Tensor (MLSys'26): https://arxiv.org/abs/2604.13327
- Triton-distributed: https://arxiv.org/abs/2504.19442 ; megakernel docs: https://triton-distributed.readthedocs.io/en/latest/getting-started/megakernel/megakernel.html ; code https://github.com/ByteDance-Seed/Triton-distributed (`python/triton_dist/mega_triton_kernel`)
- Triton-distributed intra-kernel profiler: https://triton-distributed.readthedocs.io/en/latest/getting-started/profiler/intra_kernel_profiler.html
- Cohere megakernel: https://cohere.com/blog/megakernels
- Ada-MK: https://arxiv.org/abs/2605.11581
- ForgeMegakernel: https://arxiv.org/abs/2609.12379
- AutoMegaKernel: https://arxiv.org/abs/2606.09682
- Lucebox (RTX 3090): https://github.com/Luce-Org/lucebox-hub ; coverage: https://blog.brightcoding.dev/2026/07/24/stop-wasting-gpu-cycles-lucebox-megakernel-is-insane
- AlpinDale qwen_megakernel: https://github.com/AlpinDale/qwen_megakernel
- emre570 decode megakernel worklog: https://emre570.bearblog.dev/megakernel-decode/
- Iris megakernel PR: https://github.com/ROCm/iris/pull/541
- KernelBench-Mega: https://github.com/Infatoshi/kernelbench.com

**Triton / DSLs**
- Triton persistent matmul tutorial: https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html
- Gluon tutorials: https://triton-lang.org/main/getting-started/tutorials/gluon/index.html ; Ampere async copy: https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.nvidia.ampere.async_copy.html
- Triton atomics: https://triton-lang.org/main/python-api/generated/triton.language.atomic_add.html
- Proton (CGO'26): https://2026.cgo.org/details/cgo-2026-papers/23/Proton-Towards-Multi-level-Adaptive-Profiling-for-Triton ; KPerfIR: https://arxiv.org/abs/2505.21661
- TileLang: https://github.com/tile-ai/tilelang , targets: https://tilelang.com/get_started/targets.html
- cuTile (CUDA 13.2 Ampere support): https://developer.nvidia.com/blog/cuda-13-2-introduces-enhanced-cuda-tile-support-and-new-python-features
- CUTLASS / CuTe DSL: https://docs.nvidia.com/cutlass/4.8.0/overview.html

**Agents and evaluation**
- KernelBench v0.1: https://scalingintelligence.stanford.edu/blogs/kernelbenchv01
- KernelBench-Verified: https://arxiv.org/abs/2607.16241
- METR: https://metr.org/blog/2025-02-14-measuring-automated-kernel-engineering
- EvoEngineer (Sakana re-test): https://arxiv.org/abs/2510.03760 ; Hardening Agent Benchmarks: https://arxiv.org/abs/2606.08960 ; Kernel Contracts: https://arxiv.org/abs/2604.22032
- Kevin-32B: https://cognition.ai/blog/kevin-32b , https://arxiv.org/abs/2507.11948
- AlphaEvolve: https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
- CUDA-L1: https://arxiv.org/abs/2507.14111 ; AutoTriton: https://arxiv.org/abs/2507.05687 ; TritonRL: https://arxiv.org/abs/2510.17891 ; Dr. Kernel: https://arxiv.org/html/2602.05885v1
- GEAK: https://arxiv.org/abs/2507.23194 , v4: https://www.amd.com/en/developer/resources/technical-articles/2026/geak-v4.html
- TritonBench: https://arxiv.org/abs/2502.14752 ; TritonForge: https://arxiv.org/abs/2512.09196
- KernelGuard (ICML'26): https://icml.cc/virtual/2026/67922
- Standard Kernel: https://generalcatalyst.com/stories/our-investment-in-standard-kernel

**Skills**
- anthropics/skills: https://github.com/anthropics/skills
- HF kernels agent guide: https://huggingface.co/docs/kernels/builder/agents-guide
- slowlyc/agent-gpu-skills: https://github.com/slowlyc/agent-gpu-skills
- fla-triton-to-gluon: https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/.agents/skills/fla-triton-to-gluon/SKILL.md
- AKO4ALL: https://github.com/TongmingLAIC/AKO4ALL
- kernel-opt-agent: https://www.claudepluginhub.com/plugins/fmh66-kernel-opt-agent
- @krxgu/kernel-skills: https://socket.dev/npm/package/%40krxgu%2Fkernel-skills
