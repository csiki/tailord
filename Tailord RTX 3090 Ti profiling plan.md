# Tailord: RTX 3090 Ti profiling plan

Oct 30, 2026 · @Viktor Toth

## Goal

Profile Vik's own RTX 3090 Ti end to end and fit the Tailord simulator to it, so any architecture variant can be priced in milliseconds instead of being built and run.

Today four of the simulator's constants are assumptions: DRAM streaming efficiency (0.87), per-SM read rate (24 GB/s), cross-SM sync (1.0 µs) and per-task setup (0.8 µs). The architecture ranking is most sensitive to these. Measured values turn the search from "plausible" into "calibrated to this card", which is the precondition for a model whose inference pipeline is tailored to the operations the card actually runs well.

## What to measure

Every primitive is measured as a curve over concurrency, not a single number, with clocks and power logged alongside.

| Pipe | Measurement | Sweep | Feeds simulator term |
| --- | --- | --- | --- |
| DRAM | streaming read and write bandwidth | active SMs 1–84, bytes in flight per SM, cp.async stages, access size | stream efficiency, per-SM read rate |
| DRAM | gather bandwidth (random rows) | row size 256 B–64 KB | routed-expert and KV gathers |
| L2 | hit bandwidth and latency; persisting-window size | working set 1–6 MB | activations, resident state |
| L2 | atomic and flag round trip (release/acquire) | 1–84 SMs waiting | cross-SM sync |
| Shared memory | bandwidth, bank conflicts, cp.async pipeline depth | tile shapes, stages 1–4 | prefetch pages, tile size |
| Tensor cores | mma.sync throughput per dtype (FP16/BF16 with FP32 acc, INT8) | warps per SM, n = 1–8 tokens | verify, attention |
| CUDA cores | FMA and integer throughput; dequant cost per weight for int3/int4 and trellis codes | weights per thread | GEMV decode, state update, resident core |
| Issue slots | concurrent pipes on one SM: streaming warps + tensor warps + CUDA warps | warp mix per SM | co-scheduling (new simulator) |
| Registers | usable register file for persistent state across a megakernel | state size per SM | on-chip state budget |
| Launch | kernel launch and CUDA-graph replay overhead | kernels per graph | baseline runtime |
| Power/clock | sustained SM and memory clocks under mixed load at 450 W | DRAM-only, tensor-only, both | clock derating |
| PCIe / host | H2D/D2H bandwidth; i9-12900 DDR5 read bandwidth | transfer size | later offload work |

## End-to-end anchors

Real runs that the composed simulator must reproduce, all at batch 1 and logged with per-kernel Nsight traces.

| Run | Why | Contexts |
| --- | --- | --- |
| Qwen3-8B (dense), llama.cpp | dense path, KV scaling | 4k, 32k, 128k |
| Qwen3-30B-A3B (MoE), llama.cpp | routed experts, routing bubble | 4k, 32k, 128k |
| Qwen3.6-35B-A3B (DeltaNet hybrid) | our layer types, state traffic | 4k, 32k, 128k |
| gpt-oss-20b | head dim 64, the case we predict worst | 4k, 32k |
| QTIP 2/3/4-bit Llama-2-7B | vector-quantized decode cost | 4k |
| Hazy-style Llama-3.2-1B megakernel | megakernel mode, prefetch, sync | 4k |
| Our own Triton task bodies | expert GEMV at n = 1/3/8, flash-decode, DeltaNet step | per op |

The megakernel run matters most: every Tailord number assumes megakernel execution, and today it is anchored only on published H100/B200 results.

## Fitting and acceptance

Primitives are fitted first, then held fixed while composed runs are predicted. Anything fitted on an end-to-end run is reported as fitted, never as validated.

- [ ] Each primitive curve repeatable within 2% across runs, with clocks pinned and logged
- [ ] Streaming read reaches at least 90% of 1,008 GB/s; the measured value replaces the 0.87 assumption
- [ ] Per-op predictions within 10% on held-out shapes
- [ ] End-to-end decode within 8% on held-out models and contexts; gpt-oss kept as a stress case
- [ ] Rank correlation of at least 0.9 across candidate schedules, which matters more than absolute error
- [ ] Re-fit after every driver or Triton upgrade; versions stored with each fit

## How it feeds the search

&#91;embedded content: measure, fit, search, build loop\]

The fitted simulator prices every candidate in milliseconds. Small proxy trainings score quality. Only the top few become real Triton megakernels, and their measured speed goes back in as new anchors, so each round makes the model of the card more exact.

## Profiling hooks

| Hook | Gives | Used for |
| --- | --- | --- |
| In-kernel %globaltimer, %clock64, %smid + per-task trace buffer | per-task start/end/wait on the real SM, ns resolution | megakernel timeline vs sim3, in-situ sync and setup costs |
| L2 release/acquire atomics (ring, barrier) | cross-SM flag latency | t\_sync |
| NVML at 200 Hz | SM/mem clock, power, temp, throttle reasons | reject throttled samples, clock derating |
| Nsight Compute metric sets | exact DRAM/L2 bytes, pipe utilisation, 18 stall reasons, occupancy limiters, per-SASS stall samples | explain any sim miss |
| Nsight Systems + GPU Metrics Sampling | SM-active, tensor-active, DRAM BW over time | the only counter view inside one long megakernel |
| Offline compile (ptxas -v, nvdisasm) | regs, spills, smem, CTAs/SM, SASS mix, no GPU needed | reject spilling variants; residency guard against persistent-kernel deadlock |

## Implemented scripts (oops/profiling)

| Script | Measures / does |
| --- | --- |
| micro\_cuda.py | timers, latency ladder, smem banks, mma bf16/f16/s8 and ALU/SFU rates, pipe-pair overlap matrix |
| micro\_mem.py | stream BW vs SMs and bytes in flight, BW vs task size, gather, L2, writes |
| micro\_ops.py | GEMV bf16/int8/int4/int3/LUT3 x n=1..16 x FMA vs tensor core x tiles; MoE tiles; flash-decode 1k–128k; DeltaNet streamed vs resident; launch; sync |
| micro\_pcie.py | H2D, zero-copy Engram row gather, CPU gather, overlap with decode |
| mk\_proto.py | runs the simulator's own task graph as a persistent Triton megakernel, traced per task, Perfetto export with the sim prediction alongside |
| fit\_hw.py | all results to hw\_measured.json (constants + curves + fit residuals); hw.measured() loads it |
| calib.py | gates L2/L3, residual model only if it beats bias-only in leave-one-out |
| mk\_opt.py | sens (measurement priority), search (megakernel knobs), propose (next GPU runs) |
| ncu\_tools.py, compile\_check.py, run\_all.sh | counter passes, static analysis, the whole campaign unattended |

Verified without a GPU: fitter recovers known constants within 1–3%; every kernel is numerically correct in the Triton interpreter; all 59 kernel variants compile for sm\_86; megakernel task tables are deadlock-free.

## Megakernel optimization loop

1. Measure primitives, fit, and run the gates.
2. `mk_opt sens` ranks constants by elasticity of step time. Today: stream efficiency −0.85, tensor-core rate −0.15, everything else under 0.03.
3. `mk_opt search` sweeps lanes, prefetch page, tile bytes, tasks per op and parallel blocks on a 2-unit proxy, then confirms the top configs on the full graph.
4. `mk_opt propose` picks exploit and explore runs for the 3090 Ti. Their traces feed the refit; repeat until the predicted winner stops changing and is within 5% of measured.

## Findings so far (offline)

- Prefetch matters: no prefetch costs about 10%. Tiles of 128 KB cost about 18%. The current default (3 lanes, 64 KB page, 32 KB tiles) is within 1% of the best proxy config.
- The LUT3 megakernel needs 197 registers, so only 2 CTAs fit per SM. With 3 lanes the spin-waits would deadlock. Cap registers at 160 (`maxnreg`), or run 2 lanes.
- Several FMA-path GEMV tiles at n=4 / BN64 spill. The tensor-core path doesn't. This supports doing verify on tensor cores.
- Flash-decode needs 8 warps to avoid spills, which leaves 1 CTA per SM. Tune the KV block size on the card.

## Order of work

1. Scripts written and CPU-verified (done).
2. On the 3090 Ti: `sudo ./env_setup.sh`, then `QUICK=1 ./run_all.sh` (\~30 min), then the full `./run_all.sh` (3–5 h unattended).
3. Check the gates in calib.py; fix the simulator where L2/L3 fail.
4. End-to-end anchors (llama.cpp models above) with nsys traces.
5. Rerun the Tailord architecture searches on measured constants; iterate mk\_opt propose ↔ mk\_proto.

The 3090 Ti should run in a separate machine or with the A6000 idle, so PCIe sharing and heat don't skew the numbers.
