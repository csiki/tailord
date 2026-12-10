# Tailord 3090 Ti profiling → simulator calibration → megakernel optimization

Goal: measure the 3090 Ti once and thoroughly, fit `hw.GPU` + `sim3` to it, then design and tune megakernels by
**querying the simulator** (seconds) instead of running on the card (minutes to hours). Go back to the GPU only for
the experiments the model is least sure about.

```
microbenchmarks ──► fit_hw ──► hw_measured.json ──► sim3 (per-SM, multi-pipe) ──► mk_opt (sens / search / propose)
      ▲                              ▲                    │                              │
      │                              └── calib (residual) ◄── mk_proto traces ◄──────────┘ (active learning)
      └── ncu / nsys counters explain any mismatch (bytes, pipe %, stalls, occupancy limiters)
```

## What is measured (and which simulator constant it sets)

| Bench | Measures | Sets |
|---|---|---|
| `micro_cuda timers` | globaltimer resolution, real SM clock | `clock_hz`, trace resolution |
| `micro_cuda latency` | pointer chase L1 / L2 / DRAM cycles | Little's-law in-flight needs |
| `micro_cuda smem` | smem B/clk/SM vs stride (bank conflicts) | dequant/LUT staging cost |
| `micro_cuda pipes` | mma bf16/f16→f32, f16→f16, s8; FFMA, HFMA2, IMAD, LOP3, PRMT, I2F, EX2, LDG, LDS rates vs warps | `tc_flops_fp32acc`, `cuda_flops`, per-op costs |
| `micro_cuda pipes (mix)` | two warp roles in one CTA → measured overlap of every pipe pair | `iss_cuda`, `iss_tc`, `iss_byte` (sim3 issue model) |
| `micro_mem stream` | BW vs #SMs × bytes in flight × warps × stages | `eta_stream`, `cap_sm`, knee |
| `micro_mem tasks` | BW vs task size (4 KB–256 KB tiles) | per-task fill overhead → `t_task`, tile size |
| `micro_mem gather / l2 / write` | random rows, L2 BW vs footprint, store BW | expert/Engram row cost, L2 residency budget |
| `micro_ops launch / sync` | eager vs graph launch; ring hop + grid barrier via L2 atomics | `t_launch`, `t_sync` |
| `micro_ops gemv` | bf16/int8/int4/int3/LUT3 (gather vs select) × n=1..16 × FMA vs tensor-core × tiles | decode cost per format, BW efficiency, crossover n* |
| `micro_ops moe` | k active experts gathered by id, expert size | small-tile efficiency |
| `micro_ops attn` | split-K flash-decode, GQA, KV int8/bf16, 1k–128k | `attn_eff(ctx)` |
| `micro_ops deltanet` | gated-delta step: state streamed vs resident, bf16/fp32, dk 64–256 | DeltaNet cost, on-chip state benefit |
| `micro_pcie` | H2D, zero-copy row gather from pinned host RAM, CPU gather, overlap with decode | Engram lookup cost / hiding |
| `mk_proto` | runs the **sim's own task graph** as a persistent Triton megakernel, per-task globaltimer/smid trace | in-situ `t_task`, `t_sync`, prefetch effect, sim error |
| `compile_check` | offline sm_86 compile: regs, spills, smem, CTAs/SM, SASS histogram | occupancy, residency (deadlock guard), static issue mix |

## Hooks used

- **In-kernel** (`tl_hooks.py`): `%globaltimer` (ns, global), `%clock64` (cycles, per SM), `%smid`, release/acquire atomics, per-task trace slots → Perfetto JSON (`mk_trace.py`, measured and simulated tracks side by side).
- **NVML** (`common.Nvml`): SM/mem clock, power, temperature, throttle reasons sampled at 200 Hz during every measurement; throttled samples are dropped by the fitter.
- **Nsight Compute** (`ncu_tools.py`): metric sets for DRAM, L2, L1, occupancy limiters, pipe utilization, FLOP counts, 18 stall reasons, SASS-level stall sampling (`--set full --import-source`). Always `--clock-control none`.
- **Nsight Systems**: timeline plus GPU Metrics Sampling (SM active, tensor active, DRAM BW over time). This is the only counter view that is time-resolved inside one megakernel launch.
- **Static analysis** (`compile_check.py`): ptxas `-v` and nvdisasm with no GPU. It rejects spilling or low-occupancy variants before they run.

## Order

1. `sudo ./env_setup.sh` (clock lock, counter permissions, no display on the card).
2. `./run_all.sh` (or `QUICK=1 ./run_all.sh` for a first pass).
3. Gates (`calib.py`):
   - L1: primitive fit residual < 5 %.
   - L2: synthetic megakernel chains, sim within 8 %.
   - L3: real Tailord graphs, sim within 10 % and Spearman > 0.9.
   - Search results are trusted only after L3 passes.
4. `mk_opt.py sens` ranks which constants matter. Today, unmeasured: `eta_stream` −0.85, tensor-core rate −0.15, everything else < 0.03.
5. `mk_opt.py search` / `propose` → run the proposed `mk_proto` commands → `fit_hw` → `calib --refresh` → repeat until the predicted winner stops changing.

## CPU-only checks (already pass here)

`python selftest.py` (fitter recovers known constants), `TRITON_INTERPRET=1 python test_kernels.py` (all formats, DeltaNet,
attention numerically correct), `python compile_check.py` (all kernels compile for sm_86), `python mk_proto.py --check-only`
(task tables deadlock-free).
