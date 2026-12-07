# GPU·viz: what a model actually does on the RTX 3090 Ti

*2026-11-05, updated 2026-11-06 (v2: attention/prologue model, exact aten shapes, L2 map, SM panel, 35B MoE). Code: `oops/gpuviz/`, `scripts/gpuviz/`, web app `webapp/gpuviz/`. Data: `data/gpuviz/<tag>/`.*

```bash
# 1. capture a model run (nsys + per-CTA PTX trace, then a clean un-instrumented run for timing); ~4 min, GPU 1
.venv/bin/python scripts/gpuviz/capture.py --tag 4b_int8 --precision int8 --qckpt none --depth 4096 --with-clean
# 2. build the bundle; the simulator is trained on OTHER captures only (cross-validation)
.venv/bin/python scripts/gpuviz/build.py --tag 4b_int8 --train-tag 4b_int8_d2k,4b_int8_d8k
# 3. serve (already running as user unit oops-gpuviz-web) and open http://127.0.0.1:8765/
.venv/bin/python scripts/gpuviz/serve.py --port 8765
# 1b. exact shapes of every aten / Triton op in the prefill + standalone microbenchmark of each aten op (~1 min)
.venv/bin/python scripts/gpuviz/shapes.py --tag 4b_int8 --depth 4096
# hardware reverse-engineering microbenchmarks (CTA dispatch order, per-SM / per-GPC bandwidth, L2 slices)
.venv/bin/python scripts/gpuviz/topo.py && .venv/bin/python scripts/gpuviz/topo_gpc.py && .venv/bin/python scripts/gpuviz/topo_l2.py
```
URL parameters: `?ds=4b_int8_d8k&sc=prefill&t=101500000&pin=20&mode=simulated&ins=1` (dataset, scenario, time in ns,
pinned SM, measured/simulated, open the insights table). Keys: space = play/pause, ← → = previous/next kernel, Home,
`i` = insights.

## 1. The card, reconstructed

Sources: **W** = NVIDIA GA102 whitepaper v2; **CG** = CUDA programming guide (CC 8.6); **S** = Sun et al., *Dissecting
Tensor Cores* (TPDS'23, GA10x numbers); **M** = measured on this card (`hw/3090ti/constants.yaml`,
`data/measurements/unlock`, `data/gpuviz/topo/`). The machine-readable model is `oops/gpuviz/hw.py`.

| Level | Structure | Rates / sizes | Src |
|---|---|---|---|
| Chip | GA102-350, full die: 7 GPC × 6 TPC × 2 SM = 84 SM; 10752 CUDA cores, 336 tensor cores, 84 RT cores, 112 ROPs, 28.3 B transistors, Samsung 8N | base 1560 / boost 1860 MHz; ~2.0 GHz observed unlocked; 450 W | W, M |
| GPC | raster engine, 2 ROP partitions × 8, 6 TPCs (PolyMorph each). **Measured: GPC = ⌊smid/2⌋ mod 7** (TPCs are numbered round-robin over GPCs) | **GPC → L2 crossbar port ≈ 447 GB/s** (12 SMs of one GPC saturate at 447 GB/s of L2 reads; any 12 SMs spread over GPCs reach 705) | M |
| TPC | 2 SMs; smid 2k, 2k+1 | — | M |
| SM | 4 SMSP partitions, 128 KB L1/shared (shared ≤ 100 KB, ≤ 99 KB per block; carve-outs 0/8/16/32/64/100 KB), 256 KB RF (64 K regs), 4 tex units, 2 FP64 units, 1 RT core | ≤ 48 warps, 1536 threads, 16 CTAs, 255 regs/thread; L1 128 B/clk; **one SM alone reads ≈ 56 GB/s from L2, 59 GB/s from DRAM** | W, CG, M |
| SMSP | 1 warp scheduler + dispatch (1 warp-instr/clk), L0 I-cache, 64 KB RF, 16 FP32 + 16 FP32/INT32 lanes, 1 3rd-gen tensor core, 4 LD/ST, 4 SFU | FFMA 1 instr/clk; IMAD, HFMA2, INT 0.5/clk; MUFU 1/8; HMMA.16816 16 clk (= 128 FMA/clk/SMSP) | W, S |
| Tensor | 512 dense FMA/clk/SM fp16/bf16 (fp32-acc runs at half rate on stock GeForce; **gpu-unlock is active on this card: 141 / 144 TFLOPS fp16 / bf16 fp32-acc measured**), 1024 int8, 2048 int4 | mma latency 33 cyc (f32 acc), 24 (f16 acc) | W, S, M |
| Cache latency | — | L1 hit 22 ns, L2 hit **121–150 ns depending on GPC↔slice distance** (one dependent `.cg` load, per 256 B chunk, `topo_l2.py`), DRAM 265 ns (idle pointer chase) | M |
| L2 | 6 MB. **Measured (`topo_l2.py`): 2 halves, addresses alternate between them every 256 B (exactly 50/50 for any aligned ≥ 512 B range; 1012 / 1036 of 2048 random lines). 44 distinct latency fingerprints over 256 MB, 4 of them with double weight → ≈ 48 slices of ≈ 128 KB.** Contiguous streams ≥ 1 MB spread evenly; a 4 KB range loads its busiest slice 6×, 64 KB 2.25× its fair share. Half 0 is ≈ 7.5 ns closer to GPCs 0–3, half 1 slightly closer to GPCs 5–6; GPCs 2–4 see 131 ns on average, GPCs 0, 1, 5, 6 ≈ 138 ns. Slice → memory controller assignment is not identifiable without counters (drawn as 4 per controller) | 2.62 TB/s read (fits ≤ 6 MB footprints) | W, M |
| DRAM | 12 × 32-bit controllers, 12 × 2 GB GDDR6X (PAM4, MTA coding), 21 Gbps/pin, 384-bit | 1008 GB/s peak; **951.5 read / 939.6 write / 893.9 copy measured; 929.6 sustained by streaming kernels**; needs ≥ 32 streaming CTAs (1 CTA = 53 GB/s) | W, M |
| CTA scheduler | **Measured dispatch order: SM 0, 2, 4, …, 82, then 1, 3, …, 83** (one SM per TPC first), deterministic across runs | graph node 0.63 µs, eager launch 5.4 µs, 84-CTA grid barrier 0.57 µs | M |
| Host link | PCIe 4.0 × 16 on paper; **this slot runs gen3 × 4** | 3.3 GB/s H2D / D2H | M |

NVBit (dynamic binary instrumentation) would have given dynamic opcode counts; building it was blocked by the
sandbox policy (third-party binary), so per-instruction work comes from SASS analysis instead (§2.3). Hardware
counters (Nsight Compute) are disabled on this host (`RmProfilingAdminOnly=1`, no sudo); see §6.

## 2. How the visualisation is measured

### 2.1 Timing: nsys of a clean run
Every scenario's kernel start/end comes from an **un-instrumented** run (`clean/`, nsys `--cuda-graph-trace=node`).
The step shown is the median-duration step after warm-up.

### 2.2 Placement: per-CTA PTX trace (`oops/gpuviz/ptx_trace.py`)
A Triton `add_stages_inspection_hook` rewrites the PTX of **every Triton/Gluon kernel** (ours and FLA's): `%globaltimer`
at entry, and before every `ret` thread 0 writes `{t_start, t_end, kernel id, %smid, ctaid, nctaid}` to a ring buffer
(one L2 atomic + two 16 B stores per CTA). Under CUPTI the global timer ticks every **32 ns** (1 µs otherwise). The
un-instrumented PTX is compiled with the same ptxas flags and kept for SASS analysis. Trace launches are paired
with nsys kernels in order: **0 mismatches** over 2565 + 1442 decode launches. CTA times are scaled into the clean
kernel window.

Probe overhead (traced vs clean step time): plain decode +1.4%, MTP-3 +0.8%, prefill −0.7% (noise). The
instrumentation barely moves the timeline, and the timeline shown is the clean one anyway.

cuBLAS / PyTorch aten kernels cannot be instrumented. Their placement is **synthesized** from grid and occupancy
(round-robin waves in the measured dispatch order) and flagged as such in the UI.

### 2.3 Work per CTA: SASS analysis (`oops/gpuviz/sass.py`)
`nvdisasm -g` of the clean cubin gives every instruction with its source line. Each opcode is mapped to its pipe
(FMA, FP16, ALU, XU, tensor, LSU, CBU, uniform), and loops come from backward branches. The main loop's trip count
is solved from the DRAM bytes the CTA must stream: L1-bypassing loads (`LDG…STRONG.GPU` / LDGSTS-bypass) are budgeted
against the byte model (`StepOp.bytes_fn`). For MMA kernels with known FLOPs, the trip count comes from the FLOPs
instead. For the decode GEMVs the solved trip counts come out as **exact integers** (4, 7, 17 K-tiles), an
independent check that the SASS loop and the byte model agree.

Result per launch:
- warp-instructions and SMSP-cycles per CTA, per pipe
- per-source-line shares (the code panel)
- bytes in flight per CTA per iteration (the simulator's Little's-law input)

Instantaneous per-SM utilisation in the UI = Σ over resident CTAs of (work per CTA ÷ CTA lifetime) ÷ SMSP capacity,
averaged over the frame window. Global DRAM = Σ bytes rate of resident CTAs.

### 2.4 Exact shapes of the closed-source kernels (`scripts/gpuviz/shapes.py`)
The prefill is run once more (same prompt, no PTX probe) under a `TorchDispatchMode` that wraps every aten op in an
NVTX range and logs its tensor arguments and outputs; Triton launches (`JITFunction.run`) are logged the same way.
nsys attributes each kernel to its op; the kernels are aligned to the capture's prefill by name sequence
(**2497/2497, 2503/2503, 6811/6811 matched**). Per kernel this gives:
- **exact DRAM bytes** of aten kernels (distinct inputs read + outputs written; in-place counted once), split evenly
  over an op's kernels; for Triton kernels the sum of their tensor arguments (an upper bound, tagged *estimated*);
- exact GEMM shapes (`mm`) → FLOPs; grouped MoE expert GEMMs: T × top-k rows × (2f, d) / (d, f);
- a **standalone microbenchmark** of every distinct aten signature, rebuilt from the logged metadata (random data,
  integer tensors = 0 so indices stay in range), CUDA events around one launch with the GPU kept busy while the host
  enqueues it, median of 7, L2 flushed (cold) and not (hot).

Evidence tags shown in the UI: DRAM bytes are *derived* (byte model or GEMM shapes), *exact* (aten shapes) or
*estimated* (Triton tensor-argument sum). Pipe loads are *derived* from SASS. Timing and placement are *measured*.

## 3. The simulator (`oops/gpuviz/sim.py`) and its accuracy

Wave-level fluid model per kernel. Inputs: grid, block, registers, smem (→ occupancy, slots), bytes, FLOPs, SASS
instruction counts and bytes in flight. With `a` resident CTAs (k per SM):
- memory rate per CTA `r = min(inflight / L_mem, R_sm / k)`, with `a·r ≤ B_dram` (Little's law + per-SM cap + DRAM cap)
- issue time `I·k / (4·f·η_issue·min(1, warps_per_SMSP / cpi_dep))` (latency hiding)
- **loop-structured CTA (v2):** SASS splits the dynamic instructions into the repeated main loop (trip count > 1)
  and the serial rest (prologue: q / state setup, norms; epilogue: reductions, stores). Only the loop overlaps with the
  stream; the rest runs before/after it at `cpi_ser` cycles per dependent instruction. While a CTA is in its
  prologue/epilogue it does not stream, so the CTAs that do share the SM's and DRAM's bandwidth with fewer others
  (fixed point on the streaming fraction `s`: `r = min(inflight/L_mem, R_sm/(k·s))`, `a·s·r ≤ B_dram`).
- CTA time `t0 + t_rest + max(mem, loop compute) + ovl·min(mem, loop compute)`
- tensor time from FLOPs for closed-source GEMMs; **aten GEMM / conv kernels use their standalone microbenchmark**
  (§2.4: measured in isolation, cold L2, not on the timeline)
- full waves, then a partial tail wave; kernel launch/drain; graph gap −60 ns; eager prefill: host issue cost per
  launch, and **after every host sync (D2H copy / stream sync, from the CUDA API trace) the GPU waits for the host's
  `sync_us` of Python** before the next launch (fitted on the training prefills)

Tier B/C correction per kernel class (kernel × generic op × position in op × registers × block, and in decode × grid:
the 1-query and 4-query attention kernels share a name but not a prologue): `meas = e^a · pred^α`, ridge-shrunk.
Fitting (training captures only): (1) memory/latency parameters on the decode steps, bounded to physical ranges
(L_mem ≥ 265 ns measured idle, R_sm 50–80 GB/s around the measured 56–59); (2) η_tc on the prefill GEMMs; (3) classes;
(4) host_us and sync_us on the prefill step times.

**Cross-validation, Qwen3.5-4B int8 maxtps** (each context length predicted by a model trained only on the two others):

| held out | decode plain step / kernel wMAPE | MTP-3 cycle | prefill | physics only (plain / MTP-3 / prefill step) | naive roofline |
|---|---|---|---|---|---|
| 2k (5.09 / 6.45 / 215 ms) | +0.1% / 1.1% | +0.5% / 2.0% | +2.7% / 2.9% | +3.0% / +0.2% / −3.6% | −9.7% / −19.3% / −24.6% |
| 4k (5.16 / 6.56 / 435 ms) | +0.3% / 1.1% | −0.5% / 2.0% | −2.1% / 4.0% | +3.6% / −0.6% / −7.6% | −9.5% / −19.1% / −25.5% |
| 8k (5.30 / 6.74 / 949 ms) | −0.0% / 1.0% | +0.1% / 1.6% | +2.3% / 3.6% | +2.7% / −1.4% / −14.8% | −9.3% / −18.5% / −30.8% |

v1 (2026-11-05) for comparison: kernel wMAPE decode 2.1–3.3%, MTP-3 1.9–3.3%, prefill 7.5–8.8%; mean over the nine
cases 4.47% → **2.13%** now. Decode attention per-kernel error 9–22% → 1–5%; GDN prefill (FLA) 23–38% → 2–10%;
RMSNorm glue 4–11% → 2–3%. What did it, in order of effect: exact aten bytes (prefill wMAPE 7.8 → 2.7% at 2k), the
loop/prologue split with bandwidth sharing (decode attention, dense GEMVs), the per-specialisation class key,
the GEMM microbenchmarks (prefill GEMM per-kernel MAPE 16–19% → 4–6%).

**Qwen3.6-35B-A3B int4 MoE** (`gptq_int4/qweights_head8_mtpq.pt`; same procedure, trained on the two other 35B
context lengths):

| held out | decode plain step / kernel wMAPE | MTP-3 cycle | prefill | physics only (plain / MTP-3 / prefill step) | naive roofline |
|---|---|---|---|---|---|
| 2k (3.20 / 5.16 / 329 ms) | −0.9% / 2.3% | +0.5% / 9.6% | −0.5% / 15.3% | +2.2% / +6.7% / −28.5% | −34% / −32% / −58% |
| 4k (3.23 / 5.28 / 561 ms) | −1.1% / 2.4% | −0.9% / 5.2% | −0.4% / 8.7% | +0.6% / +1.8% / −30.1% | −34% / −34% / −52% |
| 8k (3.32 / 5.44 / 1111 ms) | +0.3% / 2.3% | −5.6% / 7.0% | −4.3% / 7.4% | −0.9% / −5.5% / −37.8% | −33% / −38% / −50% |

Weakest: MTP-3 attention (35B has 8 q heads per kv head, × 4 tokens = 32-row prologue; −10…−35%) and the int4
grouped expert GEMMs of the prefill (dequant-bound; physics −58%, the class model fixes the size scaling). Without
the host-sync term the 35B prefill steps were −19.5 / −10.4 / −9.6%: its MoE prefill blocks the host 120 times per
prompt (D2H copies for routing counts), leaving the GPU idle for 46–64 ms (4B: 7 ms). Training on both models jointly
gives the same 35B accuracy (mean wMAPE 4.25% over all 18 cases), so each model is fitted on its own captures.

**Cross-model** (trained only on the three 4B captures, predicting the 35B it never saw, no MoE kernel classes):
4k decode plain −2.0% step (wMAPE 7.1%), MTP-3 +6.9% (MoE kernels +23%), prefill −37% before the host-sync model
(int4 grouped expert GEMMs −51%: their dequant cost is not in a 4B kernel class). That is roughly what a new
architecture would get with no capture of its own.

Logs: `data/gpuviz/sim_crossval_v2.log` (v1: `sim_crossval.log`), per bundle `data/gpuviz/<tag>/sim_report.json`.

## 4. What the visualiser shows

- **Chip**: the GA102 floorplan.
  - 7 GPCs (measured SM→GPC map) × 3 × 2 TPCs × 2 SMs
  - every SM tile: 4 SMSPs × 12 warp slots coloured by the op owning the warp; bars for FP32, FP16, INT, SFU,
    tensor, LD/ST issue share and the SM's DRAM read rate
  - border and fill colour = model op family; CTA count
  - per-GPC crossbar port load (vs the 447 GB/s cap) with animated packets
  - L2 band (12 partitions)
  - 12 memory controllers + 12 GDDR6X chips, filled by per-controller bandwidth (addresses are interleaved, so the
    share is equal)
  - GigaThread engine: running kernel, grid, resident CTAs; PCIe and host state
  - hover = full SM state (resident ops/CTAs, warps, registers, smem, pipes)
  - **click = SM detail panel** (Esc closes): the 4 SMSPs with their 12 warp slots each (warps of a CTA spread
    round-robin over the SMSPs), issue share; register file (allocation granularity 256 regs/warp) and shared memory
    (+1 KB reserved per CTA) as stacks per resident CTA; pipes, DRAM read vs the 59 GB/s single-SM limit, warps;
    resident CTAs with id, lifetime and progress; this SM's busy strip over the whole scenario; a short note (occupancy
    limiter, ≤ 1 warp per scheduler = latency-bound)
  - L2 band: 2 halves × 24 slices as measured; GPC headers show their mean L2 hit latency
- **Now running**:
  - op (StepOp or NVTX module/op stack), kernel, grid × block, CTAs/SM and the occupancy limiter, waves, bytes,
    achieved bandwidth
  - live bars (DRAM, SMs busy, warps, issue, each pipe)
  - "unused" chips
  - an automatic verdict (memory-bound / tensor-bound / issue-bound / parallelism-starved / latency-bound)
- **Model**: layers × (RMSNorm, in_proj, mixer, out_proj, gate/up, down) heat map, plus MTP draft columns and the head.
  Done / current / future cells, and the data-flow strip of the current layer with tensor shapes. Click = seek.
- **Kernel source**: the Triton/Gluon source of the running kernel, each line with its share of executed
  warp-instructions coloured by pipe; main loop marked with its trip count; auto-scrolls to the hot lines.
- **Timeline**:
  - kernels (measured, and simulated below it)
  - layer band
  - the **unused** strip: red where neither DRAM, issue nor tensor is near its limit
  - lanes for DRAM, SMs busy, warps, issue, FP, INT, tensor, LD/ST
  - zoom / pan / seek
- **Insights** (`i`): per family, time, DRAM / issue / FP / tensor / SM-fill and **time above roofline**, ranked, with
  suggestions.
- **Measured / Simulated** switch: the same views driven by the predictive model.
- **K** slider: playback 1× … 10⁷× slower than real time.

## 5. What it already says about the current `maxtps` build (Qwen3.5-4B int8, 4k context)

Decode, plain step 5.16 ms (194 tok/s):
- DRAM averages 85% of peak, while issue sits at 26%, FP32 6%, INT 14% and **tensor 0.2%**.
- Byte roofline is 4.67 ms, so 0.49 ms (9.5%) is recoverable without changing the model.
- The dense GEMVs run at 87% of 1008 GB/s (92% of the measured max) and lm_head at 94%. Their gap is the per-kernel
  ramp/tail visible on every kernel in the "unused" strip: about 2 µs per node × 172 nodes.
- GDN (4.2% of time) streams at 46% DRAM, fills only 22% of the CTA slots (256 CTAs, 0.22 waves) and is
  dependency-latency-bound (≈ 6.6 cycles per dependent instruction at 1.5 warps/SMSP).
- Attention at 4k (4%) is at 64% DRAM with 64 CTAs (fewer than the 84 SMs): parallelism-starved.
- Both GDN and attention are candidates for more CTAs (split heads / KV) or for co-scheduling with the next GEMV.

MTP-3 cycle 6.56 ms (393 tok/s, 2.58 tok/cycle):
- Tensor cores are now used (6%) by the weights-as-A verify GEMVs.
- GDN replay doubles to 431 µs (issue/latency-bound).
- The 3 draft steps cost 0.74 ms (11%).

Prefill 4096 tokens, 434.6 ms (9.4k tok/s):
- cuBLAS GEMMs are 51% of the time at 82–91% of the dense MMA peak.
- **The rest is mostly PyTorch glue: RMSNorm 17% (75 ms, 1172 elementwise/reduce kernels), conv prefill 11%** (incl.
  `CatArrayBatchedCopy`, which grows 4× for 2× tokens: 0.40 → 1.59 ms per layer), FLA GDN 8%, elementwise 5%.
- During those phases the tensor cores idle and DRAM runs at 20–60%.
- Fusing RMSNorm into the GEMM prologue/epilogue and replacing the cat-based conv would cut ~120 ms (≈ 28%).

### 5b. Qwen3.6-35B-A3B int4 MoE, 4k context
Decode plain 3.23 ms (310 tok/s):
- DRAM averages only **63% of peak** (4B: 85%). The MoE FFN is 39% of the step at **51% of peak**: 8 + 1 experts ×
  (gate/up 0.5 MB + down 0.25 MB int4) per layer are too small to stream well (ramp/tail per kernel, 40 layers × 5
  launches); dense projections 75%, lm_head 94%.
- Byte roofline at the measured 929.6 GB/s: 2.20 ms (2.04 GB per token), so **1.03 ms (32%) is above roofline**;
  0.57 ms of it in the MoE kernels (1.26 ms for 0.69 ms of bytes).
MTP-3 cycle 5.28 ms (502 tok/s, 2.65 tok/cycle): the verify step routes 4 tokens to **24–28 distinct experts per
layer** (3× the bytes of one token); MoE is 44% at 68% DRAM; GDN and attention replay at 25% DRAM.
Prefill 4096 tokens 561 ms (7.3k tok/s): **11.3% of the time the GPU is idle**, 120 host syncs in the MoE prefill;
int4 GEMMs 46% (tensor 24% average); RMSNorm glue 14.5%.

## 6. Optional: hardware counters (needs root once)
`sudo sh -c 'echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" > /etc/modprobe.d/nvidia-prof.conf'` and a
reboot would enable Nsight Compute. Its per-kernel DRAM/L2 bytes, pipe utilisation and stall reasons can then replace
the *estimated* tags (aten bytes, L2 hit rates). The pipeline is ready for it: `scripts/profile_decode.py --ncu`.

## 7. Adding a new model
1. Add the loader to `capture.py` (anything that `oops.model.fast_moe.load_fast` builds works unchanged; other
   runners need the same three phases: prefill, `map:<cfg>` op-by-op NVTX pass, `run:<cfg>` graph replays).
2. Capture at ≥ 3 context lengths, then build each with `--train-tag` set to the other two.
3. New op names need a rule in `build.FAMILY_RULES` / `app.partOf` (layer part mapping).
4. MoE works: the capture records after every top-k op how many routed experts the step really uses (`moe_used`,
   union over the step's tokens), and the builder scales the expert byte model by (1 + used) / (1 + top-k). Plain
   decode uses 8 + shared; the MTP-3 verify step (4 tokens) uses **24–28 of 32 possible**, so a top-k byte model
   underestimates its expert traffic 3×.
5. Run `shapes.py` for the exact prefill bytes.

## 9. Optimisation targets for kernel work (handoff)

`.venv/bin/python scripts/gpuviz/opportunities.py` (1 s, CPU) writes, per bundle,
`data/gpuviz/<tag>/opportunities.json` (every kernel class with all metrics, evidence tags, the simulator's
held-out error for that class, the 4 hottest source lines `file:line` with their pipe mix, diagnosis and
suggestions; plus per-op fusion candidates and scenario-level items) and `opportunities.md`; all bundles together in
`docs/gpuviz_opportunities.md`. "Above roofline" = measured − max(bytes / 929.6 GB/s, FLOPs / 141 TFLOPS); ops with
no byte model (top-k, combine, add+RMSNorm in decode) count as roofline 0. Re-run after any new capture + build.

Top picks (4k context; µs per step / cycle, ms per 4096-token prefill):

| model · scenario | step | above roofline | biggest targets |
|---|---|---|---|
| 4B decode plain | 5.16 ms | 0.38 ms (7%) | GDN replay 108 µs (22% CTA-slot fill, 50% DRAM), out_proj GEMV 94 µs, attention 49 µs (64 CTAs) |
| 4B MTP-3 cycle | 6.56 ms | 1.13 ms (17%) | GDN replay 323 µs (25% DRAM), out_proj 178 µs (38% fill), gate_up 160 µs, attention 146 µs |
| 4B prefill | 435 ms | 82 ms (19%) + fusion | conv `cat` 34 ms at 9% DRAM; flash attention 11 ms (1 warp/SMSP); fusion: conv prefill 41.5 ms, RMSNorm 35 ms, gated RMSNorm 32 ms, SwiGLU 13 ms |
| 35B decode plain | 3.23 ms | 1.03 ms (32%) | MoE up 135 µs, GDN 135 µs, top-k 134 µs (1 CTA), router GEMV 120 µs (19% fill), combine 92 µs, MoE down 84 µs, add+RMSNorm 80 µs (1 CTA) → fuse router+top-k, norm, combine |
| 35B MTP-3 cycle | 5.28 ms | 1.72 ms (33%) | GDN 369 µs, combine_rows 213 µs, attention 211 µs, top-k 163 µs, in_proj 146 µs, router 144 µs |
| 35B prefill | 561 ms | 269 ms (48%) | int4 grouped expert GEMMs 63 + 28 ms (14–30% DRAM, dequant-bound), conv `cat` 42 ms, GPU idle 63.5 ms from 120 host syncs, attention 12 ms; fusion: conv 51 ms, gated RMSNorm 38 ms, RMSNorm 35 ms |

What-if numbers are first-order (roofline / 85% DRAM), not simulated; the simulator's per-class error (`sim err`
column) says where its other predictions can be trusted.
