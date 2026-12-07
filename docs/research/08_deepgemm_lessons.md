# 08 — DeepGEMM: what transfers to the 3090 Ti (2026-11-01)

Source: `deepseek-ai/DeepGEMM` (MIT), commit `5081f85` (2026-10-20), local copy `third_party/ext/DeepGEMM/`.
CPU-only reading; no GPU was used for this note. Our numbers come from `docs/user_research/measured_moe_3090ti.md`
and `data/measurements/moe_fused/*.jsonl` (Qwen3.6-35B-A3B MoE shape E=256, f=512, d=2048, top-8 + shared, 1860 MHz locked).

**Bottom line.** None of DeepGEMM's kernels can run on sm_86. They are built on TMA, wgmma/tcgen05 + TMEM, 2-CTA clusters,
FP8/FP4 MMA, PDL and NVLink symmetric memory. What does transfer is the **scheduling and dependency design**:
- persistent workers with per-phase dynamic task counters;
- weight streams that never wait on activations;
- K-block-granular readiness masks between the two expert GEMMs;
- top-k spread over all CTAs instead of one;
- tile sizes chosen from the expected tokens per expert, with wave quantization over the real SM count;
- shapes compiled in as constants, with a hard no-spill check;
- deterministic, batch-invariant reductions.

Several of these map directly onto gaps we have measured in `oops/kernels/moe_fused.py`.

---

## 1. What DeepGEMM contains

| Area | Files | What it is |
|---|---|---|
| Dense GEMM | `impls/sm90_fp8_gemm_1d1d.cuh`, `sm90_fp8_gemm_1d2d.cuh`, `sm90_bf16_gemm.cuh`, `sm100_fp8_fp4_gemm_1d1d.cuh`, `sm100_bf16_gemm.cuh` | NT GEMM, `D = C + A·Bᵀ`. FP8 with fine-grained scales: 1×128 for activations, 128×128 (1D2D) or 1×128 (1D1D) for weights. SM100 supports MXFP8/MXFP4 with UE8M0 scales at gran 32. Warp-specialized: TMA producer warps feed wgmma/tcgen05 consumers through an mbarrier ring |
| Grouped GEMM | `scheduler/gemm.cuh` (`GemmType::{MGroupedContiguous, MGroupedContiguousWithPsumLayout, MGroupedMasked, KGroupedContiguous, Batched}`) | Only M is grouped (N, K fixed = MoE experts of one shape). *Contiguous*: tokens sorted by expert, each segment padded to the M alignment, with a per-row expert index (−1 = padding) or a prefix-sum layout. *Masked*: `[G, max_m, K]` plus a device-side count per group, for CUDA-graph decode where the CPU does not know the counts. *K-grouped*: weight gradients |
| Scheduler | `scheduler/gemm.cuh` | Persistent: CTA `i` takes blocks `iter·kNumSMs + i`, with no atomics. Block order is swizzled in groups of 8 or 16 along M or N; the group size is chosen at compile time to minimise one wave's L2 footprint (`get_num_1d_blocks_per_group`). Masked groups are walked by reading the device counts, so empty experts cost nothing |
| Heuristics | `csrc/jit_kernels/heuristics/{sm90,sm100,mega_moe,mega_gate}.hpp` | Enumerates (block_m, block_n, cluster); stages = smem / stage size; ranks by a cost model. SM90: L1/L2 bytes per cycle ÷ wave efficiency. SM100: 1 wave > fewer waves > higher last-wave utilisation > smaller tiles. `expected_m` stands in for the unknown masked counts |
| Mega MoE | `impls/sm100_fp8_fp4_mega_moe.cuh` (1.5k lines), `scheduler/mega_moe.cuh`, `layout/mega_moe.cuh`, `heuristics/mega_moe.hpp` | One persistent kernel for EP dispatch → L1 (gate/up) → SwiGLU (+ top-k weight, FP8 requant) → L2 (down) → combine, plus shared experts. Overlaps NVLink pulls/pushes with tensor-core work (§2.4) |
| Mega Gate | `impls/sm100_bf16_mega_gate.cuh`, `epilogue/sm100_mega_gate.cuh` | BF16 router GEMM + scoring (sqrt-softplus) + bias + top-k + renormalisation + EPLB physical mapping, in one kernel (§2.5) |
| Mega mHC / HC prenorm | `impls/sm100_mega_mhc.cuh`, `sm90_tf32_hc_prenorm_gemm.cuh` | Inter-layer glue for HyperConnections (§2.9) |
| MQA logits | `impls/sm90_fp8_mqa_logits.cuh`, `sm90_fp8_paged_mqa_logits.cuh`, `sm100_*mqa_logits.cuh`, `scheduler/*mqa_logits*` | Lightning-indexer scores for DeepSeek-V3.2 sparse attention (§2.10) |
| Comm | `comm/barrier.cuh` | Grid sync as one atomic with a toggling tag bit (self-resetting); NVLink barrier; 60 s timeout watchdog |
| Runtime / JIT | `csrc/runtime/{jit,runtime}.hpp`, `third-party/deep_jit` (not vendored in this clone) | NVCC JIT with shapes, block sizes, `num_sms` and stages as template constants. `DG_JIT_CHECK_NO_SPILLS` / `DG_JIT_CHECK_NO_LOCAL_MEMORY`. `set_num_sms`, `set_tc_util` (dummy cycles to throttle tensor cores), `set_pdl`, `use_deterministic_algorithms` |
| Locality domains | `csrc/runtime/locality_domain.hpp`, `deep_gemm/locality_domain.py` | Splits weights across die-local memory (multi-die parts) and gives each SM a task queue for its own domain, with work stealing |
| Legacy (Ampere) | `deep_gemm/legacy/*.py` | Plain Triton BF16 M-/K-grouped contiguous GEMMs. Variant `a_fused_*` gathers A rows by index. Configs filtered to A100 smem (166,912 B) |
| Tests | `tests/test_mega_moe.py`, `test_bf16.py`, `test_fp8_fp4.py`, `test_layout.py`, `test_sanitizer.py` | Mega MoE is checked **bitwise** (`torch.equal`) against the unfused DeepEP + grouped-GEMM pipeline in deterministic mode. The sanitizer run sets `DG_JIT_CHECK_NO_SPILLS=1` |

**Design principles** (from the README and the code):
1. Few kernels, no CUTLASS template algebra. Each kernel is a readable warp-specialized loop.
2. Everything known at launch is a compile-time constant: shapes, tile sizes, SM count, stage count.
3. Decouple data movement from math: producer warps, consumer warps and an mbarrier ring.
4. Dynamic work is expressed as a persistent scheduler over a device-side layout (masked counts, prefix sums, task counters), never as host-side shapes. This is what makes kernels graph-capturable.
5. Self-cleaning state: grid indices or generation parity, so no zero-fill launches.
6. Determinism and batch invariance on request: fixed split counts and fixed reduction order.

---

## 2. Technique by technique: does it transfer to sm_86?

Ampere has `mma.sync`, `ldmatrix`, `cp.async` and mbarrier (sm_80+). Gluon exposes `nvidia.ampere.async_copy` and `nvidia.ampere.mbarrier` (checked in our Triton 3.6 install).
It has no TMA, wgmma/tcgen05, clusters/DSMEM, setmaxnreg, PDL or FP8 MMA. The 3090 Ti has 84 SMs, a 6 MB unified L2 and 100 KB smem/SM.

### 2.1 Grouped-GEMM layouts

- **Contiguous / psum (prefill): transfers fully.** For chunked prefill and `ma` batches, sort tokens by expert. Use the **prefix-sum** form (`MGroupedContiguousWithPsumLayout`: one cumulative count per expert, segments aligned to BLOCK_M), not a per-row index array.
  - Persistent CTAs walk the groups (`get_next_block`, psum branch).
  - The legacy `a_fused_m_grouped_gemm.py` shows the A-gather variant: load A rows through `m_row_indices`, so the permuted activation copy is never materialised.
- **Masked (decode under CUDA graphs): already what our slot scheme is.** Our "slots" (union of the n·k ids, slot 0 = shared) are a masked layout with max_m = n.
  - The lesson we have *not* applied is that DeepGEMM computes only `valid_m` rows per group. Its MMA N is even shrunk to the effective M (`get_umma_aligned_valid_m`).
  - Our up/down tiles compute all BB tokens for every slot and multiply the unrouted ones by a gate of 0 (`moe_fused.py` down epilogue).
  - With independent routing at n = 3 the union is ≈ 22.5 slots, so a slot has **≈ 1.07 tokens on average**: about 2/3 of the CUDA-core dot work is wasted (F3).
- **`expected_m` for config choice: transfers.** The masked API takes the expected tokens per group to pick the tile, because the real counts are only on device. We should do the same: one compiled config per (n, expected union) bucket.

### 2.2 Persistent tile scheduler and L2-friendly order

- Static persistent order (`iter·kNumSMs + blockIdx`, no atomics) suits dense prefill GEMMs. Swizzle in groups of 8 or 16 tiles along the reused operand.
  - For prefill MoE the reused operand is the expert's weight tile. Group along M *inside one expert*, so all of an expert's M blocks of a given N tile are in the same wave and its weights are read from DRAM once per wave.
  - Pick the group size by minimising one wave's footprint, as their compile-time rule does: `G·BLOCK_N + ⌈84/G⌉·BLOCK_M`. With a 6 MB L2 this matters more than on H800 (50 MB).
- **Decode GEMV gets nothing from swizzling** (no reuse: every weight byte is read once).
- The dynamic part (Mega MoE) uses **one atomic counter per phase**: `l1_task_count`, `l2_task_count`, `shared_l1/l2_task_count`, per locality domain.
  - The number of tasks in each phase is computed on device from the real expert counts (`fetch_expert_recv_count` → `num_total_m_blocks`).
  - Our fused kernel instead has a single ticket stream of fixed length `NR + S·(NU+ND)`, sized for the worst case S = 1 + n·k. At n = 4 with correlated tokens (union ≈ 9.5 of 32) about 70% of the routed tickets hit empty slots. Each still costs an atomic, an id load and a branch (F3).
- A dedicated **scheduler warp publishes task descriptors into a 2-stage smem ring**, so task fetch overlaps work. Our "take the next ticket at task start" achieves the same thing for one task of lookahead. This is fine as it is.

### 2.3 Block size by wave quantization; `set_num_sms`

- **Wave rule (SM100 comparator): transfers as a first-pass filter for prefill GEMMs** and for the task granularity of persistent kernels. The order is: a single wave beats several; then fewer waves; then higher last-wave utilisation; then smaller tiles. Apply it over 84 SMs × resident CTAs/SM (from regs/smem).
  - It does **not** decide decode GEMV tiles: those launch thousands of small CTAs and are latency/MLP-bound.
  - For our persistent fused kernel the sweep shows n = 1 is flat from 336 to 2,000 CTAs (29.7–30.7 µs). So wave count is not the limiter there.
- **Mega MoE block_m rule: transfers to prefill directly.** Expected tokens per expert τ = T·k/E. Cover τ + √τ with as few M blocks as possible, then use the smallest tile that covers them: 16 for τ ≤ 10, 32 up to 24, then 64/128/192/240. Their reason: "every M block costs ~128 extra rows" of weight reload.
  - Qwen3.6 at T = 512 has τ = 16, so BLOCK_M = 32, not the 128-row alignment the legacy Triton kernels force (4× wasted MMA).
- **`set_num_sms` transfers in spirit.** The kernels compile `kNumSMs` in and size the persistent grid by it, so a caller can leave SMs for overlapped work (they leave them for DeepEP comm kernels).
  - On our single GPU the overlap partner is **chunked prefill** in `ma`/`m4` (Phase C).
  - Decode MoE is DRAM-bound and saturates DRAM with ≥ 32 streaming CTAs. Prefill is tensor-bound. Co-running them on disjoint SM sets is the natural pairing.
  - Ampere has no green contexts. The mechanism would be persistent kernels that read `%smid` and exit on SMs outside their budget. Careful: our ticket protocol counts G terminal tickets, so it must count only the CTAs that stay.
  - Decode steps themselves are a dependent chain, so `set_num_sms` buys nothing *within* batch-1 decode.

### 2.4 Mega MoE structure

Warp roles per CTA (2-CTA cluster, all 148 SMs):
- 4 dispatch warps;
- 1 activation-TMA warp;
- 1 weight-TMA warp;
- 1 MMA warp (leader CTA only);
- 1 scheduler warp;
- 2 epilogue warpgroups, which also do the combine.

Pipeline:
1. **Dispatch.** Count tokens per expert in smem. Atomically reserve global slots, then write source indices to the owning rank over NVLink. Grid sync, NVLink barrier. Then *pull* token rows (TMA from the remote rank) into a **ring** of pool blocks. Each block bumps `l1_full_count[block]`.
2. **Scheduler.**
   - **Shared-expert L1 tasks are published first, because they don't depend on dispatch.** Shared L2 also goes early if one wave of it fits.
   - Then the scheduler reads the per-expert counts and interleaves routed L1 and L2 tasks. "Warmup waves" issue enough L1 tasks before any L2 task of an M block that L2 can never block L1 (deadlock-free by construction: `get_num_l1_warmup_waves`). The ring capacity is bounded in closed form (`get_num_max_live_pool_blocks`).
   - Before an L2 task is published, all L1 tasks of its M block must have been *claimed*.
3. **Loads.**
   - The **weight-TMA warp never waits on any dependency.** It streams the expert's weight tiles into the smem ring as soon as it has the task.
   - Only the activation-TMA warp waits: L1 waits for "all tokens of this pool block arrived"; L2 waits on a **per-K-block readiness bitmask**. `L2KBlockDependency`: each finished L1 N block does `red.release.xor` of its bit into `l2_full_mask[block]`. An L2 K block of 128 needs only the 2 L1 N blocks that produce it. Parity flips per ring generation, so the mask is never reset.
4. **L1 epilogue.** SwiGLU on interleaved gate/up columns (weights pre-interleaved at granularity 8 by `transform_weights_for_mega_moe`, so gate and up of the same channel land in the same thread). Multiply by the token's **top-k weight** here, take the amax, requant to FP8 with UE8M0 scales into the L2 input buffer, then signal L2 readiness.
5. **L2 epilogue.** BF16 rows are written straight into the *source rank's* combine buffer at `[token, topk slot]` over NVLink.
6. **Combine.** Grid sync, then publish "my L2 writes are done" tagged with the launch's grid index (unique per launch, so no reset). Per token chunk, wait for the ranks holding its experts and sum the k + shared slots **in a fixed order** (shared first, then top-k order) in fp32 registers. TMA store.
7. **Cleanup.** SM 0 and the dispatch warps zero the counters while combine runs, so the next launch needs no memset.

How the router stays off the critical path: **it isn't in Mega MoE at all.** `topk_idx` / `topk_weights` are inputs, produced by Mega Gate (or any router) before the launch. PDL (`griddepcontrol.wait` at "wait for primary kernel completion") lets the Mega MoE prologue (barrier init, TMEM alloc, descriptor prefetch) overlap the router kernel's tail. Inside the kernel, the dispatch latency is filled with shared-expert work.

What replaces NVLink overlap on one GPU:
- The only "communication" left is the dependency chain router → top-k → up → down → reduce. DeepGEMM's answer to communication latency (keep tensor cores and DRAM busy on work that doesn't depend on it) becomes:
  - (a) shared expert during routing (we do this);
  - (b) **routed weights streaming while their activations are not ready yet** (we don't: our tiles issue weight loads only after `_spin`);
  - (c) fine-grained up→down readiness (we wait for the whole h[s]);
  - (d) one layer of lookahead (pre-gating, our `pregate=True`). That is the analogue of DeepEP dispatching the next micro-batch.
- On sm_86 there is no PDL, so fusing everything into one launch (as `moe_fused.py` does) is the right substitute.

### 2.5 Mega Gate: exactly what it fuses

`bf16_mega_gate(x[T,H], W[E,H], ...)`:
- **router GEMM**: BF16, experts are the MMA M dim (swap-AB), split-K up to 8 over co-resident "logical CTAs";
- fp32 partial scores to global scratch → **per-token-block score barrier** (co-resident CTAs, re-armed by logical CTA 0);
- **every logical CTA then ranks a share of the tokens**: one warp per token. Each lane holds 4 consecutive experts per 128-expert wave and sorts them with a 4-element network. Then k rounds: each lane offers its best unconsumed candidate, a warp argmax picks the winner, and only the winning lane advances its cursor;
- sqrt-softplus scoring, aux-free bias (also a separate image-token bias), renormalisation, `routed_scaling_factor`;
- EPLB logical → physical expert mapping (redundant experts), shared-as-routed, masks, forced random and fixed routing.

It does **not** fuse the expert GEMMs. Deterministic mode forbids split-K, so the gate is batch-invariant. Transfer to us:
- (1) never run top-k on a single CTA;
- (2) the split-K router with a score barrier is the same structure as our router tasks plus an arrival counter.

Our `_topk_task` is already warp-local (k max-reductions of an exact packed int64 key over 8 values per lane). The remaining cost is **structural**: the *last* router CTA does the top-k and then releases a flag that every routed task polls. That is two serial hops after the last router tile.

### 2.6 Fine-grained block scaling vs our int4 g128

- DeepGEMM: FP8 per-token 1×128 activation scales plus 128×128 weight-block scales (SM90 1D2D). MMA accumulates one K block in the tensor core, and the result is **promoted** into fp32 `final_accum += acc · s_a · s_b` once per 128-K block (`sm90_fp8_gemm_1d2d.cuh`, "Promote with scales"). The scale costs one FMA per accumulator per 128 K, not one per element.
- We use int4 g128 asymmetric weights `w = q·s + b` with b = −z·s fp16 per (row, 128 group), and apply the scale **per element** in the dequant (4 `fma.rn.f16x2` per 32-bit word in `_ptx_dq_int4`).
- Transfer for the GEMV: since `Σ_k (q_k s + b) x_k = s·Σ q_k x_k + b·Σ_k x_k`, we can:
  - compute the q·x dot on magic-number-converted `q` (lop3 + one `sub.f16x2`);
  - scale the per-group partial sum once;
  - take `Σ x` per 32- or 128-chunk from a table computed once per token, which the RMSNorm prologue can write. The table is shared by all rows.
- This removes about a third of the int4 inner-loop ALU ops. That is exactly where int4 loses to int8 at small K (int4 down, K = f = 512: 64–73% SOL; n = 3 "CUDA-core dot cost grows with n").
- Numerics: the partial sum of 32 (q−8)·x products in fp16 needs the same range check as today.
- Transfer for prefill: GeForce Ampere runs `mma` fp16-accumulate at **2×** the fp32-accumulate rate (150 vs 76 TFLOPS measured). DeepGEMM's per-128-K promotion is exactly what makes a low-precision accumulator safe. So accumulate each 128-K group in f16 and promote to fp32 with the int4 group scale (G2).
- UE8M0 / MX formats and FP8 activations do not transfer (no FP8 MMA). int8 activations with 1×128 scales on `mma.s8` (227 TOPS) are the Ampere analogue, but they are a quality decision.

### 2.7 JIT specialization and the no-spill / no-local-memory checks

- **Everything is a template constant**: shapes (selectively, via `compiled_dims`, e.g. `"nk"` keeps M dynamic), tile sizes, stages and `kNumSMs`. Integer division and modulo in the scheduler therefore fold to multiplies or shifts.
  - In `moe_fused.py`, `B, S, NR, NU, ND` and the grid size G are **runtime** arguments. Every task executes `gen = tk // PER` (int64 division by a runtime value), `t % NFL`, `q // NU` and `q // ND`. All of them are known when `FusedMoE` is constructed (F2).
- **`DG_JIT_CHECK_NO_SPILLS` / `DG_JIT_CHECK_NO_LOCAL_MEMORY`** fail the build on any spill. The sanitizer CI turns it on.
  - Our sweep has a signature of spills: int8 n = 3 runs **194 µs with the register-preloaded K loop (`PRE=1`) vs 137 µs with `PRE=0`**; int4 n = 3 runs 105.7 vs 98.8.
  - Triton exposes `CompiledKernel.n_spills` / `n_regs` (`interp.py` already reads them). Nothing in `moe_fused.py` / `moe_gemv.py` / `gemv.py` asserts on them.

### 2.8 Deterministic algorithms

- DeepGEMM's deterministic mode: no split-K in the gate, a fixed split count (16) in mHC regardless of shape, no cuBLASLt fallback, and fixed-order combine. The comment states it is **"also batch invariant"**.
- Our split-K GEMV and the fused combine already reduce in a fixed slot order, so they are deterministic.
- They are **not batch-invariant**: n = 1 uses CUDA-core tiles and n ≥ 2 uses mma tiles with different tile shapes, so the same token can round differently in a 3-token verify than in plain decode.
  - For greedy MTP that can change accepted tokens versus non-speculative decoding.
- Their test style is worth copying: the fused kernel vs the unfused pipeline, `torch.equal`, under deterministic mode.

### 2.9 Locality domains

- These are for multi-die parts (B200-class): weights are split per die with `cuMemMap`, each SM queues tasks for its own die, and work stealing is allowed only when there are ≥ 2 waves of work.
- **Does not apply.** GA102 is one die with a unified 6 MB L2. Our nearest analogue, spreading polled flags over L2 slices (`nfl = 32` copies), is already in place.

### 2.10 mHC / HC prenorm GEMM fusion

- `tf32_hc_prenorm_gemm`: `D = A·Bᵀ` (TF32, split-K) **plus the row sum of squares of A in the same pass**, so RMSNorm's rsqrt can be applied to the GEMM output afterwards. This works because `norm(x)·W = rstd · (x·(g⊙W))` by linearity.
- Mega mHC fuses the inter-layer glue into one kernel: residual mixing (post_mix, comb_res_mix), the mix GEMM, rsqrt, sigmoid/Sinkhorn, pre-mix, RMSNorm and FP8 quant. It writes **in the exact layout the next kernel (Mega MoE) consumes**.
- Qwen3.6 has no HyperConnections, but two parts transfer:
  - (a) **fold the RMSNorm gain into the weights and apply rstd in the epilogue**. The router (bf16) can fold it exactly. The experts need requantization of the gain-folded bf16 weights offline. Tasks then need neither the `_rstd` prologue (every up tile re-reads x and reduces over d = 2048) nor the x′ broadcast before their dot. This also lets the routed up tiles under pregate start on raw h;
  - (b) producers should emit the consumer's layout (e.g. the attention o-proj epilogue writes the residual and the per-chunk Σx table of §2.6).

### 2.11 MQA logits (lightning indexer) for sparse attention on the 3090 Ti

- **Kernel.** For each query token: `logit_j = Σ_h w_h · ReLU(q_h · k_j)`. q is [H×128] FP8, the index keys k_j are FP8 [128] with a per-token scale, and w is a per-head weight. One GEMM of [next_n·H, 128] × [BLOCK_KV, 128]ᵀ per KV block, then ReLU, weighting and a head reduction in registers.
- **Batching.** `kNextN` lets MTP verify tokens share one K stream.
- **Scheduler.** The paged version first runs a metadata kernel that prefix-sums the per-sequence KV lengths and gives every SM an equal number of KV segments (`scheduler/sm90_paged_mqa_logits.cuh`). Top-k over the logits is *not* in DeepGEMM.
- **Relevance.** Only for a retrofit or native design with DeepSeek-style sparse attention (indexer + top-2048 KV), i.e. Phase D or `native`. The byte case is strong at 128k:
  - Qwen3.6 full attention reads 2 KV heads × 256 × (K + V) × 2 B = 2 KiB/token/layer. That is 256 MiB per layer at 128k, ≈ 2.5 GiB/token for 10 layers ≈ 2.8 ms.
  - An int8 indexer key (128 B + scale) is ≈ 16.5 MiB per layer at 128k (≈ 18 µs). Top-2048 KV adds 4 MiB per layer.
  - Together: ≈ 0.25 ms instead of 2.8 ms per token at 128k (before the top-k selection cost).
- **On sm_86.** Use int8 q·k on `mma.s8` (227 TOPS; no FP8). Reuse the metadata-balanced split, which is also the fix for our own short-context decode attention (65% SOL at 4k = split-bound). The indexer has to be trained (DeepSeek-V3.2 used a dense warm-up, then sparse continued training); that cost is not assessed here.

### 2.12 What does not transfer

TMA and multicast, 2-CTA clusters/DSMEM, tcgen05/TMEM/UTCCP, wgmma, `setmaxnreg` register rebalancing between warp roles, PDL, NVLink symmetric memory, FP8/FP4/UE8M0 MMA, locality domains, and `set_tc_util` (a power/thermal throttle for tensor cores; irrelevant to DRAM-bound decode).

Warp specialization *can* be built on sm_86 with `cp.async` + mbarrier (Gluon ampere modules) and named barriers. Without `setmaxnreg`, though, producer warps cost the same register budget as math warps.

Earlier cp.async rings in `moe_persistent.py` measured slower, so any warp-specialized variant must beat the register-prefetch version on a trace, not on principle.

---

## 3. Ranked changes

Baseline, Qwen3.6 shape, int4, measured:

| case | graph path | fused, no pregate | fused, pregate | SOL |
|---|---:|---:|---:|---:|
| n = 1 | 30.0 µs (58%) | 30.2 µs | 27.1 µs (64%) | 17.3 µs |
| n = 3 indep | 68.4 µs | 95.5 µs | 91.1 µs | 43.4 µs |
| n = 4 corr | 44.9 µs | 79.9 µs | 73.7 µs | — |

The fused kernel is slower than the graph at every n ≥ 2. Plan target: ≥ 80% SOL at n = 1, ≥ 75% at n = 2–4.

**Measurement protocol for every item** (unchanged from `scripts/bench_moe_fused.py`):
- L = 4 chained layers in one graph, GPU-1 lock, 1860 MHz locked;
- report µs/layer, %SOL and the p10/p90 spread;
- for scheduling items, also report the in-kernel trace (`enable_trace()`: per task start/ready/end/smid and topk start → flag), summarised as:
  - (i) the fraction of CTA-time spent spinning;
  - (ii) the time from launch to the first routed byte;
  - (iii) the time from the last up end to the output store;
- check correctness with `tests/test_moe_fused*` and bitwise equality across 100 replays.

### 3a. Fused MoE decode kernel (`oops/kernels/moe_fused.py`; owned by another agent — these are proposals)

| # | Change | DeepGEMM source | Expected effect | How to measure |
|---|---|---|---|---|
| **F1** | **Issue weight loads before the dependency spin.** Down tasks: wait for routing → read `eid` → issue the weight (and scale) loads into registers (or a cp.async smem buffer) → *then* spin on `HC[s]` → load h[s] → dot. Routed up tasks under pregate: `eid` is known at launch, so issue weights first, then wait on `XF` before loading x′. Without pregate: wait on the flag, then weights, then x′ | The weight-TMA warp in Mega MoE never waits; only the activation warp waits (`impls/sm100_fp8_fp4_mega_moe.cuh` load warps) | The dependency latency (router → top-k → flag; up → down) overlaps the DRAM stream instead of adding to it. Estimate: n = 1 pregate 27 → 21–23 µs (≈ 75–80% SOL); non-pregate 30 → 24–26 | Trace fraction (i) and (ii); µs/layer at n = 1, 3 |
| **F2** | **Spill gate + constexpr task geometry.** (a) Assert `n_spills == 0` (and log `n_regs`, CTAs/SM) for every config in `default_fused_config` and in sweeps; drop spilling configs from sweeps. (b) Make `S, NR, NU, ND, G` (hence `PER`) and `B` constexpr (one compile per (n, cfg)), so `tk // PER`, `t % NFL`, `q // NU` fold to constants | `DG_JIT_CHECK_NO_SPILLS`; `kNumSMs` and shapes as template args | (a) Avoids the 30–40% `PRE=1` regressions seen at int8/int4 n = 3 and probably part of the n ≥ 2 gap. (b) Removes two int64 divisions + several int32 div/mods per task (~1,800–2,700 tasks/layer): ~0.1–0.3 µs per task on the serial path of each CTA | `kernel.n_spills`, `cuobjdump -sass` grep for `LDL/STL`; trace "start → ready" per task before/after |
| **F3** | **Token-masked slots + compact task counters.** (a) Per slot, keep a bitmask of the tokens routed to it (the top-k already has `sel`); the CUDA-core dot runs only those tokens (uniform branch per slot) and the down epilogue skips the rest. (b) Replace the fixed ticket range for routed tasks with per-phase counters bounded by the *actual* union (`nused·NU`, `nused·ND`), so empty slots consume no tickets; keep self-cleaning via generation tags | `valid_m` / effective UMMA N; per-phase task counters sized from device counts (`fetch_expert_recv_count`, `get_next_task_idx`) | n = 3 indep: dot work ÷ ~2.8 (1.07 tokens per slot), which makes CUDA-core tiles viable again at n ≥ 2. n = 4 corr: −70% routed tickets. Target: fused ≤ graph at n = 2–4 (now 1.3–1.8× slower) | µs/layer at n = 2, 3, 4 × indep/corr; ticket count per launch; also record the real union/tokens-per-slot from Qwen3.6 MTP verify traces (synthetic "corr" is a guess) |
| **F4** | **Order tasks by the warmup-wave rule; never hand a CTA a consumer task less than one wave after its producers.** Today the shared-down tasks (tickets 193–256 at n = 1) are dispatched in the first wave of 672 CTAs and spin until shared-up finishes. Put shared-down and each slot's down tiles ≥ G tickets after the up tiles they need, and interleave per slot (up s, …, down s−1) as Mega MoE interleaves L1/L2 | `get_num_l1_warmup_waves`, shared-L2 "early if one wave fits" | Fewer spinning CTAs at t = 0, shorter tail. Estimate −0.5…−2 µs at n = 1 | Trace (i) and (iii) |
| **F5** | **Fine-grained up → down readiness.** Replace "h[s] complete" (`HC[s] == NU`) with a per-slot K-chunk bitmask: every up tile does `red.release.gpu.or` (or `xor` with generation parity) of the chunk it completed; a down tile waits per K chunk of 32/128 just before consuming it. Combine with F1, so a down tile's weights are already in flight | `L2KBlockDependency` (`scheduler/mega_moe.cuh`) | Down tiles start with the first finished chunk, not the slowest up tile of the slot. Matters most for the last slot (tail). −0.5…−1.5 µs | Trace (iii); µs/layer |
| **F6** | **Take top-k off the single-CTA hop.** Every routed consumer CTA (or every router CTA after an arrival barrier, like Mega Gate's score barrier) computes top-k + union **redundantly** from the 1 KB of logits in L2: one warp per token, sort4 + cursor tournament, no smem. The "last router CTA → top-k → flag broadcast" chain disappears | `select_warp_topk`, `ScoreBarrier`, "every logical CTA ranks a share" | Saves the flag hop and the serial top-k on the non-pregate path: est. −1.5…−3 µs at n = 1 (the persistent-megakernel trace showed 4 µs wait + 3 µs top-k). Small for pregate | TRB slot `total` (topk start → flag) vs "first routed task ready" |
| **F7** | **RMSNorm gain folded into weights, rstd applied in the epilogue.** Router: fold `1 + w_norm` into the bf16 rows exactly. Experts: quantize gate/up from gain-folded bf16 (GPTQ on the folded matrix). Tiles then dot raw h and multiply y by rstd (one scalar per token) at the end, so no `_rstd` prologue per tile and no x′ write/wait | `tf32_hc_prenorm_gemm` (sum of squares fused, rsqrt after the GEMM) | Removes the per-tile x re-read + d = 2048 reduction and the `XF` wait. −0.3…−1 µs; also simplifies F1 | µs/layer; quality: NLL of the requantized experts vs current (inner eval) |
| **F8** | **int4 scale promotion per group** (also for the graph path): convert q with one magic-number subtract, accumulate the 32-element partial in f16, then `acc += s_g·p + b_g·Σx_chunk` with the Σx table written once per token | 1D2D "promote with scales" | ~⅓ fewer ALU ops per int4 word; main gain for down (K = 512) and n ≥ 2 CUDA-core tiles | Per-kernel %SOL of gate_up/down alone (graph of 4), n = 1 and 3; error vs fp32 reference |

Already in place (no action): shared expert overlapping the routing, fixed-order deterministic combine, self-cleaning generation counters, next-ticket lookahead, flags spread over 32 L2 lines.

Do **not** port from Mega MoE:
- the L2 prefetch of next-task slabs (our `pf2`: 35.6 vs 30.2 µs);
- fp32 atomics for the combine (breaks determinism; DeepGEMM avoids them too).

### 3b. GEMV, router and prefill kernels

| # | Change | DeepGEMM source | Expected effect | How to measure |
|---|---|---|---|---|
| **G1** | **Grouped prefill GEMM for MoE (Phase C):** psum/contiguous layout, persistent CTAs walking experts, BLOCK_M from τ + √τ (16/32/64/128), per-expert M-swizzle with group size from the L2-footprint rule, A-gather by row index (no permuted copy), SwiGLU × routing weight in the gate/up epilogue (so the down output is a plain sum), int4 dequant to smem → `mma.sync` (Marlin-style). Start from `deep_gemm/legacy/m_grouped_gemm.py`, with its smem filter changed to ≤ 99 KB and the 128-row alignment removed | `scheduler/gemm.cuh` psum path, `heuristics/mega_moe.hpp` block_m, `legacy/a_fused_m_grouped_gemm.py` | Prefill MoE layer near tensor-bound instead of 4–8× wasted MMA at τ ≈ 16 | pp512 / pp2048 tok/s vs llama.cpp 4,502; per-layer TFLOPS vs 76/150 roofline |
| **G2** | **fp16-accumulate mma with per-128-K promotion to fp32** (prefill and n ≥ 4 verify tiles). The int4 group scale is applied at promotion | 1D2D promotion | Up to 2× tensor throughput on GeForce (150 vs 76 TFLOPS) for compute-bound prefill | TFLOPS; max/mean relative error vs fp32-acc on real activations; NLL gate |
| **G3** | **Wave-quantization config model:** enumerate tiles, compute waves over 84 × CTAs/SM (from `n_regs`/smem) and rank with the SM100 comparator, using `expected_m` for masked shapes; sweep only the top 3 | `heuristics/sm100.hpp` `compare`, `get_layout_info` | Fewer sweeps; no config falls into a 1.05-wave tail on prefill shapes | Rank correlation between model and measured best config on the existing sweep shapes |
| **G4** | **No-spill CI + constexpr shapes** for `gemv.py` / `moe_gemv.py` (same as F2) | `DG_JIT_CHECK_NO_SPILLS` | Guards every new tile config | Test that compiles all default configs and asserts `n_spills == 0` |
| **G5** | **int4 group-sum promotion in `gemv.py`** (F8 for the dense GEMV) | §2.6 | Small-shape int4 (67–91% SOL; worst at small K) up by ALU savings | 4096×4096, 2048×512, 512×2048 int4 %SOL, n = 1 and 2 |
| **G6** | **Batch-invariance test:** a token's output must be bitwise-equal at n = 1 and inside an n = 2/3/4 batch (same split-K, same per-token accumulation order) | "deterministic mode is also batch invariant" | Makes MTP greedy verify exactly equivalent to plain decode; catches the CUDA-core vs mma rounding split | `torch.equal` per row across n; count of greedy divergences over a replay trace |
| **G7** | **Router GEMV + top-k as one kernel in the graph path** (split-K over co-resident CTAs, a score barrier, then parallel warp top-k), replacing `gemv` + `topk_union_kernel` | Mega Gate | Router 4.1 µs (28–45% SOL) + top-k 3.8 µs → one node, est. 3–4 µs total; −1 graph node | Isolated router+topk µs; layer µs (graph path) |
| **G8** | **SM-budgeted persistent kernels** (`%smid` exit, grid = budget × CTAs/SM) to co-run DRAM-bound decode with compute-bound chunked prefill | `set_num_sms` | `ma`/`m4`: prefill TTFT without stalling decode | Curve of decode DRAM GB/s vs SM budget (expect a plateau ≥ 40–48 SMs); combined tok/s + TTFT |
| **G9** | **Metadata-balanced split for decode attention**: a tiny pre-kernel or in-graph prefix sum splits (q, KV segment) work evenly over 84 SMs × k; supports next_n verify tokens sharing the K stream | `scheduler/sm90_paged_mqa_logits.cuh` | Attention at 4k from 65% SOL toward the 89% seen at 32k | Attention %SOL at 1k/4k/8k, n = 1 and 3 |
| **G10** | *(Phase D, research)* **int8 lightning indexer** for a sparse-attention retrofit (`mma.s8`, per-token key scale, next_n batching) + a radix top-k | MQA logits kernels | Removes ≈ 2.5 ms/token of KV reads at 128k (§2.11), if quality survives indexer training | Bytes/token at 128k; indexer kernel %SOL; retrieval evals |

Priority: **F1, F2, F3** before anything else on the fused kernel; they attack the measured gaps (dependency-serialised loads, spills/overheads, n ≥ 2 waste).
F4–F6 are scheduling refinements to take after a trace shows where the remaining µs are.
For GEMV/prefill: G4 and G6 are cheap guards to do now. G1 + G2 are the Phase C prefill path. G7 matters only while the graph path stays the fallback.
