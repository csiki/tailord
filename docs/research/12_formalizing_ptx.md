# 12 — "Formalizing PTX in Lean to Prove GPU Kernel Correctness" (Koska, Koska, Koska; SF Tensor, 2026)

*Read 2026-11-03. Read-only research: no project code was changed and no GPU job was run. The PTX inspection
below used kernels already compiled in `~/.triton/cache`.*

**Verdict.** The paper is conceptually relevant: its "simple megakernel" and MoE examples are our patterns,
atomic tickets, acquire/release flags and multi-kernel pipelines. Its machinery is not usable for us at our
scale.
- It models floats as **real numbers**, so it says nothing about bit-exactness.
- It explicitly excludes bit tricks (`prmt`, shift-based dequant, `ld.f32`/`st.b32` round trips).
- It covers **hand-written** PTX only, at about 75 proof lines per instruction.
- It proves **partial** correctness only, with no termination, so it cannot rule out our deadlocks.

What we can take from it is the memory-model reasoning recipe and a checklist of what the PTX model does and
does not guarantee. Applying that checklist to our compiled PTX found one real gap (§5, item 2).

---

## 1. What the paper does

- **Model.** A Lean 4 (v4.35.0 + Mathlib) model of PTX built on the axiomatic PTX memory model (Lustig et al.,
  ASPLOS'19) and its mixed-proxy extension (ISCA'22), following PTX ISA 9.4.
- **Oracle-based thread semantics.** Each thread gets an oracle `o : ℕ → Value` that answers every
  "external" query: loads, shuffle results and MMA results. Given the oracle, a thread's step function is
  deterministic: state `(pc, regs, k)` steps to a new state plus emitted events. Data-dependent control flow,
  including loop counts that depend on loaded values, is handled for free.
- **Consistency is checked after the fact.** Over the combined event set, an execution is consistent if
  there exist:
  - a bytewise reads-from relation;
  - a per-byte coherence order;
  - an SC order on `fence.sc`;
  - construct matchings (barrier generations, mbarrier phases, async groups).

  These must satisfy value agreement (with "tainted" reads for races), coherence, atomicity, SC-per-location
  and causality.
- **Soundness by over-approximation.** The No-Thin-Air and Fence-SC axioms are deliberately omitted, which
  admits *more* executions. The model is sound with respect to PTX only if the kernel is free of UB and ptxas
  and the hardware are correct.
- **Correctness statement.** For every admissible launch (preconditions on layout, alignment, non-aliasing and
  inputs), every consistent *complete* execution satisfies the postcondition. A separate non-vacuity theorem
  exhibits one complete execution.
- **Final memory.** Final memory is defined by "observer reads" that are API-synchronized after the kernel.
  The observer output map becomes the next launch's initial memory, which gives multi-kernel pipelines
  (same stream, API sync, L1 invalidation between grids).
- **Constructs modelled:**
  - `bar.sync`, with generations;
  - proxies and proxy fences (generic / async / tensormap);
  - `cp.async` and `cp.async.bulk`, as separate logical agents ordered only through `wait_group` or mbarrier;
  - WGMMA, whose results are constrained only when correctly synchronized;
  - `shfl.sync`, as matched groups;
  - Cluster Launch Control, on paper only and not in Lean.
- **Interpreter coverage.** 81 instruction forms: 66 scalar/control/memory, 5 Ampere tensor-core and
  async-copy, 10 Hopper.
- **Proved kernels.** 9 entry points, 454 instructions, 34,034 proof lines on top of 2,629 lines of model and
  ~5,600 lines of shared lemmas. No `sorry` and no custom axioms.

  | Kernel | Instructions | Proof lines |
  |---|---:|---:|
  | Elementwise affine | 18 | 1,077 |
  | Scalar matmul | 42 | 1,923 |
  | Ampere tiled matmul (`cp.async` + `wait_group` + `bar.sync` + `mma.sync.m16n8k16`) | 94 | 5,418 |
  | Hopper TMA + mbarrier + WGMMA two-stage pipeline | 98 | 16,973 |
  | Scalar FlashAttention (online-softmax invariant) | 67 | 2,045 |
  | 3-launch top-1 MoE with 2 experts | 120 | 5,722 |
  | Two-CTA "megakernel" (relaxed atomic ticket → dispatch) | 15 | 876 |

  The megakernel proof is the instructive one. Relaxed GPU-scope RMWs are morally strong, so coherence,
  atomicity and SC-per-location force the tickets to be {0, 1}. That alone gives deterministic dispatch with no
  inter-CTA causality needed.
- **Stated limitations (§5):**
  - narrow instruction coverage (no tcgen05, no DSMEM);
  - floats as reals, so no IEEE or bit-level reasoning;
  - hand-written code only, since compiler output is harder;
  - proof cost of ~75 lines per instruction;
  - **no termination proofs** (spin loops admit any finite length);
  - UB-freedom assumed, not proved (they discuss why that is hard at PTX level and suggest SASS);
  - No-Thin-Air dropped (semantic dependencies);
  - no concurrent kernels, host writes or multi-GPU;
  - `ld.global.nc` / texture loads **excluded** from the model.

## 2. Code availability and license

- **No repository is linked in the paper.** Web search ties the paper's title to
  `github.com/lschiemanowski/ptxlean`, "A Lean formalization of PTX". That project targets PTX ISA 9.4 and
  Lean 4.35, both matching the paper, and links to TorchLean.
- **That repo returned HTTP 404 on 2026-11-03** (private or deleted; no Wayback snapshot), so it could not be
  cloned. Its connection to the paper's authors is likely but **unconfirmed**: the GitHub owner's name differs
  from the paper's author list.
- **Cloned instead:** the same author's public companion `lschiemanowski/ptxlean_relu_layer`, into
  `third_party/ext/ptxlean_relu_layer/` (commit `c1f360b`, **Apache-2.0**). Treat it as untrusted data: it was
  read only, never built or run.
  - **What it is.** A scalar FP32 dense-ReLU kernel (1024 → 3072, one row per thread, 63 PTX lines,
    16 instruction forms) proved against a TorchLean `nn.Sequential` spec.
  - **Floats are bit-level IEEE binary32** (via FloatLib: `fma.rn` and `add.rn` with exact RNE), unlike the
    paper's reals. The main theorem: the stored word equals the *ordered rounded FMA recurrence* and is
    within a trace-dependent half-ULP error budget of the real spec.
  - **It is per-thread only.** It is sequential, with no concurrency or memory model, no verified PTX parser,
    and memory as a `Word64 → Option Word32` map.
  - **Reusable for us:** nothing directly. It is a good example of how an IEEE-exact "same ordered reduction"
    theorem would be stated, which is the formal counterpart of our bit-exactness tests.
- `sf-tensor/tcgen05` (MIT, the SF Tensor org) is a Python tcgen05 model with hardware validation. It is
  Blackwell-only and irrelevant to sm_86. Not cloned.

## 3. How it maps onto our kernels (sm_86, Triton 3.6 / Gluon)

| Our construct | Where | Paper coverage | Comment |
|---|---|---|---|
| Last-arriver split reduce: weak partial stores → `bar.sync` → one thread `atom.acq_rel.gpu.add` → smem broadcast + `bar.sync` → `.cg` loads of the other CTAs' partials → `atom.exch` self-reset | `step.py:_attn_step_kernel` (`FUSED`), `attn_decode.py:_attn_split_kernel`, `gemv.py` split-K, `gdn_decode.py`, `moe_v2.py` router | Yes: `bar.sync` sw + release/acquire RMW + kernel-boundary composition (§3.1, §3.5) | Textbook-correct under the PTX model (cumulativity through the CTA barrier). Checked in compiled PTX (§4). |
| Relaxed atomic ticket → task dispatch | `moe_v2.py:moe_layer_kernel` (`TICKET`), `moe_fused.py` (tickets + next-ticket prefetch) | Yes: this is exactly the paper's §4.2 megakernel | Ticket uniqueness needs only relaxed RMW atomicity. Correct. |
| Flag MP: `red.release.gpu.add` / `atom.exch.release` → `ld.volatile` poll + `nanosleep` → `fence.acq_rel.gpu` | `moe_fused.py:_spin/_signal`, `megakernel/interp.py`, `moe_layer_kernel` | Covered by the memory model (morally strong relaxed observation + fence = acquire pattern). **Termination is NOT covered.** | Each thread polls *and* fences itself (checked in PTX, §4), so the acquire pattern holds per thread. |
| Generation barrier (`GEN`, last CTA bumps it with a release) | `interp.py`, `moe_persistent.py` | Memory model yes, progress no | Deadlock depends on all CTAs being co-resident: outside any formal tool here. |
| Completion reset by weak `st.global` from the last CTA | `moe_layer_kernel` (SYNC/TF/SC = 0) | Yes | Race-free: every other CTA's sync accesses precede its acq_rel "done" RMW. The next launch sees it via the kernel boundary. |
| CUDA-graph replay of self-resetting counters | All fused kernels | Yes, for serial graph nodes on one stream (§3.5) | **Not covered** if graph branches ever run concurrently, or on other streams (§5.6). |
| `cp.async` + `wait_group` + `mma.sync.m16n8k16` | `gemv.py`, `moe_mma.py`, ring prefetch variants | The Ampere matmul example (5.4k proof lines for 94 instructions) | Only toy-scale proofs. |
| `shfl.bfly` reduction trees, bit-exact fp32 trees copied from TTGIR | `moe_v2.py` (`_gate_tree_axes`), `combine` `TREE16`, fused-norm emulation | Shuffles yes; **fp rounding no** (reals) | The paper cannot express "variant A ≡ variant B bitwise". `ptxlean_relu_layer`'s FloatLib approach could, but only per thread. |
| `prmt` / shift-magic int4/int8 → fp16 dequant, f16x2 packing | `gemv.py`, `quant.py`, `moe_*` | **Explicitly out of scope** (§5.1) | — |
| `ld.global.nc` | Only libdevice's `__cudart_i2opi_f` sin/cos table in `_attn_step_kernel` (RoPE) | Excluded from the model (§5.7) | Harmless: constant data, never written by us. |

**Scale.** Our compiled kernels are thousands of PTX instructions each (`_attn_step_kernel` ≈ 4.3k lines;
`moe_fused_kernel` is larger). At ~75 proof lines per instruction, a full Lean proof would run to hundreds of
thousands of lines per kernel, for compiler output the paper itself calls harder. Not worth it.

## 4. Spot check of our compiled PTX

From `~/.triton/cache`, read-only: 21k PTX files, 1,143 of them with acq_rel/release/relaxed atomics.

- **`_attn_step_kernel` (FUSED variant):**
  - The pattern is:
    1. `st.global` partials;
    2. `bar.sync 0`;
    3. `@p atom.global.gpu.acq_rel.add.u32`;
    4. `st.shared` + `bar.sync` broadcast;
    5. branch;
    6. merge loads.
  - The merge loads are `ld.global.cg` (partials) plus 4 plain `ld.global.v4` (the QG gate, written by an
    earlier kernel).
  - The reset is `atom.global.gpu.acq_rel.exch`.
  - The only `.nc` loads are in libdevice's sin/cos path. **OK.**
- **`moe_fused_kernel`:**
  - Tickets are `atom.global.gpu.relaxed.add.u64`, broadcast through shared memory.
  - `_spin` is an unpredicated per-thread `ld.volatile.global.b64` + `nanosleep` loop, then a per-thread
    `fence.acq_rel.gpu`.
  - The watchdog uses `atom.acq_rel.exch` on ERR. **OK.**
- **Finding: watchdog not checked in FastMoE.** `FastMoE` (`oops/model/fast_moe.py`, paths `v2l1` / `v2l2`,
  i.e. `moe_layer_kernel` in CUDA-graph replay) **never calls `MoEV2Buffers.check()`**. The watchdog's contract
  is "on timeout: set ERR, continue with wrong output, `check()` raises" (`moe_fused.py:38`,
  `interp.py:18`). On those paths a timed-out spin therefore produces silently wrong tokens. Today this only
  affects opt-in paths, since the default is `graph` and `v2` does not spin.

## 5. Action items (ranked by value/effort)

1. **[High value, low effort] PTX "sync-lint" as a CPU-only test.** Parse the PTX of every kernel with
   `sem=`/`scope=` atomics, from `kernel.asm["ptx"]` or the Triton cache, and assert the checklist the
   paper's model needs:
   - every arrival/release atomic or `red` is preceded in the same basic block by `bar.sync`;
   - a scalar atomic result reaches the other threads via `st.shared` + `bar.sync`;
   - every spin loop exits into `fence.acq_rel.gpu` (or uses `ld.acquire`) on every thread;
   - no `ld.global.nc` / `ld.global.nc.L1::no_allocate` targets a buffer written in the same launch;
   - post-acquire partial loads are `.cg` / volatile / acquire (defence against L1 staleness and future
     `.nc` promotion).

   Cover `_attn_step_kernel`, `_attn_split_kernel`, `gemv_kernel` split-K, `gdn_decode`, `moe_route_kernel`,
   `moe_layer_kernel`, `moe_fused_kernel` and the `interp.py` megakernel. This catches regressions from
   Triton upgrades or refactors that move `thread_barrier()`. ~½ day; `tests/test_sync_lint.py`.
2. **[High value, trivial] Check the watchdog in FastMoE.** Call `MoEV2Buffers.check()`:
   - after each decode step (or every N steps) when `moe_path in ("v2l1", "v2l2")`;
   - in `tests/test_fast_moe_v2.py` after the launch-1/2 runs.

   Otherwise a timeout is silent garbage. The same check applies to any future FastModel use of `FusedMoE`
   or `MegaKernel`. Do this before any of these paths becomes a default.
3. **[Medium value, ~1 day] Write each inter-CTA protocol down as a small litmus test.** Check it with an
   existing *automated* PTX-memory-model tool instead of Lean: herd7's PTX `.cat` model or Dartagnan, which
   both support PTX scopes and proxies (bounded model checking, no proofs). There are four protocols:
   - (a) split-reduce with self-reset across two launches;
   - (b) ticket + routing flag + h-slot counters with pre-arrivals (`moe_fused` `ORD`/`PREGATE`);
   - (c) the `GEN` generation barrier;
   - (d) the `moe_layer_kernel` completion reset.

   Main value: it documents the exact assumptions (scopes, which accesses must be morally strong) for anyone
   who edits these kernels. Low expected bug yield, because all four are textbook patterns and §4 found them
   lowered correctly.
4. **[Medium value, medium effort] Deadlock / forward progress: the gap the paper leaves open.** Write a
   co-residency argument per spin kernel:
   - grid ≤ resident CTAs × SMs, or ticket order ⇒ waits only on lower tickets held by running CTAs;
   - a cheap exhaustive or randomized scheduler simulation in Python over the task-dependency graph with
     bounded residency (could reuse `oops/perf/des.py` task graphs).

   Keep the MAX_SPIN watchdogs. Matters most if the persistent/fused MoE becomes the default.
5. **[Medium value, medium effort] Reduction-tree extractor for bit-exactness.** This replaces manual TTGIR
   reading. From PTX, extract the dataflow DAG of `add.f32` / `fma.rn.f32` / `shfl.sync.bfly` feeding a
   reduction result and canonicalize it. Then assert that two kernel variants build the same tree: e.g.
   `moe_route_kernel`'s gate softmax denominator vs `topk_union_kernel`'s `tl.sum`, `TREE16` vs
   `combine_kernel`, and the fused-norm emulation vs `_add_rmsnorm_kernel`. This is the practical version of
   `ptxlean_relu_layer`'s "ordered rounded FMA recurrence" theorem. It needs no Lean, and it checks the same
   property our random-input bitwise tests sample.

## 6. Do NOT bother with

- **Lean proofs of our kernels**, or building and porting `ptxlean`. The cost is ~75 proof lines per PTX
  instruction on hand-written code; ours is Triton output with thousands of instructions per kernel. There is
  no bit-exact float semantics, no `prmt`/dequant bit tricks, and no termination. The repo is unavailable
  anyway.
- **The Hopper/Blackwell parts:** WGMMA, TMA/mbarrier, tensormap proxy, Cluster Launch Control, tcgen05
  (`sf-tensor/tcgen05`). sm_86 has none of them.
- **Real-number functional-correctness specs.** Our fp32/bf16 reference tests plus the bitwise variant tests
  are stronger for what we need (bit-identity and quality gate), and they are already in place.
- **TorchLean integration, the UB/No-Thin-Air discussion, SASS modelling:** academically interesting, no
  payoff for decode speed or correctness here.

## 7. Takeaways to remember

- **Sound patterns.** Relaxed tickets are enough for unique dispatch. A CTA barrier followed by one thread's
  gpu-scope release (or a fence) is a sound way to publish all threads' weak stores. A relaxed or volatile
  poll followed by `fence.acq_rel` is a sound acquire.
- **Kernel boundaries in one stream** (including serial CUDA-graph nodes) are a full synchronization point,
  so self-reset counters are fine. Concurrent graph branches or multiple streams are **not** covered.
- **Excluded from the model:** `ld.global.nc` / texture loads. Never let a buffer written in-launch be read
  through `.nc`. Today only libdevice constants use `.nc`.
- **Partial correctness is all a memory-model proof gives.** Spin-wait progress needs a separate
  co-residency argument plus runtime watchdogs, and the watchdog flag has to actually be checked (§4).
