# Next throughput work on the RTX 3090 Ti (plan, 2026-11-09)

QAD (`plan/FINETUNE.md`) is parked as a later step (user, 11-09). This track uses the parts of the card we do not
use yet.

## 0. Where the card is idle today (35B int4, MTP k3, 4k, 627 tok/s, 4.94 ms cycle)

| resource | use today | evidence |
|---|---|---|
| tensor cores / SM compute | almost idle: batch 1 is bandwidth- and latency-bound | 4 verify rows of ~3B active params ≈ 24 GFLOP per cycle ≈ 5 TFLOP/s of ~160 |
| DRAM bandwidth | ~2/3 of the cycle at 45–78% SOL, ~1/3 latency / launch gaps (GPU·viz: 1.72 of 5.28 ms) | `docs/plan_2026-11-06.md` |
| **rows per weight read** | **1 stream, 4 rows.** The MoE per layer costs about the same for 8 rows that share experts as for 1 (42.8 vs 33.4 µs, corr = 1), and 4.2× for 8 independent rows (138.8 µs, 78% SOL) | `data/measurements/moe_mma/summary.md` |
| VRAM | ~18.4 of 24 GB; ~5 GB free for KV / state | |
| draft depth | k3 is optimal only because verify cost grows with the expert union (T = 8: 58 experts/layer vs 30 at T = 4) | `docs/analysis_2026-11-04.md` §2.1–2.2 |

The single-stream kernel levers are used up (≤ 1–3.5% each, 11-06/11-08). What is left is **getting more tokens per
byte of weights read**:
- more tokens per verify (deeper drafts, with the expert union kept small);
- more streams per step (batching);
- fewer bytes for the experts that matter little (gate-weighted precision).

## 1. Experiments, ranked

### X1. Deep drafts with a union cap (flags only; ~2 h GPU; queued after the union gate)
- **Idea:** at 32k/128k, acceptance is flat (.85–.97 per position), so k5–k7 would give 4.4–6.8 tok/cycle. Today
  this loses because the verify expert union nearly doubles at T = 8. A union cap (`OOPS_MOE_TAU_U`, the MoE-Spec
  "expert budget" idea, arXiv 2602.16052) keeps the T = 8 union near today's T = 4 size.
- **Run:** `bench_spec` k3/k5/k7 × τ_u {0, 0.08, 0.10} at 4k, 32k and 128k (int8 KV); 4 contexts × 256 tokens,
  T = 0 and T = 1.
- **Expected:** +10–30% at 32k–128k over k3 at the same τ_u (§2.2 projection: 532 → ~650 at 32k with a flat verify).
  At 4k, ≈ 0 to +10%.
- **Decision rule:** keep a deep-k config if it beats k3 at the same τ_u by ≥ 5% at 32k. It is lossy, so quality comes
  from the running union gate (τ_u 0.10 / 0.08).

### X2. Multi-stream batched decode (capacity; biggest unused resource)
- **Idea:** serve B independent requests per step (agents, parallel sub-tasks, batch evals). Dense weights are
  read once for all B. Experts are read once per union.
- **Expected union** for B independent rows, top-8 of 256: 8 / 16 / 31 / 57 / 102 / 163 / 222 experts per layer
  at B = 1 / 2 / 4 / 8 / 16 / 32 / 64. At ~78% SOL (measured at 8 rows), the MoE costs 33 / 139 / ~390 / ~530 µs per
  layer at B = 1 / 8 / 32 / 64.
- **Projection, plain decode (T = 1 per stream), aggregate tok/s:**

| B | step ms (MoE + dense + attn/GDN + head) | aggregate tok/s | per-stream tok/s | VRAM for 4k contexts |
|---:|---:|---:|---:|---|
| 1 (today, k3) | 4.9 | 627 | 627 | — |
| 8 | ~8 | ~1,000 | ~125 | +0.6 GB |
| 16 | ~11 | ~1,450 | ~90 | +1.2 GB |
| 32 | ~19 | ~1,700 | ~53 | +4.7 GB (fp16 KV) / +3.4 GB (int8 KV) |
| 64 | ~25 | ~2,500 | ~40 | does not fit at 4k; ~1k contexts |

  With MTP on each stream: B = 4 × k3 = 16 rows would give ~1,100 tok/s at ~280 tok/s per stream (union ≈ 70).
  This is the latency-friendly middle point.
- **Steps:**
  - **(a)** Extend `moe_mma` from B ≤ 8 to B ≤ 64: loop over 8-column tiles and reuse the dequantized A fragment.
    Microbench R = 1..64 independent rows. Decider: ≥ 70% SOL at R = 32 (≤ 450 µs per layer). About 1 day.
  - **(b)** Batched step: dense `gemv_mmaa` to B ≤ 64, a stream index in `attn_step` / GDN (per-stream KV and state),
    per-B CUDA graphs. About 1 week.
  - **(c)** Scheduler and `bench_batch.py`: aggregate and per-stream tok/s at B = 1..32, 4k/32k; exactness test that
    each stream equals its batch-1 greedy output. About 2–3 days.
- **Exact:** batching does not change any stream's math. Row-independent kernels are bit-identical to batch 1 when
  the same kernel is used. No quality gate.

### X3. Gate-weighted expert precision (bit-plane experts; lossy)
- **Idea:** store each int4 expert as two 2-bit planes (high and low). Read both planes for high-gate experts and only
  the high plane for low-gate ones. VRAM stays the same. At T = 4 the MoE is bandwidth-bound (71–78% SOL), so bytes
  turn into time.
- **Relation to the drop:** this is a softer form of the union drop (2 bits instead of 0 for the weak experts).
- **Prior art:** DPA-MoE (EMNLP 2026 Findings: chunk precision from live gate scores), PagedWeight (arXiv 2607.16184:
  APL bit-planes on MoE experts), Any-Precision LLM (arXiv 2402.10517: bit-plane layout and kernels).
- **Step 1, emulation (no kernel; ~0.5 day code, 1 h GPU):** `served_drop` gets a "low-bit" class. Experts below
  τ_b use the high plane only, rounded to the plane centre. dNLL on the same 65k FineWeb harness
  (`scripts/served_k/quality.py`) at τ_b ∈ {0.06, 0.08, 0.10, 0.12}. Compare to the union drop at equal bytes.
- **Decision rule:** go to a kernel (~3–4 days: plane layout and the two-pass dequant in `moe_mma`) only if dNLL at
  the τ_u 0.10 byte level (−11% cycle) is ≤ ½ of the drop's (≤ 0.0035).

### X4. Hide the serial draft chain (exact; ~+3–6%)
- The 3 draft steps are 0.45 ms of latency-bound nodes (~40% SOL).
- Pre-draft the next cycle's first token from the verify's last row on a second graph branch, as in PEARL-style
  draft/verify overlap. Use it when all drafts are accepted (~45–55% of cycles at 4k greedy).
- Decider: GPU·viz cycle profile; worth ≥ 3% at 4k.

### Later (training, parked with QAD)
- MTP-head self-distillation (exact, T = 1 +10–15%): `plan/FINETUNE.md` Q5.
- Looping mode P (uses the free rows for quality instead of speed): `plan/LOOPING.md` L0.


### Results 11-10 (X1, X2a)

**X1 deep drafts: REJECT** (decision rule ≥ +5% over k3 at the same τ_u at 32k; none reaches it). Greedy tok/s, k3 → best deep:

| τ_u | 32k fp16 KV | 32k int8 KV | 128k int8 KV | T = 1 (any depth) |
|---|---|---|---|---|
| 0 | 559 → 567 k7 (+1.5%) | 572 → 552 (−3.5%) | 405 → 420 k7 (+3.5%) | deep −10…−30% |
| 0.10 | 633 → 648 k7 (+2.4%) | 632 → 659 k7 (+4.3%) | 458 → 459 (0) | deep −15…−30% |

k7 gets 5.3–5.9 tok/cycle at 32k–128k greedy, but its cycle costs ~1.5× (8.2 vs 5.4 ms): the union cap does not keep
the T = 8 verify near T = 4. k3 stays. Side result: the τ_u 0.10 speed gain (k3) is +3% greedy / +15% T = 1 at 4k and
+13% at 32k–128k (both temperatures) — larger than the 4k greedy number suggested. Data: `data/measurements/deepk_1109/`.

**X2a sparse multi-row MoE: exact (sparse = dense bit-for-bit at R ≤ 8), but 52–57% SOL, not ≥ 70%.**
`data/measurements/moe_rows/x2a.jsonl`, µs per layer, independent rows:

| R | union (skew 0 / 1) | sparse µs skew 0 (%SOL) | µs per row | sparse µs skew 1 | µs per row |
|---:|---|---:|---:|---:|---:|
| 1 | 8 / 8 | 43 (37%); dense 29 | 43 | 43 | 43 |
| 8 | 57 / 38 | 201 (52%); dense 188 | 25 | 131 | 16 |
| 16 | 98 / 62 | 321 (55%) | 20 | 211 | 13 |
| 32 | 163 / 74 | 525 (56%) | 16 | 251 | 7.9 |
| 64 | 224 / 98 | 712 (57%) | 11 | 347 | 5.4 |
| 128 | 254 / 120 | 848 (54%) | 6.6 | 447 | 3.5 |

That run used the default up config (V=4). **Rerun with the engine's V=8 (`x2a_v8.jsonl`): PASS.**

| R | sparse µs skew 0 (%SOL) | µs per row | sparse µs skew 1 (%SOL) | µs per row |
|---:|---:|---:|---:|---:|
| 1 | 39 (41%); dense 27 (60%) | 39 | 38 | 38 |
| 8 | 132 (79%); dense 124 (84%) | 16.5 | 100 (70%) | 12.5 |
| 16 | 219 (81%) | 13.7 | 151 (75%) | 9.4 |
| **32** | **354 (83%)** | 11.0 | 180 (75%) | 5.6 |
| 64 | 484 (84%) | 7.6 | 254 (70%) | 4.0 |
| 128 | 580 (79%) | 4.5 | 382 (57%) | 3.0 |

Decision rule (≥ 70% SOL, ≤ 450 µs at R = 32) holds. Aggregate projection, plain decode, 40 layers + ~3.4 ms
non-MoE at B = 32: B = 16 ≈ 1,400 tok/s, **B = 32 ≈ 1,800 tok/s (2.9× today, ~57 per stream)**, B = 64 ≈ 2,500
(VRAM: ~1k contexts). Next: X2b (batched dense/attention/GDN step, ~1 week).

**Native int4 rerun (current engine): lm_code 0.337, fineweb 0.641, mmlu_pro 0.606, arc 0.557, cll_he+ 0.272,
cll_mbpp+ 0.316** — matches 11-04 (no engine drift). So the drop's lm_code 0.306 (better than the bf16 parent) is
an emulation artifact: in teacher-forced scoring, token t's kept experts depend on the gates of ground-truth
t+1..t+3 in its group (leak). Likelihood scores under the drop (lm, code_ll, knowledge, the dNLL harness) are
optimistic; the generative ones (code gen −3%, gsm8k, ifeval) run the real served path and are valid.
Check queued: `OOPS_MOE_TAU_CAUSAL=1` (token sees only group members ≤ t, pessimistic bound), `oops-causal`,
`scripts/queues/causal_drop_1110.sh`, parts `int4_tu{0.10,0.08}_causal_<task>.json`.

**Leak / lm_code follow-up (11-10 afternoon).** Causal emulation (`OOPS_MOE_TAU_CAUSAL=1`), τ_u 0.10 / 0.08:
lm_code 0.312 / 0.323 (native 0.337), fineweb 0.643 / 0.643 (0.641), cll_mbpp+ 0.317 / 0.317 (0.316), mmlu_pro
0.594 / 0.603 (0.606). The group leak is worth only ~0.006 bpb on lm_code. The lm_code gain is a real, directional
drop effect: 17 of 126 docs (repetitive code) improve 0.1–0.2 bpb, none get worse > 0.05, and it appears with a
per-token drop too (`OOPS_MOE_TAU` 0.10, no groups; `scripts/probe_lmcode_drop.py`).
Side finding (`scripts/probe_{batch_score,batch_tokens,chaos,len,causal_ops}.py`): per-doc bpb on very repetitive
code is chaotic. routes_operations.py scores 0.107 at B=1 single shot and 0.215–0.230 under every other numerics
(B ≥ 2, 2-chunk prefill, +64 padding). The B≥2 run assigns −19 nats to tokens the B=1 run copies with certainty.
Not a batching bug: the MoE alone is batch-invariant (≤ 2e-3). Chain: the GDN prefill output for a prefix depends
on the total T at fp16 noise level (~1e-3; layer-0 mixer input bit-identical), then top-8 routing flips amplify it
(layer-0 MoE: 9e-4 in → 7e-2 out), reaching ~16% hidden difference at layer 39. The suite is deterministic and
always batched, so gate numbers are reproducible, but lm_code per-doc noise is larger than its CI assumes.

**X3 bit-plane experts (emulation, same leak-biased harness for both arms): REJECT.** At equal expert bytes the
drop is 2–5× better:

| expert bytes | union drop dNLL | high-plane-only dNLL |
|---:|---:|---:|
| 0.95 (τ_u 0.06) / 0.98 (τ_b 0.06) | 0.0007 | 0.0002 |
| 0.81 (τ_u 0.08) / 0.80 (τ_b 0.10) | 0.0015 | 0.0036 |
| 0.61 (τ_u 0.10) / 0.59 (τ_b 0.20) | 0.0069 | 0.0387 |

Plane truncation (2-bit, rounded to the plane centre) loses more than the weak experts contribute. Floor: 0.58 bytes
even with every non-top-1 pair low-bit. `data/measurements/served_k/quality_lowbit.json`.

## 2. Order and queue (3090 Ti, serial)

Union gate done 11-10 03:56 (category ratios vs bf16 parent; native = int4.json of 11-04):

| category | native int4 | τ_u 0.10 | τ_u 0.08 |
|---|---:|---:|---:|
| code (generation: he+, mbpp+, lcb) | 0.966 | **0.937** | 0.947 |
| knowledge (mmlu_pro / arc) | 0.990 | 0.982 (mmlu_pro 0.960) | 0.986 |
| code_ll | 0.989 | 0.990 | 0.987 |
| math | 1.001 | 0.998 | 0.999 |
| long_context | 0.982 | 0.997 | 0.993 |
| lm (lm_code anomaly 1.10 / 1.05: pending nativerr) | 0.997 | 1.030 | 1.010 |

Reading: the drop costs code generation ~2–3% relative (all three tasks fall) and mmlu_pro ~2% at 0.10; 0.08 is
about half the cost. Long-context gains are small-n noise.

| unit | what | script | output | ETA (11-10) |
|---|---|---|---|---|
| `oops-union-gate` | quality gate τ_u 0.10, then 0.08 | `scripts/queues/union_gate_1108.sh` | `$E/int4_tu10.json`, `int4_tu08.json` | ~01:30 / ~08:00 |
| `oops-deepk` | X1 sweep | `scripts/queues/deepk_union_1109.sh` | `data/measurements/deepk_1109/` | ~10:00 |
| `oops-moerows` | X2a: sparse-slot check + R = 1..128 cost curve (`scripts/bench_moe_rows.py`) | `scripts/queues/moe_rows_1109.sh` | `data/measurements/moe_rows/x2a.jsonl` | ~10:30 |
| `oops-nativerr` | native int4 re-run on the current engine (6 likelihood tasks): gate verdict + lm_code anomaly | `scripts/queues/native_rerun_1109.sh` | `$E/parts/int4_now_<task>.json` | ~11:00 |
| `oops-lowbit` | X3 step 1: GPU tests + dNLL at τ_b 0.06–0.30 vs τ_u 0.10 (moved after nativerr, 11-10 04:40) | `scripts/queues/lowbit_1109.sh` | `data/measurements/served_k/quality_lowbit.json` | ~13:00 |

X3 emulation code: `OOPS_MOE_LOWBIT_TAU` in `prefill_fast.moe_fast` (two expert passes, full and high-plane
`quant.hiplane_int4`, summed in fp32), mask `ref_ops.lowbit_mask` (union-level over groups of 4, never top-1). It is
in the eval fingerprint. Unset, nothing changes. CPU tests: `tests/test_lowbit.py`.

After the results: X2b/c if X2a holds (≥ 70% SOL at R = 32); X3 kernel if the decision rule holds; X4 after.
None of these needs the A6000.

### Results 11-10 night (X4, X2b-0)

**X4 draft/verify overlap: REJECT on the existing profile, no run.** `profiles/35b_int4_4k_k4split`: the draft chain is
mtp_dense 285 + draft_head 219 + mtp_attn 91 µs per k4 cycle (10% of 5.79 ms), and mostly bandwidth-bound (70% / 97% /
39% SOL), so a parallel branch cannot hide it behind the (also bandwidth-bound) verify. Pre-drafting only the first
token in all-accepted cycles (~50%) hides ~150 µs × 0.5 ≈ 1.3% < the 3% decider.

**X2b-0 batched non-MoE cost (`scripts/bench_batch_cost.py`, `data/measurements/batch_cost/x2b0_{chunk,qgemm}.jsonl`,
1860 MHz).** µs per step, B independent streams, plain decode:

| ctx | B | dense (gemv / 8-row chunks) | dense qgemm | attn (10 L) | gdn (30 L) | head int8 (best) |
|---|---:|---:|---:|---:|---:|---:|
| 4k | 1 | 883 | — | 185 | 239 | 540 |
| 4k | 8 | 1107 | 8223 | 878 | 1237 | 668 |
| 4k | 32 | 4118 | 7978 | 3092 | 4706 | 813 |
| 4k | 64 | 8124 | 8122 | 5922 | 9304 | 1058 |
| 32k | 1 | 883 | — | 894 | 240 | 540 |
| 32k | 32 | 4103 | 7989 | 23031 | 4707 | 813 |

- GDN: ~147 µs per stream per step = fp32 state (2 MB/layer) read + written, at SOL. It does not batch.
- Attention at 32k: ~720 µs per stream per step (fp16 KV, ~81% SOL). It does not batch.
- Dense: no kernel today reads the weights once for 16–64 rows (qgemm is ~8 ms flat at small M); a B ≤ 64 gemv is
  needed (as X2a did for the MoE).
- Projection (measured parts + X2a MoE × 40 + 0.5 ms glue; the model overestimates B = 1 by ~1.2 ms vs the engine's
  3.2 ms plain step, so the aggregates below are conservative): with a read-once dense kernel, aggregate tok/s
  4k: B 8 / 16 / 32 / 64 = 775 / 1005 / 1279 / 1688; 32k: 525 / 602 / 712 / 822. Single-stream k3 today: 627 (4k),
  532 (32k). The earlier 1,800 at B = 32 assumed 3.4 ms non-MoE; measured is ~10 ms at 4k.
- Reading: X2b is worth ~1.6–2.7× aggregate only for short contexts (≤ 4–8k) and many streams; at 32k it gives
  ≤ 1.3–1.5× because the per-stream KV and GDN state reads dominate. int8 KV halves the attention term.

### Results 11-11 (n-gram copy drafts: exact, +10–13%; now `OOPS_NGRAM=6`)

`data/measurements/ngram_1111/`, served head8 build, 1860 MHz, same-session k3 baseline. Agent replay = 24 held-out
OpenHands turns (1.7k–23k ctx); wall tok/s:

| workload | k3 | k3 + ng=6 | ng=12 | ng=4 | ng=3 |
|---|---:|---:|---:|---:|---:|
| agent replay T=0 | 623 | **687–692** | 677 | 662 | 644 |
| agent replay T=1 | 628 | **702–710** | 694 | 684 | 643 |
| head4 build, agent T=0 / T=1 | 665 / 656 | **722 / 709** | 711 / 704 | | |
| FineWeb 4k T=0 / T=1 (GPU tok/s) | 630 / 466 | **714 / 464** | | | |
| FineWeb 32k T=0 / T=1 | 559 / 415 | **628 / 405** | | | |

- Shorter n-gram continuations (ngram_k 4–5), k2 or k4 MTP under the n-gram: all worse than k3 + ngram_k 7.
- History window 64k vs 4k: +0.5–1% on agent replay → default `OOPS_NGRAM_WINDOW` = 65536.
- Greedy identity vs plain decode: 20/24 turns (k3 alone 18/24; near-tie fp rounding of the T-row verify, same class).
- Cost: per-cycle host sync, −1…−2% when nothing matches (FineWeb T = 1).
- Wiring: `generate_spec(ngram=None)` reads `OOPS_NGRAM` (default 0, so benches / evals are unchanged).
- Also 11-11: GDN replay2 ablation (`data/measurements/gdn_1111/`): no-chain floor 7.0–7.4 µs vs 4.5 µs SOL, chain
  +3.4 µs at T = 4, epilogue ~0; ceiling ~2% of a cycle → parked.

## Result 11-11: int4 lm_head (head4) gate: worse than head8, not shipped

v3t child gate vs the bf16 parent (`evals_v3t/int4_head4.compare.json` vs `int4.compare.json`), MTP-k3 verify:

| category | head8 (served) | head4 |
|---|---:|---:|
| pooled | 0.9875 | 0.9849 |
| lm | 0.9974 | 0.9946 |
| code_ll | 0.9890 | 0.9922 |
| knowledge | 0.9898 | 0.9901 |
| math | 1.0008 | 1.0000 |
| code | 0.9660 | 0.9451 |
| long_context | 0.9817 | 0.9872 |

The code drop is in humanevalplus (0.793 → 0.774) and mbppplus (0.743 → 0.722); lcb is flat (0.2455 → 0.2464).
The +5–6% agent tok/s (665/656 → 722/709 with ng=6) does not pay for −2% on code. Served stays head8 + OOPS_NGRAM=6.

## Result 11-11: attention row-chunk grid for verify T > 4 (shipped, default `OOPS_ATTN_SPLIT=2`)

- Problem: G = 8 caps attn_step at T = 4 rows per launch; T = 5..8 (k4 MTP, n-gram k = 7) ran sequential row-chunk
  launches, each re-reading the whole KV cache. Fix (`oops/kernels/step.py`): one launch, grid (chunk, split, head)
  with the chunk as the fastest dim (chunks share KV tiles through L2), every chunk takes the new keys from
  registers, splits divided by the chunk count (one wave). `OOPS_ATTN_SPLIT=1` = old path.
- Kernel (fp16 KV, per layer): T8 4k 45.4 → 27.1 µs, T8 32k 172.9 → 122.6 µs, T5 4k 40.3 → 26.0 µs; T ≤ 4 unchanged.
- Tests: `test_attn_step_wide` (35B dims, T 4/5/6/8, both modes) + existing attn tests: 160 passed.
- Engine A/B, agent replay 24 turns, same session, 1860 MHz (`data/measurements/kernel_1111/replay_split{1,2}.json`), tok/s:

| config | T0 split1 | T0 split2 | T1 split1 | T1 split2 |
|---|---:|---:|---:|---:|
| k3 (control) | 641.4 | 639.1 | 623.6 | 629.9 |
| k3:ng=6 (served) | 699.9 | 708.0 | 719.5 | 713.8 |
| k4:ng=6 | 687.8 | 717.8 | 681.5 | 707.8 |
| k4 | 608.2 | 639.6 | 590.5 | 636.1 |

- The old "k4 cliff" was attention: k4 now equals k3 without n-gram and ties k3 with n-gram.

### k pick after the fix (48 turns, ng=6, `data/measurements/kernel_1111/replay_kpick.json`), tok/s GPU

| config | T0 | T1 |
|---|---:|---:|
| k3 (served) | 698.7 | 688.7 |
| k4 | 695.4 | 689.8 |
| k5 | 704.9 | 691.0 |
| auto | 698.9 | 689.0 |

Flat within ~1%: k3 stays (fewest graphs, best at T = 1 without n-gram). auto = k3 (FastMoE auto_k_max 3).

### Longer n-gram continuations (verify T > 8): parked, ≤ ~1–3% best case

- Offline sim, exact at T = 0 (`scripts/ngram_len_sim.py` on the dumped greedy tokens; replay_bench now writes
  `toks`): ngram_k 7 → 1176 cycles (engine 1177). ngram_k 11 / 15 / 31 save 6.5 / 8.8 / 12.9% of cycles; break-even
  wide-cycle cost 8.95 / 9.88 / 12.15 ms vs ~7.0 ms for a T = 8 n-gram cycle.
- 16-row dense GEMV built (`gemv_mmaa_kernel` H2: two interleaved 8-row CTAs per tile, bit-identical to two 8-row
  calls; kept, used only for B > 8): per cycle +388 µs dense, +327 µs lm_head (L2 dedup poor on the 500 MB head);
  experts (x2a correlated scaling) ≈ +1.4 ms → c16 ≈ 9.5 ms. Gated by match length (sim): best +2.7% (ngram_k 11,
  at an optimistic c12 = 8.3 ms; 12 rows cost the GEMVs as much as 16) → ≈ 0–1.5% realistic. Not worth wiring
  GDN / MoE / top-k / sampling / ring to T = 16.
- Also measured, parked: top-k num_warps (4 is best, T8 6.17 µs); skipping the wasted MTP draft after n-gram →
  n-gram cycles (17–18% of cycles × ~0.45 ms ≈ 1.2%, below the 3% decider like X4).
- Lossless single-agent levers are below the 3% decider now. Remaining speed levers are lossy (union drop τ_u, gate
  table above) or multi-stream (X2b).

## Result 11-12: n-gram cycles skip the MTP draft chain (shipped, default OOPS_NG_NODRAFT=1)

An n-gram verify cycle no longer runs the MTP draft chain (~0.45 ms). If the next cycle has no n-gram proposal, a
draft-only graph (`spec_graph(..., draft="only")`, `program_draft(advance=False)`) makes the drafts first; nodraft
programs end with a `cycle_end` op (POS += acc+1, REP = acc+1) that the last draft_finalize used to do.
Same-session interleaved A/B, 24 turns, k3:ng=6 (kernel_1111/replay_nodraft{0_1,1_2,0_3,1_4}.json):

| T | off tok/s (run1, run3) | on tok/s (run2, run4) | gain |
|---|---|---|---|
| 0 | 708.1, 708.4 | 719.1, 719.5 | +1.6% |
| 1 | 711.3, 711.8 | 726.0, 726.5 | +2.1% |

Tokens identical on all 24 turns at T 0 and 1; tok/cycle unchanged (4.137 / 4.259). Tests: test_spec_ngram,
test_spec_sampling, test_spec_qwen35, test_fast_moe_mma, test_fast_qwen35 pass. OOPS_NG_NODRAFT=0 restores old path.

## Result 11-12: union expert drop τ_u as a lossy speed tier (agent replay, served engine incl. nodraft)

`scripts/queues/tau_u_speed_1112.sh`, 3090 Ti 1860 MHz, replay_bench 24 turns, k3:ng=6, int4 head8_mtpq, 2 interleaved runs
(runs identical to 0.1 tok/s; 0 contaminated turns). Files `data/measurements/tau_u_1112/replay_tu*_{1,2}.json`.

| τ_u | T0 tok/s | T1 tok/s | T0 tok/cycle | T1 tok/cycle | gain T0 / T1 | v3t pooled (11-10) | code gen |
|---|---|---|---|---|---|---|---|
| 0 (int4) | 721.1 | 727.8 | 4.137 | 4.259 | — | 0.98746 | 0.966 |
| 0.08 | 798.4 | 766.7 | 4.436 | 4.222 | +10.7% / +5.3% | 0.98715 | 0.947 |
| 0.10 | 798.0 | 768.6 | 4.058 | 3.838 | +10.7% / +5.6% | 0.98911 | 0.937 |

Per-cycle cost drops with τ_u (0.10 matches 0.08 tok/s at ~9% fewer tok/cycle); the tok/cycle differences are mostly
text changes (lossy outputs differ). Both tiers REJECT the 1.000 gate, like the shipped int4 tier. Drop-aware QAD
(`scripts/qad/train_35b.py`, run d10, oops-qad35 on the A6000) is training to heal τ_u 0.10; gate follows in the same unit.

### 11-12: drop-aware QAD of the τ_u 0.10 tier (plan/FINETUNE.md Q1+Q4)

Student `oops/qad/student_moe.py` (frozen int4 codes, trainable per-group s/b + norms, served union drop in the
forward), teacher = bf16 parent top-64 over 22.7M tokens (`scripts/qad/teacher_logits_35b.py`), trainer
`scripts/qad/train_35b.py`, ~790 tok/s on the A6000. Val KL to parent (32 seqs), drop on / off:

| run | lr_sb / lr_norm | p_drop | init | best / end |
|---|---|---|---|---|
| d10 | 1e-3 / 1e-4 | 1.0 | 0.0577 / 0.0352 | s200 0.0610 / 0.0463 (diverged, stopped) |
| d10b | 3e-4 / 1e-5 | 0.7 | 0.0578 / 0.0347 | s100 0.0518 / 0.0327, s400 0.0522 / 0.0353 (stalled, stopped) |
| d10c | 1e-4 / frozen | 0.7 | 0.0576 / 0.0349 | s488 (8M tok) 0.0502 / 0.0308 |

Gate v3t (maxtps_a2), category ratios vs parent (lm / code_ll are leak-biased under the drop):

| tier | lm | code_ll | knowledge | math | code | long_ctx | instr | pooled |
|---|---|---|---|---|---|---|---|---|
| int4 | 0.9974 | 0.9890 | 0.9898 | 1.0008 | 0.9660 | 0.9817 | 1.0735 | 0.98746 |
| int4 τ_u 0.10 | 1.0302 | 0.9904 | 0.9816 | 0.9984 | 0.9368 | 0.9972 | 1.1176 | 0.98911 |
| + QAD d10b s400 | 1.0025 | 1.0101 | 0.9902 | 0.9919 | 0.9797 | 0.9802 | 1.0588 | **0.99240** (REJECT) |
| + QAD d10c | 1.0301 | 0.9996 | 0.9923 | 0.9968 | 0.9608 | 0.9852 | 1.0441 | **0.99410** (REJECT) |

Pooled is distorted by the lm leak bonus (lm_code ratio: untrained 1.104, d10b 1.025, d10c 1.101). Mean of the
leak-free gating categories (knowledge, math, code, long_ctx): int4 0.9846, τ_u 0.10 0.9785, d10b 0.9855,
d10c 0.9838. **Conclusion: drop-aware QAD brings the τ_u 0.10 tier back to native-int4 quality (both runs, within
noise of each other) at +10.7% / +5.6% speed; neither passes the 1.000 gate (nor does native int4).** d10c he+ 0.8049,
mbpp+ 0.7302, lcb 0.2370, gsm8k 0.9333, mmlu_pro 0.5983, vt_8k 0.7078, vt_32k 0.6051. Lower val KL (d10c) did not
give better generative scores than d10b. Serve candidate: `data/qad/runs/d10b/qad_d10b_s400/qweights.pt` or
`data/qad/runs/d10c/qad_d10c/qweights.pt` with OOPS_MOE_TAU_U=0.10.

QAD heals code gen past native int4 (he+ 0.8171 = parent, int4 0.7927, untrained 0.7622; mbpp+ 0.7566 / 0.7434 /
0.7249; lcb 0.2332 / 0.2455 / 0.2408 is the exception). Costs: vt_8k 0.7147 (int4 0.7599), vt_32k 0.5714 (0.6275).
Same int4 codes → served speed = the τ_u 0.10 row above (+10.7% T0 / +5.6% T1 vs int4). d10c drop-off (τ_u 0) gate:

| tier | lm | code_ll | knowledge | math | code | long_ctx | instr | pooled |
|---|---|---|---|---|---|---|---|---|
| int4 | 0.9974 | 0.9890 | 0.9898 | 1.0008 | 0.9660 | 0.9817 | 1.0735 | 0.98746 |
| int4 + QAD d10c, drop off | 1.0059 | 1.0012 | 0.9935 | 1.0032 | 0.9461 | 0.9844 | 1.0441 | 0.98910 (REJECT) |

No leak with the drop off, so the lm / code_ll gains are real (lm_code 0.3280 vs 0.3373, cll_he+ 0.2691 vs 0.2720),
but code gen is worse (he+ 0.7561 vs 0.7927, mbpp+ 0.7434 = int4, lcb 0.2455 = int4); leak-free 4-category mean
0.9818 vs int4 0.9846. **QAD does not improve the drop-off int4 tier; use the QAD checkpoint only with τ_u 0.10.**
