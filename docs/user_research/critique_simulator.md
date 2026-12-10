# Critique: the user's RTX 3090 Ti simulator + architecture search, checked against our measurements

2026-11-01, CPU only. Subject: `docs/user_research/oops_profiling/` (hw.py, sim.py, sim3.py, graph3.py, arch.py, perf.py, spec.py, mix.py, final_table.py, profiling/mk_opt.py, report.html, final.html), plus `Tailord 3090 Ti Designs.md` and `Tailord RTX 3090 Ti profiling plan.md`.
Our data: `hw/3090ti/constants.yaml`, `hw/3090ti/dram_vs_ctas_run/constants.yaml`, `data/measurements/{gemv,megakernel,des_calibration,attn_gdn,fast_ops,fast_decode}`, `docs/baselines_3090ti.md`, `docs/fast_decode_3090ti.md`, README (megakernel v0), `plan/PLAN.md`.
Method: I copied their code into a scratch dir and ran it unchanged, then ran it again with constants swapped and monkey-patched hooks. The scripts are in `docs/user_research/sim_recal/` (`scen.py` is the scenario runner, described in §2). Every "before" number below reproduces their published figure exactly.

**Bottom line.** The simulator itself is reasonable. Ported to our card it predicts llama.cpp within about 5–10% and our own int4 fast path within about 3–5% with no MTP. The reason is that their assumed 0.87 stream efficiency happens to equal what our kernels *effectively* achieve. The raw DRAM rate is higher, at 0.92. If you plug in our microbenchmark constants on their own, the predictions get *faster* (+1–13%), because the real losses are per-kernel inefficiencies that the model leaves out. Their model also has the MTP verify pass at almost no cost and assumes weight prefetch hides every sync; neither holds on our card. Anchored on what we measured, the headline numbers fall **13–29%**: 1,240 → ~906, main 1,190 → ~890, n-gram 1,643 → ~1,170. Several untested assumptions can each cost another 10–40%.

---

## 1. What their simulator models

**Pipeline.** A genome (Qwen3-Next-style hybrid: r Gated-DeltaNet layers per attention layer, fine-grained MoE, bits, MTP depth, vocab, Engram, loops, resident core) is built by `arch.py` / `graph3.py` into an op DAG for one decode step. Each GEMV is cut into weight tiles (default 32 KB, at most 336 tasks per op), attention into split-KV chunks, and there are DeltaNet recurrence, router, shared and routed experts, LM head and sampling. Three evaluators run on that DAG:

| Evaluator | Model | Used for |
|---|---|---|
| `sim.py` (v1/v2) | 84 SM queues, round-robin. Each task is a DRAM fluid flow water-filled over `eta·peak`, capped per SM at `cap_sm`, then a compute tail plus `t_task`. A cross-SM dependency costs `t_sync` (megakernel) or `t_launch` (kernel mode). It prefetches the first `page_bytes` of the next task, except routed experts without pre-gating. | report.html (1,240 tok/s), surrogate fit, llama.cpp validation |
| `sim3.py` | Per SM: 4 pipes (tensor, CUDA, issue, DRAM), up to K=3 concurrent lanes, iterative water-filling, a producer lane that prefetches weight pages, true DAG deps (local = same SM, no sync) | Designs table "1 agent" and "+n-gram" columns |
| `perf.token_time_fast` | Surrogate: Σ max(bytes/min(bw, n·cap), flops/rate) + k_op per op (+k_route), fitted to sim.py (MAPE 2–8%) | the search and mix.py ("8 agents") |

Tokens per second = acceptance × chars-per-token/4.2 ÷ (m·t_draft + t_verify(n=m+1)). With n>1, verify runs on tensor cores padded to n=8. The n-gram column (`spec.py`) assumes p_hit 0.8, per-token q 0.9, k=8, 0.5 µs per draft token, and DeltaNet rollback recompute off the critical path. The "8 agents" column (`mix.py`) is a weighted average over A∈{1,2,4,8} active agents with adaptive MTP. It includes ρ=5 prefill tokens per generated token at 48 TF, with t = max(decode, tc + prefill).

**Constants and assumptions** (value, their source tag; ⇒ our measurement):

| Constant | Theirs | Tag / source | Ours (measured) |
|---|---|---|---|
| n_sm, dram_peak, L2, VRAM | 84, 1008 GB/s, 6 MB, 24 GB | SPEC | same |
| clock_hz | 1.86 GHz | SPEC boost | 2.025–2.04 GHz sustained, unlocked (constants.yaml) |
| tc_flops_fp32acc | 80 TF | SPEC | 83.9 TF (fp16-acc16 164, int8 248 TOPS) |
| cuda_flops | 40 TF | SPEC | FFMA 37.4 TF |
| **eta_stream** | **0.87** | ASSUMED | read max 951.5 GB/s = 0.944; sustained ≥32 CTAs 930 = **0.923** |
| **cap_sm** | **24 GB/s** | ASSUMED (Little's law) | **52.8 GB/s** for 1 CTA, linear to 8 CTAs (dram_vs_ctas). In-situ DES fit for int4 megakernel GEMV is 10–32 GB/s per CTA (compute-bound, ill-conditioned) |
| **t_sync** | **1.0 µs** | ASSUMED | flag round trip 0.71–0.87 µs, 84-CTA barrier 0.57 µs; **in-situ DES t_signal 1.37–3.87 µs** (des_calibration, 4 fits) |
| **t_task** | **0.8 µs** | ASSUMED (setup + activation load) | dispatch 173–208 ns static / 533–564 ns dynamic; **in-situ dispatch 0.15 + act 0.66 (GLU 1.26) + epilogue 0.27 ≈ 1.1 µs (GLU 1.8 µs)** |
| page_bytes / prefetch | 64 KB, "core megakernel win, −13.8% without" | design | **L2 prefetch pf2 measured 2.6–5% slower on int4 (fp16 ±0.3%); cp.async ring slower** |
| t_launch (kernel mode) | 3.0 µs (2.1 on 3090 fit) | ANCHOR, llama 7B/13B 2023 | CUDA-graph node 0.63 µs; our fused kernels ~2.7 µs fixed cost each |
| MEGA_ATTN_EFF | 0.80 (hd≥128) | "fitted 0.70–0.85" from llama.cpp | ours, split-K flash-decode (4 kv × 256): fp16 65% @4k → 99% @128k; int8 KV 43% @4k → 87% @128k; 52% at 4k in the full step. GQA-8 / 1-kv-head not measured |
| GEMV dequant cost | 2 flop-eq/weight (int), 3 (LUT), +2 FMA | ASSUMED, "8× headroom" | int4 GEMV 67–92% SOL at B=1. **int3 40–66% SOL at B=1, 37–59% at B=2–8** (our first-cut kernel) |
| n>1 verify | mma padded to 8, effectively free | SPEC | int4 GEMV %SOL relative to B=1: B=2 0.94, B=4 0.80, B=8 0.77 (FMA and MMA paths). Measured MTP verify +0.73 ms/step (+20%) |
| resident state budget | 84×32 KB smem + 3 MB L2 (+8 MB registers if reg_state) | ASSUMED | not measured. LUT3 needs 197 regs/thread (their own compile_check) |
| iss_cuda / iss_tc / iss_byte | 1/64, 1/4096, 1/512 | ASSUMED | not measured |
| acceptance | a1 = 0.85 (×0.97 subset head), ×0.92 per depth → MTP-1 1.82, MTP-2 2.45, MTP-3 2.89 | DeepSeek-V3 | MTP-1 measured 0.71 / 0.88 / 0.96 at d=0/4k/32k (int4 + int8 head); 0.63 / 0.80 / 0.93 for int4all. **Depth ≥2 not measured** |
| expert union | n_eff = b·(1+0.7(n−1)) | ASSUMED | not measured |
| n-gram | p_hit 0.8, q 0.9, k=8, 0.5 µs/token | SuffixDecoding SWE-bench anchor | not measured |
| Engram | rows prefetched one step ahead over PCIe, off the critical path | design | **PCIe 3.3 GB/s (gen3 ×4)**; latency of draft-token rows not measured |
| prefill | 0.6 × 80 TF, ρ=5 | ASSUMED | llama.cpp Qwen3.5-4B pp4096 8.3k tok/s ≈ 70 TF-eq (int8 MMQ); our MoE/LUT prefill not measured |
| usable_vram | 22 GiB | ASSUMED | not measured; card total 24 GiB minus context |

---

## 2. Headline predictions re-run with measured constants

Scenarios (all on their code; S4 is our best estimate):

- **S0** theirs: reproduces report.html and Designs.md exactly.
- **S1** only their 4 assumed constants swapped: eta 0.923, cap 52.8 GB/s, sync 0.87 µs, task 0.21 µs (micro values).
- **S2** = S1 + clock 2.025 GHz, TC 83.9 TF, FFMA 37.4 TF, attn_eff 0.87 (our 128k int8-KV figure).
- **S3** = S2 with the **in-situ megakernel** values: t_sync 1.37 µs, t_task 1.1 µs, **no prefetch** (page = 0, as measured).
- **S4 (anchored)** = S3 with effective eta 0.88 and a verify-GEMV penalty (bytes × [1 + 1.5·(1/eff(n) − 1)], with eff(n) from our B-row GEMV ladder). Both knobs are fitted so their sim3 reproduces **our measured Qwen3.5-4B int4 fast path**: 278.9 tok/s at 4k without MTP and 435.8 tok/s with MTP-1 at acceptance 0.88. Held-out checks: d=0 292.7 vs 291.7 measured (+0.3%), 32k 203 vs 215 (−5.6%).
- **S5** = S4 with 3-bit GEMVs at our *measured* int3 kernel efficiency (dec ≈ 22 flop-eq/weight instead of 2–3).
- **S6 pessimistic** = S4 with t_sync 2 µs, attn 0.7, routed-expert tiles at 80% efficiency, int3 as S5, MTP depth decay 0.8.

tok/s at 128k (report winner: 8k). An asterisk (*) marks designs whose 8-agent KV at 128k does **not fit** their own 22 GiB limit.

| Design | Metric | S0 theirs | S1 4 consts | S2 all micro | S3 in-situ | **S4 anchored** | S5 +int3 kernel | S6 pessim. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Report winner (8k, MTP-2) | 1 agent | **1,240** | 1,403 | 1,412 | 1,061 | **906** (−27%) | 639 | 550 |
| Lite | 1 agent | 1,153 | 1,198 | 1,221 | 1,127 | **872** (−24%) | 813 | 665 |
| | + n-gram | 1,622 | 1,673 | 1,685 | 1,624 | **1,165** (−28%) | 1,121 | 951 |
| | 8 agents | 1,054 | 1,054 | 1,105 | 1,100 | **1,043** (−1%) | 656 | 572 |
| main | 1 agent | 1,190 | 1,201 | 1,228 | 1,142 | **891** (−25%) | 809 | 666 |
| | + n-gram | 1,643 | 1,671 | 1,697 | 1,629 | **1,173** (−29%) | 1,120 | 951 |
| | 8 agents* | 1,005 | 1,005 | 1,053 | 1,050 | **1,004** (0%) | 626 | 546 |
| XL | 1 agent | 1,101 | 1,164 | 1,170 | 1,089 | **833** (−24%) | 806 | 640 |
| | + n-gram | 1,431 | 1,509 | 1,519 | 1,460 | **1,035** (−28%) | 1,021 | 847 |
| | 8 agents* | 964 | 964 | 1,011 | 1,009 | **951** (−1%) | 568 | 490 |
| Pool | 1 agent | 828 | 859 | 868 | 786 | **724** (−13%) | 557 | 549 |
| | + n-gram | 1,529 | 1,581 | 1,590 | 1,517 | **1,109** (−27%) | 1,040 | 915 |
| | 8 agents | 1,196 | 1,202 | 1,259 | 1,219 | **1,006** (−16%) | 714 | 649 |
| Deep | 1 agent | 437 | 471 | 471 | 440 | **347** (−21%) | 339 | 266 |
| | + n-gram | 551 | 590 | 587 | 562 | **417** (−24%) | 415 | 344 |
| | 8 agents* | 459 | 468 | 483 | 468 | **401** (−13%) | 270 | 230 |

Reading the table:
- Raw microbenchmark constants (S1/S2) make every design **faster**. Their 0.87 was never a DRAM number; it stands in for kernel losses.
- What removes the speed is (a) prefetch not helping (S3: −5 to −25%, worst on the winner because its MoE experts relied on prefetch) and (b) the verify pass not being free (S4). The verify penalty hits MTP-3 and especially n-gram k=8 (n=9) hardest. Without it (`verify=0`), main is 1,103 / 1,568.
- "8 agents" is barely moved by decode constants because `mix.py` is **prefill-bound** at A≥4 (ρ=5 at 48 TF; see the check below). That column is a statement about the ρ and prefill assumptions, not about the decode simulator. It does react to the int3 decode cost (S5 −35%), because the dequant cost also applies to the n=4–8 verify on CUDA cores.
- The ranking is stable: Lite ≈ main > XL > Pool ≫ Deep (1 agent), Pool best at 8 agents in every scenario.

Mix boundedness check (main, S0): A=1/2/4/8 decode 902/682/584/572 µs vs tc+prefill 968/860/1,025/954 µs, so prefill-bound at every A. Under S4, decode-bound at A=1–2 and prefill-bound at A=4–8.

---

## 3. Does their simulator reproduce our measured numbers?

**llama.cpp (kernel mode, `validate.kernel_ops`).** Their 3090 fit gives t_launch 2.1 µs, attn_eff 0.85 and 10 aux kernels per layer; we ported it to the 3090 Ti (n_sm 84, 1008 GB/s). Q4_K_M uses their 4.9 bpw, Q8_0 8.5, F16 16.

| Model / quant | measured 0 / 4k / 32k | their hw.py defaults | their fit, ported | fit + our DRAM/compute |
|---|---|---|---|---|
| Qwen3.5-4B Q4_K_M | 193.1 / 188.1 / 156.1 | −3.3 / −3.3 / −2.4% | **+5.1 / +4.6 / +1.0%** | +9.8 / +8.9 / +5.6% |
| Qwen3.5-4B Q8_0 | 144.7 / 141.6 / 122.9 | −3.8 / −3.6 / −3.1% | +2.2 / +2.1 / −0.5% | +7.2 / +6.9 / +4.4% |
| Qwen3.5-4B F16 | 92.8 / 91.7 / 83.5 | −7.7 / −7.8 / −7.1% | −4.3 / −4.4 / −5.5% | +0.9 / +0.6 / −0.5% |
| MiniCPM4.1-8B Q4_K_M | 150.5 / 147.3 / 126.4 | −15.6 / −17.7 / −16.2% | **−10.7 / −12.9 / −11.8%** | −6.5 / −8.8 / −7.7% |
| MiniCPM4.1-8B Q8_0 | 97.0 / 95.4 / 86.1 | −12.4 / −13.7 / −12.9% | −9.0 / −10.3 / −9.7% | −4.3 / −5.7 / −5.1% |
| MiniCPM4.1-8B F16 | 56.1 / 55.5 / 52.2 | −11.7 / −12.4 / −11.9% | −9.8 / −10.4 / −10.0% | −4.8 / −5.5 / −5.1% |
| MAPE (max) | | 9.3% (17.7) | 6.9% (12.9) | 5.5% (9.8) |

These checks are honest blind ones: neither model was in their data, and Qwen3.5's GDN state traffic (100 MB/token, fp32) is modelled correctly. Two systematic biases show up. The model overpredicts quantized Qwen3.5, whose small GEMVs (2560-wide) run at 57% of BW in llama.cpp, and it underpredicts MiniCPM's big GEMVs. Each kernel is charged one flat efficiency regardless of shape. Our gemv data says shape matters: int4 runs at 67% for 2560×2560 vs 92% for 12288×4096.

**Our fast path (Qwen3.5-4B int4 linear + int8 head; their megakernel mode).**

| | measured | sim.py, their consts | sim3, their consts (page 0) | sim3, measured micro | sim3, in-situ, page 0 | S4 anchored |
|---|---:|---:|---:|---:|---:|---:|
| no MTP, 0k | 291.7 | 301.8 (+3.5%) | 296.4 (+1.6%) | 342.7 (+17.5%) | 305.0 (+4.5%) | 292.7 (+0.3%) |
| no MTP, 4k | 278.9 | 287.9 (+3.2%) | 282.3 (+1.2%) | 323.6 (+16.0%) | 290.1 (+4.0%) | fitted |
| no MTP, 32k | 215.3 | 207.8 (−3.5%) | 204.9 (−4.9%) | 229.7 (+6.7%) | 212.3 (−1.4%) | 203.3 (−5.6%) |
| MTP-1, 4k (acc 0.88) | 435.8 | 479.5 (+10.0%)† | 476.0 (+9.2%) | 536.3 (+23.1%) | 484.0 (+11.1%) | fitted |
| verify − step | +0.36 ms (+0.73 incl. draft) | +0 ms | +0.065 ms | +0.10 ms | +0.11 ms | +0.36 ms |

† using their acceptance (1.85) instead of the measured 1.88.

Verdict on the simulator: **without MTP it reproduces our hand-written path within ±5% with their constants.** It treats MTP verify as about 3× too cheap, and its "megakernel" gains over our CUDA-graph path come from mechanisms we have not been able to measure (prefetch hiding syncs). Note that their own megakernel prediction for Qwen3.5-4B (288 tok/s) is almost exactly our CUDA-graph path (279). That matches our measured megakernel v0 ≈ CUDA graph (int4 chain 85.8% vs 86.7% of BW). So for a dense hybrid their sim does *not* predict a megakernel speedup, and the 2.9× "megakernel is worth" claim in report.html comes from comparing against a slow kernel-per-op baseline (t_launch 3 µs + 10 aux kernels per layer) on a 140+ op MoE graph.

---

## 4. Contradicted or untested high-impact assumptions, with sensitivity

### Their own `mk_opt sens` (main, 128k, 2-unit proxy, page 64 KB)

Their constants: eta −0.85, TC −0.15, t_sync +0.02, cap +0.01, t_task +0.01 (reproduced, `profiling/results/sens_main.json`). With our measured constants: eta −0.73, TC −0.18, cap +0.08, iss_cuda +0.05, t_task +0.01, t_sync 0.00.

The tool keeps prefetch on, so it structurally *cannot* see sync or task-setup cost. It also only perturbs ±25% around the base, while the measured gaps are 1.4–4× (sync) and 1.4–5× (task). The one-at-a-time runs below therefore start from S4 (no prefetch) and use the measured ranges.

### One-at-a-time from S4 (main / Pool, 128k; 1 agent, + n-gram, 8 agents)

| # | Assumption | Our evidence | Test value | main 1-agent | main + n-gram | Pool 8 agents | Status |
|---|---|---|---|---:|---:|---:|---|
| — | S4 base | | | 891 | 1,173 | 1,006 | |
| 1 | **Tiny MoE expert GEMV efficiency** (512 × f512, d 2048: 2.1 M params ≈ 0.8 MB/expert at 3 bit, n=1 and n=3–4) | smallest shape measured is 2560² (3.4 MB int4): 67% B=1, 53% B=4. Expert tiles are 4× smaller and need a gather by id | eff 0.8 / 0.67 | 793 (−11%) / 717 (−20%) | 1,005 (−14%) / 882 (−25%) | 914 / 826 (−18%) | **untested, highest impact** |
| 2 | **MTP / n-gram verify ≈ free** | measured +0.36 ms verify (+10%) for T=2; GEMV B=4 80%, B=8 77% of B=1 | penalty ×0 / ×2 (theirs / 2× ours) | 1,103 (+24%) / 747 (−16%) | 1,568 (+34%) / 937 (−20%) | 1,212 / 852 | **contradicted** |
| 3 | **Prefetch hides sync** (−13.8% without it, in their report) | pf2 and cp.async ring measured slower | page 64 KB on (theirs) | 940 (+5.5%) | 1,212 (+3%) | 1,065 | **contradicted** (their sim gains 5–25%, we measure −3 to −5%) |
| 4 | **Router all-to-all bubble / sync** | in-situ t_signal 1.37–3.87 µs vs 1.0 assumed | t_sync 3.9 µs | 830 (−7%) | 1,118 (−5%) | 889 (−12%) | **contradicted (range)**. Winner −18%. Pre-gating is worth 0% once prefetch is off |
| 5 | Task setup | in-situ 1.1–1.8 µs (GLU) vs 0.8 | t_task 2.0 µs | 861 (−3%) | 1,148 (−2%) | 954 (−5%) | measured, moderate |
| 6 | **LUT / int3 dequant cost** (3 flop-eq, "8× headroom") | our int3 GEMV 40–66% SOL (int4 67–92%); LUT needs 197 regs → 2 CTAs/SM (their compile_check) | dec 22 flop-eq | 810 (−9%) | 1,120 (−5%) | 714 (−29%) | **contradicted by our first-cut kernel**; no LUT kernel exists |
| 7 | **MTP-2/3 acceptance** (a1 0.85, decay 0.92 → 2.45 / 2.89 tok/step) | MTP-1 only: 0.88 at 4k, 0.71 at d=0, 0.80 int4all; Qwen3.5 ships *one* MTP layer | a1 0.71 / decay 0.8 / a1 0.907 | 735 (−18%) / 820 (−8%) / 964 (+8%) | 1,152 / 1,164 / 1,184 | 938 / 1,006 / 1,034 | **untested beyond depth 1**; depth-1 is in their favour |
| 8 | Flash-decode at 128k (0.80) | 87% (int8 KV) / 99% (fp16) at 128k for 4 kv × 256. Their designs use 8q / **1 kv** × 128, not measured; llama.cpp GQA-8 ≈ 70% | 0.6 / 0.5 | 867 (−3%) / 845 (−5%) | 1,157 / 1,136 | 945 / 911 (−9%) | plausible, low impact |
| 9 | **8-agent union of experts** (n_eff 0.7 correlation) | none | independent (1.0) | 782 (−12%) | 958 (−18%) | 938 (−7%) | untested |
| 10 | **Engram over gen3 ×4 PCIe** (off critical path) | PCIe 3.3 GB/s; rows for *drafted* tokens are known only after drafting, so they cannot be fetched one step ahead | +5 / +20 µs per verify | 890 / 886 (−0.5%) | 1,172 / 1,168 | 1,006 | **speed impact small**; feasibility (latency, host gather) unmeasured. The quality claim is the risk |
| 11 | Register-resident DeltaNet state | **inactive in every design**: 14 MiB state > 13.75 MiB budget, so `state_resident()` is False and state is streamed | — | 0 | 0 | 0 | the "register-resident state" label is cosmetic; the bf16 state also breaks PLAN §2.2 (fp32 state) |
| 12 | bf16 state → fp32 (PLAN rule) | — | state_bf16 off | 874 (−2%) | 1,157 | — | low |
| 13 | **VRAM headroom** (21.9 / 22 GiB, 22 of 24 GiB usable) | not measured | batch 8 × 128k KV | main 22.4, XL 22.8, Deep 24.8 GiB → **do not fit**; their 8-agent column is reported anyway (`mix.rates` skips the check) | | | **contradicted by their own memory model** |
| 14 | 8-agent column = prefill at ρ=5, 48 TF | our dense prefill is about 70 TF-eq; MoE-512 / LUT3 prefill tiles (≈64 tokens/expert/chunk) not measured | — | — | — | prefill-bound | the column is mostly ρ × prefill efficiency |
| 15 | Bug: `spec._cache` keys on `id(g)` | Python reuses ids after GC; looping over designs returned about 1,620–1,634 for every n-gram cell until the cache was cleared | — | | | | latent; their published n-gram numbers happen to be right |

Stacked pessimistic case (S6: items 1@0.8, 4@2 µs, 6, 7 decay 0.8, 8@0.7): main 666 / 951 / 546, Pool 549 / 915 / 649, winner 550. That is **−44% to −46%** vs their table.

---

## 5. Verdict

**Credible**
- The simulator's structure and its batch-1 no-MTP predictions. It is within ±5% on our int4 fast path and 5–13% on llama.cpp for models it never saw, which is good for a pre-hardware model.
- The design ranking (Lite ≈ main > XL > Pool ≫ Deep for 1 agent; Pool best for 8 agents) and the qualitative levers: fill VRAM with inactive experts, few global layers, small vocab, MTP. Every scenario we ran preserves the ranking.
- The estimate that the hybrid MoE designs are 3–5× faster than our current Qwen3.5-4B path is directionally right, because the active bytes per token are about 4× smaller (≈0.75 GB vs 2.6 GB).

**Optimistic, and by how much** (our best estimate is S4: their code, anchored on our measured fast path)
- Report winner 1,240 → **~906 (−27%)**. Main 1,190 → ~890 (−25%). Lite / XL −24%. Pool −13%. Deep −21%.
- **+ n-gram column: −24 to −29%**. Verify over 9 tokens is far from free, and this column rests on p_hit 0.8 / q 0.9 from one SWE-bench anchor.
- **8-agent column: 0 to −16% under S4, but −35 to −50% if 3-bit kernels behave like our int3 kernel.** For main, XL and Deep the column is invalid: those designs do not fit 8 × 128k KV under their own 22 GiB limit.
- If expert tiles are as inefficient as our smallest measured GEMV (item 1), take another 10–25% off. Combined pessimistic: about −45%.
- "Megakernel is worth 2.9×" and "prefetch hides every sync" are not supported. On our card the megakernel equals CUDA graphs and prefetch loses.

**Measure first** (in impact order; these items decide whether ~900 or ~600 tok/s is the real number):
1. **Grouped tiny-expert GEMV**: 512 × (2048×512) at 3/4 bit, gather by id, n=1 and n=3–4, union of 8–20 experts. Report % SOL and in-situ t_task.
2. **A 3-bit / LUT3 GEMV that reaches ≥ 80% SOL at B=1 and B=4.** Our int3 kernel is at 40–66%. Until this exists, assume S5 (main ~810).
3. **Verify-pass cost at T=4 and T=9** on the fused step (we have only T=2: +0.36 ms). This sets the MTP-3 and n-gram columns.
4. **MTP-2/3 acceptance** with a chained Qwen3.5 MTP head (depth 1 = 0.88 at 4k, d=0 much lower), and n-gram p_hit on real agent traces.
5. **In-situ sync on the MoE all-to-all** (router → experts → combine) in the megakernel. DES fits put it at 1.4–3.9 µs, and the winner moves 18% across that range.
6. Re-fit `hw.measured()` from our constants.yaml / des_params.json instead of the 4 assumptions. Turn prefetch off by default until a mk_proto run shows a gain. Enforce the batch-8 VRAM fit in `mix.rates`. Fix the `spec._cache` key.
7. Lower priority: 1-kv-head flash-decode at 128k, Engram draft-token PCIe latency, MoE prefill efficiency (ρ, chunked prefill).

Reproduction: all scripts and result JSONs are in `docs/user_research/sim_recal/` (see its README). They run the user's code unchanged from a scratch copy, with `/u/proj/oops/.venv/bin/python -I` and `CUDA_VISIBLE_DEVICES=""`. `launch.sh` reruns every scenario in about 10 minutes on 24 CPU cores.
