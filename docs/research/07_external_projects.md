# 07 — External projects: what we take (2026-11-01)

Sources:
- **R:** `feveromo/recipes-qwen3.8-27b-5070ti` (commit `754e7ad`, 2026-09-28). **No license file**, so we re-implement its ideas and do not copy code. Local copy: `third_party/ext/recipes-qwen3.8-27b-5070ti/`.
- **P:** llama.cpp PR #21067, "ggml: allow prefetching tensor overrides" (open, am17an).
- **F:** `GenerelSchwerz/llama.cpp`, branch `moe-cache` (MIT, head `f3f31a7`, 2026-10-11). Local copy: `third_party/ext/generelschwerz-llama.cpp/`, docs in `docs/fork-features.md`, `docs/moe-hybrid.md`, `docs/moe-draft-vocab.md`. Upstream llama.cpp has since merged a multi-GPU MoE cache (#30112).

| # | Src | Technique | Their evidence | Applies to 3090 Ti / our stack? | Our action (priority) |
|---|---|---|---|---|---|
| 1 | R | **Adaptive MTP draft length** (1–5 per cycle, from online acceptance and the cost of each verify width; one CUDA graph per width) | Real agent sessions: fixed 3 → 142.2; fixed 5 → 148.3; adaptive ≤ 5 → **150.7 tok/s** | Yes, model-agnostic. We draft only 1 token today | **Integrating now (P0)** |
| 2 | R, F | **Reduced-vocab draft head** (top-16k ranked tokens + ≤ 8k from context; target still verifies on the full vocab) | Drafting 1.80 → **0.25 ms/token** | Yes. Our MTP head scores 98k ids; full vocab is 248k | **Integrating now (P0)** |
| 3 | R | **GDN state rollback by replay** (one state + ring buffer of inputs; replay accepted tokens) | Recurrent buffers 576 → 156 MiB; a 7-token draft costs +34 MiB instead of +608 MiB; bit-identical | Yes: required for k > 1 drafts on hybrids. We double-buffer, which only covers k = 1 | **Integrating now (P0)** |
| 4 | R | **2–8-column dequantize-once mat-vec** with fused gate/up, chosen per shape | 8-token verify 31.95 → 21.89 ms; 4-token 18.06 → 17.69 ms | Yes. Our 2-token int4 GEMV is at 78–82% SOL | Tune 3–6 columns (P0) |
| 5 | R | **Gumbel-coupled speculative sampling** (draft and target share noise, so output is exact at T > 0) | Acceptance 0.61–0.67 at T = 1.0 on real sessions | Yes. We are greedy-only today | **Integrating now (P1)** |
| 6 | R | **Replay benchmark of real agent sessions** (regenerate turns with the production sampler; measure decode, prefill, acceptance) | Tool and code turns accept 0.75–0.97 of drafts | Yes. This is the "agent trace" workload plan v3 lacked | Build our own `replay_bench.py` (P0) |
| 7 | R | Q4_0 KV direct flash attention; INT8 prefill attention; warp-specialized prefill MMQ; pipelined MMQ; SwiGLU / gated-norm fused into quantization | Prefill +6–14% per matmul; 1.42–1.95× stock prefill | Partly: warp specialization (`setmaxnreg`) is sm_90+; INT8 attention and the fusions carry over | Prefill phase (P2) |
| 8 | R | PDL off (programmatic dependent launch made decode bimodal, ~7% slower) | 17.1 vs 18.3–20.0 ms verify graph | No: PDL needs sm_90+. Lesson kept: check run-to-run spread | Note only |
| 9 | R | **Qwen3.8-27B (dense, 48 GDN + 16 full attention = 3:1, 24q/4kv × 256)** at IQ3_S 12.1 GB, 128k ctx in 16 GB | 5070 Ti (896 GB/s): **147 tok/s** on agent sessions, 93 at 128k, prefill 1.7–2.2k tok/s | Yes. The 3090 Ti has more bandwidth (1008 GB/s) and 24 GB | **Baseline being measured (P0)**; strong base for `tailord-Qwen3.8-27B-3090ti-sa-*` |
| 10 | R | VRAM-adaptive context choice at start; Q4_0 draft KV | 128k fits in 14.5 GB peak | Yes | Adopt in the runtime (P2) |
| 11 | P | **Prefetch CPU-resident tensors** for layer n+1 while computing layer n (needs `--no-mmap`, pinned memory) | Helps at large ubatch on PCIe 4/5. A 3090 on PCIe 3.0 ×16 got **150 → 95 tok/s** with prefetch; a 4070S got +33–50% context at −2–5% decode | **No for decode on our gen3 ×4 link (3.3 GB/s, ~33 MB/token at 100 tok/s).** Maybe for prefill | Not pursued; revisit if the card moves to a ×16 slot |
| 12 | F | **CUDA MoE expert cache:** N slots per expert tensor in VRAM, cold experts in pinned host RAM; frequency-aware eviction (halves every 16 steps) with LRU ties; sibling prefetch; graph-capturable grouped decode | Qwen3.8-Flash-Next ≈ **78–87 tok/s** with 64 slots/layer + MTP-3 (GPU and link not stated); 35B-A3B-class 104 tok/s | **Only for bases that don't fit** (Flash-Next: 121B expert params ≈ 60 GB at 4 b). With a ×4 link a miss costs ~0.8 ms per 2.5 MB expert, so the hit rate must be ≥ 97–98% | Phase D4 design input (P2) |
| 13 | F | **Hybrid CPU/GPU miss execution:** misses split between H2D copy and a persistent CPU pool; the split fraction is auto-tuned (starts at 0.17) | Qualified on single GPUs; gains labelled observational | **Very relevant to our ×4 link:** computing a miss on the CPU (DDR5 ~60–70 GB/s) beats copying it at 3.3 GB/s | Flash-Next feasibility study (P2) |
| 14 | F | **Offline expert-usage profiles** (weighted corpus, e.g. 50% general / 50% code) → per-layer cache allocation by benefit per byte, plus online adaptation | Profile-aware allocation beats uniform; keeps the three separate: static stats, hardware split, online adaptation | Yes. This is the "VRAM = cache" principle made concrete; also feeds expert pruning (REAP) and ablate-the-parent | Adopt for D2/D4 and for our MoE kernels' expert ordering (P1) |
| 15 | F | Approximate route omission (drop low-weight non-resident experts; opt-in, changes outputs) | Needs quality eval; they gate it explicitly | Possible speed tier only, never `maxtps` | Later, behind the eval gate (P3) |
| 16 | F | Prefill workspace borrowed from expert-cache storage | Peak VRAM 13.7 → 12.4 GB, same decode | Yes, when VRAM-bound | Note (P3) |
| 17 | F | Methodology: graph certificates, fail-closed fallbacks, "observational, not a speed claim" discipline, ABBA same-binary comparisons | — | Matches our gates | Adopt ABBA run ordering in `bench/` (P1) |

## Consequences for plan v3
- **Phase A/B get the speculative stack (#1–#6)** before any architecture change. On the 5070 Ti it delivered most of the 1.9× over stock.
- **Qwen3.8-27B moves from "capacity tier, ~60–80 tok/s" to a first-class base.** The recipe shows ~150 tok/s on a weaker-bandwidth card.
- **Qwen3.8-Flash-Next (D4) becomes a concrete study** of expert cache + CPU-computed misses + usage profiles on a ×4 link. Moving the card to a ×16 slot raises the miss budget ~4×.
- **PCIe prefetch of dense weights (#11) is dropped for our hardware.**
