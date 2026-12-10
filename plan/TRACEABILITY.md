# Requirements traceability: original brief → plan

| # | Requirement (user's words, condensed) | Where in PLAN.md | Verified by gate |
|---|---|---|---|
| R1 | Every hardware gets its own model; training cheap, inference expensive | §0, D9, P8 (per-GPU pipeline) | G8 |
| R2 | SRAM for attention-like compute and MLP; HBM for caching | §0 Definitions (interpretation, *to confirm*), §3 on-chip placement genes, D4, P3 on-chip-resident state, P7 (VRAM as cache of RAM) | G3, G7 |
| R3 | Measure every operation and combination of ops | P1 microbench, P2 active-learning sweeps, P1.5 roofline screen, P3 sequences + megakernel, near-front ranking test | G1, G2, G3 |
| R4 | Complete, simulation-valid runtime representation | D2, D3 (IR stack executable + simulatable), §2 timeline diff | G3, §5 |
| R5 | For every GPU starting with 3090 Ti: a complete model that simulates and supports global optimization | D1 (depth), perf L0–L5, fast path ~1 ms/arch for search | G2, G3, G5 |
| R6 | Research all recent architectures incl. Chinese models and their layers | docs/research/02 + 02_op_catalog.yaml (54 ops) → genome §3; ~15 built in P2, rest roofline-only flagged (L3) | — (research done) |
| R7 | Optimize architecture for single GPU: max expressivity and tok/s | D6, D7, D9 (track A buildable / track B target), D11, P4.5, P5 | G5, G6 |
| R8 | Later optimize for RAM caching | P7 `Tailord_3090ti_txt_ram` | G7 |
| R9 | Naming `Tailord_3090ti_txt` | header, §0 | — |
| R10 | Graph of ops/kernels, throughput at each step for any sequence | §2 OpGraph/KernelGraph/ScheduleIR + `perf.timeline()` per-step table | G3 |
| R11 | Learn from model history (dense → MoE) how layers support performance; expressivity model | docs/research/02 §5, 04; P4 public-model DB + backtests | G4 |
| R12 | Learn throughput model from runtime measurements | P2 L2 residual + active learning | G2 |
| R13 | Expressivity tool: architecture → relative performance number | D5, P4 (T0–T3, `n_eff`) | G4 |
| R14 | Global optimization: best arch for a given GPU in a given model family | §0 Definitions (family = named genome constraints incl. `retrofit:<parent>`, *to confirm*), D6, D9, P5 | G5 |
| R15 | Decide depth of GPU modeling | D1 + docs/research/01 §5.6 | G2/G3 accuracy targets |
| R16 | Optimize megakernels in Triton, not just layers | D4, P3 schedule optimizer, D10 agent loop, skills 5–7 | G3 |
| R17 | Research megakernels and associated Claude skills | docs/research/03 §1, §5; PLAN §7 | — (done) |
| R18 | All files under /u/proj/oops | §2 layout | — |
| R19 | Report limitations | PLAN §8 | — |
