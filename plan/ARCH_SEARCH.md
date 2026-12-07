# Pretraining-level architecture search for the 3090 Ti (built 2026-11-16, not started)

Code: `scripts/hwopt/arch_search.py` (`validate` | `search --minutes N`). Validation output: `data/hwopt/arch/validate.json`.

- Genome: Qwen3.5-family hybrid — d_model 512–8192, layers 8–96, full attention every k ∈ {1,2,3,4,6,8,12} layers (rest GDN),
  q heads 4–64, kv heads 1–8, head_dim 64/128/256, GDN key heads 4–32 (value heads 1–2×), FFN 1–8× d, vocab 64k–248k, tied/untied.
  Constraint: int8 weights + fp16 embedding + 32k KV/state ≤ 22 GB (about half of random genomes fit).
- Speed: launch list synthesised from the 4B int8 capture (per-op row/K scaling) + simulator fitted on 4B, 0.8B, 2B captures;
  decode plain step and MTP-3 cycle at 4k, 1860 MHz.
- Quality: M24 = mean(M14, LayerCap V2a), 8 targets, Qwen lab, 2026.5, tokens imputed from size.
- Optimiser: NSGA-II style (non-dominated rank + crowding on tok/s × quality), mutation of 1–3 bricks, 10% random immigrants.

Validation (cross-size, model never in the simulator's training set):
| target | plain step err | MTP-3 cycle err |
|---|---|---|
| 0.8B from 4B only | +7.0% | +1.5% |
| 2B from 4B only | +2.9% | −10.5% |
| 0.8B from 4B + 2B | +5.7% | −7.8% |
| 2B from 4B + 0.8B | +4.5% | −7.1% |

Throughput: 9 ms/candidate speed (one process), 25 ms/candidate quality (batched) → ~38 candidates/s with 8 workers
(quality is the bottleneck: M14 rebuilds the full feature frame per candidate; vectorising it is the next speed-up).

Probes vs parent (4B: 194 tok/s, q 43.4): 2× depth 104 tok/s q 52.6; d 4096 126 tok/s q 44.2; all-attention 184 / 42.3;
vocab 98k 209 / 42.9; untied 194 / 43.9; head_dim 128 ×32 heads 196 / 40.9.

## v2: rows per weight pass (2026-11-16, `scripts/hwopt/arch_search2.py`, unit oops-hwopt-archsearch2, 4 h)

Why tensor ≈ 0: batch-1 decode uses each weight byte once (2 FLOP/byte vs ~150 FLOP/byte ridge); one pass over a 64M-param
matrix took 259 µs for 1 row and 276 µs for 128 rows on the 3090 Ti (`data/hwopt/rows_free.json`; another job was on the
card, absolute bandwidth ~half, shape valid). Primitive: one streamed int8 weight pass × R rows, R = (k+1)·P·K
(MTP drafts × ParScale streams × PLT cross-loop-parallel loops). Genome = v1 shape × P ∈ {1,2,4,8,16}, K ∈ {1,2,3,4,6,8}, k ∈ {0,1,3,7}.

Cycle model per shape (simulated launch list, then): weight GEMV → max(memory time, 2·R·params / (0.74 · 141 TFLOPS));
GDN state and attention KV × P (loops share loop-1 state/KV as in PLT) at 85% of DRAM peak + 5% per extra query row;
LM head on k+1 rows; k sequential draft passes; calibrated so (P1, K1, k3) equals the shape's simulated MTP-3 cycle.
Tokens/cycle = Σ 0.71^i (reproduces the measured 2.58 at k=3).

Quality priors (equivalent parameters, converted with the predictor's own points-per-decade on the Qwen3.5 family):
ParScale N·(1 + k ln P), k = 0.39 reasoning / 0.33 knowledge (2505.10475 Eq. 5); Ouro loops 1 + 0.9·c·ln K, c = 1.08
reasoning / 0.36 knowledge, gains beyond K = 4 damped (2510.25741, PLT 2510.24824 keeps ~90%). P and K multiply (untested).

Parent under the model: P1K1k3 392 tok/s (measured 393), q 43.4; P4K4k3: R 64, 323 tok/s, tensor 41%, DRAM 72%, q 51.1.
Next steps (deferred by the user): idle-card rows benchmark with our int8 kernels; ~0.5B proxy trainings (plain / P4 / K4).
