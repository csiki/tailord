# Quality side v3: buildable, robust, measured (plan, 2026-11-22)

Context: runtime model v2 is at its noise floor (held-out 3.6 %, loops/streams 6 %; plan/RUNTIME_GAPS.md). The search's
weak link is quality: the predictor is off by 6–8 points on real held-out models and ρ 0.67–0.77 on our own variants
(pass criterion was 0.8). About half of each pick's predicted gain comes from literature priors (loops +4–4.6,
depth +5) that our own heals contradict: loops were measured ≈ 0 after an 8M-token heal. On top of that, the search
assumes every design is trained like Qwen, which no design we can afford to build will be. v3 changes the question from
"how good is this architecture when fully trained?" to **"how good does this design get from a checkpoint we own,
within a healing budget we choose, and how sure are we?"**

## 1. What the literature says (sources at the end)

| finding | number | consequence for us |
|---|---|---|
| Retrofit token budgets are large | recursive Gemma 15–60B tokens; retrofitted recurrence ~50B; Minitron 94B (8B→4B); Sheared-LLaMA 50B; Looped Qwen3-1.7B 60–84B | our 50–200M-token runs are **100–1000× shorter** → they are early-healing proxies, not final quality. We must model healing *curves* and measure rank stability. |
| Rankings can flip with training | Minitron: depth pruning wins at 0 tokens, width pruning wins after ~1.8B tokens | the zero-shot / 8M-token ranking is not trustworthy for ops of different kinds → multi-checkpoint curves; compare same-op levels; flag cross-op extrapolation as high-σ |
| Short-horizon proxies can rank well | data-curation proxies: ρ > 0.95 at ~27 % of training with small LR, worse at standard LR; power-law extrapolation of proxy metrics ρ 0.84 | use a constant small LR (KD, full-FT), fit power laws per op, report Kendall τ(50M → 200M) as the fidelity check |
| Layer removal heals with little data | Gromov: ~half the layers removable after QLoRA healing for QA; math/reasoning hurt by any pruning | depth-drop damage is category-specific (our pilot: math 0.52 → 0.90 after 8M tokens) |
| Loops need training and gates | UpLoop: ungated loops give no consistent gain, gated (per loop/layer/branch vectors) +3.7–4.2 on math after SFT; Inkling-2: middle-layer loops 1.5–1.9×, late 1.2–1.4×, per-pass KV; "No Free Loop": loops beat an *identically trained* dense twin only after conversion on tens of billions of tokens; Looped Qwen beats a dense twin under the same continued training | every loop run needs a **dense control trained on identical data**; prior for loop gain at ≤ 200M tokens ≈ 0 ± small; gated middle-span loops only |
| Width pruning + distillation is the best-studied path | Minitron (importance-based width pruning + logit KD) | width ops (FFN, heads, d_model) should be the cheapest healing family |
| MoE from dense works but costs | sparse upcycling ≈ 50 % of dense pretraining cost to beat from-scratch MoE; neuron-partition MoE-fication keeps params | MoE-fication by partitioning the FFN (no new params) is the only cheap MoE path; true upcycling to 128 experts is out of budget |
| Hybrid attention via PostNAS | Jet-Nemotron: freeze MLPs, search attention placement / linear-attention blocks on a pretrained model | attention↔GDN conversion is a known retrofit; phase 2 op |
| Uncertainty-aware selection | ensemble σ + UCB/LCB acquisition in NAS predictors (NPENAS, SR-NAS) | robust objective = μ − z·σ; σ from measured sources (§4) |

## 2. Build paths (search space v3)

A design is **(parent checkpoint, list of retrofit ops, healing budget T)**, not a free set of genes. Parents:
Qwen3.5-0.8B / 2B / 4B / 9B (dense hybrid GDN), Qwen3.6-35B-A3B (MoE). Ops (each with a level):

| op | levels | runtime effect | healing family |
|---|---|---|---|
| depth drop (angular-distance block) | 10 / 25 / 40 % of layers | fewer layers | depth |
| FFN width prune (importance) | 0.75 / 0.5 × dff | smaller GEMMs | width |
| d_model prune (Minitron channels) | 0.875 / 0.75 × d | every GEMM smaller | width (harder) |
| GDN value-head prune | 0.5 × nv | smaller in_proj/out_proj, state | width |
| vocab trim | 96k / 64k | smaller head | vocab |
| gated loop (middle span, Inkling/UpLoop gates) | K 2 / 3, span ⅓ / ½ of layers | more layers per token | loop |
| MoE-fication (partition FFN neurons into E experts, router from clustering) | E 8 / 16, top-k 2 / 4 | active FFN = k/E | moe |
| expert prune (35B parent) | 256 → 128 / 64 | smaller model | moe |
| attention → GDN conversion (phase 2) | ½ of attention layers | k_attn up | mixer |
| MTP head retrain | always (trained jointly) | acceptance | draft |

From-scratch designs remain in the search only at the "pretraining" end of the budget slider (T ≥ 1T tokens), with the
old IPM model; they are no longer mixed with retrofits.

## 3. Quality model v3 (qmodel3)

Per category c (knowledge, lm, code_ll, math, code; same as the pilot quick suite) and design x = (parent p, ops o):

    ratio_c(x, T) = Π_o r_c,o(T)  ·  interaction(x)       quality q(x,T) = Σ_c w_c · q_c(parent) · ratio_c
    r_c,o(T) = 1 − D_c,o · (1 + T/τ_o)^(−α_o)  (+ G_c,o(T) for loops / MoE: gain term, ≥ 0 only if measured)

- D (damage at T = 0) ~ op level × category sensitivity: from zero-shot evals (cheap: minutes per variant, every level
  of every op on every parent).
- τ, α (healing speed) per healing family: from the 50–200M-token curves (checkpoints 12.5/25/50/100/200M).
- G (genuine gain: loops vs dense control): from paired runs; prior N(0, σ_lit) until measured.
- interaction: product of ratios is the null model; combo runs test it (fit one coefficient per pair of families).
- parent size scaling: D and τ fitted with a log(params) term (0.8B / 2B / 4B runs).
- Output: μ and σ per category at any T. σ = parameter posterior (bootstrap over runs) ⊕ eval noise ⊕ extrapolation
  term growing with log(T / T_max_measured).

## 4. Uncertainty, measured not assumed

| source | how we measure it | current estimate |
|---|---|---|
| runtime cycle | held-out residuals by regime (R ≤ 8 / R > 8, dense / MoE, loops) | σ_log 3–7 % (`uncertainty.json`) |
| tokens per cycle | across 5 checkpoints and 24 contexts per (k, T); retrofit heads: measured after training | CV 4–13 % |
| eval noise | bootstrap over items of the quick suite (per category) | per category, from the per-task results |
| healing curve | bootstrap over runs / checkpoints; extrapolation term | from DoE |
| loop / MoE gain | paired difference vs dense control, CI over seeds and checkpoints | prior until measured |
| predictor (from-scratch path) | archdb held-out residuals | MAE 6–8 pts |

Robust search: maximise **q_lcb = μ_q − z·σ_q** subject to **tok/s at the p10 of its distribution ≥ target** (cycle σ
⊕ tokens-per-cycle σ), for a grid of (speed target × healing budget × risk z). The **healing-budget slider** is the
"finetunability" axis the user asked for: T ∈ {0, 50M, 200M, 1B, 10B, 50B}.

## 5. Experiments (the 50–200M-token runs) — designed so their data trains qmodel3

Principles: (1) every run is a point on a healing curve (6 checkpoints), not a single score; (2) identical data order
for every run of a parent (common random numbers: differences between runs are not data noise); (3) a dense control
per parent (same data, same tokens) so "continued training helps the parent too" is subtracted; (4) levels chosen to
span the search's frontier, not to win benchmarks; (5) every op family has ≥ 3 levels on ≥ 2 parents so D, τ, α and
their size dependence are identifiable; (6) a rank-stability check (Kendall τ 50M vs 200M) decides whether later
rounds can stop at 50M.

Training: full-parameter continued training, KD from the unmodified parent (online teacher; top-k=32 sparse logits)
+ 0.1 × next-token CE, MTP head trained jointly, constant LR after warm-up (small, KD-style) with a short final decay
at 200M, bf16, data = fixed 200M-token mixture (FineWeb-Edu 55 %, code 20 %, math 15 %, instruction/chat 10 %),
seq 2048. Eval at 0 / 12.5 / 25 / 50 / 100 / 200M: val CE + KL to parent per domain (every 12.5M) and the quick suite
(0 / 50 / 200M; 12.5/25/100M on a subset). Acceptance proxy: MTP-head top-1 agreement with the model's own next-next
token on val text (cheap), calibrated against bench_spec on the anchors.

Run set (DoE, ~50 runs; exact list in `scripts/hwopt/qdoe.py` → `data/hwopt/q3/doe.json`):
- controls: dense continued training, 0.8B / 2B / 4B (3)
- single ops × levels on 0.8B (all), 2B (all), 4B (two levels): depth 3, FFN 2, d_model 2, GDN heads 1, MoE-fy 2,
  gated loops 3 (+1 ungated) → ~14 per parent
- combos (additivity): 4 pairs on 2B
- frontier realisations: 3–5 designs picked by the v3 search at 2B/4B
- seeds: 3 runs repeated with a different data order (noise floor of the whole pipeline)

## 6. Deliverables / order
1. runtime: fused R > 8 path, refit, uncertainty.json, robust tok/s constraint (done/in progress)
2. qmodel3 v0 (pilot data + priors, σ) + robust search with budget slider → first picks + figure
3. pipeline: data prep, retrofit_train.py (ops, KD, MTP, ckpt, eval hooks, DDP), qdoe.py, smoke tests, throughput
4. cost table (local / A100 40GB / RunPod H100/H200/B200) and go/no-go with the user
5. after the runs: fit qmodel3 v1, rerun search, validate top picks with longer heals

Sources: Relaxed Recursive Transformers (arXiv 2410.20672); Teaching Pretrained LMs to Think Deeper with Retrofitted
Recurrence (2511.07384); Closing the Loop (2610.00673); There Is No Free Loop (2610.42030); UpLoop (2610.25004);
Jet-Nemotron / PostNAS (2508.15884); Minitron (2407.14679, 2408.11796); Sheared-LLaMA (2310.06694); The Unreasonable
Ineffectiveness of the Deeper Layers (2403.17887); Sparse Upcycling (2212.05055), Upcycling LLMs into MoE (2410.07524);
Can Small Training Runs Reliably Guide Data Curation? (2512.24503); Forecasting Downstream Performance with Proxy
Metrics (2605.18607); NPENAS (2003.12857); Inkling-2-mini notes (plan/INKLING2_MINI_NOTES.md).

## 7. Implementation status (2026-11-22)

Runtime (part A, done):
- fused R > 8 row path: `oops/kernels/rows_gemm.py` epilogue (residual + SwiGLU over repacked [up; gate]); harness uses it;
  calibration R > 8 now needs no correction term; GDN chunk term for wide GDN at R = 32 (`rt_group_corr.py`, rtmodel)
- measured uncertainties `scripts/hwopt/uncertainty.py` -> data/hwopt/q3/uncertainty.json (runtime by regime, tokens/cycle,
  eval noise per category by paired bootstrap, predictor MAE, pilot ratios)
- robust speed constraint: `cycle_v2` returns tok_s_p10; `opmodel.py search --robust` (picks_v2_v3r.json: p10 covers all
  four measured picks; costs 0.3–1.2 q)

Quality (parts B–D):
- `scripts/hwopt/qmodel3.py`: build-path search (parents 0.8B/2B/4B/9B x ops x k, ~50k feasible designs), Monte Carlo
  sigma, healing-budget slider T in {0, 8M, 50M, 200M, 1B, 10B}, risk z, robust picks -> data/hwopt/q3/{archive.parquet,
  picks.json}; uses DoE fits (fit.json) automatically when present, pilot-calibrated priors otherwise
- `oops/model/retrofit.py`: ops depth_drop / ffn_prune / dmodel_prune / gdn_heads / vocab_trim / loop (gated) / moe_fy;
  deterministic save/reload; eval loader hook (variant.json "retrofit"); smoke `scripts/hwopt/q3_smoke_ops.py` (all ops:
  exact round trip, gradients, cached generation)
- data `scripts/hwopt/q3_data.py` -> data/hwopt/q3/data (220M tokens, fixed order, 4 domains, val per domain)
- trainer `scripts/hwopt/q3_train.py` (full FT, fp32 master, online full-vocab KD, ckpts, val per domain, resumable,
  DDP / ZeRO-1); MTP head `scripts/hwopt/q3_mtp.py` (self-distilled, acceptance proxy; parent calibration p1 0.79 proxy
  vs 0.92 measured); evals `scripts/hwopt/q3_eval.py`; orchestrator `scripts/hwopt/q3_run.py` (claims, train -> eval ->
  MTP, `--e2e` pipeline test); DoE `scripts/hwopt/q3_doe.py` (48 runs); fit `scripts/hwopt/q3_fit.py` (--selftest PASS:
  healing half-lives recovered within ~25 % for every family; it caught two unidentifiable DoE cells, fixed);
  cost `scripts/hwopt/q3_cost.py`; cloud `scripts/hwopt/q3_cloud.sh`; local wave-1 queue `scripts/queues/q3_wave1_local.sh`
- measured throughput (data/hwopt/q3/throughput.json): 0.8B 5.0k tok/s on the 3090 Ti (31 TFLOP/s eff.), 2B 1.6k tok/s on
  the shared A6000; causal_conv1d not installed locally (GDN conv reference path; install on cloud images)

Training-throughput pass before launch (2026-11-22, 3090 Ti, 0.8B):
- profiled: online teacher = 37 % of a step; HF GDN conv on the slow reference path (causal_conv1d not installed)
- `oops/model/fastpath.py`: GDN conv -> fla Triton causal_conv1d (fwd/grad rel err 3e-3, `scripts/hwopt/q3_fastpath_check.py`): +12 %
- `scripts/hwopt/q3_teacher_cache.py`: teacher computed once per parent; per position top-16 exact log-probs + 24 tail
  samples weighted p_tail/24 (unbiased sparse KD, cf. Sparse Logit Sampling 2503.16870; top-k alone would be biased: the
  0.8B teacher leaves 11 % prose mass outside top-64); row-seeded samples = common random numbers across DoE runs;
  filled on demand by q3_run (18k tok/s fill); trainer falls back to the live teacher for uncached rows and keeps it for
  exact val KL. A/B drop25 3M tokens: val CE/KL equal within 2e-4 in all 4 domains; 5.6k -> 9.2k tok/s (+65 %), 18.7 GB
- net 0.8B 5.0k -> 9.2k tok/s: wave 1 on the 3090 Ti 244 h -> 136 h; cloud total ~$337-561 (H100)
- breadth-first queue (q3_run --until 50e6, then full): first look at all 20 runs after ~1.5 days; same LR schedule
- fixes: replica 08B_moe8k2_seed7 ran gdn75 (stale index), resume pinned state.pt on the GPU (+5 GB, OOM), state.pt
  AdamW moments in bf16 (6.4 GB per 0.8B run), only evaluated ckpts saved, eval cleanup across passes, OOM auto-retry

Runbook: `python scripts/hwopt/q3_doe.py` -> `q3_run.py --wave N` per GPU (or q3_cloud.sh) -> `q3_fit.py` ->
`qmodel3.py` (re-select with fitted curves) -> realise and measure the new picks (runtime harness + longer heal).

## 8. Wave 1 results and healing model v2 (2026-12-01)

Wave 1 (0.8B x 20 runs x 200M tokens, local 3090 Ti, breadth-first) complete; reports `scripts/hwopt/q3_pass1_report.py
[--full]` -> data/hwopt/q3/{pass1,wave1_full}.json. Findings: replica noise sd 0.010 (mean ratio); prior qmodel3 MAE 0.14
at 50M (7/15 in band; borrowed families gdn / dmodel / moe over-optimistic by 0.15-0.38); width ops overtake depth drops
by 200M (Minitron-like); rank tau 50M vs 200M 0.78; loops no gain beyond noise; math is the slowest-healing category.

Healing-curve form, out of sample on the dense val-KL gap (fit <= 88M, predict 175M): power law bias -18 % / rms log
0.25, power + floor +14 % / 0.16, **log-power g0 (1 + ln(1 + T/tau))^-alpha -5 % / 0.12** -> used.

`scripts/hwopt/q3_heal.py` -> data/hwopt/q3/heal2.json (qmodel3 uses it automatically; Q3_PRIOR=1 = old prior):
gap curves per family interpolated over magnitude + pooled gap -> category-damage map with per-(family, category)
multipliers; MC uncertainty: curve 0.06 in range + 0.12 per doubling beyond 175M, map residual, size transfer
gamma ~ N(0.1, 0.1), off-grid magnitude, combo interaction lognormal 0.25. Out of sample (fit <= 50M -> predict 200M):
MAE 0.041 mean ratio (math 0.107, lm 0.017), 9/11 inside p10-p90. Consequence: the old pick "4B depth .1 + ffn .75 +
dmodel .875 + gdn .5" drops from 0.86 to 0.57 at 200M. Open: the 1-10B extrapolation is form-dependent (one 0.8B run to
1-2B tokens decides it); size transfer is a prior until waves 2-3; MTP acceptance per retrofit -> runtime (in progress).

Search v2 (2026-12-01): qmodel3 with heal2 + per-retrofit MTP acceptance (rho = p1 / p1_ctrl from the DoE heads:
depth 0.98-0.99, ffn >= 0.996, gdn 0.986-0.997, dmodel 0.95-0.98, moe 0.98-0.99 after the head-init fix) ->
picks_v2.json / archive_v2.parquet; prior baseline picks_prior.json; `scripts/hwopt/q3_compare_picks.py`. At the
194/393/600/800 tok/s targets the intact parent (+vocab trim, MTP k) wins at every budget up to 10B; the prior's
retrofit picks re-scored under v2 deliver 23-33 instead of the promised 40-45. Retrofits win only between parent speeds:
>= 450 tok/s 4B drop .1 k2 39-40 vs 2B 34.8; >= 900-1000 2B drop .1 / gdn .75 30-33 vs 0.8B 27.8.

## 9. Possible next step: own drafter (documented 2026-12-07, not started)

Spec-decode study (scripts/hwopt/spec_trace.py, spec_trace_analyse.py; data/hwopt/acc/trace/): a per-round verify width
gated by the shipped MTP head's confidence gains -6..+1.3 % over the best fixed k (oracle ceiling +8..13 %) because the
head's confidence is poorly calibrated beyond depth 1; the shipped 0.8B head is weak beyond depth 1 (acceptance 0.29 vs
0.66-0.71 for 2B / 4B). Goethe (third_party/goethe + the public goethe_engine 0.3.14 wheel; kernels themselves are closed
signed packs) gates its on-device rounds with a dedicated trained drafter (DFlash "walk" policy; also EAGLE-1/2/3,
Medusa, SpecInfer trees). Options, in order:
1. offline: from the traces, the hit rate of the drafter's 2nd candidate where top-1 fails -> value of a 2-branch tree
   verify (needs per-node GDN state in our hybrid runtime; only chain rollback today)
2. train an EAGLE-3 / training-time-test style MTP head (chained multi-step loss matching the runtime's chaining, export
   the runtime can load) for 0.8B / 2B / 4B -> deeper acceptance (0.8B k3 tpc 2.28 -> ~2.9, ~+20 % tok/s) and a confidence
   usable for width gating (OOPS_DPROB / generate_spec k="adaptw" already implemented and exact)
3. exactness harness like goethe build.check: spec output vs plain decode (our multi-row verify GEMVs are not
   batch-invariant: 4B greedy diverged at token 95 for fixed k1/k3 too)
Exact verification -> no quality loss. GPU: A6000 (shared) for training / acceptance traces.

## 10. Wave 5 (2026-12-08, local 0.8B): depth 4/24 and V64k

- drop17 (layers 8-11, one 3 GDN + 1 attention group): 200M mean ratio 0.744 (math 0.42, code 0.59) vs heal2 forecast
  0.882 (p10 0.849): depth 2/24 is ~free, 4/24 costs 25 % -> math / code collapse over a narrow gap range the pooled
  map could not represent. Fix: measured-anchor residuals per (family, u, category) (log ratio, T >= 50M), interpolated
  in u, summed over combo parts. Out of sample (fit <= 50M -> 200M, 18 runs): MAE 0.044 -> 0.033, 16/18 in p10-p90.
- vocab64k: 0.860 / 0.923 / 0.923 at 0 / 50M / 200M (lm 0.91, code_ll 0.83, no healing after 50M) vs the pilot prior
  0.964 at 200M; V98k free. qmodel3 now uses the measured trims (q3_heal.vocab_ratio; held beyond 200M).
- search v2 after both: >= 450 tok/s 4B gdn .75 V96k k3 39.9 (200M) / 4B gdn .5 41.1 (1B) vs 2B 34.8; >= 1000 2B dmodel
  .875 V96k k3 30.1-32.7 vs 0.8B 27.8; depth-based gap picks gone; elsewhere intact parents.

## 11. Status 2026-12-08 and the H200 runbook (wave 6)

State of the quality model (heal2, `scripts/hwopt/q3_heal.py` -> data/hwopt/q3/heal2.json, used by qmodel3 automatically):
log-power val-KL healing per family (validated to 1.6B tokens by the long run), schedule-dependent final-LR-decay factor,
gap -> category map with dead zone + per-(family, u) measured anchors, additive gaps for combos (measured 1.02, sd 0.03),
measured vocab trims, per-parent MTP acceptance + per-retrofit acceptance ratio on the speed side. Out of sample
(fit <= 50M -> predict 200M, 18 runs): MAE 0.033 mean ratio, 16/18 inside p10-p90. All of it measured at 0.8B only:
2B / 4B / 9B use a size-transfer prior (gamma ~ N(0.1, 0.1) on the gap) -> the dominant remaining uncertainty at 200M.

Picks (search v2, data/hwopt/q3/picks_v2.json; speeds verified on the 3090 Ti, runtime model +2..+6 % conservative):
194 9B | 393 4B | >= 450 4B gdn .75 V96k k3 (39.9 @200M, 2B 34.8) | 500-900 intact 2B | >= 1000 2B dmodel .875 V96k k3
(30.1-32.7 vs 0.8B 27.8) | >= 1100 0.8B.

Wave 6 = size transfer of exactly these picks (q3_doe.py wave 6, priority order): 4B_ctrl, 4B_w6_gdn75, 2B_ctrl,
2B_w6_dm875, 4B_w6_gdn50, 2B_w6_gdn75, 4B_w6_ffn75; 200M tokens each, same recipe / data / evals / MTP as wave 1.
Estimate on one H200 (teacher cache, micro 8 / 16): 4B ~5-8.5 h, 2B ~2-3.7 h per run -> ~27-45 h, ~$95-160 at
$3.59/h; breadth-first first (`--until 50e6`) gives a size-transfer read after ~10 h.

Runbook (instance with >= 200 GB disk: two teacher caches ~50 GB each, 4B state ~32 GB):
  workstation:  tar czf q3_bundle.tgz oops scripts pyproject.toml data/hwopt/q3/data data/hwopt/q3/doe.json \
                    data/hwopt/vocab_counts.npy data/evals/datasets data/tuning/draft_vocab_qwen35.txt   (or git clone + copy data)
  instance:     bash scripts/hwopt/q3_cloud.sh setup                       # deps, Qwen3.5 0.8B / 2B / 4B
                (fla Triton conv fast path is used even if causal-conv1d fails to build)
                python scripts/hwopt/q3_run.py --wave 6 --until 50e6       # pass 1 (cache fill per parent is automatic)
                python scripts/hwopt/q3_run.py --wave 6                    # pass 2 to 200M, evals, MTP heads
                bash scripts/hwopt/q3_cloud.sh pack                        # -> q3_results.tgz (logs, evals, mtp.json)
  workstation:  untar into data/hwopt/q3, then q3_heal.py (fit the size term from 0.8B / 2B / 4B pairs), qmodel3 search,
                q3_quality_figs.py.
Fit change needed when the data arrives: replace the gamma prior with a fitted size exponent per family (gap ratio
2B / 4B vs 0.8B at matched u) and per-size anchors; keep the 0.8B-only fit as the out-of-sample reference.
