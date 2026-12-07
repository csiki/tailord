# Exact speculative sampling for MTP-k on the fast path (2026-11-04)

Code: `oops/kernels/step.py` (section "exact speculative sampling": `spec_stats`, `spec_residual`, `verify_spec`,
`draft_q`, `sample_partial(salt=)`), `oops/model/fast.py` (`FastModel._sampling_mode`, `_spec_bufs`, `_draft_ops`,
`program_spec`, `generate_spec(sampling=)`; `FastMoE` inherits everything). Tests: `tests/test_spec_sampling.py`.
Benches: `scripts/bench_spec.py` / `scripts/replay_bench.py` with the config suffix `:s=spec` / `:s=spec1`
(`replay_bench.parse_cfg`). Queue scripts and logs: `scripts/spec_sampling/queue_{4b,35b}.sh`,
`data/measurements/spec_sampling/`.

**Opt-in only**: `generate_spec(..., temperature > 0, sampling="spec" | "spec1")` or env `OOPS_SAMPLING=spec`.
The default stays `"gumbel"` (the coupled Gumbel-max verifier), greedy decoding (temperature 0) ignores the
setting and uses the unchanged graphs, and no default kernel or buffer changed (`sample_partial` gained a
constexpr `SALT` that defaults to 0, i.e. the old code path).

## 1. Why

At temperature 1 the Gumbel-max coupling accepts a draft iff `argmax(l_q/T + g) == argmax(l_p/T + g)` with shared
noise `g`; on every build this collapses position-1 acceptance from .85–.97 (greedy) to .55–.68
(`docs/analysis_2026-11-04.md` §2.1, §5 item 4): whenever the perturbed top-2 gap is small, a 24k-vocab draft head
with quantized logits disagrees with the verifier. Standard speculative sampling (Leviathan et al. 2023, Chen et
al. 2023) accepts a draft `d ~ q` with probability `min(1, p(d)/q(d))`, i.e. `sum_v min(p(v), q(v))` per
position, which for a drafter this good is near the greedy rate; both samplers emit exact samples of `p`.

## 2. Design

Per verify cycle (T = kv + 1 rows, row j's logits give `p_j` = softmax(logits_j / T) for the token after input j,
draft `d_{j+1} = tok[j+1]`), three kernels replace the Gumbel `sample` + `verify_k` pair, all with fixed shapes
inside the CUDA graph and the device-side accepted count as before:

1. `spec_stats` (grid T x chunks of 4096): per-chunk max and sum-exp of the tempered logits into the existing
   `ArgmaxWorkspace.pm / ps` partials (the same buffers the drafter's confidence cut-off uses).
2. `spec_residual` (grid T x chunks): per chunk the Gumbel-max partials of the residual
   `r_j(v) = max(0, p_j(v) - q_j(v))`, with `r_j(d_{j+1}) = 0`, scored as `log r_j(v) + g(seed ^ SALT_V, pos+1+j, v)`
   (`-inf` where `r = 0`). Rows without a valid draft (row T-1, or rows `>= nv` after a cut-off / short n-gram
   override) score `log p_j(v) + g`, i.e. a plain sample of `p_j`. `q_j` is read from `qbuf[j+1]` through the
   token -> draft-slot map `d_slotmap` (ranked head; `-1` outside the head) or the id range (prefix head); in
   "spec1" mode `q` is one-hot, so `r = p` masked at `d`.
3. `verify_spec` (one program): for j = 0..T-2, `p_j(d) = exp(l_j[d]/T - M_j) / Z_j` from the partials,
   `u_j = uniform(seed, pos+1+j, SALT_U)`, accept iff `u_j * q_j(d) < p_j(d)` (`q_j(d) = qd[j+1]`). The emitted
   token of row j is `d` when accepted, else the reduced residual argmax; the chain stops at the first rejection;
   after T-1 accepts row T-1 emits its plain sample (the bonus token). Bookkeeping (`MTOK`, `OUTBUF`, `NOUT`,
   `TOK[0]`, `MPOS`, `ACC`, `STATS` verified/accepted per position, `STOP`) is the contract of `verify_k`, so GDN
   replay rollback (`rep = acc + 1` in the last draft step), KV rollback, `AdaptiveK.observe` (reads `STATS`), the
   MTP catch-up gather of row `acc`, pmin cut-offs and n-gram overrides work unchanged.

Drafter side:

* **"spec"** (draft probabilities): draft i is a Gumbel-max sample of the tempered draft-head softmax with the
  noise stream `seed ^ SALT_D` (`sample_partial(salt=SALT_D, conf=True)`), then `draft_q` writes
  `qbuf[i] = softmax(l_d / T)` over the head's slots (24.6k fp32 = 98 KB) and `qd[i] = qbuf[i][slot(d_i)]`.
  Cost: one extra 24k-element pass per draft step (a few us) and the `qbuf` gather in `spec_residual`.
* **"spec1"** (one-hot drafter): draft i = argmax of the draft head (temperature-free); `qd = 1`, no `qbuf`;
  acceptance probability `p_j(d)`, residual = `p_j` without `d`. No extra bytes at all.
* The prefill's first draft (`tok[1]`, produced by the reference MTP under the Gumbel coupling) and n-gram drafts
  are treated as deterministic one-hot drafts in both modes (`qd = 1`, `qbuf` row zeroed on the host; the n-gram
  path syncs every cycle anyway). The plain step (k = 0) keeps the Gumbel-max sampler (exact, same seed stream as
  before, so `plain` numbers are unchanged).
* Noise streams: the verifier's residual/bonus noise (`seed ^ SALT_V`), the acceptance uniforms (`SALT_U`) and
  the drafter's noise (`seed ^ SALT_D`) are three independent hash streams of the `lowbias32` family already used
  by `_gumbel`; nothing is shared between drafter and verifier (sharing would bias the residual sample, see §3).
  Positions are never reused for an emitted token, and a position re-verified after a rejection sees the same
  noise but a different prefix, which is harmless (§3).

Buffers (`_spec_bufs`, allocated on first use, appended to the snapshot list so warmup replays and `save_state` /
`load_state` restore them): `qd [8] fp32`, `qbuf [8, Nd] fp32`, `d_slotmap [V] int32` (maintained by
`draft_context` when context slots are replaced; rebuilt after `load_state` / a head switch). Graph keys of the
new verifier carry the mode (`("k", kv, kd, True, head, head_mode, "spec")`), so Gumbel and spec graphs coexist in
one process (A/B in one bench session). The pruned head (`head="pruned"`) masks logits and is refused for
`sampling != "gumbel"`.

## 3. Exactness

Fix a row j with target `p` and the draft distribution `q` (any distribution that does not depend on the
verifier's randomness: the tempered draft softmax, a one-hot, or an n-gram proposal). With `d ~ q`,
`u ~ U(0,1)` independent and the residual sample `y' ~ r = norm(max(0, p - q))`:

    P(y = v) = q(v) min(1, p(v)/q(v)) + (1 - sum_w min(p(w), q(w))) r(v)
             = min(p(v), q(v)) + max(0, p(v) - q(v)) = p(v).

Two implementation details carry the argument: (i) the residual is sampled by Gumbel-max over `log r(v) + g_v`
with iid Gumbel `g` independent of `u` and of `d`; `argmax_v (log r(v) + g_v)` is an exact sample of `r / sum r`
for any non-negative weights, and `sum r > 0` whenever a rejection is possible (`sum r >= q(d) - p(d) > 0`).
Independence of `g` from `d` is why the verifier cannot reuse the drafter's noise: conditioning on
`d = argmax(l_q + g)` biases `g` (it is large at `d`, small at the near-ties), and the Gumbel-coupled verifier
exploits exactly that correlation. (ii) Masking `r(d) = 0` explicitly is exact in both modes: a rejection implies
`p(d) < q(d)`, where `max(0, p(d) - q(d)) = 0` anyway; for a one-hot `q` the mask *is* the residual.

Chain: row j is only evaluated for emission when all earlier drafts were accepted, and its draws (`u_j`, `g_{j,.}`,
the drafter's noise for `d_{j+1}`) are independent of the earlier rows' draws, so conditional on the prefix every
emitted token is a sample of its target. A row re-verified in a later cycle (after a rejection at an earlier row)
reuses the position's noise with a different prefix; the earlier evaluation emitted nothing, so the emitted token
is still one exact draw given its prefix. The bonus row samples `p_{T-1}` with the same noise stream, unmasked.

Numerics: `p(d)` in the acceptance test and `p(v)` in the residual pass use the same formula (fp16 logits read as
fp32, tempered, `exp(x - M) / Z` with fp32 partials), so they are mutually consistent; `q` is fp32. The fp
rounding of the T-row verify GEMVs (B >= 2 configs round differently from B = 1) affects the logits themselves as
before, not the sampler.

## 4. Tests (`tests/test_spec_sampling.py`)

Kernel level (no model, a few MB, `pytest --noconftest`, ~16 s; **7 passed**):

* `test_chain_output_distribution[spec|spec1 x T=1.0|0.7]`: the complete drafter + verifier chain (3 drafts over a
  5000-id ranked head of a 20k vocabulary, T = 4 rows, fixed random logits with the draft logits = target + noise)
  captured in one CUDA graph, 24k trials with the seed as the only input. At every reached row the emitted token's
  histogram matches the analytic `softmax(logits / T)` (chi-square with pooling of expected < 5, p = 0.08–0.99
  across the 16 (mode, T, row) cases; threshold 1e-3) and the histogram of plain Gumbel-max sampling of the same
  rows (two-sample chi-square, p = 0.013–0.997). The measured position-1 acceptance equals the theory to 1e-3 /
  4e-3: `sum_v min(p, q)` for "spec" (0.699 / 0.622 at T = 1 / 0.7), `p(argmax q)` for "spec1" (0.286 / 0.686).
* `test_prefix_head_and_q_bookkeeping`: the id-prefix head (no slot map) and `qbuf` / `qd` == torch softmax.
* `test_deterministic_given_seed`, `test_invalid_drafts_are_resampled` (rows `>= nv` ignore the stale draft and
  emit a plain sample: chi-square p = 0.05 at n = 5.6k).

Model level (`OOPS_TEST_MODEL=1`, Qwen3.5-4B int4 gptq, ~4 GB, with the lock; run first in unit `oops-specs-4b`,
log `data/measurements/spec_sampling/tests_4b.log`): greedy k = 3 and auto tokens are bitwise identical under
`sampling="spec"` / `"spec1"` / env (same graph object); sampled runs are deterministic per seed and differ from
the Gumbel-coupled run; auto-k, n-gram 4, pmin 0.3, T = 0.7 and the prefix head run on the new verifier.

## 5. Measurements

Queued (the GPU is held by the eval queue; both units wait on `gpu_lock`):

* `oops-specs-4b` (`scripts/spec_sampling/queue_4b.sh`): model tests, then `bench_spec` 4B **int8 RTN maxtps**
  (`--precision int8 --qckpt none`), depths 4k / 32k, 3 contexts x 512 tokens, temperatures 1 and 0.7, configs
  plain, k1, k3, auto (Gumbel) vs k1/k3/auto `:s=spec` and k1/k3 `:s=spec1`, label `int8_spec_sampling`
  (`data/measurements/spec_decode/*.parquet`, log `data/measurements/spec_sampling/bench_spec_int8.log`); then
  `replay_bench` T = 1, 24 agent turns, plain, k1, k3, auto, auto+n-gram vs the `:s=spec` variants
  (`replay_int8_T1.{log,json}`).
* `oops-specs-35b` (`queue_35b.sh`, after the 4B unit): `bench_spec` 35B **int4 gptq (mtpq)** at 4k, 3 contexts x
  256 tokens, T = 1 / 0.7, plain, k1, k3 vs `:s=spec` / `:s=spec1`, label `int4_spec_sampling`
  (`bench_spec_35b_int4.log`).

Success threshold (analysis §5 item 4): k3 T = 1 position-1 acceptance >= 0.85 and tok/s >= 1.2x the Gumbel run
(4B int8 4k T=1: 312 -> ~400; 35B int4 4k: ~412 -> ~520). Expectation from the synthetic test: "spec" (draft q)
should recover most of the greedy acceptance; "spec1" accepts with `p(argmax q)` = the target's top-1 mass, which
on flat distributions is far lower (0.29 vs 0.70 at T = 1 in the test), so it is the fallback only where the
draft softmax is unavailable (n-gram drafts).

Results table: to be filled in from the logs above (tok/s, tok/cycle, p_at per config, `contaminated=False`,
clock mode unlocked).
