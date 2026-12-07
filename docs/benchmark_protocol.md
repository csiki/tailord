# Benchmark protocol rules (tailord)

Rules we adopt for every speed number in report cards, research notes and plan tables. Most are taken from Strata's
`docs/BENCHMARK_PROTOCOL.md` and its community-benchmark practice (`third_party/ext/strata`, MIT, commit `c62d5e3`);
some were already ours (`oops/bench/gpu_lock.py`, the harness guard, ABBA ordering from 07 #17). See
`docs/research/09_strata_lessons.md`.

## Setup
1. **Hardware record per result:** GPU, PCI bus id and link (gen × width, measured H2D GB/s), SM/memory clock mode
   (locked 1860 MHz or not), power limit, driver/CUDA/torch/Triton versions, host CPU, RAM size and measured read
   GB/s, other GPU users. Missing values are `null` with a reason, never guessed.
2. **Model record:** base model revision, quantization recipe or file name **and SHA-256**, draft head, vocab trim,
   any profile/routing data used. Different models, quants, builds or configurations are never pooled.
3. Timed GPU work holds `oops.bench.gpu_lock.gpu_lock()` on GPU 1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID
   CUDA_VISIBLE_DEVICES=1`); results the guard flags `contaminated` are reported as such.
4. **Frozen fixtures:** prompts/sessions are files with a recorded hash; the runner refuses to run if a byte differs.
   Seeds are fixed per repetition (warm-up seed 1, repetitions 1, 2, 3).

## Workload
5. Start from a freshly loaded engine; one excluded warm-up request; then the measured cases. Warm-up time is reported
   separately and never enters a rate.
6. Every speed table states the context depth and the prompt; report 4k, 32k and 128k for the reference workload
   (PLAN §1), plus the agent replay (`scripts/replay_bench.py`) for drafting.
7. Preserve early EOS; never force more output to raise a rate. Caps include reasoning and answer tokens.
8. A fixed per-request timeout; a timed-out or failed request is recorded as failed, never retried inside a run, and
   the workload is never reduced to fit the hardware.
9. Same-binary comparisons interleave arms (A-B-B-A or 5–10 interleaved pairs) and report medians, min, max and n.
   A claimed speedup lists how many pairs went each way.

## Metrics
10. **Decode tok/s = accepted tokens / decode time** from the engine's own timer (exclude rejected drafts, include
    reasoning). Never divide output tokens by total request time and call it decode speed.
11. **Prompt tok/s = freshly processed tokens / prompt time**; cached (reused) tokens never enter the numerator.
12. TTFT is the client's monotonic time to the first non-empty delta; report what kind of delta it was.
13. Report tokens per verify round and per-position acceptance with any speculative number.
14. Do not pool prompt sizes, quantizations, configurations or concurrency levels. Concurrent runs report per-request
    records plus per-round aggregates; three rounds are too few for a p95.
15. Quality stays separate from throughput, and a failed quality check is never dropped from the report. A speed
    switch that changes outputs (approximate routing, approximate prefill state, route priors) is labelled
    "changes outputs" and is never part of a `maxtps` number.
16. Estimated or simulated numbers are labelled as such next to the number (e.g. "sim", "est. ±20%"), with the
    model or calibration they come from. "Observational, not a speed claim" for single unpaired runs.
