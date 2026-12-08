# Next steps (ranked, 2026-12-08)

1. **Wave 6 on the H200: size transfer of the picks** (plan/QUALITY_V3.md §11). Biggest remaining uncertainty of every
   retrofit pick (2B / 4B quality comes from 0.8B via a prior). 7 runs, ~27-45 h, ~$95-160; read after ~10 h with the
   breadth-first pass. Then fit the size term, re-run the search, re-check the picks.
2. **Heal + deploy the top gap pick for real**: 4B gdn .75 V96k (>= 450 tok/s) - train 200M-1B on the H200 with the same
   recipe, export to the runtime, measure tok/s and the full eval suite (end-to-end proof: quality and speed of one
   design we would actually ship). Same for 2B dmodel .875 (>= 1000 tok/s).
3. **Own drafter** (plan/QUALITY_V3.md §9): EAGLE-3 / training-time-test MTP head with a chained loss matching the
   runtime; 0.8B deep acceptance 0.29 -> ~0.6 (~+20 % tok/s), 2B / 4B +5-10 %, and a confidence usable for the
   already-implemented per-round width gating. Exact verification -> no quality cost. First an offline 2-branch-tree
   estimate from the existing traces.
4. **Healing budget > 200M for the picks**: the long run showed mild cuts plateau by ~400M and the final LR decay helps
   more on long schedules; one 1B-token run of the top pick (H200, ~1 day) pins its budget-quality curve.
5. **9B anchor** (one op, 50-200M, needs ~150 GB with fp32 Adam: H200 + bf16 moments or ZeRO on 2 GPUs): checks the size
   transfer one step beyond 4B (the 194 tok/s target uses the 9B).
6. **Runtime: profile the R > 8 bias** on the 3090 Ti (split-K atomics, per-GEMM extra kernels); exactness harness
   (spec vs plain decode, batch invariance) as in goethe build.check.
7. Housekeeping: teacher cache (49 GB) and data_long (8 GB) can go once no further local 0.8B runs are planned; smoke_*
   checkpoints (3) untouched.
