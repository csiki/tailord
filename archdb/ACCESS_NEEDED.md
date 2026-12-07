# archdb: access needed

These are things I could not fetch from this machine, or that need a browser or login. Each item lists what it unlocks and what to do. Put downloaded files under `archdb/raw/manual/<item>/` (or `archdb/tmp/`) and tell me; the builders will pick them up.

## Done (2026-11-13)
- **HF token.** 226 gated checkpoints were re-fetched from their original repos, then the 44 license-gated ones. 36 of the 44 license pages you accepted now work. GPQA / HLE / Paloma item counts and the DataDecide curves (938k points) are in.
- **Leaderboards (saved pages).**
  - Artificial Analysis models: 288 × 53 columns.
  - Artificial Analysis providers: 525 endpoints with tok/s.
  - OpenCompass V3: JSON with all 7 tables.
  - HELM Capabilities, LiveBench, LiveCodeBench.
- **MLPerf Inference v6.1:** the summary spreadsheet, 354 LLM throughput rows.
- **Blogs:** Qwen 3.5 / 3.6-27B / 3.7 / 3.8-Omni, Llama 4, Gemma 3n, Mistral Large 4 (tables → evals; facts → `curated_families`).
- **GitHub:** not needed. The SSH key covers cloning. The llama.cpp throughput threads are Discussions, which are API-only, so we keep their first page.

## Still open (all optional, lower value)
1. **2 repos still 403:** https://huggingface.co/facebook/DepthLM and https://huggingface.co/upstage/solar-pro-preview-pretrained (may need manual approval by the org).
2. **More blogs** (save as MHTML into `archdb/tmp/`): Qwen3-Next, Gemma 4, Mistral Small 4 / Medium 3.5, Nemotron 3 / 3.5, Kimi K3, DeepSeek V4 reports if not on arXiv. They fill architecture gaps for models without a paper.
3. **W&B training logs** for OLMo 2 / LLM360 (login needed): per-checkpoint curves beyond Pythia and DataDecide.
4. **HELM other suites** (Lite / MMLU / Safety): same save-page method as Capabilities.
