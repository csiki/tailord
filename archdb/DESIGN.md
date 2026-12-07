# archdb — LLM architecture → capability dataset

Purpose: given a (new) LLM architecture + training recipe, estimate knowledge / reasoning / other benchmark
performance; pairs with the GPU simulator (architecture → tok/s). Everything here is pulled from primary sources
(HF configs + safetensors headers + model cards, papers, official repos, leaderboards); every number carries a
`source`. Nothing is filled from memory.

## Layout

```
archdb/
  DESIGN.md                  this file (schema)
  ACCESS_NEEDED.md           pages/files we could not get (gated, paywalled, JS-only) -> for the user
  REPORT.md                  coverage + first findings
  sources.yaml               registry of every source used (id, url, kind, what was taken, date)
  raw/                       untouched downloads (configs, safetensors headers, cards, leaderboard dumps, tex tables)
  curated/                   hand-curated YAML (from papers / reports), one file per family or paper
    families/<family>.yaml   training recipe, data, hyperparameters, post-training, per model size
    effects/<paper>.yaml     controlled comparisons (technique deltas)
    benchmarks.yaml          benchmark catalog (category, metric, n items, harness variants)
    harnesses.yaml           evaluation harness catalog (framework, version, prompt style)
    datasets.yaml            training-data catalog (tokens, domains, license, url)
    techniques.yaml          technique catalog (looping, MoE, GQA/MLA, linear attention, MTP, quant, distill ...)
  scripts/                   fetchers + builders (pure CPU)
  build/                     generated parquet + jsonl (rebuild with scripts/build.py)
```

## Tables (build/)

| table | grain | key fields |
|---|---|---|
| `models` | one row per checkpoint | id, family, lab, kind (base/instruct/reasoning/chat), derived_from, release_date, license, hf_id, paper, params_total / active / embedding (computed + reported), arch summary (d_model, n_layers, heads, kv heads, head_dim, d_ff, vocab, ctx, moe E/k/shared/d_expert, mixer counts by type), precision released |
| `arch_layers` | one row per (model, layer) | layer idx, mixer type (attn_global / attn_local(window) / mla / gdn / mamba2 / rwkv / conv / ...) with all mixer dims, ffn type (dense d_ff / moe E,k,d_e,shared / none), norm, rope theta / partial / nope, qk_norm, gates, per-layer params |
| `tensors` | one row per (model, tensor-pattern) | name pattern with layer index folded, shape, dtype, count — exact reconstruction of the parameter set from safetensors headers |
| `training` | one row per (model or family, stage) | stage (pretrain / midtrain / long-ctx / sft / dpo / rlhf-ppo / grpo / distill), tokens, seq len, batch (tokens), optimizer + betas + eps + wd, lr peak / min / schedule / warmup, precision, hardware (gpu type, count, gpu-hours), compute FLOPs, framework, data mixture (dataset ids + fractions), reward model, notes |
| `evals` | one row per (model, benchmark, setting, source) | benchmark id, metric, value (0-100 or raw), n_shot, cot, setting (base / chat), harness id, framework version, eval date, source url + table, verified flag |
| `curves` | one row per (model, checkpoint step, metric) | tokens seen, value (training-trajectory evals: Pythia, OLMo, LLM360, DataDecide ...) |
| `effects` | one row per (comparison, arm, metric) | paper, axis (looping / moe / mixer / attention / shape / mtp / quant / distill / data / optimizer / tokenizer / posttrain), controlled flag, base config, arm config delta, compute + tokens per arm, metric, value, delta vs control |
| `quant` | one row per (model, method, bits, metric) | method (RTN / GPTQ / AWQ / QuIP# / AQLM / SpQR / HQQ / GGUF k-quant / fp8 / QAT ...), bits, group size, what was quantized (W / A / KV), metric (ppl / benchmark), value, fp16 reference value, throughput if given, gpu |
| `throughput` | one row per (model, engine, gpu, setting) | engine + version, gpu (+count), precision, batch, prompt/ctx len, gen len, prefill tok/s, decode tok/s, TTFT, source |
| `benchmarks`, `harnesses`, `datasets`, `techniques` | catalogs | see curated/*.yaml |

Conventions:
- ids: HF repo id when it exists (`org/name`), else `paper:<arxiv>/<name>`.
- params counted from tensors; `param_check` = computed-from-architecture / safetensors total (must be 0.97–1.03).
- `verified`: `primary` (read from the source page/file in this pass), `secondary` (aggregator), `derived` (computed).
- Unknowns stay null; estimates carry `estimate: true` + method.
- Scores in percent where the benchmark is a rate; perplexities / bpb raw.

## Ingestion plan

1. **Models (automated):** HF API (`/api/models/<id>`: safetensors totals, card YAML incl. `model-index`
   evals, datasets, license, dates), `config.json`, `generation_config.json`, safetensors headers (HTTP range,
   KB per shard) → `models`, `arch_layers`, `tensors`. Model list = existing 241 + all major open LLM families
   (base + instruct), target 600–900 checkpoints.
2. **Leaderboards (automated):** Open LLM Leaderboard v2 (single lm-eval harness, 6 tasks) and v1 archive,
   LMArena, Epoch AI (models: compute / data / hardware / cost; benchmarking hub), HF card `model-index`.
3. **Training recipes (curated):** tech reports and official training configs (OLMo / Pythia / LLM360 / SmolLM /
   DCLM / TinyLlama configs are exact), per family YAML.
4. **Effects (curated):** controlled ablations from papers: looping / recurrent depth, MoE vs dense and MoE
   granularity, attention variants (MHA/GQA/MQA/MLA, SWA, hybrid linear), depth vs width, MTP, quantization,
   distillation, data quality, post-training (SFT/DPO/RL).
5. **Curves:** Pythia, OLMo 1/2, LLM360, DataDecide checkpoint evals.
6. **Throughput:** papers + engine benchmarks (llama.cpp, vLLM, MLPerf) with GPU named.
