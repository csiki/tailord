# archdb: LLM architecture → capability dataset

This dataset links what a model is (its exact architecture, training data, recipe and post-training) to how well it scores (perplexity through reasoning benchmarks, with harness details). It also collects what controlled papers measured when one design axis changed: looping, MoE, mixers, shape, MTP, quantization, distillation, data and post-training. Throughput rows record the GPU they were measured on.

- **Purpose:** pair it with the GPU simulator (architecture → tok/s) to estimate an architecture's quality.
- **Design:** see `DESIGN.md`.
- **Coverage and findings:** see `REPORT.md`.
- **Missing access:** see `ACCESS_NEEDED.md`.

## Build

```
.venv/bin/python archdb/scripts/fetch_hf.py list && .venv/bin/python archdb/scripts/fetch_hf.py fetch   # HF metadata (network)
.venv/bin/python archdb/scripts/fetch_papers.py && .venv/bin/python archdb/scripts/fetch_text.py       # arXiv tables + text
.venv/bin/python archdb/scripts/fill_benchmarks.py && .venv/bin/python archdb/scripts/fill_datasets.py
.venv/bin/python archdb/scripts/build_all.py        # offline: rebuild all tables -> build/*.parquet + build/archdb.sqlite
```

All tables are in `build/archdb.sqlite` (and `build/*.parquet`). Raw downloads are in `raw/` and are kept verbatim. Hand-curated inputs are in `curated/`.

## Tables

| table | what | key columns |
|---|---|---|
| `models` | one row per HF checkpoint | `model_id`, org, kind (base / instruct / reasoning), is_llm, license, created, base_model, datasets, arxiv; `config_json` (the full config.json, enough to rebuild the model); arch summary (`arch_*`: d_model, layers, mixer counts, heads, kv heads, head_dim, MoE E/k/d_expert/shared, vocab, tied, context); `cfg_*` (act, norm eps, rope theta / scaling, sliding window, qk-norm, MTP layers, MLA ranks, layer_types ...); params from tensors vs architecture (`param_check`); Epoch training compute / hardware / hours; n_evals |
| `arch_layers` | one row per (model, layer) | mixer type (attn / swa / mla / gdn / mamba2 / linear ...) + dims, ffn (dense d_ff / MoE E, k, d_expert, shared) |
| `tensors` | exact parameter set | tensor name pattern with layer index folded (`model.layers.{i}...`), dtype, shape, count, layers |
| `evals` | long-form benchmark results | model_key / model_id, benchmark (canonical id), value, metric, n_shot, cot, setting (base / chat), harness_id + harness, source_url, source_kind (leaderboard / epoch_hub / paper_table / hf_card), verified |
| `arena` | LMArena text ratings (29 categories) | rating, CI, votes |
| `benchmarks` | benchmark catalog | category, metric, n_items (from datasets-server), random baseline, harness task names, url |
| `datasets` | training-corpus catalog | HF id, kind (pretrain / sft / preference), license, rows, parquet bytes |
| `training_epoch` | Epoch AI notable-models DB (language) | params, training compute FLOP, dataset size, hours, hardware + count, MFU, batch, precision, cost, post-training compute |
| `training_configs` | official training configs, verbatim (Pythia, OLMo 1/2, OLMo-core, SmolLM, DCLM, TinyLlama, MobileLLM, LLM360, OpenELM) | `content` + heuristically extracted lr / min_lr / warmup / betas / wd / clip / seq / batch / steps / schedule / optimizer |
| `training_facts` | regex facts from paper text, each with its sentence | tokens, hardware (count + type), GPU-hours, lr, batch tokens, seq len, post-training methods |
| `curated_families` | hand-curated recipe per family (from `training_facts` sentences) | pretrain (tokens, lr, batch, hardware ...), posttrain stages (SFT / RM / PPO / DPO / GRPO ...) |
| `curves` | per-checkpoint evals during training (Pythia 21 runs) | step, tokens, task, metric, value, stderr |
| `papers`, `paper_tables`, `paper_cells` | all tables of ~500 papers, verbatim, plus long-form cells | caption, rows; cell = (row label, section, column header, raw, value) |
| `paper_facts` | sentences with numbers and training / hardware / data / post-training keywords | arxiv, kinds, sentence |
| `effects` | annotated controlled comparisons (`curated/table_annotations.yaml`) | axis, kind (controlled / sweep / ablation / scaling_fit / recipe / throughput / comparison), controlled, what (setup), arm, metric (benchmark id), value, transposed |
| `throughput` | measured speed with hardware | engine, backend, chip, model, quant, test (pp512 / tg128), tok_s (llama.cpp scoreboards and comments) + paper throughput tables |
| `curated_capacity_laws` | quantitative rules (bits/param, recurrence phi, MoE vs dense, hybrid vs transformer, MTP, distillation, RLVR) | claim, value, scope, source (arxiv + quote / table) |
| `curated_techniques` | technique catalog with evidence papers | axis, mechanism, acts_on, papers |

## Conventions
- **IDs:** HF repo id, or `arxiv:<id>`.
- **Benchmark values:** percent (0–100) where the metric is a rate. Perplexity, bpb and loss are raw.
- **`verified`:** `primary` = read from the source in this pass; `secondary` = aggregator (Epoch, HF card); `derived` = computed.
- **Paper tables:** stored verbatim. `effects` only interprets the annotated ones. Arm/metric orientation is detected automatically (`transposed`).
- **Gaps stay null.** Nothing is filled from memory.
