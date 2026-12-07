"""Build the OOpS public-model expressivity database.

Inputs (all under expressivity/data/):
  model_list.yaml                     curated model list (repo, family, lab, kind)
  raw/configs/*.json, *.api.json      config.json + HF API metadata (scripts/fetch_configs.py)
  raw/openllm_v2_contents.parquet     Open LLM Leaderboard v2 contents (single harness, base models)
  raw/reports_*.csv, raw/meta_*.csv   tech-report base-model tables + token counts / dates (one row per value,
                                      each tagged with source URL and a per-table harness_id)
  arch_overrides.yaml                 manual param-count overrides with sources

Outputs:
  models.parquet   one row per model: architecture features, params, tokens, date, lab, and one
                   "preferred" value per benchmark (+ <bench>_src URL and <bench>_harness)
  scores.parquet   long table of every base-model score (model_id, benchmark, value, harness_id, source_url, ...)

Run:  .venv/bin/python scripts/build_expressivity_db.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.expressivity.archspec_compat import hf_to_archspec, load_config, summarize  # noqa: E402

DATA = ROOT / "expressivity/data"
RAW = DATA / "raw"
BENCHES = ["MMLU", "MMLU-Pro", "GSM8K", "HumanEval", "BBH", "MATH", "ARC-C", "HellaSwag", "EvalPlus", "MBPP", "GPQA"]
OLLB_URL = "https://huggingface.co/datasets/open-llm-leaderboard/contents"

# era-typical training tokens per param (fallback when undisclosed); documented, flagged in tokens_source
ERA_TOKENS = {2020: 0.3e12, 2021: 0.4e12, 2022: 0.5e12, 2023: 2e12, 2024: 8e12, 2025: 18e12, 2026: 25e12}


def norm_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_tokens(x) -> tuple[float | None, bool]:
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == "":
        return None, False
    s = str(x).strip()
    approx = s.startswith("~")
    m = re.search(r"[\d.]+", s)
    if not m:
        return None, False
    return float(m.group()) * 1e12, approx


def load_reports() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW.glob("reports_*.csv")):
        d = pd.read_csv(f, dtype=str)
        d["collection"] = f.stem.replace("reports_", "")
        frames.append(d)
    r = pd.concat(frames, ignore_index=True)
    r["value"] = pd.to_numeric(r["value"], errors="coerce")
    r = r.dropna(subset=["value"])
    r["harness_id"] = r["harness_id"].fillna(r["source_url"])
    return r


def load_ollb(ids: dict) -> pd.DataFrame:
    d = pd.read_parquet(RAW / "openllm_v2_contents.parquet")
    d = d[(d["T"] == "🟢") & (d["Precision"].isin(["bfloat16", "float16"]))]
    rows = []
    for _, x in d.iterrows():
        mid = ids.get(norm_id(x["fullname"]))
        if not mid:
            continue
        for col, b in (("MMLU-PRO Raw", "MMLU-Pro"), ("BBH Raw", "BBH"), ("MATH Lvl 5 Raw", "MATH-L5"), ("GPQA Raw", "GPQA")):
            rows.append({"model_id": mid, "benchmark": b, "value": 100 * float(x[col]), "shots": "",
                         "eval_type": "base", "source_url": f"{OLLB_URL} ({x['fullname']}, {x['Precision']})",
                         "source_table": "Open LLM Leaderboard v2 (lm-eval-harness, archived 2025)",
                         "harness_id": "ollb_v2", "note": "", "collection": "ollb"})
    o = pd.DataFrame(rows)
    # keep one precision per model (first)
    return o.drop_duplicates(["model_id", "benchmark"])


def main():
    models = yaml.safe_load(open(DATA / "model_list.yaml"))["models"]
    overrides = yaml.safe_load(open(DATA / "arch_overrides.yaml")) or {}
    ids = {norm_id(m["repo"]): m["repo"] for m in models}
    # also map bare names (after the slash) and common aliases
    for m in models:
        ids.setdefault(norm_id(m["repo"].split("/")[1]), m["repo"])
        if m.get("config_repo"):
            ids.setdefault(norm_id(m["config_repo"]), m["repo"])

    rep = load_reports()
    rep["model_id_raw"] = rep["model_id"]
    rep["model_id"] = rep["model_id"].map(lambda s: ids.get(norm_id(s), ids.get(norm_id(str(s).split("/")[-1]), s)))
    ollb = load_ollb(ids)
    scores = pd.concat([rep, ollb], ignore_index=True)
    scores = scores[scores["eval_type"].fillna("base").str.lower().eq("base")]
    scores = scores.drop_duplicates(["model_id", "benchmark", "harness_id", "value"])
    scores["in_model_list"] = scores["model_id"].isin({m["repo"] for m in models})

    meta = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(RAW.glob("meta_*.csv"))], ignore_index=True)
    meta["model_id"] = meta["model_id"].map(lambda s: ids.get(norm_id(s), s))
    meta = meta.drop_duplicates("model_id")
    meta = meta.set_index("model_id")

    rows = []
    for m in models:
        repo = m["repo"]
        key = repo.replace("/", "__")
        cfgp = RAW / "configs" / f"{key}.json"
        apip = RAW / "configs" / f"{key}.api.json"
        if not cfgp.exists():
            print("no config", repo)
            continue
        cfg = load_config(cfgp)
        api = json.load(open(apip)) if apip.exists() else {}
        spec = hf_to_archspec(cfg)
        s = summarize(spec)
        row = {"model_id": repo, "family": m["family"], "lab": m["lab"], "kind": m["kind"],
               "config_url": f"https://huggingface.co/{m.get('config_repo') or repo}/blob/main/config.json",
               "model_type": spec["model_type"], "arch_notes": "; ".join(spec["_notes"])}
        row.update({k: v for k, v in s.items()})
        row["safetensors_total"] = api.get("safetensors_total")
        # param-count sanity check vs HF safetensors metadata (multimodal / packed-quant repos differ legitimately)
        if row["safetensors_total"]:
            row["param_check_ratio"] = (s["n_total_nonemb"] + s["n_embedding"]) / row["safetensors_total"]
        ov = overrides.get(repo)
        if ov:
            if "n_total" in ov:
                row["n_total_nonemb"] = float(ov["n_total"]) - s["n_embedding"]
            if "n_active" in ov:
                row["n_active_nonemb"] = float(ov["n_active"]) - (s["n_embedding"] if float(ov["n_active"]) > 2 * s["n_embedding"] else 0)
            row["param_override_source"] = ov.get("source")
        # architecture class
        if row["frac_linear"] > 0 or row["frac_conv"] > 0 or row["n_parallel_hybrid"] > 0:
            cls = "hybrid"
        elif row["frac_local"] > 0:
            cls = "swa_hybrid"
        else:
            cls = "dense_attn"
        row["arch_class"] = cls + ("+moe" if row["is_moe"] else "")
        row["derived"] = None
        if ov and ov.get("derived"):
            row["derived"] = ov["derived"]
        # tokens and date
        mt = meta.loc[repo] if repo in meta.index else None
        tok, approx = parse_tokens(mt["training_tokens_T"]) if mt is not None else (None, False)
        date = (mt["release_date"] if mt is not None and isinstance(mt["release_date"], str) else None) or \
            (api.get("createdAt", "")[:10] or None)
        row["release_date"] = date
        year = int(date[:4]) if date else None
        row["year"] = year
        row["era"] = year + (int(date[5:7]) - 1) / 12 if date else None
        if ov and ov.get("train_tokens"):
            row["train_tokens"] = float(ov["train_tokens"])
            row["tokens_source"] = f"effective (parent+own): {ov.get('source')}"
            row["tokens_known"] = True
        elif tok:
            row["train_tokens"] = tok
            row["tokens_source"] = (mt["tokens_source_url"] if isinstance(mt["tokens_source_url"], str) else "") + \
                (" [approx]" if approx else "")
            row["tokens_known"] = True
        else:
            row["train_tokens"] = ERA_TOKENS.get(year, 2e12) if year else None
            row["tokens_source"] = f"UNKNOWN: era-typical default {ERA_TOKENS.get(year)}"
            row["tokens_known"] = False
        row["date_source"] = (mt["release_source_url"] if mt is not None and isinstance(mt.get("release_source_url"), str)
                              else "HF createdAt")
        # preferred benchmark values: OLLB v2 when available (one harness), else the harness covering most models
        sm = scores[scores.model_id == repo]
        for b in BENCHES:
            sb = sm[sm.benchmark == b]
            if sb.empty:
                continue
            if (sb.harness_id == "ollb_v2").any():
                pick = sb[sb.harness_id == "ollb_v2"].iloc[0]
            else:
                hcount = scores[scores.benchmark == b].groupby("harness_id").size()
                sb = sb.assign(_n=sb.harness_id.map(hcount)).sort_values("_n", ascending=False)
                pick = sb.iloc[0]
            row[b] = float(pick["value"])
            row[f"{b}_src"] = pick["source_url"]
            row[f"{b}_harness"] = pick["harness_id"]
        row["n_score_rows"] = len(sm)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["tokens_per_param"] = df["train_tokens"] / df["n_active_nonemb"]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    df.to_parquet(DATA / "models.parquet", index=False)
    keep = ["model_id", "model_id_raw", "benchmark", "value", "shots", "harness_id", "source_url", "source_table",
            "note", "collection", "in_model_list"]
    scores = scores[[c for c in keep if c in scores.columns]].copy()
    for c in scores.columns:
        if scores[c].dtype == object:
            scores[c] = scores[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    scores.to_parquet(DATA / "scores.parquet", index=False)

    # ---- stats ----
    print(f"models: {len(df)}  with >=1 base score: {(df.n_score_rows > 0).sum()}  "
          f"tokens known: {df.tokens_known.sum()}")
    print(df.arch_class.value_counts().to_string())
    print("by year:", df.year.value_counts().sort_index().to_dict())
    print(f"score rows (base): {len(scores)}  in list: {scores.in_model_list.sum()}  harnesses: {scores.harness_id.nunique()}")
    bad = df[(df.param_check_ratio.notna()) & ((df.param_check_ratio < 0.85) | (df.param_check_ratio > 1.15))]
    print("param check outside ±15% (often multimodal or packed-quant repos):", bad.model_id.tolist())


if __name__ == "__main__":
    main()
