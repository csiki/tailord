"""Rebuild every table from raw/ + curated/ and export build/archdb.sqlite + build/SUMMARY.json.

    .venv/bin/python archdb/scripts/build_all.py            # offline rebuild (no network)
Network fetchers (run before): fetch_hf.py, fetch_papers.py, fetch_text.py, fill_benchmarks.py, fill_datasets.py.
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "build"
PY = sys.executable
LLM_TYPES = re.compile(r"llama|mistral|mixtral|qwen|gemma|phi|gpt|olmo|falcon|mamba|jamba|deepseek|minicpm|internlm|baichuan|"
                       r"chatglm|glm|yi|stablelm|bloom|opt|pythia|neox|starcoder|codegen|granite|nemotron|exaone|cohere|command|"
                       r"dbrx|arctic|rwkv|recurrent_gemma|zamba|hymba|lfm|bailing|kimi|minimax|hunyuan|ernie|mimo|step|seed|"
                       r"apertus|smollm|openelm|mpt|persimmon|xglm|ouro|huginn|longcat|dots|arcee|afm|helium|ling|olmoe|bitnet", re.I)


def run(script):
    r = subprocess.run([PY, str(ROOT / "scripts" / script)], capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print(f"[{script}] rc {r.returncode}: " + " / ".join(tail)[:400])


def consolidate():
    m = pd.read_parquet(B / "models_hf.parquet")
    mt = m.get("cfg_model_type").fillna("") + " " + m.get("architectures").fillna("")
    m["is_llm"] = mt.str.contains(LLM_TYPES) & ~m.model_id.str.contains(r"Dayhoff|protein|GUI-Actor|reranker|embed", case=False)
    name = m.model_id.str.lower()
    m["kind"] = "base"
    m.loc[name.str.contains(r"instruct|chat|-it\b|-it-|sft|dpo|rlhf|assistant"), "kind"] = "instruct"
    m.loc[name.str.contains(r"thinking|reasoning|-r1|distill|qwq"), "kind"] = "reasoning"
    fam = yaml.safe_load(open(ROOT / "curated/families.yaml"))["families"]
    fmap = {mid: f["family"] for f in fam for mid in f.get("models", [])}
    m["family_curated"] = m.model_id.map(fmap)
    t = pd.read_parquet(B / "training_epoch.parquet")
    t = t[t.model_id.notna()].drop_duplicates("model_id")
    keep = {"training_compute_flop": "train_flops", "training_dataset_size_total": "train_dataset_size_epoch",
            "training_hardware": "train_hardware", "hardware_quantity": "train_hw_count", "training_time_hours": "train_hours",
            "training_chip_hours": "train_chip_hours", "numerical_format": "train_precision", "batch_size": "train_batch",
            "post_training_compute_flop": "posttrain_flops", "publication_date": "pub_date"}
    t = t[["model_id"] + [k for k in keep if k in t]].rename(columns=keep)
    m = m.merge(t, on="model_id", how="left")
    ev = pd.read_parquet(B / "evals.parquet")
    cnt = ev[ev.model_id.notna()].groupby("model_id").agg(n_evals=("value", "size"), n_benchmarks=("benchmark", "nunique"))
    m = m.merge(cnt, left_on="model_id", right_index=True, how="left")
    m.to_parquet(B / "models.parquet")
    return m


def export(m):
    db = B / "archdb.sqlite"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    stats = {}
    for p in sorted(B.glob("*.parquet")):
        name = p.stem
        if name == "models_hf":
            continue
        d = pd.read_parquet(p)
        if d.shape[1] == 0:
            continue
        for c in d.columns:
            if d[c].map(lambda v: isinstance(v, (list, dict))).any():
                d[c] = d[c].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
            if d[c].dtype == object:
                d[c] = d[c].map(lambda v: v if v is None or isinstance(v, (str, int, float, bool)) else str(v))
        cols, seen = [], set()
        for i, c in enumerate(d.columns):
            c2 = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c)).strip("_") or f"col{i}"
            while c2.lower() in seen:
                c2 += "_"
            seen.add(c2.lower())
            cols.append(c2)
        d.columns = cols
        d.to_sql(name, con, index=False)
        stats[name] = {"rows": int(len(d)), "cols": int(d.shape[1])}
    con.close()
    llm = m[m.is_llm]
    stats["_coverage"] = {
        "checkpoints": int(len(m)), "llm_checkpoints": int(len(llm)),
        "with_config": int(llm.config_json.notna().sum()), "with_tensor_headers": int(llm.params_tensors.notna().sum()),
        "param_check_ok": int(llm.param_check.between(0.97, 1.03).sum()), "param_check_n": int(llm.param_check.notna().sum()),
        "with_evals": int(llm.n_evals.notna().sum()), "with_train_flops": int(llm.train_flops.notna().sum()),
        "model_types": int(llm.cfg_model_type.nunique()),
    }
    (B / "SUMMARY.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["_coverage"]), f"sqlite {db.stat().st_size / 1e6:.0f} MB")


def curated_tables():
    for f, key in (("capacity_laws", "laws"), ("families", "families"), ("techniques", "techniques"),
                   ("table_annotations", "tables"), ("papers", "papers")):
        d = yaml.safe_load(open(ROOT / "curated" / f"{f}.yaml"))[key]
        df = pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in d])
        df.to_parquet(B / f"curated_{f}.parquet")


if __name__ == "__main__":
    curated_tables()
    for s in ("build_models.py", "build_evals.py", "build_papers.py", "build_training.py", "build_throughput.py"):
        run(s)
    export(consolidate())
