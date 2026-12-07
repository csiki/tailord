"""Download and freeze the inner-eval datasets into data/evals/datasets/ (one-time, CPU only).

Every source is pinned to a Hub revision (commit sha). The manifest records the revision, row counts
and the sha256 of each frozen file. The suite fingerprint is built from these sha256s, so any change to
the data changes the fingerprint, and `compare()` refuses to compare reports built on different data.

    .venv/bin/python scripts/prepare_inner_eval_data.py            # ~1-2 min, ~60 MB on disk
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.eval.data import DATA_DIR, write_jsonl  # noqa: E402

REV = {
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "evalplus/humanevalplus": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
    "HuggingFaceFW/fineweb-edu": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    "codeparrot/codeparrot-clean-valid": "4db92d2ec0c1b4c41eeb439cfae16854511d9dcd",
}
# FineWeb-Edu: the *last* shard of sample/10BT, read from its last row groups. KD data streams from the
# start of the sample, so this tail is held out. The doc ids are stored; KD must exclude them.
FW_FILE = "sample/10BT/013_00000.parquet"
FW_PPL_ROW_GROUPS = 4         # ~4k docs, ~4M tokens
FW_HAYSTACK_ROW_GROUPS = 1    # distinct docs used as RULER-style haystack filler
CODE_PPL_CHARS = 4_500_000    # ~1.3M tokens of Python


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hub_parquet(repo, path):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset", revision=REV[repo]))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}

    def save(name, rows, source, extra=None):
        p = DATA_DIR / f"{name}.jsonl"
        write_jsonl(p, rows)
        manifest[name] = dict(source=source, revision=REV[source], n=len(rows), sha256=sha256(p), **(extra or {}))
        print(f"{name:24s} {len(rows):6d} rows  {p.stat().st_size / 1e6:7.1f} MB", flush=True)

    # MMLU-Pro (full test + validation few-shot pool; subsetting is done by the task, seeded)
    for split in ("test", "validation"):
        df = hub_parquet("TIGER-Lab/MMLU-Pro", f"data/{split}-00000-of-00001.parquet")
        rows = [dict(id=int(r.question_id), question=r.question, options=list(r.options), answer_index=int(r.answer_index),
                     category=r.category, cot_content=r.cot_content) for r in df.itertuples()]
        save(f"mmlu_pro_{split}", rows, "TIGER-Lab/MMLU-Pro")

    df = hub_parquet("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet")
    rows = [dict(id=r.id, question=r.question, choices=list(r.choices["text"]), labels=list(r.choices["label"]),
                 answer=r.answerKey) for r in df.itertuples()]
    save("arc_challenge_test", rows, "allenai/ai2_arc")

    df = hub_parquet("openai/gsm8k", "main/test-00000-of-00001.parquet")
    rows = [dict(id=i, question=r.question, answer=r.answer.split("####")[-1].strip().replace(",", ""))
            for i, r in enumerate(df.itertuples())]
    save("gsm8k_test", rows, "openai/gsm8k")

    from huggingface_hub import hf_hub_download
    p = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset", revision=REV["google/IFEval"])
    rows = [json.loads(l) for l in open(p)]
    save("ifeval", rows, "google/IFEval")

    df = hub_parquet("evalplus/humanevalplus", "data/test-00000-of-00001-5973903632b82d40.parquet")
    rows = [dict(id=r.task_id, prompt=r.prompt, entry_point=r.entry_point, test=r.test) for r in df.itertuples()]
    save("humanevalplus", rows, "evalplus/humanevalplus")

    # FineWeb-Edu tail (row-group reads over HTTP; no full-file download)
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    repo = "HuggingFaceFW/fineweb-edu"
    pf = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}@{REV[repo]}/{FW_FILE}"))
    n = pf.metadata.num_row_groups
    ppl_groups = list(range(n - FW_PPL_ROW_GROUPS, n))
    hay_groups = list(range(n - FW_PPL_ROW_GROUPS - FW_HAYSTACK_ROW_GROUPS, n - FW_PPL_ROW_GROUPS))
    t = pf.read_row_groups(ppl_groups, columns=["id", "text", "token_count"]).to_pylist()
    save("ppl_fineweb_edu", t, repo, dict(file=FW_FILE, row_groups=ppl_groups))
    t = pf.read_row_groups(hay_groups, columns=["id", "text"]).to_pylist()
    save("haystack_fineweb_edu", t, repo, dict(file=FW_FILE, row_groups=hay_groups))

    repo = "codeparrot/codeparrot-clean-valid"
    p = hf_hub_download(repo, "file-000000000054.json.gz", repo_type="dataset", revision=REV[repo])
    rows, tot = [], 0
    with gzip.open(p, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("autogenerated") or len(r["content"]) > 40_000:
                continue
            rows.append(dict(id=f'{r["repo_name"]}/{r["path"]}', text=r["content"]))
            tot += len(r["content"])
            if tot >= CODE_PPL_CHARS:
                break
    save("ppl_code", rows, repo, dict(file="file-000000000054.json.gz"))

    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print("wrote", DATA_DIR / "manifest.json")


if __name__ == "__main__":
    main()
