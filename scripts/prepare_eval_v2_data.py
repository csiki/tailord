"""Freeze the extra datasets of inner-eval suite v2 (CPU only). v1 data and data/evals/datasets/manifest.json are
left untouched (the v1 suite fingerprint hashes that manifest); v2-only datasets get data/evals/datasets/manifest_v2.json.

    .venv/bin/python scripts/prepare_eval_v2_data.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.eval.data import DATA_DIR, write_jsonl  # noqa: E402

REV = {"evalplus/mbppplus": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"}


def main():
    import pandas as pd
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = "evalplus/mbppplus"
    f = [x for x in list_repo_files(repo, repo_type="dataset", revision=REV[repo]) if x.endswith(".parquet")]
    assert len(f) == 1, f
    df = pd.read_parquet(hf_hub_download(repo, f[0], repo_type="dataset", revision=REV[repo]))
    rows = []
    for r in df.itertuples():
        last = [l for l in r.test.strip().splitlines() if l.strip()][-1]
        m = re.search(r"assertion\((\w+)\(", last)
        assert m, (r.task_id, last)
        rows.append(dict(id=f"Mbpp/{r.task_id}", prompt=r.prompt, code=r.code, test_list=list(r.test_list),
                         test_imports=list(r.test_imports), test=r.test, entry_point=m.group(1)))
    p = DATA_DIR / "mbppplus.jsonl"
    write_jsonl(p, rows)
    man = {"mbppplus": dict(source=repo, revision=REV[repo], n=len(rows), file=f[0],
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest())}
    (DATA_DIR / "manifest_v2.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print(f"mbppplus {len(rows)} rows -> {p}")


if __name__ == "__main__":
    main()
