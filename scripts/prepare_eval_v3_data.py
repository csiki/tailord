"""Freeze the extra datasets of inner-eval suite v3 (CPU only). v1/v2 data and manifests are untouched; v3-only
datasets are listed in data/evals/datasets/manifest_v3.json.

  humanevalplus_canonical  HE+ prompt + canonical solution (code_ll: bits/byte of the solution given the prompt)
  lcb                      LiveCodeBench code_generation_lite (all releases v1-v6), tests decoded. Private tests are
                           pickled in the source; they are decoded with a restricted unpickler that refuses every
                           global (only str/bytes payloads can load, so no code can run). Tests per problem are capped
                           (--max-tests, --max-test-bytes) to bound sandbox time; the cap is recorded per item.

    .venv/bin/python -I scripts/prepare_eval_v3_data.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import pickle
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.eval.data import DATA_DIR, write_jsonl  # noqa: E402

REV = {"evalplus/humanevalplus": "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
       "livecodebench/code_generation_lite": "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"}
MAX_TESTS = 24
MAX_TEST_BYTES = 2_000_000


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def _decode_private(s: str):
    try:
        return json.loads(s)
    except Exception:
        pass
    raw = _NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(s.encode("utf-8"))))).load()
    if isinstance(raw, bytes):
        raw = raw.decode()
    assert isinstance(raw, str), type(raw)
    return json.loads(raw)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import pandas as pd
    from huggingface_hub import hf_hub_download

    man = {}
    df = pd.read_parquet(hf_hub_download("evalplus/humanevalplus", "data/test-00000-of-00001-5973903632b82d40.parquet",
                                         repo_type="dataset", revision=REV["evalplus/humanevalplus"]))
    rows = [dict(id=r.task_id, prompt=r.prompt, canonical_solution=r.canonical_solution) for r in df.itertuples()]
    p = DATA_DIR / "humanevalplus_canonical.jsonl"
    write_jsonl(p, rows)
    man["humanevalplus_canonical"] = dict(source="evalplus/humanevalplus", revision=REV["evalplus/humanevalplus"],
                                          n=len(rows), sha256=sha256(p))
    rows, capped = [], 0
    for fn in ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"):
        f = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset",
                            revision=REV["livecodebench/code_generation_lite"])
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                tests = json.loads(r["public_test_cases"]) + _decode_private(r["private_test_cases"])
                kept, size = [], 0
                for t in tests:
                    sz = len(t["input"]) + len(t["output"])
                    if len(kept) >= MAX_TESTS or size + sz > MAX_TEST_BYTES:
                        continue
                    kept.append(dict(input=t["input"], output=t["output"], testtype=t["testtype"]))
                    size += sz
                capped += len(kept) < len(tests)
                if not kept:
                    continue
                meta = json.loads(r["metadata"]) if r.get("metadata") else {}
                rows.append(dict(id=f"lcb/{r['question_id']}", title=r["question_title"], content=r["question_content"],
                                 platform=r["platform"], date=r["contest_date"], difficulty=r["difficulty"],
                                 starter_code=r["starter_code"], func_name=meta.get("func_name"),
                                 n_tests_total=len(tests), tests=kept, src_file=fn))
    seen, uniq = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    p = DATA_DIR / "lcb.jsonl"
    write_jsonl(p, uniq)
    man["lcb"] = dict(source="livecodebench/code_generation_lite", revision=REV["livecodebench/code_generation_lite"],
                      n=len(uniq), sha256=sha256(p), max_tests=MAX_TESTS, max_test_bytes=MAX_TEST_BYTES,
                      n_capped=capped)
    (DATA_DIR / "manifest_v3.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    print({k: v["n"] for k, v in man.items()}, "capped", capped, f"lcb.jsonl {p.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
