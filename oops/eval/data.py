"""Frozen eval data: jsonl files + manifest under data/evals/datasets/ (see scripts/prepare_inner_eval_data.py)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evals"
DATA_DIR = EVAL_DIR / "datasets"
CACHE_DIR = EVAL_DIR / "cache"


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


@lru_cache(maxsize=None)
def load(name: str) -> tuple:
    p = DATA_DIR / f"{name}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/prepare_inner_eval_data.py")
    with open(p) as f:
        return tuple(json.loads(l) for l in f)


@lru_cache(maxsize=None)
def manifest() -> dict:
    p = DATA_DIR / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/prepare_inner_eval_data.py")
    return json.loads(p.read_text())
