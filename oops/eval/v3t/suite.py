"""Suite v3t runner + compare: v3 reports with schema "oops-inner-eval/v3t" and the v3t fingerprint
(v3 fingerprint + v3t sources + the model's thinking flag)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..v3 import suite as v3

SCHEMA = "oops-inner-eval/v3t"


def suite_fingerprint(tasks, thinking: bool) -> str:
    h = hashlib.sha256(b"inner-v3t|")
    h.update(v3.suite_fingerprint(tasks).encode())
    h.update(f"thinking={int(bool(thinking))}".encode())
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:24]


def run_suite(model, tasks, thinking: bool, log=lambda *a: print(*a, flush=True), model_meta: dict | None = None):
    """model: an eval Model (e.g. CachedModel(inner)); generation goes through V3TModel."""
    from .tasks import V3TModel
    rep = v3.run_suite(V3TModel(model, thinking), tasks, log=log, model_meta=model_meta)
    rep["meta"]["schema"] = SCHEMA
    rep["meta"]["suite_fingerprint"] = suite_fingerprint(tasks, thinking)
    rep["meta"]["thinking"] = bool(thinking)
    return rep


def compare(parent, child, **kw):
    """v3 compare() on v3t reports (schema check relaxed to v3t)."""
    P, C = v3._load(parent), v3._load(child)
    for R_ in (P, C):
        assert R_["meta"].get("schema") == SCHEMA, R_["meta"].get("schema")
    P2, C2 = {**P, "meta": {**P["meta"], "schema": v3.SCHEMA}}, {**C, "meta": {**C["meta"], "schema": v3.SCHEMA}}
    return v3.compare(P2, C2, **kw)
