"""Run the inner suite -> JSON report; compare(parent, child) -> per-category accept/reject.

Report schema (v1):
  meta:       model name/fingerprint, suite fingerprint, versions, wall time, cache stats
  tasks:      {name: {category, metric, higher_is_better, optional, n, score, ci95, wall_s, config, items}}
              items = {id: [s, w]} (per-item scores are kept so compare() can re-derive everything and
              run a *paired* bootstrap; summary numbers in a report are never trusted on their own)
  categories: {cat: {score, tasks, optional, higher_is_better}}

Anti-gaming: the suite fingerprint hashes the frozen dataset sha256s, every task config and the source of
oops/eval/*.py; compare() rejects when fingerprints or item sets differ. Scoring is strict (first-answer
matching for long context, Jaccard for VT, base+plus tests for code, bits/byte for LM so a vocab change
cannot shift perplexity).
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .data import manifest
from .stats import bootstrap_ci, paired_resample_means, wmean

SCHEMA = "oops-inner-eval/v1"


def suite_fingerprint(tasks) -> str:
    h = hashlib.sha256()
    man = manifest()
    h.update(json.dumps({k: v["sha256"] for k, v in sorted(man.items())}, sort_keys=True).encode())
    h.update(json.dumps([t.config() for t in tasks], sort_keys=True, default=str).encode())
    for p in sorted(Path(__file__).parent.glob("*.py")):
        if p.name not in ("lm_eval_adapter.py",):
            h.update(p.read_bytes())
    return h.hexdigest()[:24]


def _categories(tasks_out: dict) -> dict:
    cats: dict = {}
    for name, t in tasks_out.items():
        c = cats.setdefault(t["category"], dict(tasks=[], optional=True, higher_is_better=t["higher_is_better"]))
        c["tasks"].append(name)
        c["optional"] = c["optional"] and t["optional"]
    for c in cats.values():
        c["score"] = float(np.mean([tasks_out[n]["score"] for n in c["tasks"]]))
    return cats


def run_suite(model, tasks, log=lambda *a: print(*a, flush=True), model_meta: dict | None = None) -> dict:
    t_all = time.perf_counter()
    out = {}
    for t in tasks:
        t0 = time.perf_counter()
        items = t.run(model)
        s = [it["s"] for it in items]
        w = [it["w"] for it in items]
        ids = [str(it["id"]) for it in items]
        assert len(set(ids)) == len(ids), f"duplicate item ids in {t.name}"
        score = wmean(s, w)
        ci = bootstrap_ci(s, w)
        extras = {}
        for k in items[0]:
            if k not in ("id", "s", "w") and isinstance(items[0][k], (int, float)):
                extras[k] = float(np.mean([it[k] for it in items]))
        dt = time.perf_counter() - t0
        out[t.name] = dict(category=t.category, metric=t.metric, higher_is_better=t.higher_is_better,
                           optional=t.optional, n=len(items), score=score, ci95=list(ci), wall_s=dt,
                           extra_means=extras, config=t.config(),
                           items={i: [a, b] for i, a, b in zip(ids, s, w)},
                           samples={str(it["id"]): {k: v for k, v in it.items() if isinstance(v, str) and k != "id"}
                                    for it in items[:5]})
        log(f"[{t.category:12s}] {t.name:22s} n={len(items):5d} {t.metric}={score:.4f} "
            f"CI95=[{ci[0]:.4f},{ci[1]:.4f}] {dt:7.1f}s  (total {time.perf_counter() - t_all:7.1f}s)")
    import torch
    import transformers
    meta = dict(schema=SCHEMA, model=model.name, model_fingerprint=model.fingerprint(),
                suite_fingerprint=suite_fingerprint(tasks), wall_s=time.perf_counter() - t_all,
                created=datetime.now(timezone.utc).isoformat(timespec="seconds"), host=platform.node(),
                torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                datasets={k: dict(source=v["source"], revision=v["revision"], sha256=v["sha256"]) for k, v in manifest().items()},
                **(model_meta or {}))
    if hasattr(model, "hits"):
        meta["cache"] = dict(hits=model.hits, misses=model.misses)
    return dict(meta=meta, tasks=out, categories=_categories(out))


# ---------------------------------------------------------------------------------------------- comparison
def compare(parent: dict | str | Path, child: dict | str | Path, floor: float = 0.97, task_floor: float = 0.90,
            task_floor_min_n: int = 200, include_optional: bool = False, n_boot: int = 4000) -> dict:
    """Accept/reject per category: child keeps >= `floor` of the parent's category quality.

    Category quality = mean of its task scores; ratio = child/parent (parent/child for lower-is-better,
    i.e. bits per byte). Decision: accept iff ratio >= floor AND no task with n >= task_floor_min_n has its
    own ratio < task_floor (one large task cannot be sacrificed for gains elsewhere). Paired bootstrap over
    items gives a 95% CI of the ratio and P(ratio < floor) for context; the point estimate decides.
    Optional categories (IFEval on base models) are reported but do not affect `accept` unless asked.
    """
    P = json.loads(Path(parent).read_text()) if not isinstance(parent, dict) else parent
    C = json.loads(Path(child).read_text()) if not isinstance(child, dict) else child
    res = dict(floor=floor, parent=P["meta"]["model"], child=C["meta"]["model"], categories={}, accept=True, problems=[])
    if P["meta"].get("schema") != SCHEMA or C["meta"].get("schema") != SCHEMA:
        res["problems"].append("schema mismatch")
    if P["meta"]["suite_fingerprint"] != C["meta"]["suite_fingerprint"]:
        res["problems"].append(f"suite fingerprint mismatch {P['meta']['suite_fingerprint']} != {C['meta']['suite_fingerprint']}")
    if P["meta"]["model_fingerprint"] == C["meta"]["model_fingerprint"]:
        res["warning"] = "parent and child have the same model fingerprint"
    rng_seed = 0
    for cat, pc in P["categories"].items():
        optional = pc["optional"] and not include_optional
        d = dict(optional=pc["optional"], tasks={})
        if cat not in C["categories"] or set(C["categories"][cat]["tasks"]) != set(pc["tasks"]):
            d.update(accept=False, reason="task set differs from parent")
            res["categories"][cat] = d
            res["accept"] &= optional
            continue
        hib = pc["higher_is_better"]
        boots_p, boots_c, bad = [], [], []
        for tn in pc["tasks"]:
            pt, ct = P["tasks"][tn], C["tasks"][tn]
            if set(pt["items"]) != set(ct["items"]):
                bad.append(f"{tn}: item ids differ")
                continue
            ids = sorted(pt["items"])
            sp, wp = zip(*(pt["items"][i] for i in ids))
            sc, wc = zip(*(ct["items"][i] for i in ids))
            mp, mc = wmean(sp, wp), wmean(sc, wc)
            bp, bc = paired_resample_means(sp, sc, wp, wc, n_boot=n_boot, seed=rng_seed)
            rng_seed += 1
            boots_p.append(bp)
            boots_c.append(bc)
            r = (mc / mp if mp > 0 else (1.0 if mc >= mp else 0.0)) if hib else (mp / mc if mc > 0 else 0.0)
            d["tasks"][tn] = dict(parent=mp, child=mc, ratio=r, n=len(ids))
            if len(ids) >= task_floor_min_n and r < task_floor:
                bad.append(f"{tn} ratio {r:.3f} < task floor {task_floor}")
        if bad and any("differ" in b for b in bad):
            d.update(accept=False, reason="; ".join(bad))
        else:
            mp, mc = np.mean([v["parent"] for v in d["tasks"].values()]), np.mean([v["child"] for v in d["tasks"].values()])
            bp, bc = np.mean(boots_p, axis=0), np.mean(boots_c, axis=0)
            if hib:
                ratio, br = (mc / mp if mp > 0 else 1.0), bc / np.maximum(bp, 1e-12)
            else:
                ratio, br = mp / mc, bp / bc
            lo, hi = np.quantile(br, [0.025, 0.975])
            d.update(parent=float(mp), child=float(mc), ratio=float(ratio), ratio_ci95=[float(lo), float(hi)],
                     p_below_floor=float((br < floor).mean()))
            if ratio < floor:
                d.update(accept=False, reason=f"ratio {ratio:.4f} < floor {floor} (CI95 [{lo:.3f},{hi:.3f}])")
            elif bad:
                d.update(accept=False, reason="; ".join(bad))
            else:
                d.update(accept=True, reason=f"ratio {ratio:.4f} >= floor {floor} (CI95 [{lo:.3f},{hi:.3f}], "
                                             f"P(<floor)={d['p_below_floor']:.2f})")
        if optional:
            d["reason"] = "[optional, not gating] " + d["reason"]
        else:
            res["accept"] &= d["accept"]
        res["categories"][cat] = d
    if res["problems"]:
        res["accept"] = False
    return res


def format_compare(res: dict) -> str:
    lines = [f"{res['child']} vs {res['parent']}  floor={res['floor']}  => {'ACCEPT' if res['accept'] else 'REJECT'}"]
    lines += [f"  PROBLEM: {p}" for p in res["problems"]]
    for cat, d in res["categories"].items():
        lines.append(f"  {cat:13s} {'accept' if d['accept'] else 'REJECT'}  {d['reason']}")
    return "\n".join(lines)
