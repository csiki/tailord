"""Suite v3 runner + compare(). Report schema "oops-inner-eval/v3" = v1 layout (per-item scores kept) with the v3
suite fingerprint (v1 + v2 + v3 top-level sources, manifest.json + manifest_v2.json + manifest_v3.json, task configs).
Gates (maxtps_a with the per-category delta table) live in oops.eval.v2.gate (outside every fingerprint).

compare(parent, child, mode=...):
  mode="ratio"        v1 rule: accept a category iff ratio >= floor (point estimate) and no large task < task_floor.
  mode="noninferior"  maxtps rule: accept a category iff ratio >= 1 - margin  AND  P(ratio < 1 - margin) < p_max
                      under a paired bootstrap over items (default margin 0, p_max 0.2), and no large task's ratio
                      < task_floor. ratio = child/parent (parent/child for lower-is-better bits/byte), so
                      "ratio >= 1" means "child at least as good as the parent".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .. import suite as v1
from ..data import DATA_DIR, manifest
from ..stats import paired_resample_means, wmean

SCHEMA = "oops-inner-eval/v3"


def manifest_v2() -> dict:
    return json.loads((DATA_DIR / "manifest_v2.json").read_text())


def manifest_v3() -> dict:
    return json.loads((DATA_DIR / "manifest_v3.json").read_text())


def suite_fingerprint(tasks) -> str:
    h = hashlib.sha256(b"inner-v3|")
    man = {**manifest(), **manifest_v2(), **manifest_v3()}
    h.update(json.dumps({k: v["sha256"] for k, v in sorted(man.items())}, sort_keys=True).encode())
    h.update(json.dumps([t.config() for t in tasks], sort_keys=True, default=str).encode())
    root = Path(v1.__file__).parent
    for p in sorted(root.glob("*.py")) + sorted((root / "v2").glob("*.py")) + sorted((root / "v3").glob("*.py")):
        if p.name not in ("lm_eval_adapter.py",):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:24]


def run_suite(model, tasks, log=lambda *a: print(*a, flush=True), model_meta: dict | None = None) -> dict:
    rep = v1.run_suite(model, tasks, log=log, model_meta=model_meta)
    rep["meta"]["schema"] = SCHEMA
    rep["meta"]["suite_fingerprint"] = suite_fingerprint(tasks)
    rep["meta"]["datasets"].update({k: dict(source=v["source"], revision=v["revision"], sha256=v["sha256"])
                                    for k, v in {**manifest_v2(), **manifest_v3()}.items()})
    return rep


def _load(x):
    return json.loads(Path(x).read_text()) if not isinstance(x, dict) else x


def compare(parent, child, mode: str = "ratio", floor: float = 0.97, margin: float = 0.0, p_max: float = 0.2,
            task_floor: float = 0.90, task_floor_min_n: int = 200, include_optional: bool = False,
            n_boot: int = 10000) -> dict:
    assert mode in ("ratio", "noninferior"), mode
    P, C = _load(parent), _load(child)
    thr = floor if mode == "ratio" else 1.0 - margin
    res = dict(mode=mode, floor=floor, margin=margin, p_max=p_max, threshold=thr, parent=P["meta"]["model"],
               child=C["meta"]["model"], categories={}, accept=True, problems=[])
    if P["meta"].get("schema") != SCHEMA or C["meta"].get("schema") != SCHEMA:
        res["problems"].append(f"schema mismatch ({P['meta'].get('schema')}, {C['meta'].get('schema')}; need {SCHEMA})")
    if P["meta"]["suite_fingerprint"] != C["meta"]["suite_fingerprint"]:
        res["problems"].append(f"suite fingerprint mismatch {P['meta']['suite_fingerprint']} != {C['meta']['suite_fingerprint']}")
    if P["meta"]["model_fingerprint"] == C["meta"]["model_fingerprint"]:
        res["warning"] = "parent and child have the same model fingerprint"
    seed = 0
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
            bp, bc = paired_resample_means(sp, sc, wp, wc, n_boot=n_boot, seed=seed)
            seed += 1
            boots_p.append(bp)
            boots_c.append(bc)
            r = (mc / mp if mp > 0 else (1.0 if mc >= mp else 0.0)) if hib else (mp / mc if mc > 0 else 0.0)
            tbr = (bc / np.maximum(bp, 1e-12)) if hib else (bp / np.maximum(bc, 1e-12))
            d["tasks"][tn] = dict(parent=mp, child=mc, ratio=r, n=len(ids), p_below_1=float((tbr < 1.0).mean()))
            if len(ids) >= task_floor_min_n and r < task_floor:
                bad.append(f"{tn} ratio {r:.3f} < task floor {task_floor}")
        if any("differ" in b for b in bad):
            d.update(accept=False, reason="; ".join(bad))
        else:
            mp = float(np.mean([v["parent"] for v in d["tasks"].values()]))
            mc = float(np.mean([v["child"] for v in d["tasks"].values()]))
            bp, bc = np.mean(boots_p, axis=0), np.mean(boots_c, axis=0)
            if hib:
                ratio, br = (mc / mp if mp > 0 else 1.0), bc / np.maximum(bp, 1e-12)
            else:
                ratio, br = mp / mc, bp / bc
            lo, hi = np.quantile(br, [0.025, 0.975])
            p_below = float((br < thr).mean())
            # ties (identical per-item scores, e.g. both saturated at 1.0) give br == 1 exactly: not "below"
            d.update(parent=mp, child=mc, ratio=float(ratio), ratio_ci95=[float(lo), float(hi)],
                     p_below_threshold=p_below, p_child_below_parent=float((br < 1.0).mean()),
                     p_below_floor=float((br < floor).mean()))
            ci = f"CI95 [{lo:.3f},{hi:.3f}]"
            if ratio < thr:
                d.update(accept=False, reason=f"ratio {ratio:.4f} < {thr} ({ci}, P(<{thr})={p_below:.2f})")
            elif mode == "noninferior" and p_below >= p_max:
                d.update(accept=False, reason=f"ratio {ratio:.4f} >= {thr} but P(<{thr})={p_below:.2f} >= {p_max} ({ci})")
            elif bad:
                d.update(accept=False, reason="; ".join(bad))
            else:
                d.update(accept=True, reason=f"ratio {ratio:.4f} >= {thr} ({ci}, P(<{thr})={p_below:.2f})")
        if optional:
            d["reason"] = "[optional, not gating] " + d["reason"]
        else:
            res["accept"] &= d["accept"]
        res["categories"][cat] = d
    if res["problems"]:
        res["accept"] = False
    return res


def format_compare(res: dict) -> str:
    lines = [f"{res['child']} vs {res['parent']}  mode={res['mode']} threshold={res['threshold']}"
             f"{' p_max=' + str(res['p_max']) if res['mode'] == 'noninferior' else ''}  => "
             f"{'ACCEPT' if res['accept'] else 'REJECT'}"]
    lines += [f"  PROBLEM: {p}" for p in res["problems"]]
    for cat, d in res["categories"].items():
        lines.append(f"  {cat:13s} {'accept' if d['accept'] else 'REJECT'}  {d['reason']}")
        for tn, t in d.get("tasks", {}).items():
            lines.append(f"      {tn:20s} n={t['n']:5d} parent={t['parent']:.4f} child={t['child']:.4f} "
                         f"ratio={t['ratio']:.4f} P(<1)={t['p_below_1']:.2f}")
    return "\n".join(lines)
