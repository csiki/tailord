"""Acceptance gates on suite-v2 reports. Lives in a subpackage so it is NOT part of the v2 suite fingerprint
(oops/eval/v2/suite.py hashes oops/eval/v2/*.py non-recursively): adding a gate does not invalidate reports.

compare(parent, child, mode=...):
  "ratio" | "noninferior"   -> oops.eval.v2.suite.compare (unchanged)
  "maxtps_a"                -> the maxtps rule chosen by the user (2026-11-02), per gating category
                               (lm, knowledge, math, code, long_context; IFEval optional for base models):
                               mean ratio >= 1.000  AND  P(child < (1 - delta) * parent) < alpha
                               under the paired item bootstrap, delta = 0.005, alpha = 0.10 (90% confidence).
                               (The suite's large-task floor 0.90 also applies.)
"""
from __future__ import annotations

from ..suite import compare as _compare_v2
from ..suite import format_compare as _format

MAXTPS_A = dict(delta=0.005, alpha=0.10, min_ratio=1.0)
# suite v3 (user decision 2026-11-02): delta 0.5% for lm, knowledge, math, code_ll; 2% for code pass@1, long_context
DELTA_V3 = {"lm": 0.005, "knowledge": 0.005, "math": 0.005, "code_ll": 0.005, "code": 0.02, "long_context": 0.02,
            "instruction": 0.02}


def _impl(suite):
    if suite == "v3":
        from ...v3.suite import compare as c3
        return c3
    if suite == "v3t":  # v3 + thinking-model generation handling (oops.eval.v3t), same delta table
        from ...v3t.suite import compare as c3t
        return c3t
    return _compare_v2


def compare(parent, child, mode: str = "maxtps_a", suite: str = "v2", **kw) -> dict:
    """suite="v2": one delta for all categories (default 0.5%); suite="v3": the DELTA_V3 table."""
    _compare = _impl(suite)
    if mode != "maxtps_a":
        return _compare(parent, child, mode=mode, **kw)
    delta, alpha, min_ratio = (kw.pop(k, MAXTPS_A[k]) for k in ("delta", "alpha", "min_ratio"))
    table = dict(DELTA_V3) if suite in ("v3", "v3t") else None
    deltas = sorted(set(table.values())) if table else [delta]
    runs = {dl: _compare(parent, child, mode="noninferior", margin=dl, p_max=alpha, **kw) for dl in deltas}
    res = runs[deltas[0]]
    res.update(mode="maxtps_a", suite=suite, delta=table or delta, alpha=alpha, min_ratio=min_ratio,
               accept=not res["problems"])
    for cat in list(res["categories"]):
        dl = table.get(cat, 0.005) if table else delta
        d = runs[dl]["categories"][cat]
        d["delta"] = dl
        res["categories"][cat] = d
        if "ratio" in d:
            ok_ni = d["accept"]  # ratio >= 1 - delta and P(< 1 - delta) < alpha (and no task floor violation)
            ok_mean = d["ratio"] >= min_ratio
            d["accept"] = bool(ok_ni and ok_mean)
            ci = d["ratio_ci95"]
            d["reason"] = (f"ratio {d['ratio']:.4f} {'>=' if ok_mean else '<'} {min_ratio}; "
                           f"P(child < {1 - dl:.3f}·parent)={d['p_below_threshold']:.3f} "
                           f"{'<' if d['p_below_threshold'] < alpha else '>='} {alpha}; "
                           f"P(child<parent)={d['p_child_below_parent']:.2f} (CI95 [{ci[0]:.3f},{ci[1]:.3f}])"
                           + ("" if ok_ni or d["p_below_threshold"] >= alpha else " [task floor]"))
            if d["optional"]:
                d["reason"] = "[optional, not gating] " + d["reason"]
        if not d["optional"]:
            res["accept"] &= d["accept"]
    return res


def format_compare(res: dict) -> str:
    s = _format(res)
    if res["mode"] == "maxtps_a":
        s = s.replace(f"mode=maxtps_a threshold={res['threshold']} p_max={res['p_max']}",
                      f"mode=maxtps_a suite={res.get('suite', 'v2')} (ratio >= {res['min_ratio']}, "
                      f"P(child < (1-delta) parent) < {res['alpha']}, delta={res['delta']})")
    return s


def compare_a2(parent, child, suite: str = "v3", alpha: float = 0.10, min_pooled: float = 1.0, **kw) -> dict:
    """maxtps_a2 (final maxtps gate, user decision 2026-11-02):
      (1) every gating category non-inferior: P(child < (1 - delta_c) * parent) < alpha (paired bootstrap), with
          delta_c from DELTA_V3 (0.5%: lm, knowledge, math, code_ll; 2%: code, long_context) [suite v2: 0.5% all];
      (2) pooled point-estimate ratio = equal-weight mean of the gating categories' ratios >= min_pooled (1.000).
    Optional categories (IFEval for base models) are reported, never gating. The 0.90 large-task floor still applies."""
    res = compare(parent, child, mode="maxtps_a", suite=suite, alpha=alpha, **kw)
    gating = [c for c, d in res["categories"].items() if not d["optional"]]
    ok_all = not res["problems"]
    ratios = []
    for c, d in res["categories"].items():
        if "ratio" not in d:
            if c in gating:
                ok_all = False
            continue
        ni = d["p_below_threshold"] < alpha and not any("task floor" in str(x) for x in [d.get("reason", "")])
        floor_bad = [t for t, v in d["tasks"].items() if v["n"] >= 200 and v["ratio"] < 0.90]
        ni = ni and not floor_bad
        d["accept"] = bool(ni)
        d["reason"] = (("[optional, not gating] " if d["optional"] else "") +
                       f"non-inferior {'yes' if ni else 'NO'}: P(child < {1 - d['delta']:.3f}·parent)={d['p_below_threshold']:.3f} "
                       f"(alpha {alpha}); ratio {d['ratio']:.4f}, P(child<parent)={d['p_child_below_parent']:.2f}"
                       + (f"; task floor violated: {floor_bad}" if floor_bad else ""))
        if c in gating:
            ok_all &= d["accept"]
            ratios.append(d["ratio"])
    pooled = sum(ratios) / len(ratios) if ratios else 0.0
    res.update(mode="maxtps_a2", pooled_ratio=pooled, min_pooled=min_pooled, gating=gating,
               accept=bool(ok_all and pooled >= min_pooled and len(ratios) == len(gating)))
    return res


_compare_a1 = compare


def compare(parent, child, mode: str = "maxtps_a2", suite: str = "v3", **kw) -> dict:  # noqa: F811
    if mode == "maxtps_a2":
        return compare_a2(parent, child, suite=suite, **kw)
    return _compare_a1(parent, child, mode=mode, suite=suite, **kw)


_format_a1 = format_compare


def format_compare(res: dict) -> str:  # noqa: F811
    if res["mode"] != "maxtps_a2":
        return _format_a1(res)
    lines = [f"{res['child']} vs {res['parent']}  mode=maxtps_a2 suite={res.get('suite')} => "
             f"{'ACCEPT' if res['accept'] else 'REJECT'}   pooled ratio {res['pooled_ratio']:.4f} (>= {res['min_pooled']})"]
    lines += [f"  PROBLEM: {p}" for p in res["problems"]]
    for cat, d in res["categories"].items():
        lines.append(f"  {cat:13s} {'accept' if d['accept'] else 'REJECT'}  {d['reason']}")
        for tn, t in d.get("tasks", {}).items():
            lines.append(f"      {tn:20s} n={t['n']:5d} parent={t['parent']:.4f} child={t['child']:.4f} "
                         f"ratio={t['ratio']:.4f} P(<1)={t['p_below_1']:.2f}")
    return "\n".join(lines)
