"""CPU-only tests of the inner eval suite (no model, no GPU)."""
import copy

import pytest

from oops.eval import longctx
from oops.eval.code_exec import run_program
from oops.eval.data import DATA_DIR
from oops.eval.model import Model, cut_at_stop
from oops.eval.suite import SCHEMA, _categories, compare

needs_data = pytest.mark.skipif(not (DATA_DIR / "manifest.json").exists(), reason="eval data not prepared")


def _report(scores: dict, fp="m1", suite="s1"):
    tasks = {}
    for name, (cat, hib, items) in scores.items():
        s = [v for v in items.values()]
        tasks[name] = dict(category=cat, higher_is_better=hib, optional=False, n=len(s), score=sum(s) / len(s),
                           items={k: [v, 1.0] for k, v in items.items()})
    return dict(meta=dict(schema=SCHEMA, model=fp, model_fingerprint=fp, suite_fingerprint=suite),
                tasks=tasks, categories=_categories(tasks))


def test_compare_accept_reject():
    p = _report({"a": ("knowledge", True, {str(i): float(i % 2) for i in range(300)}),
                 "lm": ("lm", False, {str(i): 1.0 for i in range(10)})})
    c = copy.deepcopy(p)
    c["meta"]["model_fingerprint"] = "m2"
    r = compare(p, c)
    assert r["accept"] and r["categories"]["knowledge"]["ratio"] == pytest.approx(1.0)
    # drop 10% of the knowledge items from 1 to 0 -> ratio 0.8 -> reject
    c2 = copy.deepcopy(c)
    for i in range(1, 31, 2):
        c2["tasks"]["a"]["items"][str(i)][0] = 0.0
    r = compare(p, c2)
    assert not r["accept"] and not r["categories"]["knowledge"]["accept"] and r["categories"]["lm"]["accept"]
    # bits/byte up 5% -> lm rejected (lower is better)
    c3 = copy.deepcopy(c)
    for v in c3["tasks"]["lm"]["items"].values():
        v[0] = 1.05
    r = compare(p, c3)
    assert not r["categories"]["lm"]["accept"] and r["categories"]["knowledge"]["accept"]
    # different suite -> reject regardless of scores
    c4 = copy.deepcopy(c)
    c4["meta"]["suite_fingerprint"] = "other"
    assert not compare(p, c4)["accept"]
    # missing items -> reject
    c5 = copy.deepcopy(c)
    del c5["tasks"]["a"]["items"]["0"]
    assert not compare(p, c5)["categories"]["knowledge"]["accept"]


def test_cut_at_stop():
    assert cut_at_stop("abc\nQ: x", ("Q:", "\n")) == "abc"
    assert cut_at_stop("abc", ("Q:",)) == "abc"


def test_sandbox():
    assert run_program("assert 1 + 1 == 2\n")[0]
    assert not run_program("assert False\n")[0]
    assert run_program("while True: pass\n", timeout_s=2)[1] == "timeout"
    ok, _ = run_program("import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)\n", timeout_s=5)
    assert not ok  # no network in the sandbox


@needs_data
def test_longctx_deterministic_and_scoring():
    a = longctx.make_items("multihop", 8192, 3)
    b = longctx.make_items("multihop", 8192, 3)
    assert a == b
    it = a[0]
    ans, other = it["answers"][0], [c for c in it["candidates"] if c != it["answers"][0]][0]
    assert longctx.score(it, f" {ans}.") == 1.0
    assert longctx.score(it, f" {other} or {ans}") == 0.0  # listing candidates does not win
    vt = longctx.make_items("vt", 8192, 1)[0]
    assert longctx.score(vt, " " + ", ".join(vt["answers"])) == 1.0
    assert longctx.score(vt, " " + ", ".join(vt["candidates"])) == pytest.approx(0.5)
    n = longctx.make_items("niah_single", 8192, 1)[0]
    assert longctx.score(n, f" {n['answers'][0]}.") == 1.0 and longctx.score(n, " 1234567 or so") == 0.0
    assert 0.8 * 8192 * longctx.CHARS_PER_TOKEN < len(n["context"]) < 8192 * longctx.CHARS_PER_TOKEN


@needs_data
def test_mmlu_pro_stratified():
    from oops.eval.tasks import MMLUPro

    items = MMLUPro(n=1000).items()
    assert len(items) == 1000 and len({r["id"] for r in items}) == 1000
    assert len({r["category"] for r in items}) == 14
    assert [r["id"] for r in items] == [r["id"] for r in MMLUPro(n=1000).items()]


def test_protocol():
    class Fake:
        name = "fake"

        def fingerprint(self): return "x"
        def loglikelihood(self, r): return [(0.0, True)] * len(r)
        def loglikelihood_rolling(self, r): return [(0.0, 1)] * len(r)
        def generate(self, r): return [""] * len(r)

    assert isinstance(Fake(), Model)
