"""LiveCodeBench grading for a base model: one sandboxed harness program per problem (oops.eval.code_exec).

stdin problems:     the solution runs as its own `python -I` subprocess per test (stdin piped, 6 s per test);
                    outputs are compared line by line after strip, tokens may match as floats (|a-b| <= 1e-6).
functional (LeetCode): exec(solution) with common imports, Solution().<func_name>(*json args) per test
                    (6 s alarm), result == json output (tuples compared as lists).
Exit 0 iff every kept test passes.
"""
from __future__ import annotations

import json

PRELUDE = ("from typing import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\n"
           "from heapq import *\nfrom bisect import *\nimport math, string, re, sys, heapq, bisect, itertools, functools, collections\n")

_HARNESS = r'''
import json, os, signal, subprocess, sys
SRC = json.loads(%(src)s)
TESTS = json.loads(%(tests)s)
FUNC = %(func)r
PRELUDE = %(prelude)r

def same(a, b):
    la = [l.strip() for l in a.strip().splitlines()]
    lb = [l.strip() for l in b.strip().splitlines()]
    if la == lb:
        return True
    if len(la) != len(lb):
        return False
    for x, y in zip(la, lb):
        if x == y:
            continue
        tx, ty = x.split(), y.split()
        if len(tx) != len(ty):
            return False
        for u, v in zip(tx, ty):
            if u == v:
                continue
            try:
                if abs(float(u) - float(v)) > 1e-6:
                    return False
            except ValueError:
                return False
    return True

def norm(x):
    if isinstance(x, tuple):
        x = list(x)
    if isinstance(x, list):
        return [norm(y) for y in x]
    return x

def alarm(*_):
    raise TimeoutError

if FUNC is None:
    with open("sol.py", "w") as f:
        f.write(SRC)
    for t in TESTS:
        r = subprocess.run([sys.executable, "-I", "sol.py"], input=t["input"], capture_output=True, text=True, timeout=6)
        if r.returncode != 0 or not same(r.stdout, t["output"]):
            sys.exit(1)
else:
    g = {"__name__": "lcb_solution"}
    exec(compile(PRELUDE + SRC, "sol.py", "exec"), g)
    fn = getattr(g["Solution"](), FUNC)
    signal.signal(signal.SIGALRM, alarm)
    for t in TESTS:
        args = [json.loads(l) for l in t["input"].split("\n") if l.strip()]
        signal.alarm(6)
        res = fn(*args)
        signal.alarm(0)
        if norm(res) != norm(json.loads(t["output"])):
            sys.exit(1)
sys.exit(0)
'''


def prompt(r) -> str:
    if r["starter_code"]:
        return (f"### Question:\n{r['content'].strip()}\n\n### Answer (Python 3, complete the starter code):\n"
                f"```python\n{r['starter_code'].rstrip()}\n")
    return (f"### Question:\n{r['content'].strip()}\n\n### Answer (Python 3 program that reads from standard input and "
            f"writes to standard output):\n```python\n")


def program(r, completion: str) -> str:
    src = (r["starter_code"].rstrip() + "\n" + completion) if r["starter_code"] else completion
    func = r["func_name"] if r["starter_code"] else None
    return _HARNESS % dict(src=repr(json.dumps(src)), tests=repr(json.dumps(r["tests"])), func=func, prelude=PRELUDE)


def timeout_s(r) -> float:
    return min(180.0, 8.0 + 6.5 * len(r["tests"]))
