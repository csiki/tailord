"""Tiny safe evaluator for catalog formulas (python expression syntax over named hyperparams)."""
from __future__ import annotations

import ast
import math

_FUNCS = {"min": min, "max": max, "ceil": math.ceil, "floor": math.floor, "log2": math.log2,
          "sqrt": math.sqrt, "int": int, "abs": abs}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Pow: lambda a, b: a ** b,
        ast.Mod: lambda a, b: a % b}
_CMP = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


class FormulaError(ValueError):
    pass


def parse(expr: str) -> ast.Expression:
    try:
        tree = ast.parse(str(expr).strip(), mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"cannot parse {expr!r}: {e}") from None
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.BoolOp,
                               ast.Call, ast.Name, ast.Constant, ast.Load, ast.operator, ast.unaryop,
                               ast.cmpop, ast.boolop))
        if not ok:
            raise FormulaError(f"disallowed syntax {type(node).__name__} in {expr!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise FormulaError(f"disallowed call in {expr!r}")
        if isinstance(node, ast.BinOp) and type(node.op) not in _BIN:
            raise FormulaError(f"disallowed operator {type(node.op).__name__} in {expr!r}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise FormulaError(f"non-numeric constant in {expr!r}")
    return tree


def names(expr: str) -> set[str]:
    """Free symbols of an expression (function names excluded)."""
    tree = parse(expr)
    calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - calls


def evaluate(expr, env: dict) -> float:
    if isinstance(expr, (int, float)):
        return expr
    return _ev(parse(expr).body, env, expr)


def _ev(n, env, src):
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.Name):
        if n.id not in env:
            raise FormulaError(f"unbound symbol {n.id!r} in {src!r}")
        return env[n.id]
    if isinstance(n, ast.BinOp):
        return _BIN[type(n.op)](_ev(n.left, env, src), _ev(n.right, env, src))
    if isinstance(n, ast.UnaryOp):
        v = _ev(n.operand, env, src)
        return -v if isinstance(n.op, ast.USub) else (not v if isinstance(n.op, ast.Not) else v)
    if isinstance(n, ast.Compare):
        left = _ev(n.left, env, src)
        for op, c in zip(n.ops, n.comparators):
            right = _ev(c, env, src)
            if not _CMP[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(n, ast.IfExp):
        return _ev(n.body, env, src) if _ev(n.test, env, src) else _ev(n.orelse, env, src)
    if isinstance(n, ast.BoolOp):
        vals = [_ev(v, env, src) for v in n.values]
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.Call):
        return _FUNCS[n.func.id](*[_ev(a, env, src) for a in n.args])
    raise FormulaError(f"cannot evaluate {ast.dump(n)}")
