"""Op registry: every layer op of the reference model is called through here.

An implementation is registered under (op name, dtype, impl name). dtype=None means "any dtype". The
model calls `ops.<op>(...)` / `call(op, ...)`; dispatch picks the *active* impl for that op (default "ref")
and the dtype of the first tensor argument, falling back to the dtype-agnostic registration.

    from oops.model import registry as R

    @R.register("rmsnorm", impl="triton", dtype=torch.bfloat16)
    def rmsnorm_triton(x, w, eps, offset): ...

    R.select("rmsnorm", "triton")            # globally
    with R.use(rmsnorm="triton", linear="w4a16"):   # scoped
        model(...)

Op signatures (all tensors on the same device; see oops/model/ref_ops.py for the reference semantics):
    linear(x[..., K], w[N, K]) -> [..., N]
    rmsnorm(x, w, eps, offset) -> x * rsqrt(mean(x^2)+eps) * (offset + w)
    rmsnorm_gated(x, z, w, eps) -> rmsnorm(x) * w * silu(z)
    rope(q, k, cos, sin) -> (q, k)               partial rotary on the first cos.shape[-1] dims
    swiglu(x, w_gate, w_up, w_down) -> down(silu(gate x) * up x)
    attn_prefill / attn_decode(q[B,T,H,D], k_cache[B,Hkv,S,D], v_cache, start[B], scale) -> [B,T,H,D]
    conv_prefill / conv_decode(x[B,T,C], conv_state[B,C,K-1] (updated in place), w[C,K]) -> silu(conv)[B,T,C]
    gdn_prefill / gdn_decode(q[B,T,Hk,Dk], k, v[B,T,Hv,Dv], g[B,T,Hv], beta[B,T,Hv], state[B,Hv,Dk,Dv] fp32
                             (updated in place)) -> o[B,T,Hv,Dv]
    lm_head(x[..., d], w[V, d]) -> fp32 logits
"""
from __future__ import annotations

import contextlib
from collections import defaultdict
from typing import Callable

import torch

_IMPLS: dict[str, dict[tuple[str, torch.dtype | None], Callable]] = defaultdict(dict)
_ACTIVE: dict[str, str] = {}


def register(op: str, impl: str = "ref", dtype: torch.dtype | None = None):
    """Decorator: register `fn` as implementation `impl` of `op` for `dtype` (None = any)."""
    def deco(fn: Callable) -> Callable:
        _IMPLS[op][(impl, dtype)] = fn
        return fn
    return deco


def select(op: str, impl: str = "ref"):
    if not any(k[0] == impl for k in _IMPLS[op]):
        raise KeyError(f"no impl {impl!r} registered for op {op!r}; have {available(op)}")
    _ACTIVE[op] = impl


@contextlib.contextmanager
def use(**op_to_impl: str):
    old = dict(_ACTIVE)
    try:
        for op, impl in op_to_impl.items():
            select(op, impl)
        yield
    finally:
        _ACTIVE.clear()
        _ACTIVE.update(old)


def available(op: str | None = None):
    if op is None:
        return {o: sorted({f"{i}:{str(d).replace('torch.', '') if d else '*'}" for i, d in v}) for o, v in
                _IMPLS.items()}
    return sorted({i for i, _ in _IMPLS[op]})


def active(op: str) -> str:
    return _ACTIVE.get(op, "ref")


def lookup(op: str, dtype: torch.dtype | None) -> Callable:
    table, impl = _IMPLS[op], active(op)
    fn = table.get((impl, dtype)) or table.get((impl, None))
    if fn is None and impl != "ref":  # active impl does not cover this dtype -> reference
        fn = table.get(("ref", dtype)) or table.get(("ref", None))
    if fn is None:
        raise KeyError(f"op {op!r}: no impl for dtype {dtype} (active={impl!r}, have {available(op)})")
    return fn


def call(op: str, *args, **kw):
    dt = next((a.dtype for a in args if isinstance(a, torch.Tensor)), None)
    return lookup(op, dt)(*args, **kw)


class _Ops:
    """`ops.rmsnorm(x, ...)` == `call("rmsnorm", x, ...)`."""

    def __getattr__(self, op: str):
        return lambda *a, **k: call(op, *a, **k)


ops = _Ops()
