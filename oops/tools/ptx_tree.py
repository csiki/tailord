"""fp32 reduction-tree extractor for compiled PTX (docs/research/12_formalizing_ptx.md §5.5).

Question it answers: do two kernel variants sum the same fp32 terms in the same order (=> bit-identical results for
ALL inputs, not just the random ones a test samples)? Replaces reading TTGIR by hand (moe_v2 `_gate_tree_axes`,
`TREE16`, fused-norm emulation).

Method: a lockstep SIMT interpreter over the backward slice of one output register (plus the st.shared stores that
feed its ld.shared), run for every thread of one CTA:
  * integer / address / predicate arithmetic is evaluated concretely (tid, ctaid, params given or defaulted);
  * fp `add` / `sub` build expression trees; `shfl.sync` and shared memory move trees between threads;
  * every other value-producing op (ex2, mul, selp on data, cvt, inline asm, ...) becomes a LEAF identified by the
    global-memory element(s) CLOSEST to it in the thread's own dataflow (cross-thread transfers drop provenance;
    e.g. p_e = where(sel_e, exp(lg_e - max_j lg_j), 0) is labelled lg_e: the max's in-thread inputs are farther);
  * x + 0 is folded (exact in IEEE for x != -0), so masked-out / padded terms drop out as they do in hardware.
Canonical form: `+` children sorted (IEEE add is commutative, not associative), so two variants are bitwise-
equivalent reductions iff their canonical strings are equal. Leaves print as `PARAM[elem]` (byte offset / elem
size of the load).

Limits: the slice must be loop-free (single definition per register: Triton's static_range / reductions are
unrolled); data-dependent branches are ignored (the slice is executed as straight-line predicated code), so pick an
output inside the region whose control flow you care about. Fine for tl.sum / gl.sum / shuffle trees.

Usage (see `demo()` / `python -m oops.tools.ptx_tree`):
    k = parse(compiled.ptx, compiled.params, compiled.ptr_params)
    ins = find(k, "max.f32", const="0f1E3CE508")[0]      # tl.maximum(den, 1e-20): its first operand is den
    t = extract(k, ins.uses[0], args=dict(B=1, E=256))
    t.canonical(tid=0); t.uniform()
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ptx import Ins, Kernel, parse

# --------------------------------------------------------------------------------------------- symbolic values


@dataclass(frozen=True)
class Leaf:
    label: frozenset  # {(param, byte offset, elem bytes)}
    op: str = ""

    def canon(self) -> str:
        if not self.label:
            return f"?{self.op}"
        return "{" + ",".join(f"{p}[{o // max(w, 1)}]" for p, o, w in sorted(self.label)) + "}"


@dataclass(frozen=True)
class Add:
    a: object
    b: object

    def canon(self) -> str:
        x, y = sorted((_canon(self.a), _canon(self.b)))
        return f"({x}+{y})"


@dataclass(frozen=True)
class Neg:
    a: object

    def canon(self) -> str:
        return f"-{_canon(self.a)}"


def _canon(v) -> str:
    if isinstance(v, int):
        return f"0x{v & 0xFFFFFFFF:x}"
    return v.canon()


class Sym:
    """A non-concrete value: expression tree + in-thread memory provenance {(param, offset, bytes): dataflow
    distance} (shortest path from the load; cross-thread transfers drop it)."""
    __slots__ = ("expr", "taint")

    def __init__(self, expr, taint=None):
        self.expr, self.taint = expr, dict(taint or {})


def _taint(v) -> dict:
    return v.taint if isinstance(v, Sym) else {}


def _merge(*vals) -> dict:
    """Provenance of an op's result: every source load, at its shortest distance + 1."""
    out: dict = {}
    for v in vals:
        for key, dist in _taint(v).items():
            if key not in out or dist + 1 < out[key]:
                out[key] = dist + 1
    return out


def _label(prov: dict) -> frozenset:
    """Leaf identity: the load(s) closest to the value (p_e = f(lg_e, max_j lg_j) -> lg_e: the max is farther)."""
    if not prov:
        return frozenset()
    m = min(prov.values())
    return frozenset(key for key, d in prov.items() if d == m)


def _is_zero_f32(v):
    return isinstance(v, int) and (v & 0x7FFFFFFF) == 0


# --------------------------------------------------------------------------------------------- slicing


def find(k: Kernel, op_prefix: str, const: str | None = None, loc: str | None = None) -> list[Ins]:
    """Instructions whose opcode starts with op_prefix (optionally with an immediate operand `const`, e.g. a PTX
    float literal "0f1E3CE508", and/or a source location substring like "moe_v2.py:238")."""
    out = []
    for i in k.ins:
        if not i.op.startswith(op_prefix):
            continue
        if const is not None and const not in i.ops:
            continue
        if loc is not None and loc not in i.loc:
            continue
        out.append(i)
    return out


def backward_slice(k: Kernel, reg: str, upto: int) -> list[Ins]:
    """Instructions (program order) computing `reg`, incl. predicates and the st.shared stores (between the two
    barriers before an ld.shared) whose values an ld.shared of the slice may read."""
    need, seen, out = [reg], set(), {}
    bars = [i.idx for i in k.ins if i.base in ("bar", "barrier")]
    while need:
        r = need.pop()
        if r in seen:
            continue
        seen.add(r)
        ds = [d for d in k.defs.get(r, []) if d.idx <= upto]
        for d in ds:
            if d.idx in out:
                continue
            out[d.idx] = d
            need += d.uses
            if d.base == "ld" and "shared" in d.quals:
                before = [b for b in bars if b < d.idx]
                lo = before[-2] if len(before) >= 2 else -1
                for s in k.ins[lo + 1:d.idx]:
                    if s.base == "st" and "shared" in s.quals and s.idx not in out:
                        out[s.idx] = s
                        need += s.uses
    sl = [out[i] for i in sorted(out)]
    for i in sl:  # straight-line check: no use may precede a later definition of the same register
        for u in i.uses:
            if any(d.idx > i.idx and d.idx in out for d in k.defs.get(u, [])):
                raise ValueError(f"loop-carried register {u} at {i!r}: the slice is not straight-line")
    return sl


# --------------------------------------------------------------------------------------------- interpreter

def _width(op: str) -> int:
    m = re.search(r"\.[bsuf](8|16|32|64)\b", op)
    return int(m.group(1)) if m else 32


def _signed(op: str) -> bool:
    return bool(re.search(r"\.s(8|16|32|64)\b", op))


def _mask(v: int, w: int) -> int:
    return v & ((1 << w) - 1)


def _sx(v: int, w: int) -> int:
    v = _mask(v, w)
    return v - (1 << w) if v >> (w - 1) else v


def _imm(s: str):
    s = s.strip()
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", s):
        return int(s[2:], 16)
    if re.fullmatch(r"0[dD][0-9a-fA-F]{16}", s):
        return int(s[2:], 16)
    if re.fullmatch(r"-?0[xX][0-9a-fA-F]+", s):
        return int(s, 16)
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return None


class Tree:
    def __init__(self, k: Kernel, reg: str, vals: list):
        self.k, self.reg, self.vals = k, reg, vals

    def canonical(self, tid: int = 0) -> str:
        return _canon(self.value(tid))

    def value(self, tid: int = 0):
        v = self.vals[tid]
        return v.expr if isinstance(v, Sym) else v

    def uniform(self) -> bool:
        """All threads hold the same tree (butterfly reductions broadcast the result)."""
        c0 = self.canonical(0)
        return all(self.canonical(t) == c0 for t in range(len(self.vals)))

    def leaves(self, tid: int = 0) -> list[str]:
        out = []

        def walk(v):
            if isinstance(v, Add):
                walk(v.a)
                walk(v.b)
            elif isinstance(v, Neg):
                walk(v.a)
            else:
                out.append(_canon(v))
        walk(self.value(tid))
        return out

    def depth(self, tid: int = 0) -> int:
        def d(v):
            return 1 + max(d(v.a), d(v.b)) if isinstance(v, Add) else 0
        return d(self.value(tid))


def extract(k: Kernel, reg: str, args: dict | None = None, ctaid: int = 0, nthreads: int | None = None,
            at: int | None = None) -> Tree:
    """Run the backward slice of `reg` for every thread of CTA `ctaid`; returns the per-thread trees.
    args: values of scalar params (by Python name; default 1); pointer params get distinct symbolic bases."""
    args = dict(args or {})
    if nthreads is None:
        m = re.search(r"\.(?:reqntid|maxntid)\s+(\d+)", k.ptx_text) if hasattr(k, "ptx_text") else None
        nthreads = int(m.group(1)) if m else 128
    upto = at if at is not None else max(d.idx for d in k.defs[reg])
    sl = backward_slice(k, reg, upto)
    T = nthreads
    regs = [dict() for _ in range(T)]
    smem: dict = {}
    base_of = {}
    for i, name in enumerate(k.params):
        if k.ptr_params is None or name in k.ptr_params:
            base_of[(i + 1) << 40] = name

    def ptr_name(addr):
        b = addr & ~((1 << 40) - 1)
        return base_of.get(b), addr - b

    def param_val(pname):
        m = re.search(r"_param_(\d+)$", pname)
        i = int(m.group(1))
        name = k.params[i] if i < len(k.params) else f"_extra{i}"
        if k.ptr_params is None or name in k.ptr_params or name.startswith("_extra"):
            return (i + 1) << 40
        return int(args.get(name, 1))

    def get(t, s):
        s = s.strip()
        neg = s.startswith("!")
        s = s.lstrip("!")
        if s.startswith("%tid.x"):
            v = t
        elif s.startswith("%tid."):
            v = 0
        elif s.startswith("%ntid.x"):
            v = T
        elif s.startswith("%ctaid.x"):
            v = ctaid
        elif s.startswith(("%ctaid.", "%nctaid", "%ntid")):
            v = 0 if "ctaid" in s and "nctaid" not in s else 1
        elif s.startswith("%laneid"):
            v = t % 32
        elif s.startswith("%warpid"):
            v = t // 32
        elif s.startswith("%"):
            v = regs[t].get(s, Sym(Leaf(frozenset(), "undef")))
        else:
            v = _imm(s)
            if v is None:
                if s in ("global_smem",) or s in k.globals_:
                    v = hash(s) & 0xFFFF0000
                else:
                    v = Sym(Leaf(frozenset(), s))
        if neg:
            v = (not v) if isinstance(v, (bool, int)) else v
        return v

    def addr_of(t, op):
        inner = op.strip()[1:-1]
        parts = [p.strip() for p in inner.split("+")]
        a = get(t, parts[0]) if parts[0].startswith("%") else (_imm(parts[0]) if _imm(parts[0]) is not None
                                                                  else hash(parts[0]) & 0xFFFF0000)
        for p in parts[1:]:
            a = a + int(_imm(p)) if isinstance(a, int) else a
        return a

    def vec(s):
        s = s.strip()
        if s.startswith("{"):
            return [x.strip() for x in s[1:-1].split(",")]
        return [s]

    for ins in sl:
        new = []  # (t, reg, value) writes applied after all threads read (lockstep)
        for t in range(T):
            if ins.pred:
                p = get(t, ins.pred)
                if isinstance(p, Sym):  # data-dependent predicate: merge provenance into the outputs
                    for d in ins.defs:
                        pr = _merge(p, regs[t].get(d))
                        new.append((t, d, Sym(Leaf(_label(pr), ins.base), pr)))
                    continue
                if not p:
                    continue
            new += _step(ins, t, get, addr_of, vec, ptr_name, param_val, smem, regs, T)
        for t, d, v in new:
            if d == "__smem__":
                smem[v[0]] = v[1]
            else:
                regs[t][d] = v
    return Tree(k, reg, [regs[t].get(reg) for t in range(T)])


def _step(ins: Ins, t, get, addr_of, vec, ptr_name, param_val, smem, regs, T):
    op, o, b = ins.op, ins.ops, ins.base
    w = _width(op)
    out = []

    def put(d, v):
        out.append((t, d, v))

    def srcs():
        return [get(t, x) for x in o[1:]]

    if b == "ld" and "param" in ins.quals:
        put(o[0], param_val(o[1].strip("[] ").split("+")[0].strip()))
        return out
    if b == "ld" and "shared" in ins.quals:
        a = addr_of(t, o[1])
        for j, d in enumerate(vec(o[0])):
            v = smem.get((a + j * (w // 8), w)) if isinstance(a, int) else None
            if v is None:
                v = Sym(Leaf(frozenset(), "smem?"))
            elif isinstance(v, Sym):
                v = Sym(v.expr)  # cross-thread: provenance dropped
            put(d, v)
        return out
    if b == "st" and "shared" in ins.quals:
        a = addr_of(t, o[0])
        for j, s in enumerate(vec(o[1])):
            if isinstance(a, int):
                out.append((t, "__smem__", ((a + j * (w // 8), w), get(t, s))))
        return out
    if b == "ld" or b == "cp":  # global (any cache operator)
        a = addr_of(t, o[1]) if b == "ld" else None
        for j, d in enumerate(vec(o[0])):
            if isinstance(a, int):
                pn, off = ptr_name(a + j * (w // 8))
                pr = {(pn or "?", off, w // 8): 0}
            else:
                pr = _merge(a)
            put(d, Sym(Leaf(_label(pr), "ld"), pr))
        return out
    if b == "shfl":
        mode = next(m for m in ("bfly", "idx", "up", "down") if m in ins.quals)
        dests = [x for x in re.split(r"\|", o[0])]
        lane, base = t % 32, t - t % 32
        x = get(t, o[2])
        if not isinstance(x, int):
            raise ValueError(f"non-concrete shuffle operand at {ins!r}")
        src = {"bfly": lane ^ x, "idx": x, "up": lane - x, "down": lane + x}[mode]
        ok = 0 <= src < 32
        v = regs[base + src].get(o[1].strip()) if ok and base + src < T else None
        if v is None or not ok:
            v = get(t, o[1])
        elif isinstance(v, Sym):
            v = Sym(v.expr)
        put(dests[0].strip(), v)
        if len(dests) > 1:
            put(dests[1].strip(), ok)
        return out
    if not ins.defs:
        return out
    d = o[0]
    if b == "setp":
        cmp = op.split(".")[1]
        dests = [x.strip() for x in d.split("|")]
        a, c = srcs()[:2]
        if isinstance(a, int) and isinstance(c, int):
            if ".f32" in op:
                import struct
                fa = struct.unpack("f", struct.pack("I", a & 0xFFFFFFFF))[0]
                fc = struct.unpack("f", struct.pack("I", c & 0xFFFFFFFF))[0]
                a, c = fa, fc
            elif _signed(op):
                a, c = _sx(a, w), _sx(c, w)
            else:
                a, c = _mask(a, w), _mask(c, w)
            r = {"eq": a == c, "ne": a != c, "lt": a < c, "le": a <= c, "gt": a > c, "ge": a >= c,
                 "lo": a < c, "ls": a <= c, "hi": a > c, "hs": a >= c}.get(cmp.rstrip("u"))
            if r is None:
                r = Sym(Leaf(frozenset(), "setp"))
            for x in dests:
                put(x, r if not x.startswith("!") else not r)
        else:
            pr = _merge(a, c)
            for x in dests:
                put(x, Sym(Leaf(_label(pr), "setp"), pr))
        return out
    s = srcs()
    conc = all(isinstance(x, (int, bool)) for x in s)
    if b in ("add", "sub") and (".f32" in op or ".ftz" in op) and ".f32" in op:
        a, c = s[0], s[1]
        if b == "sub":
            c = Neg(c.expr) if isinstance(c, Sym) else (c ^ 0x80000000 if isinstance(c, int) else c)
            c = Sym(c, _taint(s[1])) if isinstance(c, Neg) else c  # (negation: same provenance)
        if _is_zero_f32(c):
            put(d, a)
        elif _is_zero_f32(a):
            put(d, c)
        else:
            ea = a.expr if isinstance(a, Sym) else a
            ec = c.expr if isinstance(c, Sym) else c
            put(d, Sym(Add(ea, ec), _merge(a, c)))
        return out
    if b == "mov":
        if d.strip().startswith("{"):  # unpack: mov.b32 {%rs1, %rs2}, %r1 (halves keep their element provenance)
            parts = vec(d)
            n = len(parts)
            x = s[0]
            for j, pd in enumerate(parts):
                if isinstance(x, int):
                    put(pd, (x >> (j * w // n)) & ((1 << (w // n)) - 1))
                elif isinstance(x, Sym) and len(x.taint) == 1:
                    ((pn, off, ew), dist), = x.taint.items()
                    pr = {(pn, off + j * ew // n, ew // n): dist}
                    put(pd, Sym(Leaf(_label(pr), "ld"), pr))
                else:
                    put(pd, x)
            return out
        if o[1].strip().startswith("{"):  # pack
            parts = [get(t, x) for x in vec(o[1])]
            pr = _merge(*parts)
            put(d, Sym(Leaf(_label(pr), "pack"), pr))
            return out
        put(d, s[0])
        return out
    if b == "redux":  # warp-wide reduction: cross-thread, provenance dropped
        put(d, Sym(Leaf(frozenset(), "redux")))
        return out
    if b == "selp" and isinstance(s[2], (bool, int)):
        put(d, s[0] if s[2] else s[1])
        return out
    if conc and "f32" not in op and "f16" not in op and "f64" not in op:
        v = _int_op(ins, s, w)
        if v is not None:
            put(d, v)
            return out
    if b == "cvta" or (b == "cvt" and conc and "f" not in op.split(".", 2)[-1]):
        put(d, s[0])
        return out
    pr = _merge(*s)
    for x in ins.defs:
        put(x, Sym(Leaf(_label(pr), b), pr))
    return out


def _int_op(ins, s, w):
    b, op = ins.base, ins.op
    if ".pred" in op:
        p = [bool(x) for x in s]
        return {"and": lambda: p[0] and p[1], "or": lambda: p[0] or p[1], "xor": lambda: p[0] != p[1],
                "not": lambda: not p[0]}.get(b, lambda: None)()
    s = [int(x) for x in s]
    if b == "add":
        return _mask(s[0] + s[1], w)
    if b == "sub":
        return _mask(s[0] - s[1], w)
    if b == "mul":
        if "wide" in ins.quals:
            return _mask((_sx(s[0], w) if _signed(op) else s[0]) * (_sx(s[1], w) if _signed(op) else s[1]), 2 * w)
        if "hi" in ins.quals:
            return _mask((s[0] * s[1]) >> w, w)
        return _mask(s[0] * s[1], w)
    if b == "mad":
        if "wide" in ins.quals:
            a0 = _sx(s[0], w) if _signed(op) else _mask(s[0], w)
            a1 = _sx(s[1], w) if _signed(op) else _mask(s[1], w)
            return _mask(a0 * a1 + s[2], 2 * w)
        return _mask(s[0] * s[1] + s[2], w)
    if b == "shl":
        return _mask(s[0] << s[1], w)
    if b == "shr":
        return _mask((_sx(s[0], w) if _signed(op) else _mask(s[0], w)) >> s[1], w)
    if b == "and":
        return _mask(s[0] & s[1], w) if not isinstance(s[0], bool) else (s[0] and s[1])
    if b == "or":
        return _mask(s[0] | s[1], w)
    if b == "xor":
        return _mask(s[0] ^ s[1], w)
    if b == "not":
        return _mask(~s[0], w)
    if b == "neg":
        return _mask(-s[0], w)
    if b in ("min", "max"):
        a, c = (_sx(s[0], w), _sx(s[1], w)) if _signed(op) else (s[0], s[1])
        return _mask(min(a, c) if b == "min" else max(a, c), w)
    if b in ("div", "rem") and s[1]:
        a, c = (_sx(s[0], w), _sx(s[1], w)) if _signed(op) else (s[0], s[1])
        q = int(a / c) if b == "div" else a - int(a / c) * c
        return _mask(q, w)
    if b == "cvt":
        dst, src = op.split(".")[-2:]
        sw = _width("." + src)
        v = _sx(s[0], sw) if src.startswith("s") else _mask(s[0], sw)
        return _mask(v, _width("." + dst))
    if b == "selp":
        return s[0] if s[2] else s[1]
    if b == "bfe":
        pos, ln = s[1], s[2]
        v = (_mask(s[0], w) >> pos) & ((1 << ln) - 1) if ln else 0
        if _signed(op) and ln and v >> (ln - 1):
            v -= 1 << ln
        return _mask(v, w)
    return None


def parse_compiled(c) -> Kernel:
    k = parse(c.ptx, c.params, c.ptr_params)
    k.ptx_text = c.ptx
    return k


# --------------------------------------------------------------------------------------------- demo


def demo(Ts=(1, 2, 4), verbose: bool = True) -> dict:
    """moe_v2's in-kernel gate softmax denominator (moe_route_kernel: 1-4 warps, `_gate_tree_axes` reshape-sum
    tree) vs topk_union_kernel's tl.sum (4 warps): the same fp32 tree for every token row? Control: moe_route_kernel
    with a plain gl.sum (GAX = ()) must differ. CPU only (compile-only capture)."""
    import torch
    import triton

    import oops.kernels.moe_v2 as mv
    from oops.kernels.moe_gemv import topk_union_kernel
    from oops.kernels.quant import QWeight
    from .ptx import capture_compiles

    E, D, K = 256, 2048, 8
    wr = QWeight("fp16", E + 1, D, torch.empty(E + 1, D, dtype=torch.float16))
    res = {}
    for T in Ts:
        S = 1 + min(T * K, E)
        BB = triton.next_power_of_2(T)

        def route():
            mv.moe_route(torch.zeros(T, D, dtype=torch.float16), wr, torch.zeros(T, E + 1, dtype=torch.float16),
                         torch.zeros(S, dtype=torch.int32), torch.zeros(S, BB), mv.MoEV2Buffers(E, D, T, "cpu", k=K),
                         k=K)

        with capture_compiles() as got:
            lg = torch.zeros(T, E + 1, dtype=torch.float16)
            topk_union_kernel[(1,)](lg, lg.stride(0), torch.zeros(S, dtype=torch.int32), torch.zeros(S, BB), T, E, E,
                                    S, BB=BB, EP=256, TOPK=K, SG=True, num_warps=4)
            route()
            saved = mv._gate_tree_axes
            mv._gate_tree_axes = lambda E, BB: ()  # control: plain gl.sum in moe_route_kernel's layout
            try:
                route()
            finally:
                mv._gate_tree_axes = saved
        trees = {}
        for c, tag in zip(got, ("topk_union_kernel", "moe_route_kernel[GAX]", "moe_route_kernel[plain]")):
            k = parse_compiled(c)
            mx = find(k, "max.f32", const="0f1E3CE508")  # tl.maximum(den, 1e-20): one per row a thread holds
            assert mx, f"{tag}: no max(den, 1e-20)"
            rows = set()
            for m in mx:
                den = next(u for u in m.uses if u.startswith("%"))
                tr = extract(k, den, args=dict(B=T, E=E, S_MAX=S, SHARED_ID=E, stride_l=E + 1))
                for t in range(len(tr.vals)):
                    leaves = tr.leaves(t)
                    if t == 0:  # every leaf one distinct logit of one row
                        assert len(set(leaves)) == len(leaves) == E and all(x.count("LOGITS[") == 1 for x in leaves)
                    rows.add(tr.canonical(t))
            trees[tag] = rows
            if verbose:
                print(f"T={T} {tag:26s} threads={len(tr.vals):3d} den registers={len(mx)} distinct trees={len(rows)}"
                      f" depth={tr.depth()}")
        a, b, c = trees.values()
        res[T] = dict(gax_equal=a == b, plain_equal=a == c, rows=len(a))
        if verbose:
            print(f"T={T}: GAX tree == topk_union_kernel tree: {a == b};  plain gl.sum == topk_union_kernel: {a == c}"
                  " (control, expected False)")
    return res


if __name__ == "__main__":
    demo()
