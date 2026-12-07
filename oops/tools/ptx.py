"""PTX tooling for the hand-synchronized Triton/Gluon kernels (docs/research/12_formalizing_ptx.md §5).

* `capture_compiles()`: CPU-only compile capture. Inside the context, every @triton.jit / @gluon.jit launch made by
  the normal Python wrappers (called with CPU tensors) is compiled for sm_86 and NOT launched; no CUDA context is
  created (a fake Triton driver supplies target / device / stream). Yields the list of compiled kernels.
* `parse(ptx)`: the `.entry` body as instructions + basic blocks + CFG + def-use (register-name agnostic: every
  check below works on dataflow / control flow, never on the textual register numbers).
* `lint(kernel)`: the inter-CTA synchronization checklist (see `RULES`). Used by tests/test_sync_lint.py.
* oops.tools.ptx_tree builds fp32 reduction trees on top of `parse`.
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------- compile capture


class _FakeDriver:
    """Just enough of a Triton driver for JITFunction.run(warmup=True): target, device 0, null stream."""

    def __init__(self, arch: int):
        from triton.backends.compiler import GPUTarget
        self.target = GPUTarget("cuda", arch, 32)

    def get_current_target(self):
        return self.target

    def get_current_device(self):
        return 0

    def get_current_stream(self, device=None):
        return 0

    def __getattr__(self, name):  # anything else would need a GPU
        raise AttributeError(f"capture_compiles: Triton asked the fake driver for {name!r}")


class _Stub:
    """What a captured launch returns: kernel-object attributes the wrappers read after a launch."""
    n_regs = 0
    n_spills = 0

    def __init__(self, k):
        self.asm, self.metadata, self.name, self.src = k.asm, k.metadata, k.name, k.src


@dataclass
class Compiled:
    name: str
    ptx: str
    params: list  # PTX param index -> Python argument name (non-constexpr signature order; extras: "_scratch<i>")
    constexprs: dict
    ptr_params: set = field(default_factory=set)  # names of pointer-typed params


@contextlib.contextmanager
def capture_compiles(arch: int = 86):
    """Compile (never launch) every Triton/Gluon kernel launched inside the block, for sm_<arch>, without a GPU."""
    from triton.runtime import jit
    from triton.runtime.driver import driver
    out: list[Compiled] = []
    prev_active = driver._active
    orig_run = jit.JITFunction.run

    def run(self, *args, grid, warmup, **kwargs):
        k = orig_run(self, *args, grid=grid, warmup=True, **kwargs)
        if hasattr(k, "result"):
            k = k.result()
        sig = k.src.signature
        params = [n for n, t in sig.items() if t != "constexpr"]
        names = list(sig)
        cx = {names[key[0]]: v for key, v in (getattr(k.src, "constants", None) or {}).items()
              if isinstance(key, tuple) and len(key) == 1 and key[0] < len(names)}
        out.append(Compiled(k.name, k.asm["ptx"], params, cx, {n for n in params if str(sig[n]).startswith("*")}))
        return _Stub(k)

    driver.set_active(_FakeDriver(arch))
    jit.JITFunction.run = run
    try:
        yield out
    finally:
        jit.JITFunction.run = orig_run
        driver._active = prev_active


# --------------------------------------------------------------------------------------------- parser

_REG = re.compile(r"%[A-Za-z_][\w.]*")
_LABEL = re.compile(r"^\s*(\$?[A-Za-z_$][\w$]*)\s*:\s*(.*)$")
_NO_DEST = ("st", "red", "bar", "barrier", "bra", "ret", "exit", "fence", "membar", "prefetch", "prefetchu",
            "nanosleep", "cp", "trap", "brkpt", "call")
_SPECIAL = ("%tid", "%ntid", "%ctaid", "%nctaid", "%laneid", "%warpid", "%smid", "%clock", "%globaltimer",
            "%lanemask", "%nsmid", "%gridid", "%dynamic_smem_size", "%envreg")


@dataclass
class Ins:
    idx: int
    pred: str | None  # "%p3" / "!%p3" / None
    op: str  # full dotted opcode, e.g. "atom.global.gpu.acq_rel.add.u32"
    ops: list  # raw operand strings
    defs: list = field(default_factory=list)
    uses: list = field(default_factory=list)
    text: str = ""
    block: int = -1
    loc: str = ""  # "file.py:line" from the preceding .loc

    @property
    def base(self) -> str:
        return self.op.split(".")[0]

    @property
    def quals(self) -> set:
        return set(self.op.split(".")[1:])

    def __repr__(self):
        return (f"[{self.idx}] {'@' + self.pred + ' ' if self.pred else ''}{self.op} {', '.join(self.ops)}"
                + (f"  ({self.loc})" if self.loc else ""))


@dataclass
class Block:
    idx: int
    label: str | None
    ins: list
    succ: list = field(default_factory=list)
    pred: list = field(default_factory=list)


@dataclass
class Kernel:
    name: str
    ins: list
    blocks: list
    defs: dict  # reg -> [Ins] (PTX from LLVM is not strictly SSA at loop phis: a reg may have several defs)
    uses: dict  # reg -> [Ins]
    params: list  # PTX param index -> name
    labels: dict  # label -> block idx
    globals_: set  # module-level .global/.const symbol names
    ptr_params: set | None = None  # pointer params (None: every param counts as a pointer root)

    def param_name(self, ptx_param: str) -> str:
        m = re.search(r"_param_(\d+)$", ptx_param)
        if not m:
            return ptx_param
        i = int(m.group(1))
        return self.params[i] if i < len(self.params) else f"_extra{i - len(self.params)}"


def _split_operands(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _regs(s: str, local: dict) -> list[str]:
    r = [x for x in _REG.findall(s) if not x.startswith(_SPECIAL)]
    if local:  # inline-asm scoped names (`.reg .pred p;`), renamed per scope instance
        for w in re.findall(r"(?<![%\w$.])([A-Za-z_]\w*)", s):
            if w in local:
                r.append(local[w])
    return r


def parse(ptx: str, params: list | None = None, ptr_params: set | None = None) -> Kernel:
    """Parse the (single) .entry of a PTX module. Inline-asm `{ ... }` scopes are flattened; their `.reg`
    temporaries get unique names."""
    globals_ = set(re.findall(r"^\s*\.(?:global|const)\s+[^;]*?([A-Za-z_$][\w$]*)\s*(?:\[[^\]]*\])*\s*(?:=|;)",
                              ptx, re.M))
    m = re.search(r"\.entry\s+(\w+)", ptx)
    name = m.group(1) if m else "?"
    body = ptx[m.end():] if m else ptx
    body = body[body.index("{", body.index(")")) + 1:]  # after the param list
    end = body.find("\n\t.file")
    body = body[:end] if end > 0 else body
    files = {m.group(1): m.group(2).rsplit("/", 1)[-1] for m in re.finditer(r'\.file\s+(\d+)\s+"([^"]+)"', ptx)}
    stmts: list[tuple[str, str]] = []  # ("label", name) / ("ins", text) / ("open"/"close", "") / ("loc", where)
    for line in body.split("\n"):
        line = line.split("//")[0].strip()
        if line.startswith(".loc"):
            lm = re.match(r"\.loc\s+(\d+)\s+(\d+)", line)
            if lm and lm.group(2) != "0":
                stmts.append(("loc", f"{files.get(lm.group(1), lm.group(1))}:{lm.group(2)}"))
            continue
        if not line or line.startswith((".file", ".pragma")):
            continue
        while line:
            if line.startswith("{"):
                stmts.append(("open", ""))
                line = line[1:].strip()
                continue
            if line.startswith("}"):
                stmts.append(("close", ""))
                line = line[1:].strip()
                continue
            lm = _LABEL.match(line)
            if lm and not line.startswith("@"):
                stmts.append(("label", lm.group(1)))
                line = lm.group(2).strip()
                continue
            j = line.find(";")
            if j < 0:
                stmts.append(("ins", line))
                break
            stmts.append(("ins", line[:j].strip()))
            line = line[j + 1:].strip()
    ins: list[Ins] = []
    scopes: list[dict] = [{}]
    n_scope = 0
    labels_at: dict[int, list[str]] = {}
    loc = ""
    for kind, txt in stmts:
        if kind == "loc":
            loc = txt
            continue
        if kind == "open":
            n_scope += 1
            scopes.append(dict(scopes[-1]))
            scopes[-1]["__id"] = n_scope
            continue
        if kind == "close":
            if len(scopes) > 1:
                scopes.pop()
            continue
        if kind == "label":
            labels_at.setdefault(len(ins), []).append(txt)
            continue
        if not txt:
            continue
        if txt.startswith("."):  # .reg / .shared / .local declarations
            dm = re.match(r"\.reg\s+(?:\.v\d\s+)?\.\w+\s+(.*)$", txt)
            if dm and len(scopes) > 1:
                for nm in _split_operands(dm.group(1)):
                    nm = nm.strip()
                    if nm and not nm.startswith("%"):
                        scopes[-1][nm] = f"%asm{scopes[-1]['__id']}_{nm}"
            continue
        pred = None
        pm = re.match(r"@(!?[%\w.]+)\s+(.*)$", txt)
        if pm:
            pred, txt = pm.group(1), pm.group(2)
        parts = txt.split(None, 1)
        op = parts[0]
        opnds = _split_operands(parts[1]) if len(parts) > 1 else []
        local = {k: v for k, v in scopes[-1].items() if k != "__id"}
        if pred:
            p = pred.lstrip("!")
            pred = ("!" if pred.startswith("!") else "") + (local.get(p, p))
        it = Ins(len(ins), pred, op, opnds, text=txt, loc=loc)
        b = op.split(".")[0]
        if b in _NO_DEST or (b == "atom" and len(opnds) < 3):
            dest_ops, src_ops = [], opnds
        elif b == "shfl" or b == "setp" or b == "vote" or b == "match":
            dest_ops, src_ops = opnds[:1], opnds[1:]
        else:
            dest_ops, src_ops = opnds[:1], opnds[1:]
        for d in dest_ops:
            if d.startswith("["):  # e.g. st-like ops with address first
                src_ops = [d] + src_ops
                continue
            for x in re.split(r"[|,{}\s]+", d):
                x = x.strip()
                if x:
                    rr = _regs(x, local)
                    it.defs += rr
        for s in src_ops:
            it.uses += _regs(s, local)
        if pred:
            it.uses.append(pred.lstrip("!"))
        ins.append(it)
    # basic blocks
    starts = sorted(set([0] + list(labels_at) + [i.idx + 1 for i in ins if i.base in ("bra", "ret", "exit")]))
    starts = [s for s in starts if s < len(ins)]
    blocks: list[Block] = []
    labels: dict[str, int] = {}
    for bi, s in enumerate(starts):
        e = starts[bi + 1] if bi + 1 < len(starts) else len(ins)
        lb = labels_at.get(s, [None])
        blk = Block(bi, lb[0], ins[s:e])
        for lab in labels_at.get(s, []):
            labels[lab] = bi
        for i in blk.ins:
            i.block = bi
        blocks.append(blk)
    for blk in blocks:
        last = blk.ins[-1] if blk.ins else None
        fall = blk.idx + 1 < len(blocks)
        if last is not None and last.base == "bra":
            tgt = labels.get(last.ops[0].strip())
            if tgt is not None:
                blk.succ.append(tgt)
            if last.pred is None:
                fall = False
        if last is not None and last.base in ("ret", "exit") and last.pred is None:
            fall = False
        if fall:
            blk.succ.append(blk.idx + 1)
    for blk in blocks:
        for s in blk.succ:
            blocks[s].pred.append(blk.idx)
    defs: dict = {}
    uses: dict = {}
    for i in ins:
        for d in i.defs:
            defs.setdefault(d, []).append(i)
        for u in i.uses:
            uses.setdefault(u, []).append(i)
    return Kernel(name, ins, blocks, defs, uses, list(params or []), labels, globals_,
                  set(ptr_params) if ptr_params else None)


# --------------------------------------------------------------------------------------------- classification

SEMS = ("relaxed", "acquire", "release", "acq_rel", "sc")
ACQ_FENCES = ("fence.acq_rel.gpu", "fence.sc.gpu", "fence.acq_rel.sys", "fence.sc.sys", "membar.gl", "membar.sys")


def is_global_load(i: Ins) -> bool:
    if i.base == "ld":
        q = i.quals
        return "global" in q or not (q & {"shared", "param", "local", "const"})
    if i.base == "cp":
        return "global" in i.op  # cp.async.*.shared.global
    return i.base in ("tex", "tld4", "ldu")


def is_strong_load(i: Ins) -> bool:
    return i.base == "ld" and bool(i.quals & {"volatile", "relaxed", "acquire"})


def is_l2_load(i: Ins) -> bool:
    """Bypasses L1 (or is a strong access): .cg / .cv / volatile / relaxed / acquire."""
    if i.base == "cp":
        return ".cg." in i.op + "."
    return is_strong_load(i) or bool(i.quals & {"cg", "cv"})


def is_nc_load(i: Ins) -> bool:
    return (i.base == "ld" and "nc" in i.quals) or i.base in ("tex", "tld4", "ldu")


def is_rmw(i: Ins) -> bool:
    return i.base in ("atom", "red")


def sem_of(i: Ins) -> str:
    q = i.quals & set(SEMS)
    return next(iter(q)) if q else ("relaxed" if is_rmw(i) else "")


def rmw_kind(i: Ins) -> str:
    for k in ("exch", "cas", "add", "inc", "dec", "and", "or", "xor", "min", "max"):
        if k in i.quals:
            return k
    return "?"


def is_global_store(i: Ins) -> bool:
    return (i.base == "st" and not (i.quals & {"shared", "local", "param"})) or is_rmw(i)


def is_acq_fence(i: Ins) -> bool:
    return any(i.op.startswith(f) for f in ACQ_FENCES)


def is_bar(i: Ins) -> bool:
    return i.base in ("bar", "barrier") and ("sync" in i.quals or i.op in ("barrier", "bar.sync"))


def addr_reg(i: Ins) -> list[str]:
    for o in i.ops:
        if o.startswith("["):
            return _REG.findall(o)
    return []


def addr_operand(i: Ins) -> str:
    for o in i.ops:
        if o.startswith("["):
            return o
    return ""


# --------------------------------------------------------------------------------------------- dataflow


def roots(k: Kernel, regs, _memo=None) -> set[str]:
    """Pointer provenance of registers: kernel params (by Python name) and module symbols (by PTX name) they are
    computed from. Stops at loads (a loaded value is data, root "<load>"), follows all arithmetic."""
    memo = {} if _memo is None else _memo
    out: set[str] = set()
    stack = list(regs)
    seen = set()
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        for d in k.defs.get(r, []):
            if d.base == "ld" and "param" in d.quals:
                pn = k.param_name(d.ops[1].strip("[] ").split("+")[0].strip())
                if k.ptr_params is None or pn in k.ptr_params:
                    out.add(pn)
                continue
            if d.base in ("ld", "atom", "shfl"):
                out.add("<load>")
                continue
            if d.base == "mov" or d.base == "cvta":
                src = d.ops[1].strip() if len(d.ops) > 1 else ""
                sym = re.match(r"^([A-Za-z_$][\w$]*)", src)
                if sym and sym.group(1) in k.globals_ | {"global_smem"}:
                    out.add(sym.group(1))
            stack += d.uses
    return out


def forward_uses(k: Kernel, reg: str, through=("mov", "cvt")) -> list[Ins]:
    """Instructions using `reg`, looking through plain copies / conversions (whose results are followed)."""
    out, stack, seen = [], [reg], set()
    while stack:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        for u in k.uses.get(r, []):
            if u.base in through and u.defs:
                stack += u.defs
            else:
                out.append(u)
    return out


def depends_on(k: Kernel, reg: str, srcs: set, within: set | None = None, limit: int = 4000) -> bool:
    """Is `reg` (transitively) computed from an instruction in `srcs` (Ins ids), optionally only through
    instructions in the block set `within`?"""
    stack, seen = [reg], set()
    while stack and len(seen) < limit:
        r = stack.pop()
        if r in seen:
            continue
        seen.add(r)
        for d in k.defs.get(r, []):
            if within is not None and d.block not in within:
                continue
            if d.idx in srcs:
                return True
            stack += d.uses
    return False


# --------------------------------------------------------------------------------------------- loops


def dominators(k: Kernel) -> list[set]:
    """dom[b] = blocks dominating b (Cooper-Harvey-Kennedy style iteration over reverse postorder)."""
    n = len(k.blocks)
    order, seen = [], set()

    def dfs(b):  # iterative postorder
        stack = [(b, iter(k.blocks[b].succ))]
        seen.add(b)
        while stack:
            x, it = stack[-1]
            nxt = next((s for s in it if s not in seen), None)
            if nxt is None:
                order.append(x)
                stack.pop()
            else:
                seen.add(nxt)
                stack.append((nxt, iter(k.blocks[nxt].succ)))
    dfs(0)
    rpo = order[::-1]
    pos = {b: i for i, b in enumerate(rpo)}
    idom = {0: 0}

    def meet(a, b):
        while a != b:
            while pos[a] > pos[b]:
                a = idom[a]
            while pos[b] > pos[a]:
                b = idom[b]
        return a
    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            ps = [p for p in k.blocks[b].pred if p in idom]
            if not ps:
                continue
            new = ps[0]
            for p in ps[1:]:
                new = meet(p, new)
            if idom.get(b) != new:
                idom[b] = new
                changed = True
    dom = [set() for _ in range(n)]
    for b in rpo:
        x, d = b, {b}
        while x != idom[x]:
            x = idom[x]
            d.add(x)
        dom[b] = d
    return dom


def back_edges(k: Kernel) -> list[tuple[int, int]]:
    """Edges tail -> head with head dominating tail (natural loops)."""
    if getattr(k, "_dom", None) is None:
        k._dom = dominators(k)
    dom = k._dom
    return [(b.idx, s) for b in k.blocks for s in b.succ if s in dom[b.idx]]


def loop_body(k: Kernel, tail: int, head: int) -> set[int]:
    """Natural loop of the back edge tail -> head."""
    body, stack = {head, tail}, [tail]
    while stack:
        b = stack.pop()
        if b == head:
            continue
        for p in k.blocks[b].pred:
            if p not in body:
                body.add(p)
                stack.append(p)
    return body


def spin_loops(k: Kernel) -> list[dict]:
    """Loops whose exit / continue branch depends on a strong (volatile / relaxed / acquire) global load or an
    atomic made inside the loop: the poll loops of flag waits."""
    out = []
    for tail, head in back_edges(k):
        body = loop_body(k, tail, head)
        polls = {i.idx for b in body for i in k.blocks[b].ins
                 if (is_strong_load(i) and is_global_load(i)) or (i.base == "atom" and i.defs)}
        if not polls:
            continue
        branches = [k.blocks[b].ins[-1] for b in body if k.blocks[b].ins and k.blocks[b].ins[-1].base == "bra"
                    and k.blocks[b].ins[-1].pred and (b == tail or any(x not in body for x in k.blocks[b].succ))]
        ctl = [br for br in branches if depends_on(k, br.pred.lstrip("!"), polls, within=body)]
        if not ctl:
            continue
        exits = sorted({(b, s) for b in body for s in k.blocks[b].succ if s not in body})
        out.append(dict(head=head, tail=tail, body=body, polls=sorted(polls), exits=exits,
                        acquire_poll=all("acquire" in k.ins[p].quals for p in polls if k.ins[p].base == "ld")
                        and any(k.ins[p].base == "ld" for p in polls)))
    # merge loops sharing a header (several back edges)
    merged: dict[int, dict] = {}
    for lp in out:
        m = merged.get(lp["head"])
        if m is None:
            merged[lp["head"]] = lp
        else:
            m["body"] |= lp["body"]
            m["polls"] = sorted(set(m["polls"]) | set(lp["polls"]))
            m["exits"] = sorted({(b, s) for b in m["body"] for s in k.blocks[b].succ if s not in m["body"]})
    return list(merged.values())


# --------------------------------------------------------------------------------------------- the lint

RULES = {
    "R1": "every release / acq_rel arrival RMW (add/inc/...: not exch/cas resets) is preceded in its basic block by "
          "bar.sync, with no global or shared store between the barrier and the RMW",
    "R2": "the result of a predicated (single-thread) RMW reaches other threads only via st.shared followed by "
          "bar.sync (no other direct use of the result register)",
    "R3": "every exit path of a spin loop executes an unpredicated acquire fence (fence.acq_rel/sc.gpu, membar.gl) "
          "before any non-strong global load (incl. .cg and cp.async), unless the poll itself is ld.acquire",
    "R4": "no ld.global.nc / texture load except from whitelisted module constants (libdevice tables)",
    "R5": "after an acquire point (acq_rel arrival, spin exit), loads of buffers written in this launch are "
          ".cg / .cv / volatile / relaxed / acquire (never L1-cached .ca / plain / .nc)",
}
NC_WHITELIST = re.compile(r"^__cudart_")


@dataclass
class Finding:
    rule: str
    ins: Ins | None
    msg: str

    def __str__(self):
        return f"{self.rule}: {self.msg}" + (f"  @ {self.ins!r}" if self.ins is not None else "")


def _block_prefix(k: Kernel, i: Ins) -> list[Ins]:
    blk = k.blocks[i.block]
    return blk.ins[:blk.ins.index(i)]


def written_params(k: Kernel, alias: list | None = None) -> set[str]:
    w = set()
    for i in k.ins:
        if is_global_store(i):
            w |= roots(k, addr_reg(i))
    w.discard("<load>")
    for grp in alias or []:
        if w & set(grp):
            w |= set(grp)
    return w


def acquire_points(k: Kernel, loops: list[dict]) -> list[tuple[int, int]]:
    """(block, position) after which the code is 'post-acquire': acquire / acq_rel RMWs whose result is used and
    the exit targets of spin loops."""
    pts = []
    for i in k.ins:
        if is_rmw(i) and sem_of(i) in ("acquire", "acq_rel") and rmw_kind(i) not in ("exch",) and i.defs:
            blk = k.blocks[i.block]
            pts.append((i.block, blk.ins.index(i) + 1))
    for lp in loops:
        for _, s in lp["exits"]:
            pts.append((s, 0))
    return pts


def reachable_ins(k: Kernel, pts) -> set[int]:
    seen_b, out = set(), set()
    stack = []
    for b, pos in pts:
        out |= {i.idx for i in k.blocks[b].ins[pos:]}
        stack += k.blocks[b].succ
    while stack:
        b = stack.pop()
        if b in seen_b:
            continue
        seen_b.add(b)
        out |= {i.idx for i in k.blocks[b].ins}
        stack += k.blocks[b].succ
    return out


def lint(c: Compiled | Kernel, alias: list | None = None, weak_ok: tuple = ()) -> tuple[list[Finding], dict]:
    """Run R1-R5 on a compiled kernel. alias: groups of param names that may point at the same memory (e.g. RES and
    OUT when the wrapper passes one tensor twice). weak_ok: params whose plain post-acquire loads are fine (written by
    an EARLIER launch only). Returns (findings, stats)."""
    k = c if isinstance(c, Kernel) else parse(c.ptx, c.params, c.ptr_params)
    f: list[Finding] = []
    stats = dict(rmw=0, arrivals=0, broadcasts=0, spin_loops=0, nc=0, post_acq_loads=0)
    # R1 / R2
    for i in k.ins:
        if not is_rmw(i):
            continue
        stats["rmw"] += 1
        sem, kind = sem_of(i), rmw_kind(i)
        if (sem in ("release", "acq_rel") and kind not in ("exch", "cas")) or (sem == "release" and kind == "exch"):
            stats["arrivals"] += 1
            bad = _unbarriered_path(k, i)
            if bad is not None:
                f.append(Finding("R1", i, f"release arrival reachable without an unpredicated bar.sync after the last "
                                          f"store ({bad})"))
        if i.pred is not None and i.defs:
            res = i.defs[0]
            us = [u for u in forward_uses(k, res) if u is not i]
            if not us:
                continue
            stats["broadcasts"] += 1
            for u in us:
                if u.base == "st" and "shared" in u.quals:
                    after = k.blocks[u.block].ins[k.blocks[u.block].ins.index(u) + 1:]
                    nxt = next((j for j in after if is_bar(j) or (j.base == "ld" and "shared" in j.quals)), None)
                    if nxt is None or not is_bar(nxt):
                        f.append(Finding("R2", u, "atomic result stored to shared memory without a following bar.sync "
                                                  "before the next shared load"))
                elif u.pred is not None and u.pred.lstrip("!") == i.pred.lstrip("!") and u.base in ("st", "atom",
                                                                                                    "red"):
                    continue  # same single thread (e.g. stores the ticket itself)
                else:
                    f.append(Finding("R2", u, f"result of single-thread atomic [{i.idx}] used directly (other threads "
                                              "see the mov 0 placeholder)"))
    # R3
    loops = spin_loops(k)
    stats["spin_loops"] = len(loops)
    for lp in loops:
        if lp["acquire_poll"]:
            continue
        for src, tgt in lp["exits"]:
            bad = _first_unfenced_load(k, tgt, lp["body"])
            if bad is not None:
                f.append(Finding("R3", bad, f"spin loop (head block {lp['head']}, polls {lp['polls'][:3]}) exits via "
                                            f"block {src}->{tgt} to a global load before an acquire fence"))
    # R4
    for i in k.ins:
        if is_nc_load(i):
            stats["nc"] += 1
            rs = roots(k, addr_reg(i))
            if not rs or not all(NC_WHITELIST.match(r) for r in rs):
                f.append(Finding("R4", i, f"non-coherent load from {sorted(rs)}"))
    # R5
    wp = written_params(k, alias) - set(weak_ok)
    post = reachable_ins(k, acquire_points(k, loops))
    for idx in sorted(post):
        i = k.ins[idx]
        if not is_global_load(i):
            continue
        rs = roots(k, addr_reg(i) if i.base != "cp" else _REG.findall(i.ops[1] if len(i.ops) > 1 else ""))
        if not rs & wp:
            continue
        stats["post_acq_loads"] += 1
        if not is_l2_load(i):
            f.append(Finding("R5", i, f"post-acquire weak load of in-launch-written {sorted(rs & wp)}"))
    return f, stats


def _unbarriered_path(k: Kernel, i: Ins) -> str | None:
    """Walk all CFG paths backwards from RMW i: each must reach an unpredicated bar.sync before a store (st.global /
    st.shared / plain RMW other than release-class arrivals) or the kernel entry. Returns a description of a bad
    path, else None."""
    def scan(seq):
        for j in reversed(seq):
            if is_bar(j):
                return "ok" if j.pred is None else f"predicated barrier {j!r}"
            if j.base == "st" and not (j.quals & {"local", "param"}):
                return f"store {j!r}"
            if is_rmw(j) and sem_of(j) not in ("release", "acq_rel"):
                return f"rmw {j!r}"
        return None
    r = scan(_block_prefix(k, i))
    if r == "ok":
        return None
    if r is not None:
        return r
    stack, seen = list(k.blocks[i.block].pred), set()
    if not stack:
        return "kernel entry"
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        r = scan(k.blocks[b].ins)
        if r == "ok":
            continue
        if r is not None:
            return r
        if not k.blocks[b].pred:
            return "kernel entry"
        stack += k.blocks[b].pred
    return None


def _first_unfenced_load(k: Kernel, start: int, loop_body: set) -> Ins | None:
    stack, seen = [start], set()
    while stack:
        b = stack.pop()
        if b in seen or b in loop_body:
            continue
        seen.add(b)
        fenced = False
        for i in k.blocks[b].ins:
            if is_acq_fence(i) and i.pred is None:
                fenced = True
                break
            if i.base == "ld" and "acquire" in i.quals and i.pred is None:
                fenced = True
                break
            if is_global_load(i) and not is_strong_load(i):
                return i
        if not fenced:
            stack += k.blocks[b].succ
    return None
