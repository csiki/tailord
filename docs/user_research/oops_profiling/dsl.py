"""Block-program DSL, hardware cost model (RTX 3090 Ti decode, batch 1), and executor.

A program is one residual block, repeated L times. Registers hold per-position vectors of width
'd' or 'w' (=4d). Instruction set:
  ('mm',  dst, src, wid, T)   y = W[wid] @ x   (T: use W^T)        -> global reduce (1 sync)
  ('act', dst, src, fn)       elementwise nonlinearity              -> free
  ('mul', dst, a, b) ('add', dst, a, b)                             -> free
  ('prev', dst, src)          value at previous position            -> free (kept on-chip)
  ('ema', dst, src)           per-channel decaying recurrence       -> free (state on-chip)
  ('attn', dst, q, k, v)      causal softmax attention              -> KV bytes + 1 sync
  ('out', src)                residual += src
Register 'x' = normalised block input (width d).

Hardware rules (from the simulator work):
  * a weight slot costs bytes(W) * loads(W). Uses of the same W whose inputs exist before the load
    share one load (reuse). A use that depends on another use's output forces a reload, unless W
    is resident on-chip (total resident bytes across all L layers <= RESIDENT).
  * each mm/attn on the critical path costs one global sync.
  * up to 8 vectors per load are free on Ampere mma (n=8).
"""
import math

D_FULL = 2048
WIDE = 4
BPW = 0.40                 # bytes per weight, 3-bit + scales
CTX = 8192
KV_BYTES = 2 * (D_FULL // 8) * CTX * 1.0     # GQA-8, 8-bit KV, per attention layer
BW = 0.87 * 1008e9 * 0.90  # achievable stream (megakernel ~79% of peak)
T_SYNC = 1.5e-6
RESIDENT = 16 * 2**20


def srcs_of(ins):
    op = ins[0]
    if op == "out":
        return [ins[1]]
    if op in ("mul", "add"):
        return [ins[2], ins[3]]
    if op == "attn":
        return list(ins[2:5])
    return [ins[2]]


def shape_of(wshape, dims):
    o, i = wshape
    return dims[o], dims[i]


def reg_dims(prog):
    """Infer register widths; return dict or None if invalid."""
    dims = {"x": "d"}
    ws = prog["W"]
    for ins in prog["code"]:
        op = ins[0]
        if op == "mm":
            _, dst, src, wid, T = ins
            if src not in dims or wid not in ws:
                return None
            o, i = ws[wid]
            if T:
                o, i = i, o
            if dims[src] != i:
                return None
            dims[dst] = o
        elif op == "act" or op == "prev" or op == "ema":
            if ins[2] not in dims:
                return None
            dims[ins[1]] = dims[ins[2]]
        elif op in ("mul", "add"):
            a, b = ins[2], ins[3]
            if a not in dims or b not in dims or dims[a] != dims[b]:
                return None
            dims[ins[1]] = dims[a]
        elif op == "attn":
            q, k, v = ins[2:5]
            if any(r not in dims for r in (q, k, v)) or not (dims[q] == dims[k] == dims[v] == "d"):
                return None
            dims[ins[1]] = "d"
        elif op == "out":
            if ins[1] not in dims or dims[ins[1]] != "d":
                return None
    if not prog["code"] or prog["code"][-1][0] != "out":
        return None
    return dims


def _deps(prog):
    """For each instruction index, the set of mm/attn instruction indices it transitively depends on,
    and critical-path sync depth."""
    writer = {"x": None}
    anc = {}
    depth = {}
    reg_anc = {"x": frozenset()}
    reg_depth = {"x": 0}
    for i, ins in enumerate(prog["code"]):
        op = ins[0]
        srcs = srcs_of(ins)
        a = frozenset().union(*[reg_anc[s] for s in srcs])
        dp = max(reg_depth[s] for s in srcs)
        anc[i] = a
        if op in ("mm", "attn"):
            dp += 1
            a = a | {i}
        depth[i] = dp
        if op != "out":
            reg_anc[ins[1]] = a
            reg_depth[ins[1]] = dp
    return anc, depth


def cost(prog, L_hint=None):
    """Return dict(t_layer, bytes, syncs, loads) at full scale for one block."""
    dims = reg_dims(prog)
    if dims is None:
        return None
    anc, depth = _deps(prog)
    code = prog["code"]
    nbytes = 0.0
    loads = {}
    vec_over = 0
    for wid, (o, i) in prog["W"].items():
        uses = [k for k, ins in enumerate(code) if ins[0] == "mm" and ins[3] == wid]
        if not uses:
            continue
        sz = (D_FULL * (WIDE if o == "w" else 1)) * (D_FULL * (WIDE if i == "w" else 1)) * BPW
        # longest chain of dependent uses
        chain = {}
        for u in uses:
            chain[u] = 1 + max([chain[v] for v in uses if v in anc[u] and v in chain] or [0])
        n_load = max(chain.values())
        resident = L_hint is not None and sz * L_hint <= RESIDENT
        if resident:
            n_load = 1
        loads[wid] = n_load
        waves = {}
        for u in uses:
            waves[chain[u]] = waves.get(chain[u], 0) + 1
        vec_over += sum(max(0, v - 8) for v in waves.values())
        nbytes += sz * n_load
    n_attn = sum(1 for ins in code if ins[0] == "attn")
    nbytes += n_attn * KV_BYTES
    syncs = max(depth.values()) if depth else 0
    t = nbytes / BW + (syncs + 2) * T_SYNC + vec_over * 1e-6   # +2: norm reduce + residual per layer
    return dict(t_layer=t, bytes=nbytes, syncs=syncs, loads=loads, n_attn=n_attn)


# ------------------------------------------------------------------ seeds
def seed_programs():
    T = dict(
        name="transformer",
        W={"q": ("d", "d"), "k": ("d", "d"), "v": ("d", "d"), "o": ("d", "d"), "up": ("w", "d"), "dn": ("d", "w")},
        code=[("mm", "q", "x", "q", 0), ("mm", "k", "x", "k", 0), ("mm", "v", "x", "v", 0),
              ("attn", "a", "q", "k", "v"), ("mm", "a2", "a", "o", 0), ("add", "h", "x", "a2"),
              ("mm", "u", "h", "up", 0), ("act", "u", "u", "gelu"), ("mm", "f", "u", "dn", 0),
              ("add", "y", "a2", "f"), ("out", "y")])
    P = dict(  # parallel block (PaLM): attention and MLP both from x
        name="parallel",
        W={"q": ("d", "d"), "k": ("d", "d"), "v": ("d", "d"), "o": ("d", "d"), "up": ("w", "d"), "dn": ("d", "w")},
        code=[("mm", "q", "x", "q", 0), ("mm", "k", "x", "k", 0), ("mm", "v", "x", "v", 0),
              ("attn", "a", "q", "k", "v"), ("mm", "a2", "a", "o", 0),
              ("mm", "u", "x", "up", 0), ("act", "u", "u", "gelu"), ("mm", "f", "u", "dn", 0),
              ("add", "y", "a2", "f"), ("out", "y")])
    H = dict(  # hybrid-style: recurrence mixer (no KV) + gated MLP
        name="ema_glu",
        W={"i": ("d", "d"), "o": ("d", "d"), "up": ("w", "d"), "g": ("w", "d"), "dn": ("d", "w")},
        code=[("mm", "a", "x", "i", 0), ("ema", "a", "a"), ("mm", "a2", "a", "o", 0), ("add", "h", "x", "a2"),
              ("mm", "u", "h", "up", 0), ("mm", "gg", "h", "g", 0), ("act", "gg", "gg", "silu"),
              ("mul", "u", "u", "gg"), ("mm", "f", "u", "dn", 0), ("add", "y", "a2", "f"), ("out", "y")])
    return [T, P, H]
