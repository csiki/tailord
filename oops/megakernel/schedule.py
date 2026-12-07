"""ScheduleIR for the OOpS persistent megakernel (doc 03 §1.6, §3.3, §6.2).

One IR feeds both the GPU interpreter (`oops.megakernel.interp`) and the discrete-event simulator
(`oops.perf.des`), so the two never diverge.

Model
-----
* **Tensors** are registered once (`ScheduleIR.tensor`) and referred to by small integer ids;
  id 0 is a reserved dummy (= "absent"). The interpreter resolves ids through an int64 address
  table, so a descriptor holds no pointers.
* **Tasks** are tile-granular units of work with a type (`TT`), tensor ids, a row/element range
  [n0, n1), the reduction size K, up to two *waits* (counter id, expected count per launch) and one
  *signal* counter. Every task declares what it reads and writes (tensor, lo, hi) so the validator
  can prove that every read is ordered after the writes it consumes.
* **Counters** are global int32 dependency counters. A producer adds 1 (release) when its outputs
  are stored; a consumer spins (acquire) until counter >= (generation + 1) * expected. The
  generation is bumped on device by the last CTA to exit, so counters never need resetting
  between launches (or CUDA-graph replays).
* **Queues**: the static scheduler assigns every task to one CTA; each CTA runs its queue in order.
  Weight loads are dependency-free and are issued before the wait (weight phase); the activation
  part waits (gated compute phase).

Deadlock freedom (checked by `validate`): with co-resident CTAs (cooperative launch) and in-order
queues, the launch completes iff the graph of (producer -> consumer) dependency edges plus
(queue predecessor -> successor) edges is acyclic, every waited counter has producers that are
all scheduled, and every counter's expected count equals the number of signals it receives.

Descriptor: DW int32 per task, field offsets in `F`.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import torch

DW = 32  # int32 words per descriptor (fixed width)


class F:
    """Descriptor field offsets."""
    TYPE, LAYER, TID, FLAGS = 0, 1, 2, 3
    IN0, IN1, OUT, W, SZ, W2, SZ2, NW, AUX = 4, 5, 6, 7, 8, 9, 10, 11, 12
    N0, N1, K, N = 13, 14, 15, 16
    WAIT0, EXP0, WAIT1, EXP1 = 17, 18, 19, 20
    SIG = 21
    AUXI, AUXN = 23, 24  # GEMV_RES: slot of its sum-of-squares partial in AUX; GEMV_RMS: #partials
    PF = 22  # GEMV: tile steps 1..PF are L2-prefetched in the weight phase (before the wait), 0 = none


class TT:
    """Task types. GEMV variants are compile-time specializations (FMT x prologue/epilogue)."""
    NOP = 0
    # GEMV: y[n0:n1] = epi(W[n0:n1] @ x'), x' = rmsnorm(x) if RMS, epi = SwiGLU with W2 if GLU,
    # + residual IN1 if RES.
    GEMV_F16 = 1          # plain
    GEMV_F16_RMS_GLU = 2  # RMSNorm prologue + gate/up pair + SwiGLU (W = up, W2 = gate);
    #                       rstd from sum(AUX[:AUXN]) if AUX else recomputed from IN0
    GEMV_F16_RES = 3      # residual epilogue (IN1); if AUX: AUX[AUXI] = sum of squares of its outputs
    GEMV_F16_RMS = 4      # RMSNorm prologue
    GEMV_I4 = 5
    GEMV_I4_RMS_GLU = 6
    GEMV_I4_RES = 7
    GEMV_I4_RMS = 8
    RMSNORM = 9           # OUT[n0:n1] = IN0 * rsqrt(mean(IN0[:K]^2) + eps) * NW; AUX[0] = sum(IN0^2) (fp32)
    RESADD = 10           # OUT[n0:n1] = IN0 + IN1
    SWIGLU = 11           # OUT[n0:n1] = silu(IN0) * IN1   (IN0 = gate, IN1 = up)

    NAMES = {0: "nop", 1: "gemv_f16", 2: "gemv_f16_rms_glu", 3: "gemv_f16_res", 4: "gemv_f16_rms",
             5: "gemv_i4", 6: "gemv_i4_rms_glu", 7: "gemv_i4_res", 8: "gemv_i4_rms",
             9: "rmsnorm", 10: "resadd", 11: "swiglu"}

    @staticmethod
    def gemv(fmt: str, rms=False, glu=False, res=False) -> int:
        base = {"fp16": 1, "int4": 5}[fmt]
        key = (rms, glu, res)
        off = {(False, False, False): 0, (True, True, False): 1, (False, False, True): 2,
               (True, False, False): 3}[key]
        return base + off

    @staticmethod
    def is_gemv(t: int) -> bool:
        return 1 <= t <= 8

    @staticmethod
    def gemv_fmt(t: int) -> str:
        return "fp16" if t <= 4 else "int4"

    @staticmethod
    def gemv_glu(t: int) -> bool:
        return t in (2, 6)


@dataclass
class TensorInfo:
    name: str
    t: torch.Tensor
    external: bool  # written before launch (weights, inputs) -> reads need no producer


@dataclass
class Task:
    type: int
    layer: int = 0
    in0: int = 0
    in1: int = 0
    out: int = 0
    w: int = 0
    sz: int = 0
    w2: int = 0
    sz2: int = 0
    nw: int = 0
    aux: int = 0
    n0: int = 0
    n1: int = 0
    K: int = 0
    N: int = 0
    waits: list = field(default_factory=list)   # counter ids (expected counts filled by finalize)
    signal: int = -1
    auxi: int = 0
    auxn: int = 0
    pf: int = 0          # GEMV: tile steps L2-prefetched before the wait
    # cost model inputs (bytes)
    wbytes: int = 0      # DRAM weight bytes (dependency-free phase)
    abytes: int = 0      # activation bytes read/written (L2, gated phase)
    reads: list = field(default_factory=list)   # (tensor id, lo, hi) element ranges
    writes: list = field(default_factory=list)
    name: str = ""
    stage: int = 0       # builder's stage index (for reporting only)
    tid: int = -1


class ScheduleError(Exception):
    pass


class ScheduleIR:
    def __init__(self):
        self.tensors: list[TensorInfo] = [TensorInfo("<dummy>", None, True)]
        self.tasks: list[Task] = []
        self.counters: list[str] = []
        self.expected: list[int] = []

    # ---------------------------------------------------------------- construction
    def tensor(self, name: str, t: torch.Tensor, external: bool = False) -> int:
        self.tensors.append(TensorInfo(name, t, external))
        return len(self.tensors) - 1

    def counter(self, name: str) -> int:
        self.counters.append(name)
        self.expected.append(0)
        return len(self.counters) - 1

    def add(self, task: Task) -> int:
        task.tid = len(self.tasks)
        self.tasks.append(task)
        return task.tid

    def finalize(self):
        """Expected count of each counter = number of tasks that signal it."""
        self.expected = [0] * len(self.counters)
        for t in self.tasks:
            if t.signal >= 0:
                self.expected[t.signal] += 1
        return self

    # ---------------------------------------------------------------- graph helpers
    def producers(self) -> list[list[int]]:
        prod = [[] for _ in self.counters]
        for t in self.tasks:
            if t.signal >= 0:
                prod[t.signal].append(t.tid)
        return prod

    def dep_edges(self) -> list[list[int]]:
        """preds[tid] = producer task ids (through counters)."""
        prod = self.producers()
        return [sorted({p for c in t.waits for p in prod[c]}) for t in self.tasks]

    def topo_order(self) -> list[int]:
        preds = self.dep_edges()
        indeg = [len(p) for p in preds]
        succ = [[] for _ in self.tasks]
        for i, ps in enumerate(preds):
            for p in ps:
                succ[p].append(i)
        q = [i for i, d in enumerate(indeg) if d == 0]
        heapq.heapify(q)
        out = []
        while q:
            i = heapq.heappop(q)
            out.append(i)
            for s in succ[i]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    heapq.heappush(q, s)
        if len(out) != len(self.tasks):
            raise ScheduleError("dependency graph has a cycle")
        return out


@dataclass
class Schedule:
    n_ctas: int
    queues: list  # list[list[task id]]
    policy: str = ""
    est_makespan: float = 0.0

    def cta_of(self) -> dict:
        return {t: c for c, q in enumerate(self.queues) for t in q}


# ------------------------------------------------------------------------------- cost model
@dataclass
class CostModel:
    """Scheduler-side cost estimate (seconds). The DES (`oops.perf.des`) is the accurate one."""
    bw_total: float = 930e9      # saturated DRAM read BW
    bw_cta: float = 53e9         # one streaming CTA
    l2_bw_cta: float = 60e9      # activation reads from L2 per CTA
    t_task: float = 0.6e-6       # fixed per-task overhead
    t_signal: float = 0.8e-6     # flag visibility latency

    def cost(self, t: Task, n_ctas: int) -> float:
        bw = min(self.bw_cta, self.bw_total / max(n_ctas, 1))
        return self.t_task + t.wbytes / bw + t.abytes / self.l2_bw_cta


# ------------------------------------------------------------------------------- scheduler
def schedule(ir: ScheduleIR, n_ctas: int, policy: str = "list", cm: CostModel | None = None,
             affinity: dict | None = None) -> Schedule:
    """Static scheduling of all tasks onto `n_ctas` in-order queues.

    Tasks are taken in a topological order (ties: insertion order), so queue order never
    contradicts dependency order (=> no deadlock). Policies:
      rr    cost-weighted round robin: each task goes to the least-loaded CTA (sum of costs),
            ties broken round robin.
      list  list scheduling / earliest finish time: start = max(CTA free, deps ready + t_signal).
    affinity: optional {tid: cta} pins (honoured by both policies).
    """
    cm = cm or CostModel()
    ir.finalize()
    order = ir.topo_order()
    preds = ir.dep_edges()
    queues = [[] for _ in range(n_ctas)]
    load = np.zeros(n_ctas)
    finish = np.zeros(len(ir.tasks))
    rr = 0
    for tid in order:
        t = ir.tasks[tid]
        c = cm.cost(t, n_ctas)
        ready = max((finish[p] + cm.t_signal for p in preds[tid]), default=0.0)
        if affinity and tid in affinity:
            k = affinity[tid]
        elif policy == "rr":
            m = load.min()
            cands = np.flatnonzero(load <= m + 1e-12)
            k = int(cands[np.argmin((cands - rr) % n_ctas)])
            rr = (k + 1) % n_ctas
        elif policy == "list":
            # earliest finish; prefer the CTA whose free time is closest below `ready`
            start = np.maximum(load, ready)
            m = start.min()
            cands = np.flatnonzero(start <= m + 1e-12)
            k = int(cands[np.argmin((cands - rr) % n_ctas)])
            rr = (k + 1) % n_ctas
        else:
            raise ValueError(policy)
        st = max(load[k], ready) if policy == "list" else load[k]
        load[k] = st + c
        finish[tid] = max(load[k], ready + c)
        queues[k].append(tid)
    return Schedule(n_ctas, queues, policy, float(finish.max(initial=0.0)))


# ------------------------------------------------------------------------------- validator
def validate(ir: ScheduleIR, sched: Schedule, check_data: bool = True) -> None:
    """Static checks; raises ScheduleError listing every violation.

    1. every task scheduled exactly once;
    2. counters consistent: each waited counter has >= 1 producer, expected == #signals,
       a task never waits on a counter it signals;
    3. no deadlock: dependency edges + queue-order edges form a DAG;
    4. (check_data) every read range of a non-external tensor is covered by writes of tasks that
       are ordered before the reader (ancestors in the graph of 3), and no two tasks write
       overlapping ranges (single assignment per launch: no WAR/WAW races);
    5. ranges and tensor ids are in bounds.
    """
    ir.finalize()
    errs = []
    n = len(ir.tasks)
    seen = np.zeros(n, dtype=np.int64)
    for q in sched.queues:
        for t in q:
            seen[t] += 1
    if (seen != 1).any():
        bad = np.flatnonzero(seen != 1)[:10].tolist()
        errs.append(f"tasks not scheduled exactly once: {bad}")
    if len(sched.queues) != sched.n_ctas:
        errs.append("queue count != n_ctas")

    prod = ir.producers()
    for t in ir.tasks:
        if len(t.waits) > 2:
            errs.append(f"task {t.tid}: more than 2 waits")
        for c in t.waits:
            if not (0 <= c < len(ir.counters)):
                errs.append(f"task {t.tid}: bad counter {c}")
            elif not prod[c]:
                errs.append(f"task {t.tid} waits on counter {c} ({ir.counters[c]}) with no producer")
            elif c == t.signal:
                errs.append(f"task {t.tid} waits on its own signal counter {c}")
        for tid_ in (t.in0, t.in1, t.out, t.w, t.sz, t.w2, t.sz2, t.nw, t.aux):
            if not (0 <= tid_ < len(ir.tensors)):
                errs.append(f"task {t.tid}: bad tensor id {tid_}")
        for (ti, lo, hi) in t.reads + t.writes:
            if not (0 < ti < len(ir.tensors)) or lo < 0 or hi > ir.tensors[ti].t.numel() or lo > hi:
                errs.append(f"task {t.tid}: range ({ti}, {lo}, {hi}) out of bounds")
    for c, e in enumerate(ir.expected):
        if e != len(prod[c]):
            errs.append(f"counter {c}: expected {e} != producers {len(prod[c])}")

    # 3. acyclicity of dependency + queue edges
    preds = ir.dep_edges()
    full = [set(p) for p in preds]
    for q in sched.queues:
        for a, b in zip(q, q[1:]):
            full[b].add(a)
    indeg = [len(p) for p in full]
    succ = [[] for _ in range(n)]
    for i, ps in enumerate(full):
        for p in ps:
            succ[p].append(i)
    stack = [i for i in range(n) if indeg[i] == 0]
    order = []
    while stack:
        i = stack.pop()
        order.append(i)
        for s in succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0:
                stack.append(s)
    if len(order) != n:
        stuck = [i for i in range(n) if indeg[i] > 0][:10]
        errs.append(f"deadlock: dependency+queue graph has a cycle (e.g. tasks {stuck})")
    elif check_data:
        # 4. RAW coverage by ancestors, single assignment. Ancestor sets as python-int bitsets.
        anc = [0] * n
        for i in order:
            a = 0
            for p in full[i]:
                a |= anc[p] | (1 << p)
            anc[i] = a
        writers: dict = {}
        for t in ir.tasks:
            for (ti, lo, hi) in t.writes:
                if ir.tensors[ti].external:
                    errs.append(f"task {t.tid} writes external tensor {ir.tensors[ti].name}")
                writers.setdefault(ti, []).append((lo, hi, t.tid))
        for ti, ws in writers.items():
            ws.sort()
            for (l0, h0, a), (l1, h1, b) in zip(ws, ws[1:]):
                if l1 < h0:
                    errs.append(f"tensor {ir.tensors[ti].name}: tasks {a} and {b} write overlapping ranges")
        for t in ir.tasks:
            for (ti, lo, hi) in t.reads:
                if ir.tensors[ti].external:
                    continue
                cov = sorted((l, h) for (l, h, w) in writers.get(ti, []) if (anc[t.tid] >> w) & 1 and l < hi and h > lo)
                pos = lo
                for l, h in cov:
                    if l > pos:
                        break
                    pos = max(pos, h)
                if pos < hi:
                    errs.append(f"task {t.tid} ({t.name}) reads {ir.tensors[ti].name}[{lo}:{hi}] not covered "
                                f"by ordered writes (gap at {pos})")
    if errs:
        raise ScheduleError("\n".join(errs[:50]) + (f"\n... {len(errs) - 50} more" if len(errs) > 50 else ""))


# ------------------------------------------------------------------------------- encoding
def encode(ir: ScheduleIR, sched: Schedule) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (queue int32 [n_ctas, max_len, DW], qlen int32 [n_ctas]) on CPU."""
    ir.finalize()
    L = max(1, max(len(q) for q in sched.queues))
    Q = np.zeros((sched.n_ctas, L, DW), dtype=np.int32)
    for c, q in enumerate(sched.queues):
        for i, tid in enumerate(q):
            t = ir.tasks[tid]
            d = Q[c, i]
            d[F.TYPE], d[F.LAYER], d[F.TID] = t.type, t.layer, t.tid
            d[F.IN0], d[F.IN1], d[F.OUT], d[F.W], d[F.SZ] = t.in0, t.in1, t.out, t.w, t.sz
            d[F.W2], d[F.SZ2], d[F.NW], d[F.AUX] = t.w2, t.sz2, t.nw, t.aux
            d[F.N0], d[F.N1], d[F.K], d[F.N] = t.n0, t.n1, t.K, t.N
            ws = list(t.waits) + [-1, -1]
            d[F.WAIT0], d[F.WAIT1] = ws[0], ws[1]
            d[F.EXP0] = ir.expected[ws[0]] if ws[0] >= 0 else 0
            d[F.EXP1] = ir.expected[ws[1]] if ws[1] >= 0 else 0
            d[F.SIG] = t.signal
            d[F.PF] = t.pf
            d[F.AUXI], d[F.AUXN] = t.auxi, t.auxn
    qlen = np.array([len(q) for q in sched.queues], dtype=np.int32)
    return torch.from_numpy(Q), torch.from_numpy(qlen)


# ------------------------------------------------------------------------------- builders
def split_range(n: int, parts: int, align: int = 1) -> list[tuple[int, int]]:
    """Split [0, n) into `parts` near-equal contiguous ranges with boundaries on multiples of align."""
    units = -(-n // align)
    parts = max(1, min(parts, units))
    out, lo = [], 0
    for p in range(parts):
        hi = min(n, ((p + 1) * units // parts) * align)
        if hi > lo:
            out.append((lo, hi))
        lo = hi
    return out


def weight_bytes(qw, rows: int) -> int:
    """Bytes of `rows` rows of a QWeight (packed data + group scales)."""
    per = qw.data[0].numel() * qw.data.element_size()
    if qw.sz is not None:
        per += qw.sz[0].numel() * qw.sz.element_size()
    return rows * per


@dataclass
class ChainBuild:
    ir: ScheduleIR
    x_in: int            # tensor id of the input activation
    x_out: int           # tensor id of the final output
    acts: dict           # name -> tensor
    weight_bytes: int    # total DRAM bytes of weights


def build_mlp_chain(layers: list[dict], x: torch.Tensor, *, tasks_per_stage: int, fused: bool = True,
                    pf_steps: int = 0, elt_tasks: int | None = None, tasks_up: int | None = None,
                    tasks_down: int | None = None, row_align: int = 2, ss_partials: bool = True) -> ChainBuild:
    """The synthetic chain: per layer  RMSNorm -> GEMV(up+gate) -> SwiGLU -> GEMV(down) -> +residual.

    layers: [{"norm": fp16 [H], "up": QWeight [I,H], "gate": QWeight [I,H], "down": QWeight [H,I]}]
    fused=True: 2 stages/layer (GEMV_RMS_GLU, GEMV_RES); fused=False: 5 stages/layer
    (RMSNORM, GEMV up & gate, SWIGLU, GEMV down, RESADD). All activations get their own buffer
    per layer (single assignment, no WAR hazards).
    tasks_up / tasks_down override tasks_per_stage for the up/gate and down GEMV stages; row_align
    puts task row boundaries on multiples of the GEMV row tile (avoids padded row blocks).
    ss_partials (fused): each down task also writes the sum of squares of its output rows, and the
    next layer's RMSNorm prologue reduces those partials instead of re-reading x.
    """
    ir = ScheduleIR()
    H = x.numel()
    dev = x.device
    fmt = layers[0]["up"].fmt
    elt_tasks = elt_tasks or tasks_per_stage
    tasks_up = tasks_up or tasks_per_stage
    tasks_down = tasks_down or tasks_per_stage
    acts = {}

    def act(name, n, dtype=torch.float16):
        t = torch.empty(n, dtype=dtype, device=dev)
        acts[name] = t
        return ir.tensor(name, t)

    def wreg(name, qw):
        wid = ir.tensor(name, qw.data, external=True)
        sid = ir.tensor(name + ".sz", qw.sz, external=True) if qw.sz is not None else 0
        return wid, sid

    xin = ir.tensor("x_in", x, external=True)
    cur, cur_ctr, cur_ss, cur_ssn = xin, -1, 0, 0
    total_w = 0
    for li, L in enumerate(layers):
        up, gate, down = L["up"], L["gate"], L["down"]
        I = up.N
        nw = ir.tensor(f"L{li}.norm", L["norm"], external=True)
        wu, su = wreg(f"L{li}.up", up)
        wg, sg = wreg(f"L{li}.gate", gate)
        wd, sd = wreg(f"L{li}.down", down)
        total_w += weight_bytes(up, I) + weight_bytes(gate, I) + weight_bytes(down, H)
        waits = [cur_ctr] if cur_ctr >= 0 else []
        if fused:
            # producer-side sum of squares: the previous down tasks wrote one partial each
            prev_ss, prev_n = (cur_ss, cur_ssn) if (ss_partials and li > 0) else (0, 0)
            h = act(f"L{li}.h", I)
            c_h = ir.counter(f"L{li}.h")
            for (a, b) in split_range(I, tasks_up, row_align):
                ir.add(Task(TT.gemv(fmt, rms=True, glu=True), li, in0=cur, out=h, w=wu, sz=su, w2=wg, sz2=sg,
                            nw=nw, aux=prev_ss, auxn=prev_n, n0=a, n1=b, K=H, N=I, waits=list(waits),
                            signal=c_h, pf=pf_steps, wbytes=weight_bytes(up, b - a) * 2, abytes=2 * H + 2 * (b - a),
                            reads=[(cur, 0, H)] + ([(prev_ss, 0, prev_n)] if prev_ss else []), writes=[(h, a, b)], name=f"L{li}.upgate[{a}:{b}]", stage=2 * li))
            xo = act(f"L{li}.x", H)
            c_x = ir.counter(f"L{li}.x")
            rngs = split_range(H, tasks_down, row_align)
            ssid = act(f"L{li}.ss", len(rngs), torch.float32) if ss_partials else 0
            assert len(rngs) <= 256
            for k, (a, b) in enumerate(rngs):
                ir.add(Task(TT.gemv(fmt, res=True), li, in0=h, in1=cur, out=xo, w=wd, sz=sd, aux=ssid, auxi=k,
                            n0=a, n1=b, K=I, N=H, waits=[c_h], signal=c_x, pf=pf_steps,
                            wbytes=weight_bytes(down, b - a), abytes=2 * I + 4 * (b - a),
                            reads=[(h, 0, I), (cur, a, b)], writes=[(xo, a, b)] + ([(ssid, k, k + 1)] if ssid else []),
                            name=f"L{li}.down[{a}:{b}]", stage=2 * li + 1))
            cur, cur_ctr, cur_ss, cur_ssn = xo, c_x, ssid, len(rngs)
        else:
            xn = act(f"L{li}.xn", H)
            ss = act(f"L{li}.ss", 1, torch.float32)
            c_n = ir.counter(f"L{li}.xn")
            for (a, b) in split_range(H, elt_tasks, 8):
                ir.add(Task(TT.RMSNORM, li, in0=cur, out=xn, nw=nw, aux=ss if a == 0 else 0, n0=a, n1=b, K=H,
                            waits=list(waits), signal=c_n, abytes=2 * H + 2 * (b - a),
                            reads=[(cur, 0, H)], writes=[(xn, a, b)] + ([(ss, 0, 1)] if a == 0 else []),
                            name=f"L{li}.rms[{a}:{b}]", stage=5 * li))
            u, g = act(f"L{li}.u", I), act(f"L{li}.g", I)
            c_ug = ir.counter(f"L{li}.ug")
            T = TT.gemv(fmt)
            for (wid, sid, dst, nm) in ((wu, su, u, "up"), (wg, sg, g, "gate")):
                for (a, b) in split_range(I, tasks_up, row_align):
                    ir.add(Task(T, li, in0=xn, out=dst, w=wid, sz=sid, n0=a, n1=b, K=H, N=I, waits=[c_n],
                                signal=c_ug, pf=pf_steps, wbytes=weight_bytes(up, b - a), abytes=2 * H + 2 * (b - a),
                                reads=[(xn, 0, H)], writes=[(dst, a, b)], name=f"L{li}.{nm}[{a}:{b}]",
                                stage=5 * li + 1))
            h = act(f"L{li}.h", I)
            c_h = ir.counter(f"L{li}.h")
            for (a, b) in split_range(I, elt_tasks, 8):
                ir.add(Task(TT.SWIGLU, li, in0=g, in1=u, out=h, n0=a, n1=b, waits=[c_ug], signal=c_h,
                            abytes=6 * (b - a), reads=[(g, a, b), (u, a, b)], writes=[(h, a, b)],
                            name=f"L{li}.swiglu[{a}:{b}]", stage=5 * li + 2))
            d = act(f"L{li}.d", H)
            c_d = ir.counter(f"L{li}.d")
            for (a, b) in split_range(H, tasks_down, row_align):
                ir.add(Task(T, li, in0=h, out=d, w=wd, sz=sd, n0=a, n1=b, K=I, N=H, waits=[c_h], signal=c_d,
                            pf=pf_steps, wbytes=weight_bytes(down, b - a), abytes=2 * I + 2 * (b - a),
                            reads=[(h, 0, I)], writes=[(d, a, b)], name=f"L{li}.down[{a}:{b}]", stage=5 * li + 3))
            xo = act(f"L{li}.x", H)
            c_x = ir.counter(f"L{li}.x")
            for (a, b) in split_range(H, elt_tasks, 8):
                ir.add(Task(TT.RESADD, li, in0=d, in1=cur, out=xo, n0=a, n1=b, waits=[c_d], signal=c_x,
                            abytes=6 * (b - a), reads=[(d, a, b), (cur, a, b)], writes=[(xo, a, b)],
                            name=f"L{li}.res[{a}:{b}]", stage=5 * li + 4))
            cur, cur_ctr = xo, c_x
    ir.finalize()
    return ChainBuild(ir, xin, cur, acts, total_w)
