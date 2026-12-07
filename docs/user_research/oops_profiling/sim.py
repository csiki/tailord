"""Event-driven SM-level simulator of one decode step on a GPU.

Modes
  'mega'   persistent megakernel: tasks pinned round-robin to SMs, counter-based deps (t_sync),
           next task's weights prefetched into smem pages while the current task runs/waits.
  'kernel' one kernel per op: op j starts only after op j-1 fully completes + t_launch, no
           cross-op prefetch (llama.cpp / eager-PyTorch style).

DRAM is a shared fluid resource: active flows get a water-filled share of eta*peak, each
capped by the per-SM read rate (split among that SM's flows).
Output: total time and per-op completion timeline (throughput at every step).
"""
import math


def _waterfill(caps, total):
    n = len(caps)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: caps[i])
    rates = [0.0] * n
    rem, left = total, n
    for i in order:
        share = rem / left
        r = caps[i] if caps[i] < share else share
        rates[i] = r
        rem -= r
        left -= 1
    return rates


NO_PF_BEFORE_ROUTE = False


def simulate(ops, gpu, mode="mega", trace=False):
    n_sm = gpu.n_sm
    # ---- build tasks
    T_op, T_sm, T_w, T_s, T_c = [], [], [], [], []
    queues = [[] for _ in range(n_sm)]
    op_ntiles = []
    op_tids = []
    T_deps = []
    rr = 0
    for j, op in enumerate(ops):
        nt = op.ntiles
        op_ntiles.append(nt)
        rate = gpu.tc_per_sm if op.unit == "tc" else gpu.cuda_per_sm
        ids = []
        for i in range(nt):
            tid = len(T_op)
            if op.dep == "local" and j > 0:
                prev = op_tids[j - 1]
                lo = (i * len(prev)) // nt
                hi = max(lo + 1, -(-((i + 1) * len(prev)) // nt))
                deps = prev[lo:hi]
                sm = T_sm[deps[0]]
                T_deps.append(deps)
            else:
                sm = rr % n_sm
                rr += 1
                T_deps.append(None)
            ids.append(tid)
            T_op.append(j); T_sm.append(sm)
            s_eff = op.s / gpu.attn_eff if op.name == "attn" else op.s
            T_w.append(op.w / nt); T_s.append(s_eff / nt); T_c.append(op.flops / nt / rate)
            queues[sm].append(tid)
        op_tids.append(ids)
    ntask = len(T_op)
    T_done = [None] * ntask
    moved = 0.0
    op_left = list(op_ntiles)
    op_done = [None] * len(ops)
    gate = gpu.t_sync if mode == "mega" else gpu.t_launch
    page = gpu.page_bytes if mode == "mega" else 0.0

    def ready_time(tid):
        deps = T_deps[tid]
        if deps is None:
            j = T_op[tid]
            aft = ops[j].after
            if aft is None:
                aft = (j - 1,) if j > 0 else ()
            if not aft:
                return 0.0
            tm = 0.0
            for a in aft:
                if op_done[a] is None:
                    return None
                tm = max(tm, op_done[a])
            return tm + gate
        tmax, cross = 0.0, False
        for d in deps:
            if T_done[d] is None:
                return None
            tmax = max(tmax, T_done[d])
            cross = cross or T_sm[d] != T_sm[tid]
        return tmax + (gate if cross else 0.0)

    # ---- SM state
    qpos = [0] * n_sm
    phase = ["wait"] * n_sm                    # wait | exec | tail | done
    tail_end = [math.inf] * n_sm
    exec_start = [0.0] * n_sm
    pf_loaded = [0.0] * ntask
    flows = {}                                 # key -> [remaining, sm]
    # key ('x', sm) exec flow; ('p', tid) prefetch flow

    def start_prefetch(tid):
        if page <= 0 or tid is None:
            return
        if (NO_PF_BEFORE_ROUTE and ops[T_op[tid]].name == "exp_up" or getattr(ops[T_op[tid]], "no_pf", False)) \
                and ready_time(tid) is None:
            return                              # expert ids unknown until router finishes
        tgt = min(T_w[tid], page) - pf_loaded[tid]
        if tgt > 1e-9 and ("p", tid) not in flows:
            flows[("p", tid)] = [tgt, T_sm[tid]]

    def cur(sm):
        q = queues[sm]
        return q[qpos[sm]] if qpos[sm] < len(q) else None

    def nxt(sm):
        q = queues[sm]
        return q[qpos[sm] + 1] if qpos[sm] + 1 < len(q) else None

    for sm in range(n_sm):
        if cur(sm) is None:
            phase[sm] = "done"
        else:
            start_prefetch(cur(sm))

    t = 0.0
    done_tasks = 0
    guard = 0
    while done_tasks < ntask:
        guard += 1
        if guard > 50 * ntask + 10000:
            raise RuntimeError("simulator stuck")
        # 1) start exec for SMs whose deps are satisfied
        progressed = True
        while progressed:
            progressed = False
            for sm in range(n_sm):
                if phase[sm] != "wait":
                    continue
                tid = cur(sm)
                rt = ready_time(tid)
                if rt is None or rt > t + 1e-15:
                    continue
                key = ("p", tid)
                if key in flows:          # merge outstanding prefetch into exec
                    del flows[key]
                nbytes = T_w[tid] - pf_loaded[tid] + T_s[tid]
                exec_start[sm] = t
                phase[sm] = "exec"
                start_prefetch(nxt(sm))
                if nbytes > 1e-9:
                    flows[("x", sm)] = [nbytes, sm]
                else:
                    phase[sm] = "tail"
                    tail_end[sm] = t + T_c[tid] + gpu.t_task
                progressed = True
        # 2) rates
        keys = list(flows.keys())
        per_sm = {}
        for k in keys:
            s = flows[k][1]
            per_sm[s] = per_sm.get(s, 0) + 1
        caps = [gpu.cap_sm / per_sm[flows[k][1]] for k in keys]
        rates = _waterfill(caps, gpu.bw)
        # 3) next event
        dt = math.inf
        for k, r in zip(keys, rates):
            if r > 0:
                dt = min(dt, flows[k][0] / r)
        for sm in range(n_sm):
            if phase[sm] == "tail":
                dt = min(dt, tail_end[sm] - t)
            elif phase[sm] == "wait":
                rt = ready_time(cur(sm))
                if rt is not None:
                    dt = min(dt, rt - t)
        if dt == math.inf:
            raise RuntimeError("deadlock in schedule")
        dt = max(dt, 0.0)
        t += dt
        # 4) advance flows
        finished = []
        for k, r in zip(keys, rates):
            moved += r * dt
            flows[k][0] -= r * dt
            if k[0] == "p":
                pf_loaded[k[1]] += r * dt
            if flows[k][0] <= 1e-6:
                finished.append(k)
        for k in finished:
            del flows[k]
            if k[0] == "x":
                sm = k[1]
                tid = cur(sm)
                el = t - exec_start[sm]
                phase[sm] = "tail"
                tail_end[sm] = t + max(0.0, T_c[tid] - el) + gpu.t_task
        # 5) tails finishing -> task done
        for sm in range(n_sm):
            if phase[sm] == "tail" and tail_end[sm] <= t + 1e-15:
                tid = cur(sm)
                j = T_op[tid]
                op_left[j] -= 1
                T_done[tid] = t
                done_tasks += 1
                if op_left[j] == 0:
                    op_done[j] = t
                qpos[sm] += 1
                if cur(sm) is None:
                    phase[sm] = "done"
                else:
                    phase[sm] = "wait"
                    start_prefetch(cur(sm))
    res = dict(time=t, op_done=op_done, dram_util=moved / (t * gpu.dram_peak) if t else 0)
    if trace:
        res["timeline"] = [(ops[j].name, ops[j].layer, op_done[j]) for j in range(len(ops))]
    return res
