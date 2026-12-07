"""sim3: per-SM multi-pipe co-scheduling simulator for one decode step.

Each SM has four resources (per second):
  tc     tensor-core FLOPs            80 TF / 84
  cuda   CUDA-core FLOPs              40 TF / 84
  issue  warp-instructions            4 schedulers x clock
  dram   per-SM DRAM read rate        cap_sm   (plus the global DRAM pool, water-filled)
A task (one tile of an op) has a demand vector (bytes, tc flops, cuda flops); its issue demand is
derived: cuda/64 + tc/4096 + bytes/512 warp-instructions. Up to K tasks run concurrently per SM
(warp-specialised lanes) and share each pipe; a task's progress rate is min over its resources of
share/demand, with shares re-balanced by iterative water-filling so idle capacity flows to tasks
bound on that pipe. Dependencies are a DAG (cross-SM edge = +t_sync, same-SM edge = 0). A producer
lane prefetches the first `page` bytes of upcoming tasks on its SM (weights only: no data deps).
"""
import math
import numpy as np


class Task:
    __slots__ = ("op", "sm", "B", "Ft", "Fc", "W", "deps", "done", "pf", "state", "t_ready", "prog", "delay_end", "t0")


def build_tasks(ops, gpu, attn_eff=0.8):
    """ops: list of dicts with name, w, s, ft, fc, ntiles, deps (op idx list), local (bool), nopf (bool)."""
    n_sm = gpu.n_sm
    tasks, op_tasks = [], []
    rr = 0
    for j, op in enumerate(ops):
        nt = max(1, int(op["ntiles"]))
        ids = []
        prev = op_tasks[op["deps"][0]] if (op.get("local") and op["deps"]) else None
        for i in range(nt):
            t = Task()
            t.op = j
            if prev is not None:
                lo = (i * len(prev)) // nt
                hi = max(lo + 1, -(-((i + 1) * len(prev)) // nt))
                t.deps = [("t", d) for d in prev[lo:hi]]
                t.sm = tasks[prev[lo]].sm
                for d in op["deps"][1:]:
                    t.deps.append(("o", d))
            else:
                t.sm = rr % n_sm
                rr += 1
                t.deps = [("o", d) for d in op["deps"]]
            s = op["s"] / attn_eff if op["name"] == "attn" else op["s"]
            t.W = op["w"] / nt
            t.B = (op["w"] + s) / nt
            t.Ft = op["ft"] / nt
            t.Fc = op["fc"] / nt
            t.done = None
            t.pf = 0.0
            t.state = "wait"
            t.prog = 0.0
            ids.append(len(tasks))
            tasks.append(t)
        op_tasks.append(ids)
    return tasks, op_tasks


def simulate3(ops, gpu, K=3, page=64 * 1024, attn_eff=0.8, t_task=None, trace=False):
    n_sm = gpu.n_sm
    t_task = gpu.t_task if t_task is None else t_task
    tasks, op_tasks = build_tasks(ops, gpu, attn_eff)
    n = len(tasks)
    op_left = [len(x) for x in op_tasks]
    op_done = [None] * len(ops)
    nopf = [bool(o.get("nopf")) for o in ops]
    queues = [[] for _ in range(n_sm)]
    for i, t in enumerate(tasks):
        queues[t.sm].append(i)
    qhead = [0] * n_sm
    cap = dict(tc=gpu.tc_flops_fp32acc / n_sm, cuda=gpu.cuda_flops / n_sm,
               issue=4 * gpu.clock_hz, dram=gpu.cap_sm)
    pool = gpu.eta_stream * gpu.dram_peak
    # warp-instructions per unit of work (fitted by profiling/fit_hw.py from the pipe-mix microbenchmark)
    ic, it, ib = getattr(gpu, "iss_cuda", 1 / 64), getattr(gpu, "iss_tc", 1 / 4096), getattr(gpu, "iss_byte", 1 / 512)
    running = [[] for _ in range(n_sm)]     # active (incl. setup delay) task ids
    pf_out = [0.0] * n_sm                   # prefetched bytes held per SM
    pf_flow = {}                            # sm -> task id being prefetched
    busy = dict(tc=0.0, cuda=0.0, dram=0.0, issue=0.0)
    t = 0.0
    done_n = 0

    def ready_time(i):
        tk = tasks[i]
        tm, cross = 0.0, False
        for kind, d in tk.deps:
            if kind == "o":
                if op_done[d] is None:
                    return None
                tm = max(tm, op_done[d]); cross = True
            else:
                if tasks[d].done is None:
                    return None
                tm = max(tm, tasks[d].done)
                cross = cross or tasks[d].sm != tk.sm
        return tm + (gpu.t_sync if cross else 0.0)

    def try_start(sm):
        """Fill free lanes with ready tasks from the SM queue window (out-of-order within window)."""
        q = queues[sm]
        while qhead[sm] < len(q) and tasks[q[qhead[sm]]].state == "fin":
            qhead[sm] += 1
        win = 0
        k = qhead[sm]
        while len(running[sm]) < K and k < len(q) and win < 24:
            i = q[k]
            tk = tasks[i]
            if tk.state == "wait":
                rt = ready_time(i)
                if rt is not None and rt <= t + 1e-15:
                    tk.state = "setup"
                    tk.t0 = t
                    tk.delay_end = t + t_task
                    pf_out[sm] -= tk.pf
                    if pf_flow.get(sm) == i:
                        del pf_flow[sm]
                    running[sm].append(i)
            k += 1
            win += 1

    def next_pf(sm):
        if sm in pf_flow or page <= 0:
            return
        q = queues[sm]
        k = qhead[sm]
        while k < len(q) and k < qhead[sm] + 32:
            i = q[k]
            tk = tasks[i]
            if tk.state == "wait" and tk.W > 0 and tk.pf < min(tk.W, page) - 1 and not nopf[tk.op]:
                if pf_out[sm] + 1 < page:
                    pf_flow[sm] = i
                return
            k += 1

    for sm in range(n_sm):
        try_start(sm); next_pf(sm)

    while done_n < n:
        # ---- active flows: running tasks in 'run' state + prefetch flows
        act = [i for sm in range(n_sm) for i in running[sm] if tasks[i].state == "run"]
        pfs = list(pf_flow.items())
        na, npf = len(act), len(pfs)
        rates = np.zeros(na + npf)
        if na + npf:
            sms = np.array([tasks[i].sm for i in act] + [sm for sm, _ in pfs])
            rem = np.array([1 - tasks[i].prog for i in act] + [0.0] * npf)
            D = np.zeros((na + npf, 4))     # demand per unit progress: dram, tc, cuda, issue
            for r, i in enumerate(act):
                tk = tasks[i]
                b = max(0.0, tk.B - tk.pf)
                D[r] = (b, tk.Ft, tk.Fc, tk.Fc * ic + tk.Ft * it + b * ib)
            for r, (sm, i) in enumerate(pfs):
                tk = tasks[i]
                b = max(1.0, min(tk.W, page) - tk.pf, 1.0)
                D[na + r] = (b, 0, 0, b * ib)
            C = np.array([cap["dram"], cap["tc"], cap["cuda"], cap["issue"]])
            use = D > 0
            # initial equal shares per SM per resource
            S = np.zeros_like(D)
            for c in range(4):
                cnt = np.bincount(sms, weights=use[:, c].astype(float), minlength=n_sm)
                S[:, c] = np.where(use[:, c], C[c] / np.maximum(cnt[sms], 1), 0)
            for _ in range(4):
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(use, S / np.where(D > 0, D, 1), np.inf)
                rho = ratio.min(axis=1)
                # global DRAM pool
                dr = rho * D[:, 0]
                tot = dr.sum()
                if tot > pool:
                    rho = rho * np.where(D[:, 0] > 0, pool / tot, 1.0)
                used = rho[:, None] * D
                for c in range(4):
                    u = np.bincount(sms, weights=used[:, c], minlength=n_sm)
                    spare = C[c] - u
                    binding = use[:, c] & np.isclose(ratio[:, c], rho, rtol=1e-6)
                    nb = np.bincount(sms, weights=binding.astype(float), minlength=n_sm)
                    S[:, c] = np.where(binding, used[:, c] + spare[sms] / np.maximum(nb[sms], 1),
                                       np.where(use[:, c], used[:, c], 0))
            rates = rho
            # DRAM pool final clamp
            tot = (rates * D[:, 0]).sum()
            if tot > pool:
                rates = rates * np.where(D[:, 0] > 0, pool / tot, 1.0)
        # ---- next event
        dt = math.inf
        for r, i in enumerate(act):
            if rates[r] > 0:
                dt = min(dt, (1 - tasks[i].prog) / rates[r])
        for r, (sm, i) in enumerate(pfs):
            if rates[na + r] > 0:
                tk = tasks[i]
                dt = min(dt, (min(tk.W, page) - tk.pf) / (rates[na + r] * D[na + r, 0]))
        for sm in range(n_sm):
            for i in running[sm]:
                if tasks[i].state == "setup":
                    dt = min(dt, tasks[i].delay_end - t)
            # pending ready times in window
            q = queues[sm]
            if len(running[sm]) < K:
                for k in range(qhead[sm], min(len(q), qhead[sm] + 24)):
                    i = q[k]
                    if tasks[i].state == "wait":
                        rt = ready_time(i)
                        if rt is not None and rt > t:
                            dt = min(dt, rt - t)
        if dt == math.inf:
            raise RuntimeError("deadlock")
        dt = max(dt, 0.0)
        # ---- utilisation accounting
        if na + npf:
            used = rates[:, None] * D
            busy["dram"] += used[:, 0].sum() * dt
            busy["tc"] += used[:, 1].sum() * dt
            busy["cuda"] += used[:, 2].sum() * dt
            busy["issue"] += used[:, 3].sum() * dt
        t += dt
        # ---- advance
        for r, i in enumerate(act):
            tasks[i].prog += rates[r] * dt
        for r, (sm, i) in enumerate(pfs):
            tasks[i].pf += rates[na + r] * D[na + r, 0] * dt
            pf_out[sm] += rates[na + r] * D[na + r, 0] * dt
            if tasks[i].pf >= min(tasks[i].W, page) - 1:
                del pf_flow[sm]
        for sm in range(n_sm):
            for i in list(running[sm]):
                tk = tasks[i]
                if tk.state == "setup" and tk.delay_end <= t + 1e-15:
                    tk.state = "run"
                    if tk.B - tk.pf <= 0 and tk.Ft == 0 and tk.Fc == 0:
                        tk.prog = 1.0
                if tk.state == "run" and tk.prog >= 1 - 1e-9:
                    tk.state = "fin"
                    tk.done = t
                    running[sm].remove(i)
                    done_n += 1
                    op_left[tk.op] -= 1
                    if op_left[tk.op] == 0:
                        op_done[tk.op] = t
        for sm in range(n_sm):
            try_start(sm)
            next_pf(sm)
    util = dict(dram=busy["dram"] / (t * gpu.dram_peak), tc=busy["tc"] / (t * gpu.tc_flops_fp32acc),
                cuda=busy["cuda"] / (t * gpu.cuda_flops), issue=busy["issue"] / (t * cap["issue"] * n_sm))
    res = dict(time=t, util=util)
    if trace:
        res["op_done"] = op_done
        res["tasks"] = [(tk.op, tk.sm, tk.t0, tk.done) for tk in tasks]
    return res
