"""Read an nsys sqlite export: kernels (with launch config), runtime API correlation, NVTX ranges."""
from __future__ import annotations

import bisect
import sqlite3
from collections import defaultdict
from pathlib import Path


def load(db: Path):
    con = sqlite3.connect(str(db))
    K = con.execute(
        "SELECT k.start, k.end, k.correlationId, k.graphId, k.graphNodeId, s.value, d.value, k.gridX, k.gridY, "
        "k.gridZ, k.blockX, k.blockY, k.blockZ, k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory, "
        "k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id = k.shortName "
        "LEFT JOIN StringIds d ON d.id = k.demangledName ORDER BY k.start").fetchall()
    kern = [dict(start=r[0], end=r[1], corr=r[2], graph=r[3], node=r[4], name=_short(r[6], r[5]), demangled=r[6] or "",
                 grid=(r[7], r[8], r[9]), block=(r[10], r[11], r[12]), regs=r[13], smem=(r[14] or 0) + (r[15] or 0),
                 stream=r[16]) for r in K]
    rt = con.execute("SELECT start, end, correlationId, globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
    nv = con.execute("SELECT start, end, text, globalTid FROM NVTX_EVENTS WHERE text IS NOT NULL AND end IS NOT NULL"
                     ).fetchall()
    con.close()
    api = {r[2]: dict(start=r[0], end=r[1], tid=r[3]) for r in rt}
    nvtx = [dict(start=r[0], end=r[1], text=r[2], tid=r[3]) for r in nv]
    return kern, api, nvtx


def _short(dem, short):
    """Readable kernel name: nsys shortName unless truncated ('...'), else the demangled name sans args/templates."""
    if short and not short.endswith("...") and short != "?":
        return short
    d = (dem or short or "?")
    d = d.split("(")[0]
    d = d.split("<")[0]
    d = d.replace("void ", "").split("::")[-1]
    return d


def window(kern, nvtx, text):
    rg = [r for r in nvtx if r["text"] == text]
    if not rg:
        return []
    s, e = rg[0]["start"], rg[0]["end"]
    return [k for k in kern if s <= k["start"] <= e + 5_000_000]


def label_kernels(kern, api, nvtx, prefix: str):
    """For every kernel whose launch API call lies inside NVTX ranges starting with `prefix`, return the stack of
    enclosing range texts (outermost first) -> {corr: [texts]}."""
    ranges = sorted([r for r in nvtx if any(r["text"].startswith(p) for p in prefix.split("|"))],
                    key=lambda r: r["start"])
    starts = [r["start"] for r in ranges]
    out = {}
    for k in kern:
        a = api.get(k["corr"])
        if a is None:
            continue
        j = bisect.bisect_right(starts, a["start"]) - 1
        stack = []
        # scan back over ranges that could contain this call (ranges are short; bounded scan)
        jj = j
        while jj >= 0 and jj > j - 64:
            r = ranges[jj]
            if r["start"] <= a["start"] <= r["end"] and r["tid"] == a["tid"]:
                stack.append(r)
            jj -= 1
        if stack:
            stack.sort(key=lambda r: r["start"])
            out[k["corr"]] = [r["text"] for r in stack]
    return out


def split_graph_steps(ks):
    """Split a list of graph-node kernels into replays: a replay starts where graphNodeId restarts at its minimum
    for that graph (node ids are per graph, increasing in capture order)."""
    steps, cur, last = [], [], {}
    mins = defaultdict(lambda: None)
    for k in ks:
        if k["graph"] is None:
            continue
        g = k["graph"]
        mins[g] = k["node"] if mins[g] is None else min(mins[g], k["node"])
    for k in ks:
        if k["graph"] is None:
            continue
        if cur and (k["graph"] != cur[-1]["graph"] or k["node"] <= cur[-1]["node"]):
            steps.append(cur)
            cur = []
        cur.append(k)
    if cur:
        steps.append(cur)
    return steps
