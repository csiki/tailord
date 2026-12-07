"""Build the gpuviz bundle (webapp data) from a capture directory (scripts/gpuviz/capture.py).

For every scenario (decode plain step, decode MTP-3 cycle, prefill):
  * kernel launches with timing from the CLEAN (un-instrumented) nsys run, launch config from nsys,
  * CTA placement (smid, start, end) from the TRACED run (PTX probe), time-scaled into the clean launch window;
    kernels that cannot be traced (cuBLAS, aten) get a synthesized placement (round-robin waves) flagged as such,
  * op labels (StepOp for decode, NVTX module/op stack for prefill),
  * resources per launch: DRAM bytes (byte model / shapes), FLOPs, SASS-derived dynamic warp-instruction cycles
    per pipe per CTA (Triton kernels), per-source-line instruction mix,
  * whole-GPU utilisation timeline (binned).
Every quantity carries an evidence tag: measured | derived | estimated.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import hw as HW
from . import nsys_io as N
from . import sass as S

ROOT = Path(__file__).resolve().parents[2]
SMS = 84

FAMILY_RULES = [
    (r"(^|\.)(in_proj|out_proj|gate_up|down|fc)$", "dense_proj"),
    (r"(^|\.)lm_head$", "lm_head"),
    (r"(^|\.)attn$", "attn"), (r"(^|\.)gdn$", "gdn"),
    (r"\.(moe_up|moe_down|moe_layer|moe_route|router|topk|combine)$", "moe"),
    (r"^embed$", "embed"),
]
FAMILY_COLORS = {"dense_proj": "#4f8cff", "lm_head": "#a46bff", "attn": "#ff9f43", "gdn": "#2ed59a",
                 "embed": "#36c5d8", "misc": "#8a94a6", "norm": "#c9b458", "gemm": "#4f8cff", "elementwise": "#8a94a6",
                 "copy": "#d0748c", "conv": "#7bd389", "attn_prefill": "#ff9f43", "gdn_prefill": "#2ed59a",
                 "draft": "#f368e0", "moe": "#e2725b", "moe_prefill": "#e2725b", "idle": "#20242c"}


def family_of(op: str, part: str = "", kernel: str = "") -> str:
    if op.startswith("mtp"):
        if re.search(r"lm_head", op):
            return "draft"
        return "draft"
    for pat, fam in FAMILY_RULES:
        if re.search(pat, op):
            return fam
    return "misc"


def occupancy(threads: int, regs: int, smem: int) -> dict:
    warps = max(1, math.ceil(threads / 32))
    lim_w = 48 // warps
    regs_warp = math.ceil(max(regs, 1) * 32 / 256) * 256
    lim_r = 65536 // (regs_warp * warps) if regs else 16
    smem_cta = (math.ceil(smem / 128) * 128 + 1024) if smem else 0
    lim_s = (102400 // smem_cta) if smem_cta else 16
    n = max(1, min(16, lim_w, lim_r, lim_s))
    lim = min((("warps", lim_w), ("regs", lim_r), ("smem", lim_s), ("ctas", 16)), key=lambda x: x[1])[0]
    return {"ctas_per_sm": n, "limiter": lim, "warps_per_cta": warps, "occupancy": n * warps / 48}


# ------------------------------------------------------------------------------------------------ shapes (prefill)
def weight_shapes(cfg: dict) -> dict:
    """name suffix -> (N, K) for the Qwen3.5 dense family (HF config)."""
    t = cfg.get("text_config", cfg)
    d = t["hidden_size"]
    f = t.get("intermediate_size") or t.get("shared_expert_intermediate_size") or t.get("moe_intermediate_size")
    nk, nv, dk, dv = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], \
        t["linear_value_head_dim"]
    H, Hk, D = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    gate = 2 if t.get("attn_output_gate") else 1
    return {"in_proj_qkv": (2 * nk * dk + nv * dv, d), "in_proj_z": (nv * dv, d), "in_proj_b": (nv, d),
            "in_proj_a": (nv, d), "out_proj": (d, nv * dv), "q_proj": (H * D * gate, d), "k_proj": (Hk * D, d),
            "v_proj": (Hk * D, d), "o_proj": (d, H * D), "w_gate": (f, d), "w_up": (f, d), "w_down": (d, f),
            "gate_proj": (f, d), "up_proj": (f, d), "down_proj": (d, f), "lm_head": (t["vocab_size"], d),
            "embed": (t["vocab_size"], d), "fc": (d, 2 * d)}


def fmt_shapes(sh):
    ins = " ".join("x".join(map(str, t)) + ":" + d.replace("float", "f").replace("bfloat", "bf") for t, d in
                   sh.get("in_shapes", [])[:3])
    outs = " ".join("x".join(map(str, t)) for t, _ in sh.get("out_shapes", [])[:2])
    return f"{ins} -> {outs}"


# ------------------------------------------------------------------------------------------------ SASS cache
class SassDB:
    def __init__(self, cap: Path, kernels: dict):
        self.cap, self.k = cap, kernels
        self._an = {}

    def path(self, kid: int):
        name = self.k[str(kid)]["name"]
        p = self.cap / "cubin" / f"{kid:04d}_{name[:80]}.cubin"
        return p if p.exists() else None

    def analysis(self, kid: int):
        if kid not in self._an:
            p = self.path(kid)
            self._an[kid] = S.analyze(p) if p else None
        return self._an[kid]


# ------------------------------------------------------------------------------------------------ helpers
def segment_trace(rec):
    """Split trace records into launches. Launches of different kernels may overlap slightly in time, so records
    are assigned per kernel id: a record joins the open launch of its kid unless its cta id was already seen there
    or that launch is complete (then a new launch opens). Launches are returned in order of first CTA start."""
    rec = rec[np.argsort(rec["t0"], kind="stable")]
    open_l = {}
    launches = []
    for i in range(len(rec)):
        kid = int(rec["kid"][i])
        c = int(rec["cta"][i])
        L = open_l.get(kid)
        if L is None or c in L["seen"] or len(L["idx"]) >= L["n"]:
            L = {"n": int(rec["ncta"][i]), "seen": set(), "idx": [], "t": float(rec["t0"][i])}
            open_l[kid] = L
            launches.append(L)
        L["seen"].add(c)
        L["idx"].append(i)
    launches.sort(key=lambda L: L["t"])
    return [rec[np.array(L["idx"])] for L in launches]


def trace_launches_for(kern_seq, segs_iter, kj):
    """Pair Triton kernels of a nsys kernel sequence with consecutive trace segments."""
    res = []
    for k in kern_seq:
        if k["name"] in kj["names"]:
            seg = next(segs_iter)
            assert kj["by_kid"][int(seg["kid"][0])] == k["name"], (k["name"], kj["by_kid"][int(seg["kid"][0])])
            res.append(seg)
        else:
            res.append(None)
    return res


def pick_median(steps, skip=2):
    cand = steps[skip:-1] if len(steps) > skip + 2 else steps
    d = [s[-1]["end"] - s[0]["start"] for s in cand]
    o = int(np.argsort(d)[len(d) // 2])
    return cand[o], float(np.median(d))


# ------------------------------------------------------------------------------------------------ main builder
class Builder:
    def __init__(self, cap: Path):
        self.cap = Path(cap)
        self.meta = json.loads((self.cap / "meta.json").read_text())
        kraw = json.loads((self.cap / "kernels.json").read_text())
        self.kj = {"names": {v["name"] for v in kraw.values()}, "by_kid": {int(k): v["name"] for k, v in kraw.items()},
                   "raw": kraw}
        self.sass = SassDB(self.cap, kraw)
        self.tr = N.load(self.cap / "profile.sqlite")
        self.cl = N.load(self.cap / "clean" / "profile.sqlite") if (self.cap / "clean" / "profile.sqlite").exists() \
            else self.tr
        self.hw = HW.export()
        self.clock_mhz = self._clock()
        cfgp = Path(self.meta["model"]) / "config.json"
        self.cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
        self.shapes = weight_shapes(self.cfg) if self.cfg else {}
        self.sources = defaultdict(set)
        self.dispatch_perm = self._dispatch_perm()

    def _clock(self):
        m = re.search(r"(\d+) MHz", self.meta.get("clocks_start", ""))
        return float(m.group(1)) if m else 1860.0

    def _dispatch_perm(self):
        p = ROOT / "data/gpuviz/topo/layout.json"
        if p.exists():
            t = json.loads(p.read_text())
            if "dispatch_order" in t:
                return t["dispatch_order"]
        return list(range(SMS))

    # ---------------------------------------------------------------- decode programs
    def _program_ops(self):
        """pkey -> [(op_index, op_name, kernel_names...)] from the map phase (traced sqlite, NVTX 'op:' ranges)."""
        kern, api, nv = self.tr
        progs = {}
        for pkey in self.meta["programs"]:
            w = N.window(kern, nv, f"map:{pkey}")
            lab = N.label_kernels(w, api, nv, "op:")
            seq = []
            for k in w:
                st = lab.get(k["corr"])
                if not st:
                    continue
                parts = st[-1].split(":")
                seq.append((int(parts[2]), ":".join(parts[3:]), k["name"]))
            progs[pkey] = seq
        return progs

    def decode(self, cfg: str, label: str):
        kern, api, nv = self.tr
        ckern, capi, cnv = self.cl
        progs = self._program_ops()
        tw = N.window(kern, nv, f"run:{cfg}")
        tsteps = N.split_graph_steps(tw)
        csteps = N.split_graph_steps(N.window(ckern, cnv, f"run:{cfg}"))
        # most frequent graph (the steady-state cycle)
        gcount = defaultdict(int)
        for s in csteps:
            gcount[len(s)] += 1
        L = max(gcount, key=gcount.get)
        csel, cmed = pick_median([s for s in csteps if len(s) == L])
        # traced: segment the whole run's trace, pair with every traced kernel, pick the middle step of length L
        rec = np.load(self.cap / f"trace_run_{cfg}.npy")
        segs = iter(segment_trace(rec))
        tpairs = [trace_launches_for(s, segs, self.kj) for s in tsteps]
        cand = [i for i, s in enumerate(tsteps) if len(s) == L]
        ti = cand[len(cand) // 2]
        tsel, tseg = tsteps[ti], tpairs[ti]
        names = [k["name"] for k in csel]
        # which program?
        best, bscore = None, -1
        for pkey, seq in progs.items():
            if not pkey.startswith(cfg + "|"):
                continue
            pn = [x[2] for x in seq]
            sc = sum(a == b for a, b in zip(pn, names)) - abs(len(pn) - len(names))
            if sc > bscore:
                best, bscore = pkey, sc
        seq = progs[best]
        pops = {o["i"]: dict(o) for o in self.meta["programs"][best]}
        self._moe_rescale(pops)
        assert len(seq) == len(names), (len(seq), len(names), best)
        traced_step_ms = (tsel[-1]["end"] - tsel[0]["start"]) / 1e6
        sc = {"id": f"decode_{cfg}", "label": label, "kind": "decode", "program": best,
              "tokens_per_cycle": self._tok_per_cycle(cfg), "depth": self.meta["depth"],
              "step_ms_clean": cmed / 1e6, "step_ms_traced": traced_step_ms,
              "probe_overhead": traced_step_ms / (cmed / 1e6) - 1}
        t_base = csel[0]["start"]
        launches = []
        for j, (ck, tk, ts, (oi, oname, kname)) in enumerate(zip(csel, tsel, tseg, seq)):
            assert ck["name"] == kname == tk["name"], (j, ck["name"], kname)
            op = pops[oi]
            launches.append(self._launch(j, ck, tk, ts, t_base, op_name=oname, layer=op["layer"], kind=op["kind"],
                                         op_bytes=op["bytes"], op_index=oi))
            if "moe_used" in op:
                launches[-1]["moe_used"] = op["moe_used"]
        self._assign_op_bytes(launches)
        return self._finish(sc, launches)

    def _moe_rescale(self, pops):
        """StepOp byte models of routed-expert ops assume k experts per step. With T > 1 tokens (MTP verify) the
        union of experts is larger, and it varies per step: use the count the routing of the mapping step really
        selected (capture records `moe_used` after every top-k op)."""
        t = self.cfg.get("text_config", self.cfg)
        k = t.get("num_experts_per_tok")
        if not k:
            return
        used = {o["layer"]: o["moe_used"] for o in pops.values() if "moe_used" in o}
        for o in pops.values():
            if o["kind"] != "moe" or not o["name"].endswith((".moe_up", ".moe_down", ".moe_layer")):
                continue
            u = used.get(o["layer"])
            if u is None:
                continue
            o["bytes"] = o["bytes"] * (1 + u) / (1 + k)
            o["moe_used"] = u

    def _tok_per_cycle(self, cfg):
        ph = self.cl[0]
        m = json.loads((self.cap / "clean" / "meta.json").read_text()) if (self.cap / "clean" / "meta.json").exists() \
            else self.meta
        p = m["phases"].get(f"run:{cfg}", {})
        try:
            return float(p["gen"]) / float(p["cycles"])
        except Exception:  # noqa: BLE001
            return 1.0

    # ---------------------------------------------------------------- prefill
    def prefill(self, label: str):
        kern, api, nv = self.tr
        ckern, capi, cnv = self.cl
        tw = N.window(kern, nv, "phase:prefill")
        cw = N.window(ckern, cnv, "phase:prefill")
        n = min(len(tw), len(cw))
        tw, cw = tw[:n], cw[:n]
        assert [k["name"] for k in tw] == [k["name"] for k in cw], "prefill kernel sequences differ"
        lab = N.label_kernels(tw, api, nv, "pf:|pfm:|phase:")
        rec = np.load(self.cap / "trace_prefill.npy")
        segs = iter(segment_trace(rec))
        tseg = trace_launches_for(tw, segs, self.kj)
        T = self.meta["depth"]
        self._pf_shapes = self._shape_map(cw)
        sc = {"id": "prefill", "label": label, "kind": "prefill", "tokens": T,
              "step_ms_clean": (cw[-1]["end"] - cw[0]["start"]) / 1e6,
              "step_ms_traced": (tw[-1]["end"] - tw[0]["start"]) / 1e6}
        sc["probe_overhead"] = sc["step_ms_traced"] / sc["step_ms_clean"] - 1
        t_base = cw[0]["start"]
        syncs = self._host_syncs(self.cap / "clean" / "profile.sqlite" if (self.cap / "clean").exists()
                                 else self.cap / "profile.sqlite", cw)
        launches = []
        for j, (ck, tk, ts) in enumerate(zip(cw, tw, tseg)):
            st = lab.get(tk["corr"], [])
            layer, part, opname = -1, "", ""
            for s in st:
                m = re.match(r"pfm:L(\d+)\.(\w+)", s)
                if m:
                    layer, part = int(m.group(1)), m.group(2)
            inner = [s for s in st if s.startswith("pf:")]
            if inner:
                opname = inner[-1][3:]
            self._pf_cur_shape = self._pf_shapes[j] if self._pf_shapes else None
            launches.append(self._launch(j, ck, tk, ts, t_base, op_name=self._pf_name(layer, part, opname, ck),
                                         layer=layer, kind="prefill", op_bytes=None, op_index=None,
                                         pf=(opname, part, T)))
        for L, sy in zip(launches, syncs):
            L["sync_before"] = bool(sy)
        sc["n_host_syncs"] = int(sum(syncs))
        if self._pf_shapes is not None:
            n_ok = sum(x is not None for x in self._pf_shapes)
            sc["shapes_matched"] = n_ok
            print(f"  prefill: {n_ok}/{len(launches)} kernels matched to exact aten op shapes", flush=True)
        return self._finish(sc, launches)

    def _host_syncs(self, db, cw):
        """Per kernel: did the host block on the GPU (cudaStreamSynchronize / device-to-host copy, e.g. `.item()`)
        between the previous kernel's launch call and this one's? After such a sync the queue is empty and the GPU
        waits for the host -> idle gaps in the eager prefill (part of the program, so a simulator input)."""
        import sqlite3
        con = sqlite3.connect(str(db))
        api = dict(con.execute("SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchall())
        sy = [r[0] for r in con.execute(
            "SELECT r.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId "
            "WHERE s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaDeviceSynchronize%'").fetchall()]
        sy += [r[0] for r in con.execute(
            "SELECT r.start FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
            "ON r.correlationId = m.correlationId WHERE m.copyKind = 2").fetchall()]
        con.close()
        sy = np.sort(np.array(sy, dtype=np.int64)) if sy else np.zeros(0, np.int64)
        out = [False] * len(cw)
        prev = None
        for j, k in enumerate(cw):
            a = api.get(k["corr"])
            if a is None:
                continue
            if prev is not None and len(sy):
                i = np.searchsorted(sy, prev, side="right")
                out[j] = i < len(sy) and sy[i] < a
            prev = a
        return out

    def _shape_map(self, cw):
        """Per clean prefill kernel: the aten op (exact shapes, bytes, standalone time) that launched it, from the
        shapes pass (scripts/gpuviz/shapes.py), aligned by kernel-name sequence. None where unmatched."""
        d = self.cap / "shapes"
        if not (d / "profile.sqlite").exists() or not (d / "shapes.json").exists():
            return None
        import difflib
        ops = json.loads((d / "shapes.json").read_text())["ops"]
        kern, api, nv = N.load(d / "profile.sqlite")
        w = N.window(kern, nv, "phase:prefill")
        lab = N.label_kernels(w, api, nv, "at:")
        sk = []
        for k in w:
            st = lab.get(k["corr"])
            sk.append(int(st[-1][3:]) if st else None)   # innermost aten op
        # kernels per aten op: bytes are split evenly over the op's kernels
        per_op = defaultdict(int)
        for i in sk:
            if i is not None:
                per_op[i] += 1
        a = [k["name"] for k in cw]
        b = [k["name"] for k in w]
        out = [None] * len(cw)
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        for blk in sm.get_matching_blocks():
            for t in range(blk.size):
                oi = sk[blk.b + t]
                if oi is None:
                    continue
                e = dict(ops[oi])
                e["n_kernels"] = per_op[oi]
                out[blk.a + t] = e
        return out

    def _pf_name(self, layer, part, opname, k):
        base = opname.split(":")[0] if opname else ""
        w = opname.split(":")[1].split(".")[-1] if ":" in opname else ""
        if layer < 0:
            return (w or base or "host") if (w or base) else "other"
        sub = w or base or "torch"
        return f"L{layer}.{part}.{sub}"

    # ---------------------------------------------------------------- launches
    def _launch(self, j, ck, tk, seg, t_base, op_name, layer, kind, op_bytes, op_index, pf=None):
        grid = ck["grid"]
        ncta = grid[0] * grid[1] * grid[2]
        threads = ck["block"][0] * ck["block"][1] * ck["block"][2]
        occ = occupancy(threads, ck["regs"], ck["smem"])
        t0, t1 = ck["start"] - t_base, ck["end"] - t_base
        L = {"i": j, "kernel": ck["name"], "op": op_name, "layer": layer, "kind": kind, "op_index": op_index,
             "t0": t0, "t1": t1, "dur": t1 - t0, "grid": list(grid), "block": list(ck["block"]), "threads": threads,
             "regs": ck["regs"], "smem": ck["smem"], "ncta": ncta, **occ,
             "waves": ncta / (SMS * occ["ctas_per_sm"]), "traced": seg is not None,
             "dur_traced": tk["end"] - tk["start"], "op_bytes": op_bytes}
        # CTA placement
        if seg is not None:
            st = seg["t0"].astype(np.float64)
            en = seg["t1"].astype(np.float64)
            s0, s1 = st.min(), en.max()
            span = max(s1 - s0, 1.0)
            tdur = tk["end"] - tk["start"]
            cdur = ck["end"] - ck["start"]
            lead_tr = max(0.0, tdur - span)
            scale = max(0.2, min(1.5, (cdur - lead_tr) / span)) if cdur > lead_tr else cdur / span
            lead = max(0.0, (cdur - span * scale) * 0.5)
            L["_cta"] = (seg["smid"].astype(np.uint8), t0 + lead + (st - s0) * scale, t0 + lead + (en - s0) * scale,
                         seg["cta"].astype(np.uint32))
            L["kid"] = int(seg["kid"][0])
            L["cta_scale"] = scale
        else:
            L["_cta"] = self._synth(ncta, occ["ctas_per_sm"], t0, t1)
            L["kid"] = None
        L["family"] = self._family(L, pf)
        gen = re.sub(r"^L\d+\.", "L*.", op_name or "")
        key = (op_index, op_name) if pf is None else (layer, op_name, getattr(self, "_pf_inst", 0))
        if key != getattr(self, "_seq_key", None):
            self._seq_key, self._seq_n = key, 0
        else:
            self._seq_n += 1
        L["op_generic"], L["op_seq"] = gen, self._seq_n
        if pf is not None:
            self._pf_resources(L, pf)
        return L

    def _synth(self, ncta, per_sm, t0, t1):
        slots = SMS * per_sm
        waves = max(1, math.ceil(ncta / slots))
        ramp = min(500.0, 0.05 * (t1 - t0))
        if waves > 4 or ncta > 20000:  # merged: one segment per busy (SM, slot)
            n = min(ncta, slots)
            idx = np.arange(n)
            sm = np.array([self.dispatch_perm[i % SMS] for i in idx], dtype=np.uint8)
            return sm, np.full(n, t0 + ramp * 0.5), np.full(n, t1 - ramp * 0.5), idx.astype(np.uint32)
        idx = np.arange(ncta)
        wv = idx // slots
        d = (t1 - t0 - ramp) / waves
        sm = np.array([self.dispatch_perm[i % SMS] for i in idx], dtype=np.uint8)
        s = t0 + ramp * 0.5 + wv * d
        return sm, s, s + d, idx.astype(np.uint32)

    def _family(self, L, pf):
        if pf is None:
            return family_of(L["op"])
        k = L["kernel"]
        op = pf[0]
        if op.startswith("linear") or re.search(r"gemm|Kernel2|qgemm", k):
            return "gemm"
        if "moe" in op or "moe" in k or "expert" in op:
            return "moe_prefill"
        if "attn" in op or "attn_prefill" in k:
            return "attn_prefill"
        if "gdn" in op or re.search(r"chunk|l2norm|recompute_w_u|delta", k):
            return "gdn_prefill"
        if "conv" in op or "conv" in k:
            return "conv"
        if re.search(r"Cat|copy|Copy|gather|index", k):
            return "copy"
        if "norm" in op or "reduce" in k:
            return "norm"
        if op.startswith("lm_head"):
            return "lm_head"
        return "elementwise"

    def _assign_op_bytes(self, launches):
        by_op = defaultdict(list)
        for L in launches:
            by_op[(L["op_index"], L["op"])].append(L)
        for _, ls in by_op.items():
            b = ls[0]["op_bytes"] or 0.0
            main = max(ls, key=lambda x: x["dur"])
            for L in ls:
                L["bytes"] = b if L is main else 0.0
                L["bytes_src"] = ("derived (StepOp byte model: weights + KV/state" +
                                  (f"; {L['moe_used']} routed experts + shared used this step)" if "moe_used" in L
                                   else ")")) if b else "none"
                L["flops"] = 0.0
            for L in ls:
                self._sass_resources(L)

    def _pf_resources(self, L, pf):
        opname, part, T = pf
        k = L["kernel"]
        b, fl, src = 0.0, 0.0, "estimated"
        is_gemm = bool(re.search(r"gemm|Kernel2|s1688|s16816|gemv|qgemm", k))
        key = (L["layer"], part, opname)
        if key != getattr(self, "_pf_key", None):
            self._pf_key, self._pf_gemm = key, 0
        wname = None
        base = opname.split(":")[0]
        if base in ("linear", "lm_head") and ":" in opname:
            wname = opname.split(":")[1].split(".")[-1]
        elif base == "swiglu" and is_gemm:
            wname = ("w_gate", "w_up", "w_down")[min(self._pf_gemm, 2)]
        if is_gemm:
            self._pf_gemm += 1
        t = self.cfg.get("text_config", self.cfg)
        if is_gemm and "moe" in opname and t.get("num_experts") and not wname:
            # grouped routed-expert GEMMs: gate+up (N = 2 f) then down (K = f), T x top-k rows in total
            kk, fm, dm = t["num_experts_per_tok"], t["moe_intermediate_size"], t["hidden_size"]
            first = (self._pf_gemm - 1) % 2 == 0
            Nn, Kk = (2 * fm, dm) if first else (dm, fm)
            fl = 2.0 * T * kk * Nn * Kk
            src_fl = f"derived (grouped expert GEMM {T}x{kk} rows x {Nn}x{Kk}, {'gate/up' if first else 'down'})"
        else:
            src_fl = None
        if wname and is_gemm and self.shapes.get(wname):
            Nn, Kk = self.shapes[wname]
            rows = 1 if base == "lm_head" else T
            b = Nn * Kk * 2 + rows * (Nn + Kk) * 2
            fl = 2.0 * rows * Nn * Kk
            src = f"derived (GEMM {rows}x{Nn}x{Kk} from NVTX op + config)"
        elif base == "conv_prefill" and t:
            cd = 2 * t["linear_num_key_heads"] * t["linear_key_head_dim"] + \
                t["linear_num_value_heads"] * t["linear_value_head_dim"]
            if "Cat" in k:
                b, src = 2.0 * T * cd * 2, "derived (cat of conv state + x: read+write T x conv_dim fp16)"
            elif "conv1D" in k:
                b, src = 2.0 * T * cd * 2, "derived (depthwise conv: read+write T x conv_dim fp16)"
                fl = 2.0 * T * cd * t["linear_conv_kernel_dim"]
        sh = getattr(self, "_pf_cur_shape", None)
        if sh is not None and sh.get("triton") and not (wname and is_gemm) and b == 0.0:
            # Triton kernel (FLA chunk kernels, norms, ...): every tensor argument read or written once
            nk = max(1, sh.get("n_kernels", 1))
            b = sh["tensor_arg_bytes"] / nk
            src = f"estimated (sum of the {len(sh['arg_shapes'])} tensor arguments of {sh['name'][7:]}, exact shapes)"
        if sh is not None and L.get("kid") is None and "bytes_read" in sh:
            nk = max(1, sh.get("n_kernels", 1))
            if sh["name"] in ("mm", "bmm", "addmm") and len(sh.get("in_shapes", [])) >= 2:
                sa, sb2 = sh["in_shapes"][-2][0], sh["in_shapes"][-1][0]
                M, K = math.prod(sa[:-1]), sa[-1]
                Nn = sb2[-1]
                fl = 2.0 * M * Nn * K / nk
                src = f"exact (aten {sh['name']} {M}x{K} @ {K}x{Nn}, shapes logged)"
            if not (is_gemm and fl and b):
                b = (sh["bytes_read"] + sh["bytes_written"]) / nk
                src = (f"exact (aten {sh['name']}: {fmt_shapes(sh)}; read {sh['bytes_read']/1e6:.2f} MB + write "
                       f"{sh['bytes_written']/1e6:.2f} MB{'' if nk == 1 else f' over {nk} kernels'})")
            bn = sh.get("bench") or {}
            if "cold_ns" in bn:
                L["bench_cold_ns"] = bn["cold_ns"] / nk
                L["bench_hot_ns"] = bn["hot_ns"] / nk
            L["aten_op"] = sh["name"]
        if b == 0.0:
            thr = L["ncta"] * L["threads"]
            per = 4 if re.search(r"vectorized|unrolled|elementwise", k) else 1
            b = thr * per * 2 * 2.5
            src = "estimated (grid x block x elems/thread x 2 B x ~2.5 tensors)"
        if src_fl:
            src = src + " · FLOPs " + src_fl
        if k == "attn_prefill_kernel" and t:
            H, D = t["num_attention_heads"], t["head_dim"]
            fl = 2.0 * 2 * H * D * T * T / 2
            src = "derived (causal flash attention FLOPs)"
        L["bytes"], L["flops"], L["bytes_src"] = b, fl, src
        self._sass_resources(L, flops=fl)

    def _sass_resources(self, L, flops=0.0):
        """Dynamic warp-instruction counts per CTA by pipe (+ per source line) for traced Triton kernels; for the
        others the tensor/FMA load is derived from FLOPs and the instruction mix is unknown."""
        L["pipes_cta"] = None
        L["lines"] = None
        if L.get("kid") is None:
            if flops > 0:
                fma_per_cta = flops / 2 / L["ncta"]
                L["pipes_cta"] = {"tensor": fma_per_cta / 2048 * 16 / 1.0}  # SMSP-cycles per CTA (HMMA.16816)
                L["pipes_src"] = "derived (FLOPs / tensor rate; instruction mix of closed-source kernel unknown)"
            return
        an = self.sass.analysis(L["kid"])
        if an is None:
            return
        warps = L["warps_per_cta"]
        threads = L["threads"]
        trips = None
        budget = None
        mma_loops = [lp for lp in an["loops"] if lp["pipes"]["tensor"] > 0]
        if L.get("bytes") and not (flops > 0 and mma_loops):
            budget = L["bytes"] / L["ncta"] / threads
        elif flops > 0:
            if mma_loops:
                main = max(mma_loops, key=lambda lp: lp["pipes"]["tensor"])
                per_iter = main["pipes"]["tensor"] * 2 * 2048 * warps  # FLOP per CTA per iteration (m16n8k16)
                trips = {main["id"]: max(1.0, flops / L["ncta"] / per_iter)}
        dyn = S.dynamic(an, budget, trips)
        L["pipes_cta"] = {p: c * warps for p, c in dyn["cycles"].items()}       # SMSP-cycles per CTA
        L["instr_cta"] = {p: c * warps for p, c in dyn["pipes"].items()}        # warp-instructions per CTA
        # split: instructions in repeated loops (trips > 1, overlap with the streamed loads) vs the serial rest
        # (prologue / epilogue / once-through loops, which a CTA executes before or after its stream)
        rep = sum(wi for x, wi in zip(an["instrs"], dyn["w"]) if wi > 1.0 + 1e-6)
        L["instr_loop_cta"] = float(rep * warps)
        L["instr_rest_cta"] = float((dyn["total"] - rep) * warps)
        L["pipes_src"] = "derived (SASS of the exact binary x loop trips solved from " + \
            ("DRAM bytes" if budget else ("FLOPs" if trips else "static counts, loops x1")) + ")"
        L["trips"] = {str(k): round(v, 2) for k, v in dyn["trips"].items()}
        # bytes a CTA has in flight per main-loop iteration (loads issued before their first use): Little's law input
        lps = an["loops"]
        if lps:
            use_stream = any(l["stream_bytes_per_thread"] > 0 for l in lps)
            k = "stream_bytes_per_thread" if use_stream else "ldg_bytes_per_thread"
            main = max(lps, key=lambda l: (l[k], l["n_instr"]))
            L["inflight_cta"] = float(main[k] * threads)
            L["iter_instr_cta"] = float(main["n_instr"] * warps)
        else:
            L["inflight_cta"] = float(sum(S.ld_bytes(x["op"]) for x in an["instrs"] if x["op"].startswith("LDG")) * threads)
        L["sass_regs"] = an["regs"]
        tot = sum(sum(v.values()) for v in dyn["by_line"].values()) or 1.0
        lines = []
        for (f, ln), v in dyn["by_line"].items():
            if f is None or ln is None:
                continue
            s = sum(v.values())
            lines.append([f, ln, round(s / tot, 5), {p: round(x / max(s, 1e-9), 3) for p, x in v.items() if x > 0}])
            self.sources[f].add(ln)
        lines.sort(key=lambda x: -x[2])
        L["lines"] = lines[:60]
        L["loops"] = [{"id": lp["id"], "first_line": lp["first_line"], "n_instr": lp["n_instr"],
                       "trips": round(dyn["trips"].get(lp["id"], 1.0), 2)} for lp in an["loops"]]

    # ---------------------------------------------------------------- finish
    def _finish(self, sc, launches):
        f = self.clock_mhz * 1e6
        t_end = max(L["t1"] for L in launches)
        nb = 2000
        bin_ns = max(100.0, t_end / nb)
        nbins = int(math.ceil(t_end / bin_ns)) + 1
        lanes = {k: np.zeros(nbins) for k in ("dram", "sm_active", "issue", "fma", "fp16", "alu", "xu", "tensor",
                                               "lsu", "warps")}
        cta_sm, cta_s, cta_e, cta_id, cta_l = [], [], [], [], []
        for L in launches:
            sm, s, e, cid = L.pop("_cta")
            L["cta_off"] = int(sum(len(x) for x in cta_sm))
            L["cta_n"] = int(len(sm))
            cta_sm.append(sm), cta_s.append(s.astype(np.float64)), cta_e.append(e.astype(np.float64))
            cta_id.append(cid), cta_l.append(np.full(len(sm), L["i"], np.uint32))
            dur = np.maximum(e - s, 1.0)
            nreal = L["ncta"]
            work_scale = nreal / max(len(sm), 1)  # merged synthetic segments carry several CTAs
            # DRAM bytes / CTA spread uniformly over the CTA lifetime
            per_cta_b = (L.get("bytes") or 0.0) / max(nreal, 1) * work_scale
            pc = L.get("pipes_cta") or {}
            ic = L.get("instr_cta") or {}
            self._bin_add(lanes["dram"], s, e, np.full(len(sm), per_cta_b), bin_ns)
            self._bin_add(lanes["sm_active"], s, e, dur * 0 + 1.0, bin_ns, rate=True)
            self._bin_add(lanes["warps"], s, e, dur * 0 + L["warps_per_cta"] * min(1.0, work_scale), bin_ns,
                          rate=True)
            for p in ("fma", "fp16", "alu", "xu", "tensor", "lsu"):
                if pc.get(p):
                    self._bin_add(lanes[p], s, e, np.full(len(sm), pc[p] * work_scale), bin_ns)
            if ic:
                self._bin_add(lanes["issue"], s, e, np.full(len(sm), sum(ic.values()) * work_scale), bin_ns)
            L["util"] = self._launch_util(L, f)
        # normalise lanes
        peak_bw = 1008e9
        tl = {"bin_ns": bin_ns, "n": nbins}
        tl["dram"] = (lanes["dram"] / (bin_ns * 1e-9) / peak_bw)
        tl["sm_active"] = np.zeros(nbins)  # filled below from per-SM occupancy (fraction of SMs with >= 1 CTA)
        occ_slots = lanes["sm_active"]  # sum over CTAs of active fraction in bin
        tl["cta_slots"] = occ_slots
        tl["warps"] = lanes["warps"] / (SMS * 48)
        cyc_bin = f * bin_ns * 1e-9 * SMS * 4  # SMSP-cycles available per bin
        for p in ("fma", "fp16", "alu", "xu", "tensor", "lsu"):
            tl[p] = lanes[p] / cyc_bin
        tl["issue"] = lanes["issue"] / cyc_bin
        # fraction of SMs busy (>= 1 resident CTA) per bin, from per-SM interval union
        sm_all = np.concatenate(cta_sm)
        s_all, e_all = np.concatenate(cta_s), np.concatenate(cta_e)
        busy = np.zeros((SMS, nbins))
        for smid in range(SMS):
            m = sm_all == smid
            if not m.any():
                continue
            iv = sorted(zip(s_all[m], e_all[m]))
            merged = []
            for a, b in iv:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            row = busy[smid]
            for a, b in merged:
                self._bin_add(row, np.array([a]), np.array([b]), np.array([1.0]), bin_ns, rate=True)
        tl["sm_active"] = busy.mean(0)
        tl["sm_busy_bins"] = busy
        sc["clock_mhz"] = self.clock_mhz
        sc["t_total"] = t_end
        sc["n_launches"] = len(launches)
        sc["n_cta"] = int(len(sm_all))
        sc["launches"] = launches
        sc["timeline"] = tl
        sc["_cta"] = (sm_all, s_all, e_all, np.concatenate(cta_id), np.concatenate(cta_l))
        sc["summary"] = self._summary(sc)
        return sc

    @staticmethod
    def _bin_add(lane, s, e, amount, bin_ns, rate=False):
        """Spread `amount` (total over [s, e)) uniformly into bins; rate=True: amount is a level (x time fraction)."""
        s = np.asarray(s, np.float64)
        e = np.maximum(np.asarray(e, np.float64), s + 1e-3)
        amount = np.asarray(amount, np.float64)
        b0 = np.floor(s / bin_ns).astype(np.int64)
        b1 = np.floor((e - 1e-6) / bin_ns).astype(np.int64)
        nmax = len(lane) - 1
        b0 = np.clip(b0, 0, nmax)
        b1 = np.clip(b1, 0, nmax)
        dens = amount / (e - s) if not rate else amount / bin_ns
        same = b0 == b1
        if same.any():
            np.add.at(lane, b0[same], dens[same] * (e[same] - s[same]))
        for i in np.nonzero(~same)[0]:
            a, b = b0[i], b1[i]
            lane[a] += dens[i] * ((a + 1) * bin_ns - s[i])
            lane[b] += dens[i] * (e[i] - b * bin_ns)
            if b > a + 1:
                lane[a + 1:b] += dens[i] * bin_ns

    def _launch_util(self, L, f):
        dur = max(L["dur"], 1.0) * 1e-9
        u = {"dram": (L.get("bytes") or 0.0) / dur / 1008e9}
        pc = L.get("pipes_cta") or {}
        cyc = f * dur * SMS * 4
        for p, v in pc.items():
            u[p] = v * L["ncta"] / cyc
        if L.get("instr_cta"):
            u["issue"] = sum(L["instr_cta"].values()) * L["ncta"] / cyc
        if L.get("flops"):
            u["tensor_flops"] = L["flops"] / dur / (SMS * 512 * 2 * f)
        # SM-time coverage: sum of CTA durations / (resident slots x launch duration)
        return {k: round(float(v), 4) for k, v in u.items()}

    def _summary(self, sc):
        fam = defaultdict(lambda: {"t": 0.0, "n": 0, "bytes": 0.0})
        for L in sc["launches"]:
            d = fam[L["family"]]
            d["t"] += L["dur"]
            d["n"] += 1
            d["bytes"] += L.get("bytes") or 0.0
        tot = sc["t_total"]
        busy = sum(L["dur"] for L in sc["launches"])
        out = {"families": {k: {"t_ns": v["t"], "share": v["t"] / tot, "n": v["n"], "bytes": v["bytes"],
                                "dram_util": v["bytes"] / max(v["t"], 1) / 1008.0} for k, v in fam.items()},
               "gpu_idle_ns": max(0.0, tot - busy), "t_total_ns": tot}
        tl = sc["timeline"]
        out["mean"] = {k: float(np.mean(tl[k])) for k in ("dram", "sm_active", "issue", "fma", "fp16", "alu", "tensor",
                                                          "lsu", "xu", "warps")}
        return out

    # ---------------------------------------------------------------- sources
    def source_snippets(self):
        out = {}
        for f, lines in self.sources.items():
            p = Path(f)
            if not p.exists():
                continue
            txt = p.read_text().splitlines()
            # include each referenced jit function: expand to the enclosing def ... next def
            keep = set()
            for ln in lines:
                a = ln - 1
                while a > 0 and not re.match(r"\s*def ", txt[a]):
                    a -= 1
                while a > 0 and txt[a - 1].strip().startswith("@"):
                    a -= 1
                b = ln
                while b < len(txt) and not re.match(r"(@|def |class )", txt[b]):
                    b += 1
                keep.update(range(a + 1, min(b, a + 400) + 1))
            rel = str(p.relative_to(ROOT)) if str(p).startswith(str(ROOT)) else str(p)
            out[rel] = {"path": f, "lines": {ln: txt[ln - 1] for ln in sorted(keep) if 0 < ln <= len(txt)}}
        return out


def write_bundle(scs, b: Builder, out: Path, model_info: dict):
    out.mkdir(parents=True, exist_ok=True)
    index = {"hw": b.hw, "model": model_info, "family_colors": FAMILY_COLORS, "scenarios": []}
    for sc in scs:
        sm, s, e, cid, li = sc.pop("_cta")
        tl = sc["timeline"]
        busy = tl.pop("sm_busy_bins")
        # binary: smid u8 | start f32 | end f32 | launch u32 | cta u32 ; and per-SM busy map (u8, 0..255)
        fn = f"{sc['id']}.cta.bin"
        with open(out / fn, "wb") as fh:
            fh.write(np.asarray(sm, np.uint8).tobytes())
            pad = (-len(sm)) % 4
            fh.write(b"\0" * pad)
            fh.write(np.asarray(s, np.float32).tobytes())
            fh.write(np.asarray(e, np.float32).tobytes())
            fh.write(np.asarray(li, np.uint32).tobytes())
            fh.write(np.asarray(cid, np.uint32).tobytes())
        (out / f"{sc['id']}.smbusy.bin").write_bytes(np.clip(busy * 255, 0, 255).astype(np.uint8).tobytes())
        sc["cta_file"] = fn
        if sc.get("sim"):
            ssm, ss, se, sid, sli = sc["sim"].pop("_cta")
            sfn = f"{sc['id']}.sim.cta.bin"
            with open(out / sfn, "wb") as fh:
                fh.write(np.asarray(ssm, np.uint8).tobytes())
                fh.write(b"\0" * ((-len(ssm)) % 4))
                fh.write(np.asarray(ss, np.float32).tobytes())
                fh.write(np.asarray(se, np.float32).tobytes())
                fh.write(np.asarray(sli, np.uint32).tobytes())
                fh.write(np.asarray(sid, np.uint32).tobytes())
            sc["sim"]["cta_file"] = sfn
            stl = sc["sim"]["timeline"]
            stl.pop("sm_busy_bins", None)
            for k in list(stl):
                if isinstance(stl[k], np.ndarray):
                    stl[k] = [round(float(x), 4) for x in stl[k]]
        sc["smbusy_file"] = f"{sc['id']}.smbusy.bin"
        for k in list(tl):
            if isinstance(tl[k], np.ndarray):
                tl[k] = [round(float(x), 4) for x in tl[k]]
        (out / f"{sc['id']}.json").write_text(json.dumps(sc, default=_js))
        index["scenarios"].append({"id": sc["id"], "label": sc["label"], "kind": sc["kind"],
                                   "t_total": sc["t_total"], "n_launches": sc["n_launches"], "n_cta": sc["n_cta"]})
    index["sources"] = b.source_snippets()
    (out / "index.json").write_text(json.dumps(index, default=_js))


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(type(o))
