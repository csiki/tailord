"""Data for the 3090 Ti run-scope artifact: simulated decode timelines (per launch, per wave) of selected architectures.

    python scripts/hwopt/viz_data.py -> data/hwopt/arch/viz.json
Per launch: op, layer, family, kernel, t0/t1 (µs), CTAs per SM, waves [offset µs, duration µs, CTAs, CUDA-pipe share per CTA,
tensor-pipe share per CTA, DRAM GB/s per CTA]. Times are the simulator's, scaled by measured/simulated of the parent
(the same calibration Speed.predict uses).
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/hwopt"))
import arch_search as AS  # noqa: E402

FAM = {"dense_proj": "gemv", "gdn": "gdn", "attn": "attn", "lm_head": "head", "draft": "draft", "embed": "misc", "misc": "misc"}


def pick(front):
    f = front.copy()
    out = []
    par = dict(tok_s=193.7, q=43.4)
    a = f[f.tok_s >= par["tok_s"] * 0.995].sort_values("q", ascending=False).iloc[0]
    out.append(("same-speed", "Same speed, smartest", a))
    a = f[f.tok_s >= par["tok_s"] * 1.5].sort_values("q", ascending=False).iloc[0]
    out.append(("x1.5", "1.5× faster, smartest", a))
    a = f[f.q >= par["q"]].sort_values("tok_s", ascending=False).iloc[0]
    out.append(("same-quality", "Same quality, fastest", a))
    a = f.sort_values("q", ascending=False).iloc[0]
    out.append(("max-quality", "Smartest that fits 24 GB", a))
    return out


def run(S, a: AS.Arch, sid):
    D = dict(d=a.d, dff=a.dff, nq=a.nq, nkv=a.nkv, hd=a.hd, nk=a.nk, nv=a.nv, vocab=a.vocab)
    kinds = ["attn" if t == "full_attention" else "gdn" for t in a.layer_types()]
    ls = S.launches_dims(D, kinds, sid)
    pr = S.SIM.simulate_cal(ls, S.P, S.f, False, S.cal)
    c = S.tpl[sid]["meas"] / S.parent_pred[sid]       # calibration to the measured parent
    f = S.f                                            # GHz
    L_out = []
    fam_us = {}
    busy = cuda = tens = 0.0
    tot_bytes = 0.0
    for L, p in zip(ls, pr):
        t0, t1 = p["t0"] * c / 1e3, p["t1"] * c / 1e3
        pc = L.get("pipes_cta") or {}
        b_cta = (L.get("bytes") or 0.0) / max(1, L["ncta"])
        tot_bytes += L.get("bytes") or 0.0
        waves = []
        for off, d, n in p["waves"]:
            d_ns = max(d, 1.0)
            uc = max(pc.get("fma", 0), pc.get("alu", 0), pc.get("fp16", 0)) / (4 * d_ns * f) if pc else 0.0
            ut = pc.get("tensor", 0) / (4 * d_ns * f) if pc else 0.0
            bw = b_cta / d_ns
            waves.append([round(off * c / 1e3, 3), round(d * c / 1e3, 3), int(n), round(uc, 4), round(ut, 4), round(bw, 3)])
            per_sm = min(n, 84)
            busy += per_sm * d * c / 1e3
            cuda += min(1.0, uc * max(1, n / 84)) * per_sm * d * c / 1e3
            tens += min(1.0, ut * max(1, n / 84)) * per_sm * d * c / 1e3
        fam = FAM.get(L.get("family"), "misc")
        fam_us[fam] = fam_us.get(fam, 0) + (t1 - t0)
        L_out.append(dict(op=L["op"], layer=int(L.get("layer", -1)), fam=fam, k=L["kernel"], t0=round(t0, 3), t1=round(t1, 3),
                          cps=int(L["ctas_per_sm"]), ncta=int(L["ncta"]), mb=round((L.get("bytes") or 0) / 1e6, 3), w=waves))
    step = L_out[-1]["t1"]
    tpc = S.tpl[sid]["tpc"]
    return dict(launches=L_out, step_us=round(step, 2), tok_s=round(1e6 * tpc / step, 1), tpc=round(tpc, 3),
                summary=dict(sm_busy=round(busy / (84 * step), 4), cuda=round(cuda / (84 * step), 4), tensor=round(tens / (84 * step), 4),
                             dram_gbs=round(tot_bytes / (step * 1e3), 1), dram_frac=round(tot_bytes / (step * 1e3) / 1008, 4),
                             mb_per_step=round(tot_bytes / 1e6, 1), fam_us={k: round(v, 1) for k, v in fam_us.items()}))


def op_lane(row, key, label, stack="mega", override=None):
    """Lane from the op-level model (scripts/hwopt/opmodel.py, megakernel stack): one persistent-kernel stage per
    mixer / FFN / memory layer / LM head / draft, spread evenly over all 84 SMs (one CTA per SM)."""
    import opmodel as OM
    fields = [f.name for f in dataclasses.fields(OM.Design)]
    D = OM.Design(**{f: (bool(row[f]) if f == "tied" else int(row[f])) for f in fields if f in row})
    if override:
        D = dataclasses.replace(D, **override)
    runs = {}
    for sc, Dk in (("plain", dataclasses.replace(D, k=0, b=1)), ("k3", D)):
        c = OM.cycle(Dk, stack)
        st = dict(OM.STACKS[stack])
        if stack == "current":
            st.update(json.loads(OM.CAL.read_text()))
        S, info = OM.stages(Dk)
        names = []
        mem_layers = set(round((j + 0.5) * Dk.L / Dk.mem) for j in range(Dk.mem)) if Dk.mem else set()
        for i in range(Dk.L):
            attn = (i + 1) % Dk.k_attn == 0
            names.append((f"L{i}.{'attn' if attn else 'gdn'}", "attn" if attn else "gdn", i))
            names.append((f"L{i}.{'memory' if i in mem_layers else ('moe' if Dk.E else 'ffn')}", "mem" if i in mem_layers else "gemv", i))
        names.append(("lm_head", "head", Dk.L))
        names += [(f"draft{j + 1}", "draft", Dk.L) for j in range(Dk.k)]
        t = 0.0
        L_out, fam_us = [], {}
        tot_b = 0.0
        busy = cu_s = tc_s = 0.0
        for (byt, tc, cu), (op, fam, layer) in zip(S, names):
            tb = byt / (st["eff_dram"] * OM.HW["dram"])
            tt = tc / (OM.EFF["tc"] * OM.HW["tc"] * c["clk"])
            tcu = cu / (OM.EFF["cuda"] * OM.HW["cuda"] * c["clk"])
            ti = (tc / OM.ISSUE["mma_flops"] * OM.ISSUE["slots_per_mma"] + cu / OM.ISSUE["ffma_flops"]) / (OM.ISSUE["slots"] * c["clk"])
            d = max(tb, tt, tcu, ti, st["t_min"])
            us = d * 1e6
            uc, ut = cu / (d * OM.HW["cuda"]), tc / (d * OM.HW["tc"])
            bw = byt / 84 / (d * 1e9)                     # GB/s per SM
            L_out.append(dict(op=op, layer=layer, fam=fam, k="persistent megakernel stage" if stack == "mega" else "predicted stage (today's kernels)",
                              t0=round(t, 3), t1=round(t + us, 3), cps=1, ncta=84,
                              mb=round(byt / 1e6, 3), w=[[0.0, round(us, 3), 84, round(uc, 4), round(ut, 4), round(bw, 3)]]))
            t += us
            tot_b += byt
            fam_us[fam] = fam_us.get(fam, 0) + us
            busy += us
            cu_s += min(1, uc) * us
            tc_s += min(1, ut) * us
        runs[sc] = dict(launches=L_out, step_us=round(t, 2), tok_s=round(1e6 * c["tpc"] / t, 1), tpc=round(c["tpc"], 3),
                        summary=dict(sm_busy=1.0, cuda=round(cu_s / t, 4), tensor=round(tc_s / t, 4), dram_gbs=round(tot_b / (t * 1e3), 1),
                                     dram_frac=round(tot_b / (t * 1e3) / 1008, 4), mb_per_step=round(tot_b / 1e6, 1),
                                     fam_us={k: round(v, 1) for k, v in fam_us.items()}, power_w=round(c["power_w"])))
    mem_layers = set(round((j + 0.5) * D.L / D.mem) for j in range(D.mem)) if D.mem else set()
    layers = ["A" if (i + 1) % D.k_attn == 0 else ("M" if i in mem_layers else "G") for i in range(D.L)]
    arch = dict(d=D.d, L=D.L, k_attn=D.k_attn, nq=D.nq, nkv=D.nkv, hd=D.hd, nk=max(1, D.nv // 2), nv=D.nv, dff=D.dff, vocab=D.vocab, tied=D.tied)
    rows = f"{D.rows_spec * D.P * D.K} rows per weight pass = {D.rows_spec} drafts x {D.P} streams x {D.K} loops"
    extra = rows + (f"; memory layer {D.mem} x {D.memM / 2 ** 20:.0f}M slots" if D.mem else "") + (f"; MoE {D.E}x top-{D.topk}" if D.E else "")
    return dict(key=key, label=label, arch=arch, layers=layers, params_b=round(D.n_nonemb() / 1e9, 2), emb_b=round(D.n_emb() / 1e9, 2),
                vram_gb=round(D.vram(), 1), q_mean8=round(float(row["q"]), 2), q=dict(pool_mmlu_pro=None), runs=runs, extra=extra,
                source="op-level model, PTX megakernel (not simulated from a capture)" if stack == "mega" else "op-level model, today's kernels")


def measured_lane(tag, key, label, design_row, extra):
    """Lane from a real GPU·viz capture: measured clean kernel times; per-SM work from each kernel's SASS counts and bytes,
    spread over waves in launch order (one wave = 84 x CTAs-per-SM)."""
    from oops.gpuviz.build import Builder
    b = Builder(ROOT / "data/gpuviz" / tag)
    f = b.clock_mhz * 1e-3
    runs = {}
    for sc in ("plain", "k3"):
        S = b.decode(sc, "x")
        L = S["launches"]
        t_first = L[0]["t0"]
        L_out, fam_us = [], {}
        tot_b = cu_s = tc_s = 0.0
        for x in L:
            t0, t1 = (x["t0"] - t_first) / 1e3, (x["t1"] - t_first) / 1e3
            dur = max(t1 - t0, 1e-3)
            slots = 84 * max(1, x["ctas_per_sm"])
            nw = max(1, -(-x["ncta"] // slots))
            d = dur / nw
            pc = x.get("pipes_cta") or {}
            uc = max(pc.get("fma", 0), pc.get("alu", 0), pc.get("fp16", 0)) / (4 * d * 1e3 * f) if pc else 0.0
            ut = pc.get("tensor", 0) / (4 * d * 1e3 * f) if pc else 0.0
            bcta = (x.get("bytes") or 0.0) / max(1, x["ncta"])
            waves, left = [], x["ncta"]
            for i in range(nw):
                n = min(left, slots)
                left -= n
                waves.append([round(i * d, 3), round(d, 3), int(n), round(uc, 4), round(ut, 4), round(bcta / (d * 1e3), 3)])
                cu_s += min(1.0, uc * n / 84) * d
                tc_s += min(1.0, ut * n / 84) * d
            fam = FAM.get(x.get("family"), "misc")
            fam_us[fam] = fam_us.get(fam, 0) + dur
            tot_b += x.get("bytes") or 0.0
            L_out.append(dict(op=x["op"], layer=int(x.get("layer", -1)), fam=fam, k=x["kernel"], t0=round(t0, 3), t1=round(t1, 3),
                              cps=int(x["ctas_per_sm"]), ncta=int(x["ncta"]), mb=round((x.get("bytes") or 0) / 1e6, 3), w=waves))
        step = S["step_ms_clean"] * 1e3
        span = L_out[-1]["t1"]
        sc_ = step / span                                   # traced timeline -> clean step length
        for k_ in L_out:
            k_["t0"], k_["t1"] = round(k_["t0"] * sc_, 3), round(k_["t1"] * sc_, 3)
            for w in k_["w"]:
                w[0], w[1] = round(w[0] * sc_, 3), round(w[1] * sc_, 3)
        tpc = S.get("tokens_per_cycle", 1) if sc == "plain" else 2.572
        runs[sc] = dict(launches=L_out, step_us=round(step, 2), tok_s=round(1e6 * tpc / step, 1), tpc=tpc,
                        summary=dict(sm_busy=None, cuda=round(cu_s / span, 4), tensor=round(tc_s / span, 4), dram_gbs=round(tot_b / (step * 1e3), 1),
                                     dram_frac=round(tot_b / (step * 1e3) / 1008, 4), mb_per_step=round(tot_b / 1e6, 1),
                                     fam_us={k: round(v * sc_, 1) for k, v in fam_us.items()}))
    lane = op_lane(design_row, key, label, stack="current", override=dict(P=1, K=1, mem=0, memM=0))
    lane.update(runs=runs, extra=extra, source="measured on the RTX 3090 Ti (GPU·viz capture, random weights)")
    return lane


def main():
    S = AS.Speed()
    Q = AS.Quality()
    front = pd.read_json(ROOT / "data/hwopt/arch/front.json")
    lanes = [("parent", "Qwen3.5-4B (today's model)", AS.anchor_arch("Qwen3.5-4B-Base")),
             ("small", "Qwen3.5-0.8B (real, small)", AS.anchor_arch("Qwen3.5-0.8B-Base"))]
    for key, label, r in pick(front):
        lanes.append((key, label, AS.Arch(**{k: (bool(r[k]) if k == "tied" else int(r[k])) for k in dataclasses.asdict(AS.Arch())})))
    q24, _, _ = Q.predict([a for _, _, a in lanes])
    arch_m = pd.read_parquet(ROOT / "data/hwopt/opmodel/archive_mega.parquet")
    best = arch_m[arch_m.tok_s >= 393].sort_values("q", ascending=False).iloc[0].to_dict()
    T = Q.T
    out = dict(meta=dict(clock_mhz=round(S.f * 1e3), ctx=4096, dram_peak_gbs=1008, sm_bw_ref_gbs=60, sms=84,
                         dispatch=[int(x) for x in S.SIM.DISPATCH], gpc_of=[int((s // 2) % 7) for s in range(84)],
                         search=json.loads((ROOT / "data/hwopt/arch/log.jsonl").read_text().strip().splitlines()[-1]),
                         targets=T), lanes=[])
    for (key, label, a), q in zip(lanes, q24):
        p = a.params()
        lane = dict(key=key, label=label, arch=dataclasses.asdict(a), layers=["A" if t == "full_attention" else "G" for t in a.layer_types()],
                    params_b=round((p["nonemb"]) / 1e9, 2), emb_b=round(p["emb"] / 1e9, 2), vram_gb=round(a.vram_gb(), 1),
                    q_mean8=round(float(q.mean()), 2), q=dict(zip(T, [round(float(x), 1) for x in q])),
                    runs={sid.split("_")[1]: run(S, a, sid) for sid in ("decode_plain", "decode_k3")})
        out["lanes"].append(lane)
        print(key, label, lane["params_b"], lane["q_mean8"], {k: (v["step_us"], v["tok_s"]) for k, v in lane["runs"].items()})
    out["lanes"].append(op_lane(best, "op-best", "Op-model best at 393 tok/s"))
    shape = "same shape without streams, loops and memory layer (not in the runner yet)"
    pred = op_lane(best, "op-pred", "Op-best shape · predicted", stack="current", override=dict(P=1, K=1, mem=0, memM=0))
    pred["extra"] = shape + "; op-model prediction for today's kernels"
    out["lanes"].append(pred)
    out["lanes"].append(measured_lane("hw_rand_opbest", "op-meas0", "Op-best shape · measured", best,
                                      shape + "; first run: 4-row GEMVs fell back to CUDA cores"))
    out["lanes"].append(measured_lane("hw_rand_opbest_mma", "op-meas", "Op-best shape · measured, GEMV fix", best,
                                      shape + "; 4-row GEMVs on tensor cores (tile widths that divide d = 2944)"))
    print("op-best", {k: (v["step_us"], v["tok_s"], v["summary"]["dram_frac"], v["summary"]["tensor"]) for k, v in out["lanes"][-1]["runs"].items()})
    out["comparison"] = json.loads((ROOT / "data/hwopt/opmodel/opbest_measured.json").read_text())
    out["fixes"] = json.loads((ROOT / "data/hwopt/opmodel/fixes.json").read_text())
    p = ROOT / "data/hwopt/arch/viz.json"
    p.write_text(json.dumps(out, separators=(",", ":")))
    print(p, p.stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
