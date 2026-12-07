#!/usr/bin/env python
"""Export ranked, actionable optimisation targets from the gpuviz bundles (for kernel-optimisation agents).

For every bundle (webapp/gpuviz/data/<tag>/) and scenario (decode plain step, MTP-3 cycle, prefill):
  * kernels are grouped into classes (family x kernel x generic op x registers: e.g. "all 32 layers' gate_up GEMV"),
  * per class: measured time, share, bytes / FLOPs (with their evidence tag), achieved DRAM GB/s and tensor TFLOPS,
    issue / pipe utilisation, occupancy and its limiter, CTA-slot fill, the simulator's held-out prediction for the
    same kernels (how far the model can be trusted there), and the hottest source lines (SASS line map),
  * roofline time = max(bytes / 929.6 GB/s sustained, FLOPs / 141 TFLOPS dense fp16 MMA), "above roofline" = the
    time no better kernel can remove only if the bytes/FLOPs stay, and what-if savings at 85% / 95% of DRAM,
  * rule-based diagnosis + concrete suggestions,
  * scenario-level items: GPU idle time (host gaps / syncs), launch count.
Ranked by time above roofline. Output: data/gpuviz/<tag>/opportunities.{json,md} and docs/gpuviz_opportunities.md.

    .venv/bin/python scripts/gpuviz/opportunities.py            # all bundles in webapp/gpuviz/data/datasets.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B_SUST = 929.6        # GB/s, measured sustained streaming read (hw/3090ti dram_vs_ctas plateau)
TC_PEAK = 141.2e12    # FLOP/s, measured dense fp16 MMA fp32-acc (unlocked); int8/int4 kernels are bounded by bytes
GRAPH_NODE_US = 0.63  # measured CUDA-graph node cost


def classes(sc):
    sim = (sc.get("sim") or {}).get("launches")
    g = defaultdict(list)
    for i, L in enumerate(sc["launches"]):
        key = (L["family"], L["kernel"], L.get("op_generic") or L["op"], L.get("regs"), L.get("threads"))
        g[key].append((L, sim[i] if sim else None))
    return g


def hot_lines(ls, sources, n=4):
    acc = defaultdict(lambda: [0.0, {}])
    tot = 0.0
    for L, _ in ls:
        for f, ln, share, mix in (L.get("lines") or []):
            w = share * L["dur"]
            acc[(f, ln)][0] += w
            tot += w
            for p, v in mix.items():
                acc[(f, ln)][1][p] = acc[(f, ln)][1].get(p, 0) + v * w
    out = []
    for (f, ln), (w, mix) in sorted(acc.items(), key=lambda x: -x[1][0])[:n]:
        rel = str(Path(f).relative_to(ROOT)) if f.startswith(str(ROOT)) else f
        src = (sources.get(rel) or {}).get("lines", {}).get(str(ln), "").strip()
        out.append({"file": rel, "line": ln, "share": round(w / max(tot, 1e-9), 3), "src": src[:120],
                    "pipes": {p: round(v / w, 2) for p, v in sorted(mix.items(), key=lambda x: -x[1])[:3] if v > 0}})
    return out


def diagnose(c):
    d, iss, tens, fill, occ = c["dram_util"], c["issue_util"], c["tensor_util"], c["cta_slot_fill"], c["occupancy"]
    why, todo = [], []
    if c["roofline_us"] > 0 and c["above_roofline_us"] / max(c["time_us"], 1e-9) < 0.08:
        why.append("at its roofline")
        todo.append("only fewer bytes/FLOPs help: lower precision, fuse with the neighbour op, skip work")
    if d < 0.5 and tens < 0.3 and iss < 0.3:
        why.append("neither memory, issue nor tensor busy -> latency / launch / parallelism bound")
    if fill < 0.6:
        why.append(f"only {fill:.0%} of the CTA slots of one wave are used ({c['grid']} CTAs, "
                   f"{c['ctas_per_sm']}/SM, limit {c['limiter']})")
        todo.append("more CTAs (split K / heads / KV, smaller tiles) or co-schedule with the next kernel")
    if c["warps_per_smsp"] <= 1.05 and d < 0.7:
        why.append(f"{c['warps_per_smsp']:.1f} warps per scheduler: dependent-instruction latency is exposed")
        todo.append("more warps per SM (lower registers / smem, more CTAs) or more independent loads in flight "
                    "(deeper cp.async / unrolled K)")
    if 0.4 <= d < 0.8 and fill >= 0.6:
        why.append(f"DRAM at {d:.0%}: streams but ramp/tail and per-CTA prologue cost")
        todo.append("persistent / fewer-wave kernel, bigger tiles per CTA, prefetch next weights during the tail "
                    "(PDL / programmatic dependent launch), fuse the prologue (norm) into the previous kernel")
    if c["n_per_step"] >= 8 and c["time_us"] / max(c["n_per_step"], 1) < 8:
        todo.append(f"{c['n_per_step']} short launches (avg {c['time_us'] / c['n_per_step']:.1f} us): fuse across "
                    f"layers/ops or into a megakernel (graph node cost ~{GRAPH_NODE_US} us + ramp each)")
    if c["evidence"].startswith("exact (aten") and d < 0.5 and not c["gflop"]:
        todo.append("PyTorch glue kernel: replace by a fused Triton kernel (norm/elementwise/cat into the GEMM "
                    "prologue/epilogue)")
    if tens > 0.5:
        why.append(f"tensor cores at {tens:.0%}")
        todo.append("tensor-bound: int8/fp8 MMA rate, better tiling, or less redundant FLOPs (causal skipping)")
    if c["kind"] == "decode" and tens < 0.02 and d > 0.6:
        todo.append("tensor cores idle while weights stream: more tokens per weight pass (MTP verify / batch) is "
                    "nearly free here")
    if c["grid"] <= 32 and c["time_us"] / max(c["n_per_step"], 1) < 10:
        why.insert(0, f"tiny kernel ({c['grid']} CTA{'s' if c['grid'] > 1 else ''}): its whole duration is launch + "
                      "latency, the GPU is otherwise empty")
        todo.insert(0, "fuse it into the neighbouring kernel (e.g. top-k into the router GEMV epilogue, add+RMSNorm "
                       "into the previous GEMV epilogue / next prologue, combine into the expert-down epilogue)")
    if not c["bytes_mb"] and not c["gflop"]:
        why.append("no byte model for this op: roofline counted as 0 (lower bound), so 'above roofline' = all")
    if not why:
        why.append("mixed")
    return why, todo


def scenario(tag, sc, sources):
    tot = sc["t_total"]
    rows = []
    sim_ok = sc.get("sim") is not None
    for (fam, kern, op, regs, thr), ls in classes(sc).items():
        t = sum(L["dur"] for L, _ in ls)
        b = sum(L.get("bytes") or 0 for L, _ in ls)
        fl = sum(L.get("flops") or 0 for L, _ in ls)
        roof = sum(max((L.get("bytes") or 0) / B_SUST, (L.get("flops") or 0) / TC_PEAK * 1e9) for L, _ in ls)
        u = lambda k: sum((L.get("util") or {}).get(k, 0) * L["dur"] for L, _ in ls) / max(t, 1)  # noqa: E731
        L0 = ls[0][0]
        pred = sum(p["t1"] - p["t0"] for _, p in ls if p) if sim_ok else None
        c = {"tag": tag, "scenario": sc["id"], "kind": sc["kind"], "family": fam, "kernel": kern, "op": op,
             "example_ops": sorted({L["op"] for L, _ in ls})[:4], "layers": sorted({L["layer"] for L, _ in ls})[:64],
             "n_per_step": len(ls), "time_us": t / 1e3, "share": t / tot, "bytes_mb": b / 1e6, "gflop": fl / 1e9,
             "achieved_gbps": b / max(t, 1), "achieved_tflops": fl / max(t, 1) / 1e3,
             "dram_util": b / max(t, 1) / B_SUST,
             "issue_util": u("issue"), "tensor_util": max(u("tensor"), u("tensor_flops")),
             "pipes": {p: round(u(p), 3) for p in ("fma", "fp16", "alu", "xu", "lsu", "tensor")},
             "grid": L0["ncta"], "block": L0["threads"], "regs": regs, "smem": L0["smem"],
             "ctas_per_sm": L0["ctas_per_sm"], "limiter": L0["limiter"], "occupancy": L0["occupancy"],
             "warps_per_smsp": min(L0["ncta"] / 84, L0["ctas_per_sm"]) * L0["warps_per_cta"] / 4,
             "cta_slot_fill": min(1.0, L0["waves"]), "waves": L0["waves"],
             "traced": L0["traced"], "evidence": L0.get("bytes_src") or "",
             "roofline_us": roof / 1e3, "above_roofline_us": (t - roof) / 1e3,
             "save_at_85pct_dram_us": max(0.0, t - max(b / (0.85 * B_SUST), fl / TC_PEAK * 1e9)) / 1e3 if b else 0.0,
             "save_at_95pct_dram_us": max(0.0, t - max(b / (0.95 * B_SUST), fl / TC_PEAK * 1e9)) / 1e3 if b else 0.0,
             "sim_pred_over_meas": (pred / t - 1) if pred else None,
             "hot_lines": hot_lines(ls, sources) if L0["traced"] else [],
             "source": (sorted({ln['file'] for ln in hot_lines(ls, sources, 1)}) or [""])[0] if L0["traced"] else
             "closed source (aten / cuBLAS)"}
        c["diagnosis"], c["suggestions"] = diagnose(c)
        rows.append(c)
    rows.sort(key=lambda c: -c["above_roofline_us"])
    for i, c in enumerate(rows):
        c["rank"] = i + 1
    s = sc["summary"]
    roof_tot = sum(c["roofline_us"] for c in rows)
    head = {"tag": tag, "scenario": sc["id"], "label": sc["label"], "kind": sc["kind"],
            "step_ms": sc["step_ms_clean"], "tokens_per_cycle": sc.get("tokens_per_cycle"), "tokens": sc.get("tokens"),
            "n_kernels": sc["n_launches"], "roofline_ms": roof_tot / 1e3,
            "above_roofline_ms": (tot / 1e3 - roof_tot) / 1e3, "gpu_idle_ms": s["gpu_idle_ns"] / 1e6,
            "n_host_syncs": sc.get("n_host_syncs"), "mean_util": s["mean"],
            "sim": (sc.get("sim") or {}).get("err_txt")}
    extra = []
    if s["gpu_idle_ns"] > 0.02 * tot:
        extra.append({"item": "GPU idle (no kernel resident)", "time_ms": s["gpu_idle_ns"] / 1e6,
                      "detail": f"{sc.get('n_host_syncs', '?')} host syncs (D2H copy / stream sync) in the eager "
                                f"path; after each the GPU waits for Python",
                      "suggestion": "remove .item()/.tolist()/nonzero() syncs (device-side routing counts, "
                                    "capacity-padded buffers), or CUDA-graph the prefill chunk"})
    if sc["kind"] == "decode":
        extra.append({"item": "kernel launches per step", "count": sc["n_launches"],
                      "time_ms_floor": sc["n_launches"] * GRAPH_NODE_US / 1e3,
                      "suggestion": "each graph node costs ~0.63 us + ramp/tail; fusing neighbours (norm into GEMV, "
                                    "router+topk, combine into down) removes both"})
    # fusion candidates: PyTorch glue ops (many small elementwise / reduce / cat / copy kernels per op). Each kernel
    # may sit at its own roofline, but a fused kernel (or a GEMM prologue/epilogue) removes their round trips
    # through DRAM: the whole op time is the upper bound of the saving.
    fus = defaultdict(lambda: {"time_us": 0.0, "n": 0, "bytes_mb": 0.0, "kernels": set(), "aten": set()})
    for L in sc["launches"]:
        if L.get("kid") is not None or (L.get("flops") or 0) > 0 or not str(L.get("bytes_src", "")).startswith("exact"):
            continue
        f = fus[L.get("op_generic") or L["op"]]
        f["time_us"] += L["dur"] / 1e3
        f["n"] += 1
        f["bytes_mb"] += (L.get("bytes") or 0) / 1e6
        f["kernels"].add(L["kernel"])
        if L.get("aten_op"):
            f["aten"].add(L["aten_op"])
    fusion = sorted(({"op": k, "time_us": v["time_us"], "share": v["time_us"] * 1e3 / tot, "n_kernels": v["n"],
                      "bytes_mb": v["bytes_mb"], "kernels": sorted(v["kernels"]), "aten_ops": sorted(v["aten"]),
                      "suggestion": "fuse the op into one Triton kernel, or into the prologue/epilogue of the GEMM "
                                    "that consumes/produces it (upper bound of the saving = its time)"}
                     for k, v in fus.items()), key=lambda x: -x["time_us"])
    return {"scenario": head, "global": extra, "fusion_candidates": fusion[:25], "classes": rows}


def md(rep, top=12):
    out = []
    for r in rep:
        h = r["scenario"]
        tps = (f"{h['tokens_per_cycle'] / h['step_ms'] * 1e3:.0f} tok/s" if h["kind"] == "decode" and
               h.get("tokens_per_cycle") else f"{h['tokens'] / h['step_ms'] * 1e3:.0f} tok/s prefill")
        out.append(f"### {h['label']} — {h['step_ms']:.3f} ms ({tps})\n")
        out.append(f"Roofline {h['roofline_ms']:.3f} ms → **{h['above_roofline_ms']:.3f} ms "
                   f"({h['above_roofline_ms'] / h['step_ms']:.0%}) above roofline**. GPU idle "
                   f"{h['gpu_idle_ms']:.2f} ms. Mean DRAM {h['mean_util']['dram']:.0%} of 1008, tensor "
                   f"{h['mean_util']['tensor']:.1%}, issue {h['mean_util']['issue']:.0%}. Simulator: {h['sim']}.\n")
        for g in r["global"]:
            out.append(f"- **{g['item']}**: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in g.items() if k not in ("item", "suggestion"))
                       + f" → {g['suggestion']}")
        out.append("")
        fc = [f for f in r.get("fusion_candidates", []) if f["share"] > 0.005][:8]
        if fc:
            out.append("**Fusion candidates** (PyTorch glue per op; saving ≤ its time):\n")
            out.append("| op | kernels | time | share | bytes | aten ops |")
            out.append("|---|---|---|---|---|---|")
            for f in fc:
                out.append(f"| {f['op']} | {f['n_kernels']} | {f['time_us'] / 1e3:.2f} ms | {f['share']:.1%} | "
                           f"{f['bytes_mb']:.0f} MB | {', '.join(f['aten_ops'][:8])} |")
            out.append("")
        out.append("**Kernel classes ranked by time above roofline:**\n")
        out.append("| # | class (op · kernel) | n | time | share | above roof | @85% DRAM saves | DRAM | tensor | "
                   "fill | warps/SMSP | sim err | diagnosis → suggestion | hottest line |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in r["classes"][:top]:
            hl = c["hot_lines"][0] if c["hot_lines"] else None
            hls = f"`{hl['file']}:{hl['line']}` ({hl['share']:.0%})" if hl else c["source"]
            se = f"{c['sim_pred_over_meas']:+.0%}" if c["sim_pred_over_meas"] is not None else "—"
            out.append(f"| {c['rank']} | {c['op']} · `{c['kernel']}` | {c['n_per_step']} | {c['time_us']:.0f} µs | "
                       f"{c['share']:.1%} | **{c['above_roofline_us']:.0f} µs** | {c['save_at_85pct_dram_us']:.0f} µs | "
                       f"{c['dram_util']:.0%} | {c['tensor_util']:.0%} | {c['cta_slot_fill']:.0%} | "
                       f"{c['warps_per_smsp']:.1f} | {se} | {'; '.join(c['diagnosis'])} → "
                       f"{'; '.join(c['suggestions'][:2]) or '—'} | {hls} |")
        out.append("")
    return "\n".join(out)


def main():
    tags = sys.argv[1:] or json.loads((ROOT / "webapp/gpuviz/data/datasets.json").read_text())
    index = ["# GPU·viz optimisation targets (generated)\n",
             "*Generated by `scripts/gpuviz/opportunities.py` from the gpuviz bundles (measured clean runs on the RTX "
             "3090 Ti). Per bundle: `data/gpuviz/<tag>/opportunities.json` (all classes, all fields, hot source "
             "lines) and `.md`. Ranked by time above roofline = measured − max(bytes / 929.6 GB/s, FLOPs / 141 TFLOPS). "
             "\"@85% DRAM saves\" = what the class would save streaming its bytes at 85% of the sustained rate. "
             "\"sim err\" = held-out simulator prediction vs measured for that class (trust the what-ifs where "
             "small). Evidence of bytes per class is in the json (`evidence`). See docs/gpuviz.md §9 for a curated summary and §2–3 for methods.*\n"]
    for tag in tags:
        d = ROOT / "webapp/gpuviz/data" / tag
        idx = json.loads((d / "index.json").read_text())
        rep = []
        for s in idx["scenarios"]:
            sc = json.loads((d / f"{s['id']}.json").read_text())
            rep.append(scenario(tag, sc, idx.get("sources", {})))
        out = ROOT / "data/gpuviz" / tag
        (out / "opportunities.json").write_text(json.dumps({"tag": tag, "model": idx["model"]["name"],
                                                            "scenarios": rep}, indent=1, default=float))
        txt = f"## {idx['model']['name']} · ctx {idx['model']['depth']} (`{tag}`)\n\n" + md(rep)
        (out / "opportunities.md").write_text(txt)
        index.append(txt)
        print(f"{tag}: " + ", ".join(f"{r['scenario']['scenario']} {r['scenario']['above_roofline_ms']:.2f} ms above "
                                     f"roofline of {r['scenario']['step_ms']:.2f}" for r in rep), flush=True)
    (ROOT / "docs/gpuviz_opportunities.md").write_text("\n".join(index))
    print("->", ROOT / "docs/gpuviz_opportunities.md")


if __name__ == "__main__":
    main()
