#!/usr/bin/env python
"""data/measurements/prefill_fast/*.json -> summary.md (TTFT table, projected eval saving, correctness, kernels)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "data/measurements/prefill_fast"


def load(name):
    p = O / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    L = ["# fast prefill — measured summary", ""]
    ttft = {}
    for tag, model in (("e2e35_ttft", "35B int4"), ("e2e35_ref128k", "35B int4"), ("e2e4b", "4B int8")):
        r = load(tag)
        if not r:
            continue
        L.append(f"- `{tag}`: clocks {r.get('clocks')}, load {r.get('load_s', 0):.0f} s, free after load "
                 f"{r.get('free_after_load_gib', 0):.2f} GiB, compile warm-up {r.get('warmup_s')}")
        for row in r.get("ttft", []):
            ttft.setdefault((model, row["depth"]), {})[row["mode"]] = row
    L += ["", "| model | prompt | ref TTFT s | fast TTFT s | speedup | fast tok/s | fast chunk | fast peak extra GiB | x0 equal |",
          "|" + "---|" * 9]
    for (model, depth), m in sorted(ttft.items()):
        r, f = m.get("ref"), m.get("fast")
        c = [model, str(depth), f"{r['ttft_s']:.2f}" if r else "—", f"{f['ttft_s']:.2f}" if f else "—",
             f"{r['ttft_s'] / f['ttft_s']:.1f}x" if r and f else "", f"{f['tok_per_s']:.0f}" if f else "",
             str(f["chunk"]) if f else "", f"{f['peak_extra_gib']:.2f}" if f else "",
             str(r["x0"] == f["x0"]) if r and f else ""]
        L.append("| " + " | ".join(c) + " |")
    k32 = ttft.get(("35B int4", 32768), {})
    if "ref" in k32 and "fast" in k32:
        dt = k32["ref"]["ttft_s"] - k32["fast"]["ttft_s"]
        L += ["", f"**Projected child-eval saving (35B, 32k task, 100 requests):** {dt:.1f} s/request -> "
              f"{100 * dt / 60:.0f} min per 32k task ({k32['ref']['ttft_s']:.1f} -> {k32['fast']['ttft_s']:.1f} s prefill)."]
    for tag in ("e2e35_ttft", "e2e4b"):
        r = load(tag)
        if r and r.get("profile"):
            L += ["", f"Profile of one fast prefill (`{tag}`, CUDA time by kernel group):", "",
                  "| group | ms | share |", "|---|---|---|"]
            L += [f"| {k} | {v['ms']:.0f} | {100 * v['share']:.0f}% |" for k, v in r["profile"].items()]
    for tag in ("e2e35_check", "e2e4b"):
        r = load(tag)
        if not r or "teacher_forced" not in r:
            continue
        tf = r["teacher_forced"]
        L += ["", f"### correctness `{tag}`", "",
              f"- teacher-forced {tf['tokens']} FineWeb tokens: PPL ref {tf['ppl_ref']:.4f} vs fast {tf['ppl_fast']:.4f}; "
              f"dNLL {tf['dnll']:+.5f} nats (95% block-bootstrap CI {tf['dnll_ci95'][0]:+.5f} .. {tf['dnll_ci95'][1]:+.5f}); "
              f"mean |dNLL| {tf['dnll_abs_mean']:.4f}; argmax agreement {100 * tf['argmax_agree']:.2f}%; "
              f"KL(ref||fast) mean {tf['kl_mean']:.2e} max {tf['kl_max']:.2e} ({tf['kl_positions']} positions); fast chunk {tf['fast_chunk']}"]
        pl = r.get("per_layer", [])
        if pl:
            mf = max(p["rel_fast"] for p in pl)
            mr = max(p["rel_ref_chunk"] for p in pl)
            L.append(f"- per-layer hidden rel. error fast vs ref (4k prompt, chunk 2048): max {mf:.2e}, mean "
                     f"{sum(p['rel_fast'] for p in pl) / len(pl):.2e}; noise floor ref chunk 2048 vs 1024: max {mr:.2e}, "
                     f"mean {sum(p['rel_ref_chunk'] for p in pl) / len(pl):.2e}")
        g = r.get("greedy", [])
        if g:
            eq = sum(x["equal"] for x in g)
            L.append(f"- greedy continuations ({r['args']['n_new']} tokens): {eq}/{len(g)} identical")
            for x in g:
                if not x["equal"]:
                    L.append(f"  - prompt {x['prompt']} (len {x['len']}): first divergence at {x['first_div']}, ref top-2 "
                             f"margin {x.get('ref_margin', float('nan')):.3f}, fast token's logit gap "
                             f"{x.get('fast_tok_logit_gap', float('nan')):.3f}")
    for tag in ("k_dense_int4", "k_dense_int8", "k_grouped", "k_attn"):
        p = O / f"{tag}.md"
        if p.exists():
            L += ["", f"## kernels `{tag}`", "", p.read_text()]
    (O / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
