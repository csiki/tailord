"""SOL report for an ArchSpec YAML or a HuggingFace config.json.

  python scripts/sol_report.py models/archspecs/Qwen3.5-4B@int4.yaml --ctx 4096 --batch 1
  python scripts/sol_report.py models/configs/Qwen_Qwen3-4B.config.json --precision int4 --timeline
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.ir.archspec import ArchSpec  # noqa: E402
from oops.ir.validate import validate  # noqa: E402
from oops.perf.sol import report  # noqa: E402

GiB = 2 ** 30


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--precision", choices=["bf16", "int8", "int4"], help="override precision preset")
    ap.add_argument("--mtp-k", type=int, default=1, help="draft tokens per verify (0 = no MTP)")
    ap.add_argument("--mtp-accept", type=float, default=0.85, help="per-draft acceptance probability")
    ap.add_argument("--fp16-acc", action="store_true", help="use fp16-accumulate tensor peak where possible")
    ap.add_argument("--timeline", action="store_true", help="print the per-node table (first layers)")
    ap.add_argument("--top", type=int, default=12, help="rows per group in the timeline summary")
    a = ap.parse_args(argv)

    spec = ArchSpec.load(a.spec)
    if a.precision:
        spec = spec.with_precision(a.precision)
    r = report(spec, a.ctx, a.batch, fp16_acc=a.fp16_acc, mtp_k=a.mtp_k, mtp_accept=a.mtp_accept)
    pc, st, vr, vm = r["params"], r["decode"], r["vram"], r["vram_at_max_context"]
    print(f"== {spec.name}   ctx={a.ctx} batch={a.batch}   track {spec.track}")
    print(f"params: total {pc['total'] / 1e9:.3f}B (MTP {pc['mtp'] / 1e9:.3f}B)  active/token {pc['active'] / 1e9:.3f}B"
          f"  layers {spec.n_layers}  d {spec.d_model}  vocab {spec.vocab}  tied {spec.tied}")
    print(f"precision: {spec.precision.weights}  kv {spec.precision.kv_cache}b  state {spec.precision.state}b")
    print(f"decode step: {st.dram_bytes / 1e9:.3f} GB DRAM, {st.flops / 1e9:.2f} GFLOP, {st.n_nodes} nodes")
    print(f"  t_roofline {st.t_roofline * 1e3:.3f} ms -> {r['decode_tok_s']:.1f} tok/s (SOL)")
    print(f"  t_sol(CTA-limited) {st.t_sol * 1e3:.3f} ms -> {r['decode_tok_s_cta']:.1f} tok/s; "
          f"+{st.n_nodes} grid barriers ({st.t_sync * 1e3:.3f} ms) -> {r['decode_tok_s_cta_sync']:.1f} tok/s")
    print(f"  bound share: " + ", ".join(f"{k} {v:.0%}" for k, v in st.bound_share.items()))
    if "mtp" in r:
        m = r["mtp"]
        print(f"  MTP k={m['k']} accept={m['accept']:.2f} tau={m['tau']:.2f} -> {m['tok_s']:.1f} tok/s")
    print(f"prefill 4096 tok: {r['prefill'].t_roofline * 1e3:.1f} ms -> {r['prefill_tok_s']:.0f} tok/s (SOL)")
    print(f"VRAM @ctx {a.ctx}: {vr['total'] / GiB:.2f} GiB (weights {vr['weights'] / GiB:.2f}, cache "
          f"{vr['cache'] / GiB:.2f});  @max_context {spec.max_context}: {vm['total'] / GiB:.2f} GiB")
    viol = validate(spec)
    print(f"validate: {len([v for v in viol if v.severity == 'error'])} errors, "
          f"{len([v for v in viol if v.severity == 'warn'])} warnings")
    for v in viol:
        print("  ", v)
    tl = r["timeline"]
    g = tl.groupby(["op", "kind"]).agg(n=("name", "size"), GB=("w_bytes", lambda x: x.sum() / 1e9),
                                       cacheGB=("cache_read", lambda x: x.sum() / 1e9),
                                       GFLOP=("flops", lambda x: x.sum() / 1e9), t_us=("t_us", "sum"))
    g["share"] = g["t_us"] / g["t_us"].sum()
    print("\nper op/kind:")
    print(g.sort_values("t_us", ascending=False).to_string(float_format=lambda x: f"{x:.3f}"))
    if a.timeline:
        import pandas as pd
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            cols = ["name", "kind", "w_bits", "mma", "flops", "w_bytes", "cache_read", "ctas", "bw_frac", "t_us",
                    "bound"]
            print(tl[tl.layer <= 4][cols].to_string(float_format=lambda x: f"{x:.3g}"))
            print(tl[tl.layer >= spec.n_layers][cols].to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
