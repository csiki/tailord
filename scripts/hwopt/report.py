"""HWOPT pilot results so far: predictor vs measured quality, sim vs measured decode. Prints tables, writes
data/hwopt/REPORT.md. Run any time; missing pieces are shown as '-'."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "data/hwopt"
E3 = ROOT / "data/evals/v3"
QCATS = ("lm", "code_ll", "knowledge", "math", "code")


def rep(p):
    return json.loads(p.read_text()) if p.exists() else None


def cats(r, keys):
    return {c: r["categories"][c]["score"] for c in keys if r and c in r["categories"]}


def tasks(r):
    return {t: v["score"] for t, v in r["tasks"].items()} if r else {}


def bench(p):
    """(plain tok/s, mtp tok/s, plain step ms, mtp step ms) from a bench_fast log."""
    if not p.exists():
        return None
    out = {}
    for ln in p.read_text().splitlines():
        m = re.match(r"\| int8 \| (yes|no) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", ln)
        if m:
            out[(m.group(1) == "yes", int(m.group(2)))] = dict(step_ms=float(m.group(3)), accept=float(m.group(4)), tok_s=float(m.group(5)))
    return out or None


def simrep(tag):
    p = ROOT / "data/gpuviz" / tag / "sim_report.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return {k: dict(err=v["step_err"], wmape=v["kernel_wmape"], meas=v["step_meas_ns"] / 1e6, pred=v["step_pred_ns"] / 1e6,
                    held=v.get("held_out")) for k, v in r["scenarios"].items()}, r["trained_on"]


def pred_txt(p):
    rows = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            if "'pool_mmlu_pro'" in ln:  # e0 format: "<m> <N> lab-aware {dict} g"
                m = re.match(r"(\S+)\s+([\d.]+)\s+\S+\s+(\{.*\})\s+(\S+)", ln)
                d = eval(m.group(3))  # noqa: S307 (our own file)
                rows[m.group(1)] = dict(N=float(m.group(2)), mmlu_pro=d["pool_mmlu_pro"], mmlu=d["pool_mmlu"], bbh=d["oll2_bbh"],
                                        math=d["oll2_math_l5"], g=float(m.group(4)))
                continue
            f = ln.split()
            if len(f) >= 7 and f[0] != "variant":
                try:
                    rows[f[0]] = dict(N=float(f[1]), mmlu_pro=float(f[2]), mmlu=float(f[3]), bbh=float(f[4]), math=float(f[5]), g=float(f[6]))
                except ValueError:
                    pass
    return rows


def main():
    L = []
    pr = pred_txt(H / "e0_predictor.txt")
    L.append("# HWOPT pilot report\n\n## E0 anchors: capability predictor (lab-aware, --org Qwen) vs full inner-eval v3 (bf16)\n")
    L.append("| model | pred MMLU-Pro | meas MMLU-Pro | meas ARC-C | pred MATH-L5 | meas GSM8K | knowledge cat | lm | code_ll | math | code | long |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, f in (("0.8B", "qwen35_08B_base_bf16"), ("2B", "qwen35_2B_base_bf16"), ("4B", "qwen35_4b_base_bf16"), ("9B", "qwen35_9B_base_bf16")):
        r = rep(E3 / f"{f}.json")
        t, c, p = tasks(r), cats(r, ("knowledge", "lm", "code_ll", "math", "code", "long_context")), pr.get(m, {})
        g = lambda d, k: f"{d[k]:.3f}" if k in d else "-"  # noqa: E731
        L.append(f"| Qwen3.5-{m}-Base | {p.get('mmlu_pro', '-')} | {g(t, 'mmlu_pro')} | {g(t, 'arc_challenge')} | {p.get('math', '-')} | "
                 f"{g(t, 'gsm8k')} | {g(c, 'knowledge')} | {g(c, 'lm')} | {g(c, 'code_ll')} | {g(c, 'math')} | {g(c, 'code')} | {g(c, 'long_context')} |")
    L.append("\n## E0 anchors: 3090 Ti int8 decode, measured vs simulator (model never captured: trained on the other anchors + 4B)\n")
    L.append("| model | plain tok/s 4k | MTP tok/s 4k | plain 32k | MTP 32k | sim plain step err (cross-model) | sim k3 err | trained on |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in ("08B", "2B", "9B"):
        b = bench(H / "e0" / f"bench_{m}.log")
        s = simrep(f"hw_{m}_int8")
        bb = lambda k: f"{b[k]['tok_s']:.0f}" if b and k in b else "-"  # noqa: E731
        se = lambda k: f"{s[0][k]['err'] * 100:+.1f}% (wMAPE {s[0][k]['wmape'] * 100:.1f}%)" if s and k in s[0] else "-"  # noqa: E731
        L.append(f"| {m} | {bb((False, 4096))} | {bb((True, 4096))} | {bb((False, 32768))} | {bb((True, 32768))} | {se('decode_plain')} | {se('decode_k3')} | {s[1] if s else '-'} |")
    L.append("\n## E1 depth variants of Qwen3.5-4B: predicted vs measured\n")
    pv = pred_txt(H / "e1_predictor.txt")
    sp = {}
    for p in (H / "sim_pred").glob("*.json"):
        sp[p.stem] = json.loads(p.read_text())
    base_q = rep(H / "evals/4b_base_quick.json")
    bq = cats(base_q, QCATS)
    L.append("| variant | layers | pred ΔMMLU-Pro | zero-shot: knowledge / lm / code_ll / math / code (ratio to base) | healed 8M: same | "
             "plain step ms: pre-capture pred / bench / capture | pred err | k3 cycle ms: pred / capture | pred err | sim after capture (plain / k3) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    base_p = pv.get("Qwen/Qwen3.5-4B-Base", {})
    order = ["4b_drop17", "4b_loop17", "4b_drop17-18", "4b_loop16-19", "4b_drop16-18,20", "4b_loop8-23", "4b_vocab96k", "4b_vocab64k", "4b_ffn7680", "4b_ffn6144"]
    order += sorted(d.name for d in (ROOT / "models/hwopt").iterdir() if d.is_dir() and d.name not in order and (d / "variant.json").exists())
    for v in order:
        def ratios(r):
            c = cats(r, QCATS)
            # lm and code_ll are bits/byte (lower is better): ratio = base / variant so that > 1 is always better
            return " / ".join((f"{(bq[k] / c[k]) if k in ('lm', 'code_ll') else (c[k] / bq[k]):.3f}" if k in c and k in bq and bq[k] and c[k] else "-")
                              for k in QCATS) if r and bq else "-"
        zs, hl = rep(H / f"evals/{v}_zs.json"), rep(H / f"evals/{v}_h8m.json")
        s_ = sp.get(v, {})
        b = bench(H / "e1" / f"bench_{v.replace(',', '_')}.log")
        sr = simrep(f"hw_{v.replace(',', '_')}")
        dp = f"{pv[v]['mmlu_pro'] - base_p['mmlu_pro']:+.1f}" if v in pv and base_p else "-"
        pp = s_["decode_plain"]["est_ms"] if s_ else None
        pk = s_["decode_k3"]["est_ms"] if s_ and "decode_k3" in s_ else None
        bp = b[(False, 4096)]["step_ms"] if b and (False, 4096) in b else None
        cp = sr[0]["decode_plain"]["meas"] if sr and "decode_plain" in sr[0] else None
        ck = sr[0]["decode_k3"]["meas"] if sr and "decode_k3" in sr[0] else None
        f = lambda x: f"{x:.3f}" if x is not None else "-"  # noqa: E731
        e = lambda p_, m_: f"{(p_ / m_ - 1) * 100:+.1f}%" if p_ is not None and m_ is not None else "-"  # noqa: E731
        L.append(f"| {v} | {s_.get('n_layers', '-')} | {dp} | {ratios(zs)} | {ratios(hl)} | {f(pp)} / {f(bp)} / {f(cp)} | {e(pp, cp or bp)} | "
                 f"{f(pk)} / {f(ck)} | {e(pk, ck)} | "
                 + (f"{sr[0]['decode_plain']['err'] * 100:+.1f}% / {sr[0]['decode_k3']['err'] * 100:+.1f}%" if sr and 'decode_k3' in sr[0] else "-") + " |")
    L.append("\nBase quick-suite categories: " + (", ".join(f"{k} {v:.4f}" for k, v in bq.items()) if bq else "not yet run"))
    L.append("\nNotes: sim tok/s at the locked 1860 MHz clock of the capture; bench_fast runs at the current clock. Predictor counts looped "
             "layers as extra parameters (upper bound for a weight-shared loop).")
    txt = "\n".join(L)
    (H / "REPORT.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
