"""llama.cpp performance discussions (GitHub, raw HTML) + annotated paper throughput tables -> build/throughput.parquet

llama.cpp threads: #15013 CUDA, #4167 Apple Silicon, #10879 Vulkan. The opening-post scoreboard uses Llama-2-7B
Q4_0 (llama-bench pp512 = prefill tok/s for a 512-token prompt, tg128 = decode tok/s generating 128 tokens, batch 1).
Comment tables (llama-bench output) carry their own model/size/params/backend/test columns.
Only the first page of comments is in the raw HTML (GitHub paginates).
"""
from __future__ import annotations

import re
from pathlib import Path

import lxml.html
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/throughput"
OUT = ROOT / "build"
THREADS = {15013: "CUDA", 4167: "Metal (Apple Silicon)", 10879: "Vulkan"}


def num(s):
    m = re.match(r"\s*([0-9][0-9,.]*)\s*(?:±\s*([0-9.]+))?", s or "")
    return (float(m.group(1).replace(",", "")), float(m.group(2)) if m.group(2) else None) if m else (None, None)


def main():
    rows = []
    for n, backend in THREADS.items():
        f = RAW / f"llamacpp_disc_{n}.html"
        if not f.exists():
            continue
        doc = lxml.html.parse(str(f)).getroot()
        url = f"https://github.com/ggml-org/llama.cpp/discussions/{n}"
        for ti, tb in enumerate(doc.xpath("//table")):
            trs = tb.xpath(".//tr")
            if not trs:
                continue
            hdr = [re.sub(r"\s+", " ", c.text_content()).strip() for c in trs[0].xpath("./td|./th")]
            hl = [h.lower() for h in hdr]
            body = [[re.sub(r"\s+", " ", c.text_content()).strip() for c in tr.xpath("./td|./th")] for tr in trs[1:]]
            if "test" in hl and "t/s" in hl:  # llama-bench output
                ix = {h: i for i, h in enumerate(hl)}
                for r in body:
                    if len(r) != len(hdr):
                        continue
                    v, sd = num(r[ix["t/s"]])
                    test = r[ix["test"]].replace(" ", "")
                    rows.append(dict(source=url, source_kind="llamacpp_comment", table=ti, engine="llama.cpp",
                                     backend=r[ix["backend"]] if "backend" in ix else backend, chip=None,
                                     model=r[ix["model"]], model_size=r[ix.get("size", 0)], params=r[ix.get("params", 0)],
                                     test=test, phase="prefill" if test.startswith("pp") else "decode" if test.startswith("tg") else test,
                                     n_tokens=int(re.sub(r"\D", "", test) or 0) or None, batch=1, tok_s=v, tok_s_sd=sd,
                                     extra=" | ".join(f"{h}={c}" for h, c in zip(hdr, r) if h.lower() in ("ngl", "fa", "threads", "sm", "n_ubatch", "type_k"))))
            elif any("pp512" in h or "pp [t/s]" in h for h in hl) or any("tg" in h for h in hl) and hl and hl[0] in ("chip", ""):
                for r in body:
                    if not r or not r[0]:
                        continue
                    chip = r[0]
                    for h, c in zip(hdr, r):
                        hl_ = h.lower()
                        m = re.match(r"(?:(f16|q8_0|q4_0)\s*)?(pp|tg)\s*(\d+)?", hl_.replace("[t/s]", "").replace("t/s", "").strip())
                        if not m or not c:
                            continue
                        v, sd = num(c)
                        if v is None:
                            continue
                        rows.append(dict(source=url, source_kind="llamacpp_scoreboard", table=ti, engine="llama.cpp",
                                         backend=backend, chip=chip, model="Llama-2-7B", model_size=None, params="6.74 B",
                                         quant=(m.group(1) or "q4_0").upper(), test=f"{m.group(2)}{m.group(3) or ('512' if m.group(2) == 'pp' else '128')}",
                                         phase="prefill" if m.group(2) == "pp" else "decode",
                                         n_tokens=int(m.group(3)) if m.group(3) else (512 if m.group(2) == "pp" else 128),
                                         batch=1, tok_s=v, tok_s_sd=sd,
                                         extra=" | ".join(f"{h}={c}" for h, c in zip(hdr, r) if not re.match(r"(f16|q8_0|q4_0)?\s*(pp|tg)", h.lower()))))
    df = pd.DataFrame(rows)
    if len(df):
        df["quant"] = df.get("quant")
        m = df["quant"].isna() & df["model"].notna()
        df.loc[m, "quant"] = df.loc[m, "model"].str.extract(r"(Q\d_\w+|F16|BF16|Q8_0|IQ\d\w*)", expand=False)
        df = df.drop_duplicates(["source", "chip", "model", "test", "tok_s", "backend"])
    eff = OUT / "effects.parquet"
    if eff.exists():
        e = pd.read_parquet(eff)
        t = e[e.kind == "throughput"]
        df = pd.concat([df, pd.DataFrame(dict(source="https://arxiv.org/abs/" + t.arxiv, source_kind="paper_table",
                                              table=t.table, engine=None, backend=None, chip=None, model=t.arm,
                                              test=t.metric, phase=None, tok_s=t.value, extra=t.what.str[:200]))])
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import parse_manual  # AA providers (tok/s per endpoint), AA model medians, OpenCompass speed, MLPerf v6.1
    df = pd.concat([df, pd.DataFrame(parse_manual.throughput_rows())], ignore_index=True)
    df.to_parquet(OUT / "throughput.parquet")
    print(f"throughput rows {len(df)}; by kind {df.source_kind.value_counts().to_dict()}")
    sb = df[df.source_kind == "llamacpp_scoreboard"]
    print(sb[sb.phase == "decode"].sort_values("tok_s", ascending=False)[["backend", "chip", "quant", "tok_s"]].head(8).to_string())


if __name__ == "__main__":
    main()
