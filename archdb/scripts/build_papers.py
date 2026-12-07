"""raw/papers/* + curated/papers.yaml + curated/table_annotations.yaml ->
build/papers.parquet, build/paper_tables.parquet, build/paper_cells.parquet, build/effects.parquet

paper_cells: every table cell in long form: (arxiv, table, row, section, row_label, col, col_header, raw, value)
  header rows = leading rows until the first row with >= 1 numeric cell after column 0;
  section rows = rows whose non-empty cells are all identical (e.g. "Llama init" spanning all columns).
effects: cells of annotated tables (curated/table_annotations.yaml) with axis / controlled / description, the
  metric mapped to a benchmark id, and arm = section + row label.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw/papers"
OUT = ROOT / "build"
NUM = re.compile(r"^[\s(+]*([-−–]?\d+(?:[.,]\d+)?(?:\s*[×x]\s*10\^?\s*[-−]?\d+)?)\s*(%|×|x)?")


BENCH_RE = [(r"mmlu.?pro", "mmlu_pro"), (r"\bmmlu\b|^mmlu", "mmlu"), (r"arc.?c|arc.?challenge", "arc_c"),
            (r"arc.?e|arc.?easy", "arc_e"), (r"hella|^hs$", "hellaswag"), (r"wino|^wg$", "winogrande"),
            (r"piqa", "piqa"), (r"siqa", "siqa"), (r"obqa|openbook", "openbookqa"), (r"boolq", "boolq"),
            (r"lambada", "lambada"), (r"gsm.?8k", "gsm8k"), (r"math.?500", "math500"), (r"^math\b|minerva", "math"),
            (r"human.?eval\+|he\+", "humaneval_plus"), (r"human.?eval", "humaneval"), (r"mbpp\+", "mbpp_plus"),
            (r"mbpp", "mbpp"), (r"bbh|big.?bench.?hard", "bbh"), (r"gpqa", "gpqa"), (r"ifeval", "ifeval"),
            (r"triviaqa|^tqa", "triviaqa"), (r"\bnq\b|natural.?q", "naturalqs"), (r"drop", "drop"),
            (r"aime.?24|aime24", "aime24"), (r"aime.?25|aime25", "aime25"), (r"c.?eval", "ceval"), (r"cmmlu", "cmmlu"),
            (r"agieval", "agieval"), (r"truthful", "truthfulqa"), (r"commonsense|c-qa|csqa", "commonsenseqa"),
            (r"sciq", "sciq"), (r"ppl|perplex", "ppl"), (r"wikitext|wiki2", "wikitext_ppl"), (r"c4", "c4_ppl"),
            (r"nll|loss", "loss"), (r"avg|average|overall", "avg")]


def bench_of(h):
    h = (h or "").lower()
    for rx, b in BENCH_RE:
        if re.search(rx, h):
            return b
    return None


def parse_num(s):
    if not isinstance(s, str):
        return None
    t = s.replace("−", "-").replace("–", "-").replace(",", "").strip()
    t = re.sub(r"^\*+|\*+$", "", t)
    m = re.match(r"^\(?([-+]?\d*\.?\d+)\s*(?:×|x|\\times)\s*10\^?\{?([-+]?\d+)\}?", t)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    m = re.match(r"^\(?([-+]?\d*\.?\d+)(?:e([-+]?\d+))?\s*(%|×|x|B|M|T|K)?\)?(\s|$|/|±|\()", t + " ")
    if not m:
        return None
    v = float(m.group(1)) * (10 ** int(m.group(2)) if m.group(2) else 1)
    return v


STRICT = re.compile(r"^[\s(+\-−–]*\d[\d.,]*\s*(%|±\s*[\d.]+|\(\s*[+\-−]?[\d.]+\s*\))?\s*\)?\s*[*†‡]*$")


def is_numeric_row(r):
    """data row = >= 1 plain number after the label (unit-suffixed labels like 7B / 125M / W4 count as header text)"""
    cells = [c for c in r[1:] if c]
    return sum(bool(STRICT.match(c)) for c in cells) >= max(1, len(cells) // 3)


def cells_of(aid, t):
    rows = t["rows"]
    h = 0
    while h < len(rows) and h < 6 and not is_numeric_row(rows[h]):
        ne = [c for c in rows[h] if c]
        if h > 0 and len(rows[h]) > 2 and ne and len(set(ne)) == 1:
            break  # section row ends the header
        h += 1
    header_rows = rows[:h] if h < len(rows) else rows[:1]
    ncol = max(len(r) for r in rows)
    headers = []
    for j in range(ncol):
        parts = []
        for r in header_rows:
            if j < len(r) and r[j] and (not parts or parts[-1] != r[j]):
                parts.append(r[j])
        headers.append(" / ".join(parts))
    out, section = [], ""
    for i, r in enumerate(rows[len(header_rows):], start=len(header_rows)):
        ne = [c for c in r if c]
        if ne and len(set(ne)) == 1 and len(r) > 2 and (parse_num(ne[0]) is None or len(ne) >= 3):
            section = ne[0]
            continue
        k = next((j for j, c in enumerate(r) if j > 0 and parse_num(c) is not None), len(r))
        k = max(1, min(k, 3))
        lab = []
        for c in r[:k]:
            if c and c not in lab:
                lab.append(c)
        label = " / ".join(lab)
        for j, c in enumerate(r[k:], start=k):
            if c == "":
                continue
            out.append(dict(arxiv=aid, table=t["idx"], row=i, section=section, row_label=label, col=j,
                            col_header=headers[j] if j < len(headers) else "", raw=c, value=parse_num(c)))
    return out


def main():
    reg = {p["arxiv"]: p for p in yaml.safe_load(open(ROOT / "curated/papers.yaml"))["papers"]}
    papers, tables, cells = [], [], []
    for d in sorted(RAW.iterdir()):
        aid = d.name
        m = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        t = json.loads((d / "tables.json").read_text()) if (d / "tables.json").exists() else []
        p = reg.get(aid, {})
        papers.append(dict(arxiv=aid, title=m.get("title"), published=m.get("published"),
                           authors=", ".join(m.get("authors", [])[:8]), abstract=m.get("abstract"),
                           role=p.get("role"), note=p.get("note"), n_tables=len(t),
                           table_source=t[0]["source"] if t else None, url=f"https://arxiv.org/abs/{aid}"))
        for x in t:
            tables.append(dict(arxiv=aid, table=x["idx"], caption=x["caption"], source=x["source"],
                               n_rows=len(x["rows"]), rows_json=json.dumps(x["rows"])))
            cells += cells_of(aid, x)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(papers).to_parquet(OUT / "papers.parquet")
    pd.DataFrame(tables).to_parquet(OUT / "paper_tables.parquet")
    C = pd.DataFrame(cells)
    tables_cap = {(t["arxiv"], t["table"]): t["caption"] for t in tables}
    C.to_parquet(OUT / "paper_cells.parquet")
    print(f"papers {len(papers)}, tables {len(tables)}, cells {len(C)}, numeric {C.value.notna().sum()}")

    ann_p = ROOT / "curated/table_annotations.yaml"
    if not ann_p.exists():
        return
    effects = []
    anns = yaml.safe_load(open(ann_p))["tables"]
    done = {(a["paper"], a["table"]) for a in anns}
    AXIS_RX = [("mixer", r"linear recurren|linear rnn|\brnns?\b|recurrentgemma|griffin|mamba|\bssm|state space|rwkv|deltanet|retention|lightning attention|linear attention"),
               ("looping", r"loop|recurren|recursi|ponder|depth scaling|think deeper|universal transformer"),
               ("moe", r"mixture[- ]of[- ]experts|\bmoe\b|experts"), ("quant", r"quantiz|low-bit|1-bit|ternary|bitnet|int4|fp8|\bbits?\b"),
               ("distill", r"distill|pruning|prune|minitron|lineariz"), ("mixer", r"hybrid|mamba|ssm|state space|linear attention|rwkv|deltanet|recurrent|linear rnn|linear sequence"),
               ("attention", r"attention|kv cache|kv-cache|latent attention|mla\b|sparse attention"), ("scaling", r"scaling law|compute-optimal|chinchilla|over-training|predict"),
               ("shape", r"depth|width|normaliz|layernorm|residual|connections|embedding|vocabulary|tokeniz"), ("mtp", r"multi-token|speculative"),
               ("posttrain", r"reinforcement|rlhf|preference|instruction|reasoning model"), ("data", r"data|corpus|curation")]
    meta = {p_["arxiv"]: p_ for p_ in papers}
    for (aid, ti), g in C.groupby(["arxiv", "table"]):
        if (aid, ti) in done or reg.get(aid, {}).get("role") in (None,):
            continue
        title = (meta.get(aid, {}).get("title") or "").lower()
        axis = next((ax for ax, rx in AXIS_RX if re.search(rx, title)), None)
        if axis is None or reg.get(aid, {}).get("role") == "report" and axis in ("data",):
            continue
        cap = tables_cap.get((aid, ti), "")
        anns.append(dict(paper=aid, table=int(ti), axis=axis, kind="auto", controlled=None, what=cap[:300] or title, auto=True))
    for a in anns:
        sub = C[(C.arxiv == a["paper"]) & (C.table == a["table"])]
        if sub.empty:
            print("missing", a["paper"], a["table"])
            continue
        mets = a.get("metrics") or {}
        tr = a.get("transpose")
        if tr is None and not mets:
            rl = sub.drop_duplicates("row").row_label.map(bench_of).notna().mean()
            ch = sub.drop_duplicates("col").col_header.map(bench_of).notna().mean()
            tr = bool(rl > ch + 0.2)
        a["transpose"] = tr
        for _, c in sub.iterrows():
            key = next((k for k in mets if re.search(k, c.col_header)), None) if mets else None
            if mets and key is None:
                continue
            arm_l, met_h = ((c.section + " | " if c.section else "") + c.row_label), c.col_header
            if a.get("transpose"):
                arm_l, met_h = c.col_header, (c.section + " | " if c.section else "") + c.row_label
            effects.append(dict(arxiv=a["paper"], table=a["table"], axis=a["axis"], kind=a.get("kind", "controlled"),
                                controlled=a.get("controlled", True), what=a["what"],
                                arm=arm_l,
                                metric=mets.get(key, met_h) if mets else (bench_of(met_h) or met_h),
                                col_header=c.col_header, raw=c.raw, value=c.value,
                                higher_is_better=a.get("higher_is_better", True), shots=a.get("shots"), transposed=bool(tr),
                                tokens=a.get("tokens"), params=a.get("params"), notes=a.get("notes")))
    E = pd.DataFrame(effects)
    E.to_parquet(OUT / "effects.parquet")
    print(f"effects rows {len(E)} (hand {int((E.kind != 'auto').sum())}, auto {int((E.kind == 'auto').sum())}) from {len(anns)} tables; axes "
          f"{E.axis.value_counts().to_dict() if len(E) else {}}")


if __name__ == "__main__":
    main()
