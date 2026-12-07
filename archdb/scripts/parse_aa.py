"""Artificial Analysis leaderboard (saved page, raw/manual/artificial_analysis/*.html) -> build/aa_models.parquet + rows for evals.
Source: the page's embedded `initialModels` JSON (per-benchmark scores 0..1, prices) + the rendered table (index, cost/time per task, TTFA)."""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = sorted((ROOT / "raw/manual/artificial_analysis").glob("leaderboard_*.html"))


def rsc(s):
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', s, re.S)
    return "".join(json.loads('"' + c + '"') for c in chunks)


def initial_models(big):
    i = big.find('"initialModels":')
    j = big.index("[", i)
    depth = 0
    for k in range(j, len(big)):
        depth += {"[": 1, "]": -1}.get(big[k], 0)
        if depth == 0:
            return json.loads(big[j:k + 1])


class T(HTMLParser):
    def __init__(s):
        super().__init__(); s.rows = []; s.cell = None; s.row = None; s.skip = 0

    def handle_starttag(s, t, a):
        s.skip += t in ("svg", "script", "style")
        if t == "tr": s.row = []
        if t in ("td", "th"): s.cell = []

    def handle_endtag(s, t):
        s.skip -= t in ("svg", "script", "style")
        if t in ("td", "th") and s.row is not None: s.row.append(" ".join("".join(s.cell).split())); s.cell = None
        if t == "tr" and s.row is not None: s.rows.append(s.row); s.row = None

    def handle_data(s, d):
        if s.cell is not None and not s.skip: s.cell.append(d + " ")


def num(x):
    x = (x or "").replace("$", "").replace(",", "")
    try:
        return float(x)
    except ValueError:
        return None


def load():
    if not SRC:
        return pd.DataFrame(), []
    f = SRC[-1]
    date = f.stem.split("_")[-1]
    s = f.read_text(encoding="utf-8", errors="replace")
    ms = initial_models(rsc(s))
    t = T(); t.feed(s[s.find("<table"):s.find("</table>") + 8])
    tab = {r[0]: r for r in t.rows[2:] if len(r) >= 7}
    recs, evals = [], []
    for m in ms:
        r = tab.get(m["name"], [None] * 8)
        rec = dict(slug=m["slug"], name=m["name"], creator=m.get("modelCreatorName"), is_reasoning=m.get("isReasoning"),
                   open_weights=m.get("isOpenWeights"), param_class=m.get("paramClass"), deprecated=m.get("deprecated"),
                   context_tokens=m.get("contextWindowTokens"), intelligence_index=m.get("intelligenceIndex"),
                   omniscience=m.get("omniscience"), price_in_per_1m=m.get("price1mInputTokens"),
                   price_out_per_1m=m.get("price1mOutputTokens"), cost_per_task_usd=num(r[4]), time_per_task_min=num(r[5]),
                   first_answer_token_s=num(r[6]), scores_json=json.dumps(m.get("scores") or {}), snapshot=date,
                   source_url="https://artificialanalysis.ai/leaderboards/models")
        recs.append(rec)
        for b, v in (m.get("scores") or {}).items():
            if v is not None:
                evals.append(dict(name=m["name"], slug=m["slug"], benchmark=b.replace("-", "_"), value=float(v) * 100))
        if m.get("intelligenceIndex") is not None:
            evals.append(dict(name=m["name"], slug=m["slug"], benchmark="aa_intelligence_index", value=float(m["intelligenceIndex"])))
    return pd.DataFrame(recs), evals


if __name__ == "__main__":
    d, e = load()
    print(len(d), "models,", len(e), "scores")
    print(d.head(3).T)
