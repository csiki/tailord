"""Fetch arXiv metadata + all tables (verbatim) for the papers in curated/papers.yaml.

    .venv/bin/python archdb/scripts/fetch_papers.py            # all (resumable)
    .venv/bin/python archdb/scripts/fetch_papers.py 2502.05171 # one

raw/papers/<id>/meta.json   {id, title, published, authors, abstract}
raw/papers/<id>/tables.json [{idx, caption, rows: [[cell, ...], ...], source: html|latex}]
HTML (arxiv.org/html/<id>) first; LaTeX source (arxiv.org/e-print/<id>) fallback: tabular environments split into
rows/cells with LaTeX markup stripped. Content is data only.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml
import lxml.html

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "raw/papers"
S = requests.Session()
S.headers["User-Agent"] = "archdb-research/0.1 (mailto:none)"


def get(url, **kw):
    for i in range(4):
        try:
            r = S.get(url, timeout=60, **kw)
            if r.status_code in (429, 503):
                time.sleep(15 * (i + 1))
                continue
            return r
        except requests.RequestException:
            time.sleep(5 * (i + 1))
    return None


def meta(aid):
    r = get(f"https://arxiv.org/abs/{aid}")
    if r is None or r.status_code != 200:
        return None
    doc = lxml.html.fromstring(r.content)
    g = lambda n: [e.get("content") for e in doc.xpath(f'//meta[@name="{n}"]')]
    t = g("citation_title")
    if not t:
        return None
    ab = g("citation_abstract")
    return dict(id=aid, title=re.sub(r"\s+", " ", t[0]), published=(g("citation_date") or [""])[0].replace("/", "-"),
                authors=g("citation_author")[:30], abstract=re.sub(r"\s+", " ", ab[0]) if ab else "")


def cell_text(c):
    for a in c.xpath('.//*[local-name()="annotation" or local-name()="annotation-xml"]'):
        a.getparent().remove(a)
    return re.sub(r"\s+", " ", c.text_content()).strip()


def html_tables(aid):
    r = get(f"https://arxiv.org/html/{aid}")
    if r is None or r.status_code != 200 or "ltx_table" not in r.text:
        return None
    doc = lxml.html.fromstring(r.content)
    out = []
    for i, fig in enumerate(doc.xpath('//figure[contains(concat(" ", @class, " "), " ltx_table ")]')):
        cap = fig.xpath('.//figcaption')
        rows, pending = [], {}  # pending[col] = [remaining_rows, text] for rowspan
        for tr in fig.xpath('.//tr'):
            cells, col = [], 0
            for c in tr.xpath('./td|./th'):
                while col in pending:
                    cells.append(pending[col][1])
                    pending[col][0] -= 1
                    if pending[col][0] <= 0:
                        del pending[col]
                    col += 1
                t = cell_text(c)
                span = int(c.get("colspan", 1) or 1)
                rs = int(c.get("rowspan", 1) or 1)
                for k in range(span):
                    cells.append(t)
                    if rs > 1:
                        pending[col] = [rs - 1, t]
                    col += 1
            while col in pending:
                cells.append(pending[col][1])
                pending[col][0] -= 1
                if pending[col][0] <= 0:
                    del pending[col]
                col += 1
            if any(cells):
                rows.append(cells)
        if rows:
            out.append(dict(idx=i, caption=cell_text(cap[0]) if cap else "", rows=rows, source="html"))
    return out


TEX_STRIP = [(r"\\(textbf|textit|emph|underline|mathbf|mathrm|text|texttt|textsc|bf|it)\{([^{}]*)\}", r"\2"),
             (r"\\(multicolumn|multirow)\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\2"),
             (r"\\(hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(\([^)]*\))?\{[^}]*\}|centering|small|"
              r"footnotesize|scriptsize|tiny|rowcolor\{[^}]*\}|cellcolor\{[^}]*\}|color\{[^}]*\}|bfseries)", ""),
             (r"\$", ""), (r"\\%", "%"), (r"~", " "), (r"\\pm", "±"), (r"\\times", "×"), (r"\\\w+", "")]


def latex_tables(aid):
    r = get(f"https://arxiv.org/e-print/{aid}")
    if r is None or r.status_code != 200:
        return None
    data = r.content
    texts = []
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".tex") and m.size < 5_000_000:
                    texts.append(tf.extractfile(m).read().decode("utf8", "ignore"))
    except tarfile.TarError:
        try:
            texts.append(gzip.decompress(data).decode("utf8", "ignore"))
        except OSError:
            texts.append(data.decode("utf8", "ignore"))
    src = "\n".join(texts)
    src = re.sub(r"(?<!\\)%.*", "", src)
    out = []
    for i, m in enumerate(re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", src, re.S)):
        body = m.group(1)
        cap = re.search(r"\\caption\{(.*?)\}\s*(\\label|\n)", body, re.S)
        tab = re.search(r"\\begin\{tabular[x*]?\}(?:\{[^\n]*?\})+(.*?)\\end\{tabular[x*]?\}", body, re.S)
        if not tab:
            continue
        rows = []
        for line in re.split(r"\\\\", tab.group(1)):
            for a, b in TEX_STRIP:
                line = re.sub(a, b, line)
            cells = [re.sub(r"\s+", " ", c.replace("{", "").replace("}", "")).strip() for c in line.split("&")]
            if any(cells):
                rows.append(cells)
        capt = cap.group(1) if cap else ""
        for a, b in TEX_STRIP:
            capt = re.sub(a, b, capt)
        out.append(dict(idx=i, caption=re.sub(r"\s+", " ", capt.replace("{", "").replace("}", "")).strip()[:1500],
                        rows=rows, source="latex"))
    return out


def one(aid):
    d = OUT / aid.replace("/", "_")
    if (d / "tables.json").exists() and not FORCE_HTML:
        if not (d / "meta.json").exists():
            m = meta(aid)
            if m:
                (d / "meta.json").write_text(json.dumps(m, indent=1))
                return aid, "meta added"
        return aid, "cached"
    if FORCE_HTML and (d / "tables.json").exists():
        old = json.loads((d / "tables.json").read_text())
        if not old or old[0].get("source") != "html":
            return aid, "cached (latex)"
        t = html_tables(aid)
        if t:
            (d / "tables.json").write_text(json.dumps(t))
        return aid, f"html refreshed {len(t or [])}"
    d.mkdir(parents=True, exist_ok=True)
    m = meta(aid)
    if m:
        (d / "meta.json").write_text(json.dumps(m, indent=1))
    t = html_tables(aid)
    if not t:
        t = latex_tables(aid) or []
    (d / "tables.json").write_text(json.dumps(t))
    return aid, f"{(m or {}).get('title', '?')[:70]} | {len(t)} tables ({t[0]['source'] if t else '-'})"


FORCE_HTML = False
REFRESH_LIST = ROOT / "logs/refresh_ids.txt"


def main():
    global FORCE_HTML
    if sys.argv[1:2] == ["--refresh-html"]:
        FORCE_HTML = True
        sys.argv.pop(1)
    papers = yaml.safe_load(open(ROOT / "curated/papers.yaml"))["papers"]
    ids = sys.argv[1:] or [p["arxiv"] for p in papers if p.get("arxiv")]
    if FORCE_HTML and REFRESH_LIST.exists():
        ids = REFRESH_LIST.read_text().split()
    with ThreadPoolExecutor(3) as ex:
        for aid, msg in ex.map(one, ids):
            print(aid, msg, flush=True)


if __name__ == "__main__":
    main()
