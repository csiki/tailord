"""Parse browser-saved sources in raw/manual/ (MHTML pages, JSON, XLSX) into eval / throughput / fact rows.

Each loader returns plain dict rows; build_evals.py / build_throughput.py / build_papers-side code add them to the tables.
Every row keeps source_url + snapshot date. Values: percent for rates (0-100), Elo / index / tok/s raw.

  evals_rows()       AA models page (39 benchmarks + index), AA providers (index per endpoint), OpenCompass JSON,
                     HELM Capabilities, LiveBench, LiveCodeBench, lab blog tables (Qwen 3.5/3.6/3.7/3.8-Omni)
  throughput_rows()  AA providers (tok/s, TTFT per provider x model), AA models (median tok/s), MLPerf Inference v6.1
                     (tokens/s per system), OpenCompass inferenceSpeed
  aa_models()        AA models page as a wide table (prices, speed, license, all benchmark columns)
  blog_facts()       sentences with numbers + architecture / training keywords from saved blog posts
"""
from __future__ import annotations

import email
import json
import re
import zipfile
from pathlib import Path

import lxml.html

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "raw/manual"


# ---------- helpers ----------
def mhtml(f):
    raw = Path(f).read_bytes()
    loc = re.search(rb"Snapshot-Content-Location: (\S+)", raw)
    html = next(p.get_payload(decode=True) for p in email.message_from_bytes(raw).walk() if p.get_content_type() == "text/html")
    return (loc.group(1).decode() if loc else None), html.decode("utf-8", "replace")


def tables(html):
    doc = lxml.html.fromstring(html)
    for bad in doc.xpath("//svg|//script|//style"):
        bad.drop_tree()
    out = []
    for t in doc.xpath("//table"):
        rows = [[re.sub(r"\s+", " ", " ".join(c.itertext())).strip() for c in tr.xpath("./th|./td")] for tr in t.xpath(".//tr")]
        out.append([r for r in rows if r])
    return out, doc


def num(x):
    if x is None:
        return None
    s = str(x).replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.fullmatch(r"[-+]?\d+(\.\d+)?", s)
    return float(s) if m else None


def bench_id(s):
    s = re.sub(r"&amp;", "&", s)
    return re.sub(r"[^a-z0-9.]+", "_", s.lower()).strip("_")


def date_of(f):
    m = re.search(r"(\d{4}-\d{2}-\d{2})", Path(f).name)
    return m.group(1) if m else None


def ev(model, bench, value, harness_id, harness, url, snap, metric=None, setting="chat", kind="leaderboard", verified="primary", **meta):
    return dict(model_key=model, benchmark=bench, value=value, metric=metric, n_shot=None, cot=None, setting=setting,
                harness_id=harness_id, harness=harness, source_url=url, source_kind=kind, verified=verified,
                meta=json.dumps(dict(snapshot=snap, **meta), default=str))


# AA header "AA-Omniscience v1.1 Accuracy Knowledge" -> name part before the description. Known descriptions are the
# lower-case / generic tail; we keep the full header in meta and use a short id = first 1-4 tokens up to the version.
AA_SHORT = [
    ("Artificial Analysis Intelligence Index", "aa_intelligence_index"), ("AA-Omniscience Net Score", "aa_omniscience_net"),
    ("AA-Briefcase", "aa_briefcase_elo"), ("AA-Omniscience v1.1 Accuracy", "aa_omniscience_accuracy"),
    ("AA-Omniscience v1.1 Non-Hallucination", "aa_omniscience_non_hallucination"), ("AutomationBench-AA", "automationbench_aa"),
    ("Terminal-Bench-Science", "terminal_bench_science"), ("FrontierCode-AA 2.0", "frontiercode_aa_2"),
    ("HLE-Diamond", "hle_diamond"), ("GDP.pdf", "gdp_pdf"), ("Terminal-Bench 4.0", "terminal_bench_4"),
    ("CritPt v2", "critpt_v2_hard"), ("AA-AnalystAgent", "aa_analyst_agent"), ("Harvey LAB-AA", "harvey_lab_aa"),
    ("EnterpriseOps-Gym-AA", "enterpriseops_gym_aa"), ("GDPval-AA", "gdpval_aa_elo"), ("AA-3D", "aa_3d_elo"),
    ("Code2Video-AA", "code2video_aa_elo"), ("ITBench-AA", "itbench_aa"), ("MLCR-AA", "mlcr_aa"), ("MMMU-Pro", "mmmu_pro"),
    ("FrontierCode 1.1", "frontiercode_1_1"), ("HealthBench Professional", "healthbench_professional"),
    ("HealthBench", "healthbench"), ("VIALS-AA", "vials_aa"), ("MKA", "mka"), ("Humanity's Last Exam", "hle"),
    ("AA-LCR", "aa_lcr"), ("SciCode", "scicode"), ("CritPt", "critpt"), ("Terminal-Bench Hard", "terminal_bench_hard"),
    ("Terminal-Bench 2.1", "terminal_bench_2_1"), ("²-Bench Telecom", "tau2_bench_telecom"), ("GPQA Diamond", "gpqa_diamond"),
    ("IFBench", "ifbench"), ("³-Banking", "tau3_banking"), ("APEX-Agents-AA", "apex_agents_aa"),
    ("LiveCodeBench", "livecodebench"), ("AIME 2025", "aime_2025"),
]
AA_NONBENCH = ("Model", "API Provider", "Context Window", "Creator", "License", "Further Analysis", "Cost per Task",
               "Input Price", "Output Price", "Cache Hit Price", "Cache Write Price", "Time per Task", "Average tok/s",
               "First Answer Token", "First Token", "Error Rate")


def aa_short(h):
    for k, v in AA_SHORT:
        if h.startswith(k) or k in h[:40]:
            return v
    return bench_id(h)[:40]


def aa_table(f):
    url, html = mhtml(f)
    t = max(tables(html)[0], key=len)
    hi = next(i for i, r in enumerate(t) if "Model" in r)
    return url, t[hi], [r for r in t[hi + 1:] if len(r) == len(t[hi])]


def ctx_tokens(s):
    m = re.fullmatch(r"([\d.]+)([kM])", s or "")
    return int(float(m.group(1)) * (1e3 if m.group(2) == "k" else 1e6)) if m else None


# ---------- loaders ----------
def aa_models():
    fs = sorted((M / "artificial_analysis").glob("models_*.mhtml"))
    if not fs:
        return []
    url, h, rows = aa_table(fs[-1])
    snap = date_of(fs[-1])
    out = []
    for r in rows:
        d = dict(zip(h, r))
        rec = dict(name=d["Model"], creator=d.get("Creator"), license=d.get("License"),
                   open_weights=(d.get("License") or "").lower() not in ("proprietary", ""),
                   is_reasoning=bool(re.search(r"\((max|x?high|medium|low|minimal|reasoning|thinking)", d["Model"], re.I)),
                   context_tokens=ctx_tokens(d.get("Context Window")), snapshot=snap, source_url=url)
        for k, col in (("cost_per_task_usd", "Cost per Task"), ("price_in_per_1m", "Input Price"), ("price_out_per_1m", "Output Price"),
                       ("price_cache_hit_per_1m", "Cache Hit Price"), ("price_cache_write_per_1m", "Cache Write Price"),
                       ("time_per_task_min", "Time per Task"), ("tok_s", "Average tok/s"), ("first_answer_token_s", "First Answer Token"),
                       ("first_token_s", "First Token")):
            hh = next((x for x in h if x.startswith(col)), None)
            rec[k] = num(d.get(hh)) if hh else None
        scores = {aa_short(x): num(v) for x, v in d.items() if not x.startswith(AA_NONBENCH) and num(v) is not None}
        rec["intelligence_index"] = scores.get("aa_intelligence_index")
        rec["scores_json"] = json.dumps(scores)
        out.append(rec)
    return out


def _aa_model_evals():
    fs = sorted((M / "artificial_analysis").glob("models_*.mhtml"))
    if not fs:
        return []
    url, h, rows = aa_table(fs[-1])
    snap = date_of(fs[-1])
    out = []
    for r in rows:
        d = dict(zip(h, r))
        for col, v in d.items():
            if col.startswith(AA_NONBENCH) or num(v) is None:
                continue
            b = aa_short(col)
            metric = "elo" if b.endswith("_elo") else "index" if b in ("aa_intelligence_index", "aa_omniscience_net") else "pct"
            out.append(ev(d["Model"], b, num(v), "artificial_analysis", "Artificial Analysis evaluation suite (own runs)", url, snap,
                          metric=metric, header=col))
    return out


def _aa_providers():
    fs = sorted((M / "artificial_analysis").glob("providers_*.mhtml"))
    if not fs:
        return [], []
    url, h, rows = aa_table(fs[-1])
    snap = date_of(fs[-1])
    evs, thr = [], []
    col = lambda name: next((x for x in h if x.startswith(name)), None)  # noqa: E731
    for r in rows:
        d = dict(zip(h, r))
        prov, model = d["API Provider"], d["Model"]
        idx = num(d.get(col("Artificial Analysis Intelligence Index")))
        if idx is not None:
            evs.append(ev(model, "aa_intelligence_index", idx, f"aa_provider:{bench_id(prov)}",
                          f"Artificial Analysis index measured on provider endpoint ({prov})", url, snap, metric="index", provider=prov))
        tps = num(d.get(col("Average tok/s")))
        extra = {k: num(d.get(col(c))) for k, c in (("ttft_s", "First Token"), ("first_answer_token_s", "First Answer Token"),
                                                     ("error_rate_pct", "Error Rate"), ("price_in_per_1m", "Input Price"),
                                                     ("price_out_per_1m", "Output Price"), ("cost_per_task_usd", "Cost per Task"),
                                                     ("time_per_task_min", "Time per Task"))}
        extra.update(context=d.get("Context Window"), license=d.get("License"), snapshot=snap)
        if tps is not None:
            thr.append(dict(source=url, source_kind="api_benchmark", table=None, engine=prov, backend="hosted API", chip=None,
                            model=model, model_size=None, params=None, quant=None, test="avg output tok/s (AA workload)",
                            phase="decode", n_tokens=None, batch=None, tok_s=tps, tok_s_sd=None, extra=json.dumps(extra)))
    return evs, thr


def _opencompass():
    fs = sorted((M / "opencompass").glob("*.json"))
    if not fs:
        return [], []
    j = json.loads(fs[-1].read_text())
    snap = date_of(fs[-1])
    url = "https://rank.opencompass.org.cn/leaderboard/llm"
    base = j.get("modelBase", {})
    evs, thr = [], []
    for tname, rows in j.items():
        if not tname.endswith("Table"):
            continue
        dim = tname[:-5].lower()
        for r in rows:
            mb = base.get(r["key"], {})
            name = mb.get("model") or r["key"]
            for k, v in r.items():
                if k in ("key", "model_type", "release_date", "thinkingTokenCost", "responseTokenCost", "rank_change") or num(v) is None:
                    continue
                if dim == "overall" and k != "Average":  # duplicates of each dimension table's Average
                    continue
                b = f"opencompass_{dim}" if k == "Average" else f"opencompass_{dim}_{bench_id(re.sub(r'(?<!^)(?=[A-Z])', '_', k))}"
                evs.append(ev(name, b, num(v), "opencompass_v3", "OpenCompass CompassRank V3 (text-only benchmarks)", url, snap,
                              metric="score", key=r["key"], org=mb.get("org"), params=mb.get("para_num"),
                              open_source=mb.get("open_source"), model_type=r.get("model_type"),
                              thinking_token_cost=r.get("thinkingTokenCost"), response_token_cost=r.get("responseTokenCost")))
    for k, mb in base.items():
        if mb.get("inferenceSpeed"):
            thr.append(dict(source=url, source_kind="api_benchmark", table=None, engine=mb.get("org"), backend="hosted API",
                            chip=None, model=mb.get("model") or k, model_size=mb.get("para_num"), params=mb.get("para_num"),
                            quant=None, test="inferenceSpeed (OpenCompass)", phase="decode", n_tokens=None, batch=None,
                            tok_s=float(mb["inferenceSpeed"]), tok_s_sd=None,
                            extra=json.dumps(dict(api_price=mb.get("apiPrice"), snapshot=snap, key=k))))
    return evs, thr


def _simple_board(sub, harness_id, harness, scale=1.0, skip=("Rank", "Model", "", "▸")):
    out = []
    for f in sorted((M / sub).glob("*.mhtml")):
        url, html = mhtml(f)
        snap = date_of(f)
        t = max(tables(html)[0], key=len)
        hi = next(i for i, r in enumerate(t) if "Model" in r)
        h = t[hi]
        mi = h.index("Model")
        for r in t[hi + 1:]:
            if len(r) != len(h):
                continue
            for c, v in zip(h, r):
                if c in skip or num(v) is None or c.lower().startswith("cost"):
                    continue
                b = bench_id(c.split(" - ")[0]) if " - " in c else bench_id(c.replace("▼", ""))
                out.append(ev(r[mi], f"{harness_id}_{b}" if harness_id != "helm_capabilities" else b,
                              num(v) * scale, harness_id, harness, url, snap, metric=c))
    return out


def _blogs():
    out = []
    for f in sorted((M / "blogs").glob("*.mhtml")):
        url, html = mhtml(f)
        ts, _ = tables(html)
        for ti, t in enumerate(ts):
            if len(t) < 3 or len(t[0]) < 3 or t[0][0]:  # model-comparison tables have an empty corner cell
                continue
            h = [re.sub(r"-\s+", "-", x) for x in t[0]]
            sec = None
            for r in t[1:]:
                if len(r) == 1:
                    sec = r[0]
                    continue
                if len(r) != len(h):
                    continue
                vals = [num(re.sub(r"[*†‡]", "", v)) for v in r[1:]]
                if sum(v is not None for v in vals) < 2:
                    continue
                for m, v in zip(h[1:], vals):
                    if v is not None and m:
                        out.append(ev(m, bench_id(r[0])[:60], v, f"blog:{f.stem}", "lab blog table (self-reported)", url, None,
                                      metric=r[0], kind="blog_table", verified="secondary", section=sec, table=ti))
    return out


KW = re.compile(r"(?i)\b(layers?|heads?|experts?|active|parameters|params|tokens|context|attention|MoE|dense|hidden|"
                r"vocab|embedding|trained|pre-?train|post-?train|RL|SFT|DPO|GRPO|distill|quantiz|FP8|FP4|int4|GPU|H100|H800|"
                r"B200|TPU|throughput|latency|MTP|linear|sliding|hybrid|Gated DeltaNet|Mamba|PLE|MatFormer|KV)\b")


def blog_facts():
    out = []
    for f in sorted((M / "blogs").glob("*.mhtml")):
        url, html = mhtml(f)
        _, doc = tables(html)
        for t in doc.xpath("//table|//nav|//header|//footer"):
            t.drop_tree()
        txt = re.sub(r"\s+", " ", doc.text_content())
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", txt):
            if 30 < len(s) < 600 and re.search(r"\d", s) and KW.search(s):
                out.append(dict(source=f.stem, source_url=url, kinds=",".join(sorted({k.lower() for k in KW.findall(s)}))[:200],
                                sentence=s.strip()))
    return out


def _mlperf():
    fs = sorted((M / "mlperf").glob("*.xlsx"))
    out = []
    for f in fs:
        z = zipfile.ZipFile(f)
        names = re.findall(r'<sheet [^>]*name="([^"]+)"', z.read("xl/workbook.xml").decode())
        ver = re.search(r"v(\d+\.\d+)", f.name)
        for si, sheet in enumerate(names):
            x = z.read(f"xl/worksheets/sheet{si + 1}.xml").decode()
            rows = []
            for r in re.findall(r"<row[^>]*>(.*?)</row>", x, re.S):
                d = {}
                for c in re.findall(r"<c [^>]*?(?:/>|>.*?</c>)", r, re.S):
                    col = re.search(r'r="([A-Z]+)\d+"', c).group(1)
                    v = re.search(r"<v>(.*?)</v>", c, re.S) or re.search(r"<t[^>]*>(.*?)</t>", c, re.S) or re.search(r"<f>(.*?)</f>", c, re.S)
                    d[col] = v.group(1) if v else ""
                rows.append(d)
            hdr = next(i for i, r in enumerate(rows) if r.get("A") == "ID")
            lab = next(k for k, v in rows[hdr - 3].items() if v == "Model")
            models, cur = {}, None
            for k in sorted(rows[hdr - 3], key=lambda c: (len(c), c)):
                if (len(k), k) <= (len(lab), lab):
                    continue
                cur = rows[hdr - 3][k] or cur
                models[k] = (cur, rows[hdr - 2].get(k), rows[hdr - 1].get(k))
            H = rows[hdr]
            for r in rows[hdr + 1:]:
                info = {H[k]: r.get(k) for k in H}
                for k, (model, scen, unit) in models.items():
                    v = num(r.get(k))
                    if v is None or unit != "Tokens/s":
                        continue
                    notes = info.get("Notes") or ""
                    q = re.search(r"(?i)\b(NVFP4|MXFP4|FP4|FP8|W8A8|W4A16|W4A8|INT8|INT4|BF16|FP16)\b", notes + " " + (info.get("Software") or ""))
                    out.append(dict(source=f"https://mlcommons.org/benchmarks/inference-{sheet.split(' ')[0]}/", source_kind="mlperf",
                                    table=None, engine=(info.get("Software") or "")[:200], backend=sheet, chip=info.get("Accelerator"),
                                    model=info.get("UsedModel") or model, model_size=None, params=None, quant=q.group(1).upper() if q else None,
                                    test=f"MLPerf Inference v{ver.group(1) if ver else '?'} {scen}", phase="system",
                                    n_tokens=None, batch=None, tok_s=v, tok_s_sd=None,
                                    extra=json.dumps(dict(id=info.get("ID"), submitter=info.get("Submitter"), system=info.get("System"),
                                                          availability=info.get("Availability"), n_accel=num(info.get("Total Accelerators")),
                                                          accel_per_node=num(info.get("a#")), nodes=num(info.get("Nodes")),
                                                          tok_s_per_accel=v / num(info.get("Total Accelerators")) if num(info.get("Total Accelerators")) else None,
                                                          benchmark_model=model, accuracy=info.get("Accuracy"), notes=notes[:1500]))))
    return out


def evals_rows():
    rows = _aa_model_evals()
    pe, _ = _aa_providers()
    oe, _ = _opencompass()
    rows += pe + oe
    rows += _simple_board("helm", "helm_capabilities", "HELM Capabilities (Stanford CRFM, fixed prompts)", scale=100.0)
    rows += _simple_board("livebench", "livebench", "LiveBench 2.0 (own harness, contamination-free)")
    rows += _simple_board("livecodebench", "livecodebench_board", "LiveCodeBench leaderboard (pass@1)")
    rows += _blogs()
    return rows


def throughput_rows():
    _, pt = _aa_providers()
    _, ot = _opencompass()
    am = [dict(source=r["source_url"], source_kind="api_benchmark", table=None, engine="AA (model median across providers)",
               backend="hosted API", chip=None, model=r["name"], model_size=None, params=None, quant=None,
               test="avg output tok/s (AA workload)", phase="decode", n_tokens=None, batch=None, tok_s=r["tok_s"], tok_s_sd=None,
               extra=json.dumps(dict(ttft_s=r["first_token_s"], snapshot=r["snapshot"]))) for r in aa_models() if r.get("tok_s")]
    return pt + ot + am + _mlperf()


if __name__ == "__main__":
    import collections
    e = evals_rows()
    print("evals", len(e), collections.Counter(r["harness_id"].split(":")[0] for r in e))
    t = throughput_rows()
    print("throughput", len(t), collections.Counter(r["source_kind"] for r in t))
    print("aa_models", len(aa_models()), "blog_facts", len(blog_facts()))
    for r in e[:2] + [x for x in e if x["harness_id"].startswith("blog")][:3]:
        print(r["model_key"], r["benchmark"], r["value"], r["harness_id"])
    for r in [x for x in t if x["source_kind"] == "mlperf"][:3]:
        print(r["chip"], r["model"], r["test"], r["tok_s"], r["quant"])
