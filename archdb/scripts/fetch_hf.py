"""Fetch HF metadata for LLM checkpoints: API json, config.json, generation_config.json, README.md, safetensors headers.

    .venv/bin/python archdb/scripts/fetch_hf.py list      # build raw/hf_candidates.json from org listings + extra ids
    .venv/bin/python archdb/scripts/fetch_hf.py fetch     # fetch everything for the selected list (resumable)

Writes raw/hf/<org>__<name>/{api.json, config.json, generation_config.json, README.md, st_header.json, status.json}.
st_header.json = {tensor_name: [dtype, shape]} merged over all shards (HTTP range requests, KB per shard).
CPU only; no weights are downloaded. Network content is treated as data.
"""
from __future__ import annotations

import json
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import threading

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
HF = RAW / "hf"
S = requests.Session()
S.headers["User-Agent"] = "archdb-research/0.1"
_TOK = Path(__file__).resolve().parents[2] / ".hf_token"  # /u/proj/oops/.hf_token (never printed)
if _TOK.exists() and _TOK.read_text().strip():
    S.headers["Authorization"] = "Bearer " + _TOK.read_text().strip()

ORGS = """Qwen meta-llama mistralai google microsoft deepseek-ai allenai EleutherAI HuggingFaceTB tiiuae 01-ai internlm
THUDM zai-org baichuan-inc openbmb stabilityai bigscience facebook cerebras LLM360 apple nvidia ibm-granite moonshotai
MiniMaxAI inclusionAI ai21labs state-spaces RWKV Zyphra LiquidAI tencent baidu XiaomiMiMo stepfun-ai ByteDance-Seed
ByteDance CohereLabs CohereForAI databricks Snowflake openai meituan-longcat arcee-ai TinyLlama mosaicml togethercomputer
upstage m-a-p princeton-nlp openlm-research mlfoundations PleIAs utter-project swiss-ai LGAI-EXAONE Salesforce BAAI amd
Skywork openai-community bigcode Nanbeige tomg-group-umd kakaocorp naver-hyperclovax rednote-hilab sarvamai
ServiceNow-AI h2oai Deci intel nyu-mll lmsys HuggingFaceH4 NousResearch""".split()
# finetune-heavy orgs: keep only a few top models
CAP = {"NousResearch": 15, "HuggingFaceH4": 15, "lmsys": 10, "h2oai": 10, "intel": 10, "BAAI": 20, "Salesforce": 20,
       "facebook": 60, "microsoft": 80, "google": 80, "nvidia": 90, "Qwen": 200, "deepseek-ai": 70, "allenai": 120}
DEFAULT_CAP = 50
SKIP = re.compile(r"(gguf|awq|gptq|fp8|fp4|int4|int8|w4a16|w8a8|mlx|onnx|exl2|bnb|4bit|8bit|nf4|-lora|adapter|"
                  r"reward|-rm\b|-prm|guard|embedding|embed|reranker|rerank|vl\b|-vl-|vision|audio|tts|asr|omni|"
                  r"speech|ocr|-ov|clip|dpr|bert|t5|bart|-mt\b|translat|safety|classifier|-eagle|draft|medusa)", re.I)
EXTRA = """tomg-group-umd/huginn-0125 ByteDance/Ouro-1.4B ByteDance/Ouro-2.6B ByteDance/Ouro-1.4B-Thinking
ByteDance/Ouro-2.6B-Thinking openai/gpt-oss-20b openai/gpt-oss-120b""".split()
# ungated mirrors for gated originals (identical config + safetensors): original -> mirror
MIRRORS = json.loads((RAW / "mirrors.json").read_text()) if (RAW / "mirrors.json").exists() else {}


_LOCK = threading.Lock()
_NEXT = {"api": 0.0, "res": 0.0}
RATE = {"api": 3.0, "res": 15.0} if "Authorization" in S.headers else {"api": 1.5, "res": 8.0}  # HF anonymous limits: api 500/300s, resolvers 3000/300s
RATE_LIMITED = threading.local()


def get(url, **kw):
    kind = "api" if "/api/" in url else "res"
    for i in range(12):
        with _LOCK:
            now = time.time()
            wait = _NEXT[kind] - now
            _NEXT[kind] = max(now, _NEXT[kind]) + 1.0 / RATE[kind]
        if wait > 0:
            time.sleep(wait)
        try:
            r = S.get(url, timeout=30, **kw)
            if r.status_code == 429 or b"rate limit your IP" in r.content[:300]:
                RATE_LIMITED.hit = True
                reset = 60
                m = re.search(r"t=(\d+)", r.headers.get("ratelimit", ""))
                if m:
                    reset = int(m.group(1)) + 2
                with _LOCK:
                    _NEXT[kind] = max(_NEXT[kind], time.time() + reset)
                continue
            return r
        except requests.RequestException:
            time.sleep(3 * (i + 1))
    return None


def list_org(org):
    out = []
    for tag in ("text-generation", "image-text-to-text"):
        r = get(f"https://huggingface.co/api/models?author={org}&pipeline_tag={tag}&limit=1000&sort=downloads")
        if r is None or r.status_code != 200:
            continue
        for m in r.json():
            mid = m["id"]
            if SKIP.search(mid.split("/")[1]):
                continue
            out.append(dict(id=mid, downloads=m.get("downloads", 0), tag=tag, created=m.get("createdAt")))
    seen, uniq = set(), []
    for m in sorted(out, key=lambda m: -m["downloads"]):
        if m["id"] not in seen:
            seen.add(m["id"])
            uniq.append(m)
    return uniq[: CAP.get(org, DEFAULT_CAP)]


def cmd_list():
    cands = {}
    with ThreadPoolExecutor(8) as ex:
        for org, ms in zip(ORGS, ex.map(list_org, ORGS)):
            for m in ms:
                cands[m["id"]] = dict(m, org=org)
            print(org, len(ms), flush=True)
    import yaml
    old = yaml.safe_load(open(ROOT.parent / "expressivity/data/model_list.yaml"))
    old_ids = [m["repo"] for m in old["models"]]
    mirrors = {m["repo"]: m["config_repo"] for m in old["models"] if m.get("config_repo")}
    (RAW / "mirrors.json").write_text(json.dumps(mirrors, indent=0))
    for mid in old_ids + EXTRA:
        if "/" in str(mid):
            cands.setdefault(mid, dict(id=mid, downloads=None, tag=None, created=None, org=mid.split("/")[0], extra=True))
    (RAW / "hf_candidates.json").write_text(json.dumps(cands, indent=0))
    print("candidates", len(cands))


def st_header(mid, fname, rev="main"):
    url = f"https://huggingface.co/{mid}/resolve/{rev}/{fname}"
    r = get(url, headers={"Range": "bytes=0-7"}, allow_redirects=True)
    if r is None or r.status_code not in (200, 206) or len(r.content) < 8:
        return None, (r.status_code if r is not None else "neterr")
    n = struct.unpack("<Q", r.content[:8])[0]
    if n > 50_000_000:
        return None, "header too big"
    r = get(url, headers={"Range": f"bytes=8-{7 + n}"}, allow_redirects=True)
    if r is None or r.status_code not in (200, 206):
        return None, (r.status_code if r is not None else "neterr")
    try:
        h = json.loads(r.content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, "bad header"
    return {k: [v["dtype"], v["shape"]] for k, v in h.items() if k != "__metadata__"}, None


def fetch_one(mid):
    d = HF / mid.replace("/", "__")
    st_p = d / "status.json"
    if st_p.exists() and json.loads(st_p.read_text()).get("done"):
        return mid, "cached"
    d.mkdir(parents=True, exist_ok=True)
    RATE_LIMITED.hit = False
    status = dict(id=mid, t=time.strftime("%Y-%m-%d %H:%M"))
    r = get(f"https://huggingface.co/api/models/{mid}")
    if r is None or r.status_code != 200:
        status.update(api=r.status_code if r is not None else "neterr", done=True)
        st_p.write_text(json.dumps(status))
        return mid, f"api {status['api']}"
    api = r.json()
    (d / "api.json").write_text(json.dumps(api))
    status["gated"] = api.get("gated")
    files = [s["rfilename"] for s in api.get("siblings", [])]
    src = MIRRORS.get(mid, mid)
    for f in ("config.json", "generation_config.json", "README.md", "params.json"):
        if f not in files:
            continue
        r = get(f"https://huggingface.co/{src}/resolve/main/{f}")
        status[f] = r.status_code if r is not None else "neterr"
        if r is not None and r.status_code == 200:
            (d / f).write_bytes(r.content)
    shards = [f for f in files if f.endswith(".safetensors") and "/" not in f and "consolidated" not in f]
    if not shards:
        shards = [f for f in files if f.endswith(".safetensors")]
    tensors, errs = {}, []
    if len(shards) > 6 and "model.safetensors.index.json" in files:
        r = get(f"https://huggingface.co/{src}/resolve/main/model.safetensors.index.json")
        if r is not None and r.status_code == 200:
            wm = r.json().get("weight_map", {})
            fold = lambda n: re.sub(r"\.(\d+)\.", ".{i}.", n, count=1)
            need, chosen = {}, []
            for n, f in wm.items():
                need.setdefault(fold(n), set()).add(f)
            left = set(need)
            while left:  # greedy shard cover of all folded patterns
                cnt = {}
                for pat in left:
                    for f in need[pat]:
                        cnt[f] = cnt.get(f, 0) + 1
                best = max(cnt, key=cnt.get)
                chosen.append(best)
                left = {pat for pat in left if best not in need[pat]}
            rep = {}
            with ThreadPoolExecutor(6) as ex2:
                for f, (h, e) in zip(chosen, ex2.map(lambda f: st_header(src, f), chosen)):
                    if h is None:
                        errs.append([f, e])
                        continue
                    for n, v in h.items():
                        rep.setdefault(fold(n), v)
                        tensors[n] = v
            missing = 0
            for n in wm:
                if n not in tensors:
                    if fold(n) in rep:
                        tensors[n] = rep[fold(n)]
                    else:
                        missing += 1
            status["st_mode"] = f"index+{len(chosen)}/{len(shards)} shards, shapes propagated by layer pattern, missing {missing}"
            shards = []
    h0, e0 = st_header(src, shards[0]) if shards else (None, None)
    if shards and h0 is None and e0 in (401, 403):
        errs.append([shards[0], e0])
    elif shards:
        tensors.update(h0 or {})
        with ThreadPoolExecutor(6) as ex2:
            for f, (h, e) in zip(shards[1:400], ex2.map(lambda f: st_header(src, f), shards[1:400])):
                if h is None:
                    errs.append([f, e])
                    continue
                tensors.update(h)
    status["n_shards"] = len(shards)
    status["st_errors"] = errs[:5]
    if tensors:
        (d / "st_header.json").write_text(json.dumps(tensors))
    status["n_tensors"] = len(tensors)
    status["done"] = not getattr(RATE_LIMITED, "hit", False)
    st_p.write_text(json.dumps(status))
    return mid, f"{len(tensors)} tensors, err {len(errs)}"


def fetch_safe(mid):
    try:
        return fetch_one(mid)
    except Exception as e:  # noqa: BLE001
        return mid, f"api error {type(e).__name__}: {e}"[:200]


def cmd_fetch(ids=None):
    cands = json.loads((RAW / "hf_candidates.json").read_text())
    ids = ids or list(cands)
    n = 0
    with ThreadPoolExecutor(12) as ex:
        for mid, msg in ex.map(fetch_safe, ids):
            n += 1
            if n % 25 == 0 or "api" in msg:
                print(n, mid, msg, flush=True)
    print("done", n)


if __name__ == "__main__":
    {"list": cmd_list, "fetch": cmd_fetch}[sys.argv[1]](*([sys.argv[2:]] if len(sys.argv) > 2 else []))
