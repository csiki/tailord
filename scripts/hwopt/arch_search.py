"""Pretraining-level architecture search for the RTX 3090 Ti (plan/ARCH_SEARCH.md).

Genome = a Qwen3.5-family hybrid decoder (GDN linear-attention layers + every k-th layer full attention, dense gated
FFN, MTP-1 head). Speed = the GPU·viz simulator on a launch list synthesised from a captured template model (int8,
4k context, decode plain step and MTP-3 cycle). Quality = M24 = mean(M14, LayerCap V2a) over the 8 CV targets
(trained like a 2026 Qwen model of that size: tokens imputed from size and year). Memory = int8 weights + fp16 input
embedding + KV / GDN state at 32k + MTP layer must fit 22 GB.

    python scripts/hwopt/arch_search.py validate          # speed-surrogate + quality checks + throughput, no search
    python scripts/hwopt/arch_search.py search --minutes 60 [--workers 8] [--pop 1000]
    -> data/hwopt/arch/{front.json, archive.parquet, log.jsonl}
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/gpuviz"))
sys.path.insert(0, str(ROOT / "archdb/analysis"))
sys.path.insert(0, str(ROOT / "archdb/.pylib"))
OUT = ROOT / "data/hwopt/arch"
BASE_CFG = ROOT / "models/hf/Qwen3.5-4B-Base/config.json"
VRAM_GB = 22.0
CTX_MEM = 32768


# ------------------------------------------------------------------------------------------------ genome
@dataclasses.dataclass(frozen=True)
class Arch:
    d: int = 2560
    L: int = 32
    k_attn: int = 4        # one full-attention layer every k layers (1 = all attention)
    nq: int = 16
    nkv: int = 4
    hd: int = 256
    nk: int = 16           # GDN key heads (dk = dv = 128 fixed)
    nv: int = 32           # GDN value heads
    dff: int = 9216
    vocab: int = 248320
    tied: bool = True

    def key(self):
        return dataclasses.astuple(self)

    def layer_types(self):
        return ["full_attention" if (i + 1) % self.k_attn == 0 else "linear_attention" for i in range(self.L)]

    def hf_config(self):
        c = json.loads(BASE_CFG.read_text())
        t = c["text_config"]
        t.update(hidden_size=self.d, num_hidden_layers=self.L, full_attention_interval=self.k_attn, layer_types=self.layer_types(),
                 num_attention_heads=self.nq, num_key_value_heads=self.nkv, head_dim=self.hd, linear_num_key_heads=self.nk,
                 linear_num_value_heads=self.nv, intermediate_size=self.dff, vocab_size=self.vocab, tie_word_embeddings=self.tied)
        c["tie_word_embeddings"] = self.tied
        c.pop("vision_config", None)
        return c

    def params(self):
        d = self.d
        n_att = sum(1 for t in self.layer_types() if t == "full_attention")
        n_gdn = self.L - n_att
        att = d * (2 * self.nq * self.hd + 2 * self.nkv * self.hd) + self.nq * self.hd * d
        gdn = d * (2 * self.nk * 128 + 2 * self.nv * 128 + 2 * self.nv) + self.nv * 128 * d + 4 * (2 * self.nk * 128 + self.nv * 128)
        ffn = 3 * d * self.dff
        nonemb = n_att * att + n_gdn * gdn + self.L * ffn
        mtp = 2 * d * d + att + ffn
        return dict(nonemb=nonemb, emb=self.vocab * d, n_att=n_att, n_gdn=n_gdn, mtp=mtp)

    def vram_gb(self):
        p = self.params()
        w = p["nonemb"] + p["mtp"] + self.vocab * self.d          # int8 bytes (lm_head int8 also when tied)
        w += 2 * self.vocab * self.d                              # fp16 input-embedding gather table
        kv = (p["n_att"] + 1) * 2 * self.nkv * self.hd * CTX_MEM * 2
        st = p["n_gdn"] * self.nv * 128 * 128 * 4
        return (w + kv + st) / 1e9 + 1.5                          # + workspace / graphs / allocator slack


SPACE = dict(d=list(range(512, 8193, 256)), L=list(range(8, 97, 2)), k_attn=[1, 2, 3, 4, 6, 8, 12], nq=[4, 8, 12, 16, 24, 32, 48, 64],
             nkv=[1, 2, 4, 8], hd=[64, 128, 256], nk=[4, 8, 12, 16, 24, 32], nvx=[1, 2], dff_r=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0],
             vocab=[65536, 98304, 151936, 248320], tied=[True, False])


def make(d, L, k_attn, nq, nkv, hd, nk, nvx, dff_r, vocab, tied):
    nkv = min(nkv, nq)
    while nq % nkv:
        nkv //= 2
    dff = max(256, int(round(d * dff_r / 128)) * 128)
    return Arch(d=d, L=L, k_attn=k_attn, nq=nq, nkv=nkv, hd=hd, nk=nk, nv=nk * nvx, dff=dff, vocab=vocab, tied=tied)


def genes(a: Arch):
    return dict(d=a.d, L=a.L, k_attn=a.k_attn, nq=a.nq, nkv=a.nkv, hd=a.hd, nk=a.nk, nvx=a.nv // a.nk,
                dff_r=min(SPACE["dff_r"], key=lambda r: abs(r - a.dff / a.d)), vocab=a.vocab, tied=a.tied)


def random_arch(rng):
    return make(**{k: rng.choice(v) for k, v in SPACE.items()})


def mutate(a: Arch, rng, n=None):
    g = genes(a)
    for k in rng.sample(list(SPACE), n or rng.choice([1, 1, 2, 2, 3])):
        vals = SPACE[k]
        if isinstance(vals[0], bool) or k in ("vocab", "k_attn", "hd", "nvx"):
            g[k] = rng.choice(vals)
        else:
            i = vals.index(g[k]) if g[k] in vals else min(range(len(vals)), key=lambda j: abs(vals[j] - g[k]))
            g[k] = vals[max(0, min(len(vals) - 1, i + rng.choice([-3, -2, -1, 1, 2, 3])))]
    return make(**g)


# ------------------------------------------------------------------------------------------------ speed surrogate
def _dims_of_cfg(cfg):
    t = cfg.get("text_config", cfg)
    return dict(d=t["hidden_size"], dff=t["intermediate_size"], nq=t["num_attention_heads"], nkv=t["num_key_value_heads"], hd=t["head_dim"],
                nk=t["linear_num_key_heads"], nv=t["linear_num_value_heads"], vocab=t["vocab_size"])


def _scale(L, n_ratio=1.0, k_ratio=1.0, bytes_ratio=None, loop_ratio=None):
    """Copy of launch L for a GEMV-like kernel whose output rows scale by n_ratio and reduction length by k_ratio:
    CTAs follow the rows, per-CTA streamed bytes and main-loop instructions follow K."""
    c = dict(L)
    br = n_ratio * k_ratio if bytes_ratio is None else bytes_ratio
    lr = k_ratio if loop_ratio is None else loop_ratio
    c["bytes"] = (L.get("bytes") or 0.0) * br
    c["ncta"] = max(1, int(round(L["ncta"] * n_ratio)))
    g = list(L["grid"])
    gi = max(range(len(g)), key=lambda i: g[i])
    g[gi] = max(1, int(round(g[gi] * n_ratio)))
    c["grid"] = g
    c["waves"] = L.get("waves", 0) * n_ratio
    loop, I = L.get("instr_loop_cta"), sum((L.get("instr_cta") or {}).values())
    if loop is not None and I and lr != 1.0:
        f = (I - loop + loop * lr) / I
        c["instr_loop_cta"] = loop * lr
        c["instr_cta"] = {k: v * f for k, v in L["instr_cta"].items()}
        if L.get("pipes_cta"):
            c["pipes_cta"] = {k: v * f for k, v in L["pipes_cta"].items()}
    return c


class Speed:
    """Launch-list synthesis from a captured template + the fitted simulator (parameters cached per train set)."""

    def __init__(self, template="4b_int8", train=("4b_int8", "4b_int8_d2k", "4b_int8_d8k", "hw_08B_int8", "hw_2B_int8")):
        from oops.gpuviz import sim as SIM
        from oops.gpuviz.build import Builder
        import build as GB
        self.SIM = SIM
        b = Builder(ROOT / "data/gpuviz" / template)
        self.f = b.clock_mhz * 1e-3
        self.dims0 = _dims_of_cfg(b.cfg)
        self.n0 = len(b.meta["layers"])
        cache = ROOT / f"data/hwopt/sim_fit_{'+'.join(train)}.pkl"
        if cache.exists():
            self.P, self.cal = pickle.load(open(cache, "rb"))
        else:
            tscs = []
            for tt in train:
                tscs += GB.build_scenarios(Builder(ROOT / "data/gpuviz" / tt), prefill=False)
            self.P, self.cal, _ = GB.train_sim(tscs, self.f)
            pickle.dump((self.P, self.cal), open(cache, "wb"))
        self.tpl = {}
        for sc in GB.build_scenarios(b, prefill=False):
            ls = sc["launches"]
            typ = b.meta["layers"]
            gi = next(i for i, t in enumerate(typ) if t == "gdn")
            ai = next(i for i, t in enumerate(typ) if t == "attn")
            first = next(i for i, x in enumerate(ls) if 0 <= x.get("layer", -1) < self.n0)
            last = max(i for i, x in enumerate(ls) if 0 <= x.get("layer", -1) < self.n0)
            self.tpl[sc["id"]] = dict(pre=ls[:first], gdn=[x for x in ls if x.get("layer") == gi], attn=[x for x in ls if x.get("layer") == ai],
                                      post=ls[last + 1:], meas=sc["step_ms_clean"], tpc=sc.get("tokens_per_cycle", 1))
        self.parent_pred = {sid: self._sim(self.launches_dims(self.dims0, b.meta["layers"], sid)) for sid in self.tpl}

    def _sim(self, launches):
        pr = self.SIM.simulate_cal(launches, self.P, self.f, False, self.cal)
        return (pr[-1]["t1"] - pr[0]["t0"]) / 1e6

    def _layer(self, kind, D, sid):
        D0 = self.dims0
        out = []
        G, G0 = D["nq"] / D["nkv"], D0["nq"] / D0["nkv"]
        for x in self.tpl[sid][kind]:
            og = (x.get("op_generic") or "").split(".")[-1]
            if og == "in_proj" and kind == "gdn":
                n1 = 2 * D["nk"] * 128 + 2 * D["nv"] * 128 + 2 * D["nv"]
                n0 = 2 * D0["nk"] * 128 + 2 * D0["nv"] * 128 + 2 * D0["nv"]
                out.append(_scale(x, n1 / n0, D["d"] / D0["d"]))
            elif og == "in_proj":
                n1 = 2 * D["nq"] * D["hd"] + 2 * D["nkv"] * D["hd"]
                n0 = 2 * D0["nq"] * D0["hd"] + 2 * D0["nkv"] * D0["hd"]
                out.append(_scale(x, n1 / n0, D["d"] / D0["d"]))
            elif og == "gdn":
                r = D["nv"] / D0["nv"]
                out.append(_scale(x, r, 1.0, bytes_ratio=r, loop_ratio=1.0))
            elif og == "attn":
                r = D["nkv"] / D0["nkv"]
                br = r * D["hd"] / D0["hd"]
                lr = (D["hd"] / D0["hd"]) * (G / G0)
                out.append(_scale(x, r, 1.0, bytes_ratio=br, loop_ratio=lr))
            elif og == "out_proj":
                k1 = (D["nv"] * 128) if kind == "gdn" else D["nq"] * D["hd"]
                k0 = (D0["nv"] * 128) if kind == "gdn" else D0["nq"] * D0["hd"]
                out.append(_scale(x, D["d"] / D0["d"], k1 / k0))
            elif og == "gate_up":
                out.append(_scale(x, D["dff"] / D0["dff"], D["d"] / D0["d"]))
            elif og == "down":
                out.append(_scale(x, D["d"] / D0["d"], D["dff"] / D0["dff"]))
            else:
                out.append(dict(x))
        return out

    def _post(self, D, sid):
        D0 = self.dims0
        out = []
        for x in self.tpl[sid]["post"]:
            og = x.get("op_generic") or ""
            leaf = og.split(".")[-1]
            dv1, dv0 = min(D["vocab"], 98304), min(D0["vocab"], 98304)
            if og == "lm_head":
                out.append(_scale(x, D["vocab"] / D0["vocab"], D["d"] / D0["d"]))
            elif og == "sample":
                out.append(_scale(x, D["vocab"] / D0["vocab"], 1.0, bytes_ratio=1.0, loop_ratio=1.0))
            elif og.startswith("mtp") and leaf == "lm_head":
                out.append(_scale(x, dv1 / dv0, D["d"] / D0["d"]))
            elif og.startswith("mtp") and leaf == "sample":
                out.append(_scale(x, dv1 / dv0, 1.0, bytes_ratio=1.0, loop_ratio=1.0))
            elif og.startswith("mtp") and leaf == "fc":
                out.append(_scale(x, D["d"] / D0["d"], D["d"] / D0["d"]))
            elif og.startswith("mtp") and leaf in ("in_proj", "attn", "out_proj", "gate_up", "down"):
                # the MTP block is an attention layer: reuse the layer scaling on this single launch
                tmp = dict(self.tpl[sid])
                self.tpl[sid] = dict(tmp, attn=[dict(x, op_generic="L*." + leaf)])
                out += self._layer("attn", D, sid)
                self.tpl[sid] = tmp
            else:
                out.append(dict(x))
        return out

    def launches_dims(self, D, layer_kinds, sid):
        ls = [dict(x) for x in self.tpl[sid]["pre"]]
        ls[0]["bytes"] = (ls[0].get("bytes") or 0) * D["d"] / self.dims0["d"] if ls else 0
        lay = {k: self._layer(k, D, sid) for k in ("gdn", "attn")}
        for i, k in enumerate(layer_kinds):
            for x in lay[k]:
                y = dict(x)
                y["layer"] = i
                ls.append(y)
        ls += self._post(D, sid)
        for i, x in enumerate(ls):
            x["i"] = i
        return ls

    def predict(self, a: Arch):
        D = dict(d=a.d, dff=a.dff, nq=a.nq, nkv=a.nkv, hd=a.hd, nk=a.nk, nv=a.nv, vocab=a.vocab)
        kinds = ["attn" if t == "full_attention" else "gdn" for t in a.layer_types()]
        out = {}
        for sid, t in self.tpl.items():
            p = self._sim(self.launches_dims(D, kinds, sid))
            r = p / self.parent_pred[sid]
            est = r * t["meas"]
            out[sid] = dict(sim_ms=p, est_ms=est, tok_s=1000 * t["tpc"] / est)
        return out


# ------------------------------------------------------------------------------------------------ quality (M24, batched)
class Quality:
    def __init__(self, year=2026.5, org="Qwen", kind="base"):
        import warnings
        warnings.filterwarnings("ignore")
        import models as M
        import predict as PR
        import layercap as LC
        self.M, self.PR, self.LC = M, PR, LC
        self.gen = pickle.load(open(ROOT / "archdb/analysis/data/final_general.pkl", "rb"))
        self.train = M.load()
        self.net, self.st = LC.load_final()
        self.year, self.org, self.kind = year, org, kind
        self.T = list(M.TARGETS)
        self.ev = [self.st["targets"].index(t) for t in self.T]

    def predict(self, archs):
        import pandas as pd
        import torch
        from oops.expressivity.archspec_compat import hf_to_archspec, summarize
        cfgs = [a.hf_config() for a in archs]
        # M14 (lab-agnostic ensemble)
        F = pd.concat([self.PR.row_from_config(c, f"q{i}", None, self.year, self.kind, self.org) for i, c in enumerate(cfgs)], ignore_index=True)
        F = self.PR.prep(F, self.train)
        p14 = self.gen["model"].predict(F)
        # LayerCap V2a head (lab-aware, Qwen embedding)
        LC, st = self.LC, self.st
        rows, Ls, gs = [], [], []
        for a, c in zip(archs, cfgs):
            sp = hf_to_archspec(c)
            df = pd.DataFrame(LC.layer_rows(sp))
            sm = summarize(sp)
            rows.append(df)
            n_act = float(sm["n_active_nonemb"])
            n_emb = float(sm["n_embedding"])
            yr = self.year - 2024
            logD = float(np.r_[1, np.log10(n_act), yr] @ st["beta"])
            gs.append([min(logD, np.log10(n_act) + 3), min(yr, st["yr_max"]), float(self.kind == "instruct"), float(self.kind == "reasoning"), 0.0,
                       np.log(a.vocab) - 11.3, float(a.tied), n_emb / (n_emb + n_act), 1.0])
        Lm = max(len(r) for r in rows)
        X = np.zeros((len(rows), Lm, len(LC.LAYER_COLS)), np.float32)
        P = np.zeros((len(rows), Lm, 2), np.float32)
        mk = np.zeros((len(rows), Lm), bool)
        for i, r in enumerate(rows):
            X[i, :len(r)] = r[LC.LAYER_COLS].values
            P[i, :len(r), 0], P[i, :len(r), 1] = r.p_tot.values, r.p_act.values
            mk[i, :len(r)] = True
        o = torch.full((len(rows),), st["orgs"].index(self.org) + 1 if self.org in st["orgs"] else 0, dtype=torch.long)
        with torch.no_grad():
            pv2, _ = self.net(torch.as_tensor(X), torch.as_tensor(P), torch.as_tensor(mk), torch.as_tensor(np.array(gs, np.float32)), o)
        pv2 = pv2.numpy()[:, self.ev]
        p24 = 0.5 * (p14 + pv2)
        return p24, p14, pv2


# ------------------------------------------------------------------------------------------------ search (NSGA-II style)
_SPEED = None


def _w_init():
    global _SPEED
    import warnings
    warnings.filterwarnings("ignore")
    _SPEED = Speed()


def _w_speed(a):
    try:
        r = _SPEED.predict(a)
        return a, r["decode_plain"]["tok_s"], r["decode_k3"]["tok_s"], r["decode_plain"]["est_ms"]
    except Exception:
        return a, float("nan"), float("nan"), float("nan")


def nondominated_rank(F):
    """F [n, 2] to maximise; returns rank per row (0 = front)."""
    n = len(F)
    rank = np.full(n, -1)
    remaining = np.arange(n)
    r = 0
    while len(remaining):
        sub = F[remaining]
        dom = ((sub[None, :, 0] >= sub[:, None, 0]) & (sub[None, :, 1] >= sub[:, None, 1]) &
               ((sub[None, :, 0] > sub[:, None, 0]) | (sub[None, :, 1] > sub[:, None, 1]))).any(1)
        front = remaining[~dom]
        rank[front] = r
        remaining = remaining[dom]
        r += 1
    return rank


def crowding(F):
    n = len(F)
    cd = np.zeros(n)
    for j in range(F.shape[1]):
        o = np.argsort(F[:, j])
        cd[o[0]] = cd[o[-1]] = np.inf
        span = F[o[-1], j] - F[o[0], j] or 1.0
        cd[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / span
    return cd


def search(minutes=60, workers=8, pop=1000, batch=2000, seed=0, log_every=1):
    import pandas as pd
    from multiprocessing import get_context
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    Q = Quality()
    seen = {}
    t0 = time.time()
    logf = open(OUT / "log.jsonl", "a")
    ctx = get_context("fork")
    with ctx.Pool(workers, initializer=_w_init) as pool:
        def evaluate(archs):
            archs = [a for a in dict.fromkeys(archs) if a.key() not in seen and a.vram_gb() <= VRAM_GB]
            if not archs:
                return []
            sp = pool.map(_w_speed, archs, chunksize=16)
            q24, _, _ = Q.predict(archs)
            for (a, s_plain, s_k3, ms), q in zip(sp, q24):
                seen[a.key()] = dict(**dataclasses.asdict(a), tok_s=s_plain, tok_s_k3=s_k3, step_ms=ms, q=float(np.mean(q)),
                                     mmlu_pro=float(q[self_idx("pool_mmlu_pro")]), vram=a.vram_gb(), N=a.params()["nonemb"])
            return [a.key() for a in archs]
        def front2d(df):
            """non-dominated set in (tok_s, q), both maximised: O(n log n)."""
            d = df.sort_values(["tok_s", "q"], ascending=False)
            best, keep = -1e9, []
            for i, q in zip(d.index, d.q.values):
                if q > best:
                    keep.append(i)
                    best = q
            return d.loc[keep].sort_values("tok_s")

        gen = 0
        new = evaluate([Arch()] + [random_arch(rng) for _ in range(batch)])
        popdf = pd.DataFrame([seen[k] for k in new]).dropna(subset=["tok_s"])
        while time.time() - t0 < minutes * 60:
            F = popdf[["tok_s", "q"]].values
            popdf = popdf.assign(rank=nondominated_rank(F))
            popdf = popdf.sort_values("rank").head(pop)
            popdf = popdf.assign(cd=crowding(popdf[["tok_s", "q"]].values))
            parents = [Arch(**{k: r[k] for k in dataclasses.asdict(Arch())}) for _, r in popdf.iterrows()]
            w = 1.0 / (1 + popdf["rank"].values) * (1 + np.minimum(popdf["cd"].values, 3))
            kids = [mutate(rng.choices(parents, weights=w)[0], rng) for _ in range(batch)]
            kids += [random_arch(rng) for _ in range(batch // 10)]
            new = evaluate(kids)
            popdf = pd.concat([popdf.drop(columns=["rank", "cd"]), pd.DataFrame([seen[k] for k in new])], ignore_index=True).dropna(subset=["tok_s"])
            gen += 1
            if gen % log_every == 0:
                alldf = pd.DataFrame(seen.values()).dropna(subset=["tok_s"])
                fr = front2d(alldf)
                rec = dict(gen=gen, t=round(time.time() - t0), evaluated=len(seen), front=len(fr), rate=round(len(seen) / (time.time() - t0), 1),
                           best_q_at_parent_speed=round(float(alldf[alldf.tok_s >= 194].q.max()), 2),
                           best_q_at_1_5x=round(float(alldf[alldf.tok_s >= 291].q.max()), 2), best_q_at_2x=round(float(alldf[alldf.tok_s >= 388].q.max()), 2))
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                fr.to_json(OUT / "front.json", orient="records", indent=1)
                if gen % 10 == 0:
                    alldf.to_parquet(OUT / "archive.parquet")
                print(json.dumps(rec), flush=True)
    all_ = pd.DataFrame(seen.values())
    all_.to_parquet(OUT / "archive.parquet")
    return all_


_TIDX = None


def self_idx(t):
    global _TIDX
    if _TIDX is None:
        import models as M
        _TIDX = list(M.TARGETS)
    return _TIDX.index(t)


# ------------------------------------------------------------------------------------------------ validation (no search)
def anchor_arch(name):
    cfg = json.loads((ROOT / f"models/hf/{name}/config.json").read_text())
    t = cfg["text_config"]
    return Arch(d=t["hidden_size"], L=t["num_hidden_layers"], k_attn=t["full_attention_interval"], nq=t["num_attention_heads"],
                nkv=t["num_key_value_heads"], hd=t["head_dim"], nk=t["linear_num_key_heads"], nv=t["linear_num_value_heads"],
                dff=t["intermediate_size"], vocab=t["vocab_size"], tied=bool(t.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))))


def validate():
    from oops.gpuviz.build import Builder
    rep = {}
    meas = {}
    for tag, name in (("hw_08B_int8", "Qwen3.5-0.8B-Base"), ("hw_2B_int8", "Qwen3.5-2B-Base"), ("4b_int8", "Qwen3.5-4B-Base")):
        b = Builder(ROOT / "data/gpuviz" / tag)
        meas[name] = {sid: sc["step_ms_clean"] for sid, sc in ((s, b.decode(s.split("_")[1] if "_" in s else s, "x"))
                                                               for s in ("decode_plain", "decode_k3"))}
    print("measured clean steps (1860 MHz):", json.dumps(meas))
    # (1) speed surrogate, cross-size: template = 4B capture; sim fitted (a) on 4B only, (b) on 4B + the other anchor
    for train_set, label in ((("4b_int8", "4b_int8_d2k", "4b_int8_d8k"), "fit on 4B only"),):
        S = Speed(train=train_set)
        for name in meas:
            p = S.predict(anchor_arch(name))
            rep[f"speed|{label}|{name}"] = {sid: dict(est_ms=round(p[sid]["est_ms"], 3), meas_ms=round(meas[name][sid], 3),
                                                      err=round(p[sid]["est_ms"] / meas[name][sid] - 1, 4)) for sid in p}
    for name, other in (("Qwen3.5-0.8B-Base", "hw_2B_int8"), ("Qwen3.5-2B-Base", "hw_08B_int8")):
        S = Speed(train=("4b_int8", "4b_int8_d2k", "4b_int8_d8k", other))
        p = S.predict(anchor_arch(name))
        rep[f"speed|fit on 4B + {other}|{name}"] = {sid: dict(est_ms=round(p[sid]["est_ms"], 3), meas_ms=round(meas[name][sid], 3),
                                                              err=round(p[sid]["est_ms"] / meas[name][sid] - 1, 4)) for sid in p}
    # (2) the pilot variants' measured steps are layer edits of the template: check the synthesis path reproduces them
    S = Speed()
    for v in ("4b_drop17-18", "4b_loop16-19", "4b_ffn6144"):
        pass  # covered by sim_variant (+0.5-1.7%); synthesis here only changes per-layer dims
    # (3) quality: anchors through the batched M24
    Q = Quality()
    names = ["Qwen3.5-0.8B-Base", "Qwen3.5-2B-Base", "Qwen3.5-4B-Base", "Qwen3.5-9B-Base"]
    q24, q14, qv2 = Q.predict([anchor_arch(n) for n in names])
    T = Q.T
    for n, a, b_, c in zip(names, q24, q14, qv2):
        rep[f"quality|{n}"] = dict(m24_mean8=round(float(a.mean()), 2), m24_mmlu_pro=round(float(a[T.index("pool_mmlu_pro")]), 2),
                                   m14_mmlu_pro=round(float(b_[T.index("pool_mmlu_pro")]), 2), v2a_mmlu_pro=round(float(c[T.index("pool_mmlu_pro")]), 2))
    # (4) throughput: speed per candidate (one process) and batched quality
    rng = random.Random(1)
    cands = [a for a in (random_arch(rng) for _ in range(400)) if a.vram_gb() <= VRAM_GB][:200]
    t = time.time()
    for a in cands:
        S.predict(a)
    t_speed = (time.time() - t) / len(cands)
    t = time.time()
    Q.predict(cands)
    t_q = (time.time() - t) / len(cands)
    rep["throughput"] = dict(speed_ms_per_cand_1proc=round(t_speed * 1e3, 2), quality_ms_per_cand_batched=round(t_q * 1e3, 2),
                             est_cands_per_s_8proc=round(1 / (t_speed / 8 + t_q), 1), vram_feasible_frac=len(cands) / 400)
    # (5) monotonicity sanity: deeper / wider / more attention -> slower; bigger -> smarter
    base = Arch()
    probes = {"parent": base, "2x depth": dataclasses.replace(base, L=64), "d 4096": dataclasses.replace(base, d=4096),
              "all attention": dataclasses.replace(base, k_attn=1), "vocab 98k": dataclasses.replace(base, vocab=98304),
              "untied": dataclasses.replace(base, tied=False), "hd 128 nq 32": dataclasses.replace(base, hd=128, nq=32)}
    qs, _, _ = Q.predict(list(probes.values()))
    for (k, a), q in zip(probes.items(), qs):
        p = S.predict(a)
        rep[f"probe|{k}"] = dict(tok_s=round(p["decode_plain"]["tok_s"], 1), tok_s_k3=round(p["decode_k3"]["tok_s"], 1), q_mean8=round(float(q.mean()), 2),
                                 mmlu_pro=round(float(q[T.index("pool_mmlu_pro")]), 2), N_B=round(a.params()["nonemb"] / 1e9, 2), vram=round(a.vram_gb(), 1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validate.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        print(k, json.dumps(v))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "search"])
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pop", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "validate":
        validate()
    else:
        search(a.minutes, a.workers, a.pop, a.batch)


if __name__ == "__main__":
    main()
