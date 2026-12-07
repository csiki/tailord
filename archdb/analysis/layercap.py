"""LayerCap: per-layer capacity pooling under a Sloth/IRT head (plan/QUALITY_MODEL_V2.md).

  tokens:   python layercap.py tokens                 -> data/layer_tokens.parquet (per-layer features of every archdb model)
  cv:       python layercap.py cv [--variants a,b,c] [--schemes org5,time,size] [--restarts 3]
            -> data/cv_results_v2.parquet (+ preds), printed next to M14/M23
  variants: a = head only (N_eff = params, alpha-mix of active/total)      b = a + per-layer efficiency phi
            c = b + 1-D neighbour term in phi                               (harness/source enters via per-target (a_j, b_j))
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

A = Path(__file__).resolve().parent
ROOT = A.parent.parent
sys.path.insert(0, str(A))
sys.path.insert(0, str(ROOT))
import models as M  # noqa: E402

MIXERS = ["attn", "swa", "mla", "gdn", "mamba", "linear_other", "conv", "none"]
MIX_MAP = {"attn": "attn", "sparse_attn": "attn", "chunked": "attn", "swa": "swa", "mla": "mla", "gdn": "gdn", "kda": "gdn",
           "mamba1": "mamba", "mamba2": "mamba", "lightning": "linear_other", "linear": "linear_other", "jet": "linear_other",
           "shortconv": "conv", "none": "none"}
LAYER_COLS = [f"m_{k}" for k in MIXERS] + ["ffn_dense", "ffn_moe", "log_d", "log_dff", "log_heads", "log_kv", "log_hd", "log_exp",
                                          "log_topk", "gated", "log_p_tot", "log_p_act", "pos", "ogate", "window", "is_repeat"]
# canonical benchmark of every target (skill loadings are per benchmark; scale/offset per target = harness)
BENCH = {"oll2_mmlu_pro": "mmlu_pro", "pool_mmlu_pro": "mmlu_pro", "oll2_bbh": "bbh", "pool_bbh": "bbh", "oll2_gpqa": "gpqa",
         "aa_gpqa_diamond": "gpqa", "oll2_math_l5": "math_l5", "pool_math_l5": "math_l5", "oll2_musr": "musr", "oll2_ifeval": "ifeval",
         "aa_ifbench": "ifeval", "pool_mmlu": "mmlu", "oll1_mmlu": "mmlu", "oll1_arc_c": "arc_c", "oll1_hellaswag": "hellaswag",
         "pool_hellaswag": "hellaswag", "oll1_winogrande": "winogrande", "oll1_gsm8k": "gsm8k", "oll1_truthfulqa_mc2": "truthfulqa",
         "aa_hle": "hle", "aa_scicode": "scicode", "aa_aa_lcr": "lcr", "aa_critpt": "critpt", "aa_terminal_bench_hard": "terminal",
         "aa_tau2_bench_telecom": "tau2"}
FLOOR = {"pool_mmlu": 25, "oll1_mmlu": 25, "pool_mmlu_pro": 10, "oll1_arc_c": 25, "oll1_hellaswag": 25, "pool_hellaswag": 25,
         "oll1_winogrande": 50, "aa_gpqa_diamond": 25}
EVAL_T = list(M.TARGETS)


# ------------------------------------------------------------------------------------------------ layer tokens
def layer_rows(spec: dict, layers_order=None):
    """Per-layer feature rows of an archspec dict. layers_order: list of parent layer indices (variants: drop/loop)."""
    from oops.expressivity.archspec_compat import ffn_params, mixer_params
    d = spec["d_model"]
    L = spec["layers"]
    order = list(range(len(L))) if layers_order is None else list(layers_order)
    n = len(order)
    seen, rows = set(), []
    for pos, j in enumerate(order):
        ly = L[j]
        mt = MIX_MAP.get(ly.get("mixer", "attn"), "linear_other")
        f = ly.get("ffn") or {}
        try:
            mp = mixer_params(ly, d) if ly.get("mixer", "attn") != "none" else 0.0
        except Exception:
            mp = 0.0
        for pm in ly.get("parallel", []) or []:
            try:
                mp += mixer_params(pm, d)
            except Exception:
                pass
        ft, fa = ffn_params(f, d) if f else (0.0, 0.0)
        r = {f"m_{k}": float(mt == k) for k in MIXERS}
        dff = f.get("d_ff") or f.get("d_expert") or 0
        r.update(ffn_dense=float(f.get("type") == "dense"), ffn_moe=float(f.get("type") == "moe"), log_d=np.log10(d),
                 log_dff=np.log10(dff + 1), log_heads=np.log10((ly.get("n_heads") or ly.get("n_ssm_heads") or 1)),
                 log_kv=np.log10(ly.get("n_kv_heads") or ly.get("n_heads") or 1), log_hd=np.log10(ly.get("head_dim") or ly.get("d_inner") or 64),
                 log_exp=np.log10((f.get("n_experts") or 0) + 1), log_topk=np.log10((f.get("top_k") or 0) + 1),
                 gated=float(bool(f.get("gated", True))), log_p_tot=np.log10(mp + ft + 1), log_p_act=np.log10(mp + fa + 1),
                 pos=pos / max(1, n - 1), ogate=float(bool(ly.get("output_gate"))), window=float(bool(ly.get("window"))),
                 is_repeat=float(j in seen), p_tot=mp + ft, p_act=mp + fa, layer=pos)
        seen.add(j)
        rows.append(r)
    return rows


def build_tokens():
    from oops.expressivity.archspec_compat import hf_to_archspec
    m = pd.read_parquet(A.parent / "build/models.parquet", columns=["model_id", "config_json"])
    w = pd.read_parquet(A / "data/wide.parquet", columns=["model_id", "N_total", "N_active"])
    m = m[m.model_id.isin(w.model_id)].merge(w, on="model_id")
    out, bad = [], 0
    for r in m.itertuples():
        try:
            sp = hf_to_archspec(json.loads(r.config_json))
            rows = layer_rows(sp)
        except Exception:
            bad += 1
            continue
        df = pd.DataFrame(rows)
        # rescale per-layer params so that their sums match the dataset's non-embedding totals
        st, sa = df.p_tot.sum(), df.p_act.sum()
        if st > 0 and np.isfinite(r.N_total):
            df["p_tot"] *= r.N_total / st
            df["log_p_tot"] = np.log10(df.p_tot + 1)
        if sa > 0 and np.isfinite(r.N_active):
            df["p_act"] *= r.N_active / sa
            df["log_p_act"] = np.log10(df.p_act + 1)
        df.insert(0, "model_id", r.model_id)
        out.append(df)
    T = pd.concat(out, ignore_index=True)
    T.to_parquet(A / "data/layer_tokens.parquet")
    print(f"layer tokens: {T.model_id.nunique()} models, {len(T)} layers, {bad} failed; max L {T.groupby('model_id').size().max()}")
    return T


# ------------------------------------------------------------------------------------------------ data assembly
def assemble(w):
    """Padded layer tensors + global features + target cells for the model frame w (from models.load())."""
    T = pd.read_parquet(A / "data/layer_tokens.parquet")
    T = T[T.model_id.isin(w.model_id)]
    ids = list(w.model_id)
    pos = {m: i for i, m in enumerate(ids)}
    Lmax = int(T.groupby("model_id").size().max())
    X = np.zeros((len(ids), Lmax, len(LAYER_COLS)), np.float32)
    P = np.zeros((len(ids), Lmax, 2), np.float32)  # params total / active per layer
    mask = np.zeros((len(ids), Lmax), bool)
    for mid, g in T.groupby("model_id"):
        i = pos[mid]
        n = len(g)
        X[i, :n] = g[LAYER_COLS].values
        P[i, :n, 0] = g.p_tot.values
        P[i, :n, 1] = g.p_act.values
        mask[i, :n] = True
    has = mask.any(1)
    tg = pd.read_parquet(A / "data/targets.parquet")
    tg = tg[tg.model_id.isin(ids) & tg.target.isin(BENCH)]
    tg = tg.groupby(["model_id", "target"], as_index=False).value.mean()
    tlist = sorted(tg.target.unique(), key=lambda t: (t not in EVAL_T, t))
    tpos = {t: j for j, t in enumerate(tlist)}
    Y = np.full((len(ids), len(tlist)), np.nan, np.float32)
    for r in tg.itertuples():
        Y[pos[r.model_id], tpos[r.target]] = r.value
    benches = sorted({BENCH[t] for t in tlist})
    bidx = np.array([benches.index(BENCH[t]) for t in tlist])
    floor = np.array([FLOOR.get(t, 0.0) for t in tlist], np.float32)
    G = pd.DataFrame(dict(yr=w.yr.values, logD=w.logD.values, logN_act=w.logN_active.values, logN_tot=w.logN_total.values,
                          k_instruct=w.k_instruct.values, k_reasoning=w.k_reasoning.values, finetune=w.finetune.values,
                          log_vocab=w.log_vocab.values, tied=w.tied.astype(float).values, emb_frac=w.emb_frac.values,
                          org=w.org.fillna("?").values))
    return dict(X=X, P=P, mask=mask, has=has, Y=Y, targets=tlist, bidx=bidx, floor=floor, G=G, benches=benches)


# ------------------------------------------------------------------------------------------------ model
class LayerCap(nn.Module):
    def __init__(self, n_targets, bidx, floor, n_orgs, d_skill=3, variant="b", hidden=32):
        super().__init__()
        self.variant, self.d = variant, d_skill
        nf = len(LAYER_COLS)
        self.phi = nn.Sequential(nn.Linear(nf, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.conv = nn.Conv1d(nf, hidden, 3, padding=1) if variant == "c" else None
        self.conv_out = nn.Linear(hidden, 1) if variant == "c" else None
        self.rho = nn.Parameter(torch.tensor(0.0))  # loop discount logit (unused by the dataset: no repeated layers)
        self.alpha = nn.Parameter(torch.zeros(d_skill))  # active-vs-total mix per skill (sigmoid)
        self.org_emb = nn.Embedding(n_orgs + 1, d_skill)  # row 0 = unknown org
        nn.init.zeros_(self.org_emb.weight)
        # skills: theta_k = org_k + bN log N_eff + bD log D' + bND logN logD + by yr + kappa log L + delta kind + eta globals
        self.bN = nn.Parameter(torch.full((d_skill,), 0.5))
        self.bD = nn.Parameter(torch.full((d_skill,), 0.1))
        self.bND = nn.Parameter(torch.zeros(d_skill))
        self.by = nn.Parameter(torch.zeros(d_skill))
        self.kappa = nn.Parameter(torch.zeros(d_skill))
        self.glob = nn.Linear(7, d_skill, bias=True)  # k_instruct, k_reasoning, finetune, log_vocab, tied, emb_frac, D_missing
        nn.init.zeros_(self.glob.weight)
        self.register_buffer("bidx", torch.as_tensor(bidx))
        self.register_buffer("floor", torch.as_tensor(floor))
        nb = int(bidx.max()) + 1
        self.lam = nn.Parameter(torch.randn(nb, d_skill) * 0.3 + torch.tensor([1.0, 0, 0]))
        self.a = nn.Parameter(torch.zeros(n_targets))   # slope = softplus(a)+0.1
        self.b = nn.Parameter(torch.zeros(n_targets))

    def capacity(self, X, P, mask):
        """log N_eff per skill [B, d], log L_eff [B]."""
        if self.variant == "a":
            eff = torch.ones_like(mask, dtype=torch.float32)
        else:
            z = self.phi(X).squeeze(-1)
            if self.conv is not None:
                z = z + self.conv_out(Fn.gelu(self.conv(X.transpose(1, 2))).transpose(1, 2)).squeeze(-1)
            eff = torch.exp(1.5 * torch.tanh(z))
        rep = X[..., LAYER_COLS.index("is_repeat")]
        rho = torch.sigmoid(self.rho)
        eff = eff * (1 - rep + rep * rho) * mask
        n_tot = (P[..., 0] * eff).sum(1).clamp_min(1e6)
        n_act = (P[..., 1] * eff).sum(1).clamp_min(1e6)
        al = torch.sigmoid(self.alpha)[None]
        logN = al * torch.log10(n_act)[:, None] + (1 - al) * torch.log10(n_tot)[:, None]
        L_eff = ((1 - rep + rep * rho) * mask).sum(1).clamp_min(1)
        return logN, torch.log10(L_eff)

    def forward(self, X, P, mask, g, org):
        logN, logL = self.capacity(X, P, mask)
        logD = torch.minimum(g[:, 0:1], logN + 3.0)  # [B, d]; tokens saturate at ~1000 x params (Performance Law's T' = min(T, S))
        yr = g[:, 1:2]
        th = (self.org_emb(org) + Fn.softplus(self.bN)[None] * (logN - 9.5) + Fn.softplus(self.bD)[None] * (logD - 12.0)
              + self.bND[None] * (logN - 9.5) * (logD - 12.0) + self.by[None] * yr + self.kappa[None] * (logL - 1.5)[:, None]
              + self.glob(g[:, 2:9]))
        eta = th @ self.lam[self.bidx].T  # [B, n_targets]
        s = torch.sigmoid((Fn.softplus(self.a) + 0.1)[None] * (eta - self.b[None]))
        return self.floor[None] + (100 - self.floor[None]) * s, logN


def fit(D, tr, variant="b", restarts=3, steps=1500, seed=0, verbose=False):
    """Fit on the models tr (indices); returns the best model and the org vocabulary and global normalisers."""
    G = D["G"]
    orgs = sorted(set(G.org.iloc[tr]))
    omap = {o: i + 1 for i, o in enumerate(orgs)}
    yr_max = float(np.nanmax(G.yr.values[tr]))
    # D imputation from the training models (as in models.load / predict.prep)
    k = np.isfinite(G.logD.values) & np.isin(np.arange(len(G)), tr)
    beta = np.linalg.lstsq(np.c_[np.ones(k.sum()), G.logN_act.values[k], G.yr.values[k]], G.logD.values[k], rcond=None)[0]

    def tensors(idx):
        g = G.iloc[idx]
        logD = g.logD.values.copy()
        miss = ~np.isfinite(logD)
        logD[miss] = (np.c_[np.ones(miss.sum()), g.logN_act.values[miss], g.yr.values[miss]] @ beta)
        gm = np.c_[logD, np.minimum(g.yr.values, yr_max), g.k_instruct, g.k_reasoning, g.finetune, g.log_vocab - 11.3,
                   g.tied, g.emb_frac, miss.astype(float)].astype(np.float32)
        gm = np.nan_to_num(gm)
        org = torch.as_tensor([omap.get(o, 0) for o in g.org])
        return (torch.as_tensor(D["X"][idx]), torch.as_tensor(D["P"][idx]), torch.as_tensor(D["mask"][idx]), torch.as_tensor(gm), org)

    Xt, Pt, Mt, gt, ot = tensors(tr)
    Yt = torch.as_tensor(D["Y"][tr])
    obs = torch.isfinite(Yt)
    Yt = torch.nan_to_num(Yt)
    best = None
    for r in range(restarts):
        torch.manual_seed(seed * 100 + r)
        net = LayerCap(len(D["targets"]), D["bidx"], D["floor"], len(orgs), variant=variant)
        opt = torch.optim.Adam(net.parameters(), lr=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for it in range(steps):
            opt.zero_grad()
            pred, _ = net(Xt, Pt, Mt, gt, ot)
            l = Fn.huber_loss(pred[obs], Yt[obs], delta=3.0)
            reg = 0.3 * net.org_emb.weight.pow(2).sum() / len(tr) + 1e-3 * sum(p.pow(2).sum() for p in net.phi.parameters()) \
                + 1e-2 * net.lam[:, 1:].pow(2).mean() + 1e-3 * net.glob.weight.pow(2).sum()
            (l + reg).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            pred, _ = net(Xt, Pt, Mt, gt, ot)
            fl = float(Fn.huber_loss(pred[obs], Yt[obs], delta=3.0))
        if verbose:
            print(f"  restart {r}: train huber {fl:.3f}")
        if best is None or fl < best[0]:
            best = (fl, net)
    net = best[1]
    net.eval()
    return dict(net=net, tensors=tensors, train_loss=best[0])


def predict(F, idx):
    with torch.no_grad():
        pred, logN = F["net"](*F["tensors"](idx))
    return pred.numpy(), logN.numpy()


def cv(variants=("a", "b", "c"), schemes=("org5", "time", "size"), restarts=3, steps=1500, tag=""):
    w = M.load().reset_index(drop=True)
    D = assemble(w)
    keep = np.where(D["has"])[0]
    print(f"{len(keep)} models with layer tokens of {len(w)}; {len(D['targets'])} targets, {len(D['benches'])} benchmarks; "
          f"{np.isfinite(D['Y']).sum()} cells")
    rows, preds = [], {}
    ev = [D["targets"].index(t) for t in EVAL_T]
    for v in variants:
        name = {"a": "V2a head-only (alpha-mix)", "b": "V2b +layer efficiency", "c": "V2c +neighbour conv"}[v]
        for sch in schemes:
            Pm = np.full((len(w), len(EVAL_T)), np.nan)
            t0 = time.time()
            for tr, te in M.splits(w, sch):
                tr = np.intersect1d(tr, keep)
                te = np.intersect1d(te, keep)
                F = fit(D, tr, variant=v, restarts=restarts, steps=steps)
                p, _ = predict(F, te)
                Pm[te] = p[:, ev]
            m = M.metrics(w[EVAL_T].values.astype(float), Pm)
            mae = np.mean([x["mae"] for x in m.values()])
            rho = np.mean([x["spearman"] for x in m.values()])
            print(f"{sch:8s} {name:32s} MAE {mae:6.2f}  spearman {rho:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            for t, x in m.items():
                rows.append(dict(scheme=sch, model=name, target=t, **x))
            preds[f"{sch}|{name}"] = Pm
    R = pd.DataFrame(rows)
    out = A / f"data/cv_results_v2{tag}.parquet"
    if out.exists():
        old = pd.read_parquet(out)
        old = old[~old.set_index(["scheme", "model"]).index.isin(R.set_index(["scheme", "model"]).index)]
        R = pd.concat([old, R], ignore_index=True)
    R.to_parquet(out)
    np.save(A / f"data/cv_preds_v2{tag}.npy", preds, allow_pickle=True)
    # side by side with the incumbents
    r1 = pd.read_parquet(A / "data/cv_results.parquet")
    r1 = r1[r1.model.isin(["M14 ens(M9, M11, M13)", "M23 ens(M21, M11, M13)", "M0 size-only linear"]) & (r1.mae < 100)]
    both = pd.concat([r1, R])
    g = both.groupby(["model", "scheme"]).agg(mae=("mae", "mean"), rho=("spearman", "mean")).unstack()
    print("\n", g.round(3).to_string())
    return R


# ------------------------------------------------------------------------------------------------ final fit + variant prediction
def fit_all(variant="b", restarts=3, steps=1500):
    import pickle
    w = M.load().reset_index(drop=True)
    D = assemble(w)
    keep = np.where(D["has"])[0]
    F = fit(D, keep, variant=variant, restarts=restarts, steps=steps, verbose=True)
    G = D["G"]
    orgs = sorted(set(G.org.iloc[keep]))
    k = np.isfinite(G.logD.values) & np.isin(np.arange(len(G)), keep)
    beta = np.linalg.lstsq(np.c_[np.ones(k.sum()), G.logN_act.values[k], G.yr.values[k]], G.logD.values[k], rcond=None)[0]
    state = dict(variant=variant, state_dict=F["net"].state_dict(), targets=D["targets"], bidx=D["bidx"], floor=D["floor"],
                 orgs=orgs, beta=beta, yr_max=float(np.nanmax(G.yr.values[keep])), train_loss=F["train_loss"], n=len(keep))
    pickle.dump(state, open(A / "data/layercap_final.pkl", "wb"))
    print(f"saved layercap_final.pkl: variant {variant}, n={len(keep)}, train huber {F['train_loss']:.2f}")
    return state


def load_final():
    import pickle
    st = pickle.load(open(A / "data/layercap_final.pkl", "rb"))
    net = LayerCap(len(st["targets"]), st["bidx"], st["floor"], len(st["orgs"]), variant=st["variant"])
    net.load_state_dict(st["state_dict"])
    net.eval()
    return net, st


def predict_cfg(cfg: dict, year=2026.0, tokens=None, kind="base", org=None, layers_order=None, select=None, model_id="query"):
    """Scores of an (edited) architecture. layers_order: parent layer indices (drop/loop); select: variant.json select
    (vocab = kept ids, "<i>": {"ffn": kept channels})."""
    import copy
    from oops.expressivity.archspec_compat import hf_to_archspec, summarize
    net, st = load_final()
    sp = copy.deepcopy(hf_to_archspec(cfg))
    select = select or {}
    if select.get("vocab"):
        sp["vocab"] = len(select["vocab"])
    order = list(layers_order) if layers_order is not None else list(range(len(sp["layers"])))
    if any(isinstance(v, dict) and "ffn" in v for v in select.values()):
        for i, j in enumerate(order):  # FFN prune per variant layer: shrink d_ff of a private copy of the parent layer
            d = select.get(str(i), {})
            if isinstance(d, dict) and "ffn" in d:
                ly = copy.deepcopy(sp["layers"][j])
                ly["ffn"] = dict(ly["ffn"], d_ff=len(d["ffn"]))
                sp["layers"].append(ly)
                order[i] = len(sp["layers"]) - 1
    rows = layer_rows(sp, order)
    df = pd.DataFrame(rows)
    sm = summarize(sp)
    X = torch.as_tensor(df[LAYER_COLS].values[None].astype(np.float32))
    P = torch.as_tensor(np.stack([df.p_tot.values, df.p_act.values], -1)[None].astype(np.float32))
    mask = torch.ones(1, len(df), dtype=torch.bool)
    n_act = float(sm["n_active_nonemb"])
    base = summarize(hf_to_archspec(cfg))
    n_emb = float(base["n_embedding"]) if sp.get("vocab") == base["vocab"] else sp["vocab"] * sp["d_model"] * (1 if sp.get("tied_embeddings") else 2)
    # embedding share is a property of the trained checkpoint's design, not of a post-hoc edit: keep the parent's
    # non-embedding count in the denominator when layers were dropped / pruned / looped
    n_act_frac = float(base["n_active_nonemb"])
    yr = year - 2024
    logD = np.log10(tokens) if tokens else float(np.r_[1, np.log10(n_act), yr] @ st["beta"])
    g = np.array([[min(logD, np.log10(n_act) + 3), min(yr, st["yr_max"]), float(kind == "instruct"), float(kind == "reasoning"), 0.0,
                   np.log(sp["vocab"]) - 11.3, float(bool(sp.get("tied_embeddings"))), n_emb / (n_emb + n_act_frac), float(tokens is None)]],
                 np.float32)
    o = torch.as_tensor([st["orgs"].index(org) + 1 if org in st["orgs"] else 0])
    with torch.no_grad():
        pred, logN = net(X, P, mask, torch.as_tensor(g), o)
    out = {t: round(float(v), 2) for t, v in zip(st["targets"], pred[0].numpy())}
    return dict(model=model_id, n_layers=len(order), vocab=sp["vocab"], logN_eff=[round(float(x), 3) for x in logN[0].numpy()],
                org_known=org in st["orgs"], scores=out)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokens", "cv", "fit-all", "predict"])
    ap.add_argument("src", nargs="?", help="predict: variant dir (models/hwopt/<v>) or config.json or HF id in archdb")
    ap.add_argument("--org")
    ap.add_argument("--year", type=float, default=2026.0)
    ap.add_argument("--tokens", type=float)
    ap.add_argument("--kind", default="base")
    ap.add_argument("--variant", default="b")
    ap.add_argument("--variants", default="a,b,c")
    ap.add_argument("--schemes", default="org5,time,size")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.cmd == "tokens":
        build_tokens()
    elif a.cmd == "fit-all":
        fit_all(a.variant, a.restarts, a.steps)
    elif a.cmd == "predict":
        p = Path(a.src)
        layers, select = None, None
        if p.is_dir() and (p / "variant.json").exists():
            v = json.loads((p / "variant.json").read_text())
            layers, select = v["layers"], v.get("select")
            cfg = json.loads((Path(v["base"]) if Path(v["base"]).is_absolute() else (p / v["base"]).resolve()).joinpath("config.json").read_text())
        elif p.exists():
            cfg = json.loads((p / "config.json").read_text() if p.is_dir() else p.read_text())
        else:
            m = pd.read_parquet(A.parent / "build/models.parquet", columns=["model_id", "config_json"])
            cfg = json.loads(m[m.model_id == a.src].config_json.iloc[0])
        print(json.dumps(predict_cfg(cfg, a.year, a.tokens, a.kind, a.org, layers, select, a.src), indent=1))
    else:
        cv(a.variants.split(","), a.schemes.split(","), a.restarts, a.steps, a.tag)


if __name__ == "__main__":
    main(sys.argv[1:])
