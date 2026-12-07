"""Architecture -> capability predictor.

  fit:      python analysis/predict.py fit          trains the ranked-#1 models on all data, saves analysis/data/final_*.pkl
  predict:  python analysis/predict.py <config.json | HF id in archdb> [--tokens 15e12] [--year 2026.5] [--kind base|instruct|reasoning]
            [--org Qwen]   (known lab -> lab-aware model M23: lab offset from its other models)
            [--set key=value ...]   (override any config.json key: what-if, e.g. --set num_hidden_layers=64)

Outputs predicted OLL v2 (baseline-normalized 0-100), MMLU / MMLU-Pro (raw %), Artificial Analysis benchmarks, the latent
capability g, the paper capacity rules (knowledge bits, reasoning N_eff), and the 5 nearest architectures in archdb.

Models: general = M14 ens(IRT-full clip, LightGBM monotone, IRT-full(clip)+GBM residual) [rank 1 on org5/time/size];
        frontier = M1 IRT-core [best rho on AA leave-lab-out].
Honest error (leave-labs-out MAE): OLL v2 / MMLU targets ~6 pts (IFEval ~12); AA ~9 pts.
"""
from __future__ import annotations

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
A = Path(__file__).resolve().parent
ROOT = A.parent.parent
sys.path.insert(0, str(A))
sys.path.insert(0, str(ROOT))
import models as M  # noqa: E402

GEN_T = list(M.TARGETS)
AA_T = ["aa_gpqa_diamond", "aa_hle", "aa_aa_lcr", "aa_critpt", "aa_ifbench", "aa_tau2_bench_telecom", "aa_terminal_bench_hard",
        "aa_scicode", "aa_aa_intelligence_index"]


def strip(o, seen=None):
    """drop factory lambdas (not picklable) from fitted model objects."""
    seen = seen or set()
    if id(o) in seen:
        return o
    seen.add(id(o))
    for k in ("make", "makers"):
        if hasattr(o, k):
            setattr(o, k, None)
    for v in list(getattr(o, "__dict__", {}).values()):
        if isinstance(v, list):
            for x in v:
                if hasattr(x, "__dict__"):
                    strip(x, seen)
        elif hasattr(v, "__dict__") and type(v).__module__.startswith(("models", "__main__")):
            strip(v, seen)
    return o


def fit():
    w = M.load()
    F = M.factories()
    gen = F["M14 ens(M9, M11, M13)"]().fit(w, w[GEN_T].values.astype(float))
    gen_lab = F["M23 ens(M21, M11, M13)"]().fit(w, w[GEN_T].values.astype(float))
    pickle.dump(dict(model=strip(gen), model_lab=strip(gen_lab), targets=GEN_T, lo=dict(M.LO)), open(A / "data/final_general.pkl", "wb"))
    M.TARGETS, M.LO = AA_T, {"aa_gpqa_diamond": 25.0}
    wa = M.load()
    fr = M.IRT(M.CORE, name="frontier", year_mode="clip").fit(wa, wa[AA_T].values.astype(float))
    fr_lab = F["M23 ens(M21, M11, M13)"]().fit(wa, wa[AA_T].values.astype(float))
    pickle.dump(dict(model=fr, model_lab=strip(fr_lab), targets=AA_T, lo=dict(M.LO)), open(A / "data/final_frontier.pkl", "wb"))
    M.TARGETS, M.LO = GEN_T, {"pool_mmlu": 25.0, "pool_mmlu_pro": 10.0}
    print("saved final_general.pkl (n=%d) and final_frontier.pkl (n=%d)" % (len(w), len(wa)))


def row_from_config(cfg, model_id="query", tokens=None, year=None, kind="base", org="query"):
    from oops.expressivity.archspec_compat import hf_to_archspec, summarize
    import build_dataset as BD
    sm = summarize(hf_to_archspec(cfg))
    r = {f"arch_{k}": v for k, v in sm.items() if not isinstance(v, (list, dict))}
    tc = cfg.get("text_config") or {}
    gc = lambda k: cfg.get(k, tc.get(k))  # noqa: E731
    r.update(model_id=model_id, org=org, kind=kind, cfg_model_type=gc("model_type"), cfg_rope_theta=gc("rope_theta"),
             cfg_hidden_act=gc("hidden_act") or gc("hidden_activation"), cfg_activation_function=gc("activation_function"),
             cfg_kv_lora_rank=gc("kv_lora_rank"), cfg_use_qk_norm=gc("use_qk_norm"), cfg_qk_norm=gc("qk_norm"),
             cfg_mtp_num_hidden_layers=gc("mtp_num_hidden_layers"), cfg_num_nextn_predict_layers=gc("num_nextn_predict_layers"),
             multimodal=bool(cfg.get("vision_config") or cfg.get("text_config")), pub_date=f"{int(year)}-{max(1, int((year % 1) * 12) + 1):02d}-01")
    f = BD.feature_frame(pd.DataFrame([r]))
    f["D"] = tokens
    f["logD"] = np.log10(tokens) if tokens else np.nan
    f["tokens_per_param"] = (tokens / (f.N_active + f.N_emb)) if tokens else np.nan
    f["log_tpp"] = np.log10(f.tokens_per_param)
    f["is_finetune"] = False
    f["year"] = year
    return f


def prep(f, train):
    """apply models.load() transforms to a query frame (imputation of D uses the training fit)."""
    f = f.copy()
    f["yr"] = f.year - 2024
    f["k_instruct"] = (f.kind == "instruct").astype(float)
    f["k_reasoning"] = (f.kind == "reasoning").astype(float)
    f["finetune"] = 0.0
    f["D_missing"] = f.logD.isna().astype(float)
    k = train.logD.notna()
    b = np.linalg.lstsq(np.c_[np.ones(k.sum()), train.logN_active[k], train.yr[k]], train.logD[k], rcond=None)[0]
    f["logD_imp"] = f.logD.fillna(pd.Series(np.c_[np.ones(len(f)), f.logN_active, f.yr] @ b))
    for c in ("moe_experts", "moe_top_k", "moe_shared"):
        f[c] = np.log2(f[c].fillna(0) + 1)
    return f


def capacity_rules(f):
    tot, act = float(f.N_total.iloc[0]), float(f.N_active.iloc[0])
    moe = tot > 1.5 * act
    return dict(knowledge_Gbit=round(2.0 * tot * (1 / 1.3 if moe else 1) / 1e9, 1), memorization_upper_Gbit=round(3.6 * tot / 1e9, 1),
                reasoning_N_eff_B=round(act / 1e9, 2), note="2 bit/param saturated (2404.05405), MoE x1/1.3; reasoning tracks active (2410.19034)")


def predict(cfg, tokens=None, year=2026.0, kind="base", model_id="query", org=None):
    gen = pickle.load(open(A / "data/final_general.pkl", "rb"))
    fr = pickle.load(open(A / "data/final_frontier.pkl", "rb"))
    train = M.load()
    f = prep(row_from_config(cfg, model_id, tokens, year, kind, org or "query"), train)
    lab = bool(org) and org in set(train.org)
    out = {"model": model_id, "kind": kind, "year": year, "tokens": tokens,
           "N_total_nonemb_B": round(float(f.N_total.iloc[0]) / 1e9, 3), "N_active_nonemb_B": round(float(f.N_active.iloc[0]) / 1e9, 3)}
    p = (gen["model_lab"] if lab else gen["model"]).predict(f)[0]
    out["mode"] = f"lab-aware (M23, lab offset of {org})" if lab else "lab-agnostic (M14 general / IRT-core frontier)"
    out["general"] = {t: round(float(v), 1) for t, v in zip(gen["targets"], p)}
    out["latent_g (IRT-full)"] = round(float(gen["model"].ms[0].latent(f)[0]), 3)
    M.TARGETS = AA_T
    pa = (fr["model_lab"] if lab else fr["model"]).predict(f)[0]
    M.TARGETS = GEN_T
    out["frontier_AA"] = {t[3:]: round(float(v), 1) for t, v in zip(fr["targets"], pa)}
    out["capacity_rules"] = capacity_rules(f)
    # nearest architectures (standardized size-invariant + scale features)
    cols = ["logN_active", "logN_total", "log_aspect", "log_gqa", "log_vocab", "frac_linear", "frac_local", "log_sparsity", "head_dim"]
    tr = train.dropna(subset=cols)
    mu, sd = tr[cols].mean(), tr[cols].std() + 1e-9
    dist = (((tr[cols] - mu) / sd - ((f[cols].iloc[0] - mu) / sd)) ** 2).sum(1) ** .5
    out["nearest_in_archdb"] = tr.assign(dist=dist).nsmallest(5, "dist")[["model_id", "dist"]].round(2).values.tolist()
    return out


def main(argv):
    if argv and argv[0] == "fit":
        return fit()
    src = argv[0]
    opts = dict(tokens=None, year=2026.0, kind="base", org=None)
    sets = {}
    i = 1
    while i < len(argv):
        if argv[i] == "--tokens":
            opts["tokens"] = float(argv[i + 1]); i += 2
        elif argv[i] == "--year":
            opts["year"] = float(argv[i + 1]); i += 2
        elif argv[i] == "--org":
            opts["org"] = argv[i + 1]; i += 2
        elif argv[i] == "--kind":
            opts["kind"] = argv[i + 1]; i += 2
        elif argv[i] == "--set":
            k, v = argv[i + 1].split("=", 1); sets[k] = json.loads(v); i += 2
        else:
            raise SystemExit(f"unknown arg {argv[i]}")
    p = Path(src)
    if p.exists():
        cfg = json.loads(p.read_text())
    else:
        m = pd.read_parquet(A.parent / "build/models.parquet", columns=["model_id", "config_json"])
        cfg = json.loads(m[m.model_id == src].config_json.iloc[0])
    for k, v in sets.items():
        (cfg["text_config"] if "text_config" in cfg and k not in cfg else cfg)[k] = v
    print(json.dumps(predict(cfg, model_id=src + ("" if not sets else f" {sets}"), **opts), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
