"""raw/hf/* -> build/{models.parquet, arch_layers.parquet, tensors.parquet, evals_hfcard.parquet}.

models: one row per checkpoint (metadata, arch summary, param counts computed vs safetensors, raw config json)
arch_layers: one row per (model, layer) from oops.expressivity.archspec_compat.hf_to_archspec (mixer + ffn dims)
tensors: safetensors tensors folded over layer index: (model, pattern, dtype, shape, n, layers) — exact parameter set
evals_hfcard: model-index results from the HF model card YAML (self-reported by the uploader)
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from oops.expressivity.archspec_compat import count_params, hf_to_archspec, summarize  # noqa: E402

RAW = ROOT / "raw/hf"
OUT = ROOT / "build"
DT_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2,
            "I8": 1, "U8": 1, "BOOL": 1, "F8_E8M0": 1, "U32": 4, "F4": 0.5}
LAYER_RE = re.compile(r"\.(\d+)\.")
CFG_KEYS = ["model_type", "hidden_act", "activation_function", "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon",
            "rope_theta", "rope_scaling", "partial_rotary_factor", "rotary_pct", "rotary_dim", "qk_norm", "use_qk_norm",
            "sliding_window", "max_window_layers", "use_sliding_window", "attention_bias", "mlp_bias",
            "torch_dtype", "dtype", "num_nextn_predict_layers", "mtp_num_hidden_layers", "n_routed_experts",
            "num_experts", "num_experts_per_tok", "norm_topk_prob", "routed_scaling_factor", "scoring_func",
            "topk_method", "n_group", "topk_group", "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim",
            "qk_nope_head_dim", "v_head_dim", "layer_types", "attention_chunk_size", "final_logit_softcapping",
            "attn_logit_softcapping", "query_pre_attn_scalar", "quantization_config", "bos_token_id", "eos_token_id"]


def fold_tensors(st: dict):
    groups = defaultdict(list)
    for name, (dt, shape) in st.items():
        m = LAYER_RE.search(name)
        pat = LAYER_RE.sub(".{i}.", name, count=1) if m else name
        groups[(pat, dt, tuple(shape))].append(int(m.group(1)) if m else -1)
    rows = []
    for (pat, dt, shape), ls in groups.items():
        n = 1
        for s in shape:
            n *= s
        ls = sorted(ls)
        rows.append(dict(pattern=pat, dtype=dt, shape=json.dumps(list(shape)), numel=n, count=len(ls),
                         layers=compress(ls) if ls[0] >= 0 else "", params=n * len(ls)))
    return rows


def compress(ls):
    out, i = [], 0
    while i < len(ls):
        j = i
        while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
            j += 1
        out.append(f"{ls[i]}-{ls[j]}" if j > i else str(ls[i]))
        i = j + 1
    return ",".join(out)


NON_TEXT = re.compile(r"(^|\.)(visual|vision_tower|vision_model|vision_encoder|multi_modal_projector|mm_projector|"
                      r"audio_tower|audio|image_newline|vpm|resampler|siglip|patch_embed|vision_backbone|connector|image_projection|vit)(\.|_)")
BUFFER = re.compile(r"(attention\.bias|attn\.bias|masked_bias|inv_freq)$")


def tensor_params(st: dict):
    tot, emb, mtp, head, vis, packed = 0, 0, 0, 0, 0, False
    for name, (dt, shape) in st.items():
        n = 1
        for s in shape:
            n *= s
        if dt in ("U8", "I32", "U32") and ("qweight" in name or "blocks" in name or name.endswith("weight_packed")):
            packed = True
        if NON_TEXT.search(name):
            vis += n
            continue
        if BUFFER.search(name) and (dt in ("BOOL", "U8") or "inv_freq" in name or "masked_bias" in name or len(shape) >= 2 and shape[-1] == shape[-2]):
            continue
        tot += n
        if re.search(r"(embed_tokens|wte|word_embeddings|tok_embeddings|embed_in)\.weight$", name):
            emb += n
        if re.search(r"(^|\.)(lm_head|embed_out|output)\.weight$", name):
            head += n
        if re.search(r"(^|\.)mtp\.|nextn|\.layers\.(\d+)\.(eh_proj|enorm|hnorm)", name):
            mtp += n
    return tot, emb, mtp, head, vis, packed


def card_evals(mid, api):
    rows = []
    for mi in (api.get("cardData") or {}).get("model-index") or []:
        for res in mi.get("results") or []:
            task = (res.get("task") or {}).get("type")
            ds = res.get("dataset") or {}
            for met in res.get("metrics") or []:
                v = met.get("value")
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                rows.append(dict(model_id=mid, benchmark=ds.get("name") or ds.get("type"), dataset_type=ds.get("type"),
                                 dataset_config=ds.get("config"), split=ds.get("split"),
                                 n_shot=(ds.get("args") or {}).get("num_few_shot"), metric=met.get("type"),
                                 metric_name=met.get("name"), value=v, task=task,
                                 source_url=(res.get("source") or {}).get("url") or f"https://huggingface.co/{mid}",
                                 source_name=(res.get("source") or {}).get("name"), verified="secondary",
                                 origin="hf_card_model_index"))
    return rows


def clean(df):
    for c in df.columns:
        if df[c].dtype == object:
            types = {type(v) for v in df[c] if v is not None and v == v}
            if len(types) > 1 or (types and not types <= {str}):
                df[c] = df[c].map(lambda v: None if v is None or v != v else (v if isinstance(v, str) else json.dumps(v) if isinstance(v, (list, dict)) else str(v)))
    return df


def main():
    models, layers, tensors, evals = [], [], [], []
    for d in sorted(RAW.iterdir()):
        st_p = d / "status.json"
        if not (d / "api.json").exists():
            continue
        api = json.loads((d / "api.json").read_text())
        mid = api["id"]
        status = json.loads(st_p.read_text()) if st_p.exists() else {}
        card = api.get("cardData") or {}
        tags = api.get("tags") or []
        row = dict(model_id=mid, org=mid.split("/")[0], created=api.get("createdAt"), last_modified=api.get("lastModified"),
                   license=card.get("license"), gated=str(api.get("gated")), pipeline=api.get("pipeline_tag"),
                   library=api.get("library_name"), downloads=api.get("downloads"), likes=api.get("likes"),
                   base_model=json.dumps(card.get("base_model")) if card.get("base_model") else None,
                   datasets=json.dumps(card.get("datasets")) if card.get("datasets") else None,
                   arxiv=",".join(t[6:] for t in tags if t.startswith("arxiv:")) or None,
                   languages=",".join(t for t in tags if len(t) == 2) or None,
                   st_total_reported=(api.get("safetensors") or {}).get("total"),
                   st_dtypes=json.dumps((api.get("safetensors") or {}).get("parameters")) if api.get("safetensors") else None,
                   fetch_status=json.dumps({k: status.get(k) for k in ("config.json", "n_shards", "n_tensors", "st_errors")}))
        evals += card_evals(mid, api)
        cfg = None
        if (d / "config.json").exists():
            try:
                cfg = json.loads((d / "config.json").read_text())
            except json.JSONDecodeError:
                cfg = None
        elif (d / "params.json").exists():
            try:
                cfg = json.loads((d / "params.json").read_text())
            except json.JSONDecodeError:
                cfg = None
        if cfg:
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            row["config_json"] = json.dumps(cfg)
            row["architectures"] = ",".join(cfg.get("architectures") or [])
            for k in CFG_KEYS:
                v = tc.get(k, cfg.get(k))
                if v is not None:
                    row["cfg_" + k] = json.dumps(v) if isinstance(v, (dict, list)) else v
            row["multimodal"] = "text_config" in cfg or "vision_config" in cfg
            try:
                cfg2 = dict(cfg)
                mt_ = cfg.get("model_type")
                if mt_ in ("bloom", "gpt_neo", "gpt2", "gptj", "codegen") and not cfg.get("intermediate_size"):
                    d_ = cfg.get("hidden_size") or cfg.get("n_embd") or cfg.get("n_embed")
                    cfg2["intermediate_size"] = cfg.get("n_inner") or 4 * d_  # HF default: 4 * hidden
                    cfg2.setdefault("num_attention_heads", cfg.get("n_head") or cfg.get("num_heads"))
                    cfg2.setdefault("num_hidden_layers", cfg.get("n_layer") or cfg.get("num_layers"))
                    cfg2.setdefault("hidden_size", d_)
                if cfg.get("model_type") == "qwen" and cfg.get("intermediate_size"):
                    cfg2["intermediate_size"] = cfg["intermediate_size"] // 2  # Qwen-1 stores 2x (w1+w2 fused count)
                spec = hf_to_archspec(cfg2)
                cp = count_params(spec)
                sm = summarize(spec)
                row.update({f"arch_{k}": v for k, v in sm.items() if not isinstance(v, (list, dict))})
                row["arch_notes"] = "; ".join(spec.get("_notes", []))
                row["params_arch_total"] = cp["n_total_nonemb"] + cp["n_embedding"]
                for i, L in enumerate(spec["layers"]):
                    f = L.get("ffn") or {}
                    layers.append(dict(model_id=mid, layer=i, **{f"mixer_{k}" if k != "mixer" else "mixer": (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                                                   for k, v in L.items() if k != "ffn"},
                                       **{f"ffn_{k}": (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in f.items()}))
            except Exception as e:  # noqa: BLE001
                row["arch_error"] = f"{type(e).__name__}: {e}"[:300]
        if (d / "st_header.json").exists():
            st = json.loads((d / "st_header.json").read_text())
            tot, emb, mtp, head, vis, packed = tensor_params(st)
            tied = bool(row.get("arch_tied_embeddings"))
            dup = head if (tied and head and emb) else 0  # tied but stored twice
            row.update(params_tensors=tot - dup, params_embedding_tensors=emb, params_head_tensors=head,
                       params_mtp_tensors=mtp, params_nontext_tensors=vis, quant_packed=packed, n_tensors=len(st))
            if row.get("params_arch_total") and not packed:
                row["param_check"] = row["params_arch_total"] / max(tot - dup - mtp, 1)
            for t in fold_tensors(st):
                tensors.append(dict(model_id=mid, **t))
        models.append(row)
    OUT.mkdir(exist_ok=True)
    m = clean(pd.DataFrame(models))
    # renamed repos (e.g. gpt2 -> openai-community/gpt2) appear under two raw dirs with the same API id: keep one
    m = m.sort_values("params_tensors", na_position="last", kind="stable").drop_duplicates("model_id").sort_index()
    m.to_parquet(OUT / "models_hf.parquet")
    clean(pd.DataFrame(layers)).astype(str).pipe(lambda d: pd.DataFrame(layers).loc[~d.duplicated()]).pipe(clean).to_parquet(OUT / "arch_layers.parquet")
    clean(pd.DataFrame(tensors)).astype(str).pipe(lambda d: pd.DataFrame(tensors).loc[~d.duplicated()]).pipe(clean).to_parquet(OUT / "tensors.parquet")
    ev = pd.DataFrame(evals, columns=["model_id", "benchmark", "dataset_type", "dataset_config", "split", "n_shot", "metric",
                                      "metric_name", "value", "task", "source_url", "source_name", "verified", "origin"])
    clean(ev).to_parquet(OUT / "evals_hfcard.parquet")
    pc = m.get("param_check")
    print(f"models {len(m)}, with config {m['config_json'].notna().sum() if 'config_json' in m else 0}, "
          f"with tensors {m['params_tensors'].notna().sum() if 'params_tensors' in m else 0}, arch errors "
          f"{m['arch_error'].notna().sum() if 'arch_error' in m else 0}, layers {len(layers)}, tensor rows {len(tensors)}, "
          f"card evals {len(evals)}")
    if pc is not None:
        ok = pc.between(0.97, 1.03)
        print(f"param_check: {ok.sum()} within 3% of {pc.notna().sum()}; outliers:")
        print(m.loc[pc.notna() & ~ok, ["model_id", "cfg_model_type", "param_check"]].to_string()[:3000])


if __name__ == "__main__":
    main()
