"""Merge all research operator YAMLs into ir/catalog.yaml.

Inputs : docs/research/02_op_catalog.yaml, docs/research/cn/*_ops.yaml, docs/research/cn/trainability_rules.yaml
Output : ir/catalog.yaml

What it does
  1. load every op from every file, normalise field names;
  2. dedupe via MERGE (raw name -> canonical name; unlisted names are their own canonical);
  3. formulas: CORE ops get hand-written, consistent, machine-evaluable formulas (these are the ones the
     ArchSpec -> OpGraph lowering uses). For the others we try to salvage an evaluable expression from the
     source string (strip trailing prose); if that fails the formula is kept as text (status: text);
  4. tier: TIER overrides (PLAN v2 §2.1) > automatic rule (verified and max_scale_trained >= 7e9 params and
     >= 1e12 tokens -> P, else E). EXCLUDED ops get tier X with a reason;
  5. attach the trainability-rulebook family (required tricks, hard constraints).

Re-run after editing any research YAML:  python scripts/build_catalog.py
"""
from __future__ import annotations

import copy
import glob
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oops.ir import expr as E  # noqa: E402

SRC = ["docs/research/02_op_catalog.yaml"] + sorted(
    str(Path(p).relative_to(ROOT)) for p in glob.glob(str(ROOT / "docs/research/cn/*_ops.yaml")))

# ------------------------------------------------------------------------------------------------ dedupe
MERGE = {
    "GatedAttention_Qwen35": "GatedGQA", "QKClip_free_QKNorm_GQA_M2": "QKNorm",
    "MLA256_HeadDimTradeoff": "MLA", "DSA_GLM5_CPTRecipe": "DSA", "LightningIndexer": "DSA",
    "CSA": "CSA_HCA", "HCA": "CSA_HCA",
    "LightningLinearAttention_PowerLawDecay": "LightningAttention",
    "GatedDeltaNet_Qwen": "GatedDeltaNet",
    "InfLLMv2_SwitchableSparse": "InfLLMv2", "InfLLMv2_DenseSparseSwitchable": "InfLLMv2",
    "SparseLinearHybrid_MiniCPM_SALA": "SparseLinearHybrid_SALA",
    "HyperConnections_mHC": "mHC",
    "FracConnections_VWN": "FracConnections",
    "UltraMemV2_MemoryLayer": "UltraMemV2",
    "LoopLM_Ouro": "LoopedTransformer_Ouro",
    "ZeroComputationExperts_PID": "ZeroComputationExperts",
    "MTPHead": "MTP", "MTP_Qwen_multistep": "MTP",
    "MTP_WeightShared_MultiStep_GLM5": "MTP_SharedWeight", "FastMTP_SharedHead": "MTP_SharedWeight",
    "DeepSeekMoE": "MoE", "HighSparsityMoE_SigmoidAuxFree_Ling": "MoE", "UltraSparseMoE_Qwen": "MoE",
    "StableLatentMoE": "LatentMoE",
    "BlockAttnRes": "AttentionResiduals",
    "CrossLayerAttention_CLA_Hunyuan": "CrossLayerKVSharing",
    "NgramHashEmbedding_LongCat": "NgramHashEmbedding", "HashedNgramEmbedding_Qwen": "NgramHashEmbedding",
    "Mamba2_AMF_MF_Hybrid_TurboS": "Mamba2",
    "SWA128_LearnableSink_Hybrid": "SWA_LearnableSink",
    "GatedAttentionOutputGate": "GatedAttentionOutputGate",
    "MuonClip": "MuonClip",
    "MFA_KR": "MFA", "SinglePassMHC": "mHC", "VirtualWidthNetwork": "FracConnections",
    "MTP_ReplicatedFinetuned_MiMo": "MTP", "MTP_SWA_Heads": "MTP", "SharedExpertCountRule_Hunyuan": "SharedExpert",
    "NullExperts_TopP_Routing": "ZeroComputationExperts", "OverEncoding_NgramInputVocab": "NgramHashEmbedding",
    "GatedMLA_DSA_iHC_Hy4": "DSA", "CSA2": "CSA_HCA", "SharedKV_MQA_c512": "CSA_HCA",
    "GroupedLowRankOutProj": "CSA_HCA", "SWABranch_BoundedReplay": "CSA_HCA",
}

# Not operators: training / conversion / quantization / placement recipes. Kept in the catalog with kind: recipe.
RECIPES = {"MuonClip", "MuonHybridNS", "MuonSplit_PerHeadOrthogonalization", "FP8BlockwiseTraining",
           "MuP_WSD_MiniCPM", "ExpertSpecificLR_RecycleRouting", "RouterOrthogonalizationLoss", "AuxLossFreeBias",
           "DepthScaledSandwichNorm_TinyInit", "KVQuantFormats", "CCQ_ConvolutionalCodeQuant", "BitCPM4_TernaryQAT",
           "DeepNarrow_ManyHeads_GLM45", "MLA_Conversion (TransMLA / MHA2MLA)", "SimpleGDN_Linearization",
           "SearchedSWAPattern_GLM", "LigerAttention (linearization)", "AHN_SWA_plus_RNN_memory", "DSpark"}

# ------------------------------------------------------------------------------------------------ tiers
# PLAN v2 §2.1 explicit tier-P list (+ obvious established baselines); everything else falls to the auto rule.
TIER = {
    # mixers
    "MHA": "P", "MQA": "P", "GQA": "P", "GatedGQA": "P", "MLA": "P", "GatedMLA_NoPE": "P",
    "SlidingWindowAttention": "P", "SWA_LearnableSink": "P", "AttentionSink": "P", "GatedAttentionOutputGate": "P",
    "GatedDeltaNet": "P", "KDA": "P", "Mamba2": "P",
    "Mamba1": "E", "RWKV7": "E", "RetNet": "E", "GLA": "E", "DeltaNet": "E", "RG_LRU": "E",
    "DifferentialAttention": "E", "KEqualsV": "E", "JetBlock": "E", "MFA": "E",
    # sparse / compressed / kv sharing
    "DSA": "P", "InfLLMv2": "P", "MSA_MiniMax": "P", "IndexCache_SharedDSAIndexer": "P", "CSA_HCA": "P",
    "CrossLayerKVSharing": "P", "CausalEncoderDecoder_CED": "P", "NSA": "E", "MoBA": "E",
    # channel mixers
    "SwiGLU": "P", "SwiGLUClamp": "P", "MLP_GELU": "P", "MoE": "P", "SharedExpert": "P",
    "ZeroComputationExperts": "P", "AuxLossFreeBias": "P", "RouterScoreFn": "P",
    "LatentMoE": "E", "MatFormerFFN": "E", "MixtureOfDepths": "E",
    # residual / norm / position / embedding
    "mHC": "P", "SinglePassMHC": "P", "GatedResidual_GR": "P", "NgramHashEmbedding": "P", "Engram": "P",
    "KVShortConv_BaichuanM1": "P", "ShortConvLIV": "E", "CanonConv": "E",
    "RMSNorm": "P", "QKNorm": "P", "SandwichNorm": "P", "ZeroCenteredWDRMSNorm": "P", "RoPE": "P", "NoPE": "P",
    "ALiBi": "E", "InputEmbedding": "P", "LMHead": "P", "LogitSoftcap": "P", "AttentionResiduals": "E",
    "HyperConnections_DHC": "E", "MetaTokens": "E", "ParallelHybridHeads": "E", "SharedAttentionBlock": "E",
    "GatedMemoryUnit": "E",
    # decoding / training
    "MTP": "P", "MTP_SharedWeight": "P", "MuonClip": "P", "KVQuantFormats": "P", "DSpark": "P",
    "BlockDiffusion_SDAR": "E", "MaskedDiffusionLM_LLaDA": "E", "BitCPM4_TernaryQAT": "E",
    "TPA_TensorProductAttention": "E", "Comba": "E", "MoM_MixtureOfMemories": "E", "LoopedTransformer_Ouro": "E",
    "ParallelLoopTransformer_PLT": "E", "ValueResidual_ResFormer_SVFormer": "E", "MoH_MixtureOfHeads": "E",
    "ReMoE_ReLURouter": "E", "PonderLM": "E",
}
EXCLUDED = {
    "Twilight_TopP_Budget": "training-free sparse policy (not an architecture; PLAN §2.1 excluded)",
    "ReSA_RectifiedSparse": "training-free sparse policy (PLAN §2.1 excluded)",
    "TrainingFreeSparsePrefill (SpargeAttn / XAttention / FlexPrefill)": "training-free sparse policy (PLAN §2.1)",
    "AttentionPredictor_KVPrefetch": "training-free KV retrieval policy (PLAN §2.1)",
    "SeerAttentionR_DecodeGate": "post-hoc distilled gate on a frozen model = training-free policy as architecture",
}

# rulebook family by catalog-family prefix (first match wins)
RULE_FAMILY = [
    ("attention.softmax.latent", "mla_latent_attention"), ("attention.latent", "mla_latent_attention"),
    ("attention.kv_latent", "mla_latent_attention"),
    ("linear_attention.delta", "gated_deltanet_kda"), ("recurrent", "gated_deltanet_kda"),
    ("linear_attention", "lightning_linear_attention"), ("ssm", "mamba2_ssm"),
    ("attention", "softmax_attention_gqa"), ("hybrid", "softmax_attention_gqa"),
    ("ffn.moe", "moe_router_experts"), ("moe", "moe_router_experts"), ("channel_mixer.moe", "moe_router_experts"),
    ("ffn", "ffn_dense"), ("channel_mixer", "ffn_dense"),
    ("residual", "residual_and_norm"), ("norm", "residual_and_norm"),
    ("embedding", "embedding_and_lm_head"), ("head.lm", "embedding_and_lm_head"),
    ("head.mtp", "mtp_head"), ("speculative", "mtp_head"),
    ("optimizer", "optimizer"), ("training.optimizer", "optimizer"), ("scaffold.optimizer", "optimizer"),
    ("quantization.kv", "kv_cache_quant"), ("weight_format", "lowbit_linear_qat"),
]

# ------------------------------------------------------------------------------------------------ core formulas
# Symbols: d model width, V vocab, t decode context, T prefill length, b cache bytes/elem, b_s state bytes/elem,
# C chunk (linear-attn prefill). Flags (gate, qk_norm, shared_gate, ...) are 0/1 numbers.
# Keys: params, active_params (default = params), flops_decode (per token at context t),
#       flops_prefill (mean per token over a causal prefill of length T), cache_bytes (per layer, per sequence,
#       at context t), cache_read / cache_write (bytes touched per decode token), let (named sub-expressions).
_ATT = "4*n_h*d_h"
CORE = {
    "MHA": dict(hp={"n_h": 32, "d_h": 128},
                let={"proj": "4*d*n_h*d_h"},
                params="proj", flops_decode=f"2*proj + {_ATT}*t", flops_prefill=f"2*proj + {_ATT}*(T+1)/2",
                cache_bytes="2*n_h*d_h*b*t", cache_read="2*n_h*d_h*b*t", cache_write="2*n_h*d_h*b"),
    "MQA": dict(hp={"n_h": 32, "d_h": 128},
                let={"proj": "2*d*n_h*d_h + 2*d*d_h"},
                params="proj", flops_decode=f"2*proj + {_ATT}*t", flops_prefill=f"2*proj + {_ATT}*(T+1)/2",
                cache_bytes="2*d_h*b*t", cache_read="2*d_h*b*t", cache_write="2*d_h*b"),
    "GQA": dict(hp={"n_h": 32, "n_kv": 8, "d_h": 128, "qk_norm": 0, "gate": 0},
                let={"proj": "d*n_h*d_h*(1+gate) + 2*d*n_kv*d_h + n_h*d_h*d"},
                params="proj + qk_norm*2*d_h", flops_decode=f"2*proj + {_ATT}*t",
                flops_prefill=f"2*proj + {_ATT}*(T+1)/2",
                cache_bytes="2*n_kv*d_h*b*t", cache_read="2*n_kv*d_h*b*t", cache_write="2*n_kv*d_h*b"),
    "GatedGQA": dict(hp={"n_h": 16, "n_kv": 4, "d_h": 256, "qk_norm": 1, "gate": 1, "partial_rotary": 0.25},
                     let={"proj": "d*n_h*d_h*(1+gate) + 2*d*n_kv*d_h + n_h*d_h*d"},
                     params="proj + qk_norm*2*d_h", flops_decode=f"2*proj + {_ATT}*t",
                     flops_prefill=f"2*proj + {_ATT}*(T+1)/2",
                     cache_bytes="2*n_kv*d_h*b*t", cache_read="2*n_kv*d_h*b*t", cache_write="2*n_kv*d_h*b"),
    "SlidingWindowAttention": dict(
        hp={"n_h": 32, "n_kv": 8, "d_h": 128, "W": 4096, "qk_norm": 0, "gate": 0, "sink": 0},
        let={"proj": "d*n_h*d_h*(1+gate) + 2*d*n_kv*d_h + n_h*d_h*d", "w": "min(t, W)"},
        params="proj + qk_norm*2*d_h + sink*n_h", flops_decode=f"2*proj + {_ATT}*w",
        flops_prefill=f"2*proj + {_ATT}*min((T+1)/2, W)",
        cache_bytes="2*n_kv*d_h*b*w", cache_read="2*n_kv*d_h*b*w", cache_write="2*n_kv*d_h*b"),
    "SWA_LearnableSink": dict(
        hp={"n_h": 64, "n_kv": 8, "d_h": 128, "W": 128, "qk_norm": 1, "gate": 0, "sink": 1},
        let={"proj": "d*n_h*d_h*(1+gate) + 2*d*n_kv*d_h + n_h*d_h*d", "w": "min(t, W)"},
        params="proj + qk_norm*2*d_h + sink*n_h", flops_decode=f"2*proj + {_ATT}*w",
        flops_prefill=f"2*proj + {_ATT}*min((T+1)/2, W)",
        cache_bytes="2*n_kv*d_h*b*w", cache_read="2*n_kv*d_h*b*w", cache_write="2*n_kv*d_h*b"),
    # InfLLM-v2 (MiniCPM4): dense below dense_len; above, each query reads compressed keys (t/kernel_stride)
    # and topk blocks of `block` tokens (window + init blocks are among the topk). Full KV stays resident.
    "InfLLMv2": dict(
        hp={"n_h": 32, "n_kv": 2, "d_h": 128, "qk_norm": 0, "gate": 0, "topk": 64, "block": 64,
            "kernel_size": 32, "kernel_stride": 16, "window": 2048, "init_blocks": 1, "dense_len": 8192},
        let={"proj": "d*n_h*d_h*(1+gate) + 2*d*n_kv*d_h + n_h*d_h*d", "sparse": "t > dense_len",
             "sel": "min(t, topk*block) if t > dense_len else t", "ncmp": "t/kernel_stride if t > dense_len else 0"},
        params="proj + qk_norm*2*d_h", flops_decode=f"2*proj + {_ATT}*sel + 2*n_h*d_h*ncmp",
        flops_prefill=f"2*proj + {_ATT}*min((T+1)/2, topk*block)",
        cache_bytes="2*n_kv*d_h*b*t + n_kv*d_h*b*t/kernel_stride",
        cache_read="2*n_kv*d_h*b*sel + n_kv*d_h*b*ncmp", cache_write="2*n_kv*d_h*b"),
    # MLA, absorbed decode (latent cache), expanded prefill.
    "MLA": dict(
        hp={"n_h": 128, "d_c": 512, "d_r": 64, "d_cq": 1536, "d_n": 128, "d_v": 128, "gate": 0},
        let={"q": "d*d_cq + d_cq*n_h*(d_n+d_r) if d_cq > 0 else d*n_h*(d_n+d_r)",
             "kv": "d*(d_c+d_r) + d_c*n_h*(d_n+d_v)", "o": "n_h*d_v*d", "g": "gate*d*n_h*d_v"},
        params="q + kv + o + g + d_cq + d_c",
        flops_decode="2*(q + d*(d_c+d_r) + o + g) + 2*n_h*d_n*d_c + 2*n_h*d_c*d_v + 2*n_h*(d_c+d_r)*t + 2*n_h*d_c*t",
        flops_prefill="2*(q + kv + o + g) + 2*n_h*(d_n+d_r+d_v)*(T+1)/2",
        cache_bytes="(d_c+d_r)*b*t", cache_read="(d_c+d_r)*b*t", cache_write="(d_c+d_r)*b"),
    "GatedMLA_NoPE": dict(
        hp={"n_h": 64, "d_c": 512, "d_r": 64, "d_cq": 1536, "d_n": 128, "d_v": 128, "gate": 1},
        let={"q": "d*d_cq + d_cq*n_h*(d_n+d_r) if d_cq > 0 else d*n_h*(d_n+d_r)",
             "kv": "d*(d_c+d_r) + d_c*n_h*(d_n+d_v)", "o": "n_h*d_v*d", "g": "gate*d*n_h*d_v"},
        params="q + kv + o + g + d_cq + d_c",
        flops_decode="2*(q + d*(d_c+d_r) + o + g) + 2*n_h*d_n*d_c + 2*n_h*d_c*d_v + 2*n_h*(d_c+d_r)*t + 2*n_h*d_c*t",
        flops_prefill="2*(q + kv + o + g) + 2*n_h*(d_n+d_r+d_v)*(T+1)/2",
        cache_bytes="(d_c+d_r)*b*t", cache_read="(d_c+d_r)*b*t", cache_write="(d_c+d_r)*b"),
    "DSA": dict(  # MLA + lightning indexer (fp8 keys, b_I bytes) + top-k token selection
        hp={"n_h": 128, "d_c": 512, "d_r": 64, "d_cq": 1536, "d_n": 128, "d_v": 128, "gate": 0,
            "H_I": 64, "d_I": 128, "b_I": 1, "topk": 2048},
        let={"q": "d*d_cq + d_cq*n_h*(d_n+d_r) if d_cq > 0 else d*n_h*(d_n+d_r)",
             "kv": "d*(d_c+d_r) + d_c*n_h*(d_n+d_v)", "o": "n_h*d_v*d", "g": "gate*d*n_h*d_v",
             "idx": "d*H_I*d_I + d*d_I + d*H_I", "sel": "min(t, topk)"},
        params="q + kv + o + g + idx + d_cq + d_c",
        flops_decode="2*(q + d*(d_c+d_r) + o + g + idx) + 2*n_h*d_n*d_c + 2*n_h*d_c*d_v + 2*H_I*d_I*t"
                     " + 2*n_h*(d_c+d_r)*sel + 2*n_h*d_c*sel",
        flops_prefill="2*(q + kv + o + g + idx) + 2*H_I*d_I*(T+1)/2 + 2*n_h*(d_n+d_r+d_v)*min((T+1)/2, topk)",
        cache_bytes="((d_c+d_r)*b + d_I*b_I)*t", cache_read="(d_c+d_r)*b*sel + d_I*b_I*t",
        cache_write="(d_c+d_r)*b + d_I*b_I"),
    # Gated DeltaNet, Qwen3-Next/3.5 layout: in_proj_qkv, in_proj_z (output gate), in_proj_a/b, depthwise conv
    # over qkv, A_log + dt_bias per v-head, gated RMSNorm(d_v), out_proj. State per v-head: d_k x d_v (fp32).
    "GatedDeltaNet": dict(
        hp={"n_k": 16, "n_v": 32, "d_k": 128, "d_v": 128, "K": 4, "C": 64},
        let={"cd": "2*n_k*d_k + n_v*d_v", "proj": "d*cd + d*n_v*d_v + 2*d*n_v + n_v*d_v*d",
             "st": "n_v*d_k*d_v*b_s + (K-1)*cd*b"},
        params="proj + K*cd + 2*n_v + d_v",
        flops_decode="2*proj + 2*K*cd + 7*n_v*d_k*d_v",
        flops_prefill="2*proj + 2*K*cd + n_v*(4*d_k*d_v + 2*C*(d_k + d_v))",
        cache_bytes="st", cache_read="st", cache_write="st"),
    # KDA (Kimi Linear): channel-wise decay (low-rank r), low-rank output gate, beta, short convs on q/k/v.
    "KDA": dict(
        hp={"n_h": 32, "d_k": 128, "d_v": 128, "K": 4, "r": 128, "C": 64, "bounded_decay": 0},
        let={"cd": "n_h*(2*d_k + d_v)",
             "proj": "d*cd + d*n_h + d*r + r*n_h*d_k + d*r + r*n_h*d_v + n_h*d_v*d",
             "st": "n_h*d_k*d_v*b_s + (K-1)*cd*b"},
        params="proj + K*cd + 2*n_h + d_v",
        flops_decode="2*proj + 2*K*cd + 8*n_h*d_k*d_v",
        flops_prefill="2*proj + 2*K*cd + n_h*(4*d_k*d_v + 2*C*(d_k + d_v))",
        cache_bytes="st", cache_read="st", cache_write="st"),
    "Mamba2": dict(
        hp={"e": 2, "N": 128, "P": 64, "G": 8, "K": 4, "C": 256},
        let={"H": "e*d/P", "cd": "e*d + 2*G*N", "proj": "d*(2*e*d + 2*G*N + e*d/P) + e*d*d",
             "st": "e*d*N*b_s + (K-1)*cd*b"},
        params="proj + K*cd + 3*H + e*d",
        flops_decode="2*proj + 2*K*cd + 6*e*d*N",
        flops_prefill="2*proj + 2*K*cd + 6*e*d*N + 2*C*(e*d + G*N)",
        cache_bytes="st", cache_read="st", cache_write="st"),
    "SwiGLU": dict(hp={"f": 4 * 4096}, params="3*d*f", flops_decode="6*d*f", flops_prefill="6*d*f"),
    "MLP_GELU": dict(hp={"f": 4 * 4096}, params="2*d*f", flops_decode="4*d*f", flops_prefill="4*d*f"),
    "MoE": dict(
        hp={"E": 256, "k": 8, "f_e": 512, "s": 1, "f_s": 512, "shared_gate": 0},
        params="E*3*d*f_e + s*3*d*f_s + d*E + shared_gate*d",
        active_params="k*3*d*f_e + s*3*d*f_s + d*E + shared_gate*d",
        flops_decode="2*(k*3*d*f_e + s*3*d*f_s + d*E + shared_gate*d)",
        flops_prefill="2*(k*3*d*f_e + s*3*d*f_s + d*E + shared_gate*d)"),
    "SharedExpert": dict(hp={"s": 1, "f_s": 1408}, params="s*3*d*f_s", flops_decode="6*d*s*f_s",
                         flops_prefill="6*d*s*f_s"),
    "RMSNorm": dict(hp={}, params="d", flops_decode="4*d", flops_prefill="4*d"),
    "QKNorm": dict(hp={"d_h": 128, "n_h": 32, "n_kv": 8}, params="2*d_h", flops_decode="4*(n_h + n_kv)*d_h",
                   flops_prefill="4*(n_h + n_kv)*d_h"),
    "InputEmbedding": dict(hp={}, params="V*d", flops_decode="0", flops_prefill="0"),
    "LMHead": dict(hp={"tied": 0}, params="(1 - tied)*V*d", flops_decode="2*V*d", flops_prefill="2*V*d"),
    # MTP head (DeepSeek-V3 / Qwen3.5 layout): concat(norm(emb), norm(h)) -> fc 2d->d -> one block -> norm ->
    # shared lm_head. Block params come from its own layer slot; this op is just the glue.
    "MTP": dict(hp={"depth": 1}, params="depth*(2*d*d + 3*d)", flops_decode="depth*4*d*d",
                flops_prefill="depth*4*d*d"),
}

# Synthetic ops with no research entry (structural placeholders used by search / pruning).
SYNTHETIC = [
    # NoOp: the branch (mixer or channel) is removed together with its pre-norm; residual passes through.
    {"name": "NoOp", "kind": "op", "family": "identity", "aliases": ["Identity", "Skip"], "tier": "P",
     "tier_reason": "synthetic: branch removed (identity residual)", "formulas_raw": {}, "hyperparams": {},
     "formulas": {"params": "0", "flops_decode": "0", "flops_prefill": "0", "cache_bytes": "0"},
     "formula_status": "core", "sources": [],
     "trainability": {"rule_family": None, "required_tricks": [], "hard_constraints": []}, "evidence": []},
]

DEFAULTS = dict(d=4096, V=151936, L=32, t=4096, T=4096, b=2, b_s=4, b_w=2, n_h=32, n_kv=8, g=4, d_h=128,
                d_v=128, f=14336, f_e=1408, f_s=1408, E=64, k=6, s=1, W=4096, C=64, d_c=512, d_r=64, d_cq=1536,
                d_n=128, n_k=16, n_v=32, d_k=128, d_v_lin=128, e=2, N=128, P=64, G=8, H=128, K=4, r=128,
                H_I=64, d_I=128, b_I=1, topk=2048, share_factor=2, l=1024,
                # extra symbols used by individual research entries
                c=512, n_win=128, d_g=1024, g_o=8, n_entries=1024, k_blk=16, B_blk=64, B=64, budget=2048, keep=2048,
                n_sel=16, l_sel=64, stride=16, m=4, f_active=8192, f_max=14336, k_real=6, k_avg=6, E_null=16,
                n_mtp=1, M=4, R=4, R_eff=2, d_rnn=4096, blocks=16, h_m=64, n_hc=4, R_q=6, R_k=2, R_v=2,
                f_adj=128, d_l=1024, n_g=8, k_h=8, s_h=2, d_head_v=128, K_tok=2048, r_c=4, d_mem=1024,
                r_gr=1, n_r=4, lora_ranks=64, d_m=1024, dt_rank=256, f_rect=8)

# references to "the base op" in research formulas -> GQA expressions (per formula key)
BASE_SUBS = {
    "params": {"base_attn": "(2*d*n_h*d_h + 2*d*n_kv*d_h)", "base_gqa": "(2*d*n_h*d_h + 2*d*n_kv*d_h)",
               "base_mha": "(4*d*n_h*d_h)", "base": "(2*d*n_h*d_h + 2*d*n_kv*d_h)",
               "base_mla": "(d*d_cq + d_cq*n_h*(d_n+d_r) + d*(d_c+d_r) + d_c*n_h*(d_n+d_v) + n_h*d_v*d)",
               "base_linear_attn": "(4*d*d)"},
    "flops_decode": {"proj_flops": "(4*d*n_h*d_h + 4*d*n_kv*d_h)", "proj": "(4*d*n_h*d_h + 4*d*n_kv*d_h)",
                     "base_proj": "(4*d*n_h*d_h + 4*d*n_kv*d_h)",
                     "base": "(4*d*n_h*d_h + 4*d*n_kv*d_h + 4*n_h*d_h*t)", "base_flops": "(2*7e9)"},
}

# ------------------------------------------------------------------------------------------------ helpers
_NUM = re.compile(r"([0-9]*\.?[0-9]+(?:e[+-]?[0-9]+)?)\s*([KMBT])?", re.I)
_SUF = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_scale(v):
    """'1.6T' / '~8e12 (MiniCPM4, N)' / 8e9 -> float or None."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) or None
    m = _NUM.search(str(v))
    if not m:
        return None
    x = float(m.group(1)) * _SUF.get((m.group(2) or "").upper(), 1.0)
    return x if x >= 1e6 else None


def verified(v):
    return v is True or str(v).strip().lower().startswith(("y", "true", "primary", "p"))


def salvage(raw, allowed, key=None):
    """Try to extract an evaluable expression from a prose-y formula string."""
    if raw is None:
        return None
    s = str(raw).split("#")[0].strip()
    s = re.sub(r"^(as \w+|\w+|core|Full):\s*", "", s)  # 'as MoE: ...', 'Frac: ...'
    for name, sub in BASE_SUBS.get(key, {}).items():
        s = re.sub(rf"\b{name}\b", sub, s)
    s = re.sub(r"^~", "", s)
    cands = [s] + [s[:m.start()].strip() for m in re.finditer(r"\s{2,}|\s\(|;|\||\[|,\s|\s~", s)]
    for c in cands:
        if not c:
            continue
        try:
            free = E.names(c)
        except E.FormulaError:
            continue
        if free <= allowed:
            return c
    return None


def rule_family(fam):
    for pre, rf in RULE_FAMILY:
        if fam.startswith(pre):
            return rf
    return None


def norm_hp(hp):
    if isinstance(hp, list):
        return {str(h): None for h in hp}
    if isinstance(hp, dict):
        return {str(k): v for k, v in hp.items()}
    return {}


def numeric(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    m = re.match(r"^\s*(-?[0-9]*\.?[0-9]+(?:e[+-]?[0-9]+)?)\b", str(v))
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------ build
def load_raw():
    out = []
    for f in SRC:
        d = yaml.safe_load(open(ROOT / f))
        for o in d.get("ops") or d.get("operators"):
            o = dict(o)
            o["_file"] = f
            out.append(o)
    return out


def build():
    raw = load_raw()
    rules = yaml.safe_load(open(ROOT / "docs/research/cn/trainability_rules.yaml"))["families"]
    ops: dict[str, dict] = {}
    for o in raw:
        name = MERGE.get(o["name"], o["name"])
        e = ops.setdefault(name, {"name": name, "family": o["family"], "aliases": [], "members": [],
                                  "hyperparams": {}, "sources": [], "evidence": [], "_raw": []})
        if o["name"] != name and o["name"] not in e["aliases"]:
            e["aliases"].append(o["name"])
        e["members"].append(o)
        for k, v in norm_hp(o.get("hyperparams")).items():
            if k not in e["hyperparams"] or e["hyperparams"][k] is None:
                e["hyperparams"][k] = v
        src = o.get("source") or o.get("source_papers") or []
        for s in ([src] if isinstance(src, str) else src):
            if s not in e["sources"]:
                e["sources"].append(s)
        ev = {k: o[k] for k in ("quality", "quality_evidence", "speed_evidence", "trainability_notes", "notes",
                                "batch1_3090ti", "oops_3090ti_notes", "max_scale_trained", "confidence",
                                "verified") if k in o}
        ev["from"] = f"{o['_file']}#{o['name']}"
        e["evidence"].append(ev)

    allowed_global = set(DEFAULTS) | {"params"}
    catalog = []
    for name, e in ops.items():
        members = e.pop("members")
        op = {"name": name, "kind": "recipe" if name in RECIPES else "op", "family": e["family"],
              "aliases": e["aliases"]}
        # ---- tier
        best = None
        for m in members:
            p, t = parse_scale((m.get("max_scale_trained") or {}).get("params")), \
                parse_scale((m.get("max_scale_trained") or {}).get("tokens"))
            if p and t and p >= 7e9 and t >= 1e12 and verified(m.get("verified", "Y")):
                best = "P"
        if name in EXCLUDED:
            op["tier"], op["tier_reason"] = "X", EXCLUDED[name]
        elif name in TIER:
            op["tier"], op["tier_reason"] = TIER[name], "PLAN v2 §2.1 explicit list"
        else:
            op["tier"] = best or "E"
            op["tier_reason"] = ("auto: verified, trained >= 7e9 params and >= 1e12 tokens" if best else
                                 "auto: no primary evidence of >= 7e9 params and >= 1e12 tokens")
        # ---- formulas
        raw_f = {}
        for m in members:
            for k_src, k_dst in (("params_formula", "params"), ("flops_per_token_formula", "flops_decode"),
                                 ("state_bytes_per_token_formula", "kv_bytes_per_token"),
                                 ("fixed_state_bytes_formula", "state_bytes")):
                if k_src in m and k_dst not in raw_f:
                    raw_f[k_dst] = str(m[k_src])
        op["formulas_raw"] = raw_f
        if name in CORE:
            c = CORE[name]
            op["hyperparams"] = {**{k: v for k, v in e["hyperparams"].items() if k not in c["hp"]}, **c["hp"]}
            f = {k: c[k] for k in ("let", "params", "active_params", "flops_decode", "flops_prefill",
                                   "cache_bytes", "cache_read", "cache_write") if k in c}
            op["formulas"], op["formula_status"] = f, "core"
        else:
            op["hyperparams"] = e["hyperparams"]
            allowed = (allowed_global - {"params"}) | {k for k, v in e["hyperparams"].items() if numeric(v) is not None}
            f = {}
            for k in ("params", "flops_decode"):
                s = salvage(raw_f.get(k), allowed | ({"params"} if "params" in f else set()), k)
                if s:
                    f[k] = s
            kv = salvage(raw_f.get("kv_bytes_per_token"), allowed)
            st = salvage(raw_f.get("state_bytes"), allowed)
            if kv is not None or st is not None:
                f["cache_bytes"] = f"({kv or 0})*t + ({st or 0})"
            op["formulas"] = f
            op["formula_status"] = "parsed" if {"params", "flops_decode"} <= set(f) else (
                "partial" if f else "text")
        # ---- sources / trainability
        op["sources"] = e["sources"]
        rf = rule_family(e["family"])
        if rf and rf in rules:
            r = rules[rf]
            op["trainability"] = {"rule_family": rf,
                                  "required_tricks": [t["name"] if isinstance(t, dict) else str(t)
                                                      for t in r.get("required_tricks") or []],
                                  "hard_constraints": r.get("hard_constraints") or []}
        else:
            op["trainability"] = {"rule_family": None, "required_tricks": [], "hard_constraints": []}
        op["evidence"] = e["evidence"]
        catalog.append(op)

    catalog.extend(copy.deepcopy(SYNTHETIC))

    # prefill formula for parsed ops: same as decode with t -> (T+1)/2 is done by the loader (subs t)
    for op in catalog:
        f = op["formulas"]
        if op["formula_status"] != "core" and "flops_decode" in f:
            f["flops_prefill"] = f["flops_decode"]  # evaluated with t := (T+1)/2 by the loader

    order = {"P": 0, "E": 1, "X": 2}
    catalog.sort(key=lambda o: (o["kind"] != "op", order[o["tier"]], o["family"], o["name"]))
    return {"version": 1, "generated_by": "scripts/build_catalog.py", "sources": SRC,
            "notes": "Formulas are python expressions, per layer, per token, forward; 1 MAC = 2 FLOPs. "
                     "Evaluate with oops.ir.catalog. formula_status: core (hand-checked, used by the lowering), "
                     "parsed (salvaged from the research YAML), partial, text (prose only, see formulas_raw).",
            "defaults": DEFAULTS, "ops": catalog}


def main():
    from collections import Counter
    cat = build()
    out = ROOT / "ir/catalog.yaml"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as fh:
        fh.write("# GENERATED by scripts/build_catalog.py -- edit the generator or the research YAMLs, not this file.\n")
        yaml.safe_dump(cat, fh, sort_keys=False, allow_unicode=True, width=120)
    print(Counter(o["kind"] for o in cat["ops"]), "by tier/kind:",
          dict(Counter((o["kind"], o["tier"]) for o in cat["ops"])), dict(Counter(o["tier"] for o in cat["ops"])),
          dict(Counter(o["formula_status"] for o in cat["ops"])))


if __name__ == "__main__":
    main()
