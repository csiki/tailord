import json
import math
from pathlib import Path

import pytest

from oops.ir.archspec import ArchSpec, compress_layout, expand_layout
from oops.ir.hf import from_hf_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "models/configs"
REPOS = ["Qwen_Qwen3.5-4B", "Qwen_Qwen3.5-9B", "Qwen_Qwen3.5-35B-A3B", "openbmb_MiniCPM4.1-8B", "Qwen_Qwen3-4B",
         "unsloth_Llama-3.2-1B"]


def _header_counts(repo):
    h = json.loads((CFG / "st_headers" / f"{repo}.json").read_text())
    text = sum(math.prod(v) for k, v in h.items() if not k.startswith(("model.visual", "mtp.")))
    mtp = sum(math.prod(v) for k, v in h.items() if k.startswith("mtp."))
    vis = sum(math.prod(v) for k, v in h.items() if k.startswith("model.visual"))
    return text, mtp, vis


@pytest.mark.parametrize("repo", REPOS)
def test_param_counts_match_checkpoint(repo):
    spec = from_hf_config(CFG / f"{repo}.config.json")
    pc = spec.param_counts()
    text, mtp, vis = _header_counts(repo)
    assert pc["total_no_mtp"] == text           # exact, tensor by tensor from the safetensors headers
    assert pc["mtp"] == mtp
    published = json.loads((CFG / "published_params.json").read_text())[repo]["safetensors_total"]
    assert abs((pc["total"] + vis) / published - 1) < 0.02


def test_moe_active_params():
    pc = from_hf_config(CFG / "Qwen_Qwen3.5-35B-A3B.config.json").param_counts()
    assert 3.0e9 < pc["active"] < 3.6e9          # "A3B" (incl. embeddings + lm_head)
    assert 34e9 < pc["total"] < 36e9


def test_layout_roundtrip():
    names = ["lin", "lin", "lin", "full"] * 8
    assert compress_layout(names) == "(lin lin lin full)*8"
    assert expand_layout("(lin lin lin full)*8") == names
    assert expand_layout("a*2 (b c)*2 d") == ["a", "a", "b", "c", "b", "c", "d"]
    assert expand_layout(compress_layout(["a", "b", "b", "c"])) == ["a", "b", "b", "c"]


@pytest.mark.parametrize("repo", REPOS)
def test_yaml_roundtrip(repo, tmp_path):
    s = from_hf_config(CFG / f"{repo}.config.json").with_precision("int4")
    p = tmp_path / "s.yaml"
    s.save(p)
    s2 = ArchSpec.load(p)
    assert s2.param_counts() == s.param_counts()
    assert s2.precision == s.precision
    assert [ly.mixer.op for ly in s2.layers] == [ly.mixer.op for ly in s.layers]


def test_reference_specs_exist_and_load():
    files = sorted((ROOT / "models/archspecs").glob("*.yaml"))
    names = {f.stem.split("@")[0] for f in files}
    assert {"Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-35B-A3B", "MiniCPM4.1-8B", "Qwen3-4B", "Llama-3.2-1B"} <= names
    for f in files:
        s = ArchSpec.load(f)
        assert s.precision.bits("attn") in (16, 8, 4)


def test_qwen35_structure():
    s = from_hf_config(CFG / "Qwen_Qwen3.5-9B.config.json")
    ops = [ly.mixer.op for ly in s.layers]
    assert ops.count("GatedDeltaNet") == 24 and ops.count("GatedGQA") == 8 and ops[-1] == "GatedGQA"
    assert s.mtp_heads == 1 and s.mtp_layer.mixer.op == "GatedGQA"


def _noop_qwen35():
    from oops.ir.archspec import OpSpec
    parent = from_hf_config(CFG / "Qwen_Qwen3.5-4B.config.json")
    s = from_hf_config(CFG / "Qwen_Qwen3.5-4B.config.json")
    s.layers[5].mixer = OpSpec("NoOp")
    s.layers[6].channel = OpSpec("NoOp")
    return parent, s


def test_noop_param_counts_match_checkpoint_minus_removed_tensors():
    _, s = _noop_qwen35()
    h = json.loads((CFG / "st_headers" / "Qwen_Qwen3.5-4B.json").read_text())
    pre = "model.language_model.layers."
    removed = (f"{pre}5.linear_attn.", f"{pre}5.input_layernorm.", f"{pre}6.mlp.", f"{pre}6.post_attention_layernorm.")
    text = sum(math.prod(v) for k, v in h.items()
               if not k.startswith(("model.visual", "mtp.") + removed))
    pc = s.param_counts()
    assert pc["total_no_mtp"] == text
    parent, _ = _noop_qwen35()
    pp = parent.param_counts()
    d = parent.d_model
    sp5, sp6 = parent.slot_params(parent.layers[5]), parent.slot_params(parent.layers[6])
    assert pc["total_no_mtp"] == pp["total_no_mtp"] - sp5["mixer"] - d - sp6["channel"] - d
    assert pc["mtp"] == pp["mtp"]
    assert s.slot_params(s.layers[5]) == {"mixer": 0, "channel": sp5["channel"], "norm": d}


def test_noop_yaml_roundtrip(tmp_path):
    _, s = _noop_qwen35()
    s.save(tmp_path / "s.yaml")
    s2 = ArchSpec.load(tmp_path / "s.yaml")
    assert s2.layers[5].mixer.op == "NoOp" and s2.layers[6].channel.op == "NoOp"
    assert s2.param_counts() == s.param_counts()


def test_noop_lowering_and_validation():
    from oops.ir.opgraph import Step, cache_bytes, lower, weight_bytes_by_class
    from oops.ir.validate import validate
    parent, s = _noop_qwen35()
    for st in (Step.decode(1, 4096), Step.prefill(512, 0), Step.verify(2, 4096), Step.draft(4096)):
        g = lower(s, st)
        names = {n.name for n in g.nodes}
        if st.kind != "draft":
            assert not any(n.startswith(("L5.norm1", "L5.in_proj", "L5.scan", "L5.out_proj")) for n in names)
            assert "L5.norm2" in names and "L5.gate_up" in names
            assert "L6.norm1" in names and "L6.scan" in names
            assert not any(n.startswith(("L6.norm2", "L6.gate_up", "L6.down")) for n in names)
            gp = lower(parent, st)
            assert g.total("w_bytes") < gp.total("w_bytes") and g.total("flops") < gp.total("flops")
    # resident weights (bf16 = 2 bytes/param) and cache match the param counts
    assert sum(weight_bytes_by_class(s).values()) == 2 * s.param_counts()["total"]
    assert sum(weight_bytes_by_class(parent).values()) == 2 * parent.param_counts()["total"]
    assert cache_bytes(s, 4096) < cache_bytes(parent, 4096)
    assert [v for v in validate(s) if v.severity == "error"] == []
    assert {v.rule for v in validate(s)} <= {v.rule for v in validate(parent)}


def test_mtp_depth_from_hf_config():
    from oops.ir.opgraph import Step, cache_bytes, lower, weight_bytes_by_class
    cfg = json.loads((CFG / "Qwen_Qwen3.5-4B.config.json").read_text())
    one = from_hf_config(cfg, name="one")
    cfg2 = json.loads(json.dumps(cfg))
    cfg2.get("text_config", cfg2)["mtp_num_hidden_layers"] = 2
    two = from_hf_config(cfg2, name="two")
    assert (one.mtp_heads, one.mtp_depth) == (1, 1)
    assert (two.mtp_heads, two.mtp_depth) == (1, 2)
    block = sum(one.slot_params(one.mtp_layer).values())
    assert two.param_counts()["mtp"] == one.param_counts()["mtp"] + block
    assert two.param_counts()["total_no_mtp"] == one.param_counts()["total_no_mtp"]
    assert sum(weight_bytes_by_class(two).values()) == 2 * two.param_counts()["total"]
    kv1 = cache_bytes(one, 4096) - cache_bytes(one, 4096, include_mtp=False)
    assert cache_bytes(two, 4096) - cache_bytes(two, 4096, include_mtp=False) == 2 * kv1
    d1, d2 = lower(one, Step.draft(4096)), lower(two, Step.draft(4096))
    assert sum(n.name.endswith(".attn") for n in d2.nodes) == 2 * sum(n.name.endswith(".attn") for n in d1.nodes)
    # yaml: mtp_depth persisted when != 1, defaults to 1
    assert "mtp_depth" not in one.to_dict() and two.to_dict()["mtp_depth"] == 2
    assert ArchSpec.from_dict(two.to_dict()).mtp_depth == 2 and ArchSpec.from_dict(one.to_dict()).mtp_depth == 1


@pytest.mark.parametrize("repo", REPOS + ["openbmb_MiniCPM4.1-8B-sparse"])
def test_numerics_meta(repo):
    s = from_hf_config(CFG / f"{repo}.config.json")
    assert s.meta["rope_theta"] > 0 and 0 < s.meta["norm_eps"] < 1e-3
    assert s.meta["norm_offset"] == (1.0 if s.meta["hf_model_type"].startswith("qwen3_5") else 0.0)
    for f in (ROOT / "models/archspecs").glob("*.yaml"):
        m = ArchSpec.load(f).meta
        assert {"rope_theta", "norm_eps", "norm_offset"} <= set(m), f
