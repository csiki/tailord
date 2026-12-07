import copy
from pathlib import Path

from oops.ir.archspec import ArchSpec, LayerSlot, OpSpec
from oops.ir.validate import validate

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "models/archspecs"


def rules(spec, sev="error"):
    return {v.rule for v in validate(spec) if v.severity == sev}


def base():
    return ArchSpec.load(SPECS / "Qwen3.5-4B@int4.yaml")


def test_reference_qwen35_is_clean():
    assert validate(base()) == []


def test_track_a_parent_without_gate_only_warns():
    s = ArchSpec.load(SPECS / "Llama-3.2-1B@int4.yaml")
    assert rules(s) == set()
    assert {"qk_norm", "output_gate"} <= rules(s, "warn")
    s.track = "B"
    assert {"qk_norm", "output_gate"} <= rules(s)


def test_hybrid_ratio_and_last_layer():
    s = base()
    s.track = "B"
    lin = copy.deepcopy(s.layers[0])
    s.layers = [copy.deepcopy(lin) for _ in range(7)] + [copy.deepcopy(s.layers[3])]   # 7:1
    assert "hybrid_ratio" in rules(s)
    s.layers = s.layers[::-1]                                                          # global first, linear last
    assert "last_layer_global" in rules(s)
    s.layers = [copy.deepcopy(lin) for _ in range(8)]                                 # pure linear
    assert "global_attention" in rules(s)


def test_state_precision_and_floors():
    s = base()
    s.precision.state = 16
    assert "state_fp32" in rules(s)
    s = base()
    s.precision.weights["router"] = 8
    s.precision.weights["lm_head"] = 8
    s.precision.weights["embed"] = 8
    r = rules(s)
    assert "precision_floor" in r
    s = base()
    s.precision.weights["embed"] = 8          # tied model: embed and lm_head are one tensor
    assert "precision_tied" in rules(s)
    s = base()
    s.precision.weights["ffn"] = 2
    assert "lowbit" in rules(s)
    s.precision.weights["ffn"] = 3
    assert "lowbit" in rules(s)
    s.meta["qat_ladder_3bit_ok"] = True
    assert "lowbit" not in rules(s)


def test_tiers_by_track():
    s = base()
    s.layers[0].mixer = OpSpec("MoBA", {})                 # tier E
    assert "tier" in rules(s)
    s.track, s.experimental = "B", True
    assert "tier" not in rules(s) and "tier" in rules(s, "warn")
    s.layers[0].mixer = OpSpec("Twilight_TopP_Budget", {})  # tier X
    assert "tier" in rules(s)
    s.layers[0].mixer = OpSpec("NoSuchOp", {})
    assert "unknown_op" in rules(s)


def test_vram_fit():
    assert "vram" in rules(ArchSpec.load(SPECS / "Qwen3.5-35B-A3B@bf16.yaml"))
    assert "vram" not in rules(ArchSpec.load(SPECS / "Qwen3.5-35B-A3B@int4.yaml"))
    s = ArchSpec.load(SPECS / "Qwen3-4B@bf16.yaml")
    s.max_context = 10**6                                   # 1M tokens of GQA KV cannot fit
    assert "vram" in rules(s)


def test_noop_branches_validate():
    s = base()
    s.layers[5].mixer = OpSpec("NoOp")
    s.layers[6].channel = OpSpec("Identity")
    assert validate(s) == []
    # a NoOp mixer is neither linear nor global; a trailing NoOp layer does not trip last_layer_global
    s.layers.append(LayerSlot(OpSpec("Skip"), copy.deepcopy(s.layers[-1].channel)))
    assert validate(s) == []
    s.layers[-2].mixer = OpSpec("NoOp")   # now the last layer with a mixer is GatedDeltaNet
    assert "last_layer_global" in rules(s, "warn")
    s2 = base()
    for i in range(s2.n_layers):
        if s2.layers[i].mixer.op != "GatedGQA":
            s2.layers[i].mixer = OpSpec("NoOp")
    assert "hybrid_ratio" not in rules(s2, "warn")
    s3 = base()
    for ly in s3.layers:
        if ly.mixer.op == "GatedGQA":
            ly.mixer = OpSpec("NoOp")
    assert "global_attention" in rules(s3)
