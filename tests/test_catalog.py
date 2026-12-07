import math

import yaml

from oops.ir.catalog import CATALOG_PATH, load_catalog


def test_catalog_loads_and_size():
    cat = load_catalog()
    ops = [o for o in cat if o.kind == "op"]
    assert 100 <= len(ops) <= 125, len(ops)
    tiers = cat.by_tier()
    assert set(tiers) == {"P", "E", "X"}
    for o in cat:
        assert o.tier in "PEX" and o.tier_reason
        assert o.family and o.sources is not None


def test_plan_tier_p_ops_present():
    cat = load_catalog()
    for name in ["GatedGQA", "MLA", "SWA_LearnableSink", "GatedDeltaNet", "KDA", "Mamba2", "DSA", "InfLLMv2",
                 "MSA_MiniMax", "IndexCache_SharedDSAIndexer", "CrossLayerKVSharing", "SwiGLU", "SwiGLUClamp", "MoE",
                 "ZeroComputationExperts", "mHC", "NgramHashEmbedding", "KVShortConv_BaichuanM1", "MTP"]:
        assert cat[name].tier == "P", name


def test_aliases_resolve():
    cat = load_catalog()
    assert cat["GatedAttention_Qwen35"].name == "GatedGQA"
    assert cat["DeepSeekMoE"].name == "MoE"
    assert cat["GatedDeltaNet_Qwen"].name == "GatedDeltaNet"
    assert cat["InfLLMv2_DenseSparseSwitchable"].name == "InfLLMv2"


def test_excluded_have_reasons():
    cat = load_catalog()
    xs = [o for o in cat if o.tier == "X"]
    assert xs and all("training-free" in o.tier_reason or "excluded" in o.tier_reason for o in xs)


def test_all_machine_formulas_evaluate():
    cat = load_catalog()
    n = 0
    for op in cat:
        for k, v in op.evaluate().items():
            assert math.isfinite(v), (op.name, k)
            n += 1
        if op.formula_status == "core":
            assert all(v >= 0 for v in op.evaluate().values()), op.name
    assert n > 300


def test_core_formula_spot_values():
    cat = load_catalog()
    # Llama-3.2-1B attention: q 2048x2048, k/v 512x2048 each, o 2048x2048
    assert cat["GQA"].eval("params", d=2048, n_h=32, n_kv=8, d_h=64, qk_norm=0, gate=0) == 2 * 2048**2 + 2 * 512 * 2048
    # GQA decode: KV read grows linearly with t
    a = cat["GQA"].eval("cache_read", d=2048, n_kv=8, d_h=64, b=2, t=1000)
    assert a == 2 * 8 * 64 * 2 * 1000
    # SWA cache is bounded by the window
    assert cat["SlidingWindowAttention"].eval("cache_bytes", W=128, t=10**6) == \
        cat["SlidingWindowAttention"].eval("cache_bytes", W=128, t=128)
    # MoE active params << total
    moe = dict(d=2048, E=256, k=8, f_e=512, s=1, f_s=512, shared_gate=1)
    assert cat["MoE"].eval("active_params", **moe) < cat["MoE"].eval("params", **moe) / 10
    # InfLLM-v2 reads less KV than it stores beyond dense_len, same below
    hp = dict(d=4096, n_h=32, n_kv=2, d_h=128, b=2)
    assert cat["InfLLMv2"].eval("cache_read", t=4096, **hp) == cat["GQA"].eval("cache_read", t=4096, **hp)
    assert cat["InfLLMv2"].eval("cache_read", t=65536, **hp) < 0.2 * cat["GQA"].eval("cache_read", t=65536, **hp)


def test_catalog_file_is_current():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bc", CATALOG_PATH.parents[1] / "scripts/build_catalog.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    fresh = bc.build()
    on_disk = yaml.safe_load(open(CATALOG_PATH))
    assert [o["name"] for o in fresh["ops"]] == [o["name"] for o in on_disk["ops"]]
    assert [o["formulas"] for o in fresh["ops"]] == [o["formulas"] for o in on_disk["ops"]]


def test_noop_op():
    cat = load_catalog()
    for name in ("NoOp", "Identity", "Skip"):
        op = cat[name]
        assert op.name == "NoOp" and op.tier == "P" and op.family == "identity"
    ev = cat["NoOp"].evaluate(d=4096, t=8192, T=4096)
    assert ev["params"] == ev["flops_decode"] == ev["flops_prefill"] == ev["cache_bytes"] == 0
