import subprocess
import sys
from pathlib import Path

import pytest

from oops.ir.archspec import ArchSpec
from oops.ir.catalog import load_catalog
from oops.ir.opgraph import Step, lower, weight_bytes_by_class
from oops.perf.sol import decode_tok_s, load_hw, mtp_tau, report, step_time, timeline

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "models/archspecs"


def spec(name):
    return ArchSpec.load(SPECS / f"{name}.yaml")


def test_hw_constants():
    hw = load_hw()
    assert 900e9 < hw.bw_read < 1008e9
    assert 70e12 < hw.peaks["bf16_acc32"] < 90e12 and hw.peaks["fp16_acc16"] > 1.8 * hw.peaks["fp16_acc32"]
    fr = [hw.bw_frac(c) for c in (1, 2, 8, 16, 32, 84, 168, 1000)]
    assert fr == sorted(fr) and fr[-1] == 1.0 and fr[0] < 0.1 and fr[4] > 0.9


def test_llama_decode_matches_hand_roofline():
    s = spec("Llama-3.2-1B@bf16")
    hw = load_hw()
    ctx = 4096
    # tied: lm_head reads the whole table, embedding one row; KV: 16 layers * 2*8*64*2 B per token
    weights = s.param_counts()["total"] * 2
    kv = 16 * 2 * 8 * 64 * 2 * (ctx + 1)
    hand = hw.bw_read / (weights + kv)
    assert decode_tok_s(s, ctx) == pytest.approx(hand, rel=0.02)


def test_opgraph_bytes_and_flops_consistent_with_catalog():
    s = spec("Qwen3-4B@bf16")
    g = lower(s, Step.decode(1, 4096))
    w_all = sum(weight_bytes_by_class(s).values())
    assert g.total("w_bytes") == pytest.approx(w_all, rel=1e-3)     # tied: every weight streamed once
    cat = load_catalog()
    fl = sum(cat[ly.mixer.op].eval("flops_decode", **s.env(ly.mixer), t=4097) +
             cat[ly.channel.op].eval("flops_decode", **s.env(ly.channel)) for ly in s.layers) + 2 * s.vocab * s.d_model
    assert g.total("flops") == pytest.approx(fl, rel=0.01)
    assert g.edges and all(a < b for a, b in g.edges)


def test_moe_batch1_reads_k_of_E_experts():
    s = spec("Qwen3.5-35B-A3B@bf16")
    g = lower(s, Step.decode(1, 4096))
    exp = sum(n.w_bytes for n in g.nodes if n.tensor_class == "experts")
    assert exp == pytest.approx(weight_bytes_by_class(s)["experts"] * (40 / 41) * 8 / 256, rel=1e-6)
    g8 = lower(s, Step.decode(8, 4096))
    assert sum(n.w_bytes for n in g8.nodes if n.tensor_class == "experts") > 5 * exp


@pytest.mark.parametrize("name", ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3-4B", "Llama-3.2-1B", "MiniCPM4.1-8B"])
def test_quantization_and_context_monotone(name):
    t = [decode_tok_s(spec(f"{name}@{p}"), 4096) for p in ("bf16", "int8", "int4")]
    assert t[0] < t[1] < t[2]
    assert decode_tok_s(spec(f"{name}@int4"), 32768) < t[2]


def test_hybrid_and_sparse_degrade_less_with_context():
    def drop(n):
        s = spec(n)
        return decode_tok_s(s, 32768) / decode_tok_s(s, 4096)
    assert drop("Qwen3.5-4B@int4") > drop("Qwen3-4B@int4")
    assert drop("MiniCPM4.1-8B-sparse@int4") > drop("MiniCPM4.1-8B@int4")


def test_decode_is_bandwidth_bound_prefill_compute_bound():
    s = spec("Qwen3.5-4B@int4")
    hw = load_hw()
    assert step_time(lower(s, Step.decode(1, 4096)), hw).bound_share.get("dram", 0) > 0.95
    assert step_time(lower(s, Step.prefill(4096)), hw).bound_share.get("compute", 0) > 0.8


def test_mtp():
    assert mtp_tau(1, 0.85) == pytest.approx(1.85)
    assert mtp_tau(3, 1.0) == 4
    s = spec("Qwen3.5-4B@int4")
    base = decode_tok_s(s, 4096)
    assert base < decode_tok_s(s, 4096, mtp_k=1, mtp_accept=0.85) < 1.85 * base
    assert decode_tok_s(s, 4096, mtp_k=1, mtp_accept=0.0) < base   # useless drafts cost time


def test_report_and_timeline():
    s = spec("Qwen3.5-4B@int4")
    r = report(s, 4096)
    assert r["fits_24gb"] and 150 < r["decode_tok_s"] < 600
    tl = timeline(lower(s, Step.decode(1, 4096)))
    assert {"name", "flops", "w_bytes", "cache_read", "t_us", "bound"} <= set(tl.columns)
    assert set(tl["bound"]) <= {"dram", "l2", "compute"}
    assert tl["t_us"].sum() == pytest.approx(r["decode"].t_sol * 1e6)


@pytest.mark.parametrize("arg", ["models/archspecs/Qwen3.5-4B@int4.yaml", "models/configs/Qwen_Qwen3-4B.config.json"])
def test_cli(arg):
    out = subprocess.run([sys.executable, str(ROOT / "scripts/sol_report.py"), str(ROOT / arg), "--ctx", "4096"],
                         capture_output=True, text=True, check=True).stdout
    assert "tok/s (SOL)" in out and "VRAM" in out
