"""Harness correctness: stats, timing sanity, interleaving, CUDA-graph mode, parquet/DuckDB roundtrip."""
import numpy as np
import pytest
import torch

from oops.bench import store
from oops.bench.harness import env_fingerprint, measure, summarize

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_summarize_known_values():
    t = np.arange(1, 101, dtype=float)  # 1..100
    s = summarize(t)
    assert s["median_ms"] == pytest.approx(50.5)
    assert s["p10_ms"] == pytest.approx(np.percentile(t, 10))
    assert s["p90_ms"] == pytest.approx(np.percentile(t, 90))
    assert s["cv"] == pytest.approx(t.std(ddof=1) / t.mean())
    assert s["ci_lo_ms"] <= s["median_ms"] <= s["ci_hi_ms"]
    assert s["n"] == 100
    c = summarize(np.full(40, 2.0))
    assert c["cv"] == 0 and c["ci_lo_ms"] == c["ci_hi_ms"] == 2.0


def test_reps_minimum():
    with pytest.raises(ValueError):
        measure(lambda: None, reps=10, guard=False)


def _sleep(cycles):
    return lambda: torch.cuda._sleep(cycles)


def test_measure_scales_and_interleaves():
    rs = measure({"a": _sleep(200_000), "b": _sleep(400_000)}, reps=30, flush_l2=True, interleave=True)
    a, b = rs["a"], rs["b"]
    assert len(a.times_ms) == len(b.times_ms) == 30
    assert b.stats["median_ms"] / a.stats["median_ms"] == pytest.approx(2.0, rel=0.1)
    assert a.stats["p10_ms"] <= a.stats["median_ms"] <= a.stats["p90_ms"]
    assert a.telemetry["n_tel"] >= 1 and np.isfinite(a.sm_mhz).all()
    row = a.row()
    assert {"median_ms", "cv", "contaminated", "sm_mhz_med", "power_w_med", "times_ms"} <= set(row)


def test_cuda_graph_mode_matches_eager():
    eager = measure(_sleep(300_000), reps=30, flush_l2=False, guard=False)
    graph = measure(_sleep(300_000), reps=30, flush_l2=False, use_cuda_graph=True, inner=10, guard=False)
    assert graph.meta["inner"] == 10
    assert graph.stats["median_ms"] == pytest.approx(eager.stats["median_ms"], rel=0.1)


def test_env_fingerprint():
    env = env_fingerprint()
    for k in ("driver", "torch", "triton", "gpu_name", "device_name", "max_sm_mhz", "clock_mode"):
        assert k in env
    assert env["device_name"] == env["gpu_name"]  # CUDA device and NVML handle are the same GPU


def test_parquet_roundtrip(tmp_path):
    import pandas as pd

    r = measure(_sleep(100_000), reps=30, flush_l2=False, guard=False)
    df = pd.DataFrame([{"cfg": 1, **r.row()}])
    p = store.append(df, "unit", run_id="r1", root=tmp_path)
    store.append(df.assign(cfg=2), "unit", run_id="r1", root=tmp_path)  # same run: rows appended
    assert p.exists()
    q = store.query("select cfg, median_ms, times_ms, env_torch from m order by cfg", root=tmp_path)
    assert q.cfg.tolist() == [1, 2]
    assert q.median_ms.iloc[0] == pytest.approx(r.stats["median_ms"])
    assert list(q.times_ms.iloc[0]) == pytest.approx(r.times_ms.tolist())
    assert q.env_torch.iloc[0] == torch.__version__
