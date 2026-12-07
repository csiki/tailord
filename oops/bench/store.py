"""Append-only parquet measurement store + DuckDB query helper.

Layout: data/measurements/<bench>/<run_id>.parquet. Every row carries run_id, bench, timestamp
and the env fingerprint (flattened key columns + full JSON), so contaminated or stale data can
be pruned by query later.

    query("select bench, name, median_ms from m where not contaminated")
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "data" / "measurements"
ENV_COLS = ("driver", "torch", "triton", "gpu_name", "clock_mode")


def new_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def append(df: pd.DataFrame, bench: str, *, run_id: str | None = None, env: dict | None = None,
           root: Path | str = ROOT) -> Path:
    if env is None:
        from .harness import env_fingerprint
        env = env_fingerprint()
    import json

    df = df.copy()
    df.insert(0, "bench", bench)
    df.insert(0, "run_id", run_id or new_run_id())
    df["ts"] = pd.Timestamp.now(tz="UTC")
    for k in ENV_COLS:
        df[f"env_{k}"] = str(env.get(k, ""))
    df["env_json"] = json.dumps(env, sort_keys=True, default=str)
    path = Path(root) / bench / f"{df['run_id'].iat[0]}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # same run, same bench: append rows
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    df.to_parquet(path, index=False)
    return path


def query(sql: str, root: Path | str = ROOT) -> pd.DataFrame:
    """Run SQL against view `m` = all measurement parquet files under `root`."""
    con = duckdb.connect()
    glob = str(Path(root) / "**" / "*.parquet")
    con.execute(f"create view m as select * from read_parquet('{glob}', union_by_name=true)")
    return con.execute(sql).df()
