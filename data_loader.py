from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, Optional

import pandas as pd

import polars as pl

@dataclass
class LoadResult:
    """Container for ingestion results and profiling metadata."""

    backend: str
    frame: Any
    duration: float
    memory_bytes: Optional[int]

    def to_summary(self) -> Dict[str, Any]:
        summary = asdict(self)
        summary.pop("frame")
        return summary


def _profile_load(func: Callable[[], Any], backend: str) -> LoadResult:
    """Profile the execution time and in-memory footprint of a loader."""

    start = time.perf_counter()
    frame = func()
    duration = time.perf_counter() - start

    memory_bytes: Optional[int] = None
    if backend == "pandas":
        memory_bytes = int(frame.memory_usage(index=True, deep=True).sum())
    elif backend == "polars" and hasattr(frame, "estimated_size"):
        memory_bytes = int(frame.estimated_size())

    return LoadResult(backend=backend, frame=frame, duration=duration, memory_bytes=memory_bytes)


def load_market_data_pandas(path: str) -> LoadResult:
    """Load market data via pandas with a timestamp index and profiling metadata."""

    def _loader() -> pd.DataFrame:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        df = df.sort_values(["symbol", "timestamp"])
        df = df.set_index("timestamp", drop=False)
        df.index.name = "timestamp"
        return df

    return _profile_load(_loader, backend="pandas")


def load_market_data_polars(path: str) -> LoadResult:
    """Load market data via polars mirroring the pandas ingestion pipeline."""

    def _loader() -> "pl.DataFrame":
        frame = pl.read_csv(path, try_parse_dates=True)
        if frame.schema.get("timestamp") != pl.Datetime:
            frame = frame.with_columns(
                pl.col("timestamp").str.strptime(pl.Datetime, strict=False, fmt="%Y-%m-%d %H:%M:%S")
            )
        frame = frame.sort(["symbol", "timestamp"])
        return frame

    return _profile_load(_loader, backend="polars")


def benchmark_ingestion(path: str) -> Dict[str, LoadResult]:
    """Run both loaders and return their profiling results keyed by backend."""

    results = {"pandas": load_market_data_pandas(path)}

    results["polars"] = load_market_data_polars(path)

    return results
