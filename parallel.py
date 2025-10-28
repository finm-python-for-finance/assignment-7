"""Threading and multiprocessing helpers for rolling metric computation."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import polars as pl

import psutil

from metrics import compute_symbol_metrics_pandas, compute_symbol_metrics_polars


@dataclass
class ParallelResult:
    backend: str
    executor: str
    data: Any
    duration: float
    cpu_time: Optional[float]
    cpu_utilization: Optional[float]
    memory_delta: Optional[int]
    symbol_count: int

    def to_summary(self) -> dict:
        return {
            "backend": self.backend,
            "executor": self.executor,
            "duration": self.duration,
            "cpu_time": self.cpu_time,
            "cpu_utilization": self.cpu_utilization,
            "memory_delta": self.memory_delta,
            "symbol_count": self.symbol_count,
        }


def _profile_execution(
    executor_cls: Callable[..., ThreadPoolExecutor],
    tasks: Sequence[Any],
    worker: Callable[[Any], Any],
    combiner: Callable[[Sequence[Any]], Any],
    executor_label: str,
    backend: str,
    max_workers: Optional[int] = None,
) -> ParallelResult:
    proc = psutil.Process(os.getpid()) if psutil else None
    cpu_start = proc.cpu_times() if proc else None
    mem_start = proc.memory_info().rss if proc else None
    cpu_count = os.cpu_count() or 1

    start = time.perf_counter()
    with executor_cls(max_workers=max_workers) as executor:
        results = list(executor.map(worker, tasks))
    duration = time.perf_counter() - start

    cpu_time = None
    cpu_utilization = None
    memory_delta = None

    if proc and cpu_start:
        cpu_end = proc.cpu_times()
        cpu_time = (cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)
        if duration > 0:
            cpu_utilization = (cpu_time / duration) / cpu_count * 100

    if proc and mem_start is not None:
        mem_end = proc.memory_info().rss
        memory_delta = mem_end - mem_start

    combined = combiner(results)
    symbol_count = len(tasks)

    return ParallelResult(
        backend=backend,
        executor=executor_label,
        data=combined,
        duration=duration,
        cpu_time=cpu_time,
        cpu_utilization=cpu_utilization,
        memory_delta=memory_delta,
        symbol_count=symbol_count,
    )


def _prepare_pandas_tasks(frame: pd.DataFrame, window: int) -> List[Tuple[str, pd.DataFrame, int]]:
    return [(symbol, group.copy(), window) for symbol, group in frame.groupby("symbol", sort=False)]


def _pandas_worker(args: Tuple[str, pd.DataFrame, int]) -> pd.DataFrame:
    _, frame, window = args
    return compute_symbol_metrics_pandas(frame, window=window)


def _combine_pandas(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(frames)
    combined = combined.reset_index(drop=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return combined


def threaded_rolling_metrics_pandas(
    frame: pd.DataFrame, window: int = 20, max_workers: Optional[int] = None
) -> ParallelResult:
    tasks = _prepare_pandas_tasks(frame, window)
    return _profile_execution(
        ThreadPoolExecutor,
        tasks,
        _pandas_worker,
        _combine_pandas,
        executor_label="thread",
        backend="pandas",
        max_workers=max_workers,
    )


def multiprocessing_rolling_metrics_pandas(
    frame: pd.DataFrame, window: int = 20, max_workers: Optional[int] = None
) -> ParallelResult:
    tasks = _prepare_pandas_tasks(frame, window)
    return _profile_execution(
        ProcessPoolExecutor,
        tasks,
        _pandas_worker,
        _combine_pandas,
        executor_label="process",
        backend="pandas",
        max_workers=max_workers,
    )


def _prepare_polars_tasks(frame: "pl.DataFrame", window: int) -> List[Tuple[str, "pl.DataFrame", int]]:
    partitions = frame.partition_by("symbol", maintain_order=True)
    symbols = frame.select(pl.col("symbol").unique(maintain_order=True)).to_series().to_list()
    return [(symbol, part, window) for symbol, part in zip(symbols, partitions)]


def _polars_worker(args: Tuple[str, "pl.DataFrame", int]) -> "pl.DataFrame":
    _, frame, window = args
    return compute_symbol_metrics_polars(frame, window=window)


def _combine_polars(frames: Sequence["pl.DataFrame"]) -> "pl.DataFrame":
    if not frames:
        return pl.DataFrame()  # type: ignore[return-value]
    combined = pl.concat(frames).sort(["symbol", "timestamp"])
    return combined


def threaded_rolling_metrics_polars(
    frame: "pl.DataFrame", window: int = 20, max_workers: Optional[int] = None
) -> ParallelResult:

    tasks = _prepare_polars_tasks(frame, window)
    return _profile_execution(
        ThreadPoolExecutor,
        tasks,
        _polars_worker,
        _combine_polars,
        executor_label="thread",
        backend="polars",
        max_workers=max_workers,
    )


def multiprocessing_rolling_metrics_polars(
    frame: "pl.DataFrame", window: int = 20, max_workers: Optional[int] = None
) -> ParallelResult:

    tasks = _prepare_polars_tasks(frame, window)
    return _profile_execution(
        ProcessPoolExecutor,
        tasks,
        _polars_worker,
        _combine_polars,
        executor_label="process",
        backend="polars",
        max_workers=max_workers,
    )
