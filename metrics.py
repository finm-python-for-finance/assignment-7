from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import polars as pl

@dataclass
class RollingMetricsResult:
    backend: str
    data: Any
    duration: float

    def to_summary(self) -> Dict[str, Any]:
        return {"backend": self.backend, "duration": self.duration}


def _time_execution(func):
    start = time.perf_counter()
    data = func()
    duration = time.perf_counter() - start
    return data, duration


def _pandas_rolling_metrics(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    result = frame.copy()

    price_group = result.groupby("symbol")["price"]
    result[f"ma_{window}"] = price_group.transform(lambda s: s.rolling(window, min_periods=window).mean())
    result[f"std_{window}"] = price_group.transform(lambda s: s.rolling(window, min_periods=window).std())

    returns = price_group.pct_change()
    result["returns"] = returns

    returns_group = result.groupby("symbol")["returns"]
    rolling_mean_returns = returns_group.transform(lambda s: s.rolling(window, min_periods=window).mean())
    rolling_std_returns = returns_group.transform(lambda s: s.rolling(window, min_periods=window).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = rolling_mean_returns / rolling_std_returns.replace({0: np.nan})
    result[f"sharpe_{window}"] = sharpe

    return result.drop(columns=["returns"])


def compute_rolling_metrics_pandas(frame: pd.DataFrame, window: int = 20) -> RollingMetricsResult:
    """Compute rolling metrics using pandas grouped by symbol."""

    data, duration = _time_execution(lambda: _pandas_rolling_metrics(frame, window))
    return RollingMetricsResult(backend="pandas", data=data, duration=duration)


def compute_symbol_metrics_pandas(frame: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Compute rolling metrics for a single-symbol pandas frame."""

    if frame["symbol"].nunique() != 1:
        raise ValueError("compute_symbol_metrics_pandas expects a single-symbol DataFrame.")
    return _pandas_rolling_metrics(frame, window)


def _polars_rolling_metrics(frame: "pl.DataFrame", window: int) -> "pl.DataFrame":

    sorted_frame = frame.sort(["symbol", "timestamp"])

    price = pl.col("price")
    returns = price.pct_change().over("symbol")

    def _rolling(expr):
        return expr.rolling_mean(window_size=window, min_periods=window).over("symbol")

    def _rolling_std(expr):
        return expr.rolling_std(window_size=window, min_periods=window, ddof=1).over("symbol")

    result = sorted_frame.with_columns(
        [
            price.rolling_mean(window_size=window, min_periods=window).over("symbol").alias(f"ma_{window}"),
            price.rolling_std(window_size=window, min_periods=window, ddof=1).over("symbol").alias(f"std_{window}"),
            returns.alias("_returns"),
        ]
    )

    result = result.with_columns(
        [
            _rolling(pl.col("_returns")).alias("_mean_returns"),
            _rolling_std(pl.col("_returns")).alias("_std_returns"),
        ]
    )

    sharpe = pl.when(pl.col("_std_returns") == 0).then(None).otherwise(
        pl.col("_mean_returns") / pl.col("_std_returns")
    )

    result = result.with_columns(sharpe.alias(f"sharpe_{window}")).drop(["_returns", "_mean_returns", "_std_returns"])
    return result


def compute_rolling_metrics_polars(frame: "pl.DataFrame", window: int = 20) -> RollingMetricsResult:
    """Compute rolling metrics using polars grouped by symbol."""

    data, duration = _time_execution(lambda: _polars_rolling_metrics(frame, window))
    return RollingMetricsResult(backend="polars", data=data, duration=duration)


def compute_symbol_metrics_polars(frame: "pl.DataFrame", window: int = 20) -> "pl.DataFrame":
    """Compute rolling metrics for a single-symbol polars DataFrame."""

    if frame.select(pl.col("symbol").n_unique()).item() != 1:
        raise ValueError("compute_symbol_metrics_polars expects a single-symbol DataFrame.")
    return _polars_rolling_metrics(frame, window)
