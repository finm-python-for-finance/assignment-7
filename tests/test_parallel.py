import pandas as pd
import pytest

from metrics import compute_rolling_metrics_pandas, compute_rolling_metrics_polars
from parallel import (
    multiprocessing_rolling_metrics_pandas,
    multiprocessing_rolling_metrics_polars,
    threaded_rolling_metrics_pandas,
    threaded_rolling_metrics_polars,
)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    return df.reset_index(drop=True).sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def test_threading_matches_pandas(sample_market_data):
    window = 2
    sequential = _normalize(compute_rolling_metrics_pandas(sample_market_data, window=window).data)
    threaded = _normalize(threaded_rolling_metrics_pandas(sample_market_data, window=window, max_workers=2).data)
    pd.testing.assert_frame_equal(sequential, threaded)


def test_multiprocessing_matches_pandas(sample_market_data):
    window = 2
    sequential = _normalize(compute_rolling_metrics_pandas(sample_market_data, window=window).data)
    processed = _normalize(
        multiprocessing_rolling_metrics_pandas(sample_market_data, window=window, max_workers=2).data
    )
    pd.testing.assert_frame_equal(sequential, processed)


def test_threading_matches_polars(sample_market_data_polars):
    window = 2
    sequential = compute_rolling_metrics_polars(sample_market_data_polars, window=window).data.sort(
        ["symbol", "timestamp"]
    )
    threaded = threaded_rolling_metrics_polars(sample_market_data_polars, window=window, max_workers=2).data
    threaded = threaded.sort(["symbol", "timestamp"])
    assert sequential.frame_equal(threaded)


def test_multiprocessing_matches_polars(sample_market_data_polars):
    window = 2
    sequential = compute_rolling_metrics_polars(sample_market_data_polars, window=window).data.sort(
        ["symbol", "timestamp"]
    )
    processed = multiprocessing_rolling_metrics_polars(sample_market_data_polars, window=window, max_workers=2).data
    processed = processed.sort(["symbol", "timestamp"])
    assert sequential.frame_equal(processed)
