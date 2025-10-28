import numpy as np
import pandas as pd
import pytest

from metrics import (
    compute_rolling_metrics_pandas,
    compute_rolling_metrics_polars,
)


def test_compute_rolling_metrics_pandas(sample_market_data):
    window = 2
    result = compute_rolling_metrics_pandas(sample_market_data, window=window).data

    aapl = result[result["symbol"] == "AAPL"].iloc[-1]

    expected_ma = sample_market_data[sample_market_data["symbol"] == "AAPL"]["price"].rolling(
        window, min_periods=window
    ).mean().iloc[-1]
    assert pytest.approx(aapl[f"ma_{window}"], rel=1e-6) == expected_ma

    expected_std = sample_market_data[sample_market_data["symbol"] == "AAPL"]["price"].rolling(
        window, min_periods=window
    ).std().iloc[-1]
    assert pytest.approx(aapl[f"std_{window}"], rel=1e-6) == expected_std

    prices = sample_market_data[sample_market_data["symbol"] == "AAPL"]["price"]
    returns = prices.pct_change()
    expected_sharpe = (
        returns.rolling(window, min_periods=window).mean().iloc[-1]
        / returns.rolling(window, min_periods=window).std().iloc[-1]
    )
    assert pytest.approx(aapl[f"sharpe_{window}"], rel=1e-6) == expected_sharpe


def test_compute_rolling_metrics_polars(sample_market_data_polars):
    window = 2
    result = compute_rolling_metrics_polars(sample_market_data_polars, window=window).data
    last = result.filter(result["symbol"] == "MSFT").tail(1).to_pandas()
    std_value = last[f"std_{window}"].iloc[0]
    assert not np.isnan(std_value)
