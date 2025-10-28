import math

import pytest

from portfolio import compute_portfolio_parallel, compute_portfolio_sequential


def test_portfolio_parallel_matches_sequential(sample_portfolio, sample_market_data):
    sequential = compute_portfolio_sequential(sample_portfolio, sample_market_data, window=2)
    parallel = compute_portfolio_parallel(sample_portfolio, sample_market_data, window=2, max_workers=2)

    assert sequential["name"] == parallel["name"]
    assert pytest.approx(sequential["total_value"], rel=1e-9) == parallel["total_value"]

    if not math.isnan(sequential["aggregate_volatility"]):
        assert pytest.approx(sequential["aggregate_volatility"], rel=1e-9) == parallel["aggregate_volatility"]

    if not math.isnan(sequential["max_drawdown"]):
        assert pytest.approx(sequential["max_drawdown"], rel=1e-9) == parallel["max_drawdown"]

    assert len(sequential["positions"]) == len(parallel["positions"])
    assert len(sequential["sub_portfolios"]) == len(parallel["sub_portfolios"])


def test_missing_symbol_raises(sample_portfolio, sample_market_data):
    broken = {
        "name": "Missing Symbol Portfolio",
        "positions": [{"symbol": "UNKNOWN", "quantity": 1}],
        "sub_portfolios": [],
    }
    with pytest.raises(KeyError):
        compute_portfolio_sequential(broken, sample_market_data, window=2)
