import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl


@pytest.fixture
def sample_market_data() -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01 09:30", periods=6, freq="min")
    symbols = ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"]
    prices = [100.0, 101.0, 102.0, 200.0, 201.0, 202.5]
    frame = pd.DataFrame({"timestamp": timestamps, "symbol": symbols, "price": prices})
    frame = frame.set_index("timestamp", drop=False)
    return frame


@pytest.fixture
def sample_market_data_polars(sample_market_data):
    if pl is None:
        pytest.skip("polars not installed")
    return pl.from_pandas(sample_market_data.reset_index(drop=True))


@pytest.fixture
def sample_portfolio() -> dict:
    return {
        "name": "Test Portfolio",
        "positions": [
            {"symbol": "AAPL", "quantity": 10},
        ],
        "sub_portfolios": [
            {
                "name": "Tech Sleeve",
                "positions": [{"symbol": "MSFT", "quantity": 5}],
                "sub_portfolios": [],
            }
        ],
    }
