from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_WINDOW = 20


def load_portfolio_structure(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_price_lookup(frame: pd.DataFrame) -> Dict[str, List[float]]:
    lookup: Dict[str, List[float]] = {}
    for symbol, group in frame.groupby("symbol"):
        sorted_group = group.sort_index()
        lookup[symbol] = sorted_group["price"].astype(float).tolist()
    return lookup


def _compute_drawdown(prices: np.ndarray) -> float:
    if prices.size == 0:
        return float("nan")
    running_max = np.maximum.accumulate(prices)
    drawdown = prices / running_max - 1.0
    return float(np.min(drawdown))


def _compute_volatility(prices: np.ndarray, window: int) -> float:
    if prices.size == 0:
        return float("nan")
    series = pd.Series(prices)
    returns = series.pct_change()
    rolling = returns.rolling(window, min_periods=window).std()
    if rolling.dropna().empty:
        return float("nan")
    return float(rolling.iloc[-1])


def _position_metrics(symbol: str, quantity: float, prices: List[float], window: int) -> Dict[str, Any]:
    price_array = np.asarray(prices, dtype=float)
    if price_array.size == 0:
        latest_price = float("nan")
    else:
        latest_price = float(price_array[-1])
    value = float(quantity) * latest_price if not math.isnan(latest_price) else float("nan")
    volatility = _compute_volatility(price_array, window)
    drawdown = _compute_drawdown(price_array)
    return {
        "symbol": symbol,
        "quantity": quantity,
        "value": value,
        "volatility": volatility,
        "drawdown": drawdown,
    }


def compute_position_metrics(
    position: Dict[str, Any], price_lookup: Dict[str, List[float]], window: int = DEFAULT_WINDOW
) -> Dict[str, Any]:
    symbol = position["symbol"]
    quantity = float(position.get("quantity", 0.0))
    prices = price_lookup.get(symbol)
    if prices is None:
        raise KeyError(f"Price data for symbol '{symbol}' is not available.")
    return _position_metrics(symbol, quantity, prices, window)


def _collect_positions(node: Dict[str, Any], prefix: str = "root") -> Iterable[Tuple[str, Dict[str, Any]]]:
    for idx, position in enumerate(node.get("positions", [])):
        path = f"{prefix}/positions/{idx}"
        yield path, position
    for idx, sub in enumerate(node.get("sub_portfolios", [])):
        sub_prefix = f"{prefix}/sub_portfolios/{idx}"
        yield from _collect_positions(sub, prefix=sub_prefix)


def _aggregate_node(
    name: str,
    positions: List[Dict[str, Any]],
    sub_portfolios: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total_value = sum(pos.get("value", 0.0) for pos in positions) + sum(
        sub.get("total_value", 0.0) for sub in sub_portfolios
    )

    weighted_entries: List[Tuple[float, float]] = []
    for pos in positions:
        val = pos.get("value")
        vol = pos.get("volatility")
        if val is None or vol is None:
            continue
        if math.isnan(val) or math.isnan(vol):
            continue
        weighted_entries.append((val, vol))
    for sub in sub_portfolios:
        val = sub.get("total_value")
        vol = sub.get("aggregate_volatility")
        if val is None or vol is None:
            continue
        if math.isnan(val) or math.isnan(vol):
            continue
        weighted_entries.append((val, vol))

    if weighted_entries and total_value != 0:
        numerator = sum(val * vol for val, vol in weighted_entries)
        aggregate_volatility = numerator / total_value
    else:
        aggregate_volatility = float("nan")

    drawdown_candidates: List[float] = []
    for pos in positions:
        dd = pos.get("drawdown")
        if dd is not None and not math.isnan(dd):
            drawdown_candidates.append(dd)
    for sub in sub_portfolios:
        dd = sub.get("max_drawdown")
        if dd is not None and not math.isnan(dd):
            drawdown_candidates.append(dd)
    max_drawdown = min(drawdown_candidates) if drawdown_candidates else float("nan")

    return {
        "name": name,
        "total_value": total_value,
        "aggregate_volatility": aggregate_volatility,
        "max_drawdown": max_drawdown,
        "positions": positions,
        "sub_portfolios": sub_portfolios,
    }


def _reconstruct_portfolio(
    node: Dict[str, Any],
    metrics_map: Dict[str, Dict[str, Any]],
    prefix: str = "root",
) -> Dict[str, Any]:
    node_name = node.get("name", "Portfolio")
    computed_positions: List[Dict[str, Any]] = []

    for idx, position in enumerate(node.get("positions", [])):
        path = f"{prefix}/positions/{idx}"
        computed_positions.append(metrics_map[path])

    computed_subs: List[Dict[str, Any]] = []
    for idx, sub in enumerate(node.get("sub_portfolios", [])):
        sub_prefix = f"{prefix}/sub_portfolios/{idx}"
        computed_subs.append(_reconstruct_portfolio(sub, metrics_map, prefix=sub_prefix))

    return _aggregate_node(node_name, computed_positions, computed_subs)


def compute_portfolio_sequential(
    portfolio: Dict[str, Any],
    market_data: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
) -> Dict[str, Any]:
    price_lookup = _build_price_lookup(market_data)
    metrics_map: Dict[str, Dict[str, Any]] = {}
    for path, position in _collect_positions(portfolio):
        metrics_map[path] = compute_position_metrics(position, price_lookup, window=window)
    return _reconstruct_portfolio(portfolio, metrics_map)


def _position_task(args: Tuple[str, str, float, List[float], int]) -> Tuple[str, Dict[str, Any]]:
    path, symbol, quantity, prices, window = args
    metrics = _position_metrics(symbol, quantity, prices, window)
    return path, metrics


def compute_portfolio_parallel(
    portfolio: Dict[str, Any],
    market_data: pd.DataFrame,
    window: int = DEFAULT_WINDOW,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    price_lookup = _build_price_lookup(market_data)
    tasks = []
    for path, position in _collect_positions(portfolio):
        symbol = position["symbol"]
        quantity = float(position.get("quantity", 0.0))
        prices = price_lookup.get(symbol)
        if prices is None:
            raise KeyError(f"Price data for symbol '{symbol}' is not available.")
        tasks.append((path, symbol, quantity, prices, window))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_position_task, tasks))

    metrics_map = dict(results)
    return _reconstruct_portfolio(portfolio, metrics_map)
