from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from data_loader import LoadResult, benchmark_ingestion
from metrics import (
    RollingMetricsResult,
    compute_rolling_metrics_pandas,
    compute_rolling_metrics_polars,
)
from parallel import (
    ParallelResult,
    multiprocessing_rolling_metrics_pandas,
    multiprocessing_rolling_metrics_polars,
    threaded_rolling_metrics_pandas,
    threaded_rolling_metrics_polars,
)
from portfolio import compute_portfolio_parallel, compute_portfolio_sequential, load_portfolio_structure
from reporting import build_performance_summary, create_visualizations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel analytics for financial time-series.")
    parser.add_argument("--data", type=str, default="market_data-1.csv", help="Path to market data CSV file.")
    parser.add_argument(
        "--portfolio",
        type=str,
        default="portfolio_structure-1.json",
        help="Path to portfolio structure JSON file.",
    )
    parser.add_argument("--window", type=int, default=20, help="Rolling window size.")
    parser.add_argument(
        "--report-dir",
        type=str,
        default="reports",
        help="Directory where visualizations will be written.",
    )
    return parser.parse_args()


def _compute_rolling_metrics(
    ingestion_results: Dict[str, LoadResult],
    window: int,
) -> List[RollingMetricsResult]:
    results: List[RollingMetricsResult] = []
    pandas_frame = ingestion_results["pandas"].frame
    results.append(compute_rolling_metrics_pandas(pandas_frame, window=window))

    polars_result = ingestion_results.get("polars")
    if polars_result is not None:
        try:
            results.append(compute_rolling_metrics_polars(polars_result.frame, window=window))
        except ImportError:
            pass

    return results


def _compute_parallel_runs(
    ingestion_results: Dict[str, LoadResult],
    window: int,
) -> List[ParallelResult]:
    runs: List[ParallelResult] = []

    pandas_frame: pd.DataFrame = ingestion_results["pandas"].frame
    runs.append(threaded_rolling_metrics_pandas(pandas_frame, window=window))
    runs.append(multiprocessing_rolling_metrics_pandas(pandas_frame, window=window))

    polars_result = ingestion_results.get("polars")
    if polars_result is not None:
        try:
            runs.append(threaded_rolling_metrics_polars(polars_result.frame, window=window))
            runs.append(multiprocessing_rolling_metrics_polars(polars_result.frame, window=window))
        except ImportError:
            pass

    return runs


def main() -> None:
    args = parse_args()

    ingestion_results = benchmark_ingestion(args.data)

    rolling_results = _compute_rolling_metrics(ingestion_results, window=args.window)
    parallel_results = _compute_parallel_runs(ingestion_results, window=args.window)

    portfolio_structure = load_portfolio_structure(args.portfolio)
    pandas_frame: pd.DataFrame = ingestion_results["pandas"].frame
    portfolio_sequential = compute_portfolio_sequential(portfolio_structure, pandas_frame, window=args.window)
    portfolio_parallel = compute_portfolio_parallel(portfolio_structure, pandas_frame, window=args.window)

    performance_summary = build_performance_summary(ingestion_results, rolling_results, parallel_results)
    visualization_paths = create_visualizations(performance_summary, args.report_dir)

    output = {
        "performance_summary": performance_summary.to_dict(orient="records"),
        "portfolio_sequential": portfolio_sequential,
        "portfolio_parallel": portfolio_parallel,
        "charts": {k: str(v) if v else None for k, v in visualization_paths.items()},
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
