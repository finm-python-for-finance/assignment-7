from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import pandas as pd

import matplotlib.pyplot as plt

from data_loader import LoadResult
from metrics import RollingMetricsResult
from parallel import ParallelResult


def build_performance_summary(
    ingestion: Dict[str, LoadResult],
    rolling: Iterable[RollingMetricsResult],
    parallel_runs: Iterable[ParallelResult],
) -> pd.DataFrame:
    rows = []

    for backend, result in ingestion.items():
        rows.append(
            {
                "stage": "ingestion",
                "backend": backend,
                "executor": "single",
                "duration": result.duration,
                "memory_bytes": result.memory_bytes,
                "cpu_time": None,
                "cpu_utilization": None,
            }
        )

    for rolling_result in rolling:
        rows.append(
            {
                "stage": "rolling_metrics",
                "backend": rolling_result.backend,
                "executor": "single",
                "duration": rolling_result.duration,
                "memory_bytes": None,
                "cpu_time": None,
                "cpu_utilization": None,
            }
        )

    for parallel_result in parallel_runs:
        rows.append(
            {
                "stage": f"parallel_{parallel_result.executor}",
                "backend": parallel_result.backend,
                "executor": parallel_result.executor,
                "duration": parallel_result.duration,
                "memory_bytes": parallel_result.memory_delta,
                "cpu_time": parallel_result.cpu_time,
                "cpu_utilization": parallel_result.cpu_utilization,
            }
        )

    summary = pd.DataFrame(rows)
    return summary.sort_values(["stage", "backend", "executor"]).reset_index(drop=True)


def _plot_bar(
    data: pd.DataFrame,
    value_column: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> Optional[Path]:
    if plt is None:  # pragma: no cover
        return None

    pivot = data.pivot_table(values=value_column, index="stage", columns="backend")
    pivot.plot(kind="bar")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Stage")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    return output_path


def create_visualizations(summary: pd.DataFrame, output_dir: str | Path) -> Dict[str, Optional[Path]]:
    output_dir = Path(output_dir)
    outputs: Dict[str, Optional[Path]] = {}

    if not summary.empty:
        duration_path = output_dir / "duration_comparison.png"
        outputs["duration"] = _plot_bar(summary, "duration", "Execution Time by Stage", "Seconds", duration_path)

        if "memory_bytes" in summary and summary["memory_bytes"].notna().any():
            memory_path = output_dir / "memory_comparison.png"
            outputs["memory"] = _plot_bar(
                summary.dropna(subset=["memory_bytes"]),
                "memory_bytes",
                "Memory Usage by Stage",
                "Bytes",
                memory_path,
            )

    return outputs
