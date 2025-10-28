# Performance Report – Assignment 7

## Environment
- Python 3.9.13 on Windows 10  
- Available libraries: `pandas 2.0.3`, `numpy 1.23.5`, `psutil 5.9.0`, `matplotlib 3.7.2`  
- `polars` was not available in the environment; all polars benchmarks are noted as pending.

## Market Data Ingestion
| Backend | Time (s) | Memory (MB) | Notes |
|---------|---------:|------------:|-------|
| pandas  | 0.751 | 21.9 | Parsed `timestamp` as index and sorted by `symbol` / `timestamp` |
| polars  | — | — | Backend not installed – loader raises a helpful error |

## Rolling Analytics (20-period window)
| Backend | Execution Time (s) | Comment |
|---------|-------------------:|---------|
| pandas  | 0.296 | Adds `ma_20`, `std_20`, and `sharpe_20` per symbol |
| polars  | — | Pending until polars is installed |

## Parallel Execution (pandas backend)
| Executor | Time (s) | CPU Time (s) | Approx. CPU Utilization (%) | Memory Δ (MB) |
|----------|---------:|-------------:|----------------------------:|--------------:|
| ThreadPoolExecutor | 0.202 | 0.422 | 13.0 | +14.2 |
| ProcessPoolExecutor | 2.892 | 0.172 | 0.37 | +20.6 |

**Observations**
- Threads outperform processes on this primarily I/O-bound workload because pandas releases the GIL during rolling operations.
- Process-based execution carries noticeably higher start-up overhead on Windows; CPU utilization remains low due to the small workload per worker.

## Portfolio Aggregation
- Sequential total value: \$152,193.85  
- Parallel total value: \$152,193.85  
- Aggregate volatility: 0.000894 (both runs)  
- Max drawdown: -73.61% (both runs)
- Parallel implementation matches sequential output exactly while providing a clean pathway to scale across larger position universes.

## Visualizations
- `reports/duration_comparison.png`: Bar chart comparing execution time by stage.
- `reports/memory_comparison.png`: Memory deltas for threaded vs. process execution.

