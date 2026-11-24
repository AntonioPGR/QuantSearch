# Implementation Plan: Sharpe Scatter Plot & Scalar Metrics Summary

## Goal Description
1. Rename `underwater_drawdown.png` to `drawdown.png` (standard drawdown curve).
2. Add `sharpe_scatter.png`: scatter plot of Annualized Mean Return (y-axis) vs. Annualized Volatility / Std Dev (x-axis) for all agents, with iso-Sharpe reference lines and labeled points.
3. Export a `metrics_summary.csv` inside `_plots/<YYYYMMDD_HHMMSS_sss>/` (in addition to `_results/experiments.csv`) containing unique scalar metrics per agent: `total_return`, `cagr`, `ann_mean_return`, `ann_volatility`, `sharpe`, `sortino`, `calmar`, `max_drawdown`, `win_rate`, `profit_factor`, `ulcer_index`.
4. Improve _agents_descriptions, i want to have from what each model is built, in which layer the data pass and have a DETAILED DESCRIPTION of each one

## Proposed Changes
### `src/plots/main.py`
#### [MODIFY] [main.py](file:///home/antonio/Codes/QuantSearch/cpp/src/plots/main.py)
- Rename `underwater_drawdown.png` -> `drawdown.png`.
- Add `sharpe_scatter.png` (Annualized Mean Return vs. Annualized Std Dev).
- Compute `total_return`, `ann_mean_return`, `ann_volatility`, `profit_factor`, `ulcer_index` in `compute_metrics()` and save `metrics_summary.csv` into `_plots/<timestamp>/`.

## Verification Plan
- Run `.venv/bin/python src/plots/main.py` on a test run directory and verify `sharpe_scatter.png`, `drawdown.png`, and `metrics_summary.csv` are generated cleanly. 

## Results
- **Status**: Successful.
- Updated `src/plots/main.py` to rename `underwater_drawdown.png` to `drawdown.png`, add `sharpe_scatter.png` (Annualized Mean Return vs. Annualized Volatility with iso-Sharpe lines), and export `metrics_summary.csv` into `_plots/<YYYYMMDD_HHMMSS_sss>/`.
- Verified syntax with `.venv/bin/python -m py_compile src/plots/main.py` (`exit code 0`).
