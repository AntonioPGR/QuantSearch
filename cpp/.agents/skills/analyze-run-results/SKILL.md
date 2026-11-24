---
name: analyze-run-results
description: Evaluate a single execution output inside _results/<YYYYMMDD_HHMMSS_sss>/ with quantitative metrics, regime breakdowns, and diagnostic plots.
---

# Analyze Run Results

## Trigger
Evaluating a single execution output inside `_results/<YYYYMMDD_HHMMSS_sss>/`.

## Workflow
1. **Read-Only Input**: Read outputs strictly from `_results/<YYYYMMDD_HHMMSS_sss>/` as read-only inputs using `.venv/bin/python`.
2. **Core Quantitative Metrics**: Compute Sharpe, Sortino, Calmar, Max Drawdown, CAGR, Win Rate, Profit Factor, Turnover, and fee/slippage drag.
3. **Regime & Drawdown Breakdown**:
   - Break down performance across market regimes (bull, bear, sideways, high-volatility).
   - Isolate and summarize the worst drawdown periods.
4. **Standardized Diagnostic Charts & Metrics JSON**: Generate and save into `_plots/<YYYYMMDD_HHMMSS_sss>/` via `.venv/bin/python src/plots/main.py <timestamp>`:
   - Equity curve (`equity_curve.png` + `equity_curve_grid.png`)
   - Underwater drawdown (`drawdown.png` + `drawdown_grid.png`)
   - Rolling Sharpe (`rolling_sharpe.png` + `rolling_sharpe_grid.png`)
   - Return distribution (`return_distribution.png` + `return_distribution_grid.png`)
   - Risk-return Sharpe scatter (`sharpe_scatter.png` with color-coded iso-Sharpe lines)
   - Compact metrics (`metrics_summary.csv` and `analysis_metrics.json`)
5. **AI Qualitative Report**: Invoke the `evaluate-experiment` skill to write `_plots/<YYYYMMDD_HHMMSS_sss>/analysis.md` strictly from the compact metrics (never raw CSVs).
6. **Experiment Registry**: Automatically append or update the run's summary metrics row in `_results/experiments.csv` (`timestamp,git_commit,strategy_name,sharpe,sortino,calmar,cagr,max_drawdown,win_rate,turnover,notes`).
