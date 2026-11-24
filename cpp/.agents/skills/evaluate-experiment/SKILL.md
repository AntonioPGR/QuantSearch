---
name: evaluate-experiment
description: Generate a rigorous qualitative and quantitative AI analysis report (_plots/<timestamp>/analysis.md) from aggregated run metrics without ever reading raw CSV files.
---

# Evaluate Experiment (AI Run Analyst)

## Trigger
Evaluating a simulation run `<YYYYMMDD_HHMMSS_sss>` to produce a structured comparison of strategy quality, strengths, weaknesses, best/worst rankings, and anomaly diagnostics.

## Strict Context Rules (MANDATORY)
- **NEVER read raw CSV files** in `_results/<timestamp>/*.csv` or `_data/*.csv`.
- Use **only** compact aggregated artifacts:
  1. `_plots/<timestamp>/metrics_summary.csv`
  2. `_plots/<timestamp>/analysis_metrics.json`
  3. `_agents_descriptions/*.md` (optional architectural context)
- If `_plots/<timestamp>/analysis_metrics.json` does not exist yet, generate it first via:
  `.venv/bin/python src/plots/main.py <timestamp>`

## Workflow
1. **Verify Compact Inputs**: Confirm `_plots/<timestamp>/metrics_summary.csv` and `_plots/<timestamp>/analysis_metrics.json` exist (run `src/plots/main.py <timestamp>` if missing).
2. **Read Aggregated Data Only**: Load `metrics_summary.csv` and `analysis_metrics.json` (plus relevant `_agents_descriptions/*.md`).
3. **Diagnostic Checks**:
   - **Rankings**: Rank all strategies by Sharpe, Sortino, Calmar, Total Return/CAGR, Max Drawdown, and Annualized Turnover.
   - **Concentration / Collapse Detection**: Flag any agent with `avg_hhi > 0.5` or `dominant_stock_pct > 0.8` (single-asset collapse).
   - **Clustering / Compression Detection**: Flag if unrelated agents show return correlations > 0.98 or suspiciously identical volatility/drawdown (indicating simulator clamping or feature bugs).
   - **Regime Sensitivity**: Compare performance across `bull`, `bear`, `sideways`, and `high_vol` regimes.
   - **Training Convergence**: Inspect `training_convergence` losses for trainable ML/RL agents.
4. **Write Report**: Save a comprehensive Markdown report to `_plots/<timestamp>/analysis.md` with:
   - Executive Summary & Run Metadata (`date_range`, `trading_days`, `agent_count`)
   - Full Ranked Metrics Table
   - **Best Approaches**, **Worst Approaches**, and **Most Risk-Efficient**
   - **Anomalies & Technical Red Flags** (if detected)
   - **Per-Approach Breakdown**: Quality verdict, Strengths, Weaknesses, Portfolio Behavior (turnover, HHI, dominant asset), and Regime Profile
   - **Actionable Next Steps** for research/code improvements.
