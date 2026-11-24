# Implementation Plan: Code/Leakage Audit, Standardized Results & Plots Pipeline, Agent Descriptions, and New Baselines/Approaches

## Goal Description
1. **Code & Data-Leakage Audit**: Audit `src/environment/`, `src/features/`, and `src/agents/` (using `quant-code-audit` and `ml-validation-pipeline` workflows) to ensure zero look-ahead bias, zero data leakage, and zero numerical/memory errors.
2. **Standardized `_results/<YYYYMMDD_HHMMSS_sss>/` Output**: Update `src/agents/experiment_runner.cpp` so each run creates `_results/<YYYYMMDD_HHMMSS_sss>/` and writes one `.csv` per agent/baseline with a uniform schema.
3. **Standardized `_plots/<YYYYMMDD_HHMMSS_sss>/` & Auto-Execution**:
   - Update `src/plots/main.py` to read all per-agent CSVs from `_results/<YYYYMMDD_HHMMSS_sss>/`, clean `_plots/<YYYYMMDD_HHMMSS_sss>/` before regenerating, remove duplicate/redundant plot files, and output standardized metric-named plots (`equity_curve.png`, `underwater_drawdown.png`, `rolling_sharpe.png`, `return_distribution.png`, `turnover_orders.png`).
   - Automatically invoke `.venv/bin/python src/plots/main.py <timestamp>` at the end of `./build/QuantSearch`.
4. **Agent & Baseline Documentation (`_agents_descriptions/`)**: Document every existing and new agent/baseline in `_agents_descriptions/<name>.md` (architecture, inputs/features, hyperparameters, strengths, weaknesses).
5. **Analysis, New Baselines & New Approaches**:
   - Analyze current approaches on the latest run, rank them, and explain why the top performer wins.
   - Propose and implement new baselines (e.g., Volatility-Parity / Inverse-Volatility, Cross-Sectional Momentum) and new ML/network-based approaches.

## Verification Plan
- Recompile with `cmake --build build -j` (zero warnings/errors).
- Run `./build/QuantSearch` and verify `_results/<YYYYMMDD_HHMMSS_sss>/*.csv` and `_plots/<YYYYMMDD_HHMMSS_sss>/*.png` are generated automatically.
- Verify `_results/experiments.csv` is updated.
