# `same_percent` (Equal-Weight Baseline)

## Overview
- **Class**: `SamePercentAgent` (`src/agents/baseline_agents.hpp`, `src/agents/baseline_agents.cpp`)
- **Type**: Non-trainable deterministic baseline (`Agent` interface)

## Data Workflow
1. Receives `AgentInput` at step `t` (no feature lookup required).
2. Outputs uniform weights: $w_i = \frac{1}{N}$ for all $i \in \{1, \dots, N\}$ stocks.
3. `applyPortfolioAction()` invests at `currentPrices()` (`t`) and realizes return at `nextPrices()` (`t+1`).

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **Total Return**: `4378.43%` | **Sharpe**: `0.877` | **Sortino**: `1.193` | **Max Drawdown**: `-55.58%`
- **Strengths**: Zero estimation error, natural diversification, strong benchmark.
- **Weaknesses**: Ignores volatility clustering and cross-sectional momentum.
