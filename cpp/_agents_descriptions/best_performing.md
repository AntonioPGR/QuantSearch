# `best_performing` (Single-Winner Momentum Baseline)

## Overview
- **Class**: `BestPerformingAgent` (`src/agents/baseline_agents.hpp`, `src/agents/baseline_agents.cpp`)
- **Type**: Non-trainable deterministic baseline (`Agent` interface)

## Data Workflow
1. Reads `price_matrix` (`OBS_LEN x N`) from `AgentInput`.
2. Computes cumulative return over the observation window for each stock $s$: $R_s = \frac{P_{\text{end}, s}}{P_{\text{start}, s}} - 1$.
3. Selects $s^* = \arg\max_s R_s$ and allocates $w_{s^*} = 1.0$, $w_{j \neq s^*} = 0.0$.

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **Total Return**: `2484.37%` | **Sharpe**: `0.550` | **Sortino**: `0.807` | **Max Drawdown**: `-72.05%`
- **Strengths**: Captures strong single-stock trends.
- **Weaknesses**: Extreme concentration risk and whipsaw losses.
