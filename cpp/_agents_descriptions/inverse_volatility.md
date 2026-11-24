# `inverse_volatility` (Risk-Parity Baseline)

## Overview
- **Class**: `InverseVolatilityAgent` (`src/agents/baseline_agents.hpp`, `src/agents/baseline_agents.cpp`)
- **Type**: Non-trainable deterministic baseline (`Agent` interface)

## Data Workflow
1. Reads `price_matrix` (`OBS_LEN x N`) from `AgentInput`.
2. For each stock $s$, computes daily simple returns $r_{t, s} = \frac{P_{t, s}}{P_{t-1, s}} - 1$ over $t \in [1, \text{OBS\_LEN}-1]$ and sample standard deviation $\sigma_s$.
3. Allocates $w_s \propto \frac{1}{\sigma_s}$ (with $\sigma_s \le 10^{-8}$ guarded), normalized so $\sum_s w_s = 1$.

## Characteristics
- **Strengths**: Down-weights high-volatility stocks, stabilizing portfolio drawdowns.
- **Weaknesses**: Backward-looking volatility estimate; ignores expected return differences.
