# `momentum_top_k` (Cross-Sectional Momentum Top-K Baseline)

## Overview
- **Class**: `MomentumTopKAgent` (`src/agents/baseline_agents.hpp`, `src/agents/baseline_agents.cpp`)
- **Type**: Non-trainable deterministic baseline (`Agent` interface, default `top_k = 3`)

## Data Workflow
1. Reads `price_matrix` (`OBS_LEN x N`) from `AgentInput`.
2. Computes cumulative return $R_s = \frac{P_{\text{end}, s}}{P_{\text{start}, s}} - 1$ for each stock $s$.
3. Uses `std::partial_sort` to select the top $K$ stocks and allocates $w_s = \frac{1}{K}$ equally among them.

## Characteristics
- **Strengths**: Captures cross-sectional momentum while avoiding `best_performing`'s single-stock concentration blowup.
- **Weaknesses**: Vulnerable to sharp momentum reversals.
