# `price_matrix` (PPO MLP on Price Matrix)

## Overview
- **Class**: `PriceMatrixAgent` -> `PPOAgent` (`src/agents/ppo_matrix_agent.hpp/.cpp`)
- **Type**: Trainable PPO Actor-Critic (`TrainableAgent` interface)

## Architecture & Layers (`ActorCriticImpl`, `convolutional = false`)
- **Input**: `[batch, 1 * input_rows * stock_count]` (flattened `price_matrix`)
- **Shared Backbone**:
  - `Linear(input_rows * stock_count, 256)` -> `ReLU`
  - `Linear(256, 128)` -> `ReLU`
- **Actor Head**: `Linear(128, stock_count)` (weights scaled by `0.01`, bias `0`) + learnable `log_std` (`[stock_count]`, init `-0.5`)
- **Critic Head**: `Linear(128, 1)` -> scalar state value $V(s_t)$

## Data & Training Workflow
1. `FeatureExtractor::extract()` extracts `price_matrix` (`OBS_LEN x stock_count`) strictly from `[t - OBS_LEN + 1, t]`.
2. `PPOAgent` trains on walk-forward windows `[window_start, training_end)` for `Config::EPISODES_PER_WINDOW` episodes using `PPOConfig` (`EPOCHS`, `MINIBATCH_SIZE`, `gamma`, `lambda`, `CLIP_RANGE`, `VALUE_COEF`, `ENTROPY_COEF`, `MAX_GRAD_NORM`) and reward $\log_2(V_{t+1} / V_t)$.
3. Evaluated out-of-sample on `[training_end, test_end)`.

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **Total Return**: `4197.66%` | **Sharpe**: `0.847` | **Sortino**: `1.160` | **Max Drawdown**: `-56.70%`
