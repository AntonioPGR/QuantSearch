# `dual_matrix` (PPO MLP on Price + Volume Matrices)

## Overview
- **Class**: `DualMatrixAgent` -> `PPOAgent` (`src/agents/ppo_matrix_agent.hpp/.cpp`)
- **Type**: Trainable PPO Actor-Critic (`TrainableAgent` interface)

## Architecture & Layers (`ActorCriticImpl`, `convolutional = false`)
- **Input**: `[batch, 2 * input_rows * stock_count]` (concatenated & flattened `price_matrix` + `volume_matrix`)
- **Shared Backbone**:
  - `Linear(2 * input_rows * stock_count, 256)` -> `ReLU`
  - `Linear(256, 128)` -> `ReLU`
- **Actor Head**: `Linear(128, stock_count)` + learnable `log_std` (`[stock_count]`, init `-0.5`)
- **Critic Head**: `Linear(128, 1)`

## Data & Training Workflow
1. Combines `price_matrix` and `volume_matrix` (`matrix_count = 2`) from `FeatureExtractor::extract()`.
2. Trained with PPO on walk-forward windows using reward $\log_2(V_{t+1} / V_t)$, then evaluated out-of-sample.

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **Total Return**: `4664.60%` | **Sharpe**: `0.886` | **Sortino**: `1.357` (Best) | **Max Drawdown**: `-58.53%`
