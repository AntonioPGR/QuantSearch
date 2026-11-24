# `volume_matrix` (PPO MLP on Volume Matrix)

## Overview
- **Class**: `VolumeMatrixAgent` -> `PPOAgent` (`src/agents/ppo_matrix_agent.hpp/.cpp`)
- **Type**: Trainable PPO Actor-Critic (`TrainableAgent` interface)

## Architecture & Layers (`ActorCriticImpl`, `convolutional = false`)
- **Input**: `[batch, 1 * input_rows * stock_count]` (flattened `volume_matrix`)
- **Shared Backbone**:
  - `Linear(input_rows * stock_count, 256)` -> `ReLU`
  - `Linear(256, 128)` -> `ReLU`
- **Actor Head**: `Linear(128, stock_count)` + learnable `log_std` (`[stock_count]`, init `-0.5`)
- **Critic Head**: `Linear(128, 1)`

## Data & Training Workflow
1. `FeatureExtractor::extract()` extracts `volume_matrix` (`OBS_LEN x stock_count`) strictly from `[t - OBS_LEN + 1, t]`.
2. Trained with PPO on walk-forward windows using reward $\log_2(V_{t+1} / V_t)$, then evaluated out-of-sample.

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **Total Return**: `4849.80%` | **Sharpe**: `0.914` (Best) | **Sortino**: `1.237` | **Max Drawdown**: `-54.87%`
