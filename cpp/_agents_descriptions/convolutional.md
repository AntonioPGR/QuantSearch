# `convolutional` / `convolutional_price` / `convolutional_volume` (PPO 2D-CNN)

## Overview
- **Classes**: `ConvolutionalAgent` (`matrix_count = 2`), `ConvolutionalPriceAgent` (`matrix_count = 1`), `ConvolutionalVolumeAgent` (`matrix_count = 1`) -> `PPOAgent` (`src/agents/ppo_matrix_agent.hpp/.cpp`)
- **Type**: Trainable PPO Actor-Critic (`TrainableAgent` interface)

## Architecture & Layers (`ActorCriticImpl`, `convolutional = true`)
- **Input**: `[batch, matrix_count, input_rows, stock_count]`
- **Convolutional Feature Extractor**:
  - `conv1`: `Conv2d(matrix_count, 16, kernel_size=3, padding=1)` -> `ReLU`
  - `conv2`: `Conv2d(16, 32, kernel_size=3, padding=1)` -> `ReLU`
  - `pool`: `AdaptiveAvgPool2d({1, 1})` -> `flatten(1)` (output shape `[batch, 32]`)
- **Shared Backbone**:
  - `Linear(32, 128)` -> `ReLU`
  - `Linear(128, 128)` -> `ReLU`
- **Actor Head**: `Linear(128, stock_count)` + learnable `log_std` (`[stock_count]`, init `-0.5`)
- **Critic Head**: `Linear(128, 1)`

## Empirical Performance (`2003-02-04` to `2026-04-22`)
- **`convolutional_volume`**: **Total Return**: `5018.31%` (Best) | **Sharpe**: `0.904` | **Sortino**: `1.210` | **Max Drawdown**: `-57.07%`
- **`convolutional`**: **Total Return**: `4591.33%` | **Sharpe**: `0.865` | **Sortino**: `1.343` | **Max Drawdown**: `-58.62%`
- **`convolutional_price`**: **Total Return**: `4292.49%` | **Sharpe**: `0.864` | **Sortino**: `1.186` | **Max Drawdown**: `-54.36%`
