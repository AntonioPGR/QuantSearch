# Implementation Plan: Detailed Agent & Baseline Descriptions in `_agents_descriptions/`

## Goal Description
Expand every `.md` file in `_agents_descriptions/` into a comprehensive technical specification covering:
1. **Architecture & Layers**: Exact neural network layers (Conv1D/Conv2D, Linear, activations, Actor-Critic heads) or deterministic mathematical formulas.
2. **Data Workflow**: Input tensor/matrix shapes (`OBS_LEN x stock_count`), normalization/preprocessing, action space (`softmax` portfolio weights), and reward function (`log2(next_money / previous_money)`).
3. **Training & Hyperparameters**: PPO clipping, GAE/discounting, optimizer, episodes per window, and walk-forward schedule.
4. **Empirical Performance & Failure Modes**: Observed metrics from `_results/20261103_130356_650.csv` and known strengths/weaknesses.

## Proposed Changes
### `_agents_descriptions/`
- Inspect `src/agents/ppo_matrix_agent.cpp` (`ActorCriticImpl`, `PPOConfig`, `forward()`) and `src/features/feature_extractor.cpp` to extract exact layer dimensions, channel counts, kernel sizes, and normalization logic.
- Rewrite:
  - `_agents_descriptions/same_percent.md`
  - `_agents_descriptions/best_performing.md`
  - `_agents_descriptions/inverse_volatility.md`
  - `_agents_descriptions/momentum_top_k.md`
  - `_agents_descriptions/price_matrix.md`
  - `_agents_descriptions/volume_matrix.md`
  - `_agents_descriptions/dual_matrix.md`
  - `_agents_descriptions/convolutional.md` (and split/cover `convolutional_price`, `convolutional_volume`)

## Verification Plan
- Verify all `.md` files in `_agents_descriptions/` accurately match the C++ implementation in `src/agents/ppo_matrix_agent.cpp`, `src/agents/baseline_agents.cpp`, and `src/features/feature_extractor.cpp`.

## Results
- **Status**: Successful.
- Updated all 8 files in `_agents_descriptions/` with exact LibTorch `ActorCriticImpl` layer dimensions, activation functions, data workflows, PPO training/walk-forward details, and empirical performance metrics.
