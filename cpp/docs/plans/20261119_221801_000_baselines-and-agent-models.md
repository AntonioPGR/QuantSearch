# Implementation Plan: Expanding Baselines and Trainable Agent Models

- **Timestamp:** 20261119_221801_000
- **Objective:** Analyze 5 quantitative baselines and 10 ML/RL agent approaches, and implement at least 2 new baselines and 4 new trainable agents in `QuantSearch` for side-by-side comparison.

## Affected Files
- `src/agents/baseline_agents.hpp`, `src/agents/baseline_agents.cpp`
- `src/agents/a2c_agent.hpp`, `src/agents/a2c_agent.cpp` (new)
- `src/agents/td3_agent.hpp`, `src/agents/td3_agent.cpp` (new)
- `src/agents/ppo_attention_agent.hpp`, `src/agents/ppo_attention_agent.cpp` (new)
- `src/agents/online_linear_agent.hpp`, `src/agents/online_linear_agent.cpp` (new)
- `src/agents/agent_factory.cpp`
- `src/config.hpp`
- `CMakeLists.txt` (if needed)

## Execution Steps
1. Implement `MeanReversionAgent` and `MinVarianceAgent` in `baseline_agents.hpp/.cpp`.
2. Implement `A2CMatrixAgent`, `TD3MatrixAgent`, `PPOAttentionAgent`, and `OnlineLinearAgent` in `src/agents/`.
3. Register all new agents in `agent_factory.cpp` and enable them in `config.hpp`.
4. Build with `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j` and run `./build/QuantSearch` to verify end-to-end execution.

## Results
- **Status:** Build succeeded (`[100%] Built target QuantSearch`, exit code 0).
- Implemented `mean_reversion` and `min_variance` in `baseline_agents.hpp/.cpp`.
- Implemented `a2c_matrix`, `td3_matrix`, `ppo_attention`, and `online_linear` in `src/agents/`.
- Registered all 6 new agents in `agent_factory.cpp`, enabled them in `config.hpp`, and added the `.cpp` files to `CMakeLists.txt`.
