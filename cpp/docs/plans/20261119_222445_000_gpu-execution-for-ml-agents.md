# Implementation Plan: GPU (CUDA) Execution for ML Models

- **Timestamp:** 20261119_222445_000
- **Objective:** Move `a2c_matrix`, `td3_matrix`, `ppo_attention`, and `online_linear` to `torch::kCUDA` when `torch::cuda::is_available()` is true, matching `ppo_matrix_agent.cpp`.

## Affected Files
- `src/agents/a2c_agent.cpp`
- `src/agents/td3_agent.cpp`
- `src/agents/ppo_attention_agent.cpp`
- `src/agents/online_linear_agent.cpp`

## Execution Steps
1. Add `torch::Device device{torch::cuda::is_available() ? torch::kCUDA : torch::kCPU};` to each agent's `Implementation`.
2. Call `->to(device)` on all `torch::nn::Module` instances and `.to(device)` on input/batch tensors.
3. Build with `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`.

## Results
- **Status:** Implemented GPU (`torch::kCUDA` when `torch::cuda::is_available()`) device selection and tensor/module placement in `a2c_agent.cpp`, `td3_agent.cpp`, `ppo_attention_agent.cpp`, and `online_linear_agent.cpp`.
