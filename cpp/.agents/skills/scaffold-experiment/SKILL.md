---
name: scaffold-experiment
description: Create a new strategy module, signal generator, or complex-network feature in C++20.
---

# Scaffold Experiment

## Trigger
Creating a new strategy module, signal generator, or complex-network feature in C++20.

## Workflow
1. **Generate Boilerplate**: Create header and source files in `src/` matching existing project interfaces and style (`.clang-format`).
2. **Register in Build**: Register new source files in `CMakeLists.txt` and verify compilation with `cmake --build build -j`.
3. **Wire Timestamped Outputs**: Wire automatic timestamped output generation using `YYYYMMDD_HHMMSS_sss` into `_results/` and runtime logging into `_logs/`.
