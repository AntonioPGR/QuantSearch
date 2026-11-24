---
name: cpp-benchmark-profiler
description: Diagnose slow simulation runs or high memory usage in ./build/QuantSearch.
---

# C++ Benchmark Profiler

## Trigger
Diagnosing slow simulation runs or high memory usage in `./build/QuantSearch`.

## Workflow
1. **Measure & Log**: Measure execution wall-time and throughput across dataset sizes and log benchmarks into `_logs/<YYYYMMDD_HHMMSS_sss>_bench.log`.
2. **Profile & Optimize**: Identify hot functions and propose memory-layout or SIMD optimizations (e.g., Struct-of-Arrays vs. Array-of-Structs).
3. **Numerical Equivalence**: Verify numerical equivalence before and after optimization, and recompile with `cmake --build build -j`.
