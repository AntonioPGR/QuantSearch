---
name: quant-code-audit
description: Audit C++20 or Python code in src/, review diffs, or check new features before running a backtest.
---

# Quant Code Audit

## Trigger
Reviewing diffs, auditing C++20 or Python code in `src/`, or checking new features before running a backtest.

## Workflow
1. **Trace Call Paths First**: Inspect `src/graphify-out/GRAPH_REPORT.md` (or query `src/graphify-out/graph.json` locally via `.venv/bin/graphify`) to trace affected modules and call paths without reading the entire codebase.
2. **Look-Ahead Bias Check**: Verify that no feature, normalization, or signal at timestamp `t` peeks at `t` close or `t+1` data.
3. **C++20 Hot-Loop & Numerical Audit**:
   - Check simulation hot loops for dynamic heap allocations, unnecessary copies, and cache misses.
   - Check for floating-point instability (`NaN`/`Inf` propagation, division by zero, unguarded `log`/`sqrt`).
4. **Build Verification**: Recompile using `cmake --build build -j` and confirm zero compiler warnings or errors.
5. **Structured Report**: Group all findings strictly by `[CRITICAL]`, `[PERFORMANCE]`, and `[CLEANUP]` with concrete, actionable fixes.
