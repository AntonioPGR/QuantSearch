---
name: strategy-sanity-check
description: Validate a trading hypothesis before writing C++ code or audit suspiciously strong backtest results.
---

# Strategy Sanity Check

## Trigger
Validating a trading hypothesis before writing C++ code or auditing suspiciously strong backtest results.

## Workflow
Act as a quantitative devil's advocate to identify failure modes before wasting compute:
1. **Execution & Microstructure Sensitivity**: Evaluate sensitivity to realistic slippage, bid-ask spread, execution latency, and low-liquidity regimes.
2. **Overfitting & Fragility Risks**: Check for excessive free parameters relative to trade count, cherry-picked timeframes, or single-stock dependence.
3. **Output**: Produce a concrete pass/fail risk checklist with specific stress-test scenarios to run next.
