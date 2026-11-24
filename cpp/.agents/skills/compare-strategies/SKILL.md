---
name: compare-strategies
description: Benchmark or rank two or more runs across _results/<timestamp_A> and _results/<timestamp_B>.
---

# Compare Strategies

## Trigger
Benchmarking or ranking two or more runs across `_results/<timestamp_A>` and `_results/<timestamp_B>`.

## Workflow
1. **Apples-to-Apples Alignment**: Verify identical date ranges, ticker universes, initial capital, and transaction cost assumptions before comparing. Flag any mismatch immediately.
2. **Comparative Metrics**:
   - Return correlation between runs
   - Out-of-sample vs. in-sample degradation
   - Drawdown overlap
3. **Output**:
   - Present a side-by-side Markdown ranking table declaring which approach performed best and why.
   - Save overlay equity and drawdown comparison plots into `_plots/cmp_<timestampA>_vs_<timestampB>/`.
