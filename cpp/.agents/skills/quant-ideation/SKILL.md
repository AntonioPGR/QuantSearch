---
name: quant-ideation
description: Brainstorm next research iterations or new strategy approaches based on previous run results and failure analyses.
---

# Quant Ideation

## Trigger
Brainstorming next research iterations or new strategy approaches based on previous run results and failure analyses.

## Workflow
1. **Synthesize Evidence**: Combine the best-performing run from `_results/` with weaknesses flagged during sanity checks.
2. **Propose Hypotheses**: Propose 2 to 3 concrete, testable hypotheses (such as new complex-network topology features, volatility regime filters, or target horizon adjustments).
3. **Specify Rigor**: For each hypothesis, provide:
   - Mathematical justification
   - Expected metric impact
   - Clear falsification criteria
4. **Handoff**: Hand off the selected hypothesis to Plan Mode (`/plan`) before modifying code.
