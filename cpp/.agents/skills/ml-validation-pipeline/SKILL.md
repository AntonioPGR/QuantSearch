---
name: ml-validation-pipeline
description: Design or audit machine learning training, validation, and feature-selection splits to prevent leakage.
---

# ML Validation Pipeline

## Trigger
Designing or auditing machine learning training, validation, and feature-selection splits.

## Workflow
1. **Leakage-Free Splitting**: Enforce walk-forward validation or Purged Group Time-Series Splits with embargo windows to prevent overlapping label leakage.
2. **Stationarity & Normalization**:
   - Verify feature stationarity.
   - Ensure scalers and normalizers are fit strictly on training folds.
3. **Stability**: Evaluate feature importance stability across folds and flag unstable or regime-specific features.
