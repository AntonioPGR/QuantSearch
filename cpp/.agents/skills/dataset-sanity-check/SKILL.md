---
name: dataset-sanity-check
description: Inspect new or updated market CSV datasets in _data/ without dumping raw CSVs into context.
---

# Dataset Sanity Check

## Trigger
Inspecting new or updated market CSV datasets in `_data/`.

## Workflow
1. **No Raw CSV Dumps**: Run a short `.venv/bin/python` script without dumping raw CSV files into context to inspect column schemas, date ranges, and row counts.
2. **Data Integrity Checks**:
   - Missing timestamps or gaps
   - Duplicate bars
   - Unadjusted stock splits or dividends
   - Survivorship bias artifacts
   - Zero or negative prices or volumes
3. **Report**: Summarize schema, coverage, and any anomalies found.
