---
trigger: glob
globs: ["**/*.py"]
---

# Python Analysis & Plotting Rules

- **Interpreter**: Always execute Python scripts using `.venv/bin/python`.
- **Read-Only Results**: Treat `_results/<YYYYMMDD_HHMMSS_sss>/` strictly as read-only inputs.
- **Publication-Quality Plots**:
  - Use high-DPI output (e.g., `dpi=300`).
  - Include clear titles, axis labels with units, legends, and colorblind-safe palettes.
- **Output Directory**: Save all generated figures strictly to `_plots/<YYYYMMDD_HHMMSS_sss>/` matching the run timestamp.
