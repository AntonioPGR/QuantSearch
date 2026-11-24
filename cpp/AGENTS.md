# PROJECT CONTEXT

## Goals
- Build a machine learning-based algorithmic trading system (`QuantSearch`).
- Core simulation, feature extraction, and execution logic are implemented in C++20; data analysis, diagnostics, and visualization are implemented in Python.

## Tech Stack & Exact Commands
- **C++ Build:** `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`
- **C++ Run:** `./build/QuantSearch`
- **Python Environment:** Python 3.14.4 (`pyenv` base with local `.venv`). Always invoke `.venv/bin/python <script.py>` and `.venv/bin/pip install <pkg>` directly (or run `source .venv/bin/activate` in the same subshell). Append any newly installed packages to `requirements.txt`.

## Directory Architecture & Boundaries
- `src/`, inspect `graphify-out/GRAPH_REPORT.md` (or query `graphify-out/graph.json` locally via `graphify`) to locate relevant modules and dependencies.
- `lib/`: Third-party or internal reusable C++ libraries—do not modify vendored code unless explicitly instructed.
- `_data/`: Input CSV datasets. **Never read raw CSV files directly into context**; inspect schemas/row counts using `head` or a short Python one-liner.
- `_results/`: C++ simulation/execution outputs (read-only inputs for Python analysis). Name all output files/directories using the run's start timestamp (`YYYYMMDD_HHMMSS_sss`), and propagate that exact timestamp to all derived files/folders in `_plots/` and `_logs/`.
- `_plots/`: Python-generated figures and visualizations.
- `_logs/`: Runtime terminal logs.
- `docs/plans/`: Implementation plans generated during Plan Mode.
- Treat `_logs/`, `_results/`, and `_plots/` as generated artifacts—never stage or commit them to Git.

## Verification & Workflows
- Always recompile with `cmake --build build -j` after modifying any C++ file to verify zero build errors before finishing.
- Consult `.agents/skills/` workflows when asked to audit code, analyze/compare runs, sanity-check a strategy, or ideate new approaches.
- **Plan Mode:** Whenever operating in `plan` mode, write the proposed plan to `docs/plans/<YYYYMMDD_HHMMSS_sss>_<task-slug>.md` detailing the objective, affected files, and execution steps, then wait for explicit user approval before modifying code. After each execution go back to the plan file and add a `results` section explaining what happened, if it was successful or had some error. After user revision of the plan, read it again to check for any modification user may have done to the file.
- **Security:** Never read, print, or modify `.env` files (or any credentials/secrets) without explicit permission, even when running in auto-approve mode.