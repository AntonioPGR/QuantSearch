# Implementation Plan: Workspace Infrastructure (`.agents/`, Registry, `.gitignore`)

## Goal Description
Configure the remaining workspace infrastructure for `QuantSearch` inside `.agents/` without modifying any existing C++ code in `src/` or `lib/`:
1. **MCP Server Configuration (`.agents/mcp_config.json`)**: Configure `graphify` MCP server pointing to `src/graphify-out/graph.json` (or `graphify-out/graph.json`) using `.venv/bin/python`.
2. **Path-Scoped Modular Rules (`.agents/rules/`)**: Create `cpp-hpc.md` and `python-plotting.md`.
3. **Hooks Integration (`.agents/hooks.json`)**:
   - `PreToolUse`: Add safety hook (`.agents/hooks/pre_safety.sh`) blocking `.env` access/edits and destructive shell commands (`rm -rf`, `git push --force`), while keeping `pre_graphify.sh`.
   - `PostToolUse`: Keep `post_format.sh` (`clang-format -i` + `ruff format`) and trigger `.venv/bin/graphify update src/` when `src/` files are edited.
4. **Experiment Registry (`_results/experiments.csv`)**: Create with required headers and update `.agents/skills/analyze-run-results/SKILL.md` to append/update rows.
5. **Git Hygiene (`.gitignore`)**: Ensure `_logs/`, `_results/`, `_plots/`, `graphify-out/`, `build/`, and `.venv/` are ignored.

## User Review Required
> [!IMPORTANT]
> **MCP Server vs. Local-Only Graphify**: Earlier you requested using Graphify locally without an MCP server (and we updated `AGENTS.md` line 13 accordingly). This plan includes `.agents/mcp_config.json` as requested in item 1—please confirm if you want `.agents/mcp_config.json` created or skipped. ( CREATE GRAPHIFY BY USING MCP, I WANTTED BUT CHANGED IT )

## Proposed Changes

### 1. MCP Server Configuration
#### [NEW] `.agents/mcp_config.json`
Configure `graphify` MCP server using `/home/antonio/Codes/QuantSearch/cpp/.venv/bin/python -m graphify.mcp` (or `graphify` CLI MCP entrypoint) pointing to `src/graphify-out/graph.json`.

---

### 2. Path-Scoped Modular Rules
#### [NEW] `.agents/rules/cpp-hpc.md`
Frontmatter `trigger: glob`, `globs: ["src/**/*.cpp", "src/**/*.hpp"]`: enforce C++20 standards, `const` correctness, `std::span` over raw pointers, zero heap allocations inside simulation hot loops, and numerical safety checks (`NaN`/`Inf` guards).

#### [NEW] `.agents/rules/python-plotting.md`
Frontmatter `trigger: glob`, `globs: ["**/*.py"]`: enforce execution via `.venv/bin/python`, read-only access to `_results/<YYYYMMDD_HHMMSS_sss>/`, standardized high-DPI publication-quality plots (clear titles, axis labels, legends, colorblind-safe palettes), and saving outputs strictly to `_plots/<YYYYMMDD_HHMMSS_sss>/`.

---

### 3. Hooks Integration
#### [NEW] `.agents/hooks/pre_safety.sh`
Blocks reading/modifying `.env` files and blocks destructive shell commands (`rm -rf`, `git push --force`).

#### [MODIFY] `.agents/hooks/post_format.sh`
Ensure it formats modified C++/Python files and runs `.venv/bin/graphify update src/` when `src/` files are edited.

#### [MODIFY] `.agents/hooks.json`
Wire `pre_safety.sh` and `pre_graphify.sh` to `PreToolUse`, and `post_format.sh` to `PostToolUse` using absolute paths.

---

### 4. Experiment Registry & Skill Update
#### [NEW] `_results/experiments.csv`
Create with headers:
`timestamp,git_commit,strategy_name,sharpe,sortino,calmar,cagr,max_drawdown,win_rate,turnover,notes`

#### [MODIFY] `.agents/skills/analyze-run-results/SKILL.md`
Add step to append or update the summary metrics row in `_results/experiments.csv` alongside generating plots.

---

### 5. Git Hygiene
#### [NEW/MODIFY] `.gitignore`
Ensure `_logs/`, `_results/`, `_plots/`, `graphify-out/`, `build/`, and `.venv/` are listed. ( DO NOT ADD ANY OF LOGS, RESULTS, PLOTS, DATA, OR ANYTHING FILES TO GIT, BECAUSE I SYNC IT WITH MY NOTEBOOK)

## Verification Plan
- Validate `.agents/mcp_config.json` and `.agents/hooks.json` are valid JSON.
- Verify `.agents/rules/cpp-hpc.md`, `.agents/rules/python-plotting.md`, `_results/experiments.csv`, and `.gitignore` exist with expected contents.
- Test `pre_safety.sh` with a simulated `.env` / `rm -rf` input (expect non-zero exit) and normal input (expect exit `0`).
