# Implementation Plan: Setup Graphify (Local), clang-format, and Ruff Formatter

## Goal Description
Set up three developer-tooling workflows in `/home/antonio/Codes/QuantSearch/cpp`:
1. **Graphify (local mode, no MCP server)** from `https://github.com/Graphify-Labs/graphify` to build and query the codebase knowledge graph (`graphify-out/GRAPH_REPORT.md` and `graphify-out/graph.json`).
2. **clang-format** (`.clang-format`) for C++20 files under `src/`, matching the agreed style (tabs with width 2, 120-char line limit, attached braces, single-line `if` allowed).
3. **Ruff formatter** (`pyproject.toml` / `ruff.toml`) for Python files under `src/`, matching the same style (tabs, indent-width 2, 120-char line limit).
4. Update line 13 of `agents.md` to reflect local-only Graphify usage (removing the MCP server reference).

## Proposed Changes

### 1. Graphify (Local Mode)
- Install `graphify` into `.venv` using `.venv/bin/pip install` (or `uv pip install --python .venv/bin/python`) from `https://github.com/Graphify-Labs/graphify` (or `graphifyy` / PyPI if applicable, verifying the exact package name from the repo).
- Append the installed package to `requirements.txt`.
- Run Graphify locally on `src/` to generate `graphify-out/GRAPH_REPORT.md` and `graphify-out/graph.json`.

### 2. `agents.md` (Line 13)
#### [MODIFY] [agents.md](file:///home/antonio/Codes/QuantSearch/cpp/agents.md#L13)
Update line 13 from:
```markdown
- `src/`, inspect `graphify-out/GRAPH_REPORT.md` (or query `graphify-out/graph.json` / the `graphify` MCP server) to locate relevant modules and dependencies.
```
to:
```markdown
- `src/`, inspect `graphify-out/GRAPH_REPORT.md` (or query `graphify-out/graph.json` locally via `graphify`) to locate relevant modules and dependencies.
```

### 3. C++ Formatting (`.clang-format`)
#### [NEW] `.clang-format`
Create `.clang-format` at the repository root:
```yaml
BasedOnStyle: LLVM
Language: Cpp
Standard: c++20
IndentWidth: 2
TabWidth: 2
UseTab: ForIndentation
ColumnLimit: 120
BreakBeforeBraces: Attach
AllowShortIfStatementsOnASingleLine: AllIfsAndElse
PointerAlignment: Left
```
- Verify `clang-format` is available (install if missing, or check system package).
- Run `clang-format --dry-run --Werror` on `src/` to preview formatting, and apply if approved.

### 4. Python Formatting (`pyproject.toml` / `ruff`)
#### [NEW] `pyproject.toml`
Create `pyproject.toml` at the repository root:
```toml
[tool.ruff]
line-length = 120
indent-width = 2

[tool.ruff.format]
quote-style = "double"
indent-style = "tab"
```
- Install `ruff` in `.venv` (and append to `requirements.txt`) or via `uv`.
- Run `.venv/bin/ruff format --check src/` to preview formatting.

## Verification Plan
### Automated Tests & Checks
- Verify `graphify-out/GRAPH_REPORT.md` and `graphify-out/graph.json` are generated and readable.
- Run `clang-format --dry-run --Werror src/**/*.cpp src/**/*.hpp` (or `find src -name '*.cpp' -o -name '*.hpp' | xargs clang-format --dry-run --Werror`).
- Run `.venv/bin/ruff format --check src/`.
- Run `cmake --build build -j` to ensure C++ build remains clean.
