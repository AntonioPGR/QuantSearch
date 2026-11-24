#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/bin/ruff" ]; then
	.venv/bin/ruff format src/ >/dev/null 2>&1 || true
fi

if command -v clang-format >/dev/null 2>&1; then
	find src -type f \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" \) -print0 | xargs -0 -r clang-format -i
fi

if [ -x ".venv/bin/graphify" ]; then
	.venv/bin/graphify update src/ >/dev/null 2>&1 || true
fi
