#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -x ".venv/bin/graphify" ]; then
	.venv/bin/graphify update src/ >/dev/null 2>&1 || true
fi
