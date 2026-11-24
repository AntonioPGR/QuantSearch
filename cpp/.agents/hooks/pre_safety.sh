#!/usr/bin/env bash
set -euo pipefail

# Read tool input JSON from stdin (if provided) and block unsafe operations
INPUT="$(cat || true)"

if echo "$INPUT" | grep -qE '(^|[^a-zA-Z0-9_])\.env([^a-zA-Z0-9_]|$)'; then
	echo "Blocked by pre_safety.sh: accessing or modifying .env files is not permitted." >&2
	exit 2
fi

if echo "$INPUT" | grep -qE 'rm[[:space:]]+-rf|git[[:space:]]+push[[:space:]]+--force'; then
	echo "Blocked by pre_safety.sh: destructive command (rm -rf or git push --force) is not permitted." >&2
	exit 2
fi

exit 0
