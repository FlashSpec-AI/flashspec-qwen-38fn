#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROFILE="${1:-unified}"
if [ "$#" -gt 0 ]; then shift; fi
exec "$ROOT/.venv/bin/flashspec-qwen-38fn" serve --profile "$PROFILE" "$@"
