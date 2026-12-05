#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$ROOT/.venv/bin${PATH:+:$PATH}"
TMP=$(mktemp -d)
pid=''
cleanup() {
  status=$?
  trap - EXIT
  if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
  if [ "$status" -ne 0 ]; then tail -n 60 "$TMP/server.log" >&2 || true; fi
  if [ "${KEEP_SMOKE_LOGS:-0}" = 1 ]; then
    printf 'Smoke logs retained: %s\n' "$TMP/server.log"
  else
    rm -rf "$TMP"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$ROOT/scripts/serve.sh" "${1:-unified}" --host 127.0.0.1 --port 8000 > "$TMP/server.log" 2>&1 &
pid=$!
ready=0
for ((i=0; i<1800; i++)); do
  kill -0 "$pid" 2>/dev/null || { echo 'Server exited' >&2; exit 1; }
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then ready=1; break; fi
  sleep 2
done
[ "$ready" = 1 ] || { echo 'Startup timed out' >&2; exit 1; }
"$ROOT/.venv/bin/python" - <<'PROBE'
from flashspec_qwen_38fn.benchmark import get, sample
base = "http://127.0.0.1:8000"
model = get(base, "/v1/models")["data"][0]["id"]
tokens, ttft = sample(base, model, 120)
print(f"Conversation passed: {tokens} tokens, TTFT {ttft:.3f}s")
PROBE
"$ROOT/.venv/bin/flashspec-qwen-38fn" bench --base-url http://127.0.0.1:8000 --duration 30
kill -TERM "$pid"
wait "$pid" || status=$?
case "${status:-0}" in 0|143) ;; *) exit "$status" ;; esac
pid=''
"$ROOT/.venv/bin/python" - "$TMP/server.log" <<'AUDIT'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(errors="replace")
assert not re.search(r"Directly load AOT compilation|AOT.*cache.*hit|load(?:ed|ing).*AOT.*cache", text, re.I), "AOT cache load detected"
print("Smoke passed; zero observed AOT cache loads")
AUDIT
