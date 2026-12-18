#!/bin/bash
set -euo pipefail

ENV_FILE="${HOME}/.config/vertex-openai-proxy/env"
LOG_FILE="${HOME}/.config/vertex-openai-proxy/proxy.log"
PORT="4000"
HOST="127.0.0.1"

if [ -f "${ENV_FILE}" ]; then
  # shellcheck source=/dev/null
  source "${ENV_FILE}"
  PORT="${PROXY_PORT:-4000}"
  HOST="${PROXY_HOST:-127.0.0.1}"
fi

echo "=== LaunchAgent ==="
launchctl print "gui/$(id -u)/local.vertex-openai-proxy" 2>/dev/null | grep -E "state =|pid =|last exit" || echo "(not loaded via launchctl)"

echo "=== Listening socket (port ${PORT}) ==="
lsof -iTCP:"${PORT}" -sTCP:LISTEN || echo "(nothing listening on ${PORT})"

echo "=== Health ==="
curl -sS -m 3 "http://${HOST}:${PORT}/health" && echo "" || echo "(unreachable)"

echo "=== Recent logs ==="
if [ -f "${LOG_FILE}" ]; then
  tail -n 20 "${LOG_FILE}"
else
  echo "(no log file yet at ${LOG_FILE})"
fi
