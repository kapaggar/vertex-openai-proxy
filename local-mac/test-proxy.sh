#!/bin/bash
set -euo pipefail

ENV_FILE="${HOME}/.config/vertex-openai-proxy/env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "ERROR: ${ENV_FILE} not found. Run ./install.sh first." >&2
  exit 1
fi

# shellcheck source=/dev/null
source "${ENV_FILE}"

BASE="http://${PROXY_HOST:-127.0.0.1}:${PROXY_PORT:-4000}"

echo "=== 1. Health (${BASE}/health) ==="
curl -fsS -w "\nHTTP %{http_code}\n" "${BASE}/health"

echo "=== 2. Models without auth (expect 401) ==="
CODE="$(curl -sS -o /dev/null -w "%{http_code}" "${BASE}/v1/models")"
echo "HTTP ${CODE}"
if [ "${CODE}" != "401" ]; then
  echo "ERROR: expected 401 without Bearer key, got ${CODE}" >&2
  exit 1
fi

echo "=== 3. Models with auth (expect 200) ==="
curl -fsS -w "\nHTTP %{http_code}\n" \
  -H "Authorization: Bearer ${PROXY_API_KEY}" \
  "${BASE}/v1/models"

echo "=== 4. Non-streaming chat (vertex-neon -> google/gemini-4-neon) ==="
curl -fsS -w "\nHTTP %{http_code}\n" \
  -H "Authorization: Bearer ${PROXY_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"vertex-neon","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":128}' \
  "${BASE}/v1/chat/completions"

echo "=== 5. Streaming SSE chat (vertex-flash -> google/gemini-3.8-flash) ==="
curl -fsS -w "\nHTTP %{http_code}\n" \
  -H "Authorization: Bearer ${PROXY_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"vertex-flash","messages":[{"role":"user","content":"Reply with OK only."}],"max_tokens":128,"stream":true}' \
  "${BASE}/v1/chat/completions"

echo "All checks passed."
