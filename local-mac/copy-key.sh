#!/bin/bash
set -euo pipefail

ENV_FILE="${HOME}/.config/vertex-openai-proxy/env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "ERROR: ${ENV_FILE} not found. Run ./install.sh first." >&2
  exit 1
fi

grep '^PROXY_API_KEY=' "${ENV_FILE}" | cut -d= -f2- | tr -d '\r\n' | pbcopy
echo "Copied PROXY_API_KEY to clipboard."
