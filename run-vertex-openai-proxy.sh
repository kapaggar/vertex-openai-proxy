#!/bin/bash
set -euo pipefail

ENV_FILE="${HOME}/.config/vertex-openai-proxy/env"
if [ ! -f "${ENV_FILE}" ]; then
  echo "Missing ${ENV_FILE}. Run install.sh first." >&2
  exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
exec "${PYTHON_BIN}" "${HOME}/.local/bin/vertex-openai-proxy.py"
