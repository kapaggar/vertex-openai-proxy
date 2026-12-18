#!/bin/bash
set -euo pipefail

UID_NUM="$(id -u)"
PLIST_PATH="${HOME}/Library/LaunchAgents/local.vertex-openai-proxy.plist"

launchctl bootout "gui/${UID_NUM}/local.vertex-openai-proxy" 2>/dev/null || true
rm -f "${PLIST_PATH}" \
      "${HOME}/.local/bin/vertex-openai-proxy.py" \
      "${HOME}/.local/bin/run-vertex-openai-proxy.sh"

echo "Removed LaunchAgent and proxy scripts."
echo "Config & logs left in ${HOME}/.config/vertex-openai-proxy (delete manually if desired)."
