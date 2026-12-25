#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-}"
REGION="${GOOGLE_CLOUD_LOCATION:-global}"
PORT="${PROXY_PORT:-4000}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="$2"; shift 2 ;;
    --region)  REGION="$2"; shift 2 ;;
    --port)    PORT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./install.sh [--project GCP_PROJECT_ID] [--region global] [--port 4000]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

find_gcloud() {
  if command -v gcloud >/dev/null 2>&1; then
    command -v gcloud
    return
  fi
  for cand in \
    "${HOME}/google-cloud-sdk/bin/gcloud" \
    "/opt/homebrew/bin/gcloud" \
    "/opt/homebrew/share/google-cloud-sdk/bin/gcloud" \
    "/usr/local/bin/gcloud" \
    "/usr/local/share/google-cloud-sdk/bin/gcloud"; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return
    fi
  done
  return 1
}

GCLOUD_BIN="$(find_gcloud || true)"
if [ -z "${GCLOUD_BIN}" ]; then
  echo "ERROR: gcloud CLI not found. Install Google Cloud SDK first." >&2
  exit 1
fi

if ! "${GCLOUD_BIN}" auth application-default print-access-token >/dev/null 2>&1; then
  echo "ERROR: Google Cloud ADC is not configured." >&2
  echo "Run: ${GCLOUD_BIN} auth application-default login" >&2
  exit 1
fi

if [ -z "${PROJECT_ID}" ]; then
  PROJECT_ID="$("${GCLOUD_BIN}" config get-value project 2>/dev/null || true)"
fi
if [ -z "${PROJECT_ID}" ] || [ "${PROJECT_ID}" = "(unset)" ]; then
  echo "ERROR: No GCP project detected. Pass --project <GCP_PROJECT_ID>." >&2
  exit 1
fi

PYTHON_BIN="$(command -v python3)"
BIN_DIR="${HOME}/.local/bin"
CONF_DIR="${HOME}/.config/vertex-openai-proxy"
ENV_FILE="${CONF_DIR}/env"
PLIST_PATH="${HOME}/Library/LaunchAgents/local.vertex-openai-proxy.plist"

mkdir -p "${BIN_DIR}" "${CONF_DIR}" "${HOME}/Library/LaunchAgents"
chmod 700 "${CONF_DIR}"

cp "${SCRIPT_DIR}/vertex-openai-proxy.py" "${BIN_DIR}/vertex-openai-proxy.py"
cp "${SCRIPT_DIR}/run-vertex-openai-proxy.sh" "${BIN_DIR}/run-vertex-openai-proxy.sh"
cp "${SCRIPT_DIR}/vertex-openai-proxy" "${BIN_DIR}/vertex-openai-proxy"
chmod +x "${BIN_DIR}/vertex-openai-proxy.py" "${BIN_DIR}/run-vertex-openai-proxy.sh" "${BIN_DIR}/vertex-openai-proxy"

if [ ! -f "${ENV_FILE}" ]; then
  KEY="vx-$("${PYTHON_BIN}" -c 'import secrets; print(secrets.token_urlsafe(32))')"
  cat > "${ENV_FILE}" <<EOF
PROXY_HOST=127.0.0.1
PROXY_PORT=${PORT}
GOOGLE_CLOUD_PROJECT=${PROJECT_ID}
GOOGLE_CLOUD_LOCATION=${REGION}
GCLOUD_BIN=${GCLOUD_BIN}
PYTHON_BIN=${PYTHON_BIN}
PROXY_API_KEY=${KEY}
EOF
  chmod 600 "${ENV_FILE}"
  echo "Created ${ENV_FILE} with a newly generated API key."
else
  echo "Keeping existing ${ENV_FILE}."
fi

# shellcheck source=/dev/null
source "${ENV_FILE}"

cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>local.vertex-openai-proxy</string>
    <key>ProgramArguments</key>
    <array>
        <string>${BIN_DIR}/run-vertex-openai-proxy.sh</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${CONF_DIR}/proxy.log</string>
    <key>StandardErrorPath</key>
    <string>${CONF_DIR}/proxy.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>$(dirname "${GCLOUD_BIN}"):$(dirname "${PYTHON_BIN}"):${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
        <key>HOME</key>
        <string>${HOME}</string>
    </dict>
</dict>
</plist>
EOF

UID_NUM="$(id -u)"
launchctl bootout "gui/${UID_NUM}/local.vertex-openai-proxy" 2>/dev/null || true
sleep 1
launchctl bootstrap "gui/${UID_NUM}" "${PLIST_PATH}"
sleep 1

echo "Verifying proxy on http://127.0.0.1:${PROXY_PORT}..."
curl -fsS "http://127.0.0.1:${PROXY_PORT}/health"
echo ""
curl -fsS -H "Authorization: Bearer ${PROXY_API_KEY}" "http://127.0.0.1:${PROXY_PORT}/v1/models" >/dev/null

echo ""
echo "Installed and running!"
echo "  CLI:      vertex-openai-proxy {start|stop|restart|status|run|logs|test|copy-key}"
echo "  Base URL: http://127.0.0.1:${PROXY_PORT}/v1"
echo "  API Key:  stored in ${ENV_FILE}"
echo "  Copy key: grep '^PROXY_API_KEY=' '${ENV_FILE}' | cut -d= -f2- | pbcopy"
echo ""
echo "Cursor Settings -> Models:"
echo "  1. Enable 'Use OpenAI-Compatible API Key' and paste your API key."
echo "  2. Set 'OpenAI-Compatible Base URL' to http://127.0.0.1:${PROXY_PORT}/v1"
echo "     (If Cursor requires a public HTTPS URL, run: cloudflared tunnel --url http://127.0.0.1:${PROXY_PORT})"
echo "  3. Add custom model(s) WITHOUT 'gemini-' in the name: vertex-neon, vertex-flash"
