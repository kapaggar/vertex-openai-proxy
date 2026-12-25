# Vertex AI → OpenAI-Compatible Local Proxy (for Cursor)

Zero-dependency Python 3 proxy that exposes Google Cloud Vertex AI Gemini models as an OpenAI-compatible API using your local `gcloud` Application Default Credentials (ADC).

## Prerequisites

- macOS with Python 3 and Google Cloud SDK (`gcloud`)
- Vertex AI access on your GCP project
- Local ADC logged in:
  ```bash
  gcloud auth application-default login
  ```

## Install

```bash
chmod +x install.sh uninstall.sh
./install.sh --project YOUR_GCP_PROJECT_ID
```

If `gcloud config get-value project` is already set, `--project` can be omitted. Optional flags: `--region global` (default), `--port 4000` (default).

`install.sh` will:
1. Install `vertex-openai-proxy`, `vertex-openai-proxy.py`, and `run-vertex-openai-proxy.sh` into `~/.local/bin/`
2. Generate a random Bearer API key in `~/.config/vertex-openai-proxy/env` (`chmod 600`)
3. Install and start a macOS LaunchAgent (`local.vertex-openai-proxy`) bound to `127.0.0.1:4000`
4. Verify `/health` and `/v1/models`

## CLI Launcher (`~/.local/bin/vertex-openai-proxy`)

```bash
vertex-openai-proxy status    # LaunchAgent state, port listener, and /health
vertex-openai-proxy restart   # Reload the background LaunchAgent
vertex-openai-proxy stop      # Stop the background LaunchAgent
vertex-openai-proxy start     # Start the background LaunchAgent
vertex-openai-proxy run       # Run in the foreground
vertex-openai-proxy logs -f   # Tail ~/.config/vertex-openai-proxy/proxy.log
vertex-openai-proxy test      # Run health, /v1/models, and Vertex chat smoke tests
vertex-openai-proxy copy-key  # Copy PROXY_API_KEY to macOS clipboard
```

## Configure Cursor

1. Copy your generated API key to the clipboard:
   ```bash
   grep '^PROXY_API_KEY=' ~/.config/vertex-openai-proxy/env | cut -d= -f2- | pbcopy
   ```
2. Open **Cursor Settings → Models**:
   - Enable **Use OpenAI-Compatible API Key** and paste the key.
   - Set **OpenAI-Compatible Base URL** to `http://127.0.0.1:4000/v1`.
     *(Note: if your Cursor version routes API-key requests through Cursor's cloud backend, `127.0.0.1` won't be reachable — expose it over HTTPS with `cloudflared tunnel --url http://127.0.0.1:4000` and use `https://<tunnel-host>/v1`.)*
3. Click **+ Add Custom Model** and add one or more aliases (Cursor only routes models **without** `"gemini-"` or `"claude-"` in their name through the OpenAI-Compatible key):
   - `vertex-neon` → `google/gemini-4-neon`
   - `vertex-helium` → `google/gemini-helium`
   - `vertex-argon` → `google/gemini-4-argon`
   - `vertex-carbon` → `google/gemini-4-carbon`
   - `vertex-flash` → `google/gemini-3.8-flash`
4. Toggle the model **ON** and select it from the Cursor Chat model picker.

## Configure Grok Build

Add to `~/.grok/config.toml`:

```toml
[models]
default = "vertex-neon"

[model.vertex-neon]
model = "vertex-neon"
base_url = "http://127.0.0.1:4000/v1"
name = "Gemini 4 Neon (Vertex)"
env_key = "VERTEX_PROXY_API_KEY"
api_backend = "chat_completions"
```

Export `VERTEX_PROXY_API_KEY` from `~/.config/vertex-openai-proxy/env` and run `grok inspect`.

## Helper Scripts & Files

- `vertex-openai-proxy` — CLI launcher installed to `~/.local/bin/` (`start`, `stop`, `restart`, `status`, `run`, `logs`, `test`, `copy-key`)
- `test-proxy.sh` — runs end-to-end checks (`/health`, `401`/`200` on `/v1/models`, non-streaming `vertex-neon`, streaming SSE `vertex-flash`)
- `status.sh` — shows LaunchAgent state, listening socket, `/health`, and recent logs
- `copy-key.sh` — copies `PROXY_API_KEY` to clipboard via `pbcopy` without printing it
- `cursor-rule-template.mdc` — optional Cursor rule template (`cp cursor-rule-template.mdc ~/.cursor/rules/gemini-vertex-adc.mdc`)
- `local.vertex-openai-proxy.plist.template` — reference macOS LaunchAgent plist

## Logs & Uninstall

- Logs: `~/.config/vertex-openai-proxy/proxy.log`
- Uninstall: `./uninstall.sh`
