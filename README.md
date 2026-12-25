# Vertex Gemini OpenAI Bridge

A durable HTTPS OpenAI-compatible proxy that bridges Chat Completions clients to Google Cloud Vertex AI's OpenAI endpoint (`aiplatform.googleapis.com`) with `vertex-*` model aliases, automatic GCP OAuth2 token refresh, and agent tool-schema sanitization.

## What it does

- **Model aliases without `gemini-` or `claude-` in the name**: Editors only route models without `"gemini-"` or `"claude-"` through the OpenAI-Compatible API key and Base URL override. Add clean custom aliases and this proxy rewrites them to the canonical Vertex AI model IDs before forwarding:

| Custom Alias (and short aliases) | Canonical Vertex AI Model ID |
| --- | --- |
| `vertex-neon` (`neon`, `neon-4`) | `google/gemini-4-neon` |
| `vertex-helium` (`helium`, `helium-4`) | `google/gemini-helium` |
| `vertex-argon` (`argon`, `argon-4`) | `google/gemini-4-argon` |
| `vertex-carbon` (`carbon`, `carbon-4`) | `google/gemini-4-carbon` |
| `vertex-flash` (`flash`, `flash-3.8`) | `google/gemini-3.8-flash` |

  Bare `gemini-*` names (for example `gemini-4-neon`) and direct `google/gemini-*` IDs are also normalized and validated against the canonical allowlist.
- **Static Bearer auth for clients**: Clients hold a single `PROXY_API_KEY` instead of refreshing 1-hour `gcloud` ADC tokens. Verified with SHA-256 constant-time comparison; fails closed (`503`) if `PROXY_API_KEY` is unset. Rate limiting is keyed on the authenticated key rather than caller-controlled `X-Forwarded-For` headers.
- **Automatic GCP OAuth2 token refresh**:
  - `service_account` JSON (raw or base64 in `GCP_CREDENTIALS_JSON`) signed via pure Node.js `RS256` JWT (recommended).
  - `authorized_user` ADC JSON (raw or base64 in `GCP_CREDENTIALS_JSON`), automatically sending `x-goog-user-project`.
  - Keyless GCP Metadata Server (`GCP_USE_METADATA_SERVER=true`) for Cloud Run / GCE / GKE.
  - Project ID is resolved from `VERTEX_PROJECT_ID` / `GOOGLE_CLOUD_PROJECT`, or automatically inferred from `project_id` / `quota_project_id` inside `GCP_CREDENTIALS_JSON` (no hardcoded project IDs).
  - Tokens are cached in memory, refreshed 5 minutes before expiry with in-flight deduplication, and retried once on an upstream `401`.
- **Fixed Vertex upstream host**: Automatically routes `global` to `https://aiplatform.googleapis.com/<v1beta1|v1>/projects/<project>/locations/global/endpoints/openapi/chat/completions` and regional locations (e.g. `us-central1`) to `https://<location>-aiplatform.googleapis.com/<v1beta1|v1>/projects/<project>/locations/<location>/endpoints/openapi/chat/completions`.
- **Synthetic `/v1/models` endpoint**: Advertises `vertex-*` aliases first alongside canonical `google/gemini-*` IDs (Vertex's own `/endpoints/openapi/models` returns `404`).
- **SSE streaming passthrough & client abort propagation**: Streams `text/event-stream` responses directly without buffering, cancels upstream Vertex requests when clients disconnect, and returns `X-Proxy-Resolved-Model`, `X-Proxy-Schema-Fixes`, and `X-Proxy-Thought-Sig-Fixes` headers.
- **Vertex tool-schema sanitizer & payload normalizer**: Rewrites `const` to `enum`, inlines local `$defs`/`definitions` `$ref` pointers, flattens root-level `oneOf`/`anyOf` object unions (merging discriminated `enum` values), simplifies nullable unions, strips Vertex-rejected keywords (`$schema`, `$id`, `additionalProperties`, `strict`), maps `max_completion_tokens` -> `max_tokens`, normalizes `role: "developer"` -> `"system"`, and strips OpenAI-only fields (`store`, `service_tier`, `metadata`).
- **Gemini `thought_signature` round-trip & fallback**: Passively taps SSE and JSON responses to cache `tool_call.id` → `extra_content.google.thought_signature` and re-injects it when OpenAI-compatible clients strip `extra_content` on subsequent turns. Falls back to Google's documented `"skip_thought_signature_validator"` sentinel for uncached tool calls (cold starts, scale-out, or cross-model history) to avoid `400 INVALID_ARGUMENT` errors in multi-turn agent loops.

## Endpoints

| Method | Paths | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | None | Status dashboard, setup checklist, authenticated smoke test UI, schema sanitizer preview |
| `GET` | `/api/health`, `/health` | None | Minimal readiness status (`ready` or `unconfigured`) with no GCP project or secret metadata |
| `GET` | `/v1/models`, `/models`, `/api/v1/models` | `PROXY_API_KEY` | OpenAI-compatible model and alias list |
| `GET` | `/v1/models/<id>`, `/models/<id>`, `/api/v1/models/<id>` | `PROXY_API_KEY` | Single alias or canonical model lookup |
| `POST` | `/v1/chat/completions`, `/chat/completions`, `/api/v1/chat/completions` | `PROXY_API_KEY` | Streaming and non-streaming Vertex forwarding |

## Run locally

```bash
npm install
cp .env.example .env.local
# Populate PROXY_API_KEY and GCP_CREDENTIALS_JSON in .env.local
npm run dev -- -H 127.0.0.1 -p 43123
```

Run tests, lint, and production build:

```bash
npm test
npm run lint
npm run build
```

## Editor configuration (Settings -> Models)

1. Host this proxy on an HTTPS URL reachable by backend model requests without a browser sign-in redirect (all `/v1/*` routes remain protected by `PROXY_API_KEY`).
2. In **Settings -> Models**, enable **OpenAI API Key** and **Override OpenAI Base URL**.
3. Set the Base URL to `https://<your-proxy-host>/v1` (do not append `/chat/completions`).
4. Paste your `PROXY_API_KEY` into the **OpenAI API Key** field.
5. Click **+ Add Custom Model** and add one or more aliases without `gemini-` in the name:
   - `vertex-neon`
   - `vertex-helium`
   - `vertex-argon`
   - `vertex-carbon`
   - `vertex-flash`
6. Toggle the `vertex-*` model **ON** and select it in Chat (do not select the built-in `gemini-4-neon` catalog entry while the OpenAI API key override is turned on, or the editor will reject the proxy key upstream with `Unauthorized User API key`).

## Grok Build configuration (`~/.grok/config.toml`)

Grok Build can talk directly to either the local macOS proxy (`http://127.0.0.1:4000/v1`) or your hosted HTTPS instance (`https://<your-proxy-host>/v1`):

```toml
[models]
default = "vertex-neon"

[model.vertex-neon]
model = "vertex-neon"
base_url = "http://127.0.0.1:4000/v1"
name = "Gemini 4 Neon (Vertex)"
env_key = "VERTEX_PROXY_API_KEY"
api_backend = "chat_completions"

[model.vertex-flash]
model = "vertex-flash"
base_url = "http://127.0.0.1:4000/v1"
name = "Gemini 3.8 Flash (Vertex)"
env_key = "VERTEX_PROXY_API_KEY"
api_backend = "chat_completions"
```

Export `VERTEX_PROXY_API_KEY` (matching your `PROXY_API_KEY`) and verify with `grok inspect`.

## Self-hosting with Docker / AWS ECS Fargate / Cloud Run

```bash
docker build -t vertex-gemini-proxy .
docker run --rm -p 8443:3000 \
  -e PROXY_API_KEY="$(openssl rand -hex 32)" \
  -e GCP_CREDENTIALS_JSON="$(base64 < /path/to/sa.json | tr -d '\n')" \
  -e VERTEX_LOCATION="global" \
  vertex-gemini-proxy
```

On Google Cloud Run, attach a service account with `roles/aiplatform.user` and set `GCP_USE_METADATA_SERVER=true` and `VERTEX_PROJECT_ID=<your-gcp-project-id>` so no JSON key file is needed (store `PROXY_API_KEY` in Secret Manager and mount via `--set-secrets PROXY_API_KEY=<secret>:latest`).

- **Cold starts:** With `--min-instances 0` (scale to zero), the first request after ~15 minutes idle sees a ~1–2 s cold start. Pass `--min-instances 1` on `gcloud run services update` to keep one warm instance if desired.
- **Client split:** Desktop apps that route custom API-key calls through their cloud backend (Cursor, Grok Build Desktop) reject `127.0.0.1` and should use the Cloud Run HTTPS URL. Local CLIs (like Grok Build CLI via `~/.grok/config.toml`) can point directly at `http://127.0.0.1:4000/v1` via `local-mac/`.

## Local macOS Python Proxy (`local-mac/`)

The original zero-dependency Python 3 LaunchAgent proxy using local `gcloud` ADC is preserved under [`local-mac/`](local-mac/README.md):

```bash
cd local-mac
./install.sh --project YOUR_GCP_PROJECT_ID
```
