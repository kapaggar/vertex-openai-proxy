#!/usr/bin/env python3
"""Local OpenAI-compatible proxy for Vertex AI Gemini models using gcloud ADC."""

from __future__ import annotations

import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("PROXY_PORT", "4000"))
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
REGION = os.environ.get("GOOGLE_CLOUD_LOCATION", "global").strip()
PROXY_API_KEY = os.environ.get("PROXY_API_KEY", "").strip()


def find_gcloud() -> str:
    env_bin = os.environ.get("GCLOUD_BIN", "").strip()
    if env_bin and os.path.exists(env_bin):
        return env_bin
    found = shutil.which("gcloud")
    if found:
        return found
    home = os.path.expanduser("~")
    for candidate in (
        os.path.join(home, "google-cloud-sdk/bin/gcloud"),
        "/opt/homebrew/bin/gcloud",
        "/opt/homebrew/share/google-cloud-sdk/bin/gcloud",
        "/usr/local/bin/gcloud",
        "/usr/local/share/google-cloud-sdk/bin/gcloud",
    ):
        if os.path.exists(candidate):
            return candidate
    raise RuntimeError(
        "gcloud CLI not found. Set GCLOUD_BIN in ~/.config/vertex-openai-proxy/env."
    )


GCLOUD_BIN = find_gcloud()

if not PROJECT_ID:
    proc = subprocess.run(
        [GCLOUD_BIN, "config", "get-value", "project"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    PROJECT_ID = proc.stdout.strip()
    if not PROJECT_ID or PROJECT_ID == "(unset)":
        raise RuntimeError(
            "GOOGLE_CLOUD_PROJECT is not set and gcloud has no default project."
        )

VERTEX_ENDPOINT = (
    f"https://aiplatform.googleapis.com/v1beta1/projects/{PROJECT_ID}"
    f"/locations/{REGION}/endpoints/openapi/chat/completions"
)

# Aliases without "gemini-" or "claude-" so Cursor routes them via
# its OpenAI-Compatible API Key / Base URL instead of built-in handlers.
MODEL_ALIASES = {
    "vertex-neon": "google/gemini-4-neon",
    "neon": "google/gemini-4-neon",
    "neon-4": "google/gemini-4-neon",
    "vertex-flash": "google/gemini-3.8-flash",
    "flash": "google/gemini-3.8-flash",
    "flash-3.8": "google/gemini-3.8-flash",
}

ADVERTISED_MODELS = [
    "vertex-neon",
    "vertex-flash",
    "google/gemini-4-neon",
    "google/gemini-3.8-flash",
    "gemini-4-neon",
    "gemini-3.8-flash",
]

TOKEN_TTL_SECONDS = 45 * 60


class TokenCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._token: str | None = None
        self._fetched_at: float = 0.0

    def get(self, force_refresh: bool = False) -> str:
        with self._lock:
            now = time.monotonic()
            if (
                not force_refresh
                and self._token
                and (now - self._fetched_at) < TOKEN_TTL_SECONDS
            ):
                return self._token
            proc = subprocess.run(
                [GCLOUD_BIN, "auth", "application-default", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"gcloud ADC token fetch failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )
            token = proc.stdout.strip()
            if not token:
                raise RuntimeError("gcloud ADC token fetch returned empty output")
            self._token = token
            self._fetched_at = now
            return token


TOKEN_CACHE = TokenCache()


def normalize_model(model: str) -> str:
    if not model:
        return "google/gemini-4-neon"
    key = model.strip()
    if key.lower() in MODEL_ALIASES:
        return MODEL_ALIASES[key.lower()]
    if "/" not in key and key.startswith("gemini-"):
        return f"google/{key}"
    return key


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write(f"[vertex-proxy] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        if not PROXY_API_KEY:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(401, {"error": {"message": "Missing Bearer API key"}})
            return False
        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, PROXY_API_KEY):
            self._send_json(401, {"error": {"message": "Invalid API key"}})
            return False
        return True

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("", "/health"):
            self._send_json(200, {"status": "ok", "project": PROJECT_ID, "region": REGION})
            return

        if not self._check_auth():
            return

        if path in ("/v1/models", "/models", "/cursor/v1/models", "/cursor/models"):
            now = int(time.time())
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": m,
                            "object": "model",
                            "created": now,
                            "owned_by": "google-vertex",
                        }
                        for m in ADVERTISED_MODELS
                    ],
                },
            )
            return

        self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if not self._check_auth():
            return

        if path not in (
            "/v1/chat/completions",
            "/chat/completions",
            "/cursor/v1/chat/completions",
            "/cursor/chat/completions",
        ):
            self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
            return

        if isinstance(payload, dict) and "model" in payload:
            payload["model"] = normalize_model(str(payload["model"]))

        is_stream = bool(payload.get("stream")) if isinstance(payload, dict) else False
        out_body = json.dumps(payload).encode("utf-8")

        for attempt in range(2):
            try:
                token = TOKEN_CACHE.get(force_refresh=(attempt == 1))
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc)}})
                return

            req = urllib.request.Request(
                VERTEX_ENDPOINT,
                data=out_body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    if is_stream:
                        self.send_response(resp.status)
                        self._send_cors_headers()
                        self.send_header(
                            "Content-Type",
                            resp.headers.get("Content-Type", "text/event-stream"),
                        )
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            self.wfile.write(line)
                            self.wfile.flush()
                        self.close_connection = True
                    else:
                        data = resp.read()
                        self.send_response(resp.status)
                        self._send_cors_headers()
                        self.send_header(
                            "Content-Type",
                            resp.headers.get("Content-Type", "application/json"),
                        )
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    return
            except urllib.error.HTTPError as err:
                if err.code == 401 and attempt == 0:
                    continue
                err_body = err.read()
                self.send_response(err.code)
                self._send_cors_headers()
                self.send_header(
                    "Content-Type",
                    err.headers.get("Content-Type", "application/json"),
                )
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Upstream error: {exc}"}})
                return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ProxyHandler)
    sys.stderr.write(
        f"[vertex-proxy] listening on http://{HOST}:{PORT} -> {VERTEX_ENDPOINT}\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
