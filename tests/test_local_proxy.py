"""Unit & HTTP wire-level integration tests for local-mac/vertex-openai-proxy.py."""

from __future__ import annotations

import email.parser
import importlib.util
import io
import json
import pathlib
import sys
import time
import unittest

MODULE_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "local-mac"
    / "vertex-openai-proxy.py"
)
SPEC = importlib.util.spec_from_file_location("vertex_openai_proxy", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
proxy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = proxy
SPEC.loader.exec_module(proxy)


class FakeHTTPResponse:
    def __init__(
        self,
        status: int,
        body: bytes,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._buf = io.BytesIO(body)
        self._headers = {k.lower(): v for k, v in (headers or {}).items()}

    def getheader(self, name: str, default: str | None = None) -> str | None:
        return self._headers.get(name.lower(), default)

    def read(self) -> bytes:
        return self._buf.read()

    def readline(self) -> bytes:
        return self._buf.readline()


class FakeHTTPSConnection:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.sock = object()
        self._last_resp: FakeHTTPResponse | None = None

    def request(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self._last_resp = self._handler(method, path, body, headers or {})

    def getresponse(self) -> FakeHTTPResponse:
        assert self._last_resp is not None
        return self._last_resp

    def close(self) -> None:
        self.sock = None


class FakeConnectionPool:
    def __init__(self, handler) -> None:
        self._handler = handler

    def acquire(self) -> FakeHTTPSConnection:
        return FakeHTTPSConnection(self._handler)

    def release(self, conn: FakeHTTPSConnection) -> None:
        pass

    def close_all(self) -> None:
        pass


class FakeTokenCache:
    def __init__(
        self, tokens: list[str], quota_project: str = "demo-vertex-project-12345"
    ) -> None:
        self._tokens = list(tokens)
        self._idx = 0
        self._quota = quota_project
        self.calls: list[tuple[bool, str | None]] = []

    def get(self, force_refresh: bool = False, failed_token: str | None = None):
        self.calls.append((force_refresh, failed_token))
        if force_refresh and self._idx + 1 < len(self._tokens):
            self._idx += 1
        return proxy.AccessTokenInfo(
            access_token=self._tokens[self._idx],
            expires_at=time.monotonic() + 3600.0,
            quota_project_id=self._quota,
        )


class _FakeSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._in if "r" in mode else self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def close(self) -> None:
        pass

    @property
    def raw_response(self) -> bytes:
        return self._out.getvalue()


def dispatch_raw_http(
    handler_cls,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    hdrs.setdefault("Host", "127.0.0.1:4000")
    hdrs.setdefault("Connection", "close")
    if raw_body is not None:
        wire_body = raw_body
    else:
        wire_body = body
        if method in ("POST", "PUT") and "Content-Length" not in hdrs and "Transfer-Encoding" not in hdrs:
            hdrs["Content-Length"] = str(len(wire_body))

    lines = [f"{method} {path} HTTP/1.1"]
    lines.extend(f"{k}: {v}" for k, v in hdrs.items())
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + wire_body

    sock = _FakeSocket(raw_req)
    handler_cls(sock, ("127.0.0.1", 55555), server=None)
    raw_resp = sock.raw_response
    head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
    status_line, _, header_blob = head.decode("iso-8859-1").partition("\r\n")
    status_code = int(status_line.split(" ", 2)[1])
    parsed_headers = email.parser.Parser().parsestr(header_blob)
    lower_headers = {k.lower(): v for k, v in parsed_headers.items()}
    return status_code, lower_headers, resp_body


class LocalProxyUnitTests(unittest.TestCase):
    def test_global_and_regional_vertex_urls(self) -> None:
        host, path = proxy.vertex_host_and_path("my-proj-123", "global", "v1beta1")
        self.assertEqual(host, "aiplatform.googleapis.com")
        self.assertEqual(
            path,
            "/v1beta1/projects/my-proj-123/locations/global/endpoints/openapi/chat/completions",
        )

        r_host, r_path = proxy.vertex_host_and_path("my-proj-123", "us-central1", "v1")
        self.assertEqual(r_host, "us-central1-aiplatform.googleapis.com")
        self.assertEqual(
            r_path,
            "/v1/projects/my-proj-123/locations/us-central1/endpoints/openapi/chat/completions",
        )

    def test_config_aliases_and_model_resolution(self) -> None:
        cfg = proxy.build_config(
            {
                "GOOGLE_CLOUD_PROJECT": "demo-vertex-project-12345",
                "GOOGLE_CLOUD_LOCATION": "us-central1",
                "PROXY_API_KEY": "secret-key",
            }
        )
        self.assertEqual(cfg.vertex_host, "us-central1-aiplatform.googleapis.com")
        self.assertEqual(proxy.resolve_model_id("vertex-neon", cfg), "google/gemini-4-neon")
        self.assertEqual(proxy.resolve_model_id("vertex-helium", cfg), "google/gemini-helium")
        self.assertEqual(proxy.resolve_model_id("vertex-argon", cfg), "google/gemini-4-argon")
        self.assertEqual(proxy.resolve_model_id("vertex-carbon", cfg), "google/gemini-4-carbon")
        self.assertEqual(proxy.resolve_model_id("vertex-flash", cfg), "google/gemini-3.8-flash")
        self.assertEqual(proxy.resolve_model_id("gemini-4-neon", cfg), "google/gemini-4-neon")

    def test_sanitizer_matches_typescript_behavior(self) -> None:
        raw = {
            "model": "google/gemini-4-neon",
            "store": False,
            "max_completion_tokens": 2048,
            "messages": [{"role": "developer", "content": "be concise"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "fs_op",
                        "strict": True,
                        "parameters": {
                            "$schema": "https://json-schema.org/draft/2020-12/schema",
                            "$defs": {"Path": {"type": "string"}},
                            "oneOf": [
                                {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "action": {"const": "read"},
                                        "path": {"$ref": "#/$defs/Path"},
                                    },
                                    "required": ["action", "path"],
                                },
                                {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "properties": {
                                        "action": {"const": "list"},
                                        "path": {"$ref": "#/$defs/Path"},
                                        "depth": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                                    },
                                    "required": ["action", "path"],
                                },
                            ],
                        },
                    },
                }
            ],
        }
        out, fixes = proxy.sanitize_chat_completion_body(raw)
        self.assertGreater(fixes, 5)
        self.assertNotIn("store", out)
        self.assertNotIn("max_completion_tokens", out)
        self.assertEqual(out["max_tokens"], 2048)
        self.assertEqual(out["messages"][0]["role"], "system")
        fn = out["tools"][0]["function"]
        self.assertNotIn("strict", fn)
        params = fn["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertNotIn("oneOf", params)
        self.assertNotIn("$defs", params)
        self.assertEqual(params["properties"]["action"]["enum"], ["read", "list"])
        self.assertEqual(params["properties"]["path"]["type"], "string")
        self.assertEqual(params["properties"]["depth"]["type"], "integer")
        self.assertEqual(params["required"], ["action", "path"])

    def test_http_handler_auth_models_chunked_401_retry_and_sse(self) -> None:
        cfg = proxy.build_config(
            {
                "GOOGLE_CLOUD_PROJECT": "demo-vertex-project-12345",
                "PROXY_API_KEY": "test-key-xyz",
                "MAX_BODY_BYTES": "4096",
            }
        )
        token_cache = FakeTokenCache(["ya29.old", "ya29.fresh"])
        upstream_calls: list[dict[str, object]] = []

        def fake_upstream(
            method: str, path: str, body: bytes, headers: dict[str, str]
        ) -> FakeHTTPResponse:
            upstream_calls.append(
                {
                    "method": method,
                    "path": path,
                    "body": json.loads(body.decode("utf-8")),
                    "headers": headers,
                }
            )
            if headers.get("Authorization") == "Bearer ya29.old":
                return FakeHTTPResponse(
                    401, b'{"error":"expired"}', {"Content-Type": "application/json"}
                )
            parsed = json.loads(body.decode("utf-8"))
            if parsed.get("stream"):
                return FakeHTTPResponse(
                    200,
                    b'data: {"choices":[{"delta":{"content":"HI"}}]}\n\ndata: [DONE]\n\n',
                    {"Content-Type": "text/event-stream"},
                )
            return FakeHTTPResponse(
                200,
                b'{"choices":[{"message":{"content":"OK"}}]}',
                {"Content-Type": "application/json"},
            )

        handler_cls = proxy.make_handler_class(
            cfg, token_cache, FakeConnectionPool(fake_upstream)
        )

        # 1. Health check
        status, _, body = dispatch_raw_http(handler_cls, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ready")

        # 2. Missing auth -> 401
        status, _, _ = dispatch_raw_http(handler_cls, "GET", "/v1/models")
        self.assertEqual(status, 401)

        # 3. Single model lookup via x-api-key
        status, _, body = dispatch_raw_http(
            handler_cls,
            "GET",
            "/v1/models/vertex-argon",
            headers={"x-api-key": "test-key-xyz"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["vertex_model"], "google/gemini-4-argon")

        # 4. Streaming chat with 401 retry + x-goog-user-project + payload normalization
        req_body = json.dumps(
            {
                "model": "vertex-neon",
                "stream": True,
                "max_completion_tokens": 64,
                "messages": [{"role": "developer", "content": "hi"}],
            }
        ).encode("utf-8")
        status, hdrs, body = dispatch_raw_http(
            handler_cls,
            "POST",
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer test-key-xyz",
                "Content-Type": "application/json",
            },
            body=req_body,
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("x-proxy-resolved-model"), "google/gemini-4-neon")
        self.assertIn(b"data: [DONE]", body)
        self.assertEqual(len(upstream_calls), 2)
        self.assertEqual(
            upstream_calls[1]["headers"]["x-goog-user-project"],
            "demo-vertex-project-12345",
        )
        self.assertEqual(upstream_calls[1]["body"]["max_tokens"], 64)
        self.assertEqual(upstream_calls[1]["body"]["messages"][0]["role"], "system")

        # 5. Chunked Transfer-Encoding POST support
        chunk_payload = json.dumps(
            {
                "model": "vertex-flash",
                "messages": [{"role": "user", "content": "chunked"}],
            }
        ).encode("utf-8")
        chunked_wire = f"{len(chunk_payload):x}\r\n".encode("ascii") + chunk_payload + b"\r\n0\r\n\r\n"
        status, hdrs, body = dispatch_raw_http(
            handler_cls,
            "POST",
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer test-key-xyz",
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
            },
            raw_body=chunked_wire,
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("x-proxy-resolved-model"), "google/gemini-3.8-flash")
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "OK")

        # 6. Oversized payload -> 413
        status, _, _ = dispatch_raw_http(
            handler_cls,
            "POST",
            "/v1/chat/completions",
            headers={
                "Authorization": "Bearer test-key-xyz",
                "Content-Type": "application/json",
            },
            body=b"x" * 5000,
        )
        self.assertEqual(status, 413)

    def test_fails_closed_when_proxy_api_key_unset(self) -> None:
        cfg = proxy.build_config({"GOOGLE_CLOUD_PROJECT": "demo-vertex-project-12345"})
        handler_cls = proxy.make_handler_class(
            cfg,
            FakeTokenCache(["ya29.x"]),
            FakeConnectionPool(lambda *_: FakeHTTPResponse(200, b"{}")),
        )
        status, _, _ = dispatch_raw_http(
            handler_cls,
            "GET",
            "/v1/models",
            headers={"Authorization": "Bearer anything"},
        )
        self.assertEqual(status, 503)

    def test_thought_signature_capture_and_fallback_injection(self) -> None:
        cfg = proxy.build_config(
            {
                "GOOGLE_CLOUD_PROJECT": "demo-vertex-project-12345",
                "PROXY_API_KEY": "sig-key",
            }
        )
        sent: list[dict[str, object]] = []

        def fake_upstream(_method, _path, body: bytes, _headers):
            parsed = json.loads(body.decode("utf-8"))
            sent.append(parsed)
            if len(sent) == 1:
                sse = (
                    b'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":'
                    b'[{"index":0,"id":"call_py_1","type":"function","function":{"name":"GetDynamicTools","arguments":"{}"},'
                    b'"extra_content":{"google":{"thought_signature":"PY_REAL_SIG"}}}]}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return FakeHTTPResponse(200, sse, {"Content-Type": "text/event-stream"})
            return FakeHTTPResponse(
                200,
                b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}',
                {"Content-Type": "application/json"},
            )

        handler_cls = proxy.make_handler_class(
            cfg, FakeTokenCache(["ya29.tok"]), FakeConnectionPool(fake_upstream)
        )

        # Turn 1: capture SSE signature
        status, _, _ = dispatch_raw_http(
            handler_cls,
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sig-key", "Content-Type": "application/json"},
            body=json.dumps(
                {
                    "model": "vertex-neon",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(status, 200)

        # Turn 2: replay without extra_content -> cached call gets PY_REAL_SIG, uncached gets fallback
        status, hdrs, _ = dispatch_raw_http(
            handler_cls,
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sig-key", "Content-Type": "application/json"},
            body=json.dumps(
                {
                    "model": "vertex-neon",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "call_py_1", "type": "function", "function": {"name": "GetDynamicTools", "arguments": "{}"}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_py_1", "content": "[]"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "call_py_uncached", "type": "function", "function": {"name": "Other", "arguments": "{}"}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_py_uncached", "content": "ok"},
                    ],
                }
            ).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("x-proxy-thought-sig-fixes"), "2")
        msgs = sent[1]["messages"]
        self.assertEqual(
            msgs[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "PY_REAL_SIG",
        )
        self.assertEqual(
            msgs[3]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            proxy.THOUGHT_SIGNATURE_FALLBACK,
        )


if __name__ == "__main__":
    unittest.main()
