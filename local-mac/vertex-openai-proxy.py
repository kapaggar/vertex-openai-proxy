#!/usr/bin/env python3
"""Local OpenAI-compatible proxy for Vertex AI Gemini models using GCP ADC.

Zero-dependency Python 3 server featuring:
- Direct OAuth2 refresh for authorized_user ADC JSON (with gcloud CLI fallback)
- Automatic x-goog-user-project header forwarding for ADC quota attribution
- Thread-safe HTTPS connection pooling (avoids per-request TLS handshakes)
- Regional & global Vertex AI endpoint routing
- Full tool-schema sanitization and OpenAI payload normalization (Cursor & Grok Build)
- Chunked request decoding, strict body size guardrails, and SSE streaming passthrough
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
import queue
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "google/gemini-4-neon",
        "alias": "vertex-neon",
        "extra_aliases": ("neon", "neon-4"),
        "context_window": 1_048_576,
    },
    {
        "id": "google/gemini-helium",
        "alias": "vertex-helium",
        "extra_aliases": ("helium", "helium-4", "gemini-4-helium"),
        "context_window": 1_048_576,
    },
    {
        "id": "google/gemini-4-argon",
        "alias": "vertex-argon",
        "extra_aliases": ("argon", "argon-4"),
        "context_window": 1_048_576,
    },
    {
        "id": "google/gemini-4-carbon",
        "alias": "vertex-carbon",
        "extra_aliases": ("carbon", "carbon-4"),
        "context_window": 1_048_576,
    },
    {
        "id": "google/gemini-3.8-flash",
        "alias": "vertex-flash",
        "extra_aliases": ("flash", "flash-3.8"),
        "context_window": 1_048_576,
    },
)

PROJECT_ID_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
LOCATION_RE = re.compile(r"^(global|[a-z]+-[a-z]+[0-9]+)$")
MODEL_ID_RE = re.compile(r"^[a-z0-9._-]+/[a-z0-9._-]+$", re.IGNORECASE)

STRIPPED_SCHEMA_KEYS = frozenset(
    {
        "$schema",
        "$id",
        "$comment",
        "propertyNames",
        "additionalProperties",
        "$defs",
        "definitions",
    }
)

STRIPPED_PAYLOAD_KEYS = frozenset(
    {
        "store",
        "metadata",
        "service_tier",
        "prompt_cache_key",
        "safety_identifier",
        "prediction",
    }
)

REFRESH_BUFFER_SECONDS = 5 * 60
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024
DEFAULT_UPSTREAM_TIMEOUT_SECONDS = 120


def parse_bool(raw: str | None, fallback: bool) -> bool:
    if raw is None or raw == "":
        return fallback
    norm = raw.strip().lower()
    if norm in ("true", "1", "yes"):
        return True
    if norm in ("false", "0", "no"):
        return False
    return fallback


def parse_int(raw: str | None, fallback: int, minimum: int, maximum: int) -> int:
    if not raw:
        return fallback
    try:
        val = int(raw.strip())
    except ValueError:
        return fallback
    if val < minimum or val > maximum:
        return fallback
    return val


def find_gcloud(env: dict[str, str] | None = None) -> str | None:
    environ = env if env is not None else os.environ
    env_bin = environ.get("GCLOUD_BIN", "").strip()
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
    return None


def find_adc_file(env: dict[str, str] | None = None) -> str | None:
    environ = env if env is not None else os.environ
    explicit = environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if explicit and os.path.isfile(explicit):
        return explicit
    default_path = os.path.expanduser(
        "~/.config/gcloud/application_default_credentials.json"
    )
    if os.path.isfile(default_path):
        return default_path
    return None


def load_adc_json(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except OSError:
        return None
    except json.JSONDecodeError:
        return None


def vertex_host_and_path(project_id: str, region: str, api_version: str = "v1beta1") -> tuple[str, str]:
    host = (
        "aiplatform.googleapis.com"
        if region == "global"
        else f"{region}-aiplatform.googleapis.com"
    )
    path = (
        f"/{api_version}/projects/{urllib.parse.quote(project_id, safe='')}"
        f"/locations/{urllib.parse.quote(region, safe='')}"
        f"/endpoints/openapi/chat/completions"
    )
    return host, path


@dataclass
class ProxyConfig:
    host: str
    port: int
    project_id: str
    region: str
    api_version: str
    proxy_api_key: str
    allow_unauthenticated: bool
    gcloud_bin: str | None
    adc_path: str | None
    sanitize_tool_schemas: bool
    max_body_bytes: int
    upstream_timeout_seconds: int
    cors_allow_origin: str
    allowed_models: list[dict[str, Any]]
    allowed_model_map: dict[str, dict[str, Any]]
    model_aliases: dict[str, str]
    vertex_host: str = field(init=False)
    vertex_path: str = field(init=False)
    vertex_endpoint: str = field(init=False)

    def __post_init__(self) -> None:
        self.vertex_host, self.vertex_path = vertex_host_and_path(
            self.project_id, self.region, self.api_version
        )
        self.vertex_endpoint = f"https://{self.vertex_host}{self.vertex_path}"


def _derive_alias(model_id: str) -> str:
    slug = model_id.split("/", 1)[1] if "/" in model_id else model_id
    stripped = re.sub(r"^gemini-[0-9.]+-", "", slug)
    return f"vertex-{stripped}"


def build_config(env: dict[str, str] | None = None) -> ProxyConfig:
    environ = env if env is not None else os.environ
    host = environ.get("PROXY_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = parse_int(environ.get("PROXY_PORT"), 4000, 1, 65535)
    raw_region = (
        environ.get("VERTEX_LOCATION")
        or environ.get("GOOGLE_CLOUD_LOCATION")
        or "global"
    ).strip()
    region = raw_region if LOCATION_RE.match(raw_region) else "global"
    raw_ver = (environ.get("VERTEX_API_VERSION") or "v1beta1").strip()
    api_version = "v1" if raw_ver == "v1" else "v1beta1"
    proxy_api_key = environ.get("PROXY_API_KEY", "").strip()
    allow_unauthenticated = parse_bool(environ.get("ALLOW_UNAUTHENTICATED"), False)
    gcloud_bin = find_gcloud(environ)
    adc_path = find_adc_file(environ)

    project_id = (
        environ.get("VERTEX_PROJECT_ID")
        or environ.get("GOOGLE_CLOUD_PROJECT")
        or ""
    ).strip()

    if not project_id:
        adc_data = load_adc_json(adc_path)
        if adc_data:
            candidate = str(
                adc_data.get("quota_project_id") or adc_data.get("project_id") or ""
            ).strip()
            if PROJECT_ID_RE.match(candidate):
                project_id = candidate

    if not project_id and gcloud_bin:
        proc = subprocess.run(
            [gcloud_bin, "config", "get-value", "project"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        candidate = proc.stdout.strip()
        if candidate and candidate != "(unset)":
            project_id = candidate

    if not project_id or not PROJECT_ID_RE.match(project_id):
        raise RuntimeError(
            "Valid GOOGLE_CLOUD_PROJECT / VERTEX_PROJECT_ID is not set and could not be detected from ADC or gcloud."
        )

    known_by_id = {m["id"]: m for m in DEFAULT_MODELS}
    raw_allowed = environ.get("ALLOWED_MODELS", "").strip()
    allowed_models: list[dict[str, Any]] = []
    if raw_allowed:
        seen: set[str] = set()
        for item in raw_allowed.split(","):
            mid = item.strip()
            if not mid or mid in seen or not MODEL_ID_RE.match(mid):
                continue
            seen.add(mid)
            if mid in known_by_id:
                allowed_models.append(dict(known_by_id[mid]))
            else:
                allowed_models.append(
                    {
                        "id": mid,
                        "alias": _derive_alias(mid),
                        "extra_aliases": (),
                        "context_window": 1_048_576,
                    }
                )
    if not allowed_models:
        allowed_models = [dict(m) for m in DEFAULT_MODELS]

    allowed_model_map = {m["id"]: m for m in allowed_models}
    model_aliases: dict[str, str] = {}
    for m in allowed_models:
        model_aliases[m["alias"].lower()] = m["id"]
        for extra in m.get("extra_aliases", ()):
            model_aliases[extra.lower()] = m["id"]

    raw_custom_aliases = environ.get("MODEL_ALIASES_JSON", "").strip()
    if raw_custom_aliases:
        try:
            parsed_aliases = json.loads(raw_custom_aliases)
            if isinstance(parsed_aliases, dict):
                for alias, target in parsed_aliases.items():
                    if isinstance(alias, str) and isinstance(target, str):
                        t = target.strip()
                        if t in allowed_model_map:
                            model_aliases[alias.strip().lower()] = t
        except json.JSONDecodeError:
            pass

    return ProxyConfig(
        host=host,
        port=port,
        project_id=project_id,
        region=region,
        api_version=api_version,
        proxy_api_key=proxy_api_key,
        allow_unauthenticated=allow_unauthenticated,
        gcloud_bin=gcloud_bin,
        adc_path=adc_path,
        sanitize_tool_schemas=parse_bool(environ.get("SANITIZE_TOOL_SCHEMAS"), True),
        max_body_bytes=parse_int(
            environ.get("MAX_BODY_BYTES"),
            DEFAULT_MAX_BODY_BYTES,
            1024,
            50 * 1024 * 1024,
        ),
        upstream_timeout_seconds=parse_int(
            environ.get("UPSTREAM_TIMEOUT_SECONDS"),
            DEFAULT_UPSTREAM_TIMEOUT_SECONDS,
            5,
            300,
        ),
        cors_allow_origin=environ.get("CORS_ALLOW_ORIGIN", "*").strip(),
        allowed_models=allowed_models,
        allowed_model_map=allowed_model_map,
        model_aliases=model_aliases,
    )


def resolve_model_id(raw_model: str, config: ProxyConfig) -> str:
    key = raw_model.strip()
    aliased = config.model_aliases.get(key.lower())
    if aliased:
        return aliased
    if "/" not in key and key.lower().startswith("gemini-"):
        return f"google/{key}"
    return key


# ---------------------------------------------------------------------------
# Tool-schema & OpenAI payload sanitizer (parity with TypeScript proxy)
# ---------------------------------------------------------------------------


def _infer_json_schema_type(value: Any) -> str | None:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return None


def _is_null_schema(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("type") == "null":
        return True
    if "const" in node and node["const"] is None:
        return True
    enum_val = node.get("enum")
    if isinstance(enum_val, list) and len(enum_val) == 1 and enum_val[0] is None:
        return True
    return False


def _collect_local_defs(root: Any) -> dict[str, dict[str, Any]]:
    defs: dict[str, dict[str, Any]] = {}
    if not isinstance(root, dict):
        return defs
    for container_key in ("$defs", "definitions"):
        container = root.get(container_key)
        if not isinstance(container, dict):
            continue
        for name, schema in container.items():
            if isinstance(schema, dict):
                defs[f"#/{container_key}/{name}"] = schema
    return defs


def _sanitize_schema_node(
    node: Any,
    stats: dict[str, int],
    defs: dict[str, dict[str, Any]],
    resolving_refs: frozenset[str],
    is_root: bool,
) -> Any:
    if isinstance(node, list):
        return [
            _sanitize_schema_node(item, stats, defs, resolving_refs, False)
            for item in node
        ]
    if not isinstance(node, dict):
        return node

    ref = node.get("$ref")
    if isinstance(ref, str) and ref in defs and ref not in resolving_refs:
        stats["refs_inlined"] += 1
        siblings = {k: v for k, v in node.items() if k != "$ref"}
        merged = {**defs[ref], **siblings}
        return _sanitize_schema_node(
            merged, stats, defs, resolving_refs | {ref}, is_root
        )

    working: dict[str, Any] = {}
    for key, value in node.items():
        if key in STRIPPED_SCHEMA_KEYS:
            stats["keywords_stripped"] += 1
            continue
        working[key] = value

    if "const" in working:
        const_val = working.pop("const")
        working["enum"] = [const_val]
        if "type" not in working:
            inferred = _infer_json_schema_type(const_val)
            if inferred and inferred != "null":
                working["type"] = inferred
        stats["const_rewritten"] += 1

    if isinstance(working.get("type"), list):
        non_null_types = [
            t for t in working["type"] if isinstance(t, str) and t != "null"
        ]
        if len(non_null_types) == 1:
            working["type"] = non_null_types[0]
            stats["nullable_unions_simplified"] += 1
        elif len(non_null_types) > 1:
            working.pop("type", None)
            working["anyOf"] = [{"type": t} for t in non_null_types]
            stats["nullable_unions_simplified"] += 1
        else:
            working.pop("type", None)
            stats["nullable_unions_simplified"] += 1

    for union_key in ("anyOf", "oneOf"):
        branches = working.get(union_key)
        if isinstance(branches, list) and len(branches) >= 2:
            non_null = [b for b in branches if not _is_null_schema(b)]
            if len(non_null) < len(branches):
                if len(non_null) == 1 and isinstance(non_null[0], dict):
                    working.pop(union_key, None)
                    merged_branch = {**non_null[0], **working}
                    stats["nullable_unions_simplified"] += 1
                    return _sanitize_schema_node(
                        merged_branch, stats, defs, resolving_refs, is_root
                    )
                if len(non_null) > 1:
                    working[union_key] = non_null
                    stats["nullable_unions_simplified"] += 1

    skip_child_props = False
    if is_root:
        for union_key in ("oneOf", "anyOf"):
            branches = working.get(union_key)
            if isinstance(branches, list) and branches:
                sanitized_branches = [
                    _sanitize_schema_node(b, stats, defs, resolving_refs, False)
                    for b in branches
                ]
                object_branches = [
                    b
                    for b in sanitized_branches
                    if isinstance(b, dict)
                    and (b.get("type") == "object" or isinstance(b.get("properties"), dict))
                ]
                if len(object_branches) == len(branches):
                    merged_props: dict[str, Any] = {}
                    if isinstance(working.get("properties"), dict):
                        for pname, pschema in working["properties"].items():
                            merged_props[pname] = _sanitize_schema_node(
                                pschema, stats, defs, resolving_refs, False
                            )
                    common_required: list[str] | None = None
                    for branch in object_branches:
                        bprops = branch.get("properties")
                        if isinstance(bprops, dict):
                            for pname, pschema in bprops.items():
                                existing = merged_props.get(pname)
                                if existing is None:
                                    merged_props[pname] = pschema
                                elif (
                                    isinstance(existing, dict)
                                    and isinstance(pschema, dict)
                                    and isinstance(existing.get("enum"), list)
                                    and isinstance(pschema.get("enum"), list)
                                ):
                                    combined = list(existing["enum"])
                                    for item in pschema["enum"]:
                                        if item not in combined:
                                            combined.append(item)
                                    merged_props[pname] = {**existing, "enum": combined}
                        req_raw = branch.get("required")
                        req_list = (
                            [r for r in req_raw if isinstance(r, str)]
                            if isinstance(req_raw, list)
                            else []
                        )
                        if common_required is None:
                            common_required = list(dict.fromkeys(req_list))
                        else:
                            req_set = set(req_list)
                            common_required = [r for r in common_required if r in req_set]

                    working.pop(union_key, None)
                    working["type"] = "object"
                    working["properties"] = merged_props
                    if common_required:
                        working["required"] = common_required
                    else:
                        working.pop("required", None)
                    stats["root_unions_flattened"] += 1
                    skip_child_props = True

    if not skip_child_props and isinstance(working.get("properties"), dict):
        working["properties"] = {
            pname: _sanitize_schema_node(pschema, stats, defs, resolving_refs, False)
            for pname, pschema in working["properties"].items()
        }

    if isinstance(working.get("properties"), dict):
        if "type" not in working:
            working["type"] = "object"
        if isinstance(working.get("required"), list):
            prop_keys = set(working["properties"].keys())
            valid_req = [
                r for r in working["required"] if isinstance(r, str) and r in prop_keys
            ]
            if valid_req:
                working["required"] = valid_req
            else:
                working.pop("required", None)

    if "items" in working:
        working["items"] = _sanitize_schema_node(
            working["items"], stats, defs, resolving_refs, False
        )

    for comp_key in ("anyOf", "oneOf", "allOf"):
        if isinstance(working.get(comp_key), list):
            working[comp_key] = [
                _sanitize_schema_node(item, stats, defs, resolving_refs, False)
                for item in working[comp_key]
            ]

    return working


def sanitize_chat_completion_body(body: dict[str, Any]) -> tuple[dict[str, Any], int]:
    stats = {
        "const_rewritten": 0,
        "root_unions_flattened": 0,
        "nullable_unions_simplified": 0,
        "keywords_stripped": 0,
        "refs_inlined": 0,
        "payload_normalized": 0,
    }

    out = dict(body)

    for key in STRIPPED_PAYLOAD_KEYS:
        if key in out:
            out.pop(key, None)
            stats["payload_normalized"] += 1

    if "max_completion_tokens" in out:
        if out.get("max_tokens") is None:
            out["max_tokens"] = out["max_completion_tokens"]
        out.pop("max_completion_tokens", None)
        stats["payload_normalized"] += 1

    if isinstance(out.get("messages"), list):
        new_messages = []
        for msg in out["messages"]:
            if isinstance(msg, dict) and msg.get("role") == "developer":
                stats["payload_normalized"] += 1
                new_messages.append({**msg, "role": "system"})
            else:
                new_messages.append(msg)
        out["messages"] = new_messages

    rf = out.get("response_format")
    if (
        isinstance(rf, dict)
        and rf.get("type") == "json_schema"
        and isinstance(rf.get("json_schema"), dict)
    ):
        js = dict(rf["json_schema"])
        if "strict" in js:
            js.pop("strict", None)
            stats["payload_normalized"] += 1
        if "schema" in js:
            defs = _collect_local_defs(js["schema"])
            js["schema"] = _sanitize_schema_node(
                js["schema"], stats, defs, frozenset(), True
            )
        out["response_format"] = {**rf, "json_schema": js}

    tools = out.get("tools")
    if isinstance(tools, list) and tools:
        new_tools = []
        for tool in tools:
            if (
                not isinstance(tool, dict)
                or tool.get("type") != "function"
                or not isinstance(tool.get("function"), dict)
            ):
                new_tools.append(tool)
                continue
            fn = dict(tool["function"])
            if "strict" in fn:
                fn.pop("strict", None)
                stats["payload_normalized"] += 1
            if "parameters" in fn and fn["parameters"] is not None:
                defs = _collect_local_defs(fn["parameters"])
                fn["parameters"] = _sanitize_schema_node(
                    fn["parameters"], stats, defs, frozenset(), True
                )
            new_tools.append({**tool, "function": fn})
        out["tools"] = new_tools

    return out, sum(stats.values())


# ---------------------------------------------------------------------------
# Gemini thought_signature capture & multi-turn tool-call restoration
# ---------------------------------------------------------------------------

THOUGHT_SIGNATURE_FALLBACK = "skip_thought_signature_validator"


class ThoughtSignatureCache:
    def __init__(self, max_entries: int = 4096, ttl_seconds: float = 7200.0) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._cache: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def record(self, tool_call_id: str, signature: str) -> None:
        if not tool_call_id or not signature:
            return
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._cache.pop(tool_call_id, None)
            self._cache[tool_call_id] = (signature, expires_at)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)

    def get(self, tool_call_id: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(tool_call_id)
            if entry is None:
                return None
            sig, expires_at = entry
            if expires_at <= now:
                self._cache.pop(tool_call_id, None)
                return None
            return sig


def _get_thought_signature(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    extra = obj.get("extra_content")
    if not isinstance(extra, dict):
        return None
    google = extra.get("google")
    if not isinstance(google, dict):
        return None
    sig = google.get("thought_signature")
    return sig if isinstance(sig, str) and sig else None


def _with_thought_signature(tool_call: dict[str, Any], signature: str) -> dict[str, Any]:
    extra = tool_call.get("extra_content")
    next_extra = dict(extra) if isinstance(extra, dict) else {}
    google = next_extra.get("google")
    next_google = dict(google) if isinstance(google, dict) else {}
    next_google["thought_signature"] = signature
    next_extra["google"] = next_google
    return {**tool_call, "extra_content": next_extra}


def inject_thought_signatures(
    payload: dict[str, Any], sig_cache: ThoughtSignatureCache
) -> tuple[dict[str, Any], int]:
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return payload, 0

    fixes = 0
    modified = False
    new_messages: list[Any] = []
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or msg.get("role") != "assistant"
            or not isinstance(msg.get("tool_calls"), list)
            or not msg["tool_calls"]
        ):
            new_messages.append(msg)
            continue

        msg_modified = False
        new_tcs: list[Any] = []
        for tc in msg["tool_calls"]:
            if not isinstance(tc, dict):
                new_tcs.append(tc)
                continue
            if _get_thought_signature(tc):
                new_tcs.append(tc)
                continue
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id:
                cached = sig_cache.get(tc_id)
                if cached:
                    new_tcs.append(_with_thought_signature(tc, cached))
                    fixes += 1
                    msg_modified = True
                    continue
            new_tcs.append(tc)

        if isinstance(new_tcs[0], dict) and not _get_thought_signature(new_tcs[0]):
            new_tcs[0] = _with_thought_signature(new_tcs[0], THOUGHT_SIGNATURE_FALLBACK)
            fixes += 1
            msg_modified = True

        if msg_modified:
            modified = True
            new_messages.append({**msg, "tool_calls": new_tcs})
        else:
            new_messages.append(msg)

    if not modified:
        return payload, 0
    return {**payload, "messages": new_messages}, fixes


def extract_signatures_from_json_bytes(data: bytes, sig_cache: ThoughtSignatureCache) -> None:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except Exception:
        return
    if not isinstance(parsed, dict) or not isinstance(parsed.get("choices"), list):
        return
    for choice in parsed["choices"]:
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            continue
        msg = choice["message"]
        msg_sig = _get_thought_signature(msg)
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for idx, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            if not isinstance(tc_id, str) or not tc_id:
                continue
            sig = _get_thought_signature(tc) or (msg_sig if idx == 0 else None)
            if sig:
                sig_cache.record(tc_id, sig)


def record_signatures_from_sse_line(
    raw_line: bytes,
    id_by_key: dict[tuple[int, int], str],
    sig_by_key: dict[tuple[int, int], str],
    sig_cache: ThoughtSignatureCache,
) -> None:
    try:
        line = raw_line.decode("utf-8", errors="ignore").strip()
    except Exception:
        return
    if not line.startswith("data:"):
        return
    data_str = line[5:].strip()
    if not data_str or data_str == "[DONE]":
        return
    try:
        parsed = json.loads(data_str)
    except Exception:
        return
    if not isinstance(parsed, dict) or not isinstance(parsed.get("choices"), list):
        return
    for choice in parsed["choices"]:
        if not isinstance(choice, dict):
            continue
        cidx = choice.get("index") if isinstance(choice.get("index"), int) else 0
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        delta_sig = _get_thought_signature(delta)
        if delta_sig:
            key0 = (cidx, 0)
            sig_by_key[key0] = delta_sig
            if key0 in id_by_key:
                sig_cache.record(id_by_key[key0], delta_sig)
        tcs = delta.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            tidx = tc.get("index") if isinstance(tc.get("index"), int) else 0
            key = (cidx, tidx)
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id:
                id_by_key[key] = tc_id
            sig = _get_thought_signature(tc)
            if sig:
                sig_by_key[key] = sig
            if key in id_by_key and key in sig_by_key:
                sig_cache.record(id_by_key[key], sig_by_key[key])


# ---------------------------------------------------------------------------
# Fast GCP Token Cache (direct OAuth2 refresh for ADC + gcloud fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccessTokenInfo:
    access_token: str
    expires_at: float
    quota_project_id: str | None = None


class TokenCache:
    def __init__(self, config: ProxyConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._cached: AccessTokenInfo | None = None

    def _mint_from_authorized_user_adc(self, adc: dict[str, Any]) -> AccessTokenInfo:
        token_uri = str(adc.get("token_uri") or DEFAULT_TOKEN_URI)
        parsed = urllib.parse.urlparse(token_uri)
        if parsed.scheme != "https" or parsed.hostname != "oauth2.googleapis.com":
            raise RuntimeError("ADC token_uri must point to https://oauth2.googleapis.com")

        form = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "client_id": adc["client_id"],
                "client_secret": adc["client_secret"],
                "refresh_token": adc["refresh_token"],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            token_uri,
            data=form,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        token = payload.get("access_token")
        if not token:
            raise RuntimeError("OAuth2 ADC refresh response missing access_token")
        expires_in = payload.get("expires_in", 3600)
        if not isinstance(expires_in, (int, float)) or expires_in <= 60:
            expires_in = 3600
        quota_project = (
            str(adc.get("quota_project_id") or "").strip() or self._config.project_id
        )
        return AccessTokenInfo(
            access_token=str(token),
            expires_at=time.monotonic() + float(expires_in),
            quota_project_id=quota_project,
        )

    def _mint_from_gcloud(self) -> AccessTokenInfo:
        if not self._config.gcloud_bin:
            raise RuntimeError(
                "No direct ADC refresh available and gcloud CLI was not found."
            )
        proc = subprocess.run(
            [self._config.gcloud_bin, "auth", "application-default", "print-access-token"],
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
        adc = load_adc_json(self._config.adc_path)
        quota_project: str | None = None
        if adc and adc.get("type") == "authorized_user":
            quota_project = (
                str(adc.get("quota_project_id") or "").strip() or self._config.project_id
            )
        return AccessTokenInfo(
            access_token=token,
            expires_at=time.monotonic() + 3600.0,
            quota_project_id=quota_project,
        )

    def get(
        self, force_refresh: bool = False, failed_token: str | None = None
    ) -> AccessTokenInfo:
        with self._lock:
            now = time.monotonic()
            if self._cached and (self._cached.expires_at - REFRESH_BUFFER_SECONDS) > now:
                if not force_refresh:
                    return self._cached
                if failed_token and self._cached.access_token != failed_token:
                    return self._cached

            adc = load_adc_json(self._config.adc_path)
            if (
                adc
                and adc.get("type") == "authorized_user"
                and all(
                    isinstance(adc.get(k), str) and adc.get(k)
                    for k in ("client_id", "client_secret", "refresh_token")
                )
            ):
                try:
                    self._cached = self._mint_from_authorized_user_adc(adc)
                    return self._cached
                except Exception:
                    if not self._config.gcloud_bin:
                        raise

            self._cached = self._mint_from_gcloud()
            return self._cached


# ---------------------------------------------------------------------------
# Thread-safe HTTPS connection pool for Vertex AI
# ---------------------------------------------------------------------------


class HttpsConnectionPool:
    def __init__(self, host: str, timeout: int, max_size: int = 16) -> None:
        self._host = host
        self._timeout = timeout
        self._ssl_ctx = ssl.create_default_context()
        self._pool: queue.LifoQueue[http.client.HTTPSConnection] = queue.LifoQueue(
            maxsize=max_size
        )

    def acquire(self) -> http.client.HTTPSConnection:
        try:
            conn = self._pool.get_nowait()
            if conn.sock is not None:
                return conn
            conn.close()
        except queue.Empty:
            pass
        return http.client.HTTPSConnection(
            self._host, timeout=self._timeout, context=self._ssl_ctx
        )

    def release(self, conn: http.client.HTTPSConnection) -> None:
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            conn.close()

    def close_all(self) -> None:
        while True:
            try:
                conn = self._pool.get_nowait()
                conn.close()
            except queue.Empty:
                break


# ---------------------------------------------------------------------------
# HTTP Request Handler
# ---------------------------------------------------------------------------


def make_handler_class(
    config: ProxyConfig,
    token_cache: TokenCache,
    conn_pool: HttpsConnectionPool,
    sig_cache: ThoughtSignatureCache | None = None,
) -> type[BaseHTTPRequestHandler]:
    thought_sig_cache = sig_cache if sig_cache is not None else ThoughtSignatureCache()
    expected_key_digest = (
        hashlib.sha256(config.proxy_api_key.encode("utf-8")).digest()
        if config.proxy_api_key
        else None
    )

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            sys.stderr.write(f"[vertex-proxy] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_cors_headers(self) -> None:
            if not config.cors_allow_origin:
                return
            self.send_header("Access-Control-Allow-Origin", config.cors_allow_origin)
            self.send_header(
                "Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key"
            )
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(
            self,
            status: int,
            payload: object,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_openai_error(
            self,
            status: int,
            message: str,
            code: str,
            err_type: str = "invalid_request_error",
        ) -> None:
            self._send_json(
                status,
                {"error": {"message": message, "type": err_type, "code": code}},
            )

        def _check_auth(self) -> bool:
            if expected_key_digest is None:
                if config.allow_unauthenticated:
                    return True
                self._send_openai_error(
                    503,
                    "PROXY_API_KEY is not configured. Set PROXY_API_KEY in ~/.config/vertex-openai-proxy/env.",
                    "proxy_not_configured",
                    "server_error",
                )
                return False

            provided: str | None = None
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                candidate = auth[7:].strip()
                if candidate:
                    provided = candidate
            if not provided:
                api_key_hdr = self.headers.get("x-api-key", "").strip()
                if api_key_hdr:
                    provided = api_key_hdr

            if not provided:
                self._send_openai_error(
                    401,
                    "Missing Authorization: Bearer <key> header.",
                    "missing_api_key",
                    "authentication_error",
                )
                return False

            provided_digest = hashlib.sha256(provided.encode("utf-8")).digest()
            if not hmac.compare_digest(provided_digest, expected_key_digest):
                self._send_openai_error(
                    401,
                    "Invalid API key.",
                    "invalid_api_key",
                    "authentication_error",
                )
                return False
            return True

        def _read_request_body(self) -> bytes | None:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                total = 0
                while True:
                    size_line = self.rfile.readline(64)
                    if not size_line:
                        break
                    size_str = size_line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_str, 16)
                    except ValueError:
                        self._send_openai_error(
                            400, "Malformed chunked request body.", "invalid_body"
                        )
                        return None
                    if chunk_size == 0:
                        # Consume trailing CRLF / trailers
                        while True:
                            trailer = self.rfile.readline(1024)
                            if trailer in (b"", b"\r\n", b"\n"):
                                break
                        break
                    total += chunk_size
                    if total > config.max_body_bytes:
                        self._send_openai_error(
                            413,
                            f"Request body exceeds the {config.max_body_bytes // (1024 * 1024)} MiB proxy limit.",
                            "payload_too_large",
                        )
                        return None
                    data = self.rfile.read(chunk_size)
                    chunks.append(data)
                    self.rfile.read(2)  # trailing CRLF
                return b"".join(chunks)

            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(raw_len)
            except ValueError:
                self._send_openai_error(400, "Invalid Content-Length header.", "invalid_body")
                return None
            if length < 0:
                self._send_openai_error(400, "Negative Content-Length header.", "invalid_body")
                return None
            if length > config.max_body_bytes:
                self._send_openai_error(
                    413,
                    f"Request body exceeds the {config.max_body_bytes // (1024 * 1024)} MiB proxy limit.",
                    "payload_too_large",
                )
                return None
            return self.rfile.read(length)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path in ("", "/health", "/api/health"):
                self._send_json(
                    200,
                    {
                        "status": "ready"
                        if (config.proxy_api_key or config.allow_unauthenticated)
                        else "unconfigured",
                        "region": config.region,
                    },
                )
                return

            if not self._check_auth():
                return

            if path in (
                "/v1/models",
                "/models",
                "/api/v1/models",
                "/cursor/v1/models",
                "/cursor/models",
            ):
                now = int(time.time())
                entries = [
                    {
                        "id": m["alias"],
                        "object": "model",
                        "created": now,
                        "owned_by": "google-vertex",
                        "context_window": m["context_window"],
                        "vertex_model": m["id"],
                    }
                    for m in config.allowed_models
                ] + [
                    {
                        "id": m["id"],
                        "object": "model",
                        "created": now,
                        "owned_by": "google-vertex",
                        "context_window": m["context_window"],
                        "vertex_model": m["id"],
                    }
                    for m in config.allowed_models
                ]
                self._send_json(200, {"object": "list", "data": entries})
                return

            for prefix in ("/v1/models/", "/models/", "/api/v1/models/"):
                if path.startswith(prefix):
                    requested_id = urllib.parse.unquote(path[len(prefix) :])
                    resolved = resolve_model_id(requested_id, config)
                    found = config.allowed_model_map.get(resolved)
                    if not found:
                        self._send_openai_error(
                            404,
                            f"Model '{requested_id}' is not in the proxy allowlist.",
                            "model_not_found",
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "id": requested_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "google-vertex",
                            "context_window": found["context_window"],
                            "vertex_model": found["id"],
                        },
                    )
                    return

            self._send_openai_error(404, f"Unknown path: {path}", "not_found")

        def _forward_vertex(
            self, out_body: bytes, token_info: AccessTokenInfo
        ) -> tuple[http.client.HTTPSConnection, http.client.HTTPResponse]:
            headers = {
                "Authorization": f"Bearer {token_info.access_token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(out_body)),
                "Connection": "keep-alive",
            }
            if token_info.quota_project_id:
                headers["x-goog-user-project"] = token_info.quota_project_id

            for conn_attempt in range(2):
                conn = conn_pool.acquire()
                try:
                    conn.request("POST", config.vertex_path, body=out_body, headers=headers)
                    resp = conn.getresponse()
                    return conn, resp
                except (
                    http.client.RemoteDisconnected,
                    http.client.BadStatusLine,
                    BrokenPipeError,
                    ConnectionResetError,
                ):
                    conn.close()
                    if conn_attempt == 1:
                        raise
                except Exception:
                    conn.close()
                    raise
            raise RuntimeError("Unreachable")

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if not self._check_auth():
                return

            if path not in (
                "/v1/chat/completions",
                "/chat/completions",
                "/api/v1/chat/completions",
                "/cursor/v1/chat/completions",
                "/cursor/chat/completions",
            ):
                self._send_openai_error(404, f"Unknown path: {path}", "not_found")
                return

            raw_body = self._read_request_body()
            if raw_body is None:
                return

            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_openai_error(400, f"Invalid JSON body: {exc}", "invalid_json")
                return

            if not isinstance(payload, dict):
                self._send_openai_error(
                    400, "Request body must be a JSON object.", "invalid_json"
                )
                return

            raw_model = payload.get("model")
            if not isinstance(raw_model, str) or not raw_model.strip():
                self._send_openai_error(
                    400, "Missing required string field 'model'.", "missing_model"
                )
                return

            resolved_model = resolve_model_id(raw_model, config)
            if resolved_model not in config.allowed_model_map:
                aliases = ", ".join(m["alias"] for m in config.allowed_models)
                self._send_openai_error(
                    400,
                    f"Model '{raw_model.strip()}' is not allowlisted on this proxy. Use one of: {aliases}.",
                    "model_not_allowed",
                )
                return

            payload["model"] = resolved_model
            schema_fixes = 0
            if config.sanitize_tool_schemas:
                payload, schema_fixes = sanitize_chat_completion_body(payload)
            payload, thought_sig_fixes = inject_thought_signatures(payload, thought_sig_cache)

            out_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            failed_token: str | None = None

            for attempt in range(2):
                try:
                    token_info = token_cache.get(
                        force_refresh=(attempt == 1), failed_token=failed_token
                    )
                except Exception as exc:
                    self._send_openai_error(502, str(exc), "gcp_auth_error", "server_error")
                    return

                conn: http.client.HTTPSConnection | None = None
                try:
                    conn, resp = self._forward_vertex(out_body, token_info)
                    if resp.status == 401 and attempt == 0:
                        resp.read()
                        conn_pool.release(conn)
                        failed_token = token_info.access_token
                        continue

                    content_type = resp.getheader("Content-Type") or "application/json"
                    is_sse = resp.status < 400 and "text/event-stream" in content_type

                    if is_sse:
                        self.send_response(resp.status)
                        self._send_cors_headers()
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache, no-transform")
                        self.send_header("X-Accel-Buffering", "no")
                        self.send_header("X-Proxy-Resolved-Model", resolved_model)
                        self.send_header("X-Proxy-Schema-Fixes", str(schema_fixes))
                        self.send_header("X-Proxy-Thought-Sig-Fixes", str(thought_sig_fixes))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        sse_ids: dict[tuple[int, int], str] = {}
                        sse_sigs: dict[tuple[int, int], str] = {}
                        try:
                            while True:
                                line = resp.readline()
                                if not line:
                                    break
                                self.wfile.write(line)
                                self.wfile.flush()
                                record_signatures_from_sse_line(
                                    line, sse_ids, sse_sigs, thought_sig_cache
                                )
                            conn_pool.release(conn)
                        except (BrokenPipeError, ConnectionResetError):
                            conn.close()
                        self.close_connection = True
                        return

                    data = resp.read()
                    conn_pool.release(conn)
                    if resp.status < 400 and "json" in content_type:
                        extract_signatures_from_json_bytes(data, thought_sig_cache)
                    self.send_response(resp.status)
                    self._send_cors_headers()
                    self.send_header("Content-Type", content_type)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Proxy-Resolved-Model", resolved_model)
                    self.send_header("X-Proxy-Schema-Fixes", str(schema_fixes))
                    self.send_header("X-Proxy-Thought-Sig-Fixes", str(thought_sig_fixes))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                except TimeoutError:
                    if conn is not None:
                        conn.close()
                    self._send_openai_error(
                        504,
                        "Vertex AI upstream timed out.",
                        "upstream_timeout",
                        "server_error",
                    )
                    return
                except Exception as exc:
                    if conn is not None:
                        conn.close()
                    self._send_openai_error(
                        502,
                        f"Upstream error: {exc}",
                        "upstream_unreachable",
                        "server_error",
                    )
                    return

    return ProxyHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    config = build_config()
    token_cache = TokenCache(config)
    conn_pool = HttpsConnectionPool(
        config.vertex_host, timeout=config.upstream_timeout_seconds
    )
    handler_cls = make_handler_class(config, token_cache, conn_pool)
    server = ReusableThreadingHTTPServer((config.host, config.port), handler_cls)
    sys.stderr.write(
        f"[vertex-proxy] listening on http://{config.host}:{config.port} -> {config.vertex_endpoint}\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        conn_pool.close_all()


if __name__ == "__main__":
    main()
