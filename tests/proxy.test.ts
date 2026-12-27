import assert from "node:assert/strict";
import crypto from "node:crypto";
import { beforeEach, describe, it } from "node:test";

import {
  checkRateLimit,
  getAuthenticatedRateLimitKey,
  resetRateLimitsForTest,
  verifyProxyAuth,
} from "../src/lib/auth";
import {
  getProxyConfig,
  getProxyHealthStatus,
  getVertexChatCompletionsUrl,
  resolveModelId,
} from "../src/lib/config";
import {
  createServiceAccountJwt,
  getGcpAccessToken,
  invalidateCachedGcpToken,
} from "../src/lib/gcp-token";
import {
  handleChatCompletions,
  handleGetModel,
  handleListModels,
  handleOptions,
} from "../src/lib/proxy-handler";
import { sanitizeChatCompletionBody, sanitizeToolParameters } from "../src/lib/schema-sanitizer";
import {
  clearThoughtSignatureCacheForTest,
  THOUGHT_SIGNATURE_FALLBACK,
} from "../src/lib/thought-signatures";

const TEST_PROJECT_ID = "demo-vertex-project-12345";

function generateTestServiceAccountJson(projectId = TEST_PROJECT_ID): string {
  const { privateKey } = crypto.generateKeyPairSync("rsa", {
    modulusLength: 2048,
    privateKeyEncoding: { type: "pkcs8", format: "pem" },
    publicKeyEncoding: { type: "spki", format: "pem" },
  });
  return JSON.stringify({
    type: "service_account",
    project_id: projectId,
    client_email: `vertex-proxy@${projectId}.iam.gserviceaccount.com`,
    private_key: privateKey,
    token_uri: "https://oauth2.googleapis.com/token",
  });
}

describe("config, aliases, and health", () => {
  it("does not hardcode a GCP project ID when unset and rejects invalid project overrides", () => {
    const emptyCfg = getProxyConfig({});
    assert.equal(emptyCfg.vertexProjectId, null);
    assert.equal(emptyCfg.upstreamTimeoutMs, 270_000);

    const invalidCfg = getProxyConfig({
      VERTEX_PROJECT_ID: "https://evil.example.com",
      VERTEX_LOCATION: "../bad",
    });
    assert.equal(invalidCfg.vertexProjectId, null);
    assert.equal(invalidCfg.vertexLocation, "global");
    assert.throws(() => getVertexChatCompletionsUrl(invalidCfg));
  });

  it("infers GCP project ID from GCP_CREDENTIALS_JSON and supports GOOGLE_CLOUD_PROJECT", () => {
    const saJson = generateTestServiceAccountJson(TEST_PROJECT_ID);
    const fromCreds = getProxyConfig({
      GCP_CREDENTIALS_JSON: Buffer.from(saJson).toString("base64"),
    });
    assert.equal(fromCreds.vertexProjectId, TEST_PROJECT_ID);
    assert.equal(
      getVertexChatCompletionsUrl(fromCreds),
      `https://aiplatform.googleapis.com/v1beta1/projects/${TEST_PROJECT_ID}/locations/global/endpoints/openapi/chat/completions`
    );

    const fromGoogleEnv = getProxyConfig({
      GOOGLE_CLOUD_PROJECT: "override-gcp-project-99",
      GOOGLE_CLOUD_LOCATION: "us-central1",
      VERTEX_API_VERSION: "v1",
    });
    assert.equal(fromGoogleEnv.vertexProjectId, "override-gcp-project-99");
    assert.equal(fromGoogleEnv.vertexLocation, "us-central1");
    assert.equal(
      getVertexChatCompletionsUrl(fromGoogleEnv),
      "https://us-central1-aiplatform.googleapis.com/v1/projects/override-gcp-project-99/locations/us-central1/endpoints/openapi/chat/completions"
    );
  });

  it("resolves vertex-* aliases, short aliases, and bare gemini-* names", () => {
    const cfg = getProxyConfig({});
    assert.equal(resolveModelId("vertex-neon", cfg), "google/gemini-4-neon");
    assert.equal(resolveModelId("NEON", cfg), "google/gemini-4-neon");
    assert.equal(resolveModelId("neon-4", cfg), "google/gemini-4-neon");
    assert.equal(resolveModelId("vertex-helium", cfg), "google/gemini-helium");
    assert.equal(resolveModelId("vertex-argon", cfg), "google/gemini-4-argon");
    assert.equal(resolveModelId("vertex-carbon", cfg), "google/gemini-4-carbon");
    assert.equal(resolveModelId("vertex-flash", cfg), "google/gemini-3.8-flash");
    assert.equal(resolveModelId("flash-3.8", cfg), "google/gemini-3.8-flash");
    assert.equal(resolveModelId("gemini-4-neon", cfg), "google/gemini-4-neon");
    assert.equal(resolveModelId("google/gemini-4-argon", cfg), "google/gemini-4-argon");
  });

  it("reports minimal health status without leaking project IDs or secrets", () => {
    const saJson = generateTestServiceAccountJson();
    const unconfigured = getProxyHealthStatus({});
    assert.deepEqual(unconfigured, { status: "unconfigured" });

    const health = getProxyHealthStatus({
      PROXY_API_KEY: "super-secret-value",
      GCP_CREDENTIALS_JSON: Buffer.from(saJson).toString("base64"),
    });
    assert.deepEqual(health, { status: "ready" });
    const serialized = JSON.stringify(health);
    assert.equal(serialized.includes("super-secret-value"), false);
    assert.equal(serialized.includes(TEST_PROJECT_ID), false);
  });
});

describe("proxy auth and rate limiting", () => {
  beforeEach(() => {
    resetRateLimitsForTest();
  });

  it("fails closed with 503 when PROXY_API_KEY is unset", () => {
    const res = verifyProxyAuth(new Headers({ Authorization: "Bearer anything" }), {});
    assert.equal(res.ok, false);
    assert.equal(res.status, 503);
  });

  it("rejects missing or invalid keys and accepts matching Bearer or x-api-key", () => {
    const env = { PROXY_API_KEY: "test-proxy-key-123" };
    assert.equal(verifyProxyAuth(new Headers(), env).status, 401);
    assert.equal(
      verifyProxyAuth(new Headers({ Authorization: "Bearer wrong-key" }), env).status,
      401
    );
    assert.equal(
      verifyProxyAuth(new Headers({ Authorization: "Bearer test-proxy-key-123" }), env).ok,
      true
    );
    assert.equal(
      verifyProxyAuth(new Headers({ "x-api-key": "test-proxy-key-123" }), env).ok,
      true
    );
  });

  it("keys rate limits on authenticated key rather than spoofable headers", () => {
    const env = { PROXY_API_KEY: "stable-key" };
    const bucketA = getAuthenticatedRateLimitKey(env);
    const bucketB = getAuthenticatedRateLimitKey(env);
    assert.equal(bucketA, bucketB);
    assert.equal(bucketA.includes("stable-key"), false);

    const t0 = 1_700_000_000_000;
    assert.equal(checkRateLimit(bucketA, 2, 60_000, t0).allowed, true);
    assert.equal(checkRateLimit(bucketA, 2, 60_000, t0 + 100).allowed, true);
    const blocked = checkRateLimit(bucketA, 2, 60_000, t0 + 200);
    assert.equal(blocked.allowed, false);
    assert.ok(blocked.retryAfterSeconds >= 59);
    assert.equal(checkRateLimit(bucketA, 2, 60_000, t0 + 61_000).allowed, true);
  });
});

describe("tool-schema sanitizer", () => {
  it("rewrites const, strips $schema, simplifies nullables, and flattens root oneOf with merged enum", () => {
    const raw = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      oneOf: [
        {
          type: "object",
          properties: {
            action: { const: "read_file" },
            path: { type: "string" },
            encoding: { anyOf: [{ type: "string" }, { type: "null" }] },
          },
          required: ["action", "path"],
        },
        {
          type: "object",
          properties: {
            action: { const: "list_dir" },
            path: { type: "string" },
            recursive: { type: ["boolean", "null"] },
          },
          required: ["action", "path"],
        },
      ],
    };

    const { parameters, stats } = sanitizeToolParameters(raw);
    const out = parameters as Record<string, unknown>;
    const props = out.properties as Record<string, Record<string, unknown>>;

    assert.equal("$schema" in out, false);
    assert.equal("oneOf" in out, false);
    assert.equal(out.type, "object");
    assert.deepEqual(out.required, ["action", "path"]);
    assert.deepEqual(props.action.enum, ["read_file", "list_dir"]);
    assert.equal(props.action.type, "string");
    assert.equal(props.encoding.type, "string");
    assert.equal(props.recursive.type, "boolean");
    assert.equal(stats.constRewritten, 2);
    assert.equal(stats.rootUnionsFlattened, 1);
    assert.equal(stats.nullableUnionsSimplified, 2);
    assert.equal(stats.keywordsStripped, 1);
  });

  it("leaves requests without tools untouched", () => {
    const body = { model: "google/gemini-4-neon", messages: [{ role: "user", content: "hi" }] };
    const { body: sanitized, stats } = sanitizeChatCompletionBody(body);
    assert.deepEqual(sanitized, body);
    assert.equal(stats.constRewritten, 0);
    assert.equal(stats.payloadFieldsNormalized, 0);
  });

  it("inlines local $ref/$defs (with cycle protection), strips additionalProperties, and normalizes Grok/Cursor payloads", () => {
    const rawBody = {
      model: "google/gemini-4-neon",
      store: false,
      service_tier: "default",
      metadata: { source: "cursor" },
      max_completion_tokens: 4096,
      messages: [
        { role: "developer", content: "You are a coding assistant." },
        { role: "user", content: "Hello" },
      ],
      response_format: {
        type: "json_schema",
        json_schema: {
          name: "reply",
          strict: true,
          schema: {
            type: "object",
            additionalProperties: false,
            properties: { ok: { type: "boolean" } },
            required: ["ok", "missing_field"],
          },
        },
      },
      tools: [
        {
          type: "function",
          function: {
            name: "edit_file",
            strict: true,
            parameters: {
              $defs: {
                PathSpec: { type: "string", description: "Relative file path" },
                Node: {
                  type: "object",
                  properties: {
                    name: { type: "string" },
                    child: { $ref: "#/$defs/Node" },
                  },
                },
              },
              additionalProperties: false,
              properties: {
                path: { $ref: "#/$defs/PathSpec" },
                tree: { $ref: "#/$defs/Node" },
                limit: { anyOf: [{ type: "integer" }, { type: "null", title: "None" }] },
                value: { type: ["string", "integer", "null"] },
              },
              required: ["path", "dangling_prop"],
            },
          },
        },
      ],
    };

    const { body: out, stats } = sanitizeChatCompletionBody(rawBody);
    assert.equal("store" in out, false);
    assert.equal("service_tier" in out, false);
    assert.equal("metadata" in out, false);
    assert.equal("max_completion_tokens" in out, false);
    assert.equal(out.max_tokens, 4096);

    const messages = out.messages as Array<{ role: string }>;
    assert.equal(messages[0].role, "system");
    assert.equal(messages[1].role, "user");

    const rf = out.response_format as {
      json_schema: { strict?: boolean; schema: { additionalProperties?: boolean; required: string[] } };
    };
    assert.equal("strict" in rf.json_schema, false);
    assert.equal("additionalProperties" in rf.json_schema.schema, false);
    assert.deepEqual(rf.json_schema.schema.required, ["ok"]);

    const toolFn = (out.tools as Array<{ function: Record<string, unknown> }>)[0].function;
    assert.equal("strict" in toolFn, false);
    const params = toolFn.parameters as Record<string, unknown>;
    assert.equal(params.type, "object");
    assert.equal("$defs" in params, false);
    assert.equal("additionalProperties" in params, false);
    assert.deepEqual(params.required, ["path"]);

    const props = params.properties as Record<string, Record<string, unknown>>;
    assert.equal(props.path.type, "string");
    assert.equal(props.path.description, "Relative file path");
    assert.equal(props.limit.type, "integer");
    assert.deepEqual(props.value.anyOf, [{ type: "string" }, { type: "integer" }]);
    assert.ok(stats.refsInlined >= 2);
    assert.ok(stats.payloadFieldsNormalized >= 6);
  });
});

describe("GCP token minter", () => {
  beforeEach(() => {
    invalidateCachedGcpToken();
  });

  it("signs valid RS256 JWT and caches access tokens for service accounts", async () => {
    const saJson = generateTestServiceAccountJson();
    const parsed = JSON.parse(saJson) as {
      type: "service_account";
      client_email: string;
      private_key: string;
    };
    const jwt = createServiceAccountJwt(parsed, 1_700_000_000);
    assert.equal(jwt.split(".").length, 3);

    let tokenCalls = 0;
    const mockFetch: typeof fetch = async (input) => {
      tokenCalls += 1;
      assert.equal(String(input), "https://oauth2.googleapis.com/token");
      return new Response(
        JSON.stringify({ access_token: "ya29.mock-sa-token", expires_in: 3600 }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const env = { GCP_CREDENTIALS_JSON: Buffer.from(saJson).toString("base64") };
    const first = await getGcpAccessToken({
      projectId: TEST_PROJECT_ID,
      env,
      fetchImpl: mockFetch,
    });
    const second = await getGcpAccessToken({
      projectId: TEST_PROJECT_ID,
      env,
      fetchImpl: mockFetch,
    });

    assert.equal(first.accessToken, "ya29.mock-sa-token");
    assert.equal(second.accessToken, "ya29.mock-sa-token");
    assert.equal(tokenCalls, 1);
  });

  it("supports authorized_user ADC JSON and attaches quotaProjectId", async () => {
    const adcJson = JSON.stringify({
      type: "authorized_user",
      client_id: "test-client",
      client_secret: "test-secret",
      refresh_token: "test-refresh",
      quota_project_id: TEST_PROJECT_ID,
    });

    const mockFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({ access_token: "ya29.mock-adc-token", expires_in: 3600 }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );

    const token = await getGcpAccessToken({
      projectId: TEST_PROJECT_ID,
      env: { GCP_CREDENTIALS_JSON: adcJson },
      fetchImpl: mockFetch,
    });

    assert.equal(token.mode, "authorized_user");
    assert.equal(token.quotaProjectId, TEST_PROJECT_ID);
    assert.equal(token.accessToken, "ya29.mock-adc-token");
  });

  it("coalesces concurrent failedToken force-refreshes and handles credential rotation", async () => {
    const saA = generateTestServiceAccountJson("project-alpha-12345");
    const saB = generateTestServiceAccountJson("project-beta-67890");
    let tokenCalls = 0;

    const mockFetch: typeof fetch = async () => {
      tokenCalls += 1;
      await new Promise((r) => setTimeout(r, 15));
      return new Response(
        JSON.stringify({ access_token: `ya29.rotated-${tokenCalls}`, expires_in: 3600 }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    const envA = { GCP_CREDENTIALS_JSON: saA };
    const initial = await getGcpAccessToken({
      projectId: "project-alpha-12345",
      env: envA,
      fetchImpl: mockFetch,
    });
    assert.equal(initial.accessToken, "ya29.rotated-1");

    // Two concurrent 401 retries referencing the same failedToken share one OAuth refresh.
    const [r1, r2] = await Promise.all([
      getGcpAccessToken({
        projectId: "project-alpha-12345",
        env: envA,
        fetchImpl: mockFetch,
        forceRefresh: true,
        failedToken: initial.accessToken,
      }),
      getGcpAccessToken({
        projectId: "project-alpha-12345",
        env: envA,
        fetchImpl: mockFetch,
        forceRefresh: true,
        failedToken: initial.accessToken,
      }),
    ]);
    assert.equal(r1.accessToken, "ya29.rotated-2");
    assert.equal(r2.accessToken, "ya29.rotated-2");
    assert.equal(tokenCalls, 2);

    // Switching credentials automatically misses the old cache without manual invalidation.
    const rotatedCreds = await getGcpAccessToken({
      projectId: "project-beta-67890",
      env: { GCP_CREDENTIALS_JSON: saB },
      fetchImpl: mockFetch,
    });
    assert.equal(rotatedCreds.accessToken, "ya29.rotated-3");
    assert.equal(tokenCalls, 3);
  });

  it("times out stalled OAuth token requests with GcpAuthError 504", async () => {
    const saJson = generateTestServiceAccountJson();
    const hangingFetch: typeof fetch = (_input, init) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });

    await assert.rejects(
      () =>
        getGcpAccessToken({
          projectId: TEST_PROJECT_ID,
          env: { GCP_CREDENTIALS_JSON: saJson },
          fetchImpl: hangingFetch,
          timeoutMs: 25,
        }),
      (err: unknown) =>
        err instanceof Error &&
        err.name === "GcpAuthError" &&
        (err as { status?: number; code?: string }).status === 504 &&
        (err as { code?: string }).code === "gcp_token_timeout"
    );
  });
});

describe("proxy HTTP handlers", () => {
  beforeEach(() => {
    invalidateCachedGcpToken();
    resetRateLimitsForTest();
    clearThoughtSignatureCacheForTest();
  });

  it("advertises vertex-* aliases first and supports alias lookup in /v1/models", async () => {
    const env = { PROXY_API_KEY: "proxy-key" };
    const req = new Request("https://proxy.example/v1/models", {
      headers: { Authorization: "Bearer proxy-key" },
    });
    const listRes = await handleListModels(req, { env });
    assert.equal(listRes.status, 200);
    const listData = (await listRes.json()) as {
      object: string;
      data: Array<{ id: string; vertex_model: string }>;
    };
    assert.equal(listData.object, "list");
    assert.deepEqual(
      listData.data.slice(0, 5).map((m) => m.id),
      ["vertex-neon", "vertex-helium", "vertex-argon", "vertex-carbon", "vertex-flash"]
    );

    const aliasRes = await handleGetModel(req, "vertex-neon", { env });
    assert.equal(aliasRes.status, 200);
    const aliasData = (await aliasRes.json()) as { id: string; vertex_model: string };
    assert.equal(aliasData.id, "vertex-neon");
    assert.equal(aliasData.vertex_model, "google/gemini-4-neon");

    const missingRes = await handleGetModel(req, "gpt-4o", { env });
    assert.equal(missingRes.status, 404);
  });

  it("returns 503 when no Vertex project ID can be resolved", async () => {
    const env = { PROXY_API_KEY: "proxy-key" };
    const req = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: {
        Authorization: "Bearer proxy-key",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "vertex-neon",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    const res = await handleChatCompletions(req, { env });
    assert.equal(res.status, 503);
    const payload = (await res.json()) as { error: { code: string } };
    assert.equal(payload.error.code, "vertex_project_not_configured");
  });

  it("rejects disallowed models and lists available vertex-* aliases", async () => {
    const env = { PROXY_API_KEY: "proxy-key", VERTEX_PROJECT_ID: TEST_PROJECT_ID };
    const req = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: {
        Authorization: "Bearer proxy-key",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "gpt-4o",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    const res = await handleChatCompletions(req, { env });
    assert.equal(res.status, 400);
    const payload = (await res.json()) as { error: { code: string; message: string } };
    assert.equal(payload.error.code, "model_not_allowed");
    assert.ok(payload.error.message.includes("vertex-neon"));
  });

  it("normalizes vertex-neon alias to google/gemini-4-neon, retries once on 401, and streams SSE", async () => {
    const saJson = generateTestServiceAccountJson();
    const env = {
      PROXY_API_KEY: "proxy-key",
      GCP_CREDENTIALS_JSON: saJson,
    };

    let tokenIndex = 0;
    let vertexCalls = 0;
    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url === "https://oauth2.googleapis.com/token") {
        tokenIndex += 1;
        return new Response(
          JSON.stringify({ access_token: `ya29.token-${tokenIndex}`, expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      assert.equal(
        url,
        `https://aiplatform.googleapis.com/v1beta1/projects/${TEST_PROJECT_ID}/locations/global/endpoints/openapi/chat/completions`
      );
      vertexCalls += 1;
      const authHeader = (init?.headers as Record<string, string>)?.Authorization;
      if (vertexCalls === 1) {
        assert.equal(authHeader, "Bearer ya29.token-1");
        return new Response(JSON.stringify({ error: "expired" }), { status: 401 });
      }

      assert.equal(authHeader, "Bearer ya29.token-2");
      const sentBody = JSON.parse(String(init?.body)) as {
        model: string;
        tools: Array<{ function: { parameters: { properties: { kind: { enum: string[] } } } } }>;
      };
      assert.equal(sentBody.model, "google/gemini-4-neon");
      assert.deepEqual(sentBody.tools[0].function.parameters.properties.kind.enum, ["ping"]);

      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(
            new TextEncoder().encode('data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')
          );
          controller.enqueue(new TextEncoder().encode("data: [DONE]\n\n"));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    };

    const req = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: {
        Authorization: "Bearer proxy-key",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: "vertex-neon",
        stream: true,
        messages: [{ role: "user", content: "ping" }],
        tools: [
          {
            type: "function",
            function: {
              name: "ping_tool",
              parameters: {
                type: "object",
                properties: { kind: { const: "ping" } },
              },
            },
          },
        ],
      }),
    });

    const res = await handleChatCompletions(req, { env, fetchImpl: mockFetch });
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("content-type"), "text/event-stream; charset=utf-8");
    assert.equal(res.headers.get("x-proxy-resolved-model"), "google/gemini-4-neon");
    assert.equal(res.headers.get("x-proxy-schema-fixes"), "1");
    assert.equal(vertexCalls, 2);
    assert.equal(tokenIndex, 2);
    const bodyText = await res.text();
    assert.ok(bodyText.includes('data: {"choices":[{"delta":{"content":"OK"}}]}'));
    assert.ok(bodyText.includes("data: [DONE]"));
  });

  it("aborts chunked bodies exceeding MAX_BODY_BYTES with 413 without buffering everything", async () => {
    const env = {
      PROXY_API_KEY: "proxy-key",
      VERTEX_PROJECT_ID: TEST_PROJECT_ID,
      MAX_BODY_BYTES: "2048",
    };
    let chunksPulled = 0;
    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        chunksPulled += 1;
        controller.enqueue(new Uint8Array(1500).fill(97));
        if (chunksPulled >= 10) controller.close();
      },
    });
    const req = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: "Bearer proxy-key", "Content-Type": "application/json" },
      body: stream,
      duplex: "half",
    } as RequestInit);

    const res = await handleChatCompletions(req, { env });
    assert.equal(res.status, 413);
    assert.ok(chunksPulled <= 3);
  });

  it("propagates client abort to upstream fetch and supports CORS OPTIONS preflight", async () => {
    const saJson = generateTestServiceAccountJson();
    const env = {
      PROXY_API_KEY: "proxy-key",
      GCP_CREDENTIALS_JSON: saJson,
      CORS_ALLOW_ORIGIN: "https://editor.example",
    };

    const optRes = handleOptions({ env });
    assert.equal(optRes.status, 204);
    assert.equal(optRes.headers.get("access-control-allow-origin"), "https://editor.example");

    let upstreamAborted = false;
    const mockFetch: typeof fetch = async (input, init) => {
      if (String(input) === "https://oauth2.googleapis.com/token") {
        return new Response(
          JSON.stringify({ access_token: "ya29.abort-test", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          upstreamAborted = true;
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        });
      });
    };

    const clientAc = new AbortController();
    const req = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: "Bearer proxy-key", "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "vertex-neon",
        messages: [{ role: "user", content: "hi" }],
      }),
      signal: clientAc.signal,
    });

    setTimeout(() => clientAc.abort(), 20);
    const res = await handleChatCompletions(req, { env, fetchImpl: mockFetch });
    assert.equal(upstreamAborted, true);
    assert.equal(res.status, 499);
    assert.equal(res.headers.get("access-control-allow-origin"), "https://editor.example");
  });

  it("captures thought_signature from SSE tool_calls and re-injects it (plus fallback for uncached calls)", async () => {
    const saJson = generateTestServiceAccountJson();
    const env = {
      PROXY_API_KEY: "proxy-key",
      GCP_CREDENTIALS_JSON: saJson,
    };

    const sentPayloads: Array<Record<string, unknown>> = [];
    const mockFetch: typeof fetch = async (input, init) => {
      if (String(input) === "https://oauth2.googleapis.com/token") {
        return new Response(
          JSON.stringify({ access_token: "ya29.sig-test", expires_in: 3600 }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }

      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      sentPayloads.push(body);

      if (sentPayloads.length === 1) {
        // Turn 1: Vertex returns SSE tool_call with real thought_signature split across chunks.
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(
              new TextEncoder().encode(
                'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_dyn_1","type":"function","function":{"name":"GetDynamicTools","arguments":"{}"},"extra_content":{"google":{"thought_signature":"REAL_SIG_BASE64_ABC"}}}]}}]}\n\n'
              )
            );
            controller.enqueue(new TextEncoder().encode("data: [DONE]\n\n"));
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }

      return new Response(
        JSON.stringify({ choices: [{ message: { role: "assistant", content: "Done!" } }] }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    };

    // Turn 1: stream response and consume it so tap stream caches call_dyn_1 -> REAL_SIG_BASE64_ABC.
    const req1 = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: "Bearer proxy-key", "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "vertex-neon",
        stream: true,
        messages: [{ role: "user", content: "list tools" }],
      }),
    });
    const res1 = await handleChatCompletions(req1, { env, fetchImpl: mockFetch });
    assert.equal(res1.status, 200);
    await res1.text();

    // Turn 2: Client (Cursor / Grok Build) replays assistant tool_calls WITHOUT extra_content,
    // including one cached call_dyn_1 and one uncached call_legacy_2.
    const req2 = new Request("https://proxy.example/v1/chat/completions", {
      method: "POST",
      headers: { Authorization: "Bearer proxy-key", "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "vertex-neon",
        messages: [
          { role: "user", content: "list tools" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_dyn_1",
                type: "function",
                function: { name: "GetDynamicTools", arguments: "{}" },
              },
            ],
          },
          { role: "tool", tool_call_id: "call_dyn_1", content: "[]" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              {
                id: "call_legacy_2",
                type: "function",
                function: { name: "ReadFile", arguments: "{}" },
              },
            ],
          },
          { role: "tool", tool_call_id: "call_legacy_2", content: "ok" },
        ],
      }),
    });
    const res2 = await handleChatCompletions(req2, { env, fetchImpl: mockFetch });
    assert.equal(res2.status, 200);
    assert.equal(res2.headers.get("x-proxy-thought-sig-fixes"), "2");

    const turn2Msgs = sentPayloads[1].messages as Array<{
      role: string;
      tool_calls?: Array<{ extra_content?: { google?: { thought_signature?: string } } }>;
    }>;
    assert.equal(
      turn2Msgs[1].tool_calls?.[0].extra_content?.google?.thought_signature,
      "REAL_SIG_BASE64_ABC"
    );
    assert.equal(
      turn2Msgs[3].tool_calls?.[0].extra_content?.google?.thought_signature,
      THOUGHT_SIGNATURE_FALLBACK
    );
  });
});
