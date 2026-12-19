import {
  checkRateLimit,
  getAuthenticatedRateLimitKey,
  verifyProxyAuth,
} from "./auth";
import {
  getProxyConfig,
  getVertexChatCompletionsUrl,
  resolveModelId,
} from "./config";
import { GcpAuthError, getGcpAccessToken, invalidateCachedGcpToken } from "./gcp-token";
import { sanitizeChatCompletionBody, totalSchemaFixes } from "./schema-sanitizer";
import {
  backfillThoughtSignatures,
  captureThoughtSignaturesFromResponseJson,
  tapSseStreamForThoughtSignatures,
} from "./thought-signature";

interface OpenAiErrorPayload {
  error: {
    message: string;
    type: string;
    code: string;
  };
}

function openAiError(
  message: string,
  status: number,
  code: string,
  type = "invalid_request_error",
  extraHeaders?: Record<string, string>
): Response {
  const payload: OpenAiErrorPayload = {
    error: { message, type, code },
  };
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

export interface HandlerDeps {
  env?: Record<string, string | undefined>;
  fetchImpl?: typeof fetch;
}

export async function handleListModels(
  request: Request,
  deps: HandlerDeps = {}
): Promise<Response> {
  const env = deps.env ?? process.env;
  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error"
    );
  }

  const config = getProxyConfig(env);
  // Advertise clean vertex-* aliases first (no "gemini-" substring so editors stay on the override),
  // followed by the canonical google/gemini-* Vertex IDs.
  const aliasEntries = config.allowedModels.map((model) => ({
    id: model.alias,
    object: "model",
    created: model.created,
    owned_by: model.ownedBy,
    context_window: model.contextWindow,
    vertex_model: model.id,
  }));
  const canonicalEntries = config.allowedModels.map((model) => ({
    id: model.id,
    object: "model",
    created: model.created,
    owned_by: model.ownedBy,
    context_window: model.contextWindow,
    vertex_model: model.id,
  }));

  return new Response(
    JSON.stringify({
      object: "list",
      data: [...aliasEntries, ...canonicalEntries],
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    }
  );
}

export async function handleGetModel(
  request: Request,
  requestedId: string,
  deps: HandlerDeps = {}
): Promise<Response> {
  const env = deps.env ?? process.env;
  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error"
    );
  }

  const config = getProxyConfig(env);
  const resolved = resolveModelId(requestedId, config);
  const found = config.allowedModels.find((m) => m.id === resolved);
  if (!found) {
    return openAiError(
      `Model '${requestedId}' is not in the proxy allowlist.`,
      404,
      "model_not_found"
    );
  }

  return new Response(
    JSON.stringify({
      id: requestedId,
      object: "model",
      created: found.created,
      owned_by: found.ownedBy,
      context_window: found.contextWindow,
      vertex_model: found.id,
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    }
  );
}

async function readJsonBodyWithLimit(
  request: Request,
  maxBytes: number
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; response: Response }> {
  const contentLength = request.headers.get("content-length");
  if (contentLength) {
    const declared = Number.parseInt(contentLength, 10);
    if (Number.isFinite(declared) && declared > maxBytes) {
      return {
        ok: false,
        response: openAiError(
          `Request body exceeds the ${Math.floor(maxBytes / (1024 * 1024))} MiB proxy limit.`,
          413,
          "payload_too_large"
        ),
      };
    }
  }

  const rawBuffer = await request.arrayBuffer();
  if (rawBuffer.byteLength > maxBytes) {
    return {
      ok: false,
      response: openAiError(
        `Request body exceeds the ${Math.floor(maxBytes / (1024 * 1024))} MiB proxy limit.`,
        413,
        "payload_too_large"
      ),
    };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder("utf-8").decode(rawBuffer));
  } catch {
    return {
      ok: false,
      response: openAiError("Request body must be valid JSON.", 400, "invalid_json"),
    };
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return {
      ok: false,
      response: openAiError("Request body must be a JSON object.", 400, "invalid_json"),
    };
  }

  return { ok: true, data: parsed as Record<string, unknown> };
}

async function forwardToVertex(
  url: string,
  payloadJson: string,
  accessToken: string,
  quotaProjectId: string | undefined,
  timeoutMs: number,
  fetchImpl: typeof fetch
): Promise<Response> {
  const headers: Record<string, string> = {
    Authorization: `Bearer ${accessToken}`,
    "Content-Type": "application/json",
  };
  if (quotaProjectId) {
    headers["x-goog-user-project"] = quotaProjectId;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchImpl(url, {
      method: "POST",
      headers,
      body: payloadJson,
      signal: controller.signal,
    });
  } finally {
    clearTimeout(timeout);
  }
}

export async function handleChatCompletions(
  request: Request,
  deps: HandlerDeps = {}
): Promise<Response> {
  const env = deps.env ?? process.env;
  const fetchImpl = deps.fetchImpl ?? fetch;

  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error"
    );
  }

  const config = getProxyConfig(env);
  const rateKey = getAuthenticatedRateLimitKey(env);
  const rate = checkRateLimit(rateKey, config.rateLimitPerMinute);
  if (!rate.allowed) {
    return openAiError(
      "Rate limit exceeded. Retry shortly.",
      429,
      "rate_limit_exceeded",
      "rate_limit_error",
      { "Retry-After": String(rate.retryAfterSeconds) }
    );
  }

  if (!config.vertexProjectId) {
    return openAiError(
      "Vertex GCP project ID is not configured. Set VERTEX_PROJECT_ID (or GOOGLE_CLOUD_PROJECT) or provide GCP_CREDENTIALS_JSON containing project_id / quota_project_id.",
      503,
      "vertex_project_not_configured",
      "server_error"
    );
  }

  const parsed = await readJsonBodyWithLimit(request, config.maxBodyBytes);
  if (!parsed.ok) {
    return parsed.response;
  }

  const rawModel = parsed.data.model;
  if (typeof rawModel !== "string" || !rawModel.trim()) {
    return openAiError("Missing required string field 'model'.", 400, "missing_model");
  }

  const resolvedModelId = resolveModelId(rawModel, config);
  const allowedIds = new Set(config.allowedModels.map((m) => m.id));
  if (!allowedIds.has(resolvedModelId)) {
    const allowedAliases = config.allowedModels.map((m) => m.alias).join(", ");
    return openAiError(
      `Model '${rawModel.trim()}' is not allowlisted on this proxy. Use one of these aliases: ${allowedAliases} (canonical IDs: ${[
        ...allowedIds,
      ].join(", ")}).`,
      400,
      "model_not_allowed"
    );
  }

  let outgoingBody: Record<string, unknown> = {
    ...parsed.data,
    model: resolvedModelId,
  };
  let schemaFixCount = 0;
  if (config.sanitizeToolSchemas) {
    const result = sanitizeChatCompletionBody(outgoingBody);
    outgoingBody = result.body;
    schemaFixCount = totalSchemaFixes(result.stats);
  }

  const thoughtSigResult = backfillThoughtSignatures(outgoingBody);
  outgoingBody = thoughtSigResult.body;
  const thoughtSigFixCount =
    thoughtSigResult.stats.rehydrated + thoughtSigResult.stats.backfilledWithSentinel;

  const vertexUrl = getVertexChatCompletionsUrl(config);
  const payloadJson = JSON.stringify(outgoingBody);

  let tokenInfo;
  try {
    tokenInfo = await getGcpAccessToken({
      projectId: config.vertexProjectId,
      env,
      fetchImpl,
    });
  } catch (err) {
    if (err instanceof GcpAuthError) {
      return openAiError(err.message, err.status, err.code, "server_error");
    }
    return openAiError(
      "Failed to obtain a GCP access token for Vertex AI.",
      502,
      "gcp_auth_error",
      "server_error"
    );
  }

  let upstreamRes: Response;
  try {
    upstreamRes = await forwardToVertex(
      vertexUrl,
      payloadJson,
      tokenInfo.accessToken,
      tokenInfo.quotaProjectId,
      config.upstreamTimeoutMs,
      fetchImpl
    );

    if (upstreamRes.status === 401) {
      invalidateCachedGcpToken();
      const freshToken = await getGcpAccessToken({
        projectId: config.vertexProjectId,
        env,
        fetchImpl,
        forceRefresh: true,
      });
      upstreamRes = await forwardToVertex(
        vertexUrl,
        payloadJson,
        freshToken.accessToken,
        freshToken.quotaProjectId,
        config.upstreamTimeoutMs,
        fetchImpl
      );
    }
  } catch (err) {
    const isAbort = err instanceof Error && err.name === "AbortError";
    return openAiError(
      isAbort
        ? "Vertex AI upstream timed out before sending response headers."
        : "Failed to reach the Vertex AI upstream endpoint.",
      isAbort ? 504 : 502,
      isAbort ? "upstream_timeout" : "upstream_unreachable",
      "server_error"
    );
  }

  const upstreamContentType = upstreamRes.headers.get("content-type") || "application/json";
  const isEventStream =
    upstreamContentType.includes("text/event-stream") || outgoingBody.stream === true;

  if (upstreamRes.ok && isEventStream && upstreamRes.body) {
    const tappedStream = tapSseStreamForThoughtSignatures(upstreamRes.body);
    return new Response(tappedStream, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
        "X-Proxy-Resolved-Model": resolvedModelId,
        "X-Proxy-Schema-Fixes": String(schemaFixCount),
        "X-Proxy-Thought-Sig-Fixes": String(thoughtSigFixCount),
      },
    });
  }

  const responseText = await upstreamRes.text();
  if (upstreamRes.ok && upstreamContentType.includes("json")) {
    try {
      captureThoughtSignaturesFromResponseJson(JSON.parse(responseText));
    } catch {
      // Ignore JSON parse errors on passive signature capture.
    }
  }
  return new Response(responseText, {
    status: upstreamRes.status,
    headers: {
      "Content-Type": upstreamContentType.includes("json")
        ? "application/json; charset=utf-8"
        : "text/plain; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Proxy-Resolved-Model": resolvedModelId,
      "X-Proxy-Schema-Fixes": String(schemaFixCount),
      "X-Proxy-Thought-Sig-Fixes": String(thoughtSigFixCount),
    },
  });
}
