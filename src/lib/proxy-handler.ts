import {
  checkRateLimit,
  getAuthenticatedRateLimitKey,
  verifyProxyAuth,
} from "./auth";
import {
  getProxyConfig,
  getVertexChatCompletionsUrl,
  resolveModelId,
  type ProxyConfig,
} from "./config";
import { GcpAuthError, getGcpAccessToken, invalidateCachedGcpToken } from "./gcp-token";
import { sanitizeChatCompletionBody, totalSchemaFixes } from "./schema-sanitizer";
import {
  createSseSignatureTapStream,
  extractSignaturesFromCompletionJson,
  injectThoughtSignatures,
} from "./thought-signatures";

interface OpenAiErrorPayload {
  error: {
    message: string;
    type: string;
    code: string;
  };
}

function buildCorsHeaders(config: ProxyConfig): Record<string, string> {
  if (!config.corsAllowOrigin) {
    return {};
  }
  return {
    "Access-Control-Allow-Origin": config.corsAllowOrigin,
    "Access-Control-Allow-Headers": "Authorization, Content-Type, x-api-key",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    ...(config.corsAllowOrigin !== "*" ? { Vary: "Origin" } : {}),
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

export function handleOptions(deps: HandlerDeps = {}): Response {
  const config = getProxyConfig(deps.env ?? process.env);
  return new Response(null, {
    status: 204,
    headers: {
      ...buildCorsHeaders(config),
      "Access-Control-Max-Age": "86400",
    },
  });
}

export async function handleListModels(
  request: Request,
  deps: HandlerDeps = {}
): Promise<Response> {
  const env = deps.env ?? process.env;
  const config = getProxyConfig(env);
  const corsHeaders = buildCorsHeaders(config);

  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error",
      corsHeaders
    );
  }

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
        ...corsHeaders,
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
  const config = getProxyConfig(env);
  const corsHeaders = buildCorsHeaders(config);

  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error",
      corsHeaders
    );
  }

  const resolved = resolveModelId(requestedId, config);
  const found = config.allowedModelMap.get(resolved);
  if (!found) {
    return openAiError(
      `Model '${requestedId}' is not in the proxy allowlist.`,
      404,
      "model_not_found",
      "invalid_request_error",
      corsHeaders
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
        ...corsHeaders,
      },
    }
  );
}

function payloadTooLargeResponse(maxBytes: number, corsHeaders: Record<string, string>): Response {
  const limitMb = Math.max(1, Math.floor(maxBytes / (1024 * 1024)));
  return openAiError(
    `Request body exceeds the ${limitMb} MiB proxy limit.`,
    413,
    "payload_too_large",
    "invalid_request_error",
    corsHeaders
  );
}

async function readJsonBodyWithLimit(
  request: Request,
  maxBytes: number,
  corsHeaders: Record<string, string>
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; response: Response }> {
  const contentLength = request.headers.get("content-length");
  if (contentLength) {
    const declared = Number.parseInt(contentLength, 10);
    if (Number.isFinite(declared) && declared > maxBytes) {
      return { ok: false, response: payloadTooLargeResponse(maxBytes, corsHeaders) };
    }
  }

  let rawBytes: Uint8Array;
  if (request.body) {
    // Stream chunks and abort immediately if cumulative size exceeds maxBytes (prevents chunked OOM).
    const reader = request.body.getReader();
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel().catch(() => {});
          return { ok: false, response: payloadTooLargeResponse(maxBytes, corsHeaders) };
        }
        chunks.push(value);
      }
    } catch {
      return {
        ok: false,
        response: openAiError(
          "Failed to read request body.",
          400,
          "invalid_body",
          "invalid_request_error",
          corsHeaders
        ),
      };
    }

    if (chunks.length === 1) {
      rawBytes = chunks[0];
    } else {
      rawBytes = new Uint8Array(totalBytes);
      let offset = 0;
      for (const chunk of chunks) {
        rawBytes.set(chunk, offset);
        offset += chunk.byteLength;
      }
    }
  } else {
    const rawBuffer = await request.arrayBuffer();
    if (rawBuffer.byteLength > maxBytes) {
      return { ok: false, response: payloadTooLargeResponse(maxBytes, corsHeaders) };
    }
    rawBytes = new Uint8Array(rawBuffer);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder("utf-8").decode(rawBytes));
  } catch {
    return {
      ok: false,
      response: openAiError(
        "Request body must be valid JSON.",
        400,
        "invalid_json",
        "invalid_request_error",
        corsHeaders
      ),
    };
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return {
      ok: false,
      response: openAiError(
        "Request body must be a JSON object.",
        400,
        "invalid_json",
        "invalid_request_error",
        corsHeaders
      ),
    };
  }

  return { ok: true, data: parsed as Record<string, unknown> };
}

class UpstreamTimeoutError extends Error {
  readonly timeoutMs: number;

  constructor(timeoutMs: number) {
    super(`Vertex AI upstream timed out after ${Math.round(timeoutMs / 1000)}s before sending response headers.`);
    this.name = "UpstreamTimeoutError";
    this.timeoutMs = timeoutMs;
  }
}

function logProxyEvent(level: "info" | "warn" | "error", event: Record<string, unknown>): void {
  // Structured metadata only — never log prompt content, tool arguments, or secrets.
  const line = JSON.stringify({ severity: level.toUpperCase(), ...event });
  if (level === "error") {
    console.error(line);
  } else if (level === "warn") {
    console.warn(line);
  } else {
    console.log(line);
  }
}

function formatBytesMiB(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(2)} MiB`
    : `${Math.round(bytes / 1024)} KiB`;
}

async function forwardToVertex(
  url: string,
  payloadJson: string,
  accessToken: string,
  quotaProjectId: string | undefined,
  timeoutMs: number,
  clientSignal: AbortSignal | undefined,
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
  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onClientAbort = () => controller.abort();
  if (clientSignal) {
    if (clientSignal.aborted) {
      clearTimeout(timeout);
      controller.abort();
    } else {
      clientSignal.addEventListener("abort", onClientAbort, { once: true });
    }
  }

  try {
    return await fetchImpl(url, {
      method: "POST",
      headers,
      body: payloadJson,
      signal: controller.signal,
    });
  } catch (err) {
    if (timedOut) {
      throw new UpstreamTimeoutError(timeoutMs);
    }
    throw err;
  } finally {
    clearTimeout(timeout);
    if (clientSignal) {
      clientSignal.removeEventListener("abort", onClientAbort);
    }
  }
}

export async function handleChatCompletions(
  request: Request,
  deps: HandlerDeps = {}
): Promise<Response> {
  const env = deps.env ?? process.env;
  const fetchImpl = deps.fetchImpl ?? fetch;
  const config = getProxyConfig(env);
  const corsHeaders = buildCorsHeaders(config);

  const auth = verifyProxyAuth(request.headers, env);
  if (!auth.ok) {
    return openAiError(
      auth.message ?? "Unauthorized",
      auth.status ?? 401,
      auth.code ?? "unauthorized",
      auth.status === 503 ? "server_error" : "authentication_error",
      corsHeaders
    );
  }

  const rateKey = getAuthenticatedRateLimitKey(env);
  const rate = checkRateLimit(rateKey, config.rateLimitPerMinute);
  if (!rate.allowed) {
    return openAiError(
      "Rate limit exceeded. Retry shortly.",
      429,
      "rate_limit_exceeded",
      "rate_limit_error",
      { ...corsHeaders, "Retry-After": String(rate.retryAfterSeconds) }
    );
  }

  if (!config.vertexProjectId) {
    return openAiError(
      "Vertex GCP project ID is not configured. Set VERTEX_PROJECT_ID (or GOOGLE_CLOUD_PROJECT) or provide GCP_CREDENTIALS_JSON containing project_id / quota_project_id.",
      503,
      "vertex_project_not_configured",
      "server_error",
      corsHeaders
    );
  }

  const parsed = await readJsonBodyWithLimit(request, config.maxBodyBytes, corsHeaders);
  if (!parsed.ok) {
    return parsed.response;
  }

  const rawModel = parsed.data.model;
  if (typeof rawModel !== "string" || !rawModel.trim()) {
    return openAiError(
      "Missing required string field 'model'.",
      400,
      "missing_model",
      "invalid_request_error",
      corsHeaders
    );
  }

  const resolvedModelId = resolveModelId(rawModel, config);
  if (!config.allowedModelMap.has(resolvedModelId)) {
    const allowedAliases = config.allowedModels.map((m) => m.alias).join(", ");
    const allowedIds = [...config.allowedModelMap.keys()].join(", ");
    return openAiError(
      `Model '${rawModel.trim()}' is not allowlisted on this proxy. Use one of these aliases: ${allowedAliases} (canonical IDs: ${allowedIds}).`,
      400,
      "model_not_allowed",
      "invalid_request_error",
      corsHeaders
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

  const sigResult = injectThoughtSignatures(outgoingBody);
  outgoingBody = sigResult.body;
  const thoughtSigInjections = sigResult.restoredFromCache + sigResult.fallbackInjected;

  const vertexUrl = getVertexChatCompletionsUrl(config);
  const payloadJson = JSON.stringify(outgoingBody);
  const reqBytes = Buffer.byteLength(payloadJson, "utf8");
  const isStreamRequested = outgoingBody.stream === true;
  const messageCount = Array.isArray(outgoingBody.messages) ? outgoingBody.messages.length : 0;
  const toolCount = Array.isArray(outgoingBody.tools) ? outgoingBody.tools.length : 0;
  const baseLog = {
    component: "vertex-proxy",
    model: resolvedModelId,
    requestedModel: rawModel.trim(),
    location: config.vertexLocation,
    stream: isStreamRequested,
    reqBytes,
    messages: messageCount,
    tools: toolCount,
    schemaFixes: schemaFixCount,
    sigRestored: sigResult.restoredFromCache,
    sigFallback: sigResult.fallbackInjected,
  };
  const startedAt = Date.now();

  let tokenInfo;
  try {
    tokenInfo = await getGcpAccessToken({
      projectId: config.vertexProjectId,
      env,
      fetchImpl,
    });
  } catch (err) {
    if (err instanceof GcpAuthError) {
      logProxyEvent("error", { ...baseLog, event: "gcp_auth_error", status: err.status, code: err.code, elapsedMs: Date.now() - startedAt });
      return openAiError(err.message, err.status, err.code, "server_error", corsHeaders);
    }
    logProxyEvent("error", { ...baseLog, event: "gcp_auth_error", status: 502, code: "gcp_auth_error", elapsedMs: Date.now() - startedAt });
    return openAiError(
      "Failed to obtain a GCP access token for Vertex AI.",
      502,
      "gcp_auth_error",
      "server_error",
      corsHeaders
    );
  }

  let upstreamRes: Response;
  let retried401 = false;
  try {
    upstreamRes = await forwardToVertex(
      vertexUrl,
      payloadJson,
      tokenInfo.accessToken,
      tokenInfo.quotaProjectId,
      config.upstreamTimeoutMs,
      request.signal,
      fetchImpl
    );

    if (upstreamRes.status === 401) {
      retried401 = true;
      // Drain/cancel the failed response body before retrying so the underlying socket is released.
      await upstreamRes.body?.cancel().catch(() => {});
      const freshToken = await getGcpAccessToken({
        projectId: config.vertexProjectId,
        env,
        fetchImpl,
        forceRefresh: true,
        failedToken: tokenInfo.accessToken,
      });
      if (freshToken.accessToken === tokenInfo.accessToken) {
        invalidateCachedGcpToken();
      }
      upstreamRes = await forwardToVertex(
        vertexUrl,
        payloadJson,
        freshToken.accessToken,
        freshToken.quotaProjectId,
        config.upstreamTimeoutMs,
        request.signal,
        fetchImpl
      );
    }
  } catch (err) {
    const elapsedMs = Date.now() - startedAt;
    if (err instanceof GcpAuthError) {
      logProxyEvent("error", { ...baseLog, event: "gcp_auth_retry_error", status: err.status, code: err.code, elapsedMs, retried401 });
      return openAiError(err.message, err.status, err.code, "server_error", corsHeaders);
    }
    if (err instanceof UpstreamTimeoutError) {
      const sizeHint =
        reqBytes >= 800_000
          ? " Large un-compacted conversations can stall on Vertex AI global; try compacting or starting a new chat."
          : "";
      logProxyEvent("error", { ...baseLog, event: "upstream_timeout", status: 504, timeoutMs: err.timeoutMs, elapsedMs, retried401 });
      return openAiError(
        `${err.message} (model: ${resolvedModelId}, request: ${formatBytesMiB(reqBytes)}, stream: ${isStreamRequested}).${sizeHint}`,
        504,
        "upstream_timeout",
        "server_error",
        corsHeaders
      );
    }
    if (request.signal.aborted) {
      logProxyEvent("info", { ...baseLog, event: "client_aborted", status: 499, elapsedMs, retried401 });
      return openAiError(
        "Client closed the request before Vertex AI responded.",
        499,
        "client_closed_request",
        "invalid_request_error",
        corsHeaders
      );
    }
    logProxyEvent("error", {
      ...baseLog,
      event: "upstream_unreachable",
      status: 502,
      elapsedMs,
      retried401,
      errName: err instanceof Error ? err.name : "unknown",
    });
    return openAiError(
      "Failed to reach the Vertex AI upstream endpoint.",
      502,
      "upstream_unreachable",
      "server_error",
      corsHeaders
    );
  }

  const ttfbMs = Date.now() - startedAt;
  const upstreamContentType = upstreamRes.headers.get("content-type") || "application/json";
  const isEventStream = upstreamContentType.includes("text/event-stream");
  const rateHeaders = { "X-RateLimit-Remaining": String(rate.remaining) };

  logProxyEvent(upstreamRes.ok ? "info" : "warn", {
    ...baseLog,
    event: upstreamRes.ok ? "upstream_headers" : "upstream_error",
    status: upstreamRes.status,
    ttfbMs,
    sse: isEventStream,
    retried401,
  });

  if (upstreamRes.ok && isEventStream && upstreamRes.body) {
    const tappedStream = createSseSignatureTapStream(upstreamRes.body);
    return new Response(tappedStream, {
      status: upstreamRes.status,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
        "X-Proxy-Resolved-Model": resolvedModelId,
        "X-Proxy-Schema-Fixes": String(schemaFixCount),
        "X-Proxy-Thought-Sig-Fixes": String(thoughtSigInjections),
        ...rateHeaders,
        ...corsHeaders,
      },
    });
  }

  const responseText = await upstreamRes.text();
  if (upstreamRes.ok && upstreamContentType.includes("json")) {
    extractSignaturesFromCompletionJson(responseText);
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
      "X-Proxy-Thought-Sig-Fixes": String(thoughtSigInjections),
      ...rateHeaders,
      ...corsHeaders,
    },
  });
}
