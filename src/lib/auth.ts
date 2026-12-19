import crypto from "node:crypto";

export interface AuthResult {
  ok: boolean;
  status?: number;
  code?: string;
  message?: string;
}

function sha256Buffer(value: string): Buffer {
  return crypto.createHash("sha256").update(value, "utf8").digest();
}

export function constantTimeEqual(a: string, b: string): boolean {
  const hashA = sha256Buffer(a);
  const hashB = sha256Buffer(b);
  return crypto.timingSafeEqual(hashA, hashB);
}

export function extractBearerToken(headers: Headers): string | null {
  const auth = headers.get("authorization");
  if (auth) {
    const match = auth.match(/^Bearer\s+(.+)$/i);
    if (match && match[1].trim()) {
      return match[1].trim();
    }
  }

  const apiKeyHeader = headers.get("x-api-key");
  if (apiKeyHeader && apiKeyHeader.trim()) {
    return apiKeyHeader.trim();
  }

  return null;
}

export function verifyProxyAuth(
  headers: Headers,
  env: Record<string, string | undefined> = process.env
): AuthResult {
  const expectedKey = env.PROXY_API_KEY?.trim();
  if (!expectedKey) {
    return {
      ok: false,
      status: 503,
      code: "proxy_not_configured",
      message:
        "PROXY_API_KEY is not configured on this server. Add PROXY_API_KEY in App Secrets or environment variables.",
    };
  }

  const provided = extractBearerToken(headers);
  if (!provided) {
    return {
      ok: false,
      status: 401,
      code: "missing_api_key",
      message: "Missing Authorization: Bearer <key> header.",
    };
  }

  if (!constantTimeEqual(provided, expectedKey)) {
    return {
      ok: false,
      status: 401,
      code: "invalid_api_key",
      message: "Invalid API key.",
    };
  }

  return { ok: true };
}