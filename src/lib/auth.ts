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

interface RateLimitBucket {
  timestamps: number[];
}

const rateBuckets = new Map<string, RateLimitBucket>();

export interface RateLimitResult {
  allowed: boolean;
  remaining: number;
  retryAfterSeconds: number;
}

export function checkRateLimit(
  bucketKey: string,
  limitPerWindow: number,
  windowMs = 60_000,
  now = Date.now()
): RateLimitResult {
  const cutoff = now - windowMs;
  let bucket = rateBuckets.get(bucketKey);
  if (!bucket) {
    bucket = { timestamps: [] };
    rateBuckets.set(bucketKey, bucket);
  }

  bucket.timestamps = bucket.timestamps.filter((ts) => ts > cutoff);

  if (bucket.timestamps.length >= limitPerWindow) {
    const oldest = bucket.timestamps[0] ?? now;
    const retryAfterMs = Math.max(1_000, oldest + windowMs - now);
    return {
      allowed: false,
      remaining: 0,
      retryAfterSeconds: Math.ceil(retryAfterMs / 1_000),
    };
  }

  bucket.timestamps.push(now);

  if (rateBuckets.size > 128) {
    for (const [key, entry] of rateBuckets.entries()) {
      const latest = entry.timestamps[entry.timestamps.length - 1] ?? 0;
      if (latest <= cutoff) {
        rateBuckets.delete(key);
      }
    }
  }

  return {
    allowed: true,
    remaining: Math.max(0, limitPerWindow - bucket.timestamps.length),
    retryAfterSeconds: 0,
  };
}

export function resetRateLimitsForTest(): void {
  rateBuckets.clear();
}

// Key the rate limiter on the verified server secret rather than caller-controlled headers.
export function getAuthenticatedRateLimitKey(
  env: Record<string, string | undefined> = process.env
): string {
  const configuredKey = env.PROXY_API_KEY?.trim() || "unconfigured";
  return `key:${sha256Buffer(configuredKey).toString("hex").slice(0, 16)}`;
}
