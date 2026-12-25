import crypto from "node:crypto";

const CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform";
const DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token";
const METADATA_TOKEN_URL =
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";

// Refresh 5 minutes before expiry (about every 55 minutes for 1-hour GCP tokens).
const REFRESH_BUFFER_MS = 5 * 60 * 1_000;
const TOKEN_FETCH_TIMEOUT_MS = 15_000;

interface ServiceAccountCredentials {
  type: "service_account";
  client_email: string;
  private_key: string;
  token_uri?: string;
  project_id?: string;
}

interface AuthorizedUserCredentials {
  type: "authorized_user";
  client_id: string;
  client_secret: string;
  refresh_token: string;
  quota_project_id?: string;
  token_uri?: string;
}

type ParsedGcpCredentials = ServiceAccountCredentials | AuthorizedUserCredentials;

export interface GcpAccessToken {
  accessToken: string;
  expiresAtMs: number;
  quotaProjectId?: string;
  mode: "service_account" | "authorized_user" | "metadata_server";
}

export class GcpAuthError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(message: string, status = 503, code = "gcp_auth_error") {
    super(message);
    this.name = "GcpAuthError";
    this.status = status;
    this.code = code;
  }
}

interface CachedTokenEntry {
  cacheKey: string;
  token: GcpAccessToken;
}

interface InFlightRefreshEntry {
  cacheKey: string;
  replacingToken?: string;
  promise: Promise<GcpAccessToken>;
}

let cachedEntry: CachedTokenEntry | null = null;
let inFlightEntry: InFlightRefreshEntry | null = null;
let cachedParsedCredsRaw: string | null = null;
let cachedParsedCreds: ParsedGcpCredentials | null = null;

function base64UrlEncode(input: Buffer | string): string {
  const buf = typeof input === "string" ? Buffer.from(input, "utf8") : input;
  return buf.toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function computeCredentialCacheKey(rawCreds: string | undefined, useMetadata: boolean, projectId: string): string {
  if (rawCreds) {
    const digest = crypto.createHash("sha256").update(rawCreds, "utf8").digest("hex").slice(0, 16);
    return `creds:${digest}:${projectId}`;
  }
  if (useMetadata) {
    return `metadata:${projectId}`;
  }
  return `unconfigured:${projectId}`;
}

export function parseGcpCredentialsJson(raw: string): ParsedGcpCredentials {
  const trimmed = raw.trim();
  if (cachedParsedCredsRaw === trimmed && cachedParsedCreds) {
    return cachedParsedCreds;
  }

  let jsonText: string;
  try {
    jsonText = trimmed.startsWith("{")
      ? trimmed
      : Buffer.from(trimmed, "base64").toString("utf8");
  } catch {
    throw new GcpAuthError("GCP_CREDENTIALS_JSON is not valid JSON or base64.", 503, "gcp_credentials_invalid");
  }

  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(jsonText) as Record<string, unknown>;
  } catch {
    throw new GcpAuthError("GCP_CREDENTIALS_JSON could not be parsed as JSON.", 503, "gcp_credentials_invalid");
  }

  let result: ParsedGcpCredentials;
  if (parsed.type === "service_account") {
    if (typeof parsed.client_email !== "string" || typeof parsed.private_key !== "string") {
      throw new GcpAuthError(
        "Service account JSON is missing client_email or private_key.",
        503,
        "gcp_credentials_invalid"
      );
    }
    result = {
      type: "service_account",
      client_email: parsed.client_email,
      private_key: parsed.private_key.replace(/\\n/g, "\n"),
      token_uri: typeof parsed.token_uri === "string" ? parsed.token_uri : DEFAULT_TOKEN_URI,
      project_id: typeof parsed.project_id === "string" ? parsed.project_id : undefined,
    };
  } else if (parsed.type === "authorized_user") {
    if (
      typeof parsed.client_id !== "string" ||
      typeof parsed.client_secret !== "string" ||
      typeof parsed.refresh_token !== "string"
    ) {
      throw new GcpAuthError(
        "Authorized user ADC JSON is missing client_id, client_secret, or refresh_token.",
        503,
        "gcp_credentials_invalid"
      );
    }
    result = {
      type: "authorized_user",
      client_id: parsed.client_id,
      client_secret: parsed.client_secret,
      refresh_token: parsed.refresh_token,
      quota_project_id:
        typeof parsed.quota_project_id === "string" ? parsed.quota_project_id : undefined,
      token_uri: typeof parsed.token_uri === "string" ? parsed.token_uri : DEFAULT_TOKEN_URI,
    };
  } else {
    throw new GcpAuthError(
      "Unsupported GCP_CREDENTIALS_JSON type. Expected service_account or authorized_user.",
      503,
      "gcp_credentials_invalid"
    );
  }

  cachedParsedCredsRaw = trimmed;
  cachedParsedCreds = result;
  return result;
}

function assertAllowedTokenUri(uri: string | undefined): string {
  const candidate = uri || DEFAULT_TOKEN_URI;
  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    return DEFAULT_TOKEN_URI;
  }
  if (parsed.protocol !== "https:" || parsed.hostname !== "oauth2.googleapis.com") {
    throw new GcpAuthError(
      "GCP credentials token_uri must point to https://oauth2.googleapis.com.",
      503,
      "gcp_credentials_invalid"
    );
  }
  return parsed.toString();
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  fetchImpl: typeof fetch,
  timeoutMs = TOKEN_FETCH_TIMEOUT_MS
): Promise<Response> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetchImpl(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new GcpAuthError(
        "GCP token endpoint timed out while refreshing credentials.",
        504,
        "gcp_token_timeout"
      );
    }
    throw new GcpAuthError(
      "Failed to reach the GCP token endpoint while refreshing credentials.",
      502,
      "gcp_token_unreachable"
    );
  } finally {
    clearTimeout(timeout);
  }
}

function normalizeExpiresInSec(expiresIn: unknown): number {
  if (typeof expiresIn === "number" && Number.isFinite(expiresIn) && expiresIn > 60) {
    return expiresIn;
  }
  return 3_600;
}

export function createServiceAccountJwt(
  creds: ServiceAccountCredentials,
  nowSeconds = Math.floor(Date.now() / 1_000)
): string {
  const tokenUri = assertAllowedTokenUri(creds.token_uri);
  const header = base64UrlEncode(JSON.stringify({ alg: "RS256", typ: "JWT" }));
  const payload = base64UrlEncode(
    JSON.stringify({
      iss: creds.client_email,
      scope: CLOUD_PLATFORM_SCOPE,
      aud: tokenUri,
      iat: nowSeconds,
      exp: nowSeconds + 3_600,
    })
  );

  const signingInput = `${header}.${payload}`;
  try {
    const signer = crypto.createSign("RSA-SHA256");
    signer.update(signingInput);
    signer.end();
    const signature = base64UrlEncode(signer.sign(creds.private_key));
    return `${signingInput}.${signature}`;
  } catch {
    throw new GcpAuthError(
      "Failed to sign GCP service account JWT. Verify private_key is a valid RSA PEM key.",
      503,
      "gcp_credentials_invalid"
    );
  }
}

async function mintFromServiceAccount(
  creds: ServiceAccountCredentials,
  fetchImpl: typeof fetch,
  timeoutMs: number
): Promise<GcpAccessToken> {
  const tokenUri = assertAllowedTokenUri(creds.token_uri);
  const assertion = createServiceAccountJwt(creds);

  const body = new URLSearchParams({
    grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
    assertion,
  });

  const res = await fetchWithTimeout(
    tokenUri,
    {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: body.toString(),
    },
    fetchImpl,
    timeoutMs
  );

  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    throw new GcpAuthError(
      `GCP OAuth2 token exchange failed with HTTP ${res.status}. Verify the service account key is active.`,
      502,
      "gcp_token_exchange_failed"
    );
  }

  const data = (await res.json()) as { access_token?: string; expires_in?: number };
  if (!data.access_token) {
    throw new GcpAuthError("GCP OAuth2 response did not contain an access_token.", 502, "gcp_token_missing");
  }

  const expiresInSec = normalizeExpiresInSec(data.expires_in);
  return {
    accessToken: data.access_token,
    expiresAtMs: Date.now() + expiresInSec * 1_000,
    mode: "service_account",
  };
}

async function mintFromAuthorizedUser(
  creds: AuthorizedUserCredentials,
  defaultProjectId: string,
  fetchImpl: typeof fetch,
  timeoutMs: number
): Promise<GcpAccessToken> {
  const tokenUri = assertAllowedTokenUri(creds.token_uri);
  const body = new URLSearchParams({
    grant_type: "refresh_token",
    client_id: creds.client_id,
    client_secret: creds.client_secret,
    refresh_token: creds.refresh_token,
  });

  const res = await fetchWithTimeout(
    tokenUri,
    {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: body.toString(),
    },
    fetchImpl,
    timeoutMs
  );

  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    throw new GcpAuthError(
      `GCP ADC refresh failed with HTTP ${res.status}. Re-authenticate or switch to a GCP Service Account key.`,
      502,
      "gcp_token_refresh_failed"
    );
  }

  const data = (await res.json()) as { access_token?: string; expires_in?: number };
  if (!data.access_token) {
    throw new GcpAuthError("GCP ADC refresh response did not contain an access_token.", 502, "gcp_token_missing");
  }

  const expiresInSec = normalizeExpiresInSec(data.expires_in);
  return {
    accessToken: data.access_token,
    expiresAtMs: Date.now() + expiresInSec * 1_000,
    quotaProjectId: creds.quota_project_id || defaultProjectId,
    mode: "authorized_user",
  };
}

async function mintFromMetadataServer(
  fetchImpl: typeof fetch,
  timeoutMs: number
): Promise<GcpAccessToken> {
  const res = await fetchWithTimeout(
    METADATA_TOKEN_URL,
    {
      method: "GET",
      headers: { "Metadata-Flavor": "Google" },
    },
    fetchImpl,
    timeoutMs
  );

  if (!res.ok) {
    await res.body?.cancel().catch(() => {});
    throw new GcpAuthError(
      `GCP metadata server token request failed with HTTP ${res.status}.`,
      502,
      "gcp_metadata_failed"
    );
  }

  const data = (await res.json()) as { access_token?: string; expires_in?: number };
  if (!data.access_token) {
    throw new GcpAuthError("GCP metadata response did not contain an access_token.", 502, "gcp_token_missing");
  }

  const expiresInSec = normalizeExpiresInSec(data.expires_in);
  return {
    accessToken: data.access_token,
    expiresAtMs: Date.now() + expiresInSec * 1_000,
    mode: "metadata_server",
  };
}

export interface GetTokenOptions {
  projectId: string;
  env?: Record<string, string | undefined>;
  fetchImpl?: typeof fetch;
  forceRefresh?: boolean;
  /** If a request got 401 with this token, coalesce with any refresh that replaces it. */
  failedToken?: string;
  nowMs?: number;
  timeoutMs?: number;
}

export async function getGcpAccessToken(options: GetTokenOptions): Promise<GcpAccessToken> {
  const env = options.env ?? process.env;
  const fetchImpl = options.fetchImpl ?? fetch;
  const nowMs = options.nowMs ?? Date.now();
  const timeoutMs = options.timeoutMs ?? TOKEN_FETCH_TIMEOUT_MS;

  const rawCreds = env.GCP_CREDENTIALS_JSON?.trim();
  const useMetadata = env.GCP_USE_METADATA_SERVER?.trim().toLowerCase() === "true";
  const cacheKey = computeCredentialCacheKey(rawCreds, useMetadata, options.projectId);

  if (cachedEntry && cachedEntry.cacheKey === cacheKey) {
    const isFresh = cachedEntry.token.expiresAtMs - REFRESH_BUFFER_MS > nowMs;
    if (!options.forceRefresh && isFresh) {
      return cachedEntry.token;
    }
    // Anti-stampede: if another concurrent request already rotated past failedToken, reuse it.
    if (
      options.forceRefresh &&
      options.failedToken &&
      cachedEntry.token.accessToken !== options.failedToken &&
      isFresh
    ) {
      return cachedEntry.token;
    }
  }

  if (inFlightEntry && inFlightEntry.cacheKey === cacheKey) {
    if (!options.forceRefresh) {
      return inFlightEntry.promise;
    }
    if (options.failedToken && inFlightEntry.replacingToken === options.failedToken) {
      return inFlightEntry.promise;
    }
  }

  const refreshPromise = (async () => {
    if (rawCreds) {
      const parsed = parseGcpCredentialsJson(rawCreds);
      const token =
        parsed.type === "service_account"
          ? await mintFromServiceAccount(parsed, fetchImpl, timeoutMs)
          : await mintFromAuthorizedUser(parsed, options.projectId, fetchImpl, timeoutMs);
      cachedEntry = { cacheKey, token };
      return token;
    }

    if (useMetadata) {
      const token = await mintFromMetadataServer(fetchImpl, timeoutMs);
      cachedEntry = { cacheKey, token };
      return token;
    }

    throw new GcpAuthError(
      "GCP_CREDENTIALS_JSON is not configured. Add a GCP Service Account JSON key (with roles/aiplatform.user) in App Secrets or environment variables.",
      503,
      "gcp_not_configured"
    );
  })();

  const entry: InFlightRefreshEntry = {
    cacheKey,
    replacingToken: options.failedToken,
    promise: refreshPromise,
  };
  inFlightEntry = entry;
  try {
    return await refreshPromise;
  } finally {
    if (inFlightEntry === entry) {
      inFlightEntry = null;
    }
  }
}

export function invalidateCachedGcpToken(): void {
  cachedEntry = null;
  inFlightEntry = null;
  cachedParsedCredsRaw = null;
  cachedParsedCreds = null;
}
