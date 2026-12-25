export type EnvMap = Record<string, string | undefined>;

export interface GeminiModelInfo {
  id: string;
  alias: string;
  extraAliases: readonly string[];
  label: string;
  contextWindow: number;
  ownedBy: string;
  created: number;
}

export const DEFAULT_VERTEX_LOCATION = "global";
export const DEFAULT_VERTEX_API_VERSION = "v1beta1";

export const DEFAULT_GEMINI_MODELS: readonly GeminiModelInfo[] = [
  {
    id: "google/gemini-4-neon",
    alias: "vertex-neon",
    extraAliases: ["neon", "neon-4"],
    label: "Gemini 4 Neon",
    contextWindow: 1_048_576,
    ownedBy: "google-vertex",
    created: 1_767_225_600,
  },
  {
    id: "google/gemini-helium",
    alias: "vertex-helium",
    extraAliases: ["helium", "helium-4", "gemini-4-helium"],
    label: "Gemini Helium",
    contextWindow: 1_048_576,
    ownedBy: "google-vertex",
    created: 1_767_225_600,
  },
  {
    id: "google/gemini-4-argon",
    alias: "vertex-argon",
    extraAliases: ["argon", "argon-4"],
    label: "Gemini 4 Argon",
    contextWindow: 1_048_576,
    ownedBy: "google-vertex",
    created: 1_767_225_600,
  },
  {
    id: "google/gemini-4-carbon",
    alias: "vertex-carbon",
    extraAliases: ["carbon", "carbon-4"],
    label: "Gemini 4 Carbon",
    contextWindow: 1_048_576,
    ownedBy: "google-vertex",
    created: 1_767_225_600,
  },
  {
    id: "google/gemini-3.8-flash",
    alias: "vertex-flash",
    extraAliases: ["flash", "flash-3.8"],
    label: "Gemini 3.8 Flash",
    contextWindow: 1_048_576,
    ownedBy: "google-vertex",
    created: 1_767_225_600,
  },
] as const;

const PROJECT_ID_RE = /^[a-z][a-z0-9-]{4,28}[a-z0-9]$/;
const LOCATION_RE = /^(global|[a-z]+-[a-z]+[0-9]+)$/;
const MODEL_ID_RE = /^[a-z0-9._-]+\/[a-z0-9._-]+$/i;

export type VertexApiVersion = "v1" | "v1beta1";

export interface ProxyConfig {
  vertexProjectId: string | null;
  vertexLocation: string;
  vertexApiVersion: VertexApiVersion;
  allowedModels: GeminiModelInfo[];
  allowedModelMap: ReadonlyMap<string, GeminiModelInfo>;
  modelAliases: Record<string, string>;
  sanitizeToolSchemas: boolean;
  maxBodyBytes: number;
  upstreamTimeoutMs: number;
  rateLimitPerMinute: number;
  corsAllowOrigin: string | null;
}

export type GcpAuthMode =
  | "service_account"
  | "authorized_user"
  | "metadata_server"
  | "unconfigured"
  | "invalid";

export interface ProxyHealthStatus {
  status: "ready" | "unconfigured";
}

function parsePositiveInt(
  raw: string | undefined,
  fallback: number,
  min: number,
  max: number
): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed) || parsed < min || parsed > max) return fallback;
  return parsed;
}

function parseBool(raw: string | undefined, fallback: boolean): boolean {
  if (raw === undefined || raw === "") return fallback;
  const normalized = raw.trim().toLowerCase();
  if (normalized === "true" || normalized === "1" || normalized === "yes") return true;
  if (normalized === "false" || normalized === "0" || normalized === "no") return false;
  return fallback;
}

function parseCredentialsObject(raw: string | undefined): Record<string, unknown> | null {
  const trimmed = raw?.trim();
  if (!trimmed) return null;
  try {
    const jsonText = trimmed.startsWith("{")
      ? trimmed
      : Buffer.from(trimmed, "base64").toString("utf8");
    const parsed = JSON.parse(jsonText) as unknown;
    if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

function resolveVertexProjectId(env: EnvMap): string | null {
  const explicit = (env.VERTEX_PROJECT_ID || env.GOOGLE_CLOUD_PROJECT || "").trim();
  if (explicit && PROJECT_ID_RE.test(explicit)) {
    return explicit;
  }

  // Infer project ID from the bound GCP credentials JSON when no explicit override is set.
  const creds = parseCredentialsObject(env.GCP_CREDENTIALS_JSON);
  if (creds) {
    const fromCreds =
      (typeof creds.project_id === "string" ? creds.project_id : "") ||
      (typeof creds.quota_project_id === "string" ? creds.quota_project_id : "");
    const candidate = fromCreds.trim();
    if (candidate && PROJECT_ID_RE.test(candidate)) {
      return candidate;
    }
  }

  return null;
}

function formatModelLabel(id: string): string {
  const known = DEFAULT_GEMINI_MODELS.find((m) => m.id === id);
  if (known) return known.label;
  const slug = id.includes("/") ? id.split("/")[1] : id;
  return slug
    .split("-")
    .map((part) => (part ? part[0].toUpperCase() + part.slice(1) : ""))
    .join(" ");
}

function deriveAliasForModel(id: string): string {
  const known = DEFAULT_GEMINI_MODELS.find((m) => m.id === id);
  if (known) return known.alias;
  const slug = id.includes("/") ? id.split("/")[1] : id;
  const stripped = slug.replace(/^gemini-[0-9.]+-/, "");
  return `vertex-${stripped}`;
}

function computeConfigCacheKey(env: EnvMap): string {
  return [
    env.VERTEX_PROJECT_ID ?? "",
    env.GOOGLE_CLOUD_PROJECT ?? "",
    env.GCP_CREDENTIALS_JSON ?? "",
    env.VERTEX_LOCATION ?? "",
    env.GOOGLE_CLOUD_LOCATION ?? "",
    env.VERTEX_API_VERSION ?? "",
    env.ALLOWED_MODELS ?? "",
    env.MODEL_ALIASES_JSON ?? "",
    env.SANITIZE_TOOL_SCHEMAS ?? "",
    env.MAX_BODY_BYTES ?? "",
    env.UPSTREAM_TIMEOUT_MS ?? "",
    env.RATE_LIMIT_PER_MINUTE ?? "",
    env.CORS_ALLOW_ORIGIN ?? "",
  ].join("\0");
}

let cachedConfigKey: string | null = null;
let cachedConfigValue: ProxyConfig | null = null;

function buildProxyConfig(env: EnvMap): ProxyConfig {
  const vertexProjectId = resolveVertexProjectId(env);

  const rawLocation = (
    env.VERTEX_LOCATION ||
    env.GOOGLE_CLOUD_LOCATION ||
    DEFAULT_VERTEX_LOCATION
  ).trim();
  const vertexLocation = LOCATION_RE.test(rawLocation)
    ? rawLocation
    : DEFAULT_VERTEX_LOCATION;

  const rawApiVersion = (env.VERTEX_API_VERSION || DEFAULT_VERTEX_API_VERSION).trim();
  const vertexApiVersion: VertexApiVersion = rawApiVersion === "v1" ? "v1" : "v1beta1";

  const rawAllowed = env.ALLOWED_MODELS?.trim();
  let allowedModels: GeminiModelInfo[];
  if (rawAllowed) {
    const seen = new Set<string>();
    const ids = rawAllowed
      .split(",")
      .map((s) => s.trim())
      .filter((s) => {
        if (!MODEL_ID_RE.test(s) || seen.has(s)) return false;
        seen.add(s);
        return true;
      });
    allowedModels =
      ids.length > 0
        ? ids.map((id) => {
            const known = DEFAULT_GEMINI_MODELS.find((m) => m.id === id);
            return (
              known ?? {
                id,
                alias: deriveAliasForModel(id),
                extraAliases: [],
                label: formatModelLabel(id),
                contextWindow: 1_048_576,
                ownedBy: "google-vertex",
                created: 1_767_225_600,
              }
            );
          })
        : [...DEFAULT_GEMINI_MODELS];
  } else {
    allowedModels = [...DEFAULT_GEMINI_MODELS];
  }

  const allowedModelMap = new Map<string, GeminiModelInfo>();
  for (const model of allowedModels) {
    allowedModelMap.set(model.id, model);
  }

  // Build alias map without "gemini-" or "claude-" so editors route through the OpenAI override.
  const modelAliases: Record<string, string> = {};
  for (const model of allowedModels) {
    modelAliases[model.alias.toLowerCase()] = model.id;
    for (const extra of model.extraAliases) {
      modelAliases[extra.toLowerCase()] = model.id;
    }
  }

  const rawCustomAliases = env.MODEL_ALIASES_JSON?.trim();
  if (rawCustomAliases) {
    try {
      const parsed = JSON.parse(rawCustomAliases) as Record<string, unknown>;
      for (const [alias, target] of Object.entries(parsed)) {
        if (typeof target === "string" && allowedModelMap.has(target.trim())) {
          modelAliases[alias.trim().toLowerCase()] = target.trim();
        }
      }
    } catch {
      // Ignore malformed custom alias JSON rather than crashing requests.
    }
  }

  const rawCorsOrigin = env.CORS_ALLOW_ORIGIN?.trim() || "";
  const corsAllowOrigin = rawCorsOrigin.length > 0 ? rawCorsOrigin : null;

  return {
    vertexProjectId,
    vertexLocation,
    vertexApiVersion,
    allowedModels,
    allowedModelMap,
    modelAliases,
    sanitizeToolSchemas: parseBool(env.SANITIZE_TOOL_SCHEMAS, true),
    maxBodyBytes: parsePositiveInt(env.MAX_BODY_BYTES, 10 * 1024 * 1024, 1024, 50 * 1024 * 1024),
    upstreamTimeoutMs: parsePositiveInt(env.UPSTREAM_TIMEOUT_MS, 120_000, 5_000, 300_000),
    rateLimitPerMinute: parsePositiveInt(env.RATE_LIMIT_PER_MINUTE, 120, 1, 10_000),
    corsAllowOrigin,
  };
}

export function getProxyConfig(env: EnvMap = process.env): ProxyConfig {
  const key = computeConfigCacheKey(env);
  if (cachedConfigValue && cachedConfigKey === key) {
    return cachedConfigValue;
  }
  const built = buildProxyConfig(env);
  cachedConfigKey = key;
  cachedConfigValue = built;
  return built;
}

export function resolveModelId(rawModel: string, config: ProxyConfig): string {
  const key = rawModel.trim();
  const aliased = config.modelAliases[key.toLowerCase()];
  if (aliased) {
    return aliased;
  }
  if (!key.includes("/") && key.toLowerCase().startsWith("gemini-")) {
    return `google/${key}`;
  }
  return key;
}

export function getVertexChatCompletionsUrl(config: ProxyConfig): string {
  if (!config.vertexProjectId) {
    throw new Error("Vertex project ID is not configured.");
  }
  // Global uses aiplatform.googleapis.com; regional locations require <location>-aiplatform.googleapis.com.
  // Location is validated against LOCATION_RE to prevent SSRF via environment or request input.
  const host =
    config.vertexLocation === "global"
      ? "aiplatform.googleapis.com"
      : `${config.vertexLocation}-aiplatform.googleapis.com`;

  return `https://${host}/${config.vertexApiVersion}/projects/${encodeURIComponent(
    config.vertexProjectId
  )}/locations/${encodeURIComponent(
    config.vertexLocation
  )}/endpoints/openapi/chat/completions`;
}

export function detectGcpAuthMode(env: EnvMap = process.env): GcpAuthMode {
  const raw = env.GCP_CREDENTIALS_JSON?.trim();
  if (raw) {
    const parsed = parseCredentialsObject(raw);
    if (!parsed) return "invalid";
    if (
      parsed.type === "service_account" &&
      typeof parsed.client_email === "string" &&
      typeof parsed.private_key === "string"
    ) {
      return "service_account";
    }
    if (
      parsed.type === "authorized_user" &&
      typeof parsed.client_id === "string" &&
      typeof parsed.client_secret === "string" &&
      typeof parsed.refresh_token === "string"
    ) {
      return "authorized_user";
    }
    return "invalid";
  }

  if (parseBool(env.GCP_USE_METADATA_SERVER, false)) {
    return "metadata_server";
  }

  return "unconfigured";
}

export function getProxyHealthStatus(env: EnvMap = process.env): ProxyHealthStatus {
  const config = getProxyConfig(env);
  const proxyKeyConfigured = Boolean(env.PROXY_API_KEY?.trim());
  const gcpAuthMode = detectGcpAuthMode(env);
  const gcpCredentialsConfigured =
    gcpAuthMode === "service_account" ||
    gcpAuthMode === "authorized_user" ||
    gcpAuthMode === "metadata_server";
  const vertexProjectConfigured = Boolean(config.vertexProjectId);

  // Return only a minimal readiness indicator on unauthenticated health routes;
  // do not expose GCP project IDs, credential modes, or internal limits.
  return {
    status:
      proxyKeyConfigured && gcpCredentialsConfigured && vertexProjectConfigured
        ? "ready"
        : "unconfigured",
  };
}
