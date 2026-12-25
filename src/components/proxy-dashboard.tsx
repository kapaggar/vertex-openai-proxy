"use client";

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import {
  AlertCircle,
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  KeyRound,
  Play,
  RefreshCw,
  ShieldCheck,
  Terminal,
  Wrench,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { DEFAULT_GEMINI_MODELS, type ProxyHealthStatus } from "@/lib/config";
import { sanitizeToolParameters, totalSchemaFixes } from "@/lib/schema-sanitizer";

const SAMPLE_TOOL_SCHEMA = JSON.stringify(
  {
    $schema: "https://json-schema.org/draft/2020-12/schema",
    $defs: {
      FilePath: {
        type: "string",
        description: "Workspace-relative file path",
      },
    },
    oneOf: [
      {
        type: "object",
        additionalProperties: false,
        properties: {
          action: { const: "read_file" },
          path: { $ref: "#/$defs/FilePath" },
          encoding: { anyOf: [{ type: "string" }, { type: "null" }] },
        },
        required: ["action", "path"],
      },
      {
        type: "object",
        additionalProperties: false,
        properties: {
          action: { const: "list_dir" },
          path: { $ref: "#/$defs/FilePath" },
          recursive: { type: ["boolean", "null"] },
        },
        required: ["action", "path"],
      },
    ],
  },
  null,
  2
);

function CopyButton({
  value,
  label = "Copy",
  size = "sm",
}: {
  value: string;
  label?: string;
  size?: "sm" | "xs" | "icon-sm";
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  return (
    <Button
      type="button"
      variant="outline"
      size={size}
      onClick={handleCopy}
      className="gap-1.5 shrink-0"
    >
      {copied ? <Check className="size-3.5 text-emerald-600" /> : <Copy className="size-3.5" />}
      {size !== "icon-sm" && <span>{copied ? "Copied" : label}</span>}
    </Button>
  );
}

export function ProxyDashboard() {
  const [health, setHealth] = useState<ProxyHealthStatus | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const origin = useSyncExternalStore(
    () => () => {},
    () => window.location.origin,
    () => ""
  );

  const [testApiKey, setTestApiKey] = useState("");
  const [selectedModel, setSelectedModel] = useState(DEFAULT_GEMINI_MODELS[0].alias);
  const [testPrompt, setTestPrompt] = useState("Reply with exactly: VERTEX_PROXY_OK");
  const [testStream, setTestStream] = useState(false);
  const [testRunning, setTestRunning] = useState(false);
  const [testOutput, setTestOutput] = useState<{
    endpoint: string;
    status: number;
    latencyMs: number;
    resolvedModel: string | null;
    schemaFixes: string | null;
    body: string;
  } | null>(null);

  const [schemaInput, setSchemaInput] = useState(SAMPLE_TOOL_SCHEMA);

  const fetchHealth = useCallback(async (signal?: AbortSignal): Promise<ProxyHealthStatus> => {
    const res = await fetch("/api/health", { cache: "no-store", signal });
    if (!res.ok) {
      throw new Error(`Health endpoint returned HTTP ${res.status}`);
    }
    return (await res.json()) as ProxyHealthStatus;
  }, []);

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Failed to load proxy health.");
    } finally {
      setHealthLoading(false);
    }
  }, [fetchHealth]);

  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((data) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => {
        if (err instanceof Error && err.name === "AbortError") return;
        setHealthError(err instanceof Error ? err.message : "Failed to load proxy health.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setHealthLoading(false);
        }
      });
    return () => controller.abort();
  }, [fetchHealth]);

  const baseUrl = origin ? `${origin}/v1` : "https://<your-proxy-host>/v1";
  const allAliasesText = useMemo(
    () => DEFAULT_GEMINI_MODELS.map((m) => m.alias).join("\n"),
    []
  );

  const grokConfigToml = useMemo(
    () =>
      `[models]\ndefault = "${selectedModel}"\n\n` +
      DEFAULT_GEMINI_MODELS.map(
        (m) =>
          `[model.${m.alias}]\nmodel = "${m.alias}"\nbase_url = "${baseUrl}"\nname = "${m.label} (Vertex)"\nenv_key = "VERTEX_PROXY_API_KEY"\napi_backend = "chat_completions"`
      ).join("\n\n"),
    [baseUrl, selectedModel]
  );

  const curlModelsCmd = `curl -sS "${baseUrl}/models" \\
  -H "Authorization: Bearer $PROXY_API_KEY" | jq .`;

  const curlChatCmd = `curl -sS -N "${baseUrl}/chat/completions" \\
  -H "Authorization: Bearer $PROXY_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${selectedModel}",
    "stream": true,
    "messages": [{"role": "user", "content": "Say hello in one sentence."}]
  }'`;

  const saSetupCommands = `PROJECT_ID="YOUR_GCP_PROJECT_ID"
SA_NAME="vertex-gemini-proxy"
SA_EMAIL="\${SA_NAME}@\${PROJECT_ID}.iam.gserviceaccount.com"

# 1. Create dedicated least-privilege service account
gcloud iam service-accounts create "$SA_NAME" \\
  --project="$PROJECT_ID" \\
  --display-name="Vertex Gemini OpenAI Proxy"

# 2. Grant Vertex AI User role only
gcloud projects add-iam-policy-binding "$PROJECT_ID" \\
  --member="serviceAccount:\${SA_EMAIL}" \\
  --role="roles/aiplatform.user"

# 3. Mint a JSON key (project_id is embedded automatically)
gcloud iam service-accounts keys create /tmp/vertex-proxy-sa.json \\
  --iam-account="$SA_EMAIL"
base64 < /tmp/vertex-proxy-sa.json | tr -d '\\n'`;

  const dockerRunCommands = `# Build container image
docker build -t vertex-gemini-proxy .

# Run locally or on AWS ECS Fargate / App Runner
docker run --rm -p 8443:3000 \\
  -e PROXY_API_KEY="replace-with-strong-random-key" \\
  -e GCP_CREDENTIALS_JSON="$(base64 < /path/to/sa.json | tr -d '\\n')" \\
  -e VERTEX_LOCATION="global" \\
  vertex-gemini-proxy

# Keyless option on Google Cloud Run (uses attached service account metadata)
gcloud run deploy vertex-gemini-proxy \\
  --source . \\
  --region us-central1 \\
  --service-account "$SA_EMAIL" \\
  --set-env-vars "GCP_USE_METADATA_SERVER=true,VERTEX_PROJECT_ID=YOUR_GCP_PROJECT_ID,VERTEX_LOCATION=global" \\
  --set-secrets "PROXY_API_KEY=vertex-proxy-api-key:latest"`;

  const schemaPreview = useMemo(() => {
    try {
      const parsed = JSON.parse(schemaInput) as unknown;
      const result = sanitizeToolParameters(parsed);
      return {
        ok: true as const,
        output: JSON.stringify(result.parameters, null, 2),
        stats: result.stats,
        total: totalSchemaFixes(result.stats),
      };
    } catch (err) {
      return {
        ok: false as const,
        error: err instanceof Error ? err.message : "Invalid JSON",
      };
    }
  }, [schemaInput]);

  async function runProxyTest(kind: "models" | "chat") {
    setTestRunning(true);
    setTestOutput(null);
    const start = performance.now();
    const endpoint = kind === "models" ? "/v1/models" : "/v1/chat/completions";

    try {
      const headers: Record<string, string> = {};
      if (testApiKey.trim()) {
        headers.Authorization = `Bearer ${testApiKey.trim()}`;
      }
      if (kind === "chat") {
        headers["Content-Type"] = "application/json";
      }

      const res = await fetch(endpoint, {
        method: kind === "models" ? "GET" : "POST",
        headers,
        body:
          kind === "chat"
            ? JSON.stringify({
                model: selectedModel,
                stream: testStream,
                max_tokens: 64,
                messages: [{ role: "user", content: testPrompt }],
              })
            : undefined,
      });

      const latencyMs = Math.round(performance.now() - start);
      const rawText = await res.text();
      let formatted = rawText;
      try {
        formatted = JSON.stringify(JSON.parse(rawText), null, 2);
      } catch {
        // Keep raw text when response is not JSON.
      }

      setTestOutput({
        endpoint: `${kind === "models" ? "GET" : "POST"} ${endpoint}`,
        status: res.status,
        latencyMs,
        resolvedModel: res.headers.get("x-proxy-resolved-model"),
        schemaFixes: res.headers.get("x-proxy-schema-fixes"),
        body: formatted,
      });
    } catch (err) {
      setTestOutput({
        endpoint: `${kind === "models" ? "GET" : "POST"} ${endpoint}`,
        status: 0,
        latencyMs: Math.round(performance.now() - start),
        resolvedModel: null,
        schemaFixes: null,
        body: err instanceof Error ? err.message : "Network request failed.",
      });
    } finally {
      setTestRunning(false);
    }
  }

  return (
    <div className="min-h-screen bg-muted/30">
      <header className="border-b bg-background">
        <div className="mx-auto flex max-w-5xl flex-col gap-3 px-4 py-6 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2.5">
              <h1 className="text-xl font-semibold tracking-tight">
                Vertex Gemini OpenAI Bridge
              </h1>
              {healthLoading ? (
                <Badge variant="secondary">Checking status...</Badge>
              ) : health?.status === "ready" ? (
                <Badge className="bg-emerald-600 text-white hover:bg-emerald-600">
                  <CheckCircle2 className="size-3" />
                  Ready
                </Badge>
              ) : (
                <Badge
                  variant="outline"
                  className="border-amber-500/60 text-amber-700 dark:text-amber-400"
                >
                  <AlertCircle className="size-3" />
                  Unconfigured
                </Badge>
              )}
            </div>
            <p className="text-sm text-muted-foreground">
              HTTPS OpenAI-compatible proxy with clean <code className="font-mono text-xs">vertex-*</code> model aliases, automatic GCP OAuth2 refresh, and Vertex tool-schema sanitization.
            </p>
          </div>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => void loadHealth()}
            disabled={healthLoading}
            className="gap-1.5 self-start sm:self-center"
          >
            <RefreshCw className={`size-3.5 ${healthLoading ? "animate-spin" : ""}`} />
            Refresh Status
          </Button>
        </div>
      </header>

      <main className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-6 sm:px-6">
        {healthError && (
          <Alert variant="destructive">
            <AlertCircle className="size-4" />
            <AlertTitle>Unable to load proxy status</AlertTitle>
            <AlertDescription>{healthError}</AlertDescription>
          </Alert>
        )}

        {health && health.status !== "ready" && (
          <Alert className="border-amber-500/40 bg-amber-50/60 dark:bg-amber-950/20">
            <KeyRound className="size-4 text-amber-600" />
            <AlertTitle>Configure runtime secrets to enable forwarding</AlertTitle>
            <AlertDescription>
              All <code className="font-mono text-xs">/v1/*</code> routes fail closed until{" "}
              <code className="font-mono text-xs">PROXY_API_KEY</code> and{" "}
              <code className="font-mono text-xs">GCP_CREDENTIALS_JSON</code> are configured in your hosting environment.
            </AlertDescription>
          </Alert>
        )}

        {/* Security & Architecture Summary */}
        <div className="grid gap-4 sm:grid-cols-3">
          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="flex items-center gap-1.5">
                <ShieldCheck className="size-3.5" />
                Client Auth
              </CardDescription>
              <CardTitle className="text-base">Bearer Key Required</CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground">
              Constant-time check on <code className="font-mono">PROXY_API_KEY</code>; fails closed when unset.
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="flex items-center gap-1.5">
                <KeyRound className="size-3.5" />
                GCP OAuth2 Refresh
              </CardDescription>
              <CardTitle className="text-base">Automatic Token Minting</CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground">
              Caches short-lived Vertex tokens, refreshes 5 min early, and retries once on 401.
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardDescription className="flex items-center gap-1.5">
                <Wrench className="size-3.5" />
                Schema Sanitizer
              </CardDescription>
              <CardTitle className="text-base">Vertex-Safe Tools</CardTitle>
            </CardHeader>
            <CardContent className="text-xs text-muted-foreground">
              Rewrites <code className="font-mono">const</code>, root{" "}
              <code className="font-mono">oneOf</code>, and nullable unions before forwarding.
            </CardContent>
          </Card>
        </div>

        {/* Base URL + Model Aliases */}
        <div className="grid gap-6 lg:grid-cols-5">
          <Card className="lg:col-span-3">
            <CardHeader>
              <CardTitle className="text-base">Client Setup (Cursor &amp; Grok Build)</CardTitle>
              <CardDescription>
                Use the <code className="font-mono text-xs">vertex-*</code> aliases below so Cursor and Grok Build route requests through this proxy.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-1.5">
                <Label htmlFor="proxy-base-url" className="text-xs text-muted-foreground">
                  OpenAI-Compatible Base URL (no /chat/completions suffix)
                </Label>
                <div className="flex items-center gap-2">
                  <Input
                    id="proxy-base-url"
                    readOnly
                    value={baseUrl}
                    className="font-mono text-xs bg-muted/40"
                  />
                  <CopyButton value={baseUrl} />
                </div>
              </div>

              <Tabs defaultValue="cursor" className="space-y-3">
                <TabsList className="w-fit">
                  <TabsTrigger value="cursor">Cursor</TabsTrigger>
                  <TabsTrigger value="grok">Grok Build</TabsTrigger>
                </TabsList>

                <TabsContent value="cursor">
                  <ol className="list-decimal space-y-2 pl-5 text-sm text-muted-foreground">
                    <li>
                      Ensure the proxy endpoint is reachable over HTTPS without a browser sign-in redirect (all <code className="font-mono text-xs">/v1/*</code> routes stay locked behind <code className="font-mono text-xs">PROXY_API_KEY</code>).
                    </li>
                    <li>
                      In Settings -&gt; Models, enable{" "}
                      <span className="font-medium text-foreground">OpenAI API Key</span> and{" "}
                      <span className="font-medium text-foreground">Override OpenAI Base URL</span>.
                    </li>
                    <li>
                      Paste the Base URL above and enter your static{" "}
                      <code className="font-mono text-xs">PROXY_API_KEY</code> in the OpenAI API Key field.
                    </li>
                    <li>
                      Click <span className="font-medium text-foreground">+ Add Custom Model</span> and add{" "}
                      <code className="font-mono text-xs">vertex-neon</code>,{" "}
                      <code className="font-mono text-xs">vertex-hydrogen</code>,{" "}
                      <code className="font-mono text-xs">vertex-argon</code>,{" "}
                      <code className="font-mono text-xs">vertex-carbon</code>, or{" "}
                      <code className="font-mono text-xs">vertex-flash</code>. Select the{" "}
                      <code className="font-mono text-xs">vertex-*</code> entry in Chat rather than a built-in{" "}
                      <code className="font-mono text-xs">gemini-*</code> entry.
                    </li>
                  </ol>
                </TabsContent>

                <TabsContent value="grok" className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs text-muted-foreground">
                      Add to <code className="font-mono">~/.grok/config.toml</code>, export{" "}
                      <code className="font-mono">VERTEX_PROXY_API_KEY</code>, and verify with{" "}
                      <code className="font-mono">grok inspect</code>.
                    </span>
                    <CopyButton value={grokConfigToml} label="Copy TOML" size="xs" />
                  </div>
                  <pre className="max-h-56 overflow-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs">
                    {grokConfigToml}
                  </pre>
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>

          <Card className="lg:col-span-2">
            <CardHeader className="flex flex-row items-start justify-between gap-2 space-y-0">
              <div>
                <CardTitle className="text-base">Model Aliases</CardTitle>
                <CardDescription>
                  No &quot;gemini-&quot; or &quot;claude-&quot; in the name
                </CardDescription>
              </div>
              <CopyButton value={allAliasesText} label="Copy all" size="xs" />
            </CardHeader>
            <CardContent className="space-y-2.5">
              {DEFAULT_GEMINI_MODELS.map((model) => (
                <div
                  key={model.id}
                  className="flex items-center justify-between gap-2 rounded-lg border bg-background px-3 py-2"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-sm font-semibold">{model.alias}</span>
                      <Badge variant="secondary" className="font-mono text-[10px]">
                        1M ctx
                      </Badge>
                    </div>
                    <div className="flex items-center gap-1 truncate font-mono text-xs text-muted-foreground">
                      <ArrowRight className="size-3 shrink-0" />
                      <span className="truncate">{model.id}</span>
                    </div>
                  </div>
                  <CopyButton value={model.alias} size="icon-sm" />
                </div>
              ))}
            </CardContent>
          </Card>
        </div>

        {/* Interactive Tabs */}
        <Tabs defaultValue="test" className="space-y-4">
          <TabsList className="w-full justify-start sm:w-fit">
            <TabsTrigger value="test" className="gap-1.5">
              <Play className="size-3.5" />
              Test &amp; cURL
            </TabsTrigger>
            <TabsTrigger value="sanitizer" className="gap-1.5">
              <Wrench className="size-3.5" />
              Tool-Schema Sanitizer
            </TabsTrigger>
            <TabsTrigger value="deploy" className="gap-1.5">
              <Terminal className="size-3.5" />
              GCP Key &amp; Self-Hosting
            </TabsTrigger>
          </TabsList>

          {/* Tab 1: Test & cURL */}
          <TabsContent value="test" className="space-y-4">
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Authenticated Smoke Test</CardTitle>
                  <CardDescription>
                    Verify bearer auth on <code className="font-mono text-xs">/v1/models</code> or send a 64-token test completion using a <code className="font-mono text-xs">vertex-*</code> alias. Your key stays in memory only.
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="space-y-1.5">
                    <Label htmlFor="test-api-key">PROXY_API_KEY (Bearer Token)</Label>
                    <Input
                      id="test-api-key"
                      type="password"
                      autoComplete="off"
                      placeholder="Paste your PROXY_API_KEY to test"
                      value={testApiKey}
                      onChange={(e) => setTestApiKey(e.target.value)}
                    />
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="test-model">Model Alias</Label>
                    <select
                      id="test-model"
                      value={selectedModel}
                      onChange={(e) => setSelectedModel(e.target.value)}
                      className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 font-mono text-xs shadow-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      {DEFAULT_GEMINI_MODELS.map((m) => (
                        <option key={m.alias} value={m.alias}>
                          {m.alias} -&gt; {m.id}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1.5">
                    <Label htmlFor="test-prompt">Prompt</Label>
                    <Input
                      id="test-prompt"
                      value={testPrompt}
                      onChange={(e) => setTestPrompt(e.target.value)}
                    />
                  </div>

                  <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={testStream}
                      onChange={(e) => setTestStream(e.target.checked)}
                      className="rounded border-input"
                    />
                    Stream response (SSE)
                  </label>

                  <div className="flex flex-wrap gap-2">
                    <Button
                      type="button"
                      variant="outline"
                      disabled={testRunning}
                      onClick={() => void runProxyTest("models")}
                    >
                      Test GET /v1/models
                    </Button>
                    <Button
                      type="button"
                      disabled={testRunning}
                      onClick={() => void runProxyTest("chat")}
                    >
                      {testRunning ? "Sending..." : "Test Chat Completion"}
                    </Button>
                  </div>

                  {testOutput && (
                    <div className="space-y-2 rounded-lg border bg-muted/40 p-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-mono font-medium">{testOutput.endpoint}</span>
                        <div className="flex flex-wrap items-center gap-2">
                          {testOutput.resolvedModel && (
                            <Badge variant="outline" className="font-mono text-[10px]">
                              -&gt; {testOutput.resolvedModel}
                            </Badge>
                          )}
                          <Badge
                            variant={
                              testOutput.status >= 200 && testOutput.status < 300
                                ? "default"
                                : "destructive"
                            }
                          >
                            HTTP {testOutput.status || "ERR"}
                          </Badge>
                          <span className="font-mono text-muted-foreground">
                            {testOutput.latencyMs} ms
                          </span>
                        </div>
                      </div>
                      <pre className="max-h-64 overflow-auto rounded bg-background p-2.5 font-mono text-xs">
                        {testOutput.body}
                      </pre>
                    </div>
                  )}
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle className="text-base">cURL Verification</CardTitle>
                  <CardDescription>
                    Run from your terminal to verify alias discovery and SSE streaming.
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-muted-foreground">
                        1. List advertised aliases &amp; models
                      </span>
                      <CopyButton value={curlModelsCmd} size="xs" />
                    </div>
                    <pre className="overflow-x-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs">
                      {curlModelsCmd}
                    </pre>
                  </div>

                  <Separator />

                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-muted-foreground">
                        2. Streaming chat completion via alias
                      </span>
                      <CopyButton value={curlChatCmd} size="xs" />
                    </div>
                    <pre className="overflow-x-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs">
                      {curlChatCmd}
                    </pre>
                  </div>
                </CardContent>
              </Card>
            </div>
          </TabsContent>

          {/* Tab 2: Tool-Schema Sanitizer */}
          <TabsContent value="sanitizer">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Vertex Tool-Schema Sanitizer Preview</CardTitle>
                <CardDescription>
                  Vertex rejects JSON Schema <code className="font-mono text-xs">const</code>, root-level{" "}
                  <code className="font-mono text-xs">oneOf</code>/<code className="font-mono text-xs">anyOf</code>, and{" "}
                  <code className="font-mono text-xs">$schema</code> in agent tool definitions. Edit a tool{" "}
                  <code className="font-mono text-xs">function.parameters</code> schema below to inspect the automatic rewrite.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="space-y-1.5">
                    <Label htmlFor="schema-input">Incoming OpenAI Tool Parameters</Label>
                    <Textarea
                      id="schema-input"
                      value={schemaInput}
                      onChange={(e) => setSchemaInput(e.target.value)}
                      rows={16}
                      className="font-mono text-xs"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <Label>Sanitized Schema Sent to Vertex</Label>
                      {schemaPreview.ok && (
                        <Badge variant="secondary" className="font-mono text-[11px]">
                          {schemaPreview.total} fix{schemaPreview.total === 1 ? "" : "es"} applied
                        </Badge>
                      )}
                    </div>
                    {schemaPreview.ok ? (
                      <pre className="h-[346px] overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-xs">
                        {schemaPreview.output}
                      </pre>
                    ) : (
                      <Alert variant="destructive">
                        <AlertCircle className="size-4" />
                        <AlertTitle>Invalid JSON input</AlertTitle>
                        <AlertDescription>{schemaPreview.error}</AlertDescription>
                      </Alert>
                    )}
                  </div>
                </div>
                {schemaPreview.ok && (
                  <div className="flex flex-wrap gap-2 text-xs">
                    <Badge variant="outline">
                      const -&gt; enum: {schemaPreview.stats.constRewritten}
                    </Badge>
                    <Badge variant="outline">
                      root unions flattened: {schemaPreview.stats.rootUnionsFlattened}
                    </Badge>
                    <Badge variant="outline">
                      nullable unions simplified: {schemaPreview.stats.nullableUnionsSimplified}
                    </Badge>
                    <Badge variant="outline">
                      $ref inlined: {schemaPreview.stats.refsInlined}
                    </Badge>
                    <Badge variant="outline">
                      keywords stripped: {schemaPreview.stats.keywordsStripped}
                    </Badge>
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          {/* Tab 3: GCP Setup & Self-Hosting */}
          <TabsContent value="deploy" className="space-y-4">
            <Card>
              <CardHeader className="flex flex-row items-start justify-between gap-2 space-y-0">
                <div>
                  <CardTitle className="text-base">
                    1. Create a Least-Privilege GCP Service Account
                  </CardTitle>
                  <CardDescription>
                    Recommended over user ADC refresh tokens because service account keys do not expire with interactive logins and embed <code className="font-mono text-xs">project_id</code> automatically.
                  </CardDescription>
                </div>
                <CopyButton value={saSetupCommands} size="xs" />
              </CardHeader>
              <CardContent>
                <pre className="overflow-x-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs">
                  {saSetupCommands}
                </pre>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-start justify-between gap-2 space-y-0">
                <div>
                  <CardTitle className="text-base">
                    2. Self-Host on Docker, AWS ECS Fargate, or Google Cloud Run
                  </CardTitle>
                  <CardDescription>
                    Run the included multi-stage Dockerfile in your own AWS or GCP account behind HTTPS.
                  </CardDescription>
                </div>
                <CopyButton value={dockerRunCommands} size="xs" />
              </CardHeader>
              <CardContent>
                <pre className="overflow-x-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs">
                  {dockerRunCommands}
                </pre>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </main>
    </div>
  );
}
