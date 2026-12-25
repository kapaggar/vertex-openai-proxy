// Captures Gemini thought_signature values from Vertex AI tool_call responses
// (both SSE streaming and non-streaming) and re-injects them on subsequent turns
// when OpenAI-compatible clients (Cursor, Grok Build) strip extra_content.
// Falls back to Google's documented "skip_thought_signature_validator" sentinel
// when no cached signature exists (e.g. cold start, scale-out, or cross-model history).

export const THOUGHT_SIGNATURE_FALLBACK = "skip_thought_signature_validator";

const MAX_CACHE_ENTRIES = 4_096;
const CACHE_TTL_MS = 2 * 60 * 60 * 1_000; // 2 hours

interface CachedSignature {
  signature: string;
  expiresAtMs: number;
}

const signatureCache = new Map<string, CachedSignature>();

type JsonObject = Record<string, unknown>;

function isPlainObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function getNestedThoughtSignature(obj: unknown): string | null {
  if (!isPlainObject(obj)) return null;
  const extra = obj.extra_content;
  if (!isPlainObject(extra)) return null;
  const google = extra.google;
  if (!isPlainObject(google)) return null;
  const sig = google.thought_signature;
  return typeof sig === "string" && sig.length > 0 ? sig : null;
}

function withThoughtSignature(toolCall: JsonObject, signature: string): JsonObject {
  const existingExtra = isPlainObject(toolCall.extra_content) ? toolCall.extra_content : {};
  const existingGoogle = isPlainObject(existingExtra.google) ? existingExtra.google : {};
  return {
    ...toolCall,
    extra_content: {
      ...existingExtra,
      google: {
        ...existingGoogle,
        thought_signature: signature,
      },
    },
  };
}

export function recordThoughtSignature(
  toolCallId: string,
  signature: string,
  nowMs = Date.now()
): void {
  if (!toolCallId || !signature) return;
  // Refresh insertion order for LRU eviction.
  signatureCache.delete(toolCallId);
  signatureCache.set(toolCallId, {
    signature,
    expiresAtMs: nowMs + CACHE_TTL_MS,
  });

  if (signatureCache.size > MAX_CACHE_ENTRIES) {
    const oldestKey = signatureCache.keys().next().value;
    if (oldestKey !== undefined) {
      signatureCache.delete(oldestKey);
    }
  }
}

export function getCachedThoughtSignature(
  toolCallId: string,
  nowMs = Date.now()
): string | null {
  const entry = signatureCache.get(toolCallId);
  if (!entry) return null;
  if (entry.expiresAtMs <= nowMs) {
    signatureCache.delete(toolCallId);
    return null;
  }
  return entry.signature;
}

export function clearThoughtSignatureCacheForTest(): void {
  signatureCache.clear();
}

export function extractSignaturesFromCompletionJson(responseText: string, nowMs = Date.now()): number {
  let parsed: unknown;
  try {
    parsed = JSON.parse(responseText);
  } catch {
    return 0;
  }
  if (!isPlainObject(parsed) || !Array.isArray(parsed.choices)) {
    return 0;
  }

  let recorded = 0;
  for (const choice of parsed.choices) {
    if (!isPlainObject(choice) || !isPlainObject(choice.message)) continue;
    const msg = choice.message;
    const msgSig = getNestedThoughtSignature(msg);
    const toolCalls = msg.tool_calls;
    if (!Array.isArray(toolCalls)) continue;

    for (let i = 0; i < toolCalls.length; i += 1) {
      const tc = toolCalls[i];
      if (!isPlainObject(tc) || typeof tc.id !== "string" || !tc.id) continue;
      const sig = getNestedThoughtSignature(tc) ?? (i === 0 ? msgSig : null);
      if (sig) {
        recordThoughtSignature(tc.id, sig, nowMs);
        recorded += 1;
      }
    }
  }
  return recorded;
}

export function createSseSignatureTapStream(
  upstreamBody: ReadableStream<Uint8Array>
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder("utf-8");
  let lineBuffer = "";
  // Track per-choice, per-tool-call-index id & signature across SSE chunks.
  const idByKey = new Map<string, string>();
  const sigByKey = new Map<string, string>();

  function processLine(rawLine: string): void {
    const line = rawLine.trim();
    if (!line.startsWith("data:")) return;
    const dataStr = line.slice(5).trim();
    if (!dataStr || dataStr === "[DONE]") return;

    let parsed: unknown;
    try {
      parsed = JSON.parse(dataStr);
    } catch {
      return;
    }
    if (!isPlainObject(parsed) || !Array.isArray(parsed.choices)) return;

    for (const choice of parsed.choices) {
      if (!isPlainObject(choice)) continue;
      const choiceIdx = typeof choice.index === "number" ? choice.index : 0;
      const delta = isPlainObject(choice.delta) ? choice.delta : null;
      if (!delta) continue;

      const deltaMsgSig = getNestedThoughtSignature(delta);
      if (deltaMsgSig) {
        const key0 = `${choiceIdx}:0`;
        sigByKey.set(key0, deltaMsgSig);
        const id0 = idByKey.get(key0);
        if (id0) recordThoughtSignature(id0, deltaMsgSig);
      }

      if (!Array.isArray(delta.tool_calls)) continue;
      for (const tc of delta.tool_calls) {
        if (!isPlainObject(tc)) continue;
        const tcIdx = typeof tc.index === "number" ? tc.index : 0;
        const key = `${choiceIdx}:${tcIdx}`;
        if (typeof tc.id === "string" && tc.id) {
          idByKey.set(key, tc.id);
        }
        const sig = getNestedThoughtSignature(tc);
        if (sig) {
          sigByKey.set(key, sig);
        }
        const resolvedId = idByKey.get(key);
        const resolvedSig = sigByKey.get(key);
        if (resolvedId && resolvedSig) {
          recordThoughtSignature(resolvedId, resolvedSig);
        }
      }
    }
  }

  const tap = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      // Forward immediately with zero buffering delay.
      controller.enqueue(chunk);
      try {
        lineBuffer += decoder.decode(chunk, { stream: true });
        let nl = lineBuffer.indexOf("\n");
        while (nl !== -1) {
          const line = lineBuffer.slice(0, nl);
          lineBuffer = lineBuffer.slice(nl + 1);
          processLine(line);
          nl = lineBuffer.indexOf("\n");
        }
      } catch {
        // Never disrupt SSE delivery due to passive inspection errors.
      }
    },
    flush() {
      try {
        const tail = lineBuffer + decoder.decode();
        if (tail.trim()) {
          processLine(tail);
        }
      } catch {
        // Ignore trailing parse errors.
      }
    },
  });

  return upstreamBody.pipeThrough(tap);
}

export interface ThoughtSignatureInjectionResult {
  body: JsonObject;
  restoredFromCache: number;
  fallbackInjected: number;
}

export function injectThoughtSignatures(
  body: JsonObject,
  nowMs = Date.now()
): ThoughtSignatureInjectionResult {
  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    return { body, restoredFromCache: 0, fallbackInjected: 0 };
  }

  let restoredFromCache = 0;
  let fallbackInjected = 0;
  let modified = false;

  const nextMessages = body.messages.map((msg) => {
    if (
      !isPlainObject(msg) ||
      msg.role !== "assistant" ||
      !Array.isArray(msg.tool_calls) ||
      msg.tool_calls.length === 0
    ) {
      return msg;
    }

    let msgModified = false;
    const nextToolCalls = msg.tool_calls.map((tc) => {
      if (!isPlainObject(tc)) return tc;
      if (getNestedThoughtSignature(tc)) {
        return tc;
      }
      if (typeof tc.id === "string" && tc.id) {
        const cached = getCachedThoughtSignature(tc.id, nowMs);
        if (cached) {
          restoredFromCache += 1;
          msgModified = true;
          return withThoughtSignature(tc, cached);
        }
      }
      return tc;
    });

    // Vertex AI requires a thought_signature on the first functionCall part of each
    // assistant tool-call turn. If the client stripped it and it wasn't in our cache,
    // use Google's documented fallback sentinel so multi-turn agent loops succeed.
    const firstTc = nextToolCalls[0];
    if (isPlainObject(firstTc) && !getNestedThoughtSignature(firstTc)) {
      nextToolCalls[0] = withThoughtSignature(firstTc, THOUGHT_SIGNATURE_FALLBACK);
      fallbackInjected += 1;
      msgModified = true;
    }

    if (!msgModified) return msg;
    modified = true;
    return { ...msg, tool_calls: nextToolCalls };
  });

  if (!modified) {
    return { body, restoredFromCache: 0, fallbackInjected: 0 };
  }

  return {
    body: { ...body, messages: nextMessages },
    restoredFromCache,
    fallbackInjected,
  };
}
