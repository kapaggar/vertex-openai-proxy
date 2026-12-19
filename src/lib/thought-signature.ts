export const VERTEX_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator";

const MAX_CACHE_ENTRIES = 2_000;
const CACHE_TTL_MS = 2 * 60 * 60 * 1_000;

interface CacheEntry {
  signature: string;
  expiresAtMs: number;
}

const signatureCache = new Map<string, CacheEntry>();

export interface ThoughtSignatureStats {
  rehydrated: number;
  backfilledWithSentinel: number;
}

type JsonObject = Record<string, unknown>;

function isPlainObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function rememberThoughtSignature(
  toolCallId: string,
  signature: string,
  nowMs = Date.now()
): void {
  const id = toolCallId.trim();
  const sig = signature.trim();
  if (!id || !sig || sig === VERTEX_SKIP_THOUGHT_SIGNATURE) return;

  // Refresh insertion order for LRU-style eviction.
  signatureCache.delete(id);
  signatureCache.set(id, {
    signature: sig,
    expiresAtMs: nowMs + CACHE_TTL_MS,
  });

  if (signatureCache.size > MAX_CACHE_ENTRIES) {
    const oldestKey = signatureCache.keys().next().value;
    if (oldestKey !== undefined) {
      signatureCache.delete(oldestKey);
    }
  }
}

export function lookupThoughtSignature(
  toolCallId: string,
  nowMs = Date.now()
): string | undefined {
  const id = toolCallId.trim();
  if (!id) return undefined;
  const entry = signatureCache.get(id);
  if (!entry) return undefined;
  if (entry.expiresAtMs <= nowMs) {
    signatureCache.delete(id);
    return undefined;
  }
  return entry.signature;
}

export function resetThoughtSignatureCacheForTest(): void {
  signatureCache.clear();
}

function getExistingThoughtSignature(toolCall: JsonObject): string | undefined {
  const extra = toolCall.extra_content;
  if (!isPlainObject(extra)) return undefined;
  const google = extra.google;
  if (!isPlainObject(google)) return undefined;
  const sig = google.thought_signature;
  if (typeof sig === "string" && sig.trim()) {
    return sig.trim();
  }
  return undefined;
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

export function backfillThoughtSignatures(
  body: JsonObject,
  nowMs = Date.now()
): { body: JsonObject; stats: ThoughtSignatureStats } {
  const stats: ThoughtSignatureStats = {
    rehydrated: 0,
    backfilledWithSentinel: 0,
  };

  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    return { body, stats };
  }

  let messagesChanged = false;

  const nextMessages = body.messages.map((message) => {
    if (!isPlainObject(message) || message.role !== "assistant") {
      return message;
    }
    if (!Array.isArray(message.tool_calls) || message.tool_calls.length === 0) {
      return message;
    }

    let messageChanged = false;

    // Pass 1: preserve any incoming thought_signature, or rehydrate the real one from cache by tool_call.id.
    const pass1 = message.tool_calls.map((tc) => {
      if (!isPlainObject(tc)) return tc;
      if (getExistingThoughtSignature(tc)) return tc;
      const id = typeof tc.id === "string" ? tc.id : "";
      const cached = id ? lookupThoughtSignature(id, nowMs) : undefined;
      if (cached) {
        stats.rehydrated += 1;
        messageChanged = true;
        return withThoughtSignature(tc, cached);
      }
      return tc;
    });

    // Pass 2: Vertex requires a thought_signature on the first functionCall part of an assistant turn
    // (parallel calls only carry a real signature on index 0). If index 0 still lacks a signature
    // (e.g. cold start or cross-model history), inject Vertex's official skip sentinel on missing calls.
    const first = pass1[0];
    const firstHasSignature = isPlainObject(first) && Boolean(getExistingThoughtSignature(first));

    const finalToolCalls = firstHasSignature
      ? pass1
      : pass1.map((tc) => {
          if (!isPlainObject(tc) || getExistingThoughtSignature(tc)) {
            return tc;
          }
          stats.backfilledWithSentinel += 1;
          messageChanged = true;
          return withThoughtSignature(tc, VERTEX_SKIP_THOUGHT_SIGNATURE);
        });

    if (!messageChanged) {
      return message;
    }

    messagesChanged = true;
    return {
      ...message,
      tool_calls: finalToolCalls,
    };
  });

  if (!messagesChanged) {
    return { body, stats };
  }

  return {
    body: {
      ...body,
      messages: nextMessages,
    },
    stats,
  };
}

function captureFromToolCallsArray(
  toolCalls: unknown,
  choiceIndex: number,
  indexToId: Map<string, string>,
  indexToSig: Map<string, string>
): void {
  if (!Array.isArray(toolCalls)) return;

  for (let i = 0; i < toolCalls.length; i += 1) {
    const tc = toolCalls[i];
    if (!isPlainObject(tc)) continue;

    const slotIndex = typeof tc.index === "number" ? tc.index : i;
    const slotKey = `${choiceIndex}:${slotIndex}`;

    if (typeof tc.id === "string" && tc.id.trim()) {
      indexToId.set(slotKey, tc.id.trim());
    }
    const sig = getExistingThoughtSignature(tc);
    if (sig) {
      indexToSig.set(slotKey, sig);
    }

    const resolvedId = indexToId.get(slotKey);
    const resolvedSig = indexToSig.get(slotKey);
    if (resolvedId && resolvedSig) {
      rememberThoughtSignature(resolvedId, resolvedSig);
    }
  }
}

export function captureThoughtSignaturesFromResponseJson(payload: unknown): void {
  if (!isPlainObject(payload) || !Array.isArray(payload.choices)) return;
  const indexToId = new Map<string, string>();
  const indexToSig = new Map<string, string>();

  for (let c = 0; c < payload.choices.length; c += 1) {
    const choice = payload.choices[c];
    if (!isPlainObject(choice)) continue;
    const choiceIndex = typeof choice.index === "number" ? choice.index : c;
    if (isPlainObject(choice.message)) {
      captureFromToolCallsArray(choice.message.tool_calls, choiceIndex, indexToId, indexToSig);
    }
    if (isPlainObject(choice.delta)) {
      captureFromToolCallsArray(choice.delta.tool_calls, choiceIndex, indexToId, indexToSig);
    }
  }
}

// Streams upstream SSE bytes straight through without buffering while capturing any
// emitted tool_call thought_signatures in memory for subsequent turns.
export function tapSseStreamForThoughtSignatures(
  upstreamBody: ReadableStream<Uint8Array>
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder("utf-8");
  const indexToId = new Map<string, string>();
  const indexToSig = new Map<string, string>();
  let lineBuffer = "";

  const processLine = (rawLine: string) => {
    const trimmed = rawLine.trim();
    if (!trimmed.startsWith("data:")) return;
    const dataStr = trimmed.slice(5).trim();
    if (!dataStr || dataStr === "[DONE]") return;
    try {
      const parsed = JSON.parse(dataStr) as unknown;
      if (!isPlainObject(parsed) || !Array.isArray(parsed.choices)) return;
      for (let c = 0; c < parsed.choices.length; c += 1) {
        const choice = parsed.choices[c];
        if (!isPlainObject(choice)) continue;
        const choiceIndex = typeof choice.index === "number" ? choice.index : c;
        if (isPlainObject(choice.delta)) {
          captureFromToolCallsArray(choice.delta.tool_calls, choiceIndex, indexToId, indexToSig);
        }
        if (isPlainObject(choice.message)) {
          captureFromToolCallsArray(choice.message.tool_calls, choiceIndex, indexToId, indexToSig);
        }
      }
    } catch {
      // Never interrupt SSE forwarding if a partial or non-JSON line appears.
    }
  };

  const tap = new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) {
      controller.enqueue(chunk);
      try {
        lineBuffer += decoder.decode(chunk, { stream: true });
        const lines = lineBuffer.split(/\r?\n/);
        lineBuffer = lines.pop() ?? "";
        for (const line of lines) {
          processLine(line);
        }
      } catch {
        // Ignore decode errors during passive inspection.
      }
    },
    flush() {
      try {
        lineBuffer += decoder.decode();
        if (lineBuffer.trim()) {
          processLine(lineBuffer);
        }
      } catch {
        // Ignore trailing flush errors.
      }
    },
  });

  return upstreamBody.pipeThrough(tap);
}
