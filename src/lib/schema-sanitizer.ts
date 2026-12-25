export interface SchemaSanitizeStats {
  constRewritten: number;
  rootUnionsFlattened: number;
  nullableUnionsSimplified: number;
  keywordsStripped: number;
  refsInlined: number;
  payloadFieldsNormalized: number;
}

type JsonObject = Record<string, unknown>;

// JSON Schema keywords rejected by Vertex AI's OpenAI-compatible Gemini tool validator.
const STRIPPED_SCHEMA_KEYS = new Set([
  "$schema",
  "$id",
  "$comment",
  "propertyNames",
  "additionalProperties",
  "$defs",
  "definitions",
]);

// Top-level OpenAI Chat Completions fields not supported by Vertex AI's OpenAI endpoint.
const STRIPPED_PAYLOAD_KEYS = new Set([
  "store",
  "metadata",
  "service_tier",
  "prompt_cache_key",
  "safety_identifier",
  "prediction",
]);

function isPlainObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function inferJsonSchemaType(value: unknown): string | undefined {
  if (typeof value === "string") return "string";
  if (typeof value === "boolean") return "boolean";
  if (typeof value === "number") return Number.isInteger(value) ? "integer" : "number";
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  if (isPlainObject(value)) return "object";
  return undefined;
}

function isNullSchema(node: unknown): boolean {
  if (!isPlainObject(node)) return false;
  if (node.type === "null") return true;
  if ("const" in node && node.const === null) return true;
  if (Array.isArray(node.enum) && node.enum.length === 1 && node.enum[0] === null) return true;
  return false;
}

function collectLocalDefs(root: unknown): Map<string, JsonObject> {
  const defs = new Map<string, JsonObject>();
  if (!isPlainObject(root)) return defs;

  for (const containerKey of ["$defs", "definitions"] as const) {
    const container = root[containerKey];
    if (!isPlainObject(container)) continue;
    for (const [name, schema] of Object.entries(container)) {
      if (isPlainObject(schema)) {
        defs.set(`#/${containerKey}/${name}`, schema);
      }
    }
  }
  return defs;
}

function sanitizeSchemaNode(
  node: unknown,
  stats: SchemaSanitizeStats,
  defs: Map<string, JsonObject>,
  resolvingRefs: Set<string>,
  isRoot: boolean
): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => sanitizeSchemaNode(item, stats, defs, resolvingRefs, false));
  }
  if (!isPlainObject(node)) {
    return node;
  }

  // Inline local $ref pointers (#/$defs/Foo or #/definitions/Foo) with cycle protection.
  if (typeof node.$ref === "string") {
    const refTarget = defs.get(node.$ref);
    if (refTarget && !resolvingRefs.has(node.$ref)) {
      stats.refsInlined += 1;
      const nextSeen = new Set(resolvingRefs);
      nextSeen.add(node.$ref);
      const siblings: JsonObject = {};
      for (const [k, v] of Object.entries(node)) {
        if (k !== "$ref") siblings[k] = v;
      }
      const merged = { ...refTarget, ...siblings };
      return sanitizeSchemaNode(merged, stats, defs, nextSeen, isRoot);
    }
  }

  const working: JsonObject = {};
  for (const [key, value] of Object.entries(node)) {
    if (STRIPPED_SCHEMA_KEYS.has(key)) {
      stats.keywordsStripped += 1;
      continue;
    }
    working[key] = value;
  }

  // Vertex rejects JSON Schema "const"; convert to single-value "enum".
  if ("const" in working) {
    const constValue = working.const;
    delete working.const;
    working.enum = [constValue];
    if (!working.type) {
      const inferred = inferJsonSchemaType(constValue);
      if (inferred && inferred !== "null") {
        working.type = inferred;
      }
    }
    stats.constRewritten += 1;
  }

  // Convert type: ["string", "null"] -> type: "string", and multi-type arrays -> anyOf.
  if (Array.isArray(working.type)) {
    const nonNullTypes = working.type.filter(
      (t): t is string => typeof t === "string" && t !== "null"
    );
    if (nonNullTypes.length === 1) {
      working.type = nonNullTypes[0];
      stats.nullableUnionsSimplified += 1;
    } else if (nonNullTypes.length > 1) {
      delete working.type;
      working.anyOf = nonNullTypes.map((t) => ({ type: t }));
      stats.nullableUnionsSimplified += 1;
    } else {
      delete working.type;
      stats.nullableUnionsSimplified += 1;
    }
  }

  // Simplify nullable unions (anyOf/oneOf containing { type: "null" }).
  for (const unionKey of ["anyOf", "oneOf"] as const) {
    const branches = working[unionKey];
    if (Array.isArray(branches) && branches.length >= 2) {
      const nonNull = branches.filter((b) => !isNullSchema(b));
      if (nonNull.length < branches.length) {
        if (nonNull.length === 1 && isPlainObject(nonNull[0])) {
          // Merge raw branch BEFORE recursive child sanitization so children are only visited once.
          delete working[unionKey];
          const mergedBranch: JsonObject = { ...nonNull[0], ...working };
          stats.nullableUnionsSimplified += 1;
          return sanitizeSchemaNode(mergedBranch, stats, defs, resolvingRefs, isRoot);
        } else if (nonNull.length > 1) {
          working[unionKey] = nonNull;
          stats.nullableUnionsSimplified += 1;
        }
      }
    }
  }

  // Vertex rejects root-level oneOf/anyOf on function.parameters; flatten object variants into a single object schema.
  let skipChildPropertyRecursion = false;
  if (isRoot) {
    for (const unionKey of ["oneOf", "anyOf"] as const) {
      const branches = working[unionKey];
      if (Array.isArray(branches) && branches.length > 0) {
        const sanitizedBranches = branches.map((b) =>
          sanitizeSchemaNode(b, stats, defs, resolvingRefs, false)
        );
        const objectBranches = sanitizedBranches.filter(
          (b): b is JsonObject =>
            isPlainObject(b) && (b.type === "object" || isPlainObject(b.properties))
        );
        if (objectBranches.length === branches.length) {
          const mergedProps: JsonObject = isPlainObject(working.properties)
            ? (sanitizeSchemaNode(
                { type: "object", properties: working.properties },
                stats,
                defs,
                resolvingRefs,
                false
              ) as JsonObject).properties as JsonObject
            : {};
          let commonRequired: Set<string> | null = null;

          for (const sanitizedBranch of objectBranches) {
            if (isPlainObject(sanitizedBranch.properties)) {
              for (const [propName, propSchema] of Object.entries(sanitizedBranch.properties)) {
                const existing = mergedProps[propName];
                if (!existing) {
                  mergedProps[propName] = propSchema;
                } else if (
                  isPlainObject(existing) &&
                  isPlainObject(propSchema) &&
                  Array.isArray(existing.enum) &&
                  Array.isArray(propSchema.enum)
                ) {
                  const combined = [...existing.enum];
                  for (const item of propSchema.enum) {
                    if (!combined.includes(item)) {
                      combined.push(item);
                    }
                  }
                  mergedProps[propName] = { ...existing, enum: combined };
                }
              }
            }
            const reqList = Array.isArray(sanitizedBranch.required)
              ? sanitizedBranch.required.filter((r): r is string => typeof r === "string")
              : [];
            if (commonRequired === null) {
              commonRequired = new Set<string>(reqList);
            } else {
              const prev: Set<string> = commonRequired;
              const currentReq = new Set<string>(reqList);
              commonRequired = new Set<string>([...prev].filter((r) => currentReq.has(r)));
            }
          }

          delete working[unionKey];
          working.type = "object";
          working.properties = mergedProps;
          if (commonRequired && commonRequired.size > 0) {
            working.required = [...commonRequired];
          } else {
            delete working.required;
          }
          stats.rootUnionsFlattened += 1;
          skipChildPropertyRecursion = true;
        }
      }
    }
  }

  // Recursively sanitize child schemas (skipping properties if already sanitized during union flattening).
  if (!skipChildPropertyRecursion && isPlainObject(working.properties)) {
    const nextProps: JsonObject = {};
    for (const [propName, propSchema] of Object.entries(working.properties)) {
      nextProps[propName] = sanitizeSchemaNode(propSchema, stats, defs, resolvingRefs, false);
    }
    working.properties = nextProps;
  }

  // Ensure objects with properties declare type: "object" and prune dangling required names.
  if (isPlainObject(working.properties)) {
    if (!working.type) {
      working.type = "object";
    }
    if (Array.isArray(working.required)) {
      const propKeys = new Set(Object.keys(working.properties));
      const validRequired = working.required.filter(
        (r): r is string => typeof r === "string" && propKeys.has(r)
      );
      if (validRequired.length > 0) {
        working.required = validRequired;
      } else {
        delete working.required;
      }
    }
  }

  if (working.items !== undefined) {
    working.items = sanitizeSchemaNode(working.items, stats, defs, resolvingRefs, false);
  }

  for (const compositeKey of ["anyOf", "oneOf", "allOf"] as const) {
    if (Array.isArray(working[compositeKey])) {
      working[compositeKey] = working[compositeKey].map((item) =>
        sanitizeSchemaNode(item, stats, defs, resolvingRefs, false)
      );
    }
  }

  return working;
}

export function sanitizeToolParameters(parameters: unknown): {
  parameters: unknown;
  stats: SchemaSanitizeStats;
} {
  const stats: SchemaSanitizeStats = {
    constRewritten: 0,
    rootUnionsFlattened: 0,
    nullableUnionsSimplified: 0,
    keywordsStripped: 0,
    refsInlined: 0,
    payloadFieldsNormalized: 0,
  };
  const defs = collectLocalDefs(parameters);
  const sanitized = sanitizeSchemaNode(parameters, stats, defs, new Set<string>(), true);
  return { parameters: sanitized, stats };
}

function mergeStats(target: SchemaSanitizeStats, delta: SchemaSanitizeStats): void {
  target.constRewritten += delta.constRewritten;
  target.rootUnionsFlattened += delta.rootUnionsFlattened;
  target.nullableUnionsSimplified += delta.nullableUnionsSimplified;
  target.keywordsStripped += delta.keywordsStripped;
  target.refsInlined += delta.refsInlined;
  target.payloadFieldsNormalized += delta.payloadFieldsNormalized;
}

export function sanitizeChatCompletionBody(body: JsonObject): {
  body: JsonObject;
  stats: SchemaSanitizeStats;
} {
  const totalStats: SchemaSanitizeStats = {
    constRewritten: 0,
    rootUnionsFlattened: 0,
    nullableUnionsSimplified: 0,
    keywordsStripped: 0,
    refsInlined: 0,
    payloadFieldsNormalized: 0,
  };

  let modified = false;
  const nextBody: JsonObject = { ...body };

  // Strip unsupported top-level OpenAI fields (store, service_tier, prompt_cache_key, etc.).
  for (const key of STRIPPED_PAYLOAD_KEYS) {
    if (key in nextBody) {
      delete nextBody[key];
      totalStats.payloadFieldsNormalized += 1;
      modified = true;
    }
  }

  // Map max_completion_tokens -> max_tokens for clients like Grok Build & OpenAI SDK v4+/v5+.
  if ("max_completion_tokens" in nextBody) {
    if (!("max_tokens" in nextBody) || nextBody.max_tokens === undefined || nextBody.max_tokens === null) {
      nextBody.max_tokens = nextBody.max_completion_tokens;
    }
    delete nextBody.max_completion_tokens;
    totalStats.payloadFieldsNormalized += 1;
    modified = true;
  }

  // Normalize OpenAI "developer" role messages to "system" for Vertex AI compatibility.
  if (Array.isArray(nextBody.messages)) {
    let messagesChanged = false;
    const nextMessages = nextBody.messages.map((msg) => {
      if (isPlainObject(msg) && msg.role === "developer") {
        messagesChanged = true;
        totalStats.payloadFieldsNormalized += 1;
        return { ...msg, role: "system" };
      }
      return msg;
    });
    if (messagesChanged) {
      nextBody.messages = nextMessages;
      modified = true;
    }
  }

  // Sanitize response_format.json_schema if present (strip strict, sanitize schema).
  if (
    isPlainObject(nextBody.response_format) &&
    nextBody.response_format.type === "json_schema" &&
    isPlainObject(nextBody.response_format.json_schema)
  ) {
    const js = { ...nextBody.response_format.json_schema };
    let rfChanged = false;
    if ("strict" in js) {
      delete js.strict;
      totalStats.payloadFieldsNormalized += 1;
      rfChanged = true;
    }
    if ("schema" in js && js.schema !== undefined) {
      const { parameters, stats } = sanitizeToolParameters(js.schema);
      mergeStats(totalStats, stats);
      js.schema = parameters;
      rfChanged = true;
    }
    if (rfChanged) {
      nextBody.response_format = { ...nextBody.response_format, json_schema: js };
      modified = true;
    }
  }

  // Sanitize function tool parameter schemas and strip OpenAI-only function.strict.
  if (Array.isArray(nextBody.tools) && nextBody.tools.length > 0) {
    const nextTools = nextBody.tools.map((tool) => {
      if (!isPlainObject(tool) || tool.type !== "function" || !isPlainObject(tool.function)) {
        return tool;
      }
      const fn: JsonObject = { ...tool.function };
      let toolChanged = false;

      if ("strict" in fn) {
        delete fn.strict;
        totalStats.payloadFieldsNormalized += 1;
        toolChanged = true;
      }

      if ("parameters" in fn && fn.parameters !== undefined) {
        const { parameters, stats } = sanitizeToolParameters(fn.parameters);
        mergeStats(totalStats, stats);
        fn.parameters = parameters;
        toolChanged = true;
      }

      if (!toolChanged) return tool;
      modified = true;
      return { ...tool, function: fn };
    });

    if (modified) {
      nextBody.tools = nextTools;
    }
  }

  return {
    body: modified ? nextBody : body,
    stats: totalStats,
  };
}

export function totalSchemaFixes(stats: SchemaSanitizeStats): number {
  return (
    stats.constRewritten +
    stats.rootUnionsFlattened +
    stats.nullableUnionsSimplified +
    stats.keywordsStripped +
    stats.refsInlined +
    stats.payloadFieldsNormalized
  );
}
