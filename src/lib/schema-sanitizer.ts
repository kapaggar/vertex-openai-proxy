export interface SchemaSanitizeStats {
  constRewritten: number;
  rootUnionsFlattened: number;
  nullableUnionsSimplified: number;
  keywordsStripped: number;
}

type JsonObject = Record<string, unknown>;

const STRIPPED_KEYS = new Set(["$schema", "$id", "propertyNames"]);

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
  return isPlainObject(node) && node.type === "null" && Object.keys(node).length === 1;
}

function sanitizeSchemaNode(node: unknown, stats: SchemaSanitizeStats, isRoot: boolean): unknown {
  if (Array.isArray(node)) {
    return node.map((item) => sanitizeSchemaNode(item, stats, false));
  }
  if (!isPlainObject(node)) {
    return node;
  }

  let working: JsonObject = {};
  for (const [key, value] of Object.entries(node)) {
    if (STRIPPED_KEYS.has(key)) {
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

  // Convert type: ["string", "null"] -> type: "string" (avoid array type rejection on Vertex).
  if (Array.isArray(working.type)) {
    const nonNullTypes = working.type.filter((t) => t !== "null");
    if (nonNullTypes.length === 1 && typeof nonNullTypes[0] === "string") {
      working.type = nonNullTypes[0];
      stats.nullableUnionsSimplified += 1;
    }
  }

  // Simplify 2-branch nullable unions (anyOf/oneOf: [T, { type: "null" }]).
  for (const unionKey of ["anyOf", "oneOf"] as const) {
    const branches = working[unionKey];
    if (Array.isArray(branches) && branches.length === 2) {
      const nonNull = branches.filter((b) => !isNullSchema(b));
      if (nonNull.length === 1 && isPlainObject(nonNull[0])) {
        const sanitizedBranch = sanitizeSchemaNode(nonNull[0], stats, false);
        if (isPlainObject(sanitizedBranch)) {
          delete working[unionKey];
          working = { ...sanitizedBranch, ...working };
          stats.nullableUnionsSimplified += 1;
        }
      }
    }
  }

  // Vertex rejects root-level oneOf/anyOf on function.parameters; flatten object variants into a single object schema.
  if (isRoot) {
    for (const unionKey of ["oneOf", "anyOf"] as const) {
      const branches = working[unionKey];
      if (Array.isArray(branches) && branches.length > 0) {
        const objectBranches = branches.filter(
          (b): b is JsonObject => isPlainObject(b) && (b.type === "object" || isPlainObject(b.properties))
        );
        if (objectBranches.length === branches.length) {
          const mergedProps: JsonObject = isPlainObject(working.properties)
            ? { ...working.properties }
            : {};
          let commonRequired: Set<string> | null = null;

          for (const branch of objectBranches) {
            const sanitizedBranch = sanitizeSchemaNode(branch, stats, false);
            if (!isPlainObject(sanitizedBranch)) continue;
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
          }
          stats.rootUnionsFlattened += 1;
        }
      }
    }
  }

  // Recursively sanitize child schemas.
  if (isPlainObject(working.properties)) {
    const nextProps: JsonObject = {};
    for (const [propName, propSchema] of Object.entries(working.properties)) {
      nextProps[propName] = sanitizeSchemaNode(propSchema, stats, false);
    }
    working.properties = nextProps;
  }

  if (working.items !== undefined) {
    working.items = sanitizeSchemaNode(working.items, stats, false);
  }

  if (isPlainObject(working.additionalProperties)) {
    working.additionalProperties = sanitizeSchemaNode(working.additionalProperties, stats, false);
  }

  for (const compositeKey of ["anyOf", "oneOf", "allOf"] as const) {
    if (Array.isArray(working[compositeKey])) {
      working[compositeKey] = working[compositeKey].map((item) =>
        sanitizeSchemaNode(item, stats, false)
      );
    }
  }

  for (const defKey of ["$defs", "definitions"] as const) {
    if (isPlainObject(working[defKey])) {
      const nextDefs: JsonObject = {};
      for (const [defName, defSchema] of Object.entries(working[defKey])) {
        nextDefs[defName] = sanitizeSchemaNode(defSchema, stats, false);
      }
      working[defKey] = nextDefs;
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
  };
  const sanitized = sanitizeSchemaNode(parameters, stats, true);
  return { parameters: sanitized, stats };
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
  };

  if (!Array.isArray(body.tools) || body.tools.length === 0) {
    return { body, stats: totalStats };
  }

  const nextTools = body.tools.map((tool) => {
    if (!isPlainObject(tool) || tool.type !== "function" || !isPlainObject(tool.function)) {
      return tool;
    }
    const fn = tool.function;
    if (!("parameters" in fn) || fn.parameters === undefined) {
      return tool;
    }
    const { parameters, stats } = sanitizeToolParameters(fn.parameters);
    totalStats.constRewritten += stats.constRewritten;
    totalStats.rootUnionsFlattened += stats.rootUnionsFlattened;
    totalStats.nullableUnionsSimplified += stats.nullableUnionsSimplified;
    totalStats.keywordsStripped += stats.keywordsStripped;

    return {
      ...tool,
      function: {
        ...fn,
        parameters,
      },
    };
  });

  return {
    body: {
      ...body,
      tools: nextTools,
    },
    stats: totalStats,
  };
}

export function totalSchemaFixes(stats: SchemaSanitizeStats): number {
  return (
    stats.constRewritten +
    stats.rootUnionsFlattened +
    stats.nullableUnionsSimplified +
    stats.keywordsStripped
  );
}
