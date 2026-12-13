import { redactCredentials } from "../memory/sanitize.mjs";
import { runHybridQuery } from "../intelligence/extractor.mjs";
import { VALID_CORPORA } from "./store.mjs";

const DEFAULT_MAX_CHARS = 360;
const DEFAULT_LIMIT = 8;
const MIN_LIMIT = 1;
const MAX_LIMIT = 20;
const MAX_QUERY_CHARS = 300;
const MIN_DAYS = 1;
const MAX_DAYS = 365;
const MIN_COSINE = 0.65;

const ALLOWED_SCOPES = new Set(["public", "owner"]);
const ALLOWED_MODES = new Set(["hybrid", "fts"]);
const ALLOWED_KINDS = new Set(["post", "card", "all"]);
const ALLOWED_CORPORA = new Set(VALID_CORPORA);

const SOURCE_RE = /^[A-Za-z0-9_./-]{1,96}$/u;
const PUBLIC_PEER_RE = /^peer_/iu;
const CONTROL_AND_BIDI_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F-\u009F\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;

function stripControlAndBidi(text) {
  return String(text).replace(CONTROL_AND_BIDI_RE, "");
}

function truncateText(text, maxChars) {
  if (text.length <= maxChars) return text;
  if (maxChars === 1) return text.slice(0, 1);
  return `${text.slice(0, maxChars - 1).trimEnd()}…`;
}

export function sanitizeVaultSvcText(text, maxChars = DEFAULT_MAX_CHARS) {
  if (text === null || text === undefined) return "";
  const cap = maxChars === null ? DEFAULT_MAX_CHARS : Math.floor(Number(maxChars));
  if (!Number.isFinite(cap) || cap <= 0) return "";
  const cleaned = redactCredentials(stripControlAndBidi(text)).replace(/\s+/g, " ").trim();
  return truncateText(cleaned, cap);
}

function badRequest(error) {
  return { status: 400, payload: { ok: false, error } };
}

function validateQuery(raw) {
  if (typeof raw !== "string") return { ok: false, error: "invalid_query" };
  const cleaned = stripControlAndBidi(raw).replace(/\s+/g, " ").trim();
  if (!cleaned || cleaned.length > MAX_QUERY_CHARS) {
    return { ok: false, error: "invalid_query" };
  }
  return { ok: true, value: cleaned };
}

function validateLimit(raw) {
  if (raw === undefined || raw === null) return { ok: true, value: DEFAULT_LIMIT };
  if (typeof raw !== "number" || !Number.isInteger(raw)) {
    return { ok: false, error: "invalid_limit" };
  }
  return { ok: true, value: Math.max(MIN_LIMIT, Math.min(MAX_LIMIT, raw)) };
}

function validateEnum(raw, allowed, defaultValue, errorCode) {
  if (raw === undefined || raw === null) return { ok: true, value: defaultValue };
  if (typeof raw !== "string" || !allowed.has(raw)) {
    return { ok: false, error: errorCode };
  }
  return { ok: true, value: raw };
}

function validateDays(raw) {
  if (raw === undefined || raw === null) return { ok: true, value: null };
  if (typeof raw !== "number" || !Number.isInteger(raw) || raw < MIN_DAYS || raw > MAX_DAYS) {
    return { ok: false, error: "invalid_days" };
  }
  return { ok: true, value: raw };
}

function hasInvalidSourcePath(raw) {
  return (
    !SOURCE_RE.test(raw) ||
    raw.includes("..") ||
    raw.startsWith("/") ||
    raw.endsWith("/") ||
    raw.includes("//")
  );
}

function validateSource(raw, scope) {
  if (raw === undefined || raw === null) return { ok: true, value: null };
  if (typeof raw !== "string" || hasInvalidSourcePath(raw)) {
    return { ok: false, error: "invalid_source" };
  }
  if (scope === "public" && PUBLIC_PEER_RE.test(raw)) {
    return { ok: false, error: "invalid_source" };
  }
  return { ok: true, value: raw };
}

function runValidators(validators) {
  const params = {};
  for (const [key, res] of validators) {
    if (!res.ok) return res;
    params[key] = res.value;
  }
  return { ok: true, params };
}

function validateSearchRequest(body, scope) {
  if (!ALLOWED_SCOPES.has(scope)) return { ok: false, error: "invalid_scope" };
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return { ok: false, error: "invalid_body" };
  }
  return runValidators([
    ["query", validateQuery(body.query)],
    ["limit", validateLimit(body.limit)],
    ["mode", validateEnum(body.mode, ALLOWED_MODES, "hybrid", "invalid_mode")],
    ["days", validateDays(body.days)],
    ["source", validateSource(body.source, scope)],
    ["corpus", validateEnum(body.corpus, ALLOWED_CORPORA, null, "invalid_corpus")],
    ["kind", validateEnum(body.kind, ALLOWED_KINDS, "all", "invalid_kind")],
  ]);
}

function resolveDocKinds(kind) {
  if (kind === "post") return ["post"];
  if (kind === "card") return ["card"];
  return ["card", "post"];
}

function pickHitSnippet(hit) {
  if (hit.doc_kind === "card") {
    return hit.concrete_mechanism || hit.verbatim_quote || hit.why_it_matters || "";
  }
  return hit.text_preview || hit.snippet || "";
}

function formatVaultSvcHit(hit) {
  const isCard = hit.doc_kind === "card";
  const postedAt = hit.posted_at || hit.extracted_at || null;
  return {
    id: sanitizeVaultSvcText(hit.entity_key),
    kind: isCard ? "card" : "post",
    source: sanitizeVaultSvcText(hit.source_slug),
    title: sanitizeVaultSvcText(hit.title),
    url: hit.permalink ? sanitizeVaultSvcText(hit.permalink) : null,
    posted_at: postedAt ? sanitizeVaultSvcText(postedAt) : null,
    snippet: sanitizeVaultSvcText(pickHitSnippet(hit)),
    truth_status: isCard ? hit.truth_status : null,
    cosine: Number.isFinite(hit.cosine) ? hit.cosine : null,
  };
}

function reconcileRerankedHits(reranked, stage1Hits) {
  if (!Array.isArray(reranked) || reranked.length === 0) return stage1Hits;
  const byId = new Map(stage1Hits.map((hit) => [hit.id, hit]));
  const out = [];
  const seen = new Set();
  for (const item of reranked) {
    const canonical = typeof item?.id === "string" ? byId.get(item.id) : null;
    if (!canonical || seen.has(canonical.id)) return stage1Hits;
    seen.add(canonical.id);
    out.push(canonical);
  }
  return out;
}

async function applyReranker(query, stage1Hits, rerankerFn) {
  if (typeof rerankerFn !== "function" || stage1Hits.length === 0) {
    return stage1Hits;
  }
  try {
    const candidates = stage1Hits.map((hit) => ({ ...hit }));
    const reranked = await rerankerFn(query, candidates);
    return reconcileRerankedHits(reranked, stage1Hits);
  } catch {
    return stage1Hits;
  }
}

export async function executeVaultSvcSearch(
  store,
  body,
  { scope = "public", apiKey = null, fetchImpl = fetch, rerankerFn = null } = {}
) {
  const validation = validateSearchRequest(body, scope);
  if (!validation.ok) return badRequest(validation.error);

  const startedAt = performance.now();
  const { query, limit, mode, days, source, corpus, kind } = validation.params;
  const resolvedApiKey = typeof apiKey === "string" && apiKey.trim() ? apiKey.trim() : null;
  const effectiveMode = mode === "hybrid" && !resolvedApiKey ? "fts" : mode;

  const result = await runHybridQuery(store, query, {
    top: limit,
    mode: effectiveMode,
    publicOnly: scope === "public",
    docKinds: resolveDocKinds(kind),
    sourceSlug: source,
    corpus,
    days,
    minCosine: MIN_COSINE,
    dedupCanonical: true,
    mmrEnabled: true,
    excludeBoilerplate: true,
    entityHardNegGate: true,
    trackUsage: false,
    apiKey: resolvedApiKey,
    fetchImpl,
  });

  const stage1Hits = result.hits.map(formatVaultSvcHit);
  const hits = await applyReranker(query, stage1Hits, rerankerFn);
  const elapsedMs = Math.round(performance.now() - startedAt);

  return {
    status: 200,
    payload: {
      ok: true,
      scope,
      mode_used: result.mode,
      elapsed_ms: elapsedMs,
      count: hits.length,
      hits,
    },
  };
}
