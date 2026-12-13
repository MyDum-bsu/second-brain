import { chmodSync, closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, unlinkSync, writeSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { openVault, sanitizeFtsQuery } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";
import { GOLDEN_BUCKETS, loadGoldenQueries } from "./schema.mjs";

export const DEFAULT_ABSTENTION_THRESHOLD = 0.65;
export const DEFAULT_TOP_K = 5;
export const DEFAULT_DOC_KINDS = Object.freeze(["card", "post"]);

const QUALITY_METRICS = Object.freeze([
  "recall_at_5",
  "mrr",
  "contradiction_recall_at_5",
  "abstention_accuracy",
]);
const LATENCY_METRICS = Object.freeze(["p50_latency_ms", "p95_latency_ms"]);
const OFFLINE_VECTOR_PROVIDER_SENTINEL = "offline-vector-provider-no-network";

function clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function roundNumber(value, digits = 6) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return null;
  return Number(Number(value).toFixed(digits));
}

export function bm25ToRelevance(score) {
  const n = Number(score);
  if (!Number.isFinite(n)) return 0;
  return clamp01(1 / (1 + Math.exp(n)));
}

export function nearestRankPercentile(values, percentile) {
  const nums = values.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  if (!nums.length) return null;
  const index = Math.max(0, Math.min(nums.length - 1, Math.ceil((Number(percentile) / 100) * nums.length) - 1));
  return nums[index];
}

export function computeQualityMetrics(rows) {
  const input = Array.isArray(rows) ? rows : [];
  const recallRows = input.filter((row) => row.expect_abstain !== true);
  const recallDenominator = recallRows.length;
  const recallHits = recallRows.filter((row) => Number.isFinite(Number(row.first_relevant_rank)) && Number(row.first_relevant_rank) >= 1 && Number(row.first_relevant_rank) <= 5).length;
  const reciprocalSum = recallRows.reduce((sum, row) => {
    const rank = Number(row.first_relevant_rank);
    return sum + (Number.isFinite(rank) && rank >= 1 && rank <= 5 ? 1 / rank : 0);
  }, 0);

  const contradictionRows = input.filter((row) => row.bucket === "contradiction_recall");
  const abstentionRows = input.filter((row) => row.bucket === "out_of_corpus");
  const latencies = input.map((row) => row.latency_ms).filter((value) => Number.isFinite(Number(value)));

  return {
    query_count: input.length,
    recall_at_5: recallDenominator ? recallHits / recallDenominator : null,
    mrr: recallDenominator ? reciprocalSum / recallDenominator : null,
    contradiction_recall_at_5: contradictionRows.length
      ? contradictionRows.filter((row) => row.contested_hit === true).length / contradictionRows.length
      : null,
    abstention_accuracy: abstentionRows.length
      ? abstentionRows.filter((row) => row.abstained === true).length / abstentionRows.length
      : null,
    p50_latency_ms: nearestRankPercentile(latencies, 50),
    p95_latency_ms: nearestRankPercentile(latencies, 95),
    pass_rate: input.length ? input.filter((row) => row.pass === true).length / input.length : null,
  };
}

function hitCardId(hit) {
  if (hit?.card_id) return String(hit.card_id);
  const key = String(hit?.entity_key || "");
  return key.startsWith("card:") ? key.slice(5) : null;
}

function hitMsgRef(hit) {
  const slug = hit?.source_slug ? String(hit.source_slug) : null;
  if (slug && hit?.msg_id !== null && hit?.msg_id !== undefined) {
    return `${slug}/${Number(hit.msg_id)}`;
  }
  const match = String(hit?.permalink || "").match(/(?:https?:\/\/t\.me\/)?([A-Za-z0-9_]+)\/([1-9][0-9]*)/);
  return match ? `${match[1]}/${match[2]}` : null;
}

function hitRelevance(hit) {
  return clamp01(hit?.relevance_score ?? hit?.score ?? 0);
}

function matchesExpectation(query, hit, abstentionThreshold) {
  const cardId = hitCardId(hit);
  if (cardId && query.expected_card_ids.includes(cardId)) return true;

  const msgRef = hitMsgRef(hit);
  if (msgRef && query.expected_msg_refs.includes(msgRef)) return true;

  const relevance = hitRelevance(hit);
  if (hit?.source_slug && query.expected_sources.includes(String(hit.source_slug)) && relevance >= abstentionThreshold) {
    return true;
  }

  const hasExplicitExpectations = query.expected_card_ids.length > 0 || query.expected_msg_refs.length > 0 || query.expected_sources.length > 0;
  return !hasExplicitExpectations && relevance >= abstentionThreshold;
}

export function evaluateHitsForQuery(query, hits, { abstentionThreshold = DEFAULT_ABSTENTION_THRESHOLD } = {}) {
  const topHits = (Array.isArray(hits) ? hits : []).slice(0, 5);
  const topScore = topHits.length > 0 ? hitRelevance(topHits[0]) : 0;
  const abstained = topHits.length === 0 || topScore < abstentionThreshold;

  let firstRelevantRank = null;
  let contestedHit = false;
  let rebuttalHit = false;
  topHits.forEach((hit, index) => {
    const rank = index + 1;
    const expected = matchesExpectation(query, hit, abstentionThreshold);
    if (expected && firstRelevantRank === null) firstRelevantRank = rank;
    const cardId = hitCardId(hit);
    const isExpectedContestedCard = hit?.doc_kind === "card"
      && hit?.truth_status === "contested"
      && (query.expected_card_ids.length === 0 || query.expected_card_ids.includes(cardId));
    if (isExpectedContestedCard) contestedHit = true;
    if (hit?.rebuttal_hit === true) rebuttalHit = true;
  });

  const recallHit = firstRelevantRank !== null;
  const pass = query.expect_abstain
    ? abstained
    : (query.require_contested ? (contestedHit || rebuttalHit) : recallHit);

  return {
    first_relevant_rank: firstRelevantRank,
    recall_hit: recallHit,
    contested_hit: contestedHit,
    rebuttal_hit: rebuttalHit,
    abstained,
    top_score: roundNumber(topScore, 6),
    pass,
  };
}

function validateVector(values, label) {
  if (!Array.isArray(values) || values.length === 0 || !values.every((value) => Number.isFinite(Number(value)))) {
    throw new Error(`EVAL_VECTOR_INVALID:${label}`);
  }
  return values.map(Number);
}

export function createStaticVectorProvider(mapping, { dimensions = 0 } = {}) {
  const vectors = new Map();
  for (const [query, values] of Object.entries(mapping || {})) {
    vectors.set(query, validateVector(values, query.slice(0, 80)));
  }
  return async function staticVectorProvider(query) {
    const key = String(query || "");
    if (vectors.has(key)) return [...vectors.get(key)];
    if (dimensions > 0) return Array.from({ length: dimensions }, () => 0);
    throw new Error(`EVAL_VECTOR_CACHE_MISS:${key.slice(0, 80)}`);
  };
}

export function loadVectorCache(filePath) {
  if (!existsSync(filePath)) {
    throw new Error(`EVAL_VECTOR_CACHE_NOT_FOUND:${filePath}`);
  }
  let parsed;
  try {
    parsed = JSON.parse(readFileSync(filePath, "utf8"));
  } catch (err) {
    throw new Error(`EVAL_VECTOR_CACHE_INVALID:json:${err.message}`);
  }
  const dimensions = Number(parsed?.dimensions);
  if (!Number.isInteger(dimensions) || dimensions <= 0) {
    throw new Error("EVAL_VECTOR_CACHE_INVALID:dimensions");
  }
  if (!parsed.vectors || typeof parsed.vectors !== "object" || Array.isArray(parsed.vectors)) {
    throw new Error("EVAL_VECTOR_CACHE_INVALID:vectors");
  }
  const vectors = {};
  for (const [query, values] of Object.entries(parsed.vectors)) {
    const vector = validateVector(values, query.slice(0, 80));
    if (vector.length !== dimensions) {
      throw new Error(`EVAL_VECTOR_CACHE_INVALID:dimension_mismatch:${query.slice(0, 80)}`);
    }
    vectors[query] = vector;
  }
  return { dimensions, vectors };
}

export function createVectorCacheProvider(cache) {
  const vectors = new Map(Object.entries(cache?.vectors || {}));
  return async function cachedVectorProvider(query) {
    const key = String(query || "");
    if (!vectors.has(key)) {
      throw new Error(`EVAL_VECTOR_CACHE_MISS:${key.slice(0, 80)}`);
    }
    return [...vectors.get(key)];
  };
}

function vectorProviderFetchAdapter(vectorProvider, fallbackFetch) {
  if (!vectorProvider) return fallbackFetch;
  return async function evalEmbeddingFetch(url, init = {}) {
    let text = "";
    try {
      const body = JSON.parse(String(init.body || "{}"));
      text = body?.content?.parts?.map((part) => part.text || "").join("") || "";
    } catch {
      text = "";
    }
    const values = validateVector(await vectorProvider(text), "query");
    return {
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values } }),
      text: async () => "",
    };
  };
}

const LEXICAL_STOPWORDS = new Set([
  "the", "and", "for", "with", "without", "from", "into", "that", "this", "what", "when", "which", "how", "are", "was", "were", "can", "could", "should", "would",
  "\u0447\u0442\u043e", "\u043a\u0430\u043a", "\u0434\u043b\u044f", "\u044d\u0442\u043e", "\u0438\u043b\u0438", "\u043f\u0440\u0438", "\u0431\u0435\u0437", "\u043d\u0430\u0434", "\u043f\u043e\u0434", "\u043f\u0440\u043e", "\u0447\u0435\u043c", "\u0432\u0441\u0435", "\u0435\u0449\u0435", "\u0443\u0436\u0435", "\u043e\u043d\u0438", "\u043e\u043d\u0430", "\u043c\u044b", "\u0432\u044b", "\u0442\u044b", "\u043d\u0435", "\u043d\u0430", "\u0438", "\u0441"
]);

function significantTokens(text) {
  const tokens = String(text || "").toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  return new Set(tokens
    .map((token) => token.replace(/^_+|_+$/g, ""))
    .filter((token) => token.length >= 3 && !LEXICAL_STOPWORDS.has(token)));
}

export function lexicalCoverageRatio(query, documentText) {
  const queryTokens = significantTokens(query);
  if (!queryTokens.size) return 0;
  const documentTokens = significantTokens(documentText);
  let matched = 0;
  for (const token of queryTokens) {
    if (documentTokens.has(token)) matched += 1;
  }
  return matched / queryTokens.size;
}

function lexicalRelevanceScores(store, query, docKinds, entityKeys) {
  const scores = new Map();
  const ftsQuery = sanitizeFtsQuery(query);
  if (!ftsQuery) return scores;
  const keys = [...new Set((entityKeys || []).filter(Boolean))];
  if (!keys.length) return scores;
  const clauses = ["vault_fts MATCH ?", `entity_key IN (${keys.map(() => "?").join(",")})`];
  const params = [ftsQuery, ...keys];
  if (Array.isArray(docKinds) && docKinds.length > 0) {
    clauses.push(`doc_kind IN (${docKinds.map(() => "?").join(",")})`);
    params.push(...docKinds);
  }
  params.push(keys.length);
  const rows = store.db.prepare(`
    SELECT entity_key, title_text, body_text, links_text, bm25(vault_fts) AS bm25_score
    FROM vault_fts
    WHERE ${clauses.join(" AND ")}
    ORDER BY bm25_score ASC
    LIMIT ?
  `).all(...params);
  for (const hit of rows) {
    const documentText = `${hit.title_text || ""}\n${hit.body_text || ""}\n${hit.links_text || ""}`;
    const coverage = lexicalCoverageRatio(query, documentText);
    scores.set(hit.entity_key, bm25ToRelevance(hit.bm25_score) * coverage);
  }
  return scores;
}

function slimHit(hit, relevanceScore) {
  return {
    entity_key: hit.entity_key || null,
    doc_kind: hit.doc_kind || null,
    source_slug: hit.source_slug || null,
    msg_id: hit.msg_id ?? null,
    card_id: hitCardId(hit),
    truth_status: hit.truth_status || null,
    permalink: hit.permalink || null,
    title: hit.title || null,
    score: roundNumber(hit.score, 8),
    fts_rank: hit.fts_rank ?? null,
    vec_rank: hit.vec_rank ?? null,
    cosine: hit.cosine ?? null,
    relevance_score: roundNumber(relevanceScore, 6),
  };
}

function expectedRebuttalIds(store, query) {
  const ids = new Set();
  for (const cardId of query.expected_card_ids || []) {
    const row = store.getCardById(cardId);
    if (!row || row.truth_status !== "contested") continue;
    let entries = [];
    try {
      entries = JSON.parse(row.contested_by || "[]");
    } catch {
      entries = [];
    }
    for (const entry of entries) {
      const id = typeof entry === "string" ? entry : entry?.card_id;
      if (id) ids.add(String(id));
    }
  }
  return ids;
}

async function executeEvalQuery(store, query, mode, options) {
  const start = Number(options.nowFn());
  const retrieval = await runHybridQuery(store, query.query, {
    top: options.topK,
    mode,
    docKinds: options.docKinds,
    model: options.embedModel,
    apiKey: options.apiKey,
    fetchImpl: mode === "hybrid" ? options.hybridFetchImpl : options.fetchImpl,
  });
  const end = Number(options.nowFn());

  if (mode === "hybrid" && retrieval.mode !== "hybrid") {
    throw new Error(`EVAL_EMBEDDING_UNAVAILABLE:${retrieval.fallback_reason || "query_vector_missing"}`);
  }

  const lexicalScores = lexicalRelevanceScores(store, query.query, options.docKinds, retrieval.hits.map((hit) => hit.entity_key));
  const rebuttalIds = query.require_contested ? expectedRebuttalIds(store, query) : new Set();
  const hits = retrieval.hits.map((hit) => {
    const lexical = lexicalScores.get(hit.entity_key) || 0;
    const vector = hit.cosine === null || hit.cosine === undefined ? 0 : clamp01(hit.cosine);
    const relevanceScore = Math.max(lexical, vector);
    const slim = slimHit(hit, relevanceScore);
    if (slim.card_id && rebuttalIds.has(slim.card_id)) slim.rebuttal_hit = true;
    return slim;
  });
  const judgment = evaluateHitsForQuery(query, hits, { abstentionThreshold: options.abstentionThreshold });

  return {
    id: query.id,
    bucket: query.bucket,
    query: query.query,
    notes: query.notes,
    require_contested: query.require_contested,
    expect_abstain: query.expect_abstain,
    latency_ms: roundNumber(Math.max(0, end - start), 3),
    retrieval_mode: retrieval.mode,
    ...judgment,
    hits,
  };
}

function summarizeRows(rows) {
  const buckets = {};
  for (const bucket of GOLDEN_BUCKETS) {
    buckets[bucket] = computeQualityMetrics(rows.filter((row) => row.bucket === bucket));
  }
  return {
    overall: computeQualityMetrics(rows),
    buckets,
  };
}

function metricComparison(ftsMetrics, hybridMetrics, key, deltaKey) {
  const fts = ftsMetrics?.[key] ?? null;
  const hybrid = hybridMetrics?.[key] ?? null;
  return {
    fts,
    hybrid,
    [deltaKey]: fts === null || hybrid === null ? null : (hybrid - fts) * (deltaKey === "delta_pp" ? 100 : 1),
  };
}

function buildAblation(ftsRows, hybridRows, ftsMetrics, hybridMetrics) {
  const metrics = {};
  for (const key of QUALITY_METRICS) {
    metrics[key] = metricComparison(ftsMetrics, hybridMetrics, key, "delta_pp");
  }
  for (const key of LATENCY_METRICS) {
    metrics[key] = metricComparison(ftsMetrics, hybridMetrics, key, "delta_ms");
  }

  const ftsById = new Map(ftsRows.map((row) => [row.id, row]));
  const hybridById = new Map(hybridRows.map((row) => [row.id, row]));
  const ids = [...new Set([...ftsById.keys(), ...hybridById.keys()])];
  const perQuery = ids.map((id) => {
    const fts = ftsById.get(id);
    const hybrid = hybridById.get(id);
    return {
      id,
      bucket: (fts || hybrid)?.bucket || null,
      query: (fts || hybrid)?.query || "",
      fts_pass: fts?.pass ?? null,
      hybrid_pass: hybrid?.pass ?? null,
      fts_rank: fts?.first_relevant_rank ?? null,
      hybrid_rank: hybrid?.first_relevant_rank ?? null,
      fts_top_score: fts?.top_score ?? null,
      hybrid_top_score: hybrid?.top_score ?? null,
      fts_latency_ms: fts?.latency_ms ?? null,
      hybrid_latency_ms: hybrid?.latency_ms ?? null,
      change: fts?.pass === true && hybrid?.pass === false
        ? "regression"
        : fts?.pass === false && hybrid?.pass === true
          ? "improvement"
          : "unchanged",
    };
  });
  return { metrics, per_query: perQuery };
}

export async function runMemoryEval({
  dbPath,
  queriesPath,
  vectorProvider = null,
  abstentionThreshold = DEFAULT_ABSTENTION_THRESHOLD,
  topK = DEFAULT_TOP_K,
  docKinds = [...DEFAULT_DOC_KINDS],
  modes = ["fts", "hybrid"],
  embedModel = GEMINI_MODELS.embed,
  apiKey = null,
  fetchImpl = fetch,
  nowFn = () => performance.now(),
} = {}) {
  if (!dbPath) throw new Error("EVAL_DB_REQUIRED");
  if (!queriesPath) throw new Error("EVAL_QUERIES_REQUIRED");
  if (dbPath !== ":memory:" && !existsSync(dbPath)) {
    throw new Error(`EVAL_DB_NOT_FOUND:${dbPath}`);
  }
  const threshold = Number(abstentionThreshold);
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
    throw new Error("EVAL_ABSTENTION_THRESHOLD_INVALID");
  }
  for (const mode of modes) {
    if (!["fts", "hybrid"].includes(mode)) throw new Error(`EVAL_MODE_INVALID:${mode}`);
  }
  const queries = loadGoldenQueries(queriesPath);
  const store = openVault(dbPath);
  try {
    const hybridFetchImpl = vectorProviderFetchAdapter(vectorProvider, fetchImpl);
    const effectiveApiKey = vectorProvider ? (apiKey || OFFLINE_VECTOR_PROVIDER_SENTINEL) : apiKey;
    const modeResults = {};
    for (const mode of modes) {
      const rows = [];
      for (const query of queries) {
        rows.push(await executeEvalQuery(store, query, mode, {
          topK,
          docKinds,
          embedModel,
          apiKey: effectiveApiKey,
          fetchImpl,
          hybridFetchImpl,
          abstentionThreshold: threshold,
          nowFn,
        }));
      }
      modeResults[mode] = {
        label: mode === "fts" ? "FTS5-only" : "Hybrid FTS5+RRF",
        queries: rows,
        metrics: summarizeRows(rows),
      };
    }

    const ftsRows = modeResults.fts?.queries || [];
    const hybridRows = modeResults.hybrid?.queries || [];
    return {
      schema_version: 1,
      generated_at: new Date().toISOString(),
      db_path: dbPath,
      queries_path: queriesPath,
      query_count: queries.length,
      top_k: topK,
      doc_kinds: [...docKinds],
      abstention_threshold: threshold,
      embed_model: vectorProvider ? "deterministic-query-vector-cache" : embedModel,
      modes: modeResults,
      ablation: buildAblation(
        ftsRows,
        hybridRows,
        modeResults.fts?.metrics?.overall || {},
        modeResults.hybrid?.metrics?.overall || {}
      ),
    };
  } finally {
    store.close();
  }
}

function escapeMarkdownCell(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\|/g, "\\|")
    .replace(/\s+/g, " ")
    .trim();
}

function truncateCell(value, maxLength = 90) {
  const text = escapeMarkdownCell(value);
  const chars = Array.from(text);
  return chars.length > maxLength ? `${chars.slice(0, maxLength - 1).join("")}...` : text;
}

function formatPercent(value) {
  return value === null || value === undefined ? "n/a" : `${(value * 100).toFixed(1)}%`;
}

function formatDeltaPp(value) {
  return value === null || value === undefined ? "n/a" : `${value >= 0 ? "+" : ""}${value.toFixed(1)}pp`;
}

function formatMs(value) {
  return value === null || value === undefined ? "n/a" : `${Number(value).toFixed(1)}ms`;
}

function formatDeltaMs(value) {
  return value === null || value === undefined ? "n/a" : `${value >= 0 ? "+" : ""}${Number(value).toFixed(1)}ms`;
}

export function renderMarkdownReport(result) {
  const lines = [
    "# Second Brain Memory Evals",
    "",
    `Generated: ${result.generated_at}`,
    `Database: \`${escapeMarkdownCell(result.db_path)}\``,
    `Queries: \`${escapeMarkdownCell(result.queries_path)}\` (${result.query_count})`,
    `Abstention threshold: ${result.abstention_threshold}`,
    `Embedding mode: \`${escapeMarkdownCell(result.embed_model)}\``,
    "",
    "## FTS5-only vs Hybrid FTS5+RRF",
    "",
    "| Metric | FTS5-only | Hybrid FTS5+RRF | Delta |",
    "|---|---:|---:|---:|",
  ];

  const metricLabels = {
    recall_at_5: "Recall@5",
    mrr: "MRR",
    contradiction_recall_at_5: "Contradiction-Recall@5",
    abstention_accuracy: "Abstention-Accuracy",
    p50_latency_ms: "p50 latency",
    p95_latency_ms: "p95 latency",
  };
  for (const key of QUALITY_METRICS) {
    const row = result.ablation.metrics[key];
    lines.push(`| ${metricLabels[key]} | ${formatPercent(row.fts)} | ${formatPercent(row.hybrid)} | ${formatDeltaPp(row.delta_pp)} |`);
  }
  for (const key of LATENCY_METRICS) {
    const row = result.ablation.metrics[key];
    lines.push(`| ${metricLabels[key]} | ${formatMs(row.fts)} | ${formatMs(row.hybrid)} | ${formatDeltaMs(row.delta_ms)} |`);
  }

  lines.push("", "## Bucket Metrics", "", "| Bucket | Mode | Queries | Recall@5 | MRR | Contradiction-Recall@5 | Abstention-Accuracy | p50 | p95 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|");
  for (const bucket of GOLDEN_BUCKETS) {
    for (const mode of ["fts", "hybrid"]) {
      const metrics = result.modes[mode]?.metrics?.buckets?.[bucket];
      if (!metrics) continue;
      lines.push(`| ${bucket} | ${mode === "fts" ? "FTS5-only" : "Hybrid FTS5+RRF"} | ${metrics.query_count} | ${formatPercent(metrics.recall_at_5)} | ${formatPercent(metrics.mrr)} | ${formatPercent(metrics.contradiction_recall_at_5)} | ${formatPercent(metrics.abstention_accuracy)} | ${formatMs(metrics.p50_latency_ms)} | ${formatMs(metrics.p95_latency_ms)} |`);
    }
  }

  lines.push("", "## Per-Query Pass/Fail Matrix", "", "| Query ID | Query | Bucket | FTS5-only | Hybrid FTS5+RRF | FTS rank | Hybrid rank | FTS relevance | Hybrid relevance | Change |", "|---|---|---|---|---|---:|---:|---:|---:|---|");
  for (const row of result.ablation.per_query) {
    const fts = row.fts_pass === null ? "n/a" : row.fts_pass ? "PASS" : "FAIL";
    const hybrid = row.hybrid_pass === null ? "n/a" : row.hybrid_pass ? "PASS" : "FAIL";
    lines.push(`| ${escapeMarkdownCell(row.id)} | ${truncateCell(row.query)} | ${row.bucket} | ${fts} | ${hybrid} | ${row.fts_rank ?? "-"} | ${row.hybrid_rank ?? "-"} | ${row.fts_top_score ?? "-"} | ${row.hybrid_top_score ?? "-"} | ${row.change} |`);
  }
  lines.push("");
  return lines.join("\n");
}

export function writeMarkdownReportAtomic(filePath, markdown) {
  mkdirSync(dirname(filePath), { recursive: true, mode: 0o700 });
  const tmpPath = join(dirname(filePath), `.${basename(filePath)}.${process.pid}.${randomUUID()}.tmp`);
  let fd = null;
  try {
    fd = openSync(tmpPath, "w", 0o600);
    writeSync(fd, String(markdown), 0, "utf8");
    fsyncSync(fd);
    closeSync(fd);
    fd = null;
    chmodSync(tmpPath, 0o600);
    renameSync(tmpPath, filePath);
  } catch (err) {
    if (fd !== null) {
      try { closeSync(fd); } catch {}
    }
    try { unlinkSync(tmpPath); } catch {}
    throw err;
  }
  return filePath;
}
