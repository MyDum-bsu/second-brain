#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { openVault } from "../src/vault/store.mjs";
import { GEMINI_MODELS, embedText } from "../src/intelligence/gemini4.mjs";
import { selectBackfillCandidates } from "../src/intelligence/extractor.mjs";
import {
  createVectorCacheProvider,
  loadVectorCache,
  runMemoryEval,
} from "../evals/runner.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const DEFAULT_QUERIES = join(REPO_ROOT, "evals", "golden-queries.jsonl");
const DEFAULT_DB = legacyPath("vault.sqlite");

function parseArgs(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith("--")) throw new Error(`BACKFILL_USAGE:unexpected_positional:${arg}`);
    const key = arg.slice(2);
    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith("--")) {
      flags[key] = next;
      i += 1;
    } else {
      flags[key] = true;
    }
  }
  return flags;
}

function positiveInteger(value, fallback, name) {
  if (value === undefined || value === null || value === true) return fallback;
  const n = Number(value);
  if (!Number.isInteger(n) || n < 0) throw new Error(`BACKFILL_INVALID_${name}:${value}`);
  return n;
}

function booleanFlag(value) {
  return value === true || value === "true" || value === "1";
}

function summarizeCandidate(candidate) {
  return {
    entity_key: candidate.entity_key,
    doc_kind: candidate.doc_kind,
    doc_pk: candidate.doc_pk,
    tier: candidate.tier,
    signal_score: candidate.signal_score,
    source_slug: candidate.source_slug || null,
    posted_at: candidate.posted_at || null,
    has_card: candidate.has_card === true,
  };
}

export const DEFAULT_EMBED_COST_PER_MTOK_USD = 0.15;

export function estimateTokensForText(text) {
  const len = String(text || "").length;
  if (len === 0) return 0;
  // Deterministic heuristic: Gemini tokenizers average ~4 chars/token on mixed English/Russian technical text.
  return Math.max(1, Math.ceil(len / 4));
}

export function estimateBackfillCost(candidates, { costPerMTokUsd = DEFAULT_EMBED_COST_PER_MTOK_USD } = {}) {
  const list = Array.isArray(candidates) ? candidates : [];
  const rate = Number(costPerMTokUsd);
  let tokens = 0;
  for (const candidate of list) tokens += estimateTokensForText(candidate?.text);
  return {
    candidateCount: list.length,
    estimatedTokens: tokens,
    costPerMTokUsd: rate,
    estimatedCostUsd: (tokens * rate) / 1e6,
  };
}

function extractHttpStatus(err) {
  if (Number.isInteger(err?.status)) return err.status;
  const message = String(err?.message || err || "");
  const match = message.match(/(?:GEMINI_EMBED_HTTP|GEMINI_HTTP|HTTP)_?(\d{3})/) || message.match(/\b(401|403|429|5\d{2})\b/);
  return match ? Number(match[1]) : null;
}

function isAuthStatus(status) {
  return status === 401 || status === 403;
}

function isRetryableStatus(status) {
  return status === 429 || (status !== null && status >= 500 && status <= 599);
}

function defaultSleep(ms) {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}

export async function embedWithBackoff(
  text,
  { embedder, maxRetries = 4, retryDelayMs = 1000, sleepImpl = defaultSleep } = {}
) {
  if (typeof embedder !== "function") throw new Error("BACKFILL_EMBEDDER_REQUIRED");
  const retries = Math.max(0, Number(maxRetries) || 0);
  const baseDelay = Math.max(0, Number(retryDelayMs) || 0);
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await embedder(text);
    } catch (rawErr) {
      const err = rawErr instanceof Error ? rawErr : new Error(String(rawErr));
      const status = extractHttpStatus(err);
      if (isAuthStatus(status) || String(err?.message || err || "").startsWith("MISSING_GEMINI_API_KEY")) {
        err.backfillFatal = true;
        err.backfillStopReason = "auth";
        throw err;
      }
      if (!isRetryableStatus(status) || attempt === retries) throw err;
      await sleepImpl(baseDelay * Math.pow(2, attempt));
    }
  }
  throw new Error("BACKFILL_EMBED_UNREACHABLE");
}

async function runLimited(items, concurrency, shouldStop, fn) {
  const limit = Math.max(1, Number(concurrency) || 1);
  let cursor = 0;
  async function worker() {
    while (!shouldStop()) {
      const index = cursor;
      cursor += 1;
      if (index >= items.length) return;
      await fn(items[index], index);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, () => worker()));
}

export async function runBackfill(
  store,
  {
    budget = 100,
    batchSize = 25,
    concurrency = 2,
    tier = "all",
    dryRun = false,
    model = GEMINI_MODELS.embed,
    dim = 768,
    apiKey = null,
    fetchImpl = fetch,
    embedderImpl = null,
    embedder: embedderOption = null,
    maxRetries = 4,
    retryDelayMs = 1000,
    sleepImpl = defaultSleep,
    costPerMTokUsd = DEFAULT_EMBED_COST_PER_MTOK_USD,
    progressLog = true,
    logImpl = null,
  } = {}
) {
  const totalBudget = positiveInteger(budget, 100, "BUDGET");
  const chunkSize = Math.max(1, positiveInteger(batchSize, 25, "BATCH_SIZE"));
  const workerCount = Math.max(1, positiveInteger(concurrency, 2, "CONCURRENCY"));
  const outputDim = Math.max(1, positiveInteger(dim, 768, "DIM"));
  const candidates = selectBackfillCandidates(store, { budget: totalBudget, tier });
  const costEstimate = estimateBackfillCost(candidates, { costPerMTokUsd });
  const baseResult = {
    ok: true,
    dryRun: Boolean(dryRun),
    budget: totalBudget,
    batchSize: chunkSize,
    concurrency: workerCount,
    tier,
    model,
    dim: outputDim,
    selected: candidates.length,
    embeddedCards: 0,
    embeddedPosts: 0,
    totalEmbedded: 0,
    skippedAlreadyEmbedded: 0,
    errors: [],
    stopReason: null,
    estimate: costEstimate,
  };
  if (dryRun) {
    return { ...baseResult, candidates: candidates.map(summarizeCandidate) };
  }
  if (candidates.length === 0) return baseResult;

  const effectiveApiKey = apiKey || (fetchImpl !== fetch ? "injected-fetch-offline-key" : null);
  const embedder = embedderImpl || embedderOption || ((text) => embedText({
    text,
    model,
    outputDimensionality: outputDim,
    retries: 0,
    retryDelayMs: 0,
    timeoutMs: 30000,
    apiKey: effectiveApiKey,
    fetchImpl,
  }));
  const existsEmbedding = store.db.prepare(`SELECT entity_key FROM vault_embeddings WHERE entity_key = ?`);
  let fatalError = null;
  let rateLimitRetries = 0;

  async function embedOne(candidate) {
    if (fatalError) return;
    if (existsEmbedding.get(candidate.entity_key)) {
      baseResult.skippedAlreadyEmbedded += 1;
      return;
    }
    let values;
    try {
      values = await embedWithBackoff(candidate.text, {
        embedder,
        maxRetries,
        retryDelayMs,
        sleepImpl: async (ms) => {
          rateLimitRetries += 1;
          await sleepImpl(ms);
        },
      });
    } catch (err) {
      const status = extractHttpStatus(err);
      const entry = {
        entity_key: candidate.entity_key,
        error: String(err?.message || err),
        status,
      };
      baseResult.errors.push(entry);
      if (err?.backfillFatal || isAuthStatus(status)) {
        fatalError = err;
        baseResult.stopReason = "auth";
      }
      return;
    }

    try {
      store.upsertEmbedding({
        entity_key: candidate.entity_key,
        doc_kind: candidate.doc_kind,
        doc_pk: candidate.doc_pk,
        model,
        values,
        content_sha256: candidate.content_sha256,
      });
      if (candidate.doc_kind === "card") baseResult.embeddedCards += 1;
      if (candidate.doc_kind === "post") baseResult.embeddedPosts += 1;
      baseResult.totalEmbedded += 1;
    } catch (err) {
      baseResult.errors.push({
        entity_key: candidate.entity_key,
        error: String(err?.message || err),
        phase: "sqlite_write",
      });
      fatalError = err;
      baseResult.stopReason = "db_write";
    }
  }

  const tieredGroups = [
    candidates.filter((candidate) => candidate.tier === 0),
    candidates.filter((candidate) => candidate.tier !== 0),
  ];
  const totalCandidates = candidates.length;
  const processedBefore = () => baseResult.totalEmbedded + baseResult.skippedAlreadyEmbedded + baseResult.errors.length;
  const logProgress = (phase) => {
    if (!progressLog) return;
    const line = `[backfill] ${phase}: ${processedBefore()}/${totalCandidates} processed (${baseResult.totalEmbedded} embedded, ${baseResult.skippedAlreadyEmbedded} already embedded, ${baseResult.errors.length} errors); resumable — already-embedded rows are skipped on the next wave`;
    if (typeof logImpl === "function") logImpl(line);
    else console.error(line);
  };
  for (const group of tieredGroups) {
    for (let offset = 0; offset < group.length; offset += chunkSize) {
      if (fatalError) break;
      const batch = group.slice(offset, offset + chunkSize);
      await runLimited(batch, workerCount, () => fatalError !== null, embedOne);
      logProgress(`wave progress @${Math.min(offset + chunkSize, group.length)}`);
    }
    if (fatalError) break;
  }

  baseResult.ok = fatalError === null && baseResult.errors.length === 0;
  baseResult.rateLimitRetries = rateLimitRetries;
  if (fatalError) {
    baseResult.fatalError = String(fatalError?.message || fatalError);
  }
  return baseResult;
}

function semanticBucketMetrics(evalResult) {
  return evalResult?.modes?.hybrid?.metrics?.buckets?.semantic_paraphrase || {};
}

function nullableDelta(before, after) {
  const b = before === null || before === undefined ? null : Number(before);
  const a = after === null || after === undefined ? null : Number(after);
  return {
    before: b,
    after: a,
    delta: b === null || a === null ? null : a - b,
  };
}

export function semanticParaphraseDelta(beforeResult, afterResult) {
  const before = semanticBucketMetrics(beforeResult);
  const after = semanticBucketMetrics(afterResult);
  return {
    recall_at_5: nullableDelta(before.recall_at_5, after.recall_at_5),
    mrr: nullableDelta(before.mrr, after.mrr),
  };
}

function formatMetricDelta(metric) {
  if (!metric || metric.delta === null || metric.delta === undefined) return "n/a";
  return `${metric.delta >= 0 ? "+" : ""}${metric.delta.toFixed(6)}`;
}

async function runSemanticEval({ dbPath, queriesPath, vectorProvider, apiKey, fetchImpl }) {
  return runMemoryEval({
    dbPath,
    queriesPath,
    vectorProvider,
    modes: ["hybrid"],
    apiKey,
    fetchImpl,
  });
}

export async function executeBackfill({
  dbPath,
  evalBeforeAfter = false,
  evalQueries = DEFAULT_QUERIES,
  evalVectorCache = null,
  ...options
} = {}) {
  if (!dbPath) throw new Error("BACKFILL_DB_REQUIRED");
  const store = openVault(dbPath);
  try {
    const vectorProvider = evalVectorCache
      ? createVectorCacheProvider(loadVectorCache(evalVectorCache))
      : null;
    let beforeEval = null;
    if (evalBeforeAfter) {
      beforeEval = await runSemanticEval({
        dbPath,
        queriesPath: evalQueries,
        vectorProvider,
        apiKey: options.apiKey || null,
        fetchImpl: options.fetchImpl || fetch,
      });
    }
    const result = await runBackfill(store, options);
    if (evalBeforeAfter) {
      const afterEval = await runSemanticEval({
        dbPath,
        queriesPath: evalQueries,
        vectorProvider,
        apiKey: options.apiKey || null,
        fetchImpl: options.fetchImpl || fetch,
      });
      result.evalBeforeAfter = {
        queriesPath: evalQueries,
        delta: semanticParaphraseDelta(beforeEval, afterEval),
        before: semanticBucketMetrics(beforeEval),
        after: semanticBucketMetrics(afterEval),
      };
    }
    return result;
  } finally {
    store.close();
  }
}

export function optionsFromFlags(flags) {
  return {
    dbPath: typeof flags.db === "string" ? resolve(flags.db) : DEFAULT_DB,
    budget: positiveInteger(flags.budget, 100, "BUDGET"),
    batchSize: positiveInteger(flags["batch-size"], 25, "BATCH_SIZE"),
    concurrency: positiveInteger(flags.concurrency, 2, "CONCURRENCY"),
    tier: typeof flags.tier === "string" ? flags.tier : "all",
    dryRun: booleanFlag(flags["dry-run"]),
    model: typeof flags.model === "string" ? flags.model : GEMINI_MODELS.embed,
    dim: positiveInteger(flags.dim, 768, "DIM"),
    evalBeforeAfter: booleanFlag(flags["eval-before-after"]),
    evalQueries: typeof flags["eval-queries"] === "string" ? resolve(flags["eval-queries"]) : DEFAULT_QUERIES,
    evalVectorCache: typeof flags["eval-vector-cache"] === "string" ? resolve(flags["eval-vector-cache"]) : null,
    maxRetries: positiveInteger(flags["max-retries"], 4, "MAX_RETRIES"),
    retryDelayMs: positiveInteger(flags["retry-delay-ms"], 1000, "RETRY_DELAY_MS"),
    costPerMTokUsd: (() => {
      const raw = flags["cost-per-mtok"];
      if (raw === undefined) return DEFAULT_EMBED_COST_PER_MTOK_USD;
      const parsed = Number(raw);
      if (!Number.isFinite(parsed) || parsed < 0) throw new Error(`BACKFILL_INVALID_COST_PER_MTOK:${raw}`);
      return parsed;
    })(),
  };
}

function usage() {
  return [
    "Usage: node scripts/backfill-embeddings.mjs [--db <vault.sqlite>] [options]",
    "  --budget <N> --batch-size <B> --concurrency <C> --tier all|cards|posts",
    "  --dry-run --model gemini-embedding-2 --dim 768 --cost-per-mtok <usd>",
    "  --eval-before-after [--eval-queries <jsonl>] [--eval-vector-cache <json>]",
    "  Multi-wave full-corpus backfill: re-run with the same flags; already-embedded rows are",
    "  skipped, so each wave resumes exactly where the previous one stopped. --dry-run prints",
    "  per-wave token/cost estimation (estimate.estimatedTokens / estimate.estimatedCostUsd).",
  ].join("\n");
}

function isDirectExecution() {
  if (!process.argv[1]) return false;
  const modulePath = fileURLToPath(import.meta.url);
  const invokedPath = resolve(process.argv[1]);
  try {
    return realpathSync(modulePath) === realpathSync(invokedPath);
  } catch {
    return modulePath === invokedPath;
  }
}

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  if (flags.help) {
    console.log(usage());
    return;
  }
  const options = optionsFromFlags(flags);
  const result = await executeBackfill(options);
  console.log(JSON.stringify(result, null, 2));
  if (result.evalBeforeAfter) {
    const delta = result.evalBeforeAfter.delta;
    console.error([
      `semantic_paraphrase Recall@5 delta: ${formatMetricDelta(delta.recall_at_5)}`,
      `semantic_paraphrase MRR delta: ${formatMetricDelta(delta.mrr)}`,
    ].join(" | "));
  }
  if (!result.ok) process.exitCode = result.stopReason === "auth" ? 2 : 1;
}

if (isDirectExecution()) {
  main().catch((err) => {
    console.error(err?.stack || String(err));
    process.exit(1);
  });
}
