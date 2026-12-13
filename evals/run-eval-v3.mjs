#!/usr/bin/env node
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { openVault } from '../src/vault/store.mjs';
import { sanitizeUntrustedText } from '../src/vault/fence.mjs';
import { runHybridQuery } from '../src/intelligence/extractor.mjs';
import { decomposeQueryToSubqueries, resolveMultiHopPool } from '../src/intelligence/query-decompose.mjs';
import { embedText, GEMINI_MODELS } from '../src/intelligence/gemini4.mjs';
import { buildRerankPassage, computeRerankUsageCostUsd, RERANK_MODEL_PRICING_PER_1M, rerankCandidatesWithGeminiListwise, rerankCascadeVertexHydrogen, resolveCascadeCalibration, resolveRerankOutputTokens } from '../src/intelligence/reranker.mjs';
import { rerankCandidatesWithVertex, VERTEX_RANK_MODEL, VERTEX_RANK_PRICING_PER_1K_QUERIES } from '../src/intelligence/reranker-vertex.mjs';
import { writeFileAtomic } from '../src/second-brain/exporter.mjs';
import { DB_PATH, STATE_DIR } from './ablation-series.mjs';
import { PRICING_PER_1M } from './memory-v2.mjs';
import { assertTelemetryUnchanged, shouldCascadeRerank } from './run-e5.mjs';
import { validateEvalV3Suite } from './eval-v3-schema.mjs';
import { compareEvalV3Runs, formatEvalV3MarkdownTable, scoreEvalV3Query, summarizeEvalV3Rows } from './eval-v3-grader.mjs';

export const DEFAULT_V3_MAX_P95_MS = 3500;
export const DEFAULT_V3_BUDGET_CAP_USD = 2.50;
const vertex = Object.freeze({ model: VERTEX_RANK_MODEL });
const listwise = (model, thinkingLevel) => Object.freeze({ model, thinkingLevel, allowAbstain: false });
const cascadeV3 = thinkingLevel => Object.freeze({ cascadeV3: true, stage1Top: 10, ...resolveCascadeCalibration(),
  thinkingLevel, allowAbstain: true, model: GEMINI_MODELS.extract });
// Enumerable arms form the default paid sweep. Multihop incurs additional model and
// embedding calls, so it is registered for explicit selection only (dev and heldout).
export const ARM_REGISTRY = Object.freeze(Object.defineProperty({
  e3: Object.freeze({}), vertex,
  'hydrogen-none': listwise(GEMINI_MODELS.extract, 'none'),
  'hydrogen-low': listwise(GEMINI_MODELS.extract, 'low'),
  'neon-listwise': listwise(GEMINI_MODELS.synthesize, 'low'),
  cascade: vertex,
  'cascade-v3-none': cascadeV3('none'),
  'cascade-v3-low': cascadeV3('low'),
}, 'cascade-v3-multihop', { value: Object.freeze({ ...cascadeV3('none'), multiHop: true }) }));

function checkedArm(arm) {
  if (typeof arm !== 'string' || !Object.hasOwn(ARM_REGISTRY, arm)) throw new Error(`INVALID_V3_ARM:${arm}`);
  return arm;
}

function devArms(input = Object.keys(ARM_REGISTRY)) {
  const names = typeof input === 'string' ? input.split(',') : input;
  if (!Array.isArray(names) || !names.length) throw new Error('INVALID_V3_ARMS');
  return [...new Set(['e3', ...names.map(checkedArm)])];
}

const uint = n => Number.isSafeInteger(n) && n >= 0;
const positiveInt = n => uint(n) && n > 0;
const fraction = n => Number.isFinite(n) && n >= 0 && n <= 1;
const common = { candidateLimit: n => positiveInt(n) && n <= 100, maxPerDoc: uint, timeoutMs: positiveInt };
const vertexParams = { ...common, maxChars: uint, blendAlpha: fraction, minVertexScore: fraction };
const cascadeParams = { ...vertexParams, lowCosineThreshold: fraction, marginThreshold: fraction };
const geminiParams = { ...common, maxSnippetChars: uint };

function parseParams(input) {
  if (typeof input !== 'string') return input;
  try { return JSON.parse(input); }
  catch { throw new Error('INVALID_V3_PARAMS_JSON'); }
}

function lockedParams(arm, input = {}) {
  const params = parseParams(input);
  if (!params || Object.getPrototypeOf(params) !== Object.prototype) throw new Error('INVALID_V3_PARAMS');
  const calibration = ARM_REGISTRY[arm].cascadeV3 ? resolveCascadeCalibration(params) : {};
  const allowed = arm === 'e3' ? {} : arm === 'cascade' ? cascadeParams : arm === 'vertex' ? vertexParams : geminiParams;
  // Effective defaults also identify cached outputs and the locked heldout candidate.
  const sorted = { ...calibration };
  for (const k of Object.keys(params).sort()) {
    const valid = Object.hasOwn(calibration, k) ? params[k] !== undefined : Object.hasOwn(allowed, k) && allowed[k](params[k]);
    if (!valid) throw new Error(`INVALID_V3_PARAM:${k}`);
    sorted[k] = params[k];
  }
  return sorted;
}

const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const key = parts => digest(JSON.stringify(parts));
const readJson = path => JSON.parse(readFileSync(path, 'utf8'));
const saveJson = (path, data) => writeFileAtomic(path, JSON.stringify(data));

function loadSplit(path, split, expectedSha256) {
  // Hash and parse the same buffer: replacing the file after verification cannot change the run.
  const bytes = readFileSync(path), sha256 = digest(bytes);
  if (split === 'heldout' && sha256 !== expectedSha256) throw new Error('HELDOUT_SHA256_MISMATCH');
  const queries = bytes.toString('utf8').split(/\r?\n/).filter(s => s.trim()).map(s => JSON.parse(s));
  if (!queries.length) throw new Error('EMPTY_EVAL_V3_SUITE');
  const validation = validateEvalV3Suite(queries);
  if (!validation.ok) throw new Error(validation.errors.join('; '));
  if (queries.some(q => q.split !== split)) throw new Error(`EVAL_V3_WRONG_SPLIT:${split}`);
  return { queries, split, sha256 };
}

function nonnegative(n, label) {
  if (!Number.isFinite(n) || n < 0) throw new Error(`INVALID_V3_${label}`);
  return n;
}

// All reservations are persisted before dispatch, including attempts with unknown outcomes.
// Integer nanodollars avoid rounding small charges down or allowing an epsilon over the cap.
function openBudget(dir, hardCapUsd) {
  const path = join(dir, 'eval-v3-budget.json');
  const ceiling = Math.floor(nonnegative(hardCapUsd, 'BUDGET_CAP') * 1e9);
  let reserved = existsSync(path) ? readJson(path) : 0;
  if (!uint(reserved) || !uint(ceiling)) throw new Error('INVALID_V3_BUDGET');
  function update(total) {
    if (total > ceiling) throw new Error('budget_cap_exceeded');
    saveJson(path, total);
    reserved = total;
  }
  if (reserved > ceiling) throw new Error('budget_cap_exceeded');
  return {
    reserve(usd) {
      const bound = Math.ceil(nonnegative(usd, 'RESERVATION') * 1e9);
      update(reserved + bound);
      return actual => {
        const charge = Math.ceil(nonnegative(actual, 'USAGE') * 1e9);
        if (charge > bound) throw new Error('BUDGET_RESERVATION_EXCEEDED');
        update(reserved - bound + charge);
      };
    },
    snapshot: () => ({ hardCapUsd, accountedUsd: reserved / 1e9, openaiUsd: 0 }),
  };
}

// Serialize the JSON checkpoints across processes. SQLite releases this lock on process death.
async function withState(dir, run) {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const mutex = new DatabaseSync(join(dir, 'eval-v3-lock.sqlite'));
  try { mutex.exec('BEGIN EXCLUSIVE'); return await run(); }
  finally { mutex.close(); }
}

const telemetry = store => store.db.prepare('SELECT card_id, use_count, last_used_at FROM insight_cards ORDER BY card_id').all();
function verifyOutputs(store, before, written) {
  try { assertTelemetryUnchanged(before, telemetry(store)); }
  catch (err) {
    for (const path of written) rmSync(path, { force: true });
    throw err;
  }
}

async function withVault(ctx, run) {
  const store = ctx.openVault(ctx.dbPath, { readOnly: true });
  try {
    const before = telemetry(store);
    const written = [];
    try { return await run({ ...ctx, store, written }); }
    finally { verifyOutputs(store, before, written); }
  } finally { store.close(); }
}

function fileStamp(path) {
  const s = statSync(path, { bigint: true, throwIfNoEntry: false });
  // A read-only SQLite connection may create an empty WAL; it contains no snapshot data.
  return s?.size ? `${s.ino}:${s.size}:${s.mtimeNs}` : null;
}

function lockCandidate(ctx) {
  const path = join(ctx.stateDir, `heldout-${ctx.sha256}-lock.json`);
  const lock = key([ctx.vaultKey, ctx.arm, ctx.params, ctx.maxP95Ms]);
  if (existsSync(path) && readJson(path) !== lock) throw new Error('HELDOUT_CANDIDATE_LOCKED');
  saveJson(path, lock);
}

async function cached(path, compute, written) {
  if (existsSync(path)) return readJson(path);
  const value = await compute();
  saveJson(path, value);
  written?.push(path);
  return value;
}

function validVector(value) {
  if (!Array.isArray(value) || value.length !== 768 || !value.every(Number.isFinite)) throw new Error('INVALID_V3_EMBEDDING');
  return value;
}

async function embedding(ctx, query) {
  const model = GEMINI_MODELS.embed;
  const path = join(ctx.stateDir, 'embeddings', `${key([model, 768, query])}.json`);
  const out = await cached(path, async () => {
    // embedContent exposes no usage via embedText. Retain a conservative byte/token bound.
    ctx.budget.reserve((Buffer.byteLength(query) + 16) * PRICING_PER_1M[model].input / 1e6);
    const start = ctx.now();
    const values = await embedText({ model, text: query, retries: 0, apiKey: ctx.apiKey, fetchImpl: ctx.embedFetchImpl });
    return { values: validVector(values), latency: ctx.now() - start };
  });
  validVector(out.values);
  return out;
}

async function basePool(ctx, query, top) {
  const vector = await embedding(ctx, sanitizeUntrustedText(query));
  const start = ctx.now();
  const res = await runHybridQuery(ctx.store, query, { mode: 'hybrid', top, minCosine: 0.65,
    apiKey: 'cached', fetchImpl: async () => ({ ok: true, json: () => ({ embedding: { values: vector.values } }) }) });
  if (res.mode !== 'hybrid') throw new Error('EVAL_V3_HYBRID_FALLBACK');
  return { hits: res.hits, latency: nonnegative(vector.latency, 'LATENCY') + ctx.now() - start };
}

function rankBound(query, hits, config) {
  if (config.model === VERTEX_RANK_MODEL) return VERTEX_RANK_PRICING_PER_1K_QUERIES / 1000;
  // Upper bound prompt tokens by UTF-8 bytes, including framing, system instruction and indices.
  const bytes = hits.reduce((n, h) => n + 16 + Buffer.byteLength(buildRerankPassage(h, config.maxSnippetChars ?? 260)), 2048 + Buffer.byteLength(query));
  const price = RERANK_MODEL_PRICING_PER_1M[config.model];
  const outputTokens = config.cascadeV3 ? resolveRerankOutputTokens(config) : 1024;
  return (bytes * price.input + outputTokens * price.output) / 1e6;
}

async function evalDecompose(ctx, query) {
  const model = GEMINI_MODELS.extract;
  // Reserve outside the provider fail-open boundary so a budget veto always stops the run.
  const settle = ctx.budget.reserve(rankBound(JSON.stringify(query), [], { model }));
  let usage;
  const parts = await decomposeQueryToSubqueries(query, { apiKey: ctx.apiKey, fetchImpl: ctx.geminiFetchImpl,
    onUsage: receipt => { usage = receipt; } });
  const { costUsd } = computeRerankUsageCostUsd(usage, model);
  if (costUsd > 0) settle(costUsd);
  return parts;
}

async function multiHopPool(ctx, query, initial, top, params) {
  const start = ctx.now();
  let lastScanEnd = start, coldEnd = start;
  const expanded = await resolveMultiHopPool(query, initial.hits, async sub => {
    const scanStart = ctx.now();
    const pool = await basePool(ctx, sub, top);
    lastScanEnd = ctx.now();
    coldEnd = Math.max(coldEnd, scanStart + pool.latency);
    return pool.hits;
  }, q => evalDecompose(ctx, q), { limit: Math.min(top, 25), maxPerDoc: params.maxPerDoc ?? 2 });
  // Replay stored embedding latency on the parallel critical path, not once per subquery.
  return { hits: expanded.hits, latency: initial.latency + ctx.now() - start + Math.max(0, coldEnd - lastScanEnd) };
}

function meteredRetries(fetchImpl, reserve) {
  let sent = false;
  return (...args) => {
    if (sent) reserve();
    sent = true;
    return fetchImpl(...args);
  };
}

async function rerankCompactCascade(ctx, query, pool, config) {
  const vertexBound = VERTEX_RANK_PRICING_PER_1K_QUERIES / 1000;
  const geminiBound = rankBound(query, pool.hits, config);
  // Reserve both before dispatch. Retries reserve only the additional Gemini request.
  const settle = ctx.budget.reserve(vertexBound + geminiBound);
  const fetchImpl = meteredRetries(ctx.geminiFetchImpl ?? fetch, () => ctx.budget.reserve(geminiBound));
  let vertexCost, geminiCost;
  const budgetTracker = {
    recordCost(usd) { vertexCost = nonnegative(usd, 'USAGE'); },
    recordUsage({ costUsd }) { geminiCost = nonnegative(costUsd, 'USAGE'); },
  };
  const start = ctx.now();
  const result = await ctx.rerankers.cascadeV3(query, pool.hits, { ...config, failOpen: false,
    apiKey: ctx.apiKey, fetchImpl, budgetTracker,
    vertexReranker: ctx.rerankers.vertex, hydrogenReranker: ctx.rerankers.gemini,
    vertexOpts: { fetchImpl: ctx.vertexFetchImpl ?? fetch, timeoutMs: config.timeoutMs },
    hydrogenOpts: { timeoutMs: config.timeoutMs },
  });
  const latency = pool.latency + ctx.now() - start;
  if (vertexCost !== undefined || geminiCost !== undefined) {
    // Missing usage retains its reservation unless the gate skipped Gemini altogether.
    const skippedGemini = result.gateDecision === 'vertex_abstain' || result.gateDecision === 'vertex_fast_path';
    settle((vertexCost ?? vertexBound) + (geminiCost || (skippedGemini ? 0 : geminiBound)));
  } else if (result.costUsd !== undefined && result.costUsd !== 0) {
    settle(result.costUsd); // Injected cascades may report a single combined receipt.
  }
  return { hits: result.hits, latency };
}

async function rerank(ctx, query, arm, pool, params) {
  if (ARM_REGISTRY[arm].cascadeV3) {
    return rerankCompactCascade(ctx, query, pool, { ...ARM_REGISTRY[arm], top: 5, ...params });
  }
  const config = { top: 5, ...params, ...ARM_REGISTRY[arm] };
  const bound = rankBound(query, pool.hits, config);
  const reserve = () => ctx.budget.reserve(bound);
  const settle = reserve();
  const isVertex = config.model === VERTEX_RANK_MODEL;
  const fetchImpl = isVertex ? ctx.vertexFetchImpl : meteredRetries(ctx.geminiFetchImpl ?? fetch, reserve);
  const start = ctx.now();
  const rank = isVertex ? ctx.rerankers.vertex : ctx.rerankers.gemini;
  const result = await rank(query, pool.hits, { ...config, apiKey: ctx.apiKey, fetchImpl });
  const latency = pool.latency + ctx.now() - start;
  // Missing Gemini usage is reported as zero by the adapter; never release that reservation.
  if (result.costUsd !== undefined && result.costUsd !== 0) settle(result.costUsd);
  return { hits: result.hits, latency };
}

function needsRerank(arm, hits, params) {
  if (arm === 'e3' || hits.length === 0) return false;
  return arm !== 'cascade' || shouldCascadeRerank(hits, params);
}

function gradingOutput(out) {
  if (!Array.isArray(out.hits)) throw new Error('INVALID_V3_HITS');
  // Cache evidence identities only, not private passage bodies or whole candidate pools.
  const hits = out.hits.slice(0, 5).map(({ card_id, post_pk, entity_key, canonical_key, canonical_card_id, canonical_id }) =>
    ({ card_id, post_pk, entity_key, canonical_key, canonical_card_id, canonical_id }));
  return { hits, latency: nonnegative(out.latency, 'LATENCY') };
}

async function scoreArms(ctx, q, rows) {
  const pools = new Map();
  for (const arm of ctx.arms) {
    const params = ctx.paramsByArm[arm];
    const id = key([ctx.vaultKey, ctx.sha256, arm, params, q.id]);
    const path = join(ctx.stateDir, 'outputs', arm, `${id}.json`);
    const out = await cached(path, async () => {
      const top = arm === 'e3' ? 5 : params.candidateLimit ?? 25;
      if (!pools.has(top)) pools.set(top, await basePool(ctx, q.query, top));
      const initial = pools.get(top);
      const pool = ARM_REGISTRY[arm].multiHop ? await multiHopPool(ctx, q.query, initial, top, params) : initial;
      return gradingOutput(needsRerank(arm, pool.hits, params) ? await rerank(ctx, q.query, arm, pool, params) : pool);
    }, ctx.written);
    if (!Array.isArray(out.hits)) throw new Error('INVALID_V3_HITS');
    rows[arm].push(scoreEvalV3Query(q, out.hits, nonnegative(out.latency, 'LATENCY')));
  }
}

async function benchmark(ctx) {
  const rows = Object.fromEntries(ctx.arms.map(a => [a, []]));
  for (const q of ctx.queries) await scoreArms(ctx, q, rows);
  const comparisons = {}, summaries = {}, tables = [];
  for (const arm of ctx.arms) {
    summaries[arm] = summarizeEvalV3Rows(rows[arm]);
    if (arm === 'e3' && ctx.arms.length > 1) continue;
    comparisons[arm] = compareEvalV3Runs(rows.e3, rows[arm]);
    tables.push(formatEvalV3MarkdownTable(comparisons[arm], { labelA: 'e3', labelB: arm }));
  }
  return { split: ctx.split, arms: ctx.arms, summaries, comparisons, markdown: tables.join('\n\n'), budget: ctx.budget.snapshot() };
}

function finishHeldout(ctx, report) {
  const comparison = report.comparisons[ctx.arm];
  const promoted = comparison.slice_gate.passed === true && report.summaries[ctx.arm].p95_ms <= ctx.maxP95Ms
    && comparison.metrics.overall_pass_rate.delta > 0;
  Object.assign(report, { arm: ctx.arm, params: ctx.params, heldout_sha256: ctx.sha256, maxP95Ms: ctx.maxP95Ms,
    verdict: promoted ? 'PROMOTED' : 'REJECTED' });
  saveJson(join(ctx.stateDir, 'eval-v3-heldout-report.json'), report);
}

async function execute(opts, suite, arms, paramsByArm) {
  const ctx = { dbPath: DB_PATH, stateDir: join(STATE_DIR, 'eval-v3'), budgetCapUsd: DEFAULT_V3_BUDGET_CAP_USD,
    maxP95Ms: DEFAULT_V3_MAX_P95_MS, openVault, log: console.log, now: () => performance.now(), ...opts, ...suite, arms,
    paramsByArm, params: paramsByArm[opts.arm] };
  ctx.rerankers = { vertex: rerankCandidatesWithVertex, gemini: rerankCandidatesWithGeminiListwise,
    cascadeV3: rerankCascadeVertexHydrogen, ...opts.rerankers };
  nonnegative(ctx.maxP95Ms, 'MAX_P95_MS');
  return withState(ctx.stateDir, async () => {
    ctx.budget = openBudget(ctx.stateDir, ctx.budgetCapUsd);
    ctx.vaultKey = key([resolve(ctx.dbPath), fileStamp(ctx.dbPath), fileStamp(`${ctx.dbPath}-wal`)]);
    if (ctx.split === 'heldout') lockCandidate(ctx);
    const report = await withVault(ctx, benchmark);
    if (ctx.split === 'heldout') finishHeldout(ctx, report);
    ctx.log(report.markdown);
    return report;
  });
}

export async function runEvalV3DevBenchmark(opts = {}) {
  const arms = devArms(opts.arms);
  // Sweep the compact cascades together; comparison arms keep their baseline settings.
  const compactArm = arms.find(arm => ARM_REGISTRY[arm].cascadeV3);
  const params = lockedParams(compactArm ?? 'e3', opts.params);
  const paramsByArm = Object.fromEntries(arms.map(arm => [arm, ARM_REGISTRY[arm].cascadeV3 ? params : {}]));
  return execute(opts, loadSplit(opts.devPath, 'dev'), arms, paramsByArm);
}

export async function runEvalV3Heldout(opts = {}) {
  const arm = checkedArm(opts.arm);
  if (arm === 'e3') throw new Error('INVALID_V3_CANDIDATE_ARM:e3');
  const params = lockedParams(arm, opts.params);
  return execute(opts, loadSplit(opts.heldoutPath, 'heldout', opts.expectedSha256), ['e3', arm], { e3: {}, [arm]: params });
}

const modes = {
  'dev-benchmark': { run: runEvalV3DevBenchmark, flags: { dev: 'devPath', arms: 'arms', params: 'params' } },
  'eval-heldout': { run: runEvalV3Heldout, flags: { heldout: 'heldoutPath', 'expected-sha256': 'expectedSha256', arm: 'arm', params: 'params' } },
};
export async function main([mode, ...args], overrides = {}) {
  if (!Object.hasOwn(modes, mode)) throw new Error('INVALID_V3_MODE');
  const { flags, run } = modes[mode];
  const names = { ...flags, 'state-dir': 'stateDir', 'budget-cap': 'budgetCapUsd' };
  const options = Object.fromEntries(Object.keys(names).map(k => [k, { type: 'string' }]));
  const { values } = parseArgs({ args, options });
  for (const k of Object.keys(flags)) {
    if (k !== 'params' && !Object.hasOwn(values, k)) throw new Error(`INVALID_V3_MISSING_FLAG:${k}`);
  }
  const opts = { ...overrides };
  for (const [k, v] of Object.entries(values)) {
    if (!v.trim()) throw new Error(`INVALID_V3_FLAG:${k}`);
    opts[names[k]] = k === 'budget-cap' ? Number(v) : v;
  }
  return run(opts);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const report = await main(process.argv.slice(2));
  if (report.verdict) console.log(report.verdict);
}
