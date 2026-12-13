#!/usr/bin/env node
import { spawn } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";
import { openVault } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { buildRerankPassage, createBgeRerankerClient, HYDROGEN_PRICING_PER_1M, rerankCandidatesWithBge, rerankCandidatesWithHydrogen } from "../src/intelligence/reranker.mjs";
import { rerankCandidatesWithVertex, VERTEX_RANK_MODEL, VERTEX_RANK_PRICING_PER_1K_QUERIES } from "../src/intelligence/reranker-vertex.mjs";
import { DB_PATH, DEV_PATH, HELDOUT_PATH, STATE_DIR, sha256File, loadJsonl, loadCachedVectors, makeCachedEmbedFetch, scoreQueryHits, compareWithDup } from "./ablation-series.mjs";

export const FROZEN_HELDOUT_SHA256 = "090c3fe93a41c791ad9ebef2f3269ae10ce6e3087a27a49d87371b19a9a99612";
export const DEFAULT_BUDGET_CAP_USD = 0.60, DEFAULT_MAX_P95_MS = 3500;
const VALID_BACKENDS = new Set(["bge", "hydrogen", "vertex"]), VALID_HELDOUT_ARMS = new Set(["bge", "hydrogen", "vertex", "cascade"]);
const VERTEX_CALL_COST_USD = VERTEX_RANK_PRICING_PER_1K_QUERIES / 1000, HYDROGEN_OVERHEAD_BYTES = 700, HYDROGEN_MAX_OUT_TOKENS = 2048, EPS = 1e-9;
const BACKEND_PARAM_KEYS = Object.freeze({
  bge: new Set(["candidateLimit", "maxChars", "maxLength", "blendAlpha", "minCeScore", "maxPerDoc", "timeoutMs"]),
  hydrogen: new Set(["candidateLimit", "maxSnippetChars", "allowAbstain", "maxPerDoc", "timeoutMs"]),
  vertex: new Set(["candidateLimit", "maxChars", "blendAlpha", "minVertexScore", "maxPerDoc", "timeoutMs"]),
});
const CASCADE_PARAM_KEYS = new Set(["backend", "lowCosineThreshold", "marginThreshold"]);
const NON_NEG_PARAMS = new Set(["maxChars", "maxSnippetChars", "maxLength", "maxPerDoc", "timeoutMs"]);
const E3_BASE_CFG = Object.freeze({
  top: 5, mode: "hybrid", docKinds: ["card", "post"], minCosine: 0.65, includeArchived: false,
  includeSuperseded: false, applyLivingTruth: true, dedupCanonical: true, mmrEnabled: true, mmrLambda: 1.0,
  mmrCosineCap: 0.92, maxPerDoc: 2, wideVecLimit: null, perCorpusQuota: 0, excludeBoilerplate: true,
  entityHardNegGate: true, entityHardNegFloor: 0.90,
});
const round6 = (v) => Number(v.toFixed(6));
const readFinite = (v) => (v == null || v === "" || typeof v === "boolean" || !Number.isFinite(Number(v)) ? null : Number(v));

export function shouldCascadeRerank(baseHits, opts = {}) {
  if (!Array.isArray(baseHits) || baseHits.length === 0) return false;
  const { lowCosineThreshold = 0.78, marginThreshold = 0.015 } = opts ?? {};
  const top1Cos = readFinite(baseHits[0]?.cosine);
  if (top1Cos === null || top1Cos < lowCosineThreshold) return true;
  if (baseHits.length < 2) return false;
  const s1 = readFinite(baseHits[0]?.score ?? baseHits[0]?.rrf_score);
  const s2 = readFinite(baseHits[1]?.score ?? baseHits[1]?.rrf_score);
  return s1 !== null && s2 !== null && (s1 - s2) < marginThreshold - 1e-12;
}

function rankKey(arm) {
  const num = (a, b) => readFinite(a ?? b) ?? 0;
  const quality = round6(0.35 * num(arm.recall5, arm.recall_at_5) + 0.25 * num(arm.mrr) + 0.25 * num(arm.ndcg5, arm.ndcg_at_5) + 0.15 * num(arm.hardNegAbstention, arm.abstention_hard));
  return { dupZero: num(arm.dup5, arm.dup_at_5) <= EPS ? 1 : 0, quality, p95Ms: readFinite(arm.p95Ms), costPer1kUsd: num(arm.costPer1kUsd) };
}
const compareEligible = (a, b) => (b.r.dupZero - a.r.dupZero) || (b.r.quality - a.r.quality) || (a.r.p95Ms - b.r.p95Ms) || (a.r.costPer1kUsd - b.r.costPer1kUsd);

export function selectParetoWinner(arms, opts = {}) {
  const { maxP95Ms = DEFAULT_MAX_P95_MS } = opts ?? {};
  const eligible = [], rejected = [];
  for (const arm of Array.isArray(arms) ? arms : []) {
    if (!arm || typeof arm !== "object") continue;
    const reasons = [];
    if (arm.sliceGatePass !== true) reasons.push("slice_gate_failed");
    const p95 = readFinite(arm.p95Ms);
    if (p95 === null || p95 < 0 || p95 > maxP95Ms) reasons.push("latency_cap_exceeded");
    if (reasons.length) rejected.push({ arm: arm.arm ?? arm.name ?? "unknown", reasons });
    else eligible.push({ arm, r: rankKey(arm) });
  }
  eligible.sort(compareEligible);
  const ranked = eligible.map((e) => e.arm);
  const winner = ranked[0] ?? null;
  return { winner, fallbackToControl: !winner || winner.isControl === true || winner.arm === "E5a", ranked, rejected };
}

export function createBudgetGuard(hardCapUsd = DEFAULT_BUDGET_CAP_USD) {
  const cap = readFinite(hardCapUsd);
  if (cap === null || cap <= 0) throw new Error(`INVALID_BUDGET_CAP: ${hardCapUsd}`);
  let spent = 0, calls = 0;
  const parseUsd = (v) => { const n = readFinite(v); if (n === null || n < 0) throw new Error(`INVALID_BUDGET_AMOUNT: ${v}`); return n; };
  const checkBefore = (estUsd = 0) => {
    const n = parseUsd(estUsd);
    if (spent + n > cap + EPS) throw new Error(`budget_cap_exceeded: spent=${spent.toFixed(6)} next=${n.toFixed(6)} cap=${cap.toFixed(6)}`);
  };
  const recordCost = (usd) => { const n = parseUsd(usd); checkBefore(n); spent = round6(spent + n); calls += 1; return spent; };
  const recordUsage = (u) => { if (!u || typeof u !== "object") throw new Error("INVALID_BUDGET_USAGE: expected { costUsd }"); return recordCost(u.costUsd); };
  const remaining = () => round6(cap - spent);
  return {
    checkBefore, recordCost, recordUsage,
    get hardCapUsd() { return cap; }, get spentUsd() { return spent; }, get remainingUsd() { return remaining(); }, get calls() { return calls; },
    snapshot: () => ({ hardCapUsd: cap, spentUsd: spent, remainingUsd: remaining(), calls }),
  };
}

export function assertTelemetryUnchanged(beforeRows, afterRows) {
  if (!Array.isArray(beforeRows) || !Array.isArray(afterRows)) throw new Error("TELEMETRY_INVALID_INPUT: expected arrays");
  if (beforeRows.length !== afterRows.length) throw new Error(`TELEMETRY_DRIFT: row_count ${beforeRows.length} != ${afterRows.length}`);
  const afterMap = new Map(afterRows.map((r) => [String(r.card_id), r]));
  if (afterMap.size !== afterRows.length) throw new Error("TELEMETRY_DRIFT: duplicate card_id in afterRows");
  const seen = new Set();
  for (const b of beforeRows) {
    const id = String(b.card_id);
    if (seen.has(id) || !afterMap.has(id)) throw new Error(`TELEMETRY_DRIFT: card_id mismatch (${id})`);
    seen.add(id);
    const a = afterMap.get(id);
    if (Number(b.use_count ?? 0) !== Number(a.use_count ?? 0)) throw new Error(`TELEMETRY_DRIFT: ${id} use_count ${b.use_count} -> ${a.use_count}`);
    if ((b.last_used_at == null ? null : String(b.last_used_at)) !== (a.last_used_at == null ? null : String(a.last_used_at))) {
      throw new Error(`TELEMETRY_DRIFT: ${id} last_used_at ${b.last_used_at} -> ${a.last_used_at}`);
    }
  }
  return { unchanged: true, checkedRows: beforeRows.length };
}

function validateParamValue(key, val) {
  if (key === "backend") return;
  if (key === "allowAbstain") { if (typeof val !== "boolean") throw new Error(`INVALID_E5_PARAM: ${key} must be boolean`); return; }
  if (typeof val !== "number" || !Number.isFinite(val)) throw new Error(`INVALID_E5_PARAM: ${key} must be finite number`);
  if (key === "candidateLimit" && (!Number.isInteger(val) || val < 1)) throw new Error(`INVALID_E5_PARAM: ${key} must be integer >= 1`);
  if (NON_NEG_PARAMS.has(key) && val < 0) throw new Error(`INVALID_E5_PARAM: ${key} must be >= 0`);
}

export function sanitizeArmParams(kind, rawParams = {}) {
  if (!rawParams || typeof rawParams !== "object" || Array.isArray(rawParams)) throw new Error("INVALID_E5_PARAMS_JSON: expected JSON object");
  const backend = kind === "cascade" ? (rawParams.backend === undefined ? "vertex" : rawParams.backend) : kind;
  if (!VALID_BACKENDS.has(backend)) throw new Error(`INVALID_CASCADE_BACKEND: ${backend}`);
  const allowed = BACKEND_PARAM_KEYS[backend], params = {};
  for (const key of Object.keys(rawParams)) {
    if (!allowed.has(key) && !(kind === "cascade" && CASCADE_PARAM_KEYS.has(key))) throw new Error(`INVALID_E5_PARAM: disallowed parameter "${key}"`);
    validateParamValue(key, rawParams[key]);
    params[key] = rawParams[key];
  }
  return { backend, params };
}

export function estimateHydrogenCostUsd(query, hits, params = {}) {
  const limit = Math.max(1, Math.trunc(readFinite(params?.candidateLimit) ?? 25));
  const snippetChars = Math.max(0, Math.trunc(readFinite(params?.maxSnippetChars) ?? 260));
  const pool = Array.isArray(hits) ? hits.slice(0, limit) : [];
  const baseBytes = HYDROGEN_OVERHEAD_BYTES + Buffer.byteLength(String(query ?? ""), "utf8");
  const actualBytes = pool.reduce((s, h) => s + Buffer.byteLength(buildRerankPassage(h, snippetChars), "utf8") + 16, baseBytes);
  const estInputTokens = Math.max(actualBytes, baseBytes + limit * (snippetChars + 16));
  return round6((estInputTokens * HYDROGEN_PRICING_PER_1M.input + HYDROGEN_MAX_OUT_TOKENS * HYDROGEN_PRICING_PER_1M.output) / 1_000_000);
}

const readTelemetryRows = (store) => store.db.prepare("SELECT card_id, use_count, last_used_at FROM insight_cards ORDER BY card_id").all();
const loadCache = (p) => (existsSync(p) ? JSON.parse(readFileSync(p, "utf8")) : {});
const saveCache = (p, d) => writeFileSync(p, JSON.stringify(d, null, 2));
const pickBackendOpts = (backend, params) => Object.fromEntries([...BACKEND_PARAM_KEYS[backend]].filter((k) => Object.hasOwn(params, k)).map((k) => [k, params[k]]));
const parseParamsJson = (raw) => { if (raw === undefined || raw === "") return {}; try { return JSON.parse(raw); } catch (e) { throw new Error(`INVALID_E5_PARAMS_JSON: ${e.message}`); } };
const resolveDeps = (overrides) => ({ dbPath: DB_PATH, devPath: DEV_PATH, heldoutPath: HELDOUT_PATH, stateDir: STATE_DIR, expectedHeldoutSha: FROZEN_HELDOUT_SHA256, loadVectors: loadCachedVectors, createBgeClient: () => createBgeRerankerClient({ spawnImpl: spawn }), rerankers: { bge: rerankCandidatesWithBge, hydrogen: rerankCandidatesWithHydrogen, vertex: rerankCandidatesWithVertex }, log: console.log, ...overrides });

function summarizeArm(arm, label, cmp, totalCostUsd, n, extra) {
  const m = cmp.metrics;
  return { arm, label, ...extra, sliceGatePass: cmp.slice_gate.passed === true, sliceViolations: cmp.slice_gate.violations, recall5: m.recall_at_5.meanB, mrr: m.mrr.meanB, ndcg5: m.ndcg_at_5.meanB, hardNegAbstention: m.abstention_hard.meanB, overallPass: m.overall_pass_rate.meanB, dup5: m.dup_at_5.meanB, p50Ms: cmp.latency_ms.p50_B, p95Ms: cmp.latency_ms.p95_B, costUsd: round6(totalCostUsd), costPer1kUsd: Number(((totalCostUsd / n) * 1000).toFixed(4)) };
}

export function computeHeldoutVerdict(ctrl, cand, armArg, maxP95Ms = DEFAULT_MAX_P95_MS) {
  const selection = selectParetoWinner([ctrl, cand], { maxP95Ms });
  return { verdict: selection.winner?.arm === armArg ? "PROMOTED" : "REJECTED", selection };
}

async function withEvalSession(deps, fn) {
  const store = openVault(deps.dbPath, { readOnly: true });
  const bgeClient = deps.createBgeClient();
  const budget = createBudgetGuard(DEFAULT_BUDGET_CAP_USD);
  try {
    const beforeRows = readTelemetryRows(store);
    const out = await fn({ store, bgeClient, budget, vectors: deps.loadVectors() });
    assertTelemetryUnchanged(beforeRows, readTelemetryRows(store));
    return out;
  } finally { await bgeClient.close(); store.close(); }
}

async function collectBasePools(store, queries, vectors, candidateLimit) {
  const cfg = { ...E3_BASE_CFG, top: candidateLimit, apiKey: "cached", fetchImpl: makeCachedEmbedFetch(vectors) };
  await runHybridQuery(store, queries[0].query, cfg);
  const pools = [];
  for (const q of queries) {
    const t0 = performance.now();
    const res = await runHybridQuery(store, q.query, cfg);
    pools.push({ q, hits: res.hits, elapsedMs: performance.now() - t0 });
  }
  return pools;
}

async function invokeBackend(backend, q, hits, { bgeClient, budget, params, rerankers }) {
  const safe = pickBackendOpts(backend, params ?? {});
  if (backend === "bge") return rerankers.bge(q.query, hits, bgeClient, { ...safe, top: 5 });
  const estUsd = backend === "hydrogen" ? estimateHydrogenCostUsd(q.query, hits, safe) : VERTEX_CALL_COST_USD;
  budget.checkBefore(estUsd);
  const beforeCalls = budget.calls;
  const res = backend === "hydrogen"
    ? await rerankers.hydrogen(q.query, hits, { ...safe, top: 5, budgetTracker: budget })
    : await rerankers.vertex(q.query, hits, { ...safe, top: 5, model: VERTEX_RANK_MODEL, budgetTracker: budget });
  if (budget.calls === beforeCalls) { const costUsd = res?.costUsd ?? estUsd; budget.recordCost(costUsd); return { ...res, costUsd }; }
  return res;
}

async function rerankWithCache(backend, q, hits, ctx) {
  if (ctx.cache && Object.hasOwn(ctx.cache, q.id)) return ctx.cache[q.id];
  const r = await invokeBackend(backend, q, hits, ctx);
  const out = { hits: r.hits, elapsedMs: r.elapsedMs ?? 0, costUsd: r.costUsd ?? 0 };
  if (ctx.cache) { ctx.cache[q.id] = out; saveCache(ctx.cachePath, ctx.cache); }
  return out;
}

export async function evaluateArm(store, pools, kind, ctx) {
  const { backend, params } = sanitizeArmParams(kind, ctx.params ?? {});
  const rows = [];
  let totalCostUsd = 0, rerankedCount = 0;
  for (const { q, hits, elapsedMs: baseMs } of pools) {
    if (hits.length === 0) { rows.push(scoreQueryHits(store, q, [], baseMs)); continue; }
    if (kind === "cascade" && !shouldCascadeRerank(hits, params)) { rows.push(scoreQueryHits(store, q, hits, baseMs)); continue; }
    const out = await rerankWithCache(backend, q, hits, { ...ctx, params });
    totalCostUsd += out.costUsd;
    rerankedCount += 1;
    rows.push(scoreQueryHits(store, q, out.hits, baseMs + out.elapsedMs));
  }
  return { rows, totalCostUsd, rerankedCount };
}

function formatParetoTable(arms, winnerArm) {
  const pct = (v) => `${(v * 100).toFixed(1)}%`.padStart(5);
  const head = "Arm  | Label                  | Gate | Rec@5 | MRR   | nDCG5 | HardNeg | Dup5  | p95ms  | $/1k";
  return [head, ...arms.map((a) => `${a.arm}${winnerArm === a.arm ? "*" : " "} | ${String(a.label).padEnd(22)} | ${a.sliceGatePass ? "PASS" : "FAIL"} | ${pct(a.recall5)} | ${pct(a.mrr)} | ${pct(a.ndcg5)} | ${pct(a.hardNegAbstention).padStart(7)} | ${pct(a.dup5)} | ${String(a.p95Ms).padStart(6)} | $${a.costPer1kUsd.toFixed(2)}`)].join("\n");
}

export async function runDevTournament(overrides) {
  const d = resolveDeps(overrides);
  const devQ = loadJsonl(d.devPath), rowsE3 = JSON.parse(readFileSync(join(d.stateDir, "rows-e3-dev.json"), "utf8"));
  return withEvalSession(d, async ({ store, bgeClient, budget, vectors }) => {
    const pools = await collectBasePools(store, devQ, vectors, 25);
    const [cBge, cHyd, cVtx] = ["e5b-dev-scores.json", "e5c-dev-cache.json", "e5d-vertex-dev-cache.json"]
      .map((f) => ({ path: join(d.stateDir, f), data: loadCache(join(d.stateDir, f)) }));
    const cmpCtrl = compareWithDup(rowsE3, rowsE3);
    const arms = [summarizeArm("E5a", "Control E3", cmpCtrl, 0, devQ.length, { isControl: true })], comparisons = { E5a: cmpCtrl };
    for (const [id, label, kind, c] of [
      ["E5b", "BGE ONNX INT8 CPU", "bge", cBge], ["E5c", "gemini-4-hydrogen", "hydrogen", cHyd],
      ["E5d", `Vertex ${VERTEX_RANK_MODEL}`, "vertex", cVtx], ["E5e", "Conditional Cascade", "cascade", cVtx],
    ]) {
      const res = await evaluateArm(store, pools, kind, { bgeClient, budget, rerankers: d.rerankers, cache: c.data, cachePath: c.path });
      const cmp = compareWithDup(rowsE3, res.rows);
      comparisons[id] = cmp;
      arms.push(summarizeArm(id, label, cmp, res.totalCostUsd, devQ.length, { rerankedCount: res.rerankedCount }));
    }
    const selection = selectParetoWinner(arms, { maxP95Ms: DEFAULT_MAX_P95_MS });
    const report = { generated_at: new Date().toISOString(), stage: "E5-dev", split: "dev", n_queries: devQ.length, telemetry_isolated: true, budget: budget.snapshot(), arms, selection, comparisons };
    writeFileSync(join(d.stateDir, "ablation-e5-dev.json"), JSON.stringify(report, null, 2));
    d.log(formatParetoTable(arms, selection.winner?.arm));
    return report;
  });
}

export async function runEvalHeldout(armArg, paramsRaw, overrides) {
  if (!VALID_HELDOUT_ARMS.has(armArg)) throw new Error(`INVALID_E5_ARM: expected ${[...VALID_HELDOUT_ARMS].join("|")}, got ${armArg}`);
  const { params } = sanitizeArmParams(armArg, parseParamsJson(paramsRaw));
  const d = resolveDeps(overrides), actualSha = sha256File(d.heldoutPath);
  if (actualSha !== d.expectedHeldoutSha) throw new Error(`HELDOUT_SHA256_MISMATCH: expected=${d.expectedHeldoutSha} actual=${actualSha}`);
  const hoQ = loadJsonl(d.heldoutPath), rowsE3 = JSON.parse(readFileSync(join(d.stateDir, "rows-e3-heldout.json"), "utf8"));
  return withEvalSession(d, async ({ store, bgeClient, budget, vectors }) => {
    const pools = await collectBasePools(store, hoQ, vectors, params.candidateLimit ?? 25);
    const res = await evaluateArm(store, pools, armArg, { bgeClient, budget, rerankers: d.rerankers, params });
    const cmp = compareWithDup(rowsE3, res.rows);
    const ctrl = summarizeArm("E5a", "Control E3", compareWithDup(rowsE3, rowsE3), 0, hoQ.length, { isControl: true });
    const cand = summarizeArm(armArg, `Held-Out ${armArg}`, cmp, res.totalCostUsd, hoQ.length, { params, rerankedCount: res.rerankedCount });
    const { verdict, selection } = computeHeldoutVerdict(ctrl, cand, armArg, DEFAULT_MAX_P95_MS);
    const report = { generated_at: new Date().toISOString(), stage: "E5", split: "heldout", n_queries: hoQ.length, arm: armArg, params, verdict, telemetry_isolated: true, heldout_sha256: actualSha, budget: budget.snapshot(), summary: cand, control: ctrl, selection, heldout: cmp };
    writeFileSync(join(d.stateDir, "ablation-e5-latest.json"), JSON.stringify(report, null, 2));
    d.log(JSON.stringify({ stage: "E5", arm: armArg, verdict, heldout_sha256: actualSha, summary: cand }, null, 2));
    return report;
  });
}

export async function main(argv, overrides) {
  const [mode, armArg, paramsRaw] = argv;
  if (mode === "dev-tournament") return runDevTournament(overrides);
  if (mode === "eval-heldout") return runEvalHeldout(armArg, paramsRaw, overrides);
  throw new Error(`INVALID_E5_MODE: expected dev-tournament | eval-heldout <arm> <paramsJson>, got ${mode || "(none)"}`);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));
