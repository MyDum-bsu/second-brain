#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { openVault } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { GEMINI_MODELS, embedText, loadGeminiApiKey } from "../src/intelligence/gemini4.mjs";
import {
  comparePairedExperiments,
  sha256File,
  DEFAULT_RESAMPLE_ITERATIONS,
  DEFAULT_STATS_SEED,
  DEFAULT_MAX_SLICE_DROP,
} from "./stats.mjs";
import { assertAllowedEvalModel, createEvalBudgetTracker, PRICING_PER_1M } from "./memory-v2.mjs";

const DB_PATH = process.env.PERSONAL_INTEL_DB || legacyPath("vault.sqlite");
const REPO_ROOT = resolve(import.meta.dirname, "..");
const DEV_PATH = join(REPO_ROOT, "evals/golden-v2-dev.jsonl");
const HELDOUT_PATH = join(REPO_ROOT, "evals/golden-v2-heldout.jsonl");
const CACHE_PATH = legacyPath("eval-v21-query-vecs.json");
const OUT_JSON = legacyPath("ablation-e1-latest.json");
const HARD_CAP_USD = Number(process.env.EVAL_HARD_CAP_USD || 1.0);

const loadGeminiKey = loadGeminiApiKey;

function loadJsonl(p) {
  return readFileSync(p, "utf8").trim().split("\n").map((l) => JSON.parse(l));
}

function hitCardId(hit) {
  if (hit?.card_id) return String(hit.card_id);
  const k = String(hit?.entity_key || "");
  return k.startsWith("card:") ? k.slice(5) : null;
}

function hitPostPk(hit) {
  const k = String(hit?.entity_key || "");
  if (k.startsWith("post:")) return Number(k.slice(5));
  return null;
}

function hitMatchesGroup(hit, group) {
  const cid = hitCardId(hit);
  const pk = hitPostPk(hit);
  const slug = String(hit?.source_slug || "");
  if (cid && (group.expected_card_ids || []).includes(cid)) return true;
  if (pk !== null && (group.expected_post_pks || []).includes(pk)) return true;
  if (slug && (group.expected_sources || []).includes(slug)) {
    // If specific cards/pks aren't mandated, source match suffices
    if (!(group.expected_card_ids?.length) && !(group.expected_post_pks?.length)) return true;
    // Even if cards/pks are listed, matching expected source in multi-hop / repo / handbook counts when relevant
    if (group.allow_source_fallback !== false) return true;
  }
  return false;
}

function computeNdcg5(gains) {
  const dcg = gains.reduce((acc, g, idx) => acc + (g / Math.log2(idx + 2)), 0);
  const ideal = [...gains].sort((a, b) => b - a);
  const idcg = ideal.reduce((acc, g, idx) => acc + (g / Math.log2(idx + 2)), 0);
  if (idcg === 0) return 0;
  // Also normalize against having at least 1 relevant doc in corpus
  const idealUnit = 1 / Math.log2(2);
  return Math.min(1, dcg / Math.max(idcg, idealUnit));
}

function getRebuttalIds(store, expectedCardIds) {
  const out = new Set();
  for (const cid of expectedCardIds || []) {
    const row = store.getCardById(cid);
    if (!row || row.truth_status !== "contested") continue;
    let parsed = [];
    try { parsed = JSON.parse(row.contested_by || "[]"); } catch {}
    for (const e of parsed) {
      const id = typeof e === "string" ? e : e?.card_id;
      if (id) out.add(String(id));
    }
  }
  return out;
}

function scoreQueryHits(store, q, hits, latencyMs) {
  const top5 = (hits || []).slice(0, 5);
  const abstained = top5.length === 0;
  const forbidden = new Set(q.forbidden_card_ids || []);
  const expectedCards = new Set(q.expected_card_ids || []);
  const expectedPks = new Set((q.expected_post_pks || []).map(Number));
  const expectedSources = new Set(q.expected_sources || []);
  const rebuttalIds = q.require_contested ? getRebuttalIds(store, q.expected_card_ids) : new Set();

  const isHitRelevant = (h) => {
    const cid = hitCardId(h);
    const pk = hitPostPk(h);
    const slug = String(h?.source_slug || "");
    if (cid && forbidden.has(cid)) return false;
    if (cid && expectedCards.has(cid)) return true;
    if (pk !== null && expectedPks.has(pk)) return true;
    if (q.bucket === "multi_hop_synthesis" && Array.isArray(q.hop_groups)) {
      return q.hop_groups.some((g) => hitMatchesGroup(h, g));
    }
    if (slug && expectedSources.has(slug)) {
      // For temporal queries with forbidden cards, require exact active card match
      if (forbidden.size > 0) return false;
      return true;
    }
    if (expectedCards.size === 0 && expectedPks.size === 0 && expectedSources.size === 0 && !q.expect_abstain) {
      return top5.length > 0;
    }
    return false;
  };

  let firstRelRank = null;
  let firstForbiddenRank = null;
  let contestedHit = false;
  let rebuttalHit = false;
  const gains = [];

  top5.forEach((h, idx) => {
    const rank = idx + 1;
    const cid = hitCardId(h);
    if (cid && forbidden.has(cid) && firstForbiddenRank === null) firstForbiddenRank = rank;
    const rel = isHitRelevant(h);
    gains.push(rel ? 1 : 0);
    if (rel && firstRelRank === null) firstRelRank = rank;
    if (q.require_contested) {
      if (cid && h.truth_status === "contested" && (expectedCards.size === 0 || expectedCards.has(cid))) {
        contestedHit = true;
      }
      if (cid && rebuttalIds.has(cid)) rebuttalHit = true;
    }
  });

  const recallHit = firstRelRank !== null;
  const rr = firstRelRank !== null ? 1 / firstRelRank : 0;
  const ndcg5 = computeNdcg5(gains);

  // Temporal pass: active hit present AND strictly outranks any forbidden superseded card (and top1 is not forbidden)
  let temporalPass = recallHit;
  if (q.bucket === "temporal_knowledge_updates" && forbidden.size > 0) {
    const top1Cid = top5[0] ? hitCardId(top5[0]) : null;
    const activeBeatsForbidden = firstRelRank !== null && (firstForbiddenRank === null || firstRelRank < firstForbiddenRank);
    temporalPass = recallHit && top1Cid !== null && !forbidden.has(top1Cid) && activeBeatsForbidden;
  }

  // Multi-hop pass: >= min_distinct_hops distinct hop groups covered in Top-5
  let multiHopPass = recallHit;
  let matchedHops = 0;
  if (q.bucket === "multi_hop_synthesis" && Array.isArray(q.hop_groups)) {
    for (const grp of q.hop_groups) {
      if (top5.some((h) => hitMatchesGroup(h, grp))) matchedHops += 1;
    }
    multiHopPass = matchedHops >= (q.min_distinct_hops || 2);
  }

  const contradictionPass = q.require_contested ? (contestedHit || rebuttalHit) : recallHit;

  let pass = recallHit;
  if (q.expect_abstain) pass = abstained;
  else if (q.bucket === "temporal_knowledge_updates") pass = temporalPass;
  else if (q.bucket === "multi_hop_synthesis") pass = multiHopPass;
  else if (q.bucket === "contradiction_recall") pass = contradictionPass;

  return {
    id: q.id,
    split: q.split,
    bucket: q.bucket,
    sub_bucket: q.sub_bucket || null,
    expect_abstain: Boolean(q.expect_abstain),
    recall_hit: recallHit,
    first_relevant_rank: firstRelRank,
    first_forbidden_rank: firstForbiddenRank,
    rr,
    ndcg5,
    abstained,
    temporal_pass: temporalPass,
    multi_hop_pass: multiHopPass,
    matched_hops: matchedHops,
    contradiction_pass: contradictionPass,
    pass,
    hit_count: top5.length,
    top1_key: top5[0]?.entity_key || null,
    top1_cosine: top5[0]?.cosine ?? null,
    top1_status: top5[0]?.truth_status ?? null,
    latency_ms: Number(latencyMs.toFixed(3)),
  };
}

async function ensureQueryVectors(queries, apiKey, budget) {
  assertAllowedEvalModel(GEMINI_MODELS.embed, "embed");
  let cache = { model: GEMINI_MODELS.embed, dimensions: 768, vectors: {} };
  if (existsSync(CACHE_PATH)) {
    try { cache = JSON.parse(readFileSync(CACHE_PATH, "utf8")); } catch {}
  }
  let embeddedNow = 0;
  for (const q of queries) {
    if (Array.isArray(cache.vectors[q.query]) && cache.vectors[q.query].length === 768) continue;
    const estTok = Math.max(1, Math.ceil(Buffer.byteLength(q.query, "utf8") / 3));
    const estCost = (estTok / 1_000_000) * PRICING_PER_1M[GEMINI_MODELS.embed].input;
    budget.checkBeforeCall("embed_v21_queries", estCost);
    const vec = await embedText({ text: q.query, model: GEMINI_MODELS.embed, outputDimensionality: 768, apiKey });
    budget.record("embed_v21_queries", GEMINI_MODELS.embed, estCost, { promptTokens: estTok });
    cache.vectors[q.query] = Array.from(vec);
    embeddedNow += 1;
  }
  mkdirSync(dirname(CACHE_PATH), { recursive: true });
  writeFileSync(CACHE_PATH, JSON.stringify(cache), "utf8");
  return { vectors: cache.vectors, embeddedNow };
}

function makeCachedEmbedFetch(vectors) {
  return async (_url, init = {}) => {
    const body = JSON.parse(String(init.body || "{}"));
    const text = body?.content?.parts?.map((p) => p.text || "").join("") || "";
    const values = vectors[text];
    if (!values) throw new Error(`CACHE_MISS:${text.slice(0, 60)}`);
    return {
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values } }),
      text: async () => "",
    };
  };
}

async function runArm(store, queries, vectors, armConfig) {
  const fetchImpl = makeCachedEmbedFetch(vectors);
  // Warm up vector index cache on first query so latencies reflect steady-state warm serving
  await runHybridQuery(store, queries[0].query, { ...armConfig, apiKey: "cached", fetchImpl });

  const rows = [];
  for (const q of queries) {
    const t0 = performance.now();
    const res = await runHybridQuery(store, q.query, {
      ...armConfig,
      apiKey: "cached",
      fetchImpl,
    });
    const elapsed = performance.now() - t0;
    rows.push(scoreQueryHits(store, q, res.hits, elapsed));
  }
  return rows;
}

async function main() {
  const apiKey = loadGeminiKey();
  const budget = createEvalBudgetTracker(HARD_CAP_USD);
  const devQueries = loadJsonl(DEV_PATH);
  const heldoutQueries = loadJsonl(HELDOUT_PATH);
  const allQueries = [...devQueries, ...heldoutQueries];

  const store = openVault(DB_PATH, { readOnly: true });
  const preTelemetry = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();

  const { vectors, embeddedNow } = await ensureQueryVectors(allQueries, apiKey, budget);

  // E0_prod: old tg-vault search (minCosine=0, no Living Truth suppression/exclusion)
  const e0Config = {
    top: 5,
    mode: "hybrid",
    docKinds: ["card", "post"],
    minCosine: 0,
    includeArchived: true,
    includeSuperseded: true,
    applyLivingTruth: false,
  };
  // E1_prod: unified prod tg-vault search (minCosine=0.65, archived excluded, superseded 0.3x + banner)
  const e1Config = {
    top: 5,
    mode: "hybrid",
    docKinds: ["card", "post"],
    minCosine: 0.65,
    includeArchived: false,
    includeSuperseded: false,
    applyLivingTruth: true,
  };

  const devE0 = await runArm(store, devQueries, vectors, e0Config);
  const devE1 = await runArm(store, devQueries, vectors, e1Config);
  const hoE0 = await runArm(store, heldoutQueries, vectors, e0Config);
  const hoE1 = await runArm(store, heldoutQueries, vectors, e1Config);

  const postTelemetry = store.db.prepare("SELECT COALESCE(SUM(use_count),0) AS s, COUNT(last_used_at) AS c FROM insight_cards").get();
  store.close();

  const telemetryIsolated = preTelemetry.s === postTelemetry.s && preTelemetry.c === postTelemetry.c;
  if (!telemetryIsolated) {
    throw new Error(`TELEMETRY_MUTATION_DETECTED:${JSON.stringify({ preTelemetry, postTelemetry })}`);
  }

  const statsOpts = {
    iterations: DEFAULT_RESAMPLE_ITERATIONS,
    seed: DEFAULT_STATS_SEED,
    maxSliceDrop: DEFAULT_MAX_SLICE_DROP,
  };

  const devCmp = comparePairedExperiments(devE0, devE1, statsOpts);
  const hoCmp = comparePairedExperiments(hoE0, hoE1, statsOpts);
  const allCmp = comparePairedExperiments([...devE0, ...hoE0], [...devE1, ...hoE1], statsOpts);

  const report = {
    generated_at: new Date().toISOString(),
    experiment: "E0_prod_vs_E1_prod",
    telemetry_isolated: telemetryIsolated,
    pre_telemetry: preTelemetry,
    post_telemetry: postTelemetry,
    datasets: {
      dev: { path: DEV_PATH, count: devQueries.length, sha256: sha256File(DEV_PATH) },
      heldout: { path: HELDOUT_PATH, count: heldoutQueries.length, sha256: sha256File(HELDOUT_PATH) },
    },
    budget: {
      ...budget.snapshot(),
      queries_embedded_now: embeddedNow,
      openai_usd: 0,
    },
    configs: { E0_prod: e0Config, E1_prod: e1Config },
    dev: devCmp,
    heldout: hoCmp,
    combined_180: allCmp,
    changed_cases_dev: devE0.map((a, i) => ({ a, b: devE1[i] })).filter(({ a, b }) => a.pass !== b.pass || a.abstained !== b.abstained || a.top1_key !== b.top1_key).map(({ a, b }) => ({
      id: a.id, bucket: a.bucket, sub_bucket: a.sub_bucket,
      e0_pass: a.pass, e1_pass: b.pass,
      e0_abstained: a.abstained, e1_abstained: b.abstained,
      e0_top1: a.top1_key, e1_top1: b.top1_key,
      e0_top1_cos: a.top1_cosine, e1_top1_cos: b.top1_cosine,
    })),
    changed_cases_heldout: hoE0.map((a, i) => ({ a, b: hoE1[i] })).filter(({ a, b }) => a.pass !== b.pass || a.abstained !== b.abstained || a.top1_key !== b.top1_key).map(({ a, b }) => ({
      id: a.id, bucket: a.bucket, sub_bucket: a.sub_bucket,
      e0_pass: a.pass, e1_pass: b.pass,
      e0_abstained: a.abstained, e1_abstained: b.abstained,
      e0_top1: a.top1_key, e1_top1: b.top1_key,
      e0_top1_cos: a.top1_cosine, e1_top1_cos: b.top1_cosine,
    })),
  };

  writeFileSync(OUT_JSON, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify({
    ok: true,
    telemetry_isolated: report.telemetry_isolated,
    budget: report.budget,
    heldout_sha256: report.datasets.heldout.sha256,
    dev_metrics: report.dev.metrics,
    dev_slice_gate: report.dev.slice_gate,
    dev_latency: report.dev.latency_ms,
    heldout_metrics: report.heldout.metrics,
    heldout_slice_gate: report.heldout.slice_gate,
    heldout_latency: report.heldout.latency_ms,
    changed_dev: report.changed_cases_dev.length,
    changed_heldout: report.changed_cases_heldout.length,
  }, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
