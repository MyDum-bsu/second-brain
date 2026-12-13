#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { openVault } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import {
  comparePairedExperiments,
  pairedPermutationTest,
  pairedBootstrapCI,
  sha256File,
  DEFAULT_RESAMPLE_ITERATIONS,
  DEFAULT_STATS_SEED,
  DEFAULT_MAX_SLICE_DROP,
} from "./stats.mjs";

const DB_PATH = process.env.PERSONAL_INTEL_DB || legacyPath("vault.sqlite");
const REPO_ROOT = resolve(import.meta.dirname, "..");
const DEV_PATH = join(REPO_ROOT, "evals/golden-v2-dev.jsonl");
const HELDOUT_PATH = join(REPO_ROOT, "evals/golden-v2-heldout.jsonl");
const CACHE_PATH = legacyPath("eval-v21-query-vecs.json");
const STATE_DIR = legacyPath();

export function loadJsonl(p) {
  return readFileSync(p, "utf8").trim().split("\n").map((l) => JSON.parse(l));
}

export function loadCachedVectors() {
  if (!existsSync(CACHE_PATH)) throw new Error(`Missing cached query vectors at ${CACHE_PATH}`);
  return JSON.parse(readFileSync(CACHE_PATH, "utf8")).vectors;
}

export function makeCachedEmbedFetch(vectors) {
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

function hitCardIds(hit) {
  const ids = new Set();
  if (hit?.card_id) ids.add(String(hit.card_id));
  const k = String(hit?.entity_key || "");
  if (k.startsWith("card:")) ids.add(k.slice(5));
  if (hit?.matched_alias_card_id) ids.add(String(hit.matched_alias_card_id));
  for (const ev of Array.isArray(hit?.evidence_sources) ? hit.evidence_sources : []) {
    if (ev?.card_id) ids.add(String(ev.card_id));
  }
  return ids;
}

function hitSources(hit) {
  const out = new Set();
  if (hit?.source_slug) out.add(String(hit.source_slug));
  for (const ev of Array.isArray(hit?.evidence_sources) ? hit.evidence_sources : []) {
    if (ev?.source_slug) out.add(String(ev.source_slug));
  }
  return out;
}

function hitPostPk(hit) {
  if (hit?.post_pk !== null && hit?.post_pk !== undefined) return Number(hit.post_pk);
  const k = String(hit?.entity_key || "");
  if (k.startsWith("post:")) return Number(k.slice(5));
  return null;
}

function hitMatchesGroup(hit, group) {
  const cids = hitCardIds(hit);
  const pk = hitPostPk(hit);
  const srcs = hitSources(hit);
  for (const cid of group.expected_card_ids || []) {
    if (cids.has(cid)) return true;
  }
  if (pk !== null && (group.expected_post_pks || []).includes(pk)) return true;
  for (const s of group.expected_sources || []) {
    if (srcs.has(s)) {
      if (!(group.expected_card_ids?.length) && !(group.expected_post_pks?.length)) return true;
      if (group.allow_source_fallback !== false) return true;
    }
  }
  return false;
}

function computeNdcg5(gains) {
  const dcg = gains.reduce((acc, g, idx) => acc + (g / Math.log2(idx + 2)), 0);
  const ideal = [...gains].sort((a, b) => b - a);
  const idcg = ideal.reduce((acc, g, idx) => acc + (g / Math.log2(idx + 2)), 0);
  if (idcg === 0) return 0;
  return Math.min(1, dcg / Math.max(idcg, 1 / Math.log2(2)));
}

function computeDupAt5(store, top5) {
  if (top5.length <= 1) return 0;
  let dupSlots = 0;
  for (let i = 1; i < top5.length; i += 1) {
    let isDup = false;
    for (let j = 0; j < i; j += 1) {
      const cos = store.cosineBetweenEntityKeys(top5[i].entity_key, top5[j].entity_key);
      if (cos !== null && cos >= 0.92) {
        isDup = true;
        break;
      }
    }
    if (isDup) dupSlots += 1;
  }
  return dupSlots / top5.length;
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

export function scoreQueryHits(store, q, hits, latencyMs) {
  const top5 = (hits || []).slice(0, 5);
  const abstained = top5.length === 0;
  const forbidden = new Set(q.forbidden_card_ids || []);
  const expectedCards = new Set(q.expected_card_ids || []);
  const expectedPks = new Set((q.expected_post_pks || []).map(Number));
  const expectedSources = new Set(q.expected_sources || []);
  const rebuttalIds = q.require_contested ? getRebuttalIds(store, q.expected_card_ids) : new Set();

  const isHitRelevant = (h) => {
    const primaryCid = h?.card_id || (String(h?.entity_key || "").startsWith("card:") ? String(h.entity_key).slice(5) : null);
    if (primaryCid && forbidden.has(primaryCid)) return false;
    const cids = hitCardIds(h);
    for (const ec of expectedCards) {
      if (cids.has(ec)) return true;
    }
    const pk = hitPostPk(h);
    if (pk !== null && expectedPks.has(pk)) return true;
    if (q.bucket === "multi_hop_synthesis" && Array.isArray(q.hop_groups)) {
      return q.hop_groups.some((g) => hitMatchesGroup(h, g));
    }
    const srcs = hitSources(h);
    for (const s of expectedSources) {
      if (srcs.has(s)) {
        if (forbidden.size > 0) return false;
        return true;
      }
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
    const primaryCid = h?.card_id || (String(h?.entity_key || "").startsWith("card:") ? String(h.entity_key).slice(5) : null);
    if (primaryCid && forbidden.has(primaryCid) && firstForbiddenRank === null) firstForbiddenRank = rank;
    const rel = isHitRelevant(h);
    gains.push(rel ? 1 : 0);
    if (rel && firstRelRank === null) firstRelRank = rank;
    if (q.require_contested) {
      const cids = hitCardIds(h);
      const matchExp = expectedCards.size === 0 || [...expectedCards].some((ec) => cids.has(ec));
      if (h.truth_status === "contested" && matchExp) contestedHit = true;
      for (const rId of rebuttalIds) {
        if (cids.has(rId)) rebuttalHit = true;
      }
    }
  });

  const recallHit = firstRelRank !== null;
  const rr = firstRelRank !== null ? 1 / firstRelRank : 0;
  const ndcg5 = computeNdcg5(gains);
  const dupAt5 = computeDupAt5(store, top5);

  let temporalPass = recallHit;
  if (q.bucket === "temporal_knowledge_updates" && forbidden.size > 0) {
    const top1Cid = top5[0]?.card_id || (String(top5[0]?.entity_key || "").startsWith("card:") ? String(top5[0].entity_key).slice(5) : null);
    const activeBeatsForbidden = firstRelRank !== null && (firstForbiddenRank === null || firstRelRank < firstForbiddenRank);
    temporalPass = recallHit && top1Cid !== null && !forbidden.has(top1Cid) && activeBeatsForbidden;
  }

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
    dup_at_5: Number(dupAt5.toFixed(4)),
    abstained,
    temporal_pass: temporalPass,
    multi_hop_pass: multiHopPass,
    matched_hops: matchedHops,
    contradiction_pass: contradictionPass,
    pass,
    hit_count: top5.length,
    top1_key: top5[0]?.entity_key || null,
    top1_cosine: top5[0]?.cosine ?? null,
    latency_ms: Number(latencyMs.toFixed(3)),
  };
}

export async function runConfigOnSplit(store, queries, vectors, armConfig) {
  const fetchImpl = makeCachedEmbedFetch(vectors);
  // Warm up index once
  await runHybridQuery(store, queries[0].query, { ...armConfig, apiKey: "cached", fetchImpl });
  const rows = [];
  for (const q of queries) {
    const t0 = performance.now();
    const res = await runHybridQuery(store, q.query, { ...armConfig, apiKey: "cached", fetchImpl });
    const elapsed = performance.now() - t0;
    rows.push(scoreQueryHits(store, q, res.hits, elapsed));
  }
  return rows;
}

export function compareWithDup(rowsA, rowsB) {
  const base = comparePairedExperiments(rowsA, rowsB, {
    iterations: DEFAULT_RESAMPLE_ITERATIONS,
    seed: DEFAULT_STATS_SEED,
    maxSliceDrop: DEFAULT_MAX_SLICE_DROP,
  });
  const nonEmptyA = rowsA.filter((r) => !r.expect_abstain);
  const nonEmptyB = rowsB.filter((r) => !r.expect_abstain);
  const dupA = nonEmptyA.map((r) => r.dup_at_5);
  const dupB = nonEmptyB.map((r) => r.dup_at_5);
  const perm = pairedPermutationTest(dupA, dupB, { iterations: DEFAULT_RESAMPLE_ITERATIONS, seed: DEFAULT_STATS_SEED });
  const boot = pairedBootstrapCI(dupA, dupB, { iterations: DEFAULT_RESAMPLE_ITERATIONS, seed: DEFAULT_STATS_SEED });
  base.metrics.dup_at_5 = {
    n: perm.n,
    meanA: perm.meanA,
    meanB: perm.meanB,
    delta: perm.delta,
    pValue: perm.pValue,
    significant05: perm.significant05,
    nonZeroDiffs: perm.nonZeroDiffs,
    ci95: [boot.ciLow, boot.ciHigh],
  };
  return base;
}

export { DB_PATH, DEV_PATH, HELDOUT_PATH, STATE_DIR, sha256File };
