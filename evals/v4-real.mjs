import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { hash, instant, integer } from "../src/memory/policy.mjs";
import { currentItems, openMemory } from "../src/memory/store.mjs";
import { migrateSnapshot, withSnapshot } from "../src/memory/migrate.mjs";
import { ask } from "../src/memory/retrieve.mjs";
import { openVault } from "../src/vault/store.mjs";
import { sanitizeUntrustedText } from "../src/vault/fence.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";
import { validateEvalV3Suite } from "./eval-v3-schema.mjs";
import { compareEvalV3Runs, scoreEvalV3Query, summarizeEvalV3Rows } from "./eval-v3-grader.mjs";
import { legacySearch } from "./v4-synthetic.mjs";
import { REAL, auditEvidence, pareto } from "./v4-metrics.mjs";
import { percentile } from "./stats.mjs";

export function readQueries(file, expected, split = "heldout") {
  const bytes = readFileSync(file);
  if (!expected || expected !== hash(bytes)) throw Error("SPLIT_HASH_MISMATCH");
  const rows = bytes.toString("utf8").trim().split(/\r?\n/).map(s => JSON.parse(s));
  if (!rows.length || rows.some(r => r.split !== split) || !validateEvalV3Suite(rows).ok) throw Error("INVALID_V3_SPLIT");
  return rows;
}

export function cachedVector(dir, query) {
  const key = hash(JSON.stringify([GEMINI_MODELS.embed, 768, sanitizeUntrustedText(query)]));
  let cached;
  try { cached = JSON.parse(readFileSync(join(dir, key + ".json"), "utf8")); }
  catch { throw Error("MISSING_EMBEDDING_CACHE"); }
  const v = cached.values;
  if (!Array.isArray(v) || v.length !== 768 || !v.every(Number.isFinite) || !v.some(Boolean)) throw Error("INVALID_VECTOR");
  return v;
}

// A migrated card can stand for its single source post. A future link,
// another scope or an arbitrary numeric prefix must never earn credit.
export function linkedPosts(db, clock) {
  const lookup = db.prepare(`WITH eligible AS NOT MATERIALIZED (SELECT i.id FROM sb_items i WHERE ${currentItems})
    SELECT e.dst FROM sb_edges e JOIN eligible a ON a.id=e.src JOIN eligible b ON b.id=e.dst
    WHERE e.src=$id AND e.relation='depends_on' AND e.dst GLOB 'post:*'
      AND e.valid_from<=$at AND e.available_at<=$known LIMIT 2`);
  return {
    get(id) {
      const targets = lookup.all({ ...clock, id });
      if (targets.length !== 1 || !/^post:[1-9]\d*$/.test(targets[0].dst)) return;
      const post_pk = Number(targets[0].dst.slice(5));
      if (Number.isSafeInteger(post_pk)) return { post_pk };
    },
  };
}

export function gradeRealCase(question, response, ms, linked) {
  const baseline = Array.isArray(response);
  const hits = baseline ? response : response.hits.map(h => ({
    entity_key: h.id, ...(h.id.startsWith("card:") ? linked?.get(h.id) : {}),
  }));
  const score = scoreEvalV3Query(question, hits, ms);
  const packet = baseline ? {
    hits: hits.map(h => ({ id: h.entity_key })),
    related: hits.flatMap(h => [h.superseded_by, h.canonical_card_id,
      ...(h.contested_by ?? []).map(c => c.card_id), ...(h.evidence_sources ?? []).map(c => c.card_id)]
      .filter(Boolean).map(id => ({ id: "card:" + id }))),
    contradictions: [], abstained: hits.length === 0,
  } : response;
  const audit = auditEvidence(packet, question.forbidden_card_ids?.map(id => "card:" + id));
  score.abstained = audit.abstained;
  score.forbidden_leak ||= audit.leak;
  score.pass &&= !score.forbidden_leak && (question.expect_abstain ? audit.abstained
    : !packet.abstained && (baseline || packet.hits.every(h => packet.citations.some(c => c.id === h.id))));
  return score;
}

function meter(db) {
  return db.prepare(`SELECT total_changes() AS writes, SUM(use_count) AS uses,
    MAX(last_used_at) AS last_use FROM insight_cards`).get();
}

function summarizeReal(name, rows, reference, cold, times) {
  const summary = summarizeEvalV3Rows(rows);
  const { metrics, slice_gate } = compareEvalV3Runs(reference, rows);
  const slices = {};
  for (const slice of slice_gate.slices) {
    slices[slice.bucket] = { n: slice.n, pass: slice.valueB, metric: slice.primary_metric };
  }
  return { name, n: rows.length, positives: summary.positive_count,
    pass: summary.overall_pass_rate, recall_at_5: summary.strict_recall_at_5,
    mrr_at_5: summary.strict_mrr, ndcg_at_5: summary.strict_ndcg_at_5,
    temporal: null, contradiction: null, multi_hop: summary.multi_hop_all_found, abstention: summary.abstention_all,
    in_vocab: summary.abstention_in_vocab_false_premise, ooc: summary.abstention_out_of_corpus,
    forbidden_leak: summary.forbidden_leak_rate,
    p50_ms: percentile(times, 50), p95_ms: percentile(times, 95), cold_ms: cold, cost_usd: 0,
    slices, paired: metrics, gate: { passed: slice_gate.passed, failed: slice_gate.violations.map(v => v.bucket) } };
}

async function compare(snapshot, rows, vectors, { rounds, asOf, sha256, split }) {
  const path = join(dirname(snapshot), "projection.sqlite");
  const migration = migrateSnapshot(snapshot, path);
  const v3 = openVault(snapshot, { readOnly: true });
  v3.db.exec("PRAGMA query_only=ON");
  const v4 = openMemory(path);
  const before = meter(v3.db);
  const linked = linkedPosts(v4.db, v4.view({ as_of: asOf }).clock);
  const names = ["v3", "v4-fast", "v4-deep"];
  const measurements = names.map(() => []), scores = names.map(() => []), cold = [];
  const digests = names.map(() => []);
  async function run(name, query, values) {
    if (name === "v3") return legacySearch(v3, query, values);
    return ask(v4, query, { mode: name.slice(3), as_of: asOf,
      queryVector: { model: GEMINI_MODELS.embed, values }, limit: 5 });
  }
  try {
    // A constant unit vector builds the matrices without sampling a labelled query.
    const unit = Array.from({ length: 768 }, (_, i) => Number(i === 0));
    for (const name of names) {
      const t = performance.now();
      await run(name, "initialization", unit);
      cold.push(performance.now() - t);
    }
    for (let round = 0; round < rounds; round++) {
      for (const [i, question] of rows.entries()) {
        for (let j = 0; j < names.length; j++) {
          const arm = (i + round + j) % names.length;
          const t = performance.now();
          const response = await run(names[arm], question.query, vectors[i]);
          const ms = performance.now() - t;
          measurements[arm].push(ms);
          const result = gradeRealCase(question, response, ms, linked);
          const digest = hash(JSON.stringify([response, result.grades, result.pass]));
          if (!round) {
            scores[arm].push(result);
            digests[arm].push(digest);
          } else if (digests[arm][i] !== digest) throw Error("NONDETERMINISTIC_REPLAY");
        }
      }
    }
    const arms = names.map((name, i) => summarizeReal(name, scores[i], scores[0], cold[i], measurements[i]));
    if (JSON.stringify(meter(v3.db)) !== JSON.stringify(before) ||
        v4.db.prepare("SELECT total_changes() AS n").get().n !== 0) throw Error("TELEMETRY_MUTATION");
    return { label: REAL, migration, split, sha256, rounds, as_of: asOf, vectors: vectors.length,
      telemetry_unchanged: true, arms, frontier: pareto(arms) };
  } finally { v4.close(); v3.close(); }
}

function evidenceKeys(rows) {
  const keys = new Set();
  for (const row of rows) {
    for (const group of [row, ...(row.hop_groups ?? [])]) {
      for (const pk of group.expected_post_pks ?? []) keys.add("post:" + pk);
      for (const field of ["expected_card_ids", "secondary_card_ids", "forbidden_card_ids"]) {
        for (const id of group[field] ?? []) keys.add("card:" + id);
      }
    }
  }
  return keys;
}

export function readSplit({ queries, sha256, dev, devHash, split = "heldout" }) {
  const rows = readQueries(queries, sha256, split);
  if (Boolean(dev) !== Boolean(devHash)) throw Error("INCOMPLETE_DEV_SPLIT");
  const development = dev ? readQueries(dev, devHash, "dev") : [];
  const both = rows.concat(development);
  const normalized = both.map(q => q.query.normalize("NFKC").toLowerCase().trim().replace(/\s+/g, " "));
  if (!validateEvalV3Suite(both).ok || new Set(normalized).size !== both.length
      || !evidenceKeys(rows).isDisjointFrom(evidenceKeys(development))) {
    throw Error("SPLIT_OVERLAP");
  }
  return { rows, development };
}

export async function runReal({ source, queries, sha256, embeddings, rounds = 1, asOf, dev, devHash, split = "heldout" }) {
  integer(rounds, 1, 20, "ROUNDS");
  const { rows, development } = readSplit({ queries, sha256, split, dev, devHash });
  const vectors = rows.map(q => cachedVector(embeddings, q.query));
  const options = { rounds, asOf: instant(asOf ?? new Date().toISOString()), sha256, split };
  const report = await withSnapshot(source, file => compare(file, rows, vectors, options));
  if (dev) report.development = { sha256: devHash, n: development.length, disjoint_evidence: true };
  return report;
}
