import { openVault } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { ask } from "../src/memory/retrieve.mjs";
import { LOCAL_MODEL, localEmbedding } from "../src/memory/vectors.mjs";
import { PUBLIC, gradeCase, loadPublicSuite, pareto, sliceGate, summarize } from "./v4-metrics.mjs";

export async function legacySearch(store, query, vector) {
  const response = await runHybridQuery(store, query, {
    publicOnly: true, top: 5, mode: "hybrid", rerank: "none", apiKey: "offline",
    fetchImpl: async () => ({ ok: true, json: () => ({ embedding: { values: vector } }) }),
  });
  if (response.mode !== "hybrid") throw Error("BASELINE_VECTOR_DROPPED");
  return response.hits;
}

// One indexed object per observation. Give v3 the final truth labels it could store,
// including the contested_by and superseded_by links. Both arms use identical vectors.
function baseline(store, memory, records) {
  const toDoc = new Map(), byKey = new Map(records.map(row => [row.id, row]));
  const at = { as_of: "2026-12-01" };
  const disputed = new Map();
  for (const cluster of memory.contradictions(at)) {
    for (const a of cluster.items) disputed.set(a.id, cluster.items.filter(b => a.id !== b.id).map(b => b.id));
  }
  for (const [index, row] of records.entries()) {
    const { source_id } = store.upsertSource({ slug: row.source, source_kind: "channel" });
    const raw_text = [row.title, row.search_context, row.text].filter(Boolean).join("\n");
    const post = store.upsertPost({ source_id, msg_id: index + 1, raw_text, permalink: row.ref ?? row.id,
      posted_at: row.event_time }, row.source);
    const card = row.layer !== "episodic";
    if (card) {
      const now = memory.cite(row.id, at);
      store.upsertInsightCard({ card_id: row.id, source_id, post_pk: post.post_pk,
        insight_type: "workflow", title: row.title, verbatim_quote: row.text,
        concrete_mechanism: row.search_context ?? "", original_permalink: row.ref ?? row.id,
        model_used: "fixture" }, row.source);
      store.db.prepare("DELETE FROM vault_fts WHERE entity_key=?").run("post:" + post.post_pk);
      const other = disputed.get(row.id);
      store.db.prepare("UPDATE insight_cards SET truth_status=?,superseded_by=?,contested_by=? WHERE card_id=?")
        .run(other ? "contested" : now.status, now.superseded_by,
          other ? JSON.stringify(other.map(card_id => ({ card_id, reason: "conflicting claim" }))) : null, row.id);
    }
    const doc_kind = card ? "card" : "post", doc_pk = card ? row.id : String(post.post_pk);
    const entity_key = doc_kind + ":" + doc_pk;
    toDoc.set(entity_key, row.id);
    store.upsertEmbedding({ entity_key, doc_pk, doc_kind, model: LOCAL_MODEL,
      values: localEmbedding([row.title, row.search_context, row.text].join(" ")), content_sha256: post.content_sha256 });
  }
  return async query => {
    const rows = await legacySearch(store, query, Array.from(localEmbedding(query)));
    const hits = rows.map(h => byKey.get(toDoc.get(h.entity_key)));
    const conflicts = new Map();
    for (const h of rows) {
      if (!h.contested_by?.length) continue;
      const members = [h.card_id, ...h.contested_by.map(x => x.card_id)].sort();
      conflicts.set(JSON.stringify(members), { items: members.map(id => byKey.get(id)) });
    }
    return { hits, answer: hits.map(h => h.text).join("\n"), citations: hits,
      abstained: hits.length === 0, contradictions: [...conflicts.values()], meta: { cost_usd: 0 } };
  };
}

export async function runSynthetic({ split = "heldout" } = {}) {
  if (!["dev", "heldout"].includes(split)) throw Error("INVALID_SPLIT");
  const start = performance.now();
  const suite = loadPublicSuite();
  const current = openMemory(":memory:", { writable: true }), old = openVault(":memory:");
  try {
    current.ingest(suite.records);
    const v3 = baseline(old, current, suite.records);
    const names = ["v3", "v4-fast", "v4-deep"];
    const scored = names.map(() => []), cold = [];
    // The neutral probe is excluded from both scoring and warm percentiles.
    // The two v4 modes share the matrix, just as in a long-lived process.
    async function run(name, query, as_of, known_at) {
      const settings = { as_of, known_at, mode: name.slice(3), limit: 5 };
      const t = performance.now();
      const result = name === "v3" ? await v3(query) : await ask(current, query, settings);
      return { result, ms: performance.now() - t };
    }
    for (const name of names) cold.push((await run(name, "initialization", "2026-12-01")).ms);
    for (const [i, q] of suite[split].entries()) {
      for (let j = 0; j < names.length; j++) {
        const arm = (i + j) % names.length;
        const { result, ms } = await run(names[arm], q.query, q.as_of, q.known_at);
        scored[arm].push({ ...gradeCase(q, result), position: j + 1, ms, usd: result.meta.cost_usd });
      }
    }
    const arms = names.map((name, i) => ({
      ...summarize(name, scored[i]), cold_ms: cold[i], gate: sliceGate(scored[0], scored[i]),
    }));
    return { label: PUBLIC, split, schedule: "rotating", hashes: suite.hashes, documents: suite.records.length,
      arms, frontier: pareto(arms), elapsed_ms: performance.now() - start };
  } finally { old.close(); current.close(); }
}
