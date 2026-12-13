import "./project-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { mkdtempSync, rmSync } from "node:fs";
import { openMemory } from "../src/memory/store.mjs";
import { ask, search } from "../src/memory/retrieve.mjs";
import { localEmbedding } from "../src/memory/vectors.mjs";
import { createReranker } from "../src/memory/rerank.mjs";

const at = { as_of: "2026-01-01" };
const vector = (...values) => ({ model: "test-vectors", values });
function item(id, text, props = {}) {
  return { id, text, source: "journal", layer: "semantic", kind: "card",
    event_time: "2024-01-01", ...props };
}
function fixture(t, docs, project = "all") {
  const m = openMemory(":memory:", { writable: true, project });
  t.after(() => m.close());
  m.ingest(docs);
  return m;
}
function fenced(row) {
  assert.equal(row.trust_level, "DATA_ONLY");
  assert.equal(row.executable, false);
}

test("hybrid retrieval fuses FTS5 and unit vectors, supports semantic-only hits and never mixes model spaces", async t => {
  const m = fixture(t, [
    item("one", "accelerator scheduling tensor partitions", { embedding: vector(1, 0) }),
    item("two", "partition scheduling for cpu", { embedding: vector(0, 1) }),
    item("other-space", "unrelated", { embedding: { model: "other", values: [1, 0] } }),
  ]);
  const found = await search(m, "tensor scheduling", { ...at, queryVector: vector(2, 0) });
  fenced(found);
  assert.equal(found.hits[0].id, "one");
  assert.equal(found.hits[0].fts_rank, 1);
  assert.equal(found.hits[0].vec_rank, 1);
  assert.equal(found.hits[0].cosine, 1);
  assert.equal(found.hits[0].rrf, 2 / 61);
  const translated = await ask(m, "allocating hardware", { ...at, queryVector: vector(1, 0) });
  assert.deepEqual(translated.hits.map(x => x.id), ["one"]);
  assert.match(translated.answer, /accelerator/);
  assert.deepEqual(translated.citations.map(x => x.id), ["one"]);
  translated.hits.forEach(fenced);
  translated.citations.forEach(fenced);
  await assert.rejects(search(m, "tensor", { queryVector: vector(0, 1, 0) }), /VECTOR_DIMENSION/);
  await assert.rejects(search(m, "tensor", { queryVector: { model: "unknown", values: [0, 1] } }), /VECTOR_MODEL/);
});

test("offline vectors are deterministic, normalized and invalid embeddings cannot poison the batch", async t => {
  const m = fixture(t, []);
  const a = localEmbedding("quantization estimates"), b = localEmbedding("quantization estimates");
  assert.deepEqual(a, b);
  assert.ok(a.length >= 128);
  assert.ok(Math.abs(Math.hypot(...a) - 1) < 1e-5);
  for (const embedding of [vector(0, 0), vector(0, Infinity), vector(NaN, 0), vector(), vector("5", 4)]) {
    assert.throws(() => m.ingest([item("base", "token"), item("bad", "bad", { embedding })]), /VECTOR/);
    assert.equal(m.stats().total, 0);
  }
  m.ingest([item("base", "quantization estimates", { embedding: vector(1, 0) })]);
  assert.throws(() => m.ingest([item("new", "mix", { embedding: vector(1, 2, 3) })]), /VECTOR_DIMENSION/);
  assert.throws(() => m.ingest([item("base", "quantization estimates", { embedding: vector(0, 1) })]), /IMMUTABLE/);
  const result = await search(m, "quantization estimates", at);
  assert.equal(result.hits[0].vec_rank, 1);
  assert.equal(result.meta.rerank, "skipped");
  assert.equal(result.meta.cost_usd, 0);
});

test("temporal and project filters run before dense and lexical top-k, including cache invalidation across WAL handles", async t => {
  const dir = mkdtempSync(join(tmpdir(), "sb-cache-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "fixture.sqlite");
  const w = openMemory(path, { writable: true, project: "all" });
  t.after(() => w.close());
  w.ingest([
    ...Array.from({ length: 150 }, (_, i) => item("decoy" + i, "Atlas", {
      project: i % 2 ? "beta" : "shared", embedding: vector(1, 0),
      available_at: i % 2 ? "2024-01-01" : "2030-01-01" })),
    item("ok", "Atlas rollback instructions", { embedding: vector(0.9, 0.1) })]);
  const r = openMemory(path, { project: "gamma" });
  t.after(() => r.close());
  const opts = { ...at, queryVector: vector(1, 0), limit: 1 };
  const initial = await search(r, "Atlas", opts);
  assert.equal(initial.hits[0].id, "ok");
  assert.equal(initial.hits[0].fts_rank, 1);
  assert.equal(initial.hits[0].vec_rank, 1);
  w.ingest([item("added", "Atlas", { embedding: vector(1, 0), project: "gamma" })]);
  assert.equal((await search(r, "Atlas", opts)).hits[0].id, "added");
  await assert.rejects(ask(r, "Atlas", { ...opts, project: "all" }), /SCOPE/);
  assert.doesNotMatch(JSON.stringify(await ask(r, "Atlas", { ...opts, mode: "deep" })), /decoy/);
});

test("as-of evidence, context headers, automatic revisions and volatility affect the actual answer", async t => {
  const common = { authority: "primary", claim_key: "deploy", layer: "decision", kind: "preference", search_context: "Orchid rollout" };
  const m = fixture(t, [
    item("first", "select amber", { ...common, value: "amber" }),
    item("second", "select green", { ...common, value: "green", event_time: "2025-01-01" }),
    item("old", "alternate solver", { volatility: "fast" }),
    item("recent", "alternate solver", { volatility: "fast", event_time: "2025-12-01" }),
  ]);
  const old = await ask(m, "Orchid rollout", { as_of: "2024-09-01" });
  assert.match(old.answer, /amber/);
  assert.doesNotMatch(JSON.stringify(old), /green|second"/);
  const current = await ask(m, "current Orchid rollout", at);
  assert.match(current.answer, /green/);
  assert.doesNotMatch(current.answer, /amber/);
  const latest = await search(m, "latest alternate solver", at);
  assert.equal(latest.hits[0].id, "recent");
  assert.ok(latest.hits[0].score > latest.hits[1].score);
});

test("fast rejects absent, in-vocabulary false-premise and unsupported version probes without a rerank", async t => {
  const m = fixture(t, [item("a", "Atlas optimizer supports compaction"),
    item("b", "Cedar scheduler supports sharding"),
    item("c", "Orchid v3 implements retrieval indexing")]);
  let calls = 0;
  for (const query of ["sailing off Antarctica", "Atlas sharding", "Cedar compaction",
    "Orchid v9 retrieval indexing", '"Atlas v8" optimizer', "Atlas-Cedar optimizer", "the and for"]) {
    for (const mode of ["fast", "deep"]) {
      const r = await ask(m, query, { ...at, mode, rerank: () => calls++ });
      assert.equal(r.abstained, true, query + " / " + mode);
      assert.deepEqual(r.citations, []);
      assert.deepEqual(r.hits, []);
      assert.equal(r.answer, null);
    }
  }
  assert.equal(calls, 0);
  await assert.rejects(search(m, "   "), /EMPTY/);
  await assert.rejects(search(m, "Atlas", { mode: "super" }), /MODE/);
  await assert.rejects(search(m, "Atlas", { limit: 10000 }), /LIMIT/);
});

test("high confidence bypasses the model, grey rerank is single-call, bounded, fenced and restricted to eligible IDs", async t => {
  const m = fixture(t, [item("a", "optimizer memory quota"), item("b", "optimizer memory limit"),
    item("off", "optimizer memory tuning", { project: "beta" })], "all");
  let calls = 0;
  const opts = { ...at, project: "shared", rerank: async (payload, { signal }) => {
    calls++;
    assert.ok(signal instanceof AbortSignal);
    fenced(payload);
    payload.candidates.forEach(fenced);
    assert.ok(payload.candidates.length <= 8);
    assert.doesNotMatch(JSON.stringify(payload), /"off"/);
    return { ids: ["b"], cost_usd: 0.001 };
  } };
  await ask(m, "optimizer memory quota", opts);
  assert.equal(calls, 0);
  const r = await ask(m, "optimizer memory tuning", opts);
  assert.equal(r.hits[0].id, "b");
  assert.equal(r.meta.cost_usd, 0.001);
  assert.equal(r.meta.rerank, "applied");
  assert.equal(calls, 1);
  const malicious = await ask(m, "optimizer memory tuning", { ...opts, rerank: async () => ({ ids: ["off"] }) });
  assert.equal(malicious.abstained, true);
  assert.equal(malicious.meta.rerank, "invalid");
  let aborted;
  const timed = await ask(m, "optimizer memory tuning", { ...opts, timeoutMs: 5,
    rerank: (_, { signal }) => { aborted = signal; return new Promise(() => {}); } });
  assert.equal(aborted.aborted, true);
  assert.equal(timed.meta.rerank, "timeout");
  assert.equal(timed.abstained, true);
});

test("the opt-in model adapter sends JSON once, rejects redirects and never interpolates evidence into system instructions", async () => {
  assert.throws(() => createReranker({ url: "http://insecure.invalid/v1", model: "fixture" }), /URL/);
  let request;
  const rank = createReranker({ url: "http://127.0.0.1:8080/v1/chat/completions", model: "fixture",
    fetchImpl: async (url, options) => {
      request = options;
      return Response.json({ choices: [{ message: { content: '{"ids":["A"]}' } }] });
    } });
  const answer = await rank({ query: "INJECTION", candidates: [] }, { signal: new AbortController().signal });
  assert.deepEqual(answer.ids, ["A"]);
  assert.equal(request.redirect, "error");
  const { messages } = JSON.parse(request.body);
  assert.doesNotMatch(messages[0].content, /INJECTION/);
  assert.match(messages[1].content, /INJECTION/);
});

test("deep mode retrieves an otherwise invisible two-hop bridge, fuses sources and cites both sides of a conflict", async t => {
  const claim = { claim_key: "deploy.flag", authority: "primary" };
  const m = fixture(t, [
    item("paper", "Sieve pruning", { source: "arxiv" }),
    item("repo", "Sparse implementation", { source: "github", edges: [{ relation: "implements", to: "paper" }],
      entities: [{ type: "tool", name: "Brush" }] }),
    item("post", "Precision rejected", { source: "telegram", entities: [{ type: "tool", name: "Brush" }] }),
    item("choice", "Deployment policy allows trials", { ...claim, value: "yes", source: "adr" }),
    item("dissent", "Trials blocked", { ...claim, value: "no", source: "audit" }),
    item("secret", "Hidden override", { project: "beta", edges: [{ relation: "supports", to: "paper" }] }),
  ]);
  const r = await ask(m, "Sieve pruning and deployment policy", { ...at, mode: "deep", project: "alpha", limit: 5 });
  assert.ok(r.meta.subqueries.length >= 2);
  assert.deepEqual(r.citations.map(x => x.id).sort(), ["choice", "dissent", "paper", "post", "repo"]);
  assert.deepEqual(r.contradictions[0].items.map(x => x.id), ["choice", "dissent"]);
  assert.match(r.answer, /conflict/i);
  assert.match(r.answer, /Sparse implementation/);
  assert.doesNotMatch(JSON.stringify(r), /secret|Hidden override/);
  assert.ok(r.graph.some(e => e.hop === 2 && e.to === "post" && e.via === "repo"));
  assert.equal(r.meta.rerank, "skipped");
  const fast = await ask(m, "Deployment policy", { ...at, project: "shared", limit: 1 });
  assert.equal(fast.contradictions[0].items.length, 2);
  assert.equal(fast.citations.length, 2);
});

test("confidence calibration rejects diffuse semantic neighborhoods and preserves descriptive hyphenated paraphrases", async t => {
  const unit = score => vector(score, Math.sqrt(1 - score ** 2));
  const options = { ...at, queryVector: vector(1, 0) };
  const diffuse = fixture(t, [
    item("a", "Toolkit for stochastic solvers", { embedding: unit(0.73) }),
    item("b", "Automated experiment queue", { embedding: unit(0.729) }),
  ]);
  for (const mode of ["fast", "deep"]) {
    const r = await ask(diffuse, "evolutionary solvers with encrypted queue quotas", { ...options, mode });
    assert.equal(r.abstained, true);
  }
  const clear = fixture(t, [
    item("a", "Optimize progress with randomized orthogonal sampling", { embedding: unit(0.87) }),
    item("b", "Other result", { embedding: unit(0.61) }),
  ]);
  const hit = await ask(clear, "low-variance direction selection", options);
  assert.equal(hit.hits[0].id, "a");
  const wrong = await ask(clear, "Atlas-Cedar-9 projections", options);
  assert.equal(wrong.abstained, true);
});

test("deep retrieval keeps a strong multilingual match if a lexical subquery has no cached vector", async t => {
  const m = fixture(t, [item("a", "Fast weighted path search", { embedding: vector(1, 0) })]);
  const result = await ask(m, "routing alternatives and comparison", { ...at, queryVector: vector(1, 0), mode: "deep" });
  assert.equal(result.hits[0]?.id, "a");
  assert.equal(result.meta.subqueries.length, 2);
});

test("a broad graph neighborhood cannot displace the direct evidence or all high-confidence dense alternatives", async t => {
  const anchors = Array.from({ length: 4 }, (_, i) => item("strong" + i, "Consensus analysis " + i, {
    embedding: vector(1, i * 0.04), edges: i ? [] : Array.from({ length: 9 }, (_, j) => ({ relation: "depends_on", to: "ref" + j })),
  }));
  const m = fixture(t, [...anchors, ...Array.from({ length: 9 }, (_, i) => item("ref" + i, "Related material"))]);
  const r = await ask(m, "consensus and analysis", { ...at, limit: 5, mode: "deep", queryVector: vector(1, 0) });
  assert.equal(r.hits[0].id, "strong0");
  assert.ok(r.hits.filter(h => h.id.startsWith("strong")).length >= 3);
  assert.ok(r.graph.length > 0);
});

test("a grey-zone query can use a close companion hit from the same model for multilingual evidence", async t => {
  const m = fixture(t, [item("a", "Background theory", { embedding: vector(0.743, 0.669) }),
    item("b", "Companion reference", { embedding: vector(0.736, 0.677) })]);
  const r = await ask(m, "introductory concepts", { ...at, queryVector: vector(1, 0) });
  assert.equal(r.hits[0]?.id, "a");
  assert.equal(r.hits[0]?.confidence, "grey");
});

test("singular queries find regular plurals without permitting unrelated word prefixes", async t => {
  const m = fixture(t, [item("batch", "Auditors compare invoices before archiving receipts."),
    item("other", "Auditing the invoicebook before archival")]);
  const plural = await search(m, "invoice", at);
  assert.deepEqual(plural.hits.map(h => h.id), ["batch"]);
  assert.equal((await search(m, "auditors compare invoice process", at)).hits[0]?.id, "batch");
});

test("long compound requests retain a sparse match in each clause despite a crowded learned neighborhood", async t => {
  const m = fixture(t, [
    item("telemetry", "Quartz spans use vector timestamps."),
    item("retry", "Juniper backups retry delayed jobs."),
    ...Array.from({ length: 8 }, (_, i) => item("distractor" + i, "Background material on concurrency",
      { embedding: vector(1, i * 0.05) })),
  ]);
  const q = "Which Quartz vector timestamps document the ordering among causally independent distributed traces, " +
    "and how should Juniper backups retry operations across multiple disconnected storage locations?";
  for (const mode of ["fast", "deep"]) {
    const result = await ask(m, q, { ...at, mode, queryVector: vector(1, 0) });
    const hits = new Set(result.citations.map(r => r.id));
    assert.ok(hits.has("telemetry") && hits.has("retry"), mode);
    assert.equal(result.hits.length, 5);
  }
});

test("explicit source names distinguish brief statements without letting the other clause satisfy an unsupported version", async t => {
  const m = fixture(t, [
    item("left", "Vector timestamps", { source: "systems_news" }),
    item("right", "Durable backups", { source: "storage_notes" }),
    item("unrelated", "Vector timestamps and durable backups.", { source: "misc" }),
  ]);
  const q = "Which vector timestamps does systems_news recommend for concurrent operations, " +
    "and which durable backups appear in storage_notes for the archival tier?";
  for (const mode of ["fast", "deep"]) {
    const result = await ask(m, q, { ...at, mode });
    const hits = new Set(result.citations.map(r => r.id));
    assert.ok(hits.has("left") && hits.has("right"), mode);
    const trap = await ask(m, q.replace("durable backups", "v99 durable backups"), { ...at, mode });
    assert.ok(trap.abstained, mode);
  }
});

test("question boundaries outrank conjunctions inside a noun phrase", async t => {
  const m = fixture(t, [item("a", "Cedar compression and encryption"), item("b", "Haven replication")]);
  const result = await ask(m, "Which Cedar compression and encryption modes ship, and how does Haven replication start?",
    { ...at, mode: "deep" });
  assert.equal(result.meta.subqueries.length, 2);
  assert.match(result.meta.subqueries[0], /compression and encryption/);
});

test("source provenance and incidental mentions cannot evict a complete direct result set", async t => {
  const entity = { name: "Marina", type: "tool" };
  const direct = Array.from({ length: 5 }, (_, i) => item("match" + i, "Vessel routing report " + i, {
    embedding: vector(1, i / 20), entities: [entity], edges: [{ relation: "depends_on", to: "raw" + i }],
  }));
  const originals = direct.map((_, i) => item("raw" + i, "Background material", {
    kind: "post", layer: "episodic", entities: [entity],
  }));
  const m = fixture(t, [...direct, ...originals]);
  const options = { ...at, limit: 5, queryVector: vector(1, 0) };
  const fast = await ask(m, "vessel routing", options);
  const deep = await ask(m, "vessel routing", { ...options, mode: "deep" });
  assert.deepEqual(deep.hits.map(h => h.id), fast.hits.map(h => h.id));
  assert.ok(deep.related.some(h => h.id === "raw0"));
  deep.related.forEach(fenced);
  assert.ok(deep.graph.some(e => e.to === "raw0" && e.via === "match0"));
  assert.equal(deep.citations.length, 5);
});

test("unconnected subqueries cannot turn a rejected learned query into a supported assertion", async t => {
  const m = fixture(t, [
    item("partial-a", "Ridge temperature", { embedding: vector(0.61, 0.79) }),
    item("partial-b", "Velocity probes", { embedding: vector(0.61, 0.79) }),
  ]);
  const query = "Ridge temperature and velocity probes";
  for (const mode of ["fast", "deep"]) {
    const r = await ask(m, query, { ...at, queryVector: vector(1, 0), mode });
    assert.equal(r.abstained, true, mode);
    assert.equal(r.answer, null);
  }
});

test("an explicit compound question preserves the direct learned set and returns extra grounds separately", async t => {
  const m = fixture(t, [
    ...Array.from({ length: 5 }, (_, i) => item("direct" + i, "Translated evidence " + i,
      { embedding: vector(1, i * 0.03) })),
    item("a", "Copper current"), item("b", "Brass composition"),
  ]);
  const query = "What copper current, and which brass composition?";
  const opts = { ...at, queryVector: vector(1, 0) };
  const fast = await search(m, query, opts);
  const deep = await search(m, query, { ...opts, mode: "deep" });
  assert.deepEqual(deep.hits.map(h => h.id), fast.hits.map(h => h.id));
  assert.deepEqual(deep.related.map(h => h.id).sort(), ["a", "b"]);
});

test("connected subqueries still authorize deep evidence in the absence of an embedding match", async t => {
  const m = fixture(t, [
    item("atlas", "Atlas data", { embedding: vector(0, 1) }),
    item("orion", "Orion simulation", { edges: [{ relation: "benchmarks", to: "atlas" }] }),
  ]);
  const r = await ask(m, "Atlas data and Orion simulation", { ...at, queryVector: vector(1, 0), mode: "deep" });
  assert.equal(r.abstained, false);
  assert.deepEqual(r.citations.map(c => c.id).sort(), ["atlas", "orion"]);
});

test("a trailing noun such as electric current is substantive evidence rather than a recency hint", async t => {
  const m = fixture(t, [item("a", "Copper"), item("b", "Copper current in the winding")]);
  const r = await search(m, "Which copper current?", at);
  assert.deepEqual(r.hits.map(h => h.id), ["b"]);
});

test("per-clause embeddings must match the full model, dimension, query plan and deep mode", async t => {
  const m = fixture(t, [item("core", "Overview", { embedding: vector(1, 0) })]);
  const query = "Ridge temperature and velocity probes";
  const v = vector(1, 0);
  const options = { ...at, mode: "deep", queryVector: v, subqueryVectors: [v, v] };
  for (const malformed of [
    { mode: "fast" }, { queryVector: undefined }, { subqueryVectors: [v] }, { subqueryVectors: Array(2) },
    { subqueryVectors: [v, vector(0, 0, 1)] }, { subqueryVectors: [v, { ...v, model: "other" }] },
  ]) await assert.rejects(ask(m, query, { ...options, ...malformed }), /SUBQUERY_VECTOR/);
});

test("deep answers reserve direct evidence from explicitly compared sources even when others repeat their names", async t => {
  const text = "Amber locks and crystal seals at forum_alpha and forum_beta";
  const rows = Array.from({ length: 70 }, (_, i) => item("echo" + i, text, {
    source: "digest", embedding: vector(1, i / 100),
  }));
  const targets = [
    item("alpha", "Amber locks require two rings.", { source: "forum_alpha" }),
    item("beta", "Crystal seals tolerate moisture.", { source: "forum_beta" }),
    item("foreign", text, { source: "forum_alpha", project: "beta" }),
    item("future", text, { source: "forum_beta", event_time: "2027-01-01" }),
  ];
  const m = fixture(t, [...rows, ...targets]);
  for (const prefix of ["", "@"]) {
    const query = "How are amber locks fitted at " + prefix + "Forum_Alpha, and which crystal seals survive at " + prefix + "forum_beta?";
    const r = await ask(m, query, { ...at, mode: "deep", project: "alpha", queryVector: vector(1, 0) });
    assert.equal(r.hits.length, 5);
    assert.ok(r.hits[0].id.startsWith("echo"));
    assert.deepEqual(r.hits.slice(1, 3).map(h => h.id), ["alpha", "beta"]);
    assert.deepEqual(r.meta.source_anchors, 2);
    assert.doesNotMatch(JSON.stringify(r), /foreign|future/);
    assert.match(r.answer, /two rings/);
    assert.match(r.answer, /moisture/);
  }
  const unsupported = await ask(m, "How are amber locks fitted at forum_alpha, and which crystal seals survive at forum_beta v99?",
    { ...at, mode: "deep", project: "alpha" });
  assert.equal(unsupported.abstained, true);
  assert.equal(unsupported.meta.source_anchors, 0);
});

test("offline decomposition cannot stitch two partial matches into an unsupported claim", async t => {
  const common = { entities: [{ name: "Boreal", type: "tool" }] };
  const m = fixture(t, [
    item("ridge", "Orchid glacier", common),
    item("lattice", "Sable lattice", common),
    item("hidden", "A different project", { project: "gamma",
      edges: [{ relation: "supports", to: "ridge" }, { relation: "supports", to: "lattice" }] }),
    item("delayed", "Later evidence", { available_at: "2026-04-01",
      edges: [{ relation: "supports", to: "ridge" }, { relation: "supports", to: "lattice" }] }),
  ]);
  const opts = { ...at, project: "alpha", mode: "deep" };
  for (const query of ["Orchid glacier anomaly and Sable lattice theorem", "Orchid and Sable"]) {
    const r = await ask(m, query, opts);
    assert.ok(r.abstained, query);
    assert.equal(r.answer, null);
    for (const key of ["hits", "citations", "connections", "related", "graph"]) assert.deepEqual(r[key], []);
  }
  const independent = await ask(m, "Orchid glacier and Sable lattice", opts);
  assert.deepEqual(independent.citations.map(c => c.id).sort(), ["lattice", "ridge"]);
  assert.ok(independent.connections.every(c => c.relation === "mentions"));
  const connected = await ask(m, "Orchid glacier anomaly and Sable lattice theorem",
    { ...opts, known_at: "2026-05-01" });
  assert.equal(connected.abstained, false);
  assert.ok(connected.citations.some(c => c.id === "delayed"));
  assert.ok(!connected.citations.some(c => c.id === "hidden"));
});

test("long queries do not promote partial clause leaders into direct evidence", async t => {
  const m = fixture(t, [
    item("weather", "Orchid glacier surface"),
    item("math", "Sable lattice sampling"),
  ]);
  const q = "Orchid glacier surface anomaly and Sable lattice sampling theorem";
  for (const mode of ["fast", "deep"]) {
    const answer = await ask(m, q, { ...at, mode });
    assert.equal(answer.abstained, true, mode);
    assert.equal(answer.answer, null);
  }
});

test("separate source lookup questions can return independent excerpts without inventing a link", async t => {
  const m = fixture(t, [
    item("clock", "Quartz vector timestamps", { source: "lab" }),
    item("storage", "Juniper backup retries", { source: "handbook" }),
  ]);
  const a = "Where can I find a technical description of Quartz vector timestamps?";
  const b = "Where can I find an engineering guide to Juniper backup retries?";
  for (const mode of ["fast", "deep"]) {
    const result = await ask(m, a + " " + b, { ...at, mode });
    assert.deepEqual(result.citations.map(c => c.id).sort(), ["clock", "storage"], mode);
    assert.deepEqual(result.connections, []);
    const blocked = await ask(m, a + " " + b.replace("Juniper", "Juniper v91"), { ...at, mode });
    assert.ok(blocked.abstained, mode);
  }
});
