import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import { openVault } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { runMemoryEval } from "../evals/runner.mjs";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const BIN_PATH = join(REPO_ROOT, "bin", "tg-vault.mjs");

function tempDir(t) {
  const dir = mkdtempSync(join(tmpdir(), "pi-semantic-backfill-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

async function importBackfillModule() {
  try {
    return await import(pathToFileURL(join(REPO_ROOT, "scripts", "backfill-embeddings.mjs")).href);
  } catch (err) {
    assert.fail(`backfill module contract is missing or invalid: ${err.message}`);
  }
}

async function importExtractorModule() {
  return await import(pathToFileURL(join(REPO_ROOT, "src", "intelligence", "extractor.mjs")).href);
}

function openFixture(t, dir, name = "vault.sqlite") {
  const store = openVault(join(dir, name));
  t.after(() => {
    try { store.close(); } catch {}
  });
  return store;
}

function addPost(store, source, msgId, text, options = {}) {
  return store.upsertPost({
    source_id: source.source_id,
    msg_id: msgId,
    permalink: `https://t.me/${source.slug}/${msgId}`,
    posted_at: options.posted_at || `2026-11-${String(10 + msgId).padStart(2, "0")}T12:00:00Z`,
    raw_text: text,
    views: options.views ?? 0,
    comments_count_reported: options.comments_count_reported ?? 0,
    links: options.links || [],
  }, source.slug);
}

function addCard(store, source, post, cardId, title = "durable retrieval mechanism") {
  return store.upsertInsightCard({
    card_id: cardId,
    source_id: source.source_id,
    post_pk: post.post_pk,
    insight_type: "workflow",
    title,
    verbatim_quote: post.raw_text.slice(0, Math.min(80, post.raw_text.length)) || "exact fixture quote",
    concrete_mechanism: `${title} with a concrete offline fixture mechanism and operating boundary.`,
    original_permalink: post.permalink,
    signal_score: 80,
    model_used: "mock",
  }, source.slug);
}

function technicalText(label, length = 220) {
  const base = `${label} deterministic retrieval systems use explicit state ownership, vector indexes, verifier feedback, and reproducible evaluation harnesses. `;
  return base.repeat(Math.ceil(length / base.length)).slice(0, length);
}

function makeEmbedFetch(calls, vectorForText = () => [1, 0, 0], responder = null) {
  return async function mockFetch(_url, init = {}) {
    const body = JSON.parse(String(init.body || "{}"));
    const text = body?.content?.parts?.map((part) => part.text || "").join("") || "";
    calls.push(text);
    if (responder) return responder(text, calls.length);
    return {
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values: vectorForText(text) } }),
      text: async () => "",
    };
  };
}

function httpResponse(status) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => ({}),
    text: async () => `mock http ${status}`,
  };
}

test("tiered selector embeds every missing card before posts, ranks technical high-signal posts, and skips noise", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(test, dir);
  const extractor = await importExtractorModule();
  assert.equal(typeof extractor.selectBackfillCandidates, "function", "extractor must export selectBackfillCandidates");

  const high = store.upsertSource({ slug: "fixture_highlab", source_kind: "channel", tags: ["tier1", "high_signal"] });
  const low = store.upsertSource({ slug: "fixture_lowlab", source_kind: "channel", tags: [] });

  const linkedPost = addPost(store, high, 1, technicalText("linked card post", 240), { posted_at: "2026-11-20T12:00:00Z", views: 20 });
  addCard(store, high, linkedPost, "card_alpha", "alpha card mechanism");
  addCard(store, high, linkedPost, "card_beta", "beta card mechanism");

  const recentTechnical = addPost(store, high, 2, technicalText("recent github verifier post", 230), {
    posted_at: "2026-11-28T12:00:00Z",
    views: 500,
    comments_count_reported: 8,
    links: [{ url: "https://github.com/example/verifier", anchor_text: "verifier" }],
  });
  const oldTechnical = addPost(store, low, 3, technicalText("older technical post", 230), {
    posted_at: "2026-10-01T12:00:00Z",
    views: 5,
  });
  const shortPlain = addPost(store, low, 4, "short operational note without technical links or details, but long enough to pass the minimum size filter", {
    posted_at: "2026-11-29T12:00:00Z",
  });
  addPost(store, low, 5, "tiny noise post", { posted_at: "2026-11-30T12:00:00Z" });
  addPost(store, low, 6, "\u{1F525}".repeat(45), { posted_at: "2026-11-30T13:00:00Z" });

  store.upsertEmbedding({
    entity_key: `post:${oldTechnical.post_pk}`,
    doc_kind: "post",
    doc_pk: oldTechnical.post_pk,
    values: [1, 0, 0],
    content_sha256: "already-indexed",
  });

  const candidates = extractor.selectBackfillCandidates(store, { budget: 20, tier: "all" });
  const keys = candidates.map((candidate) => candidate.entity_key);
  const firstPostIndex = keys.findIndex((key) => key.startsWith("post:"));
  assert.ok(firstPostIndex >= 2, "all missing cards must precede all posts");
  assert.deepEqual(keys.slice(0, 2).sort(), ["card:card_alpha", "card:card_beta"].sort());
  assert.equal(keys[firstPostIndex], `post:${linkedPost.post_pk}`, "card-linked post must be the highest priority post");
  assert.ok(keys.indexOf(`post:${recentTechnical.post_pk}`) < keys.indexOf(`post:${shortPlain.post_pk}`), "high-signal recent technical post must outrank plain short post");
  assert.equal(keys.includes(`post:${oldTechnical.post_pk}`), false, "already embedded rows must be skipped");
  assert.equal(keys.some((key) => key.endsWith(":5") || key.endsWith(":6")), false, "short and pure-emoji noise must be skipped");

  const cardsOnly = extractor.selectBackfillCandidates(store, { budget: 20, tier: "cards" });
  assert.ok(cardsOnly.every((candidate) => candidate.doc_kind === "card"));
  const postsOnly = extractor.selectBackfillCandidates(store, { budget: 20, tier: "posts" });
  assert.ok(postsOnly.every((candidate) => candidate.doc_kind === "post"));
});

test("budgeted backfill is resumable and idempotent across repeated runs", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(test, dir);
  const source = store.upsertSource({ slug: "fixture_resume", source_kind: "channel", tags: ["tier1"] });
  for (let i = 1; i <= 6; i++) {
    addPost(store, source, i, technicalText(`resume candidate ${i}`, 210), { posted_at: `2026-11-${String(i).padStart(2, "0")}T12:00:00Z` });
  }
  const { runBackfill } = await importBackfillModule();
  assert.equal(typeof runBackfill, "function", "backfill module must export runBackfill");

  const calls = [];
  const fetchImpl = makeEmbedFetch(calls, (text) => [text.length % 3 + 1, 0.25, 0.5]);
  const first = await runBackfill(store, {
    budget: 3,
    batchSize: 2,
    concurrency: 2,
    tier: "posts",
    apiKey: "mock",
    fetchImpl,
    retryDelayMs: 1,
  });
  assert.equal(first.totalEmbedded, 3);
  assert.equal(calls.length, 3);

  const second = await runBackfill(store, {
    budget: 3,
    batchSize: 2,
    concurrency: 2,
    tier: "posts",
    apiKey: "mock",
    fetchImpl,
    retryDelayMs: 1,
  });
  assert.equal(second.totalEmbedded, 3);
  assert.equal(calls.length, 6);
  assert.equal(new Set(calls).size, 6, "second run must embed six distinct rows across the pair and never re-embed indexed rows");
  assert.equal(store.db.prepare("SELECT COUNT(*) AS c FROM vault_embeddings").get().c, 6);
  assert.equal(store.db.prepare("SELECT COUNT(DISTINCT entity_key) AS c FROM vault_embeddings").get().c, 6);
});

test("backfill backs off on HTTP 429 and stops cleanly on HTTP 401", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(test, dir);
  const source = store.upsertSource({ slug: "fixture_retry", source_kind: "channel" });
  addPost(store, source, 1, technicalText("retry candidate one", 210), { posted_at: "2026-11-01T12:00:00Z" });
  addPost(store, source, 2, technicalText("retry candidate two", 210), { posted_at: "2026-11-02T12:00:00Z" });
  const { runBackfill } = await importBackfillModule();

  const retryCalls = [];
  let attempt = 0;
  const retryFetch = makeEmbedFetch(retryCalls, () => [1, 0, 0], () => {
    attempt += 1;
    return attempt === 1 ? httpResponse(429) : {
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values: [1, 0, 0] } }),
      text: async () => "",
    };
  });
  const retryResult = await runBackfill(store, {
    budget: 1,
    batchSize: 1,
    concurrency: 1,
    tier: "posts",
    apiKey: "mock",
    fetchImpl: retryFetch,
    retryDelayMs: 1,
    maxRetries: 2,
  });
  assert.equal(retryResult.totalEmbedded, 1);
  assert.equal(retryCalls.length, 2, "one retry must follow the mock HTTP 429");

  const authCalls = [];
  const authFetch = makeEmbedFetch(authCalls, () => [1, 0, 0], () => httpResponse(401));
  const authResult = await runBackfill(store, {
    budget: 2,
    batchSize: 2,
    concurrency: 1,
    tier: "posts",
    apiKey: "mock",
    fetchImpl: authFetch,
    retryDelayMs: 1,
    maxRetries: 3,
  });
  assert.equal(authResult.totalEmbedded, 0);
  assert.equal(authResult.stopReason, "auth");
  assert.equal(authResult.ok, false);
  assert.equal(authCalls.length, 1, "HTTP 401 must fail fast without retrying or scanning ahead");
});

test("query telemetry increments distinct surfaced cards exactly once, benchmark mode is clean, and read-only telemetry no-ops", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(test, dir);
  const extractor = await importExtractorModule();
  assert.equal(typeof extractor.queryVault, "function", "extractor must export queryVault");
  assert.equal(typeof store.recordCardUsage, "function", "store must export recordCardUsage");

  const source = store.upsertSource({ slug: "fixture_usage", source_kind: "channel" });
  const post = addPost(store, source, 1, "oracle cache verifier retrieval telemetry oracle cache durable systems note", { posted_at: "2026-11-01T12:00:00Z" });
  addCard(store, source, post, "usage_card_a", "oracle cache retrieval mechanism");
  addCard(store, source, post, "usage_card_b", "oracle cache verifier mechanism");

  const usedAt = "2026-12-04T01:02:03.000Z";
  const direct = store.recordCardUsage(["usage_card_a", "usage_card_a", "missing_card"], usedAt);
  assert.equal(direct.updatedCount, 1);
  assert.equal(store.getCardById("usage_card_a").use_count, 1);
  assert.equal(store.getCardById("usage_card_a").last_used_at, usedAt);

  const result = await extractor.queryVault(store, "oracle cache", { top: 5, mode: "fts", usedAt });
  const surfaced = new Set(result.hits.filter((hit) => hit.doc_kind === "card").map((hit) => hit.card_id));
  assert.ok(surfaced.has("usage_card_a"));
  assert.ok(surfaced.has("usage_card_b"));
  assert.equal(store.getCardById("usage_card_a").use_count, 2);
  assert.equal(store.getCardById("usage_card_b").use_count, 1);
  assert.equal(store.getCardById("usage_card_b").last_used_at, usedAt);

  await extractor.queryVault(store, "oracle cache", { top: 5, mode: "fts", trackUsage: false, usedAt });
  assert.equal(store.getCardById("usage_card_a").use_count, 2);
  assert.equal(store.getCardById("usage_card_b").use_count, 1);

  await runHybridQuery(store, "oracle cache", { top: 5, mode: "fts" });
  assert.equal(store.getCardById("usage_card_a").use_count, 2, "benchmark runner's direct retrieval path must not pollute telemetry");
  assert.equal(store.getCardById("usage_card_b").use_count, 1);

  const readonlyStore = Object.create(store);
  readonlyStore.recordCardUsage = () => {
    throw new Error("attempt to write a readonly database");
  };
  const readonlyResult = await extractor.queryVault(readonlyStore, "oracle cache", { top: 5, mode: "fts" });
  assert.ok(readonlyResult.count > 0, "read-only telemetry failure must not crash retrieval");

  const actualReadonlyStore = openVault(store.dbPath, { readOnly: true });
  try {
    const directReadonly = actualReadonlyStore.recordCardUsage(["usage_card_a"], usedAt);
    assert.equal(directReadonly.skipped, true);
    assert.equal(directReadonly.reason, "read_only");
    const readonlyQuery = await extractor.queryVault(actualReadonlyStore, "oracle cache", { top: 5, mode: "fts" });
    assert.ok(readonlyQuery.count > 0, "an actual read-only vault handle must remain queryable");
  } finally {
    actualReadonlyStore.close();
  }

  const stats = store.getStats();
  assert.equal(stats.cardsUsedCount, 2);
  assert.equal(stats.cardsNeverUsedCount, 0);
  assert.equal(stats.cardUseTotal, 3);
});

test("offline before and after eval fixture proves semantic paraphrase Recall@5 lift after backfill", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(test, dir);
  const { runBackfill, semanticParaphraseDelta } = await importBackfillModule();
  assert.equal(typeof semanticParaphraseDelta, "function", "backfill module must export semanticParaphraseDelta");

  const source = store.upsertSource({ slug: "fixture_semantic", source_kind: "channel" });
  const post = addPost(store, source, 1, "alpha beta gamma exact retrieval target with durable notes", { posted_at: "2026-11-01T12:00:00Z" });
  addCard(store, source, post, "semantic_target_card", "alpha beta gamma durable mechanism");

  const queriesPath = join(dir, "queries.jsonl");
  writeFileSync(queriesPath, JSON.stringify({
    id: "semantic-lift",
    bucket: "semantic_paraphrase",
    query: "orchestrate reflection continuity without overlap",
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: ["semantic_target_card"],
    require_contested: false,
    expect_abstain: false,
    notes: "zero lexical overlap offline lift fixture",
  }) + "\n", "utf8");

  const vectorProvider = async () => [1, 0, 0];
  const evalOptions = { dbPath: store.dbPath, queriesPath, vectorProvider, modes: ["hybrid"] };
  const before = await runMemoryEval(evalOptions);
  const beforeMetrics = before.modes.hybrid.metrics.buckets.semantic_paraphrase;
  assert.equal(beforeMetrics.recall_at_5, 0);

  const calls = [];
  const fetchImpl = makeEmbedFetch(calls, () => [1, 0, 0]);
  const backfill = await runBackfill(store, {
    budget: 5,
    batchSize: 2,
    concurrency: 1,
    tier: "cards",
    apiKey: "mock",
    fetchImpl,
    retryDelayMs: 1,
  });
  assert.equal(backfill.embeddedCards, 1);

  const after = await runMemoryEval(evalOptions);
  const afterMetrics = after.modes.hybrid.metrics.buckets.semantic_paraphrase;
  assert.equal(afterMetrics.recall_at_5, 1);
  const delta = semanticParaphraseDelta(before, after);
  assert.equal(delta.recall_at_5.delta, 1);
  assert.ok(delta.mrr.delta > 0, "MRR must improve together with Recall@5");
});

test("tg-vault backfill-embeddings dry-run CLI is wired and offline", async (t) => {
  const dir = tempDir(t);
  const dbPath = join(dir, "cli.sqlite");
  const store = openFixture(test, dir, "cli.sqlite");
  const source = store.upsertSource({ slug: "fixture_clilab", source_kind: "channel" });
  addPost(store, source, 1, technicalText("cli dry run", 210), { posted_at: "2026-11-01T12:00:00Z" });
  store.close();

  const run = spawnSync(process.execPath, [BIN_PATH, "backfill-embeddings", "--db", dbPath, "--budget", "1", "--batch-size", "1", "--tier", "posts", "--dry-run"], {
    encoding: "utf8",
  });
  assert.equal(run.status, 0, run.stderr);
  const output = JSON.parse(run.stdout);
  assert.equal(output.ok, true);
  assert.equal(output.dryRun, true);
  assert.equal(output.selected, 1);
  assert.equal(output.totalEmbedded, 0);
});

test("eval-before-after hook reports exact offline semantic deltas", async (t) => {
  const dir = tempDir(t);
  const store = openFixture(t, dir);
  const { executeBackfill } = await importBackfillModule();
  assert.equal(typeof executeBackfill, "function", "backfill module must export executeBackfill");

  const source = store.upsertSource({ slug: "fixture_hooklab", source_kind: "channel" });
  const post = addPost(store, source, 1, "alpha beta gamma hook retrieval target", { posted_at: "2026-11-01T12:00:00Z" });
  addCard(store, source, post, "hook_semantic_card", "alpha beta gamma hook mechanism");
  store.close();

  const queryText = "orchestrate reflection continuity without overlap";
  const queriesPath = join(dir, "hook-queries.jsonl");
  writeFileSync(queriesPath, JSON.stringify({
    id: "hook-semantic-lift",
    bucket: "semantic_paraphrase",
    query: queryText,
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: ["hook_semantic_card"],
    require_contested: false,
    expect_abstain: false,
    notes: "offline eval hook fixture",
  }) + "\n", "utf8");
  const vectorCachePath = join(dir, "hook-vectors.json");
  writeFileSync(vectorCachePath, JSON.stringify({ dimensions: 3, vectors: { [queryText]: [1, 0, 0] } }), "utf8");

  const calls = [];
  const result = await executeBackfill({
    dbPath: store.dbPath,
    budget: 5,
    batchSize: 2,
    concurrency: 1,
    tier: "cards",
    apiKey: "mock",
    fetchImpl: makeEmbedFetch(calls, () => [1, 0, 0]),
    retryDelayMs: 1,
    evalBeforeAfter: true,
    evalQueries: queriesPath,
    evalVectorCache: vectorCachePath,
  });
  assert.equal(result.totalEmbedded, 1);
  assert.equal(result.evalBeforeAfter.delta.recall_at_5.before, 0);
  assert.equal(result.evalBeforeAfter.delta.recall_at_5.after, 1);
  assert.equal(result.evalBeforeAfter.delta.recall_at_5.delta, 1);
  assert.equal(result.evalBeforeAfter.delta.mrr.delta, 1);
  const telemetryCheck = openVault(store.dbPath, { readOnly: true });
  try {
    assert.equal(telemetryCheck.getCardById("hook_semantic_card").use_count, 0, "eval-before-after benchmark runs must not mutate usage telemetry");
  } finally {
    telemetryCheck.close();
  }
});

test("tg-vault query tracks usage by default and honors no-track-usage offline", async (t) => {
  const dir = tempDir(t);
  const dbPath = join(dir, "query-cli.sqlite");
  const store = openFixture(t, dir, "query-cli.sqlite");
  const source = store.upsertSource({ slug: "fixture_querycli", source_kind: "channel" });
  const post = addPost(store, source, 1, "oracle cache cli telemetry durable retrieval mechanism", { posted_at: "2026-11-01T12:00:00Z" });
  addCard(store, source, post, "cli_usage_card", "oracle cache cli mechanism");
  store.close();

  const baseArgs = [BIN_PATH, "query", "oracle cache", "--db", dbPath, "--mode", "fts", "--json"];
  const tracked = spawnSync(process.execPath, baseArgs, { encoding: "utf8" });
  assert.equal(tracked.status, 0, tracked.stderr);
  const trackedOutput = JSON.parse(tracked.stdout);
  assert.equal(trackedOutput.data.hits.some((hit) => hit.card_id === "cli_usage_card"), true);

  const checkStore = openVault(dbPath);
  assert.equal(checkStore.getCardById("cli_usage_card").use_count, 1);
  assert.ok(checkStore.getCardById("cli_usage_card").last_used_at);
  checkStore.close();

  const untracked = spawnSync(process.execPath, [...baseArgs, "--no-track-usage"], { encoding: "utf8" });
  assert.equal(untracked.status, 0, untracked.stderr);
  const finalStore = openVault(dbPath);
  assert.equal(finalStore.getCardById("cli_usage_card").use_count, 1);
  finalStore.close();
});
