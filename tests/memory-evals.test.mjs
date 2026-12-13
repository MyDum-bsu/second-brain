import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { openVault } from "../src/vault/store.mjs";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const BIN_PATH = join(REPO_ROOT, "bin", "tg-vault.mjs");

async function importContract(relPath, label) {
  try {
    return await import(pathToFileURL(join(REPO_ROOT, relPath)).href);
  } catch (err) {
    assert.fail(`${label} contract is missing or invalid: ${err.message}`);
  }
}

function tempDir(t) {
  const dir = mkdtempSync(join(tmpdir(), "pi-memory-evals-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function seedEvalVault(t, dir) {
  const dbPath = join(dir, "fixture-vault.sqlite");
  const store = openVault(dbPath);
  t.after(() => store.close());

  const semanticSource = store.upsertSource({ slug: "fixture_semanticlab", source_kind: "channel" });
  const semanticPost = store.upsertPost({
    source_id: semanticSource.source_id,
    msg_id: 101,
    permalink: "https://t.me/fixture_semanticlab/101",
    posted_at: "2026-12-01T00:00:00Z",
    raw_text: "alpha beta gamma exact retrieval target with durable notes",
  }, "fixture_semanticlab");
  store.upsertPost({
    source_id: semanticSource.source_id,
    msg_id: 102,
    permalink: "https://t.me/fixture_semanticlab/102",
    posted_at: "2026-12-01T00:01:00Z",
    raw_text: "delta epsilon zeta unrelated operational note about tapestry",
  }, "fixture_semanticlab");
  store.upsertInsightCard({
    card_id: "card_semantic_target",
    source_id: semanticSource.source_id,
    post_pk: semanticPost.post_pk,
    insight_type: "mental-model",
    title: "alpha beta gamma durable mechanism",
    verbatim_quote: "alpha beta gamma exact retrieval target",
    concrete_mechanism: "alpha beta gamma explains the durable mechanism behind this retrieval fixture.",
    original_permalink: "https://t.me/fixture_semanticlab/101",
    model_used: "mock",
  }, "fixture_semanticlab");

  const truthSource = store.upsertSource({ slug: "fixture_truthlab", source_kind: "channel" });
  const truthPost = store.upsertPost({
    source_id: truthSource.source_id,
    msg_id: 201,
    permalink: "https://t.me/fixture_truthlab/201",
    posted_at: "2026-12-01T01:00:00Z",
    raw_text: "oracle cache dispute evidence with practical counterexamples",
  }, "fixture_truthlab");
  for (const [cardId, title, mechanism] of [
    ["card_contested", "oracle cache contested claim", "oracle cache claim disputed by the newer rebuttal evidence in this fixture."],
    ["card_rebuttal", "oracle cache rebuttal", "oracle cache rebuttal supplies the concrete counterexample and operating boundary."],
  ]) {
    store.upsertInsightCard({
      card_id: cardId,
      source_id: truthSource.source_id,
      post_pk: truthPost.post_pk,
      insight_type: "workflow",
      title,
      verbatim_quote: "oracle cache dispute evidence",
      concrete_mechanism: mechanism,
      original_permalink: "https://t.me/fixture_truthlab/201",
      model_used: "mock",
    }, "fixture_truthlab");
  }
  store.updateCardTruth({
    card_id: "card_contested",
    truth_status: "contested",
    contested_by: [{ card_id: "card_rebuttal", reason: "fixture counterexample" }],
  });

  store.upsertEmbedding({
    entity_key: "card:card_semantic_target",
    doc_kind: "card",
    doc_pk: "card_semantic_target",
    values: [1, 0, 0],
    content_sha256: "fixture-semantic-target",
  });
  store.upsertEmbedding({
    entity_key: `post:${semanticPost.post_pk}`,
    doc_kind: "post",
    doc_pk: semanticPost.post_pk,
    values: [0, 1, 0],
    content_sha256: "fixture-distractor",
  });
  return dbPath;
}

function writeFixtureQueries(dir) {
  const rows = [
    {
      id: "sem-fixture",
      bucket: "semantic_paraphrase",
      query: "orchestrate reflection continuity without overlap",
      expected_sources: [],
      expected_msg_refs: [],
      expected_card_ids: ["card_semantic_target"],
      require_contested: false,
      expect_abstain: false,
      notes: "zero lexical overlap fixture",
    },
    {
      id: "contra-fixture",
      bucket: "contradiction_recall",
      query: "oracle dispute",
      expected_sources: [],
      expected_msg_refs: [],
      expected_card_ids: ["card_contested"],
      require_contested: true,
      expect_abstain: false,
      notes: "contested card fixture",
    },
    {
      id: "out-fixture-1",
      bucket: "out_of_corpus",
      query: "medieval tapestry weaving",
      expected_sources: [],
      expected_msg_refs: [],
      expected_card_ids: [],
      require_contested: false,
      expect_abstain: true,
      notes: "absent topic fixture",
    },
    {
      id: "out-fixture-2",
      bucket: "out_of_corpus",
      query: "bronze age astrolabe repair",
      expected_sources: [],
      expected_msg_refs: [],
      expected_card_ids: [],
      require_contested: false,
      expect_abstain: true,
      notes: "second absent topic fixture",
    },
  ];
  const path = join(dir, "fixture-queries.jsonl");
  writeFileSync(path, rows.map((row) => JSON.stringify(row)).join("\n") + "\n", "utf8");
  return path;
}

function writeVectorCache(dir) {
  const path = join(dir, "vectors.json");
  writeFileSync(path, JSON.stringify({
    dimensions: 3,
    vectors: {
      "orchestrate reflection continuity without overlap": [1, 0, 0],
      "oracle dispute": [0, 0, 1],
      "medieval tapestry weaving": [0, 0, 1],
      "bronze age astrolabe repair": [0, 0, 1],
    },
  }), "utf8");
  return path;
}

function makeInitialQueryLine(id = "existing") {
  return JSON.stringify({
    id,
    bucket: "session_intent",
    query: "existing benchmark question",
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: [],
    require_contested: false,
    expect_abstain: false,
    notes: "",
  });
}

test("golden query dataset parses and covers all required benchmark buckets", async () => {
  const schema = await importContract("evals/schema.mjs", "eval schema");
  const datasetPath = join(REPO_ROOT, "evals", "golden-queries.jsonl");
  assert.equal(existsSync(datasetPath), true, "evals/golden-queries.jsonl must exist");
  const records = schema.parseGoldenQueriesJsonl(readFileSync(datasetPath, "utf8"));
  assert.ok(records.length >= 25, "dataset must contain at least 25 queries");
  assert.ok(records.length <= 30, "dataset must contain at most 30 queries");
  assert.equal(new Set(records.map((r) => r.id)).size, records.length, "query ids must be unique");
  const counts = Object.groupBy(records, (r) => r.bucket);
  assert.equal(counts.session_intent?.length, 7);
  assert.ok((counts.semantic_paraphrase?.length || 0) >= 8);
  assert.ok((counts.semantic_paraphrase?.length || 0) <= 10);
  assert.ok((counts.contradiction_recall?.length || 0) >= 6);
  assert.ok((counts.contradiction_recall?.length || 0) <= 7);
  assert.equal(counts.out_of_corpus?.length, 5);
  for (const row of counts.out_of_corpus) assert.equal(row.expect_abstain, true);
  for (const row of records) {
    assert.deepEqual(Object.keys(row).sort(), [
      "bucket",
      "expect_abstain",
      "expected_card_ids",
      "expected_msg_refs",
      "expected_sources",
      "id",
      "notes",
      "query",
      "require_contested",
    ].sort());
  }
});

test("schema validator rejects malformed records with typed errors", async () => {
  const schema = await importContract("evals/schema.mjs", "eval schema");
  const valid = {
    id: "x-1",
    bucket: "semantic_paraphrase",
    query: "conceptual probe",
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: [],
    require_contested: false,
    expect_abstain: false,
    notes: "",
  };
  assert.equal(schema.validateGoldenQuery(valid).ok, true);
  for (const patch of [
    { id: "" },
    { bucket: "misc" },
    { query: "" },
    { expected_sources: "fixture_semanticlab" },
    { expected_msg_refs: ["missing-message-id"] },
    { expected_card_ids: [42] },
    { require_contested: "yes" },
    { expect_abstain: 1 },
    { extra: true },
  ]) {
    const result = schema.validateGoldenQuery({ ...valid, ...patch });
    assert.equal(result.ok, false, JSON.stringify(patch));
    assert.match(result.errors.join(","), /EVAL_SCHEMA/);
  }
});

test("metric math is exact for recall, MRR, contradiction recall, abstention, and percentiles", async () => {
  const runner = await importContract("evals/runner.mjs", "memory eval runner");
  const rows = [
    { id: "q1", bucket: "session_intent", expect_abstain: false, first_relevant_rank: 1, contested_hit: false, abstained: false, latency_ms: 10 },
    { id: "q2", bucket: "session_intent", expect_abstain: false, first_relevant_rank: 3, contested_hit: false, abstained: false, latency_ms: 20 },
    { id: "q3", bucket: "semantic_paraphrase", expect_abstain: false, first_relevant_rank: null, contested_hit: false, abstained: false, latency_ms: 30 },
    { id: "q4", bucket: "contradiction_recall", expect_abstain: false, first_relevant_rank: 5, contested_hit: true, abstained: false, latency_ms: 40 },
    { id: "q5", bucket: "contradiction_recall", expect_abstain: false, first_relevant_rank: 2, contested_hit: false, abstained: false, latency_ms: 50 },
    { id: "q6", bucket: "out_of_corpus", expect_abstain: true, first_relevant_rank: null, contested_hit: false, abstained: true, latency_ms: 60 },
    { id: "q7", bucket: "out_of_corpus", expect_abstain: true, first_relevant_rank: null, contested_hit: false, abstained: false, latency_ms: 70 },
  ];
  const metrics = runner.computeQualityMetrics(rows);
  assert.equal(metrics.recall_at_5, 0.8);
  assert.ok(Math.abs(metrics.mrr - ((1 + 1 / 3 + 0 + 1 / 5 + 1 / 2) / 5)) < 1e-12);
  assert.equal(metrics.contradiction_recall_at_5, 0.5);
  assert.equal(metrics.abstention_accuracy, 0.5);
  assert.equal(metrics.p50_latency_ms, 40);
  assert.equal(metrics.p95_latency_ms, 70);
  assert.equal(runner.nearestRankPercentile([10, 20, 30, 40, 50], 50), 30);
  assert.equal(runner.nearestRankPercentile([10, 20, 30, 40, 50], 95), 50);
});

test("hit judgment handles exact cards, message refs, topic-scoped sources, and abstention", async () => {
  const runner = await importContract("evals/runner.mjs", "memory eval runner");
  const query = {
    id: "judge",
    bucket: "session_intent",
    query: "judge",
    expected_sources: ["fixture_semanticlab"],
    expected_msg_refs: ["fixture_truthlab/201"],
    expected_card_ids: ["card_semantic_target"],
    require_contested: false,
    expect_abstain: false,
    notes: "",
  };
  const judged = runner.evaluateHitsForQuery(query, [
    { entity_key: "post:1", doc_kind: "post", source_slug: "other", msg_id: 999, relevance_score: 0.99, score: 0.02 },
    { entity_key: "card:card_semantic_target", doc_kind: "card", card_id: "card_semantic_target", source_slug: "fixture_semanticlab", relevance_score: 0.9, score: 0.02 },
  ], { abstentionThreshold: 0.35 });
  assert.equal(judged.first_relevant_rank, 2);
  assert.equal(judged.recall_hit, true);

  const lowSourceOnly = runner.evaluateHitsForQuery({
    ...query,
    expected_msg_refs: [],
    expected_card_ids: [],
  }, [
    { entity_key: "post:2", doc_kind: "post", source_slug: "fixture_semanticlab", msg_id: 101, relevance_score: 0.1, score: 0.01 },
  ], { abstentionThreshold: 0.35 });
  assert.equal(lowSourceOnly.recall_hit, false, "source-only matches below the topic relevance threshold must not count");

  const exactRef = runner.evaluateHitsForQuery(query, [
    { entity_key: "post:3", doc_kind: "post", source_slug: "fixture_truthlab", msg_id: 201, relevance_score: 0, score: 0.01 },
  ], { abstentionThreshold: 0.35 });
  assert.equal(exactRef.first_relevant_rank, 1);

  const rebuttalOnly = runner.evaluateHitsForQuery({
    ...query,
    bucket: "contradiction_recall",
    require_contested: true,
  }, [
    { entity_key: "card:card_rebuttal", doc_kind: "card", card_id: "card_rebuttal", truth_status: "active", source_slug: "fixture_truthlab", relevance_score: 0.9, rebuttal_hit: true },
  ], { abstentionThreshold: 0.35 });
  assert.equal(rebuttalOnly.contested_hit, false);
  assert.equal(rebuttalOnly.rebuttal_hit, true);
  assert.equal(rebuttalOnly.pass, true, "a proven rebuttal satisfies the contradiction pass gate while strict contested recall stays zero");

  const abstain = runner.evaluateHitsForQuery({
    ...query,
    expect_abstain: true,
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: [],
  }, [
    { entity_key: "post:4", doc_kind: "post", source_slug: "fixture_semanticlab", msg_id: 101, relevance_score: 0.2, score: 0.01 },
  ], { abstentionThreshold: 0.35 });
  assert.equal(abstain.abstained, true);
  assert.equal(abstain.pass, true);
});

test("runner demonstrates hybrid vector RRF lift over FTS5 on zero-keyword-overlap fixture", async (t) => {
  const runner = await importContract("evals/runner.mjs", "memory eval runner");
  const dir = tempDir(t);
  const dbPath = seedEvalVault(t, dir);
  const queriesPath = writeFixtureQueries(dir);
  const vectorProvider = runner.createStaticVectorProvider({
    "orchestrate reflection continuity without overlap": [1, 0, 0],
  }, { dimensions: 3 });
  const result = await runner.runMemoryEval({
    dbPath,
    queriesPath,
    vectorProvider,
    abstentionThreshold: 0.35,
    nowFn: (() => {
      let tick = 0;
      return () => (tick += 5);
    })(),
  });
  assert.equal(result.modes.fts.metrics.buckets.semantic_paraphrase.recall_at_5, 0);
  assert.equal(result.modes.hybrid.metrics.buckets.semantic_paraphrase.recall_at_5, 1);
  assert.equal(result.ablation.metrics.recall_at_5.hybrid - result.ablation.metrics.recall_at_5.fts, 0.5);
  assert.equal(result.modes.hybrid.metrics.buckets.contradiction_recall.contradiction_recall_at_5, 1);
  assert.equal(result.modes.hybrid.metrics.buckets.out_of_corpus.abstention_accuracy, 1);
  const noisyOutFts = result.modes.fts.queries.find((q) => q.id === "out-fixture-1");
  assert.ok(noisyOutFts.hits.length > 0, "fixture must exercise a spurious single-keyword FTS hit");
  assert.ok(noisyOutFts.top_score < 0.35, "coverage-weighted scoring must discount the single incidental keyword");
  const semanticHybrid = result.modes.hybrid.queries.find((q) => q.id === "sem-fixture");
  assert.equal(semanticHybrid.pass, true);
  assert.equal(semanticHybrid.first_relevant_rank, 1);
  const matrixRow = result.ablation.per_query.find((q) => q.id === "sem-fixture");
  assert.equal(matrixRow.fts_pass, false);
  assert.equal(matrixRow.hybrid_pass, true);
});

test("tg-vault eval add appends atomically, validates schema, and rejects duplicate ids", async (t) => {
  const dir = tempDir(t);
  const file = join(dir, "golden-queries.jsonl");
  writeFileSync(file, makeInitialQueryLine("existing") + "\n", { encoding: "utf8", mode: 0o600 });
  const before = readFileSync(file, "utf8");

  const ok = spawnSync(process.execPath, [
    BIN_PATH, "eval", "add",
    "--file", file,
    "--bucket", "session_intent",
    "--query", "where was the agent evaluation discussion",
    "--id", "append-check",
    "--expected-ref", "fixture_semanticlab/101",
    "--expected-ref", "card_semantic_target",
    "--expected-source", "fixture_semanticlab",
    "--notes", "append flywheel test",
  ], { encoding: "utf8" });
  assert.equal(ok.status, 0, ok.stderr);
  const lines = readFileSync(file, "utf8").trim().split("\n");
  assert.equal(lines.length, 2);
  assert.equal(lines[0], before.trim());
  const appended = JSON.parse(lines[1]);
  assert.equal(appended.id, "append-check");
  assert.deepEqual(appended.expected_msg_refs, ["fixture_semanticlab/101"]);
  assert.deepEqual(appended.expected_card_ids, ["card_semantic_target"]);
  assert.deepEqual(appended.expected_sources, ["fixture_semanticlab"]);

  const dup = spawnSync(process.execPath, [
    BIN_PATH, "eval", "add", "--file", file, "--bucket", "session_intent",
    "--query", "duplicate", "--id", "append-check",
  ], { encoding: "utf8" });
  assert.notEqual(dup.status, 0);
  assert.match(dup.stderr, /EVAL_DUPLICATE_ID/);
  assert.equal(readFileSync(file, "utf8").trim().split("\n").length, 2);

  const bad = spawnSync(process.execPath, [
    BIN_PATH, "eval", "add", "--file", file, "--bucket", "invalid_bucket",
    "--query", "bad", "--id", "bad-id",
  ], { encoding: "utf8" });
  assert.notEqual(bad.status, 0);
  assert.match(bad.stderr, /EVAL_SCHEMA/);
  assert.equal(readFileSync(file, "utf8").trim().split("\n").length, 2);
});

test("eval CLI writes a 0600 markdown ablation report and machine-readable JSON offline", async (t) => {
  const dir = tempDir(t);
  const dbPath = seedEvalVault(t, dir);
  const queriesPath = writeFixtureQueries(dir);
  const vectorCache = writeVectorCache(dir);
  const outPath = join(dir, "evals-latest.md");
  const cliPath = join(REPO_ROOT, "evals", "cli.mjs");
  assert.equal(existsSync(cliPath), true, "evals/cli.mjs must exist");
  const res = spawnSync(process.execPath, [
    cliPath,
    "--db", dbPath,
    "--queries", queriesPath,
    "--vector-cache", vectorCache,
    "--out", outPath,
    "--json",
  ], { encoding: "utf8" });
  assert.equal(res.status, 0, res.stderr);
  const payload = JSON.parse(res.stdout);
  assert.equal(payload.modes.hybrid.metrics.buckets.semantic_paraphrase.recall_at_5, 1);
  assert.equal(existsSync(outPath), true);
  assert.equal(statSync(outPath).mode & 0o777, 0o600);
  const markdown = readFileSync(outPath, "utf8");
  assert.match(markdown, /FTS5-only vs Hybrid FTS5\+RRF/);
  assert.match(markdown, /Recall@5/);
  assert.match(markdown, /Contradiction-Recall@5/);
  assert.match(markdown, /Abstention-Accuracy/);
  assert.match(markdown, /sem-fixture/);
  assert.match(markdown, /PASS/);
  assert.match(markdown, /FAIL/);
  assert.match(markdown, /delta/i);
});
