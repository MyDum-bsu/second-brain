import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { DEFAULT_MIN_SEMANTIC_SCORE, openVault, sanitizeFtsQuery } from "../src/vault/store.mjs";
import { DEFAULT_ABSTENTION_THRESHOLD, evaluateHitsForQuery } from "../evals/runner.mjs";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const tempDir = (t, prefix) => {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
};

test("supergroup incremental sync argv passes the exact chat-days window", () => {
  const source = readFileSync(join(REPO_ROOT, "scripts", "second-brain-pipeline.mjs"), "utf8");
  const match = source.match(/const chatRes = runPythonSync\(\s*pyBin,\s*pyScript,\s*dbPath,\s*(\[[\s\S]*?\])\s*\);/);
  assert.ok(match, "supergroup incremental runPythonSync argv array must be statically inspectable");
  const argv = vm.runInNewContext(match[1], { folder: "AI", chatSyncDays: 3 });
  assert.deepEqual([...argv], [
    "sync",
    "--folder-name",
    "AI",
    "--only-kind",
    "supergroup",
    "--chat-days",
    "3",
    "--no-comments",
  ]);
});

test("readonly sync skips unchanged FTS writes and reindexes edited posts and comments", () => {
  const probePath = join(REPO_ROOT, "tests", "test_pi_mem_03_readonly_sync.py");
  const pythonBin = ["python3", "python"]
    .find((candidate) => spawnSync(candidate, ["--version"], { encoding: "utf8" }).status === 0);

  if (pythonBin) {
    const proc = spawnSync(pythonBin, ["-B", probePath], { cwd: REPO_ROOT, encoding: "utf8" });
    assert.equal(proc.status, 0, proc.stderr || proc.stdout);
    assert.match(proc.stderr, /OK/);
  } else {
    const syncSource = readFileSync(join(REPO_ROOT, "src", "mtproto", "readonly_sync.py"), "utf8");
    assert.match(syncSource, /SELECT post_pk, content_sha256 FROM posts WHERE source_id = \? AND msg_id = \?/);
    assert.match(syncSource, /SELECT comment_pk, content_sha256 FROM comments WHERE post_pk = \? AND comment_msg_id = \?/);
    assert.match(syncSource, /existing\["content_sha256"\] == content_hash/);
    assert.match(syncSource, /stored_link_signature\(conn, "post"/);
    assert.match(syncSource, /stored_link_signature\(conn, "comment"/);
    const guardedWrites = syncSource.match(/if not unchanged_fts:[\s\S]{0,260}?INSERT INTO vault_fts/g) || [];
    assert.equal(guardedWrites.length, 2, "node-only L1 images without python3 still statically verify both guarded FTS write paths");
  }
});

test("semantic floor separates unrelated 0.58 vectors from relevant 0.72 vectors", () => {
  const store = openVault(":memory:");
  try {
    const source = store.upsertSource({ slug: "fixture_calib", source_kind: "channel" });
    const relevant = store.upsertPost({
      source_id: source.source_id,
      msg_id: 1,
      permalink: "https://t.me/fixture_calib/1",
      posted_at: "2026-12-01T00:00:00Z",
      raw_text: "semantic retrieval verifier target",
    }, "fixture_calib");
    const unrelated = store.upsertPost({
      source_id: source.source_id,
      msg_id: 2,
      permalink: "https://t.me/fixture_calib/2",
      posted_at: "2026-12-01T00:01:00Z",
      raw_text: "unrelated tapestry note",
    }, "fixture_calib");
    store.upsertEmbedding({ entity_key: `post:${relevant.post_pk}`, doc_kind: "post", doc_pk: relevant.post_pk, values: [0.72, Math.sqrt(1 - 0.72 ** 2)], content_sha256: "relevant" });
    store.upsertEmbedding({ entity_key: `post:${unrelated.post_pk}`, doc_kind: "post", doc_pk: unrelated.post_pk, values: [0.58, Math.sqrt(1 - 0.58 ** 2)], content_sha256: "unrelated" });

    const filtered = store.searchVectors([1, 0], { limit: 5, docKinds: ["post"], minCosine: 0.65 });
    assert.deepEqual(filtered.map((hit) => hit.entity_key), [`post:${relevant.post_pk}`]);
    assert.ok(filtered[0].cosine >= 0.70);

    const hybridFiltered = store.hybridSearch("zzzz-no-lexical-overlap", [1, 0], { limit: 5, docKinds: ["post"] });
    assert.deepEqual(hybridFiltered.map((hit) => hit.entity_key), [`post:${relevant.post_pk}`]);
    const unfiltered = store.hybridSearch("zzzz-no-lexical-overlap", [1, 0], { limit: 5, docKinds: ["post"], minSemanticScore: 0 });
    assert.equal(unfiltered.length, 2);
  } finally {
    store.close();
  }

  assert.equal(DEFAULT_MIN_SEMANTIC_SCORE, 0.65);
  assert.equal(DEFAULT_ABSTENTION_THRESHOLD, 0.65);
  const baseQuery = {
    id: "calibration",
    bucket: "out_of_corpus",
    query: "calibration",
    expected_sources: [],
    expected_msg_refs: [],
    expected_card_ids: [],
    require_contested: false,
    expect_abstain: true,
    notes: "",
  };
  const lowTopHit = evaluateHitsForQuery(baseQuery, [
    { entity_key: "post:low", doc_kind: "post", relevance_score: 0.58 },
    { entity_key: "post:lower-ranked-high", doc_kind: "post", relevance_score: 0.99 },
  ]);
  assert.equal(lowTopHit.abstained, true, "top-1 calibrated relevance must control abstention");
  const relevantHit = evaluateHitsForQuery({ ...baseQuery, bucket: "semantic_paraphrase", expect_abstain: false }, [
    { entity_key: "post:high", doc_kind: "post", relevance_score: 0.72 },
  ]);
  assert.equal(relevantHit.pass, true);
});

test("eval CLI exposes the calibrated abstention threshold flag", () => {
  const proc = spawnSync(process.execPath, [join(REPO_ROOT, "evals", "cli.mjs"), "--help"], { cwd: REPO_ROOT, encoding: "utf8" });
  assert.equal(proc.status, 0, proc.stderr);
  assert.match(proc.stdout, /--abstention-threshold <0\.\.1>/);
});

test("FTS stopword hygiene preserves fallback and keeps strong semantic posts in the top five", () => {
  assert.equal(sanitizeFtsQuery("the retrieval architecture for agents"), '"retrieval" OR "architecture" OR "agents"');
  assert.equal(sanitizeFtsQuery("chto retrieval dlya agents"), '"retrieval" OR "agents"');
  assert.equal(sanitizeFtsQuery("\u0447\u0442\u043e retrieval \u0434\u043b\u044f agents"), '"retrieval" OR "agents"');
  assert.equal(sanitizeFtsQuery("the and for"), '"the" OR "and" OR "for"');

  const store = openVault(":memory:");
  try {
    const source = store.upsertSource({ slug: "fixture_fusion", source_kind: "channel" });
    const post = store.upsertPost({
      source_id: source.source_id,
      msg_id: 42,
      permalink: "https://t.me/fixture_fusion/42",
      posted_at: "2026-12-01T00:00:00Z",
      raw_text: "durable semantic cache verification notes",
    }, "fixture_fusion");
    for (let i = 0; i < 10; i += 1) {
      store.upsertInsightCard({
        card_id: `weak_stopword_card_${i}`,
        source_id: source.source_id,
        post_pk: post.post_pk,
        insight_type: "workflow",
        title: `the weak noise card ${i}`,
        verbatim_quote: "the weak noise",
        concrete_mechanism: `the weak noise card ${i} contains only a high-frequency token and no topical mechanism.`,
        original_permalink: post.permalink,
        signal_score: 20,
        model_used: "mock",
      }, "fixture_fusion");
    }
    store.upsertEmbedding({
      entity_key: `post:${post.post_pk}`,
      doc_kind: "post",
      doc_pk: post.post_pk,
      values: [0.8, 0.6],
      content_sha256: post.content_sha256,
    });

    const hits = store.hybridSearch("the retrieval", [1, 0], { limit: 5, docKinds: ["card", "post"] });
    assert.equal(hits[0]?.entity_key, `post:${post.post_pk}`);
    assert.ok(hits.some((hit) => hit.entity_key === `post:${post.post_pk}` && (hit.cosine || 0) >= 0.70));
  } finally {
    store.close();
  }
});
