import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

test("legacy session labels require an explicit private mapping and stay out of public reports", async () => {
  const { parseGoldenQueriesJsonl, buildGoldenQuery } = await import("../evals/schema.mjs");
  const { publicFixtures } = await import("../evals/build-golden-v21.mjs");
  const fixture = publicFixtures()["golden-queries.jsonl"][0];
  assert.equal(fixture.bucket, "session_intent");
  const row = { ...fixture, bucket: "real_demo_logs" };
  const saved = process.env.SB_LEGACY_SESSION_BUCKET;
  try {
    delete process.env.SB_LEGACY_SESSION_BUCKET;
    assert.throws(() => parseGoldenQueriesJsonl(JSON.stringify(row)), /bucket/);
    process.env.SB_LEGACY_SESSION_BUCKET = row.bucket;
    assert.deepEqual(parseGoldenQueriesJsonl(JSON.stringify(row)), [fixture]);
    assert.equal(buildGoldenQuery(row).bucket, fixture.bucket);
  } finally {
    if (saved === undefined) delete process.env.SB_LEGACY_SESSION_BUCKET;
    else process.env.SB_LEGACY_SESSION_BUCKET = saved;
  }
});

test("every legacy compatibility suite is generated from public inputs with no copied private labels", async () => {
  const builder = readFileSync("evals/build-golden-v21.mjs", "utf8");
  assert.match(builder, /export function publicFixtures\(/, "missing synthetic generator");
  assert.doesNotMatch(builder, /sqlite|openVault|homedir|readFileSync|fetch\(/);
  const { publicFixtures } = await import("../evals/build-golden-v21.mjs");
  const fixtures = publicFixtures();
  assert.deepEqual(Object.keys(fixtures).sort(), [
    "golden-queries-v2.jsonl", "golden-queries.jsonl", "golden-v2-dev.jsonl", "golden-v2-heldout.jsonl",
  ]);
  for (const [name, rows] of Object.entries(fixtures)) {
    assert.equal(readFileSync("evals/" + name, "utf8"), rows.map(row => JSON.stringify(row) + "\n").join(""));
    assert.equal(rows.length, new Set(rows.map(r => r.query)).size);
    for (const r of rows) {
      assert.match(r.notes, /^Synthetic/);
      assert.match(r.id, /^demo-/);
      assert.ok(r.expected_sources.every(s => s.startsWith("fixture_")));
      assert.ok(r.expected_card_ids.every(s => s.startsWith("demo-")));
      assert.ok(r.query.length > 12 && /^[\x20-\x7e]+$/.test(r.query));
      if (r.hop_groups) assert.equal(r.hop_groups.length, 2);
    }
  }
});

test("legacy downstream prompts use synthetic task descriptions in English", async () => {
  const { DOWNSTREAM_EVAL_QUESTIONS } = await import("../evals/memory-v2.mjs");
  for (const item of DOWNSTREAM_EVAL_QUESTIONS) assert.match(item.question, /^[\x20-\x7e]+$/);
});
