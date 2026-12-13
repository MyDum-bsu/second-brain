import "./project-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openMemory } from "../src/memory/store.mjs";
import { gradeRealCase, linkedPosts } from "../evals/v4-real.mjs";
import { hash } from "../src/memory/policy.mjs";

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), "sb-stdio-eval-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, "copy.sqlite");
  const memory = openMemory(file, { writable: true, project: "all" });
  const post = { layer: "episodic", kind: "post", source: "guide", event_time: "2025-05-01" };
  memory.ingest([
    { ...post, id: "post:1", text: "Orchid glacier unpublished description" },
    { ...post, id: "post:2", text: "Juniper lattice", project: "beta" },
    { ...post, id: "post:3", text: "Juniper lattice", available_at: "2026-03-01" },
  ]);
  memory.close();
  const positive = { split: "heldout", id: "item-001", query: "Orchid glacier", bucket: "shad_open_code_repos",
    expected_card_ids: [], expected_post_pks: [1], expect_abstain: false };
  const negative = { split: "heldout", id: "item-002", query: "Juniper lattice", bucket: "semantic_hard_negatives",
    sub_bucket: "out_of_corpus_subtle", expected_card_ids: [], expected_post_pks: [], expect_abstain: true };
  const split = (rows, name = "heldout") => {
    const path = join(root, name + ".jsonl"), content = rows.map(row => JSON.stringify(row)).join("\n") + "\n";
    writeFileSync(path, content);
    return [path, hash(content)];
  };
  function run(args) {
    const p = spawnSync(process.execPath, ["evals/replay-stdio.mjs", "--db", file, ...args], {
      encoding: "utf8", timeout: 30_000,
      env: { TMPDIR: root, HOME: root, SB_PROJECTS: "alpha,beta", SB_PROJECT: "alpha", SB_DB: join(root, "wrong.sqlite") },
    });
    assert.ifError(p.error);
    assert.doesNotMatch(p.stdout + p.stderr, /Orchid|glacier|Juniper|unpublished|post:[123]|item-00|guide/);
    return p;
  }
  return { root, file, positive, negative, split, run };
}

test("the isolated stdio replay grades only visible evidence over two alternating rounds", t => {
  const { root, file, positive, negative, split, run } = fixture(t);
  const before = readFileSync(file);
  const [path, pin] = split([positive, negative]);
  const files = readdirSync(root).sort();
  const p = run(["--queries", path, "--sha256", pin, "--as-of", "2026-01-01", "--rounds", "2"]);
  assert.equal(p.status, 0, p.stderr);
  const result = JSON.parse(p.stdout);
  assert.equal(result.transport, "stdio");
  assert.equal(result.api_usd, 0);
  assert.equal(result.project, "alpha");
  assert.equal(result.startup.tools, 7);
  assert.equal(result.sha256, pin);
  assert.equal(result.questions, 2);
  assert.equal(result.as_of, "2026-01-01T00:00:00.000Z");
  assert.deepEqual(Object.keys(result.arms), ["fast", "deep"]);
  for (const arm of Object.values(result.arms)) {
    assert.equal(arm.observations, 4);
    assert.equal(arm.overall_pass_rate, 1);
    assert.equal(arm.abstention_all, 1);
    assert.equal(arm.strict_recall_at_5, 1);
    assert.equal(arm.errors, 0);
    assert.ok(arm.p95_ms >= arm.p50_ms && arm.p50_ms > 0);
  }
  assert.deepEqual(readFileSync(file), before);
  assert.deepEqual(readdirSync(root).sort(), files);
});

test("a rejected tool call never earns abstention credit in the stdio evaluator", t => {
  const { negative, split, run } = fixture(t);
  const [path, pin] = split([{ ...negative, query: "x".repeat(1025) }]);
  const p = run(["--queries", path, "--sha256", pin, "--as-of", "2026-01-01"]);
  assert.equal(p.status, 0, p.stderr);
  for (const arm of Object.values(JSON.parse(p.stdout).arms)) {
    assert.equal(arm.errors, 1);
    assert.equal(arm.overall_pass_rate, 0);
    assert.equal(arm.abstention_all, 0);
    assert.equal(arm.strict_recall_at_5, null);
  }
});

test("the stdio evaluator requires pins, an explicit clock, disjoint evidence and a scoped read-only server", t => {
  const { positive, split, run } = fixture(t);
  const [path, pin] = split([positive]);
  const [dev, devPin] = split([{ ...positive, id: "another", split: "dev", query: "Glacier location" }], "dev");
  const args = ["--queries", path, "--sha256", pin, "--as-of", "2026-01-01"];
  for (const [options, reason] of [
    [args.slice(0, -2), /INVALID_TIME/],
    [args.with(3, "1".repeat(64)), /SPLIT_HASH_MISMATCH/],
    [[...args, "--project", "all"], /PROJECT_SCOPE/],
    [[...args, "--allow-write"], /INVALID_OPTIONS/],
    [[...args, "--dev", dev, "--dev-hash", devPin], /SPLIT_OVERLAP/],
    [[...args, "--rounds", "0"], /INVALID_ROUNDS/],
  ]) {
    const p = run(options);
    assert.equal(p.status, 1);
    assert.equal(p.stdout, "");
    assert.match(p.stderr, reason);
  }
});

test("a card earns parent post credit only through a visible, unambiguous link at both clocks", t => {
  const memory = openMemory(":memory:", { writable: true, project: "all" });
  t.after(() => memory.close());
  const post = { layer: "episodic", kind: "post", source: "guide", event_time: "2025-01-01", text: "Parent" };
  const card = { ...post, layer: "semantic", kind: "card", text: "Excerpt", project: "alpha" };
  const link = { relation: "depends_on", to: "post:1", valid_from: "2025-03-01" };
  memory.ingest([
    { ...post, id: "post:1", available_at: "2025-04-01", valid_until: "2025-05-01" },
    { ...post, id: "post:2" },
    { ...post, id: "post:1extra" },
    { ...post, id: "POST:2" },
    { ...card, id: "card:one", edges: [link] },
    { ...card, id: "card:mixed", edges: [link, { ...link, to: "POST:2" }] },
    { ...card, id: "card:many", edges: [link, { ...link, to: "post:2" }] },
    { ...card, id: "card:other", edges: [{ ...link, to: "post:1extra" }] },
  ]);
  const grade = (at, known = at, project = "alpha", id = "card:one") => {
    const clock = memory.view({ as_of: at, known_at: known, project }).clock;
    const response = { hits: [{ id }], citations: [{ id }], abstained: false };
    const q = { expected_post_pks: [1], expected_card_ids: [], expect_abstain: false, bucket: "shad_open_code_repos" };
    return gradeRealCase(q, response, 1, linkedPosts(memory.db, clock)).pass;
  };
  assert.equal(grade("2025-04-15"), true);
  assert.equal(grade("2025-04-15", "2025-04-15", "alpha", "card:mixed"), true);
  assert.equal(grade("2025-02-01", "2025-04-01"), false);
  assert.equal(grade("2025-03-01"), false);
  assert.equal(grade("2025-05-01"), false);
  assert.equal(grade("2025-04-15", "2025-04-15", "gamma"), false);
  for (const id of ["card:many", "card:other"]) assert.equal(grade("2025-04-15", "2025-04-15", "alpha", id), false);
});
