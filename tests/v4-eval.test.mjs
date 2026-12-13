import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, mkdtempSync, writeFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { openVault } from "../src/vault/store.mjs";
import { loadPublicSuite, validatePublicSuite, runSynthetic, runReal, saveReport, gradeCase, pareto, sliceGate,
  renderMarkdown, readQueries, cachedVector } from "../evals/run-eval-v4.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";

function directory(t) {
  const dir = mkdtempSync(join(tmpdir(), "sb-eval-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
const sha = data => createHash("sha256").update(data).digest("hex");

test("the public fixture has independently pinned corpora, questions and splits with a strict anti-leakage contract", () => {
  const original = loadPublicSuite();
  assert.ok(original.records.length >= 50 && original.heldout.length >= 40 && original.dev.length >= 6);
  assert.deepEqual([...new Set(original.heldout.map(q => q.slice))].sort(),
    ["contradiction", "in_vocab", "multi_hop", "ooc", "retrieval", "temporal"]);
  assert.match(original.hashes.heldout, /^[0-9a-f]{64}$/);
  for (const mutate of [
    s => { s.dev[0].query = " " + s.heldout[0].query.toUpperCase() + " "; },
    s => { s.dev[0].expected = s.heldout[0].expected; },
    s => { s.heldout[0].query = s.records[0].text; },
    s => { s.heldout[0].expected = ["missing"]; },
    s => { s.heldout[0].query += " " + s.heldout[0].expected[0]; },
    s => { s.heldout[0].expected = []; },
    s => { s.heldout[0].slice = "made-up"; },
    s => { s.heldout[0].query = s.heldout[1].query; },
    s => { s.records[0].expected = []; },
    s => { s.records[0].text = "injected"; s.hashes.records = "changed"; },
  ]) {
    const altered = structuredClone(original);
    mutate(altered);
    assert.throws(() => validatePublicSuite(altered));
  }
});

test("exact evidence grading rejects partial chains, stale leakage, spurious conflicts and contradictory abstentions", () => {
  const caseRow = { id: "a", slice: "multi_hop", query: "related?", expected: ["a", "b"], answers: ["turn", "stop"] };
  const result = { hits: [{ id: "b" }], citations: [{ id: "b", quote: "stop" }], answer: "turn and stop", contradictions: [], abstained: false };
  assert.equal(gradeCase(caseRow, result).recall, 1);
  assert.equal(gradeCase(caseRow, result).pass, false);
  result.hits.push({ id: "a" });
  result.citations.push({ id: "a", quote: "turn" });
  assert.equal(gradeCase(caseRow, result).pass, true);
  assert.equal(gradeCase(caseRow, { ...result, answer: "turn" }).pass, false);
  const temporal = { ...caseRow, slice: "temporal", expected: ["b"], forbidden: ["a"] };
  assert.equal(gradeCase(temporal, result).pass, false);
  assert.equal(gradeCase(temporal, { ...result, hits: [{ id: "b" }] }).pass, false);
  const conflict = { ...caseRow, slice: "contradiction" };
  assert.equal(gradeCase(conflict, result).pass, false);
  assert.equal(gradeCase(conflict, { ...result, contradictions: [{ items: [{ id: "b" }, { id: "a" }] }] }).pass, true);
  assert.equal(gradeCase(conflict, { ...result, contradictions: [{ items: [{ id: "b" }, { id: "a" }, { id: "c" }] }] }).pass, false);
  assert.equal(gradeCase({ ...caseRow, slice: "ooc", expected: [] }, { ...result, abstained: true }).pass, false);
});

test("slice gates cannot average away a failure, and the Pareto frontier handles tradeoffs and unknown cost", () => {
  const arm = (name, pass, p95_ms, cost_usd) => ({ name, pass, p95_ms, cost_usd });
  const candidates = [arm("best", 0.8, 30, 0), arm("slow", 0.8, 45, 0),
    arm("paid", 0.9, 60, 0.3), arm("cheaper", 0.9, 60, 0.2), arm("unmetered", 1, 1, null)];
  assert.deepEqual(pareto(candidates), ["best", "cheaper"]);
  assert.throws(() => pareto([arm("invalid", 1, 1, -1)]), /COST/);
  const rows = [{ id: "a", slice: "A", pass: true }, { id: "b", slice: "B", pass: false }];
  const gate = sliceGate(rows, rows.map(r => ({ ...r, pass: !r.pass })));
  assert.equal(gate.passed, false);
  assert.deepEqual(gate.failed, ["A"]);
  assert.throws(() => sliceGate(rows, rows.slice(1)), /PAIR/);
  assert.throws(() => sliceGate(rows, [rows[0], rows[0]]), /PAIR/);
});

test("synthetic runs exercise the actual v3 and v4 engines offline with repeatable evidence outcomes and complete scoreboards", async t => {
  const reports = [];
  for (let i = 0; i < 2; i++) {
    reports.push(await runSynthetic());
  }
  const [report, second] = reports;
  assert.equal(report.label, "SYNTHETIC PUBLIC FIXTURE");
  assert.deepEqual(report.arms.map(a => a.name), ["v3", "v4-fast", "v4-deep"]);
  for (const [i, arm] of report.arms.entries()) {
    assert.equal(arm.n, loadPublicSuite().heldout.length);
    assert.equal(arm.cost_usd, 0);
    assert.ok(arm.p95_ms >= arm.p50_ms && arm.p50_ms > 0);
    assert.deepEqual(arm.cases.map(r => [r.id, r.pass, r.ids]), second.arms[i].cases.map(r => [r.id, r.pass, r.ids]));
  }
  const deep = report.arms[2];
  assert.equal(deep.abstention, 1);
  assert.equal(deep.contradiction, 1);
  assert.equal(deep.temporal, 1);
  assert.ok(deep.multi_hop >= 0.8);
  assert.ok(deep.recall_at_5 >= 0.9);
  assert.ok(deep.pass > report.arms[0].pass);
  assert.equal(deep.gate.passed, true);
  const out = directory(t);
  saveReport(report, out);
  assert.deepEqual(JSON.parse(readFileSync(join(out, "scores.json"))), report);
  assert.equal(statSync(join(out, "scores.json")).mode & 0o777, 0o600);
  const text = readFileSync(join(out, "scores.md"), "utf8");
  assert.equal(text, renderMarkdown(report));
  for (const token of ["SYNTHETIC PUBLIC FIXTURE", "v4-fast", "v4-deep", "p95", "Pareto", "in_vocab", "temporal"]) assert.ok(text.includes(token));
});

test("the private evaluator requires explicit split hashes, rejects malformed or missing vector cache and exports aggregates only", async t => {
  const dir = directory(t);
  const input = join(dir, "suite.jsonl"), source = join(dir, "fixture.sqlite");
  const q = { id: "probe1", split: "heldout", bucket: "shad_open_code_repos", query: "mechanism training",
    expected_card_ids: [], expected_post_pks: [1], expect_abstain: false };
  const data = JSON.stringify(q) + "\n";
  writeFileSync(input, data);
  assert.throws(() => readQueries(input), /HASH/);
  assert.throws(() => readQueries(input, "0".repeat(64)), /HASH/);
  assert.equal(readQueries(input, sha(data)).length, 1);
  assert.throws(() => cachedVector(dir, q.query), /CACHE/);
  const file = join(dir, sha(JSON.stringify([GEMINI_MODELS.embed, 768, q.query])) + ".json");
  writeFileSync(file, '{"values":[1]}');
  assert.throws(() => cachedVector(dir, q.query), /VECTOR/);
  const values = Array.from({ length: 768 }, (_, i) => Number(i === 0));
  writeFileSync(file, JSON.stringify({ values }));
  const store = openVault(source);
  const { source_id } = store.upsertSource({ slug: "fixture", source_kind: "channel" });
  const post = store.upsertPost({ source_id, msg_id: 1, posted_at: "2023-04-02", raw_text: "mechanism training unpublishable",
    permalink: "https://t.me/fixture/1" }, "fixture");
  store.upsertEmbedding({ entity_key: "post:1", doc_kind: "post", doc_pk: "1", values, content_sha256: post.content_sha256 });
  store.close();
  const before = readFileSync(source);
  const receipt = await runReal({ source, queries: input, sha256: sha(data), embeddings: dir, rounds: 2 });
  assert.deepEqual(readFileSync(source), before);
  assert.equal(receipt.label, "REAL VAULT READ-ONLY");
  assert.equal(receipt.arms[0].recall_at_5, 1);
  assert.equal(receipt.arms[1].recall_at_5, 1);
  assert.equal(receipt.arms[2].recall_at_5, 1);
  assert.doesNotMatch(JSON.stringify(receipt), /unpublishable|mechanism training|probe1|t\.me|post:1/);
  assert.doesNotMatch(renderMarkdown(receipt), /unpublishable|probe1|mechanism training/);
});

test("both graders reject forbidden evidence outside the ranked set and empty-looking answers that disclose context", async () => {
  const { gradeRealCase } = await import("../evals/v4-real.mjs");
  const question = { id: "item", slice: "temporal", expected: ["card:live"], forbidden: ["card:old"], answers: ["live"] };
  const real = { id: "item", bucket: "temporal_and_contradiction",
    expected_card_ids: ["live"], forbidden_card_ids: ["old"] };
  const record = { id: "card:live" }, old = { id: "card:old" };
  const response = { hits: [record], answer: "live", citations: [record], abstained: false, contradictions: [] };
  const empty = { hits: [], citations: [], abstained: true, answer: null, contradictions: [] };
  for (const context of [
    { related: [old] }, { graph: [{ via: record.id, to: old.id }] },
    { contradictions: [{ items: [old] }] }, { contradictions: [{ items: [], edges: [[old.id, record.id]] }] },
    { citations: [record, old] }, { hits: [...Array(5).fill(record), old] },
  ]) {
    assert.equal(gradeCase(question, { ...response, ...context }).leak, true);
    assert.equal(gradeCase({ ...question, slice: "ooc", expected: [] }, { ...empty, ...context }).pass, false);
    const row = gradeRealCase(real, { ...response, ...context });
    assert.equal(row.forbidden_leak, true);
    assert.equal(row.pass, false);
    assert.equal(row.strict_recall_at_5, 1);
    const abstention = gradeRealCase({ ...real, expect_abstain: true }, { ...empty, ...context });
    assert.equal(abstention.abstained, false);
    assert.equal(abstention.pass, false);
  }
  assert.equal(gradeRealCase(real, response).pass, true);
  assert.equal(gradeRealCase(real, { ...response, citations: [] }).pass, false);
  assert.equal(gradeRealCase(real, { ...empty, answer: "unsupported" }).abstained, false);
  assert.equal(gradeRealCase(real, { ...empty, related: [record] }).strict_recall_at_5, 0);
});

test("the executable benchmark gate enforces each candidate, honest negatives and forbidden evidence", async () => {
  const { checkGates } = await import("../evals/run-eval-v4.mjs");
  const report = await runSynthetic();
  checkGates(report);
  for (const i of [1, 2]) {
    for (const change of [
      a => { a.gate.passed = false; }, a => { a.abstention = 0.99; }, a => { a.forbidden_leak = 0.01; },
    ]) {
      const copy = structuredClone(report);
      change(copy.arms[i]);
      assert.throws(() => checkGates(copy), /BENCHMARK_GATE/);
    }
  }
  const pkg = JSON.parse(readFileSync("package.json"));
  assert.match(pkg.scripts["bench:synthetic"], /--check\b/);
});

test("the v3 comparison also accounts for linked card metadata in the evidence returned to the caller", async () => {
  const { gradeRealCase } = await import("../evals/v4-real.mjs");
  const q = { id: "item", bucket: "temporal_and_contradiction", expected_card_ids: ["live"], forbidden_card_ids: ["old"] };
  const hit = { entity_key: "card:live", card_id: "live" };
  assert.equal(gradeRealCase(q, [hit]).pass, true);
  for (const field of [{ contested_by: [{ card_id: "old" }] }, { superseded_by: "old" },
    { canonical_card_id: "old" }, { evidence_sources: [{ card_id: "old" }] }]) {
    const grade = gradeRealCase(q, [{ ...hit, ...field }]);
    assert.equal(grade.forbidden_leak, true);
    assert.equal(grade.pass, false);
  }
});

test("private replay rejects normalized question duplicates and overlap through negative or secondary evidence before reading a cache", async t => {
  const root = directory(t);
  const base = { bucket: "shad_open_code_repos", expected_card_ids: ["card-a"],
    expected_post_pks: [], expect_abstain: false };
  const a = JSON.stringify({ ...base, id: "a", query: "Which graph trace?", split: "heldout" }) + "\n";
  const queries = join(root, "a.jsonl"), dev = join(root, "b.jsonl");
  writeFileSync(queries, a);
  for (const patch of [
    { query: "which  Graph trace?" },
    { secondary_card_ids: ["card-a"] }, { forbidden_card_ids: ["card-a"] },
  ]) {
    const b = JSON.stringify({ ...base, id: "b", query: "Which branch optimizer?", split: "dev",
      expected_card_ids: ["card-b"], ...patch }) + "\n";
    writeFileSync(dev, b);
    await assert.rejects(runReal({ queries, sha256: sha(a), dev, devHash: sha(b), embeddings: root }), /SPLIT_OVERLAP/);
  }
});

test("the public timing receipt separates startup and rotates all engines over the same cases", async () => {
  const { runSynthetic, renderMarkdown } = await import("../evals/run-eval-v4.mjs");
  const report = await runSynthetic({ split: "dev" });
  assert.equal(report.schedule, "rotating");
  const ids = loadPublicSuite().dev.map(q => q.id);
  for (const arm of report.arms) {
    assert.ok(arm.cold_ms > 0);
    assert.deepEqual(arm.cases.map(c => c.id), ids);
  }
  for (let i = 0; i < ids.length; i++) {
    const positions = report.arms.map(arm => arm.cases[i].position);
    assert.deepEqual(positions, [0, 1, 2].map(n => (n + 3 - (i % 3)) % 3 + 1));
  }
  const md = renderMarkdown(report);
  assert.match(md, /[Ff]irst query ms/);
  assert.match(md, /rotat/);
});

test("Markdown never presents self-comparison or a failed absolute gate as a pass", () => {
  const receipt = JSON.parse(readFileSync("reports/synthetic.json", "utf8"));
  const row = arm => renderMarkdown(receipt).split("\n").find(line => line.startsWith("| " + arm + " | "));
  assert.match(row("v3"), /\| Reference \|$/);
  assert.match(row("v4-fast"), /\| PASS \|$/);
  receipt.arms[1].forbidden_leak = 1 / 48;
  assert.match(row("v4-fast"), /FAIL.*forbidden/);
  receipt.arms[2].abstention = 0.5;
  assert.match(row("v4-deep"), /FAIL.*abstention/);
  assert.match(renderMarkdown(receipt), /Forbidden evidence/);
});
