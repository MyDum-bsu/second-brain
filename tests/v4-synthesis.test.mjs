import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { ask } from "../src/memory/retrieve.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { gradeCase } from "../evals/v4-metrics.mjs";
import { loadPublicSuite } from "../evals/run-eval-v4.mjs";

function fixture(t, records, path = ":memory:") {
  const m = openMemory(path, { writable: true });
  t.after(() => m.close());
  m.ingest(records);
  return m;
}

const opts = { mode: "deep", as_of: "2026-12-01" };
const question = "Quartz pruning and Quartz adoption";
const describe = r => r.connections.map(({ from, relation, to }) =>
  [r.citations[from - 1].id, relation, r.citations[to - 1].id].join(" "));

test("deep answers cite directed relationships once, irrespective of traversal direction", async t => {
  const m = fixture(t, loadPublicSuite().records);
  const r = await ask(m, question, opts);
  const links = describe(r);
  assert.equal(new Set(links).size, links.length);
  for (const link of ["doc:064 implements doc:063", "doc:065 benchmarks doc:064", "doc:066 depends_on doc:065"]) {
    assert.ok(links.includes(link), link);
  }
  assert.match(r.answer, /\[\d+\] implements \[\d+\]\./);
  assert.match(r.answer, /\[\d+\] depends on \[\d+\]\./);
  assert.doesNotMatch(r.answer, /depends_on/);
  assert.ok(r.connections.every(c => c.from !== c.to));
  const narrow = await ask(m, question, { ...opts, limit: 1 });
  assert.ok(narrow.related.length);
  assert.deepEqual(narrow.connections, []);
  assert.equal(narrow.citations.length, 1);
});

test("a shared entity is not a claim of support and conflict links cite both alternatives", async t => {
  const row = { layer: "semantic", kind: "fact", event_time: "2024-03-04",
    entities: [{ type: "tool", name: "Tessera" }] };
  const claim = { ...row, claim_key: "local.flag", authority: "primary" };
  const m = fixture(t, [
    { ...claim, id: "a", text: "Export enabled", value: "yes", source: "journal" },
    { ...claim, id: "b", text: "Transfers prohibited", value: "no", source: "memo" },
    { ...row, id: "c", text: "Illustrated guide", source: "manual" },
  ]);
  const r = await ask(m, "Export enabled", opts);
  assert.match(r.answer, /shares an entity with/);
  assert.doesNotMatch(r.answer, /supports|implements/);
  const fast = await ask(m, "Export enabled", { ...opts, mode: "fast", limit: 1 });
  assert.deepEqual(describe(fast), ["a contradicts b"]);
  assert.match(fast.answer, /\[1\] contradicts \[2\]/);
  const none = await ask(m, "Impossible zeppelin", opts);
  assert.deepEqual(none.connections, []);
  assert.equal(none.answer, null);
});

test("human CLI prints the connections and numbered sources from the same answer", t => {
  const root = mkdtempSync(join(tmpdir(), "sb-synthesis-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const path = join(root, "evidence.sqlite");
  fixture(t, loadPublicSuite().records, path);
  const result = spawnSync(process.execPath, ["bin/sb.mjs", "ask", question, "--mode", "deep",
    "--as-of", opts.as_of, "--db", path], { encoding: "utf8", env: { HOME: root, TMPDIR: root } });
  assert.equal(result.status, 0, result.stderr);
  const [, src, dst] = result.stdout.match(/\[(\d+)\] implements \[(\d+)\]\./) ?? [];
  assert.ok(src && dst);
  assert.ok(result.stdout.includes("[" + src + "] doc:064 "));
  assert.ok(result.stdout.includes("[" + dst + "] doc:063 "));
  assert.match(result.stdout, /DATA_ONLY/);
});

test("scoring requires the expected source to contain each credited span", () => {
  const q = { id: "sample", slice: "multi_hop", expected: ["e1"], answers: ["implements"] };
  const r = { answer: "[1] implements [2].", hits: [{ id: "e1" }], contradictions: [],
    citations: [{ id: "e1", quote: "A new algorithm" }, { id: "e2", quote: "implements" }] };
  assert.equal(gradeCase(q, r).pass, false);
  r.citations[0].quote = "This implements the pattern";
  assert.equal(gradeCase(q, r).pass, true);
});
