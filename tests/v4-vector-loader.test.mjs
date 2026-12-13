import "./project-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { openMemory } from "../src/memory/store.mjs";
import { buildVectorIndex, closeVectorIndex, scanVectorIndex } from "../src/vault/store.mjs";

test("a sorted embedding stream copies each row before the producer reuses its buffer", async t => {
  const { buildOrderedVectorIndex } = await import("../src/vault/store.mjs");
  const values = [[2, 0, 0], [0, 3, 0], [1, -4, 7], [0, 0, 1]];
  function* rows() {
    const vector = new Float32Array(3);
    for (const [i, input] of values.entries()) {
      vector.set(input);
      yield { entity_key: "id" + i, doc_kind: "item", doc_pk: "id" + i, vector };
    }
    vector.fill(0);
  }
  const ordered = buildOrderedVectorIndex(rows(), 4, 3);
  t.after(() => closeVectorIndex(ordered));
  const baseline = buildVectorIndex(values.map((v, i) =>
    ({ vector: Float32Array.from(v), entity_key: "id" + i, doc_kind: "item", doc_pk: "id" + i })));
  t.after(() => closeVectorIndex(baseline));
  for (const q of values) {
    assert.deepEqual(scanVectorIndex(ordered, q), scanVectorIndex(baseline, q));
  }
  assert.deepEqual([...ordered.groups.get(3).packed], [...baseline.groups.get(3).packed]);
  assert.throws(() => buildOrderedVectorIndex(rows(), 3, 3), /VECTOR_COUNT/);
  assert.throws(() => buildOrderedVectorIndex(rows(), 5, 3), /VECTOR_COUNT/);
  assert.throws(() => buildOrderedVectorIndex(rows(), 4, 4), /VECTOR_DIMENSION/);
  assert.throws(() => buildOrderedVectorIndex([...rows()].reverse(), 4, 3), /VECTOR_ORDER/);
  assert.deepEqual(buildOrderedVectorIndex([], 0, null), { groups: new Map(), rowCount: 0 });
});

test("a mismatched stored dimension cannot publish a partial index or leave the reader in a transaction", t => {
  const m = openMemory(":memory:", { writable: true });
  t.after(() => m.close());
  const embedding = { model: "example-model", values: [1, 0, 0] };
  const row = { source: "log", event_time: "2026-04-01", layer: "semantic", kind: "card",
    text: "Example specification", embedding };
  m.ingest([{ id: "first", ...row }, { id: "second", ...row }]);
  assert.equal(m.vectors.preload(embedding.model), 2);
  const write = m.db.prepare("UPDATE sb_vectors SET dims=?,vector=? WHERE item='second' AND model=?");
  write.run(2, new Float32Array([0, 1]), embedding.model);
  assert.throws(() => m.vectors.preload(embedding.model), /VECTOR_DIMENSION/);
  m.db.exec("BEGIN");
  write.run(3, new Float32Array([0, 1, 0]), embedding.model);
  m.db.exec("COMMIT");
  assert.equal(m.vectors.preload(embedding.model), 2);
  const clock = m.view({ as_of: "2026-04-02" }).clock;
  assert.deepEqual(m.vectors.scan("test", clock, embedding, 5).hits.map(h => h.entity_key), ["first"]);
});

test("sizing a project index skips vector blobs and loading it never reads the source bodies", async t => {
  const { DatabaseSync } = await import("node:sqlite");
  const prepare = DatabaseSync.prototype.prepare;
  const plans = [];
  t.mock.method(DatabaseSync.prototype, "prepare", function(sql) {
    if (sql.includes("FROM sb_vectors v") && sql.includes("JOIN sb_items i")) {
      const plan = prepare.call(this, "EXPLAIN QUERY PLAN " + sql).all("demo", JSON.stringify(["shared", "alpha"]));
      plans.push(plan.map(row => row.detail).join("\n"));
    }
    return prepare.call(this, sql);
  });
  const m = openMemory(":memory:", { project: "alpha", writable: true });
  t.after(() => m.close());
  m.ingest([{ id: "v1", source: "log", event_time: "2026-04-01", layer: "semantic",
    kind: "card", text: "Schema verification", embedding: { model: "demo", values: [1, 0] } }]);
  assert.equal(m.vectors.preload("demo"), 1);
  assert.equal(plans.length, 2);
  for (const plan of plans) {
    assert.match(plan, /SEARCH i USING COVERING INDEX .+ \(id=\?\)/);
    assert.doesNotMatch(plan, /TEMP B-TREE/);
  }
  assert.match(plans[0], /SEARCH v USING COVERING INDEX/);
});

test("older v4 stores can load a scoped vector index without rebuilding the file", async t => {
  const { mkdtempSync, rmSync } = await import("node:fs");
  const { join } = await import("node:path");
  const { tmpdir } = await import("node:os");
  const dir = mkdtempSync(join(tmpdir(), "sb-old-index-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "memory.sqlite");
  const m = openMemory(path, { project: "all", writable: true });
  try {
    m.ingest(["shared", "alpha", "gamma"].map(project => ({
      id: project, project, source: "log", event_time: "2026-04-01",
      layer: "semantic", kind: "card", text: "Scope " + project })));
    m.db.exec("DROP INDEX IF EXISTS sb_dimensions; DROP INDEX IF EXISTS sb_scope;" +
      " CREATE INDEX sb_scope ON sb_items(project,available_at,valid_from,layer,valid_until,id)");
  } finally { m.close(); }
  const reader = openMemory(path, { project: "alpha" });
  try {
    assert.equal(reader.vectors.preload(), 2);
    assert.equal(reader.stats({ as_of: "2026-05-01" }).total, 2);
    assert.equal(reader.db.prepare("SELECT COUNT(*) AS n FROM pragma_index_info('sb_dimensions')").get().n, 0);
  } finally { reader.close(); }
});
