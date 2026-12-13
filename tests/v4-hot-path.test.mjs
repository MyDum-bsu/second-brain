import "./project-fixtures.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { openMemory } from "../src/memory/store.mjs";
import { ask } from "../src/memory/retrieve.mjs";

const record = (id, changes = {}) => ({ id, layer: "semantic", kind: "card", source: "manual",
  text: "Magenta lens", event_time: "2026-01-01", ...changes });
const opts = { as_of: "2026-04-01", project: "alpha" };

function db(t, file = ":memory:", project = "all") {
  const memory = openMemory(file, { project, writable: true });
  t.after(() => memory.close());
  return memory;
}

test("batch candidates match individual cards, clocks, entities and scopes, with no per-record SQL calls", async t => {
  const m = db(t);
  const claim = { claim_key: "lens.width", authority: "primary" };
  m.ingest([
    record("a", { ...claim, value: "1" }),
    record("b", { ...claim, value: "2", event_time: "2026-02-02", available_at: "2026-03-03",
      entities: [{ type: "tool", name: "Lens" }, { type: "course", name: "Optics" }] }),
    record("c", { project: "alpha" }),
    record("d", { project: "gamma" }),
    record("e", { valid_until: opts.as_of }),
    record("f", { event_time: "2026-05-01" }),
    ...Array.from({ length: 80 }, (_, i) => record("card" + i, { text: "Jade telephoto" })),
  ]);
  const ids = ["absent", "a", "b", "b", "c", "d", "e", "f"];
  for (const clock of [opts, { ...opts, known_at: "2026-02-15" }, { ...opts, as_of: "2026-01-10" }]) {
    const view = m.view(clock);
    const batch = view.activeById(ids);
    for (const id of ids) {
      const one = view.cite(id);
      assert.deepEqual(batch.get(id), one?.status === "active" ? one : undefined);
    }
    assert.ok(!batch.has("d") && !batch.has("f"));
  }
  assert.throws(() => m.view(opts).activeById(["peer_hidden"]), /SCOPE/);
  const view = m.view.bind(m);
  let singles = 0;
  m.view = options => {
    const v = view(options);
    return { ...v, cite(id) { singles++; return v.cite(id); } };
  };
  const result = await ask(m, "Jade telephoto", { ...opts, limit: 20 });
  assert.equal(result.hits.length, 20);
  assert.equal(singles, 0);
});

test("a crowded FTS prefix from the wrong project cannot consume the eligible top k", async t => {
  const m = db(t);
  m.ingest([...Array.from({ length: 140 }, (_, i) => record("crowd" + i, {
    project: i % 2 ? "gamma" : "shared", available_at: i % 2 ? "2026-01-01" : "2026-05-01",
    title: "Magenta lens",
  })), ...Array.from({ length: 40 }, (_, i) => record("public" + i))]);
  const view = m.view(opts);
  const ranked = view.lexical('"magenta" OR "lens"', 20);
  assert.deepEqual(ranked.map(row => row.id), Array.from({ length: 20 }, (_, i) => "public" + i));
  const r = await ask(m, "Magenta lens", { ...opts, limit: 20 });
  assert.equal(r.hits.length, 20);
  assert.ok(r.hits.every(hit => hit.id.startsWith("public")));
  assert.equal(r.hits[0].fts_rank, 1);
  assert.ok(r.hits.every(hit => hit.fts_rank != null));
});

test("MCP can preload the selected index locally and detects a missing embedding space before accepting queries", t => {
  const dir = mkdtempSync(join(tmpdir(), "sb-warm-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, "memory.sqlite");
  const embedding = { model: "test-projection", values: [1, 0, 0] };
  const memory = db(t, file, "alpha");
  memory.ingest([record("first", { embedding })]);
  assert.equal(memory.vectors.preload(), 1);
  assert.equal(memory.vectors.preload(embedding.model), 1);
  assert.throws(() => memory.vectors.preload("unavailable"), /UNKNOWN_VECTOR_MODEL/);
  memory.ingest([record("second", { embedding })]);
  assert.equal(memory.vectors.preload(embedding.model), 2);
  function run(model) {
    return spawnSync(process.execPath, ["bin/sb-mcp.mjs", "--db", file, "--project", "alpha", "--preload",
      ...(model ? ["--embed"] : [])], { timeout: 25_000, encoding: "utf8",
      input: JSON.stringify({ jsonrpc: "2.0", method: "ping", id: 1 }) + "\n",
      env: { HOME: dir, TMPDIR: dir, SB_PROJECTS: "alpha", SB_EMBED_MODEL: model, SB_EMBED_URL: "https://example.invalid/v1/embeddings" } });
  }
  for (const model of [undefined, embedding.model]) {
    const r = run(model);
    assert.equal(r.status, 0, r.stderr);
    assert.deepEqual(JSON.parse(r.stdout), { jsonrpc: "2.0", result: {}, id: 1 });
  }
  const fail = run("unavailable");
  assert.equal(fail.status, 1);
  assert.match(fail.stderr, /UNKNOWN_VECTOR_MODEL/);
  assert.equal(fail.stdout, "");
});

test("hybrid search schedules BM25 during a packed scan and falls back to a single query on a serial scan", async t => {
  const m = db(t);
  m.ingest([record("a")]);
  const original = m.view.bind(m);
  const originalScan = m.vectors.scan;
  const events = [];
  m.view = opt => {
    const view = original(opt);
    return { ...view, lexical(...args) { events.push("lexical"); return view.lexical(...args); } };
  };
  m.vectors.scan = (query, clock, vector, size, duringScan) => {
    events.push("vector-start");
    duringScan();
    events.push("vector-end");
    return originalScan(query, clock, vector, size);
  };
  const parallel = await ask(m, "Magenta lens", opts);
  assert.deepEqual(events, ["vector-start", "lexical", "vector-end"]);
  m.vectors.scan = originalScan;
  events.length = 0;
  const serial = await ask(m, "Magenta lens", opts);
  assert.deepEqual(events, ["lexical"]);
  assert.deepEqual(parallel, serial);
});
