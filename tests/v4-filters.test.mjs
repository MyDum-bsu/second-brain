import "./project-fixtures.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createTools } from "../src/agent/tools.mjs";
import { parse } from "../src/agent/options.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { search } from "../src/memory/retrieve.mjs";

const window = { source: "atlas_chat", since: "2025-02-01", until: "2025-02-02", as_of: "2025-03-01" };
const secret = "ghp_" + "a".repeat(36);
const ids = rows => rows.map(r => r.id);
function fixture(t, file = ":memory:") {
  const memory = openMemory(file, { writable: true, project: "all" });
  t.after(() => memory.close());
  const row = (id, fields) => ({ id, layer: "episodic", kind: "post", source: window.source,
    event_time: window.since, text: "Magenta lens", entities: [{ type: "tool", name: "Lens" }],
    embedding: { model: "fixture", values: [1, 0] }, ...fields });
  memory.ingest([
    ...Array.from({ length: 125 }, (_, i) => row("crowd" + i, { source: "Atlas_chat", title: "Magenta lens" })),
    row("before", { event_time: "2025-01-31T23:59:59.999Z" }), row("after", { event_time: window.until }),
    row("outside", { project: "beta" }), row("late", { available_at: "2025-03-02" }),
    row("expired", { valid_until: "2025-02-03" }), row("other", { source: "other" }),
    row("last", { event_time: "2025-02-02T01:59:59.999+02:00", edges: [{ relation: "supports", to: "other" }] }),
    row("b", { project: "alpha" }), row("a", { text: "Magenta lens\u202e " + secret, valid_from: "2025-02-05" }),
  ]);
  return memory;
}

test("digest pages have stable event/id order, scope, redaction and history without model calls", async t => {
  const tools = createTools(fixture(t), { project: "alpha", embed: () => assert.fail(), rerank: () => assert.fail() });
  for (const [tool, key, field, rest] of [
    ["sb_search", "query", "hits", ["last"]], ["sb_timeline", "entity", "items", ["expired", "last"]],
  ]) {
    const first = await tools.call(tool, { ...window, limit: 2 });
    assert.deepEqual(ids(first[field]), ["a", "b"]);
    assert.equal(first.next_offset, 2);
    assert.equal(first[field][0].trust_level, "DATA_ONLY");
    assert.equal(first[field][0].executable, false);
    assert.doesNotMatch(JSON.stringify(first), new RegExp(secret + "|\\u202e"));
    for (const value of ["", "*"]) {
      const page = await tools.call(tool, { ...window, [key]: value, offset: first.next_offset, limit: 2 });
      assert.deepEqual(ids(page[field]), rest);
      assert.equal(page.next_offset, null);
    }
    assert.deepEqual((await tools.call(tool, { ...window, known_at: "2025-01-31" }))[field], []);
  }
});

test("explicit filters constrain FTS, dense candidates and deep graph expansion before limits", async t => {
  const memory = fixture(t);
  const opts = { ...window, project: "alpha", source: [window.source], since: "2025-02-01T01:00+01:00" };
  for (const [query, queryVector] of [["Magenta lens"], ["unrelated", { model: "fixture", values: [1, 0] }]]) {
    const result = await search(memory, query, { ...opts, mode: "deep", queryVector });
    assert.deepEqual(ids(result.hits).sort(), ["a", "b", "last"]);
    assert.doesNotMatch(JSON.stringify(result), /crowd|outside|other|before|after|expired/);
  }
  const tools = createTools(memory, { project: "alpha" });
  const source = [window.source, "other"];
  assert.deepEqual(ids((await tools.call("sb_search", { ...window, source, query: "Magenta" })).hits).sort(),
    ["a", "b", "last", "other"]);
  assert.deepEqual(ids((await tools.call("sb_timeline", { ...window, source, entity: "Lens", offset: 1 })).items),
    ["b", "expired", "other", "last"]);
  assert.deepEqual(memory.timeline("a", { source: "other" }), []);
  assert.deepEqual(memory.timeline("a", { until: window.since }), []);
  assert.deepEqual(memory.timeline("a", { since: window.until }), []);
});

test("invalid filters and unbounded wildcards are rejected before embedding", async t => {
  let calls = 0;
  const tools = createTools(fixture(t), { project: "alpha", embed: () => { calls++; } });
  for (const [tool, key] of [["sb_search", "query"], ["sb_timeline", "entity"]]) {
    for (const bad of [{ [key]: "*" }, { [key]: "", source: window.source }, { since: window.since },
      ...[[], [null], ["peer_hidden"], ["other", ""], 1, "*", "x' OR 1"].map(source => ({ [key]: "Lens", source })),
      { ...window, [key]: "Lens", since: "2025-02-30" }, { ...window, until: "2025-01-01" },
      { ...window, until: "2025-02-02T10:15" }, { ...window, offset: -1 }, { ...window, project: "beta" }]) {
      await assert.rejects(tools.call(tool, bad));
    }
  }
  await assert.rejects(tools.call("sb_ask", { query: "*" }));
  assert.equal(calls, 0);
});

test("CLI accepts repeated and comma-separated sources and paginates both tools", t => {
  const root = mkdtempSync(join(tmpdir(), "sb-filter-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const db = join(root, "memory.sqlite");
  fixture(t, db);
  for (const command of ["timeline", "search"]) {
    const result = spawnSync(process.execPath, ["bin/sb.mjs", command, "--db", db, "--source", "atlas_chat",
      "--source", "other,missing", "--since", window.since, "--until", window.until, "--as-of", window.as_of,
      "--limit", "1", "--offset", "1", "--json"], { encoding: "utf8", env: { HOME: root } });
    assert.equal(result.status, 0, result.stderr);
    const data = JSON.parse(result.stdout);
    assert.deepEqual(ids(data.items ?? data.hits), [command === "timeline" ? "expired" : "other"]);
    assert.equal(data.next_offset, 2);
  }
});

test("a digest exposes separate row and redacted text offsets with intact Unicode", async t => {
  const memory = openMemory(":memory:", { writable: true });
  t.after(() => memory.close());
  memory.ingest([{ id: "large", layer: "episodic", kind: "post", source: window.source, event_time: window.since,
    text: "x".repeat(8191) + "🚀 " + secret }]);
  const tools = createTools(memory);
  const result = await tools.call("sb_search", window);
  assert.equal(result.next_offset, null);
  const [hit] = result.hits;
  assert.equal(hit.next_offset, 8191);
  assert.equal(hit.text, "x".repeat(8191));
  const { item } = await tools.call("sb_cite", { id: hit.id, offset: hit.next_offset });
  assert.equal(item.text, "🚀 [REDACTED]");
  assert.equal(item.next_offset, null);
});

test("migration and sync source paths stay scalar and reject duplicates", () => {
  const keys = ["source", "target"];
  assert.equal(parse(["--source", "old.sqlite"], keys).values.source, "old.sqlite");
  assert.throws(() => parse(["--source", "x", "--source", "y"], keys), /DUPLICATE_OPTION/);
});
