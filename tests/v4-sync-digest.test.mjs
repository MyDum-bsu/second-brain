import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createTools } from "../src/agent/tools.mjs";
import { migrateLegacy } from "../src/memory/migrate.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { openVault } from "../src/vault/store.mjs";

test("a running agent sees synced vault edits and late arrivals in both vector search and a daily digest", async t => {
  const dir = mkdtempSync(join(tmpdir(), "sb-sync-digest-"));
  const source = join(dir, "vault.sqlite"), target = join(dir, "memory.sqlite");
  const vault = openVault(source);
  let memory;
  t.after(() => { memory?.close(); vault.close(); rmSync(dir, { recursive: true, force: true }); });
  const slug = "fixture_chat", model = "fixture-space";
  const { source_id } = vault.upsertSource({ slug, source_kind: "supergroup" });
  function post(msg_id, raw_text, values, updated) {
    const row = vault.upsertPost({ source_id, msg_id, raw_text, permalink: "https://example.org/" + msg_id,
      posted_at: "2025-05-01T" + msg_id + ":00:00Z" }, slug);
    vault.upsertEmbedding({ entity_key: "post:" + row.post_pk, doc_pk: row.post_pk, doc_kind: "post", model,
      values, content_sha256: row.content_sha256 });
    // Pin the legacy writer's wall clock, including two same-second changes.
    vault.db.prepare("UPDATE posts SET updated_at=? WHERE post_pk=?").run(updated, row.post_pk);
    vault.db.prepare("UPDATE vault_embeddings SET updated_at=? WHERE doc_pk=?").run(updated, String(row.post_pk));
  }
  post(12, "Original entry", [1, 0], "2025-05-01T13:00:00Z");
  await migrateLegacy(source, target);
  memory = openMemory(target);
  assert.equal(memory.vectors.preload(model), 1);
  const tools = createTools(memory, { embed: async () => ({ queryVector: { model, values: [1, 0] }, cost_usd: 0 }) });
  const semantic = () => tools.call("sb_search", { query: "orthogonal", as_of: "2025-05-03" });
  const lexical = term => memory.view({ as_of: "2025-05-03" }).lexical(term, 5).map(r => r.id);
  assert.deepEqual((await semantic()).hits.map(h => h.text), ["Original entry"]);
  assert.deepEqual(lexical("original"), ["post:1"]);

  post(12, "Revised entry today", [0, 1], "2025-05-02T09:00:00Z");
  post(10, "Late arrival", [1, 0], "2025-05-02T09:00:00Z");
  const sync = spawnSync(process.execPath, ["scripts/sync-legacy-to-v4.mjs", "--source", source, "--target", target],
    { encoding: "utf8", timeout: 30_000, env: { HOME: dir, TMPDIR: dir } });
  assert.ifError(sync.error);
  assert.equal(sync.status, 0, sync.stderr);
  assert.deepEqual((await semantic()).hits.map(h => h.text), ["Late arrival"]);

  const digest = { query: "*", source: slug, since: "2025-05-01", until: "2025-05-02", as_of: "2025-05-03", limit: 1 };
  const first = await tools.call("sb_search", digest);
  assert.equal(first.next_offset, 1);
  const last = await tools.call("sb_search", { ...digest, offset: first.next_offset });
  assert.equal(last.next_offset, null);
  assert.deepEqual([...first.hits, ...last.hits].map(h => h.text), ["Late arrival", "Revised entry today"]);
  assert.deepEqual(lexical("original"), []);
  assert.deepEqual(lexical("revised"), [last.hits[0].id]);

  // A retrospective correction must never expose two active heads for one post.
  const historical = { ...digest, since: "2025-05-01T12:00Z", as_of: "2025-05-01T14:00Z", limit: 5 };
  const then = await tools.call("sb_search", historical);
  const later = await tools.call("sb_search", { ...historical, known_at: "2025-05-03" });
  assert.deepEqual(then.hits.map(h => h.text), ["Original entry"]);
  assert.deepEqual(later.hits.map(h => h.text), ["Revised entry today"]);
});
