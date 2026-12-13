import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, readFileSync, rmSync, existsSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { migrateLegacy } from "../src/memory/migrate.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { syncLegacy } from "../scripts/sync-legacy-to-v4.mjs";

async function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), "sb-sync-"));
  const source = join(dir, "old.sqlite"), target = join(dir, "memory.sqlite");
  const db = new DatabaseSync(source);
  t.after(() => { db.close(); rmSync(dir, { recursive: true, force: true }); });
  db.exec(`PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0;
    CREATE TABLE sources(source_id INTEGER PRIMARY KEY,slug TEXT,source_kind TEXT);
    INSERT INTO sources VALUES(1,'sample','channel'),(2,'secret','private_chat');
    CREATE TABLE posts(post_pk INTEGER PRIMARY KEY,source_id INTEGER,posted_at TEXT,updated_at TEXT,raw_text TEXT,permalink TEXT);
    INSERT INTO posts VALUES(1,1,'2024-02-01','2024-02-02','Original','https://example.org/1'),
      (2,2,'2024-02-01','2024-02-02','Secret','https://example.org/2');
    CREATE TABLE comments(comment_pk INTEGER PRIMARY KEY,source_id INTEGER,post_pk INTEGER,posted_at TEXT,raw_text TEXT,permalink TEXT);
    INSERT INTO comments VALUES(1,1,1,'2024-02-01','Reply','https://example.org/3');
    CREATE TABLE insight_cards(card_id TEXT PRIMARY KEY,source_id INTEGER,post_pk INTEGER,comment_pk INTEGER,
      extracted_at TEXT,verbatim_quote TEXT,original_permalink TEXT);
    INSERT INTO insight_cards VALUES('a',1,1,1,'2024-02-03','Summary','https://example.org/1');
    CREATE TABLE vault_embeddings(entity_key TEXT PRIMARY KEY,model TEXT,dims INTEGER,vector_f32 BLOB);`);
  db.prepare("INSERT INTO vault_embeddings VALUES('post:1','fixture',2,?)").run(new Float32Array([1, 0]));
  await migrateLegacy(source, target);
  const m = openMemory(target);
  t.after(() => m.close());
  const run = () => syncLegacy({ source, target });
  return { source, target, db, m, run };
}

test("sync reads WAL, skips unchanged records, private evidence and unrelated rows, catches old backfills", async t => {
  const { source, db, m, run } = await fixture(t);
  assert.equal(run().inserted, 0);
  db.exec(`INSERT INTO posts VALUES(3,1,'2020-02-01',NULL,'Backfill<script>bad</script>','https://example.org/4');
    INSERT INTO comments VALUES(2,1,2,'2024-01-01','Bad reply','https://example.org/5');
    INSERT INTO insight_cards VALUES('b',1,1,2,'2024-01-01','Bad summary','https://example.org/6');
    INSERT INTO vault_embeddings VALUES('post:2','fixture',2,x'ff');`);
  const bytes = () => [source, source + "-wal"].map(file => readFileSync(file));
  const before = bytes();
  assert.equal(run().inserted, 1);
  assert.equal(m.cite("post:3").text, "Backfill");
  assert.equal(m.cite("post:3").executable, false);
  assert.equal(m.stats().total, 4);
  const version = () => m.db.prepare("PRAGMA data_version").get().data_version;
  const stamp = version();
  assert.equal(run().inserted, 0);
  assert.equal(version(), stamp);
  assert.deepEqual(bytes(), before);
});

test("edits append versions, preserve historical citations, and remap dependent evidence even on reversion", async t => {
  const { db, m, run } = await fixture(t);
  db.exec("UPDATE posts SET updated_at='2024-03-01',raw_text='Changed' WHERE post_pk=1");
  assert.equal(run().updated, 3);
  assert.equal(m.cite("post:1", { as_of: "2024-02-15" }).status, "active");
  const revised = m.cite("post:1").superseded_by;
  assert.equal(m.cite(revised).text, "Changed");
  const nextComment = m.cite("comment:1").superseded_by;
  const nextCard = m.cite("card:a").superseded_by;
  assert.ok(m.neighbors(nextComment).some(x => x.item.id === revised));
  assert.ok(m.neighbors(nextCard).some(x => x.item.id === nextComment));
  assert.equal(run().updated, 0);
  db.exec("UPDATE posts SET updated_at='2024-02-02',raw_text='Original' WHERE post_pk=1");
  assert.equal(run().updated, 3);
  assert.equal(m.cite(m.cite(revised).superseded_by).text, "Original");
  assert.equal(run().updated, 0);
  db.exec("UPDATE insight_cards SET verbatim_quote='Edited' WHERE card_id='a'");
  assert.equal(run().updated, 1);
  assert.equal(run().updated, 0);
});

test("vector-only changes do not duplicate documents and malformed batches roll back", async t => {
  const { db, m, run } = await fixture(t);
  db.prepare("UPDATE vault_embeddings SET vector_f32=?").run(new Float32Array([0, 1]));
  assert.equal(run().vectors, 1);
  assert.equal(run().vectors, 0);
  assert.equal(m.stats().total, 3);
  const row = m.db.prepare("SELECT vector FROM sb_vectors WHERE model='fixture' AND item='post:1'").get();
  assert.deepEqual(Buffer.from(row.vector), Buffer.from(new Float32Array([0, 1]).buffer));
  db.exec(`INSERT INTO posts VALUES(4,1,'2024-03-01',NULL,'Pending','https://example.org/4');
    INSERT INTO vault_embeddings VALUES('card:a','fixture',2,x'ff');`);
  assert.throws(run, /VECTOR/);
  assert.equal(m.cite("post:4"), null);
  db.exec("DELETE FROM vault_embeddings WHERE entity_key='card:a'");
  assert.equal(run().inserted, 1);
});

test("sync requires separate, existing databases and rejects unsafe schemas", async t => {
  const { source, target, db, run } = await fixture(t);
  assert.throws(() => syncLegacy({ source, target: source }), /SAME/);
  assert.throws(() => syncLegacy({ source, target: target + ".missing" }));
  assert.equal(existsSync(target + ".missing"), false);
  assert.throws(() => syncLegacy({ source: source + ".missing", target }));
  assert.equal(existsSync(source + ".missing"), false);
  db.exec("DROP TABLE posts");
  assert.throws(run, /SCHEMA/);
});

test("editing an already superseded card keeps its corrected version retired", async t => {
  const { db, m, run } = await fixture(t);
  db.exec(`ALTER TABLE insight_cards ADD COLUMN truth_status TEXT DEFAULT 'active';
    ALTER TABLE insight_cards ADD COLUMN superseded_by TEXT;
    INSERT INTO insight_cards VALUES('b',1,1,1,'2024-03-01','Correction','https://example.org/1','active',NULL);
    UPDATE insight_cards SET truth_status='superseded',superseded_by='b' WHERE card_id='a'`);
  assert.equal(run().inserted, 1);
  assert.equal(m.cite("card:a").status, "superseded");
  db.exec("UPDATE insight_cards SET verbatim_quote='Edited' WHERE card_id='a'");
  assert.equal(run().updated, 2);
  assert.equal(m.stats().active, 3);
  const edited = m.db.prepare("SELECT item FROM sb_legacy_heads WHERE legacy_id='card:a'").get();
  assert.equal(m.cite(edited.item).status, "superseded");
  assert.equal(run().updated, 0);
});

test("sync refuses to capture a conflicting v4 identity and rolls back all pending writes", async t => {
  const { db, m, run, target } = await fixture(t);
  const writer = openMemory(target, { writable: true });
  try {
    writer.ingest([{ id: "post:9", layer: "episodic", kind: "note", event_time: "2024-01-01",
      source: "fixture", text: "Unrelated" }]);
  } finally { writer.close(); }
  db.exec(`INSERT INTO posts VALUES(8,1,'2024-01-01',NULL,'Pending','https://example.org/8'),
    (9,1,'2024-01-01',NULL,'Other','https://example.org/9')`);
  assert.throws(run, /LEGACY_ID_COLLISION/);
  assert.equal(m.cite("post:8"), null);
  assert.equal(m.cite("post:9").text, "Unrelated");
});

test("collector timestamp touches and absent embeddings do not replace unchanged observations", async t => {
  const { db, m, run } = await fixture(t);
  db.exec("UPDATE posts SET updated_at='2024-03-01'; DELETE FROM vault_embeddings");
  const initial = run();
  assert.equal(initial.updated, 0);
  assert.equal(initial.removed_vectors, 0);
  db.exec("UPDATE posts SET updated_at='2024-04-01'; DROP TABLE vault_embeddings");
  assert.equal(run().updated, 0);
  assert.equal(m.vectors.preload("fixture"), 1);
  assert.equal(m.stats().total, 3);
  db.exec("ALTER TABLE posts ADD COLUMN edited_at TEXT; UPDATE posts SET edited_at='2024-05-01'");
  assert.equal(run().updated, 3);
});

test("late card chains inherit the actual observation time of a previously corrected head", async t => {
  const { db, m, run } = await fixture(t);
  db.exec(`ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT;
    INSERT INTO insight_cards VALUES('z',1,1,1,'2024-02-03','Original','https://example.org/1',NULL)`);
  run();
  db.exec("UPDATE insight_cards SET verbatim_quote='Corrected' WHERE card_id='z'");
  run();
  db.exec(`INSERT INTO insight_cards VALUES
    ('x',1,1,1,'2024-02-04','Derived','https://example.org/1','[{"source_slug":"sample","card_id":"y"}]'),
    ('y',1,1,1,'2024-02-04','Middle','https://example.org/1','[{"source_slug":"sample","card_id":"z"}]')`);
  run();
  const actual = m.cite(m.cite("card:z").superseded_by).available_at;
  assert.equal(m.cite("card:y").available_at, actual);
  assert.equal(m.cite("card:x").available_at, actual);
});
