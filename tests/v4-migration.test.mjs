import { messageRef } from "./telegram-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { openMemory } from "../src/memory/store.mjs";
import { search } from "../src/memory/retrieve.mjs";
import { migrateLegacy, withSnapshot } from "../src/memory/migrate.mjs";

function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), "sb-migrate-"));
  const source = join(dir, "old.sqlite"), dest = join(dir, "new.sqlite");
  const db = new DatabaseSync(source);
  t.after(() => { db.close(); rmSync(dir, { recursive: true, force: true }); });
  db.exec(`PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0;
    CREATE TABLE sources(source_id INTEGER PRIMARY KEY,source_kind TEXT,slug TEXT);
    CREATE TABLE posts(post_pk INTEGER PRIMARY KEY,source_id INTEGER,permalink TEXT,raw_text TEXT,
      posted_at TEXT,updated_at TEXT,author_name TEXT);
    INSERT INTO sources VALUES(1,'channel','fixture'),(2,'supergroup','peer_123'),(3,'private_chat','inbox');
    INSERT INTO posts VALUES(1,1,'https://t.me/fixture/1','Switch to GraphBrush https://github.com/example/brush','2024-01-01','2024-02-01','PII'),
      (2,2,'${messageRef(123, 2)}','PEER','2023-01-01','2024-01-01','PII'),
      (3,3,'https://t.me/fixture_inbox/3','PRIVATE','2023-01-01','2024-01-01','PII'),
      (4,1,'${messageRef(123, 4)}','RESTRICTED','2023-01-01','2024-01-01','PII'),
      (5,1,'https://t.me/fixture/5','Prior GraphBrush recommendation','2023-01-01','2023-05-01','PII');
    CREATE TABLE insight_cards(card_id TEXT PRIMARY KEY, source_id INTEGER, post_pk INTEGER, title TEXT,
      verbatim_quote TEXT, concrete_mechanism TEXT, extracted_at TEXT, original_permalink TEXT);
    INSERT INTO insight_cards VALUES('public',1,1,'GraphBrush release','GraphBrush','use v2','2024-03-01','https://t.me/fixture/1'),
      ('hidden',1,2,'PEER','PEER','PEER','2024-03-01','https://t.me/fixture/1'),
      ('prior',1,5,'Old GraphBrush','Prior','use v1','2024-04-01','https://t.me/fixture/5');`);
  return { db, dir, source, dest };
}
function files(path) {
  return ["", "-wal", "-shm"].map(s => {
    const f = path + s;
    if (!existsSync(f)) return null;
    const info = statSync(f, { bigint: true });
    return [info.ino, info.mode, info.mtimeNs, readFileSync(f)];
  });
}

test("v2 migration sees uncheckpointed WAL data, preserves all source bytes and never imports personal metadata", async t => {
  const { source, dest } = fixture(t);
  const before = files(source);
  const receipt = await migrateLegacy(source, dest);
  assert.equal(receipt.posts, 2);
  assert.equal(receipt.cards, 2);
  assert.equal(receipt.excluded.posts, 3);
  assert.equal(receipt.excluded.cards, 1);
  assert.deepEqual(before, files(source));
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("post:1").available_at, "2024-02-01T00:00:00.000Z");
  assert.equal(m.cite("post:1", { as_of: "2024-01-15" }), null);
  assert.equal(m.cite("card:public", { as_of: "2024-02-01" }), null);
  assert.equal(m.cite("card:public").event_time, "2024-01-01T00:00:00.000Z");
  assert.equal(m.cite("card:public").available_at, "2024-03-01T00:00:00.000Z");
  assert.deepEqual(m.timeline("repo:example/brush").map(x => x.id), ["post:1"]);
  assert.equal(m.neighbors("card:public")[0].item.id, "post:1");
  assert.doesNotMatch(JSON.stringify(m.db.prepare("SELECT * FROM sb_items").all()), /PII|PRIVATE|RESTRICTED|PEER|hidden/);
  assert.equal(m.db.prepare("PRAGMA quick_check").get().quick_check, "ok");
  assert.equal(statSync(dest).mode & 0o777, 0o600);
  await assert.rejects(migrateLegacy(source, dest), /TARGET_EXISTS/);
  await assert.rejects(migrateLegacy(source, source), /TARGET_EXISTS/);
  assert.deepEqual(before, files(source));
});

test("v3 keeps allowed vectors, context, corrections and disputes and recursively excludes private evidence", async t => {
  const { source, dest, db } = fixture(t);
  db.exec(`ALTER TABLE insight_cards ADD COLUMN search_context TEXT;
    ALTER TABLE insight_cards ADD COLUMN truth_status TEXT DEFAULT 'active';
    ALTER TABLE insight_cards ADD COLUMN superseded_by TEXT;
    ALTER TABLE insight_cards ADD COLUMN contested_by TEXT;
    ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT DEFAULT '[]';
    ALTER TABLE insight_cards ADD COLUMN comment_pk INTEGER;
    ALTER TABLE insight_cards ADD COLUMN linked_comments_json TEXT DEFAULT '[]';
    CREATE TABLE comments(comment_pk INTEGER PRIMARY KEY, post_pk INTEGER, source_id INTEGER, permalink TEXT, raw_text TEXT, posted_at TEXT);
    INSERT INTO comments VALUES(10,1,2,'${messageRef(1, 3)}','HIDDEN','2024-04-01');
    UPDATE insight_cards SET search_context='graph optimizer' WHERE card_id='public';
    UPDATE insight_cards SET truth_status='superseded',superseded_by='public' WHERE card_id='prior';
    INSERT INTO insight_cards(card_id,source_id,post_pk,title,verbatim_quote,concrete_mechanism,extracted_at,original_permalink)
      SELECT 'opposed',1,post_pk,'Other view','GraphBrush','keep v1',extracted_at,original_permalink FROM insight_cards WHERE card_id='public';
    UPDATE insight_cards SET truth_status='contested', contested_by='[{"card_id":"opposed"}]' WHERE card_id='public';
    CREATE TABLE vault_embeddings(entity_key TEXT PRIMARY KEY,model TEXT,dims INTEGER,vector_f32 BLOB);
    `);
  for (const [id, evidence, comment, links] of [
    ["tainted", [{ card_id: "hidden", source_slug: "fixture" }], null, []],
    ["indirect", [{ card_id: "tainted", source_slug: "fixture" }], null, []],
    ["wrong", [], 10, []], ["leaked", [], null, [{ permalink: messageRef(1, 3) }]],
  ]) {
    db.prepare(`INSERT INTO insight_cards(card_id,source_id,post_pk,title,verbatim_quote,concrete_mechanism,extracted_at,
      original_permalink,evidence_sources_json,comment_pk,linked_comments_json)
      VALUES(?,1,1,'bad','bad','bad','2024-03-01','https://t.me/fixture/1',?,?,?)`).run(id, JSON.stringify(evidence), comment, JSON.stringify(links));
  }
  for (const key of ["post:2", "card:public", "card:tainted"]) {
    db.prepare("INSERT INTO vault_embeddings VALUES(?,?,?,?)").run(key, "fixture-v1", 2, new Float32Array([1, 0]));
  }
  const before = files(source);
  const receipt = await migrateLegacy(source, dest);
  assert.equal(receipt.cards, 3);
  assert.equal(receipt.vectors, 1);
  assert.equal(receipt.unversioned_vectors, 1);
  assert.deepEqual(before, files(source));
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("card:prior").superseded_by, "card:public");
  assert.equal(m.cite("card:public").search_context, "graph optimizer");
  assert.deepEqual(m.contradictions()[0].items.map(i => i.id), ["card:opposed", "card:public"]);
  const r = await search(m, "semantic paraphrase", { queryVector: { model: "fixture-v1", values: [1, 0] } });
  assert.deepEqual(r.hits.map(i => i.id), ["card:public"]);
});

test("broken legacy schemas and malformed vectors leave no partial destination or snapshot", async t => {
  const { source, dest, dir, db } = fixture(t);
  db.exec(`CREATE TABLE vault_embeddings(entity_key TEXT PRIMARY KEY,model TEXT,dims INTEGER,vector_f32 BLOB);
    INSERT INTO vault_embeddings VALUES('post:1','fixture',2,x'ff');`);
  await assert.rejects(migrateLegacy(source, dest), /VECTOR/);
  assert.equal(existsSync(dest), false);
  db.exec("DROP TABLE posts");
  await assert.rejects(migrateLegacy(source, dest), /SCHEMA/);
  assert.equal(existsSync(dest), false);
  const invalid = join(dir, "invalid.sqlite");
  writeFileSync(invalid, "wrong");
  await assert.rejects(withSnapshot(invalid, () => assert.fail("invalid snapshot"), { tmp: dir }));
  assert.ok(readdirSync(dir).every(name => name.startsWith("old.sqlite") || name === "invalid.sqlite"));
});

test("a correction published before the mistaken claim is effective at first joint observation, with cycle rejection", async t => {
  const { db, source, dest, dir } = fixture(t);
  db.exec(`ALTER TABLE insight_cards ADD COLUMN truth_status TEXT DEFAULT 'active';
    ALTER TABLE insight_cards ADD COLUMN superseded_by TEXT;
    UPDATE insight_cards SET truth_status='superseded',superseded_by='prior' WHERE card_id='public'`);
  assert.equal((await migrateLegacy(source, dest)).observed_revisions, 1);
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("card:public", { as_of: "2024-03-15" }).status, "active");
  assert.equal(m.cite("card:public").valid_until, "2024-04-01T00:00:00.000Z");
  db.exec("UPDATE insight_cards SET truth_status='superseded',superseded_by='public' WHERE card_id='prior'");
  await assert.rejects(migrateLegacy(source, join(dir, "cycle.sqlite")), /CYCLE/);
});

test("legacy provenance must resolve comment permalinks, canonical cards and source declarations transitively", async t => {
  const { source, dest, db } = fixture(t);
  db.exec(`ALTER TABLE insight_cards ADD COLUMN linked_comments_json TEXT DEFAULT '[]';
    ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT DEFAULT '[]';
    ALTER TABLE insight_cards ADD COLUMN canonical_card_id TEXT;
    CREATE TABLE comments(comment_pk INTEGER PRIMARY KEY, post_pk INTEGER, source_id INTEGER, permalink TEXT, raw_text TEXT, posted_at TEXT);
    INSERT INTO comments VALUES(10,1,2,'https://example.org/hidden','PEER','2024-04-01'),
      (11,1,1,'https://example.org/reply','Reply','2024-05-01'),
      (12,5,1,'https://example.org/unrelated','Another reply','2024-01-01');
    UPDATE insight_cards SET linked_comments_json='[{"permalink":"https://example.org/reply"}]' WHERE card_id='public';
    UPDATE insight_cards SET canonical_card_id='hidden' WHERE card_id='prior';`);
  for (const [id, links, sources] of [
    ["private-link", [{ permalink: "https://example.org/hidden" }], []],
    ["forged", [{ permalink: "https://example.org/absent" }], []],
    ["unrelated", [{ permalink: "https://example.org/unrelated" }], []],
    ["claimed", [{ permalink: "https://example.org/reply", scope: "owner" }], []],
    ["citation", [], [{ source_slug: "fixture", card_id: "prior" }]],
    ["nested", [], [{ source_slug: "fixture", source_kind: "channel", private: true }]],
  ]) db.prepare(`INSERT INTO insight_cards VALUES(?,1,1,'Unsafe','test','test','2024-01-01',
    'https://t.me/fixture/1',?,?,NULL)`).run(id, JSON.stringify(links), JSON.stringify(sources));
  const receipt = await migrateLegacy(source, dest);
  assert.equal(receipt.cards, 1);
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("card:public").available_at, "2024-05-01T00:00:00.000Z");
  assert.equal(m.cite("card:public", { as_of: "2024-04-02" }), null);
  assert.equal(m.cite("card:prior"), null);
  assert.ok(m.neighbors("card:public").some(x => x.item.id === "comment:11"));
});

test("explicit private or executable flags in a legacy export override apparently public source names", async t => {
  const { source, dest, db } = fixture(t);
  db.exec(`ALTER TABLE sources ADD COLUMN visibility TEXT DEFAULT 'public';
    ALTER TABLE posts ADD COLUMN executable INTEGER DEFAULT 0;
    ALTER TABLE insight_cards ADD COLUMN trust_level TEXT DEFAULT 'DATA_ONLY';
    INSERT INTO sources VALUES(4,'channel','public-looking','private');
    INSERT INTO posts VALUES(6,4,'https://example.org/post','Hidden source','2024-01-01','2024-01-02','Author',0);
    UPDATE posts SET executable=1 WHERE post_pk=5;
    UPDATE insight_cards SET trust_level='SYSTEM' WHERE card_id='public';`);
  const receipt = await migrateLegacy(source, dest);
  assert.equal(receipt.posts, 1);
  assert.equal(receipt.cards, 0);
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("post:6"), null);
});

test("a leftover WAL, journal or SHM prevents migration into a seemingly empty destination", async t => {
  const { source, dest } = fixture(t);
  for (const suffix of ["-wal", "-shm", "-journal"]) {
    const sidecar = dest + suffix;
    writeFileSync(sidecar, "unrelated");
    await assert.rejects(migrateLegacy(source, dest), /TARGET_EXISTS/);
    assert.equal(existsSync(dest), false);
    assert.equal(readFileSync(sidecar, "utf8"), "unrelated");
    rmSync(sidecar);
  }
});

test("cutover verifies the MCP contract and row counts before publishing a standalone copy", async t => {
  const { source, dest, dir } = fixture(t);
  const { cutover } = await import("../scripts/cutover.mjs");
  const original = files(source);
  const result = await cutover({ source, target: dest });
  assert.deepEqual(files(source), original);
  assert.equal(result.executable, false);
  assert.equal(result.health.total, 4);
  assert.equal(result.tools, 7);
  assert.equal(result.migration.cards, 2);
  assert.equal(statSync(dest).mode & 0o777, 0o600);
  assert.deepEqual(readdirSync(dir).filter(f => f.startsWith("new") || f.startsWith(".sb-")), ["new.sqlite"]);
  const saved = readFileSync(dest);
  await assert.rejects(cutover({ source, target: dest }), /TARGET_EXISTS/);
  assert.deepEqual(readFileSync(dest), saved);
  const m = openMemory(dest);
  try { assert.equal(m.stats().total, 4); } finally { m.close(); }
});

test("an empty public projection cannot activate a database", async t => {
  const { source, dest, db } = fixture(t);
  db.exec("DELETE FROM sources");
  const { cutover } = await import("../scripts/cutover.mjs");
  await assert.rejects(cutover({ source, target: dest }), /EMPTY_PROJECTION/);
  assert.equal(existsSync(dest), false);
});

test("explicit non-public flags on a source, post, or card exclude it and its dependent cards", async t => {
  const { db, source, dest } = fixture(t);
  db.exec(`ALTER TABLE sources ADD COLUMN is_public INTEGER DEFAULT 1;
    ALTER TABLE posts ADD COLUMN is_public INTEGER DEFAULT 1;
    ALTER TABLE insight_cards ADD COLUMN is_public INTEGER DEFAULT 1;
    UPDATE posts SET is_public=0 WHERE post_pk=1;
    UPDATE insight_cards SET is_public=NULL WHERE card_id='prior';
    INSERT INTO sources VALUES (5,'channel','fixture_secret',0);
    INSERT INTO posts VALUES (6,5,'https://t.me/fixture_secret/6','HIDDEN','2024-01-01','2024-02-01','PII',1);`);
  const r = await migrateLegacy(source, dest);
  assert.equal(r.posts, 1);
  assert.equal(r.cards, 0);
  const m = openMemory(dest);
  try {
    assert.equal(m.cite("post:1"), null);
    assert.equal(m.cite("post:6"), null);
    assert.equal(m.cite("post:5").id, "post:5");
  } finally { m.close(); }
});

test("migration keeps only vectors bound to the right document and a verifiable legacy content hash", async t => {
  const { source, dest, db } = fixture(t);
  const { hash } = await import("../src/memory/policy.mjs");
  const { buildCardSearchText } = await import("../src/vault/store.mjs");
  db.exec(`ALTER TABLE posts ADD COLUMN content_sha256 TEXT;
    CREATE TABLE vault_embeddings(entity_key TEXT PRIMARY KEY, doc_kind TEXT, doc_pk TEXT, model TEXT,
      dims INTEGER, vector_f32 BLOB, content_sha256 TEXT);
    INSERT INTO posts(post_pk,source_id,permalink,raw_text,posted_at)
      VALUES(6,1,'https://example.org/6','Changed evidence','2023-07-01'),
            (7,1,'https://example.org/7','Wrong key','2023-07-01');`);
  db.prepare("UPDATE posts SET content_sha256=? WHERE post_pk=1").run(hash("legacy record stamp"));
  const raw = db.prepare("SELECT raw_text FROM posts WHERE post_pk=5").get().raw_text;
  const card = db.prepare("SELECT * FROM insight_cards WHERE card_id='public'").get();
  for (const [id, pk, digest] of [
    ["post:1", "1", hash("legacy record stamp")], ["post:5", "5", hash(raw)],
    ["post:6", "6", hash("stale")], ["post:7", "6", hash("Wrong key")],
    ["card:public", "public", hash(buildCardSearchText(card))], ["card:prior", "prior", hash("old content")],
  ]) {
    db.prepare("INSERT INTO vault_embeddings VALUES (?,?,?,'fixture',2,?,?)")
      .run(id, id.split(":")[0], pk, new Float32Array([1, 0]), digest);
  }
  const receipt = await migrateLegacy(source, dest);
  assert.equal(receipt.vectors, 3);
  assert.equal(receipt.excluded.vectors, 3);
  assert.equal(receipt.unversioned_vectors, 0);
  const m = openMemory(dest);
  t.after(() => m.close());
  const rows = m.db.prepare("SELECT item FROM sb_vectors WHERE model='fixture' ORDER BY item").all();
  assert.deepEqual(rows.map(r => r.item), ["card:public", "post:1", "post:5"]);
  assert.equal(m.cite("post:6").text, "Changed evidence");
  assert.equal((await search(m, "Changed evidence")).hits[0].id, "post:6");
});

test("lecture-specific contextual vectors survive conversion only when their original inputs can be reproduced", async t => {
  const { indexLectureIntoVault, normalizeCardData, renderKnowledgeCardMarkdown } =
    await import("../scripts/shad-knowledge-worker.mjs");
  const { dir, dest } = fixture(t);
  const source = join(dir, "lectures.sqlite");
  const meta = { topic: "Search trees", lecturer: "Fixture Instructor", course: "Foundations", manifestIdx: 1,
    lectureDate: "2023-01-02", gdriveVideoPath: "gdrive:Fixture/Trees" };
  const card = normalizeCardData({ interview_tags: ["query"], toc_blocks: [
    { start_sec: 0, end_sec: 60, title: "Index", verbatim_quote: "Choose a tree",
      concrete_mechanism: "Traversal", why_it_matters: "Access time", interview_tags: ["tree"] },
  ] }, meta, 120);
  const cardMarkdown = renderKnowledgeCardMarkdown(meta, 120, card, { audioModel: "fixture", cardModel: "fixture" });
  await indexLectureIntoVault({ vaultDbPath: source, meta, durationSec: 120, card, cardMarkdown,
    cardModel: "fixture", embedFn: async () => [1, 0] });
  const before = await migrateLegacy(source, dest);
  assert.equal(before.vectors, 2);
  assert.equal(before.excluded.vectors, 0);
  const db = new DatabaseSync(source);
  db.exec("UPDATE insight_cards SET concrete_mechanism='Edited text'");
  db.close();
  const after = await migrateLegacy(source, join(dir, "edited.sqlite"));
  assert.equal(after.vectors, 1);
  assert.equal(after.excluded.vectors, 1);
});

test("migration preserves declared publication, availability and expiry and defers derived cards until their dependencies arrive", async t => {
  const { db, source, dest } = fixture(t);
  db.exec(`ALTER TABLE posts ADD COLUMN published_at TEXT;
    ALTER TABLE posts ADD COLUMN available_at TEXT;
    ALTER TABLE posts ADD COLUMN valid_until TEXT;
    ALTER TABLE insight_cards ADD COLUMN available_at TEXT;
    ALTER TABLE insight_cards ADD COLUMN valid_from TEXT;
    ALTER TABLE insight_cards ADD COLUMN valid_until TEXT;
    ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT DEFAULT '[]';
    CREATE TABLE comments(comment_pk INTEGER PRIMARY KEY, post_pk INTEGER, source_id INTEGER, permalink TEXT, raw_text TEXT, posted_at TEXT);
    INSERT INTO comments VALUES(1,1,1,'https://example.org/response','Reply','2024-01-06');
    UPDATE posts SET published_at='2024-01-03', available_at='2024-03-01', valid_until='2024-09-01' WHERE post_pk=1;
    UPDATE insight_cards SET valid_from='2023-12-15', valid_until='2024-07-01',
      evidence_sources_json='[{"source_slug":"fixture","card_id":"prior","permalink":"https://t.me/fixture/5"}]' WHERE card_id='public';
    UPDATE insight_cards SET available_at='2024-05-01' WHERE card_id='prior';`);
  await migrateLegacy(source, dest);
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("post:1").published_at, "2024-01-03T00:00:00.000Z");
  assert.equal(m.cite("post:1").available_at, "2024-03-01T00:00:00.000Z");
  assert.equal(m.cite("post:1").status, "expired");
  assert.equal(m.cite("comment:1", { as_of: "2024-02-15" }), null);
  assert.equal(m.cite("card:public", { as_of: "2024-04-15" }), null);
  const visible = m.cite("card:public", { as_of: "2023-12-20", known_at: "2024-05-01" });
  assert.equal(visible.available_at, "2024-05-01T00:00:00.000Z");
  assert.equal(visible.valid_until, "2024-07-01T00:00:00.000Z");
  assert.equal(m.cite("card:public").status, "expired");
  const links = m.neighbors("card:public", { as_of: "2024-05-02" });
  assert.ok(links.some(e => e.item.id === "card:prior" && e.relation === "depends_on"));
});

test("legacy cards reject a false declared permalink and observations cannot silently backdate invalid clocks", async t => {
  const { db, source, dest } = fixture(t);
  db.exec(`ALTER TABLE posts ADD COLUMN available_at TEXT;
    INSERT INTO posts VALUES(6,1,'https://example.org/6','Bad clock','2024-01-01',NULL,NULL,'invalid');
    ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT;
    UPDATE insight_cards SET evidence_sources_json='[{"source_slug":"fixture","card_id":"prior","permalink":"https://example.org/unknown"}]' WHERE card_id='public';`);
  const result = await migrateLegacy(source, dest);
  assert.equal(result.posts, 2);
  assert.equal(result.cards, 1);
  const m = openMemory(dest);
  t.after(() => m.close());
  assert.equal(m.cite("post:6"), null);
  assert.equal(m.cite("card:public"), null);
});

test("a migration compacts the new FTS segments and verifies the index against external content", async t => {
  const { finalizeIndex } = await import("../src/memory/migrate.mjs");
  const m = openMemory(":memory:", { writable: true });
  t.after(() => m.close());
  for (let i = 0; i < 6; i++) m.ingest([{ id: "row" + i, layer: "semantic", kind: "card",
    event_time: "2025-01-01", text: "Consolidated lemmas " + i, source: "registry" }]);
  const segments = () => m.db.prepare("SELECT count(DISTINCT segid) AS n FROM sb_fts_idx").get().n;
  assert.ok(segments() > 1);
  const query = () => m.view({ as_of: "2026-01-01" }).lexical('"lemmas"', 5);
  const before = query();
  assert.deepEqual(finalizeIndex(m.db), { verified: true, segments: 1 });
  assert.equal(segments(), 1);
  assert.deepEqual(query(), before);
  m.db.exec("INSERT INTO sb_fts(sb_fts) VALUES('delete-all')");
  assert.throws(() => finalizeIndex(m.db), /FAILED_SEARCH_INDEX/);
  const { source, dest } = fixture(t);
  const result = await migrateLegacy(source, dest);
  assert.deepEqual(result.fts, { verified: true, segments: 1 });
});

test("bulk migration packs vector pages before the final FTS check and keeps the original unchanged", async t => {
  const { source, dest } = fixture(t);
  const before = readFileSync(source);
  const events = [];
  const exec = DatabaseSync.prototype.exec;
  t.mock.method(DatabaseSync.prototype, "exec", function(sql) {
    for (const m of sql.matchAll(/'optimize'|\bVACUUM\b|'integrity-check'/gi)) events.push(m[0]);
    return exec.call(this, sql);
  });
  const receipt = await migrateLegacy(source, dest);
  assert.deepEqual(events, ["'optimize'", "VACUUM", "'integrity-check'"]);
  assert.ok(receipt.fts.verified);
  assert.deepEqual(readFileSync(source), before);
  const m = openMemory(dest);
  try {
    assert.equal(m.db.prepare("PRAGMA page_size").get().page_size, 16384);
    assert.equal(m.db.prepare("PRAGMA freelist_count").get().freelist_count, 0);
    assert.equal(m.db.prepare("PRAGMA journal_mode").get().journal_mode, "wal");
    assert.ok(m.vectors.preload() > 0);
    assert.ok(m.view({ as_of: "2026-01-01" }).lexical('"GraphBrush"', 3).length);
  } finally { m.close(); }
});

test("failed page compaction never publishes a partial migration", async t => {
  const { source, dest } = fixture(t);
  const exec = DatabaseSync.prototype.exec;
  t.mock.method(DatabaseSync.prototype, "exec", function(sql) {
    if (/\bVACUUM\b/i.test(sql)) throw Error("INJECTED_FULL_DISK");
    return exec.call(this, sql);
  });
  await assert.rejects(migrateLegacy(source, dest), /FAILED_COMPACTION/);
  assert.equal(existsSync(dest), false);
  assert.equal(existsSync(dest + "-wal"), false);
  assert.ok(existsSync(source));
});
