import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { countPendingEmbeddings, shouldRunIncrementalEmbed } from "../scripts/incremental-embed-if-due.mjs";

test("incremental-embed-if-due respects >=30 post threshold and immediate card trigger", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "pi-inc-embed-"));
  const dbPath = path.join(dir, "vault.sqlite");
  try {
    const db = new DatabaseSync(dbPath);
    db.exec(`
      CREATE TABLE insight_cards (card_id TEXT PRIMARY KEY);
      CREATE TABLE posts (post_pk INTEGER PRIMARY KEY AUTOINCREMENT, raw_text TEXT, posted_at TEXT);
      CREATE TABLE vault_embeddings (entity_key TEXT PRIMARY KEY);
    `);
    const nowIso = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
    const insPost = db.prepare("INSERT INTO posts (raw_text, posted_at) VALUES (?, ?)");
    const longText = "A".repeat(120);
    for (let i = 0; i < 29; i += 1) insPost.run(longText, nowIso);
    // Short noise post must not count
    insPost.run("ok", nowIso);
    db.close();

    let counts = countPendingEmbeddings(dbPath);
    assert.equal(counts.unembeddedCards, 0);
    assert.equal(counts.unembeddedRecentPosts, 29);
    assert.equal(shouldRunIncrementalEmbed(counts, { threshold: 30 }), false);

    // 30th eligible post crosses threshold
    const db2 = new DatabaseSync(dbPath);
    db2.prepare("INSERT INTO posts (raw_text, posted_at) VALUES (?, ?)").run(longText, nowIso);
    db2.close();
    counts = countPendingEmbeddings(dbPath);
    assert.equal(counts.unembeddedRecentPosts, 30);
    assert.equal(shouldRunIncrementalEmbed(counts, { threshold: 30 }), true);

    // Unembedded card triggers even with 0 pending posts
    assert.equal(shouldRunIncrementalEmbed({ unembeddedCards: 1, unembeddedRecentPosts: 0 }, { threshold: 30 }), true);
    assert.equal(shouldRunIncrementalEmbed({ unembeddedCards: 0, unembeddedRecentPosts: 0 }, { threshold: 30, force: true }), true);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
