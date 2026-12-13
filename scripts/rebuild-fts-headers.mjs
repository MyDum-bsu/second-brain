#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { openVault } from "../src/vault/store.mjs";

export function extractStructuralHeader(slug, folderTag, rawText) {
  const txt = String(rawText || "");
  if (folderTag === "SHAD" || slug === "shad_lectures") {
    const course = (txt.match(/^course:\s*"([^"]+)"/m) || [])[1] || "";
    const lecturer = (txt.match(/^lecturer:\s*"([^"]+)"/m) || [])[1] || "";
    const date = (txt.match(/^date:\s*"([^"]+)"/m) || [])[1] || "";
    const title = (txt.match(/^title:\s*"([^"]+)"/m) || [])[1] || "";
    const year = date.slice(0, 4);
    const parts = ["ШАД", course, title, lecturer, year].filter(Boolean);
    if (parts.length > 1) return `[${parts.join(" | ")}]`;
  }
  const firstLine = txt.split("\n")[0]?.trim() || "";
  if (firstLine.startsWith("[") && firstLine.includes("]")) {
    const closeIdx = firstLine.indexOf("]");
    const hdr = firstLine.slice(0, closeIdx + 1);
    if (hdr.length >= 12) return hdr.slice(0, 260);
  }
  if (firstLine.length >= 12) return `[${folderTag || slug} | ${firstLine.slice(0, 200)}]`;
  return slug || "";
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const dbPath = process.argv.includes("--db")
    ? process.argv[process.argv.indexOf("--db") + 1]
    : legacyPath("vault.sqlite");
  const dryRun = process.argv.includes("--dry-run");
  const store = openVault(dbPath, { readOnly: dryRun });
  try {
    const posts = store.db.prepare(`
      SELECT p.post_pk, p.raw_text, p.media_caption, s.slug, s.folder_tag
      FROM posts p
      JOIN sources s ON s.source_id = p.source_id
      WHERE s.folder_tag IN ('shad_open_repo', 'yandex_handbook', 'SHAD', 'shad_syllabus')
    `).all();
    const targetPks = new Set(posts.map((p) => `post:${p.post_pk}`));
    // O(N) linear scan of links_text / rowid from vault_fts for target keys (zero nested loop!)
    const ftsRows = new Map();
    for (const r of store.db.prepare("SELECT rowid, entity_key, title_text, body_text, links_text FROM vault_fts WHERE doc_kind = 'post'").all()) {
      if (targetPks.has(r.entity_key)) ftsRows.set(r.entity_key, r);
    }

    let updated = 0;
    const samples = [];
    if (!dryRun) {
      const del = store.db.prepare("DELETE FROM vault_fts WHERE rowid = ?");
      const ins = store.db.prepare("INSERT INTO vault_fts(entity_key, doc_kind, source_slug, title_text, body_text, links_text) VALUES (?, 'post', ?, ?, ?, ?)");
      store.db.exec("BEGIN IMMEDIATE;");
      try {
        for (const p of posts) {
          const ek = `post:${p.post_pk}`;
          const existing = ftsRows.get(ek);
          if (!existing) continue;
          const hdr = extractStructuralHeader(p.slug, p.folder_tag, p.raw_text);
          const newTitle = `${hdr} ${p.slug}`.trim();
          if (newTitle === existing.title_text) continue;
          del.run(existing.rowid);
          ins.run(ek, p.slug, newTitle, existing.body_text, existing.links_text || "");
          updated += 1;
          if (samples.length < 4) samples.push({ ek, old: existing.title_text, next: newTitle.slice(0, 140) });
        }
        store.db.exec("COMMIT;");
      } catch (err) {
        try { store.db.exec("ROLLBACK;"); } catch {}
        throw err;
      }
    } else {
      for (const p of posts) {
        const ek = `post:${p.post_pk}`;
        const existing = ftsRows.get(ek);
        if (!existing) continue;
        const hdr = extractStructuralHeader(p.slug, p.folder_tag, p.raw_text);
        const newTitle = `${hdr} ${p.slug}`.trim();
        if (newTitle !== existing.title_text) {
          updated += 1;
          if (samples.length < 4) samples.push({ ek, old: existing.title_text, next: newTitle.slice(0, 140) });
        }
      }
    }
    console.log(JSON.stringify({ scanned: posts.length, matched_fts: ftsRows.size, updated, dryRun, samples }, null, 2));
  } finally {
    store.close();
  }
}
