#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { openVault } from "../src/vault/store.mjs";

const BOILERPLATE_RE = /(google\.colab|userdata\.get|!pip\s+install|%pip\s+install|plt\.figure\(|plt\.plot\(|plt\.subplot|matplotlib\.pyplot|sns\.set|%%timeit|%timeit|drive\.mount\(|import\s+matplotlib|warnings\.filterwarnings)/i;

export function isBoilerplateNotebookChunk(rawText, folderTag = "shad_open_repo") {
  if (folderTag !== "shad_open_repo") return false;
  const txt = String(rawText || "");
  if (!txt.includes(".ipynb")) return false;
  const lines = txt.split("\n").slice(1);
  const body = lines.join("\n").trim();
  const nonEmpty = lines.map((l) => l.trim()).filter(Boolean);
  if (nonEmpty.length === 0) return true;
  const codeyBoiler = nonEmpty.filter((l) =>
    BOILERPLATE_RE.test(l) ||
    /^(import |from |!pip|%pip|%|#|plt\.|ax\.|sns\.|np\.random\.seed|torch\.manual_seed|os\.environ\[|print\()/.test(l)
  ).length;
  const proseWords = body.replace(/```[\s\S]*?```/g, " ").match(/[а-яА-ЯёЁ]{4,}/g) || [];
  const ratio = codeyBoiler / nonEmpty.length;
  return (BOILERPLATE_RE.test(body) && ratio >= 0.35 && proseWords.length < 35) || (body.length < 280 && ratio >= 0.5);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const dbPath = process.argv.includes("--db")
    ? process.argv[process.argv.indexOf("--db") + 1]
    : legacyPath("vault.sqlite");
  const dryRun = process.argv.includes("--dry-run");
  const store = openVault(dbPath, { readOnly: dryRun });
  try {
    const rows = store.db.prepare(`
      SELECT p.post_pk, p.raw_text, s.folder_tag
      FROM posts p JOIN sources s ON s.source_id = p.source_id
      WHERE s.folder_tag = 'shad_open_repo'
    `).all();
    const flagged = [];
    for (const r of rows) {
      if (isBoilerplateNotebookChunk(r.raw_text, r.folder_tag)) flagged.push(r.post_pk);
    }
    if (!dryRun) {
      store.db.exec("BEGIN IMMEDIATE;");
      try {
        store.db.prepare("UPDATE posts SET is_boilerplate = 0 WHERE is_boilerplate != 0").run();
        const upd = store.db.prepare("UPDATE posts SET is_boilerplate = 1 WHERE post_pk = ?");
        for (const pk of flagged) upd.run(pk);
        store.db.exec("COMMIT;");
      } catch (err) {
        try { store.db.exec("ROLLBACK;"); } catch {}
        throw err;
      }
    }
    console.log(JSON.stringify({ scanned_open_repo: rows.length, marked_boilerplate: flagged.length, dryRun }, null, 2));
  } finally {
    store.close();
  }
}
