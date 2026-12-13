import { DatabaseSync } from "node:sqlite";
import { chmodSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { sanitizeUntrustedText } from "./fence.mjs";

const SCHEMA_SQL = `
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 10000;

CREATE TABLE IF NOT EXISTS ideas (
  idea_id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT NOT NULL DEFAULT 'cli',
  source_ref TEXT,
  project_slug TEXT NOT NULL DEFAULT 'general',
  category TEXT NOT NULL DEFAULT 'idea',
  status TEXT NOT NULL DEFAULT 'inbox',
  priority TEXT NOT NULL DEFAULT 'P2',
  title TEXT NOT NULL,
  verbatim_text TEXT NOT NULL,
  tags_json TEXT NOT NULL DEFAULT '[]',
  links_json TEXT NOT NULL DEFAULT '[]',
  notes TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS idx_ideas_status_prio ON ideas(status, priority, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ideas_project ON ideas(project_slug, status);

CREATE VIRTUAL TABLE IF NOT EXISTS idea_fts USING fts5(
  idea_key UNINDEXED,
  project_slug,
  category,
  title,
  body,
  links,
  tokenize='unicode61 remove_diacritics 2'
);
`;

export function openIdeaVault(dbPath) {
  mkdirSync(dirname(dbPath), { recursive: true, mode: 0o700 });
  const db = new DatabaseSync(dbPath);
  db.exec(SCHEMA_SQL);
  try { chmodSync(dbPath, 0o600); } catch {}

  const indexIdea = (row, linksList = []) => {
    const key = `idea:${row.idea_id}`;
    db.prepare(`DELETE FROM idea_fts WHERE idea_key = ?`).run(key);
    db.prepare(`INSERT INTO idea_fts (idea_key, project_slug, category, title, body, links) VALUES (?, ?, ?, ?, ?, ?)`)
      .run(key, row.project_slug, row.category, row.title, `${row.verbatim_text}\n${row.notes || ""}`, linksList.join(" "));
  };

  return {
    db,
    dbPath,
    close() { db.close(); },

    addIdea(idea) {
      const title = sanitizeUntrustedText(idea.title);
      const verbatim = sanitizeUntrustedText(idea.verbatim_text);
      const notes = sanitizeUntrustedText(idea.notes || "");
      const tags = Array.isArray(idea.tags) ? idea.tags : [];
      const links = Array.isArray(idea.links) ? idea.links : [];
      // Idempotency check by exact title + project_slug
      const existing = db.prepare(`SELECT * FROM ideas WHERE title = ? AND project_slug = ?`).get(title, idea.project_slug || "general");
      if (existing) return existing;
      const row = db.prepare(`
        INSERT INTO ideas (source, source_ref, project_slug, category, status, priority, title, verbatim_text, tags_json, links_json, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        RETURNING *
      `).get(
        idea.source || "cli",
        idea.source_ref || null,
        idea.project_slug || "general",
        idea.category || "idea",
        idea.status || "inbox",
        idea.priority || "P2",
        title,
        verbatim,
        JSON.stringify(tags),
        JSON.stringify(links),
        notes
      );
      indexIdea(row, links);
      return row;
    },

    listIdeas({ status = null, project_slug = null, category = null, limit = 200 } = {}) {
      return db.prepare(`
        SELECT * FROM ideas
        WHERE (? IS NULL OR status = ?)
          AND (? IS NULL OR project_slug = ?)
          AND (? IS NULL OR category = ?)
        ORDER BY CASE priority WHEN 'P0' THEN 0 WHEN 'P1' THEN 1 WHEN 'P2' THEN 2 ELSE 3 END, updated_at DESC
        LIMIT ?
      `).all(status, status, project_slug, project_slug, category, category, limit);
    },

    updateIdea(ideaId, patch) {
      const allowed = ["status", "priority", "project_slug", "category", "title", "notes"];
      const sets = [];
      const params = [];
      for (const k of allowed) {
        if (patch[k] !== undefined) {
          sets.push(`${k} = ?`);
          params.push(typeof patch[k] === "string" ? sanitizeUntrustedText(patch[k]) : patch[k]);
        }
      }
      if (!sets.length) return db.prepare(`SELECT * FROM ideas WHERE idea_id = ?`).get(Number(ideaId));
      sets.push(`updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')`);
      params.push(Number(ideaId));
      const row = db.prepare(`UPDATE ideas SET ${sets.join(", ")} WHERE idea_id = ? RETURNING *`).get(...params);
      if (row) {
        let links = [];
        try { links = JSON.parse(row.links_json || "[]"); } catch {}
        indexIdea(row, links);
      }
      return row;
    },

    searchIdeas(query, limit = 20) {
      const clean = String(query || "").trim();
      if (!clean) return this.listIdeas({ limit });
      const rows = db.prepare(`
        SELECT i.*, bm25(idea_fts) AS rank
        FROM idea_fts f
        JOIN ideas i ON f.idea_key = ('idea:' || i.idea_id)
        WHERE idea_fts MATCH ?
        ORDER BY rank ASC
        LIMIT ?
      `).all(clean, limit);
      return rows;
    },

    migrateFromMainVault(mainVaultPath) {
      let migrated = 0;
      try {
        const ro = new DatabaseSync(`file:${mainVaultPath}?mode=ro`);
        try {
          const rows = ro.prepare(`SELECT * FROM ideas ORDER BY idea_id ASC`).all();
          for (const r of rows) {
            const before = db.prepare(`SELECT 1 FROM ideas WHERE title = ? AND project_slug = ?`).get(r.title, r.project_slug);
            if (!before) {
              let tags = [], links = [];
              try { tags = JSON.parse(r.tags_json || "[]"); } catch {}
              try { links = JSON.parse(r.links_json || "[]"); } catch {}
              this.addIdea({
                source: r.source, source_ref: r.source_ref, project_slug: r.project_slug,
                category: r.category, status: r.status, priority: r.priority,
                title: r.title, verbatim_text: r.verbatim_text, tags, links, notes: r.notes
              });
              migrated += 1;
            }
          }
        } finally {
          ro.close();
        }
      } catch {
        // Main vault may not exist yet or have no ideas table
      }
      return migrated;
    },

    exportIdeasMarkdown(outPath) {
      const rows = this.listIdeas({ limit: 500 });
      const byStatus = { active: [], inbox: [], parked: [], done: [] };
      for (const r of rows) (byStatus[r.status] || (byStatus[r.status] = [])).push(r);
      const lines = [
        "# Idea Vault & Skill-Gap Tracker (Isolated SQLite Store)",
        "",
        `> Auto-exported from \`${dbPath}\` (isolated from bulk \`vault.sqlite\` — zero lock contention). Total items: **${rows.length}**.`,
        "",
      ];
      for (const [st, items] of Object.entries(byStatus)) {
        if (!items.length) continue;
        lines.push(`## ${st.toUpperCase()} (${items.length})`, "");
        for (const r of items) {
          lines.push(`### #${r.idea_id} [${r.priority}] [${r.category}] (${r.project_slug}) — ${r.title}`);
          lines.push(`- **Source:** \`${r.source}\`${r.source_ref ? ` (\`${r.source_ref}\`)` : ""} · **Updated:** ${r.updated_at}`);
          lines.push(`- **Verbatim:** ${r.verbatim_text}`);
          if (r.notes) lines.push(`- **Notes:** ${r.notes}`);
          lines.push("");
        }
      }
      mkdirSync(dirname(outPath), { recursive: true });
      writeFileSync(outPath, lines.join("\n"), { encoding: "utf8", mode: 0o600 });
      return outPath;
    },

    stats() {
      const byStatus = db.prepare(`SELECT status, COUNT(*) AS c FROM ideas GROUP BY status`).all();
      const byCategory = db.prepare(`SELECT category, COUNT(*) AS c FROM ideas GROUP BY category`).all();
      return {
        ideaDbPath: dbPath,
        ideasTotal: byStatus.reduce((a, r) => a + r.c, 0),
        ideasByStatus: Object.fromEntries(byStatus.map((r) => [r.status, r.c])),
        ideasByCategory: Object.fromEntries(byCategory.map((r) => [r.category, r.c])),
      };
    },
  };
}
