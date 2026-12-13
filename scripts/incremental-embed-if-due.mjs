#!/usr/bin/env node
/**
 * Thresholded incremental semantic embedding runner.
 * Invokes `backfill-embeddings.mjs` ONLY when unembedded insight cards exist
 * OR >= threshold (default 30) recent eligible posts lack embeddings.
 */

import { DatabaseSync } from "node:sqlite";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { legacyPath } from "../src/legacy-state.mjs";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_DB = legacyPath("vault.sqlite");

export function countPendingEmbeddings(dbPath, { lookbackDays = 14, minTextChars = 80 } = {}) {
  const db = new DatabaseSync(dbPath, { readOnly: true });
  try {
    const cardsRow = db.prepare(`
      SELECT COUNT(*) AS n
      FROM insight_cards c
      LEFT JOIN vault_embeddings e ON e.entity_key = ('card:' || c.card_id)
      WHERE e.entity_key IS NULL
    `).get();
    const postsRow = db.prepare(`
      SELECT COUNT(*) AS n
      FROM posts p
      LEFT JOIN vault_embeddings e ON e.entity_key = ('post:' || p.post_pk)
      WHERE e.entity_key IS NULL
        AND length(trim(COALESCE(p.raw_text, ''))) >= ?
        AND COALESCE(p.posted_at, '') >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)
    `).get(minTextChars, `-${Math.max(1, Math.trunc(lookbackDays))} days`);
    return {
      unembeddedCards: Number(cardsRow?.n ?? 0),
      unembeddedRecentPosts: Number(postsRow?.n ?? 0),
    };
  } finally {
    db.close();
  }
}

export function shouldRunIncrementalEmbed(counts, { threshold = 30, force = false } = {}) {
  if (force) return true;
  return counts.unembeddedCards > 0 || counts.unembeddedRecentPosts >= threshold;
}

function parseCli(argv) {
  let db = DEFAULT_DB;
  let threshold = 30;
  let budget = 120;
  let lookbackDays = 14;
  let force = false;
  let dryRun = false;
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--db" && argv[i + 1]) db = argv[++i];
    else if (a === "--threshold" && argv[i + 1]) threshold = Math.max(1, Number(argv[++i]) || 30);
    else if (a === "--budget" && argv[i + 1]) budget = Math.max(1, Number(argv[++i]) || 120);
    else if (a === "--days" && argv[i + 1]) lookbackDays = Math.max(1, Number(argv[++i]) || 14);
    else if (a === "--force") force = true;
    else if (a === "--dry-run") dryRun = true;
  }
  return { db, threshold, budget, lookbackDays, force, dryRun };
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const opts = parseCli(process.argv.slice(2));
  if (!existsSync(opts.db)) {
    console.error(JSON.stringify({ ok: false, error: "db_not_found", db: opts.db }));
    process.exit(1);
  }
  const counts = countPendingEmbeddings(opts.db, { lookbackDays: opts.lookbackDays });
  const due = shouldRunIncrementalEmbed(counts, { threshold: opts.threshold, force: opts.force });
  if (!due || opts.dryRun) {
    console.log(JSON.stringify({
      ok: true,
      action: due ? "dry_run_due" : "skipped_below_threshold",
      threshold: opts.threshold,
      budget: opts.budget,
      ...counts,
    }));
    process.exit(0);
  }
  const backfillScript = path.join(HERE, "backfill-embeddings.mjs");
  const out = execFileSync(
    process.execPath,
    [backfillScript, "--db", opts.db, "--budget", String(opts.budget), "--batch-size", "25", "--concurrency", "2", "--tier", "all"],
    { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] },
  );
  console.log(JSON.stringify({
    ok: true,
    action: "embedded",
    threshold: opts.threshold,
    budget: opts.budget,
    before: counts,
    tail: out.trim().split("\n").slice(-5),
  }));
}
