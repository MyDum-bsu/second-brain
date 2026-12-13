import { matrixKernel, bindDot } from "./vector-simd.mjs";
import { READY, scanSegmentSerial } from "./vector-kernel.mjs";
import { DatabaseSync } from "node:sqlite";
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { availableParallelism, cpus } from "node:os";
import { Worker } from "node:worker_threads";
import { sanitizeUntrustedText, sha256Hex, classifyUrl } from "./fence.mjs";

export const VALID_TRUTH_STATUSES = new Set(["active", "contested", "superseded", "archived"]);
export const VALID_VOLATILITIES = new Set(["fast", "slow", "foundational"]);
export const DEFAULT_MIN_SEMANTIC_SCORE = 0.65;

export const VALID_CORPORA = Object.freeze([
  "AI",
  "shad_video",
  "shad_open_repo",
  "yandex_handbook",
  "shad_syllabus",
]);

const CORPUS_ALIASES = Object.freeze({
  ai: { canonical: "AI", folderTag: "AI" },
  tg: { canonical: "AI", folderTag: "AI" },
  telegram: { canonical: "AI", folderTag: "AI" },
  shad_video: { canonical: "shad_video", folderTag: "SHAD", extraSlugs: ["shad_lectures"] },
  shad: { canonical: "shad_video", folderTag: "SHAD", extraSlugs: ["shad_lectures"] },
  shad_lectures: { canonical: "shad_video", folderTag: "SHAD", extraSlugs: ["shad_lectures"] },
  shad_open_repo: { canonical: "shad_open_repo", folderTag: "shad_open_repo" },
  yandex_handbook: { canonical: "yandex_handbook", folderTag: "yandex_handbook" },
  shad_syllabus: { canonical: "shad_syllabus", folderTag: "shad_syllabus" },
});

export function normalizeCorpusSpec(corpus) {
  if (corpus === null || corpus === undefined || corpus === "") return null;
  const key = String(corpus).trim().toLowerCase();
  if (!key || key === "all") return null;
  const spec = CORPUS_ALIASES[key];
  if (!spec) {
    throw new Error(`INVALID_CORPUS:${corpus} (allowed: ${VALID_CORPORA.join(", ")})`);
  }
  return spec;
}

export function formatTruthBanner(truthStatus, supersededBy = null) {
  if (truthStatus === "superseded") {
    return supersededBy ? `[SUPERSEDED BY ${supersededBy}]` : "[SUPERSEDED]";
  }
  if (truthStatus === "archived") return "[ARCHIVED]";
  return null;
}

export function isPublicSource(slug, sourceKind) {
  if (typeof slug !== "string" || !slug) return false;
  if (slug.toLowerCase().startsWith("peer_")) return false;
  return sourceKind === "channel" || sourceKind === "supergroup";
}

export function computeDaysCutoffIso(days, nowMs = Date.now()) {
  const n = Number(days);
  if (!Number.isInteger(n) || n < 1 || n > 365) return null;
  return new Date(nowMs - n * 86400_000).toISOString();
}

export function isWithinDaysCutoff(item, cutoffIso) {
  if (!cutoffIso) return true;
  const ts = item?.created_at || item?.extracted_at || item?.posted_at;
  return Date.parse(ts) >= Date.parse(cutoffIso);
}

function isPrivatePermalink(permalink) {
  return typeof permalink === "string" && /^https?:\/\/t\.me\/c\//i.test(permalink.trim());
}

function evidenceSlug(entry) {
  if (typeof entry === "string") return entry.trim();
  if (entry && typeof entry.source_slug === "string") return entry.source_slug.trim();
  return "";
}

export function isPublicEvidenceEntry(entry, { resolveSourceKind = null, isCardPublic = null } = {}) {
  const slug = evidenceSlug(entry);
  if (!slug || slug.toLowerCase().startsWith("peer_")) return false;
  if (isPrivatePermalink(entry.permalink)) return false;
  if (entry.source_kind && !isPublicSource(slug, entry.source_kind)) return false;
  if (entry.card_id && isCardPublic && !isCardPublic(String(entry.card_id))) return false;
  const dbKind = resolveSourceKind ? resolveSourceKind(slug) : null;
  return dbKind === null || isPublicSource(slug, dbKind);
}

export function filterPublicEvidenceSources(entries, resolvers = {}) {
  if (!Array.isArray(entries)) return [];
  return entries.filter((entry) => isPublicEvidenceEntry(entry, resolvers));
}

function publicSourceSql(alias) {
  return `(${alias}.slug IS NOT NULL AND ${alias}.slug != '' AND ${alias}.slug NOT LIKE 'peer\\_%' ESCAPE '\\' AND ${alias}.source_kind IN ('channel', 'supergroup'))`;
}

function ftsPublicOnlySql() {
  return `(
    (vault_fts.doc_kind = 'post' AND EXISTS (
      SELECT 1 FROM posts p
      JOIN sources s ON s.source_id = p.source_id
      WHERE p.post_pk = CAST(substr(vault_fts.entity_key, 6) AS INTEGER)
        AND vault_fts.entity_key = ('post:' || p.post_pk)
        AND ${publicSourceSql("s")}
    ))
    OR (vault_fts.doc_kind = 'card' AND EXISTS (
      SELECT 1 FROM insight_cards ic
      JOIN sources s ON s.source_id = ic.source_id
      JOIN posts p ON p.post_pk = ic.post_pk
      JOIN sources ps ON ps.source_id = p.source_id
      LEFT JOIN comments c ON c.comment_pk = ic.comment_pk
      LEFT JOIN sources cs ON cs.source_id = c.source_id
      WHERE ic.card_id = substr(vault_fts.entity_key, 6)
        AND vault_fts.entity_key = ('card:' || ic.card_id)
        AND ${publicSourceSql("s")}
        AND ${publicSourceSql("ps")}
        AND (ic.comment_pk IS NULL OR (c.comment_pk IS NOT NULL AND ${publicSourceSql("cs")}))
    ))
    OR (vault_fts.doc_kind = 'comment' AND EXISTS (
      SELECT 1 FROM comments c
      JOIN sources s ON s.source_id = c.source_id
      JOIN posts p ON p.post_pk = c.post_pk
      JOIN sources ps ON ps.source_id = p.source_id
      WHERE c.comment_pk = CAST(substr(vault_fts.entity_key, 9) AS INTEGER)
        AND vault_fts.entity_key = ('comment:' || c.comment_pk)
        AND ${publicSourceSql("s")}
        AND ${publicSourceSql("ps")}
    ))
  )`;
}

function ftsRecencySql() {
  return `(
    (vault_fts.doc_kind = 'post' AND EXISTS (
      SELECT 1 FROM posts p
      WHERE p.post_pk = CAST(substr(vault_fts.entity_key, 6) AS INTEGER)
        AND vault_fts.entity_key = ('post:' || p.post_pk)
        AND unixepoch(p.posted_at, 'subsec') >= unixepoch(?, 'subsec')
    ))
    OR (vault_fts.doc_kind = 'card' AND EXISTS (
      SELECT 1 FROM insight_cards ic
      LEFT JOIN posts p ON p.post_pk = ic.post_pk
      WHERE ic.card_id = substr(vault_fts.entity_key, 6)
        AND vault_fts.entity_key = ('card:' || ic.card_id)
        AND unixepoch(COALESCE(NULLIF(ic.extracted_at, ''), p.posted_at), 'subsec') >= unixepoch(?, 'subsec')
    ))
    OR (vault_fts.doc_kind = 'comment' AND EXISTS (
      SELECT 1 FROM comments c
      LEFT JOIN posts p ON p.post_pk = c.post_pk
      WHERE c.comment_pk = CAST(substr(vault_fts.entity_key, 9) AS INTEGER)
        AND vault_fts.entity_key = ('comment:' || c.comment_pk)
        AND unixepoch(COALESCE(c.posted_at, p.posted_at), 'subsec') >= unixepoch(?, 'subsec')
    ))
    OR (vault_fts.doc_kind = 'idea' AND EXISTS (
      SELECT 1 FROM ideas i
      WHERE i.idea_id = CAST(substr(vault_fts.entity_key, 6) AS INTEGER)
        AND vault_fts.entity_key = ('idea:' || i.idea_id)
        AND unixepoch(i.created_at, 'subsec') >= unixepoch(?, 'subsec')
    ))
  )`;
}

function appendFtsScopeClauses(clauses, params, publicOnly, cutoffIso) {
  if (publicOnly) {
    clauses.push(ftsPublicOnlySql());
  }
  if (cutoffIso) {
    clauses.push(ftsRecencySql());
    params.push(cutoffIso, cutoffIso, cutoffIso, cutoffIso);
  }
}

function isCardRowPublic(card) {
  if (!isPublicSource(card.slug, card.source_kind)) return false;
  if (!isPublicSource(card.post_source_slug, card.post_source_kind)) return false;
  if (card.comment_pk == null) return true;
  return isPublicSource(card.comment_source_slug, card.comment_source_kind);
}

function parseCutoffMs(cutoffIso) {
  return cutoffIso ? Date.parse(cutoffIso) : null;
}

function vectorRowAllowed(group, row, onlyPublic, cutoffMs) {
  if (onlyPublic && !group.publicFlags[row]) return false;
  if (cutoffMs !== null && !(group.timestamps[row] >= cutoffMs)) return false;
  return true;
}

function makeVectorHit(group, row, cosine) {
  return {
    entity_key: group.keys[row],
    doc_kind: group.kinds[row],
    doc_pk: group.docPks[row],
    cosine,
  };
}

function vectorScoreAllowed(sim, cosineFloor) {
  return cosineFloor <= 0 || sim >= cosineFloor;
}

function bubbleTopKHit(arr) {
  let pos = arr.length - 1;
  while (pos > 0 && arr[pos - 1].cosine < arr[pos].cosine) {
    const tmp = arr[pos - 1];
    arr[pos - 1] = arr[pos];
    arr[pos] = tmp;
    pos -= 1;
  }
}

function pushTopKHit(arr, group, row, sim, maxLen) {
  if (arr.length < maxLen) {
    arr.push(makeVectorHit(group, row, sim));
    bubbleTopKHit(arr);
  } else if (sim > arr[maxLen - 1].cosine) {
    arr[maxLen - 1] = makeVectorHit(group, row, sim);
    bubbleTopKHit(arr);
  }
}

function collectTopKVectorHits(group, segments, scores, { lim, cosineFloor, onlyPublic, cutoffMs, allowKey }) {
  const topK = [];
  for (const seg of segments) {
    for (let row = seg.start; row < seg.end; row++) {
      if (!vectorRowAllowed(group, row, onlyPublic, cutoffMs)) continue;
      const sim = scores[row];
      if (!vectorScoreAllowed(sim, cosineFloor)) continue;
      if (topK.length === lim && sim <= topK[lim - 1].cosine) continue;
      if (allowKey && !allowKey(group.keys[row])) continue;
      pushTopKHit(topK, group, row, sim, lim);
    }
  }
  return topK;
}

function appendPerCorpusQuotaHits(group, segments, scores, topK, { perCorpusQuota, cosineFloor, onlyPublic, cutoffMs, allowKey }) {
  const buckets = new Map();
  const seenKeys = new Set(topK.map((h) => h.entity_key));
  for (const seg of segments) {
    for (let row = seg.start; row < seg.end; row++) {
      if (!vectorRowAllowed(group, row, onlyPublic, cutoffMs)) continue;
      const sim = scores[row];
      if (!vectorScoreAllowed(sim, cosineFloor)) continue;
      if (allowKey && !allowKey(group.keys[row])) continue;
      const bKey = seg.kind === "card" ? "card" : `c:${group.corpusCodes[row]}`;
      let arr = buckets.get(bKey);
      if (!arr) { arr = []; buckets.set(bKey, arr); }
      pushTopKHit(arr, group, row, sim, perCorpusQuota);
    }
  }
  for (const arr of buckets.values()) {
    for (const hit of arr) {
      if (!seenKeys.has(hit.entity_key)) {
        seenKeys.add(hit.entity_key);
        topK.push(hit);
      }
    }
  }
  topK.sort((a, b) => b.cosine - a.cosine);
}

function resolveEffectiveMinCosine(minCosine, minSemanticScore) {
  return Number(minCosine ?? minSemanticScore ?? DEFAULT_MIN_SEMANTIC_SCORE);
}

function resolveVectorLimitAndQuota({ lim, sourceSlug, corpusSlugSet, wideVecLimit, perCorpusQuota }) {
  const baseVecLimit = Math.max(lim * 2, Number(wideVecLimit) || 0);
  const scoped = Boolean(sourceSlug || corpusSlugSet);
  const vecLimit = scoped ? Math.max(baseVecLimit, lim * 6) : baseVecLimit;
  const effQuota = scoped ? 0 : Math.max(0, Number(perCorpusQuota) || 0);
  return { vecLimit, effQuota };
}

function collectHybridFtsCandidates(storeApi, rawQuery, lim, effectiveKinds, ftsScope) {
  const otherKinds = effectiveKinds ? effectiveKinds.filter((k) => k !== "card") : ["post", "comment", "idea"];
  const wantsCard = !effectiveKinds || effectiveKinds.includes("card");
  const ftsCardHits = wantsCard
    ? storeApi.searchFts(rawQuery, { limit: lim * 2, ...ftsScope, docKinds: ["card"] })
    : [];
  const ftsOtherHits = otherKinds.length
    ? storeApi.searchFts(rawQuery, { limit: lim * 2, ...ftsScope, docKinds: otherKinds })
    : [];
  return { ftsCardHits, ftsOtherHits };
}

function passesHydratedFilters(item, { sourceSlug, corpusSlugSet, includeArchived, excludeBoilerplate, cutoffIso }) {
  if (!item) return false;
  if (sourceSlug && item.source_slug !== sourceSlug) return false;
  if (corpusSlugSet && !corpusSlugSet.has(item.source_slug)) return false;
  if (!includeArchived && item.doc_kind === "card" && item.truth_status === "archived") return false;
  if (excludeBoilerplate && item.doc_kind === "post" && item.is_boilerplate) return false;
  return isWithinDaysCutoff(item, cutoffIso);
}

const FTS_STOPWORDS = new Set([
  "the", "and", "for", "with", "without", "from", "into", "that", "this", "what", "when", "which", "how", "about",
  "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at", "by", "as", "an", "a", "or", "if", "can", "could", "should", "would",
  "pro", "no", "chto", "kak", "dlya", "pri", "eto", "ili", "bez", "pod", "nad", "gde", "kogda", "esli", "tak", "vse", "ego", "ona", "oni",
  "\u043f\u0440\u043e", "\u043d\u043e", "\u0447\u0442\u043e", "\u043a\u0430\u043a", "\u0434\u043b\u044f", "\u043f\u0440\u0438", "\u044d\u0442\u043e", "\u0438\u043b\u0438", "\u0431\u0435\u0437", "\u043f\u043e\u0434", "\u043d\u0430\u0434",
  "\u0433\u0434\u0435", "\u043a\u043e\u0433\u0434\u0430", "\u0435\u0441\u043b\u0438", "\u0442\u0430\u043a", "\u0432\u0441\u0435", "\u0435\u0433\u043e", "\u043e\u043d\u0430", "\u043e\u043d\u0438",
  "\u043d\u0435", "\u043d\u0430", "\u0438", "\u0441", "\u0432", "\u0432\u043e", "\u043f\u043e", "\u0437\u0430", "\u0438\u0437", "\u0443", "\u043e", "\u043e\u0431", "\u043e\u0442", "\u0434\u043e",
  "\u043c\u044b", "\u0432\u044b", "\u0442\u044b", "\u043e\u043d", "\u0430", "\u0436\u0435", "\u0442\u043e", "\u0442\u0430\u043c", "\u0443\u0436\u0435", "\u0435\u0449\u0435", "\u0435\u0449\u0451", "\u0447\u0435\u043c"
]);

const TRUTH_TRANSITIONS = {
  active: ["active", "contested", "superseded", "archived"],
  contested: ["contested", "superseded", "active"],
  superseded: ["superseded", "active"],
  archived: ["archived"],
};

export function permitsTruthTransition(from, to) {
  return TRUTH_TRANSITIONS[from]?.includes(to) === true;
}

export function defaultVolatilityForInsightType(insightType) {
  switch (insightType) {
    case "opportunity":
    case "hiring-signal":
    case "benchmark":
    case "tool":
      return "fast";
    case "mental-model":
    case "anti-pattern":
      return "foundational";
    case "workflow":
    case "trick":
    case "architecture":
    default:
      return "slow";
  }
}

const INSIGHT_CARDS_TABLE_SQL = `
CREATE TABLE IF NOT EXISTS insight_cards (
  card_id TEXT PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
  post_pk INTEGER NOT NULL REFERENCES posts(post_pk) ON DELETE CASCADE,
  comment_pk INTEGER REFERENCES comments(comment_pk) ON DELETE SET NULL,
  insight_type TEXT NOT NULL CHECK (insight_type IN (
    'trick', 'tool', 'architecture', 'benchmark', 'workflow',
    'hiring-signal', 'mental-model', 'anti-pattern', 'opportunity'
  )),
  title TEXT NOT NULL,
  verbatim_quote TEXT NOT NULL,
  concrete_mechanism TEXT NOT NULL,
  original_permalink TEXT NOT NULL,
  linked_comments_json TEXT NOT NULL DEFAULT '[]',
  extracted_artifacts_json TEXT NOT NULL DEFAULT '[]',
  projects_json TEXT NOT NULL DEFAULT '[]',
  career_tracks_json TEXT NOT NULL DEFAULT '[]',
  actionability TEXT NOT NULL DEFAULT 'reference' CHECK (actionability IN ('apply_now', 'study', 'watch', 'reference')),
  why_it_matters TEXT NOT NULL DEFAULT '',
  signal_score INTEGER NOT NULL DEFAULT 50,
  model_used TEXT NOT NULL,
  trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
  extracted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  truth_status TEXT NOT NULL DEFAULT 'active' CHECK (truth_status IN ('active', 'contested', 'superseded', 'archived')),
  volatility TEXT NOT NULL DEFAULT 'slow' CHECK (volatility IN ('fast', 'slow', 'foundational')),
  superseded_by TEXT,
  contested_by TEXT,
  use_count INTEGER NOT NULL DEFAULT 0,
  last_used_at TEXT
);
`;

const SCHEMA_SQL = `
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 120000;

CREATE TABLE IF NOT EXISTS sources (
  source_id INTEGER PRIMARY KEY AUTOINCREMENT,
  slug TEXT UNIQUE,
  peer_id TEXT,
  title TEXT,
  source_kind TEXT NOT NULL CHECK (source_kind IN ('channel', 'supergroup', 'private_chat', 'discussion_group')),
  linked_discussion_slug TEXT,
  folder_tag TEXT,
  sync_mode TEXT NOT NULL DEFAULT 'http_s' CHECK (sync_mode IN ('http_s', 'http_embed_cursor', 'mtproto_readonly', 'disabled')),
  tags_json TEXT NOT NULL DEFAULT '[]',
  last_synced_at TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS posts (
  post_pk INTEGER PRIMARY KEY AUTOINCREMENT,
  source_id INTEGER NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
  msg_id INTEGER NOT NULL,
  permalink TEXT NOT NULL,
  posted_at TEXT,
  edited_at TEXT,
  author_name TEXT,
  author_handle TEXT,
  raw_text TEXT NOT NULL DEFAULT '',
  code_blocks_json TEXT NOT NULL DEFAULT '[]',
  has_media INTEGER NOT NULL DEFAULT 0,
  media_kind TEXT,
  media_caption TEXT,
  truncation_state TEXT NOT NULL DEFAULT 'complete' CHECK (truncation_state IN ('complete', 'og_truncated', 'media_hidden')),
  ingest_stage TEXT NOT NULL DEFAULT 'http_s' CHECK (ingest_stage IN ('http_s', 'http_embed', 'http_og_fallback', 'mtproto')),
  views INTEGER,
  comments_count_reported INTEGER,
  reply_to_msg_id INTEGER,
  forwarded_from TEXT,
  content_sha256 TEXT NOT NULL,
  trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  UNIQUE (source_id, msg_id)
);

CREATE INDEX IF NOT EXISTS idx_posts_source_msg ON posts(source_id, msg_id DESC);
CREATE INDEX IF NOT EXISTS idx_posts_posted_at ON posts(posted_at DESC);
CREATE INDEX IF NOT EXISTS idx_posts_truncation ON posts(truncation_state);

CREATE TABLE IF NOT EXISTS comments (
  comment_pk INTEGER PRIMARY KEY AUTOINCREMENT,
  post_pk INTEGER NOT NULL REFERENCES posts(post_pk) ON DELETE CASCADE,
  source_id INTEGER NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
  comment_msg_id INTEGER NOT NULL,
  discussion_peer_id TEXT,
  parent_comment_msg_id INTEGER,
  thread_depth INTEGER NOT NULL DEFAULT 0,
  permalink TEXT NOT NULL,
  posted_at TEXT,
  edited_at TEXT,
  author_name TEXT,
  author_handle TEXT,
  raw_text TEXT NOT NULL DEFAULT '',
  reply_quote_snippet TEXT,
  ingest_stage TEXT NOT NULL DEFAULT 'http_discussion' CHECK (ingest_stage IN ('http_discussion', 'http_comment_embed', 'mtproto')),
  content_sha256 TEXT NOT NULL,
  trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  UNIQUE (post_pk, comment_msg_id)
);

CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_pk, comment_msg_id ASC);

CREATE TABLE IF NOT EXISTS extracted_links (
  link_id INTEGER PRIMARY KEY AUTOINCREMENT,
  origin_kind TEXT NOT NULL CHECK (origin_kind IN ('post', 'comment', 'idea')),
  origin_pk INTEGER NOT NULL,
  url TEXT NOT NULL,
  domain TEXT,
  link_kind TEXT NOT NULL DEFAULT 'article',
  anchor_text TEXT,
  first_seen_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  UNIQUE (origin_kind, origin_pk, url)
);

CREATE INDEX IF NOT EXISTS idx_links_kind ON extracted_links(link_kind, first_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_links_origin ON extracted_links(origin_kind, origin_pk);

CREATE TABLE IF NOT EXISTS sync_cursors (
  source_id INTEGER NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
  cursor_kind TEXT NOT NULL CHECK (cursor_kind IN ('forward_s', 'backfill_s', 'embed_scan', 'discussion_scan', 'mtproto_history')),
  watermark_msg_id INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  PRIMARY KEY (source_id, cursor_kind)
);

${INSIGHT_CARDS_TABLE_SQL}

CREATE INDEX IF NOT EXISTS idx_cards_type_score ON insight_cards(insight_type, signal_score DESC);
CREATE INDEX IF NOT EXISTS idx_cards_post ON insight_cards(post_pk);

CREATE TABLE IF NOT EXISTS extraction_attempts (
  post_pk INTEGER PRIMARY KEY REFERENCES posts(post_pk) ON DELETE CASCADE,
  model_used TEXT NOT NULL,
  accepted_count INTEGER NOT NULL DEFAULT 0,
  rejected_count INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'ok' CHECK (status IN ('ok', 'empty', 'error')),
  attempted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS vault_embeddings (
  entity_key TEXT PRIMARY KEY,
  doc_kind TEXT NOT NULL CHECK (doc_kind IN ('post', 'comment', 'card', 'idea')),
  doc_pk TEXT NOT NULL,
  model TEXT NOT NULL DEFAULT 'gemini-embedding-2',
  dims INTEGER NOT NULL DEFAULT 768,
  vector_f32 BLOB NOT NULL,
  content_sha256 TEXT NOT NULL,
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE VIRTUAL TABLE IF NOT EXISTS vault_fts USING fts5(
  entity_key UNINDEXED,
  doc_kind UNINDEXED,
  source_slug UNINDEXED,
  title_text,
  body_text,
  links_text,
  tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS ideas (
  idea_id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
  source TEXT NOT NULL DEFAULT 'cli' CHECK (source IN ('cli', 'telegram_ideas', 'telegram_toolbox', 'tg_vault', 'chat_retro', 'vacancy_radar')),
  source_ref TEXT,
  project_slug TEXT NOT NULL DEFAULT 'general',
  category TEXT NOT NULL DEFAULT 'idea' CHECK (category IN ('idea', 'question', 'skill_gap', 'vacancy', 'tool', 'experiment')),
  status TEXT NOT NULL DEFAULT 'inbox' CHECK (status IN ('inbox', 'active', 'parked', 'done', 'archived')),
  priority TEXT NOT NULL DEFAULT 'P2' CHECK (priority IN ('P0', 'P1', 'P2', 'P3')),
  title TEXT NOT NULL,
  verbatim_text TEXT NOT NULL,
  tags_json TEXT NOT NULL DEFAULT '[]',
  links_json TEXT NOT NULL DEFAULT '[]',
  notes TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_ideas_status_prio ON ideas(status, priority, updated_at DESC);
`;

function migrateInsightCardsSchema(db) {
  const schema = db.prepare(`SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'insight_cards'`);
  if (schema.get().sql.includes("'opportunity'")) return false;

  db.exec("PRAGMA foreign_keys = OFF;");
  try {
    db.exec("BEGIN IMMEDIATE;");
    if (schema.get().sql.includes("'opportunity'")) {
      db.exec("COMMIT;");
      return false;
    }
    db.exec(`
      CREATE TABLE insight_cards_v2 (
        card_id TEXT PRIMARY KEY,
        source_id INTEGER NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
        post_pk INTEGER NOT NULL REFERENCES posts(post_pk) ON DELETE CASCADE,
        comment_pk INTEGER REFERENCES comments(comment_pk) ON DELETE SET NULL,
        insight_type TEXT NOT NULL CHECK (insight_type IN (
          'trick', 'tool', 'architecture', 'benchmark', 'workflow',
          'hiring-signal', 'mental-model', 'anti-pattern', 'opportunity'
        )),
        title TEXT NOT NULL,
        verbatim_quote TEXT NOT NULL,
        concrete_mechanism TEXT NOT NULL,
        original_permalink TEXT NOT NULL,
        linked_comments_json TEXT NOT NULL DEFAULT '[]',
        extracted_artifacts_json TEXT NOT NULL DEFAULT '[]',
        projects_json TEXT NOT NULL DEFAULT '[]',
        career_tracks_json TEXT NOT NULL DEFAULT '[]',
        actionability TEXT NOT NULL DEFAULT 'reference' CHECK (actionability IN ('apply_now', 'study', 'watch', 'reference')),
        why_it_matters TEXT NOT NULL DEFAULT '',
        signal_score INTEGER NOT NULL DEFAULT 50,
        model_used TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        extracted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
      );
      INSERT INTO insight_cards_v2 (
        card_id, source_id, post_pk, comment_pk, insight_type, title, verbatim_quote,
        concrete_mechanism, original_permalink, linked_comments_json, extracted_artifacts_json,
        projects_json, career_tracks_json, actionability, why_it_matters, signal_score,
        model_used, trust_level, extracted_at
      )
      SELECT
        card_id, source_id, post_pk, comment_pk, insight_type, title, verbatim_quote,
        concrete_mechanism, original_permalink, linked_comments_json, extracted_artifacts_json,
        projects_json, career_tracks_json, actionability, why_it_matters, signal_score,
        model_used, trust_level, extracted_at
      FROM insight_cards;
      DROP TABLE insight_cards;
      ALTER TABLE insight_cards_v2 RENAME TO insight_cards;
      CREATE INDEX IF NOT EXISTS idx_cards_type_score ON insight_cards(insight_type, signal_score DESC);
      CREATE INDEX IF NOT EXISTS idx_cards_post ON insight_cards(post_pk);
      COMMIT;
    `);
    return true;
  } catch (err) {
    try { db.exec("ROLLBACK;"); } catch {}
    throw err;
  } finally {
    db.exec("PRAGMA foreign_keys = ON;");
  }
}

export function computeCardContentHash(card) {
  // Encode field boundaries too: quotes and mechanisms can contain newlines.
  return sha256Hex(JSON.stringify([card.title, card.verbatim_quote, card.concrete_mechanism, card.why_it_matters].map(v => v ?? "")));
}

function cardEvidenceText(card) {
  return [card.verbatim_quote, card.concrete_mechanism, card.why_it_matters].join("\n");
}

export function buildCardSearchText(card) {
  const evidence = [card.title, cardEvidenceText(card)].join("\n");
  const context = card.search_context?.trim();
  if (!context) return evidence;
  // embedText sends only the first 24000 characters. Keep the cues inside that window.
  return evidence.length + 1 + context.length <= 24000
    ? `${evidence}\n${context}` : `${context}\n${evidence}`;
}

const ADDITIVE_CARD_COLUMNS = [
  {
    name: "search_context",
    ddl: "ALTER TABLE insight_cards ADD COLUMN search_context TEXT NOT NULL DEFAULT ''",
  },
  {
    name: "search_context_hash",
    ddl: "ALTER TABLE insight_cards ADD COLUMN search_context_hash TEXT NOT NULL DEFAULT ''",
  },
  {
    name: "truth_status",
    ddl: "ALTER TABLE insight_cards ADD COLUMN truth_status TEXT NOT NULL DEFAULT 'active' CHECK (truth_status IN ('active', 'contested', 'superseded', 'archived'))",
  },
  {
    name: "volatility",
    ddl: "ALTER TABLE insight_cards ADD COLUMN volatility TEXT NOT NULL DEFAULT 'slow' CHECK (volatility IN ('fast', 'slow', 'foundational'))",
  },
  {
    name: "superseded_by",
    ddl: "ALTER TABLE insight_cards ADD COLUMN superseded_by TEXT",
  },
  {
    name: "contested_by",
    ddl: "ALTER TABLE insight_cards ADD COLUMN contested_by TEXT",
  },
  {
    name: "use_count",
    ddl: "ALTER TABLE insight_cards ADD COLUMN use_count INTEGER NOT NULL DEFAULT 0",
  },
  {
    name: "last_used_at",
    ddl: "ALTER TABLE insight_cards ADD COLUMN last_used_at TEXT",
  },
  {
    name: "canonical_card_id",
    ddl: "ALTER TABLE insight_cards ADD COLUMN canonical_card_id TEXT",
  },
  {
    name: "corroboration_count",
    ddl: "ALTER TABLE insight_cards ADD COLUMN corroboration_count INTEGER NOT NULL DEFAULT 1",
  },
  {
    name: "evidence_sources_json",
    ddl: "ALTER TABLE insight_cards ADD COLUMN evidence_sources_json TEXT NOT NULL DEFAULT '[]'",
  },
];

function migratePostsBoilerplate(db) {
  const cols = new Set(db.prepare("PRAGMA table_info(posts)").all().map((r) => r.name));
  if (!cols.has("is_boilerplate")) {
    db.exec("ALTER TABLE posts ADD COLUMN is_boilerplate INTEGER NOT NULL DEFAULT 0");
  }
}

function migrateAdditiveCardColumns(db) {
  const columns = db.prepare(`PRAGMA table_info(insight_cards)`);
  const missingColumns = () => {
    const existing = new Set(columns.all().map(c => c.name));
    return ADDITIVE_CARD_COLUMNS.filter(col => !existing.has(col.name));
  };
  const ensureIndex = `CREATE INDEX IF NOT EXISTS idx_cards_truth_volatility ON insight_cards(truth_status, volatility)`;
  if (!missingColumns().length) {
    db.exec(ensureIndex);
    return false;
  }
  db.exec("BEGIN IMMEDIATE;");
  try {
    const missing = missingColumns();
    for (const col of missing) {
      db.exec(col.ddl);
    }
    if (missing.some(col => col.name === "volatility")) {
      db.exec(`
        UPDATE insight_cards
        SET volatility = CASE insight_type
          WHEN 'opportunity' THEN 'fast'
          WHEN 'hiring-signal' THEN 'fast'
          WHEN 'benchmark' THEN 'fast'
          WHEN 'tool' THEN 'fast'
          WHEN 'mental-model' THEN 'foundational'
          WHEN 'anti-pattern' THEN 'foundational'
          ELSE 'slow'
        END
      `);
    }
    db.exec(ensureIndex);
    db.exec("COMMIT;");
    return missing.length > 0;
  } catch (err) {
    try { db.exec("ROLLBACK;"); } catch {}
    throw err;
  }
}

function safeJsonParseArray(raw) {
  try {
    const v = JSON.parse(raw || "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}

function normalizeContestedByInput(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  let arr = raw;
  if (typeof raw === "string") {
    try {
      arr = JSON.parse(raw);
    } catch {
      throw new Error("INVALID_CONTESTED_BY_JSON");
    }
  }
  if (!Array.isArray(arr)) {
    throw new Error("INVALID_CONTESTED_BY_TYPE: expected array or null");
  }
  const seen = new Set();
  const normalized = [];
  for (const entry of arr) {
    let refId = "";
    let reason = "";
    if (typeof entry === "string") {
      refId = entry.trim();
    } else if (entry && typeof entry === "object") {
      refId = String(entry.card_id || "").trim();
      reason = sanitizeUntrustedText(entry.reason || "").slice(0, 400);
    }
    if (!refId || seen.has(refId)) continue;
    seen.add(refId);
    normalized.push({ card_id: refId, reason });
  }
  return normalized.length > 0 ? normalized : null;
}

export function l2NormalizeFloat32(values) {
  const arr = new Float32Array(values.length);
  let sumSq = 0;
  for (let i = 0; i < values.length; i++) {
    const v = Number(values[i]) || 0;
    arr[i] = v;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm > 0) {
    for (let i = 0; i < arr.length; i++) arr[i] /= norm;
  }
  return arr;
}

export function float32ToBuffer(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
}

// ---------------------------------------------------------------------------
// Scalable packed-vector index (PI-MEM-04)
//
// Rows in vault_embeddings are decoded exactly once per process into a packed
// contiguous Float32Array living in a SharedArrayBuffer, grouped by dimension
// and sorted by (doc_kind, entity_key) so docKinds filters map to contiguous
// scan segments. Queries run an exact cosine scan (unit-normalized rows, so
// cosine === dot product): serial for small corpora, split into blocks across a lazy
// worker-thread pool for large ones. Results are always exact — parity with
// brute force holds at every corpus size; workers only split rows, never
// approximate them. Legacy rows (JSON array text or {"type":"Buffer",...}
// envelopes stored in the blob column) are normalized at load time.
// ---------------------------------------------------------------------------

export const VECTOR_SCAN_PARALLEL_MIN_ELEMENTS = 4_000_000;
const VECTOR_SCAN_MAX_SEGMENTS = 5;
const VECTOR_WORKER_CTRL_INTS = READY + 1;

function decodeBinaryF32(bytes) {
  if (bytes.byteLength === 0 || bytes.byteLength % 4 !== 0) return null;
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Float32Array(copy.buffer);
}

export function decodeEmbeddingVector(blob, dims = null) {
  if (blob === null || blob === undefined) return null;
  let bytes = null;
  if (typeof blob === "string") {
    const text = blob.trim();
    if (text.startsWith("[")) {
      try {
        const arr = JSON.parse(text);
        if (Array.isArray(arr) && arr.length > 0) return Float32Array.from(arr.map((v) => Number(v) || 0));
      } catch {
        return null;
      }
      return null;
    }
    bytes = new Uint8Array(Buffer.from(blob, "utf8"));
  } else if (blob instanceof Uint8Array) {
    bytes = blob;
  } else {
    return null;
  }
  if (bytes.byteLength === 0) return null;
  // Authoritative discriminator: a compact binary row is exactly dims*4 bytes.
  // Only when that does not match do we sniff legacy JSON encodings — binary
  // float payloads can legitimately start with the '[' or '{' byte values.
  const expectedBytes = Number.isInteger(dims) && dims > 0 ? dims * 4 : null;
  if (expectedBytes !== null && bytes.byteLength === expectedBytes) {
    return decodeBinaryF32(bytes);
  }
  const first = bytes[0];
  if (first === 0x5b || first === 0x7b) {
    try {
      const parsed = JSON.parse(Buffer.from(bytes).toString("utf8"));
      if (Array.isArray(parsed) && parsed.length > 0) {
        return Float32Array.from(parsed.map((v) => Number(v) || 0));
      }
      if (parsed && parsed.type === "Buffer" && Array.isArray(parsed.data)) {
        const inner = decodeBinaryF32(Uint8Array.from(parsed.data));
        if (inner) return inner;
      }
    } catch {
      // Not valid JSON: fall through to the binary path — float payloads are
      // free to carry the 0x5b/0x7b byte in any position.
    }
  }
  return decodeBinaryF32(bytes);
}

function normalizedInto(vec, target, offset) {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (norm > 0 && Math.abs(1 - norm) > 1e-3) {
    for (let i = 0; i < vec.length; i++) target[offset + i] = vec[i] / norm;
  } else {
    target.set(vec, offset);
  }
}

const CORPUS_TAG_TO_CODE = Object.freeze({
  "AI": 1,
  SHAD: 2,
  shad_open_repo: 3,
  yandex_handbook: 4,
  shad_syllabus: 5,
});

// Legacy vaults may decorate a folder name with emoji.
function normalizeFolder(tag) {
  return typeof tag === "string" ? tag.replace(/[\p{Extended_Pictographic}\uFE0F]+$/gu, "").trim() : tag;
}

function corpusCodeForTag(tag) {
  return CORPUS_TAG_TO_CODE[normalizeFolder(tag)] || 0;
}

export function buildVectorIndex(rows) {
  const decoded = [];
  for (const row of rows) {
    const vec = row.vector instanceof Float32Array ? row.vector : decodeEmbeddingVector(row.vector_f32, row.dims);
    if (!vec || vec.length === 0) continue;
    decoded.push({
      entity_key: String(row.entity_key),
      doc_kind: String(row.doc_kind),
      doc_pk: String(row.doc_pk),
      corpus_code: corpusCodeForTag(row.folder_tag),
      is_public: row.is_public ? 1 : 0,
      ts_ms: row.item_ts ? Date.parse(row.item_ts) : NaN,
      dims: vec.length,
      vec,
    });
  }
  decoded.sort((a, b) =>
    (a.dims - b.dims) ||
    (a.doc_kind < b.doc_kind ? -1 : a.doc_kind > b.doc_kind ? 1 : 0) ||
    (a.entity_key < b.entity_key ? -1 : a.entity_key > b.entity_key ? 1 : 0)
  );

  const groups = new Map();
  for (const row of decoded) {
    let group = groups.get(row.dims);
    if (!group) {
      group = { dims: row.dims, rows: [] };
      groups.set(row.dims, group);
    }
    group.rows.push(row);
  }

  const index = { groups: new Map(), rowCount: decoded.length };
  for (const [dims, group] of groups) {
    index.groups.set(dims, packGroup(dims, group.rows.length, group.rows));
  }
  return index;
}

// The v4 reader supplies one model in key order from a pinned snapshot.
// Copy each SQLite blob into the packed matrix before requesting another.
export function buildOrderedVectorIndex(rows, count, dims) {
  if (!Number.isSafeInteger(count) || count < 0) throw Error("VECTOR_COUNT");
  if (!count) return { groups: new Map(), rowCount: 0 };
  if (!Number.isSafeInteger(dims) || dims < 1 || dims > 8192) throw Error("VECTOR_DIMENSION");
  function* ordered() {
    let previous = "";
    for (const { entity_key, doc_kind, doc_pk, vector } of rows) {
      if (!(vector instanceof Float32Array) || vector.length !== dims) throw Error("VECTOR_DIMENSION");
      if (typeof entity_key !== "string" || entity_key <= previous) throw Error("VECTOR_ORDER");
      previous = entity_key;
      yield { entity_key, doc_kind, doc_pk, vec: vector };
    }
  }
  const group = packGroup(dims, count, ordered());
  return { groups: new Map([[dims, group]]), rowCount: count };
}

function packGroup(dims, count, rows) {
  const kernel = count * dims >= VECTOR_SCAN_PARALLEL_MIN_ELEMENTS ? matrixKernel(dims, count) : null;
  const packedBuf = kernel?.memory.buffer ?? new SharedArrayBuffer(count * dims * 4);
  const packed = new Float32Array(packedBuf, 0, count * dims);
  const keys = new Array(count);
  const kinds = new Array(count);
  const docPks = new Array(count);
  const corpusCodes = new Uint8Array(count);
  const publicFlags = new Uint8Array(count);
  const timestamps = new Float64Array(count);
  const segments = [];
  let segStart = 0, i = 0;
  for (const row of rows) {
    if (i >= count) throw Error("VECTOR_COUNT");
    normalizedInto(row.vec, packed, i * dims);
    keys[i] = row.entity_key;
    kinds[i] = row.doc_kind;
    docPks[i] = row.doc_pk;
    corpusCodes[i] = row.corpus_code || 0;
    publicFlags[i] = row.is_public;
    timestamps[i] = row.ts_ms;
    if (i > 0 && row.doc_kind !== kinds[i - 1]) {
      segments.push({ kind: kinds[i - 1], start: segStart, end: i });
      segStart = i;
    }
    i++;
  }
  if (i !== count) throw Error("VECTOR_COUNT");
  if (count > 0) {
    segments.push({ kind: kinds[count - 1], start: segStart, end: count });
  }
  const keyToRow = new Map();
  for (let i = 0; i < count; i += 1) keyToRow.set(keys[i], i);
  return {
    dims, count, keys, kinds, docPks, corpusCodes, publicFlags, timestamps,
    packed, packedBuf, kernel, dot: kernel && bindDot(kernel), segments,
    keyToRow, pool: null, poolBroken: false,
  };
}

function readTextOrNull(path) {
  try {
    return readFileSync(path, "utf8");
  } catch {
    return null;
  }
}

function detectBaseCores(getParallelism, getCpus) {
  const p = typeof getParallelism === "function" ? getParallelism() : 0;
  if (Number.isFinite(p) && p >= 1) return Math.floor(p);
  const c = typeof getCpus === "function" ? getCpus()?.length : 0;
  return Number.isFinite(c) && c >= 1 ? Math.floor(c) : 4;
}

function readCgroupCpuLimit(readFile) {
  const v2 = readFile("/sys/fs/cgroup/cpu.max");
  const [quotaRaw, periodRaw] = v2
    ? v2.trim().split(/\s+/)
    : [readFile("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), readFile("/sys/fs/cgroup/cpu/cpu.cfs_period_us")];
  const quota = Number(quotaRaw);
  const period = Number(periodRaw);
  return quota > 0 && period > 0 ? Math.max(1, Math.floor(quota / period)) : null;
}

export function effectiveCpuCount(deps) {
  const {
    getParallelism = availableParallelism,
    getCpus = cpus,
    readFile = readTextOrNull,
  } = deps || {};
  // Respect both CPU affinity (availableParallelism / cpuset / taskset) and
  // container cgroup v2/v1 CPU quotas so worker_threads never oversubscribe.
  const base = detectBaseCores(getParallelism, getCpus);
  const quotaLimit = readCgroupCpuLimit(readFile);
  return quotaLimit === null ? base : Math.min(base, quotaLimit);
}

export function vectorWorkerCount(deps) {
  // One worker per effective core. A single core scans locally to avoid IPC.
  // The caller can do lexical work before parking on the completion counter.
  const cores = Math.min(16, effectiveCpuCount(deps));
  return cores < 2 ? 0 : cores;
}

function ensureVectorPool(group) {
  if (group.pool || group.poolBroken) return group.pool;
  const workerCount = vectorWorkerCount();
  if (!workerCount) return null;
  try {
    const ctrlBuf = new SharedArrayBuffer(VECTOR_WORKER_CTRL_INTS * 4);
    const ctrlI = new Int32Array(ctrlBuf);
    ctrlI[0] = 0;
    ctrlI[1] = 0;
    ctrlI[3] = group.count;
    ctrlI[5] = group.count; // No open range until the first dispatch.
    const queryBuf = new SharedArrayBuffer(group.dims * 4);
    const scoreBuf = new SharedArrayBuffer(group.count * 4);
    const workers = [];
    for (let w = 0; w < workerCount; w++) {
      const worker = new Worker(new URL("./vector-worker.mjs", import.meta.url), {
        execArgv: [],
        workerData: {
          ctrlBuf,
          queryBuf,
          scoreBuf,
          packedBuf: group.packedBuf,
          kernel: group.kernel,
        },
      });
      worker.unref();
      worker.on("error", () => {
        group.poolBroken = true;
      });
      workers.push(worker);
    }
    group.pool = { workers, workerCount, ctrlBuf, ctrlI, queryBuf, scoreBuf };
  } catch {
    group.poolBroken = true;
    group.pool = null;
  }
  return group.pool;
}

function scanGroupParallel(group, segments, q, duringScan) {
  if (group.poolBroken) return null;
  const pool = ensureVectorPool(group);
  if (!pool) return null;
  if (segments.length > VECTOR_SCAN_MAX_SEGMENTS) return null;
  const { ctrlI, queryBuf, scoreBuf, workerCount } = pool;
  // Complete cold scans locally while workers initialize. The first
  // synchronous request must not wait on module loading in other isolates.
  if (Atomics.load(ctrlI, READY) !== workerCount) return null;
  new Float32Array(queryBuf).set(q);
  Atomics.store(ctrlI, 1, segments[0].start);
  ctrlI[2] = group.dims;
  ctrlI[4] = segments.length;
  for (let s = 0; s < VECTOR_SCAN_MAX_SEGMENTS; s++) {
    ctrlI[6 + s * 2] = s < segments.length ? segments[s].start : 0;
    ctrlI[7 + s * 2] = s < segments.length ? segments[s].end : 0;
  }
  // Publish the cursor last. Every claimed block must finish before reuse,
  // even when a selected segment has a gap. Idle workers owe no signal.
  Atomics.store(ctrlI, 5, segments[0].start);
  Atomics.add(ctrlI, 0, 1);
  Atomics.notify(ctrlI, 0);
  // The caller may run a synchronous lexical search while the pool computes
  // scores. Always drain the generation, even if the SQL statement fails.
  let scores;
  group.busy = true;
  try {
    duringScan?.();
  } finally {
    scores = collectScores(group, ctrlI, scoreBuf, pool);
    group.busy = false;
  }
  return scores;
}

function collectScores(group, ctrlI, scoreBuf, pool) {
  const deadline = performance.now() + 1000;
  while (true) {
    const current = Atomics.load(ctrlI, 1);
    if (current === group.count) return new Float32Array(scoreBuf);
    if (Atomics.wait(ctrlI, 1, current, Math.max(0, deadline - performance.now())) === "timed-out") {
      // Retire this generation. A straggler must never write scores into the next query.
      for (const worker of pool.workers) worker.terminate();
      group.pool = null;
      return null;
    }
  }
}

export function scanVectorIndex(index, queryValues, { limit = 15, docKinds = null, minCosine = 0, perCorpusQuota = 0, publicOnly = false, cutoffIso = null, allowKey = null, duringScan } = {}) {
  const q = l2NormalizeFloat32(queryValues);
  const group = index.groups.get(q.length);
  const lim = Number(limit) || 15;
  if (!group || group.count === 0) return [];
  if (group.busy) throw Error("SCAN_IN_PROGRESS");
  const useKinds = Array.isArray(docKinds) && docKinds.length > 0 ? new Set(docKinds) : null;
  const segments = group.segments.filter((seg) => !useKinds || useKinds.has(seg.kind));
  if (segments.length === 0) return [];
  const cosineFloor = Number(minCosine) || 0;
  const onlyPublic = Boolean(publicOnly);
  const cutoffMs = parseCutoffMs(cutoffIso);

  let scanRows = 0;
  for (const seg of segments) scanRows += seg.end - seg.start;

  if (group.kernel) new Float64Array(group.packedBuf, group.kernel.offset, group.dims).set(q);
  let scores = null;
  if (scanRows * group.dims >= VECTOR_SCAN_PARALLEL_MIN_ELEMENTS) {
    scores = scanGroupParallel(group, segments, q, duringScan);
  }
  if (!scores) {
    scores = new Float32Array(group.count);
    for (const seg of segments) {
      scanSegmentSerial(group.packed, group.dims, seg.start, seg.end, q, scores, group.dot);
    }
  }

  // Bounded top-k selection: O(n) comparisons with rare small-array insertion,
  // never an O(n log n) full sort over the whole corpus.
  const topK = collectTopKVectorHits(group, segments, scores, { lim, cosineFloor, onlyPublic, cutoffMs, allowKey });
  if (perCorpusQuota && perCorpusQuota > 0 && group.corpusCodes) {
    // Single-pass per-corpus top-q selection over the exact same scores[] array (<0.5ms)
    appendPerCorpusQuotaHits(group, segments, scores, topK, { perCorpusQuota, cosineFloor, onlyPublic, cutoffMs, allowKey });
  }
  return topK;
}

export function closeVectorIndex(index) {
  if (!index) return;
  for (const group of index.groups.values()) {
    if (group.pool) {
      try {
        Atomics.store(group.pool.ctrlI, 0, -1);
        Atomics.notify(group.pool.ctrlI, 0);
      } catch {
        // pool already torn down
      }
      for (const worker of group.pool.workers) {
        try {
          worker.terminate();
        } catch {
          // already terminated
        }
      }
      group.pool = null;
    }
  }
}

export function isReadOnlySqliteError(err) {
  const text = String(err?.message || err || "").toLowerCase();
  return text.includes("readonly") || text.includes("read-only") || text.includes("sqlite_readonly");
}

const RU_FTS_SUFFIXES = [
  "остью", "остей", "остях", "остям", "ости", "ость",
  "иями", "иях", "иям", "ией", "ами", "ями",
  "ого", "его", "ому", "ему", "ыми", "ими",
  "ах", "ях", "ом", "ем", "ой", "ей", "ов", "ев",
  "ий", "ый", "ая", "яя", "ое", "ее", "ые", "ие", "ия", "ию", "ии",
  "у", "ю", "а", "я", "е", "и", "ы", "о", "ь",
];

const EN_FTS_SUFFIXES = [
  "ations", "ation", "ments", "ment", "ings", "ing", "ied", "ies", "ers", "ed", "es", "s",
];

export function stemFtsToken(token) {
  const clean = String(token || "").replace(/"/g, "").trim();
  if (!clean) return { term: "", prefix: false };
  // Preserve code identifiers, acronyms, digits, underscores, hyphens, and CamelCase tokens verbatim!
  if (/[0-9_.-]/.test(clean) || /[A-ZА-ЯЁ].*[A-ZА-ЯЁ]/.test(clean) || /^[A-Z]{2,}$/.test(clean)) {
    return { term: clean, prefix: false };
  }
  const lower = clean.toLowerCase();
  if (/^[а-яё]+$/u.test(lower) && lower.length >= 6) {
    for (const suf of RU_FTS_SUFFIXES) {
      if (lower.endsWith(suf) && lower.length - suf.length >= 4) {
        return { term: lower.slice(0, -suf.length), prefix: true };
      }
    }
    return { term: clean, prefix: false };
  }
  if (/^[a-z]+$/.test(lower) && lower.length >= 6) {
    for (const suf of EN_FTS_SUFFIXES) {
      if (lower.endsWith(suf) && lower.length - suf.length >= 4) {
        return { term: lower.slice(0, -suf.length), prefix: true };
      }
    }
    return { term: clean, prefix: false };
  }
  return { term: clean, prefix: false };
}

export function sanitizeFtsQuery(rawQuery, { stemMorphology = false } = {}) {
  const tokens = sanitizeUntrustedText(rawQuery)
    .split(/[\s/\\|:,;!?()[\]{}<>"'`~+=*&^%$#@]+/)
    .map((t) => t.replace(/^-+|-+$/g, ""))
    .filter((t) => t.length >= 2);
  if (tokens.length === 0) return "";
  const meaningfulTokens = tokens.filter((token) => !FTS_STOPWORDS.has(token.toLowerCase()));
  const effectiveTokens = meaningfulTokens.length > 0 ? meaningfulTokens : tokens;
  if (!stemMorphology) {
    return effectiveTokens.map((t) => `"${t.replace(/"/g, "")}"`).join(" OR ");
  }
  return effectiveTokens.map((t) => {
    const clean = t.replace(/"/g, "");
    const { term, prefix } = stemFtsToken(clean);
    if (prefix && term && term !== clean.toLowerCase()) {
      return `"${term}"*`;
    }
    return `"${clean}"`;
  }).join(" OR ");
}

export function openVault(dbPath, { readOnly = false } = {}) {
  if (dbPath !== ":memory:" && !readOnly) {
    mkdirSync(dirname(dbPath), { recursive: true, mode: 0o700 });
  }
  const db = new DatabaseSync(dbPath, { readOnly });
  if (readOnly) {
    db.exec("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 120000;");
  } else {
    db.exec(SCHEMA_SQL);
    migrateInsightCardsSchema(db);
    migrateAdditiveCardColumns(db);
    migratePostsBoilerplate(db);
  }
  if (dbPath !== ":memory:" && !readOnly) {
    try {
      chmodSync(dbPath, 0o600);
    } catch {
      // ignore if filesystem does not support chmod
    }
  }

  const stmts = {
    upsertSource: db.prepare(`
      INSERT INTO sources (slug, peer_id, title, source_kind, linked_discussion_slug, folder_tag, sync_mode, tags_json)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(slug) DO UPDATE SET
        peer_id = COALESCE(excluded.peer_id, sources.peer_id),
        title = COALESCE(excluded.title, sources.title),
        source_kind = excluded.source_kind,
        linked_discussion_slug = COALESCE(excluded.linked_discussion_slug, sources.linked_discussion_slug),
        folder_tag = COALESCE(excluded.folder_tag, sources.folder_tag),
        sync_mode = CASE WHEN excluded.sync_mode = 'mtproto_readonly' THEN 'mtproto_readonly' ELSE sources.sync_mode END,
        tags_json = CASE WHEN excluded.tags_json != '[]' THEN excluded.tags_json ELSE sources.tags_json END
      RETURNING *
    `),
    getSourceBySlug: db.prepare(`SELECT * FROM sources WHERE slug = ?`),
    listSources: db.prepare(`SELECT * FROM sources ORDER BY source_kind, slug`),
    touchSourceSync: db.prepare(`UPDATE sources SET last_synced_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE source_id = ?`),
    upsertPost: db.prepare(`
      INSERT INTO posts (
        source_id, msg_id, permalink, posted_at, edited_at, author_name, author_handle,
        raw_text, code_blocks_json, has_media, media_kind, media_caption,
        truncation_state, ingest_stage, views, comments_count_reported,
        reply_to_msg_id, forwarded_from, content_sha256, trust_level
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DATA_ONLY')
      ON CONFLICT(source_id, msg_id) DO UPDATE SET
        posted_at = COALESCE(excluded.posted_at, posts.posted_at),
        edited_at = COALESCE(excluded.edited_at, posts.edited_at),
        author_name = COALESCE(excluded.author_name, posts.author_name),
        author_handle = COALESCE(excluded.author_handle, posts.author_handle),
        raw_text = CASE
          WHEN excluded.ingest_stage = 'mtproto' OR posts.truncation_state != 'complete' OR length(excluded.raw_text) >= length(posts.raw_text)
          THEN excluded.raw_text ELSE posts.raw_text END,
        code_blocks_json = CASE
          WHEN excluded.code_blocks_json != '[]' THEN excluded.code_blocks_json ELSE posts.code_blocks_json END,
        has_media = MAX(posts.has_media, excluded.has_media),
        media_kind = COALESCE(excluded.media_kind, posts.media_kind),
        media_caption = COALESCE(excluded.media_caption, posts.media_caption),
        truncation_state = CASE
          WHEN excluded.truncation_state = 'complete' THEN 'complete'
          WHEN posts.truncation_state = 'complete' THEN 'complete'
          ELSE excluded.truncation_state END,
        ingest_stage = CASE
          WHEN excluded.ingest_stage = 'mtproto' THEN 'mtproto'
          WHEN posts.ingest_stage = 'mtproto' THEN 'mtproto'
          ELSE excluded.ingest_stage END,
        views = COALESCE(excluded.views, posts.views),
        comments_count_reported = COALESCE(excluded.comments_count_reported, posts.comments_count_reported),
        reply_to_msg_id = COALESCE(excluded.reply_to_msg_id, posts.reply_to_msg_id),
        forwarded_from = COALESCE(excluded.forwarded_from, posts.forwarded_from),
        content_sha256 = excluded.content_sha256,
        updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
      RETURNING *
    `),
    upsertComment: db.prepare(`
      INSERT INTO comments (
        post_pk, source_id, comment_msg_id, discussion_peer_id, parent_comment_msg_id,
        thread_depth, permalink, posted_at, edited_at, author_name, author_handle,
        raw_text, reply_quote_snippet, ingest_stage, content_sha256, trust_level
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DATA_ONLY')
      ON CONFLICT(post_pk, comment_msg_id) DO UPDATE SET
        parent_comment_msg_id = COALESCE(excluded.parent_comment_msg_id, comments.parent_comment_msg_id),
        thread_depth = excluded.thread_depth,
        edited_at = COALESCE(excluded.edited_at, comments.edited_at),
        author_name = COALESCE(excluded.author_name, comments.author_name),
        author_handle = COALESCE(excluded.author_handle, comments.author_handle),
        raw_text = CASE WHEN length(excluded.raw_text) >= length(comments.raw_text) THEN excluded.raw_text ELSE comments.raw_text END,
        reply_quote_snippet = COALESCE(excluded.reply_quote_snippet, comments.reply_quote_snippet),
        ingest_stage = CASE WHEN excluded.ingest_stage = 'mtproto' THEN 'mtproto' ELSE comments.ingest_stage END,
        content_sha256 = excluded.content_sha256,
        updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
      RETURNING *
    `),
    insertLink: db.prepare(`
      INSERT OR IGNORE INTO extracted_links (origin_kind, origin_pk, url, domain, link_kind, anchor_text)
      VALUES (?, ?, ?, ?, ?, ?)
    `),
    upsertCursor: db.prepare(`
      INSERT INTO sync_cursors (source_id, cursor_kind, watermark_msg_id)
      VALUES (?, ?, ?)
      ON CONFLICT(source_id, cursor_kind) DO UPDATE SET
        watermark_msg_id = excluded.watermark_msg_id,
        updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
    `),
    getCursor: db.prepare(`SELECT watermark_msg_id FROM sync_cursors WHERE source_id = ? AND cursor_kind = ?`),
    deleteFtsKey: db.prepare(`DELETE FROM vault_fts WHERE entity_key = ?`),
    insertFts: db.prepare(`
      INSERT INTO vault_fts (entity_key, doc_kind, source_slug, title_text, body_text, links_text)
      VALUES (?, ?, ?, ?, ?, ?)
    `),
    upsertCard: db.prepare(`
      INSERT INTO insight_cards (
        card_id, source_id, post_pk, comment_pk, insight_type, title, verbatim_quote,
        concrete_mechanism, original_permalink, linked_comments_json, extracted_artifacts_json,
        projects_json, career_tracks_json, actionability, why_it_matters, signal_score,
        model_used, trust_level, truth_status, volatility
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DATA_ONLY', ?, ?)
      ON CONFLICT(card_id) DO UPDATE SET
        insight_type = excluded.insight_type,
        title = excluded.title,
        verbatim_quote = excluded.verbatim_quote,
        concrete_mechanism = excluded.concrete_mechanism,
        linked_comments_json = excluded.linked_comments_json,
        extracted_artifacts_json = excluded.extracted_artifacts_json,
        projects_json = excluded.projects_json,
        career_tracks_json = excluded.career_tracks_json,
        actionability = excluded.actionability,
        why_it_matters = excluded.why_it_matters,
        signal_score = excluded.signal_score,
        model_used = excluded.model_used,
        extracted_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
      RETURNING *
    `),
    getCardById: db.prepare(`SELECT * FROM insight_cards WHERE card_id = ?`),
    getCardWithProvenance: db.prepare(`
      SELECT ic.*, s.slug, s.source_kind, p.msg_id, p.posted_at,
             ps.slug AS post_source_slug, ps.source_kind AS post_source_kind,
             c.comment_pk AS resolved_comment_pk,
             cs.slug AS comment_source_slug, cs.source_kind AS comment_source_kind
      FROM insight_cards ic
      JOIN sources s ON s.source_id = ic.source_id
      LEFT JOIN posts p ON p.post_pk = ic.post_pk
      LEFT JOIN sources ps ON ps.source_id = p.source_id
      LEFT JOIN comments c ON c.comment_pk = ic.comment_pk
      LEFT JOIN sources cs ON cs.source_id = c.source_id
      WHERE ic.card_id = ?
    `),
    recordCardUse: db.prepare(`
      UPDATE insight_cards
      SET use_count = use_count + 1,
          last_used_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
      WHERE card_id = ?
      RETURNING *
    `),
    upsertAttempt: db.prepare(`
      INSERT INTO extraction_attempts (post_pk, model_used, accepted_count, rejected_count, status)
      VALUES (?, ?, ?, ?, ?)
      ON CONFLICT(post_pk) DO UPDATE SET
        model_used = excluded.model_used,
        accepted_count = excluded.accepted_count,
        rejected_count = excluded.rejected_count,
        status = excluded.status,
        attempted_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
    `),
    upsertEmbedding: db.prepare(`
      INSERT INTO vault_embeddings (entity_key, doc_kind, doc_pk, model, dims, vector_f32, content_sha256)
      VALUES (?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(entity_key) DO UPDATE SET
        model = excluded.model,
        dims = excluded.dims,
        vector_f32 = excluded.vector_f32,
        content_sha256 = excluded.content_sha256,
        updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
    `),
    insertIdea: db.prepare(`
      INSERT INTO ideas (source, source_ref, project_slug, category, status, priority, title, verbatim_text, tags_json, links_json, notes)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      RETURNING *
    `),
  };

  function indexFts(entityKey, docKind, sourceSlug, titleText, bodyText, linksText = "") {
    stmts.deleteFtsKey.run(entityKey);
    stmts.insertFts.run(
      entityKey,
      docKind,
      sourceSlug || "",
      sanitizeUntrustedText(titleText),
      sanitizeUntrustedText(bodyText),
      sanitizeUntrustedText(linksText)
    );
  }

  function indexCard(row, slug) {
    const body = [cardEvidenceText(row), row.search_context].filter(Boolean).join("\n");
    indexFts(`card:${row.card_id}`, "card", slug, row.title, body, row.original_permalink);
  }

  let vectorIndexCache = null;

  function getVectorIndex() {
    if (vectorIndexCache) return vectorIndexCache;
    const rows = db.prepare(`
      SELECT e.entity_key, e.doc_kind, e.doc_pk, e.dims, e.vector_f32,
             COALESCE(sp.folder_tag, sc.folder_tag) AS folder_tag,
             CASE
               WHEN e.doc_kind = 'post' THEN p.posted_at
               WHEN e.doc_kind = 'card' THEN COALESCE(NULLIF(ic.extracted_at, ''), icp.posted_at)
               WHEN e.doc_kind = 'comment' THEN COALESCE(cm.posted_at, cmp.posted_at)
               WHEN e.doc_kind = 'idea' THEN id.created_at
               ELSE NULL
             END AS item_ts,
             CASE
               WHEN e.doc_kind = 'post' THEN
                 CASE WHEN p.post_pk IS NOT NULL AND ${publicSourceSql("sp")} THEN 1 ELSE 0 END
               WHEN e.doc_kind = 'card' THEN
                 CASE WHEN ic.card_id IS NOT NULL
                   AND ${publicSourceSql("sc")}
                   AND icp.post_pk IS NOT NULL AND ${publicSourceSql("icps")}
                   AND (ic.comment_pk IS NULL OR (icc.comment_pk IS NOT NULL AND ${publicSourceSql("iccs")}))
                 THEN 1 ELSE 0 END
               WHEN e.doc_kind = 'comment' THEN
                 CASE WHEN cm.comment_pk IS NOT NULL
                   AND ${publicSourceSql("scm")}
                   AND cmp.post_pk IS NOT NULL AND ${publicSourceSql("scmp")}
                 THEN 1 ELSE 0 END
               ELSE 0
             END AS is_public
      FROM vault_embeddings e
      LEFT JOIN posts p ON e.doc_kind = 'post' AND p.post_pk = CAST(e.doc_pk AS INTEGER) AND e.doc_pk = CAST(p.post_pk AS TEXT)
      LEFT JOIN sources sp ON sp.source_id = p.source_id
      LEFT JOIN insight_cards ic ON e.doc_kind = 'card' AND ic.card_id = e.doc_pk
      LEFT JOIN sources sc ON sc.source_id = ic.source_id
      LEFT JOIN posts icp ON icp.post_pk = ic.post_pk
      LEFT JOIN sources icps ON icps.source_id = icp.source_id
      LEFT JOIN comments icc ON icc.comment_pk = ic.comment_pk
      LEFT JOIN sources iccs ON iccs.source_id = icc.source_id
      LEFT JOIN comments cm ON e.doc_kind = 'comment' AND cm.comment_pk = CAST(e.doc_pk AS INTEGER) AND e.doc_pk = CAST(cm.comment_pk AS TEXT)
      LEFT JOIN sources scm ON scm.source_id = cm.source_id
      LEFT JOIN posts cmp ON cmp.post_pk = cm.post_pk
      LEFT JOIN sources scmp ON scmp.source_id = cmp.source_id
      LEFT JOIN ideas id ON e.doc_kind = 'idea' AND id.idea_id = CAST(e.doc_pk AS INTEGER) AND e.doc_pk = CAST(id.idea_id AS TEXT)
    `).all();
    vectorIndexCache = buildVectorIndex(rows);
    return vectorIndexCache;
  }

  function invalidateVectorIndex() {
    if (vectorIndexCache) {
      closeVectorIndex(vectorIndexCache);
      vectorIndexCache = null;
    }
  }

  const evidenceResolvers = {
    resolveSourceKind(slug) {
      const src = stmts.getSourceBySlug.get(slug);
      return src ? src.source_kind : null;
    },
    isCardPublic(cardId) {
      const row = stmts.getCardWithProvenance.get(cardId);
      return row ? isCardRowPublic(row) : true;
    },
  };

  function hydratePost(item, rawId, publicOnly) {
    const p = db.prepare(`
      SELECT p.*, s.slug, s.source_kind
      FROM posts p JOIN sources s ON s.source_id = p.source_id
      WHERE p.post_pk = ?
    `).get(Number(rawId));
    if (!p) return publicOnly ? null : item;
    if (publicOnly && !isPublicSource(p.slug, p.source_kind)) return null;
    return {
      ...item,
      post_pk: p.post_pk,
      source_slug: p.slug,
      msg_id: p.msg_id,
      permalink: p.permalink,
      posted_at: p.posted_at,
      views: p.views,
      text_preview: p.raw_text.slice(0, 400),
      truncation_state: p.truncation_state,
      is_boilerplate: Boolean(p.is_boilerplate),
    };
  }

  function hydrateComment(item, rawId, publicOnly) {
    const c = db.prepare(`
      SELECT c.*, s.slug, s.source_kind,
             ps.slug AS post_source_slug, ps.source_kind AS post_source_kind
      FROM comments c
      JOIN sources s ON s.source_id = c.source_id
      LEFT JOIN posts p ON p.post_pk = c.post_pk
      LEFT JOIN sources ps ON ps.source_id = p.source_id
      WHERE c.comment_pk = ?
    `).get(Number(rawId));
    if (!c) return publicOnly ? null : item;
    if (publicOnly && (!isPublicSource(c.slug, c.source_kind) || !isPublicSource(c.post_source_slug, c.post_source_kind))) {
      return null;
    }
    return {
      ...item,
      source_slug: c.slug,
      permalink: c.permalink,
      posted_at: c.posted_at,
      author: c.author_handle || c.author_name,
      text_preview: c.raw_text.slice(0, 350),
    };
  }

  function hydrateCard(item, rawId, publicOnly) {
    const card = stmts.getCardWithProvenance.get(rawId);
    if (!card) return publicOnly ? null : item;
    if (publicOnly && !isCardRowPublic(card)) return null;
    const rawEvidence = safeJsonParseArray(card.evidence_sources_json);
    const evidenceSources = publicOnly
      ? filterPublicEvidenceSources(rawEvidence, evidenceResolvers)
      : rawEvidence;
    const truthStatus = card.truth_status || "active";
    return {
      ...item,
      card_id: card.card_id,
      source_slug: card.slug,
      msg_id: card.msg_id ?? null,
      posted_at: card.posted_at ?? null,
      extracted_at: card.extracted_at ?? null,
      permalink: card.original_permalink,
      title: card.title,
      insight_type: card.insight_type,
      truth_status: truthStatus,
      truth_banner: formatTruthBanner(truthStatus, card.superseded_by ?? null),
      volatility: card.volatility || defaultVolatilityForInsightType(card.insight_type),
      superseded_by: card.superseded_by ?? null,
      contested_by: safeJsonParseArray(card.contested_by),
      post_pk: card.post_pk ?? null,
      use_count: Number(card.use_count || 0),
      last_used_at: card.last_used_at ?? null,
      canonical_card_id: card.canonical_card_id ?? null,
      corroboration_count: Number(card.corroboration_count || 1),
      evidence_sources: evidenceSources,
      verbatim_quote: card.verbatim_quote,
      concrete_mechanism: card.concrete_mechanism,
      why_it_matters: card.why_it_matters,
      actionability: card.actionability,
      projects: safeJsonParseArray(card.projects_json),
      career_tracks: safeJsonParseArray(card.career_tracks_json),
      extracted_artifacts: safeJsonParseArray(card.extracted_artifacts_json),
      signal_score: card.signal_score,
    };
  }

  function hydrateIdea(item, rawId, publicOnly) {
    if (publicOnly) return null;
    const idea = db.prepare(`SELECT * FROM ideas WHERE idea_id = ?`).get(Number(rawId));
    if (!idea) return item;
    return {
      ...item,
      source_slug: idea.project_slug,
      created_at: idea.created_at ?? null,
      title: idea.title,
      status: idea.status,
      priority: idea.priority,
      category: idea.category,
      text_preview: idea.verbatim_text.slice(0, 350),
    };
  }

  return {
    db,
    dbPath,
    close() {
      invalidateVectorIndex();
      db.close();
    },

    invalidateVectorIndex,

    upsertSource(src) {
      const row = stmts.upsertSource.get(
        src.slug || null,
        src.peer_id ? String(src.peer_id) : null,
        src.title || null,
        src.source_kind || "channel",
        src.linked_discussion_slug || null,
        src.folder_tag || null,
        src.sync_mode || "http_s",
        JSON.stringify(src.tags || [])
      );
      invalidateVectorIndex();
      return row;
    },

    getSourceBySlug(slug) {
      return stmts.getSourceBySlug.get(slug);
    },

    listSources() {
      return stmts.listSources.all();
    },

    touchSourceSync(sourceId) {
      stmts.touchSourceSync.run(sourceId);
    },

    setCursor(sourceId, cursorKind, watermark) {
      stmts.upsertCursor.run(sourceId, cursorKind, Number(watermark) || 0);
    },

    getCursor(sourceId, cursorKind) {
      const row = stmts.getCursor.get(sourceId, cursorKind);
      return row ? Number(row.watermark_msg_id) : 0;
    },

    upsertPost(post, sourceSlug) {
      const cleanText = sanitizeUntrustedText(post.raw_text || "");
      const cleanCaption = post.media_caption ? sanitizeUntrustedText(post.media_caption) : null;
      const hash = sha256Hex(`${post.source_id}:${post.msg_id}:${cleanText}:${cleanCaption || ""}`);
      const row = stmts.upsertPost.get(
        post.source_id,
        Number(post.msg_id),
        post.permalink,
        post.posted_at || null,
        post.edited_at || null,
        post.author_name ? sanitizeUntrustedText(post.author_name) : null,
        post.author_handle ? sanitizeUntrustedText(post.author_handle) : null,
        cleanText,
        JSON.stringify(post.code_blocks || []),
        post.has_media ? 1 : 0,
        post.media_kind || null,
        cleanCaption,
        post.truncation_state || "complete",
        post.ingest_stage || "http_s",
        post.views != null ? Number(post.views) : null,
        post.comments_count_reported != null ? Number(post.comments_count_reported) : null,
        post.reply_to_msg_id != null ? Number(post.reply_to_msg_id) : null,
        post.forwarded_from ? sanitizeUntrustedText(post.forwarded_from) : null,
        hash
      );
      const links = Array.isArray(post.links) ? post.links : [];
      const linkUrls = [];
      for (const l of links) {
        const url = typeof l === "string" ? l : l?.url;
        if (!url) continue;
        let domain = "";
        try { domain = new URL(url).hostname.replace(/^www\./, ""); } catch {}
        stmts.insertLink.run("post", row.post_pk, url, domain, classifyUrl(url), typeof l === "object" ? sanitizeUntrustedText(l.anchor_text || "") : "");
        linkUrls.push(url);
      }
      indexFts(`post:${row.post_pk}`, "post", sourceSlug || "", `${sourceSlug || ""} #${row.msg_id}`, `${row.raw_text}\n${row.media_caption || ""}`, linkUrls.join(" "));
      invalidateVectorIndex();
      return row;
    },

    upsertComment(comment, sourceSlug) {
      const cleanText = sanitizeUntrustedText(comment.raw_text || "");
      const hash = sha256Hex(`${comment.post_pk}:${comment.comment_msg_id}:${cleanText}`);
      const row = stmts.upsertComment.get(
        comment.post_pk,
        comment.source_id,
        Number(comment.comment_msg_id),
        comment.discussion_peer_id ? String(comment.discussion_peer_id) : null,
        comment.parent_comment_msg_id != null ? Number(comment.parent_comment_msg_id) : null,
        Number(comment.thread_depth || 0),
        comment.permalink,
        comment.posted_at || null,
        comment.edited_at || null,
        comment.author_name ? sanitizeUntrustedText(comment.author_name) : null,
        comment.author_handle ? sanitizeUntrustedText(comment.author_handle) : null,
        cleanText,
        comment.reply_quote_snippet ? sanitizeUntrustedText(comment.reply_quote_snippet) : null,
        comment.ingest_stage || "http_discussion",
        hash
      );
      const links = Array.isArray(comment.links) ? comment.links : [];
      const linkUrls = [];
      for (const l of links) {
        const url = typeof l === "string" ? l : l?.url;
        if (!url) continue;
        let domain = "";
        try { domain = new URL(url).hostname.replace(/^www\./, ""); } catch {}
        stmts.insertLink.run("comment", row.comment_pk, url, domain, classifyUrl(url), typeof l === "object" ? sanitizeUntrustedText(l.anchor_text || "") : "");
        linkUrls.push(url);
      }
      indexFts(`comment:${row.comment_pk}`, "comment", sourceSlug || "", `${comment.author_handle || comment.author_name || ""}`, row.raw_text, linkUrls.join(" "));
      return row;
    },

    upsertInsightCard(card, sourceSlug) {
      const truthStatus = VALID_TRUTH_STATUSES.has(card.truth_status) ? card.truth_status : "active";
      const volatility = VALID_VOLATILITIES.has(card.volatility)
        ? card.volatility
        : defaultVolatilityForInsightType(card.insight_type);

      const row = stmts.upsertCard.get(
        card.card_id,
        card.source_id,
        card.post_pk,
        card.comment_pk ?? null,
        card.insight_type,
        sanitizeUntrustedText(card.title),
        sanitizeUntrustedText(card.verbatim_quote),
        sanitizeUntrustedText(card.concrete_mechanism),
        card.original_permalink,
        JSON.stringify(card.linked_comments_evidence || []),
        JSON.stringify(card.extracted_artifacts || []),
        JSON.stringify(card.projects || []),
        JSON.stringify(card.career_tracks || []),
        card.actionability || "reference",
        sanitizeUntrustedText(card.why_it_matters || ""),
        Number(card.signal_score ?? 50),
        card.model_used,
        truthStatus,
        volatility
      );
      indexCard(row, sourceSlug);
      invalidateVectorIndex();
      return row;
    },

    listCardsNeedingSearchContext({ limit = 100, activeOnly = true } = {}) {
      if (!Number.isSafeInteger(limit) || limit < 0) throw new RangeError("INVALID_CONTEXT_LIMIT");
      if (!limit) return [];
      const candidates = db.prepare(`SELECT ic.*, s.slug AS source_slug FROM insight_cards ic
        JOIN sources s ON s.source_id = ic.source_id
        ${activeOnly ? "WHERE ic.truth_status = 'active'" : ""} ORDER BY ic.card_id`);
      const pending = [];
      for (const card of candidates.iterate()) {
        if (!card.search_context_hash || card.search_context_hash !== computeCardContentHash(card)) pending.push(card);
        if (pending.length === limit) break;
      }
      return pending;
    },

    setCardSearchContext(cardId, searchContext, searchContextHash) {
      db.exec("SAVEPOINT set_card_context");
      try {
        const card = db.prepare(`UPDATE insight_cards SET search_context = ?, search_context_hash = ?
          WHERE card_id = ? RETURNING *`).get(searchContext, searchContextHash, cardId);
        if (!card) throw new Error("UNKNOWN_CONTEXT_CARD");
        const { slug } = db.prepare("SELECT slug FROM sources WHERE source_id = ?").get(card.source_id);
        indexCard(card, slug);
        const { changes } = db.prepare("DELETE FROM vault_embeddings WHERE entity_key = ? AND content_sha256 != ?")
          .run(`card:${cardId}`, sha256Hex(buildCardSearchText(card)));
        if (changes) invalidateVectorIndex();
        db.exec("RELEASE set_card_context");
      } catch (err) {
        db.exec("ROLLBACK TO set_card_context; RELEASE set_card_context");
        throw err;
      }
    },

    getCardById(cardId) {
      return stmts.getCardById.get(String(cardId || "")) || null;
    },

    updateCardTruth({ card_id, truth_status, volatility, superseded_by, contested_by, evidence_card_id } = {}) {
      const cid = String(card_id || "").trim();
      if (!cid) throw new Error("MISSING_CARD_ID");
      const existing = stmts.getCardById.get(cid);
      if (!existing) return null;

      const fields = [];
      const params = [];

      if (truth_status !== undefined) {
        if (!VALID_TRUTH_STATUSES.has(truth_status)) {
          throw new Error(`INVALID_TRUTH_STATUS:${truth_status}`);
        }
        if (!permitsTruthTransition(existing.truth_status, truth_status)) {
          throw new Error(`INVALID_TRUTH_TRANSITION:${existing.truth_status}->${truth_status}`);
        }
        if (truth_status === "active" && existing.truth_status !== "active") {
          if (!evidence_card_id || evidence_card_id === cid || !stmts.getCardById.get(evidence_card_id)) {
            throw new Error("REACTIVATION_REQUIRES_EVIDENCE");
          }
          superseded_by = contested_by = null;
        }
        fields.push("truth_status = ?");
        params.push(truth_status);
      }

      if (volatility !== undefined) {
        if (!VALID_VOLATILITIES.has(volatility)) {
          throw new Error(`INVALID_VOLATILITY:${volatility}`);
        }
        fields.push("volatility = ?");
        params.push(volatility);
      }

      if (superseded_by !== undefined) {
        if (superseded_by === null || superseded_by === "") {
          fields.push("superseded_by = ?");
          params.push(null);
        } else {
          const refId = String(superseded_by).trim();
          if (refId === cid) {
            throw new Error(`SELF_SUPERSEDED_BY:${refId}`);
          }
          const refRow = stmts.getCardById.get(refId);
          if (!refRow) {
            throw new Error(`INVALID_SUPERSEDED_BY_CARD_ID:${refId}`);
          }
          fields.push("superseded_by = ?");
          params.push(refId);
        }
      }

      if (contested_by !== undefined) {
        const normalized = normalizeContestedByInput(contested_by);
        if (normalized) {
          for (const item of normalized) {
            if (item.card_id === cid) {
              throw new Error(`SELF_CONTESTED_BY:${item.card_id}`);
            }
            const refRow = stmts.getCardById.get(item.card_id);
            if (!refRow) {
              throw new Error(`INVALID_CONTESTED_BY_CARD_ID:${item.card_id}`);
            }
          }
          fields.push("contested_by = ?");
          params.push(JSON.stringify(normalized));
        } else {
          fields.push("contested_by = ?");
          params.push(null);
        }
      }

      if (fields.length === 0) return existing;
      params.push(cid, existing.truth_status);
      const updated = db.prepare(`UPDATE insight_cards SET ${fields.join(", ")} WHERE card_id = ? AND truth_status = ? RETURNING *`).get(...params);
      if (!updated) throw new Error("STALE_CARD_TRUTH");
      return updated;
    },

    recordCardUse(card_id) {
      const cid = String(card_id || "").trim();
      if (!cid) return null;
      return stmts.recordCardUse.get(cid) || null;
    },

    recordCardUsage(cardIds, usedAtIso = new Date().toISOString()) {
      const distinctIds = [...new Set((Array.isArray(cardIds) ? cardIds : [cardIds])
        .map((id) => String(id || "").trim())
        .filter(Boolean))];
      const usedAt = typeof usedAtIso === "string" && usedAtIso.trim()
        ? usedAtIso.trim()
        : new Date().toISOString();
      if (Number.isNaN(Date.parse(usedAt))) {
        throw new Error(`INVALID_USED_AT_ISO:${usedAtIso}`);
      }
      const empty = {
        updatedCount: 0,
        updatedCardIds: [],
        rows: [],
        usedAt,
        skipped: distinctIds.length === 0,
      };
      if (distinctIds.length === 0) return empty;

      try {
        db.exec("BEGIN IMMEDIATE;");
        const update = db.prepare(`
          UPDATE insight_cards
          SET use_count = COALESCE(use_count, 0) + 1,
              last_used_at = ?
          WHERE card_id = ?
          RETURNING *
        `);
        const rows = [];
        for (const cardId of distinctIds) {
          const row = update.get(usedAt, cardId);
          if (row) rows.push(row);
        }
        db.exec("COMMIT;");
        return {
          updatedCount: rows.length,
          updatedCardIds: rows.map((row) => row.card_id),
          rows,
          usedAt,
          skipped: false,
        };
      } catch (err) {
        try { db.exec("ROLLBACK;"); } catch {}
        if (isReadOnlySqliteError(err)) {
          return { ...empty, skipped: true, reason: "read_only" };
        }
        throw err;
      }
    },

    archiveExpiredFastCards({ nowMs = Date.now(), maxAgeDays = 90 } = {}) {
      const cutoffIso = new Date(Number(nowMs) - Number(maxAgeDays) * 86400_000).toISOString();
      // CRITICAL DOMAIN RULE: Archive ONLY volatility='fast' cards older than maxAgeDays with use_count=0.
      // Foundational cards are NEVER auto-archived by age alone (they can still become contested/superseded by evidence).
      db.exec("BEGIN IMMEDIATE;");
      try {
        const rows = db.prepare(`
          UPDATE insight_cards AS ic SET truth_status = 'archived'
          WHERE volatility = 'fast' AND truth_status = 'active' AND use_count = 0
            AND julianday(COALESCE((SELECT posted_at FROM posts WHERE post_pk = ic.post_pk), extracted_at)) < julianday(?)
          RETURNING card_id
        `).all(cutoffIso);
        db.exec("COMMIT;");
        return { archivedCount: rows.length, archivedCardIds: rows.map(r => r.card_id), cutoffIso };
      } catch (err) {
        try { db.exec("ROLLBACK;"); } catch {}
        throw err;
      }
    },

    recordExtractionAttempt({ post_pk, model_used, accepted_count = 0, rejected_count = 0, status = "ok" }) {
      stmts.upsertAttempt.run(Number(post_pk), String(model_used || "unknown"), Number(accepted_count) || 0, Number(rejected_count) || 0, status);
    },

    upsertEmbedding({ entity_key, doc_kind, doc_pk, model = "gemini-embedding-2", values, content_sha256 }) {
      const normalized = l2NormalizeFloat32(values);
      stmts.upsertEmbedding.run(
        entity_key,
        doc_kind,
        String(doc_pk),
        model,
        normalized.length,
        float32ToBuffer(normalized),
        content_sha256
      );
      invalidateVectorIndex();
    },

    getSourceSlugsForCorpus(corpus) {
      const spec = normalizeCorpusSpec(corpus);
      if (!spec) return null;
      const rows = db.prepare("SELECT slug, folder_tag FROM sources").all()
        .filter(row => normalizeFolder(row.folder_tag) === spec.folderTag);
      const slugs = new Set(rows.map((r) => String(r.slug)));
      for (const s of spec.extraSlugs || []) {
        const exists = db.prepare("SELECT slug FROM sources WHERE slug = ?").get(s);
        if (exists) slugs.add(String(exists.slug));
      }
      return [...slugs];
    },

    searchFts(rawQuery, { limit = 15, sourceSlug = null, corpus = null, docKinds = null, stemMorphology = false, publicOnly = false, days = null, nowMs = Date.now() } = {}) {
      const ftsQ = sanitizeFtsQuery(rawQuery, { stemMorphology });
      if (!ftsQ) return [];
      const corpusSlugs = corpus ? this.getSourceSlugsForCorpus(corpus) : null;
      if (corpusSlugs && corpusSlugs.length === 0) return [];
      const clauses = ["vault_fts MATCH ?"];
      const params = [ftsQ];
      if (sourceSlug) {
        if (corpusSlugs && !corpusSlugs.includes(sourceSlug)) return [];
        clauses.push("source_slug = ?");
        params.push(sourceSlug);
      } else if (corpusSlugs) {
        clauses.push(`source_slug IN (${corpusSlugs.map(() => "?").join(",")})`);
        params.push(...corpusSlugs);
      }
      if (Array.isArray(docKinds) && docKinds.length > 0) {
        clauses.push(`doc_kind IN (${docKinds.map(() => "?").join(",")})`);
        params.push(...docKinds);
      }
      appendFtsScopeClauses(clauses, params, Boolean(publicOnly), computeDaysCutoffIso(days, nowMs));
      params.push(Number(limit) || 15);
      const sql = `
        SELECT entity_key, doc_kind, source_slug, title_text,
               snippet(vault_fts, 4, '[', ']', '...', 28) AS snippet,
               bm25(vault_fts) AS bm25_score
        FROM vault_fts
        WHERE ${clauses.join(" AND ")}
        ORDER BY bm25_score ASC
        LIMIT ?
      `;
      return db.prepare(sql).all(...params);
    },

    searchVectors(queryValues, { limit = 15, docKinds = null, minCosine = 0, perCorpusQuota = 0, publicOnly = false, cutoffIso = null } = {}) {
      const index = getVectorIndex();
      return scanVectorIndex(index, queryValues, { limit, docKinds, minCosine, perCorpusQuota, publicOnly, cutoffIso });
    },

    hasEntityCooccurrence(parts, { publicOnly = false, days = null, nowMs = Date.now() } = {}) {
      const clean = (Array.isArray(parts) ? parts : [])
        .map((p) => String(p || "").replace(/[^\p{L}\p{N}_]+/gu, "").trim())
        .filter((p) => p.length >= 1);
      if (clean.length === 0) return true;
      const expr = clean.map((p) => `"${p.replace(/"/g, "")}"`).join(" AND ");
      const clauses = ["vault_fts MATCH ?"];
      const params = [expr];
      appendFtsScopeClauses(clauses, params, Boolean(publicOnly), computeDaysCutoffIso(days, nowMs));
      try {
        const row = db.prepare(`SELECT 1 FROM vault_fts WHERE ${clauses.join(" AND ")} LIMIT 1`).get(...params);
        return Boolean(row);
      } catch {
        return true;
      }
    },

    getVectorByEntityKey(entityKey) {
      const index = getVectorIndex();
      for (const group of index.groups.values()) {
        const row = group.keyToRow?.get(entityKey);
        if (row !== undefined) {
          const offset = row * group.dims;
          return group.packed.subarray(offset, offset + group.dims);
        }
      }
      return null;
    },

    cosineBetweenEntityKeys(keyA, keyB) {
      if (keyA === keyB) return 1;
      const va = this.getVectorByEntityKey(keyA);
      const vb = this.getVectorByEntityKey(keyB);
      if (!va || !vb || va.length !== vb.length) return null;
      let dot = 0;
      for (let i = 0; i < va.length; i += 1) dot += va[i] * vb[i];
      return dot;
    },

    hybridSearch(rawQuery, queryVector = null, { limit = 15, sourceSlug = null, corpus = null, docKinds = null, minSemanticScore = DEFAULT_MIN_SEMANTIC_SCORE, minCosine = null, includeArchived = false, wideVecLimit = null, perCorpusQuota = 0, excludeBoilerplate = false, stemMorphology = false, publicOnly = false, days = null, nowMs = Date.now() } = {}) {
      const lim = Number(limit) || 15;
      const onlyPublic = Boolean(publicOnly);
      const cutoffIso = computeDaysCutoffIso(days, nowMs);
      const effectiveMinCosine = resolveEffectiveMinCosine(minCosine, minSemanticScore);
      const corpusSlugs = corpus ? this.getSourceSlugsForCorpus(corpus) : null;
      if (corpusSlugs && corpusSlugs.length === 0) return [];
      const corpusSlugSet = corpusSlugs ? new Set(corpusSlugs) : null;
      if (sourceSlug && corpusSlugSet && !corpusSlugSet.has(sourceSlug)) return [];
      const effectiveKinds = Array.isArray(docKinds) && docKinds.length > 0 ? docKinds : null;

      const ftsScope = { sourceSlug, corpus, stemMorphology, publicOnly: onlyPublic, days, nowMs };
      const { ftsCardHits, ftsOtherHits } = collectHybridFtsCandidates(this, rawQuery, lim, effectiveKinds, ftsScope);
      const { vecLimit, effQuota } = resolveVectorLimitAndQuota({ lim, sourceSlug, corpusSlugSet, wideVecLimit, perCorpusQuota });
      const vecHits = queryVector ? this.searchVectors(queryVector, { limit: vecLimit, docKinds: effectiveKinds, minCosine: effectiveMinCosine, perCorpusQuota: effQuota, publicOnly: onlyPublic, cutoffIso }) : [];
      const k = 60;
      const merged = new Map();

      const addFtsRank = (hits, weight = 1.0) => {
        hits.forEach((hit, idx) => {
          const rec = merged.get(hit.entity_key) || {
            entity_key: hit.entity_key,
            doc_kind: hit.doc_kind,
            source_slug: hit.source_slug,
            score: 0,
            snippet: hit.snippet,
            title_text: hit.title_text,
          };
          rec.score += weight / (k + idx + 1);
          rec.fts_rank = rec.fts_rank != null ? Math.min(rec.fts_rank, idx + 1) : idx + 1;
          merged.set(hit.entity_key, rec);
        });
      };

      // Fuse lexical and semantic candidates with equal-rank RRF weights; cosine breaks exact rank ties.
      addFtsRank(ftsCardHits, 1.0);
      addFtsRank(ftsOtherHits, 1.0);

      vecHits.forEach((hit, idx) => {
        const rec = merged.get(hit.entity_key) || {
          entity_key: hit.entity_key,
          doc_kind: hit.doc_kind,
          source_slug: null,
          score: 0,
          snippet: "",
          title_text: "",
        };
        rec.score += 1 / (k + idx + 1);
        rec.vec_rank = idx + 1;
        rec.cosine = Number(hit.cosine.toFixed(4));
        merged.set(hit.entity_key, rec);
      });

      const filterOpts = { sourceSlug, corpusSlugSet, includeArchived, excludeBoilerplate, cutoffIso };
      const hydrated = [...merged.values()]
        .sort((a, b) => (b.score - a.score) || ((Number(b.cosine) || 0) - (Number(a.cosine) || 0)))
        .map((item) => this.hydrateEntity(item, { publicOnly: onlyPublic }))
        .filter((item) => passesHydratedFilters(item, filterOpts));

      return hydrated.slice(0, lim).map((item) => ({
        ...item,
        score: Number(item.score.toFixed(6)),
      }));
    },

    hydrateEntity(item, { publicOnly = false } = {}) {
      const sep = String(item?.entity_key || "").indexOf(":");
      if (sep <= 0) return publicOnly ? null : item;
      const kind = item.entity_key.slice(0, sep);
      const rawId = item.entity_key.slice(sep + 1);
      if (kind === "post") return hydratePost(item, rawId, publicOnly);
      if (kind === "comment") return hydrateComment(item, rawId, publicOnly);
      if (kind === "card") return hydrateCard(item, rawId, publicOnly);
      if (kind === "idea") return hydrateIdea(item, rawId, publicOnly);
      return publicOnly ? null : item;
    },

    canonicalizeNearDuplicateCards({ crossChannelThreshold = 0.92, sameChannelThreshold = 0.965, dryRun = false } = {}) {
      const cards = db.prepare(`
        SELECT c.card_id, c.source_id, c.post_pk, c.truth_status, c.model_used,
               c.signal_score, c.title, c.verbatim_quote, c.concrete_mechanism,
               c.original_permalink, s.slug AS source_slug, e.vector_f32, e.dims
        FROM insight_cards c
        JOIN sources s ON s.source_id = c.source_id
        JOIN vault_embeddings e ON e.entity_key = ('card:' || c.card_id)
        WHERE c.truth_status IN ('active', 'contested')
        ORDER BY c.card_id ASC
      `).all();
      const n = cards.length;
      if (n === 0) return { scanned: 0, clusters: 0, collapsed: 0, cross_channel_clusters: 0, same_channel_clusters: 0, dryRun };

      const dims = cards[0].dims;
      const vecs = new Float32Array(n * dims);
      for (let i = 0; i < n; i += 1) {
        const b = cards[i].vector_f32;
        const f = new Float32Array(b.buffer, b.byteOffset, dims);
        vecs.set(f, i * dims);
      }

      const parent = Int32Array.from({ length: n }, (_, i) => i);
      const find = (x) => {
        while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
      };
      const union = (a, b) => {
        const ra = find(a), rb = find(b);
        if (ra !== rb) parent[rb] = ra;
      };

      for (let i = 0; i < n; i += 1) {
        const bi = i * dims;
        const ci = cards[i];
        const qi = String(ci.verbatim_quote || "").trim().toLowerCase();
        for (let j = i + 1; j < n; j += 1) {
          const bj = j * dims;
          let dot = 0;
          for (let d = 0; d < dims; d += 1) dot += vecs[bi + d] * vecs[bj + d];
          const cj = cards[j];
          const sameSource = ci.source_slug === cj.source_slug;
          const exactQuote = qi.length >= 24 && qi === String(cj.verbatim_quote || "").trim().toLowerCase();
          // Protect distinct SHAD video lectures from false merging across different lectures
          const isShad = ci.source_slug === "shad_lectures" && cj.source_slug === "shad_lectures";
          const qualifies = isShad
            ? (ci.post_pk === cj.post_pk && (dot >= sameChannelThreshold || exactQuote))
            : sameSource
              ? (dot >= sameChannelThreshold || exactQuote)
              : (dot >= crossChannelThreshold || exactQuote);
          if (qualifies) union(i, j);
        }
      }

      const clustersMap = new Map();
      for (let i = 0; i < n; i += 1) {
        const root = find(i);
        if (!clustersMap.has(root)) clustersMap.set(root, []);
        clustersMap.get(root).push(i);
      }

      const modelRank = (m) => (m === "gemini-4-neon" ? 3 : m === "gemini-4-hydrogen" ? 2 : 1);
      const multiClusters = [...clustersMap.values()].filter((g) => g.length > 1);
      const updates = [];
      let collapsed = 0;

      for (const idxs of multiClusters) {
        const members = idxs.map((idx) => ({ idx, card: cards[idx] }));
        members.sort((a, b) => {
          const ac = a.card.truth_status === "contested" ? 1 : 0;
          const bc = b.card.truth_status === "contested" ? 1 : 0;
          if (bc !== ac) return bc - ac;
          const am = modelRank(a.card.model_used), bm = modelRank(b.card.model_used);
          if (bm !== am) return bm - am;
          if ((b.card.signal_score || 0) !== (a.card.signal_score || 0)) return (b.card.signal_score || 0) - (a.card.signal_score || 0);
          const al = String(a.card.concrete_mechanism || "").length, bl = String(b.card.concrete_mechanism || "").length;
          if (bl !== al) return bl - al;
          return a.card.card_id.localeCompare(b.card.card_id);
        });
        const canon = members[0];
        const evidence = members.map((m) => ({
          card_id: m.card.card_id,
          source_slug: m.card.source_slug,
          permalink: m.card.original_permalink,
        }));
        updates.push({
          card_id: canon.card.card_id,
          canonical_card_id: null,
          corroboration_count: members.length,
          evidence_sources_json: JSON.stringify(evidence),
        });
        for (const dup of members.slice(1)) {
          // Never hide a second contested card behind canonicalization
          if (dup.card.truth_status === "contested") continue;
          updates.push({
            card_id: dup.card.card_id,
            canonical_card_id: canon.card.card_id,
            corroboration_count: members.length,
            evidence_sources_json: JSON.stringify(evidence),
          });
          collapsed += 1;
        }
      }

      if (!dryRun) {
        db.exec("BEGIN IMMEDIATE;");
        try {
          db.prepare("UPDATE insight_cards SET canonical_card_id = NULL, corroboration_count = 1, evidence_sources_json = '[]'").run();
          const upd = db.prepare("UPDATE insight_cards SET canonical_card_id = ?, corroboration_count = ?, evidence_sources_json = ? WHERE card_id = ?");
          for (const u of updates) {
            upd.run(u.canonical_card_id, u.corroboration_count, u.evidence_sources_json, u.card_id);
          }
          db.exec("COMMIT;");
        } catch (err) {
          try { db.exec("ROLLBACK;"); } catch {}
          throw err;
        }
      }
      return {
        scanned: n,
        clusters: multiClusters.length,
        collapsed,
        cross_channel_clusters: multiClusters.filter((g) => new Set(g.map((i) => cards[i].source_slug)).size > 1).length,
        same_channel_clusters: multiClusters.filter((g) => new Set(g.map((i) => cards[i].source_slug)).size === 1).length,
        dryRun,
      };
    },

    getThread(slug, msgId) {
      const src = this.getSourceBySlug(slug);
      if (!src) return null;
      const post = db.prepare(`SELECT * FROM posts WHERE source_id = ? AND msg_id = ?`).get(src.source_id, Number(msgId));
      if (!post) return null;
      const comments = db.prepare(`SELECT * FROM comments WHERE post_pk = ? ORDER BY comment_msg_id ASC`).all(post.post_pk);
      const links = db.prepare(`SELECT * FROM extracted_links WHERE origin_kind = 'post' AND origin_pk = ?`).all(post.post_pk);
      const cards = db.prepare(`SELECT * FROM insight_cards WHERE post_pk = ? ORDER BY signal_score DESC`).all(post.post_pk);
      return { source: src, post, comments, links, cards };
    },

    listCards({ insightType = null, project = null, track = null, actionability = null, truthStatus = null, volatility = null, limit = 30 } = {}) {
      const clauses = ["1=1"];
      const params = [];
      if (insightType) { clauses.push("ic.insight_type = ?"); params.push(insightType); }
      if (actionability) { clauses.push("ic.actionability = ?"); params.push(actionability); }
      if (truthStatus) { clauses.push("ic.truth_status = ?"); params.push(truthStatus); }
      if (volatility) { clauses.push("ic.volatility = ?"); params.push(volatility); }
      if (project) { clauses.push("ic.projects_json LIKE ?"); params.push(`%"${project}"%`); }
      if (track) { clauses.push("ic.career_tracks_json LIKE ?"); params.push(`%"${track}"%`); }
      params.push(Number(limit) || 30);
      return db.prepare(`
        SELECT ic.*, s.slug AS source_slug, p.msg_id, p.posted_at
        FROM insight_cards ic
        JOIN sources s ON s.source_id = ic.source_id
        LEFT JOIN posts p ON p.post_pk = ic.post_pk
        WHERE ${clauses.join(" AND ")}
        ORDER BY ic.signal_score DESC, ic.extracted_at DESC
        LIMIT ?
      `).all(...params);
    },

    listTopLinks({ linkKind = null, limit = 30 } = {}) {
      const clauses = ["1=1"];
      const params = [];
      if (linkKind) { clauses.push("link_kind = ?"); params.push(linkKind); }
      params.push(Number(limit) || 30);
      return db.prepare(`
        SELECT url, domain, link_kind, COUNT(*) AS mentions, MIN(first_seen_at) AS first_seen, MAX(anchor_text) AS anchor_text
        FROM extracted_links
        WHERE ${clauses.join(" AND ")}
        GROUP BY url
        ORDER BY mentions DESC, first_seen DESC
        LIMIT ?
      `).all(...params);
    },

    listRecentLinks({ linkKinds = ["github_repo", "arxiv", "huggingface"], days = 60, limit = 2000, nowMs = Date.now() } = {}) {
      const cutoffIso = new Date(nowMs - Number(days || 60) * 86400_000).toISOString();
      const kinds = Array.isArray(linkKinds) && linkKinds.length > 0 ? linkKinds : ["github_repo", "arxiv", "huggingface"];
      const placeholders = kinds.map(() => "?").join(",");
      return db.prepare(`
        SELECT l.url, l.domain, l.link_kind, l.anchor_text,
               p.post_pk, p.msg_id, p.permalink, p.posted_at,
               s.slug AS source_slug, s.source_kind
        FROM extracted_links l
        JOIN posts p ON l.origin_kind = 'post' AND l.origin_pk = p.post_pk
        JOIN sources s ON s.source_id = p.source_id
        WHERE l.link_kind IN (${placeholders})
          AND COALESCE(p.posted_at, '') >= ?
        ORDER BY p.posted_at DESC
        LIMIT ?
      `).all(...kinds, cutoffIso, Number(limit) || 2000);
    },

    addIdea(idea) {
      const row = stmts.insertIdea.get(
        idea.source || "cli",
        idea.source_ref || null,
        idea.project_slug || "general",
        idea.category || "idea",
        idea.status || "inbox",
        idea.priority || "P2",
        sanitizeUntrustedText(idea.title),
        sanitizeUntrustedText(idea.verbatim_text),
        JSON.stringify(idea.tags || []),
        JSON.stringify(idea.links || []),
        sanitizeUntrustedText(idea.notes || "")
      );
      indexFts(`idea:${row.idea_id}`, "idea", row.project_slug, row.title, `${row.verbatim_text}\n${row.notes}`, (idea.links || []).join(" "));
      return row;
    },

    listIdeas({ status = null, project = null, category = null, limit = 100 } = {}) {
      const clauses = ["1=1"];
      const params = [];
      if (status) { clauses.push("status = ?"); params.push(status); }
      if (project) { clauses.push("project_slug = ?"); params.push(project); }
      if (category) { clauses.push("category = ?"); params.push(category); }
      params.push(Number(limit) || 100);
      return db.prepare(`
        SELECT * FROM ideas
        WHERE ${clauses.join(" AND ")}
        ORDER BY CASE priority WHEN 'P0' THEN 0 WHEN 'P1' THEN 1 WHEN 'P2' THEN 2 ELSE 3 END, updated_at DESC
        LIMIT ?
      `).all(...params);
    },

    updateIdea(ideaId, patch) {
      const fields = [];
      const params = [];
      for (const key of ["status", "priority", "project_slug", "category", "notes", "title"]) {
        if (patch[key] !== undefined) {
          fields.push(`${key} = ?`);
          params.push(sanitizeUntrustedText(patch[key]));
        }
      }
      if (fields.length === 0) return null;
      fields.push(`updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')`);
      params.push(Number(ideaId));
      const row = db.prepare(`UPDATE ideas SET ${fields.join(", ")} WHERE idea_id = ? RETURNING *`).get(...params);
      if (row) {
        indexFts(`idea:${row.idea_id}`, "idea", row.project_slug, row.title, `${row.verbatim_text}\n${row.notes}`, "");
      }
      return row;
    },

    exportIdeasMarkdown(outPath) {
      const rows = this.listIdeas({ limit: 500 });
      const lines = [
        "# Zero-Loss Idea & Skill-Gap Vault",
        "",
        `> Exported: ${new Date().toISOString()} · Total items: ${rows.length}`,
        "",
      ];
      for (const status of ["active", "inbox", "parked", "done", "archived"]) {
        const subset = rows.filter((r) => r.status === status);
        if (subset.length === 0) continue;
        lines.push(`## ${status.toUpperCase()} (${subset.length})`, "");
        for (const r of subset) {
          const tags = safeJsonParseArray(r.tags_json);
          lines.push(`### #${r.idea_id} [${r.priority}] [${r.category}] (${r.project_slug}) — ${r.title}`);
          if (tags.length) lines.push(`- **Tags:** ${tags.join(", ")}`);
          if (r.source_ref) lines.push(`- **Source:** ${r.source} (${r.source_ref})`);
          lines.push(`- **Verbatim:**`, `> ${r.verbatim_text.replace(/\n/g, "\n> ")}`);
          if (r.notes) lines.push(`- **Notes:** ${r.notes}`);
          lines.push("");
        }
      }
      const md = lines.join("\n");
      if (outPath) {
        mkdirSync(dirname(outPath), { recursive: true, mode: 0o700 });
        writeFileSync(outPath, md, { encoding: "utf8", mode: 0o600 });
      }
      return md;
    },

    getStats() {
      const sourcesTotal = db.prepare(`SELECT COUNT(*) AS c FROM sources`).get().c;
      const sourcesByKind = db.prepare(`SELECT source_kind, COUNT(*) AS c FROM sources GROUP BY source_kind ORDER BY c DESC`).all();
      const postsTotal = db.prepare(`SELECT COUNT(*) AS c FROM posts`).get().c;
      const postsByTrunc = db.prepare(`SELECT truncation_state, COUNT(*) AS c FROM posts GROUP BY truncation_state`).all();
      const postsByStage = db.prepare(`SELECT ingest_stage, COUNT(*) AS c FROM posts GROUP BY ingest_stage`).all();
      const commentsTotal = db.prepare(`SELECT COUNT(*) AS c FROM comments`).get().c;
      const linksTotal = db.prepare(`SELECT COUNT(*) AS c FROM extracted_links`).get().c;
      const linksByKind = db.prepare(`SELECT link_kind, COUNT(*) AS c FROM extracted_links GROUP BY link_kind ORDER BY c DESC`).all();
      const cardsTotal = db.prepare(`SELECT COUNT(*) AS c FROM insight_cards`).get().c;
      const cardsByType = db.prepare(`SELECT insight_type, COUNT(*) AS c FROM insight_cards GROUP BY insight_type ORDER BY c DESC`).all();
      const cardsByTruthStatus = db.prepare(`SELECT truth_status, COUNT(*) AS c FROM insight_cards GROUP BY truth_status ORDER BY c DESC`).all();
      const cardsByVolatility = db.prepare(`SELECT volatility, COUNT(*) AS c FROM insight_cards GROUP BY volatility ORDER BY c DESC`).all();
      const cardsUsedCount = db.prepare(`SELECT COUNT(*) AS c FROM insight_cards WHERE COALESCE(use_count, 0) > 0`).get().c;
      const cardsNeverUsedCount = db.prepare(`SELECT COUNT(*) AS c FROM insight_cards WHERE COALESCE(use_count, 0) = 0`).get().c;
      const cardUseTotal = db.prepare(`SELECT COALESCE(SUM(use_count), 0) AS c FROM insight_cards`).get().c;
      const topUsedCards = db.prepare(`
        SELECT card_id, use_count, last_used_at
        FROM insight_cards
        WHERE COALESCE(use_count, 0) > 0
        ORDER BY use_count DESC, last_used_at DESC, card_id ASC
        LIMIT 10
      `).all();
      const embeddingsTotal = db.prepare(`SELECT COUNT(*) AS c FROM vault_embeddings`).get().c;
      const embeddingsByModel = db.prepare(`SELECT model, COUNT(*) AS c FROM vault_embeddings GROUP BY model`).all();
      const embeddingsByKind = db.prepare(`SELECT doc_kind, COUNT(*) AS c FROM vault_embeddings GROUP BY doc_kind`).all();
      const ideasByStatus = db.prepare(`SELECT status, COUNT(*) AS c FROM ideas GROUP BY status`).all();
      const lastSyncedAt = db.prepare(`SELECT MAX(last_synced_at) AS ts FROM sources`).get().ts || null;
      return {
        sourcesTotal,
        sourcesByKind: Object.fromEntries(sourcesByKind.map((r) => [r.source_kind, r.c])),
        postsTotal,
        postsByTrunc: Object.fromEntries(postsByTrunc.map((r) => [r.truncation_state, r.c])),
        postsByStage: Object.fromEntries(postsByStage.map((r) => [r.ingest_stage, r.c])),
        commentsTotal,
        linksTotal,
        linksByKind: Object.fromEntries(linksByKind.map((r) => [r.link_kind, r.c])),
        cardsTotal,
        cardsByType: Object.fromEntries(cardsByType.map((r) => [r.insight_type, r.c])),
        cardsByTruthStatus: Object.fromEntries(cardsByTruthStatus.map((r) => [r.truth_status, r.c])),
        cardsByVolatility: Object.fromEntries(cardsByVolatility.map((r) => [r.volatility, r.c])),
        cardsUsedCount,
        cardsNeverUsedCount,
        cardUseTotal,
        topUsedCards,
        embeddingsTotal,
        embeddingsByModel: Object.fromEntries(embeddingsByModel.map((r) => [r.model, r.c])),
        embeddingsByKind: Object.fromEntries(embeddingsByKind.map((r) => [r.doc_kind, r.c])),
        ideasByStatus: Object.fromEntries(ideasByStatus.map((r) => [r.status, r.c])),
        lastSyncedAt,
      };
    },
  };
}
