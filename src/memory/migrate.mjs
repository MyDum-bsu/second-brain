import { DatabaseSync } from "node:sqlite";
import { lstatSync, linkSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { lectureContext, legacyVectors } from "./legacy-vectors.mjs";
import { isPublicSource } from "../vault/store.mjs";
import { assertPublic, clean, instant, publicFlags, publicReference } from "./policy.mjs";
import { openMemory } from "./store.mjs";
import { withSnapshot } from "./snapshot.mjs";
export { withSnapshot };

function requireColumns(db, name, expected) {
  const columns = new Set(db.prepare("SELECT name FROM pragma_table_info(?)").all(name).map(c => c.name));
  if (!expected.every(key => columns.has(key))) throw Error("LEGACY_SCHEMA_" + name.toUpperCase());
  return columns;
}

function date(raw) {
  if (!raw) return null;
  const value = /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$/.test(raw) ? raw.replace(" ", "T") + "Z" : raw;
  try { return instant(value); } catch { return null; }
}
function latest(...dates) { return dates.filter(Boolean).sort().at(-1); }

function clocks(row, original, ...observations) {
  // A missing legacy field has a documented default. A malformed timestamp
  // gives no safe lower bound for disclosure.
  for (const key of ["published_at", "event_time", "valid_from", "valid_until", "available_at", "updated_at", "edited_at"]) {
    if (row[key] != null && !date(row[key])) return null;
  }
  const event = date(row.event_time) ?? original;
  const published = date(row.published_at) ?? original;
  const from = date(row.valid_from) ?? event, until = date(row.valid_until);
  if (!(event && published) || (until && from >= until)) return null;
  const available = latest(published, date(row.available_at), date(row.updated_at), date(row.edited_at), ...observations);
  return { event, published, available, from, until };
}

function array(text) {
  if (text == null || text === "") return [];
  try {
    const parsed = JSON.parse(text);
    if (Array.isArray(parsed)) return parsed;
  } catch {}
  return null;
}

function entities(text) {
  const refs = new Map();
  for (const m of text.matchAll(/https:\/\/(?:www\.)?(?:github\.com\/([\w.-]+\/[\w.-]+)|arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d{4,5}))/gi)) {
    const name = (m[1] ?? m[2]).replace(/\.git$|\.$/g, "");
    if (name.length < 180 && publicReference(name)) refs.set(name, { name, type: m[1] ? "repo" : "paper" });
    if (refs.size === 20) break;
  }
  return [...refs.values()];
}

function safeLink(raw, id) {
  if (!raw || !publicReference(raw)) return null;
  // Local lecture paths can contain names. Preserve a stable citation without forwarding the path.
  if (!/^https:\/\//i.test(raw)) return id;
  return raw;
}

function allowedFlags(row) {
  return (row.scope === undefined || row.scope === "public") && (row.visibility === undefined || row.visibility === "public")
    && (row.executable === undefined || row.executable === 0) && publicFlags(row)
    && (row.trust_level === undefined || row.trust_level === "DATA_ONLY");
}

function legacySource(row) {
  if (!allowedFlags(row) || !isPublicSource(row.slug, row.source_kind) || !publicReference(row.slug)
      || !/^[\w][\w.\/-]{0,255}$/.test(row.slug) || row.slug.includes("..")) return null;
  return row;
}

function publicEvidence(row) {
  try { assertPublic(row); return true; } catch { return false; }
}

function cardEvidence(card, bySlug, byLink) {
  const extra = array(card.evidence_sources_json);
  const comments = array(card.linked_comments_json);
  if (!extra || !comments || comments.length > 200) return null;
  const deps = [], linked = [];
  for (const e of extra) {
    const slug = typeof e === "string" ? e : e?.source_slug;
    if (!bySlug.has(slug) || (typeof e !== "string" && !publicEvidence(e))) return null;
    if (e.card_id) deps.push({ card: e.card_id, slug, permalink: e.permalink });
  }
  for (const c of comments) {
    if (!publicEvidence(c)) return null;
    const comment = byLink.get(c.permalink);
    if (!comment || comment.parent !== card.post_pk || (c.source_slug && c.source_slug !== comment.source)) return null;
    linked.push(comment);
  }
  return { deps, linked };
}

function eligibleCards(db, sources, posts, comments) {
  const bySlug = new Map([...sources.values()].map(s => [s.slug, s]));
  const byLink = new Map();
  for (const comment of comments.values()) {
    // A collision cannot establish which parent the extraction referred to.
    byLink.set(comment.ref, byLink.has(comment.ref) ? null : comment);
  }
  const cards = new Map();
  for (const c of db.prepare("SELECT * FROM insight_cards ORDER BY card_id").iterate()) {
    const source = sources.get(c.source_id), post = posts.get(c.post_pk);
    if (!allowedFlags(c) || !source || !post || post.source !== source.slug || c.truth_status === "archived") continue;
    const comment = c.comment_pk == null ? null : comments.get(c.comment_pk);
    if (c.comment_pk != null && (!comment || comment.parent !== c.post_pk)) continue;
    const evidence = cardEvidence(c, bySlug, byLink);
    const ref = safeLink(c.original_permalink, "card:" + c.card_id);
    const extracted = date(c.extracted_at);
    if (!evidence || !ref || !extracted) continue;
    const { deps, linked } = evidence;
    const time = clocks(c, comment?.event ?? post.event, post.available, comment?.available, extracted,
      ...linked.map(x => x.available));
    if (!time) continue;
    // A canonicalization group lists every member, including this card. Those
    // links describe similar records. They are not derivations of the text.
    const group = c.corroboration_count > 1 && deps.some(d => d.card === c.card_id);
    const requires = group ? [] : deps.filter(d => d.card !== c.card_id).map(d => d.card);
    const text = clean([c.verbatim_quote, c.concrete_mechanism, c.why_it_matters].filter(Boolean).join("\n"));
    if (text) cards.set(c.card_id, { c, deps, linked, requires, source: source.slug, ref, text, ...time });
  }
  // Public-looking summaries can inherit private citations through another summary.
  let changed;
  do {
    changed = false;
    for (const [id, card] of cards) {
      const { deps, c, requires } = card;
      if (deps.some(d => cards.get(d.card)?.source !== d.slug ||
          (d.permalink && d.permalink !== cards.get(d.card)?.c.original_permalink))
        || (c.canonical_card_id && !cards.has(c.canonical_card_id))
        || (c.truth_status === "superseded" && !cards.has(c.superseded_by))) {
        cards.delete(id);
        changed = true;
        continue;
      }
      for (const key of requires) {
        const parent = cards.get(key);
        if (parent.available > card.available) {
          card.available = parent.available;
          changed = true;
        }
      }
    }
  } while (changed);
  return cards;
}

function cardLinks(cards, receipt) {
  const links = new Map([...cards.keys()].map(id => [id, []]));
  for (const [id, { c, from, available }] of cards) {
    if (c.truth_status === "superseded") {
      const next = cards.get(c.superseded_by);
      if (!next) throw Error("LEGACY_REVISION_TARGET");
      const edge = { relation: "supersedes", to: "card:" + id };
      // Some legacy corrections point to an earlier publication. Its first joint
      // observation is the earliest defensible time for the recorded correction.
      if (next.from <= from) {
        edge.valid_from = latest(available, next.available);
        receipt.observed_revisions++;
      }
      links.get(c.superseded_by).push(edge);
    }
    for (const other of array(c.contested_by) ?? []) {
      const target = typeof other === "string" ? other : other?.card_id;
      if (target && target !== id && cards.has(target)) {
        links.get(id).push({ relation: "contradicts", to: "card:" + target });
      } else receipt.excluded.links++;
    }
  }
  return links;
}

export function projectLegacy(db, ingest) {
  requireColumns(db, "sources", ["source_id", "slug", "source_kind"]);
  requireColumns(db, "posts", ["post_pk", "source_id", "posted_at", "raw_text", "permalink"]);
  requireColumns(db, "insight_cards", ["card_id", "post_pk", "source_id", "extracted_at", "original_permalink"]);
  const has = name => db.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?").get(name);
  const receipt = { posts: 0, comments: 0, cards: 0, vectors: 0, unversioned_vectors: 0, observed_revisions: 0,
    excluded: { posts: 0, comments: 0, cards: 0, links: 0, vectors: 0 } };
  const embedding = has("vault_embeddings") ? legacyVectors(db, receipt) : undefined;
  const sources = new Map();
  for (const row of db.prepare("SELECT * FROM sources").iterate()) {
    if (legacySource(row)) sources.set(row.source_id, row);
  }
  const posts = new Map(), comments = new Map();
  function* observations() {
    for (const [kind, table, collection] of [["post", "posts", posts], ["comment", "comments", comments]]) {
      if (kind === "comment" && !has(table)) continue;
      for (const p of db.prepare(`SELECT * FROM ${table}`).iterate()) {
        const pk = kind === "post" ? p.post_pk : p.comment_pk, id = kind + ":" + pk;
        const source = sources.get(p.source_id), ref = safeLink(p.permalink, id);
        const time = clocks(p, date(p.posted_at), kind === "comment" ? posts.get(p.post_pk)?.available : null);
        const text = clean(p.raw_text ?? "");
        if (!allowedFlags(p) || !source || !ref || !time || !text || p.is_boilerplate || (kind === "comment" && !posts.has(p.post_pk))) {
          receipt.excluded[table]++;
          continue;
        }
        const course = source.folder_tag;
        const subtype = kind === "comment" ? kind : course === "SHAD" ? "video" :
          course === "shad_open_repo" ? "repo" : course === "yandex_handbook" ? "handbook" : "post";
        const lecture = subtype === "video" ? lectureContext(p.raw_text) : undefined;
        collection.set(pk, { id, source: source.slug, ...time, parent: p.post_pk, ref, lecture });
        receipt[table]++;
        yield { id, source: source.slug, ref, layer: "episodic", kind: subtype, text,
          event_time: time.event, published_at: time.published, available_at: time.available,
          declared_at: latest(date(p.available_at), date(p.edited_at)),
          valid_from: time.from, valid_until: time.until, entities: entities(text), embedding: embedding?.(id, p, lecture),
          edges: kind === "comment" ? [{ relation: "depends_on", to: "post:" + p.post_pk }] : [] };
      }
    }
    const cards = eligibleCards(db, sources, posts, comments);
    const links = cardLinks(cards, receipt);
    receipt.cards = cards.size;
    receipt.excluded.cards = db.prepare("SELECT COUNT(*) AS n FROM insight_cards").get().n - cards.size;
    for (const [key, { c, source, ref, text, event, published, from, until, available, linked, requires }] of cards) {
      const id = "card:" + key;
      const to = c.comment_pk == null ? "post:" + c.post_pk : "comment:" + c.comment_pk;
      yield { id, source, ref, layer: "semantic", kind: "card", text, title: c.title ?? "",
        search_context: c.search_context ?? "", event_time: event, published_at: published,
        available_at: available, valid_from: from, valid_until: until,
        declared_at: latest(date(c.available_at), date(c.edited_at), date(c.extracted_at)),
        volatility: c.volatility ?? "slow", authority: "primary", embedding: embedding?.(id, c, posts.get(c.post_pk).lecture), entities: entities(text),
        edges: [{ relation: "depends_on", to }, ...linked.filter(r => r.id !== to)
          .map(r => ({ relation: "depends_on", to: r.id })),
          ...requires.map(k => ({ relation: "depends_on", to: "card:" + k })), ...links.get(key)] };
    }
  }
  ingest(observations());
  return receipt;
}

export function requireNewTarget(target) {
  if (typeof target !== "string" || !target || target === ":memory:" || target.startsWith("file:") || /[?\0]/.test(target)) {
    throw Error("UNSAFE_DB_PATH");
  }
  for (const suffix of ["", "-wal", "-shm", "-journal"]) {
    if (lstatSync(target + suffix, { throwIfNoEntry: false })) throw Error("TARGET_EXISTS");
  }
}

// External-content tables can pass quick_check while their postings disagree
// with the source rows. Rank 1 also checks the indexed fields against sb_items.
export function finalizeIndex(db) {
  try { db.exec("INSERT INTO sb_fts(sb_fts) VALUES('optimize')"); }
  catch (cause) { throw Error("FAILED_SEARCH_INDEX", { cause }); }
  // Repack the staged file once, after bulk insertion. The explicit integer
  // primary key keeps FTS row IDs stable across VACUUM.
  try { db.exec("VACUUM"); }
  catch (cause) { throw Error("FAILED_COMPACTION", { cause }); }
  try {
    db.exec("INSERT INTO sb_fts(sb_fts,rank) VALUES('integrity-check',1)");
    const { segments } = db.prepare("SELECT count(DISTINCT segid) AS segments FROM sb_fts_idx").get();
    return { verified: true, segments };
  } catch (cause) {
    throw Error("FAILED_SEARCH_INDEX", { cause });
  }
}

// The caller owns the isolated snapshot. Publish the new file only after the final integrity check.
export function migrateSnapshot(file, target) {
  requireNewTarget(target);
  mkdirSync(dirname(target), { recursive: true, mode: 0o700 });
  const dir = mkdtempSync(join(dirname(target), ".sb-stage-"));
  const staged = join(dir, "memory.sqlite");
  try {
    const source = new DatabaseSync(file, { readOnly: true });
    let receipt;
    try {
      source.exec("PRAGMA query_only=ON; PRAGMA cache_size=-65536; BEGIN");
      const out = openMemory(staged, { writable: true });
      try {
        out.db.exec("PRAGMA cache_size=-65536");
        receipt = projectLegacy(source, out.ingest);
        receipt.fts = finalizeIndex(out.db);
        if (out.db.prepare("PRAGMA quick_check").get().quick_check !== "ok" ||
          out.db.prepare("PRAGMA foreign_key_check").get()) throw Error("FAILED_MIGRATION_CHECK");
        out.db.exec("PRAGMA wal_checkpoint(TRUNCATE)");
      } finally { out.close(); }
    } finally { source.close(); }
    requireNewTarget(target);
    linkSync(staged, target);
    return receipt;
  } finally { rmSync(dir, { recursive: true, force: true }); }
}

export async function migrateLegacy(source, target) {
  requireNewTarget(target);
  return withSnapshot(source, snapshot => migrateSnapshot(snapshot, target));
}
