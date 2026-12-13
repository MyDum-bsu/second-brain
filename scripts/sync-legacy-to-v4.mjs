#!/usr/bin/env node
import { createHash } from "node:crypto";
import { statSync } from "node:fs";
import { resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import { parse, safeError, settings } from "../src/agent/options.mjs";
import { projectLegacy } from "../src/memory/migrate.mjs";
import { dataOnly, hash, normalizeRecord } from "../src/memory/policy.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { importedEmbedding, importedVectorWriter, LOCAL_MODEL } from "../src/memory/vectors.mjs";

const vectorHash = (model, bytes) => createHash("sha256").update(model).update(bytes).digest("hex");

// The source has neither a change log nor a reliable monotone timestamp for
// edits. Compare public projections, including links and independently arriving
// embeddings. Keep only digests and the immutable head ID in the target.
function apply(source, memory) {
  const { db } = memory;
  db.exec(`CREATE INDEX IF NOT EXISTS sb_source_time ON sb_items(source,event_time,id);
    CREATE INDEX IF NOT EXISTS sb_vector_item ON sb_vectors(item);
    CREATE TABLE IF NOT EXISTS sb_legacy_heads(
      legacy_id TEXT PRIMARY KEY, item TEXT UNIQUE NOT NULL REFERENCES sb_items(id),
      document_hash TEXT NOT NULL, vector_hash TEXT
    ) STRICT, WITHOUT ROWID;`);
  const lookup = db.prepare("SELECT * FROM sb_legacy_heads WHERE legacy_id=?");
  const save = db.prepare(`INSERT INTO sb_legacy_heads VALUES(?,?,?,?)
    ON CONFLICT(legacy_id) DO UPDATE SET item=excluded.item,
      document_hash=excluded.document_hash,vector_hash=excluded.vector_hash`);
  const existing = db.prepare(`SELECT id,project,kind,source,ref,available_at,valid_from,fingerprint
    FROM sb_items WHERE id=?`);
  const vector = db.prepare("SELECT model,vector FROM sb_vectors WHERE item=? AND model<>?");
  const remove = db.prepare("DELETE FROM sb_vectors WHERE item=? AND model<>?");
  const writeVector = importedVectorWriter(db);
  const revisions = new Map();
  const result = { inserted: 0, updated: 0, unchanged: 0, vectors: 0, removed_vectors: 0 };
  const now = new Date().toISOString();

  function inspect(row) {
    // Collector upserts refresh updated_at even on identical content. Keep
    // explicit edit/extraction clocks, and propagate material parent changes
    // through the dependency graph instead of hashing inherited timestamps.
    const { embedding, available_at, ...document } = row;
    const digest = hash(JSON.stringify(document));
    const stamp = embedding ? vectorHash(embedding.model, embedding.values) : null;
    const cached = lookup.get(row.id);
    if (cached && cached.document_hash === digest && cached.vector_hash === stamp) {
      return { row, digest, stamp, cached, current: cached.item, changed: false };
    }
    const old = existing.get(cached?.item ?? row.id);
    if (old && (old.project !== "shared" || old.kind !== row.kind || old.source !== row.source || old.ref !== row.ref)) {
      throw Error("LEGACY_ID_COLLISION");
    }
    let changed = cached?.document_hash !== digest;
    let vectorChanged = embedding && cached?.vector_hash !== stamp;
    if (!cached && old) {
      // Bootstrap an existing cutover. Its immutable fingerprint combines
      // the normalized document with the imported vector at migration time.
      const prior = vector.get(old.id, LOCAL_MODEL);
      const priorHash = prior ? vectorHash(prior.model, prior.vector) : null;
      const observed = old.available_at < row.published_at ? row.published_at : old.available_at;
      const base = normalizeRecord({ ...row, available_at: observed }, "shared").fingerprint;
      changed = old.fingerprint !== (priorHash ? hash(base + priorHash) : base);
      if (row.declared_at > old.available_at) changed = true;
      vectorChanged = embedding && priorHash !== importedEmbedding(embedding).hash;
    }
    return { row, digest, stamp, cached, current: old?.id, changed, vectorChanged };
  }

  function revise(entry) {
    const { row, current } = entry;
    if (!current || revisions.has(row.id)) return;
    const previous = existing.get(current);
    // Never infer that a same-second edit or a clock rollback was known
    // earlier. Preserve the original event date for source/date filters.
    if (row.available_at <= previous.available_at) row.available_at = [previous.available_at, now].sort().at(-1);
    // A corrected observation keeps its event interval. Retire the old
    // version over that interval only once this correction is known.
    const effective = [previous.valid_from, row.valid_from].sort().at(-1);
    const id = "revision:" + hash(JSON.stringify([current, entry.digest, effective]));
    if (existing.get(id)) throw Error("LEGACY_ID_COLLISION");
    revisions.set(row.id, { id, current, effective, available: row.available_at });
  }

  const head = id => revisions.get(id)?.id ?? lookup.get(id)?.item ?? id;
  function inherit(row, pending) {
    const before = row.available_at;
    for (const edge of row.edges) {
      if (edge.relation !== "depends_on") continue;
      const time = pending?.get(edge.to)?.available_at ?? revisions.get(edge.to)?.available
        ?? existing.get(head(edge.to))?.available_at;
      if (time > row.available_at) row.available_at = time;
    }
    const revision = revisions.get(row.id);
    if (revision) revision.available = row.available_at;
    return before !== row.available_at;
  }

  function* emit(entry) {
    const { row, current, digest, stamp, cached, vectorChanged } = entry;
    const revision = revisions.get(row.id);
    const item = revision?.id ?? current ?? row.id;
    if (!current || revision) {
      if (current) result.updated++;
      else result.inserted++;
      if (row.embedding) result.vectors++;
      inherit(row);
      const edges = row.edges.map(edge => ({ ...edge, to: head(edge.to) }));
      yield { ...row, id: item, edges };
    } else {
      result.unchanged++;
      if (vectorChanged) {
        result.removed_vectors += remove.run(item, LOCAL_MODEL).changes;
        writeVector(item, importedEmbedding(row.embedding));
        result.vectors++;
      }
      if (cached && !vectorChanged) return;
    }
    save.run(row.id, item, digest, stamp);
  }

  function* delta(rows) {
    // Parents precede replies and summaries. Only inter-card links can
    // reference a later row, so defer those until all heads are known.
    const pending = [], dependents = new Map();
    for (const row of rows) {
      const entry = inspect(row);
      if (entry.changed || row.edges.some(e => revisions.has(e.to))) revise(entry);
      const refs = row.edges.filter(e => e.to.startsWith("card:"));
      if (!refs.length) yield* emit(entry);
      else {
        pending.push(entry);
        for (const { to } of refs) {
          if (!dependents.has(to)) dependents.set(to, []);
          dependents.get(to).push(entry);
        }
      }
    }
    // Map iteration also visits newly appended revisions, including chains.
    for (const key of revisions.keys()) for (const entry of dependents.get(key) ?? []) revise(entry);
    // Prior corrections can be observable later than their legacy clocks.
    // Propagate these times through forward references before writing cards.
    const writing = new Map();
    for (const { row, current } of pending) if (!current || revisions.has(row.id)) writing.set(row.id, row);
    let changed;
    do {
      changed = false;
      for (const row of writing.values()) if (inherit(row, writing)) changed = true;
    } while (changed);
    for (const entry of pending) yield* emit(entry);
  }

  const projection = projectLegacy(source, rows => memory.ingest(delta(rows)));
  // A new version of the same legacy object retires its predecessor
  // without granting primary authority to an unverified post or comment.
  const retire = db.prepare("INSERT INTO sb_edges VALUES(?,'supersedes',?,?,?)");
  for (const r of revisions.values()) retire.run(r.id, r.current, r.effective, r.available);
  return dataOnly({ ...result, excluded: projection.excluded });
}

export function syncLegacy({ source, target }) {
  if (!source || !target) throw Error("SOURCE_AND_TARGET_REQUIRED");
  if (!["shared", "all"].includes(settings({ db: target }).project)) throw Error("PROJECT_SCOPE");
  const a = statSync(source), b = statSync(target);
  if (a.dev === b.dev && a.ino === b.ino) throw Error("SAME_DATABASE");
  const memory = openMemory(target, { writable: true });
  try {
    // Serialize timer invocations before taking the source read snapshot.
    memory.db.exec("BEGIN IMMEDIATE");
    const legacy = new DatabaseSync(source, { readOnly: true });
    try {
      legacy.exec("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA busy_timeout=5000; BEGIN");
      const result = apply(legacy, memory);
      memory.db.exec("COMMIT");
      return result;
    } finally { legacy.close(); }
  } finally {
    if (memory.db.isTransaction) memory.db.exec("ROLLBACK");
    memory.close();
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    const { values, positionals } = parse(process.argv.slice(2), ["source", "target"]);
    if (positionals.length) throw Error("INVALID_OPTIONS");
    console.log(JSON.stringify(syncLegacy(values)));
  } catch (err) {
    console.error("sync " + safeError(err));
    process.exitCode = 1;
  }
}
