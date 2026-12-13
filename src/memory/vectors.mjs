import { createHash } from "node:crypto";
import { buildOrderedVectorIndex, closeVectorIndex, float32ToBuffer, l2NormalizeFloat32, scanVectorIndex } from "../vault/store.mjs";
import { PROJECTS, identifier } from "./policy.mjs";

export const LOCAL_MODEL = "local-subword-192-v1";

// Signed projections of words and character trigrams. These capture spelling overlap.
// A learned embedding always has a separate space, even with the same dimensions.
export function localEmbedding(text) {
  const out = new Float32Array(192);
  const words = text.slice(0, 8192).toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  function project(word, start, end, weight) {
    let h = 2166136261;
    for (let i = start; i < end; i++) h = Math.imul(h ^ word.charCodeAt(i), 16777619);
    for (let n = 0; n < 4; n++) {
      h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
      out[(h >>> 1) % out.length] += (h & 1) ? weight : -weight;
    }
  }
  for (const word of words) {
    project(word, 0, word.length, 1);
    for (let i = 2; i < word.length; i++) project(word, i - 2, i + 1, 0.24);
  }
  return l2NormalizeFloat32(out);
}

function normalize(values) {
  if ((!Array.isArray(values) && !(values instanceof Float32Array))
    || !values.length || values.length > 8192 || !values.every(Number.isFinite)) throw Error("INVALID_VECTOR");
  const vec = l2NormalizeFloat32(values);
  if (!vec.every(Number.isFinite) || !vec.some(Boolean)) throw Error("INVALID_VECTOR");
  return vec;
}

export function importedEmbedding(input) {
  if (input === undefined) return null;
  if (!input || input.model === LOCAL_MODEL) throw Error("INVALID_VECTOR_MODEL");
  const model = identifier(input.model);
  const bytes = float32ToBuffer(normalize(input.values));
  return { model, bytes, hash: createHash("sha256").update(model).update(bytes).digest("hex") };
}

export function importedVectorWriter(db) {
  const dimension = db.prepare("SELECT dims FROM sb_vectors WHERE model=? LIMIT 1");
  const insert = db.prepare("INSERT INTO sb_vectors(model,item,dims,vector) VALUES(?,?,?,?)");
  return (id, embedding) => {
    if (embedding) {
      const { model, bytes } = embedding;
      const dims = bytes.byteLength / 4;
      const found = dimension.get(model);
      if (found && found.dims !== dims) throw Error("VECTOR_DIMENSION");
      insert.run(model, id, dims, bytes);
    }
  };
}

export function vectorWriter(db) {
  const writeImported = importedVectorWriter(db);
  const insert = db.prepare("INSERT INTO sb_vectors(model,item,dims,vector) VALUES(?,?,?,?)");
  return (item, embedding) => {
    const local = localEmbedding([item.title, item.search_context, item.text].join(" "));
    if (local.some(Boolean)) insert.run(LOCAL_MODEL, item.id, local.length, float32ToBuffer(local));
    writeImported(item.id, embedding);
  };
}

export function vectorReader(db, project, eligibility) {
  // SQLite prefers the unique ID index even though that requires a second
  // read of each source body. Pin the covering index only on stores with
  // the ID first. Older v4 files use the planner's original lookup.
  const byId = db.prepare("SELECT 1 FROM pragma_index_info('sb_scope') WHERE seqno=0 AND name='id'").get();
  const lookup = byId ? " INDEXED BY sb_scope" : "";
  // Join by unique item ID before testing the allowlist. An IN-only predicate
  // can make SQLite probe the covering index once per configured project.
  const projects = JSON.stringify(project === "all" ? PROJECTS : [project]);
  const scope = `FROM sb_vectors v JOIN sb_items i${lookup} ON v.item=i.id
    WHERE v.model=? AND (i.project='shared' OR i.project IN (SELECT value FROM json_each(?))) AND i.visibility='public'`;
  const shape = db.prepare("SELECT count(*) AS count,min(v.dims) AS dims " + scope);
  const rows = db.prepare("SELECT v.item,v.vector,v.dims " + scope + " ORDER BY v.item");
  const stamp = db.prepare("SELECT total_changes() AS local, data_version AS external FROM pragma_data_version");
  let version, index, model;
  function* unpack(space) {
    for (const r of rows.iterate(space, projects)) {
      yield { entity_key: r.item, doc_kind: "item", doc_pk: r.item,
        vector: new Float32Array(r.vector.buffer, r.vector.byteOffset, r.dims) };
    }
  }
  function load(space) {
    const next = stamp.get();
    if (model !== space || version?.local !== next.local || version?.external !== next.external) {
      closeVectorIndex(index);
      index = version = model = undefined;
      // Keep sizing and iteration on one WAL snapshot, even if another
      // connection appends records while this process is loading vectors.
      db.exec("SAVEPOINT sb_vector_load");
      try {
        const { count, dims } = shape.get(space, projects);
        index = buildOrderedVectorIndex(unpack(space), count, dims);
      } finally {
        db.exec("RELEASE sb_vector_load");
      }
      version = next;
      model = space;
    }
    return index;
  }
  function preload(model = LOCAL_MODEL) {
    const { rowCount } = load(identifier(model));
    if (model !== LOCAL_MODEL && !rowCount) throw Error("UNKNOWN_VECTOR_MODEL");
    return rowCount;
  }
  function scan(query, clock, queryVector, limit, duringScan) {
    const space = queryVector === undefined ? LOCAL_MODEL : identifier(queryVector?.model);
    const vector = queryVector === undefined ? localEmbedding(query) : normalize(queryVector.values);
    const packed = load(space);
    if (space !== LOCAL_MODEL && !packed.rowCount) throw Error("UNKNOWN_VECTOR_MODEL");
    if (packed.rowCount && !packed.groups.has(vector.length)) throw Error("VECTOR_DIMENSION");
    const eligible = eligibility(clock);
    const hits = scanVectorIndex(packed, vector, {
      minCosine: space === LOCAL_MODEL ? 0.26 : 0.60, limit, duringScan,
      allowKey: id => !!eligible.get({ ...clock, id }),
    });
    return { space, hits };
  }
  return { scan, preload, close: () => closeVectorIndex(index) };
}
