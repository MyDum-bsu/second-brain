import { connect } from "./schema.mjs";
import { vectorReader } from "./vectors.mjs";
import { writer } from "./ingest.mjs";
import { PROJECTS, clean, dataOnly, identifier, instant, integer, scopeFor, snapshot } from "./policy.mjs";

// All reads, including FTS candidates and both endpoints of a graph traversal, share these predicates.
const allowedProjects = JSON.stringify(PROJECTS);
const baseVisibility = `i.visibility='public' AND CASE WHEN $project='all'
    THEN i.project IN (SELECT value FROM json_each($projects))
    ELSE i.project IN ('shared',$project) END
  AND i.available_at <= $known AND i.valid_from <= $at`;
const replacement = `SELECT r.src FROM sb_edges r WHERE r.dst=i.id AND r.relation='supersedes'
  AND r.valid_from <= $at AND r.available_at <= $known ORDER BY r.valid_from,r.available_at,r.src LIMIT 1`;
const active = `(i.valid_until IS NULL OR i.valid_until > $at) AND NOT EXISTS(${replacement})`;
export const currentItems = `${baseVisibility} AND ${active}`;

function filters({ source, since, until } = {}) {
  const params = {};
  if (source !== undefined) {
    const sources = Array.isArray(source) ? source : [source];
    integer(sources.length, 1, 100, "SOURCE_COUNT");
    params.sources = JSON.stringify(Array.from(sources, identifier));
  }
  if (since !== undefined) params.since = instant(since);
  if (until !== undefined) params.until = instant(until);
  if (params.since && params.until && params.since >= params.until) throw Error("INVALID_TIME_INTERVAL");
  return params;
}

// Only fixed SQL fragments are interpolated. Keep the unfiltered covering-index path intact.
function predicate(clock) {
  return (clock.sources ? " AND i.source IN (SELECT value FROM json_each($sources))" : "")
    + (clock.since ? " AND i.event_time >= $since" : "")
    + (clock.until ? " AND i.event_time < $until" : "");
}

function statements(db) {
  const cache = new Map();
  return sql => {
    if (!cache.has(sql)) cache.set(sql, db.prepare(sql));
    return cache.get(sql);
  };
}

function shape(row, at) {
  const { fingerprint, rowid, visibility, revised, ...record } = row;
  const replaced = revised && (!record.valid_until || revised <= record.valid_until);
  if (replaced) record.valid_until = revised;
  else record.superseded_by = null;
  const expired = record.valid_until && record.valid_until <= at;
  record.status = replaced ? "superseded" : expired ? "expired" : "active";
  return dataOnly(record);
}

function graphReader(db, prepare, clock) {
  const filter = predicate(clock);
  const visible = baseVisibility + filter;
  const eligible = `${visible} AND ${active}`;
  function cite(id) {
    const row = prepare(`SELECT i.*,r.src AS superseded_by,r.valid_from AS revised FROM sb_items i
      LEFT JOIN sb_edges r ON r.src=(${replacement}) AND r.dst=i.id AND r.relation='supersedes'
      WHERE i.id=$id AND ${visible}`).get({ ...clock, id: identifier(id) });
    if (!row) return null;
    const entities = prepare(`SELECT e.type,m.label AS name FROM sb_mentions m JOIN sb_entities e ON e.key=m.entity
      WHERE m.item=? ORDER BY m.entity`).all(row.id);
    return { ...shape(row, clock.at), entities: entities.map(e => ({ ...e })) };
  }

  // The active predicate guarantees that no revision or expiry can affect
  // these rows. Read all ranked candidates and their labels in one statement.
  function activeById(keys) {
    if (!keys.length) return new Map();
    integer(keys.length, 1, 120);
    const ids = JSON.stringify(keys.map(identifier));
    const records = prepare(`SELECT i.*, NULL AS superseded_by, (
      SELECT json_group_array(json_object('type',e.type,'name',m.label) ORDER BY m.entity)
      FROM sb_mentions m JOIN sb_entities e ON e.key=m.entity WHERE m.item=i.id
    ) AS labels FROM sb_items i WHERE i.id IN (SELECT value FROM json_each($ids))
      AND ${eligible}`).all({ ...clock, ids });
    return new Map(records.map(({ labels, ...row }) =>
      [row.id, { ...shape(row, clock.at), entities: JSON.parse(labels) }]));
  }

  function lexical(match, size, source) {
    if (!match) return [];
    integer(size, 1, 60);
    if (source !== undefined) {
      return prepare(`SELECT i.id FROM sb_fts JOIN sb_items i ON i.rowid=sb_fts.rowid
        WHERE sb_fts MATCH $match AND i.source=$source COLLATE NOCASE AND ${eligible}
        ORDER BY bm25(sb_fts,4,2,1),sb_fts.rowid LIMIT $size`)
        .all({ ...clock, match, source: identifier(source), size });
    }
    // A bounded sort avoids materializing the entire ranked FTS result.
    // The left join returns a null marker for each ineligible candidate.
    const candidates = prepare(`WITH hits AS MATERIALIZED (
      SELECT rowid AS row_id, bm25(sb_fts,4,2,1) AS value FROM sb_fts
      WHERE sb_fts MATCH $match ORDER BY value,row_id LIMIT $maximum
    ) SELECT i.id FROM hits LEFT JOIN sb_items i ON i.rowid=hits.row_id AND ${eligible}
      ORDER BY hits.value,hits.row_id`).all({ ...clock, match, maximum: size * 2 });
    const visible = candidates.filter(r => r.id !== null);
    if (visible.length >= size || candidates.length < size * 2) return visible.slice(0, size);
    // A crowded historical or unrelated overlay can exhaust the prefix.
    // Apply the full eligibility predicate before taking the final top k.
    return prepare(`SELECT i.id FROM sb_fts JOIN sb_items i ON i.rowid=sb_fts.rowid
      WHERE sb_fts MATCH $match AND rank MATCH 'bm25(4,2,1)' AND ${eligible}
      ORDER BY rank,sb_fts.rowid LIMIT $size`).all({ ...clock, match, size });
  }

  function resolve(entity, history, limit, offset = 0) {
    const name = clean(entity, 256, true).normalize("NFKC");
    const where = history ? visible : eligible;
    if (prepare(`SELECT 1 FROM sb_items i WHERE i.id=$name AND ${where}`).get({ ...clock, name })) return offset ? [] : [name];
    return prepare(`SELECT DISTINCT i.id, i.valid_from, i.event_time FROM sb_entities e
      JOIN sb_mentions m ON e.key=m.entity JOIN sb_items i ON m.item=i.id
      WHERE (e.key=$key OR e.name=$key) AND ${where}
      ORDER BY ${filter ? "i.event_time" : "i.valid_from"},i.id LIMIT $limit OFFSET $offset`)
      .all({ ...clock, key: name.toLowerCase(), limit, offset }).map(r => r.id);
  }

  function timelinePage(entity, { limit = 50, offset = 0 } = {}, history = true) {
    integer(limit, 1, 200);
    integer(offset, 0, Number.MAX_SAFE_INTEGER, "OFFSET");
    // Pin the page and its citations to one snapshot across concurrent sync commits.
    db.exec("SAVEPOINT sb_timeline");
    try {
      let ids;
      if (entity === undefined || entity === "" || entity === "*") {
        if (!clock.sources || !clock.since) throw Error("DIGEST_REQUIRES_SOURCE_AND_SINCE");
        ids = prepare(`SELECT i.id FROM sb_items i WHERE ${history ? visible : eligible}
          ORDER BY i.event_time,i.id LIMIT $size OFFSET $offset`)
          .all({ ...clock, size: limit + 1, offset }).map(r => r.id);
      } else ids = resolve(entity, history, limit + 1, offset);
      return { items: ids.slice(0, limit).map(cite), next_offset: ids.length > limit ? offset + limit : null };
    } finally { db.exec("RELEASE sb_timeline"); }
  }

  function timeline(entity, opts) {
    return timelinePage(entity, opts).items;
  }

  function adjacent(id, history, limit) {
    const where = history ? visible : eligible;
    return prepare(`WITH linked(id,relation,direction) AS (
      SELECT dst,relation,'out' FROM sb_edges WHERE src=$id AND valid_from<=$at AND available_at<=$known
      UNION ALL SELECT src,relation,'in' FROM sb_edges WHERE dst=$id AND valid_from<=$at AND available_at<=$known
    ) SELECT l.* FROM linked l JOIN sb_items i ON l.id=i.id WHERE ${where}
      ORDER BY l.relation,l.id LIMIT $limit`).all({ ...clock, id, limit });
  }

  function neighbors(entity, { hops = 1, limit = 20, history = false, mentions = false } = {}) {
    integer(hops, 1, 2, "HOPS");
    integer(limit, 1, 100);
    let frontier = resolve(entity, history, 100);
    const roots = new Set(frontier);
    const seen = new Set(frontier), result = [];
    for (let hop = 1; hop <= hops && frontier.length; hop++) {
      const next = [];
      for (const via of frontier) {
        const edges = adjacent(via, history, limit + seen.size);
        if (mentions) {
          edges.push(...prepare(`SELECT DISTINCT i.id,'mentions' AS relation,'shared' AS direction
            FROM sb_mentions a JOIN sb_mentions b ON a.entity=b.entity JOIN sb_items i ON b.item=i.id
            WHERE a.item=$via AND b.item<>$via AND ${eligible}
            ORDER BY i.id LIMIT $limit`).all({ ...clock, via, limit: limit + seen.size }));
        }
        for (const { id, relation, direction } of edges) {
          // Both endpoints may mention the requested entity. Emit that edge once
          // from its source while keeping the traversal frontier cycle-free.
          const internal = hop === 1 && roots.has(id) && direction === "out";
          if (seen.has(id) && !internal) continue;
          if (!internal) {
            seen.add(id);
            next.push(id);
          }
          result.push({ via, hop, relation, direction, item: cite(id) });
          if (result.length >= limit) return result;
        }
      }
      frontier = next;
    }
    return result;
  }

  function contradictions({ entity, seeds, limit = 20 } = {}) {
    integer(limit, 1, 100);
    const relevant = entity === undefined ? seeds : resolve(entity, false, 200);
    if (relevant?.length === 0) return [];
    const pairs = prepare(`WITH eligible AS NOT MATERIALIZED (SELECT i.id FROM sb_items i WHERE ${eligible})
      SELECT e.src,e.dst FROM sb_edges e JOIN eligible a ON a.id=e.src JOIN eligible b ON b.id=e.dst
      WHERE e.relation='contradicts' AND e.available_at<=$known AND e.valid_from<=$at
      ORDER BY e.src,e.dst`).all(clock);
    const links = new Map();
    for (const { src, dst } of pairs) {
      for (const [a, b] of [[src, dst], [dst, src]]) {
        if (!links.has(a)) links.set(a, []);
        links.get(a).push(b);
      }
    }
    const result = [], seen = new Set();
    for (const start of relevant ?? links.keys()) {
      if (seen.has(start) || !links.has(start)) continue;
      const ids = new Set([start]), edges = [];
      for (const a of ids) {
        seen.add(a);
        for (const b of links.get(a)) {
          ids.add(b);
          if (a < b) edges.push([a, b]);
        }
      }
      const ordered = [...ids].sort();
      result.push({ items: ordered.slice(0, 100).map(cite), edges: edges.slice(0, 500),
        truncated: ordered.length > 100 || edges.length > 500 });
      if (result.length >= limit) break;
    }
    return result;
  }

  function stats() {
    const layers = { episodic: 0, semantic: 0, procedural: 0, decision: 0 };
    let total = 0, activeCount = 0;
    for (const r of prepare(`SELECT layer,COUNT(*) AS n,SUM(${active}) AS live
      FROM sb_items i WHERE ${visible} GROUP BY layer`).all(clock)) {
      layers[r.layer] = r.n;
      total += r.n;
      activeCount += r.live;
    }
    return { project: clock.project, layers, total, active: activeCount };
  }

  return { cite, activeById, lexical, timeline, timelinePage, neighbors, contradictions, stats };
}

export function openMemory(file, { project = "shared", writable = false } = {}) {
  scopeFor(project);
  if (typeof writable !== "boolean") throw Error("INVALID_WRITE_OPTION");
  const db = connect(file, writable);
  const prepare = statements(db);
  const vectors = vectorReader(db, project, clock =>
    prepare(`SELECT 1 FROM sb_items i WHERE i.id=$id AND ${currentItems}${predicate(clock)}`));
  function view(opts) {
    const clock = { ...snapshot(project, opts), ...filters(opts) };
    clock.projects = clock.project === "all" ? allowedProjects : null;
    return { clock, ...graphReader(db, prepare, clock) };
  }
  return {
    db, project, view, vectors,
    ingest: writable ? writer(db, project) : () => { throw Error("READ_ONLY"); },
    cite: (id, opts) => view(opts).cite(id),
    timeline: (entity, opts) => view(opts).timeline(entity, opts),
    neighbors: (entity, opts) => view(opts).neighbors(entity, opts),
    contradictions: opts => view(opts).contradictions(opts),
    stats: opts => view(opts).stats(),
    close() { vectors.close(); db.close(); },
  };
}
