import { importedEmbedding, vectorWriter } from "./vectors.mjs";
import { hash, normalizeRecord } from "./policy.mjs";

function makeStatements(db) {
  return {
    existing: db.prepare("SELECT fingerprint FROM sb_items WHERE id=?"),
    insert: db.prepare(`INSERT INTO sb_items(id,project,layer,kind,source,ref,title,text,search_context,
      event_time,published_at,available_at,valid_from,valid_until,claim_key,value,authority,volatility,content_sha256,fingerprint)
      VALUES($id,$project,$layer,$kind,$source,$ref,$title,$text,$search_context,
      $event_time,$published_at,$available_at,$valid_from,$valid_until,$claim_key,$value,$authority,$volatility,
      $content_sha256,$fingerprint)`),
    entity: db.prepare("INSERT OR IGNORE INTO sb_entities VALUES(?,?,?)"),
    mention: db.prepare("INSERT OR IGNORE INTO sb_mentions VALUES(?,?,?)"),
    edge: db.prepare("INSERT OR IGNORE INTO sb_edges VALUES(?,?,?,?,?)"),
    cycle: db.prepare(`WITH RECURSIVE prior(id) AS (
      SELECT ? UNION SELECT dst FROM sb_edges JOIN prior ON src=prior.id WHERE relation='supersedes'
    ) SELECT 1 FROM prior WHERE id=? LIMIT 1`),
    endpoint: db.prepare("SELECT id,project,valid_from,available_at,authority FROM sb_items WHERE id=?"),
    peers: db.prepare(`SELECT id,project,source,value,valid_from,available_at,authority FROM sb_items
      WHERE project=? AND claim_key=? AND id<>? AND authority='primary'`),
  };
}

function connect(stmts, a, relation, b, effective) {
  if (!b || a.id === b.id) throw Error("INVALID_EDGE_TARGET");
  if (a.project !== b.project && (b.project !== "shared" || relation === "supersedes")) throw Error("EDGE_SCOPE");
  const earliest = a.valid_from > b.valid_from ? a.valid_from : b.valid_from;
  const valid = effective ?? earliest;
  if (valid < earliest) throw Error("INVALID_EDGE_TIME");
  if (relation === "supersedes") {
    if (a.authority !== "primary" || valid <= b.valid_from) throw Error("INVALID_REVISION_EDGE");
    if (stmts.cycle.get(b.id, a.id)) throw Error("REVISION_CYCLE");
  }
  const known = a.available_at > b.available_at ? a.available_at : b.available_at;
  if (["contradicts", "supports"].includes(relation) && a.id > b.id) [a, b] = [b, a];
  stmts.edge.run(a.id, relation, b.id, valid, known);
}

function revise(stmts, item) {
  if (item.authority !== "primary" || !item.claim_key) return;
  // Retain all prior targets so a late backfill cannot change what an earlier reader knew.
  for (const other of stmts.peers.all(item.project, item.claim_key, item.id)) {
    if (item.source === other.source && item.valid_from !== other.valid_from) {
      const newer = item.valid_from > other.valid_from;
      connect(stmts, newer ? item : other, "supersedes", newer ? other : item);
    } else {
      connect(stmts, item, item.value === other.value ? "supports" : "contradicts", other);
    }
  }
}

export function writer(db, project) {
  const s = makeStatements(db);
  const indexVector = vectorWriter(db);
  return function ingest(rows) {
    const links = [];
    let inserted = 0, unchanged = 0;
    db.exec("SAVEPOINT sb_batch");
    try {
      for (const row of rows) {
        const { item, entities, edges, fingerprint: base } = normalizeRecord(row, project);
        const embedding = importedEmbedding(row.embedding);
        const fingerprint = embedding ? hash(base + embedding.hash) : base;
        const old = s.existing.get(item.id);
        if (old) {
          if (fingerprint !== old.fingerprint) throw Error("IMMUTABLE_ID");
          unchanged++;
          continue;
        }
        s.insert.run({ ...item, fingerprint });
        indexVector(item, embedding);
        for (const e of entities) {
          s.entity.run(e.key, e.type, e.name.toLowerCase());
          s.mention.run(item.id, e.key, e.name);
        }
        if (edges.length) links.push([item, edges]);
        revise(s, item);
        inserted++;
      }
      for (const [item, edges] of links) {
        for (const edge of edges) connect(s, item, edge.relation, s.endpoint.get(edge.to), edge.valid_from);
      }
      db.exec("RELEASE sb_batch");
      return { inserted, unchanged };
    } catch (err) {
      db.exec("ROLLBACK TO sb_batch; RELEASE sb_batch");
      throw err;
    }
  };
}
