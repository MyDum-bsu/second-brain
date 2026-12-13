import { DatabaseSync } from "node:sqlite";
import { closeSync, lstatSync, mkdirSync, openSync, readSync } from "node:fs";
import { dirname } from "node:path";

const APPLICATION_ID = 0x53425634; // SBV4
// A 768-dimensional float32 vector and its key fit in one index cell on a
// 16 KiB page. Set this before creating tables or switching to WAL.
const DDL = `
PRAGMA page_size = 16384;
BEGIN IMMEDIATE;
PRAGMA application_id = ${APPLICATION_ID};
PRAGMA user_version = 4;
CREATE TABLE sb_items (
  rowid INTEGER PRIMARY KEY,
  id TEXT UNIQUE NOT NULL,
  project TEXT NOT NULL,
  layer TEXT NOT NULL CHECK (layer IN ('episodic','semantic','procedural','decision')),
  kind TEXT NOT NULL,
  source TEXT NOT NULL,
  ref TEXT NOT NULL,
  title TEXT NOT NULL,
  text TEXT NOT NULL,
  search_context TEXT NOT NULL,
  event_time TEXT NOT NULL,
  published_at TEXT NOT NULL,
  available_at TEXT NOT NULL CHECK (available_at >= published_at),
  valid_from TEXT NOT NULL,
  valid_until TEXT CHECK (valid_until > valid_from),
  claim_key TEXT,
  value TEXT,
  authority TEXT NOT NULL,
  volatility TEXT NOT NULL,
  content_sha256 TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  visibility TEXT NOT NULL DEFAULT 'public' CHECK (visibility = 'public')
) STRICT;
CREATE INDEX sb_source_time ON sb_items(source,event_time,id);
CREATE INDEX sb_scope ON sb_items(id, project, visibility, available_at, valid_from, valid_until, layer);
CREATE INDEX sb_claims ON sb_items(project, claim_key, valid_from) WHERE claim_key IS NOT NULL;
CREATE VIRTUAL TABLE sb_fts USING fts5(title, search_context, text, content=sb_items, content_rowid=rowid,
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER sb_index AFTER INSERT ON sb_items BEGIN
  INSERT INTO sb_fts(rowid,title,search_context,text) VALUES(new.rowid,new.title,new.search_context,new.text);
END;
CREATE TRIGGER sb_no_update BEFORE UPDATE ON sb_items BEGIN SELECT RAISE(ABORT,'IMMUTABLE_ITEM'); END;
CREATE TRIGGER sb_no_delete BEFORE DELETE ON sb_items BEGIN SELECT RAISE(ABORT,'IMMUTABLE_ITEM'); END;
CREATE TABLE sb_vectors (
  model TEXT NOT NULL, item TEXT REFERENCES sb_items(id), dims INTEGER NOT NULL,
  vector BLOB NOT NULL CHECK (length(vector) = dims * 4),
  PRIMARY KEY (model,item)
) STRICT, WITHOUT ROWID;
CREATE INDEX sb_dimensions ON sb_vectors(model, dims);
CREATE TABLE sb_entities (
  key TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX sb_entity_name ON sb_entities(name);
CREATE TABLE sb_mentions (
  item TEXT REFERENCES sb_items(id), entity TEXT REFERENCES sb_entities(key), label TEXT NOT NULL,
  PRIMARY KEY (item,entity)
) STRICT, WITHOUT ROWID;
CREATE INDEX sb_entity_mentions ON sb_mentions(entity,item);
CREATE TABLE sb_edges (
  src TEXT REFERENCES sb_items(id), relation TEXT NOT NULL,
  dst TEXT REFERENCES sb_items(id) CHECK (src <> dst),
  valid_from TEXT NOT NULL, available_at TEXT NOT NULL,
  PRIMARY KEY (src,relation,dst)
) STRICT, WITHOUT ROWID;
CREATE INDEX sb_reverse ON sb_edges(dst,relation,valid_from,available_at,src);
CREATE INDEX sb_relationship ON sb_edges(relation,available_at);
COMMIT;`;

function checkTarget(file, writable) {
  if (typeof file !== "string" || !file || file.startsWith("file:") || /[?\0]/.test(file)) throw Error("UNSAFE_DB_PATH");
  if (writable) mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
  const info = lstatSync(file, { throwIfNoEntry: false });
  for (const suffix of ["-wal", "-shm", "-journal"]) {
    const sidecar = lstatSync(file + suffix, { throwIfNoEntry: false });
    if (sidecar && (!info || !sidecar.isFile() || sidecar.nlink !== 1)) throw Error("UNSAFE_DB_SIDECAR");
  }
  if (!info) {
    if (!writable) throw Error("DB_NOT_FOUND");
    closeSync(openSync(file, "wx", 0o600));
    return true;
  }
  if (!info.isFile() || info.nlink !== 1 || (info.mode & 0o077) !== 0) throw Error("UNSAFE_DB_FILE");
  // Check the application identifier before SQLite can create a journal beside an unrelated file.
  const header = Buffer.alloc(100);
  const fd = openSync(file, "r");
  try {
    if (readSync(fd, header, 0, 100, 0) !== 100 || header.toString("ascii", 0, 16) !== "SQLite format 3\0"
        || header.readUInt32BE(68) !== APPLICATION_ID || header.readUInt32BE(60) !== 4) {
      throw Error("UNSAFE_DB_FORMAT");
    }
  } finally { closeSync(fd); }
  return false;
}

// Module availability depends on the Node build. Check before reserving a
// destination so a missing feature cannot strand an empty file on disk.
let ftsReady = false;
function requireFTS5() {
  if (ftsReady) return;
  const probe = new DatabaseSync(":memory:");
  try {
    if (!probe.prepare("SELECT 1 FROM pragma_module_list WHERE name='fts5'").get()) throw Error("SQLITE_FTS5_REQUIRED");
    ftsReady = true;
  } finally { probe.close(); }
}

export function connect(file, writable) {
  requireFTS5();
  const create = file === ":memory:" ? writable : checkTarget(file, writable);
  const db = new DatabaseSync(file, { readOnly: !writable });
  try {
    db.exec("PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON; PRAGMA temp_store=MEMORY;");
    if (!writable) db.exec("PRAGMA query_only=ON");
    if (create) db.exec(DDL + "PRAGMA journal_mode=WAL;");
    if (db.prepare("PRAGMA application_id").get().application_id !== APPLICATION_ID
        || db.prepare("PRAGMA user_version").get().user_version !== 4) throw Error("V4_MIGRATION_REQUIRED");
    return db;
  } catch (err) {
    db.close();
    throw err;
  }
}
