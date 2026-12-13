import { chmodSync, copyFileSync, mkdtempSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";

function version(path) {
  return ["", "-wal", "-journal"].map(suffix => {
    const s = statSync(path + suffix, { bigint: true, throwIfNoEntry: false });
    if (!s) return null;
    if (!s.isFile()) throw Error("INVALID_SOURCE");
    return [s.dev, s.ino, s.size, s.mtimeNs, s.ctimeNs].join(":");
  });
}

// Opening a WAL database through SQLite can touch its shared-memory file, even on a
// read-only handle. Only copy regular files on the source side and rebuild SHM in private storage.
export async function withSnapshot(source, run, { tmp = tmpdir() } = {}) {
  const dir = mkdtempSync(join(tmp, "sb-snapshot-"));
  const file = join(dir, "source.sqlite");
  try {
    const before = version(source);
    if (!before[0]) throw Error("SOURCE_MISSING");
    if (before[2]) throw Error("SOURCE_ROLLBACK_JOURNAL");
    for (const suffix of before[1] ? ["", "-wal"] : [""]) {
      copyFileSync(source + suffix, file + suffix);
      chmodSync(file + suffix, 0o600);
    }
    if (before.join("|") !== version(source).join("|")) throw Error("SOURCE_CHANGED_DURING_COPY");
    const db = new DatabaseSync(file, { readOnly: true });
    try {
      db.exec("PRAGMA query_only=ON");
      if (db.prepare("PRAGMA quick_check").get().quick_check !== "ok") throw Error("BAD_SNAPSHOT");
    } finally { db.close(); }
    return await run(file);
  } finally { rmSync(dir, { recursive: true, force: true }); }
}
