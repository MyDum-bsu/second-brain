import test from "node:test";
import assert from "node:assert/strict";

test("Second Brain runtime supports Node 22 built-in sqlite", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const db = new DatabaseSync(":memory:");
  db.exec("CREATE TABLE t (id INTEGER PRIMARY KEY)");
  assert.equal(db.prepare("SELECT count(*) AS c FROM t").get().c, 0);
  db.close();
});
