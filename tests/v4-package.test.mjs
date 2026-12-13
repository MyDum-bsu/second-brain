import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, accessSync, constants } from "node:fs";

test("package exports both executables and a built-in-only public benchmark", () => {
  const pkg = JSON.parse(readFileSync("package.json", "utf8"));
  assert.equal(pkg.name, "second-brain");
  assert.equal(pkg.version, "4.0.0");
  assert.equal(pkg.license, "MIT");
  assert.deepEqual(Object.keys(pkg.dependencies ?? {}), []);
  assert.deepEqual(Object.keys(pkg.optionalDependencies ?? {}), []);
  for (const [key, path] of [["sb", "sb"], ["sb-mcp", "sb-mcp"], ["second-brain", "sb-mcp"]]) {
    assert.equal(pkg.bin[key], "./bin/" + path + ".mjs");
    accessSync(pkg.bin[key], constants.X_OK);
  }
  assert.match(pkg.scripts["bench:synthetic"], /run-eval-v4\.mjs --synthetic --out /);
  assert.match(pkg.scripts.test, /node --test.*tests\/\*\.test\.mjs/);
  assert.match(pkg.scripts.test, /npm run .*bench:synthetic/);
});

test("the declared runtime and quickstart require a Node build that includes FTS5", () => {
  const pkg = JSON.parse(readFileSync("package.json", "utf8"));
  assert.equal(pkg.engines.node, "^22.16.0 || >=24.0.0");
  assert.match(readFileSync("README.md", "utf8"), /Node 22\.16/);
});

test("a missing SQLite full-text module fails before creating any store or sidecar", async t => {
  const { DatabaseSync } = await import("node:sqlite");
  const { mkdtempSync, rmSync, readdirSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const dir = mkdtempSync(join(tmpdir(), "sb-min-runtime-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const prepare = DatabaseSync.prototype.prepare;
  t.mock.method(DatabaseSync.prototype, "prepare", function(sql) {
    return prepare.call(this, sql.replace(/pragma_module_list/i, "(SELECT 'fts4' AS name)"));
  });
  const { openMemory } = await import("../src/memory/store.mjs");
  assert.throws(() => openMemory(join(dir, "absent", "store.sqlite"), { writable: true }), /SQLITE_FTS5_REQUIRED/);
  assert.deepEqual(readdirSync(dir), []);
});
