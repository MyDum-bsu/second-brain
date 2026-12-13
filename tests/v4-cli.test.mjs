import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync, existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { DatabaseSync } from "node:sqlite";
import { openVault } from "../src/vault/store.mjs";

const input = "evals/fixtures/synthetic-v4/records.jsonl";
function setup(t) {
  const root = mkdtempSync(join(tmpdir(), "sb-cli-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const db = join(root, "memory.sqlite");
  const run = (args, more = {}) => {
    const res = spawnSync(process.execPath, ["bin/sb.mjs", ...args], { encoding: "utf8",
      env: { HOME: root, TMPDIR: root, SB_DB: db, SB_PROJECTS: "alpha", ...more }, timeout: 25_000 });
    assert.ifError(res.error);
    return res;
  };
  const json = (...args) => {
    const res = run([...args, "--json"]);
    assert.equal(res.status, 0, res.stderr);
    const payload = JSON.parse(res.stdout);
    assert.equal(payload.trust_level, "DATA_ONLY");
    assert.equal(payload.executable, false);
    return payload;
  };
  return { root, db, run, json };
}

test("sb reads only existing v4 databases and creates isolated stores only on explicit ingestion", t => {
  const { db, run, json } = setup(t);
  assert.match(run(["--help"]).stdout, /--known-at/);
  assert.equal(run(["health"]).status, 1);
  assert.ok(!existsSync(db));
  const args = ["ingest", "--connector", "jsonl", "--input", input];
  assert.equal(json(...args).inserted, 107);
  assert.equal(json(...args).unchanged, 107);
  assert.equal(json("health").total, 107);
  assert.equal(json("search", "Harbor", "scheduler").hits[0].id, "doc:001");
  const ask = json("ask", "Harbor scheduler", "--mode", "deep", "--limit", "3", "--project", "alpha");
  assert.equal(ask.citations[0].id, "doc:001");
  assert.equal(ask.project, "alpha");
  assert.equal(ask.mode, "deep");
  assert.equal(json("ask", "Harbor scheduler", "--as-of", "2024-01-01").abstained, true);
  assert.equal(json("timeline", "doc:001").items.length, 1);
  assert.deepEqual(json("graph", "doc:001", "--hops", "2").neighbors, []);
  assert.ok(json("contradictions").clusters.length);
  assert.equal(json("cite", "doc:001", "--known-at", "2024-01-01").item, null);
  const human = run(["ask", "Harbor scheduler"]);
  assert.match(human.stdout, /DATA_ONLY/);
  assert.match(human.stdout, /three clean heartbeats/);
  assert.match(human.stdout, /doc:001/);
});

test("sb rejects typos, conflicting arguments, private results and project widening", t => {
  const { run, json, root } = setup(t);
  json("ingest", "--connector", "jsonl", "--input", input);
  const bad = join(root, "bad.json");
  writeFileSync(bad, '{ "do-not-echo": 123 }');
  for (const args of [
    ["health", "--allow-write"], ["search"], ["search", "peer_secret"], ["ask", "q", "--limit", "100"],
    ["graph", "x", "--hops", "0"], ["ask", "q", "--mode", "auto"], ["timeline", "q", "--project", "owner"],
    ["search", "q", "--project", "all"], ["ingest", "--connector", "telegram", "--channel", "demo_feed"],
    ["ingest", "--connector", "jsonl", "--input", bad], ["search", "q", "--input", input],
    ["health", "--project", "alpha", "--project", "shared"], ["search", "q", "--embed"],
  ]) {
    const res = run(args, { SB_PROJECT: "alpha" });
    assert.equal(res.status, 1, args.join(" "));
    assert.doesNotMatch(res.stderr, /peer_secret|do-not-echo|\.mjs:\d+|Error:/);
    assert.equal(res.stdout, "");
  }
});

test("sb migrate snapshots a legacy WAL and refuses reuse of an existing destination", t => {
  const { run, root, json } = setup(t);
  const source = join(root, "v3.sqlite");
  const old = openVault(source);
  try {
    assert.equal(json("migrate", "--from", source).posts, 0);
    assert.equal(run(["migrate", "--from", source]).status, 1);
    assert.equal(json("health").total, 0);
  } finally { old.close(); }
});

test("a read request rejects legacy files before SQLite can create sidecars", t => {
  const { db, run, root } = setup(t);
  const old = new DatabaseSync(db);
  old.exec("PRAGMA journal_mode=WAL; CREATE TABLE legacy (k TEXT)");
  old.close();
  const before = readFileSync(db);
  const files = readdirSync(root).sort();
  assert.equal(run(["health"]).status, 1);
  assert.deepEqual(readFileSync(db), before);
  assert.deepEqual(readdirSync(root).sort(), files);
});

test("sb bench writes both scoreboards only to an explicit output directory", t => {
  const { run, root, db } = setup(t);
  const out = join(root, "scores");
  const res = run(["bench", "--synthetic", "--out", out, "--json"]);
  assert.equal(res.status, 0, res.stderr);
  assert.equal(JSON.parse(res.stdout).arms.length, 3);
  assert.equal(JSON.parse(readFileSync(join(out, "scores.json"))).documents, 107);
  assert.match(readFileSync(join(out, "scores.md"), "utf8"), /SYNTHETIC PUBLIC FIXTURE/);
  assert.ok(!existsSync(db));
});

test("a per-project process cannot publish via a narrowed shared write capability", t => {
  const { run, root, db, json } = setup(t);
  const env = { SB_PROJECT: "alpha" };
  const forbidden = run(["ingest", "--project", "shared", "--connector", "jsonl", "--input", input], env);
  assert.equal(forbidden.status, 1);
  assert.match(forbidden.stderr, /PROJECT_SCOPE/);
  const start = spawnSync(process.execPath, ["bin/sb-mcp.mjs", "--allow-write", "--project", "shared"], {
    env: { HOME: root, TMPDIR: root, SB_DB: db, SB_PROJECTS: "alpha", ...env }, input: "", encoding: "utf8", timeout: 12_000,
  });
  assert.equal(start.status, 1);
  assert.match(start.stderr, /PROJECT_SCOPE/);
  assert.equal(existsSync(db), false);
  json("ingest", "--connector", "jsonl", "--input", input);
  assert.equal(run(["health", "--project", "shared"], env).status, 0);
});
