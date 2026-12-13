#!/usr/bin/env node
// Offline operator check. This is the only integration script that launches processes.
import { spawnSync } from "node:child_process";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { loadProfiles, render } from "./render.mjs";
import { attachMemory } from "./context-bundle.mjs";

const root = resolve(import.meta.dirname, "..");
const dir = mkdtempSync(join(tmpdir(), "sb profiles-"));
const db = join(dir, "memory.sqlite");
const run = (file, args, input, env) => {
  const p = spawnSync(file, args, { encoding: "utf8", input, timeout: 25_000, cwd: root, env: { HOME: dir, TMPDIR: dir, ...env } });
  assert.ifError(p.error);
  assert.equal(p.status, 0, p.stderr);
  return p.stdout;
};
try {
  const cli = (...args) => JSON.parse(run(process.execPath, ["bin/sb.mjs", ...args, "--db", db, "--json"]));
  const fixture = "evals/fixtures/synthetic-v4/records.jsonl";
  assert.equal(cli("ingest", "--connector", "jsonl", "--input", fixture).inserted, 107);
  assert.equal(cli("ask", "Harbor scheduler").citations[0].id, "doc:001");
  const passed = [];
  for (const [client, profile] of Object.entries(loadProfiles())) {
    const project = profile.flexible ? process.env.SB_PROJECT ?? profile.project : profile.project;
    let text = render(client, { db, preload: profile.template === "acp" });
    if (profile.template === "lead") {
      assert.match(text, /command: agy\n/);
      text = render("agy", { db, project });
    }
    const server = profile.template === "codex" ? {
      command: JSON.parse(text.match(/^command = (.+)$/m)[1]),
      args: JSON.parse(text.match(/^args = (.+)$/m)[1]),
      env: Object.fromEntries(Array.from(text.matchAll(/(SB_PROJECTS?) = "([^"]+)"/g), m => [m[1], m[2]])),
    } : JSON.parse(text).mcpServers[profile.template === "acp" ? 0 : "second-brain"];
    const env = Array.isArray(server.env) ? Object.fromEntries(server.env.map(v => [v.name, v.value])) : server.env;
    assert.deepEqual(env, { SB_PROJECTS: project, SB_PROJECT: project });
    const requests = [
      { id: 1, method: "initialize", params: { protocolVersion: "2025-11-25", clientInfo: { name: "smoke", version: "1" }, capabilities: {} } },
      { method: "notifications/initialized" },
      { id: 2, method: "tools/list" },
      { id: 3, method: "tools/call", params: { name: "sb_ask", arguments: { query: "Harbor scheduler" } } },
      { id: 4, method: "tools/call", params: { name: "sb_stats", arguments: { project: "all" } } },
    ];
    const input = requests.map(r => JSON.stringify({ jsonrpc: "2.0", ...r })).join("\n") + "\n";
    const [hello, list, answer, denied] = run(server.command, server.args, input, env).trim().split("\n").map(s => JSON.parse(s).result);
    assert.equal(hello.serverInfo.name, "second-brain");
    assert.equal(list.tools.length, 7);
    assert.ok(list.tools.every(t => t.annotations.readOnlyHint));
    assert.equal(answer.structuredContent.project, project);
    assert.equal(answer.structuredContent.citations[0].executable, false);
    assert.equal(answer.structuredContent.citations[0].id, "doc:001");
    assert.equal(denied.isError, true);
    passed.push(client);
  }
  const bundle = await attachMemory({ task: "read-only test" }, { db, query: "Harbor scheduler" });
  assert.equal(bundle.memory.citations[0].id, "doc:001");
  process.stdout.write(JSON.stringify({ tools: 7, passed, hook: true, cli: true, live: false }) + "\n");
} finally { rmSync(dir, { recursive: true, force: true }); }
