import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function fixture(t) {
  const home = mkdtempSync(join(tmpdir(), "sb-scopes-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  const db = join(home, "isolated.sqlite");
  function launch(args, options = {}) {
    const res = spawnSync(process.execPath, args, { encoding: "utf8", timeout: 15_000,
      env: { HOME: home, TMPDIR: home, SB_DB: db, ...options }, input: "" });
    assert.ifError(res.error);
    return res;
  }
  function probe(body, options) {
    const res = launch(["--input-type=module", "--eval", `
      import { PROJECTS, scopeFor } from "./src/memory/policy.mjs";
      import { openMemory } from "./src/memory/store.mjs";
      import { createTools } from "./src/agent/tools.mjs";
      import assert from "node:assert/strict";
      ${body}`], options);
    assert.equal(res.status, 0, res.stderr);
    return JSON.parse(res.stdout);
  }
  return { db, launch, probe };
}

test("only shared is configured by default and a pin cannot grant a project", t => {
  const { db, launch, probe } = fixture(t);
  assert.deepEqual(probe(`
    assert.ok(Object.isFrozen(PROJECTS));
    assert.throws(() => scopeFor("all", "alpha"), /INVALID_PROJECT/);
    const memory = openMemory(":memory:", { writable: true });
    const tools = createTools(memory, { allowWrite: true });
    for (const tool of tools.list()) assert.deepEqual(tool.inputSchema.properties.project.enum, ["shared"]);
    console.log(JSON.stringify(PROJECTS));
    memory.close();
  `), ["shared"]);
  for (const options of [{ SB_PROJECT: "alpha" }, { SB_PROJECT: "beta", SB_PROJECTS: "alpha" }]) {
    const proc = launch(["bin/sb-mcp.mjs", "--allow-write"], options);
    assert.equal(proc.status, 1);
    assert.match(proc.stderr, /INVALID_PROJECT/);
    assert.ok(!existsSync(db));
  }
});

test("invalid project configuration fails before SQLite and does not echo the input", t => {
  const { db, launch } = fixture(t);
  for (const value of ["", " ", "alpha,,beta", "alpha,", "../bad", "all", "Alpha", "a b", "peer_1",
    "private", "a\u202eb", "a".repeat(65), "x' OR 1=1", "__proto__"]) {
    const proc = launch(["bin/sb-mcp.mjs", "--allow-write"], { SB_PROJECTS: value });
    assert.equal(proc.status, 1);
    assert.equal(proc.stdout, "");
    assert.match(proc.stderr, /^sb-mcp INVALID_PROJECTS$/m);
    assert.doesNotMatch(proc.stderr, /\.mjs:\d+|Error:|\.sqlite/);
    assert.ok(!existsSync(db));
  }
});

test("custom scopes govern admin discovery, writes and records from a formerly configured project", t => {
  const { probe } = fixture(t);
  const initial = probe(`
    const m = openMemory(process.env.SB_DB, { project: "all", writable: true });
    const admin = createTools(m, { allowWrite: true });
    const reads = admin.list()[0].inputSchema.properties.project.enum;
    const writes = admin.list().at(-1).inputSchema.properties.project.enum;
    const scoped = createTools(m, { project: "team_1" });
    assert.deepEqual(scoped.list()[0].inputSchema.properties.project.enum, ["team_1", "shared"]);
    await assert.rejects(scoped.call("sb_stats", { project: "team-2" }), /INVALID_ARGUMENTS/);
    await assert.rejects(admin.call("sb_record_note", { text: "bad", project: "all" }), /INVALID_ARGUMENTS/);
    const records = ["shared", "team_1", "team-2"].map(project => ({
      id: project, project, event_time: "2025-01-01", source: "guide", text: "Scope archive " + project,
      layer: "episodic", kind: "note", entities: [{ type: "tool", name: "Archive" }],
      edges: project === "shared" ? [] : [{ relation: "supports", to: "shared" }],
    }));
    m.ingest(records);
    assert.equal(m.stats().total, 3);
    m.close();
    console.log(JSON.stringify({ projects: PROJECTS, reads, writes }));
  `, { SB_PROJECTS: "shared, team_1, team-2,team_1" });
  const projects = ["shared", "team_1", "team-2"];
  assert.deepEqual(initial, { projects, reads: [...projects, "all"], writes: projects });
  for (const env of [{ SB_PROJECTS: "team_1" }, {}]) {
    const ids = probe(`
      const m = openMemory(process.env.SB_DB, { project: "all" });
      assert.equal(m.stats().total, PROJECTS.length);
      assert.equal(m.vectors.preload(), PROJECTS.length);
      assert.equal(m.cite("team-2"), null);
      assert.equal(m.timeline("Archive").length, PROJECTS.length);
      assert.equal(m.neighbors("shared").length, PROJECTS.length - 1);
      const data = await createTools(m).call("sb_search", { query: "Scope archive" });
      console.log(JSON.stringify(data.hits.map(item => item.id).sort()));
      m.close();
    `, env);
    assert.deepEqual(ids, env.SB_PROJECTS ? ["shared", "team_1"] : ["shared"]);
  }
});
