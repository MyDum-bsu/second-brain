import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

function fixture(t) {
  const home = mkdtempSync(join(tmpdir(), "sb-legacy-"));
  t.after(() => rmSync(home, { recursive: true, force: true }));
  return home;
}

test("legacy init starts with no sources or personal goals and accepts a validated local config", t => {
  const home = fixture(t);
  const run = (...args) => spawnSync(process.execPath, ["bin/tg-vault.mjs", "init", ...args], {
    env: { HOME: home, TMPDIR: home }, encoding: "utf8", timeout: 30_000,
  });
  const opened = run();
  assert.equal(opened.status, 0, opened.stderr);
  const status = JSON.parse(opened.stdout);
  assert.equal(status.dbPath, join(home, ".local/state/second-brain/legacy/vault.sqlite"));
  assert.equal(status.sourcesSeeded, 0);
  assert.equal(status.skillGapsSeeded, 0);
  assert.equal(existsSync(join(home, ".local/state/personal-intel")), false);
  const example = JSON.parse(readFileSync("examples/config.example.json", "utf8"));
  assert.deepEqual(example.sources, []);
  const path = join(home, "config.json");
  const row = { slug: "fixture_press", source_kind: "channel", sync_mode: "http_s", tags: ["jobs"] };
  writeFileSync(path, JSON.stringify({ ...example, sources: [row] }));
  assert.equal(JSON.parse(run("--config", path).stdout).sourcesSeeded, 1);
  for (const patch of [{ source_kind: "private_chat" }, { slug: "peer_internal" }, { visibility: "private" }, { executable: true }]) {
    writeFileSync(path, JSON.stringify({ ...example, sources: [{ ...row, ...patch }] }));
    assert.notEqual(run("--config", path).status, 0);
  }
});

test("all engine modules, both new entry points and legacy ingestion are free of process launchers", () => {
  for (const file of [...readdirSync("src", { recursive: true }).filter(f => f.endsWith(".mjs")).map(f => join("src", f)),
    "bin/sb.mjs", "bin/sb-mcp.mjs", "bin/tg-vault.mjs",
    ...readdirSync("integrations", { recursive: true }).filter(f => f.endsWith(".mjs") && f !== "smoke.mjs")
      .map(f => join("integrations", f))]) {
    assert.doesNotMatch(readFileSync(file, "utf8"), /child_process|node:cluster|\beval\s*\(|\bnew\s+Function\s*\(/, file);
  }
});

test("the legacy ranker reads a project setting from its process and fails closed when no project exists", t => {
  const home = fixture(t);
  const source = `import {DEFAULT_VERTEX_PROJECT,DEFAULT_VERTEX_ADC_PATH,rerankCandidatesWithVertex} from "./src/intelligence/reranker-vertex.mjs";
    const rows = [{entity_key:"post:1",text:"First"}, {entity_key:"post:2",text:"Second"}];
    try {
      await rerankCandidatesWithVertex("test",rows,{accessToken:"offline",fetchImpl:async()=>{throw Error("FETCH_CALLED")}});
      throw Error("unexpected")
    } catch(e) { console.log(JSON.stringify([DEFAULT_VERTEX_PROJECT,DEFAULT_VERTEX_ADC_PATH,e.message])); }`;
  function load(env) {
    const result = spawnSync(process.execPath, ["--input-type=module", "--eval", source], {
      encoding: "utf8", env: { HOME: home, ...env }, timeout: 30_000,
    });
    assert.equal(result.status, 0, result.stderr);
    return JSON.parse(result.stdout);
  }
  const [project, file, error] = load({});
  assert.equal(project, null);
  assert.equal(file, join(home, ".config/gcloud/application_default_credentials.json"));
  assert.match(error, /VERTEX_PROJECT_REQUIRED/);
  assert.equal(load({ GOOGLE_CLOUD_PROJECT: "demo-project" })[0], "demo-project");
});

test("legacy programs do not select a production database or a private key file by default", () => {
  for (const root of ["bin", "src", "scripts", "evals"]) {
    for (const file of readdirSync(root, { recursive: true }).filter(f => /.(mjs|py|sh)$/.test(f))) {
      const text = readFileSync(join(root, file), "utf8");
      assert.doesNotMatch(text, /(?:state|config)[\/"',. ]+personal-intel[/",]|\.config\/(?!gcloud\/|second-brain\/)[a-z0-9-]+\//, file);
    }
  }
});
