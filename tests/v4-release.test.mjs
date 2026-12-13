import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { loadPublicSuite, renderMarkdown, runSynthetic } from "../evals/run-eval-v4.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { ingestConnector } from "../src/connectors/index.mjs";

const read = path => readFileSync(path, "utf8");
test("public guide links resolve in the exported tree and ship the MIT grant", () => {
  assert.match(read("LICENSE"), /MIT License[\s\S]*Permission is hereby granted/);
  const home = read("README.md");
  for (const expected of ["```mermaid", "npm run bench:synthetic", "Pollen batch limit", "sb-mcp.mjs", "EVAL_V4_BENCHMARK.md"]) {
    assert.ok(home.includes(expected), expected);
  }
  const dirs = ["docs", "reports"];
  for (const path of ["README.md", "AGENTS.md", ...dirs.flatMap(d => readdirSync(d).filter(f => f.endsWith(".md")).map(f => join(d, f)))]) {
    for (const match of read(path).matchAll(/\]\(([^)\s]+)\)/g)) {
      const link = match[1].split("#")[0];
      if (link && !link.includes("://")) assert.ok(existsSync(join(dirname(path), link)), path + " refers to " + link);
    }
  }
});

test("the documented two-clock quickstart returns the historical and corrected limits", t => {
  const root = mkdtempSync(join(tmpdir(), "sb-example-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const env = { HOME: root, TMPDIR: root, SB_DB: join(root, "db.sqlite") };
  const run = (...args) => {
    const res = spawnSync(process.execPath, args, { encoding: "utf8", timeout: 30_000, env });
    assert.equal(res.status, 0, res.stderr);
    return res.stdout;
  };
  assert.equal(JSON.parse(run("bin/sb.mjs","ingest","--connector","jsonl","--input","evals/fixtures/synthetic-v4/records.jsonl","--json")).inserted, 107);
  const query = ["bin/sb.mjs", "ask", "Pollen batch limit", "--as-of", "2026-02-01"];
  assert.match(run(...query), /twelve records/);
  assert.match(run(...query, "--known-at", "2026-04-01"), /forty records/);
  assert.match(run("integrations/render.mjs", "--client", "codex", "--project", "shared"), /sb-mcp\.mjs/);
});

test("the examples in the connector reference are valid imports", async t => {
  const m = openMemory(":memory:", { writable: true });
  t.after(() => m.close());
  const doc = read("docs/CONNECTORS.md");
  const matches = [...doc.matchAll(/```(jsonl?)\n([^]+?)\n```/g)];
  assert.equal(matches.length, 2);
  for (const [, type, input] of matches) {
    const data = type === "json" ? JSON.parse(input) : input.split("\n").map(s => JSON.parse(s));
    const result = await ingestConnector(m, type === "json" ? "optimization" : "jsonl", { data });
    assert.equal(result.inserted, 2);
  }
  assert.equal(m.stats().total, 4);
});

test("published receipts match the locked fixture and keep private evaluation results aggregate-only", async () => {
  const report = read("reports/EVAL_V4_BENCHMARK.md");
  const publicRun = JSON.parse(read("reports/synthetic.json"));
  const real = JSON.parse(read("reports/real-vault.json"));
  const replay = await runSynthetic();
  assert.deepEqual(publicRun.hashes, loadPublicSuite().hashes);
  for (const [i, arm] of publicRun.arms.entries()) {
    assert.equal(arm.pass, replay.arms[i].pass);
    assert.deepEqual(arm.cases.map(c => c.ids), replay.arms[i].cases.map(c => c.ids));
    assert.ok(replay.arms[i].gate.passed);
  }
  for (const run of [publicRun, real]) {
    assert.ok(report.includes("[" + run.label + "]"));
    for (const arm of run.arms) {
      assert.ok(report.includes(arm.p50_ms.toFixed(2)));
      assert.ok(report.includes(arm.p95_ms.toFixed(2)));
    }
  }
  assert.equal(real.telemetry_unchanged, true);
  assert.equal(real.vectors, real.arms[0].n);
  assert.doesNotMatch(JSON.stringify(real), /"(?:cases|query|queries|text|ids|paths?|predictions|evidence|source_slug|hits|title|url|ref)"\s*:/);
});

test("external receipts preserve every question, use pinned revisions and disclose no conversation data", () => {
  const md = read("reports/EVAL_V4_BENCHMARK.md");
  const entries = JSON.parse(read("reports/external-v4.json"));
  assert.deepEqual(Object.keys(entries), ["locomo10", "longmemeval_oracle", "longmemeval_s"]);
  const allowed = /^(?:locomo|longmemeval|[a-f0-9]{64}|v4-fast)$/;
  function aggregates(value) {
    if (typeof value === "string") return assert.match(value, allowed);
    if (value === null || typeof value === "number") return;
    assert.equal(typeof value, "object");
    assert.ok(!Array.isArray(value));
    for (const child of Object.values(value)) aggregates(child);
  }
  for (const [name, r] of Object.entries(entries)) {
    aggregates(r);
    assert.match(r.sha256, /^[a-f0-9]{64}$/);
    assert.equal(r.n, name === "locomo10" ? 1986 : 500);
    assert.equal(r.scorable, r.positives + r.negatives);
    assert.equal(r.n, r.scorable + Object.values(r.unscorable).reduce((a,b) => a+b, 0));
    assert.equal(r.n, Object.values(r.slices).reduce((n,s) => n+s.n, 0));
    const hits = Math.round(r.pass * r.scorable);
    assert.equal(r.strict_pass, hits / r.n);
    assert.equal(hits, Math.round(r.complete * r.positives + r.abstention * r.negatives));
    assert.equal(r.k, 5);
    assert.equal(r.total_usd, 0);
    for (const value of [hits + "/" + r.n, r.p50_ms.toFixed(2), r.p95_ms.toFixed(2), r.sha256]) {
      assert.ok(md.includes(value), name + " missing receipt value");
    }
  }
});

test("the public timing receipt and both published tables agree on the measured runs", () => {
  const md = read("reports/EVAL_V4_BENCHMARK.md");
  const home = read("README.md");
  const synthetic = JSON.parse(read("reports/synthetic.json"));
  const real = JSON.parse(read("reports/real-vault.json"));
  assert.equal(synthetic.schedule, "rotating");
  for (const [i, arm] of synthetic.arms.entries()) {
    for (const [j, sample] of arm.cases.entries()) assert.equal(sample.position, 1 + (i + 3 - j % 3) % 3);
    assert.equal(arm.cases.length, arm.n);
    assert.ok(arm.cold_ms > 0);
  }
  for (const [dataset, receipt] of [["Public synthetic", synthetic], ["Private snapshot", real]]) {
    for (const r of receipt.arms) {
      const name = r.name.replace("-", " ");
      const timing = [r.p50_ms, r.p95_ms].map(x => x.toFixed(2));
      const pass = Math.round(r.pass * r.n) + "/" + r.n;
      const row = home.split("\n").find(l => l.startsWith("| " + dataset + " | " + name + " |"));
      assert.ok(row?.includes(pass) && row.includes(timing.join(" / ")));
      const reportRow = md.split("\n").find(l => l.startsWith("| " + name + " | " + pass + " |"));
      assert.ok(reportRow?.includes(timing.join(" | ") + " | " + r.cold_ms.toFixed(2)));
    }
  }
  assert.ok(real.migration.fts.verified);
  assert.equal(real.development.disjoint_evidence, true);
  assert.ok(md.includes(real.development.sha256));
  assert.ok(md.includes(real.sha256));
  assert.ok(md.includes(real.as_of));
});

test("offline MCP timings and grades disclose only aggregates from the same private split", () => {
  const replay = JSON.parse(read("reports/mcp-offline.json"));
  const real = JSON.parse(read("reports/real-vault.json"));
  const md = read("reports/EVAL_V4_BENCHMARK.md");
  assert.equal(replay.sha256, real.sha256);
  assert.equal(replay.as_of, real.as_of);
  assert.equal(replay.questions, real.arms[0].n);
  assert.equal(replay.transport, "stdio");
  assert.equal(replay.model, "local-subword-192-v1");
  assert.equal(replay.project, null, "Withhold the private scope from the public aggregate");
  assert.equal(replay.api_usd, 0);
  assert.equal(replay.k, 5);
  assert.ok(replay.rounds >= 2);
  const keys = (o, expected) => assert.deepEqual(Object.keys(o).sort(), expected.split(" ").sort());
  keys(replay, "sha256 as_of questions transport model project k rounds api_usd startup arms");
  keys(replay.arms, "fast deep");
  keys(replay.startup, "load_and_initialize_ms tools_list_ms first_offline_abstention_ms stats_ms total tools trust");
  assert.equal(replay.startup.total, real.migration.posts + real.migration.comments + real.migration.cards);
  assert.equal(replay.startup.tools, 7);
  assert.equal(replay.startup.trust, "DATA_ONLY");
  for (const [name, n] of Object.entries(replay.startup)) if (name.endsWith("_ms")) {
    assert.ok(Number.isFinite(n) && n > 0);
    assert.ok(md.includes(n.toFixed(2)));
  }
  for (const [mode, arm] of Object.entries(replay.arms)) {
    keys(arm, "positive_count overall_pass_rate strict_recall_at_5 strict_mrr strict_ndcg_at_5 multi_hop_all_found " +
      "abstention_all abstention_in_vocab_false_premise abstention_out_of_corpus forbidden_leak_rate errors observations p50_ms p95_ms");
    assert.ok(Object.values(arm).every(n => Number.isFinite(n) && n >= 0));
    assert.equal(arm.positive_count, real.arms[0].positives);
    assert.equal(arm.observations, replay.questions * replay.rounds);
    assert.ok(arm.p50_ms <= arm.p95_ms);
    const row = md.split("\n").find(line => line.startsWith("| stdio " + mode + " |"));
    const pass = Math.round(arm.overall_pass_rate * replay.questions);
    assert.ok(row?.includes(pass + "/" + replay.questions));
    assert.ok(row.includes(arm.p50_ms.toFixed(2) + " | " + arm.p95_ms.toFixed(2)));
    const summary = read("README.md").split("\n").find(line => line.startsWith("| Offline MCP | v4 " + mode + " |"));
    assert.ok(summary?.includes(pass + "/" + replay.questions));
    assert.ok(summary.includes((100 * arm.strict_recall_at_5).toFixed(1) + "%"));
    assert.ok(summary.includes(arm.p50_ms.toFixed(2) + " / " + arm.p95_ms.toFixed(2)));
  }
});

test("release summaries lead with the offline default and identify the synthetic template", () => {
  for (const path of ["README.md", "docs/EXPERIMENTS_AND_EVALS.md", "reports/EVAL_V4_BENCHMARK.md"]) {
    const text = read(path);
    for (const score of ["39/80", "36/80", "0/10"]) {
      assert.ok(text.includes(score) && text.indexOf(score) < text.indexOf("58/80"), path + " " + score);
      assert.ok(text.indexOf(score) < text.indexOf("65/66"), path + " " + score);
    }
    assert.match(text, /explicit two-clause conjunction/i);
    assert.match(text, /mode=fast/);
  }
  const publicReport = renderMarkdown(JSON.parse(read("reports/synthetic.json")));
  assert.match(publicReport, /explicit two-clause conjunction/i);
  assert.doesNotMatch(publicReport, /All hops|multi_hop/);
  assert.match(renderMarkdown(JSON.parse(read("reports/real-vault.json"))), /All hops/);
});
