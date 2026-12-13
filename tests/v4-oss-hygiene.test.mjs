import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, existsSync, statSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { scanRepository, scanText } from "../scripts/oss-hygiene-check.mjs";

const gate = resolve("scripts/oss-hygiene-check.mjs");
const token = "ghp" + "_" + "Z".repeat(36);
const samples = [
  ["email", ["writer", "example.test"].join("@")],
  ["email", ["пример", "example.тест"].join("@")],
  ["email", ["e\u0301tude", "données.test"].join("%40")],
  ["email", ["example", "[at]", "demo", "[dot]", "test"].join(" ")],
  ["email", ["пример", "example。тест"].join(" ＠ ")],
  ["phone", ["+375", "29", "123-45-67"].join(" ")],
  ["phone", ["＋７", "(９１６)", "１２３-４５-６７"].join(" ")],
  ["phone", ["%2B44", "20", "7946", "0000"].join("%20")],
  ["local-path", ["", "home", "operator", "docs"].join("/")],
  ["local-path", ["", "Users", "operator", "docs"].join("/")],
  ["local-path", ["C:", "Users", "operator"].join("\\")],
  ["private-host", ["private", "runner"].join("-")],
  ["private-host", ["cloud", "gateway"].join("_")],
  ["private-host", "agent" + ".office.ts." + "net"],
  ["private-ip", [100, 87, 2, 1].join(".")],
  ["private-ip", [192, 168, 12, 1].join(".")],
  ["private-ip", [10, 12, 14, 15].join(".")],
  ["private-ip", ["fd7a", "115c", "a1e0", "", "5"].join(":")],
  ["telegram", "https://t.me/" + "private_channel/200"],
  ["telegram", "https://t.me/" + "s/confidential/200"],
  ["telegram", "https://t.me/" + "+ExampleInviteSlug"],
  ["telegram", "https://t.me/" + "c/200/2"],
  ["telegram", "peer_" + "123456789"],
  ["telegram", "@" + "some_admin"],
  ["telegram", JSON.stringify({ ["sl" + "ug"]: "daily_input", source_kind: "channel" })],
  ["telegram", "const JOB_" + 'SLUGS = ["private_feed"]'],
  ["telegram", "const VIP_CHAT_" + 'AUTHORS = ["private_writer"]'],
  ["telegram", "addlist_" + 'slug: "x2ys4Zk7i4xxZgf"'],
  ["secret", token],
  ["secret", JSON.stringify({ ["client" + "_secret"]: "sample phrase with spaces" })],
  ["secret", "PASS" + "WORD='another example phrase'"],
  ["secret", '{ "access_' + 'token":\n "anotherExampleKey" }'],
  ["secret", "github_" + "pat_" + "A".repeat(26)],
  ["secret", "sk-" + "proj-" + "T".repeat(24)],
  ["secret", "AK" + "IA" + "B".repeat(16)],
  ["secret", "AI" + "za" + "C".repeat(35)],
  ["secret", "-----BEGIN " + "OPENSSH PRIVATE KEY-----"],
  ["secret", "123456789" + ":" + "B".repeat(35)],
  ["secret", "Bearer " + "C".repeat(24)],
  ["secret", "refresh_" + "token" + ': "opaquevalue1234"'],
  ["secret", "API_" + "KEY=" + "exampleNotToBeLogged"],
  ["secret", "aws_secret_access_" + "key=" + "fixtureValue+/12345"],
  ["secret", "custom-service-" + "key=" + "fixtureValue+/12345"],
  ["secret", ["env", "pwd"].join("_") + ": " + JSON.stringify("canary with spaces")],
  ["secret", "Authorization: Basic " + Buffer.from("demo:pass").toString("base64")],
  ["project-taxonomy", "const PRO" + 'JECTS = Object.freeze(["shared", "team-one", "all"]);'],
  ["project-taxonomy", "const PRO" + 'JECTS = Object.freeze([\n  "shared",\n  "team-one",\n]);'],
  ["project-taxonomy", "const PRO" + 'JECTS = ["team-one"];'],
  ["personal-name", "lecturer" + ': "Sample Person"'],
  ["personal-name", "lecturer_" + 'confirmed: "Sample Person"'],
  ["personal-name", "Student " + "Name = " + "Sample Person"],
  ["personal-name", JSON.stringify({ ["full_" + "name"]: "Sample Person" })],
];

function repo(t, git = true) {
  const root = mkdtempSync(join(tmpdir(), "sb-scan-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const run = (...args) => execFileSync("git", args, { cwd: root, encoding: "utf8" });
  if (git) run("init", "--quiet");
  return { root, run, write: (file, body) => writeFileSync(join(root, file), body) };
}

test("release rules flag private data without echoing values", () => {
  for (const [code, sample] of samples) {
    const hits = scanText("first\n" + sample + "\n", "memo.md");
    assert.ok(hits.some(h => h.code === code && h.line === 2), code + " case " + samples.findIndex(v => v[1] === sample));
    assert.equal(JSON.stringify(hits).includes(sample), false);
  }
  const ok = ["process.env.API_KEY", "http://127.0.0.1:8123", "https://example.org", "measured 10.42 ms", "peer_*"];
  assert.deepEqual(scanText(ok.join("\n"), "example.md"), []);
});

test("structured sources cannot conceal a contact or channel over multiple lines", () => {
  const row = { ["sl" + "ug"]: "news_feed", source_kind: "channel" };
  const text = JSON.stringify({ sources: [row] }, null, 2);
  assert.ok(scanText(text, "input.json").some(i => i.code === "telegram"));
  const archive = { ...row, slug: "fixture_press" };
  assert.deepEqual(scanText(JSON.stringify({sources: [archive]}, null, 2), "input.json"), []);
});

test("scan checks actual index blobs, untracked text and each diff without leaking matches in diagnostics", t => {
  const { root, run, write } = repo(t);
  write("readme", token);
  run("add", "readme");
  write("readme", "public\n");
  write("new", token);
  write("unstaged", "public\n");
  run("add", "unstaged");
  write("unstaged", token);
  const { issues, files, git } = scanRepository(root);
  assert.equal(files, 3);
  assert.ok(git);
  const issue = (path, origin) => issues.some(i => i.path === path && i.origin === origin && i.code === "secret");
  assert.ok(issue("readme", "index"));
  assert.ok(issue("readme", "staged-diff"));
  assert.ok(issue("unstaged", "worktree"));
  assert.ok(issue("unstaged", "unstaged-diff"));
  assert.ok(issue("new", "worktree"));
  const result = spawnSync(process.execPath, [gate], { cwd: root, encoding: "utf8" });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /secret/);
  assert.ok(!(result.stdout + result.stderr).includes(token));
  write("new", "public\n");
  write("unstaged", "safe\n");
  run("add", "readme", "unstaged");
  assert.deepEqual(scanRepository(root).issues, []);
});

test("force-added databases, renamed SQLite, sessions, key files, binary data and links fail closed", t => {
  const { root, run, write } = repo(t);
  write(".gitignore", "*.sqlite*\n");
  for (const name of ["secret.sqlite", "secret.sqlite-wal", "data.db", "backup.sqlite3", "keys.pem", "user.session", ".env"]) {
    write(name, "");
    run("add", "-f", name);
  }
  write("image.txt", "SQLite format 3\0rest");
  write("unknown.txt", Buffer.of(255, 254));
  symlinkSync("missing", join(root, "alias"));
  const { issues } = scanRepository(root);
  for (const name of ["secret.sqlite", "secret.sqlite-wal", "backup.sqlite3", "data.db", "keys.pem", "user.session", ".env", "image.txt", "unknown.txt", "alias"]) {
    assert.ok(issues.some(i => i.path === name), name);
  }
});

test("gitless exports are independently checked, including hidden files, filenames and nested directories", t => {
  const { root, write } = repo(t, false);
  mkdirSync(join(root, "docs"));
  write("docs/book.md", "public");
  write(".hidden", "public");
  assert.deepEqual(scanRepository(root), { git: false, files: 2, issues: [] });
  write("docs/book.md", token);
  write(token + ".md", "public");
  const { issues } = scanRepository(root);
  assert.ok(issues.some(i => i.path === "docs/book.md" && i.code === "secret"));
  assert.ok(issues.some(i => i.origin === "filename" && i.code === "secret"));
  assert.equal(JSON.stringify(issues).includes(token), false);
  const result = spawnSync(process.execPath, [gate], { cwd: root, encoding: "utf8" });
  assert.equal(result.status, 1);
  assert.ok(!(result.stdout + result.stderr).includes(token));
});

test("npm test runs the release scan and the scan script is executable", () => {
  const pkg = JSON.parse(readFileSync("package.json", "utf8"));
  assert.match(pkg.scripts.test, /oss-hygiene-check\.mjs/);
  assert.match(readFileSync(gate, "utf8"), /^#!\/usr\/bin\/env node/);
});

test("a public export contains audited Git bytes and modes, no history or ignored local state", async t => {
  const { root, run, write } = repo(t);
  const { copyIndex, exportRelease } = await import("../scripts/export-oss.mjs");
  const out = root + "-out";
  t.after(() => rmSync(out, { recursive: true, force: true }));
  write(".gitignore", "*.sqlite\n");
  write("local.sqlite", token);
  write("cli", "safe\n");
  run("add", ".gitignore");
  run("add", "--chmod=+x", "cli");
  assert.throws(() => exportRelease(root, out), /DIRTY|HEAD/);
  assert.throws(() => copyIndex(root, join(root, "subtree")), /DESTINATION/);
  write("cli", token);
  assert.throws(() => copyIndex(root, out), /HYGIENE/);
  assert.equal(existsSync(out), false);
  write("cli", "safe\n");
  assert.equal(copyIndex(root, out).files, 2);
  assert.equal(readFileSync(join(out, "cli"), "utf8"), "safe\n");
  assert.equal(statSync(join(out, "cli")).mode & 0o777, 0o755);
  assert.equal(existsSync(join(out, ".git")), false);
  assert.equal(existsSync(join(out, "local.sqlite")), false);
  assert.throws(() => copyIndex(root, out), /DESTINATION/);
  assert.equal(readFileSync(join(out, "cli"), "utf8"), "safe\n");
});

test("release checks decode escaped secrets, contacts and encoded private links before matching", () => {
  const slash = String.fromCharCode(92);
  const items = [
    ["email", ["example", "example.test"].join("%2540")],
    ["email", ["writer", "example.test"].join(slash + "u0040")],
    ["secret", token.replace("_", slash + "x5f")],
    ["secret", token.replace("_", "%5f")],
    ["private-host", "private." + "gateway"],
    ["telegram", "https://t.me/" + encodeURIComponent("+ExampleInviteCode")],
    ["private-ip", [100,101,102,103].join("%2e")],
  ];
  for (const [code, value] of items) {
    const issues = scanText("safe\n" + value, "text.md");
    assert.ok(issues.some(issue => issue.code === code && issue.line === 2), code);
    assert.ok(!JSON.stringify(issues).includes(value));
  }
});

test("operators can enforce a private local dictionary on filenames, unstaged text and staged blobs without exporting it", t => {
  const { root, run, write } = repo(t);
  const dictionary = root + "-terms";
  t.after(() => rmSync(dictionary, { force: true }));
  const topic = "unpublished-source";
  writeFileSync(dictionary, topic + "\n" + "Sample [Student]\n", { mode: 0o600 });
  write("draft.md", "Sample [Student]\n");
  run("add", "draft.md");
  write("draft.md", "clean\n");
  write(topic + ".md", "local\n");
  write("personal", "UnpubLished-\u202esource");
  const issues = scanRepository(root, { termsFile: dictionary }).issues;
  for (const origin of ["index", "staged-diff", "worktree", "filename"]) {
    assert.ok(issues.some(i => i.code === "private-term" && i.origin === origin), origin);
  }
  assert.ok(!JSON.stringify(issues).includes(topic));
  const res = spawnSync(process.execPath, [gate], { cwd: root, encoding: "utf8",
    env: { ...process.env, SB_PRIVATE_TERMS_FILE: dictionary } });
  assert.equal(res.status, 1);
  assert.match(res.stderr, /private-term/);
  assert.ok(!res.stderr.includes(topic));
  write("local.txt", topic);
  assert.throws(() => scanRepository(root, { termsFile: join(root, "local.txt") }), /PRIVATE_TERMS/);
  assert.throws(() => scanRepository(root, { termsFile: dictionary + "-missing" }), /PRIVATE_TERMS/);
});

test("the release scan treats synthetic parser test files the same as the rest of the export", () => {
  const privateLink = ["https://t.me", "c", 44, 1].join("/");
  assert.ok(scanText(privateLink, "tests/probe.mjs").some(i => i.code === "telegram"));
  assert.ok(scanText(privateLink, "src/reader.mjs").some(i => i.code === "telegram"));
});

test("private profiles and operator metadata fail the scan even without an operator dictionary", t => {
  const { root, write, run } = repo(t);
  const folder = "integrations/personal-client";
  mkdirSync(join(root, folder), { recursive: true });
  write(folder + "/mcp.json", "{}");
  write("project-profile.yaml", "local");
  write("config.local.json", "{}");
  mkdirSync(join(root, "Integrations"));
  write("Integrations/unknown-client.json", "{}");
  write("arbitrary.json", JSON.stringify([{ name: "demo", project: "alpha", template: "pi" }], null, 2));
  run("add", ".");
  write("arbitrary.json", "{}");
  const { issues } = scanRepository(root);
  assert.ok(issues.some(i => i.origin === "index" && i.code === "private-overlay"));
  assert.equal(issues.filter(i => i.origin === "filename" && i.code === "private-overlay").length, 4);
  assert.ok(!JSON.stringify(issues).includes("personal-client"));
});

test("private project terms cover scope selectors and aliases without flagging technical prose", t => {
  const { root, write, run } = repo(t);
  const dictionary = root + "-terms";
  t.after(() => rmSync(dictionary, { force: true }));
  writeFileSync(dictionary, "project:analysis\n", { mode: 0o600 });
  write("guide", "Text analysis.\n--project Analysis\nSB_PROJECTS=team-one,analysis\n");
  write("receipt.json", JSON.stringify({ project: "ＡＮＡＬＹＳＩＳ" }, null, 2));
  write("split.json", '{\n  "project":\n    "analysis"\n}');
  run("add", ".");
  const scan = () => scanRepository(root, { termsFile: dictionary });
  const issues = scan().issues.filter(i => i.origin === "index" && i.code === "private-term");
  assert.deepEqual(issues.filter(i => i.path === "guide").map(i => i.line), [2, 3]);
  assert.ok(issues.some(i => i.path === "receipt.json"));
  assert.ok(issues.some(i => i.path === "split.json" && i.line === 2));
  chmodSync(dictionary, 0o644);
  assert.throws(scan, /INVALID_PRIVATE_TERMS/);
});
