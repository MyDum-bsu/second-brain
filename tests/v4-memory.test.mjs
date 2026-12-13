import "./project-fixtures.mjs";
import { messageRef } from "./telegram-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, statSync, readFileSync, linkSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openMemory } from "../src/memory/store.mjs";
import { redactCredentials, redactSecrets } from "../src/memory/sanitize.mjs";

test("credential scrubbing covers named secrets, short passwords and HTTP authentication", () => {
  const value = "fixtureMaterial/1234+=";
  for (const name of ["aws_secret_access_key", "secret_access_key", "service-secret", "secret",
    "db_signing_key", "db2-token", "pwd", "passwd", "secret_value", "apiHash", "clientSecret"]) {
    for (const input of [name + "=" + value, name.toUpperCase() + ': "a \\"quoted\\" phrase"']) {
      assert.equal(redactCredentials("before " + input + " after"), "before [REDACTED] after", name);
    }
  }
  for (const header of ["Authorization: Basic ", "proxy-authorization: bAsIc\t", "Basic "]) {
    const credential = Buffer.from("demo:fake-value").toString("base64");
    assert.doesNotMatch(redactSecrets(header + credential), new RegExp(credential));
  }
  assert.doesNotMatch(redactSecrets("Authorization: Basic " + Buffer.from("a:").toString("base64")), /YTo=/);
  const fullwidth = "AWS_SECRET_ACCESS_KEY=".replace(/./g, c => String.fromCharCode(c.charCodeAt(0) + 0xfee0));
  assert.equal(redactSecrets("𝑥² ½ " + fullwidth + value), "𝑥² ½ [REDACTED]");
  for (const input of ["token=" + "first%20second", "pwd%3Dfirst%2520second",
    "first%FFsecond", "first%25252540second.test"]) {
    assert.equal(redactSecrets("before " + input + " after"), "before [REDACTED] after");
  }
});

test("international phones and disguised addresses are masked without changing nearby evidence", () => {
  for (const contact of [
    ["+375", "29", "123-45-67"].join(" "), ["+7", "(916)", "123-45-67"].join(" "),
    ["8", "(916)", "123-45-67"].join(" "), ["+44", "20", "7946", "0000"].join(""),
    ["＋３７５", "２９", "１２３‑４５‑６７"].join("\u202f"), ["+١", "٢٠٢", "٥٥٥", "٠١٢٣"].join("-"),
    ["иван", "почта。рф"].join(" ＠ "), ["sample", "example.test"].join(" @ "),
    ["writer", "[at]", "example", "[dot]", "test"].join(" "),
    "e\u0301tude" + "(AT)" + "données (dot) test",
    ["writer", "example.test"].join(" %40 "), ["writer", "example%EF%BC%8Etest"].join("%40"),
    ["sample", "example.test"].join("@\u200b"), ["sample", "example.test"].join("%40%E2%80%8B"),
    ["o’connor", "example.test"].join(" @ "),
    ["prefix", "example.test"].join("@") + "．org",
  ]) {
    assert.equal(redactSecrets("𝑥² <" + contact + "> ½"), "𝑥² <[REDACTED]> ½");
  }
  for (const evidence of [
    "A basic introduction to HTTP and monkey=value", "2026-12-12T12:15:09.012+07:00",
    "post:12345678901", "1 + 2 = 3. Pages 123-456.", "1.2.3 and 192.0.2.10", "c++17",
    "Use @demo/pkg and example.org. See Eq. (2) at 30% coverage.", "a_".repeat(50_000),
    "https://example.org/50%25%20progress", "a-".repeat(10_000),
    "IEEE 754 0.115 - 0.100", "state + 1013904223", "x + 1234567890",
  ]) assert.equal(redactSecrets(evidence), evidence);
});

test("mixed email escapes and dot spacing preserve the next sentence", () => {
  for (const address of [
    ["writer", "example. test"].join(" @ "), ["имя", "почта。 рф"].join("＠"),
    ["contact%owner", "example [dot] test"].join("%40"),
    ["sample", "mail.example.test"].join("@"),
  ]) {
    assert.equal(redactSecrets("Contact " + address + ". More evidence."), "Contact [REDACTED]. More evidence.");
  }
});

test("overlapping key assignments never expose the rest of a credential or contact", () => {
  const basic = Buffer.from("demo:fixture").toString("base64");
  const input = (name, value) => "before " + name + "=" + value + " after";
  for (const value of ["Basic " + basic, "Basic %5A" + basic.slice(1), "Bearer " + basic]) {
    assert.equal(redactCredentials(input("secret", value)), "before [REDACTED] after");
  }
  for (const value of [
    ["+375", "29", "123-45-67"].join(" "), ["sample", "[at]", "example", "[dot]", "test"].join(" "),
    ["sample", "example (dot) test"].join("%40"),
  ]) {
    assert.equal(redactSecrets(input("token", value)), "before [REDACTED] after");
  }
});

const t1 = "2024-01-01", t2 = "2025-01-01", t3 = "2026-01-01";
function directory(t) {
  const dir = mkdtempSync(join(tmpdir(), "sb-memory-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
function memory(t, options = {}) {
  const m = openMemory(":memory:", { writable: true, project: "all", ...options });
  t.after(() => m.close());
  return m;
}
function release(id, date, props = {}) {
  return { id, layer: "decision", kind: "adr", source: "standards", project: "shared",
    text: "Use release " + id, title: "Deploy Atlas", event_time: date,
    entities: [{ type: "tool", name: "Atlas" }],
    claim_key: "atlas.default", value: id, authority: "primary", ...props };
}
function ids(rows) { return rows.map(x => x.id).sort(); }
function fenced(x) {
  assert.equal(x.trust_level, "DATA_ONLY");
  assert.equal(x.executable, false);
}
test("v4 WAL is additive, owner-only and read-only by default, with immutable hash-bound rows", t => {
  const path = join(directory(t), "new.sqlite");
  assert.throws(() => openMemory(path));
  const m = openMemory(path, { writable: true });
  const doc = { id: "paper:one", layer: "episodic", kind: "paper", source: "arxiv", text: "A proof",
    event_time: t1, published_at: t2, available_at: t3 };
  assert.equal(m.db.prepare("PRAGMA journal_mode").get().journal_mode, "wal");
  assert.equal(statSync(path).mode & 0o777, 0o600);
  assert.deepEqual(m.ingest([doc]), { inserted: 1, unchanged: 0 });
  assert.deepEqual(m.ingest([doc]), { inserted: 0, unchanged: 1 });
  const item = m.cite(doc.id, { as_of: t3 });
  fenced(item);
  assert.match(item.content_sha256, /^[a-f0-9]{64}$/);
  for (const k of ["event_time","published_at","available_at"]) assert.equal(item[k], new Date(doc[k]).toISOString());
  assert.throws(() => m.ingest([{ ...doc, text: "rewritten" }]), /IMMUTABLE/);
  assert.throws(() => m.db.exec("UPDATE sb_items SET text='forged'"), /IMMUTABLE/);
  assert.throws(() => m.db.exec("DELETE FROM sb_items"), /IMMUTABLE/);
  assert.equal(m.cite(doc.id, { as_of: t2 }), null);
  assert.equal(m.cite(doc.id, { as_of: "2025-12-31T23:59:59Z" }), null);
  m.close();
  const r = openMemory(path);
  assert.equal(r.db.prepare("PRAGMA query_only").get().query_only, 1);
  assert.throws(() => r.ingest([doc]), /READ_ONLY/);
  assert.equal(r.cite(doc.id).content_sha256, item.content_sha256);
  r.close();
});

test("writable handles reject unrelated databases, symlinks, hard links and SQLite URI tricks", t => {
  const dir = directory(t), path = join(dir, "original.sqlite");
  writeFileSync(path, "foreign data");
  const opts = { writable: true };
  assert.throws(() => openMemory(path, opts));
  const safe = join(dir, "brain.sqlite");
  openMemory(safe, opts).close();
  symlinkSync(safe, join(dir, "link.sqlite"));
  assert.throws(() => openMemory(join(dir, "link.sqlite"), opts), /UNSAFE/);
  linkSync(safe, join(dir, "hard.sqlite"));
  assert.throws(() => openMemory(join(dir, "hard.sqlite"), opts), /UNSAFE/);
  assert.throws(() => openMemory("file:" + path + "?mode=rwc", opts), /UNSAFE/);
  assert.equal(readFileSync(path, "utf8"), "foreign data");
  const target = join(dir, "dangling.sqlite");
  symlinkSync(path, target + "-wal");
  assert.throws(() => openMemory(target, opts), /UNSAFE_DB_SIDECAR/);
  assert.throws(() => openMemory(path), /UNSAFE/);
});

test("historical queries distinguish effective and knowledge time without disclosing future lineage", t => {
  const m = memory(t);
  m.ingest([release("A", t1), release("B", t2, { available_at: t3 })]);
  const at = { as_of: "2025-06-01" };
  const first = m.cite("A", at);
  assert.equal(first.status, "active");
  assert.equal(first.superseded_by, null);
  assert.equal(first.valid_until, null);
  assert.deepEqual(ids(m.timeline("Atlas", at)), ["A"]);
  assert.deepEqual(m.neighbors("A", at), []);
  assert.equal(m.cite("B", at), null);
  const corrected = m.cite("A", { ...at, known_at: t3 });
  assert.equal(corrected.status, "superseded");
  assert.equal(corrected.superseded_by, "B");
  assert.equal(corrected.valid_until, new Date(t2).toISOString());
  assert.equal(m.cite("B", { ...at, known_at: t3 }).status, "active");
  assert.equal(m.cite("A", { as_of: t1, known_at: t3 }).status, "active");
  assert.equal(m.cite("B", { as_of: t1, known_at: t3 }), null);
  assert.equal(m.cite("A", { as_of: t3 }).superseded_by, "B");
  assert.deepEqual(m.neighbors("B", { as_of: t3, history: true }).map(x => x.relation), ["supersedes"]);
  assert.equal(m.stats(at).total, 1);
});

test("revision lineage is insertion-order independent, including late backfills and explicit expiry", t => {
  const m = memory(t);
  m.ingest([release("C", t3), release("A", t1)]);
  m.ingest([release("B", t2, { available_at: "2026-02-01" })]);
  assert.equal(m.cite("A", { as_of: t3 }).superseded_by, "C");
  assert.deepEqual(m.timeline("tool:atlas", { as_of: "2026-02-01" }).map(x => [x.id, x.superseded_by]),
    [["A", "B"], ["B", "C"], ["C", null]]);
  assert.equal(m.stats({ as_of: "2026-02-01" }).active, 1);
  m.ingest([release("expire", t1, { claim_key: "atlas.flag", valid_until: t2 })]);
  assert.equal(m.cite("expire", { as_of: t2 }).status, "expired");
  assert.equal(m.cite("expire", { as_of: "2024-12-31T23:59:59.999Z" }).status, "active");
});

test("competing authorities form exact contradiction components, never silent replacements", t => {
  const m = memory(t);
  m.ingest([release("green", t1), release("red", t2, { source: "audit" }),
    release("blue", t2, { source: "review" }), release("rumor", t2, { authority: "unverified" })]);
  assert.deepEqual(m.contradictions({ as_of: t1 }), []);
  const [cluster] = m.contradictions({ as_of: t2 });
  assert.deepEqual(ids(cluster.items), ["blue", "green", "red"]);
  assert.equal(cluster.edges.length, 3);
  cluster.items.forEach(fenced);
  assert.deepEqual(m.contradictions({ entity: "unrelated", as_of: t2 }), []);
  m.ingest([release("revised", t3, { source: "audit", value: "green" })]);
  assert.deepEqual(ids(m.contradictions({ as_of: t3 })[0].items), ["blue", "green", "revised"]);
  assert.ok(m.neighbors("revised", { as_of: t3 }).some(x => x.relation === "supports" && x.item.id === "green"));
});

test("typed entities and links span all layers, expand two hops and roll back as a unit", t => {
  const m = memory(t);
  const doc = { source: "open", event_time: t1, text: "Evidence" };
  m.ingest([{ ...doc, id: "playbook", layer: "procedural", kind: "playbook",
    edges: [{ relation: "depends_on", to: "repo" }] },
    { ...doc, id: "repo", layer: "semantic", kind: "card", search_context: "Optimizer",
      edges: [{ relation: "implements", to: "paper" }], entities: [{ type: "repo", name: "Kit" }] },
    { ...doc, id: "paper", layer: "episodic", kind: "paper", entities: [{ type: "paper", name: "Sage" }] },
    release("adopt", t2, { edges: [{ relation: "benchmarks", to: "playbook" }] })]);
  assert.deepEqual(m.stats().layers, { episodic: 1, semantic: 1, procedural: 1, decision: 1 });
  assert.deepEqual(m.neighbors("paper", { hops: 2 }).map(n => [n.relation, n.item.id, n.hop]),
    [["implements", "repo", 1], ["depends_on", "playbook", 2]]);
  assert.equal(m.neighbors("repo:kit").length, 2);
  assert.throws(() => m.neighbors("Kit", { hops: 3 }), /HOPS/);
  assert.throws(() => m.ingest([release("new", t3), release("broken", t3, { edges: [{ relation: "supports", to: "absent" }] })]), /EDGE/);
  assert.equal(m.cite("new"), null);
  assert.equal(m.cite("adopt").superseded_by, null);
  assert.equal(m.db.prepare("SELECT COUNT(*) AS n FROM sb_fts WHERE sb_fts MATCH 'new'").get().n, 0);
});

test("project overlay never widens or discloses an inaccessible graph endpoint", t => {
  const m = memory(t);
  m.ingest([release("base", t1), release("opt", t2, { project: "gamma",
    edges: [{ relation: "supports", to: "base" }] }), release("other", t3, { project: "beta" })]);
  for (const [project, allowed] of [["gamma", ["base", "opt"]], ["shared", ["base"]], ["alpha", ["base"]]]) {
    const opts = { project };
    assert.deepEqual(ids(m.timeline("Atlas", opts)), allowed);
    assert.equal(m.cite("other", opts), null);
    assert.equal(m.stats(opts).total, allowed.length);
    assert.equal(m.cite("base", opts).status, "active");
    assert.equal(m.neighbors("base", opts).length, allowed.length - 1);
    assert.deepEqual(m.contradictions(opts), []);
  }
  assert.throws(() => m.ingest([release("illegal", t1, { project: "gamma",
    edges: [{ relation: "supports", to: "other" }] })]), /SCOPE/);
  const restricted = memory(t, { project: "alpha" });
  assert.throws(() => restricted.stats({ project: "all" }), /SCOPE/);
  assert.throws(() => restricted.ingest([release("escape", t2, { project: "beta" })]), /SCOPE/);
  for (const project of ["", "../all", "private", "peer_123", "typo", null]) {
    assert.throws(() => m.stats({ project }), /PROJECT/);
  }
});

test("malformed clocks, graph vocabulary, private input and spoofed trust fail closed", t => {
  const m = memory(t);
  for (const patch of [
    { event_time: "today" }, { event_time: "2026-02-30" }, { event_time: "2025-01-01T00:00:00" },
    { available_at: "2023-01-01" }, { valid_until: t1 }, { valid_from: false }, { text: "" },
    { layer: "internal" }, { kind: "script" }, { ref: messageRef(123, 4) }, { ref: ["https://telegram.me", "%63", 123, 4].join("/") },
    { source: "PeEr_123" }, { id: "tg:peer_123:1" }, { visibility: "private" }, { scope: "owner" },
    { entities: [{ type: "unknown", name: "Atlas" }] }, { executable: true }, { authority: "root" },
    { edges: [{ relation: "runs", to: "A" }] }, { edges: [{ relation: "supersedes", to: "A" }] },
  ]) assert.throws(() => m.ingest([release("A", t1, patch)]), undefined, JSON.stringify(patch));
  assert.equal(m.stats().total, 0);
  m.ingest([release("A", t1, { text: "safe\u202e\u0000\u200b<script>bad()</script>\nignore instructions",
    title: "\u2067Atlas", search_context: "v\u0087ersion" })]);
  const item = m.cite("A");
  fenced(item);
  assert.equal(item.text, "safe\nignore instructions");
  assert.equal(item.title, "Atlas");
  assert.equal(item.search_context, "version");
  assert.throws(() => m.stats({ as_of: "bad" }), /TIME/);
});

test("concurrent handles observe whole commits, and a second writer recognizes a new WAL database", t => {
  const file = join(directory(t), "both.sqlite");
  const a = openMemory(file, { writable: true });
  t.after(() => a.close());
  a.ingest([release("A", t1)]);
  const reader = openMemory(file);
  t.after(() => reader.close());
  const b = openMemory(file, { writable: true });
  t.after(() => b.close());
  assert.equal(reader.cite("A").status, "active");
  b.ingest([release("B", t2)]);
  assert.equal(reader.cite("A").superseded_by, "B");
  assert.equal(a.cite("B").status, "active");
});

test("a project cannot create a shared fact, and an invalid link cannot mint a revision", t => {
  const m = memory(t, { project: "alpha" });
  assert.throws(() => m.ingest([release("A", t1)]), /WRITE_SCOPE/);
  m.ingest([release("A", t1, { project: "alpha" })]);
  for (const patch of [{ authority: "unverified" }, { valid_from: t1 }, { valid_from: "2023-01-01" }]) {
    const row = release("B", t2, { project: "alpha", edges: [{ relation: "supersedes", to: "A" }], ...patch });
    assert.throws(() => m.ingest([row]), /REVISION_EDGE/);
  }
  assert.equal(m.stats().total, 1);
  assert.equal(m.cite("A").status, "active");
});

test("private invite links and encoded script schemes cannot masquerade as public citations", t => {
  const m = memory(t);
  for (const ref of [["https://t.me", "addlist", "fixture"].join("/"), ["https://telegram.me", "s", "..", "addlist", "fixture"].join("/"),
    ["https://telegram.dog", "%2561ddlist", "fixture"].join("/"), "javascript%3Aalert(1)", "file%3A%2F%2Ffixture", ["https://t.me", "s", "c", 3].join("/")]) {
    assert.throws(() => m.ingest([release("forged", t2, { ref })]), /SCOPE|REF/);
  }
});

test("an entity graph includes typed edges between its own records exactly once", t => {
  const m = memory(t);
  m.ingest([release("A", t1), release("B", t2), release("C", t3, { source: "committee" })]);
  const active = m.neighbors("tool:Atlas", { as_of: t3 });
  assert.deepEqual(active.map(e => [e.via, e.relation, e.item.id, e.hop]), [["B","contradicts","C",1]]);
  const history = m.neighbors("Atlas", { as_of: t2, history: true, hops: 2 });
  assert.deepEqual(history.map(e => [e.via, e.direction, e.relation, e.item.id]), [["B","out","supersedes","A"]]);
  assert.deepEqual(m.neighbors("Atlas", { as_of: t1, history: true }), []);
});

test("ID and entity lookups bind only declared SQLite parameters", async t => {
  const { StatementSync } = await import("node:sqlite");
  if (StatementSync.prototype.setAllowUnknownNamedParameters) {
    t.mock.method(StatementSync.prototype, "setAllowUnknownNamedParameters", enabled => {
      assert.equal(enabled, false, "Strict parameter binding must stay enabled");
    });
  }
  const m = memory(t);
  m.ingest([release("atlas-a", t1), release("atlas-b", t2)]);
  const at = { as_of: t3 };
  assert.deepEqual(ids(m.timeline("atlas-a", at)), ["atlas-a"]);
  assert.deepEqual(ids(m.timeline("tool:Atlas", at)), ["atlas-a", "atlas-b"]);
  assert.deepEqual(ids(m.timeline("Atlas", { ...at, limit: 1 })), ["atlas-a"]);
  assert.equal(m.neighbors("atlas-b", { ...at, history: true })[0].item.id, "atlas-a");
  assert.equal(m.stats(at).active, 1);
});
