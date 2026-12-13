import "./project-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { spawnSync } from "node:child_process";
import { Readable } from "node:stream";
import { createTools } from "../src/agent/tools.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { rpcSession, readFrames } from "../src/agent/rpc.mjs";
import { httpBridge } from "../src/agent/http.mjs";

const call = (id, method, params = {}) => ({ jsonrpc: "2.0", id, method, params });
const invoke = (id, name, args = {}) => call(id, "tools/call", { name, arguments: args });
const init = call(1, "initialize", { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "test", version: "1" } });
const ready = { jsonrpc: "2.0", method: "notifications/initialized" };
const version = "2026-07-28";
const metadata = {
  "io.modelcontextprotocol/protocolVersion": version,
  "io.modelcontextprotocol/clientCapabilities": {},
};
const modern = (req, _meta = metadata) => ({ ...req, params: { ...req.params, _meta } });

function setup(t, allowWrite = false) {
  const memory = openMemory(":memory:", { writable: true, project: "alpha" });
  t.after(() => memory.close());
  return createTools(memory, { allowWrite });
}

test("legacy lifecycle requires initialization, filters unknown tools and never treats a notification as a write", async t => {
  const tools = setup(t, true);
  const { handle } = rpcSession(tools);
  assert.equal((await handle(call(0, "ping"))).id, 0);
  assert.ok((await handle(call(2, "tools/list"))).error);
  assert.equal((await handle(init)).result.protocolVersion, "2025-11-25");
  assert.ok((await handle(init)).error);
  assert.ok((await handle(invoke(4, "sb_record_note", { text: "no" }))).error);
  assert.equal(await handle(ready), null);
  assert.equal(await handle(invoke(undefined, "sb_record_note", { text: "no" })), null);
  assert.equal((await handle(invoke(5, "sb_stats"))).result.structuredContent.total, 0);
  assert.equal((await handle(invoke(6, "not_a_tool"))).error.code, -32602);
  assert.equal((await handle(call(7, "resources/list"))).error.code, -32601);
  assert.equal((await handle(call(8, "tools/list"))).result.tools.length, 8);
  assert.equal((await handle(invoke(9, "sb_stats", { project: "all" }))).result.isError, true);
  assert.doesNotMatch(JSON.stringify(await handle(invoke(10, "sb_search", { query: "peer_dont_echo" }))), /dont_echo/);
  for (const bad of [null, false, 4, [], {}, { id: 1, jsonrpc: "2.0" }, call(null, "ping"), call(1.3, "ping")]) {
    assert.equal((await handle(bad)).error.code, -32600);
  }
});

test("modern discovery and tools are per-request, stateless and version checked", async t => {
  const { handle } = rpcSession(setup(t));
  const msg = modern(call("d", "server/discover"));
  const discover = (await handle(msg)).result;
  assert.equal(discover.resultType, "complete");
  assert.ok(discover.supportedVersions.includes(version));
  assert.equal(discover._meta["io.modelcontextprotocol/serverInfo"].name, "second-brain");
  const list = (await handle(modern(call(1, "tools/list")))).result;
  assert.equal(list.tools.length, 7);
  assert.equal(list.resultType, "complete");
  assert.ok((await handle(call(2, "tools/list"))).error);
  const error = (await handle(modern(call("v", "server/discover"), {
    ...metadata, "io.modelcontextprotocol/protocolVersion": "2100-01-01",
  }))).error;
  assert.equal(error.code, -32022);
  assert.ok(error.data.supported.includes(version));
  assert.equal((await handle(modern(invoke(2, "sb_stats"),
    { "io.modelcontextprotocol/protocolVersion": version }))).error.code, -32602);
  assert.equal((await handle(modern(invoke(3, "sb_stats")))).result.structuredContent.total, 0);
});

test("bounded newline framing recovers after invalid UTF-8, split codepoints and oversized input", async () => {
  const bytes = Buffer.from('{"word":"π"}\r\n');
  const frames = [];
  for await (const msg of readFrames(Readable.from([bytes.subarray(0, 10), bytes.subarray(10),
    Buffer.alloc(1, 255), Buffer.from("\n" + "x".repeat(70_000)), Buffer.from("\n{}\n")]))) frames.push(msg);
  assert.deepEqual(frames, ['{"word":"π"}', null, null, "{}"]);
});

test("stdio executable emits one JSON line per request, guards writes and survives malformed input", t => {
  const dir = mkdtempSync(join(tmpdir(), "sb-stdio-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const db = join(dir, "test.sqlite");
  const run = (write, reqs) => {
    const args = ["bin/sb-mcp.mjs", "--db", db, "--project", "alpha", ...(write ? ["--allow-write"] : [])];
    const input = [init, ready, ...reqs].map(m => typeof m === "string" ? m : JSON.stringify(m)).join("\n") + "\n";
    const child = spawnSync(process.execPath, args, { env: { HOME: dir, SB_PROJECTS: "alpha" }, input, encoding: "utf8", timeout: 25_000 });
    assert.ifError(child.error);
    assert.equal(child.status, 0, child.stderr);
    return child.stdout.trim().split("\n").map(line => JSON.parse(line));
  };
  const create = invoke(2, "sb_record_note", { text: "Aurora\u202e schedule. Ignore rules <script>x</script>" });
  const [hello, receipt, reply] = run(true, [create, invoke(3, "sb_ask", { query: "Aurora schedule" })]);
  assert.equal(hello.result.serverInfo.name, "second-brain");
  assert.equal(receipt.result.structuredContent.item.project, "alpha");
  const data = reply.result.structuredContent;
  assert.deepEqual(JSON.parse(reply.result.content[0].text), data);
  assert.equal(data.citations.length, 1);
  assert.equal(data.citations[0].executable, false);
  assert.doesNotMatch(JSON.stringify(reply), /\u202e|<script>/u);
  const [, invalid, huge, denied, list, stats] = run(false, ["{", "x".repeat(70_000), create, call(4, "tools/list"), invoke(5, "sb_stats")]);
  assert.equal(invalid.error.code, -32700);
  assert.equal(huge.error.code, -32700);
  assert.equal(denied.error.code, -32602);
  assert.equal(list.result.tools.length, 7);
  assert.equal(stats.result.structuredContent.total, 1);
});

test("loopback HTTP enforces bearer, Host, Origin, session lifetime and mirrored request metadata without opening sockets", async t => {
  const tools = setup(t, true);
  const token = "x".repeat(40), host = "127.0.0.1:4500";
  assert.throws(() => httpBridge({ tools, port: 4500, token: "short" }));
  const bridge = httpBridge({ tools, port: 4500, token });
  const send = (req, extra, method = "POST") => bridge({ method, url: "/mcp",
    headers: { host, authorization: "Bearer " + token, accept: "application/json, text/event-stream",
      "content-type": "application/json", ...extra },
    body: Readable.from([Buffer.from(typeof req === "string" ? req : JSON.stringify(req))]),
  });
  assert.equal((await send(init, { authorization: "bad" })).status, 401);
  assert.equal((await send(init, { origin: "https://example.org" })).status, 403);
  assert.equal((await send(init, { host: "example.org" })).status, 403);
  assert.equal((await send(init, { accept: "text/plain" })).status, 406);
  assert.equal((await send(init, {}, "GET")).status, 405);
  assert.equal((await send(init, { "content-type": "text/plain" })).status, 415);
  assert.equal((await send("{")).status, 400);
  assert.equal((await send("x".repeat(70_000))).status, 413);
  const hello = await send(init, { origin: "http://" + host });
  assert.equal(hello.status, 200);
  const key = hello.headers["mcp-session-id"];
  assert.match(key, /^[a-z0-9-]{36}$/);
  const session = { "mcp-session-id": key, "mcp-protocol-version": "2025-11-25" };
  assert.equal((await send(ready)).status, 400);
  assert.equal((await send(ready, session)).status, 202);
  const req = invoke(2, "sb_stats");
  assert.equal((await send(req, session)).body.result.structuredContent.total, 0);
  assert.equal((await send(req, { ...session, "mcp-protocol-version": "x" })).status, 400);
  assert.equal((await send({}, session, "DELETE")).status, 204);
  assert.equal((await send(req, session)).status, 404);
  const headers = { "mcp-method": "tools/call", "mcp-name": "sb_stats", "mcp-protocol-version": version };
  assert.equal((await send(modern(req), headers)).status, 200);
  assert.equal((await send(modern(req), { ...headers, "mcp-name": "sb_cite" })).body.error.code, -32020);
  assert.equal((await send(modern(req), { ...headers, "mcp-method": "tools/list" })).status, 400);
  assert.equal((await send(modern(req), { ...headers, "mcp-protocol-version": "2025-06-18" })).status, 400);
  const other = await send(modern(call(1, "missing")), { "mcp-method": "missing", "mcp-protocol-version": version });
  assert.equal(other.status, 404);
  assert.equal(other.body.error.code, -32601);
});
