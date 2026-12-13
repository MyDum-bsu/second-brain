#!/usr/bin/env node
import { linkSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parse, safeError, settings } from "../src/agent/options.mjs";
import { rpcSession, META, MODERN } from "../src/agent/rpc.mjs";
import { createTools } from "../src/agent/tools.mjs";
import { migrateLegacy, requireNewTarget } from "../src/memory/migrate.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { dataOnly } from "../src/memory/policy.mjs";

// Exercise the same RPC surface the agent will see before publishing any file.
async function verify(path, migration) {
  const memory = openMemory(path);
  try {
    const session = rpcSession(createTools(memory));
    const call = async (method, params = {}) => {
      const reply = await session.handle({ jsonrpc: "2.0", id: 1, method,
        params: { ...params, _meta: { [META + "protocolVersion"]: MODERN, [META + "clientCapabilities"]: {} } } });
      if (reply?.error || reply?.result?.isError) throw Error("MCP_CHECK_FAILED");
      return reply.result;
    };
    const { tools } = await call("tools/list");
    if (tools.length !== 7 || tools.some(tool => !tool.annotations.readOnlyHint)) throw Error("UNSAFE_TOOLSET");
    const { structuredContent: health } = await call("tools/call", { name: "sb_stats", arguments: {} });
    const total = memory.db.prepare("SELECT count(*) AS n FROM sb_items").get().n;
    if (!total || !health.total) throw Error("EMPTY_PROJECTION");
    if (health.trust_level !== "DATA_ONLY" || health.executable !== false || total !== migration.posts + migration.comments + migration.cards) {
      throw Error("INVALID_PROJECTION");
    }
    return dataOnly({ migration, health, tools: tools.length });
  } finally { memory.close(); }
}

export async function cutover({ source, target }) {
  if (!source) throw Error("SOURCE_REQUIRED");
  requireNewTarget(target);
  mkdirSync(dirname(target), { recursive: true, mode: 0o700 });
  const scratch = mkdtempSync(join(dirname(target), ".sb-cutover-"));
  const staged = join(scratch, "ready.sqlite");
  try {
    const migration = await migrateLegacy(source, staged);
    const result = await verify(staged, migration);
    requireNewTarget(target);
    linkSync(staged, target);
    return result;
  } finally { rmSync(scratch, { recursive: true, force: true }); }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    const { values, positionals } = parse(process.argv.slice(2), ["source", "target"]);
    if (positionals.length) throw Error("INVALID_OPTIONS");
    const { db, project } = settings({ db: values.target });
    if (project !== "shared" && project !== "all") throw Error("PROJECT_SCOPE");
    console.log(JSON.stringify(await cutover({ source: values.source, target: db })));
  } catch (err) {
    console.error("cutover " + safeError(err));
    process.exitCode = 1;
  }
}
