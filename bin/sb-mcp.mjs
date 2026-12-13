#!/usr/bin/env node
import { openMemory } from "../src/memory/store.mjs";
import { createTools } from "../src/agent/tools.mjs";
import { parse, number, settings, safeError } from "../src/agent/options.mjs";
import { serveStdio } from "../src/agent/rpc.mjs";
import { checkListener, serveHttp } from "../src/agent/http.mjs";
import { once } from "node:events";

async function main() {
  const { values, positionals } = parse(process.argv.slice(2), ["db", "project", "allow-write", "preload", "embed", "rerank", "http", "help"]);
  if (positionals.length) throw Error("UNEXPECTED_ARGUMENTS");
  if (values.help) {
    process.stdout.write("sb-mcp [--db PATH] [--project NAME] [--allow-write] [--preload] [--http PORT] [--embed] [--rerank]\n");
    return;
  }
  const opts = settings(values);
  const allowWrite = values["allow-write"] ?? false;
  const port = values.http === undefined ? undefined : number(values.http);
  const token = process.env.SB_MCP_TOKEN;
  if (port !== undefined) checkListener(port, token);
  const memory = openMemory(opts.db, { project: opts.project, writable: allowWrite });
  try {
    if (values.preload) memory.vectors.preload(values.embed ? process.env.SB_EMBED_MODEL : undefined);
    const tools = createTools(memory, { ...opts, allowWrite });
    if (!port) await serveStdio(tools);
    else {
      const server = serveHttp({ tools, port, token });
      const stop = () => server.close();
      process.once("SIGINT", stop);
      process.once("SIGTERM", stop);
      await once(server, "listening");
      process.stderr.write(`second-brain ready on http://127.0.0.1:${port}/mcp\n`);
      await once(server, "close");
    }
  } finally { memory.close(); }
}
try { await main(); }
catch (err) {
  console.error("sb-mcp " + safeError(err));
  process.exitCode = 1;
}
