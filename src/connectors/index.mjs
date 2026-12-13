import { resolve } from "node:path";
import { channelName, jsonLines, list, readFile, repoName, requirePublic } from "./common.mjs";
import { optimization, science, shad, telegram } from "./public.mjs";
import { catalog, decisions, deltas, recall } from "./bridges.mjs";
import { clean, scopeFor } from "../memory/policy.mjs";

function records(data, opts) {
  return list(data).map(row => {
    requirePublic(row, opts.project);
    return row;
  });
}

const loaders = Object.freeze({ telegram, shad, optimization, "agent-catalog": catalog,
  "tool-deltas": deltas, recallsvc: recall, "decision-ledger": decisions,
  "science-radar": science, arxiv: science, github: science, jsonl: records });
export const connectors = Object.freeze(Object.keys(loaders));

function route(opts) {
  switch (opts.name) {
    case "telegram": return new URL("https://t.me/s/" + channelName(opts.channel));
    case "github": return new URL("https://api.github.com/repos/" + repoName(opts.repo));
    case "arxiv": {
      const url = new URL("https://export.arxiv.org/api/query");
      url.searchParams.set("search_query", "all:" + clean(opts.query, 300, true));
      url.searchParams.set("max_results", "25");
      return url;
    }
    case "recallsvc": {
      if (!opts.token || !opts.approved?.length || opts.project === "shared") throw Error("RECALL_APPROVAL_REQUIRED");
      const base = new URL(opts.url);
      if (base.username || base.password || base.search || base.hash || base.pathname !== "/" ||
        (base.protocol !== "https:" && !(base.protocol === "http:" && base.hostname === "127.0.0.1"))) throw Error("INVALID_RECALL_URL");
      const url = new URL("/api/search", base);
      url.searchParams.set("q", clean(opts.query, 300, true));
      url.searchParams.set("mode", "fts");
      url.searchParams.set("project", opts.project);
      return url;
    }
    default: throw Error("CONNECTOR_INPUT_REQUIRED");
  }
}

async function remote(opts) {
  if (opts.allowNetwork !== true) throw Error("NETWORK_DISABLED");
  const url = route(opts);
  const headers = opts.name === "recallsvc" ? { authorization: "Bearer " + opts.token } : {};
  const res = await (opts.fetchImpl ?? fetch)(url, { headers, redirect: "error", signal: AbortSignal.timeout(10_000) });
  if (!res.ok || !res.body) throw Error("CONNECTOR_HTTP_ERROR");
  const chunks = [];
  let bytes = 0;
  for await (const chunk of res.body) {
    bytes += chunk.byteLength;
    if (bytes > 8 * 1024 * 1024) throw Error("CONNECTOR_BODY_LIMIT");
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString("utf8");
  return ["arxiv", "telegram"].includes(opts.name) ? text : JSON.parse(text);
}

function fileData(path, name) {
  const text = readFile(path, { remaining: 32 * 1024 * 1024 });
  if (["arxiv", "telegram"].includes(name) && text.trimStart().startsWith("<")) return text;
  return path.endsWith(".jsonl") || name === "jsonl" ? jsonLines(text) : JSON.parse(text);
}

export async function ingestConnector(memory, name, options = {}) {
  if (!Object.hasOwn(loaders, name)) throw Error("UNKNOWN_CONNECTOR");
  const project = scopeFor(memory.project, options.project);
  if (project === "all" || (memory.project !== "all" && memory.project !== project)) throw Error("WRITE_SCOPE");
  const opts = { ...options, memory, name, project };
  let data = opts.data;
  if (name === "agent-catalog") {
    if (!opts.input || data !== undefined) throw Error("CATALOG_INPUT_REQUIRED");
    data = resolve(opts.input);
  } else if (opts.input) {
    if (data !== undefined) throw Error("AMBIGUOUS_CONNECTOR_INPUT");
    data = fileData(opts.input, name);
  } else if (data === undefined) {
    data = await remote(opts);
    opts.observedAt ??= new Date().toISOString();
  }
  const items = loaders[name](data, opts).map(item => {
    // Re-observing the same remote revision leaves its first availability unchanged.
    if (opts.observedAt && name !== "jsonl") {
      const prior = memory.cite(item.id, { project });
      if (prior) item.available_at = prior.available_at;
    }
    return { ...item, project };
  });
  if (!items.length) throw Error("NO_CONNECTOR_RECORDS");
  return { connector: name, project, ...memory.ingest(items) };
}
