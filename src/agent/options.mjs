import { homedir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { scopeFor } from "../memory/policy.mjs";
import { createReranker } from "../memory/rerank.mjs";
import { createEmbedder } from "./embed.mjs";

const bool = ["json", "allow-network", "allow-write", "preload", "embed", "rerank", "history", "help"];
export function parse(args, keys, repeatable = []) {
  const options = Object.fromEntries(keys.map(key => [key, {
    type: bool.includes(key) ? "boolean" : "string", multiple: key === "approve" || repeatable.includes(key),
  }]));
  const { values, positionals, tokens } = parseArgs({ args, options, tokens: true, allowPositionals: true });
  const seen = new Set();
  for (const token of tokens) {
    if (token.kind !== "option") continue;
    if (seen.has(token.name) && !options[token.name].multiple) throw Error("DUPLICATE_OPTION");
    if (token.value === "") throw Error("EMPTY_OPTION");
    seen.add(token.name);
  }
  return { values, positionals };
}

export function number(s) {
  if (!/^(0|[1-9]\d*)$/.test(s) || !Number.isSafeInteger(Number(s))) throw Error("INVALID_NUMBER");
  return Number(s);
}

export function settings(values, env = process.env) {
  const db = values.db ?? env.SB_DB ?? join(env.XDG_STATE_HOME || join(homedir(), ".local", "state"), "second-brain", "memory.sqlite");
  const project = scopeFor(env.SB_PROJECT ?? "all", values.project ?? env.SB_PROJECT ?? "shared");
  // Shared reads are a subset of every overlay. A shared write publishes to all overlays.
  if ((values.connector || values["allow-write"]) && env.SB_PROJECT && env.SB_PROJECT !== "all"
      && project !== env.SB_PROJECT) throw Error("PROJECT_SCOPE");
  const price = env.SB_RERANK_INPUT_USD || env.SB_RERANK_OUTPUT_USD
    ? { input: Number(env.SB_RERANK_INPUT_USD), output: Number(env.SB_RERANK_OUTPUT_USD) } : undefined;
  const rerank = values.rerank ? createReranker({ url: env.SB_RERANK_URL,
    apiKey: env.SB_RERANK_KEY, model: env.SB_RERANK_MODEL, price }) : undefined;
  const embed = values.embed ? createEmbedder({ url: env.SB_EMBED_URL, model: env.SB_EMBED_MODEL,
    apiKey: env.SB_EMBED_KEY, price: env.SB_EMBED_INPUT_USD ? Number(env.SB_EMBED_INPUT_USD) : undefined }) : undefined;
  return { db, project, embed, rerank };
}

export function safeError(err) {
  if (err?.code?.startsWith("ERR_PARSE_ARGS")) return "INVALID_OPTIONS";
  return /^[A-Z][A-Z0-9_]{2,64}$/.test(err?.message) ? err.message : "REQUEST_FAILED";
}
