#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  createVectorCacheProvider,
  loadVectorCache,
  renderMarkdownReport,
  runMemoryEval,
  writeMarkdownReportAtomic,
} from "./runner.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_QUERIES = join(__dirname, "golden-queries.jsonl");
const DEFAULT_OUT = legacyPath("second-brain/evals-latest.md");

function parseArgs(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith("--")) throw new Error(`EVAL_CLI_USAGE:unexpected_positional:${arg}`);
    const key = arg.slice(2);
    const next = argv[i + 1];
    if (next !== undefined && !next.startsWith("--")) {
      flags[key] = next;
      i += 1;
    } else {
      flags[key] = true;
    }
  }
  return flags;
}

function usage() {
  return [
    "Usage: node evals/cli.mjs [--db <vault.sqlite>] [--queries <golden-queries.jsonl>]",
    "  [--vector-cache <vectors.json>] [--out <markdown-path>] [--abstention-threshold <0..1>] [--json]",
    "",
    "Runs the Second Brain retrieval benchmark in FTS5-only and Hybrid FTS5+RRF modes; --vector-cache makes it offline-deterministic.",
    "Without --vector-cache, hybrid mode uses the configured live gemini-embedding-2 query embedding path and fails closed if unavailable.",
  ].join("\n");
}

function formatPercent(value) {
  return value === null || value === undefined ? "n/a" : `${(value * 100).toFixed(1)}%`;
}

function formatDeltaPp(value) {
  return value === null || value === undefined ? "n/a" : `${value >= 0 ? "+" : ""}${value.toFixed(1)}pp`;
}

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  if (flags.help) {
    console.log(usage());
    return;
  }
  const vectorProvider = typeof flags["vector-cache"] === "string"
    ? createVectorCacheProvider(loadVectorCache(flags["vector-cache"]))
    : null;
  const outPath = typeof flags.out === "string" ? resolve(flags.out) : DEFAULT_OUT;
  const result = await runMemoryEval({
    dbPath: typeof flags.db === "string" ? resolve(flags.db) : DEFAULT_DB,
    queriesPath: typeof flags.queries === "string" ? resolve(flags.queries) : DEFAULT_QUERIES,
    vectorProvider,
    abstentionThreshold: flags["abstention-threshold"] !== undefined
      ? Number(flags["abstention-threshold"])
      : flags.threshold !== undefined
        ? Number(flags.threshold)
        : undefined,
  });
  const markdown = renderMarkdownReport(result);
  writeMarkdownReportAtomic(outPath, markdown);
  if (flags.json) {
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } else {
    const ablation = result.ablation.metrics;
    console.log([
      `Memory eval complete: ${result.query_count} queries`,
      `Recall@5: FTS5-only ${formatPercent(ablation.recall_at_5.fts)} | Hybrid FTS5+RRF ${formatPercent(ablation.recall_at_5.hybrid)} | delta ${formatDeltaPp(ablation.recall_at_5.delta_pp)}`,
      `Report: ${outPath}`,
    ].join("\n"));
  }
}

main().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
