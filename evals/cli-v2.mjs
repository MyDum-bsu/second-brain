#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import {
  DEFAULT_HARD_CAP_USD,
  DEFAULT_SAMPLE_SEED,
  DEFAULT_V1_QUERIES,
  DEFAULT_V2_QUERIES,
  renderEvalsV2Markdown,
  runMemoryEvalV2,
} from "./memory-v2.mjs";
import { writeMarkdownReportAtomic } from "./runner.mjs";

const HOME = homedir();
const DEFAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_OUT = legacyPath("second-brain/evals-v2.md");
const DEFAULT_JSON = legacyPath("evals-v2-latest.json");

const argv = process.argv.slice(2);
let dbPath = DEFAULT_DB;
let v1QueriesPath = DEFAULT_V1_QUERIES;
let v2QueriesPath = DEFAULT_V2_QUERIES;
let outPath = DEFAULT_OUT;
let jsonPath = DEFAULT_JSON;
let hardCapUsd = DEFAULT_HARD_CAP_USD;
let seed = DEFAULT_SAMPLE_SEED;

for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--db") dbPath = resolve(argv[++i]);
  else if (a === "--v1-queries") v1QueriesPath = resolve(argv[++i]);
  else if (a === "--v2-queries") v2QueriesPath = resolve(argv[++i]);
  else if (a === "--out") outPath = resolve(argv[++i]);
  else if (a === "--json-out") jsonPath = resolve(argv[++i]);
  else if (a === "--budget-usd") hardCapUsd = Number(argv[++i]);
  else if (a === "--seed") seed = Number(argv[++i]);
}

const report = await runMemoryEvalV2({
  dbPath,
  v1QueriesPath,
  v2QueriesPath,
  hardCapUsd,
  seed,
  checkpointPath: jsonPath,
});

const md = renderEvalsV2Markdown(report);
writeMarkdownReportAtomic(outPath, md);
console.log(`[EVALS_V2_COMPLETE] report=${outPath} json=${jsonPath} spent=$${report.budget.spent_usd}/$${report.budget.hard_cap_usd} telemetry_isolated=${report.telemetry_isolation.isolated}`);
