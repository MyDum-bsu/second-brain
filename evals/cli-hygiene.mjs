#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { runHygieneAudit, renderHygieneMarkdown, DEFAULT_DUP_COSINE } from "./hygiene.mjs";
import { writeMarkdownReportAtomic } from "./runner.mjs";

const DEFAULT_DB = legacyPath("vault.sqlite");

const argv = process.argv.slice(2);
let dbPath = DEFAULT_DB;
let dupThreshold = DEFAULT_DUP_COSINE;
let outMd = "";
let asJson = false;

for (let i = 0; i < argv.length; i += 1) {
  const a = argv[i];
  if (a === "--db") dbPath = resolve(argv[++i]);
  else if (a === "--dup-threshold") dupThreshold = Number(argv[++i]);
  else if (a === "--out") outMd = resolve(argv[++i]);
  else if (a === "--json") asJson = true;
}

const audit = runHygieneAudit({ dbPath, dupThreshold });
if (outMd) {
  writeMarkdownReportAtomic(outMd, renderHygieneMarkdown(audit));
}
if (asJson) {
  process.stdout.write(`${JSON.stringify(audit, null, 2)}\n`);
} else {
  process.stdout.write(renderHygieneMarkdown(audit));
}
