#!/usr/bin/env node
import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";
import { runSynthetic } from "./v4-synthetic.mjs";
import { runReal } from "./v4-real.mjs";
import { runExternal } from "./adapters/locomo-longmemeval.mjs";
import { PUBLIC, pareto } from "./v4-metrics.mjs";

export { runSynthetic, runReal };
export { cachedVector, readQueries } from "./v4-real.mjs";
export { loadPublicSuite, validatePublicSuite, pareto, sliceGate, gradeCase } from "./v4-metrics.mjs";

const pct = n => n == null ? "—" : (n * 100).toFixed(1) + "%";
const number = n => n == null ? "—" : n.toFixed(2);
function gateFailures(arm) {
  const failed = arm.gate.passed ? [] : [...arm.gate.failed];
  if (!arm.gate.passed && !failed.length) failed.push("slice regression");
  if (arm.positives > 0 && arm.forbidden_leak !== 0) failed.push("forbidden evidence");
  if (arm.n > arm.positives && arm.abstention !== 1) failed.push("abstention");
  return failed;
}

function gate(arm) {
  const failed = gateFailures(arm);
  return failed.length ? "FAIL (" + failed.join(", ") + ")" : "PASS";
}

export function renderMarkdown(report) {
  const { arms } = report;
  const synthetic = report.label === PUBLIC;
  const sliceName = name => synthetic && name === "multi_hop" ? "Explicit two-clause conjunction" : name;
  const lines = [
    `## [${report.label}]`, "",
    `${arms[0].n} questions, ${arms[0].positives} answerable. The split is ${report.split}.`, "",
    ...(synthetic ? ["This public regression fixture was used during development. Its conjunction cases share one template. " +
      "See the offline MCP replay for the default agent configuration.", ""] : []),
    `| Engine | Pass | R@5 | MRR@5 | Temporal | ${synthetic ? "Conjunction" : "All hops"} | Conflict | Abstain | p50 ms | p95 ms | API USD | Gate |`,
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
  ];
  for (const a of arms) lines.push("| " + [a.name, pct(a.pass), pct(a.recall_at_5), a.mrr_at_5.toFixed(3),
    pct(a.temporal), pct(a.multi_hop), pct(a.contradiction), pct(a.abstention), number(a.p50_ms),
    number(a.p95_ms), number(a.cost_usd), a === arms[0] ? "Reference" : gate(a)].join(" | ") + " |");
  lines.push("", `Pareto frontier for pass rate, p95 and API cost includes ${report.frontier.join(", ")}.`,
    "", "| Slice | n | Metric | " + arms.map(a => a.name).join(" | ") + " |", "|---|---:|---|" + "---:|".repeat(arms.length));
  for (const [key, slice] of Object.entries(arms[0].slices)) {
    lines.push(`| ${sliceName(key)} | ${slice.n} | ${slice.metric ?? "pass"} | ${arms.map(a => pct(a.slices[key].pass)).join(" | ")} |`);
  }
  if (synthetic) {
    lines.push("", `The public fixture has ${report.documents} records. Total runtime was ${number(report.elapsed_ms)} ms.`,
      "", "Engines rotate positions on each question. Warm percentiles omit the initial probe. The v4 modes share one index.",
      "", "| Engine | First query ms | Forbidden evidence |", "|---|---:|---:|",
      ...arms.map(a => "| " + a.name + " | " + number(a.cold_ms) + " | " + pct(a.forbidden_leak) + " |"),
      "", "| Case | Slice | " + arms.map(a => a.name).join(" | ") + " |", "|---|---|" + "---|".repeat(arms.length));
    for (const [i, q] of arms[0].cases.entries()) {
      lines.push(`| ${q.id} | ${sliceName(q.slice)} | ${arms.map(a => a.cases[i].pass ? "pass" : "miss").join(" | ")} |`);
    }
  } else {
    lines.push("", `${report.rounds} timed rounds used ${report.vectors} cached query vectors. The first queries are excluded from warm percentiles.`,
      "", "The v3 split combines temporal and contradiction questions. Separate scores for these two axes are unavailable.",
      "", "| Engine | First query ms | nDCG@5 | In-vocabulary abstention | Out-of-corpus abstention | Forbidden evidence |",
      "|---|---:|---:|---:|---:|---:|");
    for (const a of arms) lines.push(`| ${a.name} | ${number(a.cold_ms)} | ${a.ndcg_at_5.toFixed(3)} | ${pct(a.in_vocab)} | ${pct(a.ooc)} | ${pct(a.forbidden_leak)} |`);
  }
  return lines.join("\n") + "\n";
}

export function saveReport(report, out) {
  mkdirSync(out, { recursive: true, mode: 0o700 });
  for (const [name, content] of [["scores.json", JSON.stringify(report, null, 2) + "\n"], ["scores.md", renderMarkdown(report)]]) {
    const tmp = join(out, "." + randomUUID());
    try {
      writeFileSync(tmp, content, { flag: "wx", mode: 0o600 });
      renameSync(tmp, join(out, name));
    } finally { rmSync(tmp, { force: true }); }
  }
}

export function checkGates(report) {
  for (const arm of report.arms.slice(1)) {
    if (gateFailures(arm).length) throw Error("BENCHMARK_GATE_FAILED");
  }
}

async function externalReport(flags) {
  const { compare = [], dataset, input, predictions, mode = "fast" } = flags;
  const options = { dataset, input, mode, strictLabels: flags["strict-labels"], k: Number(flags.k ?? 5) };
  const names = new Set([predictions ? "external" : "v4-" + mode]);
  const peers = compare.map(value => {
    const match = /^([a-zA-Z][a-zA-Z0-9._-]{0,39})=(.+)$/.exec(value);
    if (!match || names.has(match[1])) throw Error("INVALID_COMPARISON");
    names.add(match[1]);
    return { arm: match[1], predictions: match[2] };
  });
  const reference = await runExternal({ ...options, predictions, sha256: flags.sha256,
    out: flags.out, exportInputs: flags["export-inputs"] });
  if (!peers.length) return reference;
  const arms = [reference];
  for (const peer of peers) {
    const result = await runExternal({ ...options, predictions: peer.predictions, sha256: reference.sha256 });
    arms.push({ ...result, arm: peer.arm });
  }
  const frontier = pareto(arms.map(a => ({ name: a.arm, pass: a.strict_pass,
    p95_ms: a.p95_ms, cost_usd: a.total_usd })));
  return { arms, frontier };
}

export async function benchmark(args) {
  const bool = ["real", "synthetic", "json", "export-inputs", "strict-labels", "check"];
  const strings = ["source", "queries", "sha256", "embeddings", "out", "split", "rounds", "as-of", "dev", "dev-hash",
    "dataset", "input", "predictions", "mode", "k"];
  const { values: flags } = parseArgs({ args, options: Object.fromEntries([
    ["compare", { type: "string", multiple: true }],
    ...bool.map(k => [k, { type: "boolean" }]), ...strings.map(k => [k, { type: "string" }]),
  ]) });
  if ([flags.dataset, flags.real, flags.synthetic].filter(Boolean).length > 1) throw Error("AMBIGUOUS_BENCHMARK");
  if (flags.compare && !flags.dataset) throw Error("INVALID_COMPARISON");
  if (flags.dataset) {
    if (flags.check) throw Error("NO_PAIRED_BASELINE");
    return JSON.stringify(await externalReport(flags), null, 2) + "\n";
  }
  const report = flags.real
    ? await runReal({ ...flags, rounds: Number(flags.rounds ?? 1), asOf: flags["as-of"], devHash: flags["dev-hash"] })
    : await runSynthetic({ split: flags.split });
  if (flags.out) saveReport(report, flags.out);
  if (flags.check) checkGates(report);
  return flags.json ? JSON.stringify(report, null, 2) + "\n" : renderMarkdown(report);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try { process.stdout.write(await benchmark(process.argv.slice(2))); }
  catch (err) {
    console.error(/^[A-Z0-9_]+$/.test(err.message) ? err.message : "BENCHMARK_FAILED");
    process.exitCode = 1;
  }
}
