#!/usr/bin/env node
// Standalone evaluator. Neither agent entry point imports this process launcher.
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { dirname, resolve } from "node:path";
import { parse, number, safeError, settings } from "../src/agent/options.mjs";
import { hash, instant, integer } from "../src/memory/policy.mjs";
import { withSnapshot } from "../src/memory/snapshot.mjs";
import { openMemory } from "../src/memory/store.mjs";
import { LOCAL_MODEL } from "../src/memory/vectors.mjs";
import { gradeRealCase, linkedPosts, readSplit } from "./v4-real.mjs";
import { summarizeEvalV3Rows } from "./eval-v3-grader.mjs";
import { percentile } from "./stats.mjs";

const modes = ["fast", "deep"];
const tools = ["sb_ask", "sb_cite", "sb_contradictions", "sb_graph_neighbors", "sb_search", "sb_stats", "sb_timeline"];
const protocolVersion = "2025-11-25";
const fenced = row => row?.trust_level === "DATA_ONLY" && row.executable === false;

async function withServer(file, { project, as_of }, run) {
  const start = performance.now();
  const child = spawn(process.execPath, [resolve(import.meta.dirname, "../bin/sb-mcp.mjs"),
    "--db", file, "--project", project, "--preload"], {
    env: { HOME: dirname(file), TMPDIR: dirname(file), SB_PROJECTS: project, SB_PROJECT: project },
    stdio: ["pipe", "pipe", "ignore"],
  });
  const exited = new Promise(resolve => child.once("close", resolve));
  const timer = setTimeout(() => child.kill("SIGKILL"), 180_000);
  let failed = false, id = 0;
  child.on("error", () => { failed = true; });
  child.stdin.on("error", () => { failed = true; child.kill(); });
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
  function send(method, params, notify = false) {
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method, params, ...(notify ? {} : { id: ++id }) }) + "\n");
  }
  async function call(method, params = {}) {
    timer.refresh();
    send(method, params);
    const line = await lines.next();
    if (line.done) throw Error("NO_RPC_RESPONSE");
    const message = JSON.parse(line.value);
    if (message.jsonrpc !== "2.0" || message.id !== id || !message.result || message.error) throw Error("BAD_RPC_RESPONSE");
    return message.result;
  }
  async function ask(query, mode) {
    const reply = await call("tools/call", { name: "sb_ask", arguments: { query, mode, limit: 5, as_of } });
    const data = reply.structuredContent;
    if (!fenced(data)) throw Error("UNSAFE_ENVELOPE");
    if (reply.isError) return null;
    if (data.project !== project || data.as_of !== as_of || data.known_at !== as_of
        || !data.hits.every(fenced) || !data.citations.every(fenced)) throw Error("UNSAFE_EVIDENCE");
    return data;
  }
  try {
    const hello = await call("initialize", { protocolVersion, capabilities: {}, clientInfo: { name: "offline", version: "1" } });
    const ready = performance.now();
    if (hello.serverInfo.name !== "second-brain" || hello.protocolVersion !== protocolVersion) throw Error("INVALID_SERVER");
    send("notifications/initialized", {}, true);
    const list = (await call("tools/list")).tools;
    if (list.map(t => t.name).sort().join() !== tools.join() || list.some(t => t.annotations?.readOnlyHint !== true)) {
      throw Error("UNEXPECTED_TOOL_SET");
    }
    const startup = { load_and_initialize_ms: ready - start, tools_list_ms: performance.now() - ready, tools: list.length };
    for (const mode of modes) if (!await ask("initialization", mode)) throw Error("WARMUP_FAILED");
    const arms = await run(ask);
    child.stdin.end();
    if (await exited !== 0 || failed) throw Error("SERVER_EXIT");
    return { startup, arms };
  } finally {
    if (child.exitCode === null && child.signalCode === null) child.kill();
    await exited;
    clearTimeout(timer);
  }
}

function summary({ scores, times, errors }) {
  const stats = summarizeEvalV3Rows(scores);
  const metrics = {};
  for (const key of ["positive_count", "overall_pass_rate", "strict_recall_at_5", "strict_mrr", "strict_ndcg_at_5",
    "multi_hop_all_found", "abstention_all", "abstention_in_vocab_false_premise", "abstention_out_of_corpus",
    "forbidden_leak_rate"]) metrics[key] = stats[key];
  return { ...metrics, errors, observations: times.length, p50_ms: percentile(times, 50), p95_ms: percentile(times, 95) };
}

async function measure(ask, rows, rounds, linked) {
  const arms = Object.fromEntries(modes.map(key => [key, { scores: [], times: [], digests: [], errors: 0 }]));
  for (let round = 0; round < rounds; round++) {
    for (const [i, question] of rows.entries()) {
      for (let position = 0; position < modes.length; position++) {
        const mode = modes[(i + round + position) % modes.length], arm = arms[mode];
        const start = performance.now();
        const data = await ask(question.query, mode);
        const ms = performance.now() - start;
        arm.times.push(ms);
        const digest = hash(JSON.stringify(data));
        if (round) {
          if (digest !== arm.digests[i]) throw Error("NONDETERMINISTIC_REPLAY");
          continue;
        }
        arm.digests.push(digest);
        const score = gradeRealCase(question, data ?? [], ms, linked);
        if (!data) {
          score.pass = score.abstained = false;
          arm.errors++;
        }
        arm.scores.push(score);
      }
    }
  }
  return Object.fromEntries(modes.map(key => [key, summary(arms[key])]));
}

async function main(args) {
  const { values, positionals } = parse(args, ["db", "queries", "sha256", "dev", "dev-hash", "as-of", "rounds", "project"]);
  if (!values.db || !values.queries || positionals.length) throw Error("INVALID_OPTIONS");
  const { project } = settings(values);
  if (project === "all") throw Error("PROJECT_SCOPE");
  const as_of = instant(values["as-of"]);
  const rounds = integer(number(values.rounds ?? "2"), 2, 20, "ROUNDS");
  const devHash = values["dev-hash"];
  const { rows, development } = readSplit({ ...values, devHash });
  const result = await withSnapshot(values.db, async file => {
    const memory = openMemory(file, { project });
    try {
      const linked = linkedPosts(memory.db, memory.view({ as_of }).clock);
      return await withServer(file, { project, as_of }, ask => measure(ask, rows, rounds, linked));
    } finally { memory.close(); }
  });
  return { rounds, questions: rows.length, sha256: values.sha256, as_of, transport: "stdio", project,
    model: LOCAL_MODEL, k: 5, api_usd: 0, ...result,
    ...(devHash && { development: { sha256: devHash, n: development.length, disjoint_evidence: true } }) };
}

try { console.log(JSON.stringify(await main(process.argv.slice(2)), null, 2)); }
catch (error) {
  console.error(safeError(error));
  process.exitCode = 1;
}
