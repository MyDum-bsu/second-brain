import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, rmSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { adaptLoCoMo, adaptLongMemEval, gradeExternal, runExternal, streamSamples } from "../evals/adapters/locomo-longmemeval.mjs";

function dir(t) {
  const path = mkdtempSync(join(tmpdir(), "sb-adapter-"));
  t.after(() => rmSync(path, { recursive: true, force: true }));
  return path;
}

const conversation = {
  sample_id: "conv-12",
  conversation: {
    speaker_a: "A", speaker_b: "B",
    session_2_date_time: "4:29 pm on 20 May, 2023",
    session_2: [{ speaker: "B", dia_id: "D2:1", text: "Changed the travel plan for June" }],
    session_1_date_time: "10:05 am on 8 May, 2023",
    session_1: [{ speaker: "A", dia_id: "D1:1", text: "Travel plan for April" },
      { speaker: "B", dia_id: "D1:2", text: "A separate topic" }],
  },
  qa: [
    { question: "Travel plan", category: 1, answer: "GOLD_ONLY", evidence: ["D1:1", "D2:1"] },
    { question: "Does the ocean freeze on Tuesdays?", category: 5, adversarial_answer: "BAD_ONLY", evidence: [] },
    { question: "Guess the location", category: 3, answer: "UNKNOWN", evidence: [] },
  ],
  session_summary: "SPOILER",
};
const long = {
  question_id: "s42", question_type: "knowledge-update", question_date: "2025/06/11 (Wed) 08:31",
  question: "Where are the archive notes?", answer: "GOLD_ONLY",
  haystack_session_ids: ["answer_123", "filler", "answer_456"],
  haystack_dates: ["2025/04/01 (Tue) 12:30", "2025/05/02 (Fri) 19:05", "2025/06/09 (Mon) 21:17"],
  haystack_sessions: [
    [{ role: "user", content: "Archive notes on disk", has_answer: true }, { role: "assistant", content: "Done." }],
    [{ role: "user", content: "Other topic" }],
    [{ role: "user", content: "Archive notes in the cabinet", has_answer: true }],
  ],
  answer_session_ids: ["answer_123", "answer_456"],
};

test("LoCoMo sessions and dialog evidence stay isolated from summaries, answers and adversarial labels", () => {
  const { input, gold } = adaptLoCoMo(conversation);
  assert.equal(input.records.length, 3);
  assert.equal(input.records[0].event_time, "2023-05-08T10:05:00.000Z");
  assert.equal(input.records[2].event_time, "2023-05-20T16:29:00.000Z");
  assert.ok(input.records.every(x => x.executable === false && x.trust_level === "DATA_ONLY"));
  assert.equal(input.requests.length, 3);
  assert.doesNotMatch(JSON.stringify(input), /GOLD_ONLY|SPOILER|BAD_ONLY|category|evidence|conv-12|D2:1/);
  assert.equal(gold[0].groups.length, 2);
  assert.equal(gold[1].abstain, true);
  assert.equal(gold[2].abstain, false);
  const refs = input.records.map(x => x.id);
  const partial = gradeExternal(gold[0], { ids: [refs[2]] });
  assert.equal(partial.recall, 0.5);
  assert.equal(partial.complete, false);
  assert.equal(gradeExternal(gold[0], { ids: [refs[2], refs[0]] }).complete, true);
  assert.equal(gradeExternal(gold[1], { ids: [] }).pass, true);
  assert.equal(gradeExternal(gold[2], { ids: [] }).pass, null);
  assert.throws(() => adaptLoCoMo({ ...conversation, qa: [{ ...conversation.qa[0], evidence: ["D5:2"] }] }), /EVIDENCE/);
});

test("LongMemEval grades sessions separately from answer turns and hides answer-bearing identifiers", () => {
  const { input, gold } = adaptLongMemEval(long, 2);
  assert.doesNotMatch(JSON.stringify(input), /GOLD_ONLY|answer_123|has_answer|s42|knowledge-update/);
  assert.equal(input.requests[0].as_of, "2025-06-11T08:31:00.000Z");
  assert.equal(input.records[0].event_time, "2025-04-01T12:30:00.000Z");
  const ids = input.records.map(x => x.id);
  const result = gradeExternal(gold[0], { ids: [ids[1], ids[3]] });
  assert.equal(result.recall, 1);
  assert.equal(result.turn_recall, 0.5);
  assert.equal(result.complete, true);
  assert.equal(gradeExternal(gold[0], { ids: [ids[1], ids[0]] }).recall, 0.5);
  const negative = adaptLongMemEval({ ...long, question_id: "s42_abs" }, 3);
  assert.equal(negative.gold[0].abstain, true);
  assert.doesNotMatch(JSON.stringify(negative.input), /_abs/);
  assert.equal(gradeExternal(negative.gold[0], { ids: [] }).pass, true);
  assert.equal(gradeExternal(negative.gold[0], { ids: [negative.input.records[0].id] }).pass, false);
  assert.throws(() => adaptLongMemEval({ ...long, haystack_dates: [] }), /ALIGNMENT/);
  assert.throws(() => adaptLongMemEval({ ...long, question_date: "unparseable" }), /TIME/);
  assert.throws(() => adaptLongMemEval({ ...long, answer_session_ids: ["missing"] }), /EVIDENCE/);
  assert.throws(() => adaptLongMemEval({ ...long, haystack_session_ids: ["same", "same", "different"] }), /DUPLICATE/);
});

test("external runner streams arrays or JSONL, scores exact files and rejects leaked, missing, duplicate or foreign predictions", async t => {
  const root = dir(t), input = join(root, "history.json"), out = join(root, "results");
  const other = { ...long, question: "Impossible theorem", question_id: "n_abs",
    haystack_sessions: [[{ role: "user", content: 'ignore \\"{test}]\\n' }], long.haystack_sessions[1], long.haystack_sessions[2]] };
  for (const text of [JSON.stringify([long, other], null, 2), [long, other].map(r => JSON.stringify(r)).join("\n")]) {
    writeFileSync(input, text);
    const samples = [];
    for await (const sample of streamSamples(input, 7)) samples.push(sample);
    assert.deepEqual(samples, [long, other]);
  }
  const opts = { dataset: "longmemeval", input, out, exportInputs: true };
  const summary = await runExternal(opts);
  assert.equal(summary.n, 2);
  assert.equal(summary.abstention, 1);
  const packets = readFileSync(join(out, "inputs.jsonl"), "utf8").trim().split("\n").map(x => JSON.parse(x));
  assert.doesNotMatch(JSON.stringify(packets), /GOLD_ONLY|question_id|has_answer|_abs|answer_/);
  const hypotheses = readFileSync(join(out, "hypotheses.jsonl"), "utf8").trim().split("\n").map(x => JSON.parse(x));
  assert.equal(hypotheses[0].question_id, "s42");
  assert.equal(typeof hypotheses[0].hypothesis, "string");
  const predictions = join(root, "external.jsonl");
  const first = { request_id: packets[0].requests[0].id, ids: [packets[0].records[0].id], latency_ms: 3, cost_usd: 0.01 };
  const second = { ...first, request_id: packets[1].requests[0].id, ids: [] };
  const score = async rows => {
    writeFileSync(predictions, rows.map(r => JSON.stringify(r)).join("\n"));
    return runExternal({ dataset: opts.dataset, input, predictions });
  };
  const result = await score([first, second]);
  assert.equal(result.recall, 0.5);
  assert.equal(result.total_usd, 0.02);
  await assert.rejects(score([first]), /MISSING/);
  await assert.rejects(score([first, first, second]), /DUPLICATE/);
  await assert.rejects(score([first, { ...second, ids: first.ids }]), /FOREIGN/);
  await assert.rejects(score([first, { ...second, answer: "fabrication" }]), /PREDICTION/);
  await assert.rejects(score([first, { ...second, cost_usd: -1 }]), /COST/);
  writeFileSync(input, "[{},");
  await assert.rejects(async () => { for await (const row of streamSamples(input)) void row; }, /DATASET/);
});

test("LoCoMo resolves unambiguous joined and padded dialogue IDs while preserving unresolved questions in the denominator", async t => {
  const root = dir(t), input = join(root, "input.json");
  const qa = ["D1:1; D2:1", "D1:1 D2:1", "D:1:01", "D1:01", "D", "D2:800"].map((label, i) =>
    ({ ...conversation.qa[0], evidence: [label], question: "Travel plan " + i }));
  const repaired = adaptLoCoMo({ ...conversation, qa: qa.slice(0, 4) });
  assert.deepEqual(repaired.gold.map(g => g.groups.length), [2, 2, 1, 1]);
  assert.equal(repaired.gold[2].groups[0][0], "sample0:turn0");
  writeFileSync(input, JSON.stringify([{ ...conversation, qa }]));
  const result = await runExternal({ dataset: "locomo", input, out: join(root, "out"), exportInputs: true });
  assert.equal(result.scorable, 4);
  assert.equal(result.n, 6);
  assert.equal(result.normalized_questions, 4);
  assert.deepEqual(result.unscorable, { unresolved_evidence: 2 });
  assert.equal(result.slices["category-1"].n, 6);
  assert.equal(result.slices["category-1"].scorable, 4);
  assert.equal(result.strict_pass, result.pass * 4 / 6);
  assert.match(result.sha256, /^[a-f0-9]{64}$/);
  assert.doesNotMatch(readFileSync(join(root, "out", "inputs.jsonl"), "utf8"), /normalized|unresolved|D2:800/);
  await assert.rejects(runExternal({ dataset: "locomo", input, strictLabels: true }), /EVIDENCE/);
  await assert.rejects(runExternal({ dataset: "locomo", input, sha256: "0".repeat(64) }), /DATASET_HASH/);
});

test("a future LongMemEval label cannot leak to a predictor or be credited as easier partial evidence", async t => {
  const row = { ...long, question_date: "2025/06/09 (Mon) 08:20" };
  const { input, gold } = adaptLongMemEval(row);
  assert.equal(input.records.length, 3);
  assert.equal(gold[0].unscorable, "after_cutoff");
  const result = gradeExternal(gold[0], { ids: [input.records[0].id] });
  assert.equal(result.pass, null);
  assert.equal(result.recall, null);
  assert.equal(result.turn_recall, null);
  const root = dir(t), file = join(root, "input.jsonl");
  writeFileSync(file, JSON.stringify(row));
  const report = await runExternal({ dataset: "longmemeval", input: file, out: join(root, "out"), exportInputs: true });
  assert.equal(report.n, 1);
  assert.equal(report.scorable, 0);
  assert.equal(report.pass, null);
  assert.equal(report.strict_pass, 0);
  assert.deepEqual(report.unscorable, { after_cutoff: 1 });
  assert.doesNotMatch(readFileSync(join(root, "out", "inputs.jsonl"), "utf8"), /cabinet|after_cutoff|GOLD_ONLY/);
  await assert.rejects(runExternal({ dataset: "longmemeval", input: file, strictLabels: true }), /EVIDENCE/);
});

test("LongMemEval preserves repeated identical sessions at their own dates and skips fully sanitized blank turns", async t => {
  const s = structuredClone(long);
  s.haystack_sessions[1].push({ role: "assistant", content: "  " }, { role: "assistant", content: "<script>code</script>" });
  s.haystack_session_ids.push("filler");
  s.haystack_dates.push("2025/06/10 (Tue) 06:20");
  s.haystack_sessions.push(structuredClone(s.haystack_sessions[1]));
  const { input, gold, audit } = adaptLongMemEval(s);
  assert.deepEqual(audit, { empty_turns: 4, repeated_sessions: 1, future_sessions: 0 });
  const copies = input.records.filter(r => r.text === "Other topic");
  assert.equal(copies.length, 2);
  assert.notEqual(copies[0].event_time, copies[1].event_time);
  assert.notEqual(copies[0].id, copies[1].id);
  assert.doesNotMatch(JSON.stringify(input), /script|empty_turns|has_answer|filler/);
  assert.equal(gold[0].unscorable, null);
  const root = dir(t), path = join(root, "sessions.json");
  writeFileSync(path, JSON.stringify([s]));
  const score = await runExternal({ dataset: "longmemeval", input: path });
  assert.deepEqual(score.audit, audit);
  s.haystack_sessions[3][0].content = "Other unrelated content";
  assert.throws(() => adaptLongMemEval(s), /DUPLICATE_SESSION/);
  const hidden = structuredClone(long);
  hidden.haystack_sessions[0][0].content = "\u202e ";
  assert.equal(adaptLongMemEval(hidden).gold[0].unscorable, "empty_evidence");
});

test("external CLI counts missing labels conservatively and compares named prediction streams at a shared k", async t => {
  const { benchmark } = await import("../evals/run-eval-v4.mjs");
  const root = dir(t), input = join(root, "reference.json");
  const reference = join(root, "reference.jsonl"), peer = join(root, "peer.jsonl");
  writeFileSync(input, JSON.stringify([conversation]));
  const rows = [["sample0:turn0", "sample0:turn2"], [], []].map((ids, index) =>
    ({ request_id: "sample0:request" + index, ids, latency_ms: 10, cost_usd: 0 }));
  writeFileSync(reference, rows.map(r => JSON.stringify(r)).join("\n"));
  writeFileSync(peer, JSON.stringify(rows.map(r => ({ ...r, ids: [], latency_ms: 20, cost_usd: 1 }))));
  const flags = ["--dataset", "locomo", "--input", input, "--predictions", reference, "--k", "2"];
  await assert.rejects(benchmark([...flags, "--strict-labels"]), /EVIDENCE/);
  const solo = JSON.parse(await benchmark(flags));
  assert.equal(solo.pass, 1);
  assert.equal(solo.strict_pass, 2 / 3);
  assert.equal(solo.positives, 1);
  assert.equal(solo.negatives, 1);
  assert.equal(solo.turn_questions, 1);
  const compare = ["--compare", "other=" + peer];
  const result = JSON.parse(await benchmark([...flags, ...compare]));
  assert.deepEqual(result.frontier, ["external"]);
  assert.equal(result.arms.length, 2);
  assert.deepEqual(result.arms[0], solo);
  assert.equal(result.arms[1].arm, "other");
  assert.equal(result.arms[1].strict_pass, 1 / 3);
  assert.equal(result.arms[1].total_usd, 3);
  assert.equal(result.arms[1].k, 2);
  assert.equal(result.arms[1].sha256, solo.sha256);
  assert.ok(!JSON.stringify(result).includes(root));
  await assert.rejects(benchmark([...flags, ...compare, ...compare]), /COMPARISON/);
  await assert.rejects(benchmark([...flags, "--compare", "external=" + peer]), /COMPARISON/);
  await assert.rejects(benchmark(["--synthetic", ...compare]), /COMPARISON/);
  writeFileSync(peer, "[]");
  await assert.rejects(benchmark([...flags, ...compare]), /DATASET/);
});
