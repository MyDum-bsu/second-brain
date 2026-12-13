import { createReadStream, mkdirSync, openSync, writeSync, closeSync } from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { clean, dataOnly, instant, integer } from "../../src/memory/policy.mjs";
import { openMemory } from "../../src/memory/store.mjs";
import { ask } from "../../src/memory/retrieve.mjs";
import { percentile } from "../stats.mjs";

const months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const two = n => String(n).padStart(2, "0");

function timestamp(raw) {
  const date = String(raw ?? "").trim();
  const long = /^(\d{4})\/(\d{1,2})\/(\d{1,2})(?:\s*\([A-Za-z]+\))?\s+(\d{1,2}):(\d\d)(?::(\d\d))?$/.exec(date);
  if (long) {
    const [, year, month, day, hour, minute, second = "00"] = long;
    return instant(`${year}-${two(month)}-${two(day)}T${two(hour)}:${minute}:${second}Z`);
  }
  const local = /^(\d{1,2}):(\d\d)\s*(am|pm)\s+on\s+(\d{1,2})\s+([a-z]+),?\s+(\d{4})$/i.exec(date);
  if (local) {
    const [, h, m, period, day, name, year] = local;
    const hour = integer(Number(h), 1, 12, "TIME") % 12 + (period.toLowerCase() === "pm" ? 12 : 0);
    const month = months.indexOf(name.slice(0, 3).toLowerCase()) + 1;
    return instant(`${year}-${two(month)}-${two(day)}T${two(hour)}:${m}:00Z`);
  }
  return instant(date);
}

function requiredList(values) {
  if (!Array.isArray(values) || !values.length) throw Error("INVALID_DATASET");
  return values;
}

function addTurn(records, index, role, text, date) {
  const id = `sample${index}:turn${records.length}`;
  records.push(dataOnly({ id, layer: "episodic", kind: "turn", source: "conversation",
    title: clean(role, 180, true), text: clean(text, 1_000_000, true), event_time: date }));
  return id;
}

function request(index, i, question, as_of) {
  return { id: `sample${index}:request${i}`, query: clean(question, 1024, true), as_of };
}

// Some original annotations pack several IDs into one string or pad the
// turn number. Resolve syntax only. Never guess a missing turn from text.
function dialogIds(value, ids) {
  if (ids.has(value)) return [value];
  if (typeof value !== "string") return [];
  const parts = value.trim().split(/[\s;,]+/);
  const result = [];
  for (const part of parts) {
    const match = /^D:?(\d{1,8}):(\d{1,8})$/.exec(part);
    if (!match) return [];
    const key = "D" + Number(match[1]) + ":" + Number(match[2]);
    if (!ids.has(key)) return [];
    result.push(key);
  }
  return result;
}

export function adaptLoCoMo(sample, index = 0, { strictLabels = true } = {}) {
  const { conversation, qa } = sample;
  const records = [], ids = new Map();
  const sessions = Object.keys(conversation).filter(k => /^session_\d+$/.test(k))
    .sort((a, b) => Number(a.slice(8)) - Number(b.slice(8)));
  for (const key of requiredList(sessions)) {
    const date = timestamp(conversation[key + "_date_time"]);
    for (const turn of requiredList(conversation[key])) {
      if (!turn.dia_id || ids.has(turn.dia_id)) throw Error("DUPLICATE_DIALOG");
      ids.set(turn.dia_id, addTurn(records, index, turn.speaker, turn.text, date));
    }
  }
  const last = records.reduce((date, turn) => turn.event_time > date ? turn.event_time : date, "");
  const requests = requiredList(qa).map((q, i) => request(index, i, q.question, last));
  const gold = qa.map((q, i) => {
    const abstain = Number(q.category) === 5;
    const raw = abstain ? [] : q.evidence ?? [];
    if (!Array.isArray(raw)) throw Error("INVALID_EVIDENCE");
    const resolved = raw.map(t => dialogIds(t, ids));
    const missing = resolved.some(group => !group.length);
    if (missing && strictLabels) throw Error("UNRESOLVED_EVIDENCE");
    const targets = missing ? [] : [...new Set(resolved.flat())];
    const normalized = !missing && raw.some(t => !ids.has(t));
    const unscorable = missing ? "unresolved_evidence" : !abstain && !targets.length ? "no_label" : null;
    return { id: requests[i].id, original_id: sample.sample_id, ordinal: i, normalized, unscorable,
      slice: "category-" + integer(Number(q.category), 1, 5), abstain,
      groups: targets.map(t => [ids.get(t)]), turns: targets.map(t => ids.get(t)) };
  });
  return { input: { records, requests }, gold };
}

export function adaptLongMemEval(sample, index = 0, { strictLabels = false } = {}) {
  const { haystack_session_ids: sessions, haystack_dates: dates, haystack_sessions: history } = sample;
  if (requiredList(sessions).length !== history?.length || sessions.length !== dates?.length) throw Error("SESSION_ALIGNMENT");
  const seen = new Map(), eligible = new Set();
  const audit = { empty_turns: 0, repeated_sessions: 0, future_sessions: 0 };
  let emptyTarget = false;
  const records = [], bySession = new Map(), turns = [];
  const cutoff = timestamp(sample.question_date);
  for (const [i, messages] of history.entries()) {
    const key = sessions[i];
    if (typeof key !== "string" || !key) throw Error("INVALID_SESSION");
    // Some distractors appear twice at different dates. Preserve their clocks
    // while requiring the same session ID to denote identical content.
    if (seen.has(key)) {
      if (!isDeepStrictEqual(seen.get(key), messages)) throw Error("DUPLICATE_SESSION");
      audit.repeated_sessions++;
    }
    seen.set(key, messages);
    const when = timestamp(dates[i]);
    const ids = bySession.get(key) ?? [];
    bySession.set(key, ids);
    if (when > cutoff) {
      audit.future_sessions++;
      continue;
    }
    eligible.add(key);
    for (const turn of requiredList(messages)) {
      if (!["user", "assistant"].includes(turn.role)) throw Error("INVALID_TURN_ROLE");
      if (!clean(turn.content)) {
        audit.empty_turns++;
        if (turn.has_answer === true) emptyTarget = true;
        continue;
      }
      const id = addTurn(records, index, turn.role, turn.content, when);
      if (turn.has_answer === true) turns.push(id);
      ids.push(id);
    }
  }
  const req = request(index, 0, sample.question, cutoff);
  const abstain = clean(sample.question_id, 256, true).endsWith("_abs");
  const evidence = abstain ? [] : requiredList(sample.answer_session_ids);
  const groups = [...new Set(evidence)].map(key => bySession.get(key));
  if (groups.some(g => !g)) throw Error("UNRESOLVED_EVIDENCE");
  const unscorable = evidence.some(key => !eligible.has(key)) ? "after_cutoff"
    : !abstain && (emptyTarget || groups.some(g => !g.length)) ? "empty_evidence" : null;
  if (unscorable && strictLabels) throw Error("UNRESOLVED_EVIDENCE");
  return { audit, input: { records, requests: [req] }, gold: [{ id: req.id, original_id: sample.question_id,
    slice: sample.question_type, abstain, groups, unscorable, turns: abstain ? [] : turns }] };
}

export function gradeExternal(gold, prediction, k = 5) {
  const hits = new Set(prediction.ids.slice(0, k));
  const abstained = prediction.ids.length === 0;
  if (gold.unscorable) return { recall: null, turn_recall: null, complete: null, pass: null, abstained };
  const fraction = rows => rows.length ? rows.filter(Boolean).length / rows.length : null;
  const recall = fraction(gold.groups.map(group => group.some(id => hits.has(id))));
  const turn_recall = fraction(gold.turns.map(id => hits.has(id)));
  const complete = recall == null ? null : recall === 1;
  return { recall, turn_recall, abstained, complete, pass: gold.abstain ? abstained : complete };
}

// Parse one top-level object at a time. LongMemEval-M need not fit in one JS string.
export async function* streamSamples(path, highWaterMark = 65536) {
  let mode, depth = 0, escaped = false, quoted = false, current = "";
  let needComma = false, afterComma = false, done = false, lineBreak = false, n = 0;
  const invalid = () => { throw Error("INVALID_DATASET"); };
  for await (const chunk of createReadStream(path, { encoding: "utf8", highWaterMark })) {
    let start = depth ? 0 : -1;
    for (let pos = 0; pos < chunk.length; pos++) {
      const c = chunk[pos];
      if (!depth) {
        if (/\s/.test(c)) {
          if (c === "\n") lineBreak = true;
          continue;
        }
        if (done) invalid();
        if (!mode) {
          mode = c === "[" ? "array" : "jsonl";
          if (mode === "array") continue;
        }
        if (mode === "array" && c === "]" && !afterComma) { done = true; continue; }
        if (mode === "array" && needComma) {
          if (c !== ",") invalid();
          needComma = false;
          afterComma = true;
          continue;
        }
        if (c !== "{" || (mode === "jsonl" && n && !lineBreak)) invalid();
        lineBreak = false;
        afterComma = false;
        start = pos;
      }
      if (current.length + pos - start >= 64 * 1024 * 1024) invalid();
      if (quoted) {
        if (escaped) escaped = false;
        else if (c === "\\") escaped = true;
        else if (c === '"') quoted = false;
      } else if (c === '"') quoted = true;
      else if (c === "{") depth++;
      else if (c === "}" && --depth === 0) {
        current += chunk.slice(start, pos + 1);
        start = -1;
        let row;
        try { row = JSON.parse(current); } catch { invalid(); }
        n++;
        current = "";
        needComma = true;
        yield row;
      }
    }
    if (start !== -1) current += chunk.slice(start);
  }
  if (!n || depth || (mode === "array" && !done)) invalid();
}

async function predictionsById(path) {
  const map = new Map();
  for await (const p of streamSamples(path)) {
    if (!p.request_id || !Array.isArray(p.ids) || new Set(p.ids).size !== p.ids.length ||
      Object.keys(p).some(k => !["request_id", "ids", "latency_ms", "cost_usd"].includes(k))) throw Error("INVALID_PREDICTION");
    if (map.has(p.request_id)) throw Error("DUPLICATE_PREDICTION");
    if (!Number.isFinite(p.latency_ms) || p.latency_ms < 0) throw Error("INVALID_LATENCY");
    if (!Number.isFinite(p.cost_usd) || p.cost_usd < 0) throw Error("INVALID_COST");
    map.set(p.request_id, p);
  }
  return map;
}

const average = rows => rows.length ? rows.reduce((a, b) => a + Number(b), 0) / rows.length : null;

async function digest(path) {
  const sha = createHash("sha256");
  for await (const chunk of createReadStream(path)) sha.update(chunk);
  return sha.digest("hex");
}

function metrics(scores) {
  const valid = metric => scores.map(s => s[metric]).filter(s => s != null);
  const scorable = valid("pass").length;
  const unscorable = Object.create(null);
  for (const row of scores) {
    if (row.reason) unscorable[row.reason] = (unscorable[row.reason] ?? 0) + 1;
  }
  return { n: scores.length, scorable, unscorable: { ...unscorable },
    positives: valid("recall").length, negatives: scores.filter(s => s.negative).length,
    turn_questions: valid("turn_recall").length,
    normalized_questions: scores.filter(s => s.normalized).length,
    recall: average(valid("recall")), turn_recall: average(valid("turn_recall")), complete: average(valid("complete")),
    abstention: average(scores.filter(s => s.negative).map(s => s.abstained)), pass: average(valid("pass")),
    strict_pass: average(scores.map(s => s.pass === true)),
    p50_ms: percentile(valid("ms"), 50), p95_ms: percentile(valid("ms"), 95),
    total_usd: scores.reduce((sum, row) => sum + row.usd, 0) };
}

const types = new Set(["single-session-user", "single-session-assistant", "single-session-preference",
  "knowledge-update", "multi-session", "temporal-reasoning"]);

export async function runExternal({ dataset, input, out, exportInputs = false, predictions, mode = "fast",
  k = 5, sha256, strictLabels = false }) {
  integer(k, 1, 20);
  if (!["locomo", "longmemeval"].includes(dataset)) throw Error("UNKNOWN_DATASET");
  if (!["fast", "deep"].includes(mode)) throw Error("INVALID_MODE");
  if (exportInputs && !out) throw Error("OUTPUT_REQUIRED");
  const fingerprint = await digest(input);
  if (sha256 !== undefined && sha256 !== fingerprint) throw Error("DATASET_HASH_MISMATCH");
  const adapt = dataset === "locomo" ? adaptLoCoMo : adaptLongMemEval;
  const external = predictions ? await predictionsById(predictions) : null;
  const scores = [], files = new Map(), original = new Set(), audit = {};
  if (out) mkdirSync(out, { recursive: true, mode: 0o700 });
  function emit(name, row) {
    if (!out) return;
    if (!files.has(name)) files.set(name, openSync(join(out, name + ".jsonl"), "wx", 0o600));
    writeSync(files.get(name), JSON.stringify(row) + "\n");
  }
  let index = 0;
  try {
    for await (const sample of streamSamples(input)) {
      const { input: packet, gold, audit: counts } = adapt(sample, index++, { strictLabels });
      for (const [field, count] of Object.entries(counts ?? {})) audit[field] = (audit[field] ?? 0) + count;
      if (strictLabels && gold.some(row => row.unscorable)) throw Error("UNRESOLVED_EVIDENCE");
      const key = gold[0].original_id;
      if (!key || original.has(key)) throw Error("DUPLICATE_SAMPLE");
      original.add(key);
      if (exportInputs) emit("inputs", packet);
      const memory = external ? null : openMemory(":memory:", { writable: true });
      try {
        memory?.ingest(packet.records);
        const allowed = new Set(packet.records.map(r => r.id));
        for (const [i, q] of packet.requests.entries()) {
          let p;
          if (external) {
            p = external.get(q.id);
            if (!p) throw Error("MISSING_PREDICTION");
            external.delete(q.id);
            if (p.ids.some(id => !allowed.has(id))) throw Error("FOREIGN_EVIDENCE");
          } else {
            const t = performance.now();
            const result = await ask(memory, q.query, { as_of: q.as_of, mode, limit: k });
            p = { request_id: q.id, ids: result.hits.map(h => h.id), latency_ms: performance.now() - t, cost_usd: result.meta.cost_usd };
            emit("predictions", p);
            const hypothesis = result.answer ?? "Insufficient evidence.";
            emit("hypotheses", dataset === "longmemeval" ? { question_id: key, hypothesis }
              : { sample_id: key, qa_index: i, hypothesis });
          }
          const label = gold[i];
          const slice = dataset === "locomo" || types.has(label.slice) ? label.slice : "other";
          scores.push({ ...gradeExternal(label, p, k), slice, negative: label.abstain,
            reason: label.unscorable, normalized: label.normalized, ms: p.latency_ms, usd: p.cost_usd });
        }
      } finally { memory?.close(); }
    }
    if (external?.size) throw Error("FOREIGN_PREDICTION");
  } finally { for (const fd of files.values()) closeSync(fd); }
  const slices = Object.fromEntries(Object.entries(Object.groupBy(scores, s => s.slice))
    .map(([name, group]) => [name, metrics(group)]));
  return { dataset, sha256: fingerprint, arm: external ? "external" : "v4-" + mode, k, audit, ...metrics(scores), slices };
}
