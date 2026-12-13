import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, unlinkSync, writeSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { randomUUID } from "node:crypto";

export const GOLDEN_BUCKETS = Object.freeze([
  "session_intent",
  "semantic_paraphrase",
  "contradiction_recall",
  "out_of_corpus",
]);

export const GOLDEN_QUERY_FIELDS = Object.freeze([
  "id",
  "bucket",
  "query",
  "expected_sources",
  "expected_msg_refs",
  "expected_card_ids",
  "require_contested",
  "expect_abstain",
  "notes",
]);

const BUCKET_SET = new Set(GOLDEN_BUCKETS);
function publicBucket(value) {
  return typeof value === "string" && value === process.env.SB_LEGACY_SESSION_BUCKET && /^real_[a-z0-9_-]+_logs$/.test(value)
    ? "session_intent" : value;
}
const FIELD_SET = new Set(GOLDEN_QUERY_FIELDS);
const ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const MSG_REF_RE = /^[A-Za-z0-9_]+\/[1-9][0-9]*$/;

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function validateStringArray(value, field, errors, itemValidator = null) {
  if (!Array.isArray(value)) {
    errors.push(`EVAL_SCHEMA:${field}:expected_array`);
    return;
  }
  value.forEach((item, index) => {
    if (typeof item !== "string" || item.trim() !== item || item.length === 0) {
      errors.push(`EVAL_SCHEMA:${field}[${index}]:expected_non_empty_string`);
    } else if (itemValidator && !itemValidator(item)) {
      errors.push(`EVAL_SCHEMA:${field}[${index}]:invalid_value`);
    }
  });
  if (new Set(value).size !== value.length) {
    errors.push(`EVAL_SCHEMA:${field}:duplicate_values`);
  }
}

export function validateGoldenQuery(record) {
  const errors = [];
  if (!isPlainObject(record)) {
    return { ok: false, errors: ["EVAL_SCHEMA:record:expected_object"] };
  }

  for (const key of Object.keys(record)) {
    if (!FIELD_SET.has(key)) errors.push(`EVAL_SCHEMA:${key}:unknown_field`);
  }
  for (const key of GOLDEN_QUERY_FIELDS) {
    if (!(key in record)) errors.push(`EVAL_SCHEMA:${key}:missing_field`);
  }

  if (typeof record.id !== "string" || !ID_RE.test(record.id)) {
    errors.push("EVAL_SCHEMA:id:invalid");
  }
  if (typeof record.bucket !== "string" || !BUCKET_SET.has(publicBucket(record.bucket))) {
    errors.push("EVAL_SCHEMA:bucket:invalid");
  }
  if (typeof record.query !== "string" || record.query !== record.query.trim() || record.query.trim().length < 3 || record.query.length > 1000) {
    errors.push("EVAL_SCHEMA:query:invalid");
  }

  validateStringArray(record.expected_sources, "expected_sources", errors, (item) => /^[A-Za-z0-9_]+$/.test(item));
  validateStringArray(record.expected_msg_refs, "expected_msg_refs", errors, (item) => MSG_REF_RE.test(item));
  validateStringArray(record.expected_card_ids, "expected_card_ids", errors, (item) => /^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$/.test(item));

  if (typeof record.require_contested !== "boolean") {
    errors.push("EVAL_SCHEMA:require_contested:expected_boolean");
  }
  if (typeof record.expect_abstain !== "boolean") {
    errors.push("EVAL_SCHEMA:expect_abstain:expected_boolean");
  }
  if (typeof record.notes !== "string" || record.notes.length > 1000) {
    errors.push("EVAL_SCHEMA:notes:invalid");
  }

  return { ok: errors.length === 0, errors };
}

export function parseGoldenQueriesJsonl(text) {
  const records = [];
  const seen = new Set();
  const lines = String(text || "").split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    let parsed;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      throw new Error(`EVAL_SCHEMA:line_${i + 1}:invalid_json:${err.message}`);
    }
    const validation = validateGoldenQuery(parsed);
    if (!validation.ok) {
      throw new Error(`EVAL_SCHEMA:line_${i + 1}:${validation.errors.join(",")}`);
    }
    if (seen.has(parsed.id)) {
      throw new Error(`EVAL_DUPLICATE_ID:${parsed.id}`);
    }
    seen.add(parsed.id);
    records.push({ ...parsed, bucket: publicBucket(parsed.bucket) });
  }
  return records;
}

export function loadGoldenQueries(filePath) {
  if (!existsSync(filePath)) {
    throw new Error(`EVAL_QUERIES_NOT_FOUND:${filePath}`);
  }
  return parseGoldenQueriesJsonl(readFileSync(filePath, "utf8"));
}

export function buildGoldenQuery({
  id = null,
  bucket,
  query,
  expectedRefs = [],
  expectedSources = [],
  requireContested = false,
  expectAbstain = false,
  notes = "",
} = {}) {
  const msgRefs = [];
  const cardIds = [];
  for (const rawRef of expectedRefs) {
    const ref = String(rawRef || "").trim();
    if (MSG_REF_RE.test(ref)) msgRefs.push(ref);
    else cardIds.push(ref);
  }
  const record = {
    id: id || `q-${randomUUID()}`,
    bucket: publicBucket(String(bucket || "")),
    query: String(query || "").trim(),
    expected_sources: [...new Set(expectedSources.map((item) => String(item || "").trim()).filter(Boolean))],
    expected_msg_refs: [...new Set(msgRefs)],
    expected_card_ids: [...new Set(cardIds)],
    require_contested: requireContested === true,
    expect_abstain: expectAbstain === true,
    notes: String(notes || ""),
  };
  const validation = validateGoldenQuery(record);
  if (!validation.ok) {
    throw new Error(validation.errors.join(","));
  }
  return record;
}

export function appendGoldenQuery(filePath, record) {
  const validation = validateGoldenQuery(record);
  if (!validation.ok) {
    throw new Error(validation.errors.join(","));
  }

  const existingText = existsSync(filePath) ? readFileSync(filePath, "utf8") : "";
  const existing = existingText.trim() ? parseGoldenQueriesJsonl(existingText) : [];
  if (existing.some((row) => row.id === record.id)) {
    throw new Error(`EVAL_DUPLICATE_ID:${record.id}`);
  }

  const separator = existingText.length > 0 && !existingText.endsWith("\n") ? "\n" : "";
  const nextText = `${existingText}${separator}${JSON.stringify(record)}\n`;
  mkdirSync(dirname(filePath), { recursive: true, mode: 0o700 });
  const tmpPath = join(dirname(filePath), `.${basename(filePath)}.${process.pid}.${randomUUID()}.tmp`);
  let fd = null;
  try {
    fd = openSync(tmpPath, "wx", 0o600);
    writeSync(fd, nextText, 0, "utf8");
    fsyncSync(fd);
    closeSync(fd);
    fd = null;
    renameSync(tmpPath, filePath);
  } catch (err) {
    if (fd !== null) {
      try { closeSync(fd); } catch {}
    }
    try {
      if (existsSync(tmpPath)) unlinkSync(tmpPath);
    } catch {}
    throw err;
  }
  return record;
}
