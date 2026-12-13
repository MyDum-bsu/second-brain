/**
 * Eval Suite v3 strict schema, synthetic-token detector, and anti-leakage validator.
 *
 * Enforces exact evidence-only targets (zero source-only fallback), cross-query
 * primary target disjointness, lexical anti-leakage, and realistic hard negatives.
 */

import { computeLexicalOverlap } from "./stats.mjs";

export const EVAL_V3_BUCKETS = Object.freeze([
  "vague_owner_intent",
  "crosslang_paraphrase",
  "shad_video_lectures",
  "shad_open_code_repos",
  "yandex_handbook_theory",
  "multi_hop_synthesis",
  "temporal_and_contradiction",
  "semantic_hard_negatives",
]);

export const EVAL_V3_SPLITS = Object.freeze(["dev", "heldout"]);

export const HARD_NEG_SUB_BUCKETS = Object.freeze([
  "in_vocab_false_premise",
  "out_of_corpus_subtle",
]);

const BUCKET_SET = new Set(EVAL_V3_BUCKETS);
const SPLIT_SET = new Set(EVAL_V3_SPLITS);
const HARD_NEG_SUB_SET = new Set(HARD_NEG_SUB_BUCKETS);
const LEXICAL_ANTI_LEAK_BUCKETS = new Set(["crosslang_paraphrase", "vague_owner_intent"]);

const FANTASY_QUALIFIER_RE = /(?:photonic|quantum-gpu|holographic|supernova|nebula-fpga|zeroclock|zorblax)/i;
const HYPHEN_SEGMENT_RE = /^[A-Za-z0-9.]+$/;
const OUTER_PUNCT_RE = /^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu;

const VOCAB_STOPWORDS = new Set([
  "the", "and", "for", "with", "without", "from", "into", "that", "this", "what",
  "when", "which", "how", "about", "are", "was", "were", "been", "not", "can",
  "why", "does", "did", "have", "has", "its", "their", "your", "our", "vs",
  "but", "all", "any", "use", "used", "using", "between", "over", "under",
  "than", "then", "also", "only", "more", "most", "some", "such", "where",
  "will", "would", "should", "could", "there", "each", "both", "same", "other",
  "\u0447\u0442\u043e", "\u043a\u0430\u043a", "\u0434\u043b\u044f", "\u043f\u0440\u0438",
  "\u044d\u0442\u043e", "\u0438\u043b\u0438", "\u0431\u0435\u0437", "\u043f\u043e\u0434",
  "\u043d\u0430\u0434", "\u0433\u0434\u0435", "\u043a\u043e\u0433\u0434\u0430", "\u0435\u0441\u043b\u0438",
  "\u0442\u0430\u043a", "\u0432\u0441\u0435", "\u0435\u0433\u043e", "\u043e\u043d\u0430",
  "\u043e\u043d\u0438", "\u043f\u0440\u043e", "\u0435\u0441\u0442\u044c", "\u0431\u044b\u043b",
  "\u0431\u044b\u043b\u0430", "\u0431\u044b\u043b\u0438", "\u0447\u0435\u043c", "\u043f\u043e\u0447\u0435\u043c\u0443",
  "\u043a\u0430\u043a\u0438\u0435", "\u043a\u0430\u043a\u043e\u0439", "\u043a\u0430\u043a\u0430\u044f",
  "\u043c\u0435\u0436\u0434\u0443", "\u0447\u0435\u0440\u0435\u0437", "\u043f\u043e\u0441\u043b\u0435",
  "\u043f\u0435\u0440\u0435\u0434", "\u043d\u0435", "\u043d\u0430", "\u043f\u043e", "\u0438\u0437",
  "\u043e\u0442", "\u0434\u043e", "\u0437\u0430", "\u043b\u0438",
]);

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isNonEmptyTrimmedString(value) {
  return typeof value === "string" && value.length > 0 && value.trim() === value;
}

function isHyphenatedFakeIdentifier(token) {
  const parts = token.split("-");
  if (parts.length < 3 || !parts.every((p) => HYPHEN_SEGMENT_RE.test(p))) {
    return false;
  }
  let digitParts = 0;
  let letterParts = 0;
  let upperStartParts = 0;
  for (const part of parts) {
    if (/\d/.test(part)) digitParts += 1;
    if (/[A-Za-z]/.test(part)) letterParts += 1;
    if (/^[A-Z]/.test(part)) upperStartParts += 1;
  }
  return (digitParts >= 1 && letterParts >= 2) || upperStartParts >= 3;
}

function isSyntheticFakeToken(token) {
  return FANTASY_QUALIFIER_RE.test(token) || isHyphenatedFakeIdentifier(token);
}

export function detectSyntheticFakeTokens(query) {
  if (typeof query !== "string" || query.trim().length === 0) {
    return { flagged: false, tokens: [] };
  }
  const seen = new Set();
  const tokens = [];
  for (const raw of query.trim().split(/\s+/)) {
    const cleaned = raw.replace(OUTER_PUNCT_RE, "");
    if (!cleaned || seen.has(cleaned)) continue;
    if (isSyntheticFakeToken(cleaned)) {
      seen.add(cleaned);
      tokens.push(cleaned);
    }
  }
  return { flagged: tokens.length > 0, tokens };
}

function validateStringIdArray(value, field, errors, { optional = false } = {}) {
  if (optional && value === undefined) return;
  if (!Array.isArray(value)) {
    errors.push(`EVAL_V3:${field}:expected_array`);
    return;
  }
  const seen = new Set();
  for (let i = 0; i < value.length; i += 1) {
    const item = value[i];
    if (!isNonEmptyTrimmedString(item)) {
      errors.push(`EVAL_V3:${field}[${i}]:invalid_string`);
    } else if (seen.has(item)) {
      errors.push(`EVAL_V3:${field}:duplicate_values`);
    } else {
      seen.add(item);
    }
  }
}

function validatePostPkArray(value, field, errors, { optional = false } = {}) {
  if (optional && value === undefined) return;
  if (!Array.isArray(value)) {
    errors.push(`EVAL_V3:${field}:expected_array`);
    return;
  }
  const seen = new Set();
  for (let i = 0; i < value.length; i += 1) {
    const item = value[i];
    if (!Number.isInteger(item) || item <= 0) {
      errors.push(`EVAL_V3:${field}[${i}]:invalid_positive_integer`);
    } else if (seen.has(item)) {
      errors.push(`EVAL_V3:${field}:duplicate_values`);
    } else {
      seen.add(item);
    }
  }
}

function validateHopGroup(group, index, errors) {
  if (!isPlainObject(group)) {
    errors.push(`EVAL_V3:hop_groups[${index}]:expected_object`);
    return false;
  }
  const before = errors.length;
  validateStringIdArray(group.expected_card_ids, `hop_groups[${index}].expected_card_ids`, errors, { optional: true });
  validatePostPkArray(group.expected_post_pks, `hop_groups[${index}].expected_post_pks`, errors, { optional: true });
  if (errors.length > before) return false;
  const cardCount = Array.isArray(group.expected_card_ids) ? group.expected_card_ids.length : 0;
  const pkCount = Array.isArray(group.expected_post_pks) ? group.expected_post_pks.length : 0;
  return cardCount > 0 || pkCount > 0;
}

function validateMultiHopFields(record, errors) {
  const isMultiHop = record.bucket === "multi_hop_synthesis";
  const hasInvalidHopGroups = record.hop_groups !== undefined && !Array.isArray(record.hop_groups);
  if (hasInvalidHopGroups) {
    errors.push("EVAL_V3:hop_groups:expected_array");
  }
  const groups = Array.isArray(record.hop_groups) ? record.hop_groups : null;
  let allHopsHaveTargets = false;
  if (groups !== null) {
    const results = groups.map((g, i) => validateHopGroup(g, i, errors));
    allHopsHaveTargets = groups.length >= 2 && results.every(Boolean);
  }
  if (record.min_distinct_hops !== undefined) {
    const m = record.min_distinct_hops;
    const maxAllowed = groups ? groups.length : Infinity;
    if (!Number.isInteger(m) || m < 2 || m > maxAllowed) {
      errors.push("EVAL_V3:min_distinct_hops:invalid");
    }
  }
  if (isMultiHop && !hasInvalidHopGroups && (!groups || groups.length < 2)) {
    errors.push("EVAL_V3:hop_groups:min_two_required");
  }
  return allHopsHaveTargets;
}

function validateHardNegativeFields(record, errors) {
  if (record.expect_abstain !== true) {
    errors.push("EVAL_V3:hard_neg_must_abstain");
  }
  if (!HARD_NEG_SUB_SET.has(record.sub_bucket)) {
    errors.push("EVAL_V3:sub_bucket:invalid");
    return;
  }
  if (record.sub_bucket === "in_vocab_false_premise" && detectSyntheticFakeTokens(record.query).flagged) {
    errors.push("EVAL_V3:synthetic_fake_token_in_hard_neg");
  }
}

function validateCoreFields(record, errors) {
  if (!isNonEmptyTrimmedString(record.id)) errors.push("EVAL_V3:id:invalid");
  if (!SPLIT_SET.has(record.split)) errors.push("EVAL_V3:split:invalid");
  if (!BUCKET_SET.has(record.bucket)) errors.push("EVAL_V3:bucket:invalid");
  if (!isNonEmptyTrimmedString(record.query)) errors.push("EVAL_V3:query:invalid");
  if (typeof record.expect_abstain !== "boolean") errors.push("EVAL_V3:expect_abstain:expected_boolean");
  if (record.require_contested !== undefined && typeof record.require_contested !== "boolean") {
    errors.push("EVAL_V3:require_contested:expected_boolean");
  }
  validateStringIdArray(record.expected_card_ids, "expected_card_ids", errors);
  validateStringIdArray(record.secondary_card_ids, "secondary_card_ids", errors, { optional: true });
  validatePostPkArray(record.expected_post_pks, "expected_post_pks", errors);
  validateStringIdArray(record.forbidden_card_ids, "forbidden_card_ids", errors, { optional: true });
}

function validateTargetRules(record, allHopsHaveTargets, errors) {
  const cardCount = Array.isArray(record.expected_card_ids) ? record.expected_card_ids.length : 0;
  const pkCount = Array.isArray(record.expected_post_pks) ? record.expected_post_pks.length : 0;
  const secCount = Array.isArray(record.secondary_card_ids) ? record.secondary_card_ids.length : 0;

  if (record.expect_abstain === true) {
    if (cardCount > 0 || pkCount > 0 || secCount > 0) {
      errors.push("EVAL_V3:abstain_must_have_empty_targets");
    }
    return;
  }
  if (record.expect_abstain === false) {
    const hasTargets = record.bucket === "multi_hop_synthesis"
      ? allHopsHaveTargets
      : (cardCount > 0 || pkCount > 0);
    if (!hasTargets) errors.push("EVAL_V3:missing_exact_targets");
  }
  if (Array.isArray(record.expected_card_ids) && Array.isArray(record.forbidden_card_ids)) {
    const expSet = new Set(record.expected_card_ids);
    if (record.forbidden_card_ids.some((id) => expSet.has(id))) {
      errors.push("EVAL_V3:forbidden_overlaps_expected");
    }
  }
}

export function validateEvalV3Record(record) {
  if (!isPlainObject(record)) {
    return { ok: false, errors: ["EVAL_V3:record:expected_object"] };
  }
  const errors = [];
  validateCoreFields(record, errors);
  const allHopsHaveTargets = validateMultiHopFields(record, errors);
  if (record.bucket === "semantic_hard_negatives") {
    validateHardNegativeFields(record, errors);
  }
  validateTargetRules(record, allHopsHaveTargets, errors);
  return { ok: errors.length === 0, errors };
}

function addTargetIds(keys, cardIds, postPks) {
  for (const id of Array.isArray(cardIds) ? cardIds : []) {
    if (isNonEmptyTrimmedString(id)) keys.add(`card:${id}`);
  }
  for (const pk of Array.isArray(postPks) ? postPks : []) {
    if (Number.isInteger(pk) && pk > 0) keys.add(`post:${pk}`);
  }
}

function collectPrimaryTargetKeys(record) {
  const keys = new Set();
  if (record.expect_abstain === true) return keys;
  addTargetIds(keys, record.expected_card_ids, record.expected_post_pks);
  if (record.bucket === "multi_hop_synthesis" && Array.isArray(record.hop_groups)) {
    for (const grp of record.hop_groups) {
      if (isPlainObject(grp)) addTargetIds(keys, grp.expected_card_ids, grp.expected_post_pks);
    }
  }
  return keys;
}

function extractContentTokens(query) {
  const raw = String(query || "").toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  return [...new Set(raw.filter((t) => t.length >= 2 && !VOCAB_STOPWORDS.has(t)))];
}

function checkLexicalAntiLeakage(record, targetTextLookup, maxLexicalJaccard, errors) {
  if (typeof targetTextLookup !== "function" || !LEXICAL_ANTI_LEAK_BUCKETS.has(record.bucket)) {
    return;
  }
  const targetText = targetTextLookup(record);
  if (typeof targetText !== "string" || targetText.trim().length === 0) return;
  const { jaccard } = computeLexicalOverlap(record.query, targetText);
  if (jaccard > maxLexicalJaccard) {
    errors.push(`EVAL_V3:lexical_leakage:${record.id}:jaccard=${jaccard}`);
  }
}

function checkInVocabRatio(record, ftsVocabLookup, minInVocabRatio, errors) {
  if (typeof ftsVocabLookup !== "function" || record.sub_bucket !== "in_vocab_false_premise") {
    return;
  }
  const tokens = extractContentTokens(record.query);
  let matched = 0;
  for (const tok of tokens) {
    if (ftsVocabLookup(tok)) matched += 1;
  }
  const ratio = tokens.length > 0 ? Number((matched / tokens.length).toFixed(6)) : 0;
  if (ratio < minInVocabRatio) {
    errors.push(`EVAL_V3:low_in_vocab_ratio:${record.id}:ratio=${Number(ratio.toFixed(4))}`);
  }
}

function createEmptyStats() {
  const bySplit = Object.fromEntries(EVAL_V3_SPLITS.map((s) => [s, 0]));
  const byBucket = Object.fromEntries(EVAL_V3_BUCKETS.map((b) => [b, 0]));
  return { total: 0, bySplit, byBucket, uniqueTargetCount: 0 };
}

function recordSuiteStatsAndUniqueness(rec, stats, seenIds, seenTargets, errors) {
  stats.total += 1;
  if (SPLIT_SET.has(rec.split)) stats.bySplit[rec.split] += 1;
  if (BUCKET_SET.has(rec.bucket)) stats.byBucket[rec.bucket] += 1;
  if (isNonEmptyTrimmedString(rec.id)) {
    if (seenIds.has(rec.id)) errors.push(`EVAL_V3:duplicate_id:${rec.id}`);
    else seenIds.add(rec.id);
  }
  for (const key of collectPrimaryTargetKeys(rec)) {
    if (seenTargets.has(key)) errors.push(`EVAL_V3:duplicate_target_across_queries:${key}`);
    else seenTargets.add(key);
  }
}

function checkMinPerBucket(byBucket, minPerBucket, errors) {
  for (const bucket of EVAL_V3_BUCKETS) {
    if (byBucket[bucket] < minPerBucket) {
      errors.push(`EVAL_V3:bucket_under_minimum:${bucket}:${byBucket[bucket]}<${minPerBucket}`);
    }
  }
}

export function validateEvalV3Suite(records, opts = {}) {
  const stats = createEmptyStats();
  if (!Array.isArray(records)) {
    return { ok: false, errors: ["EVAL_V3:suite:expected_array"], stats };
  }
  const {
    targetTextLookup = null,
    maxLexicalJaccard = 0.25,
    ftsVocabLookup = null,
    minInVocabRatio = 0.60,
    minPerBucket = 0,
  } = opts ?? {};

  const errors = [];
  const seenIds = new Set();
  const seenTargets = new Set();

  for (let i = 0; i < records.length; i += 1) {
    const rec = records[i];
    const check = validateEvalV3Record(rec);
    if (!check.ok) {
      const label = isPlainObject(rec) && isNonEmptyTrimmedString(rec.id) ? rec.id : `index_${i}`;
      for (const err of check.errors) errors.push(`${label}:${err}`);
    }
    if (!isPlainObject(rec)) continue;
    recordSuiteStatsAndUniqueness(rec, stats, seenIds, seenTargets, errors);
    checkLexicalAntiLeakage(rec, targetTextLookup, maxLexicalJaccard, errors);
    checkInVocabRatio(rec, ftsVocabLookup, minInVocabRatio, errors);
  }

  stats.uniqueTargetCount = seenTargets.size;
  checkMinPerBucket(stats.byBucket, minPerBucket, errors);
  return { ok: errors.length === 0, errors, stats };
}
