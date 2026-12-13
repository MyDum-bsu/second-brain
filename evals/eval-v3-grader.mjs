/**
 * Eval Suite v3 strict evidence-only grader, summarizer, paired statistical comparator,
 * and Markdown report formatter.
 *
 * Pure functions with zero DB mutation and ZERO expected_sources fallback.
 */

import { EVAL_V3_BUCKETS } from "./eval-v3-schema.mjs";
import {
  pairedBootstrapCI,
  pairedPermutationTest,
  percentile,
} from "./stats.mjs";

export const DEFAULT_V3_MAX_SLICE_DROP = 0.05;
export const DEFAULT_V3_STATS_SEED = 20261210;
export const DEFAULT_V3_ITERATIONS = 10_000;

const BUCKET_ORDER = new Map(EVAL_V3_BUCKETS.map((b, i) => [b, i]));

function toFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function round(value, digits = 6) {
  const n = toFiniteNumber(value);
  return n === null ? null : Number(n.toFixed(digits));
}

function meanOrNull(values) {
  if (!values.length) return null;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) sum += values[i];
  return round(sum / values.length);
}

export function primaryMetricForV3Bucket(bucket) {
  if (bucket === "semantic_hard_negatives") return "abstention_all";
  if (bucket === "multi_hop_synthesis") return "multi_hop_all_found";
  if (bucket === "temporal_and_contradiction") return "pass_rate";
  return "strict_recall_at_5";
}

function nonEmptyStr(value) {
  if (typeof value !== "string") return null;
  const s = value.trim();
  return s || null;
}

function extractHitCardId(hit) {
  const direct = nonEmptyStr(hit?.card_id);
  if (direct) return direct;
  const key = nonEmptyStr(hit?.entity_key);
  return key && key.startsWith("card:") ? nonEmptyStr(key.slice(5)) : null;
}

function parsePositiveInt(value) {
  if (typeof value === "number") return Number.isInteger(value) && value > 0 ? value : null;
  if (typeof value === "string" && /^[1-9]\d*$/.test(value)) return Number(value);
  return null;
}

function extractHitPostPk(hit) {
  const direct = parsePositiveInt(hit?.post_pk);
  if (direct !== null) return direct;
  const key = nonEmptyStr(hit?.entity_key);
  return key && key.startsWith("post:") ? parsePositiveInt(key.slice(5)) : null;
}

function extractCanonicalKey(hit, cardId, postPk) {
  const canonKey = nonEmptyStr(hit?.canonical_key);
  if (canonKey) return canonKey;
  const canonCard = nonEmptyStr(hit?.canonical_card_id);
  if (canonCard) return `card:${canonCard}`;
  const canonId = nonEmptyStr(hit?.canonical_id);
  if (canonId) return canonId;
  if (cardId) return `card:${cardId}`;
  if (postPk !== null) return `post:${postPk}`;
  return nonEmptyStr(hit?.entity_key);
}

function extractValidPostPks(list) {
  const out = new Set();
  for (const item of list || []) {
    const pk = parsePositiveInt(item);
    if (pk !== null) out.add(pk);
  }
  return out;
}

function normalizeHopGroups(q) {
  if (q.bucket !== "multi_hop_synthesis" || !Array.isArray(q.hop_groups)) return [];
  return q.hop_groups.map((grp) => ({
    cardIds: new Set((grp?.expected_card_ids || []).map(String)),
    postPks: extractValidPostPks(grp?.expected_post_pks),
  }));
}

function buildIdealGrades(expectAbstain, expectedCards, expectedPks, secondaryCards, hopGroups) {
  if (expectAbstain) return [];
  const primaryKeys = new Set();
  for (const id of expectedCards) primaryKeys.add(`card:${id}`);
  for (const pk of expectedPks) primaryKeys.add(`post:${pk}`);
  for (const grp of hopGroups) {
    for (const id of grp.cardIds) primaryKeys.add(`card:${id}`);
    for (const pk of grp.postPks) primaryKeys.add(`post:${pk}`);
  }
  const secondaryKeys = new Set();
  for (const id of secondaryCards) {
    const k = `card:${id}`;
    if (!primaryKeys.has(k)) secondaryKeys.add(k);
  }
  return [...Array(primaryKeys.size).fill(2), ...Array(secondaryKeys.size).fill(1)].slice(0, 5);
}

function buildTargetIndex(q) {
  const expectedCards = new Set((q.expected_card_ids || []).map(String));
  const secondaryCards = new Set((q.secondary_card_ids || []).map(String));
  const expectedPks = extractValidPostPks(q.expected_post_pks);
  const forbiddenCards = new Set((q.forbidden_card_ids || []).map(String));
  const hopGroups = normalizeHopGroups(q);
  const idealGrades = buildIdealGrades(q.expect_abstain === true, expectedCards, expectedPks, secondaryCards, hopGroups);
  return { expectedCards, secondaryCards, expectedPks, forbiddenCards, hopGroups, idealGrades };
}

function matchHopGroups(cardId, postPk, hopGroups) {
  const matched = [];
  for (let i = 0; i < hopGroups.length; i += 1) {
    const grp = hopGroups[i];
    if ((cardId !== null && grp.cardIds.has(cardId)) || (postPk !== null && grp.postPks.has(postPk))) {
      matched.push(i);
    }
  }
  return matched;
}

function gradeSingleHit(hit, targetIndex, expectAbstain) {
  const cardId = extractHitCardId(hit);
  const postPk = extractHitPostPk(hit);

  if (cardId !== null && targetIndex.forbiddenCards.has(cardId)) {
    return { grade: 0, targetKey: null, isForbidden: true, matchedHops: [] };
  }
  if (expectAbstain) {
    return { grade: 0, targetKey: null, isForbidden: false, matchedHops: [] };
  }

  const matchedHops = matchHopGroups(cardId, postPk, targetIndex.hopGroups);
  if (matchedHops.length > 0) {
    const key = targetIndex.hopGroups[matchedHops[0]].cardIds.has(cardId)
      ? `card:${cardId}`
      : `post:${postPk}`;
    return { grade: 2, targetKey: key, isForbidden: false, matchedHops };
  }
  if (cardId !== null && targetIndex.expectedCards.has(cardId)) {
    return { grade: 2, targetKey: `card:${cardId}`, isForbidden: false, matchedHops: [] };
  }
  if (postPk !== null && targetIndex.expectedPks.has(postPk)) {
    return { grade: 2, targetKey: `post:${postPk}`, isForbidden: false, matchedHops: [] };
  }
  if (cardId !== null && targetIndex.secondaryCards.has(cardId)) {
    return { grade: 1, targetKey: `card:${cardId}`, isForbidden: false, matchedHops: [] };
  }
  return { grade: 0, targetKey: null, isForbidden: false, matchedHops: [] };
}

function computeGradedDcg(grades) {
  let dcg = 0;
  for (const [i, rel] of grades.entries()) {
    dcg += ((2 ** rel) - 1) / Math.log2(i + 2);
  }
  return dcg;
}

function computeDupAt5(top5) {
  if (!top5.length) return 0;
  const seen = new Set();
  let dupSlots = 0;
  for (const hit of top5) {
    const key = extractCanonicalKey(hit, extractHitCardId(hit), extractHitPostPk(hit));
    if (key === null) continue;
    if (seen.has(key)) dupSlots += 1;
    else seen.add(key);
  }
  return dupSlots / top5.length;
}

function computeQueryPass(q, { abstained, strictRecall, multiHopAllFound, forbiddenLeak }) {
  if (q.expect_abstain === true) return abstained && !forbiddenLeak;
  if (q.bucket === "multi_hop_synthesis") return multiHopAllFound === 1 && !forbiddenLeak;
  return strictRecall === 1 && !forbiddenLeak;
}

function evaluateTop5Hits(top5, targetIndex, expectAbstain) {
  const grades = [];
  const dcgGrades = [];
  const creditedTargets = new Set();
  const matchedHopSet = new Set();
  let firstRelevantRank = null;
  let firstForbiddenRank = null;
  let forbiddenLeak = false;

  for (let idx = 0; idx < top5.length; idx += 1) {
    const rank = idx + 1;
    const res = gradeSingleHit(top5[idx], targetIndex, expectAbstain);
    grades.push(res.grade);
    if (res.isForbidden) {
      forbiddenLeak = true;
      firstForbiddenRank ??= rank;
    }
    if (res.grade >= 1) firstRelevantRank ??= rank;
    for (const hIdx of res.matchedHops) matchedHopSet.add(hIdx);

    const freshCredit = res.targetKey !== null && !creditedTargets.has(res.targetKey);
    if (freshCredit) creditedTargets.add(res.targetKey);
    dcgGrades.push(freshCredit ? res.grade : 0);
  }
  return { grades, dcgGrades, matchedHopSet, firstRelevantRank, firstForbiddenRank, forbiddenLeak };
}

function normalizeLatency(latencyMs) {
  const n = toFiniteNumber(latencyMs);
  return n === null ? 0 : Math.max(0, Number(n.toFixed(3)));
}

export function scoreEvalV3Query(q, hits, latencyMs = 0) {
  const top5 = (Array.isArray(hits) ? hits : []).slice(0, 5);
  const targetIndex = buildTargetIndex(q);
  const expectAbstain = q.expect_abstain === true;
  const evalRes = evaluateTop5Hits(top5, targetIndex, expectAbstain);

  const idcg = computeGradedDcg(targetIndex.idealGrades);
  const ndcg = idcg > 0 ? Math.min(1, computeGradedDcg(evalRes.dcgGrades) / idcg) : 0;
  const strictRecall = evalRes.firstRelevantRank !== null ? 1 : 0;
  const strictMrr = evalRes.firstRelevantRank !== null ? 1 / evalRes.firstRelevantRank : 0;
  const minHops = Number.isInteger(q.min_distinct_hops) ? Math.max(2, q.min_distinct_hops) : 2;
  const multiHopAllFound = q.bucket === "multi_hop_synthesis"
    ? (evalRes.matchedHopSet.size >= minHops ? 1 : 0)
    : null;
  const abstained = top5.length === 0;
  const pass = computeQueryPass(q, {
    abstained,
    strictRecall,
    multiHopAllFound,
    forbiddenLeak: evalRes.forbiddenLeak,
  });

  return {
    id: q.id,
    split: q.split ?? null,
    bucket: q.bucket,
    sub_bucket: q.sub_bucket ?? null,
    expect_abstain: expectAbstain,
    strict_recall_at_5: strictRecall,
    recall_hit: strictRecall === 1,
    first_relevant_rank: evalRes.firstRelevantRank,
    first_forbidden_rank: evalRes.firstForbiddenRank,
    strict_mrr: round(strictMrr),
    strict_ndcg_at_5: round(ndcg),
    dup_at_5: round(computeDupAt5(top5)),
    multi_hop_all_found: multiHopAllFound,
    matched_hops: evalRes.matchedHopSet.size,
    abstained,
    forbidden_leak: evalRes.forbiddenLeak,
    grades: evalRes.grades,
    hit_count: top5.length,
    latency_ms: normalizeLatency(latencyMs),
    pass,
  };
}

function sortBuckets(buckets) {
  return [...buckets].sort((a, b) => {
    const ia = BUCKET_ORDER.has(a) ? BUCKET_ORDER.get(a) : 999;
    const ib = BUCKET_ORDER.has(b) ? BUCKET_ORDER.get(b) : 999;
    return ia !== ib ? ia - ib : a.localeCompare(b);
  });
}

function metricNum(value) {
  return Number(value ?? 0);
}

function summarizeBucketRows(bucket, bucketRows) {
  const pm = primaryMetricForV3Bucket(bucket);
  const pos = bucketRows.filter((r) => !r.expect_abstain);
  const abst = bucketRows.filter((r) => r.expect_abstain === true);
  const mh = bucketRows.filter((r) => r.bucket === "multi_hop_synthesis");
  return {
    n: bucketRows.length,
    primary_metric: pm,
    strict_recall_at_5: meanOrNull(pos.map((r) => metricNum(r.strict_recall_at_5))),
    strict_mrr: meanOrNull(pos.map((r) => metricNum(r.strict_mrr))),
    strict_ndcg_at_5: meanOrNull(pos.map((r) => metricNum(r.strict_ndcg_at_5))),
    multi_hop_all_found: meanOrNull(mh.map((r) => metricNum(r.multi_hop_all_found))),
    abstention_all: meanOrNull(abst.map((r) => (r.abstained ? 1 : 0))),
    forbidden_leak_rate: meanOrNull(pos.map((r) => (r.forbidden_leak ? 1 : 0))),
    dup_at_5: meanOrNull(pos.map((r) => metricNum(r.dup_at_5))),
    pass_rate: meanOrNull(bucketRows.map((r) => (r.pass ? 1 : 0))),
  };
}

export function summarizeEvalV3Rows(rows) {
  const input = Array.isArray(rows) ? rows : [];
  const positive = input.filter((r) => !r.expect_abstain);
  const abstain = input.filter((r) => r.expect_abstain === true);
  const inVocab = abstain.filter((r) => r.sub_bucket === "in_vocab_false_premise");
  const ooc = abstain.filter((r) => r.sub_bucket === "out_of_corpus_subtle");
  const multiHop = input.filter((r) => r.bucket === "multi_hop_synthesis");
  const latencies = input.map((r) => r.latency_ms).filter((v) => Number.isFinite(Number(v)));

  const grouped = new Map();
  for (const row of input) {
    if (!grouped.has(row.bucket)) grouped.set(row.bucket, []);
    grouped.get(row.bucket).push(row);
  }
  const byBucket = {};
  for (const bucket of sortBuckets(grouped.keys())) {
    byBucket[bucket] = summarizeBucketRows(bucket, grouped.get(bucket));
  }

  return {
    total: input.length,
    positive_count: positive.length,
    abstain_count: abstain.length,
    strict_recall_at_5: meanOrNull(positive.map((r) => metricNum(r.strict_recall_at_5))),
    strict_mrr: meanOrNull(positive.map((r) => metricNum(r.strict_mrr))),
    strict_ndcg_at_5: meanOrNull(positive.map((r) => metricNum(r.strict_ndcg_at_5))),
    multi_hop_all_found: meanOrNull(multiHop.map((r) => metricNum(r.multi_hop_all_found))),
    abstention_all: meanOrNull(abstain.map((r) => (r.abstained ? 1 : 0))),
    abstention_in_vocab_false_premise: meanOrNull(inVocab.map((r) => (r.abstained ? 1 : 0))),
    abstention_out_of_corpus: meanOrNull(ooc.map((r) => (r.abstained ? 1 : 0))),
    forbidden_leak_rate: meanOrNull(positive.map((r) => (r.forbidden_leak ? 1 : 0))),
    dup_at_5: meanOrNull(positive.map((r) => metricNum(r.dup_at_5))),
    overall_pass_rate: meanOrNull(input.map((r) => (r.pass ? 1 : 0))),
    p50_ms: round(percentile(latencies, 50), 2),
    p95_ms: round(percentile(latencies, 95), 2),
    by_bucket: byBucket,
  };
}

function indexRowsUnique(rows, label) {
  if (!Array.isArray(rows)) {
    throw new Error(`EVAL_V3_COMPARE:expected_array:${label}`);
  }
  const map = new Map();
  for (const row of rows) {
    const id = String(row?.id ?? "");
    if (!id) throw new Error(`EVAL_V3_COMPARE:missing_id:${label}`);
    if (map.has(id)) throw new Error(`EVAL_V3_COMPARE:duplicate_id:${label}:${id}`);
    map.set(id, row);
  }
  return map;
}

function pairRowsStrict(rowsA, rowsB) {
  const mapA = indexRowsUnique(rowsA, "A");
  const mapB = indexRowsUnique(rowsB, "B");
  const ids = [...mapA.keys()];
  if (ids.length !== mapB.size || ids.some((id) => !mapB.has(id))) {
    throw new Error(`EVAL_V3_COMPARE:id_set_mismatch:${ids.length}:${mapB.size}`);
  }
  return ids.map((id) => ({ id, a: mapA.get(id), b: mapB.get(id) }));
}

function pairedStat(pairs, extractor, opts) {
  const arrA = pairs.map((p) => Number(extractor(p.a)));
  const arrB = pairs.map((p) => Number(extractor(p.b)));
  const perm = pairedPermutationTest(arrA, arrB, opts);
  const boot = pairedBootstrapCI(arrA, arrB, opts);
  return {
    n: perm.n,
    meanA: perm.meanA,
    meanB: perm.meanB,
    delta: perm.delta,
    pValue: perm.pValue,
    pValueGreater: perm.pValueGreater,
    significant05: perm.significant05,
    nonZeroDiffs: perm.nonZeroDiffs,
    ci95: [boot.ciLow, boot.ciHigh],
  };
}

function rowPrimaryValue(row) {
  const pm = primaryMetricForV3Bucket(row.bucket);
  if (pm === "abstention_all") return row.abstained ? 1 : 0;
  if (pm === "multi_hop_all_found") return metricNum(row.multi_hop_all_found);
  if (pm === "pass_rate") return row.pass ? 1 : 0;
  return metricNum(row.strict_recall_at_5);
}

function evaluateV3SliceGate(buckets, sliceTests, maxDrop) {
  const slices = [];
  const violations = [];
  for (const bucket of buckets) {
    const st = sliceTests[bucket];
    const regressed = st.delta <= -maxDrop;
    const entry = {
      bucket,
      n: st.n,
      primary_metric: st.primary_metric,
      valueA: st.meanA,
      valueB: st.meanB,
      delta: st.delta,
      status: regressed ? "FAIL" : "PASS",
    };
    slices.push(entry);
    if (regressed) {
      violations.push({
        bucket,
        metric: st.primary_metric,
        valueA: entry.valueA,
        valueB: entry.valueB,
        delta: entry.delta,
        max_allowed_drop: -maxDrop,
      });
    }
  }
  return {
    passed: violations.length === 0,
    status: violations.length === 0 ? "PASS" : "FAIL",
    maxDrop,
    violations,
    slices,
  };
}

export function compareEvalV3Runs(
  rowsA,
  rowsB,
  {
    maxSliceDrop = DEFAULT_V3_MAX_SLICE_DROP,
    iterations = DEFAULT_V3_ITERATIONS,
    seed = DEFAULT_V3_STATS_SEED,
  } = {}
) {
  const paired = pairRowsStrict(rowsA, rowsB);
  const statOpts = { iterations, seed };

  const positive = paired.filter((p) => !p.a.expect_abstain);
  const abstain = paired.filter((p) => p.a.expect_abstain === true);
  const inVocab = abstain.filter((p) => p.a.sub_bucket === "in_vocab_false_premise");
  const ooc = abstain.filter((p) => p.a.sub_bucket === "out_of_corpus_subtle");
  const multiHop = paired.filter((p) => p.a.bucket === "multi_hop_synthesis");

  const metrics = {
    strict_recall_at_5: pairedStat(positive, (r) => metricNum(r.strict_recall_at_5), statOpts),
    strict_mrr: pairedStat(positive, (r) => metricNum(r.strict_mrr), statOpts),
    strict_ndcg_at_5: pairedStat(positive, (r) => metricNum(r.strict_ndcg_at_5), statOpts),
    multi_hop_all_found: pairedStat(multiHop, (r) => metricNum(r.multi_hop_all_found), statOpts),
    abstention_all: pairedStat(abstain, (r) => (r.abstained ? 1 : 0), statOpts),
    abstention_in_vocab_false_premise: pairedStat(inVocab, (r) => (r.abstained ? 1 : 0), statOpts),
    abstention_out_of_corpus: pairedStat(ooc, (r) => (r.abstained ? 1 : 0), statOpts),
    forbidden_leak_rate: pairedStat(positive, (r) => (r.forbidden_leak ? 1 : 0), statOpts),
    dup_at_5: pairedStat(positive, (r) => metricNum(r.dup_at_5), statOpts),
    overall_pass_rate: pairedStat(paired, (r) => (r.pass ? 1 : 0), statOpts),
  };

  const buckets = sortBuckets(new Set(paired.map((p) => p.a.bucket)));
  const sliceTests = {};

  for (const bucket of buckets) {
    const bp = paired.filter((p) => p.a.bucket === bucket);
    const pm = primaryMetricForV3Bucket(bucket);
    sliceTests[bucket] = { primary_metric: pm, ...pairedStat(bp, rowPrimaryValue, statOpts) };
  }

  const sliceGate = evaluateV3SliceGate(buckets, sliceTests, maxSliceDrop);
  const latA = paired.map((p) => p.a.latency_ms).filter((v) => Number.isFinite(Number(v)));
  const latB = paired.map((p) => p.b.latency_ms).filter((v) => Number.isFinite(Number(v)));

  return {
    n_total: paired.length,
    iterations,
    seed,
    max_slice_drop: maxSliceDrop,
    metrics,
    slice_tests: sliceTests,
    slice_gate: sliceGate,
    latency_ms: {
      p50_A: round(percentile(latA, 50), 2),
      p50_B: round(percentile(latB, 50), 2),
      p95_A: round(percentile(latA, 95), 2),
      p95_B: round(percentile(latB, 95), 2),
    },
    summaryA: summarizeEvalV3Rows(rowsA),
    summaryB: summarizeEvalV3Rows(rowsB),
  };
}

function fmtPct(v) {
  const n = toFiniteNumber(v);
  return n === null ? "n/a" : `${(n * 100).toFixed(1)}%`;
}

function fmtPp(v) {
  const n = toFiniteNumber(v);
  return n === null ? "n/a" : `${n >= 0 ? "+" : ""}${(n * 100).toFixed(1)}pp`;
}

function fmtCi(ci) {
  if (!Array.isArray(ci)) return "n/a";
  const lo = toFiniteNumber(ci[0]);
  const hi = toFiniteNumber(ci[1]);
  return lo === null || hi === null ? "n/a" : `[${fmtPp(lo)}, ${fmtPp(hi)}]`;
}

function fmtP(p) {
  const n = toFiniteNumber(p);
  if (n === null) return "n/a";
  return n < 0.001 ? "<0.001" : n.toFixed(4);
}

function fmtMs(v) {
  const n = toFiniteNumber(v);
  return n === null ? "n/a" : `${n.toFixed(2)}ms`;
}

const METRIC_ORDER = Object.freeze([
  "strict_recall_at_5",
  "strict_mrr",
  "strict_ndcg_at_5",
  "multi_hop_all_found",
  "abstention_all",
  "abstention_in_vocab_false_premise",
  "abstention_out_of_corpus",
  "forbidden_leak_rate",
  "dup_at_5",
  "overall_pass_rate",
]);

export function formatEvalV3MarkdownTable(report, { labelA = "Baseline", labelB = "Candidate" } = {}) {
  const m = report?.metrics || {};
  const lines = [
    `| Metric | N | ${labelA} | ${labelB} | Delta | 95% CI | p-value | Sig (p<0.05) |`,
    "|---|---:|---:|---:|---:|---|---:|:---:|",
  ];
  for (const key of METRIC_ORDER) {
    const s = m[key] || {};
    lines.push(
      `| \`${key}\` | ${s.n ?? 0} | ${fmtPct(s.meanA)} | ${fmtPct(s.meanB)} | ${fmtPp(s.delta)} | ${fmtCi(s.ci95)} | \`${fmtP(s.pValue)}\` | ${s.significant05 ? "YES" : "no"} |`
    );
  }

  const lat = report?.latency_ms || {};
  const gate = report?.slice_gate || { status: "n/a", violations: [], maxDrop: DEFAULT_V3_MAX_SLICE_DROP, slices: [] };
  lines.push("");
  lines.push(
    `- Latency: ${labelA} p50=${fmtMs(lat.p50_A)} / p95=${fmtMs(lat.p95_A)} -> ${labelB} p50=${fmtMs(lat.p50_B)} / p95=${fmtMs(lat.p95_B)}`
  );
  lines.push(
    `- Slice Non-Regression Gate (fail if delta <= -${(Number(gate.maxDrop ?? DEFAULT_V3_MAX_SLICE_DROP) * 100).toFixed(1)}pp): **${gate.status}** (${(gate.violations || []).length} violations)`
  );
  lines.push("");
  lines.push(`| Bucket | N | Primary Metric | ${labelA} | ${labelB} | Delta | 95% CI | p-value | Gate |`);
  lines.push("|---|---:|---|---:|---:|---:|---|---:|:---:|");
  for (const sl of gate.slices || []) {
    const st = report?.slice_tests?.[sl.bucket];
    lines.push(
      `| \`${sl.bucket}\` | ${sl.n} | \`${sl.primary_metric}\` | ${fmtPct(sl.valueA)} | ${fmtPct(sl.valueB)} | ${fmtPp(sl.delta)} | ${fmtCi(st?.ci95)} | \`${fmtP(st?.pValue)}\` | **${sl.status}** |`
    );
  }
  return lines.join("\n");
}
