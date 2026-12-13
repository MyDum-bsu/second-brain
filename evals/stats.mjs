import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

export const DEFAULT_STATS_SEED = 20261208;
export const DEFAULT_RESAMPLE_ITERATIONS = 10_000;
export const DEFAULT_MAX_SLICE_DROP = 0.03;

const OVERLAP_STOPWORDS = new Set([
  "the", "and", "for", "with", "without", "from", "into", "that", "this", "what",
  "when", "which", "how", "about", "are", "was", "were", "been", "not", "can",
  "why", "does", "did", "have", "has", "its", "their", "your", "our", "vs",
  "что", "как", "для", "при", "это", "или", "без", "под", "над", "где", "когда",
  "если", "так", "все", "его", "она", "они", "про", "есть", "был", "была", "были",
  "чем", "почему", "какие", "какой", "какая", "между", "через", "после", "перед",
]);

export function mulberry32(seed = DEFAULT_STATS_SEED) {
  let a = (Number(seed) >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function round(value, digits = 6) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return null;
  return Number(Number(value).toFixed(digits));
}

function mean(arr) {
  if (!arr.length) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) sum += arr[i];
  return sum / arr.length;
}

export function percentile(values, p) {
  const nums = (Array.isArray(values) ? values : []).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  if (!nums.length) return null;
  const idx = Math.max(0, Math.min(nums.length - 1, Math.ceil((Number(p) / 100) * nums.length) - 1));
  return nums[idx];
}

export function sha256File(filePath) {
  return createHash("sha256").update(readFileSync(filePath)).digest("hex");
}

function validatePairedArrays(scoresA, scoresB) {
  if (!Array.isArray(scoresA) || !Array.isArray(scoresB)) {
    throw new Error("STATS_INVALID_INPUT:expected_arrays");
  }
  if (scoresA.length !== scoresB.length) {
    throw new Error(`STATS_LENGTH_MISMATCH:${scoresA.length}:${scoresB.length}`);
  }
  const a = scoresA.map(Number);
  const b = scoresB.map(Number);
  for (let i = 0; i < a.length; i += 1) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) {
      throw new Error(`STATS_NON_FINITE_VALUE:index=${i}`);
    }
  }
  return { a, b };
}

/**
 * Paired exact-style randomization / sign-flip permutation test for IR metrics
 * (Recall@5, MRR, nDCG@5, Abstention) on [0, 1] without Wilcoxon symmetry bias.
 */
export function pairedPermutationTest(
  scoresA,
  scoresB,
  { iterations = DEFAULT_RESAMPLE_ITERATIONS, seed = DEFAULT_STATS_SEED } = {}
) {
  const { a, b } = validatePairedArrays(scoresA, scoresB);
  const n = a.length;
  if (n === 0) {
    return {
      n: 0,
      meanA: null,
      meanB: null,
      delta: null,
      pValue: null,
      pValueGreater: null,
      iterations,
      nonZeroDiffs: 0,
      significant05: false,
    };
  }
  const meanA = mean(a);
  const meanB = mean(b);
  const diffs = new Float64Array(n);
  let sumDiff = 0;
  let nonZeroDiffs = 0;
  for (let i = 0; i < n; i += 1) {
    const d = b[i] - a[i];
    diffs[i] = d;
    sumDiff += d;
    if (Math.abs(d) > 1e-12) nonZeroDiffs += 1;
  }
  const observedDelta = sumDiff / n;
  const absObserved = Math.abs(observedDelta);

  if (nonZeroDiffs === 0) {
    return {
      n,
      meanA: round(meanA),
      meanB: round(meanB),
      delta: 0,
      pValue: 1,
      pValueGreater: 1,
      iterations,
      nonZeroDiffs: 0,
      significant05: false,
    };
  }

  const B = Math.max(100, Math.trunc(Number(iterations) || DEFAULT_RESAMPLE_ITERATIONS));
  const rng = mulberry32(seed);
  let extremeTwoSided = 0;
  let extremeGreater = 0;
  const eps = 1e-12;

  for (let iter = 0; iter < B; iter += 1) {
    let permSum = 0;
    for (let i = 0; i < n; i += 1) {
      const d = diffs[i];
      if (d === 0) continue;
      permSum += rng() < 0.5 ? d : -d;
    }
    const permMean = permSum / n;
    if (Math.abs(permMean) >= absObserved - eps) extremeTwoSided += 1;
    if (permMean >= observedDelta - eps) extremeGreater += 1;
  }

  // Phipson & Smyth (2010) +1 smoothing avoids impossible p = 0.0000
  const pValue = (extremeTwoSided + 1) / (B + 1);
  const pValueGreater = (extremeGreater + 1) / (B + 1);

  return {
    n,
    meanA: round(meanA),
    meanB: round(meanB),
    delta: round(observedDelta),
    pValue: round(pValue, 6),
    pValueGreater: round(pValueGreater, 6),
    iterations: B,
    nonZeroDiffs,
    significant05: pValue < 0.05,
  };
}

/**
 * Paired percentile bootstrap confidence interval for delta = mean(B - A).
 */
export function pairedBootstrapCI(
  scoresA,
  scoresB,
  { iterations = DEFAULT_RESAMPLE_ITERATIONS, alpha = 0.05, seed = DEFAULT_STATS_SEED } = {}
) {
  const { a, b } = validatePairedArrays(scoresA, scoresB);
  const n = a.length;
  if (n === 0) {
    return { n: 0, delta: null, ciLow: null, ciHigh: null, alpha, iterations };
  }
  const diffs = new Float64Array(n);
  let sumDiff = 0;
  for (let i = 0; i < n; i += 1) {
    diffs[i] = b[i] - a[i];
    sumDiff += diffs[i];
  }
  const observedDelta = sumDiff / n;

  const B = Math.max(100, Math.trunc(Number(iterations) || DEFAULT_RESAMPLE_ITERATIONS));
  const rng = mulberry32(seed + 17);
  const samples = new Float64Array(B);

  for (let iter = 0; iter < B; iter += 1) {
    let s = 0;
    for (let i = 0; i < n; i += 1) {
      s += diffs[Math.floor(rng() * n)];
    }
    samples[iter] = s / n;
  }
  samples.sort();

  const loIdx = Math.max(0, Math.min(B - 1, Math.floor((alpha / 2) * B)));
  const hiIdx = Math.max(0, Math.min(B - 1, Math.ceil((1 - alpha / 2) * B) - 1));

  return {
    n,
    delta: round(observedDelta),
    ciLow: round(samples[loIdx]),
    ciHigh: round(samples[hiIdx]),
    alpha,
    iterations: B,
  };
}

/**
 * Slice Non-Regression Gate: fails if ANY bucket's primary metric drops by > maxDrop (default 3.0pp).
 */
export function evaluateSliceNonRegressionGate(
  slicesA,
  slicesB,
  { maxDrop = DEFAULT_MAX_SLICE_DROP } = {}
) {
  const bucketNames = [...new Set([...Object.keys(slicesA || {}), ...Object.keys(slicesB || {})])].sort();
  const slices = [];
  const violations = [];
  const eps = 1e-12;

  for (const bucket of bucketNames) {
    const a = slicesA?.[bucket] || {};
    const b = slicesB?.[bucket] || {};
    const metric = b.primary_metric || a.primary_metric || "recall_at_5";
    const valA = a[metric] ?? null;
    const valB = b[metric] ?? null;
    const delta = (valA !== null && valB !== null) ? round(valB - valA) : null;
    const regressed = delta !== null && delta < -(maxDrop + eps);
    const entry = {
      bucket,
      n: b.n ?? a.n ?? 0,
      primary_metric: metric,
      valueA: round(valA),
      valueB: round(valB),
      delta,
      status: regressed ? "FAIL" : "PASS",
    };
    slices.push(entry);
    if (regressed) {
      violations.push({
        bucket,
        metric,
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

function normalizeTokens(text) {
  const raw = String(text || "").toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  return raw.filter((t) => t.length >= 2 && !OVERLAP_STOPWORDS.has(t));
}

function lcsLength(a, b) {
  const m = a.length;
  const n = b.length;
  if (!m || !n) return 0;
  const prev = new Uint16Array(n + 1);
  const curr = new Uint16Array(n + 1);
  for (let i = 1; i <= m; i += 1) {
    for (let j = 1; j <= n; j += 1) {
      if (a[i - 1] === b[j - 1]) curr[j] = prev[j - 1] + 1;
      else curr[j] = prev[j] > curr[j - 1] ? prev[j] : curr[j - 1];
    }
    prev.set(curr);
    curr.fill(0);
  }
  return prev[n];
}

/**
 * Lexical overlap filter (Jaccard + ROUGE-L F1) for anti-leakage verification
 * on synthetic / cross-lingual paraphrase queries.
 */
export function computeLexicalOverlap(query, targetText) {
  const qTokens = normalizeTokens(query);
  const tTokens = normalizeTokens(targetText);
  if (!qTokens.length || !tTokens.length) {
    return { jaccard: 0, rouge_l_f1: 0, shared_tokens: 0 };
  }
  const qSet = new Set(qTokens);
  const tSet = new Set(tTokens);
  let intersection = 0;
  for (const tok of qSet) {
    if (tSet.has(tok)) intersection += 1;
  }
  const union = qSet.size + tSet.size - intersection;
  const jaccard = union > 0 ? intersection / union : 0;

  // Cap token window to keep LCS O(M*N) fast even on long posts
  const qWin = qTokens.slice(0, 64);
  const tWin = tTokens.slice(0, 180);
  const lcs = lcsLength(qWin, tWin);
  const prec = lcs / qWin.length;
  const rec = lcs / tWin.length;
  const rougeLF1 = (prec + rec) > 0 ? (2 * prec * rec) / (prec + rec) : 0;

  return {
    jaccard: round(jaccard, 4),
    rouge_l_f1: round(rougeLF1, 4),
    shared_tokens: intersection,
  };
}

function pairRowsById(rowsA, rowsB) {
  const mapA = new Map((rowsA || []).map((r) => [r.id, r]));
  const mapB = new Map((rowsB || []).map((r) => [r.id, r]));
  const ids = [...mapA.keys()];
  if (ids.length !== mapB.size || ids.some((id) => !mapB.has(id))) {
    throw new Error(`STATS_ID_SET_MISMATCH:${ids.length}:${mapB.size}`);
  }
  return ids.map((id) => ({ id, a: mapA.get(id), b: mapB.get(id) }));
}

function pairedSummary(pairs, extractor, opts) {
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

export function primaryMetricForBucket(bucket) {
  if (bucket === "out_of_corpus_and_hard_negatives" || bucket === "out_of_corpus") return "abstention";
  if (bucket === "temporal_knowledge_updates") return "temporal_accuracy";
  if (bucket === "multi_hop_synthesis") return "multi_hop_recall";
  if (bucket === "contradiction_recall") return "contradiction_recall";
  return "recall_at_5";
}

function rowPrimaryValue(row) {
  const metric = primaryMetricForBucket(row.bucket);
  if (metric === "abstention") return row.abstained ? 1 : 0;
  if (metric === "temporal_accuracy") return row.temporal_pass ? 1 : 0;
  if (metric === "multi_hop_recall") return row.multi_hop_pass ? 1 : 0;
  if (metric === "contradiction_recall") return row.contradiction_pass ? 1 : 0;
  return row.recall_hit ? 1 : 0;
}

export function comparePairedExperiments(
  rowsA,
  rowsB,
  { iterations = DEFAULT_RESAMPLE_ITERATIONS, seed = DEFAULT_STATS_SEED, maxSliceDrop = DEFAULT_MAX_SLICE_DROP } = {}
) {
  const paired = pairRowsById(rowsA, rowsB);
  const opts = { iterations, seed };

  const recallPairs = paired.filter((p) => p.a.expect_abstain !== true);
  const abstainPairs = paired.filter((p) => p.a.expect_abstain === true);
  const easyAbstainPairs = abstainPairs.filter((p) => p.a.sub_bucket === "easy_ooc");
  const hardAbstainPairs = abstainPairs.filter((p) => p.a.sub_bucket === "hard_negative");
  const temporalPairs = paired.filter((p) => p.a.bucket === "temporal_knowledge_updates");
  const multiHopPairs = paired.filter((p) => p.a.bucket === "multi_hop_synthesis");
  const contraPairs = paired.filter((p) => p.a.bucket === "contradiction_recall");

  const metrics = {
    recall_at_5: pairedSummary(recallPairs, (r) => (r.recall_hit ? 1 : 0), opts),
    mrr: pairedSummary(recallPairs, (r) => Number(r.rr || 0), opts),
    ndcg_at_5: pairedSummary(recallPairs, (r) => Number(r.ndcg5 || 0), opts),
    abstention: pairedSummary(abstainPairs, (r) => (r.abstained ? 1 : 0), opts),
    abstention_easy: pairedSummary(easyAbstainPairs, (r) => (r.abstained ? 1 : 0), opts),
    abstention_hard: pairedSummary(hardAbstainPairs, (r) => (r.abstained ? 1 : 0), opts),
    temporal_accuracy: pairedSummary(temporalPairs, (r) => (r.temporal_pass ? 1 : 0), opts),
    multi_hop_recall: pairedSummary(multiHopPairs, (r) => (r.multi_hop_pass ? 1 : 0), opts),
    contradiction_recall: pairedSummary(contraPairs, (r) => (r.contradiction_pass ? 1 : 0), opts),
    overall_pass_rate: pairedSummary(paired, (r) => (r.pass ? 1 : 0), opts),
  };

  // Per-slice summaries & non-regression gate
  const buckets = [...new Set(paired.map((p) => p.a.bucket))].sort();
  const slicesA = {};
  const slicesB = {};
  const sliceTests = {};

  for (const bucket of buckets) {
    const bp = paired.filter((p) => p.a.bucket === bucket);
    const pm = primaryMetricForBucket(bucket);
    const stat = pairedSummary(bp, rowPrimaryValue, opts);
    slicesA[bucket] = { n: bp.length, primary_metric: pm, [pm]: stat.meanA };
    slicesB[bucket] = { n: bp.length, primary_metric: pm, [pm]: stat.meanB };
    sliceTests[bucket] = {
      primary_metric: pm,
      ...stat,
      mrr: bp[0]?.a?.expect_abstain ? null : pairedSummary(bp, (r) => Number(r.rr || 0), opts),
      ndcg_at_5: bp[0]?.a?.expect_abstain ? null : pairedSummary(bp, (r) => Number(r.ndcg5 || 0), opts),
    };
  }

  const sliceGate = evaluateSliceNonRegressionGate(slicesA, slicesB, { maxDrop: maxSliceDrop });

  const latA = paired.map((p) => p.a.latency_ms).filter(Number.isFinite);
  const latB = paired.map((p) => p.b.latency_ms).filter(Number.isFinite);

  return {
    n_total: paired.length,
    iterations,
    seed,
    metrics,
    slice_tests: sliceTests,
    slice_gate: sliceGate,
    latency_ms: {
      p50_A: round(percentile(latA, 50), 2),
      p50_B: round(percentile(latB, 50), 2),
      p95_A: round(percentile(latA, 95), 2),
      p95_B: round(percentile(latB, 95), 2),
    },
  };
}
