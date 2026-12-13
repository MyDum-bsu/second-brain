import test from "node:test";
import assert from "node:assert/strict";
import {
  pairedPermutationTest,
  pairedBootstrapCI,
  evaluateSliceNonRegressionGate,
  computeLexicalOverlap,
  comparePairedExperiments,
} from "../evals/stats.mjs";

test("pairedPermutationTest detects strong lift with deterministic seed and p < 0.05", () => {
  const a = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0];
  const b = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0];
  const r1 = pairedPermutationTest(a, b, { iterations: 10_000, seed: 20261208 });
  const r2 = pairedPermutationTest(a, b, { iterations: 10_000, seed: 20261208 });
  assert.deepEqual(r1, r2, "must be deterministic for identical seed");
  assert.equal(r1.n, 16);
  assert.equal(r1.nonZeroDiffs, 10);
  assert.ok(r1.delta > 0.6);
  assert.ok(r1.pValue < 0.005, `expected p < 0.005, got ${r1.pValue}`);
  assert.equal(r1.significant05, true);
});

test("pairedPermutationTest returns p = 1 for identical scores and non-significant for tiny noise", () => {
  const same = [0.5, 1, 0, 0.25, 1];
  const resSame = pairedPermutationTest(same, same, { iterations: 2000, seed: 42 });
  assert.equal(resSame.delta, 0);
  assert.equal(resSame.pValue, 1);
  assert.equal(resSame.significant05, false);

  const a = [1, 0, 1, 0, 1, 0, 1, 0];
  const b = [1, 1, 0, 0, 1, 0, 1, 0];
  const resTie = pairedPermutationTest(a, b, { iterations: 5000, seed: 42 });
  assert.equal(resTie.delta, 0);
  assert.equal(resTie.significant05, false);
});

test("pairedBootstrapCI brackets true positive delta and excludes zero on consistent lift", () => {
  const a = Array.from({ length: 24 }, (_, i) => (i % 4 === 0 ? 1 : 0));
  const b = Array.from({ length: 24 }, (_, i) => (i % 4 === 0 || i % 2 === 1 ? 1 : 0));
  const ci = pairedBootstrapCI(a, b, { iterations: 10_000, alpha: 0.05, seed: 20261208 });
  assert.equal(ci.n, 24);
  assert.ok(ci.ciLow > 0, `expected positive lower bound, got ${ci.ciLow}`);
  assert.ok(ci.ciLow <= ci.delta && ci.delta <= ci.ciHigh);
});

test("evaluateSliceNonRegressionGate fails when ANY slice drops > 3.0pp even if average grows", () => {
  const slicesA = {
    real_owner_logs: { n: 12, primary_metric: "recall_at_5", recall_at_5: 0.90 },
    out_of_corpus_and_hard_negatives: { n: 12, primary_metric: "abstention", abstention: 0.00 },
  };
  const slicesB = {
    real_owner_logs: { n: 12, primary_metric: "recall_at_5", recall_at_5: 0.85 }, // -5.0pp -> FAIL!
    out_of_corpus_and_hard_negatives: { n: 12, primary_metric: "abstention", abstention: 0.90 }, // +90pp
  };
  const gate = evaluateSliceNonRegressionGate(slicesA, slicesB, { maxDrop: 0.03 });
  assert.equal(gate.passed, false);
  assert.equal(gate.status, "FAIL");
  assert.equal(gate.violations.length, 1);
  assert.equal(gate.violations[0].bucket, "real_owner_logs");
  assert.equal(gate.violations[0].delta, -0.05);

  const slicesBPass = {
    real_owner_logs: { n: 12, primary_metric: "recall_at_5", recall_at_5: 0.88 }, // -2.0pp <= 3.0pp -> PASS
    out_of_corpus_and_hard_negatives: { n: 12, primary_metric: "abstention", abstention: 0.90 },
  };
  const passGate = evaluateSliceNonRegressionGate(slicesA, slicesBPass, { maxDrop: 0.03 });
  assert.equal(passGate.passed, true);
  assert.equal(passGate.status, "PASS");
  assert.equal(passGate.violations.length, 0);
});

test("computeLexicalOverlap flags copied lexical queries and passes cross-lingual paraphrases", () => {
  const leaky = computeLexicalOverlap(
    "Online softmax rescales prior accumulators without rescanning",
    "Online softmax rescales prior accumulators without rescanning in tiled attention kernels"
  );
  assert.ok(leaky.jaccard >= 0.5 && leaky.rouge_l_f1 >= 0.6);

  const clean = computeLexicalOverlap(
    "как избежать повторного прохода по памяти при вычислении нормализации внимания по тайлам на GPU",
    "Online softmax rescales prior accumulators without rescanning in tiled FlashAttention kernels"
  );
  assert.ok(clean.jaccard <= 0.15 && clean.rouge_l_f1 <= 0.15);
});

test("comparePairedExperiments produces complete paired stats and slice gate", () => {
  const mkRow = (id, bucket, overrides = {}) => ({
    id,
    bucket,
    expect_abstain: bucket === "out_of_corpus_and_hard_negatives",
    sub_bucket: bucket === "out_of_corpus_and_hard_negatives" ? "easy_ooc" : null,
    recall_hit: true,
    rr: 1,
    ndcg5: 1,
    abstained: false,
    temporal_pass: true,
    multi_hop_pass: true,
    contradiction_pass: true,
    pass: true,
    latency_ms: 100,
    ...overrides,
  });
  const rowsA = [
    mkRow("r1", "real_owner_logs"),
    mkRow("r2", "real_owner_logs"),
    mkRow("o1", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
    mkRow("o2", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
    mkRow("o3", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
    mkRow("o4", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
    mkRow("o5", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
    mkRow("o6", "out_of_corpus_and_hard_negatives", { abstained: false, pass: false }),
  ];
  const rowsB = [
    mkRow("r1", "real_owner_logs"),
    mkRow("r2", "real_owner_logs"),
    mkRow("o1", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
    mkRow("o2", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
    mkRow("o3", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
    mkRow("o4", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
    mkRow("o5", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
    mkRow("o6", "out_of_corpus_and_hard_negatives", { abstained: true, pass: true }),
  ];
  const cmp = comparePairedExperiments(rowsA, rowsB, { iterations: 5000, seed: 20261208 });
  assert.equal(cmp.metrics.abstention.meanA, 0);
  assert.equal(cmp.metrics.abstention.meanB, 1);
  assert.ok(cmp.metrics.abstention.pValue < 0.05);
  assert.equal(cmp.slice_gate.passed, true);
});
