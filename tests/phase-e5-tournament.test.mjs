import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { openVault } from "../src/vault/store.mjs";
import { sha256File } from "../evals/stats.mjs";
import { scoreQueryHits } from "../evals/ablation-series.mjs";

const RUN_E5_PATH = resolve("evals/run-e5.mjs");
const HELDOUT_PATH = resolve("evals/golden-v2-heldout.jsonl");
const EXPECTED_HELDOUT_SHA = "090c3fe93a41c791ad9ebef2f3269ae10ce6e3087a27a49d87371b19a9a99612";

async function loadRunE5() {
  try {
    return await import("../evals/run-e5.mjs");
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const mod = await loadRunE5();

function requireRunE5() {
  assert.ok(mod, "evals/run-e5.mjs must exist and import cleanly with zero side effects");
  for (const name of [
    "FROZEN_HELDOUT_SHA256",
    "DEFAULT_BUDGET_CAP_USD",
    "DEFAULT_MAX_P95_MS",
    "shouldCascadeRerank",
    "selectParetoWinner",
    "createBudgetGuard",
    "assertTelemetryUnchanged",
    "sanitizeArmParams",
    "estimateHydrogenCostUsd",
    "computeHeldoutVerdict",
    "evaluateArm",
    "runDevTournament",
    "runEvalHeldout",
    "main",
  ]) {
    assert.ok(name in mod, `evals/run-e5.mjs must export ${name}`);
  }
  return mod;
}

function makeTempFixture(t) {
  const dir = mkdtempSync(join(tmpdir(), "pi-e5-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  const src = store.upsertSource({ slug: "fixture_ml_lab", title: "ML Lab", source_kind: "channel", folder_tag: "AI" });
  const p1 = store.upsertPost({
    source_id: src.source_id, msg_id: 1, permalink: "https://t.me/fixture_ml_lab/1",
    raw_text: "Speculative decoding draft tree verification with Medusa heads in vLLM.",
  }, "fixture_ml_lab");
  const p2 = store.upsertPost({
    source_id: src.source_id, msg_id: 2, permalink: "https://t.me/fixture_ml_lab/2",
    raw_text: "KV cache FP8 quantization benchmarks for long-context inference servers.",
  }, "fixture_ml_lab");

  store.upsertInsightCard({
    card_id: "ic_target", source_id: src.source_id, post_pk: p1.post_pk,
    insight_type: "architecture", volatility: "slow", title: "Speculative Tree Verification",
    verbatim_quote: "Speculative decoding draft tree verification with Medusa heads",
    concrete_mechanism: "Parallel tree attention verifies multiple speculative branches in a single forward pass.",
    original_permalink: "https://t.me/fixture_ml_lab/1", signal_score: 90, model_used: "gemini-4-hydrogen",
  }, "fixture_ml_lab");
  store.upsertInsightCard({
    card_id: "ic_distractor", source_id: src.source_id, post_pk: p2.post_pk,
    insight_type: "benchmark", volatility: "slow", title: "FP8 KV Cache Scaling",
    verbatim_quote: "KV cache FP8 quantization benchmarks for long-context inference",
    concrete_mechanism: "FP8 KV cache halves memory bandwidth while preserving perplexity.",
    original_permalink: "https://t.me/fixture_ml_lab/2", signal_score: 85, model_used: "gemini-4-hydrogen",
  }, "fixture_ml_lab");

  // Two distinct orthogonal unit vectors so Dup@5 == 0
  store.upsertEmbedding({ entity_key: "card:ic_distractor", doc_kind: "card", doc_pk: "ic_distractor", values: [1, 0, 0, 0], content_sha256: "h1" });
  store.upsertEmbedding({ entity_key: "card:ic_target", doc_kind: "card", doc_pk: "ic_target", values: [0, 1, 0, 0], content_sha256: "h2" });

  // Queries:
  // q_hard: top1 is ic_distractor (cos=0.72 < 0.78 -> triggers cascade), ic_target is rank 2 (cos=0.69)
  // q_easy: top1 is ic_target (cos=0.95 >= 0.78, wide margin -> skips cascade)
  // q_ooc:  ungrounded compound entity -> abstains (0 hits)
  const queries = [
    {
      id: "q_hard", split: "dev", bucket: "semantic_paraphrase_crosslang",
      query: "parallel branch verification decoding", expected_card_ids: ["ic_target"],
      expected_post_pks: [], expected_sources: [], expect_abstain: false,
    },
    {
      id: "q_easy", split: "dev", bucket: "real_owner_logs",
      query: "Speculative Tree Verification Medusa", expected_card_ids: ["ic_target"],
      expected_post_pks: [], expected_sources: [], expect_abstain: false,
    },
    {
      id: "q_ooc", split: "dev", bucket: "out_of_corpus_and_hard_negatives", sub_bucket: "hard_negative",
      query: "ZetaHyper-99-QuantumChip warp compiler", expected_card_ids: [],
      expected_post_pks: [], expected_sources: [], expect_abstain: true,
    },
  ];

  // Vectors chosen so:
  // q_hard: dot(v, distractor)=0.72, dot(v, target)=0.69 (norm = 0.72^2+0.69^2 = 0.9945 -> add z=sqrt(0.0055))
  // q_easy: dot(v, target)=0.98, dot(v, distractor)=0.05
  // q_ooc:  dot with both = 0.0 (abstain)
  const vectors = {
    "parallel branch verification decoding": [0.72, 0.69, Math.sqrt(1 - 0.72 * 0.72 - 0.69 * 0.69), 0],
    "Speculative Tree Verification Medusa": [0.05, 0.98, Math.sqrt(1 - 0.05 * 0.05 - 0.98 * 0.98), 0],
    "ZetaHyper-99-QuantumChip warp compiler": [0, 0, 0, 1],
  };

  // Baseline E3 rows where q_hard puts distractor #1 and target #2 (rr=0.5), q_easy puts target #1 (rr=1), q_ooc abstains
  const baselineRows = [
    scoreQueryHits(store, queries[0], [{ entity_key: "card:ic_distractor", card_id: "ic_distractor" }, { entity_key: "card:ic_target", card_id: "ic_target" }], 5),
    scoreQueryHits(store, queries[1], [{ entity_key: "card:ic_target", card_id: "ic_target" }], 4),
    scoreQueryHits(store, queries[2], [], 3),
  ];
  store.close();

  const devPath = join(dir, "dev.jsonl");
  const heldoutPath = join(dir, "heldout.jsonl");
  const jsonl = queries.map((q) => JSON.stringify(q)).join("\n") + "\n";
  writeFileSync(devPath, jsonl, "utf8");
  writeFileSync(heldoutPath, jsonl, "utf8");
  writeFileSync(join(dir, "rows-e3-dev.json"), JSON.stringify(baselineRows), "utf8");
  writeFileSync(join(dir, "rows-e3-heldout.json"), JSON.stringify(baselineRows), "utf8");

  return { dir, dbPath, devPath, heldoutPath, heldoutSha: sha256File(heldoutPath), queries, vectors, baselineRows };
}

test("Stage E5 module exports required constants, helpers, and verified frozen Held-Out SHA256", () => {
  const e5 = requireRunE5();
  assert.equal(e5.FROZEN_HELDOUT_SHA256, EXPECTED_HELDOUT_SHA);
  assert.equal(sha256File(HELDOUT_PATH), e5.FROZEN_HELDOUT_SHA256);
  assert.equal(e5.DEFAULT_BUDGET_CAP_USD, 0.60);
  assert.equal(e5.DEFAULT_MAX_P95_MS, 3500);
});

test("shouldCascadeRerank skips empty/abstained hits and easy high-confidence queries", () => {
  const { shouldCascadeRerank } = requireRunE5();
  assert.equal(shouldCascadeRerank([]), false);
  assert.equal(shouldCascadeRerank(null), false);
  assert.equal(shouldCascadeRerank(undefined), false);
  assert.equal(shouldCascadeRerank({}), false);

  const easyHits = [
    { entity_key: "card:1", cosine: 0.86, score: 0.045 },
    { entity_key: "card:2", cosine: 0.72, score: 0.020 },
  ];
  assert.equal(shouldCascadeRerank(easyHits), false);
  assert.equal(shouldCascadeRerank(easyHits, null), false);

  // Exact boundary values: top-1 cosine === 0.78 and RRF margin === 0.015 (including IEEE 754 0.115 - 0.100)
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.78, score: 0.115 },
      { entity_key: "card:2", cosine: 0.75, score: 0.100 },
    ]),
    false,
  );

  // Single confident hit and missing score on either top-2 hit
  assert.equal(shouldCascadeRerank([{ entity_key: "card:1", cosine: 0.82, score: 0.03 }]), false);
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.85, score: 0.04 },
      { entity_key: "card:2", cosine: 0.70 },
    ]),
    false,
  );
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.85 },
      { entity_key: "card:2", cosine: 0.70, score: 0.01 },
    ]),
    false,
  );
});

test("shouldCascadeRerank triggers on low top-1 cosine, narrow RRF margin, or missing cosine", () => {
  const { shouldCascadeRerank } = requireRunE5();

  // Low cosine triggers even when RRF margin is wide
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.779, score: 0.09 },
      { entity_key: "card:2", cosine: 0.60, score: 0.01 },
    ]),
    true,
  );

  // Narrow top1-top2 RRF margin triggers even when top-1 cosine is high
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.91, score: 0.030 },
      { entity_key: "card:2", cosine: 0.88, score: 0.015001 },
    ]),
    true,
  );

  // Equal or inverted rrf_score triggers rerank
  assert.equal(
    shouldCascadeRerank([
      { entity_key: "card:1", cosine: 0.90, rrf_score: 0.025 },
      { entity_key: "card:2", cosine: 0.89, rrf_score: 0.025 },
    ]),
    true,
  );

  // FTS-only / invalid cosine lacks semantic confidence -> trigger rerank
  for (const badCos of [null, undefined, "", false, Number.NaN]) {
    assert.equal(
      shouldCascadeRerank([
        { entity_key: "card:1", cosine: badCos, score: 0.08 },
        { entity_key: "card:2", cosine: 0.65, score: 0.01 },
      ]),
      true,
    );
  }

  // Custom thresholds override defaults cleanly without mutating inputs
  const hits = [
    { entity_key: "card:1", cosine: 0.84, score: 0.05 },
    { entity_key: "card:2", cosine: 0.79, score: 0.02 },
  ];
  const snapshot = JSON.stringify(hits);
  assert.equal(shouldCascadeRerank(hits, { lowCosineThreshold: 0.85, marginThreshold: 0.01 }), true);
  assert.equal(shouldCascadeRerank(hits, { lowCosineThreshold: 0.80, marginThreshold: 0.04 }), true);
  assert.equal(shouldCascadeRerank(hits, { lowCosineThreshold: 0.80, marginThreshold: 0.02 }), false);
  assert.equal(JSON.stringify(hits), snapshot);
});

test("selectParetoWinner rejects arms failing 9/9 slice gate or latency budget and ranks BGE/Hydrogen/Vertex/Cascade", () => {
  const { selectParetoWinner } = requireRunE5();

  const arms = [
    null,
    "ignored-primitive",
    {
      arm: "E5a", label: "Control E3", isControl: true,
      sliceGatePass: true, p95Ms: 12, costPer1kUsd: 0,
      recall5: 0.88, mrr: 0.78, ndcg5: 0.81, hardNegAbstention: 0.75, dup5: 0,
    },
    {
      arm: "E5b", label: "BGE ONNX INT8 CPU",
      sliceGatePass: false, p95Ms: 900, costPer1kUsd: 0,
      recall5: 0.97, mrr: 0.95, ndcg5: 0.96, hardNegAbstention: 0.99, dup5: 0,
    },
    {
      arm: "E5c", label: "gemini-4-hydrogen",
      sliceGatePass: true, p95Ms: 3501, costPer1kUsd: 1.8,
      recall5: 0.96, mrr: 0.94, ndcg5: 0.95, hardNegAbstention: 0.98, dup5: 0,
    },
    {
      arm: "E5d", label: "Vertex Ranking API",
      sliceGatePass: true, p95Ms: 420, costPer1kUsd: 1.0,
      recall5: 0.93, mrr: 0.86, ndcg5: 0.89, hardNegAbstention: 0.88, dup5: 0,
    },
    {
      arm: "E5e", label: "Conditional Cascade",
      sliceGatePass: true, p95Ms: 260, costPer1kUsd: 0.45,
      recall5: 0.93, mrr: 0.86, ndcg5: 0.89, hardNegAbstention: 0.88, dup5: 0,
    },
  ];
  const beforeJson = JSON.stringify(arms);
  const res = selectParetoWinner(arms, { maxP95Ms: 3500 });

  assert.equal(JSON.stringify(arms), beforeJson, "selectParetoWinner must not mutate input array");
  assert.equal(res.fallbackToControl, false);
  assert.equal(res.winner.arm, "E5e");
  assert.deepEqual(res.ranked.map((a) => a.arm), ["E5e", "E5d", "E5a"]);

  const rejectedByArm = new Map(res.rejected.map((r) => [r.arm, r.reasons]));
  assert.deepEqual(rejectedByArm.get("E5b"), ["slice_gate_failed"]);
  assert.deepEqual(rejectedByArm.get("E5c"), ["latency_cap_exceeded"]);
});

test("selectParetoWinner enforces Dup@5 == 0, metric weights, exact latency bounds, and costPer1kUsd tie-break", () => {
  const { selectParetoWinner } = requireRunE5();

  // Dup@5 == 0 beats dup5 > 0, exact p95Ms === maxP95Ms passes, lower costPer1kUsd breaks p95Ms tie
  const tieArms = [
    { arm: "E5d", sliceGatePass: true, p95Ms: 1500, costPer1kUsd: 1.0, recall5: 0.92, mrr: 0.85, ndcg5: 0.88, hardNegAbstention: 0.85, dup5: 0 },
    { arm: "E5e", sliceGatePass: true, p95Ms: 1500, costPer1kUsd: 0.35, recall5: 0.92, mrr: 0.85, ndcg5: 0.88, hardNegAbstention: 0.85, dup5: 0 },
    { arm: "E5b", sliceGatePass: true, p95Ms: 400, costPer1kUsd: 0, recall5: 0.95, mrr: 0.90, ndcg5: 0.92, hardNegAbstention: 0.90, dup5: 0.05 },
  ];
  const res = selectParetoWinner(tieArms, { maxP95Ms: 1500 });
  assert.equal(res.winner.arm, "E5e");
  assert.deepEqual(res.ranked.map((a) => a.arm), ["E5e", "E5d", "E5b"]);

  // Verify individual quality metric weights: recall5 (0.35) > mrr (0.25) == ndcg5 (0.25) > hardNeg (0.15)
  const wRecVsMrr = selectParetoWinner([
    { arm: "mrr_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.90, ndcg5: 0.80, hardNegAbstention: 0.80 },
    { arm: "rec_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.90, mrr: 0.80, ndcg5: 0.80, hardNegAbstention: 0.80 },
  ]);
  assert.equal(wRecVsMrr.winner.arm, "rec_hi");

  const wMrrVsHard = selectParetoWinner([
    { arm: "hard_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.80, ndcg5: 0.80, hardNegAbstention: 0.90 },
    { arm: "mrr_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.90, ndcg5: 0.80, hardNegAbstention: 0.80 },
  ]);
  assert.equal(wMrrVsHard.winner.arm, "mrr_hi");

  const wNdcgVsHard = selectParetoWinner([
    { arm: "hard_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.80, ndcg5: 0.80, hardNegAbstention: 0.90 },
    { arm: "ndcg_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.80, ndcg5: 0.90, hardNegAbstention: 0.80 },
  ]);
  assert.equal(wNdcgVsHard.winner.arm, "ndcg_hi");

  const wHardOnly = selectParetoWinner([
    { arm: "hard_lo", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.80, ndcg5: 0.80, hardNegAbstention: 0.70 },
    { arm: "hard_hi", sliceGatePass: true, p95Ms: 100, recall5: 0.80, mrr: 0.80, ndcg5: 0.80, hardNegAbstention: 0.90 },
  ]);
  assert.equal(wHardOnly.winner.arm, "hard_hi");

  // Negative p95Ms rejected, exact p95Ms === 0 accepted, snake_case aliases & fallback names work
  const aliasRes = selectParetoWinner([
    { name: "named_bad", sliceGatePass: false, p95Ms: -1 },
    { sliceGatePass: true, p95Ms: -5 },
    { arm: "E5d", sliceGatePass: true, p95Ms: 0, recall_at_5: 0.94, mrr: 0.88, ndcg_at_5: 0.90, abstention_hard: 0.86, dup_at_5: 0 },
  ]);
  assert.equal(aliasRes.winner.arm, "E5d");
  assert.deepEqual(aliasRes.rejected, [
    { arm: "named_bad", reasons: ["slice_gate_failed", "latency_cap_exceeded"] },
    { arm: "unknown", reasons: ["latency_cap_exceeded"] },
  ]);
});

test("selectParetoWinner falls back to control when all rerankers fail or arms list is empty", () => {
  const { selectParetoWinner } = requireRunE5();

  // Control identified purely by arm === "E5a" (without isControl flag)
  const controlOnly = selectParetoWinner([
    { arm: "E5a", sliceGatePass: true, p95Ms: 10, recall5: 0.88, mrr: 0.78, ndcg5: 0.81, hardNegAbstention: 0.75 },
    { arm: "E5b", sliceGatePass: false, p95Ms: 800, recall5: 0.95 },
    { arm: "E5c", sliceGatePass: true, p95Ms: 4200, recall5: 0.96 },
    { arm: "E5d", sliceGatePass: true, p95Ms: Number.NaN, recall5: 0.94 },
  ]);
  assert.equal(controlOnly.winner.arm, "E5a");
  assert.equal(controlOnly.fallbackToControl, true);
  assert.equal(controlOnly.rejected.length, 3);

  const emptyRes = selectParetoWinner([], null);
  assert.equal(emptyRes.winner, null);
  assert.equal(emptyRes.fallbackToControl, true);
  assert.deepEqual(emptyRes.ranked, []);

  const nonArrayRes = selectParetoWinner(null);
  assert.equal(nonArrayRes.winner, null);
  assert.equal(nonArrayRes.fallbackToControl, true);
});

test("createBudgetGuard accumulates via recordCost and recordUsage and fails closed before exceeding hardCapUsd", () => {
  const { createBudgetGuard } = requireRunE5();

  const defGuard = createBudgetGuard();
  assert.equal(defGuard.hardCapUsd, 0.60);
  defGuard.checkBefore(); // default estUsd=0 passes

  const guard = createBudgetGuard(0.60);
  assert.equal(guard.spentUsd, 0);
  assert.equal(guard.remainingUsd, 0.60);

  assert.equal(guard.recordCost(0.15), 0.15);
  assert.equal(guard.recordUsage({ model: "gemini-4-hydrogen", costUsd: 0.25 }), 0.40);
  assert.equal(guard.recordCost(0.20), 0.60); // Exact cap 0.60 is allowed
  assert.equal(guard.spentUsd, 0.60);
  assert.equal(guard.remainingUsd, 0);
  assert.equal(guard.calls, 3);

  // Exceeding cap via recordCost / recordUsage throws fail-closed without mutating state
  assert.throws(() => guard.recordCost(0.0001), /budget_cap_exceeded/);
  assert.equal(guard.spentUsd, 0.60);
  assert.equal(guard.calls, 3);
  assert.throws(() => guard.recordUsage({ costUsd: 0.01 }), /budget_cap_exceeded/);
  assert.equal(guard.spentUsd, 0.60);

  // checkBefore throws fail-closed before an API call would breach cap
  const g2 = createBudgetGuard(0.10);
  g2.recordCost(0.08);
  g2.checkBefore(0.02); // exact cap passes
  assert.throws(() => g2.checkBefore(0.03), /budget_cap_exceeded/);
  assert.equal(g2.recordCost(0), 0.08);
  assert.deepEqual(g2.snapshot(), { hardCapUsd: 0.10, spentUsd: 0.08, remainingUsd: 0.02, calls: 2 });

  // Fail closed on invalid caps and malformed amounts
  for (const badCap of [0, -1, Number.NaN, Infinity, "", false]) {
    assert.throws(() => createBudgetGuard(badCap), /INVALID_BUDGET_CAP/);
  }
  for (const badAmt of [-0.01, Number.NaN, Infinity, "", false, null, undefined]) {
    assert.throws(() => g2.recordCost(badAmt), /INVALID_BUDGET_AMOUNT/);
  }
  assert.throws(() => g2.recordUsage(null), /INVALID_BUDGET_USAGE/);
  assert.throws(() => g2.recordUsage("bad"), /INVALID_BUDGET_USAGE/);
  assert.throws(() => g2.recordUsage({}), /INVALID_BUDGET_AMOUNT/);
  assert.throws(() => g2.recordUsage({ costUsd: "" }), /INVALID_BUDGET_AMOUNT/);
});

test("assertTelemetryUnchanged passes on identical snapshots and throws on any use_count or last_used_at drift", () => {
  const { assertTelemetryUnchanged } = requireRunE5();

  const before = [
    { card_id: "ic_1", use_count: 0, last_used_at: null },
    { card_id: "ic_2", use_count: 5, last_used_at: "2026-12-08T10:00:00Z" },
  ];
  const identicalReordered = [
    { card_id: "ic_2", use_count: 5, last_used_at: "2026-12-08T10:00:00Z" },
    { card_id: "ic_1", use_count: undefined, last_used_at: undefined },
  ];
  assert.deepEqual(assertTelemetryUnchanged(before, identicalReordered), { unchanged: true, checkedRows: 2 });
  assert.deepEqual(assertTelemetryUnchanged(identicalReordered, before), { unchanged: true, checkedRows: 2 });
  assert.deepEqual(assertTelemetryUnchanged([], []), { unchanged: true, checkedRows: 0 });

  // Drift in use_count
  assert.throws(
    () => assertTelemetryUnchanged(before, [
      { card_id: "ic_1", use_count: 1, last_used_at: null },
      { card_id: "ic_2", use_count: 5, last_used_at: "2026-12-08T10:00:00Z" },
    ]),
    /TELEMETRY_DRIFT/,
  );

  // Drift in last_used_at (null -> ts, ts -> ts2, ts -> null)
  assert.throws(
    () => assertTelemetryUnchanged(before, [
      { card_id: "ic_1", use_count: 0, last_used_at: "2026-12-09T12:00:00Z" },
      { card_id: "ic_2", use_count: 5, last_used_at: "2026-12-08T10:00:00Z" },
    ]),
    /TELEMETRY_DRIFT/,
  );
  assert.throws(
    () => assertTelemetryUnchanged(before, [
      { card_id: "ic_1", use_count: 0, last_used_at: null },
      { card_id: "ic_2", use_count: 5, last_used_at: "2026-12-09T12:00:00Z" },
    ]),
    /TELEMETRY_DRIFT/,
  );
  assert.throws(
    () => assertTelemetryUnchanged(before, [
      { card_id: "ic_1", use_count: 0, last_used_at: null },
      { card_id: "ic_2", use_count: 5, last_used_at: null },
    ]),
    /TELEMETRY_DRIFT/,
  );

  // Row count, duplicate card_id (in before or after), or card_id mismatch
  assert.throws(() => assertTelemetryUnchanged(before, [before[0]]), /TELEMETRY_DRIFT/);
  assert.throws(() => assertTelemetryUnchanged(before, [before[0], before[0]]), /TELEMETRY_DRIFT/);
  assert.throws(() => assertTelemetryUnchanged([before[0], before[0]], before), /TELEMETRY_DRIFT/);
  assert.throws(
    () => assertTelemetryUnchanged(before, [
      { card_id: "ic_1", use_count: 0, last_used_at: null },
      { card_id: "ic_999", use_count: 5, last_used_at: "2026-12-08T10:00:00Z" },
    ]),
    /TELEMETRY_DRIFT/,
  );

  // Invalid inputs fail closed
  assert.throws(() => assertTelemetryUnchanged(null, before), /TELEMETRY_INVALID_INPUT/);
  assert.throws(() => assertTelemetryUnchanged(before, undefined), /TELEMETRY_INVALID_INPUT/);
});

test("computeHeldoutVerdict promotes only when candidate passes gate, latency cap, and beats control", () => {
  const { computeHeldoutVerdict } = requireRunE5();
  const ctrl = { arm: "E5a", isControl: true, sliceGatePass: true, p95Ms: 10, recall5: 0.88, mrr: 0.80, ndcg5: 0.82, hardNegAbstention: 0.75, dup5: 0, costPer1kUsd: 0 };
  const winner = { arm: "vertex", sliceGatePass: true, p95Ms: 320, recall5: 0.93, mrr: 0.88, ndcg5: 0.90, hardNegAbstention: 0.85, dup5: 0, costPer1kUsd: 1.0 };

  assert.equal(computeHeldoutVerdict(ctrl, winner, "vertex").verdict, "PROMOTED");
  assert.equal(computeHeldoutVerdict(ctrl, { ...winner, sliceGatePass: false }, "vertex").verdict, "REJECTED");
  assert.equal(computeHeldoutVerdict(ctrl, { ...winner, p95Ms: 3600 }, "vertex").verdict, "REJECTED");
  assert.equal(computeHeldoutVerdict(ctrl, { ...winner, recall5: 0.80, mrr: 0.70, ndcg5: 0.72, hardNegAbstention: 0.70 }, "vertex").verdict, "REJECTED");
  assert.equal(computeHeldoutVerdict({ ...ctrl, sliceGatePass: false }, { ...winner, sliceGatePass: false }, "vertex").verdict, "REJECTED");
});

test("evaluateArm handles cascade gating, backend dispatch, checkpoint caches, budget guard, and invalid backends offline", async (t) => {
  const { evaluateArm, createBudgetGuard } = requireRunE5();
  const fx = makeTempFixture(t);
  const store = openVault(fx.dbPath, { readOnly: true });
  t.after(() => store.close());

  const pools = [
    {
      q: fx.queries[0], elapsedMs: 5,
      hits: [
        { entity_key: "card:ic_distractor", card_id: "ic_distractor", cosine: 0.72, score: 0.03 },
        { entity_key: "card:ic_target", card_id: "ic_target", cosine: 0.69, score: 0.025 },
      ],
    },
    {
      q: fx.queries[1], elapsedMs: 4,
      hits: [
        { entity_key: "card:ic_target", card_id: "ic_target", cosine: 0.95, score: 0.06 },
        { entity_key: "card:ic_distractor", card_id: "ic_distractor", cosine: 0.20, score: 0.01 },
      ],
    },
    { q: fx.queries[2], elapsedMs: 3, hits: [] },
  ];

  // Invalid cascade backend fails closed
  await assert.rejects(
    () => evaluateArm(store, pools, "cascade", { params: { backend: "invalid" }, budget: createBudgetGuard(), rerankers: {} }),
    /INVALID_CASCADE_BACKEND/,
  );

  // Budget cap checked before hydrogen & vertex calls
  const tinyBudget = createBudgetGuard(0.0005);
  await assert.rejects(
    () => evaluateArm(store, pools, "vertex", { budget: tinyBudget, rerankers: { vertex: async () => { throw new Error("should_not_call"); } } }),
    /budget_cap_exceeded/,
  );
  const hydBudget = createBudgetGuard(0.004);
  await assert.rejects(
    () => evaluateArm(store, pools, "hydrogen", { budget: hydBudget, rerankers: { hydrogen: async () => { throw new Error("should_not_call"); } } }),
    /budget_cap_exceeded/,
  );

  // Cascade with bge backend skips q_easy and q_ooc, reranks only q_hard, and uses checkpoint cache on replay
  let bgeCalls = 0;
  let capturedBgeOpts = null;
  const cachePath = join(fx.dir, "cascade-bge.json");
  const cache = {};
  const mockRerankers = {
    bge: async (_q, hits, _client, opts) => {
      bgeCalls += 1;
      capturedBgeOpts = opts;
      return { hits: [...hits].reverse(), elapsedMs: 12 };
    },
  };
  const r1 = await evaluateArm(store, pools, "cascade", {
    bgeClient: { close: async () => {} },
    budget: createBudgetGuard(),
    params: { backend: "bge", blendAlpha: 0.9 },
    rerankers: mockRerankers,
    cache,
    cachePath,
  });
  assert.equal(bgeCalls, 1);
  assert.equal(capturedBgeOpts.top, 5);
  assert.equal(capturedBgeOpts.blendAlpha, 0.9);
  assert.equal(r1.rerankedCount, 1);
  assert.equal(r1.totalCostUsd, 0);
  assert.equal(r1.rows[0].rr, 1);
  assert.equal(r1.rows[0].latency_ms, 17); // baseMs(5) + elapsedMs(12)
  assert.equal(r1.rows[1].rr, 1);
  assert.equal(r1.rows[1].latency_ms, 4); // skipped rerank -> baseMs(4)
  assert.equal(r1.rows[2].abstained, true);
  assert.ok(existsSync(cachePath));

  // Replay hits cache -> 0 new bge calls
  const r2 = await evaluateArm(store, pools, "cascade", {
    bgeClient: { close: async () => {} },
    budget: createBudgetGuard(),
    params: { backend: "bge" },
    rerankers: mockRerankers,
    cache,
    cachePath,
  });
  assert.equal(bgeCalls, 1);
  assert.equal(r2.rerankedCount, 1);

  // Omitted elapsedMs / costUsd fall back cleanly to 0
  const rZero = await evaluateArm(store, [pools[0]], "bge", {
    bgeClient: { close: async () => {} },
    budget: createBudgetGuard(),
    rerankers: { bge: async (_q, hits) => ({ hits }) },
  });
  assert.equal(rZero.totalCostUsd, 0);
  assert.equal(rZero.rows[0].latency_ms, 5);
});

test("main dev-tournament and eval-heldout execute end-to-end offline with read-only vault, caches, SHA gate, and verdicts", async (t) => {
  const { main } = requireRunE5();
  const fx = makeTempFixture(t);

  const counts = { bge: 0, hydrogen: 0, vertex: 0, closed: 0 };
  const captured = { hydrogenOpts: null, vertexOpts: null };
  const logs = [];
  const promoteTarget = (hits) => [...hits].sort((a, b) => (a.card_id === "ic_target" ? -1 : b.card_id === "ic_target" ? 1 : 0));

  const deps = {
    dbPath: fx.dbPath,
    devPath: fx.devPath,
    heldoutPath: fx.heldoutPath,
    stateDir: fx.dir,
    expectedHeldoutSha: fx.heldoutSha,
    loadVectors: () => fx.vectors,
    createBgeClient: () => ({ close: async () => { counts.closed += 1; } }),
    rerankers: {
      // Make E5b drop q_hard so dev-tournament exercises BOTH FAIL and PASS rows in Pareto table
      bge: async (_q, hits) => { counts.bge += 1; return { hits: [], elapsedMs: 25 }; },
      hydrogen: async (_q, hits, opts) => {
        counts.hydrogen += 1;
        captured.hydrogenOpts = opts;
        opts.budgetTracker.recordUsage({ costUsd: 0.002 });
        return { hits: promoteTarget(hits), elapsedMs: 40, costUsd: 0.002 };
      },
      vertex: async (_q, hits, opts) => {
        counts.vertex += 1;
        captured.vertexOpts = opts;
        opts.budgetTracker.recordCost(0.001);
        return { hits: promoteTarget(hits), elapsedMs: 15, costUsd: 0.001 };
      },
    },
    log: (msg) => logs.push(msg),
  };

  // 1. dev-tournament runs all 5 arms, checkpoints caches, writes ablation-e5-dev.json, and prints Pareto table
  const devReport = await main(["dev-tournament"], deps);
  assert.equal(devReport.stage, "E5-dev");
  assert.equal(devReport.split, "dev");
  assert.equal(devReport.n_queries, 3);
  assert.equal(devReport.telemetry_isolated, true);
  assert.deepEqual(devReport.arms.map((a) => a.arm), ["E5a", "E5b", "E5c", "E5d", "E5e"]);
  assert.equal(counts.bge, 2);
  assert.equal(counts.hydrogen, 2);
  assert.equal(counts.vertex, 2); // E5e reuses E5d cache -> 0 extra vertex calls
  assert.equal(counts.closed, 1);
  assert.equal(captured.hydrogenOpts.top, 5);
  assert.equal(captured.vertexOpts.top, 5);
  assert.equal(captured.vertexOpts.model, "semantic-ranker-default-004");

  const armById = Object.fromEntries(devReport.arms.map((a) => [a.arm, a]));
  assert.equal(armById.E5b.sliceGatePass, false);
  assert.equal(armById.E5c.costUsd, 0.004);
  assert.equal(armById.E5c.costPer1kUsd, 1.3333);
  assert.equal(armById.E5d.costUsd, 0.002);
  assert.equal(armById.E5d.costPer1kUsd, 0.6667);
  assert.equal(armById.E5e.rerankedCount, 1); // Only q_hard triggered cascade!
  assert.equal(armById.E5e.costUsd, 0.001);
  assert.equal(armById.E5e.costPer1kUsd, 0.3333);
  assert.equal(devReport.selection.winner.arm, "E5e");

  assert.ok(existsSync(join(fx.dir, "e5b-dev-scores.json")));
  assert.ok(existsSync(join(fx.dir, "e5c-dev-cache.json")));
  assert.ok(existsSync(join(fx.dir, "e5d-vertex-dev-cache.json")));
  assert.ok(existsSync(join(fx.dir, "ablation-e5-dev.json")));
  assert.match(logs[0], /Arm\s+\|/);
  assert.match(logs[0], /FAIL/);
  assert.match(logs[0], /PASS/);
  assert.match(logs[0], /E5e\*/);

  // Second dev-tournament run replays caches with 0 additional API calls
  await main(["dev-tournament"], deps);
  assert.equal(counts.bge, 2);
  assert.equal(counts.hydrogen, 2);
  assert.equal(counts.vertex, 2);

  // 2. eval-heldout fails closed on SHA256 mismatch and malformed paramsJson ("null")
  await assert.rejects(
    () => main(["eval-heldout", "vertex", "{}"], { ...deps, expectedHeldoutSha: "0".repeat(64) }),
    /HELDOUT_SHA256_MISMATCH/,
  );
  await assert.rejects(() => main(["eval-heldout", "vertex", "null"], deps), /INVALID_E5_PARAMS_JSON/);

  // 3. eval-heldout PROMOTED with omitted paramsJson AND with empty string ""
  const hoPromoted = await main(["eval-heldout", "vertex"], deps);
  assert.equal(hoPromoted.verdict, "PROMOTED");
  assert.equal(hoPromoted.heldout_sha256, fx.heldoutSha);
  assert.equal(hoPromoted.telemetry_isolated, true);
  assert.equal(counts.vertex, 4); // Held-out never reads Dev cache
  const savedLatest = JSON.parse(readFileSync(join(fx.dir, "ablation-e5-latest.json"), "utf8"));
  assert.equal(savedLatest.verdict, "PROMOTED");

  const hoEmptyParams = await main(["eval-heldout", "vertex", ""], deps);
  assert.equal(hoEmptyParams.verdict, "PROMOTED");

  // 4. eval-heldout REJECTED when candidate degrades metrics (returns empty hits)
  const hoRejected = await main(["eval-heldout", "bge", '{"candidateLimit":10}'], {
    ...deps,
    rerankers: { ...deps.rerankers, bge: async () => ({ hits: [], elapsedMs: 5 }) },
  });
  assert.equal(hoRejected.verdict, "REJECTED");
  assert.equal(hoRejected.params.candidateLimit, 10);

  // 5. Invalid mode fails closed with exact error message
  await assert.rejects(() => main(["bad-mode"], deps), /INVALID_E5_MODE.*got bad-mode/);
  await assert.rejects(() => main([], deps), /INVALID_E5_MODE.*got \(none\)/);
});

test("CLI subprocess entry fails closed on invalid arm, invalid paramsJson, or unknown mode without DB/network access", () => {
  requireRunE5();

  const runCliFail = (args, pattern) => {
    assert.throws(
      () => execFileSync(process.execPath, [RUN_E5_PATH, ...args], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }),
      (err) => {
        assert.notEqual(err.status, 0);
        assert.match(String(err.stderr || err.message), pattern);
        return true;
      },
    );
  };

  runCliFail(["eval-heldout", "bogus-arm", "{}"], /INVALID_E5_ARM/);
  runCliFail(["eval-heldout", "vertex", "{not-json"], /INVALID_E5_PARAMS_JSON/);
  runCliFail(["eval-heldout", "vertex", "[]"], /INVALID_E5_PARAMS_JSON/);
  runCliFail(["eval-heldout", "vertex", '{"budgetTracker":null}'], /INVALID_E5_PARAM/);
  runCliFail(["eval-heldout", "hydrogen", '{"budgetTracker":null}'], /INVALID_E5_PARAM/);
  runCliFail(["eval-heldout", "vertex", '{"model":"other-ranker"}'], /INVALID_E5_PARAM/);
  runCliFail(["eval-heldout", "cascade", '{"backend":"vertex","budgetTracker":null}'], /INVALID_E5_PARAM/);
  runCliFail(["eval-heldout", "vertex", '{"adcPath":"/etc/passwd"}'], /INVALID_E5_PARAM/);
  runCliFail(["eval-heldout", "hydrogen", '{"apiKey":"bypass"}'], /INVALID_E5_PARAM/);
  runCliFail(["unknown-mode"], /INVALID_E5_MODE/);
});

test("sanitizeArmParams and evaluateArm block safety-critical overrides, keep pinned model/budgetTracker, and record unrecorded paid calls", async (t) => {
  const { sanitizeArmParams, evaluateArm, createBudgetGuard } = requireRunE5();
  const fx = makeTempFixture(t);
  const store = openVault(fx.dbPath, { readOnly: true });
  t.after(() => store.close());

  // Safety-critical & malformed parameters fail closed
  for (const [arm, badParams, pattern] of [
    ["vertex", { budgetTracker: null }, /INVALID_E5_PARAM/],
    ["hydrogen", { budgetTracker: {} }, /INVALID_E5_PARAM/],
    ["vertex", { model: "semantic-ranker-other" }, /INVALID_E5_PARAM/],
    ["vertex", { top: 20 }, /INVALID_E5_PARAM/],
    ["vertex", { projectId: "evil-proj" }, /INVALID_E5_PARAM/],
    ["vertex", { accessToken: "tok" }, /INVALID_E5_PARAM/],
    ["vertex", { fetchImpl: "x" }, /INVALID_E5_PARAM/],
    ["hydrogen", { apiKey: "k" }, /INVALID_E5_PARAM/],
    ["hydrogen", { candidateLimit: 0 }, /INVALID_E5_PARAM/],
    ["hydrogen", { candidateLimit: -5 }, /INVALID_E5_PARAM/],
    ["hydrogen", { candidateLimit: "100" }, /INVALID_E5_PARAM/],
    ["hydrogen", { maxSnippetChars: -1 }, /INVALID_E5_PARAM/],
    ["hydrogen", { allowAbstain: "true" }, /INVALID_E5_PARAM/],
    ["cascade", { backend: null }, /INVALID_CASCADE_BACKEND/],
    ["vertex", null, /INVALID_E5_PARAMS_JSON/],
  ]) {
    assert.throws(() => sanitizeArmParams(arm, badParams), pattern);
  }

  // Cascade passes only allowlisted backend params + pinned top/model/budgetTracker (never cascade-only keys)
  const pools = [
    {
      q: fx.queries[0], elapsedMs: 5,
      hits: [
        { entity_key: "card:ic_distractor", card_id: "ic_distractor", cosine: 0.72, score: 0.03 },
        { entity_key: "card:ic_target", card_id: "ic_target", cosine: 0.69, score: 0.025 },
      ],
    },
  ];
  let receivedOpts = null;
  const budget = createBudgetGuard(0.60);
  await evaluateArm(store, pools, "cascade", {
    budget,
    params: { backend: "vertex", lowCosineThreshold: 0.80, marginThreshold: 0.02, candidateLimit: 40, blendAlpha: 0.9 },
    rerankers: {
      vertex: async (_q, hits, opts) => {
        receivedOpts = opts;
        // Deliberately omit opts.budgetTracker.recordCost to verify fallback recording
        return { hits, elapsedMs: 10, costUsd: 0.001 };
      },
    },
  });
  assert.equal(receivedOpts.top, 5);
  assert.equal(receivedOpts.model, "semantic-ranker-default-004");
  assert.equal(receivedOpts.budgetTracker, budget);
  assert.equal(receivedOpts.candidateLimit, 40);
  assert.equal(receivedOpts.blendAlpha, 0.9);
  assert.equal("backend" in receivedOpts, false);
  assert.equal("lowCosineThreshold" in receivedOpts, false);
  assert.equal("marginThreshold" in receivedOpts, false);
  assert.equal(budget.spentUsd, 0.001);
  assert.equal(budget.calls, 1);

  // Direct evaluateArm rejects budgetTracker override before calling reranker
  await assert.rejects(
    () => evaluateArm(store, pools, "vertex", {
      budget: createBudgetGuard(0.60),
      params: { budgetTracker: null },
      rerankers: { vertex: async () => { throw new Error("should_not_call"); } },
    }),
    /INVALID_E5_PARAM/,
  );

  // Fallback recording charges estUsd when paid reranker omits both budgetTracker call and costUsd
  const fallbackBudget = createBudgetGuard(0.60);
  const fallbackRes = await evaluateArm(store, pools, "vertex", {
    budget: fallbackBudget,
    rerankers: { vertex: async (_q, hits) => ({ hits, elapsedMs: 8 }) },
  });
  assert.equal(fallbackBudget.spentUsd, 0.001);
  assert.equal(fallbackRes.totalCostUsd, 0.001);
});

test("estimateHydrogenCostUsd scales conservatively with candidateLimit, maxSnippetChars, and UTF-8 bytes and blocks budget overrun", async (t) => {
  const { estimateHydrogenCostUsd, evaluateArm, createBudgetGuard } = requireRunE5();
  const fx = makeTempFixture(t);
  const store = openVault(fx.dbPath, { readOnly: true });
  t.after(() => store.close());

  const defaultEst = estimateHydrogenCostUsd("short query", [{ title: "T", verbatim_quote: "abc" }], {});
  const largeEst = estimateHydrogenCostUsd("short query", [{ title: "T", verbatim_quote: "abc" }], { candidateLimit: 100, maxSnippetChars: 1000 });
  const cyrillicHits = Array.from({ length: 100 }, (_, i) => ({
    title: `Карточка ${i}`,
    concrete_mechanism: "Я".repeat(1000),
  }));
  const cyrillicEst = estimateHydrogenCostUsd("запрос", cyrillicHits, { candidateLimit: 100, maxSnippetChars: 1000 });

  assert.ok(defaultEst > 0.005, `default estimate (${defaultEst}) must cover prompt + output + thinking`);
  assert.ok(largeEst > 0.05, `large config estimate (${largeEst}) must scale well above fixed $0.005`);
  assert.ok(cyrillicEst > largeEst, `multibyte UTF-8 estimate (${cyrillicEst}) must bound Cyrillic input tokens`);

  const pools = [
    {
      q: fx.queries[0], elapsedMs: 5,
      hits: [
        { entity_key: "card:ic_distractor", card_id: "ic_distractor", cosine: 0.72, score: 0.03 },
        { entity_key: "card:ic_target", card_id: "ic_target", cosine: 0.69, score: 0.025 },
      ],
    },
  ];

  // With $0.02 remaining, a fixed $0.005 preflight would have allowed the call; dynamic preflight fails closed
  const tightBudget = createBudgetGuard(0.60);
  tightBudget.recordCost(0.58);
  await assert.rejects(
    () => evaluateArm(store, pools, "hydrogen", {
      budget: tightBudget,
      params: { candidateLimit: 100, maxSnippetChars: 1000 },
      rerankers: { hydrogen: async () => { throw new Error("should_not_call"); } },
    }),
    /budget_cap_exceeded/,
  );

  // With ample budget, legitimate large tuning succeeds and receives pinned budgetTracker + top=5
  const okBudget = createBudgetGuard(0.60);
  let capturedHyd = null;
  await evaluateArm(store, pools, "hydrogen", {
    budget: okBudget,
    params: { candidateLimit: 100, maxSnippetChars: 1000 },
    rerankers: {
      hydrogen: async (_q, hits, opts) => {
        capturedHyd = opts;
        opts.budgetTracker.recordUsage({ costUsd: 0.02 });
        return { hits, elapsedMs: 30, costUsd: 0.02 };
      },
    },
  });
  assert.equal(capturedHyd.candidateLimit, 100);
  assert.equal(capturedHyd.maxSnippetChars, 1000);
  assert.equal(capturedHyd.top, 5);
  assert.equal(capturedHyd.budgetTracker, okBudget);
  assert.equal(okBudget.spentUsd, 0.02);
});
