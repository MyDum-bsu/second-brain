import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { openVault } from "../src/vault/store.mjs";
import {
  checkVerbatimGrounding,
  normalizeForQuoteMatch,
  runHygieneAudit,
} from "../evals/hygiene.mjs";
import {
  ALLOWED_EMBED_MODEL,
  ALLOWED_LLM_MODEL,
  DEFAULT_V2_QUERIES,
  DOWNSTREAM_EVAL_QUESTIONS,
  assertAllowedEvalModel,
  computeDupAtK,
  computeGeminiUsageCostUsd,
  computeNdcgAt5,
  createEvalBudgetTracker,
  extractCitedRefs,
  loadV2Queries,
  seededShuffle,
  snapshotTelemetry,
  verifyTelemetryUnchanged,
} from "../evals/memory-v2.mjs";

test("golden-queries-v2.jsonl contains exact 80 queries across all 7 required buckets", () => {
  const rows = loadV2Queries(DEFAULT_V2_QUERIES);
  assert.equal(rows.length, 80);
  const counts = {};
  for (const r of rows) counts[r.bucket] = (counts[r.bucket] || 0) + 1;
  assert.deepEqual(counts, {
    real_owner_logs: 12,
    semantic_paraphrase_crosslang: 12,
    shad_video_timecodes: 14,
    shad_open_repos: 12,
    yandex_handbooks: 10,
    contradiction_recall: 8,
    out_of_corpus_and_hard_negatives: 12,
  });
  const ooc = rows.filter((r) => r.bucket === "out_of_corpus_and_hard_negatives");
  assert.equal(ooc.filter((r) => r.ooc_difficulty === "easy").length, 5);
  assert.equal(ooc.filter((r) => r.ooc_difficulty === "hard").length, 7);
  assert.equal(DOWNSTREAM_EVAL_QUESTIONS.length, 20);
  assert.equal(DOWNSTREAM_EVAL_QUESTIONS.filter((q) => q.requires_private_memory).length, 5);
});

test("assertAllowedEvalModel enforces strict gemini-4-neon + gemini-embedding-2 hierarchy", () => {
  assert.doesNotThrow(() => assertAllowedEvalModel(ALLOWED_LLM_MODEL, "llm"));
  assert.doesNotThrow(() => assertAllowedEvalModel(ALLOWED_EMBED_MODEL, "embed"));
  assert.throws(() => assertAllowedEvalModel("gemini-2.5-flash", "llm"), /FORBIDDEN_EVAL_LLM_MODEL/);
  assert.throws(() => assertAllowedEvalModel("gemini-3.0-flash", "llm"), /FORBIDDEN_EVAL_LLM_MODEL/);
  assert.throws(() => assertAllowedEvalModel("gpt-6.2-sol", "llm"), /FORBIDDEN_EVAL_LLM_MODEL/);
  assert.throws(() => assertAllowedEvalModel("text-embedding-004", "embed"), /FORBIDDEN_EVAL_EMBED_MODEL/);
});

test("budget tracker enforces hard cap and accounts for prompt + candidates + thoughts tokens", () => {
  const u = computeGeminiUsageCostUsd("gemini-4-neon", {
    promptTokenCount: 10000,
    candidatesTokenCount: 2000,
    thoughtsTokenCount: 1000,
  });
  assert.ok(Math.abs(u.costUsd - 0.075) < 1e-9);

  const tracker = createEvalBudgetTracker(0.10);
  tracker.record("s1", "gemini-4-neon", 0.08, u);
  assert.throws(() => tracker.checkBeforeCall("s2", 0.03), /EVAL_BUDGET_CAP_EXCEEDED/);
});

test("hygiene grounding gate distinguishes post, comment, and real ungrounded misses", () => {
  assert.equal(checkVerbatimGrounding("exact phrase", "contains exact phrase here", []).status, "exact_post");
  assert.equal(
    checkVerbatimGrounding("«exact — phrase»", "contains exact - phrase here", []).status,
    "normalized_post"
  );
  assert.equal(
    checkVerbatimGrounding("comment insight", "unrelated post", ["here is a comment insight in reply"]).status,
    "exact_comment"
  );
  assert.equal(
    checkVerbatimGrounding("completely fabricated quote", "real post", ["real comment"]).status,
    "ungrounded"
  );
  assert.equal(normalizeForQuoteMatch("«Test — Value»"), "test value");
});

test("hygiene semantic duplicate scan and read-only audit on isolated vault.sqlite", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "evals-v2-hyg-"));
  try {
    const dbPath = path.join(tmp, "vault.sqlite");
    const store = openVault(dbPath);
    const s1 = store.upsertSource({ slug: "fixture_chan_a", title: "Chan A", folder_tag: "AI", sync_mode: "disabled" });
    const s2 = store.upsertSource({ slug: "fixture_chan_b", title: "Chan B", folder_tag: "AI", sync_mode: "disabled" });
    const p1 = store.upsertPost({ source_id: s1.source_id, msg_id: 1, permalink: "https://t.me/fixture_chan_a/1", raw_text: "KernelEvolve achieves 2.1x speedup on Triton" }, "fixture_chan_a");
    const p2 = store.upsertPost({ source_id: s2.source_id, msg_id: 2, permalink: "https://t.me/fixture_chan_b/2", raw_text: "KernelEvolve achieves 2.1x speedup on Triton repost" }, "fixture_chan_b");

    const v1 = [1, 0, 0, 0];
    const v2 = [0.99, 0.141, 0, 0];
    const v3 = [0, 1, 0, 0];

    store.upsertInsightCard({
      card_id: "c1", source_id: s1.source_id, post_pk: p1.post_pk, insight_type: "benchmark",
      title: "KernelEvolve speedup", verbatim_quote: "KernelEvolve achieves 2.1x speedup",
      concrete_mechanism: "Evolutionary kernel synthesis", original_permalink: "https://t.me/fixture_chan_a/1",
      why_it_matters: "Faster GPU kernels", signal_score: 85, model_used: "gpt-6.2-sol",
    }, "fixture_chan_a");
    store.upsertInsightCard({
      card_id: "c2", source_id: s2.source_id, post_pk: p2.post_pk, insight_type: "benchmark",
      title: "KernelEvolve speedup repost", verbatim_quote: "hallucinated quote never in text",
      concrete_mechanism: "Evolutionary kernel synthesis", original_permalink: "https://t.me/fixture_chan_b/2",
      why_it_matters: "Faster GPU kernels", signal_score: 82, model_used: "gpt-6.2-sol",
    }, "fixture_chan_b");

    store.upsertEmbedding({ entity_key: "card:c1", doc_kind: "card", doc_pk: "c1", model: "gemini-embedding-2", values: v1, content_sha256: "h1" });
    store.upsertEmbedding({ entity_key: "card:c2", doc_kind: "card", doc_pk: "c2", model: "gemini-embedding-2", values: v2, content_sha256: "h2" });
    store.upsertEmbedding({ entity_key: "post:" + p1.post_pk, doc_kind: "post", doc_pk: String(p1.post_pk), model: "gemini-embedding-2", values: v1, content_sha256: "hp1" });
    store.upsertEmbedding({ entity_key: "post:" + p2.post_pk, doc_kind: "post", doc_pk: String(p2.post_pk), model: "gemini-embedding-2", values: v3, content_sha256: "hp2" });
    store.close();

    const pre = snapshotTelemetry(dbPath);
    const audit = runHygieneAudit({ dbPath, dupThreshold: 0.92 });
    const post = snapshotTelemetry(dbPath);

    assert.equal(verifyTelemetryUnchanged(pre, post).isolated, true);
    assert.equal(audit.index_parity.cards.cards_missing_embedding, 0);
    assert.equal(audit.verbatim_grounding.tg_cards.exact_post, 1);
    assert.equal(audit.verbatim_grounding.tg_cards.ungrounded, 1);
    assert.equal(audit.semantic_duplicates.cluster_count, 1);
    assert.equal(audit.semantic_duplicates.redundant_cards, 1);
    assert.equal(audit.semantic_duplicates.top_clusters[0].cross_channel, true);

    const ro = openVault(dbPath, { readOnly: true });
    try {
      const dup5 = computeDupAtK(ro, [{ entity_key: "card:c1" }, { entity_key: "card:c2" }], 0.92);
      assert.equal(dup5, 0.5);
    } finally {
      ro.close();
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("nDCG@5, seededShuffle determinism, and citation extraction helpers", () => {
  assert.equal(computeNdcgAt5([1, 0, 0, 0, 0]), 1);
  assert.equal(computeNdcgAt5([0, 0, 0, 0, 0]), 0);
  assert.ok(computeNdcgAt5([0, 1, 0, 0, 0]) < 1 && computeNdcgAt5([0, 1, 0, 0, 0]) > 0.6);

  const a = seededShuffle([1, 2, 3, 4, 5, 6], 20261208);
  const b = seededShuffle([1, 2, 3, 4, 5, 6], 20261208);
  assert.deepEqual(a, b);

  const refs = extractCitedRefs("See https://t.me/fixture_feed03/224 and gdrive:Fixture/SHAD/lec.mp4#t=600.");
  assert.deepEqual(refs, ["https://t.me/fixture_feed03/224", "gdrive:Fixture/SHAD/lec.mp4#t=600"]);
});
