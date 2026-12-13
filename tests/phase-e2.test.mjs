import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openVault } from "../src/vault/store.mjs";
import { applyMmrAndSourceCap, collapseCanonicalCards, runHybridQuery } from "../src/intelligence/extractor.mjs";

function makeTempE2Vault() {
  const dir = mkdtempSync(join(tmpdir(), "pi-e2-"));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  const s1 = store.upsertSource({ slug: "fixture_chan_a", title: "Channel A", source_kind: "channel", folder_tag: "AI" });
  const s2 = store.upsertSource({ slug: "fixture_chan_b", title: "Channel B", source_kind: "channel", folder_tag: "AI" });
  const s3 = store.upsertSource({ slug: "handbook/ml", title: "ML Handbook", source_kind: "channel", folder_tag: "yandex_handbook" });

  const p1 = store.upsertPost({ source_id: s1.source_id, msg_id: 1, permalink: "https://t.me/fixture_chan_a/1", raw_text: "CayleyPy Rapaport M2 polymath benchmark breakthrough." }, "fixture_chan_a");
  const p2 = store.upsertPost({ source_id: s2.source_id, msg_id: 2, permalink: "https://t.me/fixture_chan_b/2", raw_text: "Repost: CayleyPy Rapaport M2 polymath benchmark breakthrough." }, "fixture_chan_b");
  const p3 = store.upsertPost({ source_id: s1.source_id, msg_id: 3, permalink: "https://t.me/fixture_chan_a/3", raw_text: "Distinct GPU Triton warp specialization optimization." }, "fixture_chan_a");

  // 3 chunks sharing the same handbook chapter URL (should be capped at <= 2 by maxPerDoc)
  const h1 = store.upsertPost({ source_id: s3.source_id, msg_id: 10, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk1", raw_text: "Calibration ECE chunk 1." }, "handbook/ml");
  const h2 = store.upsertPost({ source_id: s3.source_id, msg_id: 11, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk2", raw_text: "Calibration ECE chunk 2." }, "handbook/ml");
  const h3 = store.upsertPost({ source_id: s3.source_id, msg_id: 12, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk3", raw_text: "Calibration ECE chunk 3." }, "handbook/ml");

  store.upsertInsightCard({
    card_id: "ic_dup_sol",
    source_id: s1.source_id,
    post_pk: p1.post_pk,
    insight_type: "benchmark",
    title: "CayleyPy Rapaport M2 (sol)",
    verbatim_quote: "CayleyPy Rapaport M2 polymath benchmark breakthrough.",
    concrete_mechanism: "Short sol summary.",
    original_permalink: p1.permalink,
    signal_score: 85,
    model_used: "gpt-6.2-sol",
  }, "fixture_chan_a");

  store.upsertInsightCard({
    card_id: "ic_canon_hydro",
    source_id: s2.source_id,
    post_pk: p2.post_pk,
    insight_type: "benchmark",
    title: "CayleyPy Rapaport M2 (hydrogen canonical)",
    verbatim_quote: "CayleyPy Rapaport M2 polymath benchmark breakthrough.",
    concrete_mechanism: "Detailed canonical hydrogen mechanism with full parameters.",
    original_permalink: p2.permalink,
    signal_score: 88,
    model_used: "gemini-4-hydrogen",
  }, "fixture_chan_b");

  store.upsertInsightCard({
    card_id: "ic_distinct",
    source_id: s1.source_id,
    post_pk: p3.post_pk,
    insight_type: "architecture",
    title: "Triton Warp Specialization",
    verbatim_quote: "Distinct GPU Triton warp specialization",
    concrete_mechanism: "Different vector topic.",
    original_permalink: p3.permalink,
    signal_score: 86,
    model_used: "gemini-4-hydrogen",
  }, "fixture_chan_a");

  // Near-identical embeddings (cos = 0.999) for dup pair; orthogonal for distinct card
  store.upsertEmbedding({ entity_key: "card:ic_dup_sol", doc_kind: "card", doc_pk: "ic_dup_sol", values: [0.99, 0.141, 0, 0], content_sha256: "v1" });
  store.upsertEmbedding({ entity_key: "card:ic_canon_hydro", doc_kind: "card", doc_pk: "ic_canon_hydro", values: [1, 0, 0, 0], content_sha256: "v2" });
  store.upsertEmbedding({ entity_key: "card:ic_distinct", doc_kind: "card", doc_pk: "ic_distinct", values: [0, 0, 1, 0], content_sha256: "v3" });
  // 3 handbook chunks with moderately different vectors but SAME base URL
  store.upsertEmbedding({ entity_key: `post:${h1.post_pk}`, doc_kind: "post", doc_pk: String(h1.post_pk), values: [0, 1, 0, 0], content_sha256: "h1" });
  store.upsertEmbedding({ entity_key: `post:${h2.post_pk}`, doc_kind: "post", doc_pk: String(h2.post_pk), values: [0, 0.8, 0, 0.6], content_sha256: "h2" });
  store.upsertEmbedding({ entity_key: `post:${h3.post_pk}`, doc_kind: "post", doc_pk: String(h3.post_pk), values: [0, 0.6, 0, 0.8], content_sha256: "h3" });

  return { dir, store, h1, h2, h3 };
}

test("Phase E2: non-destructive canonicalization collapses cross-channel near-dups without deleting links and hydrates corroboration_count", () => {
  const { dir, store } = makeTempE2Vault();
  try {
    const res = store.canonicalizeNearDuplicateCards({ crossChannelThreshold: 0.92, dryRun: false });
    assert.equal(res.clusters, 1);
    assert.equal(res.collapsed, 1);

    const canon = store.hydrateEntity({ entity_key: "card:ic_canon_hydro", doc_kind: "card" });
    const dup = store.hydrateEntity({ entity_key: "card:ic_dup_sol", doc_kind: "card" });
    assert.equal(canon.canonical_card_id, null);
    assert.equal(canon.corroboration_count, 2);
    assert.equal(canon.evidence_sources.length, 2, "must preserve ALL original evidence links");
    assert.equal(dup.canonical_card_id, "ic_canon_hydro");
    assert.equal(dup.corroboration_count, 2);

    const collapsed = collapseCanonicalCards([dup, canon], store);
    assert.equal(collapsed.length, 1);
    assert.equal(collapsed[0].card_id, "ic_canon_hydro");
    assert.equal(collapsed[0].corroboration_count, 2);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Phase E2: greedy cosine MMR drops near-duplicates (>= 0.90) and caps chunks per document at <= 2", () => {
  const { dir, store, h1, h2, h3 } = makeTempE2Vault();
  try {
    const hits = [
      { entity_key: "card:ic_canon_hydro", doc_kind: "card", score: 0.9, post_pk: 1 },
      { entity_key: "card:ic_dup_sol", doc_kind: "card", score: 0.89, post_pk: 2 },
      { entity_key: `post:${h1.post_pk}`, doc_kind: "post", score: 0.85, post_pk: h1.post_pk, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk1" },
      { entity_key: `post:${h2.post_pk}`, doc_kind: "post", score: 0.84, post_pk: h2.post_pk, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk2" },
      { entity_key: `post:${h3.post_pk}`, doc_kind: "post", score: 0.83, post_pk: h3.post_pk, permalink: "https://contest.yandex.ru/tracks/ml/ch1#chunk3" },
      { entity_key: "card:ic_distinct", doc_kind: "card", score: 0.70, post_pk: 3 },
    ];
    const selected = applyMmrAndSourceCap(hits, store, { limit: 5, mmrLambda: 0.75, mmrCosineCap: 0.90, maxPerDoc: 2 });
    const keys = selected.map((h) => h.entity_key);
    assert.ok(keys.includes("card:ic_canon_hydro"));
    assert.ok(!keys.includes("card:ic_dup_sol"), "near-duplicate >= 0.90 must be removed by MMR");
    assert.ok(keys.includes("card:ic_distinct"), "diverse item should fill reclaimed slot");
    const handbookCount = selected.filter((h) => String(h.permalink || "").startsWith("https://contest.yandex.ru/tracks/ml/ch1")).length;
    assert.ok(handbookCount <= 2, `expected <= 2 chunks from same document, got ${handbookCount}`);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
