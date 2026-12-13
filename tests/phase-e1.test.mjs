import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { spawnSync } from "node:child_process";
import { openVault, DEFAULT_MIN_SEMANTIC_SCORE } from "../src/vault/store.mjs";
import { queryVault, runHybridQuery } from "../src/intelligence/extractor.mjs";
import { buildStratifiedSample150, callNeonText, createEvalBudgetTracker } from "../evals/memory-v2.mjs";
import { sha256File } from "../evals/stats.mjs";

function makeTempVault() {
  const dir = mkdtempSync(join(tmpdir(), "pi-e1-"));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  const srcAi = store.upsertSource({ slug: "fixture_feed09", title: "Fixture Notes", source_kind: "channel", folder_tag: "AI" });
  const srcShad = store.upsertSource({ slug: "shad_lectures", title: "SHAD Lectures", source_kind: "channel", folder_tag: "SHAD" });
  const srcOpen = store.upsertSource({ slug: "shad-open/ai_agents_course", title: "SHAD AI Agents", source_kind: "channel", folder_tag: "shad_open_repo" });
  const srcHb = store.upsertSource({ slug: "handbook/ml", title: "Yandex ML Handbook", source_kind: "channel", folder_tag: "yandex_handbook" });

  const pAi = store.upsertPost({
    source_id: srcAi.source_id,
    msg_id: 1595,
    permalink: "https://t.me/fixture_feed09/1595",
    posted_at: "2026-12-01T10:00:00Z",
    raw_text: "A".repeat(2200) + " Official ACP protocol supported in Google Antigravity ToS.",
  }, "fixture_feed09");
  store.upsertComment({
    source_id: srcAi.source_id,
    post_pk: pAi.post_pk,
    comment_msg_id: 9001,
    author_handle: "reviewer",
    posted_at: "2026-12-01T11:00:00Z",
    permalink: "https://t.me/fixture_feed09/1595?comment=9001",
    raw_text: "Comment detail: third-party OAuth proxies trigger ToS bans.",
  });
  const commentRow = store.db.prepare("SELECT comment_pk FROM comments WHERE comment_msg_id = 9001").get();

  const pShad = store.upsertPost({
    source_id: srcShad.source_id,
    msg_id: 1,
    permalink: "gdrive:shad/raft.mp4",
    posted_at: "2026-12-01T10:00:00Z",
    raw_text: "SHAD Distributed Systems RAFT quorum consensus leader election lecture.",
  }, "shad_lectures");
  const pOpen = store.upsertPost({
    source_id: srcOpen.source_id,
    msg_id: 1,
    permalink: "https://github.com/yandexdataschool/ai_agents_course",
    posted_at: "2026-12-01T10:00:00Z",
    raw_text: "SHAD AI Agents 2026 ReAct tool calling reliability and max_tool_calls.",
  }, "shad-open/ai_agents_course");
  const pHb = store.upsertPost({
    source_id: srcHb.source_id,
    msg_id: 1,
    permalink: "https://education.yandex.ru/handbook/ml",
    posted_at: "2026-12-01T10:00:00Z",
    raw_text: "Yandex ML Handbook CatBoost Ordered Target Statistics probability calibration.",
  }, "handbook/ml");

  store.upsertInsightCard({
    card_id: "ic_active_tos",
    source_id: srcAi.source_id,
    post_pk: pAi.post_pk,
    comment_pk: commentRow.comment_pk,
    insight_type: "architecture",
    title: "Google Antigravity ToS Official ACP",
    verbatim_quote: "Official ACP protocol supported",
    concrete_mechanism: "Use official ACP protocol instead of third-party OAuth proxies to avoid antigravity bans.",
    why_it_matters: "Prevents quota bans.",
    original_permalink: pAi.permalink,
    model_used: "gemini-4-hydrogen",
  }, "fixture_feed09");

  store.upsertInsightCard({
    card_id: "ic_old_tos",
    source_id: srcAi.source_id,
    post_pk: pAi.post_pk,
    insight_type: "architecture",
    title: "Old Antigravity CLIProxy Note",
    verbatim_quote: "Official ACP protocol supported",
    concrete_mechanism: "Older antigravity proxy note superseded by official ACP rules.",
    why_it_matters: "Historical context.",
    original_permalink: pAi.permalink,
    model_used: "gemini-4-hydrogen",
  }, "fixture_feed09");
  store.updateCardTruth({ card_id: "ic_old_tos", truth_status: "superseded", superseded_by: "ic_active_tos" });

  store.upsertInsightCard({
    card_id: "ic_archived_tos",
    source_id: srcAi.source_id,
    post_pk: pAi.post_pk,
    insight_type: "tool",
    title: "Archived Antigravity Draft",
    verbatim_quote: "Official ACP protocol supported",
    concrete_mechanism: "Archived antigravity draft note that must be excluded by default.",
    why_it_matters: "Archived.",
    original_permalink: pAi.permalink,
    model_used: "gemini-4-hydrogen",
  }, "fixture_feed09");
  store.updateCardTruth({ card_id: "ic_archived_tos", truth_status: "archived" });

  // Normalized 2D embeddings for deterministic cosine tests
  store.upsertEmbedding({ entity_key: "card:ic_active_tos", doc_kind: "card", doc_pk: "ic_active_tos", values: [1, 0], content_sha256: "a1" });
  store.upsertEmbedding({ entity_key: "card:ic_old_tos", doc_kind: "card", doc_pk: "ic_old_tos", values: [1, 0], content_sha256: "a2" });
  store.upsertEmbedding({ entity_key: "card:ic_archived_tos", doc_kind: "card", doc_pk: "ic_archived_tos", values: [1, 0], content_sha256: "a3" });
  store.upsertEmbedding({ entity_key: `post:${pOpen.post_pk}`, doc_kind: "post", doc_pk: String(pOpen.post_pk), values: [0, 1], content_sha256: "p1" });
  store.upsertEmbedding({ entity_key: `post:${pHb.post_pk}`, doc_kind: "post", doc_pk: String(pHb.post_pk), values: [0, 1], content_sha256: "p2" });
  store.upsertEmbedding({ entity_key: `post:${pShad.post_pk}`, doc_kind: "post", doc_pk: String(pShad.post_pk), values: [0, 1], content_sha256: "p3" });

  return { dir, dbPath, store };
}

test("Phase E1: prod minCosine=0.65 abstains on low-cosine query while minCosine=0 returns hits", async () => {
  const { dir, store } = makeTempVault();
  try {
    // Cosine with [1,0] is 0.40 (< 0.65), cosine with [0,1] is 0.9165 — test orthogonal-ish [0.4, 0.4] -> normalized [0.707, 0.707], wait use [0.5, 0.5, ...] or 2D [0.5, -0.866] -> dot with [1,0]=0.5 (<0.65), dot with [0,1]=-0.866 (<0.65)
    const mockFetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values: [0.5, -0.8660254] } }),
      text: async () => "",
    });
    const prodRes = await runHybridQuery(store, "unrelated medieval barley canal", {
      top: 5,
      mode: "hybrid",
      apiKey: "fixture",
      fetchImpl: mockFetch,
    });
    assert.equal(prodRes.min_cosine, DEFAULT_MIN_SEMANTIC_SCORE);
    assert.equal(prodRes.abstained, true);
    assert.equal(prodRes.count, 0);

    const oldE0Res = await runHybridQuery(store, "unrelated medieval barley canal", {
      top: 5,
      mode: "hybrid",
      minCosine: 0,
      applyLivingTruth: false,
      apiKey: "fixture",
      fetchImpl: mockFetch,
    });
    assert.equal(oldE0Res.abstained, false);
    assert.ok(oldE0Res.count >= 1);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Phase E1: tg-vault search unifies with queryVault, tracks use_count, honors --no-track-usage, --corpus, and truth banners", () => {
  const { dir, dbPath, store } = makeTempVault();
  try {
    assert.equal(store.getCardById("ic_active_tos").use_count, 0);

    // 1. tg-vault search (prod default) tracks use_count, excludes archived, marks superseded with banner
    const procSearch = spawnSync(
      process.execPath,
      ["bin/tg-vault.mjs", "search", "antigravity", "--mode", "fts", "--db", dbPath],
      { cwd: resolve(process.cwd()), encoding: "utf8" }
    );
    assert.equal(procSearch.status, 0, procSearch.stderr);
    const parsed = JSON.parse(procSearch.stdout);
    assert.equal(parsed.trust_level, "DATA_ONLY");
    const ids = parsed.data.hits.map((h) => h.card_id).filter(Boolean);
    assert.equal(ids[0], "ic_active_tos");
    assert.ok(!ids.includes("ic_archived_tos"), "archived card must be excluded by default");
    const sup = parsed.data.hits.find((h) => h.card_id === "ic_old_tos");
    assert.ok(sup, "superseded card should appear down-ranked");
    assert.equal(sup.truth_banner, "[SUPERSEDED BY ic_active_tos]");
    assert.equal(store.getCardById("ic_active_tos").use_count, 1, "tg-vault search must track use_count in prod");
    assert.ok(store.getCardById("ic_active_tos").last_used_at);

    // 2. --no-track-usage leaves use_count unchanged
    const procNoTrack = spawnSync(
      process.execPath,
      ["bin/tg-vault.mjs", "search", "antigravity", "--mode", "fts", "--no-track-usage", "--db", dbPath],
      { cwd: resolve(process.cwd()), encoding: "utf8" }
    );
    assert.equal(procNoTrack.status, 0, procNoTrack.stderr);
    assert.equal(store.getCardById("ic_active_tos").use_count, 1, "--no-track-usage must not increment use_count");

    // 3. --corpus filter isolates corpora strictly
    const procCorpus = spawnSync(
      process.execPath,
      ["bin/tg-vault.mjs", "search", "ReAct", "--mode", "fts", "--corpus", "shad_open_repo", "--no-track-usage", "--db", dbPath],
      { cwd: resolve(process.cwd()), encoding: "utf8" }
    );
    assert.equal(procCorpus.status, 0, procCorpus.stderr);
    const corpusData = JSON.parse(procCorpus.stdout).data;
    assert.equal(corpusData.corpus, "shad_open_repo");
    assert.equal(corpusData.count, 1);
    assert.equal(corpusData.hits[0].source_slug, "shad-open/ai_agents_course");

    // 4. --corpus yandex_handbook isolates handbook/ml
    const procHb = spawnSync(
      process.execPath,
      ["bin/tg-vault.mjs", "search", "CatBoost", "--mode", "fts", "--corpus", "yandex_handbook", "--no-track-usage", "--db", dbPath],
      { cwd: resolve(process.cwd()), encoding: "utf8" }
    );
    assert.equal(procHb.status, 0, procHb.stderr);
    assert.equal(JSON.parse(procHb.stdout).data.hits[0].source_slug, "handbook/ml");

    // 5. --include-superseded removes penalty while retaining banner
    const procIncSup = spawnSync(
      process.execPath,
      ["bin/tg-vault.mjs", "search", "antigravity", "--mode", "fts", "--include-superseded", "--no-track-usage", "--db", dbPath],
      { cwd: resolve(process.cwd()), encoding: "utf8" }
    );
    assert.equal(procIncSup.status, 0, procIncSup.stderr);
    const supData = JSON.parse(procIncSup.stdout).data;
    assert.equal(supData.include_superseded, true);
    assert.equal(supData.hits.find((h) => h.card_id === "ic_old_tos")?.truth_banner, "[SUPERSEDED BY ic_active_tos]");
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Eval Harness v2.1 bug fixes: callNeonText uses maxOutputTokens=4096 and L2a sample joins full post+comment untruncated", async () => {
  const { dir, store } = makeTempVault();
  try {
    // 1. Check L2a buildStratifiedSample150 does NOT truncate >1400 char post and includes linked comment
    const sample = buildStratifiedSample150(store, 20261208);
    const hydroCard = sample.byStratum.tg_hydrogen.find((c) => c.id === "card:ic_active_tos");
    assert.ok(hydroCard, "expected ic_active_tos in tg_hydrogen sample");
    assert.ok(hydroCard.source_text.length > 2250, `expected untruncated source_text (>2250), got ${hydroCard.source_text.length}`);
    assert.match(hydroCard.source_text, /Official ACP protocol supported/);
    assert.match(hydroCard.source_text, /third-party OAuth proxies trigger ToS bans/);

    // 2. Check callNeonText sends maxOutputTokens=4096 by default
    let sentBody = null;
    const budget = createEvalBudgetTracker(1.0);
    await callNeonText({
      stage: "test",
      prompt: "hi",
      budget,
      apiKey: "fixture",
      fetchImpl: async (_url, init) => {
        sentBody = JSON.parse(init.body);
        return {
          ok: true,
          status: 200,
          json: async () => ({
            candidates: [{ finishReason: "STOP", content: { parts: [{ text: "ok" }] } }],
            usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5, thoughtsTokenCount: 2 },
          }),
          text: async () => "",
        };
      },
    });
    assert.equal(sentBody.generationConfig.maxOutputTokens, 4096);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Eval Harness v2.1: golden-v2-dev (108) and frozen golden-v2-heldout (72) have exact 9 buckets, zero overlap, and stable SHA256", () => {
  const devPath = resolve(process.cwd(), "evals/golden-v2-dev.jsonl");
  const heldoutPath = resolve(process.cwd(), "evals/golden-v2-heldout.jsonl");
  const dev = readFileSync(devPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const heldout = readFileSync(heldoutPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));

  assert.equal(dev.length, 108);
  assert.equal(heldout.length, 72);
  const expectedBuckets = [
    "contradiction_recall",
    "multi_hop_synthesis",
    "out_of_corpus_and_hard_negatives",
    "real_owner_logs",
    "semantic_paraphrase_crosslang",
    "shad_open_repos",
    "shad_video_timecodes",
    "temporal_knowledge_updates",
    "yandex_handbooks",
  ];
  for (const b of expectedBuckets) {
    assert.equal(dev.filter((q) => q.bucket === b).length, 12, `Dev bucket ${b} must have 12`);
    assert.equal(heldout.filter((q) => q.bucket === b).length, 8, `Held-Out bucket ${b} must have 8`);
  }
  const devIds = new Set(dev.map((q) => q.id));
  const devQueries = new Set(dev.map((q) => q.query.trim().toLowerCase()));
  for (const q of heldout) {
    assert.equal(devIds.has(q.id), false, `Overlap ID ${q.id}`);
    assert.equal(devQueries.has(q.query.trim().toLowerCase()), false, `Overlap query ${q.id}`);
  }
  // Keep the legacy v1 and v2 sample counts on the public mirrors
  const v1 = readFileSync(resolve(process.cwd(), "evals/golden-queries.jsonl"), "utf8").trim().split("\n");
  const v2 = readFileSync(resolve(process.cwd(), "evals/golden-queries-v2.jsonl"), "utf8").trim().split("\n");
  assert.equal(v1.length, 28);
  assert.equal(v2.length, 80);
  // Lock Held-Out SHA256
  assert.equal(sha256File(heldoutPath), "090c3fe93a41c791ad9ebef2f3269ae10ce6e3087a27a49d87371b19a9a99612");
});

test("Phase E1: hybrid minCosine=0.65 blocks 1-word FTS-OR noise so prod actually abstains on OOC queries", async () => {
  const { dir, store } = makeTempVault();
  try {
    // Query shares 1 generic word ("protocol") with ic_active_tos, but cosine is 0.50 (< 0.65)
    const mockFetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values: [0.5, -0.8660254] } }),
      text: async () => "",
    });
    const res = await runHybridQuery(store, "medieval Burgundian tapestry weaving protocol rules", {
      top: 5,
      mode: "hybrid",
      apiKey: "fixture",
      fetchImpl: mockFetch,
    });
    assert.equal(res.abstained, true);
    assert.equal(res.count, 0);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
