import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { openVault, defaultVolatilityForInsightType } from "../src/vault/store.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";
import { VALID_INSIGHT_TYPES, validateInsightCard, runHybridQuery } from "../src/intelligence/extractor.mjs";
import { buildCardFilename, exportCardsTree, renderMocMarkdown, writeFileAtomic } from "../src/second-brain/exporter.mjs";
import {
  CONSENSUS_TOPICS,
  groupCardsByTopic,
  validateConsensusAudit,
  auditTopicConsensus,
  runConsensusRevision,
  loadExistingConsensusSummary,
} from "../src/second-brain/consensus.mjs";
import {
  normalizeUrlForRadar,
  buildOpportunitiesRadar,
  buildVacanciesAndSkillsRadar,
  buildTopReposAndToolsRadar,
  validateAndNormalizeOpportunityItems,
} from "../src/second-brain/radars.mjs";

const TEST_WORK_ROOT = mkdtempSync(join(tmpdir(), "second-brain-"));
test.after(() => rmSync(TEST_WORK_ROOT, { recursive: true, force: true }));

function makeWorkDir(suffix) {
  const dir = join(TEST_WORK_ROOT, `${suffix}-${process.pid}-${Date.now()}`);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  return dir;
}

test("VALID_INSIGHT_TYPES includes opportunity and validateInsightCard enforces verbatim quote & anti-slop", () => {
  assert.equal(VALID_INSIGHT_TYPES.has("opportunity"), true);

  const corpus = [
    "CayleyPy RapaportM2 Competition on Kaggle: human + AI agent Polymath project on the Rooms platform, seminar Dec 2 2026, co-authorship in top math/AI journals.",
  ];

  const okCard = validateInsightCard(
    {
      insight_type: "opportunity",
      title: "CayleyPy RapaportM2 Polymath & Kaggle Math-AI Challenge",
      verbatim_quote: "human + AI agent Polymath project on the Rooms platform",
      concrete_mechanism: "Open Polymath + Kaggle challenge starting Dec 2 2026 with co-authorship prize; high stack fit for Lean 4 / RLVR / autonomous agent math discovery.",
    },
    corpus
  );
  assert.equal(okCard.ok, true, `unexpected errors: ${okCard.errors.join(",")}`);

  const badQuote = validateInsightCard(
    {
      insight_type: "opportunity",
      title: "Fake contest card",
      verbatim_quote: "Prize pool is one million dollars guaranteed for everyone",
      concrete_mechanism: "Deadline Dec 31 2026, strong fit for RLVR and agent optimization pipelines.",
    },
    corpus
  );
  assert.equal(badQuote.ok, false);
  assert.ok(badQuote.errors.includes("quote_not_verbatim_substring"));
});

test("openVault automatically migrates legacy insight_cards table to support opportunity type without data loss", () => {
  const dir = makeWorkDir("migrate");
  const dbPath = join(dir, "legacy-vault.sqlite");
  try {
    // Seed a database with the old CHECK constraint (no 'opportunity')
    const raw = new DatabaseSync(dbPath);
    raw.exec(`
      CREATE TABLE sources (
        source_id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT UNIQUE,
        peer_id TEXT,
        title TEXT,
        source_kind TEXT NOT NULL,
        linked_discussion_slug TEXT,
        folder_tag TEXT,
        sync_mode TEXT NOT NULL DEFAULT 'http_s',
        tags_json TEXT NOT NULL DEFAULT '[]',
        last_synced_at TEXT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
      );
      CREATE TABLE posts (
        post_pk INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        msg_id INTEGER NOT NULL,
        permalink TEXT NOT NULL,
        posted_at TEXT,
        edited_at TEXT,
        author_name TEXT,
        author_handle TEXT,
        raw_text TEXT NOT NULL DEFAULT '',
        code_blocks_json TEXT NOT NULL DEFAULT '[]',
        has_media INTEGER NOT NULL DEFAULT 0,
        media_kind TEXT,
        media_caption TEXT,
        truncation_state TEXT NOT NULL DEFAULT 'complete',
        ingest_stage TEXT NOT NULL DEFAULT 'http_s',
        views INTEGER,
        comments_count_reported INTEGER,
        reply_to_msg_id INTEGER,
        forwarded_from TEXT,
        content_sha256 TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (source_id, msg_id)
      );
      CREATE TABLE comments (
        comment_pk INTEGER PRIMARY KEY AUTOINCREMENT,
        post_pk INTEGER NOT NULL REFERENCES posts(post_pk),
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        comment_msg_id INTEGER NOT NULL,
        discussion_peer_id TEXT,
        parent_comment_msg_id INTEGER,
        thread_depth INTEGER NOT NULL DEFAULT 0,
        permalink TEXT NOT NULL,
        posted_at TEXT,
        edited_at TEXT,
        author_name TEXT,
        author_handle TEXT,
        raw_text TEXT NOT NULL DEFAULT '',
        reply_quote_snippet TEXT,
        ingest_stage TEXT NOT NULL DEFAULT 'http_discussion',
        content_sha256 TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (post_pk, comment_msg_id)
      );
      CREATE TABLE insight_cards (
        card_id TEXT PRIMARY KEY,
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        post_pk INTEGER NOT NULL REFERENCES posts(post_pk),
        comment_pk INTEGER REFERENCES comments(comment_pk),
        insight_type TEXT NOT NULL CHECK (insight_type IN (
          'trick', 'tool', 'architecture', 'benchmark', 'workflow',
          'hiring-signal', 'mental-model', 'anti-pattern'
        )),
        title TEXT NOT NULL,
        verbatim_quote TEXT NOT NULL,
        concrete_mechanism TEXT NOT NULL,
        original_permalink TEXT NOT NULL,
        linked_comments_json TEXT NOT NULL DEFAULT '[]',
        extracted_artifacts_json TEXT NOT NULL DEFAULT '[]',
        projects_json TEXT NOT NULL DEFAULT '[]',
        career_tracks_json TEXT NOT NULL DEFAULT '[]',
        actionability TEXT NOT NULL DEFAULT 'reference',
        why_it_matters TEXT NOT NULL DEFAULT '',
        signal_score INTEGER NOT NULL DEFAULT 50,
        model_used TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        extracted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
      );
    `);
    raw.prepare(`INSERT INTO sources (slug, source_kind) VALUES ('fixture_feed25', 'channel')`).run();
    raw.prepare(`INSERT INTO posts (source_id, msg_id, permalink, posted_at, raw_text, content_sha256) VALUES (1, 723, 'https://t.me/fixture_feed25/723', '2026-11-29T13:52:09Z', 'CayleyPy Polymath Kaggle challenge', 'abc')`).run();
    raw.prepare(`
      INSERT INTO insight_cards (card_id, source_id, post_pk, insight_type, title, verbatim_quote, concrete_mechanism, original_permalink, model_used)
      VALUES ('ic_legacy_1', 1, 1, 'trick', 'Legacy Card', 'CayleyPy Polymath Kaggle', 'Legacy mechanism kept intact after schema migration.', 'https://t.me/fixture_feed25/723', 'gemini-4-hydrogen')
    `).run();
    raw.close();

    // Open with openVault -> should auto-migrate and allow 'opportunity'
    const store = openVault(dbPath);
    try {
      const opp = store.upsertInsightCard(
        {
          card_id: "ic_fixture_feed25_723_01",
          source_id: 1,
          post_pk: 1,
          insight_type: "opportunity",
          title: "CayleyPy RapaportM2 Polymath + Kaggle Challenge",
          verbatim_quote: "CayleyPy Polymath Kaggle challenge",
          concrete_mechanism: "Polymath human+AI agent collaboration on Rapaport M2 Cayley graph with Kaggle challenge and publication co-authorship.",
          original_permalink: "https://t.me/fixture_feed25/723",
          model_used: "gemini-4-hydrogen",
          signal_score: 92,
        },
        "fixture_feed25"
      );
      assert.equal(opp.insight_type, "opportunity");
      const all = store.listCards({ limit: 10 });
      assert.equal(all.length, 2);
      assert.ok(all.some((c) => c.card_id === "ic_legacy_1"));
      assert.ok(all.some((c) => c.card_id === "ic_fixture_feed25_723_01"));
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
    if (existsSync(TEST_WORK_ROOT) && readdirSync(TEST_WORK_ROOT).length === 0) {
      rmSync(TEST_WORK_ROOT, { recursive: true, force: true });
    }
  }
});

test("runHybridQuery combines FTS5 + embeddings over insight_cards and posts with graceful FTS fallback", async () => {
  const store = openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_feed18", source_kind: "channel", folder_tag: "AI" });
    const post = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 1050,
        permalink: "https://t.me/fixture_feed18/1050",
        posted_at: "2026-11-30T10:00:00Z",
        raw_text: "Deterministic verifier prevents RLVR reward hacking in GRPO math training runs when paired with clip-higher.",
      },
      "fixture_feed18"
    );
    store.upsertInsightCard(
      {
        card_id: "ic_fixture_feed18_1050_01",
        source_id: src.source_id,
        post_pk: post.post_pk,
        insight_type: "trick",
        title: "Deterministic Verifier Blocks RLVR Reward Hacking",
        verbatim_quote: "Deterministic verifier prevents RLVR reward hacking in GRPO",
        concrete_mechanism: "Replace learned reward models with deterministic Lean/math verifiers and clip-higher in GRPO to prevent reward hacking.",
        original_permalink: "https://t.me/fixture_feed18/1050",
        signal_score: 91,
        actionability: "apply_now",
        projects: ["demo-research"],
        career_tracks: ["rlvr_post_training"],
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed18"
    );
    store.upsertEmbedding({
      entity_key: "card:ic_fixture_feed18_1050_01",
      doc_kind: "card",
      doc_pk: "ic_fixture_feed18_1050_01",
      model: "gemini-embedding-2",
      values: [0.95, 0.05, 0, 0],
      content_sha256: "h1",
    });
    store.upsertEmbedding({
      entity_key: `post:${post.post_pk}`,
      doc_kind: "post",
      doc_pk: post.post_pk,
      model: "gemini-embedding-2",
      values: [0.8, 0.2, 0, 0],
      content_sha256: post.content_sha256,
    });

    // 1. Hybrid mode with mocked embedding API
    const mockEmbedFetch = async () => ({
      ok: true,
      json: async () => ({ embedding: { values: [1, 0, 0, 0] } }),
    });
    // Phase E2 default MMR deduplicates near-identical card+post (cos=0.982 >= 0.92) down to 1 canonical card
    const dedupRes = await runHybridQuery(store, "RLVR verifier reward hacking", {
      top: 5,
      apiKey: "mock",
      fetchImpl: mockEmbedFetch,
    });
    assert.equal(dedupRes.mode, "hybrid");
    assert.equal(dedupRes.count, 1);
    assert.equal(dedupRes.hits[0].doc_kind, "card");

    const hybridRes = await runHybridQuery(store, "RLVR verifier reward hacking", {
      top: 5,
      mmrEnabled: false,
      apiKey: "mock",
      fetchImpl: mockEmbedFetch,
    });
    assert.equal(hybridRes.mode, "hybrid");
    assert.equal(hybridRes.fallback_reason, null);
    assert.equal(hybridRes.count, 2);
    assert.equal(hybridRes.hits[0].doc_kind, "card");
    assert.equal(hybridRes.hits[0].permalink, "https://t.me/fixture_feed18/1050");
    assert.ok(hybridRes.hits[0].cosine > 0.9);
    assert.equal(hybridRes.hits[1].doc_kind, "post");
    assert.equal(hybridRes.hits[1].permalink, "https://t.me/fixture_feed18/1050");

    // 2. Graceful FTS fallback when embedding API errors
    const failingFetch = async () => ({ ok: false, status: 503, text: async () => "Service Unavailable" });
    const fallbackRes = await runHybridQuery(store, "RLVR verifier", {
      top: 5,
      apiKey: "mock",
      fetchImpl: failingFetch,
    });
    assert.equal(fallbackRes.mode, "fts");
    assert.ok(fallbackRes.fallback_reason);
    assert.ok(fallbackRes.count >= 1);
    assert.equal(fallbackRes.hits[0].permalink, "https://t.me/fixture_feed18/1050");
  } finally {
    store.close();
  }
});

test("Obsidian exporter and 3 radars produce clean atomic Markdown with verified links and URL deduplication", async () => {
  const dir = makeWorkDir("export-radars");
  const store = openVault(":memory:");
  try {
    const fixedNowMs = Date.parse("2026-12-02T20:00:00Z");

    // Verify URL normalization
    assert.equal(
      normalizeUrlForRadar("https://github.com/fixture/agent/blob/main/README.md")?.displayUrl,
      "https://github.com/fixture/agent"
    );
    assert.equal(
      normalizeUrlForRadar("https://arxiv.org/pdf/2611.12345v2.pdf")?.displayUrl,
      "https://arxiv.org/abs/2611.12345"
    );
    assert.equal(
      normalizeUrlForRadar("https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/main")?.displayUrl,
      "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507"
    );

    const s1 = store.upsertSource({ slug: "fixture_feed25", source_kind: "channel", folder_tag: "AI" });
    const s2 = store.upsertSource({ slug: "fixture_feed13", source_kind: "channel", folder_tag: "AI" });
    const sJobs = store.upsertSource({ slug: "fixture_feed40", source_kind: "channel", folder_tag: "AI", tags: ["jobs"] });

    const p1 = store.upsertPost(
      {
        source_id: s1.source_id,
        msg_id: 723,
        permalink: "https://t.me/fixture_feed25/723",
        posted_at: "2026-11-29T13:52:09Z",
        raw_text: "Мы рады представить CayleyPy Polymath проект и новый Kaggle-челлендж CayleyPy RapaportM2 Competition для людей и AI-агентов, соавторство на ведущих конференциях и семинар 2 декабря 2026.",
        links: [
          { url: "https://www.kaggle.com/competitions/cayley-py-rapaport-m-2-competition" },
          { url: "https://github.com/cayleypy/cayleypy" },
          { url: "https://arxiv.org/pdf/2611.99999v1.pdf" },
        ],
      },
      "fixture_feed25"
    );
    // Cross-posted duplicate of CayleyPy in fixture_feed13
    store.upsertPost(
      {
        source_id: s2.source_id,
        msg_id: 6292,
        permalink: "https://t.me/fixture_feed13/6292",
        posted_at: "2026-12-01T10:00:00Z",
        raw_text: "Мы рады представить CayleyPy Polymath проект и новый Kaggle-челлендж CayleyPy RapaportM2 Competition для людей и AI-агентов, соавторство на ведущих конференциях и семинар 2 декабря 2026.",
        links: [
          { url: "https://www.kaggle.com/competitions/cayley-py-rapaport-m-2-competition" },
          { url: "https://github.com/cayleypy/cayleypy.git" },
          { url: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507" },
        ],
      },
      "fixture_feed13"
    );
    // Old post (> 60 days) should be excluded from 60-day Top Repos Radar
    store.upsertPost(
      {
        source_id: s2.source_id,
        msg_id: 100,
        permalink: "https://t.me/fixture_feed13/100",
        posted_at: "2026-06-01T10:00:00Z",
        raw_text: "Old 2026-06 repo link that should not appear in 60-day radar window.",
        links: [{ url: "https://github.com/old-org/stale-repo" }],
      },
      "fixture_feed13"
    );
    // Hiring post
    const pJob = store.upsertPost(
      {
        source_id: sJobs.source_id,
        msg_id: 510,
        permalink: "https://t.me/fixture_feed40/510",
        posted_at: "2026-11-28T12:00:00Z",
        raw_text: "Вакансия Senior ML Engineer (RLVR / Post-Training / vLLM inference): ищем инженера в команду LLM post-training и AI agents evals, PyTorch + Triton.",
      },
      "fixture_feed40"
    );

    const oppCard = store.upsertInsightCard(
      {
        card_id: "ic_fixture_feed25_723_01",
        source_id: s1.source_id,
        post_pk: p1.post_pk,
        insight_type: "opportunity",
        title: "CayleyPy RapaportM2 Polymath & Kaggle Competition",
        verbatim_quote: "новый Kaggle-челлендж CayleyPy RapaportM2 Competition для людей и AI-агентов",
        concrete_mechanism: "Open Polymath collaboration + Kaggle Rapaport M2 graph challenge starting Dec 2 2026 with conference co-authorship; ideal fit for autonomous math agents and RLVR search.",
        original_permalink: "https://t.me/fixture_feed25/723",
        projects: ["demo-research"],
        career_tracks: ["rlvr_post_training", "ai_agents_sdlc"],
        actionability: "apply_now",
        why_it_matters: "High-leverage public benchmark and publication path.",
        signal_score: 94,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed25"
    );
    store.upsertInsightCard(
      {
        card_id: "ic_fixture_feed40_510_01",
        source_id: sJobs.source_id,
        post_pk: pJob.post_pk,
        insight_type: "hiring-signal",
        title: "Senior ML Engineer RLVR + vLLM Inference Role",
        verbatim_quote: "Senior ML Engineer (RLVR / Post-Training / vLLM inference)",
        concrete_mechanism: "Team requires hands-on RLVR post-training, vLLM/Triton inference optimization, and agent eval harnesses.",
        original_permalink: "https://t.me/fixture_feed40/510",
        projects: ["engineering"],
        career_tracks: ["rlvr_post_training", "inference_systems"],
        actionability: "watch",
        signal_score: 85,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed40"
    );

    // 1. Export cards tree & check exact naming + YAML frontmatter + zero leftover .tmp files
    const exported = exportCardsTree(store, dir);
    assert.equal(exported.totalExported, 2);
    const expectedFilename = buildCardFilename({ ...oppCard, source_slug: "fixture_feed25", msg_id: 723 });
    assert.equal(expectedFilename, "fixture_feed25-723-ic_fixture_feed25_723_01.md");
    const cardPath = join(dir, "cards", "opportunity", expectedFilename);
    const cardMd = readFileSync(cardPath, "utf8");
    assert.match(cardMd, /^---\ncard_id: "ic_fixture_feed25_723_01"/);
    assert.match(cardMd, /insight_type: "opportunity"/);
    assert.match(cardMd, /https:\/\/t\.me\/fixture_feed25\/723/);
    assert.match(cardMd, /project\/demo-research/);
    assert.equal(readdirSync(join(dir, "cards", "opportunity")).some((f) => f.endsWith(".tmp")), false);

    // 2. Test anti-hallucination filter in opportunity validator + mocked Neon radar synthesis
    const mockNeonFetch = async () => ({
      ok: true,
      json: async () => ({
        candidates: [
          {
            finishReason: "STOP",
            content: {
              parts: [
                {
                  text: JSON.stringify({
                    opportunities: [
                      {
                        title: "CayleyPy RapaportM2 Polymath & Kaggle Competition",
                        category: "ai4math_polymath",
                        deadline: "Ongoing (launch Dec 2 2026)",
                        prize_or_impact: "Kaggle prizes + top-venue co-authorship",
                        stack_fit: 10,
                        prize_impact: 9,
                        calendar_feasibility: 10,
                        verdict: "GO",
                        why_this_verdict: "Direct fit for RLVR + autonomous math agents.",
                        evidence_permalinks: ["https://t.me/fixture_feed25/723", "https://t.me/fixture_fake_hallucinated/999"],
                        external_urls: ["https://www.kaggle.com/competitions/cayley-py-rapaport-m-2-competition"],
                        starter_brief: [
                          "Register on Kaggle and pull CayleyPy baseline repo.",
                          "Wire deterministic Cayley graph verifier + beam/RLVR search on Colab Pro+.",
                          "Submit first baseline within 48h and compare path lengths vs leaderboard.",
                        ],
                      },
                      {
                        title: "Completely Hallucinated Fake Contest",
                        category: "hackathon",
                        deadline: "Never",
                        prize_or_impact: "$999M",
                        stack_fit: 10,
                        prize_impact: 10,
                        calendar_feasibility: 10,
                        verdict: "GO",
                        why_this_verdict: "Invented by LLM",
                        evidence_permalinks: ["https://t.me/fixture_nonexistent/1"],
                        external_urls: [],
                        starter_brief: ["Fake 1", "Fake 2", "Fake 3"],
                      },
                    ],
                  }),
                },
              ],
            },
          },
        ],
      }),
    });

    const oppRadar = await buildOpportunitiesRadar(store, dir, {
      days: 90,
      referenceDate: "2026-12-02",
      apiKey: "mock",
      fetchImpl: mockNeonFetch,
      nowMs: fixedNowMs,
    });
    assert.equal(oppRadar.goCount, 1);
    assert.equal(oppRadar.totalCount, 1); // Hallucinated item stripped!
    assert.deepEqual(oppRadar.goItems[0].evidence_permalinks, ["https://t.me/fixture_feed25/723"]);
    assert.equal(oppRadar.goItems[0].composite_score, 97);
    const oppMd = readFileSync(oppRadar.outPath, "utf8");
    assert.match(oppMd, /Agent-Ready Starter Briefs/);
    assert.doesNotMatch(oppMd, /Completely Hallucinated Fake Contest/);
    assert.doesNotMatch(oppMd, /fixture_fake_hallucinated/);

    // 3. Vacancies & Top Repos Radars
    const vacRadar = buildVacanciesAndSkillsRadar(store, dir, { days: 45, nowMs: fixedNowMs });
    assert.equal(vacRadar.hiringCardsCount, 1);
    assert.equal(vacRadar.postsCount, 1);
    const vacMd = readFileSync(vacRadar.outPath, "utf8");
    assert.match(vacMd, /RLVR \/ Post-Training/);
    assert.match(vacMd, /https:\/\/t\.me\/fixture_feed40\/510/);

    const repoRadar = buildTopReposAndToolsRadar(store, dir, { days: 60, nowMs: fixedNowMs });
    assert.equal(repoRadar.githubCount, 1); // cayleypy deduped across 2 channels; stale-repo excluded!
    assert.equal(repoRadar.arxivCount, 1);
    assert.equal(repoRadar.hfCount, 1);
    const repoMd = readFileSync(repoRadar.outPath, "utf8");
    assert.match(repoMd, /cayleypy\/cayleypy/);
    assert.match(repoMd, /2ch \/ 2src/);
    assert.doesNotMatch(repoMd, /stale-repo/);

    // 4. MOC.md
    const moc = renderMocMarkdown({
      stats: store.getStats(),
      exportedCards: exported,
      radarSummaries: {
        opportunities: { goCount: oppRadar.goCount, totalCount: oppRadar.totalCount },
        vacancies: { totalCount: vacRadar.totalCount },
        repos: { totalCount: repoRadar.totalCount },
      },
      generatedAt: "2026-12-02T20:00:00Z",
    });
    writeFileAtomic(join(dir, "MOC.md"), moc);
    assert.match(moc, /Contests & Opportunities Radar/);
    assert.match(moc, /cards\/opportunity\/index\.md/);
    assert.match(moc, /1 `GO` \/ 1 ranked/);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
    if (existsSync(TEST_WORK_ROOT) && readdirSync(TEST_WORK_ROOT).length === 0) {
      rmSync(TEST_WORK_ROOT, { recursive: true, force: true });
    }
  }
});
test("Living Truth migration is idempotent, preserves existing cards, and assigns sensible initial volatility", () => {
  const dir = makeWorkDir("living-truth-migrate");
  const dbPath = join(dir, "pre-living-truth.sqlite");
  try {
    // Seed a database WITH 'opportunity' support but WITHOUT the 6 Living Truth columns
    const raw = new DatabaseSync(dbPath);
    raw.exec(`
      CREATE TABLE sources (
        source_id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT UNIQUE,
        peer_id TEXT,
        title TEXT,
        source_kind TEXT NOT NULL,
        linked_discussion_slug TEXT,
        folder_tag TEXT,
        sync_mode TEXT NOT NULL DEFAULT 'http_s',
        tags_json TEXT NOT NULL DEFAULT '[]',
        last_synced_at TEXT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
      );
      CREATE TABLE posts (
        post_pk INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        msg_id INTEGER NOT NULL,
        permalink TEXT NOT NULL,
        posted_at TEXT,
        edited_at TEXT,
        author_name TEXT,
        author_handle TEXT,
        raw_text TEXT NOT NULL DEFAULT '',
        code_blocks_json TEXT NOT NULL DEFAULT '[]',
        has_media INTEGER NOT NULL DEFAULT 0,
        media_kind TEXT,
        media_caption TEXT,
        truncation_state TEXT NOT NULL DEFAULT 'complete',
        ingest_stage TEXT NOT NULL DEFAULT 'http_s',
        views INTEGER,
        comments_count_reported INTEGER,
        reply_to_msg_id INTEGER,
        forwarded_from TEXT,
        content_sha256 TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (source_id, msg_id)
      );
      CREATE TABLE comments (
        comment_pk INTEGER PRIMARY KEY AUTOINCREMENT,
        post_pk INTEGER NOT NULL REFERENCES posts(post_pk),
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        comment_msg_id INTEGER NOT NULL,
        discussion_peer_id TEXT,
        parent_comment_msg_id INTEGER,
        thread_depth INTEGER NOT NULL DEFAULT 0,
        permalink TEXT NOT NULL,
        posted_at TEXT,
        edited_at TEXT,
        author_name TEXT,
        author_handle TEXT,
        raw_text TEXT NOT NULL DEFAULT '',
        reply_quote_snippet TEXT,
        ingest_stage TEXT NOT NULL DEFAULT 'http_discussion',
        content_sha256 TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
        UNIQUE (post_pk, comment_msg_id)
      );
      CREATE TABLE insight_cards (
        card_id TEXT PRIMARY KEY,
        source_id INTEGER NOT NULL REFERENCES sources(source_id),
        post_pk INTEGER NOT NULL REFERENCES posts(post_pk),
        comment_pk INTEGER REFERENCES comments(comment_pk),
        insight_type TEXT NOT NULL CHECK (insight_type IN (
          'trick', 'tool', 'architecture', 'benchmark', 'workflow',
          'hiring-signal', 'mental-model', 'anti-pattern', 'opportunity'
        )),
        title TEXT NOT NULL,
        verbatim_quote TEXT NOT NULL,
        concrete_mechanism TEXT NOT NULL,
        original_permalink TEXT NOT NULL,
        linked_comments_json TEXT NOT NULL DEFAULT '[]',
        extracted_artifacts_json TEXT NOT NULL DEFAULT '[]',
        projects_json TEXT NOT NULL DEFAULT '[]',
        career_tracks_json TEXT NOT NULL DEFAULT '[]',
        actionability TEXT NOT NULL DEFAULT 'reference',
        why_it_matters TEXT NOT NULL DEFAULT '',
        signal_score INTEGER NOT NULL DEFAULT 50,
        model_used TEXT NOT NULL,
        trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY',
        extracted_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
      );
    `);
    raw.prepare(`INSERT INTO sources (slug, source_kind) VALUES ('fixture_feed05', 'channel')`).run();
    raw.prepare(`INSERT INTO posts (source_id, msg_id, permalink, posted_at, raw_text, content_sha256) VALUES (1, 10, 'https://t.me/fixture_feed05/10', '2026-11-20T10:00:00Z', 'Sample post text', 'h10')`).run();
    const ins = raw.prepare(`
      INSERT INTO insight_cards (card_id, source_id, post_pk, insight_type, title, verbatim_quote, concrete_mechanism, original_permalink, model_used)
      VALUES (?, 1, 1, ?, ?, 'verbatim quote sample text', 'concrete mechanism explaining exact system behavior in detail', 'https://t.me/fixture_feed05/10', 'gemini-4-hydrogen')
    `);
    ins.run("ic_fast_bench", "benchmark", "Benchmark Card");
    ins.run("ic_slow_arch", "architecture", "Architecture Card");
    ins.run("ic_found_mm", "mental-model", "Mental Model Card");
    ins.run("ic_found_ap", "anti-pattern", "Anti-Pattern Card");
    raw.close();

    // First open -> migrates columns & backfills volatility
    const store1 = openVault(dbPath);
    try {
      const byId = new Map(store1.listCards({ limit: 20 }).map((c) => [c.card_id, c]));
      assert.equal(byId.size, 4);
      assert.equal(byId.get("ic_fast_bench").volatility, "fast");
      assert.equal(byId.get("ic_fast_bench").truth_status, "active");
      assert.equal(byId.get("ic_fast_bench").use_count, 0);
      assert.equal(byId.get("ic_slow_arch").volatility, "slow");
      assert.equal(byId.get("ic_found_mm").volatility, "foundational");
      assert.equal(byId.get("ic_found_ap").volatility, "foundational");

      // Apply custom volatility override + use_count -> must survive a second openVault()!
      store1.updateCardTruth({ card_id: "ic_slow_arch", volatility: "foundational" });
      store1.recordCardUse("ic_fast_bench");
    } finally {
      store1.close();
    }

    // Second open -> idempotent no-op, preserves existing rows & overrides
    const store2 = openVault(dbPath);
    try {
      const arch = store2.getCardById("ic_slow_arch");
      const bench = store2.getCardById("ic_fast_bench");
      assert.equal(arch.volatility, "foundational");
      assert.equal(bench.use_count, 1);
      assert.ok(bench.last_used_at);
      assert.equal(defaultVolatilityForInsightType("opportunity"), "fast");
      assert.equal(defaultVolatilityForInsightType("workflow"), "slow");
      assert.equal(defaultVolatilityForInsightType("mental-model"), "foundational");
    } finally {
      store2.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
    if (existsSync(TEST_WORK_ROOT) && readdirSync(TEST_WORK_ROOT).length === 0) {
      rmSync(TEST_WORK_ROOT, { recursive: true, force: true });
    }
  }
});

test("archiveExpiredFastCards archives ONLY old unused fast cards; foundational cards are NEVER expired by age but CAN be contested/superseded", () => {
  const store = openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_feed05", source_kind: "channel", folder_tag: "AI" });
    const oldPost = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 101,
        permalink: "https://t.me/fixture_feed05/101",
        posted_at: "2026-01-10T10:00:00Z", // > 300 days old relative to Dec 2026
        raw_text: "Old post with foundational softmax assumptions and a temporary benchmark.",
      },
      "fixture_feed05"
    );
    const freshPost = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 202,
        permalink: "https://t.me/fixture_feed05/202",
        posted_at: "2026-12-01T10:00:00Z",
        raw_text: "New numerical precision bug in standard softmax/cross-entropy causes silent grokking failures.",
      },
      "fixture_feed05"
    );

    // 1. Old unused fast card -> SHOULD be archived
    store.upsertInsightCard(
      {
        card_id: "ic_old_fast_unused",
        source_id: src.source_id,
        post_pk: oldPost.post_pk,
        insight_type: "benchmark",
        title: "Old Ephemeral Benchmark",
        verbatim_quote: "temporary benchmark",
        concrete_mechanism: "Fast-volatility benchmark snapshot from early 2026 with zero recorded uses.",
        original_permalink: oldPost.permalink,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed05"
    );
    // 2. Old fast card WITH recorded use -> MUST NOT be archived
    store.upsertInsightCard(
      {
        card_id: "ic_old_fast_used",
        source_id: src.source_id,
        post_pk: oldPost.post_pk,
        insight_type: "tool",
        title: "Old Frequently Used Tool",
        verbatim_quote: "temporary benchmark",
        concrete_mechanism: "Fast-volatility tool card that was actively used via recordCardUse.",
        original_permalink: oldPost.permalink,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed05"
    );
    const usedRow1 = store.recordCardUse("ic_old_fast_used");
    const usedRow2 = store.recordCardUse("ic_old_fast_used");
    assert.equal(usedRow1.use_count, 1);
    assert.equal(usedRow2.use_count, 2);
    assert.ok(usedRow2.last_used_at);

    // 3. Old slow card -> MUST NOT be archived
    store.upsertInsightCard(
      {
        card_id: "ic_old_slow",
        source_id: src.source_id,
        post_pk: oldPost.post_pk,
        insight_type: "architecture",
        title: "Old Architecture Pattern",
        verbatim_quote: "foundational softmax assumptions",
        concrete_mechanism: "Slow-volatility architectural pattern exempt from 90-day fast archival.",
        original_permalink: oldPost.permalink,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed05"
    );
    // 4. Old foundational card -> MUST NOT be archived by age!
    store.upsertInsightCard(
      {
        card_id: "ic_old_foundational_softmax",
        source_id: src.source_id,
        post_pk: oldPost.post_pk,
        insight_type: "mental-model",
        title: "Standard Softmax Cross-Entropy Is Numerically Stable in BF16",
        verbatim_quote: "foundational softmax assumptions",
        concrete_mechanism: "Textbook mental model assuming standard PyTorch softmax cross-entropy avoids overflow/underflow drift.",
        original_permalink: oldPost.permalink,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed05"
    );
    // 5. Fresh evidence card exposing softmax numerical precision bug
    store.upsertInsightCard(
      {
        card_id: "ic_new_softmax_bug",
        source_id: src.source_id,
        post_pk: freshPost.post_pk,
        insight_type: "anti-pattern",
        title: "Numerical Precision Bugs in Standard Softmax/Cross-Entropy Break Grokking",
        verbatim_quote: "numerical precision bug in standard softmax/cross-entropy",
        concrete_mechanism: "Empirical proof that naive BF16/FP32 softmax-CE introduces gradient precision drift that stalls grokking.",
        original_permalink: freshPost.permalink,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed05"
    );

    const archiveRes = store.archiveExpiredFastCards({ nowMs: Date.parse("2026-12-03T00:00:00Z") });
    assert.equal(archiveRes.archivedCount, 1);
    assert.deepEqual(archiveRes.archivedCardIds, ["ic_old_fast_unused"]);

    assert.equal(store.getCardById("ic_old_fast_unused").truth_status, "archived");
    assert.equal(store.getCardById("ic_old_fast_used").truth_status, "active");
    assert.equal(store.getCardById("ic_old_slow").truth_status, "active");
    assert.equal(store.getCardById("ic_old_foundational_softmax").truth_status, "active");
    assert.equal(store.getCardById("ic_old_foundational_softmax").volatility, "foundational");

    // CRITICAL DOMAIN CATCH: Even foundational cards CAN be marked contested or superseded by verified evidence!
    const contested = store.updateCardTruth({
      card_id: "ic_old_foundational_softmax",
      truth_status: "contested",
      contested_by: [
        {
          card_id: "ic_new_softmax_bug",
          reason: "Standard softmax/CE exhibits BF16 numerical precision bugs affecting grokking.",
        },
      ],
    });
    assert.equal(contested.truth_status, "contested");
    assert.equal(contested.volatility, "foundational");
    assert.match(contested.contested_by, /ic_new_softmax_bug/);

    // And foundational card CAN also be superseded by verified replacement card!
    const superseded = store.updateCardTruth({
      card_id: "ic_old_foundational_softmax",
      truth_status: "superseded",
      superseded_by: "ic_new_softmax_bug",
    });
    assert.equal(superseded.truth_status, "superseded");
    assert.equal(superseded.superseded_by, "ic_new_softmax_bug");
    assert.equal(superseded.volatility, "foundational");

    // DB-level anti-hallucination: nonexistent card_id in contested_by / superseded_by throws!
    assert.throws(
      () => store.updateCardTruth({ card_id: "ic_old_slow", truth_status: "superseded", superseded_by: "ic_does_not_exist" }),
      /INVALID_SUPERSEDED_BY_CARD_ID/
    );
    assert.throws(
      () =>
        store.updateCardTruth({
          card_id: "ic_old_slow",
          truth_status: "contested",
          contested_by: [{ card_id: "ic_hallucinated_999", reason: "fake" }],
        }),
      /INVALID_CONTESTED_BY_CARD_ID/
    );
  } finally {
    store.close();
  }
});

test("Consensus anti-hallucination validator rejects non-existent card_ids, enforces strong model, and writes consensus sheets + MOC links", async () => {
  const dir = makeWorkDir("consensus-e2e");
  const store = openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_feed19", source_kind: "channel", folder_tag: "AI" });
    const p1 = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 1001,
        permalink: "https://t.me/fixture_feed19/1001",
        posted_at: "2026-11-20T10:00:00Z",
        raw_text: "GRPO with reasoning traces is the default post-training recipe for decision and verifier tasks.",
      },
      "fixture_feed19"
    );
    const p2 = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 11361,
        permalink: "https://t.me/fixture_feed19/11361",
        posted_at: "2026-12-02T10:00:00Z",
        raw_text: "Plain SFT outperforms GRPO-with-reasoning at ~6x lower cost on decision tasks using Brier loss.",
      },
      "fixture_feed19"
    );

    store.upsertInsightCard(
      {
        card_id: "ic_grpo_foundational",
        source_id: src.source_id,
        post_pk: p1.post_pk,
        insight_type: "mental-model",
        volatility: "foundational",
        title: "GRPO Reasoning Traces Beat SFT Across Post-Training Tasks",
        verbatim_quote: "GRPO with reasoning traces is the default post-training recipe",
        concrete_mechanism: "Assumes GRPO online RL with chain-of-thought reasoning strictly beats plain SFT on decision and classification tasks.",
        original_permalink: p1.permalink,
        career_tracks: ["rlvr_post_training"],
        signal_score: 80,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed19"
    );
    store.upsertInsightCard(
      {
        card_id: "ic_sft_rebuttal",
        source_id: src.source_id,
        post_pk: p2.post_pk,
        insight_type: "anti-pattern",
        volatility: "foundational",
        title: "Plain SFT Outperforms GRPO-with-Reasoning at 6x Lower Cost on Decision Tasks",
        verbatim_quote: "Plain SFT outperforms GRPO-with-reasoning at ~6x lower cost",
        concrete_mechanism: "Empirical ablation on T-Decision-1 shows plain SFT + Brier loss beats GRPO-with-reasoning while costing 6x less compute.",
        original_permalink: p2.permalink,
        career_tracks: ["rlvr_post_training"],
        signal_score: 88,
        model_used: "gemini-4-hydrogen",
      },
      "fixture_feed19"
    );

    // 1. Direct validator unit check: rejects nonexistent card_ids and self-references
    const validated = validateConsensusAudit(
      {
        executive_summary: "SFT challenges GRPO on decision tasks.",
        current_consensus: [
          { claim: "Valid claim backed by verified card", confidence: "high", supporting_card_ids: ["ic_sft_rebuttal", "ic_fake_000"] },
          { claim: "Completely ungrounded hallucinated claim", confidence: "high", supporting_card_ids: ["ic_hallucinated_1"] },
        ],
        active_contradictions: [
          {
            tension: "SFT vs GRPO on decision tasks",
            explanation: "Empirical 6x cost reduction with higher accuracy via plain SFT + Brier loss.",
            contested_card_id: "ic_grpo_foundational",
            contesting_card_ids: ["ic_sft_rebuttal", "ic_nonexistent_2"],
            affects_foundational: true,
          },
          {
            tension: "Hallucinated contradiction",
            explanation: "Should be dropped because contested_card_id does not exist.",
            contested_card_id: "ic_ghost_999",
            contesting_card_ids: ["ic_sft_rebuttal"],
          },
        ],
        recently_superseded: [
          { superseded_card_id: "ic_grpo_foundational", superseded_by_card_id: "ic_hallucinated_new", reason: "fake" },
          { superseded_card_id: "ic_grpo_foundational", superseded_by_card_id: "ic_grpo_foundational", reason: "self" },
        ],
        card_updates: [
          {
            card_id: "ic_nonexistent_update",
            truth_status: "contested",
            contested_by: [{ card_id: "ic_sft_rebuttal", reason: "nope" }],
          },
          {
            card_id: "ic_sft_rebuttal",
            truth_status: "contested",
            contested_by: [{ card_id: "ic_fake_only", reason: "must be rejected!" }],
          },
        ],
      },
      new Set(["ic_grpo_foundational", "ic_sft_rebuttal"])
    );
    assert.equal(validated.current_consensus.length, 1);
    assert.deepEqual(validated.current_consensus[0].supporting_card_ids, ["ic_sft_rebuttal"]);
    assert.equal(validated.active_contradictions.length, 1);
    assert.deepEqual(validated.active_contradictions[0].contesting_card_ids, ["ic_sft_rebuttal"]);
    assert.equal(validated.recently_superseded.length, 0);
    // Only ic_grpo_foundational should be reconciled into card_updates (NOT ic_sft_rebuttal or nonexistent!)
    assert.equal(validated.card_updates.length, 1);
    assert.equal(validated.card_updates[0].card_id, "ic_grpo_foundational");
    assert.equal(validated.card_updates[0].truth_status, "contested");
    assert.ok(validated.rejected_references.length >= 6);

    // 2. Refuse weak gemini-4-hydrogen model for consensus
    await assert.rejects(
      () => auditTopicConsensus(CONSENSUS_TOPICS[0], store.listCards({ limit: 10 }), { model: GEMINI_MODELS.extract }),
      /CONSENSUS_REQUIRES_STRONG_MODEL/
    );

    // 3. Full mocked gemini-4-neon consensus pass -> updates DB, writes consensus/<topic>.md, exports card frontmatter & MOC links
    const mockNeonFetch = async (url) => {
      assert.match(String(url), /gemini-4-neon:generateContent/);
      return {
        ok: true,
        json: async () => ({
          candidates: [
            {
              finishReason: "STOP",
              content: {
                parts: [
                  {
                    text: JSON.stringify({
                      topic_slug: "rlvr-and-post-training",
                      executive_summary: "На decision-задачах plain SFT + Brier loss бьёт GRPO с reasoning в 6x дешевле.",
                      current_consensus: [
                        {
                          claim: "Для single-pass decision-задач plain SFT превосходит GRPO-with-reasoning при 6x меньшей стоимости.",
                          confidence: "high",
                          supporting_card_ids: ["ic_sft_rebuttal"],
                        },
                      ],
                      active_contradictions: [
                        {
                          tension: "SFT vs GRPO-with-Reasoning на decision-задачах",
                          explanation: "Эмпирические замеры T-Decision-1 опровергают универсальное превосходство GRPO над SFT.",
                          contested_card_id: "ic_grpo_foundational",
                          contesting_card_ids: ["ic_sft_rebuttal"],
                          affects_foundational: true,
                        },
                      ],
                      recently_superseded: [],
                      card_updates: [
                        {
                          card_id: "ic_grpo_foundational",
                          truth_status: "contested",
                          volatility: "foundational",
                          superseded_by: null,
                          contested_by: [
                            {
                              card_id: "ic_sft_rebuttal",
                              reason: "Plain SFT + Brier loss beat GRPO-with-reasoning at 6x lower cost on decision tasks.",
                            },
                          ],
                        },
                      ],
                    }),
                  },
                ],
              },
            },
          ],
        }),
      };
    };

    const grouped = groupCardsByTopic(store.listCards({ limit: 20 }));
    assert.equal(grouped.get("rlvr-and-post-training").length, 2);

    const consRes = await runConsensusRevision(store, dir, {
      model: GEMINI_MODELS.synthesize,
      nowMs: Date.parse("2026-12-03T02:00:00Z"),
      apiKey: "mock",
      fetchImpl: mockNeonFetch,
    });

    assert.equal(consRes.modelUsed, GEMINI_MODELS.synthesize);
    assert.equal(consRes.appliedUpdates.length, 1);
    const updatedFoundational = store.getCardById("ic_grpo_foundational");
    assert.equal(updatedFoundational.truth_status, "contested");
    assert.equal(updatedFoundational.volatility, "foundational");

    const rlvrSheet = readFileSync(join(dir, "consensus", "rlvr-and-post-training.md"), "utf8");
    assert.match(rlvrSheet, /^---\ntopic: "rlvr-and-post-training"/);
    assert.match(rlvrSheet, /foundational_contested_count: 1/);
    assert.match(rlvrSheet, /## Current Consensus/);
    assert.match(rlvrSheet, /## Active Contradictions & Caveats/);
    assert.match(rlvrSheet, /\[FOUNDATIONAL CAVEAT\]/);
    assert.match(rlvrSheet, /## Recently Superseded/);
    assert.match(rlvrSheet, /## Verified Clickable Sources/);
    assert.match(rlvrSheet, /https:\/\/t\.me\/fixture_feed19\/11361/);

    // Verify exported card markdown displays truth_status & volatility in frontmatter
    const exported = exportCardsTree(store, dir);
    const cardMd = readFileSync(
      join(dir, "cards", "mental-model", "fixture_feed19-1001-ic_grpo_foundational.md"),
      "utf8"
    );
    assert.match(cardMd, /truth_status: "contested"/);
    assert.match(cardMd, /volatility: "foundational"/);
    assert.match(cardMd, /\[!WARNING\] Contested Card/);

    // Verify MOC links consensus sheets and loads persisted summary cleanly
    const loadedSummaries = loadExistingConsensusSummary(dir);
    assert.equal(loadedSummaries.length, 4);
    const moc = renderMocMarkdown({
      stats: store.getStats(),
      exportedCards: exported,
      consensusSummaries: loadedSummaries,
      generatedAt: "2026-12-03T02:00:00Z",
    });
    assert.match(moc, /## Living Truth Consensus/);
    assert.match(moc, /consensus\/rlvr-and-post-training\.md/);
    assert.match(moc, /1 contested/);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
    if (existsSync(TEST_WORK_ROOT) && readdirSync(TEST_WORK_ROOT).length === 0) {
      rmSync(TEST_WORK_ROOT, { recursive: true, force: true });
    }
  }
});


test("vacancies radar enforces 14d recency, excludes 2025 and non-ML noise, sorts newest first, and emits JSON", () => {
  const dir = makeWorkDir("vacancies-14d-strict");
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  try {
    const fixedNowMs = Date.parse("2026-12-08T06:00:00Z");
    const sYa = store.upsertSource({ slug: "fixture_feed39", source_kind: "channel", folder_tag: "AI", tags: ["jobs"] });
    const sDj = store.upsertSource({ slug: "fixture_feed08", source_kind: "channel", folder_tag: "AI", tags: ["jobs"] });

    // Stale 2025 vacancy -> must be excluded
    store.upsertPost({
      source_id: sDj.source_id, msg_id: 1, permalink: "https://t.me/fixture_feed22/125",
      posted_at: "2025-12-29T09:41:46Z",
      raw_text: "#job Вакансия: Middle Data Scientist, NLP, LLM, PyTorch, RAG, удалённо, зарплата 300k.",
    }, "fixture_feed08");
    // Stale 30d vacancy -> must be excluded under 14d window
    store.upsertPost({
      source_id: sYa.source_id, msg_id: 2, permalink: "https://t.me/fixture_feed39/6000",
      posted_at: "2026-11-01T10:00:00Z",
      raw_text: "Вакансия Senior ML Engineer в команду LLM агентов и RAG, PyTorch + vLLM.",
    }, "fixture_feed39");
    // Non-ML roles & meetup noise -> must be excluded
    store.upsertPost({
      source_id: sYa.source_id, msg_id: 3, permalink: "https://t.me/fixture_feed39/6219",
      posted_at: "2026-12-07T10:00:00Z",
      raw_text: "SRE-инженер в Финтех. Ищем инженера надежности, LLM инструменты приветствуются, откликнуться можно на сайте.",
    }, "fixture_feed39");
    store.upsertPost({
      source_id: sDj.source_id, msg_id: 4, permalink: "https://t.me/fixture_feed08/2863",
      posted_at: "2026-12-06T10:00:00Z",
      raw_text: "Главный дата-инженер — Альфа-Банк. Вакансия: витрины данных для AI-агентов и ML, Airflow, Kafka.",
    }, "fixture_feed08");
    store.upsertPost({
      source_id: sYa.source_id, msg_id: 5, permalink: "https://t.me/fixture_feed40/506",
      posted_at: "2026-12-07T09:00:00Z",
      raw_text: "Что обсуждали на CIKM в Риме — наша команда ML и RecSys делится впечатлениями с конференции и митапа.",
    }, "fixture_feed39");
    // Valid fresh ML vacancies -> must be included newest-first
    store.upsertPost({
      source_id: sYa.source_id, msg_id: 6, permalink: "https://t.me/fixture_feed39/6211",
      posted_at: "2026-12-01T10:00:00Z",
      raw_text: "LLM-разработчик персонализации в Плюс Фантех. Ищем инженера строить память LLM и RAG для AI-агентов, Python.",
    }, "fixture_feed39");
    store.upsertPost({
      source_id: sYa.source_id, msg_id: 7, permalink: "https://t.me/fixture_feed39/6227",
      posted_at: "2026-12-07T12:00:00Z",
      raw_text: "Яндекс. Старший ML-разработчик в команду масштабирования детектора. Ищем Senior ML Engineer, PyTorch, scaling laws.",
    }, "fixture_feed39");

    const res = buildVacanciesAndSkillsRadar(store, dir, { days: 14, nowMs: fixedNowMs });
    assert.equal(res.postsCount, 2);
    const json = JSON.parse(readFileSync(res.jsonPath, "utf8"));
    assert.equal(json.schema, "second-brain.vacancies.v1");
    assert.equal(json.window_days, 14);
    assert.deepEqual(json.items.map((x) => x.url), [
      "https://t.me/fixture_feed39/6227",
      "https://t.me/fixture_feed39/6211",
    ]);
    assert.equal(json.items[0].company, "Яндекс");
    assert.equal(json.items[0].date, "2026-12-07");
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("morning-brief validator enforces verified ref_id allowlist and renders concise Russian markdown", async () => {
  const { validateMorningBriefPayload, renderMorningBriefMarkdown } = await import("../src/second-brain/morning-brief.mjs");
  const refMap = new Map([
    ["P1", { url: "https://t.me/fixture_feed07/868", source: "fixture_feed07", date: "2026-12-07", kind: "post" }],
    ["C1", { url: "https://t.me/fixture_feed21/110204", source: "fixture_feed21", date: "2026-12-07", kind: "comment" }],
    ["V1", { url: "https://t.me/fixture_feed39/6211", source: "fixture_feed39", date: "2026-12-01", kind: "vacancy", company: "Яндекс", role: "LLM-разработчик" }],
  ]);
  const brief = validateMorningBriefPayload(
    {
      updates: [
        { title: "Qwen 4 NVFP4", summary: "52 ток/с и 1M контекста.", caveat: "есть баги", ref_id: "P1" },
        { title: "Hallucinated item", summary: "Must be dropped", ref_id: "P999" },
      ],
      insights: [],
      comments: [{ topic: "Налог харнесов", summary: "Медианный налог 1.33x.", ref_id: "C1" }],
      vacancies: [{ company: "Яндекс", role: "LLM-разработчик", essence: "RAG для Плюса", ref_id: "V1" }],
      opportunities: [],
    },
    refMap,
    { referenceDate: "2026-12-08", modelUsed: "gemini-4-neon" },
  );
  assert.equal(brief.updates.length, 1);
  assert.equal(brief.updates[0].url, "https://t.me/fixture_feed07/868");
  assert.equal(brief.comments.length, 1);
  assert.equal(brief.vacancies.length, 1);
  const md = renderMorningBriefMarkdown(brief);
  assert.match(md, /Обновы продуктов и моделей/u);
  assert.match(md, /Ценные комменты из чатов/u);
  assert.match(md, /Вакансии ML\/LLM/u);
  assert.doesNotMatch(md, /Hallucinated/u);
});
