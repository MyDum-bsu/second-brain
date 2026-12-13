import { messageRef } from "./telegram-fixtures.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import * as storeMod from "../src/vault/store.mjs";
import { openVault, buildVectorIndex, scanVectorIndex } from "../src/vault/store.mjs";
import { runHybridQuery, collapseCanonicalCards } from "../src/intelligence/extractor.mjs";

function makeTempVault() {
  const dir = mkdtempSync(join(tmpdir(), "pi-public-only-"));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  return {
    store,
    cleanup() {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

function makeMockEmbedFetch(vector) {
  return async () => ({
    ok: true,
    status: 200,
    async json() {
      return { embedding: { values: vector } };
    },
    async text() {
      return JSON.stringify({ embedding: { values: vector } });
    },
  });
}

function seedCard(store, {
  card_id,
  source_id,
  post_pk,
  comment_pk = null,
  slug,
  title,
  quote,
  mechanism,
  permalink,
  signal_score = 80,
}) {
  return store.upsertInsightCard(
    {
      card_id,
      source_id,
      post_pk,
      comment_pk,
      insight_type: "architecture",
      title,
      verbatim_quote: quote,
      concrete_mechanism: mechanism,
      original_permalink: permalink,
      signal_score,
      model_used: "gemini-4-neon",
    },
    slug
  );
}

test("publicOnly excludes peer_*, private_chat, discussion_group, and ideas across FTS, vector, hybrid, and runHybridQuery while preserving public TG + SHAD + shad-open + handbook", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "quasar_provenance_token";
    const vec = [1, 0, 0, 0];
    const ts = "2026-12-08T10:00:00.000Z";

    const publicSources = [
      store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" }),
      store.upsertSource({ slug: "fixture_ml_public_group", source_kind: "supergroup", folder_tag: "AI" }),
      store.upsertSource({ slug: "shad_lectures", source_kind: "channel", folder_tag: "SHAD" }),
      store.upsertSource({ slug: "shad-open/ai_agents_course", source_kind: "channel", folder_tag: "shad_open_repo" }),
      store.upsertSource({ slug: "handbook/ml", source_kind: "channel", folder_tag: "yandex_handbook" }),
      store.upsertSource({ slug: "fixture_shad_syllabus_2026", source_kind: "channel", folder_tag: "shad_syllabus" }),
      // Must NOT be falsely excluded by unescaped SQL LIKE wildcard on '_'
      store.upsertSource({ slug: "peerless_fixture", source_kind: "channel", folder_tag: "AI" }),
    ];

    const privateSources = [
      store.upsertSource({ slug: "peer_800", source_kind: "channel", folder_tag: "AI" }),
      store.upsertSource({ slug: "PEER_811", source_kind: "supergroup", folder_tag: "AI" }),
      store.upsertSource({ slug: "secret_friend_dm", source_kind: "private_chat", folder_tag: "AI" }),
      store.upsertSource({ slug: "fixture_chan_discussion", source_kind: "discussion_group", folder_tag: "AI" }),
    ];

    const expectedPublicSlugs = new Set(publicSources.map((s) => s.slug));
    const forbiddenSlugs = new Set(privateSources.map((s) => s.slug));

    let msgSeq = 1;
    for (const src of [...publicSources, ...privateSources]) {
      const msgId = msgSeq++;
      const permalink = src.slug.toLowerCase().startsWith("peer_")
        ? messageRef(src.slug.slice(5), msgId)
        : `https://t.me/${src.slug}/${msgId}`;
      const post = store.upsertPost(
        {
          source_id: src.source_id,
          msg_id: msgId,
          permalink,
          posted_at: ts,
          raw_text: `Technical note about ${probeTerm} from ${src.slug} with enough detail for retrieval verification.`,
        },
        src.slug
      );
      store.upsertEmbedding({
        entity_key: `post:${post.post_pk}`,
        doc_kind: "post",
        doc_pk: post.post_pk,
        values: vec,
        content_sha256: post.content_sha256,
      });

      const card = seedCard(store, {
        card_id: `ic_${msgId}`,
        source_id: src.source_id,
        post_pk: post.post_pk,
        slug: src.slug,
        title: `Card ${probeTerm} for ${src.slug}`,
        quote: `Technical note about ${probeTerm} from ${src.slug}`,
        mechanism: `Concrete ${probeTerm} mechanism recorded for ${src.slug} provenance verification test.`,
        permalink,
      });
      store.upsertEmbedding({
        entity_key: `card:${card.card_id}`,
        doc_kind: "card",
        doc_pk: card.card_id,
        values: vec,
        content_sha256: `sha_${card.card_id}`,
      });
    }

    // Add a private Idea Vault entry matching the same probeTerm
    store.addIdea({
      title: `Private idea ${probeTerm}`,
      verbatim_text: `Personal note with ${probeTerm} that must never leak in publicOnly mode.`,
      project_slug: "general",
    });

    // Backward-compatible default (publicOnly omitted / false) returns private + public + ideas
    const defaultFts = store.searchFts(probeTerm, { limit: 50 });
    assert.ok(defaultFts.some((r) => forbiddenSlugs.has(r.source_slug)), "default FTS must keep private rows");
    assert.ok(defaultFts.some((r) => r.doc_kind === "idea"), "default FTS must keep ideas");

    // 1) FTS5 with publicOnly: true
    const pubFts = store.searchFts(probeTerm, { limit: 50, publicOnly: true });
    assert.ok(pubFts.length > 0);
    for (const row of pubFts) {
      assert.ok(expectedPublicSlugs.has(row.source_slug), `unexpected FTS slug under publicOnly: ${row.source_slug}`);
      assert.notEqual(row.doc_kind, "idea");
    }
    const ftsSlugs = new Set(pubFts.map((r) => r.source_slug));
    for (const slug of expectedPublicSlugs) {
      assert.ok(ftsSlugs.has(slug), `public source missing from publicOnly FTS: ${slug}`);
    }

    // 2) Exact vector search with publicOnly: true (including perCorpusQuota branch)
    const pubVec = store.searchVectors(vec, { limit: 50, publicOnly: true, perCorpusQuota: 2 });
    assert.equal(pubVec.length, publicSources.length * 2, "must return all public posts + cards and zero private vectors");
    for (const hit of pubVec) {
      const hydrated = store.hydrateEntity(hit, { publicOnly: true });
      assert.ok(hydrated, `public vector hit must hydrate: ${hit.entity_key}`);
      assert.ok(expectedPublicSlugs.has(hydrated.source_slug), `private vector leaked: ${hydrated.source_slug}`);
    }

    // Repeated invocation with publicOnly: false then true ensures shared cache does not bleed state
    const allVec = store.searchVectors(vec, { limit: 50, publicOnly: false });
    assert.equal(allVec.length, (publicSources.length + privateSources.length) * 2);
    const pubVecAgain = store.searchVectors(vec, { limit: 50, publicOnly: true });
    assert.equal(pubVecAgain.length, publicSources.length * 2);

    // 3) hybridSearch with publicOnly: true
    const pubHybrid = store.hybridSearch(probeTerm, vec, {
      limit: 50,
      minCosine: 0.5,
      publicOnly: true,
      perCorpusQuota: 2,
    });
    assert.equal(pubHybrid.length, publicSources.length * 2);
    for (const hit of pubHybrid) {
      assert.ok(expectedPublicSlugs.has(hit.source_slug), `private hit leaked in hybridSearch: ${hit.source_slug}`);
    }

    // Explicitly requesting a private sourceSlug with publicOnly: true must fail closed
    assert.deepEqual(
      store.hybridSearch(probeTerm, vec, { limit: 10, sourceSlug: "peer_800", publicOnly: true }),
      []
    );
    assert.deepEqual(
      store.hybridSearch(probeTerm, vec, { limit: 10, sourceSlug: "secret_friend_dm", publicOnly: true }),
      []
    );

    // 4) runHybridQuery (hybrid mode with mock embed fetch)
    const queryRes = await runHybridQuery(store, probeTerm, {
      top: 50,
      mode: "hybrid",
      minCosine: 0.5,
      mmrEnabled: false,
      publicOnly: true,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.equal(queryRes.mode, "hybrid");
    assert.equal(queryRes.public_only, true);
    assert.equal(queryRes.hits.length, publicSources.length * 2);
    for (const hit of queryRes.hits) {
      assert.ok(expectedPublicSlugs.has(hit.source_slug), `private hit leaked in runHybridQuery: ${hit.source_slug}`);
    }
  } finally {
    cleanup();
  }
});

test("fail-closed comment_pk provenance excludes public cards backed by private or orphaned comments in FTS, vector search, hydration, and runHybridQuery", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "comment_provenance_alpha";
    const vec = [0, 1, 0, 0];
    const ts = "2026-12-08T12:00:00.000Z";

    const pubSrc = store.upsertSource({ slug: "fixture_public_chan", source_kind: "channel", folder_tag: "AI" });
    const privDmSrc = store.upsertSource({ slug: "fixture_private_dm_src", source_kind: "private_chat", folder_tag: "AI" });
    const privPeerSrc = store.upsertSource({ slug: "peer_888", source_kind: "supergroup", folder_tag: "AI" });

    const pubPost = store.upsertPost(
      {
        source_id: pubSrc.source_id,
        msg_id: 10,
        permalink: "https://t.me/fixture_public_chan/10",
        posted_at: ts,
        raw_text: `Public post discussing ${probeTerm} in detail.`,
      },
      pubSrc.slug
    );
    const privPost = store.upsertPost(
      {
        source_id: privDmSrc.source_id,
        msg_id: 11,
        permalink: "https://t.me/fixture_private_dm_src/11",
        posted_at: ts,
        raw_text: `Private DM post discussing ${probeTerm} in detail.`,
      },
      privDmSrc.slug
    );

    const pubComment = store.upsertComment(
      {
        post_pk: pubPost.post_pk,
        source_id: pubSrc.source_id,
        comment_msg_id: 101,
        permalink: "https://t.me/fixture_public_chan/10?comment=101",
        posted_at: ts,
        raw_text: `Public comment on ${probeTerm}.`,
      },
      pubSrc.slug
    );
    const privDmComment = store.upsertComment(
      {
        post_pk: pubPost.post_pk,
        source_id: privDmSrc.source_id,
        comment_msg_id: 102,
        permalink: "https://t.me/fixture_private_dm_src/10?comment=102",
        posted_at: ts,
        raw_text: `Private DM comment on ${probeTerm}.`,
      },
      privDmSrc.slug
    );
    const privPeerComment = store.upsertComment(
      {
        post_pk: pubPost.post_pk,
        source_id: privPeerSrc.source_id,
        comment_msg_id: 103,
        permalink: messageRef(888, 10) + "?comment=103",
        posted_at: ts,
        raw_text: `Private peer comment on ${probeTerm}.`,
      },
      privPeerSrc.slug
    );

    const cards = [
      seedCard(store, {
        card_id: "ic_null_comment",
        source_id: pubSrc.source_id,
        post_pk: pubPost.post_pk,
        comment_pk: null,
        slug: pubSrc.slug,
        title: `Null comment card ${probeTerm}`,
        quote: `Public post discussing ${probeTerm} in detail.`,
        mechanism: `Card without comment_pk for ${probeTerm} must remain public.`,
        permalink: pubPost.permalink,
      }),
      seedCard(store, {
        card_id: "ic_pub_comment",
        source_id: pubSrc.source_id,
        post_pk: pubPost.post_pk,
        comment_pk: pubComment.comment_pk,
        slug: pubSrc.slug,
        title: `Public comment card ${probeTerm}`,
        quote: `Public comment on ${probeTerm}.`,
        mechanism: `Card backed by public comment_pk for ${probeTerm} must remain public.`,
        permalink: pubComment.permalink,
      }),
      seedCard(store, {
        card_id: "ic_priv_dm_comment",
        source_id: pubSrc.source_id,
        post_pk: pubPost.post_pk,
        comment_pk: privDmComment.comment_pk,
        slug: pubSrc.slug,
        title: `Private DM comment card ${probeTerm}`,
        quote: `Private DM comment on ${probeTerm}.`,
        mechanism: `Card backed by private_chat comment_pk for ${probeTerm} must be excluded.`,
        permalink: privDmComment.permalink,
      }),
      seedCard(store, {
        card_id: "ic_priv_peer_comment",
        source_id: pubSrc.source_id,
        post_pk: pubPost.post_pk,
        comment_pk: privPeerComment.comment_pk,
        slug: pubSrc.slug,
        title: `Private peer comment card ${probeTerm}`,
        quote: `Private peer comment on ${probeTerm}.`,
        mechanism: `Card backed by peer_* comment_pk for ${probeTerm} must be excluded.`,
        permalink: privPeerComment.permalink,
      }),
      seedCard(store, {
        card_id: "ic_priv_post_card",
        source_id: pubSrc.source_id,
        post_pk: privPost.post_pk,
        comment_pk: null,
        slug: pubSrc.slug,
        title: `Private post card ${probeTerm}`,
        quote: `Private DM post discussing ${probeTerm} in detail.`,
        mechanism: `Public-source card backed by private post_pk for ${probeTerm} must be excluded.`,
        permalink: privPost.permalink,
      }),
    ];

    // Insert a card with an orphaned (missing) comment_pk while FK checks are disabled
    store.db.exec("PRAGMA foreign_keys = OFF;");
    try {
      cards.push(
        seedCard(store, {
          card_id: "ic_orphan_comment",
          source_id: pubSrc.source_id,
          post_pk: pubPost.post_pk,
          comment_pk: 999999,
          slug: pubSrc.slug,
          title: `Orphaned comment card ${probeTerm}`,
          quote: `Public post discussing ${probeTerm} in detail.`,
          mechanism: `Card backed by missing comment_pk for ${probeTerm} must fail closed.`,
          permalink: pubPost.permalink,
        })
      );
    } finally {
      store.db.exec("PRAGMA foreign_keys = ON;");
    }

    for (const c of cards) {
      store.upsertEmbedding({
        entity_key: `card:${c.card_id}`,
        doc_kind: "card",
        doc_pk: c.card_id,
        values: vec,
        content_sha256: `sha_${c.card_id}`,
      });
    }

    const allowedIds = ["ic_null_comment", "ic_pub_comment"];
    const excludedIds = [
      "ic_priv_dm_comment",
      "ic_priv_peer_comment",
      "ic_priv_post_card",
      "ic_orphan_comment",
    ];

    // FTS5
    const ftsPub = store.searchFts(probeTerm, { docKinds: ["card"], limit: 20, publicOnly: true });
    assert.deepEqual(ftsPub.map((r) => r.entity_key).sort(), allowedIds.map((id) => `card:${id}`).sort());
    const ftsAll = store.searchFts(probeTerm, { docKinds: ["card"], limit: 20, publicOnly: false });
    assert.equal(ftsAll.length, cards.length);

    // Vector search
    const vecPub = store.searchVectors(vec, { docKinds: ["card"], limit: 20, publicOnly: true });
    assert.deepEqual(vecPub.map((r) => r.entity_key).sort(), allowedIds.map((id) => `card:${id}`).sort());
    const vecAll = store.searchVectors(vec, { docKinds: ["card"], limit: 20, publicOnly: false });
    assert.equal(vecAll.length, cards.length);

    // Direct hydration
    for (const id of allowedIds) {
      const h = store.hydrateEntity({ entity_key: `card:${id}`, doc_kind: "card" }, { publicOnly: true });
      assert.equal(h?.card_id, id);
    }
    for (const id of excludedIds) {
      const hPub = store.hydrateEntity({ entity_key: `card:${id}`, doc_kind: "card" }, { publicOnly: true });
      assert.equal(hPub, null, `hydrateEntity(publicOnly:true) must exclude ${id}`);
      const hAll = store.hydrateEntity({ entity_key: `card:${id}`, doc_kind: "card" }, { publicOnly: false });
      assert.equal(hAll?.card_id, id, `hydrateEntity(publicOnly:false) must still return ${id}`);
    }

    // Hybrid search + runHybridQuery
    const hybridPub = store.hybridSearch(probeTerm, vec, { docKinds: ["card"], limit: 20, minCosine: 0.5, publicOnly: true });
    assert.deepEqual(hybridPub.map((r) => r.card_id).sort(), allowedIds.sort());

    const runPub = await runHybridQuery(store, probeTerm, {
      top: 20,
      mode: "hybrid",
      docKinds: ["card"],
      minCosine: 0.5,
      mmrEnabled: false,
      publicOnly: true,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.equal(runPub.mode, "hybrid");
    assert.deepEqual(runPub.hits.map((r) => r.card_id).sort(), allowedIds.sort());

    const runAll = await runHybridQuery(store, probeTerm, {
      top: 20,
      mode: "hybrid",
      docKinds: ["card"],
      minCosine: 0.5,
      mmrEnabled: false,
      publicOnly: false,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.equal(runAll.mode, "hybrid");
    assert.equal(runAll.hits.length, cards.length);

    // Direct buildVectorIndex + scanVectorIndex fail-closed when is_public is 0 or omitted
    const directIdx = buildVectorIndex([
      { entity_key: "card:pub", doc_kind: "card", doc_pk: "pub", vector: new Float32Array([1, 0]), is_public: 1 },
      { entity_key: "card:priv", doc_kind: "card", doc_pk: "priv", vector: new Float32Array([1, 0]), is_public: 0 },
      { entity_key: "card:unset", doc_kind: "card", doc_pk: "unset", vector: new Float32Array([1, 0]) },
    ]);
    assert.deepEqual(
      scanVectorIndex(directIdx, [1, 0], { limit: 10, publicOnly: true }).map((h) => h.entity_key),
      ["card:pub"]
    );
    assert.equal(scanVectorIndex(directIdx, [1, 0], { limit: 10, publicOnly: false }).length, 3);
  } finally {
    cleanup();
  }
});

test("publicOnly strips private peer_*, private_chat, /c/ permalink, and private-comment evidence_sources and blocks private canonical card hydration", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "evidence_strip_gamma";
    const vec = [0, 0, 1, 0];
    const ts = "2026-12-08T15:00:00.000Z";

    const pubSrc = store.upsertSource({ slug: "fixture_public_ml", source_kind: "channel", folder_tag: "AI" });
    const dmSrc = store.upsertSource({ slug: "fixture_dm_colleague", source_kind: "private_chat", folder_tag: "AI" });
    const peerSrc = store.upsertSource({ slug: "peer_877", source_kind: "supergroup", folder_tag: "AI" });

    const pubPost = store.upsertPost(
      { source_id: pubSrc.source_id, msg_id: 1, permalink: "https://t.me/fixture_public_ml/1", posted_at: ts, raw_text: `Public ${probeTerm} discussion.` },
      pubSrc.slug
    );
    const peerPost = store.upsertPost(
      { source_id: peerSrc.source_id, msg_id: 2, permalink: messageRef(877, 2), posted_at: ts, raw_text: `Private ${probeTerm} discussion.` },
      peerSrc.slug
    );
    const privComment = store.upsertComment(
      { post_pk: pubPost.post_pk, source_id: dmSrc.source_id, comment_msg_id: 50, permalink: "https://t.me/fixture_dm_colleague/50", posted_at: ts, raw_text: `DM comment ${probeTerm}.` },
      dmSrc.slug
    );

    const privCanon = seedCard(store, {
      card_id: "ic_priv_canon",
      source_id: peerSrc.source_id,
      post_pk: peerPost.post_pk,
      slug: peerSrc.slug,
      title: `Private canonical ${probeTerm}`,
      quote: `Private ${probeTerm} discussion.`,
      mechanism: `Private canonical mechanism for ${probeTerm} that must never hydrate in publicOnly mode.`,
      permalink: peerPost.permalink,
      signal_score: 95,
    });
    const privCommentCard = seedCard(store, {
      card_id: "ic_priv_comment_ref",
      source_id: pubSrc.source_id,
      post_pk: pubPost.post_pk,
      comment_pk: privComment.comment_pk,
      slug: pubSrc.slug,
      title: `Private comment ref ${probeTerm}`,
      quote: `DM comment ${probeTerm}.`,
      mechanism: `Card referencing private comment for ${probeTerm} should be stripped from evidence_sources.`,
      permalink: privComment.permalink,
    });
    const pubAlias = seedCard(store, {
      card_id: "ic_pub_alias",
      source_id: pubSrc.source_id,
      post_pk: pubPost.post_pk,
      slug: pubSrc.slug,
      title: `Public alias ${probeTerm}`,
      quote: `Public ${probeTerm} discussion.`,
      mechanism: `Public alias mechanism for ${probeTerm} pointing to a private canonical card.`,
      permalink: pubPost.permalink,
    });

    const mixedEvidence = [
      { card_id: pubAlias.card_id, source_slug: "fixture_public_ml", permalink: "https://t.me/fixture_public_ml/1" },
      { card_id: "ic_nonexistent_pub", source_slug: "fixture_public_ml", permalink: "https://t.me/fixture_public_ml/99" },
      { card_id: privCanon.card_id, source_slug: "peer_877", permalink: messageRef(877, 2) },
      { card_id: "ic_dm_external", source_slug: "fixture_dm_colleague", permalink: "https://t.me/fixture_dm_colleague/3" },
      { source_slug: "fixture_inline_private", source_kind: "private_chat", permalink: "https://t.me/fixture_inline_private/4" },
      { source_slug: "fixture_public_ml", permalink: messageRef(855, 9) },
      { card_id: privCommentCard.card_id, source_slug: "fixture_public_ml", permalink: "https://t.me/fixture_public_ml/1" },
    ];
    store.db.prepare(
      "UPDATE insight_cards SET canonical_card_id = ?, corroboration_count = 7, evidence_sources_json = ? WHERE card_id = ?"
    ).run(privCanon.card_id, JSON.stringify(mixedEvidence), pubAlias.card_id);
    store.db.prepare(
      "UPDATE insight_cards SET corroboration_count = 7, evidence_sources_json = ? WHERE card_id = ?"
    ).run(JSON.stringify(mixedEvidence), privCanon.card_id);

    for (const cid of [privCanon.card_id, pubAlias.card_id]) {
      store.upsertEmbedding({
        entity_key: `card:${cid}`,
        doc_kind: "card",
        doc_pk: cid,
        values: vec,
        content_sha256: `sha_${cid}`,
      });
    }

    // publicOnly: true -> never hydrates privCanon, strips all 5 private evidence entries
    const pubRes = await runHybridQuery(store, probeTerm, {
      top: 10,
      mode: "hybrid",
      docKinds: ["card"],
      minCosine: 0.5,
      dedupCanonical: true,
      mmrEnabled: false,
      publicOnly: true,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.equal(pubRes.mode, "hybrid");
    assert.equal(pubRes.hits.length, 1);
    assert.equal(pubRes.hits[0].card_id, pubAlias.card_id);
    assert.equal(pubRes.hits[0].source_slug, "fixture_public_ml");
    assert.deepEqual(pubRes.hits[0].evidence_sources, [
      { card_id: pubAlias.card_id, source_slug: "fixture_public_ml", permalink: "https://t.me/fixture_public_ml/1" },
      { card_id: "ic_nonexistent_pub", source_slug: "fixture_public_ml", permalink: "https://t.me/fixture_public_ml/99" },
    ]);

    // publicOnly: false -> preserves original canonical collapse and full evidence_sources
    const allRes = await runHybridQuery(store, probeTerm, {
      top: 10,
      mode: "fts",
      docKinds: ["card"],
      dedupCanonical: true,
      publicOnly: false,
    });
    const canonHit = allRes.hits.find((h) => h.card_id === privCanon.card_id);
    assert.ok(canonHit, "publicOnly:false must still collapse to canonical card");
    assert.equal(canonHit.evidence_sources.length, mixedEvidence.length);
  } finally {
    cleanup();
  }
});

test("hasEntityCooccurrence honors publicOnly and days in store and runHybridQuery", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const nowMs = Date.parse("2026-12-09T12:00:00.000Z");
    const vec = [0, 0, 0, 1];
    const queryVec = [0.6, 0, 0, 0.8]; // cosine = 0.8 with vec (above 0.65, below 0.90 hard-neg floor)

    const pubSrc = store.upsertSource({ slug: "fixture_public_news", source_kind: "channel", folder_tag: "AI" });
    const privSrc = store.upsertSource({ slug: "peer_804", source_kind: "private_chat", folder_tag: "AI" });

    const pubRecent = store.upsertPost(
      {
        source_id: pubSrc.source_id,
        msg_id: 1,
        permalink: "https://t.me/fixture_public_news/1",
        posted_at: "2026-12-08T12:00:00.000Z",
        raw_text: "General inference optimization notes without special codenames.",
      },
      pubSrc.slug
    );
    const pubOld = store.upsertPost(
      {
        source_id: pubSrc.source_id,
        msg_id: 2,
        permalink: "https://t.me/fixture_public_news/2",
        posted_at: "2026-10-01T12:00:00.000Z",
        raw_text: "Historical post mentioning Ancient-7-KernelCodename in 2026.",
      },
      pubSrc.slug
    );
    const privPost = store.upsertPost(
      {
        source_id: privSrc.source_id,
        msg_id: 3,
        permalink: messageRef(804, 3),
        posted_at: "2026-12-08T12:00:00.000Z",
        raw_text: "Private DM mentioning Phantom-9-SecretDM deployment details.",
      },
      privSrc.slug
    );

    store.upsertEmbedding({ entity_key: `post:${pubRecent.post_pk}`, doc_kind: "post", doc_pk: pubRecent.post_pk, values: vec, content_sha256: pubRecent.content_sha256 });
    store.upsertEmbedding({ entity_key: `post:${pubOld.post_pk}`, doc_kind: "post", doc_pk: pubOld.post_pk, values: vec, content_sha256: pubOld.content_sha256 });
    store.upsertEmbedding({ entity_key: `post:${privPost.post_pk}`, doc_kind: "post", doc_pk: privPost.post_pk, values: vec, content_sha256: privPost.content_sha256 });

    assert.equal(store.hasEntityCooccurrence(["Phantom", "9", "SecretDM"]), true);
    assert.equal(store.hasEntityCooccurrence(["Phantom", "9", "SecretDM"], { publicOnly: true }), false);

    assert.equal(store.hasEntityCooccurrence(["Ancient", "7", "KernelCodename"], { publicOnly: true, days: 7, nowMs }), false);
    assert.equal(store.hasEntityCooccurrence(["Ancient", "7", "KernelCodename"], { publicOnly: true, days: 90, nowMs }), true);

    // Under publicOnly: true, Phantom-9-SecretDM is ungrounded -> hard-neg gate raises floor to 0.90 -> abstains!
    const pubAbstain = await runHybridQuery(store, "Phantom-9-SecretDM", {
      top: 5,
      mode: "hybrid",
      minCosine: 0.65,
      entityHardNegGate: true,
      entityHardNegFloor: 0.90,
      publicOnly: true,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(queryVec),
    });
    assert.equal(pubAbstain.mode, "hybrid");
    assert.equal(pubAbstain.abstained, true);
    assert.equal(pubAbstain.hits.length, 0);

    // Under publicOnly: false, Phantom-9-SecretDM is grounded in private DM -> does not trigger 0.90 hard-neg floor
    const allHit = await runHybridQuery(store, "Phantom-9-SecretDM", {
      top: 5,
      mode: "hybrid",
      minCosine: 0.65,
      entityHardNegGate: true,
      entityHardNegFloor: 0.90,
      publicOnly: false,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(queryVec),
    });
    assert.equal(allHit.mode, "hybrid");
    assert.equal(allHit.abstained, false);
    assert.ok(allHit.hits.length >= 1);
    assert.ok(allHit.top_cosine >= 0.79 && allHit.top_cosine < 0.85, "grounded query must keep 0.80 vector hit");

    // Custom entityHardNegFloor: 0.95 rejects a 0.92 vector hit for an ungrounded entity (kills || -> && on floor)
    const highVec = [0.3919, 0, 0, 0.92]; // cosine ~ 0.92 with [0,0,0,1]
    const customFloorAbstain = await runHybridQuery(store, "Phantom-9-SecretDM", {
      top: 5,
      mode: "hybrid",
      minCosine: 0.65,
      entityHardNegGate: true,
      entityHardNegFloor: 0.95,
      publicOnly: true,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(highVec),
    });
    assert.equal(customFloorAbstain.abstained, true);

    // Null entityHardNegFloor falls back to 0.90 and still abstains on 0.80 vector hit
    const defaultFloorAbstain = await runHybridQuery(store, "Phantom-9-SecretDM", {
      top: 5,
      mode: "hybrid",
      minCosine: 0.65,
      entityHardNegGate: true,
      entityHardNegFloor: null,
      publicOnly: true,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(queryVec),
    });
    assert.equal(defaultFloorAbstain.abstained, true);
  } finally {
    cleanup();
  }
});

test("days recency cutoff enforces inclusive boundary, extracted_at fallback, null/out-of-range passthrough, and canonical-collapse guard", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const nowMs = Date.parse("2026-12-09T12:00:00.000Z");
    const probeTerm = "recency_window_delta";
    const vec = [1, 0, 0, 0];

    const src = store.upsertSource({ slug: "fixture_recency_chan", source_kind: "channel", folder_tag: "AI" });

    const pNew = store.upsertPost(
      { source_id: src.source_id, msg_id: 1, permalink: "https://t.me/fixture_recency_chan/1", posted_at: "2026-12-08T12:00:00.000Z", raw_text: `Newest ${probeTerm} item.` },
      src.slug
    );
    const pExact = store.upsertPost(
      { source_id: src.source_id, msg_id: 2, permalink: "https://t.me/fixture_recency_chan/2", posted_at: "2026-12-02T12:00:00.000Z", raw_text: `Exact cutoff ${probeTerm} item.` },
      src.slug
    );
    const pJustOld = store.upsertPost(
      { source_id: src.source_id, msg_id: 3, permalink: "https://t.me/fixture_recency_chan/3", posted_at: "2026-12-02T11:59:59.999Z", raw_text: `Just expired ${probeTerm} item.` },
      src.slug
    );
    const pVeryOld = store.upsertPost(
      { source_id: src.source_id, msg_id: 4, permalink: "https://t.me/fixture_recency_chan/4", posted_at: "2026-06-01T00:00:00.000Z", raw_text: `Very old ${probeTerm} item.` },
      src.slug
    );
    const pNullTs = store.upsertPost(
      { source_id: src.source_id, msg_id: 5, permalink: "https://t.me/fixture_recency_chan/5", posted_at: null, raw_text: `Null timestamp ${probeTerm} item.` },
      src.slug
    );

    const cRecentFallback = seedCard(store, {
      card_id: "ic_recent_fallback",
      source_id: src.source_id,
      post_pk: pNullTs.post_pk,
      slug: src.slug,
      title: `Recent fallback card ${probeTerm}`,
      quote: `Null timestamp ${probeTerm} item.`,
      mechanism: `Card on null-posted_at post uses extracted_at fallback for ${probeTerm}.`,
      permalink: pNullTs.permalink,
    });
    const cOldFallback = seedCard(store, {
      card_id: "ic_old_fallback",
      source_id: src.source_id,
      post_pk: pNullTs.post_pk,
      slug: src.slug,
      title: `Old fallback card ${probeTerm}`,
      quote: `Null timestamp ${probeTerm} item.`,
      mechanism: `Card with stale extracted_at for ${probeTerm} must be filtered out.`,
      permalink: pNullTs.permalink,
    });
    const cExpiredCanon = seedCard(store, {
      card_id: "ic_expired_canon",
      source_id: src.source_id,
      post_pk: pVeryOld.post_pk,
      slug: src.slug,
      title: `Expired canonical card ${probeTerm}`,
      quote: `Very old ${probeTerm} item.`,
      mechanism: `Expired canonical card for ${probeTerm} must not leak via canonical collapse.`,
      permalink: pVeryOld.permalink,
    });

    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2026-12-07T00:00:00Z", cRecentFallback.card_id);
    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2026-11-01T00:00:00Z", cOldFallback.card_id);
    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2026-06-01T00:00:00Z", cExpiredCanon.card_id);
    store.db.prepare("UPDATE insight_cards SET canonical_card_id = ? WHERE card_id = ?").run(cExpiredCanon.card_id, cRecentFallback.card_id);
    store.invalidateVectorIndex();

    for (const p of [pNew, pExact, pJustOld, pVeryOld, pNullTs]) {
      store.upsertEmbedding({ entity_key: `post:${p.post_pk}`, doc_kind: "post", doc_pk: p.post_pk, values: vec, content_sha256: p.content_sha256 });
    }
    for (const c of [cRecentFallback, cOldFallback, cExpiredCanon]) {
      store.upsertEmbedding({ entity_key: `card:${c.card_id}`, doc_kind: "card", doc_pk: c.card_id, values: vec, content_sha256: `sha_${c.card_id}` });
    }

    const expected7d = [
      `post:${pNew.post_pk}`,
      `post:${pExact.post_pk}`,
      `card:${cRecentFallback.card_id}`,
    ].sort();

    // FTS5 days=7
    const fts7 = store.searchFts(probeTerm, { limit: 20, days: 7, nowMs });
    assert.deepEqual(fts7.map((r) => r.entity_key).sort(), expected7d);

    // hybridSearch days=7
    const hyb7 = store.hybridSearch(probeTerm, vec, { limit: 20, minCosine: 0.5, days: 7, nowMs });
    assert.deepEqual(hyb7.map((r) => r.entity_key).sort(), expected7d);

    // runHybridQuery days=7 (also verifies canonical collapse does not replace recent card with expired canonical card)
    const run7 = await runHybridQuery(store, probeTerm, {
      top: 20,
      mode: "hybrid",
      minCosine: 0.5,
      mmrEnabled: false,
      dedupCanonical: true,
      days: 7,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.equal(run7.mode, "hybrid");
    assert.equal(run7.days, 7);
    assert.deepEqual(run7.hits.map((r) => r.entity_key).sort(), expected7d);

    // days=1 keeps only pNew (2026-12-08T12:00:00Z === nowMs - 1 day)
    const hyb1 = store.hybridSearch(probeTerm, vec, { limit: 20, minCosine: 0.5, days: 1, nowMs });
    assert.deepEqual(hyb1.map((r) => r.entity_key), [`post:${pNew.post_pk}`]);

    // days=365 keeps everything with a valid timestamp in the last year (excludes pNullTs)
    const hyb365 = store.hybridSearch(probeTerm, vec, { limit: 20, minCosine: 0.5, days: 365, nowMs });
    assert.equal(hyb365.some((r) => r.entity_key === `post:${pVeryOld.post_pk}`), true);
    assert.equal(hyb365.some((r) => r.entity_key === `post:${pNullTs.post_pk}`), false);

    // null / omitted / out-of-range days keeps ALL 8 items
    for (const days of [null, undefined, 0, -1, 366]) {
      const all = store.hybridSearch(probeTerm, vec, { limit: 20, minCosine: 0.5, days, nowMs });
      assert.equal(all.length, 8, `days=${String(days)} must keep all items`);
    }
  } finally {
    cleanup();
  }
});

test("vector index cache invalidates when source_kind, post posted_at, or card extracted_at changes", () => {
  const { store, cleanup } = makeTempVault();
  try {
    const nowMs = Date.now();
    const cutoffIso = storeMod.computeDaysCutoffIso(7, nowMs);
    const src = store.upsertSource({ slug: "fixture_mutable_chan", source_kind: "channel", folder_tag: "AI" });
    const post = store.upsertPost(
      { source_id: src.source_id, msg_id: 1, permalink: "https://t.me/fixture_mutable_chan/1", posted_at: new Date(nowMs - 86400_000).toISOString(), raw_text: "Mutable provenance post." },
      src.slug
    );
    const nullDatePost = store.upsertPost(
      { source_id: src.source_id, msg_id: 2, permalink: "https://t.me/fixture_mutable_chan/2", posted_at: null, raw_text: "Null-date post for card extracted_at test." },
      src.slug
    );
    const card = seedCard(store, {
      card_id: "ic_mutable",
      source_id: src.source_id,
      post_pk: nullDatePost.post_pk,
      comment_pk: null,
      slug: src.slug,
      title: "Mutable card",
      quote: "Null-date post for card extracted_at test.",
      mechanism: "Mutable provenance test mechanism.",
      permalink: nullDatePost.permalink,
    });
    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2020-01-01T00:00:00Z", card.card_id);
    store.invalidateVectorIndex();
    store.upsertEmbedding({ entity_key: `post:${post.post_pk}`, doc_kind: "post", doc_pk: post.post_pk, values: [1, 0], content_sha256: post.content_sha256 });
    store.upsertEmbedding({ entity_key: `card:${card.card_id}`, doc_kind: "card", doc_pk: card.card_id, values: [1, 0], content_sha256: "sha_ic_mutable" });

    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["post"], publicOnly: true, cutoffIso }).length, 1);
    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["card"], publicOnly: true, cutoffIso }).length, 0);

    // Re-upserting card updates extracted_at to now and invalidates cached vector index
    seedCard(store, {
      card_id: "ic_mutable",
      source_id: src.source_id,
      post_pk: nullDatePost.post_pk,
      comment_pk: null,
      slug: src.slug,
      title: "Mutable card refreshed",
      quote: "Null-date post for card extracted_at test.",
      mechanism: "Mutable provenance test mechanism.",
      permalink: nullDatePost.permalink,
    });
    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["card"], publicOnly: true, cutoffIso }).length, 1);

    // Updating post posted_at to older timestamp invalidates cached vector index
    store.upsertPost(
      { source_id: src.source_id, msg_id: 1, permalink: "https://t.me/fixture_mutable_chan/1", posted_at: "2020-01-01T10:00:00Z", raw_text: "Mutable provenance post." },
      src.slug
    );
    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["post"], publicOnly: true, cutoffIso }).length, 0);

    // Downgrade source to private_chat; cached vector index must invalidate immediately
    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["post"], publicOnly: true }).length, 1);
    store.upsertSource({ slug: "fixture_mutable_chan", source_kind: "private_chat", folder_tag: "AI" });
    assert.equal(store.searchVectors([1, 0], { limit: 10, docKinds: ["post"], publicOnly: true }).length, 0);
  } finally {
    cleanup();
  }
});

test("exported provenance and recency helpers cover all boundary branches", () => {
  assert.equal(typeof storeMod.isPublicSource, "function");
  assert.equal(typeof storeMod.computeDaysCutoffIso, "function");
  assert.equal(typeof storeMod.isWithinDaysCutoff, "function");
  assert.equal(typeof storeMod.isPublicEvidenceEntry, "function");
  assert.equal(typeof storeMod.filterPublicEvidenceSources, "function");

  // isPublicSource branches
  assert.equal(storeMod.isPublicSource("fixture_feed10", "channel"), true);
  assert.equal(storeMod.isPublicSource("ml_group", "supergroup"), true);
  assert.equal(storeMod.isPublicSource("peerless", "channel"), true);
  assert.equal(storeMod.isPublicSource("peer_123", "channel"), false);
  assert.equal(storeMod.isPublicSource("PEER_123", "supergroup"), false);
  assert.equal(storeMod.isPublicSource("fixture_feed10", "private_chat"), false);
  assert.equal(storeMod.isPublicSource("fixture_feed10", "discussion_group"), false);
  assert.equal(storeMod.isPublicSource("", "channel"), false);
  assert.equal(storeMod.isPublicSource(null, "channel"), false);
  assert.equal(storeMod.isPublicSource(123, "channel"), false);

  // computeDaysCutoffIso branches
  const nowMs = Date.parse("2026-12-09T12:00:00.000Z");
  assert.equal(storeMod.computeDaysCutoffIso(null, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(undefined, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso("", nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(0, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(-5, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(366, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(1.5, nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso("abc", nowMs), null);
  assert.equal(storeMod.computeDaysCutoffIso(1, nowMs), "2026-12-08T12:00:00.000Z");
  assert.equal(storeMod.computeDaysCutoffIso("7", nowMs), "2026-12-02T12:00:00.000Z");
  assert.equal(storeMod.computeDaysCutoffIso(365, nowMs), "2025-12-09T12:00:00.000Z");
  const defaultNowCutoff = Date.parse(storeMod.computeDaysCutoffIso(7));
  assert.ok(Math.abs(defaultNowCutoff - (Date.now() - 7 * 86400_000)) < 5000);

  // isWithinDaysCutoff branches
  const cutoff = "2026-12-02T12:00:00.000Z";
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: null }, null), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: cutoff }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-12-02T12:00:00.001Z" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-12-02T11:59:59.999Z" }, cutoff), false);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: null, created_at: "2026-12-05T00:00:00Z" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: null, extracted_at: "2026-12-05T00:00:00Z" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-01-01T00:00:00Z", extracted_at: "2026-12-08T00:00:00Z" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-12-08T00:00:00Z", extracted_at: "2026-01-01T00:00:00Z" }, cutoff), false);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-01-01T00:00:00Z", created_at: "2026-12-08T00:00:00Z", extracted_at: "2026-01-01T00:00:00Z" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "2026-12-08T00:00:00Z", extracted_at: "" }, cutoff), true);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: null }, cutoff), false);
  assert.equal(storeMod.isWithinDaysCutoff({ posted_at: "not-a-timestamp" }, cutoff), false);
  assert.equal(storeMod.isWithinDaysCutoff(null, cutoff), false);

  // isPublicEvidenceEntry & filterPublicEvidenceSources branches
  const resolvers = {
    resolveSourceKind: (slug) => (slug === "db_priv" ? "private_chat" : slug === "fixture_db_pub" ? "channel" : null),
    isCardPublic: (id) => id !== "bad_card",
  };
  assert.equal(storeMod.isPublicEvidenceEntry(null, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry(42, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry("", resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry("peer_99", resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry("PEER_99", resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry("db_priv", resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry("  db_pub  ", resolvers), true);
  assert.equal(storeMod.isPublicEvidenceEntry("unlisted_pub"), true);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "  db_pub  ", card_id: "c1" }), true);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "peer_99" }, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "fixture_db_pub", permalink: " " + messageRef(123, 4) + " " }, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "fixture_db_pub", source_kind: "private_chat" }, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "fixture_db_pub", card_id: "bad_card" }, resolvers), false);
  assert.equal(storeMod.isPublicEvidenceEntry({ source_slug: "fixture_db_pub", card_id: "good_card", permalink: "https://t.me/fixture_db_pub/1" }, resolvers), true);
  assert.deepEqual(storeMod.filterPublicEvidenceSources(null, resolvers), []);
  assert.deepEqual(
    storeMod.filterPublicEvidenceSources([{ source_slug: "fixture_db_pub" }, { source_slug: "peer_1" }], resolvers),
    [{ source_slug: "fixture_db_pub" }]
  );

  // collapseCanonicalCards directly with mock stores (with & without getSourceBySlug)
  const mockStore = {
    getSourceBySlug(slug) {
      if (slug === "dm_hidden") return { source_kind: "private_chat" };
      if (slug === "pub") return { source_kind: "channel" };
      return null;
    },
    hydrateEntity(item, opts) {
      if (opts?.publicOnly) return null;
      return { ...item, card_id: "ic_canon", posted_at: "2020-01-01T00:00:00Z" };
    },
  };
  const aliasHit = {
    entity_key: "card:ic_alias",
    doc_kind: "card",
    card_id: "ic_alias",
    canonical_card_id: "ic_canon",
    source_slug: "pub",
    posted_at: "2026-12-08T00:00:00Z",
    evidence_sources: [
      { source_slug: "pub" },
      { source_slug: "external_pub" },
      { source_slug: "dm_hidden" },
      { source_slug: "peer_123" },
    ],
  };
  const postHit = {
    entity_key: "post:1",
    doc_kind: "post",
    source_slug: "pub",
    posted_at: "2026-12-08T00:00:00Z",
  };
  const collapsedPub = collapseCanonicalCards([postHit, aliasHit], mockStore, { publicOnly: true, cutoffIso: cutoff });
  assert.equal(collapsedPub[0].entity_key, "post:1");
  assert.equal(collapsedPub[1].card_id, "ic_alias");
  assert.deepEqual(collapsedPub[1].evidence_sources, [{ source_slug: "pub" }, { source_slug: "external_pub" }]);

  // Without cutoffIso and publicOnly:false, canonical hydration succeeds
  const collapsedAll = collapseCanonicalCards([aliasHit], mockStore, { publicOnly: false, cutoffIso: null });
  assert.equal(collapsedAll[0].card_id, "ic_canon");
  assert.equal(collapsedAll[0].evidence_sources, undefined);

  // Omitting third options object defaults publicOnly to false
  const collapsedDefault = collapseCanonicalCards([aliasHit], mockStore);
  assert.equal(collapsedDefault[0].card_id, "ic_canon");

  // With cutoffIso and publicOnly:false, expired canonical card is rejected and alias is retained
  const collapsedCutoff = collapseCanonicalCards([aliasHit], mockStore, { publicOnly: false, cutoffIso: cutoff });
  assert.equal(collapsedCutoff[0].card_id, "ic_alias");
  assert.equal(collapsedCutoff[0].evidence_sources.length, 4);

  // Store without getSourceBySlug still strips peer_* evidence
  const minimalStore = { hydrateEntity: () => null };
  const collapsedMin = collapseCanonicalCards([aliasHit], minimalStore, { publicOnly: true, cutoffIso: cutoff });
  assert.equal(collapsedMin[0].evidence_sources.some((e) => e.source_slug === "peer_123"), false);
});

test("scanVectorIndex enforces descending top-k truncation, minCosine floor, cutoffIso, and perCorpusQuota with publicOnly", () => {
  const cutoffIso = "2026-12-05T00:00:00.000Z";
  const idx = buildVectorIndex([
    { entity_key: "post:low", doc_kind: "post", doc_pk: "low", folder_tag: "AI", vector: new Float32Array([0.3, 0.9539]), is_public: 1, item_ts: "2026-12-08T00:00:00Z" },
    { entity_key: "post:high", doc_kind: "post", doc_pk: "high", folder_tag: "AI", vector: new Float32Array([0.99, 0.141]), is_public: 1, item_ts: "2026-12-08T00:00:00Z" },
    { entity_key: "post:mid", doc_kind: "post", doc_pk: "mid", folder_tag: "AI", vector: new Float32Array([0.8, 0.6]), is_public: 1, item_ts: "2026-12-08T00:00:00Z" },
    { entity_key: "post:shad_top", doc_kind: "post", doc_pk: "shad_top", folder_tag: "SHAD", vector: new Float32Array([0.6, 0.8]), is_public: 1, item_ts: "2026-12-05T00:00:00.000Z" },
    { entity_key: "post:shad_low", doc_kind: "post", doc_pk: "shad_low", folder_tag: "SHAD", vector: new Float32Array([0.5, 0.866]), is_public: 1, item_ts: "2026-12-08T00:00:00Z" },
    { entity_key: "post:old", doc_kind: "post", doc_pk: "old", folder_tag: "SHAD", vector: new Float32Array([1, 0]), is_public: 1, item_ts: "2026-12-04T23:59:59.999Z" },
    { entity_key: "post:priv", doc_kind: "post", doc_pk: "priv", folder_tag: "SHAD", vector: new Float32Array([1, 0]), is_public: 0, item_ts: "2026-12-08T00:00:00Z" },
    { entity_key: "card:c1", doc_kind: "card", doc_pk: "c1", folder_tag: "AI", vector: new Float32Array([0.55, 0.835]), is_public: 1, item_ts: "2026-12-08T00:00:00Z" },
  ]);

  const top2 = scanVectorIndex(idx, [1, 0], { limit: 2, minCosine: 0.4, publicOnly: true, cutoffIso });
  assert.deepEqual(top2.map((h) => h.entity_key), ["post:high", "post:mid"]);
  assert.ok(top2[0].cosine > top2[1].cosine);

  // perCorpusQuota: 1 adds top SHAD post (exact boundary) and top card without duplicating post:high or leaking old/priv
  const withQuota = scanVectorIndex(idx, [1, 0], { limit: 2, minCosine: 0.4, perCorpusQuota: 1, publicOnly: true, cutoffIso });
  assert.deepEqual(withQuota.map((h) => h.entity_key), ["post:high", "post:mid", "post:shad_top", "card:c1"]);

  // Exact minCosine boundary (0.5 kept, <0.5 dropped), negative cosine kept when minCosine=0, and stable tie order
  const tieIdx = buildVectorIndex([
    { entity_key: "card:a", doc_kind: "card", doc_pk: "a", vector: new Float32Array([1, 0]), is_public: 1 },
    { entity_key: "card:b", doc_kind: "card", doc_pk: "b", vector: new Float32Array([1, 0]), is_public: 1 },
    { entity_key: "card:c", doc_kind: "card", doc_pk: "c", vector: new Float32Array([1, 0]), is_public: 1 },
    { entity_key: "card:exact5", doc_kind: "card", doc_pk: "exact5", vector: new Float32Array([0.5, Math.sqrt(0.75)]), is_public: 1 },
    { entity_key: "card:neg", doc_kind: "card", doc_pk: "neg", vector: new Float32Array([-1, 0]), is_public: 1 },
  ]);
  const tieTop2 = scanVectorIndex(tieIdx, [1, 0], { limit: 2, minCosine: 0.5, publicOnly: true });
  assert.deepEqual(tieTop2.map((h) => h.entity_key), ["card:a", "card:b"]);

  const exactFloor = scanVectorIndex(tieIdx, [1, 0], { limit: 10, minCosine: 0.5, publicOnly: true });
  assert.deepEqual(exactFloor.map((h) => h.entity_key), ["card:a", "card:b", "card:c", "card:exact5"]);

  const zeroFloor = scanVectorIndex(tieIdx, [1, 0], { limit: 10, minCosine: 0, publicOnly: true });
  assert.equal(zeroFloor.some((h) => h.entity_key === "card:neg"), true);
});

test("runHybridQuery handles embed fallback, disabled entityHardNegGate, and non-array evidence_sources cleanly", async () => {
  const mockStore = {
    hybridSearch() {
      return [
        {
          entity_key: "card:c_raw",
          doc_kind: "card",
          source_slug: "pub_chan",
          title: "Raw card",
          insight_type: "trick",
          evidence_sources: "not-an-array",
          score: 0.5,
        },
        {
          entity_key: "card:c_full",
          doc_kind: "card",
          card_id: "c_full",
          extracted_at: "2026-12-08T00:00:00Z",
          source_slug: "pub_chan",
          title: "Full card",
          insight_type: "architecture",
          truth_status: "superseded",
          superseded_by: "c_next",
          volatility: "foundational",
          use_count: 5,
          corroboration_count: 7,
          projects: ["pi"],
          career_tracks: ["ml"],
          evidence_sources: [{ source_slug: "pub_chan" }],
          score: 0.4,
        },
        {
          entity_key: "post:101",
          doc_kind: "post",
          source_slug: "pub_chan",
          title: "Direct post title",
          snippet: "post snippet",
          text_preview: "post preview",
          score: 0.3,
        },
        {
          entity_key: "post:102",
          doc_kind: "post",
          source_slug: "pub_chan",
          title_text: "Fallback title text",
          score: 0.2,
        },
        {
          entity_key: "post:103",
          doc_kind: "post",
          source_slug: "pub_chan",
          score: 0.1,
        },
      ];
    },
    hasEntityCooccurrence() {
      throw new Error("should not be called when entityHardNegGate is false");
    },
  };

  const res = await runHybridQuery(mockStore, "Phantom-9-NoGate", {
    mode: "hybrid",
    minCosine: 0.65,
    entityHardNegGate: false,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
    publicOnly: true,
    apiKey: "fixture",
    fetchImpl: async () => {
      throw new Error("embed network offline");
    },
  });
  assert.equal(res.mode, "fts");
  assert.equal(res.fallback_reason, "embed network offline");
  assert.equal(res.hits.length, 5);
  assert.deepEqual(res.hits[0].evidence_sources, []);
  assert.equal(res.hits[0].card_id, "c_raw");
  assert.equal(res.hits[0].extracted_at, null);
  assert.equal(res.hits[0].volatility, "slow");
  assert.equal(res.hits[0].use_count, 0);
  assert.equal(res.hits[0].corroboration_count, 1);
  assert.deepEqual(res.hits[0].projects, []);
  assert.deepEqual(res.hits[0].career_tracks, []);

  assert.equal(res.hits[1].card_id, "c_full");
  assert.equal(res.hits[1].extracted_at, "2026-12-08T00:00:00Z");
  assert.equal(res.hits[1].truth_status, "superseded");
  assert.equal(res.hits[1].truth_banner, "[SUPERSEDED BY c_next]");
  assert.equal(res.hits[1].volatility, "foundational");
  assert.equal(res.hits[1].use_count, 5);
  assert.equal(res.hits[1].corroboration_count, 7);
  assert.deepEqual(res.hits[1].projects, ["pi"]);
  assert.deepEqual(res.hits[1].career_tracks, ["ml"]);

  assert.equal(res.hits[2].title, "Direct post title");
  assert.equal(res.hits[2].snippet, "post snippet");
  assert.equal(res.hits[2].text_preview, "post preview");
  assert.equal(res.hits[3].title, "Fallback title text");
  assert.equal(res.hits[3].snippet, null);
  assert.equal(res.hits[3].text_preview, null);
  assert.equal(res.hits[4].title, null);

  // Plain string embed rejection falls back to String(err)
  const strErrRes = await runHybridQuery(mockStore, "Phantom-9-NoGate", {
    mode: "hybrid",
    entityHardNegGate: false,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
    apiKey: "fixture",
    fetchImpl: async () => {
      throw "raw embed timeout";
    },
  });
  assert.equal(strErrRes.fallback_reason, "raw embed timeout");

  // minCosine: 0 skips entityHardNegGate without invoking hasEntityCooccurrence
  const zeroMinRes = await runHybridQuery(mockStore, "Phantom-9-ZeroFloor", {
    mode: "fts",
    minCosine: 0,
    entityHardNegGate: true,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
  });
  assert.equal(zeroMinRes.hits.length, 5);

  // Store without hasEntityCooccurrence still works when entityHardNegGate is true
  const noCoocStore = {
    hybridSearch() {
      return [
        { entity_key: "post:1", doc_kind: "post", source_slug: "pub_chan", title: "Alpha Beta", text_preview: "Alpha Beta", cosine: 0.65, score: 0.9 },
        { entity_key: "post:2", doc_kind: "post", source_slug: "pub_chan", title: "Unrelated", text_preview: "Unrelated", cosine: 0.4, score: 0.5 },
      ];
    },
  };
  const exactBoundary = await runHybridQuery(noCoocStore, "UnmatchedTokenOne UnmatchedTokenTwo", {
    mode: "hybrid",
    minCosine: 0.65,
    entityHardNegGate: true,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
    apiKey: "fixture",
    fetchImpl: makeMockEmbedFetch([1, 0]),
  });
  assert.equal(exactBoundary.hits.length, 2, "exact cosine === appliedMinCosine keeps hits without abstention");

  // Below-threshold hybrid hits pass through passesHybridAbstentionGate when ungroundedEntities is empty
  const ftsFallbackStore = {
    hybridSearch() {
      return [
        { entity_key: "post:keep", doc_kind: "post", source_slug: "pub_chan", title: "quantization kernel", text_preview: "quantization kernel notes", cosine: null, score: 0.8 },
        { entity_key: "post:drop", doc_kind: "post", source_slug: "pub_chan", title: "quantization only", text_preview: "quantization only", cosine: null, score: 0.7 },
      ];
    },
    hasEntityCooccurrence: () => true,
  };
  const gatedRes = await runHybridQuery(ftsFallbackStore, "quantization kernel", {
    mode: "hybrid",
    minCosine: 0.65,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
    apiKey: "fixture",
    fetchImpl: makeMockEmbedFetch([1, 0]),
  });
  assert.deepEqual(gatedRes.hits.map((h) => h.entity_key), ["post:keep"]);

  // FTS mode does NOT apply hybrid abstention gate to partial-match hits
  const ftsModeRes = await runHybridQuery(ftsFallbackStore, "quantization kernel", {
    mode: "fts",
    minCosine: 0.65,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
  });
  assert.deepEqual(ftsModeRes.hits.map((h) => h.entity_key), ["post:keep", "post:drop"]);

  // Below-threshold finite cosine (0.64 < 0.65) triggers abstention gate (kills && -> || on hasVectorHitAboveThreshold)
  const belowFloorStore = {
    hybridSearch() {
      return [
        { entity_key: "post:sub", doc_kind: "post", source_slug: "pub_chan", title: "unrelated", text_preview: "unrelated", cosine: 0.64, score: 0.9 },
      ];
    },
    hasEntityCooccurrence: () => true,
  };
  const belowFloorRes = await runHybridQuery(belowFloorStore, "quantization kernel", {
    mode: "hybrid",
    minCosine: 0.65,
    dedupCanonical: false,
    applyLivingTruth: false,
    mmrEnabled: false,
    apiKey: "fixture",
    fetchImpl: makeMockEmbedFetch([1, 0]),
  });
  assert.equal(belowFloorRes.abstained, true);
});

test("hydrateEntity and comment search enforce fail-closed provenance on posts, comments, cards, ideas, missing rows, and malformed keys", () => {
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "comment_hydrate_zeta";
    const ts = "2026-12-08T10:00:00.000Z";
    const pubSrc = store.upsertSource({ slug: "fixture_pub_comments", source_kind: "channel", folder_tag: "AI" });
    const privSrc = store.upsertSource({ slug: "peer_800", source_kind: "private_chat", folder_tag: "AI" });

    const pubPost = store.upsertPost(
      { source_id: pubSrc.source_id, msg_id: 1, permalink: "https://t.me/fixture_pub_comments/1", posted_at: ts, raw_text: `Public post ${probeTerm}.` },
      pubSrc.slug
    );
    const privPost = store.upsertPost(
      { source_id: privSrc.source_id, msg_id: 2, permalink: messageRef(800, 2), posted_at: ts, raw_text: `Private post ${probeTerm}.` },
      privSrc.slug
    );

    const pubComment = store.upsertComment(
      { post_pk: pubPost.post_pk, source_id: pubSrc.source_id, comment_msg_id: 10, permalink: "https://t.me/fixture_pub_comments/1?comment=10", posted_at: ts, author_handle: "@fixture_one", raw_text: `Public comment ${probeTerm}.` },
      pubSrc.slug
    );
    const privSrcComment = store.upsertComment(
      { post_pk: pubPost.post_pk, source_id: privSrc.source_id, comment_msg_id: 11, permalink: messageRef(800, 1) + "?comment=11", posted_at: ts, author_name: "Bob", raw_text: `Private source comment ${probeTerm}.` },
      privSrc.slug
    );
    const privPostComment = store.upsertComment(
      { post_pk: privPost.post_pk, source_id: pubSrc.source_id, comment_msg_id: 12, permalink: "https://t.me/fixture_pub_comments/2?comment=12", posted_at: ts, author_handle: "@fixture_two", raw_text: `Comment on private post ${probeTerm}.` },
      pubSrc.slug
    );
    const idea = store.addIdea({
      title: `Idea ${probeTerm}`,
      verbatim_text: `Private idea ${probeTerm}`,
      project_slug: "general",
    });

    for (const c of [pubComment, privSrcComment, privPostComment]) {
      store.upsertEmbedding({
        entity_key: `comment:${c.comment_pk}`,
        doc_kind: "comment",
        doc_pk: c.comment_pk,
        values: [1, 0],
        content_sha256: c.content_sha256,
      });
    }

    // Comment FTS + vector under publicOnly: true
    assert.deepEqual(
      store.searchFts(probeTerm, { docKinds: ["comment"], publicOnly: true }).map((r) => r.entity_key),
      [`comment:${pubComment.comment_pk}`]
    );
    assert.deepEqual(
      store.searchVectors([1, 0], { docKinds: ["comment"], publicOnly: true }).map((r) => r.entity_key),
      [`comment:${pubComment.comment_pk}`]
    );

    // hydrateEntity direct checks for posts, comments, cards, ideas, missing rows, malformed keys
    assert.equal(store.hydrateEntity({ entity_key: `post:${pubPost.post_pk}` }, { publicOnly: true })?.source_slug, "fixture_pub_comments");
    assert.equal(store.hydrateEntity({ entity_key: `post:${privPost.post_pk}` }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: `post:${privPost.post_pk}` }, { publicOnly: false })?.source_slug, "peer_800");
    assert.equal(store.hydrateEntity({ entity_key: "post:999999" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: "post:999999" }, { publicOnly: false }).entity_key, "post:999999");

    assert.equal(store.hydrateEntity({ entity_key: `comment:${pubComment.comment_pk}` }, { publicOnly: true })?.source_slug, "fixture_pub_comments");
    assert.equal(store.hydrateEntity({ entity_key: `comment:${pubComment.comment_pk}` }, { publicOnly: true })?.author, "@fixture_one");
    assert.equal(store.hydrateEntity({ entity_key: `comment:${privSrcComment.comment_pk}` }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: `comment:${privSrcComment.comment_pk}` }, { publicOnly: false })?.source_slug, "peer_800");
    assert.equal(store.hydrateEntity({ entity_key: `comment:${privSrcComment.comment_pk}` }, { publicOnly: false })?.author, "Bob");
    assert.equal(store.hydrateEntity({ entity_key: `comment:${privPostComment.comment_pk}` }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: `comment:${privPostComment.comment_pk}` }, { publicOnly: false })?.source_slug, "fixture_pub_comments");
    assert.equal(store.hydrateEntity({ entity_key: "comment:999999" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: "comment:999999" }, { publicOnly: false }).entity_key, "comment:999999");

    // Card hydration metadata: truth_status, truth_banner, volatility, use_count, corroboration_count
    const metaCard = seedCard(store, {
      card_id: "ic_meta_check",
      source_id: pubSrc.source_id,
      post_pk: pubPost.post_pk,
      slug: pubSrc.slug,
      title: `Meta card ${probeTerm}`,
      quote: `Public post ${probeTerm}.`,
      mechanism: `Metadata check mechanism for ${probeTerm}.`,
      permalink: pubPost.permalink,
    });
    store.db.prepare(
      "UPDATE insight_cards SET truth_status = 'superseded', superseded_by = 'ic_newer', volatility = 'foundational', use_count = 4, corroboration_count = 6 WHERE card_id = ?"
    ).run(metaCard.card_id);
    const hydratedMeta = store.hydrateEntity({ entity_key: `card:${metaCard.card_id}` }, { publicOnly: true });
    assert.equal(hydratedMeta.truth_status, "superseded");
    assert.equal(hydratedMeta.truth_banner, "[SUPERSEDED BY ic_newer]");
    assert.equal(hydratedMeta.volatility, "foundational");
    assert.equal(hydratedMeta.use_count, 4);
    assert.equal(hydratedMeta.corroboration_count, 6);

    assert.equal(store.hydrateEntity({ entity_key: "card:missing_id" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: "card:missing_id" }, { publicOnly: false }).entity_key, "card:missing_id");

    assert.equal(store.hydrateEntity({ entity_key: `idea:${idea.idea_id}` }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: `idea:${idea.idea_id}` }, { publicOnly: false })?.title, `Idea ${probeTerm}`);
    assert.equal(store.hydrateEntity({ entity_key: "idea:999999" }, { publicOnly: false }).entity_key, "idea:999999");

    assert.equal(store.hydrateEntity({ entity_key: "malformed_no_colon" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: "malformed_no_colon" }, { publicOnly: false }).entity_key, "malformed_no_colon");
    assert.equal(store.hydrateEntity({ entity_key: ":leading_colon" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: ":leading_colon" }, { publicOnly: false }).entity_key, ":leading_colon");
    assert.equal(store.hydrateEntity({ entity_key: "unknown:1" }, { publicOnly: true }), null);
    assert.equal(store.hydrateEntity({ entity_key: "unknown:1" }, { publicOnly: false }).entity_key, "unknown:1");
  } finally {
    cleanup();
  }
});

test("hybridSearch enforces scoped vecLimit, wideVecLimit, perCorpusQuota, corpus, archived, boilerplate, docKinds, and null hydration filtering", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const ts = "2026-12-08T10:00:00.000Z";
    const aiSrc = store.upsertSource({ slug: "fixture_ai_chan", source_kind: "channel", folder_tag: "AI" });
    const shadSrc = store.upsertSource({ slug: "fixture_shad_chan", source_kind: "channel", folder_tag: "SHAD" });
    const privSrc = store.upsertSource({ slug: "peer_822", source_kind: "private_chat", folder_tag: "AI" });

    // 3 high-cosine boilerplate posts in ai_chan, then rank-4 clean post in shad_chan
    const aiBoiler = [];
    for (let i = 1; i <= 3; i += 1) {
      const p = store.upsertPost(
        { source_id: aiSrc.source_id, msg_id: i, permalink: `https://t.me/fixture_ai_chan/${i}`, posted_at: ts, raw_text: `Boilerplate promo ${i} omega_scope_token.` },
        aiSrc.slug
      );
      store.db.prepare("UPDATE posts SET is_boilerplate = 1 WHERE post_pk = ?").run(p.post_pk);
      store.upsertEmbedding({
        entity_key: `post:${p.post_pk}`,
        doc_kind: "post",
        doc_pk: p.post_pk,
        values: [1 - i * 0.01, Math.sqrt(1 - (1 - i * 0.01) ** 2)],
        content_sha256: p.content_sha256,
      });
      aiBoiler.push(p);
    }

    const shadPost = store.upsertPost(
      { source_id: shadSrc.source_id, msg_id: 10, permalink: "https://t.me/fixture_shad_chan/10", posted_at: ts, raw_text: "SHAD lecture note omega_scope_token." },
      shadSrc.slug
    );
    store.upsertEmbedding({
      entity_key: `post:${shadPost.post_pk}`,
      doc_kind: "post",
      doc_pk: shadPost.post_pk,
      values: [0.85, Math.sqrt(1 - 0.85 ** 2)],
      content_sha256: shadPost.content_sha256,
    });

    const privPost = store.upsertPost(
      { source_id: privSrc.source_id, msg_id: 20, permalink: messageRef(822, 20), posted_at: ts, raw_text: "Private omega_scope_token note." },
      privSrc.slug
    );
    store.upsertEmbedding({
      entity_key: `post:${privPost.post_pk}`,
      doc_kind: "post",
      doc_pk: privPost.post_pk,
      values: [0.8, 0.6],
      content_sha256: privPost.content_sha256,
    });

    const activeCard = seedCard(store, {
      card_id: "ic_scope_active",
      source_id: aiSrc.source_id,
      post_pk: aiBoiler[0].post_pk,
      slug: aiSrc.slug,
      title: "Active omega_scope_token card",
      quote: "Boilerplate promo 1 omega_scope_token.",
      mechanism: "Active card mechanism omega_scope_token.",
      permalink: aiBoiler[0].permalink,
    });
    const archivedCard = seedCard(store, {
      card_id: "ic_scope_archived",
      source_id: aiSrc.source_id,
      post_pk: aiBoiler[0].post_pk,
      slug: aiSrc.slug,
      title: "Archived omega_scope_token card",
      quote: "Boilerplate promo 1 omega_scope_token.",
      mechanism: "Archived card mechanism omega_scope_token.",
      permalink: aiBoiler[0].permalink,
    });
    store.db.prepare("UPDATE insight_cards SET truth_status = 'archived' WHERE card_id = ?").run(archivedCard.card_id);
    store.upsertEmbedding({ entity_key: `card:${activeCard.card_id}`, doc_kind: "card", doc_pk: activeCard.card_id, values: [0.75, Math.sqrt(1 - 0.75 ** 2)], content_sha256: "sha_a" });
    store.upsertEmbedding({ entity_key: `card:${archivedCard.card_id}`, doc_kind: "card", doc_pk: archivedCard.card_id, values: [0.74, Math.sqrt(1 - 0.74 ** 2)], content_sha256: "sha_b" });

    // Omitting publicOnly in runHybridQuery defaults to false (private post included)
    const defaultRun = await runHybridQuery(store, "omega_scope_token", {
      top: 20,
      mode: "fts",
      excludeBoilerplate: false,
      dedupCanonical: false,
      applyLivingTruth: false,
    });
    assert.equal(defaultRun.public_only, false);
    assert.equal(defaultRun.hits.some((h) => h.source_slug === "peer_822"), true);

    // Scoped sourceSlug with limit=1 needs vecLimit=lim*6=6 to reach rank-4 shadPost (zero FTS match query)
    const bySlug = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      sourceSlug: "fixture_shad_chan",
      docKinds: ["post"],
      minCosine: 0.5,
      publicOnly: true,
    });
    assert.deepEqual(bySlug.map((h) => h.entity_key), [`post:${shadPost.post_pk}`]);

    // Scoped corpus="SHAD" with limit=1 needs vecLimit=lim*6=6 and filters out AI posts
    const byCorpus = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      corpus: "SHAD",
      docKinds: ["post"],
      minCosine: 0.5,
      publicOnly: true,
    });
    assert.deepEqual(byCorpus.map((h) => h.entity_key), [`post:${shadPost.post_pk}`]);

    // wideVecLimit=6 with limit=1 and excludeBoilerplate=true bypasses 3 higher-cosine boilerplate posts to reach shadPost
    const wideNonBoiler = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      wideVecLimit: 6,
      docKinds: ["post"],
      minCosine: 0.5,
      excludeBoilerplate: true,
      publicOnly: true,
    });
    assert.deepEqual(wideNonBoiler.map((h) => h.entity_key), [`post:${shadPost.post_pk}`]);

    // excludeBoilerplate=false returns top boilerplate post
    const withBoiler = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      docKinds: ["post"],
      minCosine: 0.5,
      excludeBoilerplate: false,
      publicOnly: true,
    });
    assert.equal(withBoiler[0].entity_key, `post:${aiBoiler[0].post_pk}`);

    // perCorpusQuota=1 unscoped adds shadPost when limit=1 and excludeBoilerplate=true (without wideVecLimit)
    const viaQuota = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      perCorpusQuota: 1,
      docKinds: ["post"],
      minCosine: 0.5,
      excludeBoilerplate: true,
      publicOnly: true,
    });
    assert.deepEqual(viaQuota.map((h) => h.entity_key), [`post:${shadPost.post_pk}`]);

    // includeArchived=false excludes archived card while keeping active card & post; includeArchived=true keeps it
    const noArch = store.hybridSearch("omega_scope_token", [1, 0], {
      limit: 20,
      minCosine: 0.5,
      includeArchived: false,
      publicOnly: true,
    });
    assert.equal(noArch.some((h) => h.card_id === archivedCard.card_id), false);
    assert.equal(noArch.some((h) => h.card_id === activeCard.card_id), true);
    assert.equal(noArch.some((h) => h.doc_kind === "post"), true);

    const withArch = store.hybridSearch("omega_scope_token", [1, 0], {
      limit: 20,
      minCosine: 0.5,
      includeArchived: true,
      publicOnly: true,
    });
    assert.equal(withArch.some((h) => h.card_id === archivedCard.card_id), true);

    // minCosine=null falls back to minSemanticScore; minCosine=0 overrides high minSemanticScore
    const highSem = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 10,
      docKinds: ["card"],
      minCosine: null,
      minSemanticScore: 0.9,
      publicOnly: true,
    });
    assert.deepEqual(highSem, []);
    const zeroMin = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 10,
      docKinds: ["card"],
      minCosine: 0,
      minSemanticScore: 0.9,
      publicOnly: true,
    });
    assert.equal(zeroMin.length, 1);

    // docKinds: ["post"] only returns posts (FTS path), docKinds: ["card", "post"] returns both
    const postOnlyFts = store.hybridSearch("omega_scope_token", null, { limit: 20, docKinds: ["post"], publicOnly: true });
    assert.ok(postOnlyFts.length > 0 && postOnlyFts.every((h) => h.doc_kind === "post"));
    const bothFts = store.hybridSearch("omega_scope_token", null, { limit: 20, docKinds: ["card", "post"], publicOnly: true });
    assert.ok(bothFts.some((h) => h.doc_kind === "card") && bothFts.some((h) => h.doc_kind === "post"));

    // Stale vector index row whose post was deleted directly is filtered out cleanly by passesHydratedFilters(null)
    store.searchVectors([1, 0], { limit: 5, publicOnly: true }); // warm cache
    store.db.prepare("DELETE FROM posts WHERE post_pk = ?").run(shadPost.post_pk);
    const afterDelete = store.hybridSearch("zz_no_fts_match", [1, 0], {
      limit: 1,
      corpus: "SHAD",
      docKinds: ["post"],
      minCosine: 0.5,
      publicOnly: true,
    });
    assert.deepEqual(afterDelete, []);
  } finally {
    cleanup();
  }
});

test("card recency uses card extracted_at over old backing post posted_at across FTS, vector, hybrid, cooccurrence, and runHybridQuery", async () => {
  const { store, cleanup } = makeTempVault();
  try {
    const nowMs = Date.parse("2026-12-09T12:00:00.000Z");
    const cutoffIso = storeMod.computeDaysCutoffIso(7, nowMs);
    const probeTerm = "card_recency_precedence_theta";
    const vec = [0, 1, 0, 0];

    const src = store.upsertSource({ slug: "fixture_public_cards_recency", source_kind: "channel", folder_tag: "AI" });

    const oldPost = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 1,
        permalink: "https://t.me/fixture_public_cards_recency/1",
        posted_at: "2026-01-01T00:00:00Z",
        raw_text: `Old post for ${probeTerm} mentioning Vintage-7-CardTest back in January.`,
      },
      src.slug
    );
    const recentPost = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 2,
        permalink: "https://t.me/fixture_public_cards_recency/2",
        posted_at: "2026-12-08T00:00:00Z",
        raw_text: `Recent post for ${probeTerm} published yesterday.`,
      },
      src.slug
    );

    // Recent card extracted 2026-12-08 from old post posted_at 2026-01-01 -> MUST be retained at days=7
    const recentCardOnOldPost = seedCard(store, {
      card_id: "ic_recent_on_old_post",
      source_id: src.source_id,
      post_pk: oldPost.post_pk,
      slug: src.slug,
      title: `Recent card on old post ${probeTerm} Vintage-7-CardTest`,
      quote: `Old post for ${probeTerm} mentioning Vintage-7-CardTest back in January.`,
      mechanism: `Card extracted recently from an older post for ${probeTerm} must pass days=7.`,
      permalink: oldPost.permalink,
    });
    // Old card extracted 2026-01-01 from recent post posted_at 2026-12-08 -> MUST be excluded at days=7
    const oldCardOnRecentPost = seedCard(store, {
      card_id: "ic_old_on_recent_post",
      source_id: src.source_id,
      post_pk: recentPost.post_pk,
      slug: src.slug,
      title: `Old card on recent post ${probeTerm}`,
      quote: `Recent post for ${probeTerm} published yesterday.`,
      mechanism: `Backdated card on recent post for ${probeTerm} must be excluded by card extracted_at.`,
      permalink: recentPost.permalink,
    });
    // Card with empty extracted_at falls back to recent post posted_at -> retained at days=7
    const emptyTsCardOnRecentPost = seedCard(store, {
      card_id: "ic_empty_ts_on_recent_post",
      source_id: src.source_id,
      post_pk: recentPost.post_pk,
      slug: src.slug,
      title: `Empty extracted_at card ${probeTerm}`,
      quote: `Recent post for ${probeTerm} published yesterday.`,
      mechanism: `Card with empty extracted_at falls back to post posted_at for ${probeTerm}.`,
      permalink: recentPost.permalink,
    });

    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2026-12-08T00:00:00Z", recentCardOnOldPost.card_id);
    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("2026-01-01T00:00:00Z", oldCardOnRecentPost.card_id);
    store.db.prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?").run("", emptyTsCardOnRecentPost.card_id);
    store.invalidateVectorIndex();

    for (const p of [oldPost, recentPost]) {
      store.upsertEmbedding({ entity_key: `post:${p.post_pk}`, doc_kind: "post", doc_pk: p.post_pk, values: vec, content_sha256: p.content_sha256 });
    }
    for (const c of [recentCardOnOldPost, oldCardOnRecentPost, emptyTsCardOnRecentPost]) {
      store.upsertEmbedding({ entity_key: `card:${c.card_id}`, doc_kind: "card", doc_pk: c.card_id, values: vec, content_sha256: `sha_${c.card_id}` });
    }

    const expectedCards = [
      `card:${recentCardOnOldPost.card_id}`,
      `card:${emptyTsCardOnRecentPost.card_id}`,
    ].sort();
    const expectedAll = [
      `post:${recentPost.post_pk}`,
      ...expectedCards,
    ].sort();

    // 1) FTS5
    const ftsCards = store.searchFts(probeTerm, { docKinds: ["card"], limit: 20, publicOnly: true, days: 7, nowMs });
    assert.deepEqual(ftsCards.map((r) => r.entity_key).sort(), expectedCards);
    const ftsAll = store.searchFts(probeTerm, { limit: 20, publicOnly: true, days: 7, nowMs });
    assert.deepEqual(ftsAll.map((r) => r.entity_key).sort(), expectedAll);

    // 2) Exact vector search
    const vecCards = store.searchVectors(vec, { docKinds: ["card"], limit: 20, publicOnly: true, cutoffIso });
    assert.deepEqual(vecCards.map((r) => r.entity_key).sort(), expectedCards);
    const vecAll = store.searchVectors(vec, { limit: 20, publicOnly: true, cutoffIso });
    assert.deepEqual(vecAll.map((r) => r.entity_key).sort(), expectedAll);

    // 3) hybridSearch (both FTS-only and hybrid vector)
    const hybFts = store.hybridSearch(probeTerm, null, { limit: 20, publicOnly: true, days: 7, nowMs });
    assert.deepEqual(hybFts.map((r) => r.entity_key).sort(), expectedAll);
    const hybVec = store.hybridSearch(probeTerm, vec, { limit: 20, minCosine: 0.5, publicOnly: true, days: 7, nowMs });
    assert.deepEqual(hybVec.map((r) => r.entity_key).sort(), expectedAll);

    // 4) hasEntityCooccurrence sees Vintage-7-CardTest via the recent card (even though backing post is old)
    assert.equal(store.hasEntityCooccurrence(["Vintage", "7", "CardTest"], { publicOnly: true, days: 7, nowMs }), true);

    // 5) runHybridQuery retains recentCardOnOldPost and exposes extracted_at
    const runRes = await runHybridQuery(store, probeTerm, {
      top: 20,
      mode: "hybrid",
      minCosine: 0.5,
      mmrEnabled: false,
      publicOnly: true,
      days: 7,
      nowMs,
      apiKey: "fixture",
      fetchImpl: makeMockEmbedFetch(vec),
    });
    assert.deepEqual(runRes.hits.map((h) => h.entity_key).sort(), expectedAll);
    const cardHit = runRes.hits.find((h) => h.card_id === recentCardOnOldPost.card_id);
    assert.equal(cardHit.extracted_at, "2026-12-08T00:00:00Z");
    assert.equal(cardHit.posted_at, "2026-01-01T00:00:00Z");
  } finally {
    cleanup();
  }
});
