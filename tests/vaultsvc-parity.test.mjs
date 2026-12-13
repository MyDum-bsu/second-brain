import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openVault } from "../src/vault/store.mjs";

async function loadAdapter() {
  try {
    return await import("../src/vault/vaultsvc-adapter.mjs");
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const adapter = await loadAdapter();

function requireAdapter() {
  assert.ok(adapter, "src/vault/vaultsvc-adapter.mjs must exist");
  assert.equal(typeof adapter.sanitizeVaultSvcText, "function", "must export sanitizeVaultSvcText");
  assert.equal(typeof adapter.executeVaultSvcSearch, "function", "must export executeVaultSvcSearch");
  return adapter;
}

function makeTempVault() {
  const dir = mkdtempSync(join(tmpdir(), "pi-vaultsvc-parity-"));
  const store = openVault(join(dir, "vault.sqlite"));
  return {
    store,
    cleanup() {
      store.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

function makeMockEmbedFetch(vector) {
  let calls = 0;
  const fn = async () => {
    calls += 1;
    return {
      ok: true,
      status: 200,
      async json() {
        return { embedding: { values: vector } };
      },
      async text() {
        return JSON.stringify({ embedding: { values: vector } });
      },
    };
  };
  fn.getCalls = () => calls;
  return fn;
}

function seedCard(
  store,
  {
    card_id,
    source_id,
    post_pk,
    slug,
    title,
    quote,
    mechanism,
    permalink,
    signal_score = 80,
    truth_status = "active",
    canonical_card_id = null,
    extracted_at = null,
  }
) {
  const card = store.upsertInsightCard(
    {
      card_id,
      source_id,
      post_pk,
      insight_type: "architecture",
      title,
      verbatim_quote: quote,
      concrete_mechanism: mechanism,
      original_permalink: permalink,
      signal_score,
      truth_status,
      model_used: "gemini-4-neon",
    },
    slug
  );
  if (canonical_card_id) {
    store.db
      .prepare("UPDATE insight_cards SET canonical_card_id = ? WHERE card_id = ?")
      .run(canonical_card_id, card_id);
  }
  if (extracted_at) {
    store.db
      .prepare("UPDATE insight_cards SET extracted_at = ? WHERE card_id = ?")
      .run(extracted_at, card_id);
  }
  return card;
}

function isoDaysAgo(days) {
  return new Date(Date.now() - days * 86400_000).toISOString();
}

test("sanitizeVaultSvcText redacts all required secret patterns, strips control/bidi chars, collapses whitespace, and truncates cleanly", () => {
  const { sanitizeVaultSvcText } = requireAdapter();

  const fakeGoogle = ["AIza", "SyDummyKey1234567890abcdef123456"].join("");
  const fakeSk = ["sk", "proj", "DummySecretKey1234567890abcdef"].join("-");
  const fakeGhp = ["ghp", "DummyGitHubToken1234567890abcdef"].join("_");
  const fakeGhPat = ["github", "pat", "11DummyFineGrained_Token1234567890"].join("_");
  const fakeBearer = ["Bearer", ["eyJ", "hbGciOiJIUzI1NiJ9.dummyPayload.sig123"].join("")].join(" ");
  const fakeTgBot = ["123456789", "AAHDummyTelegramBotToken12345678901"].join(":");
  const pemDash = "-".repeat(5);
  const pemMarker = (edge, kind) => `${pemDash}${edge} ${kind} ${["PRIVATE", "KEY"].join(" ")}${pemDash}`;
  const fakePem = [
    pemMarker("BEGIN", "RSA"),
    "DummyRsaKeyBodyLine1",
    "DummyRsaKeyBodyLine2",
    pemMarker("END", "RSA"),
  ].join("\n");
  const fakeTruncatedPem = `${pemMarker("BEGIN", "OPENSSH")}\nDummyOpenSshKeyBodyLine1`;

  const cases = [
    ["google", `key=${fakeGoogle} ok`, "SyDummyKey"],
    ["sk", `probeTerm ${fakeSk} ok`, "DummySecretKey"],
    ["ghp", `gh ${fakeGhp} ok`, "DummyGitHubToken"],
    ["github_pat", `pat ${fakeGhPat} ok`, "11DummyFineGrained"],
    ["bearer", `Authorization: ${fakeBearer} ok`, "dummyPayload"],
    ["tg_bot_standalone", `bot ${fakeTgBot} ok`, "AAHDummyTelegramBotToken"],
    ["tg_bot_url", `https://api.telegram.org/bot${fakeTgBot}/getMe`, "AAHDummyTelegramBotToken"],
    ["pem_closed", `before\n${fakePem}\nafter`, "DummyRsaKeyBodyLine1"],
    ["pem_unclosed", `prefix ${fakeTruncatedPem}`, "DummyOpenSshKeyBodyLine1"],
  ];

  for (const [label, input, leakedSubstr] of cases) {
    const out = sanitizeVaultSvcText(input);
    assert.ok(out.includes("[REDACTED]"), `${label} must include [REDACTED]: ${out}`);
    assert.ok(!out.includes(leakedSubstr), `${label} must not leak secret: ${out}`);
  }

  // Closed PEM preserves trailing non-secret text
  const pemOut = sanitizeVaultSvcText(`before\n${fakePem}\nafter`);
  assert.equal(pemOut, "before [REDACTED] after");

  // Non-secret hyphenated ML terms like scikit / sk-learn stay intact
  assert.equal(sanitizeVaultSvcText("Using sk-learn and task-1234567890abcdef cleanly"), "Using sk-learn and task-1234567890abcdef cleanly");

  // Control/bidi char embedded inside a secret is stripped before redaction so probeTerm cannot evade redaction
  const splitGoogle = `AIza\u0000Sy\u202EDummyKey1234567890abcdef`;
  const splitOut = sanitizeVaultSvcText(splitGoogle);
  assert.equal(splitOut, "[REDACTED]");

  // Strips C0/C1 control chars and bidi override/isolate chars, collapses whitespace
  const dirty = "  Hello\u0000\u0007\u001F\u007F\u0090\u202E\u2066\u2069\u200E\u200F\u061C\r\n\t  world   42  ";
  assert.equal(sanitizeVaultSvcText(dirty), "Hello world 42");

  // Null/undefined/empty, non-string, and maxChars edge cases
  assert.equal(sanitizeVaultSvcText(null), "");
  assert.equal(sanitizeVaultSvcText(undefined), "");
  assert.equal(sanitizeVaultSvcText(""), "");
  assert.equal(sanitizeVaultSvcText(42), "42");
  assert.equal(sanitizeVaultSvcText("hello", 0), "");
  assert.equal(sanitizeVaultSvcText("hello", -10), "");
  assert.equal(sanitizeVaultSvcText("hello", Number.NaN), "");
  assert.equal(sanitizeVaultSvcText("hello", Number.POSITIVE_INFINITY), "");
  assert.equal(sanitizeVaultSvcText("hello", 1), "h");
  assert.equal(sanitizeVaultSvcText("hello", 5), "hello");
  assert.equal(sanitizeVaultSvcText("hello world", 5.9), "hell…");
  assert.equal(sanitizeVaultSvcText("hello world", 6), "hello…");
  assert.equal(sanitizeVaultSvcText("hello world", 7), "hello…");
  assert.ok(sanitizeVaultSvcText("hello world", 7).length <= 7);

  // Default maxChars = 360
  const longText = "x".repeat(500);
  const truncated = sanitizeVaultSvcText(longText);
  assert.equal(truncated.length, 360);
  assert.ok(truncated.endsWith("…"));

  // Explicit null maxChars falls back to default 360
  assert.equal(sanitizeVaultSvcText(longText, null).length, 360);
});

test("executeVaultSvcSearch rejects invalid inputs and fails closed on public peer_* sources before touching store", async () => {
  const { executeVaultSvcSearch } = requireAdapter();

  let storeTouched = false;
  const poisonStore = new Proxy(
    {},
    {
      get() {
        storeTouched = true;
        throw new Error("STORE_MUST_NOT_BE_CALLED_ON_400");
      },
    }
  );

  const invalidCases = [
    // Bad body
    [null, {}, "invalid_body"],
    [undefined, {}, "invalid_body"],
    ["not-an-object", {}, "invalid_body"],
    [[], {}, "invalid_body"],
    // Bad scope
    [{ query: "valid" }, { scope: "admin" }, "invalid_scope"],
    [{ query: "valid" }, { scope: "" }, "invalid_scope"],
    [{ query: "valid" }, { scope: null }, "invalid_scope"],
    // Bad query
    [{}, {}, "invalid_query"],
    [{ query: null }, {}, "invalid_query"],
    [{ query: 123 }, {}, "invalid_query"],
    [{ query: "" }, {}, "invalid_query"],
    [{ query: "   \t\n  " }, {}, "invalid_query"],
    [{ query: "\u0000\u202E\u2066" }, {}, "invalid_query"],
    [{ query: "a".repeat(301) }, {}, "invalid_query"],
    // Bad limit
    [{ query: "ok", limit: "8" }, {}, "invalid_limit"],
    [{ query: "ok", limit: 1.5 }, {}, "invalid_limit"],
    [{ query: "ok", limit: Number.NaN }, {}, "invalid_limit"],
    [{ query: "ok", limit: Number.POSITIVE_INFINITY }, {}, "invalid_limit"],
    [{ query: "ok", limit: true }, {}, "invalid_limit"],
    // Bad mode
    [{ query: "ok", mode: "vector" }, {}, "invalid_mode"],
    [{ query: "ok", mode: "HYBRID" }, {}, "invalid_mode"],
    [{ query: "ok", mode: "" }, {}, "invalid_mode"],
    [{ query: "ok", mode: 42 }, {}, "invalid_mode"],
    // Bad kind
    [{ query: "ok", kind: "comment" }, {}, "invalid_kind"],
    [{ query: "ok", kind: "idea" }, {}, "invalid_kind"],
    [{ query: "ok", kind: "" }, {}, "invalid_kind"],
    [{ query: "ok", kind: 1 }, {}, "invalid_kind"],
    // Bad corpus
    [{ query: "ok", corpus: "unknown" }, {}, "invalid_corpus"],
    [{ query: "ok", corpus: "ai" }, {}, "invalid_corpus"],
    [{ query: "ok", corpus: "" }, {}, "invalid_corpus"],
    [{ query: "ok", corpus: 7 }, {}, "invalid_corpus"],
    // Bad days
    [{ query: "ok", days: 0 }, {}, "invalid_days"],
    [{ query: "ok", days: -5 }, {}, "invalid_days"],
    [{ query: "ok", days: 366 }, {}, "invalid_days"],
    [{ query: "ok", days: 7.5 }, {}, "invalid_days"],
    [{ query: "ok", days: "7" }, {}, "invalid_days"],
    [{ query: "ok", days: true }, {}, "invalid_days"],
    [{ query: "ok", days: Number.NaN }, {}, "invalid_days"],
    // Bad source
    [{ query: "ok", source: "" }, {}, "invalid_source"],
    [{ query: "ok", source: 99 }, {}, "invalid_source"],
    [{ query: "ok", source: "a".repeat(97) }, {}, "invalid_source"],
    [{ query: "ok", source: "../etc/passwd" }, {}, "invalid_source"],
    [{ query: "ok", source: "shad-open/../secret" }, {}, "invalid_source"],
    [{ query: "ok", source: "foo..bar" }, {}, "invalid_source"],
    [{ query: "ok", source: "/leading" }, {}, "invalid_source"],
    [{ query: "ok", source: "trailing/" }, {}, "invalid_source"],
    [{ query: "ok", source: "shad-open//course" }, {}, "invalid_source"],
    [{ query: "ok", source: "bad space" }, {}, "invalid_source"],
    [{ query: "ok", source: "bad?query=1" }, {}, "invalid_source"],
  ];

  for (const [body, opts, expectedError] of invalidCases) {
    const res = await executeVaultSvcSearch(poisonStore, body, opts);
    assert.equal(res.status, 400, `expected 400 for body=${JSON.stringify(body)} opts=${JSON.stringify(opts)}`);
    assert.deepEqual(res.payload, { ok: false, error: expectedError });
  }

  // Fail-closed public peer_* source rejection (case-insensitive)
  for (const peerSource of ["peer_999", "PEER_123", "Peer_abc"]) {
    const res = await executeVaultSvcSearch(poisonStore, { query: "hello", source: peerSource }, { scope: "public" });
    assert.equal(res.status, 400);
    assert.deepEqual(res.payload, { ok: false, error: "invalid_source" });
  }

  assert.equal(storeTouched, false, "store must never be queried on validation/security rejection");
});

test("executeVaultSvcSearch enforces public vs owner scope isolation and exact boundary inputs", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "prism_scope_parity_token";
    const queryVec = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const recentTs = isoDaysAgo(2);

    const publicSources = [
      store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" }),
      store.upsertSource({ slug: "fixture_ml_public_group", source_kind: "supergroup", folder_tag: "AI" }),
      store.upsertSource({ slug: "shad_lectures", source_kind: "channel", folder_tag: "SHAD" }),
      store.upsertSource({ slug: "shad-open/ai_agents_course", source_kind: "channel", folder_tag: "shad_open_repo" }),
      store.upsertSource({ slug: "handbook/ml", source_kind: "channel", folder_tag: "yandex_handbook" }),
      store.upsertSource({ slug: "fixture_shad_syllabus_2026", source_kind: "channel", folder_tag: "shad_syllabus" }),
      store.upsertSource({ slug: "peerless_fixture", source_kind: "channel", folder_tag: "AI" }),
    ];
    const privateSources = [
      store.upsertSource({ slug: "peer_999", source_kind: "channel", folder_tag: "AI" }),
      store.upsertSource({ slug: "PEER_888", source_kind: "supergroup", folder_tag: "AI" }),
      store.upsertSource({ slug: "secret_dm", source_kind: "private_chat", folder_tag: "AI" }),
      store.upsertSource({ slug: "fixture_chan_discussion", source_kind: "discussion_group", folder_tag: "AI" }),
    ];

    const expectedPublic = new Set(publicSources.map((s) => s.slug));
    const forbiddenPrivate = new Set(privateSources.map((s) => s.slug));

    // Distinct unit vectors: cosine 0.80 with queryVec (>= 0.65), pairwise cosine 0.64 (< 0.92 MMR cap)
    let msgSeq = 1;
    const allSources = [...publicSources, ...privateSources];
    for (let i = 0; i < allSources.length; i++) {
      const src = allSources[i];
      const msgId = msgSeq++;
      const docVec = Array(12).fill(0);
      docVec[0] = 0.8;
      docVec[i + 1] = 0.6;
      const permalink = src.slug.toLowerCase().startsWith("peer_")
        ? `https://t.me/c/${src.slug.slice(5)}/${msgId}`
        : `https://t.me/${src.slug}/${msgId}`;
      const post = store.upsertPost(
        {
          source_id: src.source_id,
          msg_id: msgId,
          permalink,
          posted_at: recentTs,
          raw_text: `Detailed note on ${probeTerm} from ${src.slug} verifying public and owner parity.`,
        },
        src.slug
      );
      store.upsertEmbedding({
        entity_key: `post:${post.post_pk}`,
        doc_kind: "post",
        doc_pk: post.post_pk,
        values: docVec,
        content_sha256: post.content_sha256,
      });
    }

    store.addIdea({
      title: `Private idea ${probeTerm}`,
      verbatim_text: `Confidential idea about ${probeTerm}`,
      project_slug: "general",
    });

    const mockFetch = makeMockEmbedFetch(queryVec);

    // 1) scope="public" returns only public sources (TG + SHAD + shad-open/* + handbook/* + shad_syllabus + peerless_fixture)
    const pubRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, limit: 20, mode: "hybrid" },
      { scope: "public", apiKey: "mock", fetchImpl: mockFetch }
    );
    assert.equal(pubRes.status, 200);
    assert.equal(pubRes.payload.ok, true);
    assert.equal(pubRes.payload.scope, "public");
    assert.equal(pubRes.payload.mode_used, "hybrid");
    assert.equal(typeof pubRes.payload.elapsed_ms, "number");
    assert.ok(pubRes.payload.elapsed_ms >= 0);
    assert.equal(pubRes.payload.count, pubRes.payload.hits.length);
    assert.ok(pubRes.payload.count > 0);

    const seenPublic = new Set();
    for (const hit of pubRes.payload.hits) {
      assert.deepEqual(
        Object.keys(hit).sort(),
        ["cosine", "id", "kind", "posted_at", "snippet", "source", "title", "truth_status", "url"]
      );
      assert.ok(expectedPublic.has(hit.source), `unexpected public hit source: ${hit.source}`);
      assert.ok(!forbiddenPrivate.has(hit.source), `private source leaked into public: ${hit.source}`);
      assert.equal(hit.kind, "post");
      assert.equal(hit.truth_status, null);
      assert.equal(typeof hit.cosine, "number");
      seenPublic.add(hit.source);
    }
    for (const slug of expectedPublic) {
      assert.ok(seenPublic.has(slug), `expected public source missing: ${slug}`);
    }

    // 2) peerless_fixture is accepted as explicit source in public scope (not blocked by /^peer_/iu)
    const peerlessRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, source: "peerless_fixture", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(peerlessRes.status, 200);
    assert.equal(peerlessRes.payload.count, 1);
    assert.equal(peerlessRes.payload.hits[0].source, "peerless_fixture");

    // 3) scope="owner" accesses peer_999 and secret_dm (private_chat) cleanly
    const ownerPeerRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, source: "peer_999", mode: "fts" },
      { scope: "owner" }
    );
    assert.equal(ownerPeerRes.status, 200);
    assert.equal(ownerPeerRes.payload.scope, "owner");
    assert.equal(ownerPeerRes.payload.count, 1);
    assert.equal(ownerPeerRes.payload.hits[0].source, "peer_999");

    const ownerDmRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, source: "secret_dm", mode: "fts" },
      { scope: "owner" }
    );
    assert.equal(ownerDmRes.status, 200);
    assert.equal(ownerDmRes.payload.count, 1);
    assert.equal(ownerDmRes.payload.hits[0].source, "secret_dm");

    // 4) Boundary valid inputs: 300-char query, 96-char source, limit clamping (0 -> 1, 99 -> 20), days=1 & 365
    const boundaryQuery = await executeVaultSvcSearch(
      store,
      { query: "q".repeat(300), source: "a".repeat(96), limit: 0, days: 1, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(boundaryQuery.status, 200);
    assert.equal(boundaryQuery.payload.count, 0);

    const clampLow = await executeVaultSvcSearch(
      store,
      { query: probeTerm, limit: -10, days: 365, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(clampLow.status, 200);
    assert.equal(clampLow.payload.count, 1);

    const clampHigh = await executeVaultSvcSearch(
      store,
      { query: probeTerm, limit: 99, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(clampHigh.status, 200);
    assert.ok(clampHigh.payload.count <= 20 && clampHigh.payload.count === expectedPublic.size);
  } finally {
    cleanup();
  }
});

test("executeVaultSvcSearch supports source, corpus, kind, days, trackUsage=false, hit sanitization, and repeated invocation", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "cobalt_filter_parity";
    const recentTs = isoDaysAgo(2);
    const oldTs = isoDaysAgo(60);
    const fakeSecret = ["AIza", "SyFilterHitSecret1234567890abcdef"].join("");

    const srcAi = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" });
    const srcOpen = store.upsertSource({ slug: "shad-open/ai_agents_course", source_kind: "channel", folder_tag: "shad_open_repo" });
    const srcHandbook = store.upsertSource({ slug: "handbook/ml", source_kind: "channel", folder_tag: "yandex_handbook" });

    const postAiRecent = store.upsertPost(
      {
        source_id: srcAi.source_id,
        msg_id: 10,
        permalink: `https://t.me/fixture_feed10/10?probeTerm=${fakeSecret}`,
        posted_at: recentTs,
        raw_text: `Recent post on ${probeTerm} with leaked key ${fakeSecret} and control\u202Echar.`,
      },
      srcAi.slug
    );
    const cardAiRecent = seedCard(store, {
      card_id: "ic_cobalt_recent",
      source_id: srcAi.source_id,
      post_pk: postAiRecent.post_pk,
      slug: srcAi.slug,
      title: `Card title ${probeTerm} ${fakeSecret}`,
      quote: `Recent post on ${probeTerm}`,
      mechanism: `Mechanism for ${probeTerm} containing secret ${fakeSecret} that must be redacted.`,
      permalink: `https://t.me/fixture_feed10/10`,
      extracted_at: recentTs,
    });

    // Old post in shad_open_repo
    store.upsertPost(
      {
        source_id: srcOpen.source_id,
        msg_id: 11,
        permalink: "https://github.com/yandexdataschool/ai_agents_course/blob/main/w1.md",
        posted_at: oldTs,
        raw_text: `Old seminar note about ${probeTerm} in shad_open_repo.`,
      },
      srcOpen.slug
    );

    // Recent post in yandex_handbook
    store.upsertPost(
      {
        source_id: srcHandbook.source_id,
        msg_id: 12,
        permalink: "https://education.yandex.ru/handbook/ml/article/test",
        posted_at: recentTs,
        raw_text: `Handbook chapter covering ${probeTerm} optimization fundamentals.`,
      },
      srcHandbook.slug
    );

    // Filter by corpus
    const openRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "shad_open_repo", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(openRes.status, 200);
    assert.equal(openRes.payload.count, 1);
    assert.equal(openRes.payload.hits[0].source, "shad-open/ai_agents_course");

    const hbRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "yandex_handbook", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(hbRes.status, 200);
    assert.equal(hbRes.payload.count, 1);
    assert.equal(hbRes.payload.hits[0].source, "handbook/ml");

    // Filter by kind="card" vs kind="post"
    const cardOnly = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "AI", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(cardOnly.status, 200);
    assert.equal(cardOnly.payload.count, 1);
    const hitCard = cardOnly.payload.hits[0];
    assert.equal(hitCard.id, `card:${cardAiRecent.card_id}`);
    assert.equal(hitCard.kind, "card");
    assert.equal(hitCard.truth_status, "active");
    assert.ok(hitCard.title.includes("[REDACTED]") && !hitCard.title.includes("SyFilterHitSecret"));
    assert.ok(hitCard.snippet.includes("[REDACTED]") && !hitCard.snippet.includes("SyFilterHitSecret"));

    // trackUsage: false -> card use_count stays 0 even after repeated invocations
    const cardOnlyRepeat = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "AI", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.deepEqual(cardOnlyRepeat.payload.hits, cardOnly.payload.hits);
    const usageRow = store.db
      .prepare("SELECT use_count FROM insight_cards WHERE card_id = ?")
      .get(cardAiRecent.card_id);
    assert.equal(usageRow.use_count, 0, "executeVaultSvcSearch must not increment card use_count");

    const postOnly = await executeVaultSvcSearch(
      store,
      { query: probeTerm, source: "fixture_feed10", kind: "post", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(postOnly.status, 200);
    assert.equal(postOnly.payload.count, 1);
    assert.equal(postOnly.payload.hits[0].kind, "post");
    assert.equal(postOnly.payload.hits[0].truth_status, null);
    assert.ok(!postOnly.payload.hits[0].snippet.includes("SyFilterHitSecret"));
    assert.ok(!postOnly.payload.hits[0].snippet.includes("\u202E"));
    assert.ok(!postOnly.payload.hits[0].url.includes("SyFilterHitSecret"));

    // Filter by days: days=7 excludes 60-day-old shad-open post; days=90 includes it
    const recentOnly = await executeVaultSvcSearch(
      store,
      { query: probeTerm, days: 7, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(recentOnly.status, 200);
    assert.ok(recentOnly.payload.hits.every((h) => h.source !== "shad-open/ai_agents_course"));

    const within90 = await executeVaultSvcSearch(
      store,
      { query: probeTerm, days: 90, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(within90.status, 200);
    assert.ok(within90.payload.hits.some((h) => h.source === "shad-open/ai_agents_course"));
  } finally {
    cleanup();
  }
});

test("executeVaultSvcSearch enforces E1-E4 flags: minCosine=0.65, boilerplate filter, entityHardNegGate, and canonical dedup", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const recentTs = isoDaysAgo(1);
    const srcOpen = store.upsertSource({ slug: "shad-open/ai_agents_course", source_kind: "channel", folder_tag: "shad_open_repo" });
    const srcAi = store.upsertSource({ slug: "fixture_feed36", source_kind: "channel", folder_tag: "AI" });
    const srcAi2 = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" });

    const pReal = store.upsertPost(
      {
        source_id: srcAi.source_id,
        msg_id: 1,
        permalink: "https://t.me/fixture_feed36/1",
        posted_at: recentTs,
        raw_text: "Qwen4-35B-A3B serving with vLLM MTP flags and speculative decoding.",
      },
      srcAi.slug
    );
    const pBoiler = store.upsertPost(
      {
        source_id: srcOpen.source_id,
        msg_id: 2,
        permalink: "https://github.com/y/a/blob/main/setup.ipynb",
        posted_at: recentTs,
        raw_text: "!pip install matplotlib\nfrom google.colab import userdata",
      },
      srcOpen.slug
    );
    store.db.prepare("UPDATE posts SET is_boilerplate = 1 WHERE post_pk = ?").run(pBoiler.post_pk);

    store.upsertEmbedding({
      entity_key: `post:${pReal.post_pk}`,
      doc_kind: "post",
      doc_pk: String(pReal.post_pk),
      values: [1, 0, 0, 0],
      content_sha256: pReal.content_sha256,
    });
    store.upsertEmbedding({
      entity_key: `post:${pBoiler.post_pk}`,
      doc_kind: "post",
      doc_pk: String(pBoiler.post_pk),
      values: [1, 0, 0, 0],
      content_sha256: pBoiler.content_sha256,
    });

    // Query vector with cosine 0.82 (above 0.65, below 0.90 hard-neg floor)
    const midCosFetch = makeMockEmbedFetch([0.82, 0.5723635, 0, 0]);

    // 1) Entity hard-neg gate abstains on ungrounded compound entity even at cosine 0.82
    const hardNeg = await executeVaultSvcSearch(
      store,
      { query: "YandexGPT-9-SuperNova speculative decoding", mode: "hybrid" },
      { scope: "public", apiKey: "fx", fetchImpl: midCosFetch }
    );
    assert.equal(hardNeg.status, 200);
    assert.equal(hardNeg.payload.mode_used, "hybrid");
    assert.equal(hardNeg.payload.count, 0);

    // 2) Real grounded compound entity passes and boilerplate post is excluded
    const realHit = await executeVaultSvcSearch(
      store,
      { query: "Qwen4-35B-A3B serving vLLM", mode: "hybrid" },
      { scope: "public", apiKey: "fx", fetchImpl: midCosFetch }
    );
    assert.equal(realHit.status, 200);
    assert.equal(realHit.payload.count, 1);
    assert.equal(realHit.payload.hits[0].id, `post:${pReal.post_pk}`);

    // 3) minCosine=0.65 abstains when vector cosine is 0.50 and no lexical overlap
    const lowCosFetch = makeMockEmbedFetch([0.5, 0.8660254, 0, 0]);
    const lowCos = await executeVaultSvcSearch(
      store,
      { query: "quantum hydroponics gardening", mode: "hybrid" },
      { scope: "public", apiKey: "fx", fetchImpl: lowCosFetch }
    );
    assert.equal(lowCos.status, 200);
    assert.equal(lowCos.payload.count, 0);

    // 4) dedupCanonical=true collapses duplicate card onto canonical card
    const pDup = store.upsertPost(
      {
        source_id: srcAi2.source_id,
        msg_id: 3,
        permalink: "https://t.me/fixture_feed10/3",
        posted_at: recentTs,
        raw_text: "Canonicaldedupxyz KV cache quantization notes.",
      },
      srcAi2.slug
    );
    const cCanon = seedCard(store, {
      card_id: "ic_canon_1",
      source_id: srcAi.source_id,
      post_pk: pReal.post_pk,
      slug: srcAi.slug,
      title: "Canonicaldedupxyz primary card",
      quote: "Qwen4-35B-A3B serving",
      mechanism: "Canonicaldedupxyz primary mechanism for KV cache quantization.",
      permalink: "https://t.me/fixture_feed36/1",
      extracted_at: recentTs,
    });
    seedCard(store, {
      card_id: "ic_canon_dup",
      source_id: srcAi2.source_id,
      post_pk: pDup.post_pk,
      slug: srcAi2.slug,
      title: "Canonicaldedupxyz duplicate card",
      quote: "Canonicaldedupxyz KV cache",
      mechanism: "Canonicaldedupxyz duplicate mechanism pointing to canonical card.",
      permalink: "https://t.me/fixture_feed10/3",
      canonical_card_id: cCanon.card_id,
      extracted_at: recentTs,
    });

    const dedupRes = await executeVaultSvcSearch(
      store,
      { query: "Canonicaldedupxyz", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(dedupRes.status, 200);
    assert.equal(dedupRes.payload.count, 1);
    assert.equal(dedupRes.payload.hits[0].id, `card:${cCanon.card_id}`);

    // 5) mmrEnabled=true deduplicates near-identical embeddings (> 0.92 pairwise cosine)
    const pMmr1 = store.upsertPost(
      {
        source_id: srcAi.source_id,
        msg_id: 20,
        permalink: "https://t.me/fixture_feed36/20",
        posted_at: recentTs,
        raw_text: "Mmrcollapsexyz note one about speculative KV cache compression.",
      },
      srcAi.slug
    );
    const pMmr2 = store.upsertPost(
      {
        source_id: srcAi2.source_id,
        msg_id: 21,
        permalink: "https://t.me/fixture_feed10/21",
        posted_at: recentTs,
        raw_text: "Mmrcollapsexyz note two about speculative KV cache compression.",
      },
      srcAi2.slug
    );
    store.upsertEmbedding({
      entity_key: `post:${pMmr1.post_pk}`,
      doc_kind: "post",
      doc_pk: String(pMmr1.post_pk),
      values: [0, 1, 0, 0],
      content_sha256: pMmr1.content_sha256,
    });
    store.upsertEmbedding({
      entity_key: `post:${pMmr2.post_pk}`,
      doc_kind: "post",
      doc_pk: String(pMmr2.post_pk),
      values: [0, 1, 0, 0],
      content_sha256: pMmr2.content_sha256,
    });
    const mmrRes = await executeVaultSvcSearch(
      store,
      { query: "Mmrcollapsexyz", kind: "post", mode: "hybrid" },
      { scope: "public", apiKey: "fx", fetchImpl: makeMockEmbedFetch([0, 1, 0, 0]) }
    );
    assert.equal(mmrRes.status, 200);
    assert.equal(mmrRes.payload.count, 1, "MMR must collapse identical vectors (> 0.92 cosine)");
  } finally {
    cleanup();
  }
});

test("executeVaultSvcSearch falls back cleanly from hybrid to fts on missing key, HTTP error, and timeout", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "fallback_resilience_token";
    const src = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" });
    store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 1,
        permalink: "https://t.me/fixture_feed10/1",
        posted_at: isoDaysAgo(1),
        raw_text: `Hybrid fallback test post containing ${probeTerm} for offline FTS recovery.`,
      },
      src.slug
    );

    // 1) Missing apiKey (null / whitespace) -> skips fetchImpl completely and uses FTS
    let fetchCalled = false;
    const spyFetch = async () => {
      fetchCalled = true;
      throw new Error("SHOULD_NOT_CALL_FETCH_WITHOUT_API_KEY");
    };
    for (const badKey of [null, "", "   "]) {
      const noKeyRes = await executeVaultSvcSearch(
        store,
        { query: probeTerm, mode: "hybrid" },
        { scope: "public", apiKey: badKey, fetchImpl: spyFetch }
      );
      assert.equal(noKeyRes.status, 200);
      assert.equal(noKeyRes.payload.mode_used, "fts");
      assert.equal(noKeyRes.payload.count, 1);
      assert.equal(noKeyRes.payload.hits[0].cosine, null);
    }
    assert.equal(fetchCalled, false, "fetchImpl must not be called when apiKey is missing");

    // 2) HTTP error (401 -> no retry, immediate fallback)
    const httpErrFetch = async () => ({
      ok: false,
      status: 401,
      async text() {
        return "unauthorized";
      },
    });
    const httpErrRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, mode: "hybrid" },
      { scope: "public", apiKey: "mock", fetchImpl: httpErrFetch }
    );
    assert.equal(httpErrRes.status, 200);
    assert.equal(httpErrRes.payload.mode_used, "fts");
    assert.equal(httpErrRes.payload.count, 1);

    // 3) Timeout / network rejection
    const timeoutFetch = async () => {
      const err = new Error("The operation was aborted due to timeout");
      err.name = "TimeoutError";
      throw err;
    };
    const timeoutRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, mode: "hybrid" },
      { scope: "public", apiKey: "mock", fetchImpl: timeoutFetch }
    );
    assert.equal(timeoutRes.status, 200);
    assert.equal(timeoutRes.payload.mode_used, "fts");
    assert.equal(timeoutRes.payload.count, 1);
  } finally {
    cleanup();
  }
});

test("executeVaultSvcSearch runs rerankerFn on non-empty hits and fails open on errors or invalid returns", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "reranker_hook_parity";
    const fakeSecret = ["ghp", "RerankerSecret1234567890abcdef"].join("_");
    const src = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" });
    const recentTs = isoDaysAgo(1);

    const p1 = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 1,
        permalink: "https://t.me/fixture_feed10/1",
        posted_at: recentTs,
        raw_text: `First candidate ${probeTerm} ${probeTerm} alpha with ${fakeSecret}.`,
      },
      src.slug
    );
    const p2 = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 2,
        permalink: "https://t.me/fixture_feed10/2",
        posted_at: recentTs,
        raw_text: `Second candidate ${probeTerm} beta explanation.`,
      },
      src.slug
    );

    const baseline = await executeVaultSvcSearch(
      store,
      { query: probeTerm, mode: "fts" },
      { scope: "public" }
    );
    assert.equal(baseline.status, 200);
    assert.equal(baseline.payload.count, 2);
    const baselineIds = baseline.payload.hits.map((h) => h.id);
    assert.deepEqual(new Set(baselineIds), new Set([`post:${p1.post_pk}`, `post:${p2.post_pk}`]));

    // 1) Async reranker reverses order and receives already-sanitized hits
    let receivedQuery = null;
    let receivedHits = null;
    const reversedRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, mode: "fts" },
      {
        scope: "public",
        rerankerFn: async (q, candidates) => {
          receivedQuery = q;
          receivedHits = candidates;
          return [candidates[1], candidates[0]];
        },
      }
    );
    assert.equal(receivedQuery, probeTerm);
    assert.equal(receivedHits.length, 2);
    assert.ok(receivedHits.every((h) => !h.snippet.includes("RerankerSecret")), "reranker must receive sanitized hits");
    assert.deepEqual(
      reversedRes.payload.hits.map((h) => h.id),
      [baselineIds[1], baselineIds[0]]
    );

    // 2) Sync reranker returning a top-1 subset
    const subsetRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, mode: "fts" },
      {
        scope: "public",
        rerankerFn: (_q, candidates) => [candidates[1]],
      }
    );
    assert.equal(subsetRes.payload.count, 1);
    assert.equal(subsetRes.payload.hits[0].id, baselineIds[1]);

    // 3) Reranker is NOT invoked when Stage-1 hits are empty
    let calledOnEmpty = false;
    const emptyRes = await executeVaultSvcSearch(
      store,
      { query: "nonexistent_zzzz_token_987654", mode: "fts" },
      {
        scope: "public",
        rerankerFn: () => {
          calledOnEmpty = true;
          return [];
        },
      }
    );
    assert.equal(emptyRes.status, 200);
    assert.equal(emptyRes.payload.count, 0);
    assert.equal(calledOnEmpty, false);

    // 4) Fail-open fallback to Stage-1 hits on sync throw, async reject, mutation-before-throw, or invalid return
    const badRerankers = [
      () => {
        throw new Error("sync boom");
      },
      async () => {
        throw new Error("async boom");
      },
      (_q, candidates) => {
        candidates[0].snippet = "MUTATED_BY_BAD_RERANKER";
        throw new Error("mutated then failed");
      },
      () => null,
      () => undefined,
      () => "not-an-array",
      () => ({ hits: [] }),
      () => [],
      () => [null],
      () => [{}],
      () => [{ id: "post:999999" }],
      (_q, candidates) => [candidates[0], candidates[0]],
    ];

    for (const badFn of badRerankers) {
      const res = await executeVaultSvcSearch(
        store,
        { query: probeTerm, mode: "fts" },
        { scope: "public", rerankerFn: badFn }
      );
      assert.equal(res.status, 200);
      assert.deepEqual(res.payload.hits, baseline.payload.hits);
      assert.equal(res.payload.count, baseline.payload.count);
    }
  } finally {
    cleanup();
  }
});

test("executeVaultSvcSearch covers default options, default/max limit clamping, all 5 corpora, null optional fields, and sparse hit formatting", async () => {
  const { executeVaultSvcSearch } = requireAdapter();
  const { store, cleanup } = makeTempVault();
  try {
    const probeTerm = "zenith_limit_corpus_token";
    const recentTs = isoDaysAgo(1);
    const srcAi = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", folder_tag: "AI" });
    const srcShad = store.upsertSource({ slug: "shad_lectures", source_kind: "channel", folder_tag: "SHAD" });
    const srcSyl = store.upsertSource({ slug: "fixture_shad_syllabus_2026", source_kind: "channel", folder_tag: "shad_syllabus" });

    // Seed 23 distinct posts in AI to verify default limit=8 and max clamp limit=20
    for (let i = 1; i <= 23; i++) {
      store.upsertPost(
        {
          source_id: srcAi.source_id,
          msg_id: 100 + i,
          permalink: `https://t.me/fixture_feed10/${100 + i}`,
          posted_at: recentTs,
          raw_text: `Entry #${i} about ${probeTerm} scaling laws and batch scheduling.`,
        },
        srcAi.slug
      );
    }

    store.upsertPost(
      {
        source_id: srcShad.source_id,
        msg_id: 201,
        permalink: "https://t.me/fixture_shad_lectures/201",
        posted_at: recentTs,
        raw_text: `SHAD video lecture covering ${probeTerm} variational inference.`,
      },
      srcShad.slug
    );
    store.upsertPost(
      {
        source_id: srcSyl.source_id,
        msg_id: 202,
        permalink: "https://t.me/fixture_shad_syllabus_2026/202",
        posted_at: recentTs,
        raw_text: `SHAD syllabus schedule mentioning ${probeTerm} seminar.`,
      },
      srcSyl.slug
    );

    // 1) Omitted 3rd options arg defaults to scope="public", limit=8, mode="hybrid" -> falls back to "fts"
    const defaultOptsRes = await executeVaultSvcSearch(store, { query: probeTerm });
    assert.equal(defaultOptsRes.status, 200);
    assert.equal(defaultOptsRes.payload.scope, "public");
    assert.equal(defaultOptsRes.payload.mode_used, "fts");
    assert.equal(defaultOptsRes.payload.count, 8);

    // 2) Explicit null optional fields use defaults and limit=50 clamps to 20
    const nullOptsRes = await executeVaultSvcSearch(store, {
      query: probeTerm,
      limit: null,
      mode: null,
      days: null,
      source: null,
      corpus: null,
      kind: null,
    });
    assert.equal(nullOptsRes.status, 200);
    assert.equal(nullOptsRes.payload.count, 8);

    const maxClampRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, limit: 50, mode: "fts" },
      {
        scope: "public",
        apiKey: "unused",
        fetchImpl: async () => {
          throw new Error("FETCH_MUST_NOT_RUN_IN_FTS_MODE");
        },
      }
    );
    assert.equal(maxClampRes.status, 200);
    assert.equal(maxClampRes.payload.mode_used, "fts");
    assert.equal(maxClampRes.payload.count, 20);

    // 3) shad_video and shad_syllabus corpora filter accurately
    const shadRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "shad_video", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(shadRes.status, 200);
    assert.equal(shadRes.payload.count, 1);
    assert.equal(shadRes.payload.hits[0].source, "shad_lectures");

    const sylRes = await executeVaultSvcSearch(
      store,
      { query: probeTerm, corpus: "shad_syllabus", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(sylRes.status, 200);
    assert.equal(sylRes.payload.count, 1);
    assert.equal(sylRes.payload.hits[0].source, "fixture_shad_syllabus_2026");

    // 4) Sparse hit formatting: null permalink, null posted_at, card snippet fallbacks (verbatim_quote / why_it_matters / empty)
    const sparsePost = store.upsertPost(
      {
        source_id: srcAi.source_id,
        msg_id: 300,
        permalink: "",
        posted_at: null,
        raw_text: "",
      },
      srcAi.slug
    );
    // Index sparse post via title_text so FTS matches while raw_text/text_preview is empty
    store.db
      .prepare("UPDATE vault_fts SET title_text = ?, body_text = ? WHERE entity_key = ?")
      .run("sparsepostfallbackxyz", "sparsepostfallbackxyz snippet body", `post:${sparsePost.post_pk}`);

    const sparsePostRes = await executeVaultSvcSearch(
      store,
      { query: "sparsepostfallbackxyz", kind: "post", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(sparsePostRes.status, 200);
    assert.equal(sparsePostRes.payload.count, 1);
    assert.equal(sparsePostRes.payload.hits[0].url, null);
    assert.equal(sparsePostRes.payload.hits[0].posted_at, null);
    assert.ok(sparsePostRes.payload.hits[0].snippet.includes("sparsepostfallbackxyz"));

    // Vector-only hit on empty-text post hits empty post snippet fallback
    store.upsertEmbedding({
      entity_key: `post:${sparsePost.post_pk}`,
      doc_kind: "post",
      doc_pk: String(sparsePost.post_pk),
      values: [0, 0, 1, 0],
      content_sha256: sparsePost.content_sha256,
    });
    const sparseVecRes = await executeVaultSvcSearch(
      store,
      { query: "vector only lookup", source: "fixture_feed10", kind: "post", mode: "hybrid" },
      { scope: "public", apiKey: "fx", fetchImpl: makeMockEmbedFetch([0, 0, 1, 0]) }
    );
    assert.equal(sparseVecRes.status, 200);
    assert.equal(sparseVecRes.payload.count, 1);
    assert.equal(sparseVecRes.payload.hits[0].id, `post:${sparsePost.post_pk}`);
    assert.equal(sparseVecRes.payload.hits[0].snippet, "");

    // Card falling back from empty concrete_mechanism -> verbatim_quote, and posted_at -> extracted_at
    const cardQuote = seedCard(store, {
      card_id: "ic_sparse_quote",
      source_id: srcAi.source_id,
      post_pk: sparsePost.post_pk,
      slug: srcAi.slug,
      title: "SparseQuoteCardxyz",
      quote: "Verbatim quote fallback text",
      mechanism: "",
      permalink: "",
      truth_status: "contested",
      extracted_at: recentTs,
    });
    const quoteRes = await executeVaultSvcSearch(
      store,
      { query: "SparseQuoteCardxyz", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(quoteRes.status, 200);
    assert.equal(quoteRes.payload.hits[0].id, `card:${cardQuote.card_id}`);
    assert.equal(quoteRes.payload.hits[0].snippet, "Verbatim quote fallback text");
    assert.equal(quoteRes.payload.hits[0].posted_at, recentTs);
    assert.equal(quoteRes.payload.hits[0].url, null);
    assert.equal(quoteRes.payload.hits[0].truth_status, "contested");

    // Card falling back from empty concrete_mechanism + verbatim_quote -> why_it_matters
    store.upsertInsightCard(
      {
        card_id: "ic_sparse_why",
        source_id: srcAi.source_id,
        post_pk: sparsePost.post_pk,
        insight_type: "architecture",
        title: "SparseWhyCardxyz",
        verbatim_quote: "",
        concrete_mechanism: "",
        why_it_matters: "Why it matters fallback text",
        original_permalink: "",
        signal_score: 70,
        model_used: "gemini-4-neon",
      },
      srcAi.slug
    );
    const whyRes = await executeVaultSvcSearch(
      store,
      { query: "SparseWhyCardxyz", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(whyRes.status, 200);
    assert.equal(whyRes.payload.hits[0].snippet, "Why it matters fallback text");

    // Card with all three snippet fields empty -> empty string snippet
    store.upsertInsightCard(
      {
        card_id: "ic_sparse_empty",
        source_id: srcAi.source_id,
        post_pk: sparsePost.post_pk,
        insight_type: "architecture",
        title: "SparseEmptyCardxyz",
        verbatim_quote: "",
        concrete_mechanism: "",
        why_it_matters: "",
        original_permalink: "",
        signal_score: 70,
        model_used: "gemini-4-neon",
      },
      srcAi.slug
    );
    const emptyCardRes = await executeVaultSvcSearch(
      store,
      { query: "SparseEmptyCardxyz", kind: "card", mode: "fts" },
      { scope: "public" }
    );
    assert.equal(emptyCardRes.status, 200);
    assert.equal(emptyCardRes.payload.hits[0].snippet, "");
  } finally {
    cleanup();
  }
});
