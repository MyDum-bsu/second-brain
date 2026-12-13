import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir, homedir } from "node:os";
import { join } from "node:path";

async function loadVertexReranker() {
  try {
    return await import("../src/intelligence/reranker-vertex.mjs");
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const originalProject = process.env.GOOGLE_CLOUD_PROJECT;
process.env.GOOGLE_CLOUD_PROJECT = "demo-project";
const vertex = await loadVertexReranker();
const { buildRerankPassage } = await import("../src/intelligence/reranker.mjs");
if (originalProject === undefined) delete process.env.GOOGLE_CLOUD_PROJECT;
else process.env.GOOGLE_CLOUD_PROJECT = originalProject;

function requireVertex() {
  assert.ok(vertex, "src/intelligence/reranker-vertex.mjs must exist");
  for (const name of [
    "VERTEX_RANK_MODEL",
    "VERTEX_RANK_PRICING_PER_1K_QUERIES",
    "DEFAULT_VERTEX_ADC_PATH",
    "DEFAULT_VERTEX_PROJECT",
    "loadVertexAdcAccessToken",
    "rerankCandidatesWithVertex",
  ]) {
    assert.ok(name in vertex, `src/intelligence/reranker-vertex.mjs must export ${name}`);
  }
  return vertex;
}

function withTempAdc(t, payload, filename = "adc.json") {
  const dir = mkdtempSync(join(tmpdir(), "pi-vertex-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const filePath = join(dir, filename);
  if (payload !== undefined) {
    const raw = typeof payload === "string" ? payload : JSON.stringify(payload);
    writeFileSync(filePath, raw, "utf8");
  }
  return filePath;
}

function makeOauthFetch(responses) {
  const queue = Array.isArray(responses) ? [...responses] : [responses];
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, init });
    const next = queue.length > 1 ? queue.shift() : queue[0];
    if (typeof next === "function") return next(url, init, calls.length);
    const status = next.status ?? 200;
    const ok = next.ok ?? (status >= 200 && status < 300);
    return {
      ok,
      status,
      async json() {
        return next.json;
      },
      async text() {
        return next.text ?? JSON.stringify(next.json ?? "");
      },
    };
  };
  fetchImpl.calls = calls;
  return fetchImpl;
}

function makeRankFetch(recordsOrHandler, { status = 200, text = "err" } = {}) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    const parsedBody = init?.body ? JSON.parse(init.body) : null;
    calls.push({ url, init, body: parsedBody });
    if (typeof recordsOrHandler === "function") {
      return recordsOrHandler(url, init, parsedBody, calls.length);
    }
    const ok = status >= 200 && status < 300;
    return {
      ok,
      status,
      async json() {
        return recordsOrHandler;
      },
      async text() {
        return text;
      },
    };
  };
  fetchImpl.calls = calls;
  return fetchImpl;
}

test("reranker-vertex.mjs exports exact constants and functions", () => {
  const mod = requireVertex();
  assert.equal(mod.VERTEX_RANK_MODEL, "semantic-ranker-default-004");
  assert.equal(mod.VERTEX_RANK_PRICING_PER_1K_QUERIES, 1.0);
  assert.equal(
    mod.DEFAULT_VERTEX_ADC_PATH,
    join(homedir(), ".config/gcloud/application_default_credentials.json")
  );
  assert.equal(mod.DEFAULT_VERTEX_PROJECT, "demo-project");
  assert.equal(typeof mod.loadVertexAdcAccessToken, "function");
  assert.equal(typeof mod.rerankCandidatesWithVertex, "function");
});

test("loadVertexAdcAccessToken exchanges refresh_token, caches with 60s skew, and refreshes after expiry", async (t) => {
  const { loadVertexAdcAccessToken } = requireVertex();
  const adcPath = withTempAdc(t, {
    type: "authorized_user",
    client_id: "test-client-id",
    client_secret: "client",
    refresh_token: "refresh",
    quota_project_id: "adc-quota-proj",
  });

  let clock = 1_000_000;
  const cache = new Map();
  const mockFetch = makeOauthFetch([
    { status: 200, json: { access_token: "key1", expires_in: 3600 } },
    { status: 200, json: { access_token: "key2", expires_in: 1800 } },
  ]);

  const first = await loadVertexAdcAccessToken({
    adcPath,
    fetchImpl: mockFetch,
    now: () => clock,
    cache,
  });

  assert.equal(mockFetch.calls.length, 1);
  assert.equal(mockFetch.calls[0].url, "https://oauth2.googleapis.com/token");
  assert.equal(mockFetch.calls[0].init.method, "POST");
  assert.equal(mockFetch.calls[0].init.headers["Content-Type"], "application/x-www-form-urlencoded");
  assert.ok(mockFetch.calls[0].init.signal instanceof AbortSignal);

  const sentParams = new URLSearchParams(mockFetch.calls[0].init.body);
  assert.equal(sentParams.get("client_id"), "test-client-id");
  assert.equal(sentParams.get("client_secret"), "client");
  assert.equal(sentParams.get("refresh_token"), "refresh");
  assert.equal(sentParams.get("grant_type"), "refresh_token");

  assert.deepEqual(first, {
    accessToken: "key1",
    expiresAtMs: 1_000_000 + 3600_000 - 60_000,
    quotaProject: "adc-quota-proj",
  });

  // 1ms before the 60s skew window -> still cached
  clock = 1_000_000 + 3600_000 - 60_000 - 1;
  const cachedHit = await loadVertexAdcAccessToken({
    adcPath,
    fetchImpl: mockFetch,
    now: () => clock,
    cache,
  });
  assert.equal(mockFetch.calls.length, 1);
  assert.equal(cachedHit.accessToken, "key1");

  // Exact expiry boundary (60s before OAuth expiry) -> refreshes
  clock = 1_000_000 + 3600_000 - 60_000;
  const refreshed = await loadVertexAdcAccessToken({
    adcPath,
    fetchImpl: mockFetch,
    now: () => clock,
    cache,
  });
  assert.equal(mockFetch.calls.length, 2);
  assert.equal(refreshed.accessToken, "key2");
  assert.equal(refreshed.expiresAtMs, clock + 1800_000 - 60_000);
  assert.equal(refreshed.quotaProject, "adc-quota-proj");
});

test("loadVertexAdcAccessToken honors env var path precedence, optional quota_project_id, and default expires_in", async (t) => {
  const { loadVertexAdcAccessToken } = requireVertex();
  const envAdc1 = withTempAdc(t, {
    client_id: "cid-pi",
    client_secret: "sec-pi",
    refresh_token: "ref-pi",
  });
  const envAdc2 = withTempAdc(t, {
    client_id: "cid-gac",
    client_secret: "sec-gac",
    refresh_token: "ref-gac",
    quota_project_id: "gac-proj",
  });

  const prevPi = process.env.PI_VERTEX_ADC_PATH;
  const prevGac = process.env.GOOGLE_APPLICATION_CREDENTIALS;
  t.after(() => {
    if (prevPi === undefined) delete process.env.PI_VERTEX_ADC_PATH;
    else process.env.PI_VERTEX_ADC_PATH = prevPi;
    if (prevGac === undefined) delete process.env.GOOGLE_APPLICATION_CREDENTIALS;
    else process.env.GOOGLE_APPLICATION_CREDENTIALS = prevGac;
  });

  process.env.PI_VERTEX_ADC_PATH = envAdc1;
  process.env.GOOGLE_APPLICATION_CREDENTIALS = envAdc2;
  const mock1 = makeOauthFetch({ status: 200, json: { access_token: "tok-pi" } });
  const r1 = await loadVertexAdcAccessToken({ fetchImpl: mock1, now: () => 500_000, cache: new Map() });
  assert.equal(r1.accessToken, "tok-pi");
  assert.equal(r1.quotaProject, null);
  assert.equal(r1.expiresAtMs, 500_000 + 3600_000 - 60_000);
  assert.equal(new URLSearchParams(mock1.calls[0].init.body).get("client_id"), "cid-pi");

  delete process.env.PI_VERTEX_ADC_PATH;
  const mock2 = makeOauthFetch({ status: 200, json: { access_token: "tok-gac", expires_in: 600 } });
  const r2 = await loadVertexAdcAccessToken({ fetchImpl: mock2, now: () => 500_000, cache: new Map() });
  assert.equal(r2.accessToken, "tok-gac");
  assert.equal(r2.quotaProject, "gac-proj");
  assert.equal(new URLSearchParams(mock2.calls[0].init.body).get("client_id"), "cid-gac");

  // Unset both env vars -> resolves to DEFAULT_VERTEX_ADC_PATH (verified via injected cache, zero host FS read)
  delete process.env.GOOGLE_APPLICATION_CREDENTIALS;
  const { DEFAULT_VERTEX_ADC_PATH } = requireVertex();
  const preseeded = new Map([
    [DEFAULT_VERTEX_ADC_PATH, { accessToken: "local", expiresAtMs: 9_999_999, quotaProject: "qp-default" }],
  ]);
  const r3 = await loadVertexAdcAccessToken({ fetchImpl: makeOauthFetch([]), now: () => 500_000, cache: preseeded });
  assert.equal(r3.accessToken, "local");
  assert.equal(r3.quotaProject, "qp-default");

  // cache: null disables caching and non-positive expires_in falls back to 3600s
  const mockNoCache = makeOauthFetch([
    { status: 200, json: { access_token: "key3", expires_in: 0 } },
    { status: 200, json: { access_token: "key4", expires_in: -10 } },
  ]);
  const nc1 = await loadVertexAdcAccessToken({ adcPath: envAdc1, fetchImpl: mockNoCache, now: () => 100_000, cache: null });
  const nc2 = await loadVertexAdcAccessToken({ adcPath: envAdc1, fetchImpl: mockNoCache, now: () => 100_000, cache: null });
  assert.equal(mockNoCache.calls.length, 2);
  assert.equal(nc1.accessToken, "key3");
  assert.equal(nc1.expiresAtMs, 100_000 + 3600_000 - 60_000);
  assert.equal(nc2.accessToken, "key4");
  assert.equal(nc2.expiresAtMs, 100_000 + 3600_000 - 60_000);
});

test("loadVertexAdcAccessToken fails closed on missing/bad ADC or HTTP 401 without leaking secrets", async (t) => {
  const { loadVertexAdcAccessToken } = requireVertex();

  const missingPath = withTempAdc(t, undefined, "does-not-exist.json");
  await assert.rejects(
    () => loadVertexAdcAccessToken({ adcPath: missingPath, fetchImpl: makeOauthFetch([]), cache: new Map() }),
    /VERTEX_ADC_READ_ERROR/
  );
  const prevPi = process.env.PI_VERTEX_ADC_PATH;
  t.after(() => {
    if (prevPi === undefined) delete process.env.PI_VERTEX_ADC_PATH;
    else process.env.PI_VERTEX_ADC_PATH = prevPi;
  });
  process.env.PI_VERTEX_ADC_PATH = missingPath;
  await assert.rejects(() => loadVertexAdcAccessToken(), /VERTEX_ADC_READ_ERROR/);

  const badJsonPath = withTempAdc(t, "{not-valid-json");
  await assert.rejects(
    () => loadVertexAdcAccessToken({ adcPath: badJsonPath, fetchImpl: makeOauthFetch([]), cache: new Map() }),
    /VERTEX_ADC_BAD_JSON/
  );

  for (const invalidRaw of ["null", "[]", '"str"']) {
    const nonObjectPath = withTempAdc(t, invalidRaw);
    await assert.rejects(
      () => loadVertexAdcAccessToken({ adcPath: nonObjectPath, fetchImpl: makeOauthFetch([]), cache: new Map() }),
      /VERTEX_ADC_INVALID/
    );
  }

  for (const partialAdc of [
    { client_secret: "s", refresh_token: "r" },
    { client_id: "i", refresh_token: "r" },
    { client_id: "i", client_secret: "s" },
  ]) {
    const missingFieldPath = withTempAdc(t, partialAdc);
    await assert.rejects(
      () => loadVertexAdcAccessToken({ adcPath: missingFieldPath, fetchImpl: makeOauthFetch([]), cache: new Map() }),
      /VERTEX_ADC_MISSING_FIELDS/
    );
  }

  const validPath = withTempAdc(t, {
    client_id: "cid-secret-check",
    client_secret: "SEC_999",
    refresh_token: "REF_888",
  });

  await assert.rejects(
    () =>
      loadVertexAdcAccessToken({
        adcPath: validPath,
        fetchImpl: makeOauthFetch({ status: 401, json: { error: "invalid_grant" } }),
        cache: new Map(),
      }),
    (err) => {
      assert.match(err.message, /VERTEX_OAUTH_HTTP_401/);
      assert.doesNotMatch(err.message, /SEC_999/);
      assert.doesNotMatch(err.message, /REF_888/);
      return true;
    }
  );

  for (const badTokenJson of [{ expires_in: 3600 }, { access_token: "" }, null]) {
    await assert.rejects(
      () =>
        loadVertexAdcAccessToken({
          adcPath: validPath,
          fetchImpl: makeOauthFetch({ status: 200, json: badTokenJson }),
          cache: new Map(),
        }),
      /VERTEX_OAUTH_MISSING_TOKEN/
    );
  }
});

test("rerankCandidatesWithVertex fast-paths empty, null, and undefined candidates with zero cost", async () => {
  const { rerankCandidatesWithVertex, VERTEX_RANK_MODEL } = requireVertex();
  let fetchCalled = false;
  let budgetCalled = false;
  const fetchImpl = async () => {
    fetchCalled = true;
    throw new Error("should not call fetch");
  };
  const budgetTracker = {
    recordCost() {
      budgetCalled = true;
    },
  };

  for (const empty of [[], null, undefined]) {
    const res = await rerankCandidatesWithVertex("query", empty, {
      fetchImpl,
      budgetTracker,
      accessToken: "tok",
    });
    assert.deepEqual(res, {
      hits: [],
      abstainedByReranker: false,
      maxVertexScore: 0,
      elapsedMs: 0,
      costUsd: 0,
      reranker: VERTEX_RANK_MODEL,
    });
  }

  const defaultOptsEmpty = await rerankCandidatesWithVertex("query", []);
  assert.equal(defaultOptsEmpty.reranker, VERTEX_RANK_MODEL);
  assert.deepEqual(defaultOptsEmpty.hits, []);

  const customModelRes = await rerankCandidatesWithVertex("query", [], {
    model: "semantic-ranker-custom",
    fetchImpl,
  });
  assert.equal(customModelRes.reranker, "semantic-ranker-custom");
  assert.equal(fetchCalled, false);
  assert.equal(budgetCalled, false);
});

test("rerankCandidatesWithVertex reorders candidates, blends scores accurately, and sends exact Discovery Engine payload", async () => {
  const { rerankCandidatesWithVertex, VERTEX_RANK_MODEL } = requireVertex();
  const longTitle = "A".repeat(150);
  const candidates = [
    {
      doc_key: "doc-0",
      title: longTitle,
      source_slug: "fixture_chan_a",
      truth_status: "active",
      snippet: "First base hit with high RRF score but weak semantic relevance.",
      score: 10,
    },
    {
      doc_key: "doc-1",
      title: "Sparse Attention",
      source_slug: "fixture_chan_b",
      truth_status: "active",
      concrete_mechanism: "Uses block-sparse attention kernels for 4x speed.",
      score: 5,
    },
    {
      doc_key: "doc-2",
      source_slug: "chan_c",
      truth_status: "active",
      snippet: "Exact target answer with lowest base score.",
      score: 0,
    },
  ];

  const mockFetch = makeRankFetch({
    records: [
      { id: "2", score: 0.92 },
      { id: "1", score: 0.60 },
      { id: "0", score: 0.10 },
    ],
  });

  const res = await rerankCandidatesWithVertex("target answer mechanism", candidates, {
    top: 3,
    maxChars: 200,
    blendAlpha: 0.85,
    projectId: "proj-explicit",
    accessToken: "direct",
    fetchImpl: mockFetch,
  });

  assert.equal(mockFetch.calls.length, 1);
  const call = mockFetch.calls[0];
  assert.equal(
    call.url,
    "https://discoveryengine.googleapis.com/v1/projects/proj-explicit/locations/global/rankingConfigs/default_ranking_config:rank"
  );
  assert.equal(call.init.method, "POST");
  assert.equal(call.init.headers.Authorization, "Bearer direct");
  assert.equal(call.init.headers["x-goog-user-project"], "proj-explicit");
  assert.equal(call.init.headers["Content-Type"], "application/json");
  assert.ok(call.init.signal instanceof AbortSignal);

  assert.equal(call.body.model, VERTEX_RANK_MODEL);
  assert.equal(call.body.query, "target answer mechanism");
  assert.equal(call.body.topN, 3);
  assert.equal(call.body.records.length, 3);
  assert.equal(call.body.records[0].id, "0");
  assert.equal(call.body.records[0].title, "A".repeat(120));
  assert.equal(call.body.records[0].content, buildRerankPassage(candidates[0], 200));
  assert.equal(call.body.records[1].id, "1");
  assert.equal(call.body.records[1].title, "Sparse Attention");
  assert.equal(call.body.records[1].content, buildRerankPassage(candidates[1], 200));
  assert.equal(call.body.records[2].id, "2");
  assert.equal(call.body.records[2].title, "");
  assert.equal(call.body.records[2].content, buildRerankPassage(candidates[2], 200));

  // normBase: doc-0 = 1.0, doc-1 = 0.5, doc-2 = 0.0
  // blendAlpha = 0.85:
  // doc-2: 0.85*0.92 + 0.15*0.0 = 0.782
  // doc-1: 0.85*0.60 + 0.15*0.5 = 0.585
  // doc-0: 0.85*0.10 + 0.15*1.0 = 0.235
  assert.equal(res.abstainedByReranker, false);
  assert.equal(res.maxVertexScore, 0.92);
  assert.equal(res.costUsd, 0.001);
  assert.equal(res.reranker, VERTEX_RANK_MODEL);
  assert.ok(typeof res.elapsedMs === "number" && res.elapsedMs >= 0);

  assert.deepEqual(
    res.hits.map((h) => h.doc_key),
    ["doc-2", "doc-1", "doc-0"]
  );
  assert.equal(res.hits[0].vertex_score, 0.92);
  assert.equal(res.hits[0].rerank_score, 0.782);
  assert.equal(res.hits[1].vertex_score, 0.6);
  assert.equal(res.hits[1].rerank_score, 0.585);
  assert.equal(res.hits[2].vertex_score, 0.1);
  assert.equal(res.hits[2].rerank_score, 0.235);

  // blendAlpha = 0.0 -> pure base score order (doc-0 > doc-1 > doc-2)
  const pureBase = await rerankCandidatesWithVertex("q", candidates, {
    top: 3,
    blendAlpha: 0,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "2", score: 0.99 },
        { id: "1", score: 0.50 },
        { id: "0", score: 0.01 },
      ],
    }),
  });
  assert.deepEqual(
    pureBase.hits.map((h) => h.doc_key),
    ["doc-0", "doc-1", "doc-2"]
  );
  assert.equal(pureBase.hits[0].rerank_score, 1);
  assert.equal(pureBase.hits[1].rerank_score, 0.5);
  assert.equal(pureBase.hits[2].rerank_score, 0);

  // blendAlpha clamping & null/NaN fallback + equal/non-finite base scores + null query
  const single = [{ doc_key: "only", title: "One", snippet: "Body", score: "not-a-number" }];
  const clampedHigh = await rerankCandidatesWithVertex(null, single, {
    blendAlpha: 1.8,
    accessToken: "tok",
    fetchImpl: makeRankFetch({ records: [{ id: "0", score: 0.4 }] }),
  });
  assert.equal(clampedHigh.hits[0].rerank_score, 0.4);

  const clampedLowFetch = makeRankFetch({ records: [{ id: "0", score: 0.4 }] });
  const clampedLow = await rerankCandidatesWithVertex(undefined, single, {
    blendAlpha: -0.5,
    accessToken: "tok",
    fetchImpl: clampedLowFetch,
  });
  assert.equal(clampedLowFetch.calls[0].body.query, "");
  assert.equal(clampedLow.hits[0].rerank_score, 1.0);

  for (const badAlpha of [null, Number.NaN]) {
    const fallbackAlpha = await rerankCandidatesWithVertex("q", single, {
      blendAlpha: badAlpha,
      accessToken: "tok",
      fetchImpl: makeRankFetch({ records: [{ id: "0", score: 0.4 }] }),
    });
    // alpha defaults to 0.85, normBase = 1.0 -> 0.85*0.4 + 0.15*1.0 = 0.49
    assert.equal(fallbackAlpha.hits[0].rerank_score, 0.49);
  }
});

test("rerankCandidatesWithVertex preserves Living Truth superseded*0.3 demotion and tie-breaks by vertex_score", async () => {
  const { rerankCandidatesWithVertex } = requireVertex();
  const candidates = [
    {
      doc_key: "old-fact",
      title: "Old Pricing",
      truth_status: "superseded",
      snippet: "Deprecated pricing",
      score: 1.0,
    },
    {
      doc_key: "new-fact",
      title: "Current Pricing",
      truth_status: "active",
      snippet: "Current pricing",
      score: 0.0,
    },
  ];

  const res = await rerankCandidatesWithVertex("pricing", candidates, {
    top: 2,
    blendAlpha: 0.85,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.95 },
        { id: "1", score: 0.50 },
      ],
    }),
  });

  // old-fact: (0.85*0.95 + 0.15*1.0) * 0.3 = 0.9575 * 0.3 = 0.28725
  // new-fact: (0.85*0.50 + 0.15*0.0) * 1.0 = 0.425
  assert.deepEqual(
    res.hits.map((h) => h.doc_key),
    ["new-fact", "old-fact"]
  );
  assert.equal(res.hits[0].vertex_score, 0.5);
  assert.equal(res.hits[0].rerank_score, 0.425);
  assert.equal(res.hits[1].vertex_score, 0.95);
  assert.equal(res.hits[1].rerank_score, 0.28725);

  // Equal rerank_score tie-break prefers higher vertex_score
  const tied = [
    { doc_key: "tie-low-v", title: "A", score: 1.0 },
    { doc_key: "tie-high-v", title: "B", score: 0.0 },
  ];
  const tieRes = await rerankCandidatesWithVertex("tie", tied, {
    top: 2,
    blendAlpha: 0.5,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.0 },
        { id: "1", score: 1.0 },
      ],
    }),
  });
  // Both rerank_score = 0.5; doc "tie-high-v" has vertex_score 1.0 vs 0.0
  assert.deepEqual(
    tieRes.hits.map((h) => h.doc_key),
    ["tie-high-v", "tie-low-v"]
  );
});

test("rerankCandidatesWithVertex abstains when maxVertexScore < minVertexScore and still accounts cost", async () => {
  const { rerankCandidatesWithVertex, VERTEX_RANK_MODEL } = requireVertex();
  const candidates = [
    { doc_key: "a", title: "Unrelated A", snippet: "Alpha", score: 1.0 },
    { doc_key: "b", title: "Unrelated B", snippet: "Beta", score: 0.5 },
  ];

  const recordedCosts = [];
  const budgetTracker = { recordCost: (c) => recordedCosts.push(c) };

  const abstained = await rerankCandidatesWithVertex("fictional query", candidates, {
    minVertexScore: 0.6,
    accessToken: "tok",
    budgetTracker,
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.59 },
        { id: "1", score: 0.12 },
      ],
    }),
  });

  assert.deepEqual(abstained.hits, []);
  assert.equal(abstained.abstainedByReranker, true);
  assert.equal(abstained.maxVertexScore, 0.59);
  assert.equal(abstained.costUsd, 0.001);
  assert.equal(abstained.reranker, VERTEX_RANK_MODEL);
  assert.deepEqual(recordedCosts, [0.001]);

  // Exact threshold boundary (maxVertexScore === minVertexScore) does NOT abstain
  const borderline = await rerankCandidatesWithVertex("borderline", candidates, {
    minVertexScore: 0.6,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.6 },
        { id: "1", score: 0.2 },
      ],
    }),
  });
  assert.equal(borderline.abstainedByReranker, false);
  assert.equal(borderline.hits.length, 2);

  // minVertexScore = 0 never abstains even on score 0
  const zeroScore = await rerankCandidatesWithVertex("zero", candidates, {
    minVertexScore: 0,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0 },
        { id: "1", score: 0 },
      ],
    }),
  });
  assert.equal(zeroScore.abstainedByReranker, false);
  assert.equal(zeroScore.hits.length, 2);
});

test("rerankCandidatesWithVertex enforces maxPerDoc diversity cap and candidateLimit <= 100", async () => {
  const { rerankCandidatesWithVertex } = requireVertex();
  const candidates = [
    { doc_key: "same-doc", card_id: 1, title: "Chunk 1", snippet: "s1", score: 5 },
    { doc_key: "same-doc", card_id: 2, title: "Chunk 2", snippet: "s2", score: 4 },
    { doc_key: "same-doc", card_id: 3, title: "Chunk 3", snippet: "s3", score: 3 },
    { doc_key: "other-doc", card_id: 4, title: "Other 1", snippet: "s4", score: 2 },
  ];

  const res = await rerankCandidatesWithVertex("diversity", candidates, {
    top: 3,
    maxPerDoc: 2,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.99 },
        { id: "1", score: 0.95 },
        { id: "2", score: 0.90 },
        { id: "3", score: 0.50 },
      ],
    }),
  });

  assert.deepEqual(
    res.hits.map((h) => h.card_id),
    [1, 2, 4]
  );

  // Pool cap <= 100 even when candidateLimit > 100
  const largePool = Array.from({ length: 120 }, (_, i) => ({
    doc_key: `d-${i}`,
    title: `Doc ${i}`,
    snippet: `Body ${i}`,
    score: 120 - i,
  }));
  const largeFetch = makeRankFetch((_url, _init, body) => ({
    ok: true,
    status: 200,
    async json() {
      return {
        records: body.records.map((r, idx) => ({ id: r.id, score: 1 - idx * 0.001 })),
      };
    },
    async text() {
      return "";
    },
  }));

  const capped = await rerankCandidatesWithVertex("many", largePool, {
    top: 5,
    candidateLimit: 150,
    accessToken: "tok",
    fetchImpl: largeFetch,
  });
  assert.equal(largeFetch.calls[0].body.records.length, 100);
  assert.equal(largeFetch.calls[0].body.topN, 100);
  assert.equal(capped.hits.length, 5);

  // candidateLimit = 0 defaults to 25; negative clamps to 1
  const zeroLimitFetch = makeRankFetch((_u, _i, body) => ({
    ok: true,
    status: 200,
    async json() {
      return { records: body.records.map((r) => ({ id: r.id, score: 0.5 })) };
    },
    async text() {
      return "";
    },
  }));
  await rerankCandidatesWithVertex("zero-limit", largePool, {
    candidateLimit: 0,
    accessToken: "tok",
    fetchImpl: zeroLimitFetch,
  });
  assert.equal(zeroLimitFetch.calls[0].body.records.length, 25);

  const negLimitFetch = makeRankFetch({ records: [{ id: "0", score: 0.5 }] });
  await rerankCandidatesWithVertex("neg-limit", largePool, {
    candidateLimit: -5,
    accessToken: "tok",
    fetchImpl: negLimitFetch,
  });
  assert.equal(negLimitFetch.calls[0].body.records.length, 1);
});

test("rerankCandidatesWithVertex uses cached ADC auth + quota_project_id / DEFAULT_VERTEX_PROJECT and tracks budgetTracker variants", async (t) => {
  const { rerankCandidatesWithVertex, DEFAULT_VERTEX_PROJECT } = requireVertex();
  const adcWithQuota = withTempAdc(t, {
    client_id: "cid-rerank",
    client_secret: "c-sec",
    refresh_token: "r-tok",
    quota_project_id: "quota-proj-1",
  });
  const adcNoQuota = withTempAdc(t, {
    client_id: "cid-noq",
    client_secret: "n-sec",
    refresh_token: "n-tok",
  });

  let oauthCalls = 0;
  const rankUrls = [];
  const dualFetch = async (url, init) => {
    if (url.startsWith("https://oauth2.googleapis.com/token")) {
      oauthCalls += 1;
      return {
        ok: true,
        status: 200,
        async json() {
          return { access_token: `adc-tok-${oauthCalls}`, expires_in: 3600 };
        },
        async text() {
          return "";
        },
      };
    }
    rankUrls.push({ url, headers: init.headers });
    return {
      ok: true,
      status: 200,
      async json() {
        return { records: [{ id: "0", score: 0.8 }] };
      },
      async text() {
        return "";
      },
    };
  };

  const usageCalls = [];
  const res1 = await rerankCandidatesWithVertex("q1", [{ doc_key: "k1", title: "T", snippet: "S", score: 1 }], {
    adcPath: adcWithQuota,
    fetchImpl: dualFetch,
    budgetTracker: { recordUsage: (u) => usageCalls.push(u) },
  });
  const bothCalls = [];
  const res2 = await rerankCandidatesWithVertex("q2", [{ doc_key: "k1", title: "T", snippet: "S", score: 1 }], {
    adcPath: adcWithQuota,
    fetchImpl: dualFetch,
    budgetTracker: {
      recordCost: (c) => bothCalls.push({ kind: "cost", c }),
      recordUsage: (u) => bothCalls.push({ kind: "usage", u }),
    },
  });

  // Second call reuses cached defaultTokenCache entry for adcWithQuota
  assert.equal(oauthCalls, 1);
  assert.equal(res1.costUsd, 0.001);
  assert.equal(res2.costUsd, 0.001);
  assert.deepEqual(usageCalls, [{ costUsd: 0.001 }]);
  assert.deepEqual(bothCalls, [{ kind: "cost", c: 0.001 }]);
  assert.match(rankUrls[0].url, /\/projects\/quota-proj-1\/locations\/global\/rankingConfigs\/default_ranking_config:rank$/);
  assert.equal(rankUrls[0].headers["x-goog-user-project"], "quota-proj-1");
  assert.equal(rankUrls[0].headers.Authorization, "Bearer adc-tok-1");

  // Explicit projectId overrides ADC quota_project_id
  await rerankCandidatesWithVertex("q-override", [{ doc_key: "k1", title: "T", snippet: "S", score: 1 }], {
    adcPath: adcWithQuota,
    projectId: "explicit-override-proj",
    fetchImpl: dualFetch,
  });
  assert.equal(oauthCalls, 1);
  assert.equal(rankUrls[2].headers["x-goog-user-project"], "explicit-override-proj");

  // Without quota_project_id and without projectId -> uses DEFAULT_VERTEX_PROJECT
  await rerankCandidatesWithVertex("q3", [{ doc_key: "k1", title: "T", snippet: "S", score: 1 }], {
    adcPath: adcNoQuota,
    fetchImpl: dualFetch,
    budgetTracker: {},
  });
  assert.equal(oauthCalls, 2);
  assert.equal(rankUrls[3].headers["x-goog-user-project"], DEFAULT_VERTEX_PROJECT);
  assert.ok(rankUrls[3].url.includes(["", "projects", DEFAULT_VERTEX_PROJECT, ""].join("/")));
});

test("rerankCandidatesWithVertex fails closed on HTTP errors and malformed records without billing budgetTracker", async () => {
  const { rerankCandidatesWithVertex } = requireVertex();
  const candidates = [
    { doc_key: "d0", title: "A", snippet: "Alpha", score: 1 },
    { doc_key: "d1", title: "B", snippet: "Beta", score: 0.5 },
  ];

  let billed = 0;
  const budgetTracker = {
    recordCost() {
      billed += 1;
    },
  };

  await assert.rejects(
    () =>
      rerankCandidatesWithVertex("q", candidates, {
        accessToken: "tok",
        budgetTracker,
        fetchImpl: makeRankFetch(null, { status: 500, text: "Internal Vertex Error" }),
      }),
    /VERTEX_RANK_HTTP_500: Internal Vertex Error/
  );

  // Even when res.text() rejects on non-2xx
  await assert.rejects(
    () =>
      rerankCandidatesWithVertex("q", candidates, {
        accessToken: "tok",
        budgetTracker,
        fetchImpl: async () => ({
          ok: false,
          status: 403,
          async text() {
            throw new Error("stream error");
          },
        }),
      }),
    /VERTEX_RANK_HTTP_403/
  );

  for (const badPayload of [null, {}, { records: "bad" }, { records: [] }]) {
    await assert.rejects(
      () =>
        rerankCandidatesWithVertex("q", candidates, {
          accessToken: "tok",
          budgetTracker,
          fetchImpl: makeRankFetch(badPayload),
        }),
      /VERTEX_RANK_INVALID_RESPONSE/
    );
  }

  for (const badRec of [
    null,
    { id: "2", score: 0.5 },
    { id: "-1", score: 0.5 },
    { id: "abc", score: 0.5 },
    { id: "", score: 0.5 },
    { id: null, score: 0.5 },
    { id: "0", score: null },
    { id: "0", score: "NaN" },
    { id: "0" },
  ]) {
    await assert.rejects(
      () =>
        rerankCandidatesWithVertex("q", candidates, {
          accessToken: "tok",
          budgetTracker,
          fetchImpl: makeRankFetch({ records: [badRec] }),
        }),
      /VERTEX_RANK_INVALID_RECORD/
    );
  }

  assert.equal(billed, 0);

  // Ascending scores verify maxVertexScore tracks maximum across all records, and partial subset maps omitted index to 0
  const ascending = await rerankCandidatesWithVertex("q", candidates, {
    top: 2,
    blendAlpha: 1,
    accessToken: "tok",
    fetchImpl: makeRankFetch({
      records: [
        { id: "0", score: 0.2 },
        { id: "1", score: 0.85 },
      ],
    }),
  });
  assert.equal(ascending.maxVertexScore, 0.85);
  assert.deepEqual(
    ascending.hits.map((h) => [h.doc_key, h.vertex_score]),
    [
      ["d1", 0.85],
      ["d0", 0.2],
    ]
  );

  const partial = await rerankCandidatesWithVertex("q", candidates, {
    top: 2,
    blendAlpha: 1,
    accessToken: "tok",
    fetchImpl: makeRankFetch({ records: [{ id: "1", score: 0.75 }] }),
  });
  assert.deepEqual(
    partial.hits.map((h) => [h.doc_key, h.vertex_score]),
    [
      ["d1", 0.75],
      ["d0", 0],
    ]
  );
});
