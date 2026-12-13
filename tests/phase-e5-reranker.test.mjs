import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { GEMINI_MODELS, generateJson } from "../src/intelligence/gemini4.mjs";

async function loadReranker() {
  try {
    return await import("../src/intelligence/reranker.mjs");
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const reranker = await loadReranker();

function requireReranker() {
  assert.ok(reranker, "src/intelligence/reranker.mjs must exist");
  for (const name of [
    "HYDROGEN_PRICING_PER_1M",
    "buildRerankPassage",
    "hitDocumentKey",
    "applyMaxPerDocCap",
    "createBgeRerankerClient",
    "rerankCandidatesWithBge",
    "computeHydrogenUsageCostUsd",
    "rerankCandidatesWithHydrogen",
  ]) {
    assert.ok(name in reranker, `src/intelligence/reranker.mjs must export ${name}`);
  }
  return reranker;
}

function makeMockGeminiFetch(responsePayload, usageMetadata = null) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push({ url, body: JSON.parse(init.body) });
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          candidates: [
            {
              finishReason: "STOP",
              content: { parts: [{ text: JSON.stringify(responsePayload) }] },
            },
          ],
          ...(usageMetadata ? { usageMetadata } : {}),
        };
      },
      async text() {
        return "";
      },
    };
  };
  fetchImpl.calls = calls;
  return fetchImpl;
}

function makeFakeSpawn({
  readyPayload = { ready: true, load_ms: 12.5, threads: 4 },
  readyDelayMs = 0,
  onRequest = null,
  chunkResponse = false,
} = {}) {
  const spawned = [];
  const spawnImpl = (cmd, args, opts) => {
    const child = new EventEmitter();
    child.stdin = new PassThrough();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.killed = false;
    child.kill = (sig) => {
      child.killed = true;
      child.killSignal = sig;
      child.stdin.end();
    };
    spawned.push({ cmd, args, opts, child });

    let inBuf = "";
    child.stdin.on("data", (chunk) => {
      inBuf += chunk.toString("utf8");
      const lines = inBuf.split("\n");
      inBuf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const req = JSON.parse(line);
        if (onRequest) {
          const out = onRequest(req, child);
          if (out !== undefined && out !== null) {
            const raw = typeof out === "string" ? out : `${JSON.stringify(out)}\n`;
            if (chunkResponse && raw.length > 6) {
              const mid = Math.floor(raw.length / 2);
              child.stdout.write(raw.slice(0, mid));
              setTimeout(() => child.stdout.write(raw.slice(mid)), 5);
            } else {
              child.stdout.write(raw);
            }
          }
        }
      }
    });

    if (readyPayload !== null) {
      const emitReady = () => {
        if (!child.killed) {
          child.stdout.write(`${JSON.stringify(readyPayload)}\n`);
        }
      };
      if (readyDelayMs > 0) setTimeout(emitReady, readyDelayMs);
      else queueMicrotask(emitReady);
    }

    return child;
  };
  spawnImpl.spawned = spawned;
  return spawnImpl;
}

test("gemini4.mjs generateJson omits thinkingConfig when null/undefined and forwards it when non-null", async () => {
  const mockDefault = makeMockGeminiFetch({ ok: true });
  await generateJson({
    prompt: "Return ok",
    apiKey: "mock",
    fetchImpl: mockDefault,
  });
  assert.equal(mockDefault.calls.length, 1);
  assert.equal("thinkingConfig" in mockDefault.calls[0].body.generationConfig, false);
  assert.equal(mockDefault.calls[0].body.generationConfig.responseMimeType, "application/json");

  const mockNull = makeMockGeminiFetch({ ok: true });
  await generateJson({
    prompt: "Return ok",
    thinkingConfig: null,
    apiKey: "mock",
    fetchImpl: mockNull,
  });
  assert.equal("thinkingConfig" in mockNull.calls[0].body.generationConfig, false);

  const mockWithThinking = makeMockGeminiFetch({ ok: true });
  await generateJson({
    prompt: "Return ok",
    systemInstruction: "Be concise",
    temperature: 0,
    maxOutputTokens: 1024,
    thinkingConfig: { thinkingLevel: "low" },
    apiKey: "mock",
    fetchImpl: mockWithThinking,
  });
  const sent = mockWithThinking.calls[0].body;
  assert.deepEqual(sent.generationConfig.thinkingConfig, { thinkingLevel: "low" });
  assert.equal(sent.generationConfig.temperature, 0);
  assert.equal(sent.generationConfig.maxOutputTokens, 1024);
  assert.equal(sent.generationConfig.responseMimeType, "application/json");
  assert.equal(sent.systemInstruction.parts[0].text, "Be concise");
});

test("HYDROGEN_PRICING_PER_1M and computeHydrogenUsageCostUsd bill prompt and candidates+thoughts accurately", () => {
  const { HYDROGEN_PRICING_PER_1M, computeHydrogenUsageCostUsd } = requireReranker();
  assert.equal(Object.isFrozen(HYDROGEN_PRICING_PER_1M), true);
  assert.deepEqual(HYDROGEN_PRICING_PER_1M, { input: 0.50, output: 2.00 });

  const exact = computeHydrogenUsageCostUsd({
    promptTokenCount: 2_000_000,
    candidatesTokenCount: 500_000,
    thoughtsTokenCount: 250_000,
  });
  assert.equal(exact.promptTokens, 2_000_000);
  assert.equal(exact.candidatesTokens, 500_000);
  assert.equal(exact.thoughtsTokens, 250_000);
  assert.equal(exact.billedOutputTokens, 750_000);
  assert.ok(Math.abs(exact.costUsd - 2.5) < 1e-12);

  const small = computeHydrogenUsageCostUsd({
    promptTokenCount: 1000,
    candidatesTokenCount: 200,
    thoughtsTokenCount: 300,
  });
  assert.ok(Math.abs(small.costUsd - 0.0015) < 1e-12);

  // Null, undefined, empty, and negative/NaN edge cases
  for (const bad of [null, undefined, {}, { promptTokenCount: -5, candidatesTokenCount: Number.NaN }]) {
    const res = computeHydrogenUsageCostUsd(bad);
    assert.equal(res.costUsd, 0);
    assert.equal(res.promptTokens, 0);
    assert.equal(res.billedOutputTokens, 0);
  }
});

test("buildRerankPassage formats active vs non-active truth_status and truncates cleanly to maxChars", () => {
  const { buildRerankPassage } = requireReranker();

  assert.equal(buildRerankPassage(null), "");
  assert.equal(buildRerankPassage(undefined), "");
  assert.equal(buildRerankPassage("not-an-object"), "");
  assert.equal(buildRerankPassage({}), "");

  const activeHit = {
    source_slug: "chan_ml",
    truth_status: "active",
    title: "FlashAttention-3",
    snippet: "Uses warp specialization and FP8 block scaling.",
  };
  const activeText = buildRerankPassage(activeHit, 600);
  assert.equal(activeText, "[chan_ml] FlashAttention-3\nUses warp specialization and FP8 block scaling.");
  assert.equal(activeText.includes("active"), false);

  const supersededCard = {
    source_slug: "chan_ml",
    truth_status: "superseded",
    title: "Legacy FlashAttention-1",
    concrete_mechanism: "Older tiling scheme",
    verbatim_quote: "replaced by FA3",
  };
  const supText = buildRerankPassage(supersededCard, 600);
  assert.equal(supText, "[chan_ml | superseded] Legacy FlashAttention-1\nOlder tiling scheme replaced by FA3");

  // Single-field card/post body fallbacks
  assert.equal(
    buildRerankPassage({ title: "MechOnly", concrete_mechanism: "Only mechanism" }, 600),
    "MechOnly\nOnly mechanism"
  );
  assert.equal(
    buildRerankPassage({ title: "QuoteOnly", verbatim_quote: "Only quote" }, 600),
    "QuoteOnly\nOnly quote"
  );
  assert.equal(
    buildRerankPassage({ title: "RawOnly", raw_text: "Fallback raw text" }, 600),
    "RawOnly\nFallback raw text"
  );
  assert.equal(buildRerankPassage({ title: "TitleOnly" }, 600), "TitleOnly");

  const contestedMinimal = {
    truth_status: "contested",
    title_text: "Debated benchmark",
    text_preview: "Numbers vary across batch sizes.",
  };
  assert.equal(
    buildRerankPassage(contestedMinimal, 600),
    "[contested] Debated benchmark\nNumbers vary across batch sizes."
  );

  // Truncation boundary checks (including exact length === maxChars)
  assert.equal(buildRerankPassage(activeHit, activeText.length), activeText);
  const oneShort = buildRerankPassage(activeHit, activeText.length - 1);
  assert.ok(oneShort.length <= activeText.length - 1);
  assert.ok(oneShort.endsWith("…"));
  const truncated = buildRerankPassage(activeHit, 25);
  assert.ok(truncated.length <= 25, `expected length <= 25, got ${truncated.length}`);
  assert.ok(truncated.endsWith("…"));
  assert.equal(buildRerankPassage(activeHit, 0), "");
  assert.equal(buildRerankPassage(activeHit, -5), "");
  assert.equal(buildRerankPassage(activeHit, Number.NaN), "");
  assert.equal(buildRerankPassage(activeHit, 1).length, 1);
});

test("hitDocumentKey and applyMaxPerDocCap bound per-document chunks and preserve top ordering", () => {
  const { hitDocumentKey, applyMaxPerDocCap } = requireReranker();

  assert.equal(hitDocumentKey(null), "unknown");
  assert.equal(hitDocumentKey(undefined), "unknown");
  assert.equal(hitDocumentKey(42), "unknown");
  assert.equal(
    hitDocumentKey({ doc_kind: "post", post_pk: 10, permalink: "https://handbook/ml/ch1#chunk1" }),
    "url:https://handbook/ml/ch1"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "post", post_pk: 11, permalink: "https://handbook/ml/ch1#chunk2" }),
    "url:https://handbook/ml/ch1"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "post", post_pk: 7 }),
    "post:7"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "post", permalink: "#only-fragment", post_pk: 8 }),
    "post:8"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "card", post_pk: 7, permalink: "https://t.me/fixture_a/1#x", card_id: "c1" }),
    "post:7"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "card", post_pk: 0, card_id: "c0" }),
    "post:0"
  );
  assert.equal(
    hitDocumentKey({ doc_kind: "card", permalink: "https://t.me/fixture_a/1#x", card_id: "c2" }),
    "url:https://t.me/fixture_a/1"
  );
  assert.equal(hitDocumentKey({ doc_key: "explicit-doc" }), "explicit-doc");
  assert.equal(hitDocumentKey({ entity_key: "card:c9" }), "card:c9");
  assert.equal(hitDocumentKey({ card_id: "c10" }), "c10");
  assert.equal(hitDocumentKey({}), "unknown");

  const hits = [
    { entity_key: "p1", doc_kind: "post", permalink: "https://ex/ch1#1" },
    { entity_key: "p2", doc_kind: "post", permalink: "https://ex/ch1#2" },
    { entity_key: "p3", doc_kind: "post", permalink: "https://ex/ch1#3" },
    { entity_key: "p4", doc_kind: "post", permalink: "https://ex/ch2#1" },
    { entity_key: "p5", doc_kind: "post", permalink: "https://ex/ch3#1" },
  ];
  assert.deepEqual(applyMaxPerDocCap(hits).map((h) => h.entity_key), ["p1", "p2", "p4", "p5"]);
  const capped = applyMaxPerDocCap(hits, { top: 4, maxPerDoc: 2 });
  assert.deepEqual(capped.map((h) => h.entity_key), ["p1", "p2", "p4", "p5"]);
  assert.deepEqual(applyMaxPerDocCap([], { top: 5, maxPerDoc: 2 }), []);
  assert.deepEqual(applyMaxPerDocCap(null, { top: 5, maxPerDoc: 2 }), []);
  assert.deepEqual(applyMaxPerDocCap(hits, { top: 0, maxPerDoc: 2 }), []);
  assert.deepEqual(
    applyMaxPerDocCap(hits, { top: 3, maxPerDoc: 1 }).map((h) => h.entity_key),
    ["p1", "p4", "p5"]
  );
  assert.deepEqual(
    applyMaxPerDocCap(hits, { top: 3, maxPerDoc: 0 }).map((h) => h.entity_key),
    ["p1", "p2", "p3"]
  );
});

test("createBgeRerankerClient handles handshake, persistent requests, chunked JSONL, env, and idempotent close", async () => {
  const { createBgeRerankerClient } = requireReranker();
  const received = [];
  const spawnImpl = makeFakeSpawn({
    chunkResponse: true,
    readyPayload: null,
    onRequest(req, child) {
      received.push(req);
      if (received.length === 2) {
        child.stdout.write(`${JSON.stringify({ id: 9999, scores: [0.1] })}\n`);
        return { id: req.id, scores: req.passages.map(() => 0.9) };
      }
      return {
        id: req.id,
        scores: req.passages.map((_, idx) => 0.9 - idx * 0.2),
        elapsed_ms: 8.5,
      };
    },
  });
  const wrappedSpawn = (cmd, args, opts) => {
    const child = spawnImpl(cmd, args, opts);
    queueMicrotask(() => {
      // Emit a non-ready startup status line first to ensure handshake requires ready === true
      child.stdout.write(`${JSON.stringify({ status: "loading", ready: false })}\n`);
      child.stdout.write(`${JSON.stringify({ ready: true, load_ms: 12.5, threads: 4 })}\n`);
    });
    return child;
  };
  wrappedSpawn.spawned = spawnImpl.spawned;

  const client = createBgeRerankerClient({
    pythonBin: "./venv/bin/python",
    scriptPath: "/app/scripts/bge-rerank-worker.py",
    modelDir: "/models/bge-int8",
    threads: 6,
    startupTimeoutMs: 500,
    defaultTimeoutMs: 500,
    spawnImpl: wrappedSpawn,
  });

  const readyInfo = await client.ready();
  assert.equal(readyInfo.ready, true);
  assert.equal(readyInfo.threads, 4);
  assert.equal(spawnImpl.spawned.length, 1);
  assert.equal(spawnImpl.spawned[0].cmd, "./venv/bin/python");
  assert.deepEqual(spawnImpl.spawned[0].args, ["/app/scripts/bge-rerank-worker.py"]);
  assert.equal(spawnImpl.spawned[0].opts.env.PI_RERANK_MODEL_DIR, "/models/bge-int8");
  assert.equal(spawnImpl.spawned[0].opts.env.PI_RERANK_THREADS, "6");

  const r1 = await client.score("triton kernels", ["p1", "p2"], { maxLength: 192 });
  const r2 = await client.score(null, ["p3"], { maxLength: 256 });
  assert.equal(spawnImpl.spawned.length, 1, "must reuse persistent child across calls");
  assert.deepEqual(r1.scores, [0.9, 0.7]);
  assert.equal(r1.elapsedMs, 8.5);
  assert.deepEqual(r2.scores, [0.9]);
  assert.equal(r2.elapsedMs, 0);
  assert.equal(received[0].query, "triton kernels");
  assert.deepEqual(received[0].passages, ["p1", "p2"]);
  assert.equal(received[0].max_length, 192);
  assert.equal(received[1].query, "");
  assert.equal(received[1].max_length, 256);

  await client.close();
  await client.close(); // idempotent
  assert.equal(spawnImpl.spawned[0].child.killed, true);
  await assert.rejects(() => client.score("after close", ["p"]), /BGE_CLIENT_CLOSED/);

  // Verify default env fallback (unset vs set PI_RERANK_* env vars)
  const savedEnv = {
    PI_RERANK_PYTHON: process.env.PI_RERANK_PYTHON,
    PI_RERANK_MODEL_DIR: process.env.PI_RERANK_MODEL_DIR,
    PI_RERANK_THREADS: process.env.PI_RERANK_THREADS,
  };
  try {
    delete process.env.PI_RERANK_PYTHON;
    delete process.env.PI_RERANK_MODEL_DIR;
    delete process.env.PI_RERANK_THREADS;
    const defSpawn = makeFakeSpawn();
    const defClient = createBgeRerankerClient({ spawnImpl: defSpawn });
    await defClient.ready();
    assert.equal(defSpawn.spawned[0].cmd, "python3");
    assert.equal(defSpawn.spawned[0].opts.env.PI_RERANK_THREADS, "4");
    assert.equal(defSpawn.spawned[0].opts.env.PI_RERANK_MODEL_DIR, undefined);
    await defClient.close();

    process.env.PI_RERANK_PYTHON = "/custom/py";
    process.env.PI_RERANK_MODEL_DIR = "/custom/models";
    process.env.PI_RERANK_THREADS = "8";
    const envSpawn = makeFakeSpawn();
    const envClient = createBgeRerankerClient({ spawnImpl: envSpawn });
    await envClient.ready();
    assert.equal(envSpawn.spawned[0].cmd, "/custom/py");
    assert.equal(envSpawn.spawned[0].opts.env.PI_RERANK_MODEL_DIR, "/custom/models");
    assert.equal(envSpawn.spawned[0].opts.env.PI_RERANK_THREADS, "8");
    await envClient.close();
  } finally {
    for (const [k, v] of Object.entries(savedEnv)) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  }
});

test("createBgeRerankerClient propagates startup timeout, per-request timeout, worker error, bad JSON, and crash cleanly", async () => {
  const { createBgeRerankerClient } = requireReranker();

  // 1) Startup timeout is fatal and preserved even if child exits afterward
  const silentSpawn = makeFakeSpawn({ readyPayload: null });
  const slowClient = createBgeRerankerClient({ startupTimeoutMs: 30, spawnImpl: silentSpawn });
  await assert.rejects(() => slowClient.ready(), /BGE_STARTUP_TIMEOUT/);
  silentSpawn.spawned[0].child.emit("exit", 1, null);
  await assert.rejects(() => slowClient.ready(), /BGE_STARTUP_TIMEOUT/);
  await slowClient.close();

  // 2) Per-request timeout
  const hangingReqSpawn = makeFakeSpawn({ onRequest: () => null });
  const hangClient = createBgeRerankerClient({ startupTimeoutMs: 200, defaultTimeoutMs: 30, spawnImpl: hangingReqSpawn });
  await assert.rejects(() => hangClient.score("q", ["a"]), /BGE_RERANK_TIMEOUT/);
  await hangClient.close();

  // 3) Worker error payload
  const errSpawn = makeFakeSpawn({
    onRequest: (req) => ({ id: req.id, error: "ONNX_OOM" }),
  });
  const errClient = createBgeRerankerClient({ startupTimeoutMs: 200, spawnImpl: errSpawn });
  await assert.rejects(() => errClient.score("q", ["a"]), /ONNX_OOM/);
  await errClient.close();

  // 4) Malformed stdout JSON line is non-fatal (does not poison subsequent requests)
  let badReqCount = 0;
  const badJsonSpawn = makeFakeSpawn({
    onRequest(req) {
      badReqCount += 1;
      if (badReqCount === 1) return "NOT_JSON_LINE\n";
      return { id: req.id, scores: [0.77], elapsed_ms: 2 };
    },
  });
  const badClient = createBgeRerankerClient({ startupTimeoutMs: 200, spawnImpl: badJsonSpawn });
  await assert.rejects(() => badClient.score("q", ["a"]), /BGE_WORKER_BAD_JSON/);
  const recovered = await badClient.score("q2", ["b"]);
  assert.deepEqual(recovered.scores, [0.77]);
  await badClient.close();

  // 5) Unexpected child crash with stderr is fatal and does not re-dispatch subsequent calls
  let crashReqCount = 0;
  const crashSpawn = makeFakeSpawn({
    onRequest(req, child) {
      crashReqCount += 1;
      if (crashReqCount === 1) {
        child.stderr.write("fatal onnx crash");
        child.emit("exit", 1, null);
        return null;
      }
      return { id: req.id, scores: [0.5], elapsed_ms: 1 };
    },
  });
  const crashClient = createBgeRerankerClient({ startupTimeoutMs: 200, spawnImpl: crashSpawn });
  await assert.rejects(() => crashClient.score("q", ["a"]), /fatal onnx crash/);
  // Subsequent call after crash must reject immediately without writing to dead worker
  await assert.rejects(() => crashClient.score("q", ["b"]), /fatal onnx crash/);
  assert.equal(crashReqCount, 1);
  await crashClient.close();

  // 6) Child spawn error event (both before ready and after ready)
  const spawnErrImpl = makeFakeSpawn({ readyPayload: null });
  const spawnErrClient = createBgeRerankerClient({
    startupTimeoutMs: 200,
    spawnImpl(cmd, args, opts) {
      const child = spawnErrImpl(cmd, args, opts);
      queueMicrotask(() => child.emit("error", new Error("ENOENT python3")));
      return child;
    },
  });
  await assert.rejects(() => spawnErrClient.ready(), /BGE_SPAWN_ERROR.*ENOENT/);
  await spawnErrClient.close();

  let postErrReqCount = 0;
  const postReadyErrSpawn = makeFakeSpawn({
    onRequest(req) {
      postErrReqCount += 1;
      return { id: req.id, scores: [0.5], elapsed_ms: 1 };
    },
  });
  const postReadyErrClient = createBgeRerankerClient({ startupTimeoutMs: 200, spawnImpl: postReadyErrSpawn });
  await postReadyErrClient.ready();
  postReadyErrSpawn.spawned[0].child.emit("error", new Error("EPIPE broken"));
  await assert.rejects(() => postReadyErrClient.score("q", ["a"]), /BGE_SPAWN_ERROR.*EPIPE/);
  assert.equal(postErrReqCount, 0);
  await postReadyErrClient.close();
});

test("createBgeRerankerClient works end-to-end with real child_process.spawn using a tiny node fake worker", async () => {
  const { createBgeRerankerClient } = requireReranker();
  const workerCode = [
    'const rl = require("node:readline").createInterface({ input: process.stdin });',
    'process.stdout.write(JSON.stringify({ ready: true, load_ms: 1, threads: Number(process.env.PI_RERANK_THREADS || 4) }) + "\\n");',
    'rl.on("line", (line) => {',
    '  if (!line.trim()) return;',
    '  const req = JSON.parse(line);',
    '  process.stdout.write(JSON.stringify({ id: req.id, scores: req.passages.map((p) => p.includes("match") ? 0.91 : 0.12), elapsed_ms: 2 }) + "\\n");',
    '});',
  ].join("\n");

  const { spawn } = await import("node:child_process");
  const realClient = createBgeRerankerClient({
    pythonBin: process.execPath,
    scriptPath: workerCode,
    threads: 2,
    startupTimeoutMs: 3000,
    defaultTimeoutMs: 3000,
    spawnImpl: (bin, [code], opts) => spawn(bin, ["-e", code], opts),
  });
  try {
    const res = await realClient.score("q", ["no", "match here"]);
    assert.deepEqual(res.scores, [0.12, 0.91]);
  } finally {
    await realClient.close();
  }
});

test("rerankCandidatesWithBge blends scores, enforces superseded*0.3, abstains below minCeScore, caps maxPerDoc, and validates score length", async () => {
  const { rerankCandidatesWithBge } = requireReranker();

  // Empty input returns cleanly without calling client
  let calls = 0;
  const mockClient = {
    async score(_q, passages) {
      calls += 1;
      return { scores: passages.map(() => 0.5), elapsedMs: 3 };
    },
  };
  const emptyRes = await rerankCandidatesWithBge("q", [], mockClient);
  assert.deepEqual(emptyRes, {
    hits: [],
    abstainedByReranker: false,
    maxCeScore: 0,
    elapsedMs: 0,
    reranker: "bge-reranker-v2-m3",
  });
  assert.equal(calls, 0);

  // Blending + Living Truth superseded*0.3 + maxPerDoc=2 + candidateLimit
  const candidates = [
    { entity_key: "c_sup", doc_kind: "card", post_pk: 1, truth_status: "superseded", score: 0.9, title: "Old", snippet: "S" },
    { entity_key: "p_doc1_a", doc_kind: "post", post_pk: 2, permalink: "https://doc/a#1", score: 0.3, title: "A1", snippet: "S" },
    { entity_key: "p_doc1_b", doc_kind: "post", post_pk: 3, permalink: "https://doc/a#2", score: 0.4, title: "A2", snippet: "S" },
    { entity_key: "p_doc1_c", doc_kind: "post", post_pk: 4, permalink: "https://doc/a#3", score: 0.5, title: "A3", snippet: "S" },
    { entity_key: "c_act", doc_kind: "card", post_pk: 5, truth_status: "active", score: 0.2, title: "Active", snippet: "S" },
    { entity_key: "c_extra", doc_kind: "card", post_pk: 6, truth_status: "active", score: 0.1, title: "Extra", snippet: "S" },
  ];

  // Give superseded highest CE=0.95, active lower CE=0.60, and 3 chunks of doc/a high CE
  const scoreMap = [0.95, 0.80, 0.78, 0.76, 0.60];
  let seenQuery = null;
  let seenPassages = null;
  let seenOpts = null;
  const rankedRes = await rerankCandidatesWithBge(
    "query",
    candidates,
    {
      async score(q, passages, opts) {
        seenQuery = q;
        seenPassages = passages;
        seenOpts = opts;
        return { scores: scoreMap, elapsedMs: 11 };
      },
    },
    { top: 4, candidateLimit: 5, blendAlpha: 0.85, maxPerDoc: 2 }
  );

  assert.equal(seenQuery, "query");
  assert.equal(seenPassages.length, 5, "must respect candidateLimit");
  assert.equal(seenOpts.maxLength, 224);
  assert.equal(seenOpts.timeoutMs, 10000);
  assert.equal(rankedRes.abstainedByReranker, false);
  assert.equal(rankedRes.reranker, "bge-reranker-v2-m3");
  assert.equal(rankedRes.elapsedMs, 11);
  assert.equal(rankedRes.maxCeScore, 0.95);
  assert.equal(rankedRes.hits.length, 4);

  // Blend scores for doc/a chunks:
  // p_doc1_c: 0.85*0.76 + 0.15*(0.3/0.7) = 0.710286
  // p_doc1_b: 0.85*0.78 + 0.15*(0.2/0.7) = 0.705857
  // p_doc1_a: 0.85*0.80 + 0.15*(0.1/0.7) = 0.701429 (excluded by maxPerDoc=2!)
  // c_act:    0.85*0.60 + 0.15*0         = 0.510000
  // c_sup:   (0.85*0.95 + 0.15*1.0)*0.3  = 0.287250 (demoted below c_act by superseded*0.3!)
  assert.deepEqual(
    rankedRes.hits.map((h) => h.entity_key),
    ["p_doc1_c", "p_doc1_b", "c_act", "c_sup"]
  );
  // Check exact blend + superseded*0.3 math on c_sup: normBase(0.9 in [0.2..0.9]) = 1.0 -> blend = 0.85*0.95 + 0.15*1.0 = 0.9575 -> * 0.3 = 0.28725
  const supHit = rankedRes.hits.find((h) => h.entity_key === "c_sup");
  assert.equal(supHit.ce_score, 0.95);
  assert.ok(Math.abs(supHit.rerank_score - 0.28725) < 1e-6);
  // Check exact math on c_act: normBase(0.2 in [0.2..0.9]) = 0 -> blend = 0.85*0.60 + 0 = 0.51
  const actHit = rankedRes.hits.find((h) => h.entity_key === "c_act");
  assert.equal(actHit.ce_score, 0.6);
  assert.ok(Math.abs(actHit.rerank_score - 0.51) < 1e-6);
  // Input candidates must not be mutated
  assert.equal("ce_score" in candidates[0], false);

  // Abstention when maxCeScore < minCeScore
  const abstRes = await rerankCandidatesWithBge(
    "fictional entity",
    candidates.slice(0, 2),
    { async score() { return { scores: [0.12, 0.24], elapsedMs: 5 }; } },
    { minCeScore: 0.25 }
  );
  assert.equal(abstRes.abstainedByReranker, true);
  assert.deepEqual(abstRes.hits, []);
  assert.equal(abstRes.maxCeScore, 0.24);
  assert.equal(abstRes.reranker, "bge-reranker-v2-m3");

  // Boundary: maxCeScore === minCeScore must NOT abstain; fallback elapsedMs must reflect wall delta
  const wallStart = performance.now();
  const edgeRes = await rerankCandidatesWithBge(
    null,
    candidates.slice(0, 1),
    { async score(q) { assert.equal(q, ""); return [0.25]; } },
    { minCeScore: 0.25 }
  );
  const wallElapsed = performance.now() - wallStart;
  assert.equal(edgeRes.abstainedByReranker, false);
  assert.equal(edgeRes.hits.length, 1);
  assert.ok(edgeRes.elapsedMs >= 0 && edgeRes.elapsedMs <= wallElapsed + 2);

  // Boundary: minCeScore === 0 must disable abstention even if CE score is negative
  const noGateRes = await rerankCandidatesWithBge(
    "neg score",
    candidates.slice(0, 1),
    { async score() { return { scores: [-0.1], elapsedMs: 1 }; } },
    { minCeScore: 0 }
  );
  assert.equal(noGateRes.abstainedByReranker, false);
  assert.equal(noGateRes.hits.length, 1);

  // Exact rerankScore tie breaks by higher ce_score, then preserves input order
  const tiedCandidates = [
    { entity_key: "t_low_ce", doc_kind: "post", post_pk: 20, score: 1.0, title: "LowCE" },
    { entity_key: "t_high_ce", doc_kind: "post", post_pk: 21, score: 0.0, title: "HighCE" },
    { entity_key: "t_high_ce_2", doc_kind: "post", post_pk: 22, score: 0.0, title: "HighCE2" },
  ];
  const tiedRes = await rerankCandidatesWithBge(
    "tie",
    tiedCandidates,
    { async score() { return { scores: [0.0, 1.0, 1.0], elapsedMs: 2 }; } },
    { blendAlpha: 0.5 }
  );
  assert.deepEqual(
    tiedRes.hits.map((h) => h.entity_key),
    ["t_high_ce", "t_high_ce_2", "t_low_ce"]
  );

  // Score length mismatch throws (both array length mismatch and non-array)
  await assert.rejects(
    () => rerankCandidatesWithBge("q", candidates.slice(0, 2), { async score() { return { scores: [0.5] }; } }),
    /BGE_SCORE_LENGTH_MISMATCH/
  );
  await assert.rejects(
    () => rerankCandidatesWithBge("q", candidates.slice(0, 2), { async score() { return { scores: null }; } }),
    /BGE_SCORE_LENGTH_MISMATCH/
  );
  // Non-finite score throws
  await assert.rejects(
    () => rerankCandidatesWithBge("q", candidates.slice(0, 1), { async score() { return { scores: [Number.NaN] }; } }),
    /BGE_INVALID_SCORE/
  );

  // Uniform base scores (span === 0) and repeated invocation preserve exact CE ordering
  const uniform = [
    { entity_key: "u1", doc_kind: "post", post_pk: 10, score: 0.5, title: "U1" },
    { entity_key: "u2", doc_kind: "post", post_pk: 11, score: 0.5, title: "U2" },
  ];
  const uniformClient = { async score() { return { scores: [0.2, 0.8], elapsedMs: 4 }; } };
  const uRes1 = await rerankCandidatesWithBge("q", uniform, uniformClient, { blendAlpha: 0.5 });
  const uRes2 = await rerankCandidatesWithBge("q", uniform, uniformClient, { blendAlpha: 0.5 });
  assert.deepEqual(uRes1.hits.map((h) => h.entity_key), ["u2", "u1"]);
  assert.deepEqual(uRes2.hits.map((h) => h.entity_key), ["u2", "u1"]);
  assert.ok(Math.abs(uRes1.hits[0].rerank_score - 0.9) < 1e-6);
  assert.ok(Math.abs(uRes1.hits[1].rerank_score - 0.6) < 1e-6);
});

test("rerankCandidatesWithHydrogen enforces gemini-4-hydrogen + thinkingLevel=low, superseded*0.3, dedup/padding, maxPerDoc, abstention, and budget tracking", async () => {
  const { rerankCandidatesWithHydrogen } = requireReranker();

  // Empty candidates -> zero network calls
  let fetchCalled = false;
  const emptyRes = await rerankCandidatesWithHydrogen("q", [], {
    apiKey: "k",
    fetchImpl: async () => {
      fetchCalled = true;
      throw new Error("should not call fetch");
    },
  });
  assert.equal(fetchCalled, false);
  assert.deepEqual(emptyRes.hits, []);
  assert.equal(emptyRes.abstainedByReranker, false);
  assert.equal(emptyRes.relevant, false);
  assert.deepEqual(emptyRes.rankedIndices, []);
  assert.equal(emptyRes.costUsd, 0);
  assert.equal(emptyRes.elapsedMs, 0);
  assert.equal(emptyRes.reranker, "gemini-4-hydrogen");

  const candidates = [
    { entity_key: "c_sup", doc_kind: "card", post_pk: 1, truth_status: "superseded", title: "Old", snippet: "old fact" },
    { entity_key: "p_a1", doc_kind: "post", post_pk: 2, permalink: "https://doc/x#1", title: "X1", snippet: "s1" },
    { entity_key: "p_a2", doc_kind: "post", post_pk: 3, permalink: "https://doc/x#2", title: "X2", snippet: "s2" },
    { entity_key: "p_a3", doc_kind: "post", post_pk: 4, permalink: "https://doc/x#3", title: "X3", snippet: "s3" },
    { entity_key: "c_act", doc_kind: "card", post_pk: 5, truth_status: "active", title: "Active", snippet: "fresh fact" },
  ];

  // Model returns malformed/duplicate/out-of-range (including exact poolSize=5!) indices + puts superseded at #0, plus only 3 valid indices (< top=4) so tail padding is tested!
  const mockFetch = makeMockGeminiFetch(
    { relevant: true, ranked_indices: [0, 3, 3, -1, 5, 99, "bad", 1.5, 1] },
    { promptTokenCount: 1000, candidatesTokenCount: 100, thoughtsTokenCount: 150 }
  );
  const recorded = [];
  const budgetTracker = {
    recordUsage(entry) {
      recorded.push(entry);
    },
  };

  const hWallStart = performance.now();
  const res = await rerankCandidatesWithHydrogen("fresh fact query", candidates, {
    top: 4,
    maxPerDoc: 2,
    apiKey: "mock",
    fetchImpl: mockFetch,
    budgetTracker,
  });
  const hWallElapsed = performance.now() - hWallStart;

  // Verify strict Gemini 4 Hydrogen wire payload
  assert.equal(mockFetch.calls.length, 1);
  assert.ok(mockFetch.calls[0].url.includes(`/models/${GEMINI_MODELS.extract}:generateContent`));
  assert.equal(mockFetch.calls[0].url.includes("gemini-4-hydrogen"), true);
  assert.equal(/gemini-[123]|gpt-|o[134]-/i.test(mockFetch.calls[0].url), false);
  const cfg = mockFetch.calls[0].body.generationConfig;
  assert.deepEqual(cfg.thinkingConfig, { thinkingLevel: "low" });
  assert.equal(cfg.temperature, 0);
  assert.equal(cfg.maxOutputTokens, 4096);
  assert.equal(cfg.responseMimeType, "application/json");
  assert.ok(mockFetch.calls[0].body.contents[0].parts[0].text.includes("DATA_ONLY"));

  // Verify ordering: valid indices [0(sup), 3(x3), 1(x1)], padded tail [2(x2), 4(act)]
  // After superseded*0.3, active hits x3, x1, act outrank c_sup, and x2 is capped by maxPerDoc=2!
  assert.equal(res.abstainedByReranker, false);
  assert.equal(res.relevant, true);
  assert.ok(res.elapsedMs >= 0 && res.elapsedMs <= hWallElapsed + 2);
  assert.deepEqual(res.rankedIndices, [0, 3, 1]);
  assert.deepEqual(
    res.hits.map((h) => h.entity_key),
    ["p_a3", "p_a1", "c_act", "c_sup"]
  );
  assert.ok(res.hits[2].rerank_score > res.hits[3].rerank_score, "active hit must outrank superseded*0.3");
  assert.ok(Math.abs(res.hits[3].rerank_score - 0.3) < 1e-6, "rank-0 superseded score must be 1.0 * 0.3 = 0.3");
  // Cost accounting: 1000*0.5/1e6 + 250*2.0/1e6 = 0.0005 + 0.0005 = 0.001
  assert.ok(Math.abs(res.costUsd - 0.001) < 1e-12);
  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].model, "gemini-4-hydrogen");
  assert.ok(Math.abs(recorded[0].costUsd - 0.001) < 1e-12);
  assert.equal("rerank_score" in candidates[0], false, "must not mutate caller candidates");

  // Abstention when default allowAbstain (true) and relevant=false
  const abstFetch = makeMockGeminiFetch(
    { relevant: false, ranked_indices: [] },
    { promptTokenCount: 500, candidatesTokenCount: 50, thoughtsTokenCount: 50 }
  );
  const abstRecorded = [];
  const abstRes = await rerankCandidatesWithHydrogen("fictional model", candidates.slice(0, 2), {
    apiKey: "mock",
    fetchImpl: abstFetch,
    budgetTracker: { recordUsage: (e) => abstRecorded.push(e) },
  });
  assert.equal(abstRes.abstainedByReranker, true);
  assert.equal(abstRes.relevant, false);
  assert.deepEqual(abstRes.hits, []);
  assert.equal(abstRecorded.length, 1, "must still record API usage cost when abstaining");

  // allowAbstain=false + relevant=false recovers padded order without abstaining, respecting candidateLimit and ignoring non-callable budgetTracker
  const noAbstFetch = makeMockGeminiFetch({ relevant: false, ranked_indices: null });
  const noAbstRes = await rerankCandidatesWithHydrogen("query", candidates, {
    allowAbstain: false,
    candidateLimit: 2,
    apiKey: "mock",
    fetchImpl: noAbstFetch,
    budgetTracker: {},
  });
  assert.equal(noAbstRes.abstainedByReranker, false);
  assert.equal(noAbstRes.relevant, false);
  assert.equal(noAbstRes.hits.length, 2);
  assert.equal(noAbstFetch.calls[0].body.contents[0].parts[0].text.includes("[2]"), false, "must respect candidateLimit");
});

test("RERANK_MODEL_PRICING_PER_1M, resolveRerankThinkingConfig, and computeRerankUsageCostUsd enforce allowlist and pricing", () => {
  const mod = requireReranker();
  for (const name of [
    "RERANK_MODEL_PRICING_PER_1M",
    "resolveRerankThinkingConfig",
    "computeRerankUsageCostUsd",
    "rerankCandidatesWithGeminiListwise",
  ]) {
    assert.ok(name in mod, `src/intelligence/reranker.mjs must export ${name}`);
  }

  const {
    HYDROGEN_PRICING_PER_1M,
    RERANK_MODEL_PRICING_PER_1M,
    resolveRerankThinkingConfig,
    computeRerankUsageCostUsd,
    computeHydrogenUsageCostUsd,
    rerankCandidatesWithHydrogen,
    rerankCandidatesWithGeminiListwise,
  } = mod;

  assert.strictEqual(rerankCandidatesWithGeminiListwise, rerankCandidatesWithHydrogen);
  assert.equal(Object.isFrozen(RERANK_MODEL_PRICING_PER_1M), true);
  assert.deepEqual(Object.keys(RERANK_MODEL_PRICING_PER_1M).sort(), ["gemini-4-hydrogen", "gemini-4-neon"]);
  assert.deepEqual(RERANK_MODEL_PRICING_PER_1M["gemini-4-hydrogen"], { input: 0.50, output: 2.00 });
  assert.deepEqual(RERANK_MODEL_PRICING_PER_1M["gemini-4-hydrogen"], HYDROGEN_PRICING_PER_1M);
  assert.equal(Object.isFrozen(RERANK_MODEL_PRICING_PER_1M["gemini-4-hydrogen"]), true);
  assert.deepEqual(RERANK_MODEL_PRICING_PER_1M["gemini-4-neon"], { input: 3.00, output: 15.00 });
  assert.equal(Object.isFrozen(RERANK_MODEL_PRICING_PER_1M["gemini-4-neon"]), true);

  // resolveRerankThinkingConfig valid mappings + default + immutability across calls
  assert.deepEqual(resolveRerankThinkingConfig(), { thinkingLevel: "low" });
  assert.deepEqual(resolveRerankThinkingConfig(undefined), { thinkingLevel: "low" });
  assert.deepEqual(resolveRerankThinkingConfig("low"), { thinkingLevel: "low" });
  assert.deepEqual(resolveRerankThinkingConfig("minimal"), { thinkingLevel: "minimal" });
  const noneCfg = resolveRerankThinkingConfig("none");
  assert.deepEqual(noneCfg, { thinkingBudget: 0 });
  assert.equal("thinkingLevel" in noneCfg, false);
  noneCfg.thinkingBudget = 999;
  assert.deepEqual(resolveRerankThinkingConfig("none"), { thinkingBudget: 0 });

  for (const badLevel of [null, "", "high", "medium", "LOW", "NONE", 0, false, "toString", "constructor", ["low"], {}]) {
    assert.throws(() => resolveRerankThinkingConfig(badLevel), /INVALID_RERANK_THINKING_LEVEL/);
  }

  // computeRerankUsageCostUsd for hydrogen (default + explicit) and neon ($3 / $15)
  const sampleUsage = {
    promptTokenCount: 1_000_000,
    candidatesTokenCount: 200_000,
    thoughtsTokenCount: 300_000,
  };
  const defCost = computeRerankUsageCostUsd(sampleUsage);
  const hydCost = computeRerankUsageCostUsd(sampleUsage, "gemini-4-hydrogen");
  const legCost = computeHydrogenUsageCostUsd(sampleUsage);
  assert.deepEqual(defCost, hydCost);
  assert.deepEqual(defCost, legCost);
  assert.equal(defCost.promptTokens, 1_000_000);
  assert.equal(defCost.candidatesTokens, 200_000);
  assert.equal(defCost.thoughtsTokens, 300_000);
  assert.equal(defCost.billedOutputTokens, 500_000);
  assert.ok(Math.abs(defCost.costUsd - 1.5) < 1e-12);

  // Neon: 1M * $3 + 0.5M * $15 = $3 + $7.50 = $10.50
  const neonCost = computeRerankUsageCostUsd(sampleUsage, "gemini-4-neon");
  assert.equal(neonCost.promptTokens, 1_000_000);
  assert.equal(neonCost.candidatesTokens, 200_000);
  assert.equal(neonCost.thoughtsTokens, 300_000);
  assert.equal(neonCost.billedOutputTokens, 500_000);
  assert.ok(Math.abs(neonCost.costUsd - 10.5) < 1e-12);

  // Small Neon payload: 2000 * 3 / 1e6 + 400 * 15 / 1e6 = 0.006 + 0.006 = 0.012
  const neonSmall = computeRerankUsageCostUsd(
    { promptTokenCount: 2000, candidatesTokenCount: 100, thoughtsTokenCount: 300 },
    "gemini-4-neon"
  );
  assert.ok(Math.abs(neonSmall.costUsd - 0.012) < 1e-12);

  for (const emptyUsage of [null, undefined, {}, { promptTokenCount: -10, candidatesTokenCount: Number.NaN, thoughtsTokenCount: -3 }]) {
    const zeroNeon = computeRerankUsageCostUsd(emptyUsage, "gemini-4-neon");
    assert.equal(zeroNeon.promptTokens, 0);
    assert.equal(zeroNeon.candidatesTokens, 0);
    assert.equal(zeroNeon.thoughtsTokens, 0);
    assert.equal(zeroNeon.billedOutputTokens, 0);
    assert.equal(zeroNeon.costUsd, 0);
  }

  for (const badModel of [
    null,
    "",
    "gpt-4o",
    "gpt-5",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "unknown-generation-model",
    "gemini-4-carbon",
    "toString",
    "constructor",
    ["gemini-4-hydrogen"],
    123,
  ]) {
    assert.throws(() => computeRerankUsageCostUsd(sampleUsage, badModel), /INVALID_RERANK_MODEL/);
  }
});

test("rerankCandidatesWithHydrogen and rerankCandidatesWithGeminiListwise route thinkingLevel none/minimal/low and gemini-4-neon with exact pricing", async () => {
  const mod = requireReranker();
  assert.ok("rerankCandidatesWithGeminiListwise" in mod, "rerankCandidatesWithGeminiListwise must be exported");
  const { rerankCandidatesWithHydrogen, rerankCandidatesWithGeminiListwise } = mod;

  const candidates = [
    { entity_key: "c0", doc_kind: "post", post_pk: 1, title: "Alpha", snippet: "first item" },
    { entity_key: "c1", doc_kind: "post", post_pk: 2, title: "Beta", snippet: "second item" },
  ];

  // 1) thinkingLevel: "none" -> thinkingConfig: { thinkingBudget: 0 }
  const noneFetch = makeMockGeminiFetch(
    { relevant: true, ranked_indices: [1, 0] },
    { promptTokenCount: 1000, candidatesTokenCount: 50, thoughtsTokenCount: 0 }
  );
  const noneRes = await rerankCandidatesWithHydrogen("beta query", candidates, {
    thinkingLevel: "none",
    apiKey: "mock",
    fetchImpl: noneFetch,
  });
  assert.equal(noneFetch.calls.length, 1);
  assert.ok(noneFetch.calls[0].url.includes("/models/gemini-4-hydrogen:generateContent"));
  assert.deepEqual(noneFetch.calls[0].body.generationConfig.thinkingConfig, { thinkingBudget: 0 });
  assert.equal(noneRes.reranker, "gemini-4-hydrogen");
  assert.equal(noneRes.thinkingLevel, "none");
  assert.deepEqual(noneRes.hits.map((h) => h.entity_key), ["c1", "c0"]);
  // 1000 * 0.5 / 1e6 + 50 * 2.0 / 1e6 = 0.0005 + 0.0001 = 0.0006
  assert.ok(Math.abs(noneRes.costUsd - 0.0006) < 1e-12);

  // 2) thinkingLevel: "minimal" -> thinkingConfig: { thinkingLevel: "minimal" }
  const minFetch = makeMockGeminiFetch(
    { relevant: true, ranked_indices: [0, 1] },
    { promptTokenCount: 1000, candidatesTokenCount: 50, thoughtsTokenCount: 50 }
  );
  const minRes = await rerankCandidatesWithHydrogen("alpha query", candidates, {
    thinkingLevel: "minimal",
    apiKey: "mock",
    fetchImpl: minFetch,
  });
  assert.deepEqual(minFetch.calls[0].body.generationConfig.thinkingConfig, { thinkingLevel: "minimal" });
  assert.equal(minRes.reranker, "gemini-4-hydrogen");
  assert.equal(minRes.thinkingLevel, "minimal");

  // 3) default thinkingLevel -> "low"
  const defFetch = makeMockGeminiFetch({ relevant: true, ranked_indices: [0, 1] });
  const defRes = await rerankCandidatesWithHydrogen("default query", candidates, {
    apiKey: "mock",
    fetchImpl: defFetch,
  });
  assert.deepEqual(defFetch.calls[0].body.generationConfig.thinkingConfig, { thinkingLevel: "low" });
  assert.equal(defRes.reranker, "gemini-4-hydrogen");
  assert.equal(defRes.thinkingLevel, "low");

  // 4) model: "gemini-4-neon" via rerankCandidatesWithGeminiListwise alias + budgetTracker + $3/$15 pricing
  const neonFetch = makeMockGeminiFetch(
    { relevant: true, ranked_indices: [1, 0] },
    { promptTokenCount: 1000, candidatesTokenCount: 100, thoughtsTokenCount: 100 }
  );
  const neonBudget = [];
  const neonRes = await rerankCandidatesWithGeminiListwise("neon query", candidates, {
    model: "gemini-4-neon",
    thinkingLevel: "minimal",
    apiKey: "mock",
    fetchImpl: neonFetch,
    budgetTracker: { recordUsage: (u) => neonBudget.push(u) },
  });
  assert.equal(neonFetch.calls.length, 1);
  assert.ok(neonFetch.calls[0].url.includes("/models/gemini-4-neon:generateContent"));
  assert.equal(neonFetch.calls[0].url.includes("gemini-4-hydrogen"), false);
  assert.deepEqual(neonFetch.calls[0].body.generationConfig.thinkingConfig, { thinkingLevel: "minimal" });
  assert.equal(neonRes.reranker, "gemini-4-neon");
  assert.equal(neonRes.thinkingLevel, "minimal");
  assert.deepEqual(neonRes.hits.map((h) => h.entity_key), ["c1", "c0"]);
  // Neon cost: 1000 * 3 / 1e6 + 200 * 15 / 1e6 = 0.003 + 0.003 = 0.006
  assert.ok(Math.abs(neonRes.costUsd - 0.006) < 1e-12);
  assert.ok(Math.abs(neonRes.usage.costUsd - 0.006) < 1e-12);
  assert.equal(neonBudget.length, 1);
  assert.equal(neonBudget[0].model, "gemini-4-neon");
  assert.ok(Math.abs(neonBudget[0].costUsd - 0.006) < 1e-12);

  // 5) Neon abstention path preserves model, thinkingLevel, and Neon pricing
  const neonAbstFetch = makeMockGeminiFetch(
    { relevant: false, ranked_indices: [] },
    { promptTokenCount: 2000, candidatesTokenCount: 40, thoughtsTokenCount: 60 }
  );
  const neonAbstBudget = [];
  const neonAbstRes = await rerankCandidatesWithHydrogen("unrelated", candidates, {
    model: "gemini-4-neon",
    thinkingLevel: "none",
    apiKey: "mock",
    fetchImpl: neonAbstFetch,
    budgetTracker: { recordUsage: (u) => neonAbstBudget.push(u) },
  });
  assert.equal(neonAbstRes.abstainedByReranker, true);
  assert.equal(neonAbstRes.reranker, "gemini-4-neon");
  assert.equal(neonAbstRes.thinkingLevel, "none");
  // 2000 * 3 / 1e6 + 100 * 15 / 1e6 = 0.006 + 0.0015 = 0.0075
  assert.ok(Math.abs(neonAbstRes.costUsd - 0.0075) < 1e-12);
  assert.equal(neonAbstBudget.length, 1);
  assert.equal(neonAbstBudget[0].model, "gemini-4-neon");
  assert.ok(Math.abs(neonAbstBudget[0].costUsd - 0.0075) < 1e-12);

  // 6) Empty / null candidates fast-path preserves model and thinkingLevel, and handles null opts
  const emptyNeon = await rerankCandidatesWithHydrogen("q", [], {
    model: "gemini-4-neon",
    thinkingLevel: "none",
    apiKey: "mock",
    fetchImpl: async () => {
      throw new Error("should not call fetch");
    },
  });
  assert.equal(emptyNeon.reranker, "gemini-4-neon");
  assert.equal(emptyNeon.thinkingLevel, "none");
  assert.equal(emptyNeon.costUsd, 0);
  assert.deepEqual(emptyNeon.usage, {
    promptTokens: 0,
    candidatesTokens: 0,
    thoughtsTokens: 0,
    billedOutputTokens: 0,
    costUsd: 0,
  });
  assert.deepEqual(emptyNeon.hits, []);

  const defaultOptsEmpty = await rerankCandidatesWithHydrogen("q", []);
  assert.equal(defaultOptsEmpty.reranker, "gemini-4-hydrogen");
  assert.equal(defaultOptsEmpty.thinkingLevel, "low");
  assert.equal(defaultOptsEmpty.costUsd, 0);

  const nullOptsEmpty = await rerankCandidatesWithHydrogen("q", null, null);
  assert.equal(nullOptsEmpty.reranker, "gemini-4-hydrogen");
  assert.equal(nullOptsEmpty.thinkingLevel, "low");
  assert.equal(nullOptsEmpty.costUsd, 0);
});

for (const [model, thinkingLevel, overrides, tokens, timeout] of [
  [GEMINI_MODELS.synthesize, "low", {}, 4096, 30000],
  [GEMINI_MODELS.synthesize, "none", {}, 4096, 30000],
  [GEMINI_MODELS.extract, "low", {}, 4096, 15000],
  [GEMINI_MODELS.extract, "none", {}, 1024, 15000],
  [GEMINI_MODELS.synthesize, "low", { maxOutputTokens: 512, timeoutMs: 7000 }, 512, 7000],
]) {
  test(`${model} (${thinkingLevel}) sends ${tokens} output tokens with a ${timeout}ms deadline`, async (t) => {
    const deadline = t.mock.method(AbortSignal, "timeout");
    const fetchImpl = makeMockGeminiFetch({ relevant: true, ranked_indices: [0] });
    await reranker.rerankCandidatesWithHydrogen("query", [{ title: "Candidate" }], {
      model, thinkingLevel, ...overrides, apiKey: "mock", fetchImpl,
    });
    assert.equal(fetchImpl.calls[0].body.generationConfig.maxOutputTokens, tokens);
    assert.deepEqual(deadline.mock.calls.map(call => call.arguments), [[timeout]]);
  });
}

test("rerank limits reject invalid overrides without coercing numbers", () => {
  const { resolveRerankOutputTokens, resolveRerankTimeoutMs } = requireReranker();
  const opts = { model: GEMINI_MODELS.synthesize, thinkingLevel: "none" };
  assert.equal(reranker.DEFAULT_THINKING_MAX_OUTPUT_TOKENS, 4096);
  assert.equal(reranker.DEFAULT_NO_THINKING_MAX_OUTPUT_TOKENS, 1024);
  assert.equal(reranker.DEFAULT_NEON_RERANK_TIMEOUT_MS, 30000);
  for (const invalid of [undefined, null, 0, -1, NaN, Infinity, "10"]) {
    assert.equal(resolveRerankOutputTokens({ ...opts, maxOutputTokens: invalid }), 4096);
    assert.equal(resolveRerankTimeoutMs({ ...opts, timeoutMs: invalid }), 30000);
  }
  assert.equal(resolveRerankOutputTokens({ ...opts, maxOutputTokens: 1.5 }), 4096);
  assert.equal(resolveRerankOutputTokens({ ...opts, maxOutputTokens: 1 }), 1);
  assert.equal(resolveRerankOutputTokens({ model: GEMINI_MODELS.extract, thinkingLevel: "medium" }), 4096);
  assert.equal(resolveRerankTimeoutMs({ ...opts, timeoutMs: 0.5 }), 0.5);
});

test("rerankCandidatesWithHydrogen fails closed on invalid thinkingLevel or disallowed model before any network call", async () => {
  const { rerankCandidatesWithHydrogen } = requireReranker();
  const candidates = [{ entity_key: "c0", doc_kind: "post", post_pk: 1, title: "T", snippet: "S" }];

  let fetchCalls = 0;
  let budgetCalls = 0;
  const fetchImpl = async () => {
    fetchCalls += 1;
    throw new Error("network must not be called on invalid config");
  };
  const budgetTracker = {
    recordUsage() {
      budgetCalls += 1;
    },
  };

  for (const badLevel of ["high", "medium", "", null, "toString", ["low"]]) {
    for (const pool of [candidates, []]) {
      await assert.rejects(
        () => rerankCandidatesWithHydrogen("q", pool, { thinkingLevel: badLevel, apiKey: "k", fetchImpl, budgetTracker }),
        /INVALID_RERANK_THINKING_LEVEL/
      );
    }
  }

  for (const badModel of [
    "gpt-4o",
    "gpt-4.1",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "unknown-generation-model",
    "gemini-4-carbon",
    "",
    null,
    "constructor",
    ["gemini-4-neon"],
  ]) {
    for (const pool of [candidates, []]) {
      await assert.rejects(
        () => rerankCandidatesWithHydrogen("q", pool, { model: badModel, apiKey: "k", fetchImpl, budgetTracker }),
        /INVALID_RERANK_MODEL/
      );
    }
  }

  assert.equal(fetchCalls, 0);
  assert.equal(budgetCalls, 0);
});
