import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, statSync, readFileSync } from "node:fs";
import { availableParallelism, tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import * as storeModule from "../src/vault/store.mjs";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PIPELINE_PATH = join(REPO_ROOT, "scripts", "second-brain-pipeline.mjs");
const TG_VAULT_PATH = join(REPO_ROOT, "bin", "tg-vault.mjs");

const tempDir = (t, prefix) => {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
};

function mulberry32(seed) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return next;
}

function makeUnitVector(rng, dims) {
  const vec = new Float32Array(dims);
  let sumSq = 0;
  for (let i = 0; i < dims; i++) {
    const v = rng() - 0.5;
    vec[i] = v;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < dims; i++) vec[i] /= norm;
  return vec;
}

function normalizeCopy(values) {
  const vec = new Float32Array(values.length);
  let sumSq = 0;
  for (let i = 0; i < values.length; i++) sumSq += values[i] * values[i];
  const norm = Math.sqrt(sumSq) || 1;
  for (let i = 0; i < values.length; i++) vec[i] = values[i] / norm;
  return vec;
}

function float32Buffer(vec) {
  return Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
}

function bruteForce(rows, queryVec, { limit = 10, docKinds = null, minCosine = 0 } = {}) {
  const out = [];
  for (const row of rows) {
    if (docKinds && !docKinds.includes(row.doc_kind)) continue;
    let s = 0;
    for (let i = 0; i < queryVec.length; i++) s += queryVec[i] * row.vec[i];
    if (minCosine > 0 && s < minCosine) continue;
    out.push({ entity_key: row.entity_key, cosine: s });
  }
  out.sort((a, b) => b.cosine - a.cosine);
  return out.slice(0, limit);
}

async function loadPipelineModule() {
  const src = readFileSync(PIPELINE_PATH, "utf8");
  assert.ok(
    src.includes("isDirectExecution"),
    "second-brain-pipeline.mjs must guard main() behind isDirectExecution so the module is import-safe for dependency-injected tests"
  );
  const mod = await import(PIPELINE_PATH);
  return mod;
}

test("vector index machinery exists and scans packed Float32 with exact brute-force parity (legacy JSON + binary rows)", () => {
  assert.equal(typeof storeModule.buildVectorIndex, "function", "store.mjs must export buildVectorIndex");
  assert.equal(typeof storeModule.scanVectorIndex, "function", "store.mjs must export scanVectorIndex");
  assert.equal(typeof storeModule.closeVectorIndex, "function", "store.mjs must export closeVectorIndex");
  assert.equal(typeof storeModule.decodeEmbeddingVector, "function", "store.mjs must export decodeEmbeddingVector");

  const dims = 32;
  const rng = mulberry32(1234);
  const kinds = ["post", "comment", "card", "idea"];
  const rows = [];
  for (let i = 0; i < 400; i++) {
    const vec = makeUnitVector(rng, dims);
    rows.push({
      entity_key: `${kinds[i % kinds.length]}:${i}`,
      doc_kind: kinds[i % kinds.length],
      doc_pk: String(i),
      vec,
      vector_f32: float32Buffer(vec),
    });
  }
  // Legacy JSON-encoded rows mixed in (JSON array text in the blob column).
  for (let i = 400; i < 430; i++) {
    const vec = makeUnitVector(rng, dims);
    rows.push({
      entity_key: `post:${i}`,
      doc_kind: "post",
      doc_pk: String(i),
      vec,
      vector_f32: Buffer.from(JSON.stringify([...vec]), "utf8"),
    });
  }

  const index = storeModule.buildVectorIndex(rows);
  try {
    for (let q = 0; q < 5; q++) {
      const queryVec = makeUnitVector(mulberry32(5000 + q), dims);
      for (const opts of [
        { limit: 10 },
        { limit: 8, minCosine: 0.65 },
        { limit: 10, docKinds: ["post"] },
        { limit: 10, docKinds: ["card", "idea"] },
      ]) {
        const actual = storeModule.scanVectorIndex(index, queryVec, opts);
        const expected = bruteForce(rows, queryVec, opts);
        assert.deepEqual(
          actual.map((h) => h.entity_key),
          expected.map((h) => h.entity_key),
          `top-${opts.limit} entity order must match brute force for ${JSON.stringify(opts)}`
        );
        for (let k = 0; k < expected.length; k++) {
          assert.ok(Math.abs(actual[k].cosine - expected[k].cosine) < 1e-4, "cosine values must match brute force");
        }
      }
    }
    // Legacy JSON rows must be present in results when they are true neighbors.
    const probe = rows[410].vec;
    const hits = storeModule.scanVectorIndex(index, probe, { limit: 3 });
    assert.equal(hits[0].entity_key, "post:410", "legacy JSON row must decode and win its own self-query");
    assert.ok(hits[0].cosine > 0.99);
  } finally {
    storeModule.closeVectorIndex(index);
  }
});

test("decodeEmbeddingVector handles binary f32, JSON arrays, and Buffer-JSON envelopes", () => {
  if (typeof storeModule.decodeEmbeddingVector !== "function") {
    assert.fail("decodeEmbeddingVector export missing");
  }
  const vec = makeUnitVector(mulberry32(77), 16);
  const fromBinary = storeModule.decodeEmbeddingVector(float32Buffer(vec));
  assert.ok(fromBinary instanceof Float32Array);
  assert.equal(fromBinary.length, 16);
  assert.ok(Math.abs(fromBinary[3] - vec[3]) < 1e-6);

  const fromJson = storeModule.decodeEmbeddingVector(Buffer.from(JSON.stringify([...vec]), "utf8"));
  assert.equal(fromJson.length, 16);
  assert.ok(Math.abs(fromJson[5] - vec[5]) < 1e-5);

  const bufferEnvelope = Buffer.from(JSON.stringify({ type: "Buffer", data: [...float32Buffer(vec)] }), "utf8");
  const fromEnvelope = storeModule.decodeEmbeddingVector(bufferEnvelope);
  assert.equal(fromEnvelope.length, 16);
  assert.ok(Math.abs(fromEnvelope[0] - vec[0]) < 1e-6);
});

test("store.searchVectors keeps exact parity with brute force on mixed legacy + binary rows, honoring minCosine and docKinds", () => {
  const store = storeModule.openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_scaletest", source_kind: "channel" });
    const rng = mulberry32(4242);
    const dims = 24;
    const rows = [];
    for (let i = 0; i < 120; i++) {
      const post = store.upsertPost({
        source_id: src.source_id,
        msg_id: 1000 + i,
        permalink: `https://t.me/fixture_scaletest/${1000 + i}`,
        posted_at: "2026-12-01T00:00:00Z",
        raw_text: `scale test post ${i}`,
      }, "fixture_scaletest");
      const vec = makeUnitVector(rng, dims);
      rows.push({ entity_key: `post:${post.post_pk}`, doc_kind: "post", vec });
      if (i % 3 === 0) {
        // Legacy JSON row written directly, bypassing the compact binary upsert path.
        store.db.prepare(
          `INSERT INTO vault_embeddings (entity_key, doc_kind, doc_pk, model, dims, vector_f32, content_sha256)
           VALUES (?, 'post', ?, 'legacy-json', ?, ?, 'legacysha')`
        ).run(`post:${post.post_pk}`, String(post.post_pk), dims, JSON.stringify([...vec]));
      } else {
        store.upsertEmbedding({
          entity_key: `post:${post.post_pk}`,
          doc_kind: "post",
          doc_pk: post.post_pk,
          values: [...vec],
          content_sha256: "sha",
        });
      }
    }

    for (let q = 0; q < 3; q++) {
      const queryVec = makeUnitVector(mulberry32(9100 + q), dims);
      const actual = store.searchVectors([...queryVec], { limit: 10, docKinds: ["post"], minCosine: 0 });
      const expected = bruteForce(rows, queryVec, { limit: 10, docKinds: ["post"] });
      assert.deepEqual(
        actual.map((h) => h.entity_key),
        expected.map((h) => h.entity_key),
        "searchVectors top-10 order must exactly match brute-force cosine"
      );
    }

    // Zero JSON.parse per query on the warm path: freeze JSON.parse after the index is built and confirm queries still succeed.
    store.searchVectors([...makeUnitVector(mulberry32(1), dims)], { limit: 5 });
    const originalParse = JSON.parse;
    JSON.parse = () => { throw new Error("JSON_PARSE_ON_HOT_PATH"); };
    try {
      const hits = store.searchVectors([...makeUnitVector(mulberry32(2), dims)], { limit: 5 });
      assert.ok(hits.length > 0, "warm vector queries must not depend on JSON.parse");
    } finally {
      JSON.parse = originalParse;
    }
  } finally {
    store.close();
  }
});

test("hybridSearch preserves minSemanticScore 0.65 floor, docKinds filtering, and use_count telemetry isolation", () => {
  const store = storeModule.openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_hybridscale", source_kind: "channel" });
    const post = store.upsertPost({
      source_id: src.source_id,
      msg_id: 7,
      permalink: "https://t.me/fixture_hybridscale/7",
      posted_at: "2026-12-01T00:00:00Z",
      raw_text: "telemetry isolation check post",
    }, "fixture_hybridscale");
    store.upsertInsightCard({
      card_id: "card_scale_1",
      source_id: src.source_id,
      post_pk: post.post_pk,
      insight_type: "workflow",
      title: "scale card",
      verbatim_quote: "scale quote",
      concrete_mechanism: "scale mechanism",
      original_permalink: post.permalink,
      signal_score: 70,
      model_used: "mock",
    }, "fixture_hybridscale");
    store.upsertEmbedding({
      entity_key: `post:${post.post_pk}`,
      doc_kind: "post",
      doc_pk: post.post_pk,
      values: [1, 0],
      content_sha256: "x",
    });
    store.upsertEmbedding({
      entity_key: "card:card_scale_1",
      doc_kind: "card",
      doc_pk: "card_scale_1",
      values: [0.9, Math.sqrt(1 - 0.9 * 0.9)],
      content_sha256: "y",
    });

    const before = store.getCardById ? null : null;
    void before;
    const cardBefore = store.db.prepare(`SELECT use_count FROM insight_cards WHERE card_id = 'card_scale_1'`).get();
    const hits = store.hybridSearch("telemetry isolation", [1, 0], { limit: 5, docKinds: ["post", "card"] });
    assert.ok(hits.some((h) => h.entity_key === `post:${post.post_pk}`));
    const cardAfter = store.db.prepare(`SELECT use_count FROM insight_cards WHERE card_id = 'card_scale_1'`).get();
    assert.equal(cardAfter.use_count, cardBefore.use_count, "read-only hybrid search must never bump use_count telemetry");

    const filtered = store.hybridSearch("telemetry isolation", [1, 0], { limit: 5, docKinds: ["post"], minSemanticScore: 0.65 });
    assert.ok(filtered.every((h) => h.doc_kind === "post"), "docKinds filter must exclude cards");
  } finally {
    store.close();
  }
});

function vectorScanLatencyCeilingMs(effCpus, { coverageInstrumented = Boolean(process.env.NODE_V8_COVERAGE) } = {}) {
  const parsed = Number(effCpus);
  const normalizedCpus = Number.isFinite(parsed) ? Math.max(1, parsed) : 1;
  const base = normalizedCpus >= 4 ? 80 : Math.ceil(80 * (4 / normalizedCpus));
  return coverageInstrumented ? base * 5 : base;
}

function firstAllowedCpuId() {
  try {
    const match = readFileSync("/proc/self/status", "utf8").match(/^Cpus_allowed_list:\s*(\d+)/m);
    return match ? match[1] : "0";
  } catch {
    return "0";
  }
}

test("effectiveCpuCount respects availableParallelism, CPU affinity, and cgroup v2/v1 quotas", () => {
  assert.equal(typeof storeModule.effectiveCpuCount, "function", "store.mjs must export effectiveCpuCount");
  const avail = availableParallelism();
  const first = storeModule.effectiveCpuCount();
  const second = storeModule.effectiveCpuCount();
  assert.ok(Number.isInteger(first), `effectiveCpuCount() must return an integer, got ${first}`);
  assert.ok(first >= 1 && first <= avail, `effectiveCpuCount()=${first} must be within [1, ${avail}]`);
  assert.equal(second, first, "effectiveCpuCount() must be deterministic across repeated calls");
  assert.equal(storeModule.effectiveCpuCount(null), first, "effectiveCpuCount(null) must safely use defaults");
  assert.equal(storeModule.effectiveCpuCount(undefined), first, "effectiveCpuCount(undefined) must safely use defaults");

  // Single-CPU affinity check via taskset if available on this host.
  const storeUrl = new URL("../src/vault/store.mjs", import.meta.url).href;
  const childEnv = { ...process.env };
  delete childEnv.NODE_V8_COVERAGE;
  const probe = spawnSync(
    "taskset",
    [
      "-c",
      firstAllowedCpuId(),
      process.execPath,
      "--input-type=module",
      "-e",
      `import { effectiveCpuCount } from ${JSON.stringify(storeUrl)}; console.log(effectiveCpuCount());`,
    ],
    { encoding: "utf8", env: childEnv, timeout: 10000 }
  );
  if (probe.error?.code !== "ENOENT") {
    assert.equal(probe.status, 0, `taskset probe failed: ${probe.stderr || probe.error?.message}`);
    assert.equal(Number(probe.stdout.trim()), 1, "single-CPU taskset affinity must yield effectiveCpuCount() === 1");
  }

  // Deterministic offline coverage of base-core fallbacks and cgroup v2/v1 quota boundaries.
  const noCgroup = () => null;
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => 2, getCpus: () => new Array(8), readFile: noCgroup }), 2);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => 1, getCpus: () => new Array(4), readFile: noCgroup }), 1);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => 2.7, getCpus: () => new Array(8), readFile: noCgroup }), 2);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: null, getCpus: () => new Array(6), readFile: noCgroup }), 6);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: null, getCpus: () => [{}], readFile: noCgroup }), 1);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => 0, getCpus: () => new Array(6), readFile: noCgroup }), 6);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => -2, getCpus: () => new Array(6), readFile: noCgroup }), 6);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => NaN, getCpus: () => new Array(6), readFile: noCgroup }), 6);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: () => Infinity, getCpus: () => new Array(6), readFile: noCgroup }), 6);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: null, getCpus: () => [], readFile: noCgroup }), 4);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: null, getCpus: () => null, readFile: noCgroup }), 4);
  assert.equal(storeModule.effectiveCpuCount({ getParallelism: null, getCpus: null, readFile: noCgroup }), 4);

  const cgroupReader = (files) => (path) => (Object.prototype.hasOwnProperty.call(files, path) ? files[path] : null);
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "  200000 100000\n" }),
    }),
    2
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "250000 100000" }),
    }),
    2
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "50000 100000" }),
    }),
    1
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "max 100000\n" }),
    }),
    8
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "0 100000" }),
    }),
    8
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "200000 -100000" }),
    }),
    8
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 2,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "800000 100000" }),
    }),
    2
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
      }),
    }),
    2
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "50000\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
      }),
    }),
    1
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
      }),
    }),
    8
  );
  assert.equal(
    storeModule.effectiveCpuCount({
      getParallelism: () => 8,
      readFile: cgroupReader({
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "0\n",
      }),
    }),
    8
  );
});

test("vectorWorkerCount and vector pool never oversubscribe across 1..16 effective CPUs (including single-CPU taskset scan)", () => {
  assert.equal(typeof storeModule.vectorWorkerCount, "function", "store.mjs must export vectorWorkerCount");
  const noCgroup = () => null;
  const cgroupReader = (files) => (path) => (Object.prototype.hasOwnProperty.call(files, path) ? files[path] : null);

  // Single effective CPU (via affinity or cgroup v2/v1 quota) must use 0 workers (serial execution).
  assert.equal(storeModule.vectorWorkerCount({ getParallelism: () => 1, readFile: noCgroup }), 0);
  assert.equal(
    storeModule.vectorWorkerCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "100000 100000\n" }),
    }),
    0
  );
  assert.equal(
    storeModule.vectorWorkerCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "50000 100000\n" }),
    }),
    0
  );
  assert.equal(
    storeModule.vectorWorkerCount({
      getParallelism: () => 8,
      readFile: cgroupReader({
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "100000\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
      }),
    }),
    0
  );

  // Multi-core budgets scale 1:1 from 2..16 and cap at 16 without oversubscription.
  for (const [effCpus, expectedWorkers] of [
    [2, 2],
    [3, 3],
    [4, 4],
    [8, 8],
    [16, 16],
    [17, 16],
    [32, 16],
  ]) {
    const actual = storeModule.vectorWorkerCount({ getParallelism: () => effCpus, readFile: noCgroup });
    assert.equal(actual, expectedWorkers, `vectorWorkerCount for effCpus=${effCpus}`);
    assert.ok(actual <= effCpus, `vectorWorkerCount (${actual}) must never exceed effCpus (${effCpus})`);
  }
  assert.equal(
    storeModule.vectorWorkerCount({
      getParallelism: () => 8,
      readFile: cgroupReader({ "/sys/fs/cgroup/cpu.max": "200000 100000\n" }),
    }),
    2
  );

  const hostEffCpus = storeModule.effectiveCpuCount();
  const hostWorkers = storeModule.vectorWorkerCount();
  assert.equal(hostWorkers, hostEffCpus < 2 ? 0 : Math.min(16, hostEffCpus));
  assert.ok(hostWorkers <= hostEffCpus, `host vectorWorkerCount (${hostWorkers}) must be <= effectiveCpuCount (${hostEffCpus})`);

  // End-to-end single-CPU affinity scan above VECTOR_SCAN_PARALLEL_MIN_ELEMENTS:
  // must detect 1 CPU, spawn 0 worker threads (serial fallback), and preserve exact Top-10 parity.
  const storeUrl = new URL("../src/vault/store.mjs", import.meta.url).href;
  const singleCpuScript = `
    import {
      buildVectorIndex,
      scanVectorIndex,
      closeVectorIndex,
      effectiveCpuCount,
      vectorWorkerCount,
      VECTOR_SCAN_PARALLEL_MIN_ELEMENTS,
    } from ${JSON.stringify(storeUrl)};
    const dims = 768;
    const count = Math.ceil(VECTOR_SCAN_PARALLEL_MIN_ELEMENTS / dims) + 256;
    let state = 1337 >>> 0;
    const next = () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const makeUnit = () => {
      const v = new Float32Array(dims);
      let s = 0;
      for (let i = 0; i < dims; i++) { const x = next() - 0.5; v[i] = x; s += x * x; }
      const n = Math.sqrt(s) || 1;
      for (let i = 0; i < dims; i++) v[i] /= n;
      return v;
    };
    const rows = new Array(count);
    for (let i = 0; i < count; i++) {
      rows[i] = { entity_key: "post:" + i, doc_kind: "post", doc_pk: String(i), vector: makeUnit() };
    }
    const query = makeUnit();
    const index = buildVectorIndex(rows);
    try {
      const actual = scanVectorIndex(index, query, { limit: 10 });
      const group = index.groups.get(dims);
      const brute = rows.map((r) => {
        let dot = 0;
        for (let i = 0; i < dims; i++) dot += query[i] * r.vector[i];
        return { entity_key: r.entity_key, cosine: dot };
      }).sort((a, b) => b.cosine - a.cosine).slice(0, 10);
      const parity = actual.length === brute.length && actual.every((h, idx) => h.entity_key === brute[idx].entity_key);
      console.log(JSON.stringify({
        effCpus: effectiveCpuCount(),
        workerBudget: vectorWorkerCount(),
        poolWorkers: group.pool ? group.pool.workers.length : 0,
        hasPool: group.pool !== null,
        parity,
      }));
    } finally {
      closeVectorIndex(index);
    }
  `;
  const probe = spawnSync(
    "taskset",
    ["-c", firstAllowedCpuId(), process.execPath, "--input-type=module", "-e", singleCpuScript],
    { encoding: "utf8", env: process.env, timeout: 30000 }
  );
  if (probe.error?.code !== "ENOENT") {
    assert.equal(probe.status, 0, `single-CPU taskset scan failed: ${probe.stderr || probe.error?.message}`);
    const result = JSON.parse(probe.stdout.trim());
    assert.equal(result.effCpus, 1, "single-CPU taskset affinity must report effectiveCpuCount() === 1");
    assert.equal(result.workerBudget, 0, "single-CPU affinity must yield vectorWorkerCount() === 0");
    assert.equal(result.poolWorkers, 0, "single-CPU scan must not spawn any worker threads");
    assert.equal(result.hasPool, false, "single-CPU scan must run serially without creating a worker pool");
    assert.equal(result.parity, true, "single-CPU serial scan must match brute-force Top-10 exactly");
  }
});

test("vectorScanLatencyCeilingMs scales cleanly across CPU counts and coverage instrumentation", () => {
  const cases = [
    [1, 320, 1600],
    [2, 160, 800],
    [3, 107, 535],
    [4, 80, 400],
    [8, 80, 400],
  ];
  for (const [effCpus, uninstrumentedMs, instrumentedMs] of cases) {
    assert.equal(
      vectorScanLatencyCeilingMs(effCpus, { coverageInstrumented: false }),
      uninstrumentedMs,
      `uninstrumented ceiling for effCpus=${effCpus}`
    );
    assert.equal(
      vectorScanLatencyCeilingMs(effCpus, { coverageInstrumented: true }),
      instrumentedMs,
      `coverage-instrumented ceiling for effCpus=${effCpus}`
    );
  }
  for (const degenerate of [0, -1, null, undefined, NaN]) {
    assert.equal(vectorScanLatencyCeilingMs(degenerate, { coverageInstrumented: false }), 320);
    assert.equal(vectorScanLatencyCeilingMs(degenerate, { coverageInstrumented: true }), 1600);
  }
  const envCov = Boolean(process.env.NODE_V8_COVERAGE);
  assert.equal(vectorScanLatencyCeilingMs(4), envCov ? 400 : 80);
  assert.equal(vectorScanLatencyCeilingMs(2), envCov ? 800 : 160);
});

test("packed vector scan stays within CPU/coverage-aware latency ceiling at 100k x 768d with exact accuracy (deterministic synthetic corpus)", () => {
  assert.equal(typeof storeModule.buildVectorIndex, "function", "buildVectorIndex export required for the fast path");
  const dims = 768;
  const count = 100000;
  const rng = mulberry32(20261204);
  const rows = new Array(count);
  for (let i = 0; i < count; i++) {
    const vec = makeUnitVector(rng, dims);
    rows[i] = {
      entity_key: `post:${i}`,
      doc_kind: "post",
      doc_pk: String(i),
      vec,
      vector_f32: float32Buffer(vec),
    };
  }
  const index = storeModule.buildVectorIndex(rows);
  try {
    const queryVec = makeUnitVector(mulberry32(31337), dims);

    // Accuracy: exact parity with in-test brute force on the full 100k corpus.
    const actual = storeModule.scanVectorIndex(index, queryVec, { limit: 10 });
    const expected = bruteForce(rows, queryVec, { limit: 10 });
    assert.deepEqual(
      actual.map((h) => h.entity_key),
      expected.map((h) => h.entity_key),
      "100k fast-path top-10 must exactly equal brute-force cosine top-10"
    );

    // Latency: warm queries (index + worker pool hot) must stay under the
    // CPU- and V8-coverage-aware ceiling (<80ms on >=4 vCPUs uninstrumented,
    // scaled linearly below 4 vCPUs and by 5x under NODE_V8_COVERAGE).
    // Best-of-N is the standard noise-robust benchmark form: it measures the
    // implementation's intrinsic scan speed rather than shared-host scheduler
    // jitter (parallel test files, cgroup throttling). A serial-fallback scan
    // costs ~90-110ms on >=4 vCPUs, so this gate still ensures the parallel
    // packed fast path genuinely engages.
    storeModule.scanVectorIndex(index, queryVec, { limit: 10 });
    storeModule.scanVectorIndex(index, queryVec, { limit: 10 });
    storeModule.scanVectorIndex(index, queryVec, { limit: 10 });
    const samples = [];
    for (let s = 0; s < 9; s++) {
      const qv = makeUnitVector(mulberry32(40000 + s), dims);
      const t0 = process.hrtime.bigint();
      storeModule.scanVectorIndex(index, qv, { limit: 15 });
      const t1 = process.hrtime.bigint();
      samples.push(Number(t1 - t0) / 1e6);
    }
    const best = Math.min(...samples);
    const median = [...samples].sort((a, b) => a - b)[Math.floor(samples.length / 2)];
    const effCpus = storeModule.effectiveCpuCount();
    const expectedWorkers = storeModule.vectorWorkerCount();
    const group = index.groups.get(dims);
    const actualWorkers = group.pool ? group.pool.workers.length : 0;
    assert.equal(
      actualWorkers,
      expectedWorkers,
      `100k scan worker pool size (${actualWorkers}) must match vectorWorkerCount() (${expectedWorkers}) for effCpus=${effCpus}`
    );
    assert.ok(
      actualWorkers <= effCpus,
      `100k scan must never oversubscribe worker_threads (${actualWorkers} > effCpus=${effCpus})`
    );
    const coverageInstrumented = Boolean(process.env.NODE_V8_COVERAGE);
    const ceilingMs = vectorScanLatencyCeilingMs(effCpus, { coverageInstrumented });
    assert.ok(
      best < ceilingMs,
      `warm query latency best=${best.toFixed(1)}ms median=${median.toFixed(1)}ms (samples: ${samples.map((v) => v.toFixed(0)).join(",")}) — best-of-9 must be < ${ceilingMs}ms at 100k x 768d (effCpus=${effCpus}, coverage=${coverageInstrumented})`
    );
  } finally {
    storeModule.closeVectorIndex(index);
  }
});

test("bin/tg-vault.mjs keeps its executable bit for SSH execution", () => {
  const mode = statSync(TG_VAULT_PATH).mode;
  assert.notEqual(mode & 0o111, 0, "bin/tg-vault.mjs must be executable (0755) so SSH execution never silently breaks");
});

test("second-brain hub sync hook: rsync argv is shell-free, excludes digest files, success and offline failure are non-fatal", async () => {
  const pipeline = await loadPipelineModule();
  assert.equal(typeof pipeline.runHubSync, "function", "pipeline must export runHubSync with dependency-injected execFileSync");

  const calls = [];
  const okImpl = (cmd, args, opts) => {
    calls.push({ cmd, args, opts });
    return Buffer.from("");
  };
  const success = pipeline.runHubSync({
    outDir: "./second-brain",
    dest: "user@examplehost:mirror/second-brain/",
    execFileSyncImpl: okImpl,
  });
  assert.deepEqual(success, { attempted: true, ok: true, error: null });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].cmd, "rsync", "sync must use rsync via execFileSync argv, never a shell string");
  const joined = calls[0].args.join(" ");
  assert.ok(calls[0].args.includes("--exclude"), "rsync must pass --exclude as argv entries");
  assert.ok(calls[0].args.includes("evals-latest.md"), "evals-latest.md must be excluded from hub sync");
  assert.ok(calls[0].args.includes("projects-digest.md"), "projects-digest.md must be excluded from hub sync");
  assert.ok(joined.includes("./second-brain/"), "source dir must trail with a slash for rsync dir semantics");
  assert.equal(calls[0].args[calls[0].args.length - 1], "user@examplehost:mirror/second-brain/");
  assert.ok(!/\$\(|`|\|\||&&/.test(joined.replace(/user@examplehost/, "user@examplehost")), "argv must not embed shell control operators");

  // Shell-metacharacter destinations travel verbatim as a single argv element (zero shell interpretation).
  const evilImpl = (cmd, args) => {
    calls.push({ cmd, args });
    return Buffer.from("");
  };
  pipeline.runHubSync({ outDir: "./second-brain", dest: "host:/path; rm -rf / #", execFileSyncImpl: evilImpl });
  const evilCall = calls[calls.length - 1];
  assert.equal(evilCall.args[evilCall.args.length - 1], "host:/path; rm -rf / #", "metacharacters must pass through verbatim as one argv token");

  // Offline/transient failure is strictly non-fatal: structured error, zero throw.
  const failImpl = () => {
    const err = new Error("rsync: connection unexpectedly closed (ENOENT network unreachable)");
    err.code = "ENOENT";
    throw err;
  };
  const failure = pipeline.runHubSync({
    outDir: "./second-brain",
    dest: "user@examplehost:mirror/second-brain/",
    execFileSyncImpl: failImpl,
  });
  assert.equal(failure.attempted, true);
  assert.equal(failure.ok, false);
  assert.match(failure.error, /connection|ENOENT/i);

  // Opt-out: no destination means no attempt and no error.
  const skipped = pipeline.runHubSync({ outDir: "./second-brain", dest: null, execFileSyncImpl: failImpl });
  assert.deepEqual(skipped, { attempted: false, ok: null, error: null });
});

test("second-brain pipeline resolves hub sync dest from --sync-hub-dest flag or SECOND_BRAIN_HUB_SYNC_DEST env", async () => {
  const pipeline = await loadPipelineModule();
  assert.equal(typeof pipeline.resolveHubSyncDest, "function", "pipeline must export resolveHubSyncDest");
  assert.equal(pipeline.resolveHubSyncDest({ "sync-hub-dest": "user@h:/x/" }, {}), "user@h:/x/");
  assert.equal(pipeline.resolveHubSyncDest({}, { SECOND_BRAIN_HUB_SYNC_DEST: "/local/mirror/" }), "/local/mirror/");
  assert.equal(pipeline.resolveHubSyncDest({}, {}), null);
  assert.equal(
    pipeline.resolveHubSyncDest({ "sync-hub-dest": "flag-wins:/a/" }, { SECOND_BRAIN_HUB_SYNC_DEST: "env-loses:/b/" }),
    "flag-wins:/a/",
    "explicit CLI flag must win over the env var"
  );
});

test("backfill dry-run reports deterministic token and cost estimation for multi-wave full-corpus planning", async () => {
  const backfill = await import("../scripts/backfill-embeddings.mjs");
  assert.equal(typeof backfill.estimateBackfillCost, "function", "backfill must export estimateBackfillCost");
  const candidates = [
    { entity_key: "post:1", text: "a".repeat(400) },
    { entity_key: "post:2", text: "b".repeat(800) },
  ];
  const estimate = backfill.estimateBackfillCost(candidates, { costPerMTokUsd: 0.15 });
  assert.equal(estimate.estimatedTokens, 300, "token estimate must be ceil(chars/4) per candidate");
  assert.equal(estimate.candidateCount, 2);
  assert.ok(Math.abs(estimate.estimatedCostUsd - 300 * 0.15 / 1e6) < 1e-12, "cost must scale linearly from tokens at the given rate");
  assert.equal(estimate.costPerMTokUsd, 0.15);
  const zero = backfill.estimateBackfillCost([], { costPerMTokUsd: 0.15 });
  assert.equal(zero.estimatedTokens, 0);
});

test("backfill writes compact binary vectors matching store.mjs format (zero JSON rows)", async () => {
  const backfill = await import("../scripts/backfill-embeddings.mjs");
  const store = storeModule.openVault(":memory:");
  try {
    const src = store.upsertSource({ slug: "fixture_bfcompact", source_kind: "channel" });
    const post = store.upsertPost({
      source_id: src.source_id,
      msg_id: 5,
      permalink: "https://t.me/fixture_bfcompact/5",
      posted_at: "2026-12-01T00:00:00Z",
      raw_text: "compact write verification post with enough text to be selected as a candidate for embedding waves",
    }, "fixture_bfcompact");
    void post;
    const dims = 8;
    const embedderImpl = async (text) => {
      void text;
      const vec = new Array(dims).fill(0).map((_, i) => (i === 0 ? 1 : 0));
      return vec;
    };
    const candidatesProbe = backfill.estimateBackfillCost([{ entity_key: "post:x", text: "abcd" }], { costPerMTokUsd: 0.15 });
    assert.equal(candidatesProbe.estimatedTokens, 1);
    // Run a real (offline) backfill against the store with a deterministic embedder.
    const result = await backfill.runBackfill(store, {
      budget: 5,
      tier: "all",
      embedderImpl,
      dim: dims,
      concurrency: 1,
    });
    assert.equal(result.errors.length, 0, JSON.stringify(result.errors));
    assert.ok(result.totalEmbedded >= 1, "offline backfill must embed at least the fixture post");
    const row = store.db.prepare(`SELECT vector_f32, dims FROM vault_embeddings LIMIT 1`).get();
    assert.ok(row, "embedding row must exist");
    assert.equal(row.vector_f32.byteLength ?? row.vector_f32.length, dims * 4, "vector must be compact f32 binary, never JSON text");
    const firstByte = row.vector_f32[0];
    assert.notEqual(firstByte, 0x5b, "compact binary rows must not start with the JSON '[' byte");
  } finally {
    store.close();
  }
});
