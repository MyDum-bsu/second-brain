import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";

test("inline ESM clients receive a complete scan of every row with exactly the eligible winner", () => {
  const code = `
    import { buildVectorIndex, scanVectorIndex, closeVectorIndex, vectorWorkerCount } from "./src/vault/store.mjs";
    import { READY } from "./src/vault/vector-kernel.mjs";
    const vector = new Float32Array(512);
    vector[0] = 1;
    const rows = Array.from({length: 8000}, (_, k) => ({ vector, doc_kind: "post", entity_key: "key:" + k }));
    const index = buildVectorIndex(rows);
    try {
      const run = () => scanVectorIndex(index, vector, { limit: 1, allowKey: k => k === "key:1500" })[0].entity_key;
      const cold = run();
      const pool = index.groups.get(512).pool;
      if (pool) {
        const deadline = performance.now() + 10000;
        while (true) {
          const ready = Atomics.load(pool.ctrlI, READY);
          if (ready === pool.workerCount) break;
          if (Atomics.wait(pool.ctrlI, READY, ready, Math.max(0, deadline - performance.now())) === "timed-out") throw Error("WORKERS_NOT_READY");
        }
      }
      const winner = run();
      console.log(JSON.stringify({ cold, winner, finished: pool?.ctrlI[1] ?? 0, workers: vectorWorkerCount() }));
    } finally { closeVectorIndex(index); }
  `;
  const result = spawnSync(process.execPath, ["--input-type=module", "--eval", code], { encoding: "utf8", timeout: 15000 });
  assert.equal(result.status, 0, result.stderr);
  const { cold, winner, finished, workers } = JSON.parse(result.stdout);
  assert.equal(cold, "key:1500");
  assert.equal(winner, "key:1500");
  assert.equal(finished, workers ? 8000 : 0);
});

test("a ready worker can drain disjoint scan ranges while other pool members are still starting", async t => {
  const { Worker } = await import("node:worker_threads");
  const rows = 4099, dims = 4;
  const ctrlBuf = new SharedArrayBuffer(4 * 17);
  const packedBuf = new SharedArrayBuffer(4 * rows * dims);
  const queryBuf = new SharedArrayBuffer(4 * dims);
  const scoreBuf = new SharedArrayBuffer(4 * rows);
  const control = new Int32Array(ctrlBuf), scores = new Float32Array(scoreBuf);
  new Float32Array(packedBuf).fill(1);
  new Float32Array(queryBuf).fill(0.5);
  scores.fill(-1);
  control.set([1, 0, dims, rows, 2, 0, 25, 100, 2301, rows]);
  const worker = new Worker(new URL("../src/vault/vector-worker.mjs", import.meta.url), {
    workerData: { ctrlBuf, packedBuf, queryBuf, scoreBuf, workerIndex: 0, workerCount: 4 },
  });
  t.after(async () => { await worker.terminate(); });
  const deadline = performance.now() + 10_000;
  for (;;) {
    const n = Atomics.load(control, 1);
    if (n === rows) break;
    assert.ok(n < rows && performance.now() < deadline);
    await Atomics.waitAsync(control, 1, n, Math.max(0, deadline - performance.now())).value;
  }
  assert.equal(Atomics.load(control, 1), rows);
  for (let row = 0; row < rows; row++) {
    const allowed = (row >= 25 && row < 100) || row >= 2301;
    assert.equal(scores[row], allowed ? 2 : -1, "unexpected score at row " + row);
  }
});

test("the built-in SIMD kernel agrees bit for bit with four-way scalar accumulation on 192 and 768 dimensions", async () => {
  const { scanSegmentSerial } = await import("../src/vault/vector-kernel.mjs");
  const { matrixKernel, bindDot } = await import("../src/vault/vector-simd.mjs");
  assert.equal(matrixKernel(13, 10000), null);
  assert.equal(matrixKernel(768, 2 ** 25), null);
  let state = 15019;
  const value = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 31 - 1);
  for (const dims of [192, 768]) {
    const count = 197, config = matrixKernel(dims, count);
    const packed = new Float32Array(config.memory.buffer, 0, dims * count);
    for (let i = 0; i < packed.length; i++) packed[i] = value();
    const dot = bindDot(structuredClone(config));
    for (let round = 0; round < 3; round++) {
      const query = Float32Array.from({ length: dims }, value);
      new Float64Array(config.memory.buffer, config.offset, dims).set(query);
      const expected = new Float32Array(count);
      scanSegmentSerial(packed, dims, 0, count, query, expected);
      const actual = Float32Array.from({ length: count }, (_, i) => dot(i));
      assert.deepEqual(new Uint32Array(actual.buffer), new Uint32Array(expected.buffer));
    }
  }
});

test("large eligible packed matrices share the same vector bytes with real worker scans", async t => {
  const { buildVectorIndex, scanVectorIndex, closeVectorIndex } = await import("../src/vault/store.mjs");
  const vec = new Float32Array(192);
  vec[0] = 1;
  const rows = Array.from({ length: 21000 }, (_, i) => ({ entity_key: "row" + i, vector: vec, doc_kind: "item" }));
  const index = buildVectorIndex(rows);
  t.after(() => closeVectorIndex(index));
  const group = index.groups.get(192);
  assert.ok(group.kernel?.memory.buffer === group.packed.buffer);
  assert.equal(group.packed.length, rows.length * vec.length);
  for (const round of [0, 1, 0]) {
    const query = new Float32Array(192);
    query[round] = 1;
    const [hit] = scanVectorIndex(index, query, { limit: 1, minCosine: 0.5, allowKey: id => id === "row19999" });
    assert.equal(hit?.entity_key, round ? undefined : "row19999");
  }
});

test("scans never dispatch to a partly initialized worker pool", async () => {
  const { buildVectorIndex, scanVectorIndex } = await import("../src/vault/store.mjs");
  const { READY } = await import("../src/vault/vector-kernel.mjs");
  const v = new Float32Array(512);
  v[0] = 1;
  const index = buildVectorIndex(Array(8000).fill({ vector: v, doc_kind: "post", entity_key: "test" }));
  const group = index.groups.get(512);
  const ctrlI = new Int32Array(new SharedArrayBuffer(4 * 17));
  group.pool = { ctrlI, queryBuf: new SharedArrayBuffer(512 * 4), workers: [], workerCount: 2 };
  ctrlI[READY] = 1;
  const [hit] = scanVectorIndex(index, v, { limit: 1 });
  assert.equal(hit.entity_key, "test");
  assert.equal(ctrlI[0], 0);
  assert.ok(group.pool);
});

test("a delayed idle worker cannot block completed ranges or overwrite a later generation", async t => {
  const { buildVectorIndex, scanVectorIndex, closeVectorIndex } = await import("../src/vault/store.mjs");
  const { READY } = await import("../src/vault/vector-kernel.mjs");
  const { Worker } = await import("node:worker_threads");
  const dims = 512;
  const left = new Float32Array(dims), right = new Float32Array(dims);
  left[0] = right[1] = 1;
  const rows = Array.from({ length: 8193 }, (_, i) =>
    ({ entity_key: "row" + i, doc_kind: i % 2 ? "odd" : "even", vector: i % 2 ? left : right }));
  const index = buildVectorIndex(rows);
  t.after(() => closeVectorIndex(index));
  const group = index.groups.get(dims);
  const ctrlBuf = new SharedArrayBuffer(4 * (READY + 1));
  const ctrlI = new Int32Array(ctrlBuf);
  ctrlI[3] = ctrlI[5] = rows.length;
  const queryBuf = new SharedArrayBuffer(4 * dims), scoreBuf = new SharedArrayBuffer(4 * rows.length);
  const worker = new Worker(new URL("../src/vault/vector-worker.mjs", import.meta.url), {
    workerData: { ctrlBuf, packedBuf: group.packedBuf, queryBuf, scoreBuf, kernel: group.kernel },
  });
  const pool = { ctrlBuf, ctrlI, queryBuf, scoreBuf, workerCount: 2, workers: [worker] };
  group.pool = pool;
  if (!Atomics.load(ctrlI, READY)) await Atomics.waitAsync(ctrlI, READY, 0, 10_000).value;
  assert.equal(Atomics.load(ctrlI, READY), 1);
  // Simulate a ready second worker that the scheduler never runs.
  Atomics.add(ctrlI, READY, 1);
  let callbacks = 0;
  assert.throws(() => scanVectorIndex(index, left, { duringScan() {
    callbacks++;
    assert.throws(() => scanVectorIndex(index, right), /SCAN_IN_PROGRESS/);
    throw Error("LEXICAL_FAILED");
  } }), /LEXICAL_FAILED/);
  assert.equal(callbacks, 1);
  assert.equal(Atomics.load(ctrlI, 1), rows.length, "failed lexical queries still drain their vector scan");
  for (let i = 0; i < 50; i++) {
    const query = i % 2 ? left : right;
    const kind = i % 2 ? "odd" : "even";
    const winners = scanVectorIndex(index, query, { docKinds: i % 3 ? [kind] : null, limit: 10 });
    assert.equal(winners.length, 10);
    assert.ok(winners.every(hit => hit.cosine === 1 && hit.doc_kind === kind));
    assert.ok(group.pool === pool, "completed ranges must not time out waiting for an idle worker");
  }
});
