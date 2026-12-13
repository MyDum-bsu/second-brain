import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { openVault } from '../src/vault/store.mjs';

const entry = new URL('../evals/run-eval-v3.mjs', import.meta.url);
const runner = existsSync(entry) ? await import(entry) : {};
const arms = ['e3', 'vertex', 'hydrogen-none', 'hydrogen-low', 'neon-listwise', 'cascade'];
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const vector = Array(768).fill(0.25);
const load = (path) => JSON.parse(readFileSync(path));

function record(i, split) {
  return { id: `q${i}`, split, query: `Find proof ${i}`, bucket: 'shad_video_lectures',
    expected_card_ids: [`proof${i}`], expected_post_pks: [], expected_sources: ['fixture_lecture'], expect_abstain: false };
}

function fixture(t, split = 'dev', count = 1) {
  const dir = mkdtempSync(join(tmpdir(), 'v3-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const stateDir = join(dir, 'state'), path = join(dir, `golden-v3-${split}.jsonl`);
  const rows = Array.from({ length: count }, (_, i) => record(i, split));
  writeFileSync(path, rows.map(JSON.stringify).join('\n') + '\n');
  const calls = { opened: 0, closed: 0, snapshots: 0, embeds: [], pools: [], ranks: [], log: [] };
  let clock = 0;
  const telemetry = { card_id: 'unused', use_count: 0, last_used_at: null };
  const db = { prepare(sql) {
    assert.match(sql, /SELECT card_id, use_count, last_used_at FROM insight_cards/i);
    return { all() { calls.snapshots++; return [{ ...telemetry }]; } };
  } };
  const store = { db, close() { calls.closed++; }, hybridSearch(query, vec, opts) {
    calls.pools.push(opts.limit);
    assert.deepEqual(vec, vector);
    clock += 3;
    const correct = `proof${query.split(' ').at(-1)}`;
    return Array.from({ length: 6 }, (_, i) => ({ entity_key: `card:${i === 5 ? correct : i}`,
      doc_kind: 'card', source_slug: 'fixture_lecture', score: 6 - i, cosine: 0.75 }));
  } };
  async function rank(query, hits, params) {
    clock += 7;
    calls.ranks.push({ query, params });
    return { hits: [...hits].reverse().slice(0, 5), costUsd: 0.001 };
  }
  const opts = { stateDir, [`${split}Path`]: path, dbPath: join(dir, 'vault.sqlite'),
    expectedSha256: hash(readFileSync(path)), arm: 'vertex', arms,
    now: () => clock, log: (msg) => calls.log.push(msg),
    openVault(p, options) { assert.equal(p, opts.dbPath); assert.deepEqual(options, { readOnly: true }); calls.opened++; return store; },
    embedFetchImpl: async (url, init) => {
      assert.match(url, /gemini-embedding-2:embedContent/);
      const body = JSON.parse(init.body);
      assert.equal(body.outputDimensionality, 768);
      calls.embeds.push(body.content.parts[0].text);
      clock += 2;
      return Response.json({ embedding: { values: vector } });
    }, apiKey: 'offline', rerankers: { vertex: rank, gemini: rank } };
  return { opts, rows, path, calls, store, telemetry, rank };
}

function api(name) {
  assert.equal(typeof runner[name], 'function', `Runner must implement ${name}`);
  return runner[name];
}
const dev = (opts) => api('runEvalV3DevBenchmark')(opts);
const held = (opts) => api('runEvalV3Heldout')(opts);

const cascadeArms = ['cascade-v3-none', 'cascade-v3-low'];
test('the frozen registry preserves the six original arms and adds two compact cascade arms', () => {
  assert.deepEqual(Object.keys(runner.ARM_REGISTRY || {}), [...arms, ...cascadeArms]);
  for (const arm of cascadeArms) {
    assert.ok(Object.isFrozen(runner.ARM_REGISTRY[arm]));
    assert.deepEqual(runner.ARM_REGISTRY[arm], { cascadeV3: true, stage1Top: 10, maxSnippetChars: 480,
      vertexAbstainFloor: 0.04, vertexFastPathFloor: 0.50, vertexFastPathMargin: 0.15, hydrogenAbstainCeiling: 0.08,
      thinkingLevel: arm.split('-').at(-1), allowAbstain: true, model: 'gemini-4-hydrogen' });
  }
  assert.ok(Object.isFrozen(runner.ARM_REGISTRY));
  for (const arm of arms) assert.ok(Object.isFrozen(runner.ARM_REGISTRY[arm]));
  assert.equal(runner.DEFAULT_V3_MAX_P95_MS, 3500);
  assert.equal(runner.DEFAULT_V3_BUDGET_CAP_USD, 2.5);
});

test('invalid arm, params, split or schema cannot open the vault', async (t) => {
  const { opts, calls, rows, path } = fixture(t);
  for (const invalid of ['constructor', '__proto__', 'bge', '', 'vertex,']) {
    await assert.rejects(() => dev({ ...opts, arms: invalid }), /INVALID.*ARM/);
  }
  for (const params of [{ model: 'other' }, { allowAbstain: true }, { candidateLimit: 0 }, null, []]) {
    await assert.rejects(() => held({ ...opts, heldoutPath: path, params }), /INVALID.*PARAM/);
  }
  await assert.rejects(() => held({ ...opts, heldoutPath: path, arm: 'constructor' }), /INVALID.*ARM/);
  for (const [text, reason] of [['', /EMPTY/], [JSON.stringify({ ...rows[0], split: 'heldout' }), /SPLIT/],
    [JSON.stringify({ ...rows[0], expected_card_ids: [] }), /missing_exact_targets/]]) {
    writeFileSync(path, text);
    await assert.rejects(() => dev(opts), reason);
  }
  assert.equal(calls.opened, 0);
});

test('heldout authenticates exact bytes before parsing, opening or spending', async (t) => {
  const { opts, path, calls } = fixture(t, 'heldout');
  writeFileSync(path, 'invalid JSON');
  await assert.rejects(() => held(opts), /HELDOUT_SHA256_MISMATCH/);
  assert.equal(calls.opened, 0);
  assert.equal(existsSync(opts.stateDir), false);
});

test('CLI benchmarks all configured backends against strict E3 and prints paired tables', async (t) => {
  const { opts, calls, path } = fixture(t);
  const report = await api('main')(['dev-benchmark', '--dev', path, '--arms', arms.join(','),
    '--state-dir', opts.stateDir, '--budget-cap', '1'], opts);
  assert.equal(report.summaries.e3.strict_recall_at_5, 0);
  assert.deepEqual(calls.embeds, ['Find proof 0']);
  assert.ok(calls.pools.includes(15), 'E3 uses the actual top-five control pool');
  assert.deepEqual(calls.ranks.map(({ params }) => [params.model, params.thinkingLevel, params.allowAbstain]), [
    ['semantic-ranker-default-004', undefined, undefined], ['gemini-4-hydrogen', 'none', false],
    ['gemini-4-hydrogen', 'low', false], ['gemini-4-neon', 'low', false], ['semantic-ranker-default-004', undefined, undefined],
  ]);
  for (const arm of arms.slice(1)) {
    assert.equal(report.summaries[arm].strict_recall_at_5, 1);
    assert.equal(report.comparisons[arm].metrics.overall_pass_rate.delta, 1);
    assert.ok(calls.log.join('\n').includes(`| Metric | N | e3 | ${arm} |`));
  }
  assert.equal(calls.closed, 1);
  assert.equal(report.budget.hardCapUsd, 1);
  assert.equal(report.budget.openaiUsd, 0);
});

test('interrupted run resumes individual completed queries without new paid calls', async (t) => {
  const { opts, calls, rank } = fixture(t, 'dev', 2);
  opts.arms = ['vertex'];
  opts.rerankers.vertex = async (...args) => {
    if (args[0].endsWith('1')) throw new Error('interrupt');
    return rank(...args);
  };
  await assert.rejects(() => dev(opts), /interrupt/);
  opts.rerankers.vertex = rank;
  const first = await dev(opts), second = await dev(opts);
  assert.equal(first.summaries.vertex.total, 2);
  assert.deepEqual(first.summaries, second.summaries);
  assert.deepEqual(calls.ranks.map(r => r.query), ['Find proof 0', 'Find proof 1']);
  assert.deepEqual(calls.embeds, ['Find proof 0', 'Find proof 1']);
  assert.equal(calls.closed, 3);
});

test('budget rejects invalid caps and checks each embedding and model before dispatch', async (t) => {
  const { opts, calls } = fixture(t);
  for (const budgetCapUsd of [NaN, -1, Infinity, null, '']) {
    await assert.rejects(() => dev({ ...opts, budgetCapUsd }), /INVALID.*BUDGET/);
  }
  await assert.rejects(() => dev({ ...opts, budgetCapUsd: 0 }), /budget_cap_exceeded/i);
  assert.equal(calls.embeds.length, 0);
  for (const arm of arms.slice(1)) {
    await assert.rejects(() => dev({ ...opts, arms: [arm], budgetCapUsd: 0.0009 }), /budget_cap_exceeded/i);
  }
  assert.equal(calls.embeds.length, 1);
  assert.equal(calls.ranks.length, 0);
});

test('an inconclusive paid request is still charged when resuming', async (t) => {
  const { opts, rank, calls } = fixture(t);
  opts.arms = ['vertex']; opts.budgetCapUsd = 0.0015;
  opts.rerankers.vertex = () => { throw new Error('disconnect'); };
  await assert.rejects(() => dev(opts), /disconnect/);
  opts.rerankers.vertex = rank;
  await assert.rejects(() => dev(opts), /budget_cap_exceeded/i);
  assert.equal(calls.ranks.length, 0);
});

for (const failed of [false, true]) test(`telemetry is verified even on error: ${failed}`, async (t) => {
  const { opts, calls, telemetry, rank } = fixture(t, 'heldout');
  opts.rerankers.vertex = (...args) => {
    telemetry.last_used_at = 'changed';
    if (failed) throw new Error('provider failure');
    return rank(...args);
  };
  await assert.rejects(() => held(opts), /TELEMETRY_DRIFT/);
  assert.ok(calls.snapshots >= 2);
  assert.equal(calls.closed, 1);
  assert.equal(existsSync(join(opts.stateDir, 'eval-v3-heldout-report.json')), false);
  opts.rerankers.vertex = rank;
  const resumed = await held(opts);
  assert.equal(resumed.verdict, 'PROMOTED');
  assert.equal(calls.ranks.length, failed ? 1 : 2, 'outputs from a drifting session must not be reused');
});

for (const [quality, limit, verdict] of [[true, 12, 'PROMOTED'], [true, 11, 'REJECTED'], [false, 3500, 'REJECTED']]) {
  test(`heldout quality=${quality}, p95 limit=${limit}: ${verdict}`, async (t) => {
    const { opts, calls, path, rank } = fixture(t, 'heldout');
    opts.maxP95Ms = limit;
    opts.rerankers.vertex = async (...args) => ({ ...await rank(...args), hits: quality ? [args[1].at(-1)] : [] });
    const argv = ['eval-heldout', '--heldout', path, '--expected-sha256', opts.expectedSha256, '--arm', 'vertex', '--params', '{"candidateLimit":8}'];
    const report = await api('main')(argv, opts);
    assert.equal(report.verdict, verdict);
    assert.equal(report.heldout_sha256, opts.expectedSha256);
    assert.equal(report.summaries.vertex.p95_ms, 12);
    const artifact = join(opts.stateDir, 'eval-v3-heldout-report.json');
    assert.deepEqual(load(artifact), report);
    assert.equal(statSync(artifact).mode & 0o777, 0o600);
    assert.equal(calls.ranks[0].params.candidateLimit, 8);
    await api('main')(argv, opts);
    assert.equal(calls.ranks.length, 1);
    await assert.rejects(() => held({ ...opts, arm: 'neon-listwise' }), /HELDOUT.*LOCK/);
  });
}

test('a regressing bucket vetoes a net quality gain', async (t) => {
  const { opts, rows, path, rank, store } = fixture(t, 'heldout', 3);
  rows[0].bucket = 'shad_open_code_repos';
  writeFileSync(path, rows.map(JSON.stringify).join('\n'));
  opts.expectedSha256 = hash(readFileSync(path));
  const search = store.hybridSearch;
  store.hybridSearch = (q, ...rest) => q.endsWith('0') ? search(q, ...rest).reverse().slice(0, 1) : search(q, ...rest);
  opts.rerankers.vertex = async (...args) => args[0].endsWith('0') ? { hits: [], costUsd: 0.001 } : rank(...args);
  const report = await held(opts);
  assert.equal(report.comparisons.vertex.slice_gate.passed, false);
  assert.ok(report.comparisons.vertex.metrics.overall_pass_rate.delta > 0);
  assert.equal(report.verdict, 'REJECTED');
});

test('arm-specific parameter bounds and types fail closed', async (t) => {
  const { opts, calls } = fixture(t, 'heldout');
  for (const [arm, params] of [
    ['vertex', '{'], ['vertex', { candidateLimit: 101 }], ['vertex', { blendAlpha: -0.1 }],
    ['vertex', { minVertexScore: 1.01 }], ['vertex', { maxChars: 1.1 }], ['vertex', { maxChars: -1 }],
    ['vertex', { marginThreshold: 0 }], ['vertex', { maxSnippetChars: 50 }],
    ['hydrogen-low', { minVertexScore: 0 }], ['cascade', { lowCosineThreshold: '1' }],
  ]) await assert.rejects(() => held({ ...opts, arm, params }), /INVALID_V3_PARAM/);
  await assert.rejects(() => held({ ...opts, arm: 'e3' }), /INVALID.*ARM/);
  for (const arms of [null, []]) await assert.rejects(() => dev({ ...opts, arms }), /INVALID_V3_ARM/);
  assert.equal(calls.opened, 0);
  const params = { blendAlpha: 0, maxChars: 0, minVertexScore: 1, candidateLimit: 100, marginThreshold: 1 };
  await held({ ...opts, arm: 'cascade', params });
  for (const [k, v] of Object.entries(params)) assert.equal(calls.ranks[0].params[k], v);
});

test('dev CLI sweeps both compact arms without reusing outputs from different thresholds', async t => {
  const { opts, path } = fixture(t);
  const calls = [];
  opts.rerankers.cascadeV3 = (_q, hits, config) => { calls.push(config); return { hits, costUsd: 0.001 }; };
  for (const floor of [null, 0, 1]) {
    const params = { vertexAbstainFloor: floor, vertexFastPathFloor: null, vertexFastPathMargin: 0,
      hydrogenAbstainCeiling: null, maxSnippetChars: 512 };
    await api('main')(['dev-benchmark', '--dev', path, '--arms', cascadeArms.join(','), '--params', JSON.stringify(params)], opts);
    assert.deepEqual(calls.map(c => c.thinkingLevel), ['none', 'low']);
    for (const config of calls) for (const [k, v] of Object.entries(params)) assert.equal(config[k], v);
    calls.length = 0;
  }
});

test('compact cascade rejects invalid calibration before opening the vault and locks valid heldout params', async t => {
  const { opts, calls, rank } = fixture(t, 'heldout');
  const arm = 'cascade-v3-low';
  for (const [key, value] of [['vertexAbstainFloor', -0.01], ['vertexFastPathFloor', 1.01],
    ['vertexFastPathMargin', null], ['hydrogenAbstainCeiling', '0.08'], ['vertexAbstainFloor', Infinity],
    ['maxSnippetChars', 0], ['maxSnippetChars', 1.1], ['maxSnippetChars', null]]) {
    await assert.rejects(held({ ...opts, arm, params: { [key]: value } }), new RegExp(`INVALID_V3_PARAM:${key}`));
  }
  await assert.rejects(held({ ...opts, arm: 'hydrogen-low', params: { vertexAbstainFloor: null } }), /INVALID_V3_PARAM/);
  assert.equal(calls.opened, 0);
  opts.rerankers.cascadeV3 = rank;
  const params = { vertexAbstainFloor: null, vertexFastPathFloor: 0.83, vertexFastPathMargin: 1, hydrogenAbstainCeiling: 0 };
  await held({ ...opts, arm, params });
  for (const [k, v] of Object.entries(params)) assert.equal(calls.ranks[0].params[k], v);
  await assert.rejects(held({ ...opts, arm, params: { ...params, vertexFastPathMargin: 0 } }), /HELDOUT_CANDIDATE_LOCKED/);
});

test('zero budget rejects an uncached embedding; the exact reservation boundary succeeds', async (t) => {
  const { opts, calls } = fixture(t);
  opts.arms = ['e3'];
  const accounted = (await dev(opts)).budget.accountedUsd;
  rmSync(opts.stateDir, { recursive: true });
  await assert.rejects(() => dev({ ...opts, budgetCapUsd: accounted - 1e-9 }), /budget_cap_exceeded/);
  const res = await dev({ ...opts, budgetCapUsd: accounted });
  assert.equal(res.budget.accountedUsd, accounted);
  assert.equal(calls.embeds.length, 2);
  await assert.rejects(() => dev({ ...opts, budgetCapUsd: 0 }), /budget_cap_exceeded/);
});

test('real listwise adapter settles priced usage and missing usage retains its reservation', async (t) => {
  const { opts, calls } = fixture(t, 'dev', 2);
  opts.arms = ['neon-listwise']; delete opts.rerankers.gemini;
  await dev({ ...opts, arms: ['e3'] });
  const ledger = join(opts.stateDir, 'eval-v3-budget.json');
  const before = load(ledger);
  let bound, first, attempts = 0;
  opts.geminiFetchImpl = async (url, init) => {
    attempts++;
    const body = JSON.parse(init.body);
    assert.equal(body.generationConfig.thinkingConfig.thinkingLevel, 'low');
    assert.match(url, /gemini-4-neon:generateContent/);
    const text = JSON.stringify({ relevant: false, ranked_indices: [5] });
    const data = { candidates: [{ content: { parts: [{ text }] } }] };
    if (attempts === 1) {
      first = load(ledger);
      data.usageMetadata = { promptTokenCount: 100, candidatesTokenCount: 12, thoughtsTokenCount: 8 };
    } else bound = load(ledger);
    return Response.json(data);
  };
  const r = await dev(opts);
  assert.equal(attempts, 2);
  assert.equal(r.summaries['neon-listwise'].strict_recall_at_5, 1);
  assert.equal(load(ledger), bound);
  assert.equal(bound - first, 600000);
  assert.ok(first > before + 600000);
  assert.equal(calls.embeds.length, 2);
});

test('malformed fresh and cached embeddings are never graded as abstentions', async (t) => {
  const { opts, calls } = fixture(t);
  const run = () => dev({ ...opts, arms: ['e3'] });
  const valid = opts.embedFetchImpl;
  opts.embedFetchImpl = async () => Response.json({ embedding: { values: [1] } });
  await assert.rejects(run, /INVALID_V3_EMBEDDING/);
  opts.embedFetchImpl = valid;
  await run();
  const dir = join(opts.stateDir, 'embeddings');
  const path = join(dir, readdirSync(dir)[0]);
  for (const values of [null, vector.map(() => '0')]) {
    writeFileSync(path, JSON.stringify({ values, latency: 0 }));
    await assert.rejects(() => dev({ ...opts, arms: ['vertex'] }), /INVALID_V3_EMBEDDING/);
  }
  assert.equal(calls.ranks.length, 0);
});

test('changed vault snapshot or dataset does not reuse stale arm scores', async (t) => {
  const { opts, rows, path, calls } = fixture(t);
  const run = () => dev({ ...opts, arms: ['vertex'] });
  await run();
  writeFileSync(opts.dbPath, 'new snapshot');
  await run();
  writeFileSync(path, JSON.stringify({ ...rows[0], expected_card_ids: ['not found'] }));
  assert.equal((await run()).summaries.vertex.overall_pass_rate, 0);
  assert.equal(calls.ranks.length, 3);
  assert.equal(calls.embeds.length, 1);
});

test('CLI fails closed on missing arm selection and unexpected flags', async (t) => {
  const { opts, path, calls } = fixture(t);
  for (const argv of [['dev-benchmark', '--dev', path], ['dev-benchmark', '--dev', path, '--arms', ''],
    ['dev-benchmark', '--arm', 'e3'], ['other-command']]) {
    await assert.rejects(() => api('main')(argv, opts), /INVALID|Unknown option/);
  }
  assert.equal(calls.opened, 0);
});

test('real CLI opens a local vault, evaluates a locked split and replays offline', (t) => {
  const { opts, path } = fixture(t, 'heldout');
  openVault(opts.dbPath).close();
  const argv = [fileURLToPath(entry), 'eval-heldout', '--arm', 'vertex', '--heldout', path,
    '--state-dir', opts.stateDir, '--expected-sha256', opts.expectedSha256, '--budget-cap', '0.01'];
  const first = `globalThis.fetch = (url) => { if (!url.includes('gemini-embedding-2:embedContent')) throw Error('unexpected provider'); return Response.json({embedding:{values:Array(768).fill(0.25)}}); };`;
  for (const mock of [first, `globalThis.fetch = () => { throw Error('cache miss'); };`]) {
    const p = spawnSync(process.execPath, ['--import', 'data:text/javascript,' + encodeURIComponent(mock), ...argv], {
      env: { PERSONAL_INTEL_DB: opts.dbPath, GEMINI_API_KEY: 'offline' }, encoding: 'utf8', timeout: 10000,
    });
    assert.equal(p.status, 0, p.stderr);
    assert.match(p.stdout, /\| Metric \| N \| e3 \| vertex \|/);
    assert.match(p.stdout, /REJECTED\s*$/);
  }
  assert.equal(load(join(opts.stateDir, 'eval-v3-heldout-report.json')).summaries.e3.total, 1);
});

test('compact cascades grade semantic abstention, meter both stages and propagate errors', async t => {
  const { opts, rows, path } = fixture(t);
  Object.assign(rows[0], { query: 'How did clipping cause reindexing?', bucket: 'semantic_hard_negatives',
    sub_bucket: 'in_vocab_false_premise', expect_abstain: true, expected_card_ids: [] });
  writeFileSync(path, JSON.stringify(rows[0]));
  const baseline = await dev({ ...opts, arms: ['e3'] });
  const seen = [];
  opts.rerankers.cascadeV3 = (_q, hits, config) => {
    assert.ok(hits.length); assert.equal(config.failOpen, false); assert.equal(config.allowAbstain, true);
    assert.equal(config.stage1Top, 10); assert.equal(config.maxSnippetChars, 480);
    seen.push(config.thinkingLevel);
    config.budgetTracker.recordCost(0.001);
    config.budgetTracker.recordUsage({ costUsd: 0.0002 });
    return { hits: [], abstainedByReranker: true, costUsd: 0.0012 };
  };
  const report = await dev({ ...opts, arms: cascadeArms });
  assert.deepEqual(seen, ['none', 'low']);
  assert.equal(report.summaries.e3.abstention_in_vocab_false_premise, 0);
  for (const arm of cascadeArms) assert.equal(report.summaries[arm].abstention_in_vocab_false_premise, 1);
  assert.ok(Math.abs(report.budget.accountedUsd - baseline.budget.accountedUsd - 0.0024) < 3e-9);
  opts.rerankers.cascadeV3 = () => { throw Error('budget failure'); };
  await assert.rejects(dev({ ...opts, arms: cascadeArms, stateDir: join(opts.stateDir, 'uncached') }), /budget failure/);
});

test('compact cascade budget settles a combined receipt but retains bounds for unknown stage costs', async t => {
  const arm = 'cascade-v3-none';
  for (const receipt of ['combined', 'vertex only', 'no usage', 'zero usage']) {
    const { opts, rank } = fixture(t);
    const before = (await dev({ ...opts, arms: ['e3'] })).budget.accountedUsd;
    let reserved;
    opts.rerankers.cascadeV3 = async (q, hits, config) => {
      reserved = load(join(opts.stateDir, 'eval-v3-budget.json')) / 1e9;
      const ranked = await rank(q, hits, config);
      if (receipt === 'combined') return { hits: ranked.hits, costUsd: 0.0012 };
      if (receipt === 'vertex only') {
        config.budgetTracker.recordCost(0.001);
        return { hits: ranked.hits, costUsd: 0.001 };
      }
      return receipt === 'no usage' ? { hits: ranked.hits } : { hits: ranked.hits, costUsd: 0 };
    };
    const report = await dev({ ...opts, arms: [arm] });
    assert.equal(report.summaries[arm].p95_ms, 12, 'include embedding, retrieval and reranking once');
    assert.ok(reserved > before + 0.0012);
    if (receipt === 'combined') assert.ok(Math.abs(report.budget.accountedUsd - before - 0.0012) < 1e-9);
    else assert.equal(report.budget.accountedUsd, reserved, receipt);
  }
});

test('a Vertex gate exit settles only the Vertex fee', async t => {
  const { opts } = fixture(t);
  const baseline = await dev({ ...opts, arms: ['e3'] });
  opts.rerankers.vertex = (_q, hits, config) => {
    config.budgetTracker.recordCost(0.001);
    return { hits, maxVertexScore: 0.02, costUsd: 0.001 };
  };
  opts.rerankers.gemini = assert.fail;
  const report = await dev({ ...opts, arms: cascadeArms });
  assert.ok(Math.abs(report.budget.accountedUsd - baseline.budget.accountedUsd - 0.002) < 1e-9);
});

test('cascade skips confident pools and never reranks empty pools', async (t) => {
  const { opts, store, calls } = fixture(t, 'dev', 2);
  const search = store.hybridSearch;
  store.hybridSearch = (q, ...rest) => q.endsWith('0') ? [{ ...search(q, ...rest)[5], cosine: 0.98 }] : [];
  const report = await dev({ ...opts, arms: ['cascade'] });
  assert.equal(report.summaries.cascade.overall_pass_rate, 0.5);
  assert.equal(calls.ranks.length, 0);
});
