import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { runHybridQuery } from '../src/intelligence/extractor.mjs';
import { ARM_REGISTRY, runEvalV3DevBenchmark } from '../evals/run-eval-v3.mjs';

const entry = new URL('../src/intelligence/query-decompose.mjs', import.meta.url);
const api = existsSync(entry) ? await import(entry) : {};
const compound = 'Which convergence guarantee holds for the deterministic algorithm versus the stochastic algorithm under noisy gradients?';
const parts = ['Deterministic convergence', 'Stochastic convergence'];
const arm = 'cascade-v3-multihop';
const post = (id, score = 1) => ({ entity_key: `post:${id}`, post_pk: id, doc_kind: 'post', cosine: 0.8, score });
const response = text => Response.json({ candidates: [{ content: { parts: [{ text }] } }] });

test('only compound structure or a weak/empty scan triggers decomposition', () => {
  const classify = api.shouldDecomposeQuery;
  assert.equal(typeof classify, 'function', 'missing structural classifier');
  for (const q of [compound, 'a'.repeat(90) + '; second clause', 'Что известно о сходимости детерминированного алгоритма и как меняется оценка при добавлении шума?',
    ...['а также', 'в отличие от', 'по сравнению с', 'или', '? что?'].map(m => `${'я'.repeat(90)} ${m} метод`),
    'x'.repeat(84) + ' vs xx']) assert.equal(classify(q, [post(1)]).decompose, true, q);
  for (const q of ['A vs B?', 'x'.repeat(83) + ' vs xx', 'x'.repeat(95), 'x'.repeat(90) + ' солидность']) {
    assert.deepEqual(classify(q, [{ cosine: 0.1 }, { cosine: 0.68 }]), { decompose: false, reason: 'fast_path' });
  }
  for (const hits of [[], [{ cosine: 0.679, score: 9 }], [{ score: 0.1 }]]) assert.ok(classify('one fact', hits).decompose);
  assert.equal(classify('one fact', [{ cosine: 0.67 }], { lowConfidenceCosine: 0.65 }).decompose, false);
  assert.equal(classify('one fact', [{ cosine: null, score: null }]).decompose, false);
  // A fused rank on a lexical-only hit is not cosine evidence.
  assert.deepEqual(classify('one fact', [null, { cosine: null, score: 0.01 }]), { decompose: false, reason: 'fast_path' });
});

test('Hydrogen wire request and sanitized bounded answer', async () => {
  assert.equal(typeof api.decomposeQueryToSubqueries, 'function');
  let request;
  const result = await api.decomposeQueryToSubqueries(compound, { apiKey: 'offline', fetchImpl: async (url, init) => {
    request = { url, ...JSON.parse(init.body), signal: init.signal };
    return response(JSON.stringify({ subqueries: [' A\u202e ', '', 'a', 'Как   искать?', 'Third', 'Fourth'] }));
  } });
  assert.match(request.url, /gemini-4-hydrogen:generateContent/);
  assert.deepEqual(request.generationConfig.thinkingConfig, { thinkingLevel: 'low' });
  assert.equal(request.generationConfig.maxOutputTokens, 1024);
  assert.equal(request.generationConfig.responseMimeType, 'application/json');
  assert.ok(request.signal instanceof AbortSignal);
  assert.deepEqual(result, ['A', 'Как искать?', 'Third']);
});

test('provider and schema failures return only the original query', async () => {
  assert.equal(typeof api.decomposeQueryToSubqueries, 'function');
  for (const reply of [new Response('', { status: 503 }), response('not JSON'), response('```json\n{"subqueries":["a","b"]}\n```'), response('[]'),
    response('{"subqueries":["a"," A "]}'), response('{"subqueries":[2,"a","b"]}'), response('{"subqueries":["a","b"],"extra":true}')]) {
    let calls = 0;
    assert.deepEqual(await api.decomposeQueryToSubqueries(compound, { apiKey: 'offline', fetchImpl: () => { calls++; return reply; } }), [compound]);
    assert.equal(calls, 1);
  }
  assert.deepEqual(await api.decomposeQueryToSubqueries(compound, { generateJsonImpl: async () => ({ parsed: { subqueries: parts } }) }), parts);
  // Inherited adapter properties are not part of the JSON payload.
  const inherited = Object.assign(Object.create({ subqueries: parts }), { message: 'no decomposition' });
  assert.deepEqual(await api.decomposeQueryToSubqueries(compound, { generateJsonImpl: () => ({ parsed: inherited }) }), [compound]);
});

test('only completed Gemini answers expand the pool, even when a partial answer looks valid', async () => {
  for (const finishReason of ['STOP', 'MAX_TOKENS', 'SAFETY']) {
    const candidate = { finishReason, content: { parts: [{ thought: true, text: 'not answer data' },
      { text: JSON.stringify({ subqueries: parts }) }] } };
    const got = await api.decomposeQueryToSubqueries(compound, { apiKey: 'offline',
      fetchImpl: async () => Response.json({ candidates: [candidate] }) });
    assert.deepEqual(got, finishReason === 'STOP' ? parts : [compound]);
  }
});

test('an injected generator receives the selected, bounded timeout', async () => {
  for (const [requested, expected] of [[125.9, 125], [60000, 15000], [NaN, 8000]]) {
    let deadline;
    const got = await api.decomposeQueryToSubqueries(compound, { timeoutMs: requested, generateJsonImpl: opts => {
      deadline = opts.timeoutMs;
      return { parsed: { subqueries: parts } };
    } });
    assert.equal(deadline, expected); assert.deepEqual(got, parts);
  }
});

test('quota-first fusion interleaves facts, collapses aliases, caps documents and fills by RRF', () => {
  assert.equal(typeof api.mergeMultiHopPools, 'function');
  const card = id => ({ doc_kind: 'card', card_id: id, entity_key: `card:${id}`, post_pk: 1, score: 99 });
  const pools = [[card('a'), card('b'), card('c'), post(4), post(6), post(5)],
    [{ ...card('alias'), canonical_card_id: 'a' }, post(10, 0.01), post(11, 0.01), post(5)]];
  const merged = api.mergeMultiHopPools(pools, { limit: 5, maxPerDoc: 1 });
  assert.deepEqual(merged.map(h => h.entity_key), ['card:a', 'post:10', 'post:4', 'post:11', 'post:5']);
  assert.deepEqual(api.mergeMultiHopPools([[], []]), []);
  assert.deepEqual(api.mergeMultiHopPools(pools, { limit: 0 }), []);
});

test('fusion counts each canonical identity once per pool at its first one-based rank', () => {
  const a = { doc_kind: 'card', entity_key: 'card:a', post_pk: 7 };
  const b = { ...a, entity_key: 'card:b' };
  const source = { doc_kind: 'post', post_pk: 7, entity_key: 'legacy:7' };
  const alias = { ...source, entity_key: 'mirror:7' };
  const doc = { doc_key: 'document:d' };
  const pools = [[a, source, alias, {}, doc], [alias, b]];
  // The two distinct cards share their source post but are not duplicate evidence.
  const merged = api.mergeMultiHopPools(pools, { rrfK: 10, maxPerDoc: 0 });
  assert.deepEqual(merged, [{ ...a, score: 1 / 11 }, { ...source, score: 1 / 12 + 1 / 11 },
    { ...doc, score: 1 / 15 }, { ...b, score: 1 / 12 }]);
  assert.deepEqual(api.mergeMultiHopPools(pools, { limit: 1, rrfK: 10 }), [merged[0]]);
});

async function hybrid(query, enabled, { weak = false, fallback = false } = {}) {
  const scans = [], decomposed = [], ranked = [];
  const embeds = [];
  const store = { hybridSearch(q, vec, options) {
    assert.deepEqual(vec, [q === query ? 1 : parts.indexOf(q) + 2], 'embed each distinct query');
    scans.push([q, options]);
    if (q === query) return [{ ...post(0), cosine: weak ? 0.67 : 0.9 }];
    return Array.from({ length: 30 }, (_, i) => post((q === parts[0] ? 100 : 200) + i));
  } };
  const res = await runHybridQuery(store, query, { mode: 'hybrid', multiHop: enabled, top: 5, rerank: 'cascade-v3',
    publicOnly: true, days: 30, decomposeImpl: async q => { decomposed.push(q); return fallback ? [q] : parts; },
    rerankerDeps: { cascadeReranker(q, hits) { ranked.push([q, hits]); return { hits: hits.slice(0, 5) }; } }, apiKey: 'offline',
    fetchImpl: async (url, init) => {
      assert.match(url, /:embedContent/);
      const text = JSON.parse(init.body).content.parts[0].text;
      embeds.push(text);
      return Response.json({ embedding: { values: [text === query ? 1 : parts.indexOf(text) + 2] } });
    } });
  assert.deepEqual(embeds, scans.map(([q]) => q));
  return { res, scans, decomposed, ranked };
}

test('opt-out and confident fast path do not call decomposition or add retrievals', async () => {
  for (const [q, enabled] of [[compound, undefined], [compound, false], ['one fact', true]]) {
    const { res, scans, decomposed, ranked } = await hybrid(q, enabled);
    assert.deepEqual(scans.map(([s]) => s), [q]);
    assert.equal(decomposed.length, 0); assert.equal(ranked.length, 1);
    assert.equal(scans[0][1].stemMorphology, false);
    assert.equal(scans[0][1].excludeBoilerplate, true);
    if (enabled) assert.equal(res.meta?.multiHop?.reason, 'fast_path');
    else assert.equal(res.meta?.multiHop, undefined);
  }
});

test('all FTS hops inherit the default stemming policy or the explicit override', async () => {
  for (const stemMorphology of [undefined, false]) {
    const calls = [];
    await runHybridQuery({ hybridSearch: (q, vec, opts) => { calls.push([q, vec, opts.stemMorphology]); return []; } },
      compound, { mode: 'fts', multiHop: true, stemMorphology, decomposeImpl: () => parts, fetchImpl: assert.fail });
    assert.deepEqual(calls, [compound, ...parts].map(q => [q, null, stemMorphology ?? true]));
  }
});

test('compound and low-confidence scans rerank one balanced top-25 under identical retrieval fences', async () => {
  for (const q of [compound, 'one fact']) {
    const { res, scans, decomposed, ranked } = await hybrid(q, true, { weak: q !== compound });
    assert.deepEqual(decomposed, [q]); assert.deepEqual(scans.map(([s]) => s), [q, ...parts]);
    assert.ok(scans.every(([, o]) => o.publicOnly && o.days === 30));
    assert.equal(ranked.length, 1); assert.equal(ranked[0][0], q); assert.equal(ranked[0][1].length, 25);
    assert.ok(res.hits.some(h => h.post_pk === 200)); assert.equal(res.meta.multiHop.triggered, true);
    assert.deepEqual(res.meta.multiHop.subqueries, parts);
  }
  const { scans, res } = await hybrid(compound, true, { fallback: true });
  assert.equal(scans.length, 1); assert.deepEqual(res.meta.multiHop.subqueries, [compound]);
  assert.equal(res.hits[0].post_pk, 0);
});

test('explicit eval arm runs expanded retrieval, budgets requests and replays offline', async t => {
  assert.deepEqual(ARM_REGISTRY[arm], { ...ARM_REGISTRY['cascade-v3-none'], multiHop: true });
  const dir = mkdtempSync(join(tmpdir(), 'multihop-eval-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const devPath = join(dir, 'dev.jsonl');
  const writeQuery = id => writeFileSync(devPath, JSON.stringify({ id, split: 'dev', query: compound, bucket: 'shad_video_lectures',
    expected_card_ids: [], expected_post_pks: [2], expected_sources: ['fixture_lecture'], expect_abstain: false }));
  writeQuery('q1');
  const calls = [];
  let clock = 100;
  const opts = { arms: [arm], devPath, stateDir: dir, dbPath: join(dir, 'db'), apiKey: 'offline', log() {}, now: () => clock,
    openVault: () => ({ db: { prepare: () => ({ all: () => [] }) }, close() {}, hybridSearch: q =>
      q === compound ? [] : [post(q === parts[0] ? 1 : 2)] }),
    embedFetchImpl: async (_url, init) => {
      const text = JSON.parse(init.body).content.parts[0].text;
      calls.push(text);
      if (text === compound) clock += 7;
      if (text === parts[1]) clock += 31;
      return Response.json({ embedding: { values: Array(768).fill(1) } });
    },
    geminiFetchImpl: async () => { calls.push('decompose'); clock += 5; return response(JSON.stringify({ subqueries: parts })); },
    rerankers: { cascadeV3(_q, hits) { calls.push('cascade'); clock += 3; return { hits, costUsd: 0.001 }; } } };
  // Permit only the initial embedding: decomposition must not dispatch or swallow a budget veto.
  await assert.rejects(runEvalV3DevBenchmark({ ...opts, budgetCapUsd: 0.0001 }), /budget_cap_exceeded/);
  assert.deepEqual(calls, [compound]);
  const report = await runEvalV3DevBenchmark(opts);
  assert.deepEqual(calls, [compound, 'decompose', ...parts, 'cascade']);
  assert.equal(report.summaries[arm].strict_recall_at_5, 1);
  assert.deepEqual(await runEvalV3DevBenchmark(opts), report);
  assert.equal(calls.length, 5);

  // New graded record: recompute the arm using cached embeddings, not cached outputs.
  writeQuery('q2');
  const warm = await runEvalV3DevBenchmark(opts);
  assert.deepEqual(calls.slice(5), ['decompose', 'cascade']);
  // Replay 7ms original + 5ms decomposition + 31ms parallel critical path + 3ms cascade.
  for (const run of [report, warm]) assert.equal(run.summaries[arm].p95_ms, 46);
  // No new embeddings; an unknown decomposition charge must not be settled as zero.
  assert.ok(warm.budget.accountedUsd - report.budget.accountedUsd > 0.001001);
});
