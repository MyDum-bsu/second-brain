import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openVault } from '../src/vault/store.mjs';
import * as rankers from '../src/intelligence/reranker.mjs';
import { runHybridQuery } from '../src/intelligence/extractor.mjs';

const query = 'Why did gradient clipping cause the index rebuild?';
const pool = Array.from({ length: 25 }, (_, i) => ({ entity_key: `card:${i}`, doc_kind: 'card',
  post_pk: i >= 1 && i <= 3 ? 1 : i, truth_status: i === 0 ? 'superseded' : 'active',
  title: `Passage ${i}`, concrete_mechanism: 'evidence '.repeat(80), score: 25 - i }));
const ids = hits => hits.map(h => h.entity_key);
const cascade = (...args) => {
  assert.equal(typeof rankers.rerankCascadeVertexHydrogen, 'function', 'two-stage reranker must be exported');
  return rankers.rerankCascadeVertexHydrogen(...args);
};
const response = relevant => Response.json({ candidates: [{ content: { parts: [{ text: JSON.stringify({
  relevant, ranked_indices: relevant ? [0, 1, 2, 3, 4, 5] : [],
}) }] } }], usageMetadata: { promptTokenCount: 2000 } });
const firstTen = (_q, hits, { top }) => ({ hits: hits.slice(0, top), maxVertexScore: 0.06, elapsedMs: 8, costUsd: 0.001 });
const offline = { apiKey: 'offline', fetchImpl: () => response(false), vertexReranker: firstTen };

test('Vertex 25→10 precedes compact Hydrogen; stages preserve ranking constraints and add costs and latency', async t => {
  t.mock.method(performance, 'now', () => 500); // Mock stages report their own durations.
  const calls = [], ledger = [];
  const budgetTracker = { recordCost: usd => ledger.push(usd), recordUsage: usage => ledger.push(usage.costUsd) };
  const result = await cascade(query, pool, { failOpen: false, apiKey: 'offline', budgetTracker,
    vertexOpts: { maxChars: 444 }, hydrogenOpts: { timeoutMs: 2222 },
    vertexReranker(q, hits, opts) {
      calls.push('vertex'); assert.equal(q, query); assert.deepEqual(hits, pool);
      assert.deepEqual([opts.top, opts.maxPerDoc, opts.maxChars], [10, 3, 444]);
      opts.budgetTracker.recordCost(0.001);
      return firstTen(q, hits, opts);
    },
    async hydrogenReranker(q, hits, opts) {
      calls.push('hydrogen'); assert.equal(q, query); assert.deepEqual(hits, pool.slice(0, 10));
      assert.deepEqual([opts.top, opts.maxPerDoc, opts.candidateLimit, opts.maxSnippetChars, opts.allowAbstain,
        opts.thinkingLevel, opts.timeoutMs], [5, 2, 10, 480, true, 'none', 2222]);
      return { ...await rankers.rerankCandidatesWithHydrogen(q, hits, opts), elapsedMs: 12 };
    }, fetchImpl: () => response(true),
  });
  assert.deepEqual(calls, ['vertex', 'hydrogen']);
  assert.deepEqual(ids(result.hits), ['card:1', 'card:2', 'card:4', 'card:5', 'card:6']);
  assert.deepEqual(ledger, [0.001, 0.001]);
  assert.deepEqual([result.costUsd, result.stage1Count, result.thinkingLevel, result.reranker,
    result.degradedReason, result.abstainedByReranker], [0.002, 10, 'none', 'cascade-v3', null, false]);
  assert.equal(result.elapsedMs, 20);
});

test('a false combined premise is an abstention, not a provider failure', async () => {
  const result = await cascade(query, pool, { ...offline, failOpen: false, fetchImpl: (_url, init) => {
    const instruction = JSON.parse(init.body).systemInstruction.parts[0].text;
    assert.match(instruction, /causal/i); assert.match(instruction, /cross.lingual|language/i);
    return response(false);
  } });
  assert.deepEqual(result.hits, []); assert.equal(result.abstainedByReranker, true);
  assert.equal(result.degradedReason, null); assert.equal(result.costUsd, 0.002);
});

const disabled = { vertexAbstainFloor: null, vertexFastPathFloor: null, hydrogenAbstainCeiling: null };
for (const [score, runnerUp, opts, decision, hydrogenMayAbstain] of [
  [0.02, 0.01, {}, 'vertex_abstain'],
  [0.65, 0.40, {}, 'vertex_fast_path'],
  [0.65, 0.60, {}, 'hydrogen_rerank', false],
  [0.14, 0.10, {}, 'hydrogen_rerank', false],
  [0.06, 0.03, {}, 'hydrogen_rerank', true],
  [0.04, 0.02, {}, 'hydrogen_rerank', true],
  [0.08, 0.02, {}, 'hydrogen_rerank', false],
  [0.50, null, { vertexFastPathMargin: 1 }, 'vertex_fast_path'],
  [0.625, 0.375, { vertexFastPathMargin: 0.25 }, 'vertex_fast_path'],
  [0.625, 0.375, { vertexFastPathMargin: 0.26 }, 'hydrogen_rerank', false],
  [0.65, 0.40, { vertexFastPathFloor: 0.70 }, 'hydrogen_rerank', false],
  [0.14, 0.10, { hydrogenAbstainCeiling: 0.15 }, 'hydrogen_rerank', true],
  [0.06, 0.03, { vertexAbstainFloor: 0.07 }, 'vertex_abstain'],
  [0.02, 0.01, { allowAbstain: false }, 'hydrogen_rerank', false],
  [0.02, 0.01, disabled, 'hydrogen_rerank', true],
  [0.90, 0.10, disabled, 'hydrogen_rerank', true],
]) {
  test(`score ${score}/${runnerUp} with ${JSON.stringify(opts)}: ${decision}`, async () => {
    const hits = pool.slice(0, runnerUp === null ? 1 : 10).map((h, i) => ({ ...h, vertex_score: i ? runnerUp : score }));
    let calls = 0;
    const result = await cascade(query, pool, { ...opts, failOpen: false,
      vertexReranker: () => ({ hits, costUsd: 0.001 }),
      hydrogenReranker(_q, shortlist, config) {
        calls++;
        assert.deepEqual(shortlist, hits);
        assert.equal(config.allowAbstain, hydrogenMayAbstain);
        assert.equal(config.maxSnippetChars, 480);
        return { hits: [shortlist.at(-1)] };
      },
    });
    assert.equal(calls, decision === 'hydrogen_rerank' ? 1 : 0);
    assert.equal(result.gateDecision, decision);
    assert.equal(result.top1VertexScore, score);
    assert.equal(result.abstainedByReranker, decision === 'vertex_abstain');
    assert.equal(result.stage1Count, hits.length);
    assert.equal(result.costUsd, 0.001);
    const expected = decision === 'vertex_fast_path' ? [0, 1, 2, 4, 5].map(i => hits[i]).filter(Boolean)
      : decision === 'vertex_abstain' ? [] : [hits.at(-1)];
    assert.deepEqual(result.hits, expected);
  });
}

for (const [vertexFails, hydrogenFails, reason] of [[true, false, 'vertex_fallback'],
  [false, true, 'hydrogen_fallback'], [true, true, 'cascade_fallback']]) {
  test(`fail-open ${reason} preserves the best available order; strict mode rejects`, async () => {
    const ranked = [...pool].reverse().slice(0, 4);
    const opts = { stage1Top: 4, vertexReranker() {
      if (vertexFails) throw new Error('vertex timeout');
      return { hits: ranked, maxVertexScore: 0.14, costUsd: 0.001 };
    }, hydrogenReranker(_q, hits) {
      assert.deepEqual(hits, vertexFails ? pool.slice(0, 4) : ranked);
      if (hydrogenFails) throw new Error('hydrogen timeout');
      return { hits: hits.slice(-1), costUsd: 0.002 };
    } };
    const result = await cascade(query, pool, opts);
    assert.equal(result.gateDecision, vertexFails ? 'fallback' : 'hydrogen_rerank');
    assert.equal(result.top1VertexScore, vertexFails ? null : 0.14);
    assert.equal(result.degradedReason, reason); assert.equal(result.abstainedByReranker, false);
    assert.deepEqual(result.hits, !hydrogenFails ? [pool[3]] : vertexFails ? [pool[0],pool[1],pool[2],pool[4],pool[5]] : ranked);
    assert.equal(result.costUsd, (vertexFails ? 0 : 0.001) + (hydrogenFails ? 0 : 0.002));
    await assert.rejects(cascade(query, pool, { ...opts, failOpen: false }), vertexFails ? /vertex timeout/ : /hydrogen timeout/);
  });
}

test('an explicit Vertex threshold abstention is preserved without invoking Hydrogen', async () => {
  const result = await cascade(query, pool, { failOpen: false, hydrogenReranker: assert.fail,
    vertexReranker: () => ({ hits: [], abstainedByReranker: true, elapsedMs: 3, costUsd: 0.001 }) });
  assert.deepEqual([result.hits, result.stage1Count, result.costUsd, result.abstainedByReranker], [[], 0, 0.001, true]);
});

test('empty input does not invoke either stage', async () => {
  const result = await cascade(query, [], { vertexReranker: assert.fail, hydrogenReranker: assert.fail, failOpen: false });
  assert.deepEqual([result.hits, result.costUsd, result.degradedReason, result.abstainedByReranker], [[], 0, null, false]);
});

test('tg-vault search and query forward cascade and thinking flags end to end', t => {
  const dir = mkdtempSync(join(tmpdir(), 'cascade-cli-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const db = join(dir, 'fixture.sqlite'), store = openVault(db);
  try {
    const { source_id } = store.upsertSource({ slug: 'fixture_lecture', title: 'Lecture', source_kind: 'channel' });
    store.upsertPost({ source_id, msg_id: 1, raw_text: 'gradient clipping', permalink: 'https://example.org/1' }, 'fixture_lecture');
  } finally { store.close(); }
  // No ADC in this fixture: Hydrogen must still run, on the original pool.
  const mock = `globalThis.fetch = (_url, init) => Response.json({candidates:[{content:{parts:[{text:
    JSON.stringify({relevant: JSON.parse(init.body).generationConfig.thinkingConfig.thinkingLevel !== 'low', ranked_indices:[]})
  }]}}]})`;
  for (const cmd of ['search', 'query']) {
    const p = spawnSync(process.execPath, ['--import', 'data:text/javascript,' + encodeURIComponent(mock),
      fileURLToPath(new URL('../bin/tg-vault.mjs', import.meta.url)), cmd, 'gradient', '--json', '--mode', 'fts',
      '--no-track-usage', '--db', db, '--rerank', 'cascade-v3', '--rerank-thinking', 'low'], {
      encoding: 'utf8', env: { HOME: dir, GEMINI_API_KEY: 'offline', PI_VERTEX_ADC_PATH: join(dir, 'missing') },
    });
    assert.equal(p.status, 0, p.stderr);
    const { data } = JSON.parse(p.stdout);
    assert.equal(data.abstention_reason, 'reranker_abstained');
    assert.equal(data.rerank_meta.degradedReason, 'vertex_fallback');
  }
});

const search = (opts, hits = pool) => runHybridQuery({ hybridSearch: (_q, _v, { limit }) => hits.slice(0, limit) },
  query, { mode: 'fts', top: 3, dedupCanonical: false, ...opts });

test('hybrid query preserves default response and rejects unknown rerank modes before search', async () => {
  const base = await search({});
  assert.equal(base.count, 3); assert.equal('rerank_meta' in base, false);
  assert.deepEqual(await search({ rerank: 'none', rerankerDeps: { vertexReranker: assert.fail } }), base);
  await assert.rejects(runHybridQuery(null, query, { mode: 'fts', rerank: 'constructor' }), /INVALID_RERANK_MODE:constructor/);
  await assert.rejects(search({ rerank: 'cascade-v3', rerankThinking: 'typo' }), /INVALID_RERANK_THINKING_LEVEL:typo/);
});

test('hybrid query widens only for opt-in and surfaces semantic abstention and compact telemetry', async () => {
  let stage1Count;
  const result = await search({ rerank: 'cascade-v3', rerankStage1Top: 7, rerankThinking: 'low',
    apiKey: 'offline', fetchImpl: (_url, init) => {
      assert.deepEqual(JSON.parse(init.body).generationConfig.thinkingConfig, { thinkingLevel: 'low' });
      return response(false);
    }, rerankerDeps: { vertexReranker(q, hits, opts) {
      stage1Count = hits.length; assert.equal(opts.top, 7); return firstTen(q, hits, opts);
    } } });
  assert.equal(stage1Count, 25);
  assert.deepEqual([result.abstained, result.abstention_reason, result.count, result.hits], [true, 'reranker_abstained', 0, []]);
  assert.deepEqual(result.rerank_meta, { mode: 'cascade-v3', reranker: 'cascade-v3', elapsedMs: result.rerank_meta.elapsedMs,
    costUsd: 0.002, degradedReason: null });
  assert.equal((await search({ rerank: 'cascade-v3', rerankerDeps: { vertexReranker: assert.fail } }, [])).rerank_meta, undefined);
});

test('both production adapters request fail-open and report wall time if the adapter itself fails', async t => {
  let clock = 200;
  t.mock.method(performance, 'now', () => clock);
  for (const mode of ['vertex', 'cascade-v3']) {
    let failOpen;
    const fail = (_q, _hits, opts) => { failOpen = opts.failOpen; clock += 20; throw Error('adapter timeout'); };
    const result = await search({ rerank: mode, rerankerDeps: { vertexReranker: fail, cascadeReranker: fail } });
    assert.equal(failOpen, true);
    assert.equal(result.count, 3);
    assert.deepEqual(result.rerank_meta, { mode, reranker: mode === 'vertex' ? 'semantic-ranker-default-004' : mode,
      elapsedMs: 20, costUsd: 0, degradedReason: mode === 'vertex' ? 'vertex_fallback' : 'cascade_fallback' });
  }
});

test('standalone Vertex selection uses widened pool, and is fail-open on provider errors', async () => {
  const result = await search({ rerank: 'vertex', rerankerDeps: { vertexReranker(_q, hits, opts) {
    assert.equal(hits.length, 25); assert.equal(opts.failOpen, true);
    return { hits: hits.slice(-opts.top), reranker: 'vertex-adapter', costUsd: 0.001, elapsedMs: 4 };
  } } });
  assert.equal(result.count, 3); assert.equal(result.rerank_meta.reranker, 'vertex-adapter');
  const degraded = await search({ rerank: 'vertex', rerankerDeps: { vertexReranker() { throw Error('timeout'); } } });
  assert.equal(degraded.count, 3); assert.equal(degraded.rerank_meta.degradedReason, 'vertex_fallback');
});
