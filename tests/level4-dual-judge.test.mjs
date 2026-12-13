import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { openVault } from '../src/vault/store.mjs';

const entry = new URL('../evals/level4-dual-judge.mjs', import.meta.url);
const harness = existsSync(entry) ? await import(entry) : {};
function api(name) {
  assert.equal(typeof harness[name], 'function', `Level 4 must export ${name}`);
  return harness[name];
}
const run = opts => api('runLevel4DualJudge')(opts);
const neon = 'gemini-4-neon', carbon = 'gemini-4-carbon', hydrogen = 'gemini-4-hydrogen';
const W = 'WITH_MEM_WIN', N = 'NO_MEM_WIN', T = 'TIE';
const post = 'p'.repeat(5050) + ' end of post', comment = 'c'.repeat(7010) + ' end of comment';
const rows = [1, 2].map(i => ({ id: `q${i}`, query: `Question ${i}?`, expect_abstain: i === 2 }));
const hit = { entity_key: 'card:mine', title: 'Research', post_pk: 3, comment_pk: 5, snippet: 'short' };
const json = path => JSON.parse(readFileSync(path));
function fixture(t) {
  const dir = mkdtempSync(join(tmpdir(), 'level4-'));
  const dbPath = join(dir, 'vault.sqlite'), checkpointPath = join(dir, 'checkpoint.json');
  const seed = new DatabaseSync(dbPath);
  seed.exec(`CREATE TABLE posts(post_pk INTEGER PRIMARY KEY, raw_text TEXT);
    CREATE TABLE comments(comment_pk INTEGER PRIMARY KEY, post_pk INTEGER, raw_text TEXT);
    CREATE TABLE insight_cards(card_id TEXT PRIMARY KEY, post_pk INTEGER, comment_pk INTEGER);
    INSERT INTO insight_cards VALUES ('mine', 3, 5);
    INSERT INTO posts VALUES (4, 'unrelated'); INSERT INTO comments VALUES (6,4,'wrong parent');`);
  seed.prepare('INSERT INTO posts VALUES(3,?)').run(post);
  seed.prepare('INSERT INTO comments VALUES(5,3,?)').run(comment);
  seed.close();
  const db = new DatabaseSync(dbPath, { readOnly: true });
  t.after(() => { db.close(); rmSync(dir, { recursive: true, force: true }); });
  const store = { db, dbPath, searchFts(query, options) {
    assert.ok(rows.some(row => row.query === query));
    assert.deepEqual(options, { limit: 5, docKinds: ['card', 'post'] });
    return [{ entity_key: hit.entity_key, title_text: hit.title }];
  } };
  const requests = [];
  const fetchImpl = async (url, init) => {
    assert.equal(new URL(url).origin, 'https://generativelanguage.googleapis.com');
    const model = new URL(url).pathname.match(/models\/(.+):generateContent$/)[1];
    const body = JSON.parse(init.body);
    const { data, trust_level, executable } = JSON.parse(body.contents[0].parts[0].text);
    assert.equal(trust_level, 'DATA_ONLY'); assert.equal(executable, false);
    requests.push({ model, body, data });
    const answer = data.evidence ? 'grounded' : 'baseline';
    const vote = data.A === 'grounded' ? 'A_WINS' : 'B_WINS';
    const payload = data.A ? { verdict: vote, faithfulnessA: vote === 'A_WINS' ? 0.5 : 0.25, faithfulnessB: 0.75 } :
      { answer, abstained: data.query === rows[1].query };
    return Response.json({ candidates: [{ finishReason: 'STOP', content: { parts: [
      { thought: true, text: 'private' }, { text: JSON.stringify(payload) }] } }],
      usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 15, thoughtsTokenCount: 5 } });
  };
  return { dir, dbPath, requests, opts: { dataset: rows, store, checkpointPath, hardCapUsd: 2, apiKey: 'offline', fetchImpl } };
}

test('answer cap, frozen panel, allowlist and exact prices', () => {
  assert.equal(harness.LEVEL4_ANSWER_MAX_TOKENS, 4096);
  assert.equal(harness.LEVEL4_ANSWER_MODEL, neon);
  assert.deepEqual(harness.DEFAULT_DUAL_JUDGES, [neon, carbon]);
  assert.deepEqual(harness.ALLOWED_JUDGE_MODELS, [neon, carbon, hydrogen]);
  assert.ok(Object.isFrozen(harness.DEFAULT_DUAL_JUDGES)); assert.ok(Object.isFrozen(harness.ALLOWED_JUDGE_MODELS));
  assert.deepEqual(harness.MODEL_PRICING_PER_1M, { [neon]: { input: 3, output: 15 },
    [carbon]: { input: 3, output: 15 }, [hydrogen]: { input: 0.5, output: 2 } });
});

test('evidence binds each hit to its own whole post and optional whole comment', t => {
  const { opts: { store } } = fixture(t), load = api('loadFullEvidenceText');
  const [both, single, fts] = load(store, [hit, { entity_key: 'post:3', title: 'Post' },
    { entity_key: 'card:mine', title_text: hit.title }]);
  assert.deepEqual(both, { entityKey: hit.entity_key, title: hit.title, fullText: `${post}\n\n${comment}`, hasComment: true });
  assert.deepEqual(single, { entityKey: 'post:3', title: 'Post', fullText: post, hasComment: false });
  assert.deepEqual(fts, both); assert.deepEqual(load(store, []), []);
  assert.deepEqual(load(store, [{ post_pk: 3 }]), [{ ...single, title: '' }]);
  assert.deepEqual(load(store, [{ entity_key: 'card:from-retriever', post_pk: 3 }]),
    [{ ...single, entityKey: 'card:from-retriever', title: '' }]);
  for (const bad of [{ ...hit, comment_pk: 6 }, { ...hit, post_pk: 999 }, { entity_key: 'card:missing' }]) {
    assert.throws(() => load(store, [bad]), /EVIDENCE_NOT_FOUND/);
  }
});

test('all nine ordered position pairs; inconsistent positions never yield wins', () => {
  const swap = api('aggregateSwappedJudgment'), votes = ['A_WINS', 'B_WINS', T];
  const matrix = [[T, N, T], [W, T, T], [T, T, T]];
  votes.forEach((a, i) => votes.forEach((b, j) => assert.deepEqual(swap(a, b),
    { outcome: matrix[i][j], positionConsistent: matrix[i][j] !== T || (i === 2 && j === 2) })));
  for (const bad of ['X', 'constructor', null]) {
    assert.throws(() => swap(bad, T), /INVALID_VERDICT/); assert.throws(() => swap(T, bad), /INVALID_VERDICT/);
  }
});

test('all ordered dual-panel votes; exact agreement is distinct from a win plus a tie', () => {
  const panel = api('aggregateDualJudgePanel'), outcomes = [W, N, T], matrix = [[W, T, W], [T, N, N], [W, N, T]];
  outcomes.forEach((a, i) => outcomes.forEach((b, j) => assert.deepEqual(panel([a, b]),
    { outcome: matrix[i][j], judgeAgreement: i === j })));
  for (const bad of [[], [T], [N, 'X']]) assert.throws(() => panel(bad), /INVALID_PANEL/);
});

test('summary uses distinct denominators and counts only explicit abstentions', () => {
  const summary = api('summarizeLevel4Results');
  const items = [W, W, N, T].map((outcome, i) => ({ outcome, positionConsistent: i !== 1,
    judgeAgreement: i === 0, faithfulnessWithMem: i / 4, expect_abstain: i < 3, withMemAbstained: [true, false][i] }));
  assert.deepEqual(summary(items), { total: 4, withMemWins: 2, noMemWins: 1, ties: 1, winRate: 0.5,
    tieRate: 0.25, lossRate: 0.25, positionConsistencyRate: 0.75, judgeAgreementRate: 0.25,
    meanFaithfulnessWithMem: 0.375, falsePremiseTotal: 3, falsePremiseHallucinations: 2, falsePremiseHallucinationRate: 2 / 3 });
  assert.deepEqual(summary([]), { total: 0, withMemWins: 0, noMemWins: 0, ties: 0, winRate: null,
    tieRate: null, lossRate: null, positionConsistencyRate: null, judgeAgreementRate: null,
    meanFaithfulnessWithMem: null, falsePremiseTotal: 0, falsePremiseHallucinations: 0, falsePremiseHallucinationRate: null });
});

test('JSONL CLI runs blind swapped requests, charges thoughts and resumes with a larger limit', async t => {
  const { dir, opts, requests } = fixture(t), main = api('main');
  const dataset = join(dir, 'suite.jsonl'), out = join(dir, 'report.json');
  writeFileSync(dataset, rows.map(JSON.stringify).join('\n'));
  const args = ['--dataset', dataset, '--judges', `${hydrogen},${carbon}`, '--budget-cap', '1.25',
    '--checkpoint', opts.checkpointPath, '--out', out, '--limit'];
  const deps = { store: opts.store, fetchImpl: opts.fetchImpl, apiKey: opts.apiKey };
  const first = await main([...args, '1'], deps);
  assert.deepEqual(json(out), first); assert.deepEqual(json(opts.checkpointPath).items, first.items);
  for (const path of [out, opts.checkpointPath]) assert.equal(statSync(path).mode & 0o777, 0o600);
  assert.deepEqual(requests.map(r => r.model), [neon, neon, hydrogen, hydrogen, carbon, carbon]);
  assert.equal(first.budget.accountedUsd, (4 * 330 + 2 * 45) / 1e6);
  assert.equal(first.budget.openaiUsd, 0); assert.equal(first.budget.hardCapUsd, 1.25);
  for (const [i, { body, data }] of requests.entries()) {
    assert.equal(body.generationConfig.maxOutputTokens, 4096);
    assert.deepEqual(body.generationConfig.thinkingConfig, { thinkingLevel: 'low' });
    assert.equal(data.query, rows[0].query); assert.ok(!('expect_abstain' in data));
    if (i === 0) assert.ok(!JSON.stringify(body).includes('end of post'));
    else assert.equal(data.evidence[0].fullText, `${post}\n\n${comment}`);
    if (i >= 2) assert.deepEqual([data.A, data.B], i % 2 ? ['grounded', 'baseline'] : ['baseline', 'grounded']);
  }
  const full = await main([...args, '2'], deps);
  assert.deepEqual(full.items.map(i => i.id), ['q1', 'q2']);
  assert.equal(full.summary.withMemWins, 2); assert.equal(full.summary.meanFaithfulnessWithMem, 0.625);
  assert.equal(full.summary.judgeAgreementRate, 1); assert.equal(full.summary.positionConsistencyRate, 1);
  assert.equal(full.summary.falsePremiseHallucinationRate, 0);
  assert.deepEqual(await main([...args, '2'], deps), full); assert.equal(requests.length, 12);
  writeFileSync(dataset, JSON.stringify({ ...rows[0], query: 'changed' }));
  await assert.rejects(main([...args, '1'], deps), /CHECKPOINT_MISMATCH/);
});

test('hard cap rejects unaffordable calls, including after a failed dispatch and resume', async t => {
  const { opts, requests } = fixture(t);
  for (const hardCapUsd of [null, -1, NaN, Infinity, '1']) await assert.rejects(run({ ...opts, hardCapUsd }), /INVALID_BUDGET/);
  for (const hardCapUsd of [0, 0.0001]) await assert.rejects(run({ ...opts, hardCapUsd }), /BUDGET_CAP_EXCEEDED/);
  assert.equal(requests.length, 0);
  let calls = 0;
  const interrupted = { ...opts, hardCapUsd: 0.11, fetchImpl: async () => { calls++; throw Error('interrupted'); } };
  await assert.rejects(run(interrupted), /interrupted/);
  await assert.rejects(run(interrupted), /BUDGET_CAP_EXCEEDED/); assert.equal(calls, 1);
  const resumed = await run(opts);
  assert.deepEqual(requests.map(r => r.model).slice(0, 6), [neon, neon, neon, neon, carbon, carbon]);
  assert.ok(resumed.budget.accountedUsd > 0.06); assert.equal(resumed.items.length, 2);
  await assert.rejects(run({ ...opts, hardCapUsd: 0.01 }), /BUDGET_CAP_EXCEEDED/);
});

test('model, panel and limit validation precedes any request', async t => {
  const { opts, requests } = fixture(t);
  for (const model of ['gpt-4', 'gemini-2.5-pro', 'constructor', '']) {
    await assert.rejects(run({ ...opts, judges: [neon, model] }), /INVALID_JUDGE_MODEL/);
  }
  for (const judges of [[], [neon], [carbon, carbon], null]) await assert.rejects(run({ ...opts, judges }), /INVALID.*PANEL/);
  for (const limit of [-1, 1.2, NaN]) await assert.rejects(run({ ...opts, limit }), /INVALID_LIMIT/);
  assert.equal((await run({ ...opts, limit: 0 })).summary.total, 0);
  assert.equal(requests.length, 0);
});

test('malformed dataset, checkpoint and colliding paths fail before generation', async t => {
  const { opts, requests } = fixture(t);
  for (const row of [{ id: '' }, { query: ' ' }, { expect_abstain: 'false' }]) {
    await assert.rejects(run({ ...opts, dataset: [{ ...rows[0], ...row }] }), /INVALID_DATASET/);
  }
  await assert.rejects(run({ ...opts, dataset: [rows[0], rows[0]] }), /INVALID_DATASET/);
  for (const out of [opts.checkpointPath, opts.store.dbPath, `${opts.checkpointPath}.lock.sqlite`]) {
    await assert.rejects(run({ ...opts, out }), /OUTPUT_PATH_COLLISION/);
  }
  await assert.rejects(run({ ...opts, checkpointPath: '' }), /MISSING_CHECKPOINT/);
  await assert.rejects(api('main')(['--dataset', 'none']), /MISSING_DATASET_OR_BUDGET/);
  await assert.rejects(api('main')(['--budget-cap', '1']), /MISSING_DATASET_OR_BUDGET/);
  await run({ ...opts, limit: 1 });
  const valid = json(opts.checkpointPath);
  for (const bad of [{ key: null }, { items: null }, { items: [rows[1]] }, { accountedNanoUsd: -1 }]) {
    writeFileSync(opts.checkpointPath, JSON.stringify({ ...valid, ...bad }));
    await assert.rejects(run(opts), /CHECKPOINT_MISMATCH/);
  }
  assert.equal(requests.length, 6);
});

test('provider and schema errors do not become completed items or ties', async t => {
  const { opts } = fixture(t);
  const cases = [
    [{ status: 429 }, /GEMINI_HTTP_429/], [{ finishReason: 'MAX_TOKENS' }, /INCOMPLETE_RESPONSE/],
    [{ text: 'wrong' }, /INVALID_RESPONSE_JSON/], [{ obj: { answer: 'x' } }, /INVALID_ANSWER/],
    [{ obj: { answer: '', abstained: false } }, /INVALID_ANSWER/],
    [{ usage: { promptTokenCount: 1e9, candidatesTokenCount: 1 } }, /INVALID_PROVIDER_USAGE/],
    [{ judge: true, obj: { verdict: 'wrong' } }, /INVALID_VERDICT/],
    [{ judge: true, obj: { verdict: T, faithfulnessA: -0.1, faithfulnessB: 0 } }, /INVALID_FAITHFULNESS/],
    [{ judge: true, obj: { verdict: T, faithfulnessA: 0, faithfulnessB: 1.1 } }, /INVALID_FAITHFULNESS/],
    [{ judge: true, obj: { verdict: T, faithfulnessA: '0.5', faithfulnessB: 1 } }, /INVALID_FAITHFULNESS/],
  ];
  for (const [i, [bad, reason]] of cases.entries()) {
    const checkpointPath = `${opts.checkpointPath}.${i}`;
    let n = 0;
    await assert.rejects(run({ ...opts, checkpointPath, async fetchImpl(...args) {
      if (bad.judge && ++n <= 2) return opts.fetchImpl(...args);
      return Response.json({ candidates: [{ finishReason: bad.finishReason ?? 'STOP', content: {
        parts: [{ text: bad.text ?? JSON.stringify(bad.obj) }] } }], usageMetadata: bad.usage }, { status: bad.status ?? 200 });
    } }), reason);
    assert.deepEqual(json(checkpointPath).items, []);
    assert.ok(json(checkpointPath).accountedNanoUsd > 0);
  }
});

test('unsafe markup is inert at prompt boundaries, not truncated or altered in SQLite', async t => {
  const { opts } = fixture(t);
  const query = 'Which <script>alert(1)</script>result\u202e?';
  const queries = [];
  await run({ ...opts, store: { ...opts.store, searchFts: () => [] }, dataset: [{ ...rows[0], query }],
    async fetchImpl(url, init) {
      const prompt = JSON.parse(JSON.parse(init.body).contents[0].parts[0].text);
      queries.push(prompt.data.query);
      return opts.fetchImpl(url, init);
    } });
  assert.deepEqual(queries, Array(6).fill('Which result?'));
});

test('resume after interruption keeps finished items and charges in-flight attempts', async t => {
  const { opts, requests } = fixture(t);
  const stop = async (...args) => {
    if (requests.length === 6) throw Error('network unavailable');
    return opts.fetchImpl(...args);
  };
  await assert.rejects(run({ ...opts, fetchImpl: stop }), /network unavailable/);
  const saved = json(opts.checkpointPath);
  assert.deepEqual(saved.items.map(i => i.id), ['q1']);
  const report = await run(opts);
  assert.deepEqual(report.items[0], saved.items[0]);
  assert.equal(requests.length, 12);
  assert.equal(report.budget.accountedUsd, (saved.accountedNanoUsd + 6 * 330000) / 1e9);
});

test('real read-only FTS vault, missing usage and exact cap boundary', async t => {
  const { dir, opts } = fixture(t), dbPath = join(dir, 'full.sqlite');
  const store = openVault(dbPath);
  store.db.exec(`INSERT INTO sources (source_id,slug,source_kind) VALUES (1,'example','channel');
    INSERT INTO posts (post_pk,source_id,msg_id,permalink,raw_text,content_sha256) VALUES (1,1,1,'url','Complete body','hash');
    INSERT INTO vault_fts(entity_key,doc_kind,source_slug,title_text,body_text) VALUES ('post:1','post','example','Question 1','short');`);
  store.close();
  const costs = [], seen = [];
  const fetchImpl = async (url, init) => {
    const result = await opts.fetchImpl(url, init), data = await result.json();
    const input = JSON.parse(JSON.parse(init.body).contents[0].parts[0].text).data;
    if (input.evidence) seen.push(input.evidence[0].fullText);
    const bound = (Buffer.byteLength(init.body) + 64) * 3000 + 4096 * 15000;
    costs.push(bound);
    if (costs.length !== 1) delete data.usageMetadata;
    else data.usageMetadata.totalTokenCount = 40;
    if (input.A) data.candidates[0].content.parts[1].text = JSON.stringify({ verdict: T, faithfulnessA: 0, faithfulnessB: 1 });
    return Response.json(data);
  };
  const conf = { ...opts, store: undefined, dbPath, fetchImpl, limit: 1 };
  const report = await run(conf);
  assert.deepEqual(seen, Array(5).fill('Complete body'));
  const expected = (480000 + costs.slice(1).reduce((a, b) => a + b)) / 1e9;
  assert.equal(report.budget.accountedUsd, expected);
  assert.equal(report.summary.meanFaithfulnessWithMem, 0.5);
  assert.equal((await run({ ...conf, hardCapUsd: expected })).budget.accountedUsd, expected);
  await assert.rejects(run({ ...conf, hardCapUsd: expected - 1e-9 }), /BUDGET_CAP_EXCEEDED/);
  // The first reservation fits exactly; the second cannot be dispatched.
  const tight = { ...conf, checkpointPath: join(dir, 'tight.json'), hardCapUsd: costs[0] / 1e9 };
  await assert.rejects(run(tight), /BUDGET_CAP_EXCEEDED/); assert.equal(costs.length, 7);
});
