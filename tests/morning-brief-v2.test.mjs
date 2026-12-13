import assert from 'node:assert/strict';
import { linkSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import * as radar from '../src/second-brain/morning-brief.mjs';

const referenceDate = '2026-12-08';
const modelUsed = 'fixture';
const profile = { projects: ['atlas-lab'], models: ['fixture-model'], skills: ['retrieval-audit'] };
function workspace(t) {
  const dir = mkdtempSync(join(tmpdir(), 'brief-v2-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function database(t) {
  const db = new DatabaseSync(':memory:');
  t.after(() => db.close());
  db.exec(`CREATE TABLE sources(source_id, source_kind, title, slug, tags_json);
    CREATE TABLE posts(post_pk, source_id, posted_at, permalink, raw_text, views, author_name, author_handle, reply_to_msg_id);`);
  for (const kind of ['channel', 'supergroup']) {
    db.prepare('INSERT INTO sources VALUES (?, ?, ?, ?, ?)').run(kind, kind, kind, kind, '[]');
    const insert = db.prepare('INSERT INTO posts VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL)');
    for (const [i, text] of ['LLM promo: subscribe now to get 50% off our webinar. ', 'Measurement notes in atlas-lab. '].entries()) {
      insert.run(i, kind, referenceDate, `https://example.org/${kind}/${i}`, text.repeat(10), i ? 0 : 3000);
    }
  }
  return db;
}

test("jobs are filtered by the source tag even for a new channel", t => {
  const db = database(t);
  db.prepare("UPDATE sources SET tags_json = ? WHERE source_kind = ?").run('["jobs"]', "channel");
  const result = radar.selectMorningBriefCandidates(db, { referenceDate, portfolioContext: profile });
  assert.equal(result.postsList.length, 0);
  assert.ok(result.commentsList.length > 0);
});

const delta = (ref_id, verdict = 'watch') => ({ ref_id, verdict, target: 'second-brain', title: '**New result**',
  summary: '_Latency_ fell on GPU_4090.', action_proposal: 'Repeat the benchmark.', caveat: '__Small sample__',
  url: 'https://unverified.example', source: 'invented' });

test('profiles accept compact JSON and Markdown, not unrelated settings; missing or malformed files use the canon', t => {
  assert.equal(typeof radar.loadPortfolioContext, 'function');
  const dir = workspace(t);
  const path = join(dir, 'profile.json');
  const load = portfolioProfilePath => radar.loadPortfolioContext({ portfolioProfilePath });
  const fallback = load(path);
  const { portfolio } = JSON.parse(readFileSync("examples/config.example.json", "utf8"));
  assert.deepEqual(fallback, portfolio);
  assert.deepEqual(load("examples/config.example.json"), portfolio);
  writeFileSync(path, JSON.stringify({ version: 1, portfolio: profile, sources: [] }));
  assert.deepEqual(load(path), profile);
  writeFileSync(path, '{invalid');
  assert.deepEqual(load(path), fallback);
  writeFileSync(path, JSON.stringify({ ...profile, projects: [...profile.projects, 'ghp_fixtureonly', '${PRIVATE_SETTING}'], env: { API_KEY: 'omit-me' } }));
  assert.deepEqual(load(path), profile);
  const md = join(dir, 'profile.md');
  writeFileSync(md, '# Active projects\n- `atlas-lab`\n## Model canon\n- fixture-model\n## Skills\n- retrieval-audit\n- API_KEY=omit-me\n## Credentials\n- omit-me\n');
  assert.deepEqual(load(md), profile);
});

test('bounded profile reader detects extensionless JSON and prefers an explicit context over the file', t => {
  const path = join(workspace(t), 'portfolio');
  const padded = JSON.stringify(profile).padEnd(64 * 1024);
  writeFileSync(path, padded);
  assert.deepEqual(radar.loadPortfolioContext(path), profile);
  const override = { ...profile, projects: ['other-lab'] };
  assert.deepEqual(radar.loadPortfolioContext({ portfolioProfilePath: path, portfolioContext: override }), override);
  writeFileSync(path, padded + ' ');
  assert.deepEqual(radar.loadPortfolioContext(path), radar.loadPortfolioContext());
});

test('custom portfolio evidence outranks popular generic promos in both candidate windows', t => {
  const { postsList, commentsList } = radar.selectMorningBriefCandidates(database(t), { referenceDate, portfolioContext: profile, maxChannelPosts: 1, maxComments: 1 });
  for (const list of [postsList, commentsList]) assert.match(list[0]?.text ?? '', /atlas-lab/);
});

test('clean wrappers and redundant escapes but preserve internal technical underscores', () => {
  assert.equal(typeof radar.sanitizeText, 'function');
  assert.equal(radar.sanitizeText(String.raw`_Left **bold** __тест__ \_GPU_4090\_ \*word\* \(gemini_4 pi_mvp\) right*`), 'Left bold тест GPU_4090 word (gemini_4 pi_mvp) right');
});

test('verified deltas can reuse v1 evidence without stealing an update; invalid refs and non-HTTPS URLs are dropped', () => {
  const refs = new Map(Array.from({ length: 7 }, (_, i) => [`P${i}`, { url: `https://example.org/${i}`, source: 'channel' }]));
  refs.set('C1', { url: 'http://example.org', source: 'chat' });
  refs.set('C2', { url: 'https://example.org:bad', source: 'chat' });
  const input = { updates: [delta('P0')], stack_deltas: [null, delta('unknown'), delta('C1'), delta('C2'), { ...delta('P0'), target: 'invented target' }, delta('P0', ' APPLY '), delta('P1', 'later'), ...[2,3,4,5,6].map(i => delta(`P${i}`, 'skip'))] };
  const brief = radar.validateMorningBriefPayload(input, refs, { referenceDate, modelUsed });
  assert.equal(brief.schema, 'second-brain.morning-brief.v1');
  for (const key of ['comments', 'insights', 'vacancies', 'opportunities']) assert.deepEqual(brief[key], []);
  assert.deepEqual(brief.updates, [{ title: 'New result', summary: 'Latency fell on GPU_4090.', caveat: 'Small sample', ref_id: 'P0', ...refs.get('P0') }]);
  assert.deepEqual(brief.stack_deltas.map(d => d.ref_id), ['P0','P1','P2','P3','P4']);
  assert.deepEqual(brief.stack_deltas[0], { ...brief.updates[0], target: 'second-brain', verdict: 'apply', action_proposal: 'Repeat the benchmark.' });
  assert.equal(brief.stack_deltas[1].verdict, 'watch');
  assert.equal(brief.stack_deltas[2].verdict, 'skip');
});

test('v1 sections retain their exact row shapes, URL deduplication and independent limits', () => {
  const refs = new Map();
  const raw = {};
  const expected = {};
  for (const [section, prefix, limit] of [
    ['updates', 'U', 4], ['insights', 'I', 4], ['comments', 'C', 3],
    ['vacancies', 'V', 4], ['opportunities', 'G', 2],
  ]) {
    raw[section] = [null, { ref_id: 'missing' }];
    expected[section] = [];
    for (let i = 0; i <= limit; i++) {
      const ref_id = `${prefix}${i}`, url = `https://example.org/${ref_id}`;
      const ref = { url, source: 'fixture', company: 'Lab', role: 'Engineer', date: referenceDate, secondaryUrl: `https://example.org/secondary/${ref_id}` };
      refs.set(ref_id, ref);
      raw[section].push({ ref_id, title: '**Release**', summary: '_Finding_', caveat: '_Limit_', topic: '**Notes**', essence: '_RAG_' });
      if (i === limit) continue;
      const formats = {
        updates: { title: 'Release', summary: 'Finding', caveat: 'Limit', source: 'fixture' },
        insights: { title: 'Release', summary: 'Finding', caveat: 'Limit', source: 'fixture' },
        comments: { topic: 'Notes', summary: 'Finding', source: 'fixture' },
        vacancies: { company: 'Lab', role: 'Engineer', essence: 'RAG', date: referenceDate },
        opportunities: { title: 'Release', summary: 'Finding', tg_url: ref.secondaryUrl },
      };
      expected[section].push({ ...formats[section], url, ref_id });
    }
  }
  refs.set('alias', { ...refs.get('U0') });
  raw.insights.unshift({ ...raw.updates[2], ref_id: 'alias' });
  const brief = radar.validateMorningBriefPayload(raw, refs, { referenceDate, modelUsed });
  for (const [section, rows] of Object.entries(expected)) assert.deepEqual(brief[section], rows);
  assert.deepEqual(brief.stack_deltas, []);
  const md = radar.renderMorningBriefMarkdown(brief);
  for (const rows of Object.values(expected)) for (const row of rows) assert.ok(md.includes(`](${row.url})`));
});

test('verified references alone cannot publish incomplete v1 rows', () => {
  const input = {}, refs = new Map();
  for (const [section, keys] of Object.entries({
    updates: ['title', 'summary'], insights: ['title', 'summary'], comments: ['topic', 'summary'],
    vacancies: ['role', 'company'], opportunities: ['title', 'summary'],
  })) {
    input[section] = keys.map(key => {
      const ref_id = `${section}-${key}`;
      refs.set(ref_id, { url: `https://example.org/${ref_id}`, source: 'fixture' });
      return { ref_id, [key]: 'only one required field' };
    });
  }
  const brief = radar.validateMorningBriefPayload(input, refs, { referenceDate, modelUsed });
  for (const key of Object.keys(input)) assert.deepEqual(brief[key], []);
});

test('a delta needs meaningful text and a verified target; one source can inform distinct targets', () => {
  const refs = new Map([['P1', { url: 'https://example.org/release', source: 'fixture' }]]);
  const invalid = ['target', 'title', 'summary', 'action_proposal'].map(key => ({ ...delta('P1'), [key]: '**' }));
  const raw = { stack_deltas: [...invalid, delta('P1'), delta('P1', 'skip'), { ...delta('P1'), target: 'RETRIEVAL-AUDIT' }] };
  const brief = radar.validateMorningBriefPayload(raw, refs, { referenceDate, modelUsed });
  const expected = { ref_id: 'P1', verdict: 'watch', title: 'New result', summary: 'Latency fell on GPU_4090.',
    action_proposal: 'Repeat the benchmark.', caveat: 'Small sample', ...refs.get('P1') };
  assert.deepEqual(brief.stack_deltas, ['second-brain', 'retrieval-audit'].map(target => ({ ...expected, target })));
  assert.equal(new Set(radar.buildActionProposals(brief).proposals.map(p => p.id)).size, 2);
});

test('action proposals carry only pending apply/watch decisions, with stable IDs independent of order', () => {
  assert.equal(typeof radar.buildActionProposals, 'function');
  const brief = { reference_date: referenceDate, generated_at: 'fixed', stack_deltas: ['apply','watch','skip'].map((v,i) => ({ ...delta(`P${i}`, v), url: `https://example.org/${i}` })) };
  const result = radar.buildActionProposals(brief);
  assert.equal(result.proposals.length, 2);
  assert.deepEqual(result, { schema: 'second-brain.action-proposals.v1', generated_at: 'fixed', reference_date: referenceDate, count: 2, proposals: result.proposals });
  for (const [i, { id, ...proposal }] of result.proposals.entries()) {
    const { summary, ...fields } = brief.stack_deltas[i];
    assert.ok(typeof id === 'string' && id.length);
    assert.deepEqual(proposal, { ...fields, status: 'pending' });
  }
  assert.notEqual(result.proposals[0].id, result.proposals[1].id);
  assert.deepEqual(radar.buildActionProposals({ ...brief, stack_deltas: brief.stack_deltas.toReversed() }).proposals, result.proposals.toReversed());
});

test('an empty candidate set never invokes synthesis, even when enabled', async t => {
  const db = database(t);
  db.exec('DELETE FROM posts');
  let calls = 0;
  const { brief, proposalCount } = await radar.buildMorningBriefRadar(db, {
    referenceDate, outDir: workspace(t), useLlm: true, apiKey: 'mock',
    fetchImpl: async () => {
      calls++;
      return Response.json({ candidates: [{ content: { parts: [{ text: '{}' }] } }] });
    },
  });
  assert.equal(calls, 0);
  assert.equal(brief.model_used, 'deterministic-fallback');
  assert.deepEqual(brief.stack_deltas, []);
  assert.equal(proposalCount, 0);
});

test('offline synthesis uses the file profile and replaces all three artifacts atomically, including an empty refresh', async t => {
  const outDir = workspace(t), db = database(t);
  const portfolioProfilePath = join(outDir, 'profile.json');
  writeFileSync(portfolioProfilePath, JSON.stringify({ ...profile, password: 'omit-me' }));
  const opts = { outDir, referenceDate, portfolioProfilePath, apiKey: 'mock', fetchImpl: async (_url, init) => {
    const body = JSON.parse(init.body);
    assert.match(body.contents[0].parts[0].text, /retrieval-audit/);
    assert.doesNotMatch(body.contents[0].parts[0].text, /omit-me/);
    const raw = { stack_deltas: [{ ...delta('P1', 'apply'), target: 'atlas-lab' }], updates: [{ ...delta('P1'), title: 'Legacy title' }] };
    return Response.json({ candidates: [{ content: { parts: [{ text: JSON.stringify(raw) }] } }] });
  } };
  const first = await radar.buildMorningBriefRadar(db, opts);
  const paths = ['morning-brief.json', 'morning-brief.md', 'action-proposals.json'].map(name => join(outDir, 'radars', name));
  assert.deepEqual([first.jsonPath, first.mdPath, first.proposalsPath], paths);
  assert.equal(first.proposalCount, 1);
  const before = paths.map(p => readFileSync(p, 'utf8'));
  assert.deepEqual(JSON.parse(before[0]), first.brief);
  assert.ok(before[1].includes('atlas-lab') && before[1].indexOf('atlas-lab') < before[1].indexOf('Legacy title'));
  assert.deepEqual(JSON.parse(before[2]), radar.buildActionProposals(first.brief));
  for (const [i, p] of paths.entries()) linkSync(p, join(outDir, `old-${i}`));
  const empty = await radar.buildMorningBriefRadar(db, { ...opts, useLlm: false });
  assert.equal(empty.proposalCount, 0);
  assert.deepEqual(JSON.parse(readFileSync(empty.proposalsPath)).proposals, []);
  assert.deepEqual(paths.map((_, i) => readFileSync(join(outDir, `old-${i}`), 'utf8')), before);
  assert.deepEqual(readdirSync(join(outDir, 'radars')).sort(), ['action-proposals.json','morning-brief.json','morning-brief.md']);
});

test("local noise phrases are literal, case insensitive and shared by channels and public discussions", t => {
  const db = database(t);
  const prior = process.env.SB_BRIEF_EXCLUDE;
  t.after(() => {
    if (prior === undefined) delete process.env.SB_BRIEF_EXCLUDE;
    else process.env.SB_BRIEF_EXCLUDE = prior;
  });
  process.env.SB_BRIEF_EXCLUDE = "demo,  MEASUREMENT notes  ,a.*";
  const result = radar.selectMorningBriefCandidates(db, { referenceDate, portfolioContext: profile });
  assert.ok(result.postsList.length);
  assert.doesNotMatch(JSON.stringify([result.postsList, result.commentsList]), /Measurement notes/);
});
