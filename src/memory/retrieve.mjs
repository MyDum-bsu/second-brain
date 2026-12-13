import { page, redactSecrets } from "./sanitize.mjs";
import { stemFtsToken } from "../vault/store.mjs";
import { clean, dataOnly, integer, publicReference } from "./policy.mjs";
import { LOCAL_MODEL } from "./vectors.mjs";
import { boundedRerank } from "./rerank.mjs";

const stop = new Set(("a about after an and are as at be by can could current currently did do does for from had has have how i in into is it latest me most my of on or our please should show tell that the their then this to use was we were what when where which who why will with would you your " +
  "а в во где для до его из и или как какой какие ли мне на о от по при про с со у что это я").split(" "));

const referencePattern = /@[\w.-]*[\w-]|\b[a-z0-9]+(?:_\w+)+\b/gi;
const currentNoun = /\bcurrent\s*[?.!]*\s*$/i;

function terms(text) {
  const words = text.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  const substantive = words.length > 1 && currentNoun.test(text);
  return [...new Set(words.filter(w => (substantive && w === "current")
    || (!stop.has(w) && (w.length >= 2 || /\d/.test(w)))))];
}

function plural(word) {
  if (!/^[a-z]{4,}$/.test(word) || word.endsWith("s")) return null;
  if (/[^aeiou]y$/.test(word)) return word.slice(0, -1) + "ies";
  return word + (/(?:ch|sh|x|z)$/.test(word) ? "es" : "s");
}

function analyze(query) {
  const tokens = terms(query).slice(0, 32);
  const stems = tokens.map(w => stemFtsToken(w));
  const match = stems.map(({ term, prefix }) => {
    const alternative = !prefix && plural(term);
    if (alternative) return '("' + term + '" OR "' + alternative + '")';
    return '"' + term + '"' + (prefix ? "*" : "");
  }).join(" OR ");
  const quotes = [...query.matchAll(/"([^"]+)"/g)].map(m => m[1].toLowerCase());
  const compounds = [...query.matchAll(/[\p{L}\p{N}]+(?:[-_][\p{L}\p{N}]+)+/gu)]
    .filter(([s]) => /\d/.test(s) || s.split(/[-_]/).filter(part => /^\p{Lu}/u.test(part)).length >= 2)
    .map(m => terms(m[0])).filter(t => t.length >= 2);
  const versions = tokens.filter(t => /^v\d+$/.test(t));
  const references = new Set((query.toLowerCase().match(referencePattern) ?? []).map(s => s.replace(/^@/, "")));
  return { tokens, stems, match, quotes, compounds, versions, references, latest: /\b(latest|currently|recent|current(?=\s+\w))\b/i.test(query) };
}

function fused(fts, vector) {
  const all = new Map();
  for (const [field, rows] of [["fts_rank", fts], ["vec_rank", vector]]) {
    for (const [index, hit] of rows.entries()) {
      const id = hit.id ?? hit.entity_key;
      const row = all.get(id) ?? { id, fts_rank: null, vec_rank: null, cosine: null, rrf: 0 };
      row[field] = index + 1;
      row.rrf += 1 / (60 + index + 1);
      if (field === "vec_rank") row.cosine = Math.min(1, hit.cosine);
      all.set(id, row);
    }
  }
  return [...all.values()];
}

// The top-two margin protects isolated matches when absolute cosine is modest.
function denseEvidence(vec) {
  if (!vec.space || vec.space === LOCAL_MODEL || !vec.hits.length) return false;
  const top = vec.hits[0].cosine;
  return top >= 0.74 || (top >= 0.70 && top - (vec.hits[1]?.cosine ?? 0.60) >= 0.015);
}

function evidence(item) {
  const body = [item.title, item.search_context, item.text, ...item.entities.map(e => e.name)].join("\n").normalize("NFKC").toLowerCase();
  const words = new Set(body.match(/[\p{L}\p{N}]+/gu));
  return { body, words };
}

function measure(item, info, rank, learned, clock, { body, words }, clause = false) {
  const named = info.references.has(item.source.toLowerCase());
  const supported = (word, i) => words.has(word) || words.has(plural(word)) ||
    (info.stems[i].prefix && body.includes(info.stems[i].term));
  const matched = info.tokens.filter(supported);
  const coverage = matched.length / Math.max(1, info.tokens.length);
  if (info.quotes.some(q => !body.includes(q)) || info.versions.some(v => !words.has(v))
    || info.compounds.some(group => !group.every(w => words.has(w)))) return null;
  const semantic = learned ? rank.cosine ?? 0 : 0;
  const full = coverage === 1;
  // Separate clauses can have disjoint evidence. A brief excerpt may be a strong
  // lexical hit for its clause while covering very little of the full question.
  const sparse = clause && rank.fts_rank && (named ? matched.length >= 2 :
    rank.fts_rank <= 5 && matched.length >= 3 && coverage >= 0.2);
  const partial = sparse || (matched.length >= 2 && coverage >= 0.55);
  if (!full && !partial && semantic < 0.65) return null;
  const confidence = full || semantic >= 0.76 ? "high" : "grey";
  const age = Math.max(0, Date.parse(clock.at) - Date.parse(item.valid_from)) / 86_400_000;
  const decay = item.volatility === "foundational" ? 1 : 0.65 + 0.35 * 2 ** (-age / (item.volatility === "fast" ? 90 : 1095));
  const freshness = info.latest ? decay : 0.75 + 0.25 * decay;
  const scope = item.project === clock.project && clock.project !== "shared" ? 1.1 : 1;
  const denseRank = semantic >= 0.65 ? 1 / (6 + rank.vec_rank) : 0;
  const score = (rank.rrf * (1 + 0.65 * coverage) + 0.55 * denseRank * semantic) * freshness * scope;
  return { ...item, ...rank, coverage, confidence, score: named ? score * 2 : score };
}

function candidatesFor(mem, view, query, info, queryVector, size, dense = true) {
  let matches;
  const lexical = () => matches ??= view.lexical(info.match, size);
  const vector = dense && info.tokens.length
    ? mem.vectors.scan(query, view.clock, queryVector, size, lexical) : { hits: [], space: null };
  return { ...vector, matches: lexical() };
}

// Separate questions can have separate sources. A bare conjunction can
// describe just one assertion, so require complete evidence on both sides.
function independentLookups(clauses, leaders, separate) {
  return clauses.length > 1 && clauses.every(({ tokens }, i) => {
    const coverage = leaders[i]?.coverage ?? 0;
    if (coverage === 1) return tokens.length >= 2;
    return separate && Math.round(coverage * tokens.length) >= 3;
  });
}

function rankPool(view, info, vec, { clauses = [], clause = false, separate = false } = {}) {
  const candidates = fused(vec.matches, vec.hits);
  const items = view.activeById(candidates.map(c => c.id));
  const ranked = [], leaders = clauses.map(() => null);
  const learned = denseEvidence(vec);
  for (const rank of candidates) {
    const item = items.get(rank.id);
    if (item?.status !== "active") continue;
    const context = evidence(item);
    const hit = measure(item, info, rank, learned, view.clock, context, clause);
    if (hit) ranked.push(hit);
    if (!rank.fts_rank) continue;
    for (const [i, part] of clauses.entries()) {
      const h = measure(item, part, rank, false, view.clock, context, true);
      if (h && (!leaders[i] || h.score > leaders[i].score)) leaders[i] = h;
    }
  }
  ranked.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  // Partial clauses can refine a direct match. They cannot supply one on
  // their own. Named comparisons are checked separately against provenance.
  if (leaders.length && leaders.every(Boolean) && (ranked.length || independentLookups(clauses, leaders, separate))) {
    // Preserve the best full-query match. Reserve one place per distinct
    // supported clause before filling the remaining slots by fusion score.
    const selected = new Map();
    for (const h of [...ranked.slice(0, 1), ...leaders, ...ranked]) if (!selected.has(h.id)) selected.set(h.id, h);
    return [...selected.values()];
  }
  return ranked;
}

function plan(query) {
  const strong = /[;?]\s*|,?\s+(?:and|и|а)\s+(?=(?:what|which|how|where|when|who|why|кто|где|как\p{L}*|что|почему|сколько|чем|с\s+как\p{L}*|в\s+как\p{L}*)[\s,])/iu;
  const weak = /\s+(?:and|versus|vs\.?|compared (?:to|with)|as well as|а также|и)\s+/iu;
  function parts(separator) {
    return [...new Set(query.split(separator).map(p => p.trim()).filter(p => terms(p).length))].slice(0, 3);
  }
  const guided = parts(strong);
  if (guided.length >= 2) return { parts: guided, separate: true };
  const fallback = parts(weak);
  return { parts: fallback.length >= 2 ? fallback : [], separate: false };
}

export function decompose(query) { return plan(query).parts; }

// Two independently plausible snippets do not establish a relationship. When
// the learned query and whole-query lexical gate both abstain, require a path.
function linkedClauses(view, pools) {
  if (pools.length < 2 || pools.some(pool => !pool.length)) return false;
  const start = pools[0][0].id;
  const linked = new Set(view.neighbors(start, { hops: 2, limit: 32 }).map(path => path.item.id));
  return pools.slice(1).every(pool => linked.has(pool[0].id));
}

// Distinct source names in separate clauses are a request for coverage.
// Probe the named sources directly, dropping the handle from the FTS text.
// Do not privilege an incomplete comparison or let a name supply evidence.
function sourceAnchors(view, parts, analyses, size) {
  if (parts.length < 2 || analyses.some(a => a.references.size !== 1)) return [];
  const sources = analyses.map(a => [...a.references][0]);
  if (new Set(sources).size !== sources.length) return [];
  const selected = [];
  for (const [i, source] of sources.entries()) {
    if (!publicReference(source) || source.includes("..") || !/^[a-z0-9][a-z0-9_.-]{0,255}$/.test(source)) return [];
    const info = analyze(parts[i].replace(referencePattern, " "));
    if (info.tokens.length < 2) return [];
    info.references = analyses[i].references;
    const matches = view.lexical(info.match, size, source);
    const [hit] = rankPool(view, info, { matches, hits: [] }, { clause: true });
    if (!hit) return [];
    selected.push(hit);
  }
  return selected;
}

function expand(view, ranked, pools, limit, { compound, learned, anchors }) {
  const selected = new Map(), related = new Map(), graph = [], sources = new Set();
  function take(hit) {
    if (!hit || selected.has(hit.id) || selected.size >= limit) return false;
    selected.set(hit.id, hit);
    sources.add(hit.source);
    return true;
  }
  take(ranked[0]);
  const roots = [...selected.values()];
  // A clause with independent learned support can reserve a slot. Lexical
  // subqueries alone cannot displace the full learned result set.
  for (const anchor of anchors) if (take(anchor)) roots.push(anchor);
  if (learned) for (const hit of ranked) take(hit);
  for (const pool of pools) {
    const best = pool[0];
    if (best && (best.coverage >= 0.66 || !ranked.length || compound)) {
      if (take(best)) roots.push(best);
      else if (!selected.has(best.id) && related.size < Math.min(limit, 5)) related.set(best.id, best);
    }
  }
  // Reserve direct evidence before filling from a potentially high-degree entity.
  for (const hit of ranked) {
    if (selected.size >= (learned ? limit : Math.ceil(limit * 0.6))) break;
    take(hit);
  }
  const paths = roots.flatMap(seed => view.neighbors(seed.id, { hops: 2, mentions: true, limit: 12 }));
  paths.sort((a, b) => a.hop - b.hop || Number(a.relation === "mentions") - Number(b.relation === "mentions"));
  for (const path of paths) {
    if (!selected.has(path.via) && !related.has(path.via)) continue;
    if (!selected.has(path.item.id) && !take(path.item)) {
      if (!related.has(path.item.id) && related.size >= Math.min(limit, 5)) continue;
      related.set(path.item.id, path.item);
    }
    graph.push({ via: path.via, to: path.item.id, hop: path.hop, relation: path.relation, direction: path.direction });
  }
  const remaining = ranked.concat(pools.flat());
  for (const hit of remaining) if (!sources.has(hit.source)) take(hit);
  for (const hit of remaining) take(hit);
  return { hits: [...selected.values()], related: [...related.values()], graph };
}

function excerpt(item, queryTerms, length = 650) {
  const text = redactSecrets(item.text);
  if (text.length <= length) return { ...item, text };
  const lower = text.toLowerCase();
  let offset = 0, best = -1;
  for (const term of queryTerms) {
    const start = Math.max(0, lower.indexOf(term) - 100);
    const part = lower.slice(start, start + length);
    const score = queryTerms.filter(t => part.includes(t)).length;
    if (score > best) { best = score; offset = start; }
  }
  return { ...item, text: text.slice(offset, offset + length), offset, truncated: true };
}

function retrieve(mem, raw, opts) {
  const query = clean(raw, 1024, true);
  const { mode = "fast", limit = 5, queryVector, subqueryVectors } = opts;
  integer(limit, 1, 20);
  if (!["fast", "deep"].includes(mode)) throw Error("INVALID_MODE");
  const view = mem.view(opts);
  const info = analyze(query);
  const size = Math.max(32, limit * 3);
  const { parts, separate } = plan(query);
  const subqueries = mode === "deep" ? parts : [];
  if (subqueryVectors !== undefined && (!queryVector || !Array.isArray(subqueryVectors) || !subqueries.length
      || subqueryVectors.length !== subqueries.length || Array.from(subqueryVectors).some(v =>
        v?.model !== queryVector.model || v?.values?.length !== queryVector.values?.length))) {
    throw Error("INVALID_SUBQUERY_VECTOR");
  }
  const vec = candidatesFor(mem, view, query, info, queryVector, size);
  const analyses = parts.map(analyze);
  const compound = analyses.length > 1 && info.tokens.length >= 8 && analyses.every(a => a.tokens.length >= 2);
  const ranked = rankPool(view, info, vec, { clauses: compound ? analyses : [], separate });
  const named = mode === "deep" || (compound && !ranked.length) ? sourceAnchors(view, parts, analyses, size) : [];
  if (compound && !ranked.length) ranked.push(...named);
  const anchors = [];
  const pools = subqueries.map((part, i) => {
    if (!subqueryVectors && ranked.length && ranked.length < limit && queryVector && terms(part).length < 2) return [];
    const dense = candidatesFor(mem, view, part, analyses[i], subqueryVectors?.[i], size, !queryVector || !!subqueryVectors);
    const pool = rankPool(view, analyses[i], dense, { clause: compound });
    if (subqueryVectors && denseEvidence(dense)) {
      const match = pool.find(hit => hit.vec_rank === 1);
      if (match) anchors.push(match);
    }
    return pool;
  });
  const incomplete = pools.some(p => !p.length);
  const meta = { subqueries, source_anchors: 0, subquery_vectors: subqueryVectors?.length ?? 0, vector_model: vec.space, rerank: "skipped", cost_usd: 0 };
  let hits = ranked, graph = [], related = [];
  if (mode === "deep") {
    const missingConstraint = !ranked.length && analyses.some((p, i) =>
      !pools[i].length && (p.quotes.length || p.versions.length || p.compounds.length));
    const independent = !queryVector && independentLookups(analyses, pools.map(pool => pool[0]), separate);
    const unsupported = !ranked.length && !independent && !linkedClauses(view, pools);
    if (missingConstraint || unsupported || (incomplete && !denseEvidence(vec) && !ranked.some(h => h.coverage === 1))) hits = [];
    else {
      ({ hits, graph, related } = expand(view, ranked, pools, limit,
        { compound, learned: denseEvidence(vec), anchors: [...named, ...anchors] }));
      meta.source_anchors = named.filter(h => hits.some(item => item.id === h.id)).length;
    }
  }
  return { view, mode, limit, info, query, hits, graph, related, meta };
}

export async function search(memory, query, opts = {}) {
  if (query === undefined || query === "" || query === "*") {
    const view = memory.view(opts);
    const { at, known, project } = view.clock;
    const limit = integer(opts.limit ?? 20, 1, 20);
    const { items, next_offset } = view.timelinePage(query, { limit, offset: opts.offset }, false);
    const hits = items.map(item => page(item));
    return dataOnly({ mode: "digest", project, as_of: at, known_at: known, abstained: !hits.length,
      hits, next_offset, graph: [], related: [], meta: { vector_model: null, rerank: "skipped", cost_usd: 0 } });
  }
  const r = retrieve(memory, query, opts);
  if (r.mode === "fast" && r.hits[0]?.confidence === "grey" && opts.rerank) {
    const { hits, ...meta } = await boundedRerank(r.query, r.hits, opts.rerank, opts.timeoutMs);
    r.hits = hits;
    Object.assign(r.meta, meta);
  }
  const hits = r.hits.slice(0, r.limit).map(h => excerpt(h, r.info.tokens));
  const { at, known, project } = r.view.clock;
  return dataOnly({ mode: r.mode, project, as_of: at, known_at: known, abstained: !hits.length,
    confidence: hits[0]?.confidence ?? "none", hits, graph: r.graph,
    related: r.related.map(h => excerpt(h, r.info.tokens, 350)), meta: r.meta });
}

const phrases = new Map([
  ["implements", "implements"], ["benchmarks", "benchmarks"], ["depends_on", "depends on"],
  ["supersedes", "supersedes"], ["supports", "corroborates"], ["contradicts", "contradicts"],
  ["mentions", "shares an entity with"],
]);

export function formatConnection({ from, relation, to }) {
  return "[" + from + "] " + phrases.get(relation) + " [" + to + "].";
}

// Graph walks can arrive from either end of the same edge. Restore the
// assertion's direction, number only cited endpoints and omit duplicate paths.
function citedConnections(citations, graph, clusters) {
  const numbers = new Map(citations.map((c, i) => [c.id, i + 1]));
  const unique = new Map();
  function add(a, relation, b) {
    let from = numbers.get(a), to = numbers.get(b);
    if (!from || !to || from === to || !phrases.has(relation)) return;
    if (["contradicts", "supports", "mentions"].includes(relation) && from > to) [from, to] = [to, from];
    unique.set([from, relation, to].join(":"), { from, relation, to });
  }
  for (const cluster of clusters) for (const [a, b] of cluster.edges) add(a, "contradicts", b);
  for (const { via, to, direction, relation } of graph) {
    if (direction === "in") add(to, relation, via);
    else add(via, relation, to);
  }
  return [...unique.values()];
}

export async function ask(memory, query, opts = {}) {
  const r = await search(memory, query, opts);
  const contradictions = memory.contradictions({ project: r.project, as_of: r.as_of, known_at: r.known_at,
    seeds: r.hits.map(h => h.id) }).map(cluster => ({ ...cluster, items: cluster.items.map(h => excerpt(h, terms(query))) }));
  const all = new Map(r.hits.map(hit => [hit.id, hit]));
  for (const cluster of contradictions) for (const item of cluster.items) all.set(item.id, item);
  const citations = [...all.values()].map(({ id, ref, source, text, content_sha256, offset = 0 }) =>
    dataOnly({ id, source, ref, quote: text, content_sha256, offset }));
  const connections = citedConnections(citations, r.graph, contradictions);
  const lines = [...connections.map(formatConnection), ...citations.map((c, i) => "[" + (i + 1) + "] " + c.quote)];
  if (contradictions.length) lines.unshift("Conflicting evidence. The sources disagree.");
  return dataOnly({ ...r, answer: r.abstained ? null : lines.join("\n"), citations, connections, contradictions });
}
