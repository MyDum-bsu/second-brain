import { readFileSync } from "node:fs";
import { hash, instant } from "../src/memory/policy.mjs";
import { percentile } from "./stats.mjs";

export const PUBLIC = "SYNTHETIC PUBLIC FIXTURE";
export const REAL = "REAL VAULT READ-ONLY";
const locks = Object.freeze({
  records: "69433a780ba128a52ee8774f3269bf9398fd39f1a2ce815308daaa22b0d2b3f6",
  dev: "0cbfef76f4d637b3d69feacf56e7e18ead0271b2a0c8f3aabd6efc99b97aa7bd",
  heldout: "e8d4f241f782afd240bf59fab7ae094de3366300e769bb19bf2e69ffe7e3ee3e",
});
const slices = ["retrieval", "temporal", "multi_hop", "contradiction", "in_vocab", "ooc"];
const negatives = new Set(["in_vocab", "ooc"]);
const normalized = s => s.normalize("NFKC").trim().toLowerCase().replace(/\s+/g, " ");
const identical = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
const bytes = records => records.map(r => JSON.stringify(r)).join("\n") + "\n";
const mean = values => values.length ? values.reduce((s, v) => s + Number(v), 0) / values.length : null;

export function validatePublicSuite(suite) {
  const ids = new Set(), queries = new Set(), texts = new Set(), docs = new Set(), dev = new Set();
  for (const doc of suite.records) {
    if (docs.has(doc.id) || ["expected", "answers", "qa", "query", "split", "gold"].some(key => key in doc)) {
      throw Error("INVALID_CORPUS_RECORD");
    }
    docs.add(doc.id);
    texts.add(normalized(doc.text));
  }
  for (const split of ["dev", "heldout"]) {
    for (const row of suite[split]) {
      const text = normalized(row.query);
      if (!text || !row.id || ids.has(row.id) || queries.has(text) || texts.has(text)
          || [...docs].some(id => text.includes(id))) throw Error("QUERY_LEAKAGE");
      ids.add(row.id);
      queries.add(text);
      const targets = [...row.expected, ...(row.forbidden ?? [])];
      if (!slices.includes(row.slice) || (row.expected.length === 0) !== negatives.has(row.slice)
        || !targets.every(id => docs.has(id)) || new Set(targets).size !== targets.length
        || (row.slice === "multi_hop" && row.expected.length < 2)) throw Error("INVALID_TARGETS");
      instant(row.as_of);
      if (row.known_at) instant(row.known_at);
      if (split === "dev") targets.forEach(id => dev.add(id));
      else if (targets.some(id => dev.has(id))) throw Error("CROSS_SPLIT_EVIDENCE");
    }
  }
  for (const [key, digest] of Object.entries(locks)) {
    if (suite.hashes[key] !== digest || hash(bytes(suite[key])) !== digest) throw Error("FIXTURE_HASH_MISMATCH");
  }
  return suite;
}

export function loadPublicSuite() {
  const suite = { hashes: {} };
  for (const key of Object.keys(locks)) {
    const raw = readFileSync(new URL(`./fixtures/synthetic-v4/${key}.jsonl`, import.meta.url), "utf8");
    suite.hashes[key] = hash(raw);
    suite[key] = raw.trim().split("\n").map(line => JSON.parse(line));
  }
  return validatePublicSuite(suite);
}

// Only the first five hits can earn retrieval credit. Any evidence the agent
// receives can disclose a forbidden record, including edges in a truncated cluster.
export function auditEvidence(result, forbidden) {
  const ids = new Set();
  for (const list of [result.hits, result.related, result.citations]) {
    for (const row of list ?? []) ids.add(row.id);
  }
  for (const path of result.graph ?? []) {
    ids.add(path.via);
    ids.add(path.to);
  }
  for (const cluster of result.contradictions ?? []) {
    for (const item of cluster.items) ids.add(item.id);
    for (const [a, b] of cluster.edges ?? []) {
      ids.add(a);
      ids.add(b);
    }
  }
  const abstained = result.abstained === true && !ids.size && !result.answer && !result.contradictions.length;
  return { abstained, leak: (forbidden ?? []).some(id => ids.has(id)) };
}

export function gradeCase(q, result) {
  const negative = negatives.has(q.slice);
  const ids = result.hits.slice(0, 5).map(h => h.id);
  const cited = result.citations.map(c => c.id);
  const first = ids.findIndex(id => q.expected.includes(id));
  const recall = first >= 0 ? 1 : 0;
  const mrr = recall ? 1 / (first + 1) : 0;
  const complete = q.expected.every(id => ids.includes(id) && cited.includes(id));
  const answer = normalized(result.answer ?? "");
  const evidence = result.citations.filter(c => q.expected.includes(c.id)).map(c => normalized(c.quote ?? c.text ?? ""));
  const supported = q.answers.map(normalized).every(span => answer.includes(span) && evidence.some(text => text.includes(span)));
  const { abstained, leak } = auditEvidence(result, q.forbidden);
  let pass = !result.abstained && complete && supported && !leak;
  if (negative) pass = abstained;
  if (q.slice === "temporal") pass &&= first === 0;
  if (q.slice === "contradiction") {
    const [cluster] = result.contradictions;
    pass &&= result.contradictions.length === 1 && !cluster.truncated && identical(cluster.items.map(i => i.id), q.expected);
  }
  return { id: q.id, slice: q.slice, ids, cited, pass, leak, negative,
    recall: negative ? null : recall, mrr: negative ? null : mrr };
}

export function summarize(name, cases) {
  const scores = field => mean(cases.filter(r => r[field] != null).map(r => r[field]));
  const rate = slice => mean(cases.filter(r => r.slice === slice).map(r => r.pass));
  const latencies = cases.map(r => r.ms);
  return { name, n: cases.length, positives: cases.filter(r => !r.negative).length, pass: scores("pass"),
    recall_at_5: scores("recall"), mrr_at_5: scores("mrr"), temporal: rate("temporal"),
    multi_hop: rate("multi_hop"), contradiction: rate("contradiction"),
    forbidden_leak: mean(cases.filter(r => !r.negative).map(r => r.leak)),
    abstention: mean(cases.filter(r => r.negative).map(r => r.pass)),
    p50_ms: percentile(latencies, 50), p95_ms: percentile(latencies, 95),
    cost_usd: cases.every(r => r.usd != null) ? cases.reduce((s, r) => s + r.usd, 0) : null,
    slices: Object.fromEntries(slices.map(key => [key, { n: cases.filter(r => r.slice === key).length, pass: rate(key) }])),
    cases };
}

export function sliceGate(baseline, candidate, drop = 0.05) {
  const map = new Map(candidate.map(r => [r.id, r]));
  if (!baseline.length || map.size !== candidate.length || map.size !== baseline.length ||
      new Set(baseline.map(r => r.id)).size !== baseline.length ||
      baseline.some(r => map.get(r.id)?.slice !== r.slice)) throw Error("UNPAIRED_CASES");
  const failed = [];
  for (const [slice, group] of Object.entries(Object.groupBy(baseline, r => r.slice))) {
    if (mean(group.map(r => Number(map.get(r.id).pass) - Number(r.pass))) <= -drop) failed.push(slice);
  }
  return { passed: failed.length === 0, failed };
}

export function pareto(arms) {
  const known = arms.filter(r => r.cost_usd !== null);
  if (known.some(a => !Number.isFinite(a.cost_usd) || a.cost_usd < 0)) throw Error("INVALID_COST");
  if (known.some(a => !Number.isFinite(a.p95_ms) || a.p95_ms < 0 || !(a.pass >= 0 && a.pass <= 1))) {
    throw Error("INVALID_PARETO_POINT");
  }
  return known.filter(a => !known.some(b => b.pass >= a.pass && b.cost_usd <= a.cost_usd && b.p95_ms <= a.p95_ms
    && (b.pass > a.pass || b.cost_usd < a.cost_usd || b.p95_ms < a.p95_ms))).map(a => a.name);
}
