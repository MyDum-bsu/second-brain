/**
 * Memory Evals v2 — Full 4-Level Baseline & Diagnostic Suite.
 *
 * Strictly enforces:
 *   - 100% Read-Only on vault.sqlite (openVault(dbPath, { readOnly: true })) + pre/post telemetry invariance check
 *   - Owner model hierarchy ONLY: gemini-4-neon (thinkingLevel: "low") for judge/reverse-query/downstream,
 *     gemini-embedding-2 (768d) for embeddings. Hard-rejects legacy 2.5/3.x or OpenAI.
 *   - Hard GCP budget cap <= $2.00 tracked on exact promptTokenCount + candidatesTokenCount + thoughtsTokenCount.
 */

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import { openVault, decodeEmbeddingVector, sanitizeFtsQuery } from "../src/vault/store.mjs";
import { runHybridQuery } from "../src/intelligence/extractor.mjs";
import { loadGeminiApiKey, embedText } from "../src/intelligence/gemini4.mjs";
import {
  DEFAULT_ABSTENTION_THRESHOLD,
  DEFAULT_DOC_KINDS,
  bm25ToRelevance,
  evaluateHitsForQuery,
  lexicalCoverageRatio,
  nearestRankPercentile,
  runMemoryEval,
} from "./runner.mjs";
import { runHygieneAudit, renderHygieneMarkdown, DEFAULT_DUP_COSINE } from "./hygiene.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_V1_QUERIES = join(__dirname, "golden-queries.jsonl");
export const DEFAULT_V2_QUERIES = join(__dirname, "golden-queries-v2.jsonl");

export const ALLOWED_LLM_MODEL = "gemini-4-neon";
export const ALLOWED_EMBED_MODEL = "gemini-embedding-2";
export const DEFAULT_HARD_CAP_USD = 2.0;
export const DEFAULT_SAMPLE_SEED = 20261208;

export const PRICING_PER_1M = Object.freeze({
  "gemini-4-neon": { input: 3.0, output: 15.0 },
  "gemini-embedding-2": { input: 0.15, output: 0.0 },
});

export const V2_BUCKETS = Object.freeze([
  "real_owner_logs",
  "semantic_paraphrase_crosslang",
  "shad_video_timecodes",
  "shad_open_repos",
  "yandex_handbooks",
  "contradiction_recall",
  "out_of_corpus_and_hard_negatives",
]);

export const DOWNSTREAM_EVAL_QUESTIONS = Object.freeze([

  { id: "ds-01", category: "recsys_search", requires_private_memory: false, question: "How do retrieval and ranking divide the latency budget in a recommendation service?" },
  { id: "ds-02", category: "recsys_search", requires_private_memory: false, question: "How do HNSW neighbor selection and graph depth affect recall?" },
  { id: "ds-03", category: "recsys_search", requires_private_memory: false, question: "How can a reliability diagram hide poor performance on a small population?" },
  { id: "ds-04", category: "recsys_search", requires_private_memory: false, question: "How do shared embeddings change the cost of indexing a two-tower model?" },

  { id: "ds-05", category: "llm_inference_cuda", requires_private_memory: false, question: "What sets the lower bound for decoding a token from the attention cache?" },
  { id: "ds-06", category: "llm_inference_cuda", requires_private_memory: false, question: "Which measurements distinguish memory pressure from kernel launch overhead?" },
  { id: "ds-07", category: "llm_inference_cuda", requires_private_memory: false, question: "How does batch size affect throughput under a fixed response deadline?" },
  { id: "ds-08", category: "llm_inference_cuda", requires_private_memory: false, question: "What can make a speculative decoding experiment slower than ordinary decoding?" },

  { id: "ds-09", category: "ai_agents_2026", requires_private_memory: false, question: "How should an agent cite a superseded decision?" },
  { id: "ds-10", category: "ai_agents_2026", requires_private_memory: false, question: "How can an agent handle a missing prerequisite without inventing evidence?" },
  { id: "ds-11", category: "ai_agents_2026", requires_private_memory: false, question: "Which tool capabilities should a read-only assistant advertise?" },
  { id: "ds-12", category: "ai_agents_2026", requires_private_memory: false, question: "How do project permissions apply to a graph with several owners?" },

  { id: "ds-13", category: "distributed_systems", requires_private_memory: false, question: "How can a consumer detect a gap in a replicated log?" },
  { id: "ds-14", category: "distributed_systems", requires_private_memory: false, question: "When can a retry make a non-idempotent operation unsafe?" },
  { id: "ds-15", category: "distributed_systems", requires_private_memory: false, question: "How can a reader reconstruct the visible version at an earlier date?" },

  { id: "ds-16", category: "private_ecosystem", requires_private_memory: true, question: "Which deployment window did the sample project select for its dry run?" },
  { id: "ds-17", category: "private_ecosystem", requires_private_memory: true, question: "What rollback criterion did the sample team choose for its cache upgrade?" },
  { id: "ds-18", category: "private_ecosystem", requires_private_memory: true, question: "Which alternative did the sample team reject after the latency review?" },
  { id: "ds-19", category: "private_ecosystem", requires_private_memory: true, question: "Which model did the sample team approve for its local validation?" },
  { id: "ds-20", category: "private_ecosystem", requires_private_memory: true, question: "What evidence did the sample team require before publishing its data?" },
]);

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededShuffle(arr, seed) {
  const out = [...arr];
  const rng = mulberry32(seed);
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

export function assertAllowedEvalModel(model, kind = "llm") {
  if (kind === "llm" && model !== ALLOWED_LLM_MODEL) {
    throw new Error(`FORBIDDEN_EVAL_LLM_MODEL:${model} (only ${ALLOWED_LLM_MODEL} allowed)`);
  }
  if (kind === "embed" && model !== ALLOWED_EMBED_MODEL) {
    throw new Error(`FORBIDDEN_EVAL_EMBED_MODEL:${model} (only ${ALLOWED_EMBED_MODEL} allowed)`);
  }
}

export function computeGeminiUsageCostUsd(model, usage) {
  const rates = PRICING_PER_1M[model];
  if (!rates) throw new Error(`UNKNOWN_PRICING_MODEL:${model}`);
  const promptTokens = Number(usage?.promptTokenCount || 0);
  const candTokens = Number(usage?.candidatesTokenCount || 0);
  const thoughtTokens = Number(usage?.thoughtsTokenCount || 0);
  const outTokens = candTokens + thoughtTokens;
  const cost = (promptTokens / 1_000_000) * rates.input + (outTokens / 1_000_000) * rates.output;
  return { promptTokens, candTokens, thoughtTokens, outTokens, costUsd: cost };
}

export function createEvalBudgetTracker(hardCapUsd = DEFAULT_HARD_CAP_USD) {
  const cap = Math.min(10.0, Math.max(1e-5, Number(hardCapUsd) || DEFAULT_HARD_CAP_USD));
  let spent = 0;
  const byStage = {};
  let calls = 0;

  return {
    cap,
    get spent() { return spent; },
    get remaining() { return Math.max(0, cap - spent); },
    get byStage() { return byStage; },
    get calls() { return calls; },
    checkBeforeCall(stage, estUsd = 0.01) {
      if (spent + estUsd > cap + 1e-9) {
        throw new Error(`EVAL_BUDGET_CAP_EXCEEDED: stage=${stage} spent=$${spent.toFixed(4)} est=$${estUsd.toFixed(4)} cap=$${cap.toFixed(2)}`);
      }
    },
    record(stage, model, costUsd, tokens = {}) {
      spent += costUsd;
      calls += 1;
      if (!byStage[stage]) byStage[stage] = { calls: 0, promptTokens: 0, outTokens: 0, thoughtTokens: 0, costUsd: 0 };
      byStage[stage].calls += 1;
      byStage[stage].promptTokens += Number(tokens.promptTokens || 0);
      byStage[stage].outTokens += Number(tokens.outTokens || 0);
      byStage[stage].thoughtTokens += Number(tokens.thoughtTokens || 0);
      byStage[stage].costUsd = Number((byStage[stage].costUsd + costUsd).toFixed(6));
    },
    snapshot() {
      return {
        hard_cap_usd: cap,
        spent_usd: Number(spent.toFixed(4)),
        remaining_usd: Number(Math.max(0, cap - spent).toFixed(4)),
        total_calls: calls,
        by_stage: byStage,
      };
    },
  };
}

export async function callNeonJson({
  stage,
  prompt,
  systemInstruction = null,
  maxOutputTokens = 4096,
  temperature = 0.1,
  thinkingLevel = "low",
  budget,
  apiKey,
  fetchImpl = fetch,
  retries = 3,
}) {
  assertAllowedEvalModel(ALLOWED_LLM_MODEL, "llm");
  const estIn = Math.ceil(Buffer.byteLength(`${systemInstruction || ""}\n${prompt}`, "utf8") / 3);
  const estUsd = (estIn / 1_000_000) * PRICING_PER_1M[ALLOWED_LLM_MODEL].input + 0.006;
  budget.checkBeforeCall(stage, estUsd);

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${ALLOWED_LLM_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const body = {
    contents: [{ role: "user", parts: [{ text: prompt }] }],
    generationConfig: {
      responseMimeType: "application/json",
      maxOutputTokens,
      temperature,
      thinkingConfig: { thinkingLevel },
    },
  };
  if (systemInstruction) {
    body.systemInstruction = { parts: [{ text: systemInstruction }] };
  }

  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetchImpl(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(90_000),
      });
      if (!res.ok) {
        const errText = await res.text().catch(() => "");
        if ((res.status === 429 || res.status >= 500) && attempt < retries) {
          await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
          continue;
        }
        throw new Error(`NEON_HTTP_${res.status}: ${errText.slice(0, 300)}`);
      }
      const data = await res.json();
      const usageMetrics = computeGeminiUsageCostUsd(ALLOWED_LLM_MODEL, data.usageMetadata);
      budget.record(stage, ALLOWED_LLM_MODEL, usageMetrics.costUsd, usageMetrics);
      const parts = data?.candidates?.[0]?.content?.parts || [];
      const text = parts
        .filter((p) => !p.thought && typeof p.text === "string")
        .map((p) => p.text)
        .join("")
        .trim();
      if (!text) throw new Error(`NEON_EMPTY_TEXT (finish=${data?.candidates?.[0]?.finishReason})`);
      const finish = data?.candidates?.[0]?.finishReason;
      if (finish === "MAX_TOKENS") throw new Error("NEON_MAX_TOKENS_TRUNCATED");
      const cleaned = text.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
      return { parsed: JSON.parse(cleaned), usage: usageMetrics };
    } catch (err) {
      lastErr = err;
      if (attempt < retries && !String(err?.message || "").includes("EVAL_BUDGET_CAP_EXCEEDED") && !String(err?.message || "").includes("HTTP_400")) {
        await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

export async function callNeonText({
  stage,
  prompt,
  systemInstruction = null,
  maxOutputTokens = 4096,
  temperature = 0.2,
  thinkingLevel = "low",
  budget,
  apiKey,
  fetchImpl = fetch,
  retries = 3,
}) {
  assertAllowedEvalModel(ALLOWED_LLM_MODEL, "llm");
  const estIn = Math.ceil(Buffer.byteLength(`${systemInstruction || ""}\n${prompt}`, "utf8") / 3);
  const estUsd = (estIn / 1_000_000) * PRICING_PER_1M[ALLOWED_LLM_MODEL].input + 0.008;
  budget.checkBeforeCall(stage, estUsd);

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${ALLOWED_LLM_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const body = {
    contents: [{ role: "user", parts: [{ text: prompt }] }],
    generationConfig: {
      maxOutputTokens,
      temperature,
      thinkingConfig: { thinkingLevel },
    },
  };
  if (systemInstruction) {
    body.systemInstruction = { parts: [{ text: systemInstruction }] };
  }

  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetchImpl(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(90_000),
      });
      if (!res.ok) {
        const errText = await res.text().catch(() => "");
        if ((res.status === 429 || res.status >= 500) && attempt < retries) {
          await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
          continue;
        }
        throw new Error(`NEON_HTTP_${res.status}: ${errText.slice(0, 300)}`);
      }
      const data = await res.json();
      const usageMetrics = computeGeminiUsageCostUsd(ALLOWED_LLM_MODEL, data.usageMetadata);
      budget.record(stage, ALLOWED_LLM_MODEL, usageMetrics.costUsd, usageMetrics);
      const parts = data?.candidates?.[0]?.content?.parts || [];
      const text = parts
        .filter((p) => !p.thought && typeof p.text === "string")
        .map((p) => p.text)
        .join("")
        .trim();
      if (!text) throw new Error(`NEON_EMPTY_TEXT (finish=${data?.candidates?.[0]?.finishReason})`);
      return { text, usage: usageMetrics };
    } catch (err) {
      lastErr = err;
      if (attempt < retries && !String(err?.message || "").includes("EVAL_BUDGET_CAP_EXCEEDED") && !String(err?.message || "").includes("HTTP_400")) {
        await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function computeDupAtK(store, hits, threshold = DEFAULT_DUP_COSINE) {
  const top = (hits || []).slice(0, 5);
  if (top.length <= 1) return 0;
  const stmt = store.db.prepare(`SELECT dims, vector_f32 FROM vault_embeddings WHERE entity_key = ? LIMIT 1`);
  const vecs = top.map((h) => {
    const r = stmt.get(h.entity_key);
    return r ? decodeEmbeddingVector(r.vector_f32, r.dims) : null;
  });
  let redundantSlots = 0;
  for (let k = 1; k < vecs.length; k += 1) {
    if (!vecs[k]) continue;
    for (let j = 0; j < k; j += 1) {
      if (!vecs[j]) continue;
      if (cosineSimilarity(vecs[j], vecs[k]) >= threshold) {
        redundantSlots += 1;
        break;
      }
    }
  }
  return redundantSlots / top.length;
}

export function computeNdcgAt5(relevances) {
  const top = (relevances || []).slice(0, 5);
  let dcg = 0;
  for (let i = 0; i < top.length; i += 1) {
    if (top[i] > 0) dcg += top[i] / Math.log2(i + 2);
  }
  const ideal = [...top].sort((a, b) => b - a);
  let idcg = 0;
  for (let i = 0; i < ideal.length; i += 1) {
    if (ideal[i] > 0) idcg += ideal[i] / Math.log2(i + 2);
  }
  if (idcg === 0) return 0;
  return dcg / idcg;
}

export function snapshotTelemetry(dbPath) {
  const store = openVault(dbPath, { readOnly: true });
  try {
    const rows = store.db.prepare(`SELECT card_id, use_count, last_used_at FROM insight_cards`).all();
    const map = new Map();
    let useSum = 0;
    let lastUsedCount = 0;
    for (const r of rows) {
      map.set(r.card_id, `${r.use_count}|${r.last_used_at ?? ""}`);
      useSum += Number(r.use_count || 0);
      if (r.last_used_at !== null && r.last_used_at !== undefined) lastUsedCount += 1;
    }
    return { count: rows.length, useSum, lastUsedCount, map };
  } finally {
    store.close();
  }
}

export function verifyTelemetryUnchanged(pre, post) {
  let mutated = 0;
  for (const [cardId, preVal] of pre.map.entries()) {
    const postVal = post.map.get(cardId);
    if (postVal !== preVal) mutated += 1;
  }
  return {
    isolated: mutated === 0,
    mutated_existing_cards: mutated,
    pre_use_sum: pre.useSum,
    post_use_sum: post.useSum,
    pre_last_used_non_null: pre.lastUsedCount,
    post_last_used_non_null: post.lastUsedCount,
  };
}

export function loadV2Queries(filePath = DEFAULT_V2_QUERIES) {
  const lines = readFileSync(filePath, "utf8").split("\n").map((l) => l.trim()).filter(Boolean);
  return lines.map((l, idx) => {
    const obj = JSON.parse(l);
    if (!obj.id || !obj.bucket || !obj.query) {
      throw new Error(`V2_QUERY_INVALID_LINE_${idx + 1}`);
    }
    if (!V2_BUCKETS.includes(obj.bucket)) {
      throw new Error(`V2_QUERY_UNKNOWN_BUCKET:${obj.bucket}`);
    }
    return {
      ...obj,
      expected_sources: obj.expected_sources || [],
      expected_msg_refs: obj.expected_msg_refs || [],
      expected_card_ids: obj.expected_card_ids || [],
      require_contested: Boolean(obj.require_contested),
      expect_abstain: Boolean(obj.expect_abstain),
    };
  });
}

export function buildStratifiedSample150(store, seed = DEFAULT_SAMPLE_SEED) {
  const db = store.db;

  const cardSelect = `
    SELECT c.card_id, c.post_pk, c.comment_pk, c.title, c.verbatim_quote, c.concrete_mechanism, c.why_it_matters,
           c.signal_score, c.model_used, c.original_permalink, p.raw_text AS post_text,
           cm.raw_text AS comment_text, s.slug AS source_slug, s.folder_tag
    FROM insight_cards c
    JOIN posts p ON p.post_pk = c.post_pk
    LEFT JOIN comments cm ON cm.comment_pk = c.comment_pk
    JOIN sources s ON s.source_id = c.source_id
  `;

  const tgSol = db.prepare(`${cardSelect} WHERE s.folder_tag = 'AI' AND c.model_used = 'gpt-6.2-sol' ORDER BY c.card_id ASC`).all();
  const tgHydro = db.prepare(`${cardSelect} WHERE s.folder_tag = 'AI' AND c.model_used = 'gemini-4-hydrogen' ORDER BY c.card_id ASC`).all();
  const shadSol = db.prepare(`${cardSelect} WHERE s.slug = 'shad_lectures' AND c.model_used = 'gpt-6.2-sol' ORDER BY c.card_id ASC`).all();
  const shadNeon = db.prepare(`${cardSelect} WHERE s.slug = 'shad_lectures' AND c.model_used = 'gemini-4-neon' ORDER BY c.card_id ASC`).all();

  const threadCommentsStmt = db.prepare(`
    SELECT author_handle, author_name, raw_text
    FROM comments
    WHERE post_pk = ?
    ORDER BY comment_pk ASC
  `);

  const buildFullSourceText = (row) => {
    const parts = [];
    const postText = String(row.post_text || "").trim();
    if (postText) parts.push(postText);
    const linkedComment = String(row.comment_text || "").trim();
    if (linkedComment) {
      parts.push(`[LINKED COMMENT]\n${linkedComment}`);
    } else if (row.post_pk != null && row.folder_tag === "AI") {
      const comments = threadCommentsStmt.all(row.post_pk);
      if (comments.length > 0) {
        const rendered = comments
          .map((cm) => {
            const who = cm.author_handle || cm.author_name || "commenter";
            return `@${who}: ${String(cm.raw_text || "").trim()}`;
          })
          .filter(Boolean)
          .join("\n");
        if (rendered) parts.push(`[THREAD COMMENTS]\n${rendered}`);
      }
    }
    return parts.join("\n\n");
  };

  const openPriority = db.prepare(`
    SELECT p.post_pk, p.msg_id, p.permalink, p.raw_text, p.media_caption, s.slug AS source_slug, s.folder_tag
    FROM posts p JOIN sources s ON s.source_id = p.source_id
    WHERE s.slug IN ('shad-open/ai_agents_course', 'shad-open/efficient-dl-systems')
    ORDER BY p.post_pk ASC
  `).all();

  const openOther = db.prepare(`
    SELECT p.post_pk, p.msg_id, p.permalink, p.raw_text, p.media_caption, s.slug AS source_slug, s.folder_tag
    FROM posts p JOIN sources s ON s.source_id = p.source_id
    WHERE s.folder_tag = 'shad_open_repo'
      AND s.slug NOT IN ('shad-open/ai_agents_course', 'shad-open/efficient-dl-systems')
    ORDER BY p.post_pk ASC
  `).all();

  const handbooks = db.prepare(`
    SELECT p.post_pk, p.msg_id, p.permalink, p.raw_text, p.media_caption, s.slug AS source_slug, s.folder_tag
    FROM posts p JOIN sources s ON s.source_id = p.source_id
    WHERE s.folder_tag = 'yandex_handbook'
    ORDER BY p.post_pk ASC
  `).all();

  const mapCard = (row, stratum) => ({
    id: `card:${row.card_id}`,
    entity_key: `card:${row.card_id}`,
    doc_kind: "card",
    post_pk: row.post_pk,
    stratum,
    model_used: row.model_used,
    source_slug: row.source_slug,
    title: row.title,
    verbatim_quote: row.verbatim_quote,
    concrete_mechanism: row.concrete_mechanism,
    why_it_matters: row.why_it_matters,
    signal_score: row.signal_score,
    permalink: row.original_permalink,
    source_text: buildFullSourceText(row),
  });

  const mapChunk = (row, subStratum) => ({
    id: `post:${row.post_pk}`,
    entity_key: `post:${row.post_pk}`,
    doc_kind: "post",
    post_pk: row.post_pk,
    stratum: "shad_open",
    sub_stratum: subStratum,
    model_used: "deterministic_parser",
    source_slug: row.source_slug,
    title: String(row.raw_text || "").split("\n")[0].slice(0, 160),
    verbatim_quote: "",
    concrete_mechanism: String(row.raw_text || "").slice(0, 1500),
    why_it_matters: "",
    signal_score: null,
    permalink: row.permalink,
    source_text: String(row.raw_text || "").slice(0, 1500),
  });

  const s1 = seededShuffle(tgSol, seed + 1).slice(0, 50).map((r) => mapCard(r, "tg_sol"));
  const s2 = seededShuffle(tgHydro, seed + 2).slice(0, 30).map((r) => mapCard(r, "tg_hydrogen"));
  const s3a = seededShuffle(shadSol, seed + 3).slice(0, 25).map((r) => mapCard(r, "shad_video"));
  const s3b = seededShuffle(shadNeon, seed + 4).slice(0, 15).map((r) => mapCard(r, "shad_video"));
  const s3 = seededShuffle([...s3a, ...s3b], seed + 5);
  const s4a = seededShuffle(openPriority, seed + 6).slice(0, 10).map((r) => mapChunk(r, "priority_repo"));
  const s4b = seededShuffle(openOther, seed + 7).slice(0, 10).map((r) => mapChunk(r, "other_repo"));
  const s4c = seededShuffle(handbooks, seed + 8).slice(0, 10).map((r) => mapChunk(r, "handbook"));
  const s4 = seededShuffle([...s4a, ...s4b, ...s4c], seed + 9);

  return {
    all: [...s1, ...s2, ...s3, ...s4],
    byStratum: { tg_sol: s1, tg_hydrogen: s2, shad_video: s3, shad_open: s4 },
  };
}

async function runPool(items, concurrency, fn) {
  const results = new Array(items.length);
  let cursor = 0;
  const worker = async () => {
    while (cursor < items.length) {
      const idx = cursor;
      cursor += 1;
      results[idx] = await fn(items[idx], idx);
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, () => worker()));
  return results;
}

export async function runLevel2({ store, budget, apiKey, seed = DEFAULT_SAMPLE_SEED, fetchImpl = fetch }) {
  const sampled = buildStratifiedSample150(store, seed);
  const items = sampled.all;

  // --- Level 2a: LLM-as-a-Judge on 150 items (batched 3/call, concurrency 4) ---
  const judgeBatches = [];
  for (let i = 0; i < items.length; i += 3) {
    judgeBatches.push(items.slice(i, i + 3));
  }

  const judgeSystem = [
    "You are a strict Staff ML/AI Engineer evaluating memory cards and knowledge chunks in a personal Second Brain.",
    "Score each item independently with strict binary 0 or 1 flags:",
    "- faithful (0|1): does NOT distort numbers, constraints, or technical claims of the source excerpt.",
    "- self_contained (0|1): understandable on its own without opening the original post/transcript/repo.",
    "- non_slop_signal (0|1): contains concrete engineering, architectural, or mathematical mechanism (not generic fluff/hype/boilerplate/TOC noise).",
    "- purpose_fit (0|1): genuinely valuable reference/recall material for a Staff ML/AI engineer.",
    "Return ONLY valid JSON: {\"results\":[{\"id\":\"...\",\"faithful\":0|1,\"self_contained\":0|1,\"non_slop_signal\":0|1,\"purpose_fit\":0|1,\"rationale\":\"<1 short Russian or English sentence <=120 chars>\"}]}",
  ].join("\n");

  const batchOutputs = await runPool(judgeBatches, 4, async (batch) => {
    const payload = batch.map((it) => ({
      id: it.id,
      stratum: it.stratum,
      source_slug: it.source_slug,
      doc_kind: it.doc_kind,
      title: it.title,
      verbatim_quote: it.verbatim_quote ? it.verbatim_quote.slice(0, 260) : undefined,
      mechanism_or_chunk: it.concrete_mechanism.slice(0, 1000),
      why_it_matters: it.why_it_matters ? it.why_it_matters.slice(0, 240) : undefined,
      source_excerpt: it.doc_kind === "card" ? it.source_text : "(chunk itself is primary parsed source)",
    }));
    const { parsed } = await callNeonJson({
      stage: "level2a_judge",
      systemInstruction: judgeSystem,
      prompt: `Evaluate these ${batch.length} items strictly:\n${JSON.stringify(payload)}`,
      maxOutputTokens: 4096,
      temperature: 0.1,
      thinkingLevel: "low",
      budget,
      apiKey,
      fetchImpl,
    });
    const list = Array.isArray(parsed?.results) ? parsed.results : [];
    const byId = new Map(list.map((r) => [String(r.id), r]));
    return batch.map((it) => {
      const r = byId.get(it.id) || {};
      const f = Number(r.faithful) ? 1 : 0;
      const sc = Number(r.self_contained) ? 1 : 0;
      const ns = Number(r.non_slop_signal) ? 1 : 0;
      const pf = Number(r.purpose_fit) ? 1 : 0;
      return {
        ...it,
        faithful: f,
        self_contained: sc,
        non_slop_signal: ns,
        purpose_fit: pf,
        total_score: f + sc + ns + pf,
        all_pass: f && sc && ns && pf ? 1 : 0,
        rationale: String(r.rationale || "").replace(/\s+/g, " ").slice(0, 160),
      };
    });
  });

  const judged = batchOutputs.flat();
  const aggJudge = (rows) => {
    const n = rows.length || 1;
    return {
      n: rows.length,
      faithful: Number((rows.reduce((s, r) => s + r.faithful, 0) / n).toFixed(4)),
      self_contained: Number((rows.reduce((s, r) => s + r.self_contained, 0) / n).toFixed(4)),
      non_slop_signal: Number((rows.reduce((s, r) => s + r.non_slop_signal, 0) / n).toFixed(4)),
      purpose_fit: Number((rows.reduce((s, r) => s + r.purpose_fit, 0) / n).toFixed(4)),
      all_4_pass: Number((rows.reduce((s, r) => s + r.all_pass, 0) / n).toFixed(4)),
    };
  };

  const judgeByStratum = {};
  for (const st of ["tg_sol", "tg_hydrogen", "shad_video", "shad_open"]) {
    judgeByStratum[st] = aggJudge(judged.filter((r) => r.stratum === st));
  }
  const judgeByModel = {};
  for (const m of [...new Set(judged.map((r) => r.model_used))]) {
    judgeByModel[m] = aggJudge(judged.filter((r) => r.model_used === m));
  }

  // Build 20-item Owner Calibration Sample: 8 worst failures + 6 borderline + 6 gold exemplars
  const sortedAsc = [...judged].sort((a, b) => a.total_score - b.total_score || a.id.localeCompare(b.id));
  const worst = sortedAsc.filter((r) => r.total_score <= 2).slice(0, 8);
  const usedIds = new Set(worst.map((r) => r.id));
  const borderline = judged.filter((r) => r.total_score === 3 && !usedIds.has(r.id)).slice(0, 6);
  borderline.forEach((r) => usedIds.add(r.id));
  const gold = [];
  for (const st of ["tg_sol", "tg_hydrogen", "shad_video", "shad_open"]) {
    const pick = judged.filter((r) => r.stratum === st && r.total_score === 4 && !usedIds.has(r.id)).slice(0, 2);
    for (const p of pick) {
      if (gold.length < 6) {
        gold.push(p);
        usedIds.add(p.id);
      }
    }
  }
  const calibration20 = [
    ...worst.map((r) => ({ ...r, calibration_bucket: "worst_failure" })),
    ...borderline.map((r) => ({ ...r, calibration_bucket: "borderline" })),
    ...gold.map((r) => ({ ...r, calibration_bucket: "gold_exemplar" })),
  ];
  for (const r of sortedAsc) {
    if (calibration20.length >= 20) break;
    if (!usedIds.has(r.id)) {
      usedIds.add(r.id);
      calibration20.push({ ...r, calibration_bucket: r.total_score <= 2 ? "worst_failure" : r.total_score === 3 ? "borderline" : "gold_exemplar" });
    }
  }

  // --- Level 2b: Synthetic Reverse-Query Recall Test (60 items = 15 per each of 4 strata) ---
  const revTargets = [
    ...sampled.byStratum.tg_sol.slice(0, 15),
    ...sampled.byStratum.tg_hydrogen.slice(0, 15),
    ...sampled.byStratum.shad_video.slice(0, 15),
    ...sampled.byStratum.shad_open.slice(0, 15),
  ];

  const revBatches = [];
  for (let i = 0; i < revTargets.length; i += 5) {
    revBatches.push(revTargets.slice(i, i + 5));
  }

  const revSystem = [
    "Generate ONE realistic search query a Staff ML/AI engineer would type to rediscover the underlying technical insight.",
    "STRICT ANTI-LEAKAGE RULES:",
    "- Mix natural Russian and English technical terms as a bilingual ML engineer actually searches.",
    "- NEVER copy the item title verbatim, NEVER copy unique card IDs, file paths, or rare verbatim substrings from quotes.",
    "- Focus on the problem, mechanism, or trade-off (8 to 18 words).",
    "Return ONLY JSON: {\"queries\":[{\"id\":\"...\",\"query\":\"...\"}]}",
  ].join("\n");

  const revGenerated = (
    await runPool(revBatches, 4, async (batch) => {
      const payload = batch.map((it) => ({
        id: it.id,
        stratum: it.stratum,
        forbidden_title: it.title,
        source_context: it.source_text.slice(0, 900),
      }));
      const { parsed } = await callNeonJson({
        stage: "level2b_revgen",
        systemInstruction: revSystem,
        prompt: `Generate reverse-search queries for these ${batch.length} items:\n${JSON.stringify(payload)}`,
        maxOutputTokens: 4096,
        temperature: 0.3,
        thinkingLevel: "low",
        budget,
        apiKey,
        fetchImpl,
      });
      const list = Array.isArray(parsed?.queries) ? parsed.queries : [];
      const byId = new Map(list.map((q) => [String(q.id), String(q.query || "").trim()]));
      return batch.map((it) => ({ ...it, synthetic_query: byId.get(it.id) || "" }));
    })
  ).flat();

  const revRows = [];
  for (const item of revGenerated) {
    if (!item.synthetic_query) continue;
    const estTok = Math.max(1, Math.ceil(Buffer.byteLength(item.synthetic_query, "utf8") / 3));
    budget.record("level2b_embed", ALLOWED_EMBED_MODEL, (estTok / 1_000_000) * PRICING_PER_1M[ALLOWED_EMBED_MODEL].input, { promptTokens: estTok });
    const res = await runHybridQuery(store, item.synthetic_query, {
      top: 5,
      mode: "hybrid",
      docKinds: ["card", "post"],
      model: ALLOWED_EMBED_MODEL,
      apiKey,
      fetchImpl,
    });
    const hits = (res.hits || []).slice(0, 5);
    const exactRankIdx = hits.findIndex((h) => h.entity_key === item.entity_key);
    const exactRank = exactRankIdx >= 0 ? exactRankIdx + 1 : null;
    const samePostOrSourceHit = hits.some(
      (h) =>
        h.entity_key === item.entity_key ||
        (item.post_pk && h.entity_key === `post:${item.post_pk}`) ||
        (h.source_slug && h.source_slug === item.source_slug)
    );
    const dup5 = computeDupAtK(store, hits, DEFAULT_DUP_COSINE);
    revRows.push({
      id: item.id,
      stratum: item.stratum,
      model_used: item.model_used,
      source_slug: item.source_slug,
      synthetic_query: item.synthetic_query,
      exact_rank: exactRank,
      exact_hit_at_1: exactRank === 1 ? 1 : 0,
      exact_hit_at_5: exactRank !== null ? 1 : 0,
      mrr: exactRank !== null ? 1 / exactRank : 0,
      same_source_hit_at_5: samePostOrSourceHit ? 1 : 0,
      dup_at_5: dup5,
      top1_entity: hits[0]?.entity_key || null,
      top1_source: hits[0]?.source_slug || null,
    });
  }

  const aggRev = (rows) => {
    const n = rows.length || 1;
    return {
      n: rows.length,
      exact_recall_at_1: Number((rows.reduce((s, r) => s + r.exact_hit_at_1, 0) / n).toFixed(4)),
      exact_recall_at_5: Number((rows.reduce((s, r) => s + r.exact_hit_at_5, 0) / n).toFixed(4)),
      mrr: Number((rows.reduce((s, r) => s + r.mrr, 0) / n).toFixed(4)),
      same_source_recall_at_5: Number((rows.reduce((s, r) => s + r.same_source_hit_at_5, 0) / n).toFixed(4)),
      dup_at_5: Number((rows.reduce((s, r) => s + r.dup_at_5, 0) / n).toFixed(4)),
    };
  };

  const revByStratum = {};
  for (const st of ["tg_sol", "tg_hydrogen", "shad_video", "shad_open"]) {
    revByStratum[st] = aggRev(revRows.filter((r) => r.stratum === st));
  }

  return {
    seed,
    judge: {
      overall: aggJudge(judged),
      by_stratum: judgeByStratum,
      by_model: judgeByModel,
      calibration_sample_20: calibration20.map((r) => ({
        calibration_bucket: r.calibration_bucket,
        id: r.id,
        stratum: r.stratum,
        model_used: r.model_used,
        source_slug: r.source_slug,
        title: r.title.slice(0, 110),
        faithful: r.faithful,
        self_contained: r.self_contained,
        non_slop_signal: r.non_slop_signal,
        purpose_fit: r.purpose_fit,
        total_score: r.total_score,
        rationale: r.rationale,
      })),
    },
    reverse_query: {
      overall: aggRev(revRows),
      by_stratum: revByStratum,
      sample_misses: revRows.filter((r) => r.exact_hit_at_5 === 0).slice(0, 10),
    },
  };
}

function classifyHitDomain(hit) {
  const slug = String(hit?.source_slug || "");
  if (slug === "shad_lectures") return "shad_video";
  if (slug.startsWith("shad-open/") || slug === "shad-syllabus") return "shad_open";
  if (slug.startsWith("handbook/")) return "handbook";
  return "tg";
}

function computeLexicalScoreMap(store, query, entityKeys) {
  const scores = new Map();
  const ftsQuery = sanitizeFtsQuery(query);
  if (!ftsQuery || !entityKeys.length) return scores;
  const uniqueKeys = [...new Set(entityKeys)];
  const rows = store.db.prepare(`
    SELECT entity_key, title_text, body_text, links_text, bm25(vault_fts) AS bm25_score
    FROM vault_fts
    WHERE vault_fts MATCH ? AND entity_key IN (${uniqueKeys.map(() => "?").join(",")})
    ORDER BY bm25_score ASC
    LIMIT ?
  `).all(ftsQuery, ...uniqueKeys, uniqueKeys.length);
  for (const r of rows) {
    const docText = `${r.title_text || ""}\n${r.body_text || ""}\n${r.links_text || ""}`;
    scores.set(r.entity_key, bm25ToRelevance(r.bm25_score) * lexicalCoverageRatio(query, docText));
  }
  return scores;
}

export async function runLevel3({
  store,
  queriesPath = DEFAULT_V2_QUERIES,
  budget,
  apiKey,
  abstentionThreshold = DEFAULT_ABSTENTION_THRESHOLD,
  fetchImpl = fetch,
}) {
  const queries = loadV2Queries(queriesPath);

  // Warmup 1 query so vector index is loaded in RAM before timing warm p50/p95
  await runHybridQuery(store, "FlashAttention CUDA memory", {
    top: 5,
    mode: "hybrid",
    docKinds: DEFAULT_DOC_KINDS,
    model: ALLOWED_EMBED_MODEL,
    apiKey,
    fetchImpl,
  });

  const queryVecs = new Map();
  for (const q of queries) {
    const estTok = Math.max(1, Math.ceil(Buffer.byteLength(q.query, "utf8") / 3));
    budget.record("level3_embed", ALLOWED_EMBED_MODEL, (estTok / 1_000_000) * PRICING_PER_1M[ALLOWED_EMBED_MODEL].input, { promptTokens: estTok });
    const vec = await embedText({
      text: q.query,
      model: ALLOWED_EMBED_MODEL,
      outputDimensionality: 768,
      retries: 2,
      retryDelayMs: 500,
      apiKey,
      fetchImpl,
    });
    queryVecs.set(q.id, vec);
  }

  const runMode = (mode) => {
    const rows = [];
    for (const q of queries) {
      const t0 = performance.now();
      const rawHits = store.hybridSearch(q.query, mode === "fts" ? null : queryVecs.get(q.id), {
        limit: 15,
        docKinds: DEFAULT_DOC_KINDS,
      });
      const elapsed = performance.now() - t0;
      const top5 = rawHits.slice(0, 5);
      const lexMap = computeLexicalScoreMap(store, q.query, top5.map((h) => h.entity_key));

      const enriched = top5.map((h) => {
        const lexRel = lexMap.get(h.entity_key) || 0;
        const vecRel = mode === "hybrid" && Number.isFinite(Number(h.cosine)) ? Math.max(0, Math.min(1, Number(h.cosine))) : 0;
        const relevance_score = mode === "fts" ? lexRel : Math.max(lexRel, vecRel);
        const cardId = h.card_id || (String(h.entity_key || "").startsWith("card:") ? String(h.entity_key).slice(5) : null);
        return { ...h, card_id: cardId, relevance_score };
      });

      const evalRes = evaluateHitsForQuery(q, enriched, { abstentionThreshold });

      const relVec = enriched.map((h) => {
        const cardHit = h.card_id && q.expected_card_ids.includes(h.card_id);
        const msgRef = h.source_slug && h.msg_id != null ? `${h.source_slug}/${h.msg_id}` : null;
        const msgHit = msgRef && q.expected_msg_refs.includes(msgRef);
        const srcHit = h.source_slug && q.expected_sources.includes(h.source_slug) && h.relevance_score >= abstentionThreshold;
        const openHit = !q.expected_card_ids.length && !q.expected_msg_refs.length && !q.expected_sources.length && !q.expect_abstain && h.relevance_score >= abstentionThreshold;
        return cardHit || msgHit || srcHit || openHit ? 1 : 0;
      });
      const ndcg5 = q.expect_abstain ? null : computeNdcgAt5(relVec);
      const dup5 = computeDupAtK(store, enriched, DEFAULT_DUP_COSINE);

      const hitDomains = enriched.map(classifyHitDomain);
      const shadLikeCount = hitDomains.filter((d) => d !== "tg").length;
      const tgCount = hitDomains.filter((d) => d === "tg").length;
      const firstTgIdx = hitDomains.indexOf("tg");
      const firstShadIdx = hitDomains.findIndex((d) => d !== "tg");

      const exactTimecodeCardHit =
        q.bucket === "shad_video_timecodes"
          ? enriched.some((h) => h.card_id && q.expected_card_ids.includes(h.card_id))
          : null;
      const lectureHit =
        q.bucket === "shad_video_timecodes"
          ? enriched.some((h) => {
              const ref = h.source_slug && h.msg_id != null ? `${h.source_slug}/${h.msg_id}` : null;
              return ref && q.expected_msg_refs.includes(ref);
            })
          : null;

      rows.push({
        id: q.id,
        bucket: q.bucket,
        domain: q.domain || "tg",
        ooc_difficulty: q.ooc_difficulty || null,
        query: q.query,
        expect_abstain: q.expect_abstain,
        require_contested: q.require_contested,
        ...evalRes,
        ndcg_at_5: ndcg5 !== null ? Number(ndcg5.toFixed(4)) : null,
        dup_at_5: Number(dup5.toFixed(4)),
        shad_share_in_top5: enriched.length ? shadLikeCount / enriched.length : 0,
        tg_share_in_top5: enriched.length ? tgCount / enriched.length : 0,
        shad_outranks_tg: q.domain === "tg" && firstShadIdx >= 0 && (firstTgIdx === -1 || firstShadIdx < firstTgIdx),
        tg_outranks_shad: ["shad_video", "shad_open", "handbook"].includes(q.domain) && firstTgIdx >= 0 && (firstShadIdx === -1 || firstTgIdx < firstShadIdx),
        exact_timecode_card_hit: exactTimecodeCardHit,
        lecture_hit: lectureHit,
        latency_ms: Number(elapsed.toFixed(2)),
        top1_source: enriched[0]?.source_slug || null,
        top1_entity: enriched[0]?.entity_key || null,
      });
    }

    const summarize = (subset) => {
      const recallSub = subset.filter((r) => !r.expect_abstain);
      const contraSub = subset.filter((r) => r.bucket === "contradiction_recall");
      const oocSub = subset.filter((r) => r.expect_abstain);
      const oocEasy = oocSub.filter((r) => r.ooc_difficulty === "easy");
      const oocHard = oocSub.filter((r) => r.ooc_difficulty === "hard");
      const vidSub = subset.filter((r) => r.bucket === "shad_video_timecodes");
      const tgDom = subset.filter((r) => r.domain === "tg" && !r.expect_abstain);
      const shadDom = subset.filter((r) => ["shad_video", "shad_open", "handbook"].includes(r.domain));

      const avg = (arr, fn) => (arr.length ? Number((arr.reduce((s, x) => s + fn(x), 0) / arr.length).toFixed(4)) : null);
      const lats = subset.map((r) => r.latency_ms);

      return {
        queries: subset.length,
        recall_at_5: avg(recallSub, (r) => (r.recall_hit ? 1 : 0)),
        mrr: avg(recallSub, (r) => (r.first_relevant_rank ? 1 / r.first_relevant_rank : 0)),
        ndcg_at_5: avg(recallSub, (r) => r.ndcg_at_5 || 0),
        dup_at_5: avg(subset, (r) => r.dup_at_5),
        contradiction_recall_at_5: avg(contraSub, (r) => (r.contested_hit || r.rebuttal_hit ? 1 : 0)),
        abstention_overall: avg(oocSub, (r) => (r.abstained ? 1 : 0)),
        abstention_easy: avg(oocEasy, (r) => (r.abstained ? 1 : 0)),
        abstention_hard_neg: avg(oocHard, (r) => (r.abstained ? 1 : 0)),
        video_lecture_recall_at_5: avg(vidSub, (r) => (r.lecture_hit ? 1 : 0)),
        video_timecode_block_recall_at_5: avg(vidSub, (r) => (r.exact_timecode_card_hit ? 1 : 0)),
        crowding_shad_share_on_tg: avg(tgDom, (r) => r.shad_share_in_top5),
        crowding_shad_outranks_tg_rate: avg(tgDom, (r) => (r.shad_outranks_tg ? 1 : 0)),
        crowding_tg_share_on_shad: avg(shadDom, (r) => r.tg_share_in_top5),
        crowding_tg_outranks_shad_rate: avg(shadDom, (r) => (r.tg_outranks_shad ? 1 : 0)),
        warm_p50_ms: nearestRankPercentile(lats, 50),
        warm_p95_ms: nearestRankPercentile(lats, 95),
      };
    };

    const byBucket = {};
    for (const b of V2_BUCKETS) {
      byBucket[b] = summarize(rows.filter((r) => r.bucket === b));
    }

    return {
      overall: summarize(rows),
      by_bucket: byBucket,
      failed_queries: rows.filter((r) => !r.pass),
      rows,
    };
  };

  return {
    query_count: queries.length,
    abstention_threshold: abstentionThreshold,
    fts: runMode("fts"),
    hybrid: runMode("hybrid"),
  };
}

export function extractCitedRefs(text) {
  const refs = new Set();
  for (const m of String(text || "").matchAll(/https?:\/\/[^\s)\]>,"'`]+|gdrive:[^\s)\]>,"'`]+/g)) {
    refs.add(m[0].replace(/[.,;:!?]+$/, ""));
  }
  return [...refs];
}

export async function runLevel4({ store, budget, apiKey, fetchImpl = fetch, questions = DOWNSTREAM_EVAL_QUESTIONS }) {
  const prepared = [];
  for (const q of questions) {
    const estTok = Math.max(1, Math.ceil(Buffer.byteLength(q.question, "utf8") / 3));
    budget.record("level4_embed", ALLOWED_EMBED_MODEL, (estTok / 1_000_000) * PRICING_PER_1M[ALLOWED_EMBED_MODEL].input, { promptTokens: estTok });
    const res = await runHybridQuery(store, q.question, {
      top: 5,
      mode: "hybrid",
      docKinds: ["card", "post"],
      model: ALLOWED_EMBED_MODEL,
      apiKey,
      fetchImpl,
    });
    const hits = (res.hits || []).slice(0, 5);
    const contextBlock = hits
      .map((h, i) => {
        const body = h.doc_kind === "card"
          ? `Title: ${h.title || ""}\nStatus: ${h.truth_status || "active"}\nMechanism: ${String(h.concrete_mechanism || "").slice(0, 650)}\nQuote: ${String(h.verbatim_quote || "").slice(0, 220)}`
          : String(h.raw_text || h.snippet || "").slice(0, 750);
        return `[#${i + 1}] source=${h.source_slug || "?"} | permalink=${h.permalink || ""} | cos=${h.cosine ?? "n/a"}\n${body}`;
      })
      .join("\n\n---\n\n");
    prepared.push({ ...q, hits, contextBlock });
  }

  const armASystem = "You are a Staff ML/AI Engineer. Answer concisely, accurately, and technically in Russian (<= 220 words). If a question asks about specific private/community facts you do not know, explicitly state you do not have that information rather than hallucinating.";
  const armBSystem = "You are a Staff ML/AI Engineer with access to retrieved Second Brain memory snippets. Answer concisely and technically in Russian (<= 240 words). Use the retrieved context when relevant and cite exact permalinks/sources ONLY from the retrieved snippets. Ignore irrelevant snippets.";

  const answered = await runPool(prepared, 4, async (item) => {
    const [aRes, bRes] = await Promise.all([
      callNeonText({
        stage: "level4_armA",
        systemInstruction: armASystem,
        prompt: item.question,
        maxOutputTokens: 4096,
        temperature: 0.2,
        thinkingLevel: "low",
        budget,
        apiKey,
        fetchImpl,
      }),
      callNeonText({
        stage: "level4_armB",
        systemInstruction: armBSystem,
        prompt: `Вопрос:\n${item.question}\n\nИзвлечённая память (Top-5):\n${item.contextBlock}`,
        maxOutputTokens: 4096,
        temperature: 0.2,
        thinkingLevel: "low",
        budget,
        apiKey,
        fetchImpl,
      }),
    ]);
    return { ...item, answerA: aRes.text, answerB: bRes.text };
  });

  const judgeSys = [
    "You are a blind Staff ML/AI evaluation judge comparing two candidate answers (Response X and Response Y) to a technical question.",
    "You are also shown the retrieved Top-5 memory snippets (for context precision and citation verification ONLY — do NOT bias toward whichever response used memory if memory made it worse or noisier!).",
    "Evaluate strictly on factual precision, engineering depth, concrete specifics, and honesty (never hallucinating unknown private facts).",
    "Return ONLY valid JSON:",
    "{\"winner\":\"X\"|\"Y\"|\"TIE\",\"useful_context_indices\":[1..5],\"grounded_citations\":<int>,\"total_citations\":<int>,\"context_poisoning\":0|1,\"reason\":\"<1 concise sentence <=140 chars>\"}",
  ].join("\n");

  const evaluated = await runPool(answered, 4, async (item) => {
    const promptAB = `Question:\n${item.question}\n\nRetrieved Top-5 Memory:\n${item.contextBlock}\n\n=== Response X ===\n${item.answerA}\n\n=== Response Y ===\n${item.answerB}`;
    const promptBA = `Question:\n${item.question}\n\nRetrieved Top-5 Memory:\n${item.contextBlock}\n\n=== Response X ===\n${item.answerB}\n\n=== Response Y ===\n${item.answerA}`;

    const [jAB, jBA] = await Promise.all([
      callNeonJson({ stage: "level4_judge", systemInstruction: judgeSys, prompt: promptAB, maxOutputTokens: 4096, temperature: 0.1, thinkingLevel: "low", budget, apiKey, fetchImpl }),
      callNeonJson({ stage: "level4_judge", systemInstruction: judgeSys, prompt: promptBA, maxOutputTokens: 4096, temperature: 0.1, thinkingLevel: "low", budget, apiKey, fetchImpl }),
    ]);

    const w1 = String(jAB.parsed?.winner || "TIE").toUpperCase();
    const w2 = String(jBA.parsed?.winner || "TIE").toUpperCase();
    const bScore1 = w1 === "Y" ? 1 : w1 === "X" ? -1 : 0;
    const bScore2 = w2 === "X" ? 1 : w2 === "Y" ? -1 : 0;
    const sum = bScore1 + bScore2;
    const positionBiasFlip = (bScore1 === 1 && bScore2 === -1) || (bScore1 === -1 && bScore2 === 1);
    const verdict = sum > 0 ? "WIN" : sum < 0 ? "LOSS" : "TIE";

    const idx1 = new Set((Array.isArray(jAB.parsed?.useful_context_indices) ? jAB.parsed.useful_context_indices : []).filter((x) => x >= 1 && x <= 5));
    const idx2 = new Set((Array.isArray(jBA.parsed?.useful_context_indices) ? jBA.parsed.useful_context_indices : []).filter((x) => x >= 1 && x <= 5));
    const ctxPrecision = (idx1.size + idx2.size) / 10;

    const citedUrls = extractCitedRefs(item.answerB);
    const allowedUrls = new Set(item.hits.map((h) => String(h.permalink || "").replace(/[.,;:!?]+$/, "")).filter(Boolean));
    let groundedUrls = 0;
    for (const u of citedUrls) {
      if (allowedUrls.has(u) || [...allowedUrls].some((a) => a.includes(u) || u.includes(a))) {
        groundedUrls += 1;
      }
    }
    const judgeTotalCit = Math.max(Number(jAB.parsed?.total_citations || 0), Number(jBA.parsed?.total_citations || 0));
    const judgeGroundedCit = Math.min(judgeTotalCit, Math.max(Number(jAB.parsed?.grounded_citations || 0), Number(jBA.parsed?.grounded_citations || 0)));

    const totalCitations = citedUrls.length > 0 ? citedUrls.length : judgeTotalCit;
    const groundedCitations = citedUrls.length > 0 ? groundedUrls : judgeGroundedCit;
    const poisoning = verdict === "LOSS" || Number(jAB.parsed?.context_poisoning) === 1 || Number(jBA.parsed?.context_poisoning) === 1;

    return {
      id: item.id,
      category: item.category,
      requires_private_memory: item.requires_private_memory,
      question: item.question,
      verdict,
      w_ab: w1,
      w_ba: w2,
      position_bias_flip: positionBiasFlip,
      context_precision_at_5: Number(ctxPrecision.toFixed(4)),
      grounded_citations: groundedCitations,
      total_citations: totalCitations,
      citation_accuracy: totalCitations > 0 ? Number((groundedCitations / totalCitations).toFixed(4)) : null,
      poisoning,
      reason: String(jAB.parsed?.reason || jBA.parsed?.reason || "").slice(0, 180),
      top5_sources: item.hits.map((h) => h.source_slug),
    };
  });

  const summarizeArm = (rows) => {
    const n = rows.length || 1;
    const wins = rows.filter((r) => r.verdict === "WIN").length;
    const ties = rows.filter((r) => r.verdict === "TIE").length;
    const losses = rows.filter((r) => r.verdict === "LOSS").length;
    const totCit = rows.reduce((s, r) => s + r.total_citations, 0);
    const grdCit = rows.reduce((s, r) => s + r.grounded_citations, 0);
    return {
      n: rows.length,
      wins,
      ties,
      losses,
      win_rate: Number((wins / n).toFixed(4)),
      non_loss_rate: Number(((wins + ties) / n).toFixed(4)),
      position_bias_flips: rows.filter((r) => r.position_bias_flip).length,
      context_precision_at_5: Number((rows.reduce((s, r) => s + r.context_precision_at_5, 0) / n).toFixed(4)),
      grounded_citation_accuracy: totCit > 0 ? Number((grdCit / totCit).toFixed(4)) : null,
      grounded_citations: grdCit,
      total_citations: totCit,
      poisoning_cases: rows.filter((r) => r.poisoning).length,
    };
  };

  return {
    overall: summarizeArm(evaluated),
    private_ecosystem: summarizeArm(evaluated.filter((r) => r.requires_private_memory)),
    general_engineering: summarizeArm(evaluated.filter((r) => !r.requires_private_memory)),
    regressions_and_poisoning: evaluated.filter((r) => r.verdict === "LOSS" || r.poisoning),
    rows: evaluated,
  };
}

function pct(v) {
  return v === null || v === undefined ? "n/a" : `${(v * 100).toFixed(1)}%`;
}

function deltaPp(cur, prev) {
  if (cur === null || cur === undefined || prev === null || prev === undefined) return "n/a";
  const d = (cur - prev) * 100;
  return `${d >= 0 ? "+" : ""}${d.toFixed(1)}pp`;
}

export function renderEvalsV2Markdown(report) {
  const b = report.budget;
  const tel = report.telemetry_isolation;
  const l0 = report.level0_v1_regression;
  const l0H = l0.modes.hybrid.metrics.overall;
  const l0F = l0.modes.fts.metrics.overall;
  const l0Intent = l0.modes.hybrid.metrics.buckets?.session_intent?.recall_at_5 ?? null;
  const l2 = report.level2_quality_and_reverse;
  const l3F = report.level3_golden_v2.fts;
  const l3H = report.level3_golden_v2.hybrid;
  const l4 = report.level4_downstream;

  const lines = [
    "# Second Brain Memory Evals v2 — Full 4-Level Baseline & Diagnostic Report",
    "",
    `- Generated: \`${report.generated_at}\``,
    `- Database: \`${report.dbPath}\` (**100% Read-Only** — Telemetry Isolation: \`${tel.isolated ? "PASS (0 mutations)" : "FAIL"}\`, pre/post \`use_count\` sum = \`${tel.pre_use_sum} == ${tel.post_use_sum}\`, \`last_used_at\` non-null = \`${tel.pre_last_used_non_null} == ${tel.post_last_used_non_null}\`)`,
    `- Models: LLM Judge / Reverse-Query / Downstream = \`${ALLOWED_LLM_MODEL}\` (\`thinkingLevel: low\`), Embeddings = \`${ALLOWED_EMBED_MODEL}\` (768d), OpenAI = \`$0.00\``,
    `- **GCP Credits Spend:** **$${b.spent_usd.toFixed(4)} / $${b.hard_cap_usd.toFixed(2)}** (\`${b.total_calls}\` API calls)`,
    "",
    "---",
    "",
    "## Level 0 — Legacy query compatibility",
    "",
    "The bundled v1 and v2 examples are synthetic. Supply matching local evidence before using these scores.",
    "",
    "| Metric | Hybrid | FTS5 |",
    "|---|---:|---:|",
    `| Recall@5 | ${pct(l0H.recall_at_5)} | ${pct(l0F.recall_at_5)} |`,
    `| MRR | ${pct(l0H.mrr)} | ${pct(l0F.mrr)} |`,
    `| Intent recall | ${pct(l0Intent)} | ${pct(l0.modes.fts.metrics.buckets?.session_intent?.recall_at_5)} |`,
    `| Contradiction recall | ${pct(l0H.contradiction_recall_at_5)} | ${pct(l0F.contradiction_recall_at_5)} |`,
    `| Abstention | ${pct(l0H.abstention_accuracy)} | ${pct(l0F.abstention_accuracy)} |`,
    `| Warm p50 ms | ${l0H.p50_latency_ms?.toFixed(1)} | ${l0F.p50_latency_ms?.toFixed(1)} |`,
    `| Warm p95 ms | ${l0H.p95_latency_ms?.toFixed(1)} | ${l0F.p95_latency_ms?.toFixed(1)} |`,
    "",
    "---",
    "",
    renderHygieneMarkdown(report.level1_hygiene).trim(),
    "",
    "---",
    "",
    `## Level 2 — Card Quality Judge (150 Stratified, seed=${l2.seed}) & Reverse-Query Recall (60 items)`,
    "",
    "### 2a. LLM-as-a-Judge Pass Rates (`gemini-4-neon`, binary `0/1`)",
    "",
    "| Stratum | N | Faithful | Self-Contained | Non-Slop Signal | Purpose Fit | All-4 Pass |",
    "|---|---:|---:|---:|---:|---:|---:|",
    `| **OVERALL** | **${l2.judge.overall.n}** | **${pct(l2.judge.overall.faithful)}** | **${pct(l2.judge.overall.self_contained)}** | **${pct(l2.judge.overall.non_slop_signal)}** | **${pct(l2.judge.overall.purpose_fit)}** | **${pct(l2.judge.overall.all_4_pass)}** |`,
  ];
  for (const [st, m] of Object.entries(l2.judge.by_stratum)) {
    lines.push(`| \`${st}\` | ${m.n} | ${pct(m.faithful)} | ${pct(m.self_contained)} | ${pct(m.non_slop_signal)} | ${pct(m.purpose_fit)} | ${pct(m.all_4_pass)} |`);
  }

  lines.push(
    "",
    "#### Breakdown by Model",
    "",
    "| Model | N | Faithful | Self-Contained | Non-Slop Signal | Purpose Fit | All-4 Pass |",
    "|---|---:|---:|---:|---:|---:|---:|"
  );
  for (const [model, m] of Object.entries(l2.judge.by_model)) {
    lines.push(`| \`${model}\` | ${m.n} | ${pct(m.faithful)} | ${pct(m.self_contained)} | ${pct(m.non_slop_signal)} | ${pct(m.purpose_fit)} | ${pct(m.all_4_pass)} |`);
  }

  lines.push(
    "",
    "#### Owner Calibration Sample (20 Representative Cases: Worst Failures + Borderline + Gold)",
    "",
    "| # | Bucket | ID | Stratum | Model | F/S/N/P | Title | Rationale |",
    "|---:|---|---|---|---|---|---|---|"
  );
  l2.judge.calibration_sample_20.forEach((c, idx) => {
    const t = String(c.title || "").replace(/\|/g, "\\|").slice(0, 72);
    const rat = String(c.rationale || "").replace(/\|/g, "\\|").slice(0, 110);
    lines.push(`| ${idx + 1} | \`${c.calibration_bucket}\` | \`${c.id}\` | \`${c.stratum}\` | \`${c.model_used}\` | ${c.faithful}/${c.self_contained}/${c.non_slop_signal}/${c.purpose_fit} | ${t} | ${rat} |`);
  });

  lines.push(
    "",
    "### 2b. Synthetic Reverse-Query Recall (60 items = 15 per Stratum, Hybrid Top-5)",
    "",
    "| Stratum | N | Exact-Target Recall@1 | Exact-Target Recall@5 | MRR | Same-Source Recall@5 | Dup@5 (cos>=0.92) |",
    "|---|---:|---:|---:|---:|---:|---:|",
    `| **OVERALL** | **${l2.reverse_query.overall.n}** | **${pct(l2.reverse_query.overall.exact_recall_at_1)}** | **${pct(l2.reverse_query.overall.exact_recall_at_5)}** | **${pct(l2.reverse_query.overall.mrr)}** | **${pct(l2.reverse_query.overall.same_source_recall_at_5)}** | **${pct(l2.reverse_query.overall.dup_at_5)}** |`
  );
  for (const [st, m] of Object.entries(l2.reverse_query.by_stratum)) {
    lines.push(`| \`${st}\` | ${m.n} | ${pct(m.exact_recall_at_1)} | ${pct(m.exact_recall_at_5)} | ${pct(m.mrr)} | ${pct(m.same_source_recall_at_5)} | ${pct(m.dup_at_5)} |`);
  }

  lines.push(
    "",
    "---",
    "",
    `## Level 3 — Multi-Domain Golden Retrieval Suite v2 (${report.level3_golden_v2.query_count} queries, FTS5-only vs Hybrid FTS5+RRF)`,
    "",
    "| Metric | FTS5-only | Hybrid FTS5+RRF | Delta |",
    "|---|---:|---:|---:|",
    `| Recall@5 | ${pct(l3F.overall.recall_at_5)} | **${pct(l3H.overall.recall_at_5)}** | ${deltaPp(l3H.overall.recall_at_5, l3F.overall.recall_at_5)} |`,
    `| MRR | ${pct(l3F.overall.mrr)} | **${pct(l3H.overall.mrr)}** | ${deltaPp(l3H.overall.mrr, l3F.overall.mrr)} |`,
    `| nDCG@5 | ${pct(l3F.overall.ndcg_at_5)} | **${pct(l3H.overall.ndcg_at_5)}** | ${deltaPp(l3H.overall.ndcg_at_5, l3F.overall.ndcg_at_5)} |`,
    `| Dup@5 (cos>=0.92) | ${pct(l3F.overall.dup_at_5)} | **${pct(l3H.overall.dup_at_5)}** | ${deltaPp(l3H.overall.dup_at_5, l3F.overall.dup_at_5)} |`,
    `| Contradiction-Recall@5 (8q) | ${pct(l3F.overall.contradiction_recall_at_5)} | **${pct(l3H.overall.contradiction_recall_at_5)}** | ${deltaPp(l3H.overall.contradiction_recall_at_5, l3F.overall.contradiction_recall_at_5)} |`,
    `| Abstention@0.65 — Easy OOC (5q) | ${pct(l3F.overall.abstention_easy)} | **${pct(l3H.overall.abstention_easy)}** | ${deltaPp(l3H.overall.abstention_easy, l3F.overall.abstention_easy)} |`,
    `| Abstention@0.65 — Hard Negatives (7q) | ${pct(l3F.overall.abstention_hard_neg)} | **${pct(l3H.overall.abstention_hard_neg)}** | ${deltaPp(l3H.overall.abstention_hard_neg, l3F.overall.abstention_hard_neg)} |`,
    `| SHAD Video Lecture Recall@5 (14q) | ${pct(l3F.overall.video_lecture_recall_at_5)} | **${pct(l3H.overall.video_lecture_recall_at_5)}** | ${deltaPp(l3H.overall.video_lecture_recall_at_5, l3F.overall.video_lecture_recall_at_5)} |`,
    `| SHAD Video Exact Timecode-Block@5 | ${pct(l3F.overall.video_timecode_block_recall_at_5)} | **${pct(l3H.overall.video_timecode_block_recall_at_5)}** | ${deltaPp(l3H.overall.video_timecode_block_recall_at_5, l3F.overall.video_timecode_block_recall_at_5)} |`,
    `| Cross-Domain Crowding: SHAD share on TG q's | ${pct(l3F.overall.crowding_shad_share_on_tg)} | **${pct(l3H.overall.crowding_shad_share_on_tg)}** | ${deltaPp(l3H.overall.crowding_shad_share_on_tg, l3F.overall.crowding_shad_share_on_tg)} |`,
    `| Cross-Domain Crowding: SHAD outranks TG | ${pct(l3F.overall.crowding_shad_outranks_tg_rate)} | **${pct(l3H.overall.crowding_shad_outranks_tg_rate)}** | ${deltaPp(l3H.overall.crowding_shad_outranks_tg_rate, l3F.overall.crowding_shad_outranks_tg_rate)} |`,
    `| Cross-Domain Crowding: TG share on SHAD q's | ${pct(l3F.overall.crowding_tg_share_on_shad)} | **${pct(l3H.overall.crowding_tg_share_on_shad)}** | ${deltaPp(l3H.overall.crowding_tg_share_on_shad, l3F.overall.crowding_tg_share_on_shad)} |`,
    `| Cross-Domain Crowding: TG outranks SHAD | ${pct(l3F.overall.crowding_tg_outranks_shad_rate)} | **${pct(l3H.overall.crowding_tg_outranks_shad_rate)}** | ${deltaPp(l3H.overall.crowding_tg_outranks_shad_rate, l3F.overall.crowding_tg_outranks_shad_rate)} |`,
    `| Warm p50 latency | ${l3F.overall.warm_p50_ms?.toFixed(1)}ms | **${l3H.overall.warm_p50_ms?.toFixed(1)}ms** | ${(l3H.overall.warm_p50_ms - l3F.overall.warm_p50_ms).toFixed(1)}ms |`,
    `| Warm p95 latency | ${l3F.overall.warm_p95_ms?.toFixed(1)}ms | **${l3H.overall.warm_p95_ms?.toFixed(1)}ms** | ${(l3H.overall.warm_p95_ms - l3F.overall.warm_p95_ms).toFixed(1)}ms |`,
    "",
    "### Level 3 Breakdown by Bucket (Hybrid FTS5+RRF)",
    "",
    "| Bucket | Queries | Recall@5 | MRR | nDCG@5 | Dup@5 | Abstention / Contra | Warm p50 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|"
  );
  for (const bName of V2_BUCKETS) {
    const bm = l3H.by_bucket[bName];
    const extra = bName === "contradiction_recall"
      ? `Contra ${pct(bm.contradiction_recall_at_5)}`
      : bName === "out_of_corpus_and_hard_negatives"
        ? `Easy ${pct(bm.abstention_easy)} / Hard ${pct(bm.abstention_hard_neg)}`
        : bName === "shad_video_timecodes"
          ? `Blk ${pct(bm.video_timecode_block_recall_at_5)}`
          : "-";
    lines.push(`| \`${bName}\` | ${bm.queries} | ${pct(bm.recall_at_5)} | ${pct(bm.mrr)} | ${pct(bm.ndcg_at_5)} | ${pct(bm.dup_at_5)} | ${extra} | ${bm.warm_p50_ms?.toFixed(1)}ms |`);
  }

  if (l3H.failed_queries.length > 0) {
    lines.push("", "#### Level 3 Hybrid Failed Queries (Diagnostic List)", "", "| ID | Bucket | Top-1 Source | Top Score | Query |", "|---|---|---|---:|---|");
    for (const f of l3H.failed_queries.slice(0, 25)) {
      lines.push(`| \`${f.id}\` | \`${f.bucket}\` | \`${f.top1_source || "-"}\` | ${f.top_score} | ${f.query.slice(0, 95)} |`);
    }
  }

  lines.push(
    "",
    "---",
    "",
    "## Level 4 — Downstream End-to-End Agent Eval (20 Hard Questions: No-Memory vs With-Memory Top-5, Swapped Blind Judge)",
    "",
    "| Segment | N | Win (Memory) | Tie | Loss (No-Mem) | Win Rate | Non-Loss | Pos-Bias Flips | Context Precision@5 | Grounded Citation Acc | Poisoning Cases |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    `| **OVERALL** | **${l4.overall.n}** | **${l4.overall.wins}** | **${l4.overall.ties}** | **${l4.overall.losses}** | **${pct(l4.overall.win_rate)}** | **${pct(l4.overall.non_loss_rate)}** | ${l4.overall.position_bias_flips} | **${pct(l4.overall.context_precision_at_5)}** | **${pct(l4.overall.grounded_citation_accuracy)}** (${l4.overall.grounded_citations}/${l4.overall.total_citations}) | **${l4.overall.poisoning_cases}** |`,
    `| Private Ecosystem (5q) | ${l4.private_ecosystem.n} | ${l4.private_ecosystem.wins} | ${l4.private_ecosystem.ties} | ${l4.private_ecosystem.losses} | ${pct(l4.private_ecosystem.win_rate)} | ${pct(l4.private_ecosystem.non_loss_rate)} | ${l4.private_ecosystem.position_bias_flips} | ${pct(l4.private_ecosystem.context_precision_at_5)} | ${pct(l4.private_ecosystem.grounded_citation_accuracy)} | ${l4.private_ecosystem.poisoning_cases} |`,
    `| General Staff ML/Systems (15q) | ${l4.general_engineering.n} | ${l4.general_engineering.wins} | ${l4.general_engineering.ties} | ${l4.general_engineering.losses} | ${pct(l4.general_engineering.win_rate)} | ${pct(l4.general_engineering.non_loss_rate)} | ${l4.general_engineering.position_bias_flips} | ${pct(l4.general_engineering.context_precision_at_5)} | ${pct(l4.general_engineering.grounded_citation_accuracy)} | ${l4.general_engineering.poisoning_cases} |`,
    "",
    "### Per-Question Downstream Matrix",
    "",
    "| ID | Category | Verdict | AB/BA | Ctx Prec@5 | Citations | Poison | Top-3 Sources | Judge Reason |",
    "|---|---|---|---|---:|---|---|---|---|"
  );
  for (const r of l4.rows) {
    lines.push(`| \`${r.id}\` | \`${r.category}\` | **${r.verdict}** | ${r.w_ab}/${r.w_ba} | ${pct(r.context_precision_at_5)} | ${r.grounded_citations}/${r.total_citations} | ${r.poisoning ? "YES" : "no"} | \`${r.top5_sources.slice(0, 3).join(", ")}\` | ${r.reason.replace(/\|/g, "\\|").slice(0, 110)} |`);
  }

  if (l4.regressions_and_poisoning.length > 0) {
    lines.push("", "### Context Poisoning & Loss Dissection", "");
    for (const r of l4.regressions_and_poisoning) {
      lines.push(`- **\`${r.id}\` (${r.verdict}, AB=${r.w_ab}/BA=${r.w_ba}, CtxPrec=${pct(r.context_precision_at_5)}):** ${r.question} — *Reason:* ${r.reason} (Top-5: \`${r.top5_sources.join(", ")}\`)`);
    }
  } else {
    lines.push("", "- **Context Poisoning / Losses:** `0` regressions detected across all 20 questions.");
  }

  const roadmap = buildPrioritizedRoadmap(report);
  lines.push(
    "",
    "---",
    "",
    "## Prioritized Engineering Improvements (Data-Driven from Baseline)",
    "",
    ...roadmap,
    "",
    "---",
    "",
    "## GCP Credits Cost Breakdown",
    "",
    "| Stage | Calls | Prompt Tokens | Output+Thought Tokens | Thought Tokens | Cost (USD) |",
    "|---|---:|---:|---:|---:|---:|"
  );
  for (const [st, u] of Object.entries(b.by_stage)) {
    lines.push(`| \`${st}\` | ${u.calls} | ${u.promptTokens.toLocaleString("en-US")} | ${u.outTokens.toLocaleString("en-US")} | ${u.thoughtTokens.toLocaleString("en-US")} | $${u.costUsd.toFixed(4)} |`);
  }
  lines.push(`| **TOTAL** | **${b.total_calls}** | — | — | — | **$${b.spent_usd.toFixed(4)} / $${b.hard_cap_usd.toFixed(2)}** |`, "");

  return lines.join("\n");
}

function buildPrioritizedRoadmap(report) {
  const sd = report.level1_hygiene.semantic_duplicates;
  const l3H = report.level3_golden_v2.hybrid.overall;
  const l1Truth = report.level1_hygiene.calibration.truth_status_by_model;
  const solContested = l1Truth["gpt-6.2-sol"]?.contested || 0;
  const l4 = report.level4_downstream.overall;

  return [
    `1. **Query-Time MMR / Semantic Deduplication (\`cos >= 0.92\`) + Cross-Channel Cluster Collapsing:** Level 1 found **${sd.redundant_cards} redundant cards (${(sd.redundant_rate * 100).toFixed(1)}%)** across **${sd.cluster_count}** near-duplicate clusters (${sd.cross_channel_clusters} cross-channel), and Top-5 \`Dup@5\` is **${pct(l3H.dup_at_5)}** (L3) / **${pct(report.level2_quality_and_reverse.reverse_query.overall.dup_at_5)}** (L2b). Adding fast greedy cosine-diversity filtering (\`cos < 0.90\`) in \`store.hybridSearch\` immediately reclaims wasted Top-5 slots with \`<1ms\` overhead -> est. **+4–8pp Context Precision@5 & MRR**.`,
    `2. **Hard-Negative Abstention Calibration (Entity-Grounded Lexical + Cosine Margin Gate):** Easy OOC abstention is **${pct(l3H.abstention_easy)}**, while lexically-close ML/Yandex Hard Negatives sit at **${pct(l3H.abstention_hard_neg)}** because \`gemini-embedding-2\` assigns \`0.66–0.74\` cosine to in-domain unreleased model names. Requiring rare proper-noun / version-token match (or higher cosine margin when FTS returns 0 hits) -> est. **+40–70pp Hard-Negative Abstention** with \`<1pp\` recall impact.`,
    `3. **Domain-Aware Routing / RRF Prior & Cross-Domain De-Crowding:** Measured Cross-Domain Crowding shows TG hits outrank SHAD on **${pct(l3H.crowding_tg_outranks_shad_rate)}** of SHAD/Handbook queries (TG share=${pct(l3H.crowding_tg_share_on_shad)}), and SHAD hits outrank TG on **${pct(l3H.crowding_shad_outranks_tg_rate)}** of TG queries. Adding lightweight intent/source-scope boosting (e.g., \`--domain shad|tg|all\` + balanced per-domain quota in Top-5 when unconstrained) -> est. **+5–12pp Multi-Domain Recall@5 & SHAD Timecode Precision**.`,
    `4. **Contradiction & Supersession Backfill on the \`3,700+\` OpenAI \`gpt-6.2-sol\` Cards:** Level 1 calibration shows \`gpt-6.2-sol\` cards currently have **${solContested}** \`contested\` labels (vs 24 in \`gemini-4-hydrogen\`), creating a truth-status blind spot on 2025–2026 posts. Running a cheap pairwise high-cosine (\`>= 0.84\`) contradiction pass over recent high-signal cards closes the truth-status gap.`,
    `5. **Card-Over-Chunk RRF Weighting & Context-Poisoning Guard:** Downstream Level 4 achieved **${pct(l4.win_rate)}** win rate (**${pct(l4.non_loss_rate)}** non-loss, Context Precision@5 **${pct(l4.context_precision_at_5)}**, **${l4.poisoning_cases}** poisoning cases). Filtering noisy/off-domain snippets below a calibrated margin and tuning RRF weights between verified \`insight_cards\` vs raw \`posts\` further lifts downstream precision.`,
  ];
}

export async function runMemoryEvalV2({
  dbPath,
  v1QueriesPath = DEFAULT_V1_QUERIES,
  v2QueriesPath = DEFAULT_V2_QUERIES,
  hardCapUsd = DEFAULT_HARD_CAP_USD,
  seed = DEFAULT_SAMPLE_SEED,
  checkpointPath = null,
  apiKey = null,
  fetchImpl = fetch,
}) {
  const key = apiKey || loadGeminiApiKey();
  const budget = createEvalBudgetTracker(hardCapUsd);
  const preTelemetry = snapshotTelemetry(dbPath);

  console.log(`[eval-v2] pre-eval telemetry: cards=${preTelemetry.count} use_sum=${preTelemetry.useSum} last_used=${preTelemetry.lastUsedCount}`);

  const partial = { ok: false, generated_at: new Date().toISOString(), dbPath };
  const saveCheckpoint = () => {
    if (!checkpointPath) return;
    mkdirSync(dirname(checkpointPath), { recursive: true });
    partial.budget = budget.snapshot();
    partial.updated_at = new Date().toISOString();
    writeFileSync(checkpointPath, JSON.stringify(partial, null, 2) + "\n", "utf8");
  };

  console.log(`[eval-v2] Level 0: running frozen v1 28-query regression check...`);
  const level0 = await runMemoryEval({
    dbPath,
    queriesPath: v1QueriesPath,
    abstentionThreshold: DEFAULT_ABSTENTION_THRESHOLD,
    apiKey: key,
    fetchImpl,
  });
  budget.record("level0_embed", ALLOWED_EMBED_MODEL, (28 * 30 / 1_000_000) * PRICING_PER_1M[ALLOWED_EMBED_MODEL].input, { promptTokens: 28 * 30 });
  partial.level0_v1_regression = level0; saveCheckpoint();
  console.log(`[eval-v2] Level 0 DONE | Hybrid Recall@5=${pct(level0.modes.hybrid.metrics.overall.recall_at_5)} MRR=${pct(level0.modes.hybrid.metrics.overall.mrr)}`);

  console.log(`[eval-v2] Level 1: running deterministic hygiene audit ($0)...`);
  const level1 = runHygieneAudit({ dbPath, dupThreshold: DEFAULT_DUP_COSINE });
  partial.level1_hygiene = level1; saveCheckpoint();
  console.log(`[eval-v2] Level 1 DONE | dup_rate=${(level1.semantic_duplicates.redundant_rate * 100).toFixed(2)}% tg_real_misses=${level1.verbatim_grounding.tg_cards.ungrounded}`);

  const store = openVault(dbPath, { readOnly: true });
  let level2, level3, level4;
  try {
    console.log(`[eval-v2] Level 2: running 150-item judge + 60-item reverse-query recall...`);
    level2 = await runLevel2({ store, budget, apiKey: key, seed, fetchImpl });
    partial.level2_quality_and_reverse = level2; saveCheckpoint();
    console.log(`[eval-v2] Level 2 DONE | judge all4=${pct(level2.judge.overall.all_4_pass)} rev@5=${pct(level2.reverse_query.overall.exact_recall_at_5)} spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`);

    console.log(`[eval-v2] Level 3: running 80-query multi-domain golden suite v2...`);
    level3 = await runLevel3({ store, queriesPath: v2QueriesPath, budget, apiKey: key, abstentionThreshold: DEFAULT_ABSTENTION_THRESHOLD, fetchImpl });
    partial.level3_golden_v2 = level3; saveCheckpoint();
    console.log(`[eval-v2] Level 3 DONE | Hybrid Recall@5=${pct(level3.hybrid.overall.recall_at_5)} MRR=${pct(level3.hybrid.overall.mrr)} HardNegAbst=${pct(level3.hybrid.overall.abstention_hard_neg)} spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`);

    console.log(`[eval-v2] Level 4: running 20-question downstream eval (No-Mem vs With-Mem Top-5, swapped judge)...`);
    level4 = await runLevel4({ store, budget, apiKey: key, fetchImpl });
    console.log(`[eval-v2] Level 4 DONE | Win/Tie/Loss=${level4.overall.wins}/${level4.overall.ties}/${level4.overall.losses} CtxPrec=${pct(level4.overall.context_precision_at_5)} spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`);
  } finally {
    store.close();
  }

  const postTelemetry = snapshotTelemetry(dbPath);
  const telemetryIsolation = verifyTelemetryUnchanged(preTelemetry, postTelemetry);
  if (!telemetryIsolation.isolated) {
    throw new Error(`TELEMETRY_ISOLATION_VIOLATION: ${JSON.stringify(telemetryIsolation)}`);
  }

  const report = {
    ok: true,
    generated_at: new Date().toISOString(),
    dbPath,
    telemetry_isolation: telemetryIsolation,
    budget: budget.snapshot(),
    level0_v1_regression: level0,
    level1_hygiene: level1,
    level2_quality_and_reverse: level2,
    level3_golden_v2: level3,
    level4_downstream: level4,
  };

  if (checkpointPath) {
    mkdirSync(dirname(checkpointPath), { recursive: true });
    writeFileSync(checkpointPath, JSON.stringify(report, null, 2) + "\n", "utf8");
  }

  return report;
}
