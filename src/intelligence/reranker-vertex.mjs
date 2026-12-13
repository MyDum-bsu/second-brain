import { join } from "node:path";
import { homedir } from "node:os";
import { readFileSync } from "node:fs";
import { applyMaxPerDocCap, buildRerankPassage } from "./reranker.mjs";

export const VERTEX_RANK_MODEL = "semantic-ranker-default-004";
export const VERTEX_RANK_PRICING_PER_1K_QUERIES = 1.0;
export const DEFAULT_VERTEX_ADC_PATH = join(homedir(), ".config/gcloud/application_default_credentials.json");
export const DEFAULT_VERTEX_PROJECT = process.env.GOOGLE_CLOUD_PROJECT || null;

const OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
const OAUTH_TIMEOUT_MS = 10000;
const TOKEN_SKEW_MS = 60_000;
const MAX_VERTEX_RECORDS = 100;
const SUPERSEDED_PENALTY = 0.3;
const defaultTokenCache = new Map();

const round6 = (value) => Number(value.toFixed(6));

function resolveAdcPath(adcPath) {
  return adcPath || process.env.PI_VERTEX_ADC_PATH || process.env.GOOGLE_APPLICATION_CREDENTIALS || DEFAULT_VERTEX_ADC_PATH;
}

function readAdcCredentials(resolvedPath) {
  let raw;
  try {
    raw = readFileSync(resolvedPath, "utf8");
  } catch (err) {
    throw new Error(`VERTEX_ADC_READ_ERROR (${resolvedPath}): ${err.message}`);
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new Error(`VERTEX_ADC_BAD_JSON (${resolvedPath}): ${err.message}`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`VERTEX_ADC_INVALID (${resolvedPath}): expected JSON object`);
  }
  const { client_id: clientId, client_secret: clientSecret, refresh_token: refreshToken } = parsed;
  if (!clientId || !clientSecret || !refreshToken) {
    throw new Error(`VERTEX_ADC_MISSING_FIELDS (${resolvedPath}): require client_id, client_secret, refresh_token`);
  }
  return {
    clientId: String(clientId),
    clientSecret: String(clientSecret),
    refreshToken: String(refreshToken),
    quotaProject: parsed.quota_project_id ? String(parsed.quota_project_id) : null,
  };
}

export async function loadVertexAdcAccessToken({ adcPath, fetchImpl = fetch, now = Date.now, cache = defaultTokenCache } = {}) {
  const resolvedPath = resolveAdcPath(adcPath);
  const nowMs = now();
  const cached = cache?.get(resolvedPath);
  if (cached && nowMs < cached.expiresAtMs) return cached;

  const adc = readAdcCredentials(resolvedPath);
  const form = new URLSearchParams({
    client_id: adc.clientId,
    client_secret: adc.clientSecret,
    refresh_token: adc.refreshToken,
    grant_type: "refresh_token",
  });
  const res = await fetchImpl(OAUTH_TOKEN_URL, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form.toString(),
    signal: AbortSignal.timeout(OAUTH_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`VERTEX_OAUTH_HTTP_${res.status}`);

  const data = await res.json();
  if (!data || typeof data.access_token !== "string" || !data.access_token) {
    throw new Error("VERTEX_OAUTH_MISSING_TOKEN");
  }
  const expiresInSec = Number(data.expires_in);
  const ttlSec = Number.isFinite(expiresInSec) && expiresInSec > 0 ? expiresInSec : 3600;
  const entry = {
    accessToken: data.access_token,
    expiresAtMs: nowMs + ttlSec * 1000 - TOKEN_SKEW_MS,
    quotaProject: adc.quotaProject,
  };
  cache?.set(resolvedPath, entry);
  return entry;
}

function normalizeBaseScores(pool) {
  const raw = pool.map((hit) => {
    const val = hit?.score == null ? 0 : Number(hit.score);
    return Number.isFinite(val) ? val : 0;
  });
  const min = Math.min(...raw);
  const span = Math.max(...raw) - min;
  return raw.map((val) => (span > 0 ? (val - min) / span : 1.0));
}

function clampBlendAlpha(blendAlpha) {
  const parsed = blendAlpha == null ? NaN : Number(blendAlpha);
  return Number.isFinite(parsed) ? Math.max(0, Math.min(1, parsed)) : 0.85;
}

function extractVertexScores(data, poolLength) {
  if (!data || !Array.isArray(data.records) || data.records.length === 0) {
    throw new Error("VERTEX_RANK_INVALID_RESPONSE: expected non-empty records array");
  }
  const scores = new Array(poolLength).fill(0);
  let maxScore = -Infinity;
  for (const rec of data.records) {
    const idStr = rec && rec.id != null ? String(rec.id) : "";
    const idx = /^\d+$/.test(idStr) ? Number(idStr) : -1;
    const score = typeof rec?.score === "number" ? rec.score : NaN;
    if (idx < 0 || idx >= poolLength || !Number.isFinite(score)) {
      throw new Error(`VERTEX_RANK_INVALID_RECORD: id=${idStr}, score=${rec?.score}`);
    }
    scores[idx] = score;
    if (score > maxScore) maxScore = score;
  }
  return { scores, maxVertexScore: round6(maxScore) };
}

function recordBudgetCost(budgetTracker, costUsd) {
  if (!budgetTracker) return;
  if (typeof budgetTracker.recordCost === "function") budgetTracker.recordCost(costUsd);
  else if (typeof budgetTracker.recordUsage === "function") budgetTracker.recordUsage({ costUsd });
}

async function readErrorSnippet(res) {
  try {
    return String(await res.text()).slice(0, 300);
  } catch {
    return "";
  }
}

async function resolveVertexAuth({ accessToken, projectId, adcPath, fetchImpl }) {
  if (accessToken) return { token: accessToken, project: projectId || DEFAULT_VERTEX_PROJECT };
  const auth = await loadVertexAdcAccessToken({ adcPath, fetchImpl });
  return { token: auth.accessToken, project: projectId || auth.quotaProject || DEFAULT_VERTEX_PROJECT };
}

function scoreAndRankPool(pool, scores, blendAlpha) {
  const normBase = normalizeBaseScores(pool);
  const alpha = clampBlendAlpha(blendAlpha);
  const scored = pool.map((hit, idx) => {
    const vertexScore = scores[idx];
    const factor = hit?.truth_status === "superseded" ? SUPERSEDED_PENALTY : 1.0;
    const rerankScore = round6((alpha * vertexScore + (1 - alpha) * normBase[idx]) * factor);
    return { vertexScore, rerankScore, hit: { ...hit, vertex_score: round6(vertexScore), rerank_score: rerankScore } };
  });
  scored.sort((a, b) => (b.rerankScore - a.rerankScore) || (b.vertexScore - a.vertexScore));
  return scored.map((item) => item.hit);
}

export async function rerankCandidatesWithVertex(
  query,
  candidates,
  {
    top = 5, candidateLimit = 25, maxChars = 600, blendAlpha = 0.85,
    minVertexScore = 0.0, maxPerDoc = 2, timeoutMs = 10000, model = VERTEX_RANK_MODEL,
    projectId = null, adcPath = null, accessToken = null, fetchImpl = fetch, budgetTracker = null,
  } = {}
) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return { hits: [], abstainedByReranker: false, maxVertexScore: 0, elapsedMs: 0, costUsd: 0, reranker: model };
  }
  const poolLimit = Math.min(MAX_VERTEX_RECORDS, Math.max(1, Math.trunc(Number(candidateLimit) || 25)));
  const pool = candidates.slice(0, poolLimit);
  const records = pool.map((hit, idx) => ({
    id: String(idx),
    title: String(hit?.title ?? "").slice(0, 120),
    content: buildRerankPassage(hit, maxChars),
  }));

  const { token, project } = await resolveVertexAuth({ accessToken, projectId, adcPath, fetchImpl });
  if (!project) throw Error("VERTEX_PROJECT_REQUIRED");
  const url = `https://discoveryengine.googleapis.com/v1/projects/${encodeURIComponent(project)}/locations/global/rankingConfigs/default_ranking_config:rank`;
  const t0 = performance.now();
  const res = await fetchImpl(url, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "x-goog-user-project": project, "Content-Type": "application/json" },
    body: JSON.stringify({ model, query: String(query ?? ""), records, topN: records.length }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  const elapsedMs = Number((performance.now() - t0).toFixed(2));
  if (!res.ok) throw new Error(`VERTEX_RANK_HTTP_${res.status}: ${await readErrorSnippet(res)}`);

  const { scores, maxVertexScore } = extractVertexScores(await res.json(), pool.length);
  const costUsd = VERTEX_RANK_PRICING_PER_1K_QUERIES / 1000;
  recordBudgetCost(budgetTracker, costUsd);

  if (minVertexScore > 0 && maxVertexScore < minVertexScore) {
    return { hits: [], abstainedByReranker: true, maxVertexScore, elapsedMs, costUsd, reranker: model };
  }
  const ranked = scoreAndRankPool(pool, scores, blendAlpha);
  return {
    hits: applyMaxPerDocCap(ranked, { top, maxPerDoc }),
    abstainedByReranker: false, maxVertexScore, elapsedMs, costUsd, reranker: model,
  };
}
