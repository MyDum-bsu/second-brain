import { readFileSync } from "node:fs";

export const GEMINI_MODELS = Object.freeze({
  extract: "gemini-4-hydrogen",
  synthesize: "gemini-4-neon",
  deep: "gemini-4-carbon",
  embed: "gemini-embedding-2",
});

const API_BASE = "https://generativelanguage.googleapis.com/v1beta/models";

export function loadGeminiApiKey(envFile = process.env.SB_GEMINI_ENV) {
  if (process.env.GEMINI_API_KEY) return process.env.GEMINI_API_KEY.trim();
  if (process.env.GOOGLE_API_KEY) return process.env.GOOGLE_API_KEY.trim();
  if (envFile) try {
    const raw = readFileSync(envFile, "utf8");
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const m = trimmed.match(/^(?:export\s+)?(GEMINI_API_KEY|GOOGLE_API_KEY)\s*=\s*(.+)$/);
      if (m) return m[2].trim().replace(/^["']|["']$/g, "");
    }
  } catch {
    // fall through
  }
  throw new Error("MISSING_GEMINI_API_KEY: set GEMINI_API_KEY or SB_GEMINI_ENV");
}

function extractAnswerText(data) {
  const parts = data?.candidates?.[0]?.content?.parts || [];
  return parts
    .filter((p) => !p.thought && typeof p.text === "string")
    .map((p) => p.text)
    .join("")
    .trim();
}

async function fetchWithRetry(fetchImpl, url, init, { retries = 2, retryDelayMs = 1500, timeoutMs = 120000 } = {}) {
  let lastRes = null;
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetchImpl(url, {
        ...init,
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (res.ok || (res.status !== 429 && res.status !== 503 && res.status !== 500) || attempt === retries) {
        return res;
      }
      lastRes = res;
    } catch (err) {
      lastErr = err;
      if (attempt === retries) throw err;
    }
    const waitMs = retryDelayMs * Math.pow(2, attempt);
    await new Promise((r) => setTimeout(r, waitMs));
  }
  if (lastRes) return lastRes;
  throw lastErr || new Error("GEMINI_FETCH_FAILED");
}

export async function generateJson({
  prompt,
  systemInstruction = null,
  model = GEMINI_MODELS.extract,
  maxOutputTokens = 16384,
  temperature = 0.2,
  thinkingConfig = null,
  timeoutMs = 120000,
  retries = 2,
  retryDelayMs = 1500,
  apiKey = null,
  fetchImpl = fetch,
}) {
  const key = apiKey || loadGeminiApiKey();
  const generationConfig = {
    responseMimeType: "application/json",
    maxOutputTokens,
    temperature,
  };
  if (thinkingConfig !== null && thinkingConfig !== undefined) {
    generationConfig.thinkingConfig = thinkingConfig;
  }
  const body = {
    contents: [{ role: "user", parts: [{ text: prompt }] }],
    generationConfig,
  };
  if (systemInstruction) {
    body.systemInstruction = { parts: [{ text: systemInstruction }] };
  }
  const url = `${API_BASE}/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(key)}`;
  const res = await fetchWithRetry(
    fetchImpl,
    url,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    { retries, retryDelayMs, timeoutMs }
  );
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`GEMINI_HTTP_${res.status} (${model}): ${errText.slice(0, 300)}`);
  }
  const data = await res.json();
  const finishReason = data?.candidates?.[0]?.finishReason || "UNKNOWN";
  const text = extractAnswerText(data);
  if (!text) throw new Error(`GEMINI_EMPTY_RESPONSE (${model}, finishReason=${finishReason})`);
  const cleaned = text.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
  try {
    return { parsed: JSON.parse(cleaned), model, finishReason, usage: data.usageMetadata || null };
  } catch (err) {
    throw new Error(`GEMINI_BAD_JSON (${model}, finishReason=${finishReason}, len=${cleaned.length}): ${err.message}`);
  }
}

export async function generateMarkdown({
  prompt,
  systemInstruction = null,
  model = GEMINI_MODELS.synthesize,
  maxOutputTokens = 16384,
  temperature = 0.25,
  timeoutMs = 150000,
  retries = 2,
  retryDelayMs = 1500,
  apiKey = null,
  fetchImpl = fetch,
}) {
  const key = apiKey || loadGeminiApiKey();
  const body = {
    contents: [{ role: "user", parts: [{ text: prompt }] }],
    generationConfig: { maxOutputTokens, temperature },
  };
  if (systemInstruction) {
    body.systemInstruction = { parts: [{ text: systemInstruction }] };
  }
  const url = `${API_BASE}/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(key)}`;
  const res = await fetchWithRetry(
    fetchImpl,
    url,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    { retries, retryDelayMs, timeoutMs }
  );
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`GEMINI_HTTP_${res.status} (${model}): ${errText.slice(0, 300)}`);
  }
  const data = await res.json();
  const text = extractAnswerText(data);
  if (!text) throw new Error(`GEMINI_EMPTY_RESPONSE (${model})`);
  return { text, model, usage: data.usageMetadata || null };
}

export async function embedText({
  text,
  model = GEMINI_MODELS.embed,
  outputDimensionality = 768,
  timeoutMs = 30000,
  retries = 2,
  retryDelayMs = 1000,
  apiKey = null,
  fetchImpl = fetch,
}) {
  const key = apiKey || loadGeminiApiKey();
  const url = `${API_BASE}/${encodeURIComponent(model)}:embedContent?key=${encodeURIComponent(key)}`;
  const res = await fetchWithRetry(
    fetchImpl,
    url,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: `models/${model}`,
        content: { parts: [{ text: String(text || "").slice(0, 24000) }] },
        outputDimensionality,
      }),
    },
    { retries, retryDelayMs, timeoutMs }
  );
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`GEMINI_EMBED_HTTP_${res.status} (${model}): ${errText.slice(0, 300)}`);
  }
  const data = await res.json();
  const values = data?.embedding?.values;
  if (!Array.isArray(values) || values.length === 0) {
    throw new Error(`GEMINI_EMBED_EMPTY (${model})`);
  }
  return values;
}
