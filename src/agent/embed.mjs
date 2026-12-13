import { identifier } from "../memory/policy.mjs";
import { importedEmbedding } from "../memory/vectors.mjs";

// An operator can opt in to an embeddings endpoint for the same model used at import.
export function createEmbedder({ url, model, apiKey, price, fetchImpl = fetch }) {
  let endpoint;
  try { endpoint = new URL(url); } catch { throw Error("INVALID_EMBED_URL"); }
  if ((endpoint.protocol !== "https:" && !(endpoint.protocol === "http:" && endpoint.hostname === "127.0.0.1"))
    || endpoint.username || endpoint.password || endpoint.search || endpoint.hash) throw Error("INVALID_EMBED_URL");
  identifier(model);
  if (price !== undefined && !(Number.isFinite(price) && price >= 0)) throw Error("INVALID_PRICE");
  return async (query, parts = []) => {
    if (!Array.isArray(parts) || parts.length > 3) throw Error("INVALID_EMBED_BATCH");
    const input = parts.length ? [query, ...parts] : query;
    const response = await fetchImpl(endpoint, {
      method: "POST", redirect: "error", signal: AbortSignal.timeout(750),
      headers: { "content-type": "application/json", ...(apiKey ? { authorization: "Bearer " + apiKey } : {}) },
      body: JSON.stringify({ model, input }),
    });
    if (!response.ok) throw Error("EMBED_UNAVAILABLE");
    const { data, usage } = await response.json();
    const count = parts.length + 1;
    if (!Array.isArray(data) || data.length !== count) throw Error("INVALID_EMBED_BATCH");
    const vectors = [];
    for (const row of data) {
      const index = row?.index ?? (count === 1 ? 0 : undefined);
      if (!Number.isInteger(index) || index < 0 || index >= count || vectors[index]) throw Error("INVALID_EMBED_BATCH");
      const vector = { model, values: row?.embedding };
      importedEmbedding(vector);
      vectors[index] = vector;
    }
    const [queryVector, ...subqueryVectors] = vectors;
    if (subqueryVectors.some(v => v.values.length !== queryVector.values.length)) throw Error("VECTOR_DIMENSION");
    const metered = price !== undefined && Number.isSafeInteger(usage?.prompt_tokens) && usage.prompt_tokens >= 0;
    return { queryVector, subqueryVectors: parts.length ? subqueryVectors : undefined, cost_usd: metered ? usage.prompt_tokens * price / 1e6 : null };
  };
}
