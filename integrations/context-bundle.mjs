import { openMemory } from "../src/memory/store.mjs";
import { dataOnly, integer, scopeFor } from "../src/memory/policy.mjs";
import { createTools } from "../src/agent/tools.mjs";

// Inject a separate evidence field after constructing the trusted task.
export async function attachMemory(bundle, { db, query, project = process.env.SB_PROJECT ?? "shared", maxBytes = 8192 }) {
  if (!bundle || typeof bundle !== "object" || Array.isArray(bundle) || Object.hasOwn(bundle, "memory")
    || project === "all" || (bundle.project !== undefined && bundle.project !== project)) throw Error("BUNDLE_SCOPE");
  scopeFor(process.env.SB_PROJECT ?? "all", project);
  integer(maxBytes, 512, 32768, "BUDGET");
  const memory = openMemory(db, { project });
  try {
    const response = await createTools(memory).call("sb_ask", { query, mode: "deep", limit: 5 });
    const evidence = dataOnly({ project, as_of: response.as_of, known_at: response.known_at,
      abstained: response.abstained, conflicts: response.contradictions.length,
      truncated: response.contradictions.some(cluster => cluster.truncated), citations: [], connections: [] });
    function append(array, value) {
      array.push(value);
      if (Buffer.byteLength(JSON.stringify(evidence)) <= maxBytes) return true;
      array.pop();
      evidence.truncated = true;
      return false;
    }
    if (!evidence.truncated) {
      for (const citation of response.citations) if (!append(evidence.citations, citation)) break;
      // Keep a prefix so citation numbers remain stable after budget clipping.
      for (const link of response.connections) {
        if (Math.max(link.from, link.to) > evidence.citations.length) continue;
        if (!append(evidence.connections, link)) break;
      }
    }
    if (evidence.conflicts && evidence.truncated) {
      evidence.citations = [];
      evidence.connections = [];
    }
    if (!evidence.citations.length) evidence.abstained = true;
    return { ...bundle, memory: evidence };
  } finally { memory.close(); }
}
