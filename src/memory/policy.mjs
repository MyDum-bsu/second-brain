import { createHash } from "node:crypto";

// Read once at startup. "all" is an administrative capability, never a project name.
const configured = (process.env.SB_PROJECTS ?? "shared").split(",").map(s => s.trim());
export const PROJECTS = Object.freeze([...new Set(["shared", ...configured])]);
const validProjects = PROJECTS.every(name => /^[a-z][a-z0-9_-]{0,63}$/.test(name)
  && name !== "all" && !/^(?:peer_|private(?:_|$))/.test(name));
export const KINDS = Object.freeze({
  episodic: ["post", "comment", "video", "repo", "handbook", "paper", "session", "note", "turn"],
  semantic: ["card", "fact", "theorem", "definition", "problem", "proof"],
  procedural: ["skill", "playbook", "postmortem", "tool_delta"],
  decision: ["decision", "adr", "preference", "taste"],
});
export const ENTITY_TYPES = ["model", "paper", "repo", "tool", "person", "concept", "course"];
export const RELATIONS = ["supersedes", "contradicts", "supports", "implements", "benchmarks", "depends_on"];

export function scopeFor(capability, requested = capability) {
  // Report configuration errors through the normal CLI/RPC error boundary, before opening SQLite.
  if (!validProjects) throw Error("INVALID_PROJECTS");
  if ((capability !== "all" && !PROJECTS.includes(capability))
      || (requested !== "all" && !PROJECTS.includes(requested))) throw Error("INVALID_PROJECT");
  if (capability !== "all" && requested !== capability && requested !== "shared") throw Error("PROJECT_SCOPE");
  return requested;
}

export function instant(value) {
  // Date-only inputs refer to UTC midnight. Never accept the local time zone.
  if (typeof value !== "string" || !/^\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d{1,6})?)?(?:Z|[+-]\d\d:\d\d))?$/.test(value)) {
    throw Error("INVALID_TIME");
  }
  const ms = Date.parse(value);
  if (!Number.isFinite(ms) || new Date(value.slice(0, 10)).toISOString().slice(0, 10) !== value.slice(0, 10)
      || value.slice(11, 13) === "24") throw Error("INVALID_TIME");
  return new Date(ms).toISOString();
}

export function integer(value, low, high, name = "LIMIT") {
  if (!Number.isSafeInteger(value) || value < low || value > high) throw Error("INVALID_" + name);
  return value;
}

export function snapshot(capability, { project, as_of, known_at } = {}) {
  const at = as_of === undefined ? new Date().toISOString() : instant(as_of);
  return { project: scopeFor(capability, project), at, known: known_at === undefined ? at : instant(known_at) };
}

const controls = /[\p{Cf}\u0000-\u0008\u000b-\u001f\u007f-\u009f]/gu;
const unsafeMarkup = /<\s*(script|style|iframe|object|svg)\b[^>]*>[\s\S]*?(?:<\s*\/\s*\1\s*>|$)|<\/?\s*(?:script|iframe|embed|object|style|svg|img|link|meta)\b[^>]*>/giu;

export function clean(text, limit = 1_000_000, required = false) {
  if (typeof text !== "string" || text.length > limit) throw Error("INVALID_TEXT");
  const result = text.replace(/\r\n?/g, "\n").replace(controls, "").replace(unsafeMarkup, "").trim();
  if (required && !result) throw Error("EMPTY_TEXT");
  return result;
}

export function publicReference(value) {
  if (typeof value !== "string" || !value || value.length > 2048 || value !== clean(value)) return false;
  let decoded = value.normalize("NFKC");
  try {
    for (let i = 0; i < 3 && decoded.includes("%"); i++) decoded = decodeURIComponent(decoded).normalize("NFKC");
  } catch { return false; }
  if (/(?:^|[^a-z0-9])(?:peer_|private(?:[_:/]|$))|(?:t\.me|telegram\.(?:me|dog))\/+(?:s\/+)?(?:c\/|joinchat\/|addlist\/|\+)|^(?:tg|javascript|data|file|vbscript):|[\\\p{Cc}\p{Cf}]|%[\da-f]{2}/iu.test(decoded)) return false;
  if (/^https?:/i.test(decoded)) {
    try {
      const url = new URL(decoded);
      if (url.protocol !== "https:" || url.username || url.password) return false;
      if (/(^|\.)(t\.me|telegram\.(me|dog))\.?$/i.test(url.hostname)
          && /^\/+(?:s\/+)?(?:c\/|joinchat\/|addlist\/|\+)/i.test(url.pathname)) return false;
    } catch { return false; }
  }
  return true;
}

export function identifier(id) {
  if (!publicReference(id) || !/^[A-Za-z0-9][A-Za-z0-9_./:+@-]{0,255}$/.test(id) || id.includes("..")) throw Error("INVALID_ID_OR_SCOPE");
  return id;
}

export function publicFlags(row) {
  for (const key of ["is_public", "public", "isPublic"]) {
    if (Object.hasOwn(row, key) && row[key] !== true && row[key] !== 1) return false;
  }
  for (const key of ["private", "is_private", "isPrivate"]) {
    if (Object.hasOwn(row, key) && row[key] !== false && row[key] !== 0) return false;
  }
  return true;
}

export function assertPublic(row) {
  if (!row || typeof row !== "object" || Array.isArray(row)
    || (row.visibility !== undefined && row.visibility !== "public")
    || (row.scope !== undefined && row.scope !== "public")
    || (row.source_kind !== undefined && !["channel", "supergroup", "public"].includes(row.source_kind))
    || !publicFlags(row) || row.peer_id != null
    || (row.executable !== undefined && row.executable !== false)
    || (row.trust_level !== undefined && row.trust_level !== "DATA_ONLY")) throw Error("PRIVATE_OR_INVALID_SCOPE");
  for (const key of ["source", "source_slug", "slug", "permalink", "ref", "url"]) {
    if (row[key] != null && !publicReference(row[key])) throw Error("PRIVATE_OR_INVALID_SCOPE");
  }
}

export const hash = text => createHash("sha256").update(text).digest("hex");
export const dataOnly = data => ({ ...data, trust_level: "DATA_ONLY", executable: false });

function normalizeEntity({ type, name }) {
  if (!ENTITY_TYPES.includes(type)) throw Error("INVALID_ENTITY");
  const label = clean(name, 180, true).normalize("NFKC");
  if (!publicReference(label)) throw Error("INVALID_ENTITY_SCOPE");
  return { key: type + ":" + label.toLowerCase(), type, name: label };
}

function normalizeEdge({ relation, to, valid_from }) {
  if (!RELATIONS.includes(relation)) throw Error("INVALID_EDGE");
  return { relation, to: identifier(to), valid_from: valid_from === undefined ? undefined : instant(valid_from) };
}

function list(values, parse) {
  if (values === undefined) return [];
  if (!Array.isArray(values) || values.length > 256) throw Error("INVALID_GRAPH");
  return values.map(parse);
}

export function normalizeRecord(row, capability) {
  assertPublic(row);
  const { layer, kind } = row;
  if (!Object.hasOwn(KINDS, layer) || !KINDS[layer].includes(kind)) throw Error("INVALID_LAYER_KIND");
  const project = scopeFor(capability, row.project === undefined ? (capability === "all" ? "shared" : capability) : row.project);
  if (project === "all" || (capability !== "all" && project !== capability)) throw Error("WRITE_SCOPE");
  const id = identifier(row.id), source = identifier(row.source);
  const { published_at, available_at, valid_from, valid_until } = row;
  const event = instant(row.event_time);
  const published = published_at === undefined ? event : instant(published_at);
  const available = available_at === undefined ? published : instant(available_at);
  const from = valid_from === undefined ? event : instant(valid_from);
  const until = valid_until == null ? null : instant(valid_until);
  if (available < published || (until && until <= from)) throw Error("INVALID_TIME_INTERVAL");
  const authority = row.authority ?? "unverified";
  if (!["primary", "secondary", "unverified"].includes(authority)) throw Error("INVALID_AUTHORITY");
  const key = row.claim_key == null ? null : identifier(row.claim_key);
  const value = row.value == null ? null : clean(row.value, 1024, true);
  if (Boolean(key) !== Boolean(value)) throw Error("INCOMPLETE_CLAIM");
  const text = clean(row.text, 1_000_000, true);
  const title = clean(row.title ?? "", 2048);
  const search_context = clean(row.search_context ?? "", 8192);
  const volatility = row.volatility ?? "slow";
  if (!["fast", "slow", "foundational"].includes(volatility)) throw Error("INVALID_VOLATILITY");
  const ref = row.ref ?? id;
  if (!publicReference(ref) || /^(?:javascript|file|data):/i.test(ref)) throw Error("INVALID_REF");
  const entities = list(row.entities, normalizeEntity);
  const edges = list(row.edges, normalizeEdge);
  const item = { id, project, layer, kind, source, ref, title, text, search_context, event_time: event,
    published_at: published, available_at: available, valid_from: from, valid_until: until, claim_key: key,
    value, authority, volatility, content_sha256: hash(text) };
  return { item, entities, edges, fingerprint: hash(JSON.stringify([item, entities, edges])) };
}
