import { lstatSync, readdirSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { clean, hash, identifier, instant, publicReference } from "../memory/policy.mjs";
import { jsonLines, list, readFile, requirePublic, stableId, stamp } from "./common.mjs";

function approved(opts, id) {
  if (opts.project === "shared" || !publicReference(id) ||
    !Array.isArray(opts.approved) || !opts.approved.includes(id)) throw Error("BRIDGE_APPROVAL_REQUIRED");
}

export function recall(data, opts) {
  if (!data || data.ok !== true || !Array.isArray(data.results)) throw Error("INVALID_RECALL_EXPORT");
  requirePublic(data, opts.project);
  return data.results.map(row => {
    requirePublic(row, opts.project);
    approved(opts, row.session_id);
    if (row.project !== opts.project || !["user", "assistant"].includes(row.role)) throw Error("RECALL_SCOPE");
    const msg = identifier(String(row.message_id ?? ""));
    const text = clean(row.snippet, 8192, true);
    const id = stableId(opts.project, "recall", JSON.stringify([row.session_id, msg, text]));
    return { id, source: "recallsvc", layer: "episodic", kind: "session", text,
      ...stamp(row, row.created_at, opts), search_context: row.role + " session excerpt" };
  });
}

function canonical(value) {
  if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
  if (!value || typeof value !== "object") return JSON.stringify(value);
  return "{" + Object.keys(value).sort().map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}";
}

export function decisions(data, opts) {
  const schema = process.env.SB_DECISION_SCHEMA ?? "owner-decision.v1";
  if (!/^(?:[a-z][a-z0-9_-]{0,63}\.)?owner-decision\.v1$/.test(schema)) throw Error("INVALID_DECISION_SCHEMA");
  const key = id => stableId(opts.project, "decision", identifier(id));
  const rows = list(data);
  const replaced = new Set(rows.map(r => r.supersedes));
  return rows.map(row => {
    const { sha256, ...body } = row;
    if (row.schema !== schema || sha256 !== hash(canonical(body))) throw Error("LEDGER_CHECKSUM");
    const { scope, ...content } = row;
    requirePublic(content, opts.project);
    if (scope !== "project:" + opts.project) throw Error("LEDGER_SCOPE");
    approved(opts, row.id);
    if (row.status !== "active" && !(row.status === "superseded" && replaced.has(row.id))) throw Error("LEDGER_STATUS");
    if (row.supersedes) approved(opts, row.supersedes);
    return { id: key(row.id), source: "decision-ledger", layer: "decision", kind: "decision",
      text: clean(row.rule, 1000, true), authority: "primary", ...stamp(row, row.timestamp, opts),
      edges: row.supersedes ? [{ relation: "supersedes", to: key(row.supersedes) }] : [] };
  });
}

export function deltas(data, opts) {
  return list(data).map(row => {
    requirePublic(row, opts.project);
    const tool = clean(row.tool, 128, true), capability = clean(row.capability, 256, true);
    const before = clean(row.before, 2048, true), after = clean(row.after, 2048, true);
    const key = hash(JSON.stringify([tool, capability]));
    const time = stamp(row, row.timestamp ?? row.event_time, opts);
    return { id: stableId(opts.project, "delta", row.id ?? key + ":" + time.event_time), source: "tool-deltas",
      layer: "procedural", kind: "tool_delta", title: tool + " " + capability, text: before + " → " + after,
      claim_key: "capability:" + key, value: hash(after), authority: "primary", volatility: "fast", ...time,
      entities: [{ type: "tool", name: tool }] };
  });
}

// Read a public catalog export. Only the chosen files enter SQLite. Markdown is never evaluated.
export function catalog(root, opts) {
  if (!root || !lstatSync(root).isDirectory()) throw Error("UNSAFE_CATALOG");
  const result = [];
  const budget = { remaining: 32 * 1024 * 1024 };
  function visit(path, depth) {
    if (depth > 12) throw Error("UNSAFE_CATALOG_DEPTH");
    for (const entry of readdirSync(path, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.name.startsWith(".") || entry.name === "node_modules") continue;
      const file = join(path, entry.name);
      if (entry.isSymbolicLink()) throw Error("UNSAFE_CATALOG_LINK");
      if (entry.isDirectory()) { visit(file, depth + 1); continue; }
      if (entry.name === "tool-deltas.jsonl") {
        result.push(...deltas(jsonLines(readFile(file, budget)), { ...opts, observedAt: undefined }));
        continue;
      }
      const kind = ({ "SKILL.md": "skill", "PLAYBOOK.md": "playbook", "POSTMORTEM.md": "postmortem" })[entry.name]
        ?? (basename(dirname(file)) === "playbooks" && entry.name.endsWith(".md") ? "playbook" : null);
      if (!kind) continue;
      const text = clean(readFile(file, budget), 1_000_000, true);
      if (/^(?:visibility|scope):\s*(?:private|owner)\b/im.test(text)) throw Error("PRIVATE_CATALOG_ENTRY");
      const key = hash(file.slice(root.length).replaceAll("\\", "/"));
      const id = stableId(opts.project, "catalog", key + ":" + hash(text));
      const previous = opts.memory.cite(id);
      const time = previous?.event_time ?? instant(opts.observedAt ?? lstatSync(file).mtime.toISOString());
      const title = text.match(/^(?:name: +|# +)([^\n]+)/m)?.[1]?.slice(0, 140) ?? kind;
      result.push({ id, source: "agent-catalog", title, text, layer: "procedural", kind, event_time: time,
        authority: "primary", claim_key: "catalog:" + key, value: hash(text),
        entities: [{ type: "concept", name: title }] });
    }
  }
  visit(root, 0);
  return result;
}
