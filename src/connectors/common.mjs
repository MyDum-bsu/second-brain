import { lstatSync, readFileSync } from "node:fs";
import { assertPublic, hash, identifier, instant } from "../memory/policy.mjs";

export function readFile(file, budget) {
  const st = lstatSync(file);
  if (!st.isFile() || st.nlink !== 1 || st.size > budget.remaining) throw Error("UNSAFE_INPUT");
  budget.remaining -= st.size;
  return readFileSync(file, "utf8");
}

export function jsonLines(text) {
  return text.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line));
}

export function list(data) {
  if (Array.isArray(data)) return data;
  if (data && typeof data === "object") return [data];
  throw Error("INVALID_RECORDS");
}

export function stamp(row, date, opts) {
  const event_time = instant(date);
  const published_at = instant(row.published_at ?? event_time);
  const available_at = instant(row.available_at ?? opts.observedAt ?? published_at);
  return { event_time, published_at, available_at };
}

export function requirePublic(row, project) {
  assertPublic(row);
  if (row.project != null && row.project !== project) throw Error("PROJECT_SCOPE");
}

export function stableId(project, connector, key) {
  identifier(connector);
  return [project, connector, hash(String(key)).slice(0, 32)].join(":");
}

export function repoName(name) {
  if (typeof name !== "string" || !/^[a-z0-9][a-z0-9-]{0,38}\/[\w.-]{1,100}$/i.test(name)
      || name.endsWith("/.") || name.includes("..")) throw Error("INVALID_REPOSITORY");
  return name;
}

export function channelName(name) {
  if (typeof name !== "string" || !/^[A-Za-z][A-Za-z0-9_]{3,31}$/.test(name)
    || /^(peer_|joinchat$|private$)/i.test(name)) throw Error("INVALID_CHANNEL");
  return name;
}
