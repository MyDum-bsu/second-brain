#!/usr/bin/env node
import { hash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, lstatSync, readFileSync, readdirSync, realpathSync } from "node:fs";
import { join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { contactAddress, contactPhone, credentialName } from "../src/memory/sanitize.mjs";

// Keep the detector itself free of identifying strings. Never print matched text.
const blocked = new Map([
  [5, "18a3098596d2134a901f7896c78f4a8487d9db283c346a5aeb683752f76d8ed4"],
  [12, "65e347e845120e27a2376fb778cf68834b29f7d79d578bb505a5386bd95a90ad"],
]);
const knownWords = new Map();
function blockedAlias(value) {
  for (const term of value.toLowerCase().match(/[a-z]{5,}/g) ?? []) {
    if (!knownWords.has(term)) {
      if (knownWords.size > 65536) knownWords.clear();
      let denied = false;
      for (const [length, digest] of blocked) {
        if (term.length >= length && hash("sha256", term.slice(0, length)) === digest) denied = true;
      }
      knownWords.set(term, denied);
    }
    if (knownWords.get(term)) return true;
  }
  return false;
}

// Database keys also appear in ordinary source. For generic key names, flag
// long opaque values and unquoted assignments. Keep the shorter secret rule.
const sensitiveName = /(?<![\w-])(?:[\w-]*api[_-]?(?:key|hash)|[\w-]*token|(?:[\w-]*[_-])?(?:passw(?:or)?d|pwd)|(?=[\w-]*secret)[\w-]+)/i;
const quotedSecret = /["']?\s*[:=]\s*(?:"(?:[^"$\\]|\\.){8,}"|'(?:[^'$\\]|\\.){8,}')/;
const opaqueValue = /["']?\s*[:=]\s*(?:["'][\w+/=-]{20,}["']|[\w+/=-]{10,}\s*$)/;
const credentialAssignment = new RegExp(sensitiveName.source + quotedSecret.source + "|" +
  credentialName.source + opaqueValue.source, "i");
const literalProjects = /\bPROJECTS\s*=\s*(?:Object\.freeze\(\s*)?\[\s*["'](?:shared["']\s*,\s*["']|(?!shared["'])[\w-]+["'])/;
const rules = [
  ["private-host", /(?:cloud|private)[._-](?:hub|worker|gateway|runner)|\b\d{2}-archive\b|[.](?:ts[.]net|tailscale[.]net)\b/i],
  ["private-ip", /\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b|\bfd7a:115c:a1e0:/i],
  ["local-path", /(?:^|[\s"'`(=:])(?:~?\/(?:home|Users|root|srv|opt|mnt|tmp|projects|worktrees)\/|[A-Z]:[\\/]+Users[\\/]+)/i],
  ["email", contactAddress],
  ["phone", contactPhone],
  ["project-taxonomy", literalProjects],
  ["personal-name", /\b(?:student(?:[ _-]?name)?|full[ _-]?name|owner[ _-]?name|author[ _-]?name|lecturer(?:_confirmed)?)["']?\s*[:=]\s*["']?(?!fixture\b|example\b|test\b)[\p{L}-]{2,} +[\p{L}-]{2,}/iu],
  ["secret", /-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----/],
  ["secret", /\b(?:gh[pousr]_[\w-]{20,}|github_pat_[\w-]{20,}|glpat-[\w-]{16,}|xox[baprs]-[\w-]{12,}|sk-(?:proj-)?[\w-]{18,}|AIza[\w-]{32,}|(?:AKIA|ASIA)[A-Z0-9]{16}|\d{7,12}:[\w-]{31,})/],
  ["secret", /\b(?:bearer\s+[\w.~+/=-]{16,}|eyJ[A-Za-z\d_-]{12,}\.[A-Za-z\d_-]{12,}\.[A-Za-z\d_-]{12,})/i],
  ["secret", /\bauthorization["']?\s*[:=]\s*["']?basic\s+[\w+/=-]+/i],
  ["secret", credentialAssignment],
  ["secret", /\b(?:https?|postgres(?:ql)?|mysql):\/\/[^/ :'"]+:[^/@\s]+@/i],
  ["telegram", /\bpeer_[-+]?\d{6,}|tg:\/\/(?:join|privatepost)|\baddlist[_-]slug["']?\s*[:=]\s*["'][\w-]{8,}/i],
  ["telegram", /\b(?:JOB_SLUGS|AUTHORITATIVE_SLUGS|VIP_CHAT_AUTHORS|(?:TELEGRAM|TG|PRIVATE|PERSONAL)[_-](?:CHANNELS|CHATS|SLUGS))\s*=\s*(?:new Set\()?\s*\[/i],
  ["telegram", /(?:^|[\s"'`(,])@(?!(?:example|fixture|demo|test|param|type|returns?|deprecated|typedef|property|link|see|throws|license|ts-)\w*\b)[a-z][\w]{4,}\b/i],
  ["telegram", /\b(?:t\.me|telegram\.(?:me|dog))\/(?!(?:s|c)\/[%"\x60{\x24])(?:s\/)?(?!s\/|fixture[\w-]*\b|example[\w-]*\b|demo[\w-]*\b)[+\w-][\w-]*/i],
  ["telegram", /^(?=.*\bsource_kind["']?\s*:\s*["'](?:channel|supergroup|discussion_group)["'])(?=.*\bslug["']?\s*:\s*["'](?!(?:fixture|example|demo|test|peer_|peerless_fixture|shad_lectures))[\w-]{5,}["'])/i],
];
const normalized = value => value.normalize("NFKC").replace(/[\p{Cf}\u0000-\u0008\u000B-\u001F\u007F]/gu, "");
const artifact = /(?:^|\/)(?:\.env(?:$|\.)|credentials\.json$|id_(?:rsa|ed25519)$)|\.(?:sqlite\d*|db|wal|shm|pem|key|env|session|p12|pfx|kdbx)(?:$|[-.])/i;
const maxBytes = 8 * 1024 * 1024;
const publicIntegrations = new Set([
  "agy/mcp_config.json", "codex/config.toml", "pi/mcp.json", "templates/acp.json", "templates/lead.md",
  "context-bundle.mjs", "owner.mjs", "render.mjs", "smoke.mjs",
].map(name => "integrations/" + name));

function privateOverlay(name) {
  const file = unescapeLine(normalized(name));
  return (/^integrations\//i.test(file) && !publicIntegrations.has(file))
    || /(?:^|\/)(?:project-profile\.ya?ml|owner-taste\.md|private-terms\.txt|[^/]+\.local\.json)$/i.test(file);
}

const selector = /(?:--project(?:["'\x60]\s*,\s*|\s+|=)|\b(?:SB_PROJECTS?|project)["'\x60]?\s*(?::|={1,3})\s*)["'\x60]?([a-z0-9_-]+(?:[ \t]*,[ \t]*[a-z0-9_-]+)*)/gi;

function localDictionary(root, path) {
  if (path === undefined) return null;
  try {
    const file = lstatSync(path);
    if (!file.isFile() || file.size > 256 * 1024 || (file.mode & 0o077) || (process.getuid && file.uid !== process.getuid())
        || realpathSync(path).startsWith(realpathSync(root) + sep)) {
      throw Error();
    }
    const raw = new TextDecoder("utf-8", { fatal: true }).decode(readFileSync(path));
    const terms = [...new Set(raw.split(/\r?\n/).map(x => normalized(x).trim().toLowerCase()).filter(Boolean))];
    if (!terms.length || terms.some(t => t.length < 3 || t.length > 256)) throw Error();
    // Strings are data. A period, bracket or quantifier in a name is literal.
    const literals = new RegExp(terms.map(t => t.replace(/[.*+?^$(){}|[\]\\]/g, "\\$&")).join("|"), "iu");
    // A project:NAME entry also covers CLI, JSON and environment selectors.
    const projects = new Set(terms.filter(t => t.startsWith("project:")).map(t => t.slice(8)));
    return { test(value) {
      if (literals.test(value)) return true;
      if (projects.size) for (const [, names] of value.matchAll(selector)) {
        if (names.toLowerCase().split(",").some(name => projects.has(name.trim()))) return true;
      }
      return false;
    } };
  } catch { throw Error("INVALID_PRIVATE_TERMS"); }
}

function unescapeLine(raw) {
  let text = raw;
  for (let i = 0; i < 3; i++) {
    const decoded = text.replace(/\\(?:u([\da-f]{4})|x([\da-f]{2}))/gi,
      (_, wide, byte) => String.fromCharCode(parseInt(wide ?? byte, 16)))
      .replace(/(?:%[\da-f]{2})+/gi, encoded => {
        try { return decodeURIComponent(encoded); } catch { return encoded; }
      });
    if (decoded === text) break;
    text = normalized(decoded);
  }
  return text;
}

export function scanText(text, path, origin = "worktree", start = 1, dictionary = null) {
  const issues = [];
  // Check declarations spanning lines as well as the decoded single-line rules.
  const list = literalProjects.exec(text);
  if (list?.[0].includes("\n")) {
    issues.push({ path, line: start + text.slice(0, list.index).split("\n").length - 1, origin, code: "project-taxonomy" });
  }
  if (/\.json$/i.test(path)) {
    let parsed;
    try { parsed = JSON.parse(text); } catch { /* The line scan also covers partial diffs. */ }
    const queue = [parsed];
    while (queue.length) {
      const row = queue.pop();
      if (!row || typeof row !== "object") continue;
      if (["name", "project", "template"].every(key => typeof row[key] === "string")) {
        issues.push({ path, line: start, origin, code: "private-overlay" });
        break;
      }
      if (["channel", "supergroup", "discussion_group"].includes(row.source_kind)
          && typeof row.slug === "string" && !/^(?:fixture|example|demo)(?:_|$)/i.test(row.slug)) {
        issues.push({ path, line: start, origin, code: "telegram" });
        break;
      }
      for (const child of Object.values(row)) if (child && typeof child === "object") queue.push(child);
    }
  }
  const lines = text.split("\n");
  for (const [i, input] of lines.entries()) {
    const line = start + i;
    if (input.length > 64 * 1024) {
      issues.push({ path, line, origin, code: "oversize-line" });
      continue;
    }
    const original = normalized(input);
    const codes = new Set();
    for (const value of new Set([original, unescapeLine(original)])) {
      if (dictionary?.test(value)) codes.add("private-term");
      if (blockedAlias(value)) codes.add("private-host");
      for (const [code, re] of rules) if (re.test(value)) codes.add(code);
      // A formatted configuration can put the value on the next line.
      if (/[:=]\s*$/.test(value)) {
        let j = i + 1;
        while (j < lines.length && !lines[j].trim()) j++;
        if (j < lines.length && lines[j].length <= 64 * 1024) {
          const assignment = value + " " + unescapeLine(normalized(lines[j]));
          if (credentialAssignment.test(assignment)) codes.add("secret");
          if (dictionary?.test(assignment)) codes.add("private-term");
        }
      }
    }
    for (const code of codes) issues.push({ path, line, origin, code });
  }
  return issues;
}

export function gitRun(root, args, options = {}) {
  try {
    return execFileSync("git", ["-c", "core.quotepath=false", ...args], {
      cwd: root, maxBuffer: 64 * 1024 * 1024, encoding: "utf8", stdio: ["pipe", "pipe", "pipe"],
      env: { PATH: process.env.PATH, HOME: process.env.HOME, GIT_OPTIONAL_LOCKS: "0", GIT_NO_REPLACE_OBJECTS: "1" },
      ...options,
    });
  } catch {
    throw Error("Git inspection failed. Run from the repository root.");
  }
}

function filesOnDisk(root, prefix = "") {
  const result = [];
  for (const entry of readdirSync(join(root, prefix), { withFileTypes: true })) {
    const name = prefix + entry.name;
    if (entry.isDirectory()) {
      if (!["node_modules", ".benchmarks", ".git"].includes(name)) result.push(...filesOnDisk(root, name + "/"));
    } else result.push(name);
  }
  return result;
}

export function indexEntries(root) {
  if (gitRun(root, ["rev-parse", "--show-prefix"]).trim()) throw Error("Expected repository root");
  return gitRun(root, ["ls-files", "--stage", "-z"]).split("\0").filter(Boolean).map(entry => {
    const tab = entry.indexOf("\t");
    const [mode, oid, stage] = entry.slice(0, tab).split(" ");
    return { mode, oid, stage, path: entry.slice(tab + 1) };
  });
}

// Read blobs by object ID. A cleaned working copy can hide a staged credential.
export function forEachBlob(root, entries, visit) {
  for (let i = 0; i < entries.length; i += 16) {
    const batch = entries.slice(i, i + 16);
    const input = batch.map(e => e.oid).join("\n") + "\n";
    const bytes = gitRun(root, ["cat-file", "--batch"], { input: Buffer.from(input), encoding: null });
    let offset = 0;
    for (const entry of batch) {
      const line = bytes.indexOf(10, offset);
      const [oid, type, length] = bytes.toString("ascii", offset, line).split(" ");
      offset = line + 1;
      const end = offset + Number(length);
      if (oid !== entry.oid || type !== "blob" || bytes[end] !== 10) throw Error("Invalid index blob");
      visit(entry, bytes.subarray(offset, end));
      offset = end + 1;
    }
  }
}

function checkDiff(root, staged, names, dictionary) {
  const changes = gitRun(root, ["diff", ...(staged ? ["--cached"] : []), "--no-ext-diff", "--no-textconv",
    "--no-color", "--no-renames", "--unified=0", "--"]);
  const origin = staged ? "staged-diff" : "unstaged-diff";
  const issues = [];
  let path = "<diff>", line = 0;
  for (const row of changes.split("\n")) {
    if (row.startsWith("diff --git ")) line = 0;
    else if (!line && row.startsWith("+++ b/")) path = names.get(row.slice(6).trimEnd()) ?? "<diff>";
    else if (row.startsWith("@@ ")) line = Number(row.match(/ \+(\d+)/)?.[1] ?? 0);
    else if (line && row.startsWith("+")) issues.push(...scanText(row.slice(1), path, origin, line++, dictionary));
  }
  return issues;
}

export function scanRepository(root = process.cwd(), { termsFile = process.env.SB_PRIVATE_TERMS_FILE } = {}) {
  const dictionary = localDictionary(root, termsFile);
  const git = existsSync(join(root, ".git"));
  const entries = git ? indexEntries(root) : [];
  const paths = new Set(entries.map(e => e.path));
  const extra = git ? gitRun(root, ["ls-files", "--others", "--exclude-standard", "-z"]).split("\0") : filesOnDisk(root);
  for (const path of extra) if (path) paths.add(path);
  const issues = [], names = new Map();
  const add = (path, origin, code) => issues.push({ path, line: 1, origin, code });
  const inspect = (name, origin, bytes) => {
    const path = names.get(name);
    if (bytes.length > maxBytes) return add(path, origin, "oversize");
    if (bytes.subarray(0, 16).toString() === "SQLite format 3\0") return add(path, origin, "database");
    if (bytes.includes(0)) return add(path, origin, "binary");
    let text;
    try { text = new TextDecoder("utf-8", { fatal: true }).decode(bytes); }
    catch { return add(path, origin, "binary"); }
    issues.push(...scanText(text, path, origin, 1, dictionary));
  };
  for (const name of paths) {
    const hits = scanText(name, "<redacted>", "filename", 1, dictionary);
    if (privateOverlay(name)) hits.push({ path: "<redacted>", line: 1, origin: "filename", code: "private-overlay" });
    const path = hits.length || /[\p{Cc}\p{Cf}]/u.test(name) ? "<redacted>" : name;
    names.set(name, path);
    issues.push(...hits);
    if (path !== name && !hits.length) add(path, "filename", "unsafe-name");
    if (artifact.test(normalized(name))) add(path, "filename", "private-artifact");
    const file = join(root, name);
    const stat = lstatSync(file, { throwIfNoEntry: false });
    if (!stat) continue;
    if (!stat.isFile() || stat.isSymbolicLink()) add(path, "worktree", "link-or-special");
    else if (stat.size > maxBytes) add(path, "worktree", "oversize");
    else inspect(name, "worktree", readFileSync(file));
  }
  if (git) {
    const safe = entries.filter(entry => {
      if (entry.stage === "0" && ["100644", "100755"].includes(entry.mode)) return true;
      add(names.get(entry.path), "index", "unsupported-mode");
      return false;
    });
    forEachBlob(root, safe, (entry, bytes) => inspect(entry.path, "index", bytes));
    issues.push(...checkDiff(root, false, names, dictionary), ...checkDiff(root, true, names, dictionary));
  }
  return { git, files: paths.size, issues };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    const { files, git, issues } = scanRepository();
    if (issues.length) {
      for (const { path, line, origin, code } of issues) console.error(`${origin} ${path}:${line} ${code}`);
      process.exitCode = 1;
    } else console.log(`OSS hygiene passed for ${files} files (${git ? "index, worktree and both diffs" : "export"}).`);
  } catch (error) {
    console.error("OSS hygiene could not complete the scan.");
    process.exitCode = 1;
  }
}
