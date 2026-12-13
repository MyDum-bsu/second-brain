#!/usr/bin/env node
import { lstatSync, readFileSync, realpathSync } from "node:fs";
import { isAbsolute, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { parse, settings, safeError } from "../src/agent/options.mjs";
import { scopeFor } from "../src/memory/policy.mjs";

const templates = Object.freeze({
  agy: "agy/mcp_config.json", codex: "codex/config.toml", pi: "pi/mcp.json",
  acp: "templates/acp.json", lead: "templates/lead.md",
});
export const profiles = Object.freeze(Object.fromEntries(["agy", "codex", "pi"].map(template =>
  [template, Object.freeze({ template, project: "shared", flexible: true })])));

// A local alias selects a fixed template and scope. Never accept a command,
// executable module, path, argument list or environment from the overlay.
export function loadProfiles() {
  const path = process.env.SB_INTEGRATIONS_FILE;
  if (path === undefined) return profiles;
  try {
    const stat = lstatSync(path);
    if (!isAbsolute(path) || !stat.isFile() || stat.size > 256 * 1024 || (stat.mode & 0o077)
        || (process.getuid && stat.uid !== process.getuid())
        || realpathSync(path).startsWith(resolve(import.meta.dirname, "..") + sep)) throw Error();
    const aliases = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(readFileSync(path)));
    if (!Array.isArray(aliases) || !aliases.length) throw Error();
    const result = { ...profiles };
    for (const entry of aliases) {
      const { name, template, project } = entry;
      if (Object.keys(entry).length !== 3 || typeof name !== "string" || !/^[a-z][a-z0-9_-]{0,63}$/.test(name)
          || Object.hasOwn(result, name) || typeof template !== "string" || !Object.hasOwn(templates, template)
          || scopeFor("all", project) === "all") throw Error();
      result[name] = Object.freeze({ template, project, flexible: false });
    }
    return Object.freeze(result);
  } catch { throw Error("INVALID_PRIVATE_PROFILES"); }
}

export function render(client, { db, project, preload = false } = {}) {
  const registry = loadProfiles();
  if (typeof client !== "string" || !Object.hasOwn(registry, client)) throw Error("UNKNOWN_PROFILE");
  const profile = registry[client];
  if (typeof preload !== "boolean" || (preload && profile.template === "lead")) throw Error("INVALID_PRELOAD");
  const selected = project ?? (profile.flexible ? process.env.SB_PROJECT : undefined) ?? profile.project;
  const scope = scopeFor(process.env.SB_PROJECT ?? "all", selected);
  if (scope === "all" || (!profile.flexible && scope !== profile.project)) throw Error("UNSAFE_PROJECT");
  if (typeof db !== "string" || !db || /[\p{Cc}\p{Cf}]|\$\{|\{\{/u.test(db)) throw Error("INVALID_DB");
  const bindings = { NODE: process.execPath, SERVER: resolve(import.meta.dirname, "../bin/sb-mcp.mjs"),
    DB: resolve(db), PROJECT: scope };
  const template = readFileSync(resolve(import.meta.dirname, templates[profile.template]), "utf8");
  if (profile.template === "lead") return template.replaceAll("{{PROJECT}}", scope);
  // JSON basic strings are also valid TOML strings for these absolute paths.
  return template.replace(/"\{\{([A-Z]+)\}\}"/g, (_, key) => {
    const value = JSON.stringify(bindings[key]);
    return preload && key === "SERVER" ? value + ', "--preload"' : value;
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const { values, positionals } = parse(process.argv.slice(2), ["db", "project", "client", "preload"]);
    if (positionals.length) throw Error("UNKNOWN_PROFILE");
    const { db } = settings(values);
    process.stdout.write(render(values.client, { db, project: values.project, preload: values.preload }));
  } catch (err) {
    console.error(safeError(err));
    process.exitCode = 1;
  }
}
