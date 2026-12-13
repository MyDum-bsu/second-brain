#!/usr/bin/env node
import { chmodSync, lstatSync, mkdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { forEachBlob, gitRun, indexEntries, scanRepository } from "./oss-hygiene-check.mjs";

// Never transfer the original .git directory, history, local configuration or untracked data.
export function copyIndex(root, out) {
  const from = realpathSync(root);
  const dest = join(realpathSync(dirname(resolve(out))), basename(resolve(out)));
  if (dest === from || dest.startsWith(from + sep) || lstatSync(dest, { throwIfNoEntry: false })) {
    throw Error("FRESH_EXTERNAL_DESTINATION_REQUIRED");
  }
  const entries = indexEntries(from);
  const report = scanRepository(from);
  if (!entries.length || report.issues.length || !report.git || JSON.stringify(indexEntries(from)) !== JSON.stringify(entries)) {
    throw Error("FAILED_HYGIENE_OR_CHANGED_INDEX");
  }
  mkdirSync(dest, { mode: 0o700 });
  try {
    forEachBlob(from, entries, ({ path, mode }, bytes) => {
      if (path.split("/").some(s => ["", ".", "..", ".git"].includes(s.toLowerCase()))
          || !["100644", "100755"].includes(mode)) throw Error("INVALID_ENTRY");
      const name = resolve(dest, path);
      if (!name.startsWith(dest + sep)) throw Error("INVALID_ENTRY");
      mkdirSync(dirname(name), { recursive: true, mode: 0o755 });
      writeFileSync(name, bytes, { flag: "wx", mode: 0o600 });
      chmodSync(name, mode === "100755" ? 0o755 : 0o644);
    });
    const checked = scanRepository(dest);
    if (checked.git || checked.files !== entries.length || checked.issues.length) throw Error("EXPORT_HYGIENE_FAILED");
    return checked;
  } catch (error) {
    rmSync(dest, { recursive: true, force: true });
    throw error;
  }
}

function cleanHead(root) {
  if (gitRun(root, ["status", "--porcelain=v1", "-z", "--untracked-files=all"])) throw Error("DIRTY_CHECKOUT");
  return gitRun(root, ["rev-parse", "--verify", "HEAD"]).trim();
}

export function exportRelease(root, out) {
  const commit = cleanHead(root);
  const { files } = copyIndex(root, out);
  if (cleanHead(root) !== commit) throw Error("HEAD_CHANGED_DISCARD_EXPORT");
  return { files, commit, history: false };
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    if (process.argv.length !== 3) throw Error("ONE_DESTINATION_REQUIRED");
    console.log(JSON.stringify(exportRelease(process.cwd(), process.argv[2])));
  } catch (err) {
    console.error(/^[A-Z_]+$/.test(err.message) ? err.message : "EXPORT_FAILED");
    process.exitCode = 1;
  }
}
