#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { openVault } from "../src/vault/store.mjs";

const dbPath = process.argv.includes("--db")
  ? process.argv[process.argv.indexOf("--db") + 1]
  : legacyPath("vault.sqlite");
const dryRun = process.argv.includes("--dry-run");
const store = openVault(dbPath, { readOnly: dryRun });
try {
  const res = store.canonicalizeNearDuplicateCards({ dryRun });
  console.log(JSON.stringify(res, null, 2));
} finally {
  store.close();
}
