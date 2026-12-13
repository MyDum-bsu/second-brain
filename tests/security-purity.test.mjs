import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const PURE_MODULES = [
  "src/vault/fence.mjs",
  "src/vault/store.mjs",
  "src/telegram-harvester/public-http.mjs",
  "src/intelligence/gemini4.mjs",
  "src/intelligence/extractor.mjs",
  "src/second-brain/exporter.mjs",
  "src/second-brain/radars.mjs",
  "src/second-brain/consensus.mjs",
];

test("Shima DATA_ONLY static import purity: zero child_process imports in vault/harvester/intelligence modules", () => {
  for (const rel of PURE_MODULES) {
    const src = readFileSync(join(process.cwd(), rel), "utf8");
    assert.doesNotMatch(src, /child_process/, `${rel} must not import child_process`);
    assert.doesNotMatch(src, /\beval\s*\(/, `${rel} must not call eval`);
  }
});
