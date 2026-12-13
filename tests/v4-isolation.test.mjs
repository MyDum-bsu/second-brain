import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

test("test databases use the configured temporary directory, independent of the checkout and HOME", () => {
  const file = readFileSync(new URL("./second-brain.test.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(file, /resolve\(process\.cwd\(\), "\.test-work/);
  assert.match(file, /mkdtempSync\(join\(tmpdir\(\)/);
});

test("offline Python compatibility probes leave the source tree free of bytecode", () => {
  const probe = readFileSync(new URL("./pi-mem-03-calibration-sync.test.mjs", import.meta.url), "utf8");
  assert.match(probe, /spawnSync\(pythonBin, \["-B", probePath\]/);
  const scripts = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")).scripts;
  assert.match(scripts["test:mtproto"], /^python3 -B -m unittest/);
});
