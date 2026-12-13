import { closeSync, openSync, readFileSync, statSync, unlinkSync, writeSync } from "node:fs";

import { tmpdir } from "node:os";
import { join } from "node:path";

const DEFAULT_LOCK_PATH = join(tmpdir(), "second-brain-legacy.lock");

/**
 * Lightweight cross-process advisory file lock for serializing vault.sqlite writes
 * across concurrent Gemini + OpenAI background workers without SQLITE_BUSY errors.
 */
export async function withVaultWriteLock(
  fn,
  { lockPath = DEFAULT_LOCK_PATH, timeoutMs = 90_000, staleMs = 180_000 } = {}
) {
  const deadline = Date.now() + timeoutMs;
  let acquired = false;
  let fd = null;

  while (!acquired) {
    try {
      fd = openSync(lockPath, "wx", 0o600);
      writeSync(fd, `${process.pid} ${new Date().toISOString()}\n`);
      closeSync(fd);
      fd = null;
      acquired = true;
      break;
    } catch (err) {
      if (err?.code !== "EEXIST") throw err;
      // Recover stale lock if owner died
      try {
        const st = statSync(lockPath);
        if (Date.now() - st.mtimeMs > staleMs) {
          unlinkSync(lockPath);
          continue;
        }
      } catch {
        continue;
      }
      if (Date.now() >= deadline) {
        let holder = "";
        try { holder = readFileSync(lockPath, "utf8").trim(); } catch {}
        throw new Error(`VAULT_LOCK_TIMEOUT after ${timeoutMs}ms (holder=${holder})`);
      }
      await new Promise((r) => setTimeout(r, 80 + Math.floor(Math.random() * 140)));
    }
  }

  try {
    return await fn();
  } finally {
    try { unlinkSync(lockPath); } catch {}
  }
}
