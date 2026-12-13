#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
/**
 * Legacy SHAD material collector ($0 LLM, <= $2.00 GCP gemini-embedding-2 cap).
 *
 * Harvests:
 *   - Public course repositories (1 at a time -> strip .git -> Drive -> parse/chunk -> delete temp)
 *   - 6 Yandex/SHAD Handbooks (contest.yandex.ru/tracks/{ml,math,cpp,algorithms,python,linux}/)
 *   - SHAD Courses Syllabus (https://shad.yandex.ru/courses)
 *
 * Indexes cleanly into vault.sqlite under cross-process lock,
 * writes lightweight hub summaries to the legacy state directory under second-brain/shad-open/,
 * and enforces a strict $2.00 hard cap on gemini-embedding-2.
 */

import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

import { openVault } from "../src/vault/store.mjs";
import { loadGeminiApiKey } from "../src/intelligence/gemini4.mjs";
import { withVaultWriteLock } from "./vault-lock.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXTRACTOR_PY = path.join(__dirname, "shad_open_extract.py");

export const EMBED_MODEL = "gemini-embedding-2";
export const EMBED_DIMS = 768;
export const EMBED_USD_PER_1M_TOKENS = 0.15;
export const DEFAULT_BUDGET_USD = 2.0;
export const MAX_BUDGET_USD = 2.0;
export const EMBED_BATCH_SIZE = 50;
export const VAULT_WRITE_BATCH = 150;
export const REFERENCE_POSTED_AT = "2024-01-01T00:00:00Z";

const DEFAULT_VAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_STATE_DB = legacyPath("shad-open-harvest/state.sqlite");
const DEFAULT_WORK_DIR = legacyPath("shad-open-work");
const DEFAULT_HUB_DIR = legacyPath("second-brain/shad-open");
const DEFAULT_GDRIVE_ROOT = process.env.SB_SHAD_ARCHIVE_ROOT || "";

export function createCatalog(urls) {
  if (!Array.isArray(urls) || !urls.length || urls.length > 500) throw Error("INVALID_CATALOG");
  const seen = new Set();
  return urls.map((url, i) => {
    const match = typeof url === "string"
      && /^https:\/\/(?:github|gitlab)\.com\/([\w][\w.-]{0,79})\/([\w][\w.-]{0,99})$/.exec(url);
    if (!match || url.endsWith(".git")) throw Error("INVALID_CATALOG");
    const [, org, repo] = match;
    const key = (org + "__" + repo).toLowerCase();
    if (seen.has(key)) throw Error("INVALID_CATALOG");
    seen.add(key);
    return { url, org, repo, tier: i < 2 ? 1 : 2, exportDigest: i === 0, maxChunks: i < 2 ? 0 : 1000 };
  });
}

export const REPO_CATALOG = process.env.SB_SHAD_CATALOG
  ? createCatalog(JSON.parse(readFileSync(process.env.SB_SHAD_CATALOG, "utf8")))
  : [
  // Tier 1: Priority #1 & Core Systems/DL/ML
  { url: "https://github.com/yandexdataschool/ai_agents_course", org: "yandexdataschool", repo: "ai_agents_course", tier: 1, exportDigest: true, maxChunks: 0 },
  { url: "https://github.com/yandexdataschool/nlp_course", org: "yandexdataschool", repo: "nlp_course", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/recsys_course", org: "yandexdataschool", repo: "recsys_course", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/Practical_DL", org: "yandexdataschool", repo: "Practical_DL", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/Practical_RL", org: "yandexdataschool", repo: "Practical_RL", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/cuda_course", org: "yandexdataschool", repo: "cuda_course", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/gpu_parallel", org: "yandexdataschool", repo: "gpu_parallel", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/dlatscale_draft", org: "yandexdataschool", repo: "dlatscale_draft", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/algorithms", org: "yandexdataschool", repo: "algorithms", tier: 1, maxChunks: 1200 },
  { url: "https://github.com/yandexdataschool/ML-Handbook-materials", org: "yandexdataschool", repo: "ML-Handbook-materials", tier: 1, maxChunks: 1200 },

  // Tier 2: Additional courses
  { url: "https://github.com/yandexdataschool/deep_vision_and_graphics", org: "yandexdataschool", repo: "deep_vision_and_graphics", tier: 2, maxChunks: 1000 },
  { url: "https://github.com/yandexdataschool/speech_course", org: "yandexdataschool", repo: "speech_course", tier: 2, maxChunks: 1000 },
  { url: "https://github.com/yandexdataschool/sdc_course", org: "yandexdataschool", repo: "sdc_course", tier: 2, maxChunks: 1000 },
  { url: "https://github.com/yandexdataschool/crowd_course", org: "yandexdataschool", repo: "crowd_course", tier: 2, maxChunks: 1000 },
  { url: "https://github.com/yandexdataschool/cpp0_course", org: "yandexdataschool", repo: "cpp0_course", tier: 2, maxChunks: 1000 },
  { url: "https://github.com/girafe-ai/ml-course", org: "girafe-ai", repo: "ml-course", tier: 2, maxChunks: 1200 },
  { url: "https://github.com/girafe-ai/recsys", org: "girafe-ai", repo: "recsys", tier: 2, maxChunks: 1000 },
];

export const HANDBOOK_SLUGS = ["ml", "math", "cpp", "algorithms", "python", "linux"];

export function sha256Hex(str) {
  return createHash("sha256").update(String(str || ""), "utf8").digest("hex");
}

export function deterministicMsgId(key) {
  // 48-bit positive integer derived from sha256(key), guaranteed >= 1 and <= Number.MAX_SAFE_INTEGER
  const n = Number.parseInt(sha256Hex(key).slice(0, 12), 16);
  return Math.max(1, n);
}

/**
 * Conservative token estimator for multilingual (Russian + English + LaTeX) text.
 * UTF-8 bytes / 3 is ~1.25x-1.35x real SentencePiece tokens so tracked USD >= actual GCP billing.
 */
export function estimateTokens(text) {
  const bytes = Buffer.byteLength(String(text || ""), "utf8");
  return Math.max(1, Math.ceil(bytes / 3));
}

export function estimateEmbedCostUsd(tokens) {
  return (Math.max(0, Number(tokens) || 0) / 1_000_000) * EMBED_USD_PER_1M_TOKENS;
}

export function makeRepoSourceSlug(org, repo) {
  const normOrg = org.toLowerCase();
  if (normOrg === "yandexdataschool") {
    return `shad-open/${repo}`;
  }
  return `shad-open/${org}__${repo}`;
}

export function formatChunkRawText(rec) {
  return [
    `[${rec.doc_kind} | ${rec.source_slug} | ${rec.title}]`,
    `Source: ${rec.permalink}`,
    `Drive: ${rec.gdrive_path}`,
    "",
    rec.body,
  ].join("\n");
}

export function openStateDb(dbPath = DEFAULT_STATE_DB) {
  mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA busy_timeout = 30000;

    CREATE TABLE IF NOT EXISTS items (
      item_key TEXT PRIMARY KEY,
      item_kind TEXT NOT NULL,
      title TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'pending',
      drive_uploaded INTEGER NOT NULL DEFAULT 0,
      files_parsed INTEGER NOT NULL DEFAULT 0,
      chapters_count INTEGER NOT NULL DEFAULT 0,
      chunks_indexed INTEGER NOT NULL DEFAULT 0,
      vectors_added INTEGER NOT NULL DEFAULT 0,
      embed_tokens INTEGER NOT NULL DEFAULT 0,
      embed_cost_usd REAL NOT NULL DEFAULT 0,
      meta_json TEXT NOT NULL DEFAULT '{}',
      error TEXT,
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );

    CREATE TABLE IF NOT EXISTS usage_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      item_key TEXT NOT NULL,
      model TEXT NOT NULL,
      batch_size INTEGER NOT NULL,
      est_tokens INTEGER NOT NULL,
      cost_usd REAL NOT NULL,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
  `);
  return db;
}

export function getSpentUsd(stateDb) {
  const row = stateDb.prepare(`SELECT COALESCE(SUM(cost_usd), 0) AS s FROM usage_log`).get();
  return Number(row?.s || 0);
}

export function createBudgetTracker(stateDb, budgetUsd = DEFAULT_BUDGET_USD) {
  const cap = Math.min(MAX_BUDGET_USD, Math.max(1e-7, Number(budgetUsd) || DEFAULT_BUDGET_USD));
  let spent = getSpentUsd(stateDb);
  let halted = spent >= cap;

  return {
    cap,
    get spent() {
      return spent;
    },
    get remaining() {
      return Math.max(0, cap - spent);
    },
    get halted() {
      return halted;
    },
    canAfford(estCost) {
      if (halted) return false;
      return spent + estCost <= cap + 1e-9;
    },
    record({ itemKey, model = EMBED_MODEL, batchSize, estTokens, costUsd }) {
      stateDb
        .prepare(`INSERT INTO usage_log (item_key, model, batch_size, est_tokens, cost_usd) VALUES (?, ?, ?, ?, ?)`)
        .run(itemKey, model, batchSize, estTokens, costUsd);
      spent += costUsd;
      if (spent >= cap - 1e-6) halted = true;
    },
    halt() {
      halted = true;
    },
  };
}

export async function batchEmbedTexts({
  texts,
  apiKey,
  model = EMBED_MODEL,
  outputDimensionality = EMBED_DIMS,
  fetchImpl = fetch,
  retries = 4,
}) {
  if (model !== EMBED_MODEL) {
    throw new Error(`FORBIDDEN_EMBED_MODEL: ${model} (only ${EMBED_MODEL} allowed)`);
  }
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:batchEmbedContents?key=${encodeURIComponent(apiKey)}`;
  const requests = texts.map((t) => ({
    model: `models/${model}`,
    content: { parts: [{ text: String(t || "").slice(0, 12000) }] },
    outputDimensionality,
  }));

  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetchImpl(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ requests }),
        signal: AbortSignal.timeout(60_000),
      });
      if (res.ok) {
        const data = await res.json();
        const embs = data?.embeddings;
        if (!Array.isArray(embs) || embs.length !== texts.length) {
          throw new Error(`GEMINI_BATCH_EMBED_MISMATCH: expected ${texts.length}, got ${embs?.length}`);
        }
        return embs.map((e) => {
          if (!Array.isArray(e?.values) || e.values.length !== outputDimensionality) {
            throw new Error(`GEMINI_EMBED_DIM_MISMATCH: got ${e?.values?.length}`);
          }
          return e.values;
        });
      }
      const errBody = await res.text().catch(() => "");
      if ((res.status === 429 || res.status >= 500) && attempt < retries) {
        await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
        continue;
      }
      throw new Error(`GEMINI_BATCH_EMBED_HTTP_${res.status}: ${errBody.slice(0, 300)}`);
    } catch (err) {
      lastErr = err;
      if (attempt < retries && !String(err?.message || "").includes("HTTP_400") && !String(err?.message || "").includes("HTTP_403")) {
        await new Promise((r) => setTimeout(r, 1500 * Math.pow(2, attempt)));
        continue;
      }
      throw err;
    }
  }
  throw lastErr || new Error("GEMINI_BATCH_EMBED_FAILED");
}

function runCmd(cmd, args, { timeoutMs = 600_000, cwd = undefined } = {}) {
  const res = spawnSync(cmd, args, {
    cwd,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
    timeout: timeoutMs,
  });
  if (res.error) throw res.error;
  if (res.status !== 0) {
    throw new Error(`${cmd} ${args.slice(0, 4).join(" ")} failed (exit ${res.status}): ${(res.stderr || res.stdout || "").slice(0, 500)}`);
  }
  return res.stdout || "";
}

function rcloneUploadDir(localDir, remotePath, retries = 3) {
  let lastErr = null;
  for (let attempt = 0; attempt < retries; attempt += 1) {
    try {
      runCmd(
        "rclone",
        [
          "copy",
          localDir,
          remotePath,
          "--transfers=6",
          "--checkers=8",
          "--exclude=.git/**",
          "--exclude=**/.git/**",
          "--exclude=**/__pycache__/**",
          "--exclude=**/node_modules/**",
          "--fast-list",
          "--retries=3",
          "--low-level-retries=5",
        ],
        { timeoutMs: 900_000 }
      );
      return;
    } catch (err) {
      lastErr = err;
      if (attempt + 1 < retries) {
        Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 3000 * (attempt + 1));
      }
    }
  }
  throw lastErr;
}

export async function ingestJsonlIntoVault({
  jsonlPath,
  itemKey,
  vaultDbPath,
  budget,
  apiKey,
  embedFn = batchEmbedTexts,
  lockPath,
}) {
  if (!existsSync(jsonlPath)) {
    return { chunksIndexed: 0, vectorsAdded: 0, embedTokens: 0, embedCostUsd: 0 };
  }
  const lines = readFileSync(jsonlPath, "utf8")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) {
    return { chunksIndexed: 0, vectorsAdded: 0, embedTokens: 0, embedCostUsd: 0 };
  }

  const records = lines.map((l) => JSON.parse(l));
  const pendingForEmbed = [];
  let chunksIndexed = 0;

  // Phase 1: Write sources + posts + FTS5 in short locked chunks so other workers never block
  for (let i = 0; i < records.length; i += VAULT_WRITE_BATCH) {
    const slice = records.slice(i, i + VAULT_WRITE_BATCH);
    await withVaultWriteLock(
      async () => {
        const store = openVault(vaultDbPath);
        try {
          store.db.exec("PRAGMA busy_timeout = 30000;");
          const sourceCache = new Map();
          const checkEmbStmt = store.db.prepare(`SELECT content_sha256 FROM vault_embeddings WHERE entity_key = ? AND model = ?`);
          store.db.exec("BEGIN IMMEDIATE");
          try {
            for (const rec of slice) {
              let src = sourceCache.get(rec.source_slug);
              if (!src) {
                src = store.upsertSource({
                  slug: rec.source_slug,
                  title: rec.source_title,
                  source_kind: "channel",
                  folder_tag: rec.folder_tag,
                  sync_mode: "disabled",
                  tags: [rec.doc_kind, rec.source_slug],
                });
                sourceCache.set(rec.source_slug, src);
              }

              const msgId = deterministicMsgId(`${rec.source_slug}:${rec.rel_path}:${rec.chunk_idx}`);
              const rawText = formatChunkRawText(rec);
              const postRow = store.upsertPost(
                {
                  source_id: src.source_id,
                  msg_id: msgId,
                  permalink: rec.permalink,
                  posted_at: REFERENCE_POSTED_AT,
                  author_name: rec.source_title,
                  raw_text: rawText,
                  has_media: 0,
                  media_kind: rec.doc_kind,
                  media_caption: `${rec.doc_kind} | ${rec.gdrive_path}`,
                  truncation_state: "complete",
                  ingest_stage: "http_s",
                  links: [{ url: rec.permalink, anchor_text: rec.title }],
                },
                rec.source_slug
              );
              chunksIndexed += 1;

              const entityKey = `post:${postRow.post_pk}`;
              const embedHash = sha256Hex(rawText);
              const existing = checkEmbStmt.get(entityKey, EMBED_MODEL);
              if (!existing || existing.content_sha256 !== embedHash) {
                pendingForEmbed.push({
                  entityKey,
                  docPk: String(postRow.post_pk),
                  text: rawText,
                  contentSha256: embedHash,
                  estTokens: estimateTokens(rawText),
                });
              }
            }
            store.db.exec("COMMIT");
          } catch (err) {
            try { store.db.exec("ROLLBACK"); } catch {}
            throw err;
          }
        } finally {
          store.close();
        }
      },
      { lockPath }
    );
  }

  // Phase 2: Batch-embed outside SQLite lock, respecting hard $2.00 budget cap, then write vectors under lock
  let vectorsAdded = 0;
  let totalTokens = 0;
  let totalCostUsd = 0;

  let idx = 0;
  while (idx < pendingForEmbed.length && !budget.halted) {
    const batch = [];
    let batchTokens = 0;
    let batchBytes = 0;
    while (idx < pendingForEmbed.length && batch.length < EMBED_BATCH_SIZE) {
      const item = pendingForEmbed[idx];
      const itemBytes = Buffer.byteLength(item.text.slice(0, 12000), "utf8");
      if (batch.length > 0 && batchBytes + itemBytes > 320_000) break;
      const nextCost = estimateEmbedCostUsd(batchTokens + item.estTokens);
      if (!budget.canAfford(nextCost)) {
        if (batch.length === 0) {
          budget.halt();
        }
        break;
      }
      batch.push(item);
      batchTokens += item.estTokens;
      batchBytes += itemBytes;
      idx += 1;
    }

    if (batch.length === 0) break;

    const batchCostUsd = estimateEmbedCostUsd(batchTokens);
    const vectors = await embedFn({
      texts: batch.map((b) => b.text),
      apiKey,
      model: EMBED_MODEL,
      outputDimensionality: EMBED_DIMS,
    });
    budget.record({
      itemKey,
      model: EMBED_MODEL,
      batchSize: batch.length,
      estTokens: batchTokens,
      costUsd: batchCostUsd,
    });
    totalTokens += batchTokens;
    totalCostUsd += batchCostUsd;

    await withVaultWriteLock(
      async () => {
        const store = openVault(vaultDbPath);
        try {
          store.db.exec("PRAGMA busy_timeout = 30000;");
          store.db.exec("BEGIN IMMEDIATE");
          try {
            for (let j = 0; j < batch.length; j += 1) {
              const b = batch[j];
              store.upsertEmbedding({
                entity_key: b.entityKey,
                doc_kind: "post",
                doc_pk: b.docPk,
                model: EMBED_MODEL,
                values: vectors[j],
                content_sha256: b.contentSha256,
              });
              vectorsAdded += 1;
            }
            store.db.exec("COMMIT");
          } catch (err) {
            try { store.db.exec("ROLLBACK"); } catch {}
            throw err;
          }
        } finally {
          store.close();
        }
      },
      { lockPath }
    );
  }

  return { chunksIndexed, vectorsAdded, embedTokens: totalTokens, embedCostUsd: totalCostUsd };
}

function upsertItemState(stateDb, row) {
  stateDb
    .prepare(
      `INSERT INTO items (
         item_key, item_kind, title, status, drive_uploaded, files_parsed, chapters_count,
         chunks_indexed, vectors_added, embed_tokens, embed_cost_usd, meta_json, error, updated_at
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ','now'))
       ON CONFLICT(item_key) DO UPDATE SET
         status = excluded.status,
         drive_uploaded = excluded.drive_uploaded,
         files_parsed = excluded.files_parsed,
         chapters_count = excluded.chapters_count,
         chunks_indexed = excluded.chunks_indexed,
         vectors_added = excluded.vectors_added,
         embed_tokens = excluded.embed_tokens,
         embed_cost_usd = excluded.embed_cost_usd,
         meta_json = excluded.meta_json,
         error = excluded.error,
         updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now')`
    )
    .run(
      row.itemKey,
      row.itemKind,
      row.title,
      row.status,
      row.driveUploaded ? 1 : 0,
      row.filesParsed || 0,
      row.chaptersCount || 0,
      row.chunksIndexed || 0,
      row.vectorsAdded || 0,
      row.embedTokens || 0,
      row.embedCostUsd || 0,
      JSON.stringify(row.meta || {}),
      row.error || null
    );
}

async function processSyllabus({ stateDb, opts, budget, apiKey }) {
  const itemKey = "syllabus:shad-courses";
  const prev = stateDb.prepare(`SELECT status FROM items WHERE item_key = ?`).get(itemKey);
  if (prev?.status === "done" && !opts.force) {
    console.log(`[skip] ${itemKey} already done`);
    return;
  }

  const workSub = path.join(opts.workDir, "syllabus");
  rmSync(workSub, { recursive: true, force: true });
  mkdirSync(workSub, { recursive: true });
  const jsonlPath = path.join(workSub, "chunks.jsonl");

  try {
    console.log(`[syllabus] fetching https://shad.yandex.ru/courses ...`);
    const out = runCmd("python3", [EXTRACTOR_PY, "fetch-syllabus", "--archive-root", opts.gdriveRoot, "--out-dir", workSub, "--out-jsonl", jsonlPath]);
    const stats = JSON.parse(out.trim().split("\n").pop());

    // Copy to local hub second-brain dir
    mkdirSync(opts.hubDir, { recursive: true });
    copyFileSync(path.join(workSub, "shad-courses-syllabus.md"), path.join(opts.hubDir, "shad-courses-syllabus.md"));
    copyFileSync(path.join(workSub, "shad-courses-syllabus.json"), path.join(opts.hubDir, "shad-courses-syllabus.json"));

    // Upload to Drive (only md + json, not chunks.jsonl)
    let driveUploaded = false;
    if (!opts.skipDrive) {
      const uploadDir = path.join(workSub, "_drive");
      mkdirSync(uploadDir, { recursive: true });
      copyFileSync(path.join(workSub, "shad-courses-syllabus.md"), path.join(uploadDir, "shad-courses-syllabus.md"));
      copyFileSync(path.join(workSub, "shad-courses-syllabus.json"), path.join(uploadDir, "shad-courses-syllabus.json"));
      rcloneUploadDir(uploadDir, `${opts.gdriveRoot}/syllabus`);
      driveUploaded = true;
    }

    const ing = await ingestJsonlIntoVault({
      jsonlPath,
      itemKey,
      vaultDbPath: opts.vaultDb,
      budget,
      apiKey,
    });

    upsertItemState(stateDb, {
      itemKey,
      itemKind: "shad_syllabus",
      title: "SHAD Courses Syllabus (shad.yandex.ru/courses)",
      status: "done",
      driveUploaded,
      filesParsed: 1,
      chaptersCount: stats.courses,
      chunksIndexed: ing.chunksIndexed,
      vectorsAdded: ing.vectorsAdded,
      embedTokens: ing.embedTokens,
      embedCostUsd: ing.embedCostUsd,
      meta: stats,
    });
    console.log(
      `[DONE] ${itemKey} | courses=${stats.courses} | chunks=${ing.chunksIndexed} | vectors=${ing.vectorsAdded} | spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`
    );
  } catch (err) {
    upsertItemState(stateDb, {
      itemKey,
      itemKind: "shad_syllabus",
      title: "SHAD Courses Syllabus",
      status: "error",
      error: String(err?.message || err),
    });
    console.error(`[ERROR] ${itemKey}: ${err?.message || err}`);
  } finally {
    rmSync(workSub, { recursive: true, force: true });
  }
}

async function processHandbook({ slug, stateDb, opts, budget, apiKey }) {
  const itemKey = `handbook:${slug}`;
  const prev = stateDb.prepare(`SELECT status FROM items WHERE item_key = ?`).get(itemKey);
  if (prev?.status === "done" && !opts.force) {
    console.log(`[skip] ${itemKey} already done`);
    return;
  }

  const workSub = path.join(opts.workDir, `handbook_${slug}`);
  rmSync(workSub, { recursive: true, force: true });
  mkdirSync(workSub, { recursive: true });
  const hbRoot = path.join(workSub, "data");
  const jsonlPath = path.join(workSub, "chunks.jsonl");

  try {
    console.log(`[handbook] fetching contest.yandex.ru/tracks/${slug}/ ...`);
    const out = runCmd(
      "python3",
      [EXTRACTOR_PY, "fetch-handbooks", "--archive-root", opts.gdriveRoot, "--slugs", slug, "--out-dir", hbRoot, "--out-jsonl", jsonlPath, "--rate", "2.5"],
      { timeoutMs: 900_000 }
    );
    const stats = JSON.parse(out.trim().split("\n").pop());
    const hbStats = stats.by_handbook?.[slug] || {};

    let driveUploaded = false;
    if (!opts.skipDrive) {
      rcloneUploadDir(path.join(hbRoot, slug), `${opts.gdriveRoot}/handbooks/${slug}`);
      driveUploaded = true;
    }

    const ing = await ingestJsonlIntoVault({
      jsonlPath,
      itemKey,
      vaultDbPath: opts.vaultDb,
      budget,
      apiKey,
    });

    upsertItemState(stateDb, {
      itemKey,
      itemKind: "yandex_handbook",
      title: `Yandex Handbook: ${slug}`,
      status: "done",
      driveUploaded,
      filesParsed: hbStats.fetched_chapters || 0,
      chaptersCount: hbStats.fetched_chapters || 0,
      chunksIndexed: ing.chunksIndexed,
      vectorsAdded: ing.vectorsAdded,
      embedTokens: ing.embedTokens,
      embedCostUsd: ing.embedCostUsd,
      meta: hbStats,
    });
    console.log(
      `[DONE] ${itemKey} | chapters=${hbStats.fetched_chapters}/${hbStats.toc_chapters} | chunks=${ing.chunksIndexed} | vectors=${ing.vectorsAdded} | spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`
    );
  } catch (err) {
    upsertItemState(stateDb, {
      itemKey,
      itemKind: "yandex_handbook",
      title: `Yandex Handbook: ${slug}`,
      status: "error",
      error: String(err?.message || err),
    });
    console.error(`[ERROR] ${itemKey}: ${err?.message || err}`);
  } finally {
    rmSync(workSub, { recursive: true, force: true });
  }
}

async function processRepo({ entry, stateDb, opts, budget, apiKey }) {
  const itemKey = `repo:${entry.org}__${entry.repo}`;
  const prev = stateDb.prepare(`SELECT status FROM items WHERE item_key = ?`).get(itemKey);
  if (prev?.status === "done" && !opts.force) {
    console.log(`[skip] ${itemKey} already done`);
    return;
  }

  const workSub = path.join(opts.workDir, `repo_${entry.org}__${entry.repo}`);
  rmSync(workSub, { recursive: true, force: true });
  mkdirSync(workSub, { recursive: true });
  const repoDir = path.join(workSub, "src");
  const jsonlPath = path.join(workSub, "chunks.jsonl");
  const sourceSlug = makeRepoSourceSlug(entry.org, entry.repo);
  const gdrivePrefix = `${opts.gdriveRoot}/repos/${entry.org}__${entry.repo}`;

  try {
    console.log(`[repo] cloning ${entry.url} ...`);
    runCmd("git", ["clone", "--depth=1", "--single-branch", entry.url, repoDir], { timeoutMs: 420_000 });
    let branch = "main";
    try {
      branch = execFileSync("git", ["-C", repoDir, "rev-parse", "--abbrev-ref", "HEAD"], { encoding: "utf8" }).trim() || "main";
    } catch {}
    // Immediately strip .git to save disk and prevent uploading git internals to Drive
    rmSync(path.join(repoDir, ".git"), { recursive: true, force: true });

    let driveUploaded = false;
    if (!opts.skipDrive) {
      rcloneUploadDir(repoDir, gdrivePrefix);
      driveUploaded = true;
    }

    const pyArgs = [
      EXTRACTOR_PY,
      "parse-repo",
      "--repo-dir", repoDir,
      "--org", entry.org,
      "--repo", entry.repo,
      "--source-slug", sourceSlug,
      "--base-url", entry.url,
      "--branch", branch,
      "--gdrive-prefix", gdrivePrefix,
      "--out-jsonl", jsonlPath,
      "--max-chunks", String(entry.maxChunks ?? opts.maxChunksPerRepo),
    ];
    if (entry.exportDigest) {
      pyArgs.push("--export-digest-dir", path.join(opts.hubDir, entry.repo));
    }

    const out = runCmd("python3", pyArgs, { timeoutMs: 600_000 });
    const stats = JSON.parse(out.trim().split("\n").pop());

    // Delete cloned repo BEFORE embedding so peak disk stays minimal
    rmSync(repoDir, { recursive: true, force: true });

    const ing = await ingestJsonlIntoVault({
      jsonlPath,
      itemKey,
      vaultDbPath: opts.vaultDb,
      budget,
      apiKey,
    });

    upsertItemState(stateDb, {
      itemKey,
      itemKind: "shad_open_repo",
      title: `${entry.org}/${entry.repo}`,
      status: "done",
      driveUploaded,
      filesParsed: stats.files_parsed || 0,
      chaptersCount: 0,
      chunksIndexed: ing.chunksIndexed,
      vectorsAdded: ing.vectorsAdded,
      embedTokens: ing.embedTokens,
      embedCostUsd: ing.embedCostUsd,
      meta: { ...stats, url: entry.url, branch, sourceSlug, gdrivePrefix },
    });
    console.log(
      `[DONE] ${itemKey} | files=${stats.files_parsed}/${stats.files_found} | chunks=${ing.chunksIndexed} | vectors=${ing.vectorsAdded} | spent=$${budget.spent.toFixed(4)}/$${budget.cap.toFixed(2)}`
    );
  } catch (err) {
    upsertItemState(stateDb, {
      itemKey,
      itemKind: "shad_open_repo",
      title: `${entry.org}/${entry.repo}`,
      status: "error",
      error: String(err?.message || err),
    });
    console.error(`[ERROR] ${itemKey}: ${err?.message || err}`);
  } finally {
    rmSync(workSub, { recursive: true, force: true });
  }
}

export function buildHubIndexMd(stateDb, gdriveRoot) {
  const rows = stateDb.prepare(`SELECT * FROM items ORDER BY item_kind, item_key`).all();
  const repos = rows.filter((r) => r.item_kind === "shad_open_repo");
  const hbs = rows.filter((r) => r.item_kind === "yandex_handbook");
  const syl = rows.find((r) => r.item_kind === "shad_syllabus");

  const doneRepos = repos.filter((r) => r.status === "done");
  const doneHbs = hbs.filter((r) => r.status === "done");
  const totalChapters = doneHbs.reduce((a, b) => a + Number(b.chapters_count || 0), 0);
  const totalChunks = rows.reduce((a, b) => a + Number(b.chunks_indexed || 0), 0);
  const totalVectors = rows.reduce((a, b) => a + Number(b.vectors_added || 0), 0);
  const totalSpent = getSpentUsd(stateDb);

  const lines = [
    "# SHAD Open Materials — Unified Knowledge Index",
    "",
    `- Updated: \`${new Date().toISOString()}\``,
    `- Google Drive Archive: \`${gdriveRoot}/\``,
    `- Repos harvested: **${doneRepos.length}/${REPO_CATALOG.length}**`,
    `- Yandex Handbooks harvested: **${doneHbs.length}/${HANDBOOK_SLUGS.length}** (**${totalChapters}** chapters)`,
    `- SHAD Courses Syllabus: **${syl?.chapters_count || 0}** courses ([shad-courses-syllabus.md](./shad-courses-syllabus.md))`,
    `- Priority #1 Local Digest: [ai_agents_course (Fall 2026)](./ai_agents_course/README.md)`,
    `- Indexed in \`vault.sqlite\`: **${totalChunks.toLocaleString("en-US")}** chunks, **${totalVectors.toLocaleString("en-US")}** \`gemini-embedding-2\` vectors`,
    `- GCP Embeddings Spend: **$${totalSpent.toFixed(4)} / $${DEFAULT_BUDGET_USD.toFixed(2)}** ($0 LLM)`,
    "",
    "## Yandex / SHAD Handbooks",
    "",
    "| Handbook | Status | Chapters | Chunks | Vectors | Drive |",
    "|---|---|---:|---:|---:|---|",
  ];
  for (const h of hbs) {
    const slug = h.item_key.replace(/^handbook:/, "");
    lines.push(`| \`handbook/${slug}\` | ${h.status} | ${h.chapters_count} | ${h.chunks_indexed} | ${h.vectors_added} | \`${gdriveRoot}/handbooks/${slug}/\` |`);
  }

  lines.push("", "## Public Repositories (GitHub + GitLab)", "", "| Repo | Status | Files Parsed | Chunks | Vectors | Drive |", "|---|---|---:|---:|---:|---|");
  for (const r of repos) {
    const slug = r.item_key.replace(/^repo:/, "");
    lines.push(`| ${r.title} | ${r.status} | ${r.files_parsed} | ${r.chunks_indexed} | ${r.vectors_added} | \`${gdriveRoot}/repos/${slug}/\` |`);
  }

  return lines.join("\n") + "\n";
}

function getStatusReport(stateDb) {
  const rows = stateDb.prepare(`SELECT * FROM items ORDER BY item_kind, item_key`).all();
  const byKind = {};
  for (const r of rows) {
    const k = r.item_kind;
    if (!byKind[k]) byKind[k] = { done: 0, error: 0, total: 0, chunks: 0, vectors: 0, chapters: 0, files: 0 };
    byKind[k].total += 1;
    if (r.status === "done") byKind[k].done += 1;
    if (r.status === "error") byKind[k].error += 1;
    byKind[k].chunks += Number(r.chunks_indexed || 0);
    byKind[k].vectors += Number(r.vectors_added || 0);
    byKind[k].chapters += Number(r.chapters_count || 0);
    byKind[k].files += Number(r.files_parsed || 0);
  }
  const errors = rows.filter((r) => r.status === "error").map((r) => ({ item_key: r.item_key, error: r.error }));
  return {
    ok: true,
    spentUsd: Number(getSpentUsd(stateDb).toFixed(4)),
    budgetCapUsd: DEFAULT_BUDGET_USD,
    totals: {
      itemsDone: rows.filter((r) => r.status === "done").length,
      itemsTotalExpected: REPO_CATALOG.length + HANDBOOK_SLUGS.length + 1,
      chunksIndexed: rows.reduce((a, b) => a + Number(b.chunks_indexed || 0), 0),
      vectorsAdded: rows.reduce((a, b) => a + Number(b.vectors_added || 0), 0),
    },
    byKind,
    errors,
  };
}

function parseCliArgs(argv) {
  const opts = {
    status: false,
    force: false,
    skipDrive: false,
    only: "",
    budgetUsd: DEFAULT_BUDGET_USD,
    maxChunksPerRepo: 1200,
    vaultDb: DEFAULT_VAULT_DB,
    stateDb: DEFAULT_STATE_DB,
    workDir: DEFAULT_WORK_DIR,
    hubDir: DEFAULT_HUB_DIR,
    gdriveRoot: DEFAULT_GDRIVE_ROOT,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--status") opts.status = true;
    else if (a === "--force") opts.force = true;
    else if (a === "--skip-drive") opts.skipDrive = true;
    else if (a === "--only") opts.only = argv[++i] || "";
    else if (a === "--budget-usd") opts.budgetUsd = Number(argv[++i]);
    else if (a === "--max-chunks-per-repo") opts.maxChunksPerRepo = Number(argv[++i]);
    else if (a === "--vault-db") opts.vaultDb = argv[++i];
    else if (a === "--state-db") opts.stateDb = argv[++i];
    else if (a === "--work-dir") opts.workDir = argv[++i];
    else if (a === "--hub-dir") opts.hubDir = argv[++i];
    else if (a === "--gdrive-root") opts.gdriveRoot = argv[++i];
  }
  if (!opts.gdriveRoot) {
    opts.skipDrive = true;
    opts.gdriveRoot = "archive:shad";
  }
  return opts;
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  const stateDb = openStateDb(opts.stateDb);

  if (opts.status) {
    console.log(JSON.stringify(getStatusReport(stateDb), null, 2));
    stateDb.close();
    return;
  }

  const apiKey = loadGeminiApiKey();
  const budget = createBudgetTracker(stateDb, opts.budgetUsd);
  mkdirSync(opts.workDir, { recursive: true });
  mkdirSync(opts.hubDir, { recursive: true });

  console.log(
    `[start] shad-open-harvest | repos=${REPO_CATALOG.length} handbooks=${HANDBOOK_SLUGS.length} syllabus=1 | spent=$${budget.spent.toFixed(4)} / hard_cap=$${budget.cap.toFixed(2)}`
  );

  // Process the syllabus and the first two repositories before the handbooks.
  const plan = [
    { kind: "syllabus", key: "syllabus:shad-courses" },
    ...REPO_CATALOG.slice(0, 2).map((entry) => ({ kind: "repo", key: `repo:${entry.org}__${entry.repo}`, entry })),
    ...HANDBOOK_SLUGS.map((slug) => ({ kind: "handbook", key: `handbook:${slug}`, slug })),
    ...REPO_CATALOG.slice(2).map((entry) => ({ kind: "repo", key: `repo:${entry.org}__${entry.repo}`, entry })),
  ];

  const filtered = opts.only ? plan.filter((p) => p.key.includes(opts.only)) : plan;

  for (const step of filtered) {
    if (step.kind === "syllabus") {
      await processSyllabus({ stateDb, opts, budget, apiKey });
    } else if (step.kind === "handbook") {
      await processHandbook({ slug: step.slug, stateDb, opts, budget, apiKey });
    } else if (step.kind === "repo") {
      await processRepo({ entry: step.entry, stateDb, opts, budget, apiKey });
    }
  }

  // Write unified Hub INDEX.md + machine-readable receipt
  const indexMd = buildHubIndexMd(stateDb, opts.gdriveRoot);
  writeFileSync(path.join(opts.hubDir, "INDEX.md"), indexMd, "utf8");

  const receipt = getStatusReport(stateDb);
  const receiptPath = path.join(path.dirname(opts.stateDb), "receipt.json");
  writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n", "utf8");

  // Guarantee 0 bytes leftover in workDir
  rmSync(opts.workDir, { recursive: true, force: true });

  console.log(`[SHAD_OPEN_HARVEST_COMPLETE] ${JSON.stringify(receipt.totals)} spent=$${receipt.spentUsd}/$${receipt.budgetCapUsd}`);
  stateDb.close();
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(`[FATAL] shad-open-harvest: ${err?.stack || err}`);
    process.exit(1);
  });
}
