#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
/**
 * SHAD OpenAI Expansion Worker (Hard Cap $40.00):
 * Streams remaining Tier 1 (77 lectures) + priority Tier 2 SHAD videos via local
 * read-only rclone HTTP bridge -> 5-minute 16kHz mono MP3 segments (deleted
 * immediately after transcription!) -> OpenAI gpt-transcribe ($0.0045/min) ->
 * OpenAI gpt-6.2-sol ($2/$10 per 1M tokens) 1-page Russian Knowledge Cards ->
 * the configured archive, second-brain/shad/ + vault.sqlite (FTS5 +
 * gemini-embedding-2 768-dim).
 *
 * Strictly skips the 40 Gemini-assigned Tier-1 audio lectures (extract_audio: true).
 * Hard fail-closed $40.00 budget circuit breaker with in-flight reserve accounting.
 */

import { DatabaseSync } from "node:sqlite";
import { execFileSync, spawn } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { loadGeminiApiKey } from "../src/intelligence/gemini4.mjs";
import {
  formatHms,
  formatMmSs,
  indexLectureIntoVault,
  normalizeCardData,
  parseLectureMetadata,
  renderKnowledgeCardMarkdown,
} from "./shad-knowledge-worker.mjs";
import { withVaultWriteLock } from "./vault-lock.mjs";

export const TRANSCRIBE_MODEL = "gpt-transcribe";
export const CARD_MODEL = "gpt-6.2-sol";

export const TRANSCRIBE_USD_PER_MIN = 0.0045;
export const SOL_INPUT_USD_PER_MTOK = 2.0;
export const SOL_OUTPUT_USD_PER_MTOK = 10.0;

const DEFAULT_MANIFEST = legacyPath("shad-backup/shad-clean-manifest.json");
const DEFAULT_STATE_DB = legacyPath("shad-openai/state.sqlite");
const DEFAULT_VAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_LOCAL_SHAD_DIR = legacyPath("second-brain/shad");
const DEFAULT_WORK_DIR = legacyPath("shad-openai-work");
const DEFAULT_HTTP_BASE = "http://127.0.0.1:18089";
const DEFAULT_GDRIVE_KNOWLEDGE_ROOT = process.env.SB_SHAD_KNOWLEDGE_ROOT || "";
const DEFAULT_OPENAI_ENV = process.env.SB_OPENAI_ENV;

// Owner-approved exact priority order (Tier 1 remainder first, then priority Tier 2).
export const COURSE_PRIORITY = Object.freeze([
  // Tier 1 remainder (77 lectures)
  "Вычисления на GPU (C++ и CUDA)",
  "NLP",
  "Рекомендательные системы",
  "C++ Часть 1",
  "C++ Часть 2",
  // Tier 2 priority courses
  "Выпуклый анализ и оптимизация",
  "Распределённые системы",
  "Обучение с подкреплением",
  "Базы данных. Часть 1",
  "Базы данных. Часть 2",
  "Алгоритмы во внешней памяти",
  "Алгоритмы и структуры данных. Часть 1",
  "Алгоритмы и структуры данных. Часть 2",
  "Распределённые системы. Дизайн",
  "Производительность и надёжность распределённых систем",
]);

export function loadOpenAiApiKey(envFile = DEFAULT_OPENAI_ENV) {
  if (process.env.OPENAI_API_KEY) return process.env.OPENAI_API_KEY.trim();
  if (!envFile) throw new Error("MISSING_OPENAI_API_KEY");
  const raw = readFileSync(envFile, "utf8");
  for (const line of raw.split(/\r?\n/)) {
    const t = line.trim();
    if (!t || t.startsWith("#")) continue;
    const m = t.match(/^(?:export\s+)?OPENAI_API_KEY\s*=\s*(.+)$/);
    if (m) return m[1].trim().replace(/^["']|["']$/g, "");
  }
  throw new Error("MISSING_OPENAI_API_KEY");
}

export function computeTranscribeCostUsd(billedSeconds, fallbackDurationSec) {
  const sec = Math.max(Number(billedSeconds || 0), Number(fallbackDurationSec || 0), 1);
  return { billedSeconds: sec, costUsd: (sec / 60) * TRANSCRIBE_USD_PER_MIN };
}

export function computeSolCostUsd(usage) {
  const promptTokens = Number(usage?.prompt_tokens || 0);
  const completionTokens = Number(usage?.completion_tokens || 0);
  const reasoningTokens = Number(usage?.completion_tokens_details?.reasoning_tokens || 0);
  const costUsd = (promptTokens * SOL_INPUT_USD_PER_MTOK + completionTokens * SOL_OUTPUT_USD_PER_MTOK) / 1_000_000;
  return { promptTokens, completionTokens, reasoningTokens, costUsd };
}

export function buildPriorityQueue(manifest) {
  const rankMap = new Map(COURSE_PRIORITY.map((c, i) => [c, i]));
  const items = [];
  for (let i = 0; i < (manifest.items || []).length; i += 1) {
    const it = manifest.items[i];
    // Strictly skip the 40 Gemini-assigned Tier-1 audio lectures!
    if (it.extract_audio) continue;
    const course = String(it.target_dir || "");
    const rank = rankMap.has(course) ? rankMap.get(course) : 999;
    if (rank === 999) continue; // Only Tier 1 remainder + approved Tier 2 courses
    const meta = parseLectureMetadata(it, i, manifest);
    items.push({ ...meta, tier: Number(it.tier || 2), priorityRank: rank });
  }
  items.sort(
    (a, b) =>
      a.priorityRank - b.priorityRank ||
      a.lectureDate.localeCompare(b.lectureDate) ||
      a.stem.localeCompare(b.stem)
  );
  return items;
}

export function openOpenAiShadDb(dbPath = DEFAULT_STATE_DB) {
  mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA busy_timeout = 30000;
    CREATE TABLE IF NOT EXISTS lectures (
      manifest_idx INTEGER PRIMARY KEY,
      status TEXT NOT NULL DEFAULT 'pending',
      tier INTEGER NOT NULL DEFAULT 1,
      course TEXT NOT NULL,
      stem TEXT NOT NULL,
      lecturer TEXT NOT NULL,
      topic TEXT NOT NULL,
      lecture_date TEXT NOT NULL,
      gdrive_video_path TEXT NOT NULL,
      duration_sec INTEGER NOT NULL DEFAULT 0,
      segments_total INTEGER NOT NULL DEFAULT 0,
      segments_done INTEGER NOT NULL DEFAULT 0,
      audio_billed_sec REAL NOT NULL DEFAULT 0,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      completion_tokens INTEGER NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0,
      card_json TEXT,
      error TEXT,
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    CREATE TABLE IF NOT EXISTS segments (
      manifest_idx INTEGER NOT NULL,
      seg_idx INTEGER NOT NULL,
      offset_sec INTEGER NOT NULL,
      duration_sec INTEGER NOT NULL,
      status TEXT NOT NULL DEFAULT 'pending',
      transcript_text TEXT,
      billed_sec REAL NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      PRIMARY KEY (manifest_idx, seg_idx)
    );
    CREATE TABLE IF NOT EXISTS usage_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      manifest_idx INTEGER,
      stage TEXT NOT NULL,
      model TEXT NOT NULL,
      billed_sec REAL NOT NULL DEFAULT 0,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      completion_tokens INTEGER NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0
    );
  `);
  return db;
}

export function createBudgetGuard(stateDb, hardCapUsd) {
  let reservedUsd = 0;
  let halted = false;

  function spentUsd() {
    const row = stateDb.prepare(`SELECT COALESCE(SUM(cost_usd), 0) AS s FROM usage_log`).get();
    return Number(row?.s || 0);
  }

  return {
    get spent() {
      return spentUsd();
    },
    get reserved() {
      return reservedUsd;
    },
    get isHalted() {
      return halted;
    },
    tryReserve(estUsd) {
      const current = spentUsd();
      if (halted || current + reservedUsd + estUsd > hardCapUsd) {
        halted = true;
        return false;
      }
      reservedUsd += estUsd;
      return true;
    },
    release(estUsd) {
      reservedUsd = Math.max(0, reservedUsd - estUsd);
    },
    record({ manifestIdx, stage, model, billedSec = 0, promptTokens = 0, completionTokens = 0, costUsd = 0 }) {
      stateDb
        .prepare(
          `INSERT INTO usage_log (manifest_idx, stage, model, billed_sec, prompt_tokens, completion_tokens, cost_usd)
           VALUES (?, ?, ?, ?, ?, ?, ?)`
        )
        .run(manifestIdx ?? null, stage, model, billedSec, promptTokens, completionTokens, costUsd);
      if (spentUsd() >= hardCapUsd) halted = true;
    },
  };
}

function parseSimpleFrontmatter(mdText) {
  const m = String(mdText || "").match(/^---\n([\s\S]*?)\n---/);
  if (!m) return {};
  const out = {};
  for (const line of m[1].split("\n")) {
    const kv = line.match(/^([a-zA-Z0-9_]+):\s*(.+)$/);
    if (!kv) continue;
    let val = kv[2].trim();
    try {
      val = JSON.parse(val);
    } catch {
      val = val.replace(/^["']|["']$/g, "");
    }
    out[kv[1]] = val;
  }
  return out;
}

/**
 * Rebuild unified second-brain/shad/INDEX.md by scanning ALL cards on disk
 * (both Gemini 40/40 and OpenAI expansion cards coexist seamlessly!).
 */
export function rebuildUnifiedShadIndex(localShadDir) {
  mkdirSync(localShadDir, { recursive: true });
  const cards = [];
  for (const entry of readdirSync(localShadDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const courseDir = path.join(localShadDir, entry.name);
    for (const f of readdirSync(courseDir)) {
      if (!f.endsWith(".md")) continue;
      const full = path.join(courseDir, f);
      const fm = parseSimpleFrontmatter(readFileSync(full, "utf8"));
      const stem = f.replace(/\.md$/, "");
      cards.push({
        course: String(fm.course || entry.name),
        date: String(fm.date || ""),
        lecturer: String(fm.lecturer || ""),
        stem,
        durationSec: Number(fm.duration_sec || 0),
        audioModel: String(fm.audio_model || ""),
        cardModel: String(fm.card_model || ""),
        rel: `${entry.name}/${f}`,
      });
    }
  }
  cards.sort((a, b) => a.course.localeCompare(b.course) || a.date.localeCompare(b.date) || a.stem.localeCompare(b.stem));
  const esc = (s) => String(s || "").replace(/\|/g, "\\|");
  const lines = [
    "# ШАД Яндекса — База знаний с таймкодами (Gemini + OpenAI)",
    "",
    `> **Обновлено:** \`${new Date().toISOString()}\` · **Всего карточек:** \`${cards.length}\` · **Полные архивы в Drive:** \`${DEFAULT_GDRIVE_KNOWLEDGE_ROOT}/\``,
    "",
    "| Курс | Дата | Лектор | Файл / Тема | Длина | Модели | Карточка |",
    "| --- | --- | --- | --- | --- | --- | --- |",
  ];
  for (const c of cards) {
    lines.push(
      `| ${esc(c.course)} | ${esc(c.date)} | ${esc(c.lecturer)} | ${esc(c.stem)} | \`${formatMmSs(c.durationSec)}\` | \`${esc(c.audioModel)}+${esc(c.cardModel)}\` | [card](./${encodeURI(c.rel)}) |`
    );
  }
  lines.push("");
  writeFileSync(path.join(localShadDir, "INDEX.md"), lines.join("\n"), "utf8");
}

function runCmdAsync(cmd, args, { timeoutMs = 600_000 } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch {}
      reject(new Error(`CMD_TIMEOUT ${cmd} after ${timeoutMs}ms`));
    }, timeoutMs);
    child.stdout.on("data", (d) => { stdout += d.toString("utf8"); });
    child.stderr.on("data", (d) => { stderr += d.toString("utf8"); });
    child.on("error", (err) => { clearTimeout(timer); reject(err); });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`${cmd} exited ${code}: ${stderr.slice(-400)}`));
    });
  });
}

async function probeDurationAsync(urlOrPath) {
  const { stdout } = await runCmdAsync(
    "ffprobe",
    ["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", urlOrPath],
    { timeoutMs: 60_000 }
  );
  const val = Number(stdout.trim());
  if (!Number.isFinite(val) || val <= 0) throw new Error(`INVALID_DURATION: ${stdout}`);
  return Math.round(val);
}

async function streamSplitTo5MinMp3(streamUrl, segDir, segmentSec = 300) {
  mkdirSync(segDir, { recursive: true });
  const pattern = path.join(segDir, "seg_%03d.mp3");
  await runCmdAsync(
    "ffmpeg",
    [
      "-y",
      "-v",
      "error",
      "-threads",
      "1",
      "-reconnect",
      "1",
      "-reconnect_streamed",
      "1",
      "-reconnect_delay_max",
      "5",
      "-i",
      streamUrl,
      "-vn",
      "-map",
      "0:a:0",
      "-f",
      "segment",
      "-segment_time",
      String(segmentSec),
      "-reset_timestamps",
      "1",
      "-c:a",
      "libmp3lame",
      "-b:a",
      "32k",
      "-ar",
      "16000",
      "-ac",
      "1",
      pattern,
    ],
    { timeoutMs: 900_000 }
  );
  const files = readdirSync(segDir)
    .filter((f) => /^seg_\d+\.mp3$/.test(f))
    .sort();
  if (files.length === 0) throw new Error("NO_SEGMENTS_PRODUCED");

  const segs = [];
  let offsetSec = 0;
  for (let i = 0; i < files.length; i += 1) {
    const filePath = path.join(segDir, files[i]);
    const dur = await probeDurationAsync(filePath);
    segs.push({ segIdx: i, offsetSec, durationSec: dur, filePath, sizeBytes: statSync(filePath).size });
    offsetSec += dur;
  }
  return { segs, totalDurationSec: offsetSec };
}

async function callOpenAiTranscribe({ filePath, prompt, apiKey, retries = 4 }) {
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const form = new FormData();
      const buf = readFileSync(filePath);
      form.append("file", new Blob([buf], { type: "audio/mpeg" }), path.basename(filePath));
      form.append("model", TRANSCRIBE_MODEL);
      form.append("language", "ru");
      form.append("response_format", "json");
      if (prompt) form.append("prompt", prompt.slice(0, 800));

      const res = await fetch("https://api.openai.com/v1/audio/transcriptions", {
        method: "POST",
        headers: { Authorization: `Bearer ${apiKey}` },
        body: form,
        signal: AbortSignal.timeout(180_000),
      });
      if (res.ok) {
        const data = await res.json();
        return {
          text: String(data?.text || "").trim(),
          billedSeconds: Number(data?.usage?.seconds || 0),
        };
      }
      const errBody = await res.text().catch(() => "");
      if ((res.status === 429 || res.status >= 500) && attempt < retries) {
        await new Promise((r) => setTimeout(r, 2000 * Math.pow(2, attempt)));
        continue;
      }
      throw new Error(`OPENAI_TRANSCRIBE_HTTP_${res.status}: ${errBody.slice(0, 300)}`);
    } catch (err) {
      lastErr = err;
      if (attempt === retries || String(err?.message || "").includes("HTTP_400") || String(err?.message || "").includes("HTTP_401")) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 2000 * Math.pow(2, attempt)));
    }
  }
  throw lastErr || new Error("OPENAI_TRANSCRIBE_FAILED");
}

async function callOpenAiSolJson({ systemPrompt, userPrompt, apiKey, maxCompletionTokens = 16384, retries = 4 }) {
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch("https://api.openai.com/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          model: CARD_MODEL,
          reasoning_effort: "low",
          response_format: { type: "json_object" },
          max_completion_tokens: maxCompletionTokens,
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: userPrompt },
          ],
        }),
        signal: AbortSignal.timeout(240_000),
      });
      if (res.ok) {
        const data = await res.json();
        const text = String(data?.choices?.[0]?.message?.content || "").trim();
        if (!text) throw new Error("OPENAI_SOL_EMPTY_CONTENT");
        return { parsed: JSON.parse(text), usage: data.usage || {} };
      }
      const errBody = await res.text().catch(() => "");
      if ((res.status === 429 || res.status >= 500) && attempt < retries) {
        await new Promise((r) => setTimeout(r, 2500 * Math.pow(2, attempt)));
        continue;
      }
      throw new Error(`OPENAI_SOL_HTTP_${res.status}: ${errBody.slice(0, 300)}`);
    } catch (err) {
      lastErr = err;
      if (attempt === retries || String(err?.message || "").includes("HTTP_400") || String(err?.message || "").includes("HTTP_401")) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 2500 * Math.pow(2, attempt)));
    }
  }
  throw lastErr || new Error("OPENAI_SOL_FAILED");
}

function renderOpenAiTranscriptMd(meta, durationSec, segRows) {
  const lines = [
    "---",
    `course: ${JSON.stringify(meta.course)}`,
    `lecturer: ${JSON.stringify(meta.lecturer)}`,
    `date: ${JSON.stringify(meta.lectureDate)}`,
    `gdrive_video_path: ${JSON.stringify(meta.gdriveVideoPath)}`,
    `duration_sec: ${Math.round(durationSec)}`,
    `audio_model: ${JSON.stringify(TRANSCRIBE_MODEL)}`,
    "---",
    "",
    `# ${meta.topic}`,
    "",
    `> **Курс ШАД:** ${meta.course} · **Лектор:** ${meta.lecturer} · **Дата:** ${meta.lectureDate} · **Длительность:** \`${formatHms(durationSec)}\``,
    `> **Видео:** \`${meta.gdriveVideoPath}\``,
    "",
  ];
  for (const s of segRows) {
    const a = formatHms(s.offset_sec);
    const b = formatHms(s.offset_sec + s.duration_sec);
    lines.push(`### [${a}–${b}]`, "", String(s.transcript_text || "").trim(), "");
  }
  return lines.join("\n").trimEnd() + "\n";
}

function buildSolCardPrompts(meta, durationSec, transcriptMd) {
  const systemPrompt = [
    "Ты — ведущий ML/Systems-архитектор и интервьюер Яндекса / BigTech.",
    "На основе транскрипта лекции ШАД с 5-минутными таймкодами [HH:MM:SS–HH:MM:SS] верни СТРОГО валидный JSON для 1-страничной карточки знаний и таймкод-блоков Second Brain.",
    "Сохраняй все формулы (LaTeX $...$), асимптотики, C++/CUDA/TLA+/системные механизмы и прод-грабли Яндекса точно. Никакой воды.",
  ].join("\n");

  const userPrompt = [
    `Метаданные лекции:`,
    `- Курс: ${meta.course}`,
    `- Тема: ${meta.topic}`,
    `- Лектор (из названия файла): ${meta.lecturer}`,
    `- Дата: ${meta.lectureDate}`,
    `- Длительность: ${Math.round(durationSec)} сек (${formatHms(durationSec)})`,
    `- Файл видео: ${meta.gdriveVideoPath}`,
    ``,
    `Схема JSON:`,
    `{`,
    `  "lecturer_confirmed": "Коротко: только Имя Фамилия лектора (макс. 40 символов, без должности и скобок)",`,
    `  "one_line_summary": "1-2 предложения: главная инженерная ценность лекции на русском",`,
    `  "toc_blocks": [`,
    `    {`,
    `      "start_sec": 0,`,
    `      "end_sec": 600,`,
    `      "title": "Короткое точное название смыслового блока (5-12 слов)",`,
    `      "insight_type": "architecture | mental-model | trick | benchmark | workflow | anti-pattern | tool",`,
    `      "signal_score": 88,`,
    `      "verbatim_quote": "Ключевой тезис/формулировка из блока (1-2 предложения на русском)",`,
    `      "concrete_mechanism": "Подробно: математика, алгоритмы, код/формулы, архитектура и грабли из этого интервала (3-6 предложений)",`,
    `      "why_it_matters": "Зачем это на технических собеседованиях Яндекса / BigTech",`,
    `      "interview_tags": ["tag-1", "tag-2", "tag-3"]`,
    `    }`,
    `  ],`,
    `  "key_mechanisms_and_formulas": ["5-10 плотных пунктов: механизмы, формулы, сложности, бенчмарки"],`,
    `  "yandex_prod_pitfalls": ["4-8 конкретных прод-грабель, антипаттернов и компромиссов"],`,
    `  "interview_tags": ["8-14 тегов в kebab-case на английском"]`,
    `}`,
    ``,
    `Требования: 6–10 неперекрывающихся toc_blocks от 0 до ${Math.round(durationSec)} сек, start_sec/end_sec строго согласованы с [HH:MM:SS–HH:MM:SS] из транскрипта.`,
    ``,
    `=== ТРАНСКРИПТ ===`,
    transcriptMd.slice(0, 140_000),
  ].join("\n");

  return { systemPrompt, userPrompt };
}

async function processLecture({
  meta,
  stateDb,
  budget,
  opts,
  openaiKey,
  geminiKey,
}) {
  const existing = stateDb.prepare(`SELECT status FROM lectures WHERE manifest_idx = ?`).get(meta.manifestIdx);
  if (existing && existing.status === "done") return { skipped: true };

  // Also skip if Gemini already produced this card on disk
  const localCardPath = path.join(opts.localShadDir, meta.course, `${meta.stem}.md`);
  if (existsSync(localCardPath)) {
    stateDb
      .prepare(
        `INSERT OR IGNORE INTO lectures (manifest_idx, status, tier, course, stem, lecturer, topic, lecture_date, gdrive_video_path)
         VALUES (?, 'skipped_existing', ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(meta.manifestIdx, meta.tier, meta.course, meta.stem, meta.lecturer, meta.topic, meta.lectureDate, meta.gdriveVideoPath);
    return { skipped: true };
  }

  if (budget.isHalted) return { budgetStopped: true };

  stateDb
    .prepare(
      `INSERT INTO lectures (manifest_idx, status, tier, course, stem, lecturer, topic, lecture_date, gdrive_video_path)
       VALUES (?, 'in_progress', ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(manifest_idx) DO UPDATE SET status='in_progress', error=NULL, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')`
    )
    .run(meta.manifestIdx, meta.tier, meta.course, meta.stem, meta.lecturer, meta.topic, meta.lectureDate, meta.gdriveVideoPath);

  const lecDir = path.join(opts.workDir, `lec_${meta.manifestIdx}`);
  rmSync(lecDir, { recursive: true, force: true });
  mkdirSync(lecDir, { recursive: true });

  try {
    const encodedRel = meta.targetRelPath
      .split("/")
      .map((p) => encodeURIComponent(p))
      .join("/");
    const streamUrl = `${opts.httpBase.replace(/\/+$/, "")}/${encodedRel}`;

    console.log(`[lec #${meta.manifestIdx} T${meta.tier}] streaming audio: ${meta.course} / ${meta.stem}`);
    const segDir = path.join(lecDir, "segs");
    const { segs, totalDurationSec } = await streamSplitTo5MinMp3(streamUrl, segDir, opts.segmentSec);

    stateDb
      .prepare(`UPDATE lectures SET duration_sec = ?, segments_total = ?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE manifest_idx = ?`)
      .run(totalDurationSec, segs.length, meta.manifestIdx);

    const transcribePrompt = `Лекция ШАД Яндекса. Курс: ${meta.course}. Тема: ${meta.topic}. Лектор: ${meta.lecturer}. Точно передавай термины ML, C++, CUDA, алгоритмов, баз данных, распределённых систем и математики.`;

    // Transcribe 5-min segments (up to 2 concurrent per lecture), deleting each MP3 right away!
    const pendingSegs = [];
    for (const seg of segs) {
      const row = stateDb
        .prepare(`SELECT status, transcript_text FROM segments WHERE manifest_idx = ? AND seg_idx = ?`)
        .get(meta.manifestIdx, seg.segIdx);
      if (row && row.status === "done" && row.transcript_text != null) {
        rmSync(seg.filePath, { force: true });
        continue;
      }
      pendingSegs.push(seg);
    }

    let budgetHit = false;
    let cursor = 0;
    const segWorker = async () => {
      while (cursor < pendingSegs.length && !budgetHit) {
        const seg = pendingSegs[cursor++];
        const estCost = ((seg.durationSec / 60) * TRANSCRIBE_USD_PER_MIN) * 1.15 + 0.005;
        if (!budget.tryReserve(estCost)) {
          budgetHit = true;
          return;
        }
        try {
          const res = await callOpenAiTranscribe({ filePath: seg.filePath, prompt: transcribePrompt, apiKey: openaiKey });
          const metrics = computeTranscribeCostUsd(res.billedSeconds, seg.durationSec);
          budget.record({
            manifestIdx: meta.manifestIdx,
            stage: `transcribe_seg_${seg.segIdx}`,
            model: TRANSCRIBE_MODEL,
            billedSec: metrics.billedSeconds,
            costUsd: metrics.costUsd,
          });
          stateDb
            .prepare(
              `INSERT INTO segments (manifest_idx, seg_idx, offset_sec, duration_sec, status, transcript_text, billed_sec, cost_usd)
               VALUES (?, ?, ?, ?, 'done', ?, ?, ?)
               ON CONFLICT(manifest_idx, seg_idx) DO UPDATE SET
                 status='done', transcript_text=excluded.transcript_text, billed_sec=excluded.billed_sec,
                 cost_usd=excluded.cost_usd, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')`
            )
            .run(meta.manifestIdx, seg.segIdx, seg.offsetSec, seg.durationSec, res.text, metrics.billedSeconds, metrics.costUsd);
        } finally {
          budget.release(estCost);
          rmSync(seg.filePath, { force: true });
        }
      }
    };

    await Promise.all(Array.from({ length: Math.min(2, Math.max(1, pendingSegs.length)) }, () => segWorker()));
    rmSync(segDir, { recursive: true, force: true });

    if (budgetHit) {
      stateDb
        .prepare(`UPDATE lectures SET status = 'paused_budget', updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE manifest_idx = ?`)
        .run(meta.manifestIdx);
      return { budgetStopped: true };
    }

    const segRows = stateDb
      .prepare(`SELECT * FROM segments WHERE manifest_idx = ? ORDER BY seg_idx ASC`)
      .all(meta.manifestIdx);
    if (segRows.length !== segs.length || segRows.some((r) => r.status !== "done")) {
      throw new Error(`INCOMPLETE_SEGMENTS ${segRows.length}/${segs.length}`);
    }

    const transcriptMd = renderOpenAiTranscriptMd(meta, totalDurationSec, segRows);

    // Synthesize 1-page Russian Knowledge Card via gpt-6.2-sol
    const estCardCost = 0.16;
    if (!budget.tryReserve(estCardCost)) {
      stateDb
        .prepare(`UPDATE lectures SET status = 'paused_budget', updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE manifest_idx = ?`)
        .run(meta.manifestIdx);
      return { budgetStopped: true };
    }

    let card;
    try {
      const { systemPrompt, userPrompt } = buildSolCardPrompts(meta, totalDurationSec, transcriptMd);
      const solRes = await callOpenAiSolJson({ systemPrompt, userPrompt, apiKey: openaiKey });
      const solMetrics = computeSolCostUsd(solRes.usage);
      budget.record({
        manifestIdx: meta.manifestIdx,
        stage: "card_synthesis",
        model: CARD_MODEL,
        promptTokens: solMetrics.promptTokens,
        completionTokens: solMetrics.completionTokens,
        costUsd: solMetrics.costUsd,
      });
      card = normalizeCardData(solRes.parsed, meta, totalDurationSec);
      if (card.toc_blocks.length === 0) throw new Error("EMPTY_TOC_BLOCKS");
    } finally {
      budget.release(estCardCost);
    }

    const finalMeta = { ...meta, lecturer: card.lecturer };
    const cardMd = renderKnowledgeCardMarkdown(finalMeta, totalDurationSec, card, {
      audioModel: TRANSCRIBE_MODEL,
      cardModel: CARD_MODEL,
    });
    const finalTranscriptMd = renderOpenAiTranscriptMd(finalMeta, totalDurationSec, segRows);

    // Save local card + upload transcript & card to Google Drive
    mkdirSync(path.dirname(localCardPath), { recursive: true });
    writeFileSync(localCardPath, cardMd, "utf8");

    const tmpTranscript = path.join(lecDir, "transcript.md");
    const tmpCard = path.join(lecDir, "card.md");
    writeFileSync(tmpTranscript, finalTranscriptMd, "utf8");
    writeFileSync(tmpCard, cardMd, "utf8");

    const remoteTranscript = `${opts.gdriveKnowledgeRoot.replace(/\/+$/, "")}/transcripts/${meta.course}/${meta.stem}.md`;
    const remoteCard = `${opts.gdriveKnowledgeRoot.replace(/\/+$/, "")}/cards/${meta.course}/${meta.stem}.md`;
    await runCmdAsync("rclone", ["copyto", tmpTranscript, remoteTranscript], { timeoutMs: 120_000 });
    await runCmdAsync("rclone", ["copyto", tmpCard, remoteCard], { timeoutMs: 120_000 });

    // Serialized vault.sqlite write (FTS5 + gemini-embedding-2) + unified INDEX.md rebuild
    const idxRes = await withVaultWriteLock(async () => {
      const res = await indexLectureIntoVault({
        vaultDbPath: opts.vaultDb,
        meta: finalMeta,
        durationSec: totalDurationSec,
        card,
        cardMarkdown: cardMd,
        cardModel: CARD_MODEL,
        apiKey: geminiKey,
      });
      rebuildUnifiedShadIndex(opts.localShadDir);
      return res;
    });

    const totals = stateDb
      .prepare(
        `SELECT COALESCE(SUM(billed_sec),0) AS bs, COALESCE(SUM(prompt_tokens),0) AS pt,
                COALESCE(SUM(completion_tokens),0) AS ct, COALESCE(SUM(cost_usd),0) AS c
         FROM usage_log WHERE manifest_idx = ?`
      )
      .get(meta.manifestIdx);

    stateDb
      .prepare(
        `UPDATE lectures SET
           status='done', lecturer=?, segments_done=?, audio_billed_sec=?,
           prompt_tokens=?, completion_tokens=?, cost_usd=?, card_json=?, error=NULL,
           updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')
         WHERE manifest_idx = ?`
      )
      .run(
        card.lecturer,
        segRows.length,
        totals.bs,
        totals.pt,
        totals.ct,
        totals.c,
        JSON.stringify(card),
        meta.manifestIdx
      );

    console.log(
      `[DONE #${meta.manifestIdx} T${meta.tier}] "${meta.course} / ${meta.topic}" (${formatMmSs(totalDurationSec)}) | blocks=${idxRes.cardsIndexed} | lec=$${Number(totals.c).toFixed(4)} | total=$${budget.spent.toFixed(4)} / $${opts.budgetUsd.toFixed(2)}`
    );
    return { done: true, manifestIdx: meta.manifestIdx, costUsd: Number(totals.c), blocks: idxRes.cardsIndexed };
  } catch (err) {
    stateDb
      .prepare(`UPDATE lectures SET status='error', error=?, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE manifest_idx=?`)
      .run(String(err?.message || err).slice(0, 1000), meta.manifestIdx);
    console.error(`[ERROR #${meta.manifestIdx}] ${meta.stem}: ${err.message}`);
    return { error: err.message };
  } finally {
    rmSync(lecDir, { recursive: true, force: true });
  }
}

function parseCli(argv) {
  const opts = {
    manifest: DEFAULT_MANIFEST,
    stateDb: DEFAULT_STATE_DB,
    vaultDb: DEFAULT_VAULT_DB,
    localShadDir: DEFAULT_LOCAL_SHAD_DIR,
    workDir: DEFAULT_WORK_DIR,
    httpBase: DEFAULT_HTTP_BASE,
    gdriveKnowledgeRoot: DEFAULT_GDRIVE_KNOWLEDGE_ROOT,
    budgetUsd: 40.0,
    concurrency: 3,
    segmentSec: 300,
    priorityList: null,
    limit: null,
    status: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--budget-usd" && argv[i + 1]) opts.budgetUsd = Math.min(46.0, Math.max(0.5, Number(argv[++i]) || 40.0));
    else if (a === "--priority-list" && argv[i + 1]) opts.priorityList = argv[++i];
    else if (a === "--concurrency" && argv[i + 1]) opts.concurrency = Math.min(4, Math.max(1, Number(argv[++i]) || 3));
    else if (a === "--segment-sec" && argv[i + 1]) opts.segmentSec = Math.min(600, Math.max(120, Number(argv[++i]) || 300));
    else if (a === "--limit" && argv[i + 1]) opts.limit = Math.max(1, Number(argv[++i]) || 1);
    else if (a === "--status") opts.status = true;
  }
  return opts;
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  const stateDb = openOpenAiShadDb(opts.stateDb);
  try {
    if (opts.status) {
      const byStatus = stateDb.prepare(`SELECT status, COUNT(*) AS n FROM lectures GROUP BY status`).all();
      const byCourse = stateDb.prepare(`SELECT course, COUNT(*) AS n, ROUND(SUM(cost_usd),4) AS usd FROM lectures WHERE status='done' GROUP BY course ORDER BY n DESC`).all();
      const spent = Number(stateDb.prepare(`SELECT COALESCE(SUM(cost_usd),0) AS s FROM usage_log`).get()?.s || 0);
      const recent = stateDb.prepare(`SELECT manifest_idx, course, topic, duration_sec, ROUND(cost_usd,4) AS cost_usd FROM lectures WHERE status='done' ORDER BY updated_at DESC LIMIT 8`).all();
      const errs = stateDb.prepare(`SELECT manifest_idx, topic, error FROM lectures WHERE status='error' LIMIT 8`).all();
      console.log(JSON.stringify({ ok: true, budgetUsd: opts.budgetUsd, spentUsd: Number(spent.toFixed(4)), byStatus, byCourse, recent, errors: errs }, null, 2));
      return;
    }

    if (!opts.gdriveKnowledgeRoot) throw Error("SB_SHAD_KNOWLEDGE_ROOT_REQUIRED");
    const openaiKey = loadOpenAiApiKey();
    const geminiKey = loadGeminiApiKey();
    const manifest = JSON.parse(readFileSync(opts.manifest, "utf8"));
    let queue = buildPriorityQueue(manifest);
    if (opts.priorityList) {
      const order = JSON.parse(readFileSync(opts.priorityList, "utf8"));
      const byIdx = new Map(queue.map((m) => [m.manifestIdx, m]));
      queue = order.map((idx) => byIdx.get(Number(idx))).filter(Boolean);
    }
    if (opts.limit) queue = queue.slice(0, opts.limit);

    const budget = createBudgetGuard(stateDb, opts.budgetUsd);
    console.log(
      `[start] shad-openai-expansion | queue=${queue.length} | models=${TRANSCRIBE_MODEL}+${CARD_MODEL} | concurrency=${opts.concurrency} | seg=${opts.segmentSec}s | spent=$${budget.spent.toFixed(4)} / hard_cap=$${opts.budgetUsd.toFixed(2)}`
    );

    let cursor = 0;
    const stats = { done: 0, skipped: 0, errors: 0, budgetStopped: false };
    const worker = async () => {
      while (cursor < queue.length && !budget.isHalted) {
        const meta = queue[cursor++];
        const res = await processLecture({ meta, stateDb, budget, opts, openaiKey, geminiKey });
        if (res.done) stats.done += 1;
        else if (res.skipped) stats.skipped += 1;
        else if (res.budgetStopped) {
          stats.budgetStopped = true;
          return;
        } else if (res.error) stats.errors += 1;
      }
    };

    await Promise.all(Array.from({ length: Math.min(opts.concurrency, Math.max(1, queue.length)) }, () => worker()));
    console.log(
      JSON.stringify(
        {
          ok: true,
          ...stats,
          spentUsd: Number(budget.spent.toFixed(4)),
          hardCapUsd: opts.budgetUsd,
        },
        null,
        2
      )
    );
  } finally {
    stateDb.close();
  }
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error(`[FATAL] ${err?.stack || err}`);
    process.exit(1);
  });
}
