#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
/**
 * SHAD Phase 2 Knowledge Worker:
 * TOP-40 SHAD Tier-1 .opus lectures -> ffmpeg 22-min segments -> Gemini 4 audio
 * transcription with exact absolute [HH:MM:SS] timecodes -> 1-page Russian
 * Knowledge Card + timecoded blocks -> GDrive SHAD-Knowledge + Second Brain
 * mirror + vault.sqlite (FTS5 + gemini-embedding-2 768-dim).
 *
 * Strictly enforces:
 * - One .opus file downloaded locally at a time, deleted immediately in finally{}.
 * - Owner model hierarchy ONLY: gemini-4-neon (default), gemini-4-hydrogen (light tier),
 *   gemini-embedding-2 (embeddings). Legacy 2.5-* / 3.* models are rejected fail-closed.
 * - Real token-level USD accounting + hard $15.00 circuit breaker persisted in SQLite.
 * - Both lecture-level and segment-level resumability & idempotent vault.sqlite upsert.
 */

import { DatabaseSync } from "node:sqlite";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  mkdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { embedText, loadGeminiApiKey } from "../src/intelligence/gemini4.mjs";
import { lectureText, sectionText } from "../src/vault/lecture-text.mjs";
import { openVault } from "../src/vault/store.mjs";
import { withVaultWriteLock } from "./vault-lock.mjs";

const API_BASE = "https://generativelanguage.googleapis.com/v1beta";
const UPLOAD_BASE = "https://generativelanguage.googleapis.com/upload/v1beta";

export const ALLOWED_GEN_MODELS = new Set(["gemini-4-neon", "gemini-4-hydrogen"]);
export const EMBED_MODEL = "gemini-embedding-2";

// Per-1M token USD pricing (Gemini 4 API: Batch API = 50% off standard).
export const MODEL_PRICING_USD_PER_MTOK = Object.freeze({
  "gemini-4-neon": {
    sync: { input: 3.0, output: 15.0 },
    batch: { input: 1.5, output: 7.5 },
  },
  "gemini-4-hydrogen": {
    sync: { input: 1.5, output: 7.5 },
    batch: { input: 0.75, output: 3.75 },
  },
  "gemini-embedding-2": {
    sync: { input: 0.15, output: 0.0 },
    batch: { input: 0.075, output: 0.0 },
  },
});

const VALID_INSIGHT_TYPES = new Set([
  "trick",
  "tool",
  "architecture",
  "benchmark",
  "workflow",
  "mental-model",
  "anti-pattern",
]);

const DEFAULT_MANIFEST = legacyPath("shad-backup/shad-clean-manifest.json");
const DEFAULT_STATE_DB = legacyPath("shad-knowledge/state.sqlite");
const DEFAULT_VAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_LOCAL_SHAD_DIR = legacyPath("second-brain/shad");
const DEFAULT_WORK_DIR = legacyPath("shad-phase2-work");
const DEFAULT_GDRIVE_KNOWLEDGE_ROOT = process.env.SB_SHAD_KNOWLEDGE_ROOT || "";

export const PILOT_SUBSTRINGS = (process.env.SB_SHAD_PILOT_TOPICS || "Graph-based nearest neighbor search.mp4,LLM Inference.mp4")
  .split(",").map(value => value.trim()).filter(Boolean);

export function assertAllowedModel(model, role = "generation") {
  if (!ALLOWED_GEN_MODELS.has(model)) {
    throw new Error(
      `DISALLOWED_MODEL (${role}): "${model}" is not in allowed Gemini 4 hierarchy (${[...ALLOWED_GEN_MODELS].join(", ")})`
    );
  }
  return model;
}

export function sha256Hex(text) {
  return createHash("sha256").update(String(text || ""), "utf8").digest("hex");
}

export function formatHms(totalSec) {
  const s = Math.max(0, Math.round(Number(totalSec) || 0));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

export function formatMmSs(totalSec) {
  const s = Math.max(0, Math.round(Number(totalSec) || 0));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

export function parseClockToSec(clockStr) {
  const parts = String(clockStr || "").trim().split(":").map((x) => Number(x));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

/**
 * Shift segment-relative timestamps [MM:SS], [HH:MM:SS], or ranges [MM:SS-MM:SS]
 * by offsetSec into absolute video [HH:MM:SS] timestamps.
 */
export function shiftSegmentTimestamps(text, offsetSec, segDurationSec = 1500) {
  const offset = Math.max(0, Math.round(Number(offsetSec) || 0));
  const maxRel = Math.max(60, Math.round(Number(segDurationSec) || 1500) + 45);
  const clampShift = (clock) => {
    const rel = parseClockToSec(clock);
    if (rel === null) return clock;
    const bounded = Math.min(Math.max(0, rel), maxRel);
    return formatHms(offset + bounded);
  };
  return String(text || "").replace(
    /\[(\d{1,2}:\d{2}(?::\d{2})?)(?:\s*[–—-]\s*(\d{1,2}:\d{2}(?::\d{2})?))?\]/g,
    (_m, t1, t2) => {
      if (t2) return `[${clampShift(t1)}–${clampShift(t2)}]`;
      return `[${clampShift(t1)}]`;
    }
  );
}

export function parseLectureMetadata(item, idx, manifest) {
  const rel = String(item.target_rel_path || "");
  const course = String(item.target_dir || path.dirname(rel));
  const fileName = String(item.target_name || path.basename(rel));
  const stem = fileName.replace(/\.[^.]+$/, "");
  const audioRel = rel.replace(/\.[^.]+$/, ".opus");
  if (!manifest.gdrive_dest_root || !manifest.gdrive_audio_root) throw Error("SHAD_MANIFEST_ROOTS_REQUIRED");
  const gdriveVideoPath = `${String(manifest.gdrive_dest_root).replace(/\/+$/, "")}/${rel}`;
  const gdriveAudioPath = `${String(manifest.gdrive_audio_root).replace(/\/+$/, "")}/${audioRel}`;

  let lectureDate = "2024-01-01";
  let kind = "Лекция";
  let rest = stem;
  const dm = stem.match(/^(\d{4}-\d{2}-\d{2})\s+([^\-]+?)\s+-\s+(.+)$/);
  if (dm) {
    lectureDate = dm[1];
    kind = dm[2].trim();
    rest = dm[3].trim();
  }
  const parts = rest.split(/\s+-\s+/);
  let lecturer = "SHAD";
  let topic = rest;
  if (parts.length >= 2) {
    lecturer = parts[0].trim();
    topic = parts.slice(1).join(" - ").trim();
  }
  return {
    manifestIdx: idx,
    course,
    stem,
    kind,
    lecturer,
    topic,
    lectureDate,
    targetRelPath: rel,
    audioRelPath: audioRel,
    gdriveVideoPath,
    gdriveAudioPath,
    sourcePath: String(item.source_path || ""),
    videoSizeBytes: Number(item.size || 0),
  };
}

export function computeUsageCostUsd(model, mode, usage) {
  const rates = MODEL_PRICING_USD_PER_MTOK[model]?.[mode === "batch" ? "batch" : "sync"];
  if (!rates) throw new Error(`NO_PRICING_FOR_${model}_${mode}`);
  const promptTokens = Number(usage?.promptTokenCount || 0);
  const candidatesTokens = Number(usage?.candidatesTokenCount || 0);
  const thoughtsTokens = Number(usage?.thoughtsTokenCount || 0);
  const billedOutput = candidatesTokens + thoughtsTokens;
  let audioTokens = 0;
  for (const d of usage?.promptTokensDetails || []) {
    if (d?.modality === "AUDIO") audioTokens += Number(d.tokenCount || 0);
  }
  const costUsd = (promptTokens * rates.input + billedOutput * rates.output) / 1_000_000;
  return {
    promptTokens,
    audioTokens,
    candidatesTokens,
    thoughtsTokens,
    billedOutput,
    costUsd,
  };
}

export function openStateDb(dbPath = DEFAULT_STATE_DB) {
  mkdirSync(path.dirname(dbPath), { recursive: true });
  const db = new DatabaseSync(dbPath);
  db.exec(`
    PRAGMA journal_mode = WAL;
    PRAGMA busy_timeout = 15000;
    CREATE TABLE IF NOT EXISTS lectures (
      manifest_idx INTEGER PRIMARY KEY,
      status TEXT NOT NULL DEFAULT 'pending',
      course TEXT NOT NULL,
      stem TEXT NOT NULL,
      lecturer TEXT NOT NULL,
      topic TEXT NOT NULL,
      lecture_date TEXT NOT NULL,
      gdrive_video_path TEXT NOT NULL,
      audio_rel_path TEXT NOT NULL,
      duration_sec INTEGER NOT NULL DEFAULT 0,
      segments_total INTEGER NOT NULL DEFAULT 0,
      segments_done INTEGER NOT NULL DEFAULT 0,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      audio_tokens INTEGER NOT NULL DEFAULT 0,
      output_tokens INTEGER NOT NULL DEFAULT 0,
      thoughts_tokens INTEGER NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0,
      audio_model TEXT,
      card_model TEXT,
      mode TEXT,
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
      transcript_md TEXT,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      audio_tokens INTEGER NOT NULL DEFAULT 0,
      output_tokens INTEGER NOT NULL DEFAULT 0,
      thoughts_tokens INTEGER NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0,
      model TEXT,
      mode TEXT,
      updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      PRIMARY KEY (manifest_idx, seg_idx)
    );
    CREATE TABLE IF NOT EXISTS usage_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
      manifest_idx INTEGER,
      stage TEXT NOT NULL,
      model TEXT NOT NULL,
      mode TEXT NOT NULL,
      prompt_tokens INTEGER NOT NULL DEFAULT 0,
      audio_tokens INTEGER NOT NULL DEFAULT 0,
      output_tokens INTEGER NOT NULL DEFAULT 0,
      thoughts_tokens INTEGER NOT NULL DEFAULT 0,
      cost_usd REAL NOT NULL DEFAULT 0
    );
  `);
  return db;
}

export function getTotalSpendUsd(stateDb) {
  const row = stateDb.prepare(`SELECT COALESCE(SUM(cost_usd), 0) AS total FROM usage_log`).get();
  return Number(row?.total || 0);
}

export function assertWithinBudget(stateDb, budgetUsd, stage = "api_call") {
  const spent = getTotalSpendUsd(stateDb);
  if (spent >= Number(budgetUsd)) {
    throw new Error(`BUDGET_CIRCUIT_BREAKER: spent=$${spent.toFixed(4)} >= limit=$${Number(budgetUsd).toFixed(2)} at ${stage}`);
  }
  return spent;
}

function recordUsage(stateDb, { manifestIdx, stage, model, mode, metrics }) {
  stateDb
    .prepare(
      `INSERT INTO usage_log (manifest_idx, stage, model, mode, prompt_tokens, audio_tokens, output_tokens, thoughts_tokens, cost_usd)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .run(
      manifestIdx ?? null,
      stage,
      model,
      mode,
      metrics.promptTokens,
      metrics.audioTokens,
      metrics.candidatesTokens,
      metrics.thoughtsTokens,
      metrics.costUsd
    );
}

function yamlQuote(v) {
  return JSON.stringify(String(v ?? ""));
}

export function renderTranscriptMarkdown(meta, durationSec, segmentRows, audioModel) {
  const lines = [
    "---",
    `course: ${yamlQuote(meta.course)}`,
    `lecturer: ${yamlQuote(meta.lecturer)}`,
    `date: ${yamlQuote(meta.lectureDate)}`,
    `gdrive_video_path: ${yamlQuote(meta.gdriveVideoPath)}`,
    `duration_sec: ${Math.round(durationSec)}`,
    `audio_model: ${yamlQuote(audioModel)}`,
    "---",
    "",
    `# ${meta.topic}`,
    "",
    `> **Курс ШАД:** ${meta.course} · **Лектор:** ${meta.lecturer} · **Дата:** ${meta.lectureDate} · **Длительность:** \`${formatHms(durationSec)}\``,
    `> **Видео:** \`${meta.gdriveVideoPath}\``,
    "",
  ];
  for (const seg of segmentRows) {
    const startHms = formatHms(seg.offset_sec);
    const endHms = formatHms(seg.offset_sec + seg.duration_sec);
    lines.push(`## Сегмент ${seg.seg_idx + 1} [${startHms}–${endHms}]`, "");
    lines.push(String(seg.transcript_md || "").trim(), "");
  }
  return lines.join("\n").trimEnd() + "\n";
}

export function normalizeCardData(raw, meta, durationSec) {
  const dur = Math.max(1, Math.round(Number(durationSec) || 1));
  const lecturer = String(raw?.lecturer_confirmed || meta.lecturer || "ШАД Яндекса").trim();
  const summary = String(raw?.one_line_summary || "").trim();
  const blocksRaw = Array.isArray(raw?.toc_blocks) ? raw.toc_blocks : [];
  const tocBlocks = blocksRaw
    .map((b, i) => {
      let startSec = Number(b?.start_sec);
      let endSec = Number(b?.end_sec);
      if (!Number.isFinite(startSec) && typeof b?.start === "string") startSec = parseClockToSec(b.start) ?? 0;
      if (!Number.isFinite(endSec) && typeof b?.end === "string") endSec = parseClockToSec(b.end) ?? Math.min(dur, startSec + 600);
      startSec = Math.max(0, Math.min(dur - 1, Math.round(startSec || 0)));
      endSec = Math.max(startSec + 1, Math.min(dur, Math.round(endSec || Math.min(dur, startSec + 600))));
      const insightType = VALID_INSIGHT_TYPES.has(b?.insight_type) ? b.insight_type : "architecture";
      const score = Math.max(60, Math.min(98, Math.round(Number(b?.signal_score) || 88)));
      return {
        idx: i + 1,
        start_sec: startSec,
        end_sec: endSec,
        mmss_range: `${formatMmSs(startSec)}–${formatMmSs(endSec)}`,
        title: String(b?.title || `Блок ${i + 1}`).trim(),
        insight_type: insightType,
        signal_score: score,
        verbatim_quote: String(b?.verbatim_quote || b?.summary || "").trim(),
        concrete_mechanism: String(b?.concrete_mechanism || "").trim(),
        why_it_matters: String(b?.why_it_matters || "").trim(),
        interview_tags: Array.isArray(b?.interview_tags)
          ? b.interview_tags.map((t) => String(t).trim()).filter(Boolean).slice(0, 8)
          : [],
      };
    })
    .filter((b) => b.title && (b.concrete_mechanism || b.verbatim_quote))
    .sort((a, b) => a.start_sec - b.start_sec);

  const mechanisms = Array.isArray(raw?.key_mechanisms_and_formulas)
    ? raw.key_mechanisms_and_formulas.map((x) => String(x).trim()).filter(Boolean)
    : [];
  const pitfalls = Array.isArray(raw?.yandex_prod_pitfalls)
    ? raw.yandex_prod_pitfalls.map((x) => String(x).trim()).filter(Boolean)
    : [];
  const tags = Array.isArray(raw?.interview_tags)
    ? [...new Set(raw.interview_tags.map((x) => String(x).trim().toLowerCase()).filter(Boolean))]
    : [];

  return {
    lecturer,
    one_line_summary: summary,
    toc_blocks: tocBlocks,
    key_mechanisms_and_formulas: mechanisms,
    yandex_prod_pitfalls: pitfalls,
    interview_tags: tags,
  };
}

export function renderKnowledgeCardMarkdown(meta, durationSec, card, { audioModel, cardModel }) {
  const lines = [
    "---",
    `course: ${yamlQuote(meta.course)}`,
    `lecturer: ${yamlQuote(card.lecturer)}`,
    `date: ${yamlQuote(meta.lectureDate)}`,
    `gdrive_video_path: ${yamlQuote(meta.gdriveVideoPath)}`,
    `duration_sec: ${Math.round(durationSec)}`,
    `audio_model: ${yamlQuote(audioModel)}`,
    `card_model: ${yamlQuote(cardModel)}`,
    "---",
    "",
    `# ${meta.topic}`,
    "",
    `> **Курс ШАД:** ${meta.course} · **Лектор:** ${card.lecturer} · **Дата:** ${meta.lectureDate} · **Длительность:** \`${formatMmSs(durationSec)}\` (\`${formatHms(durationSec)}\`)`,
    `> **Видео:** \`${meta.gdriveVideoPath}\``,
    "",
  ];
  if (card.one_line_summary) {
    lines.push(`**Суть лекции:** ${card.one_line_summary}`, "");
  }
  lines.push("## Оглавление по таймкодам", "");
  for (const b of card.toc_blocks) {
    lines.push(`- **[${b.mmss_range}] ${b.title}** — ${b.verbatim_quote || b.concrete_mechanism.slice(0, 180)}`);
  }
  lines.push("", "## Ключевые механизмы, формулы и прод-грабли Яндекса", "");
  if (card.key_mechanisms_and_formulas.length > 0) {
    lines.push("### Механизмы и формулы", "");
    for (const m of card.key_mechanisms_and_formulas) lines.push(`- ${m}`);
    lines.push("");
  }
  if (card.yandex_prod_pitfalls.length > 0) {
    lines.push("### Прод-грабли Яндекса и инженерные компромиссы", "");
    for (const p of card.yandex_prod_pitfalls) lines.push(`- ${p}`);
    lines.push("");
  }
  lines.push("## Теги собеседований", "");
  lines.push(card.interview_tags.map((t) => `\`${t}\``).join(" · ") || "`shad` · `ml`", "");
  return lines.join("\n").trimEnd() + "\n";
}

export async function indexLectureIntoVault({
  vaultDbPath = DEFAULT_VAULT_DB,
  meta,
  durationSec,
  card,
  cardMarkdown,
  cardModel,
  embedFn = embedText,
  apiKey = null,
}) {
  const store = openVault(vaultDbPath);
  try {
    store.db.exec("PRAGMA busy_timeout = 15000;");
    const source = store.upsertSource({
      slug: "shad_lectures",
      title: "ШАД Яндекса (Tier-1 лекции с таймкодами)",
      source_kind: "channel",
      folder_tag: "SHAD",
      sync_mode: "disabled",
      tags: ["shad", "yandex", "lectures", "ml", "interview", "foundational"],
    });

    const msgId = 100000 + Number(meta.manifestIdx);
    const postRow = store.upsertPost(
      {
        source_id: source.source_id,
        msg_id: msgId,
        permalink: meta.gdriveVideoPath,
        posted_at: `${meta.lectureDate}T00:00:00Z`,
        author_name: card.lecturer,
        author_handle: "shad_yandex",
        raw_text: cardMarkdown,
        has_media: true,
        media_kind: "video",
        media_caption: `${meta.course} | ${meta.topic} (${formatMmSs(durationSec)}) | ${meta.gdriveVideoPath}`,
        truncation_state: "complete",
        ingest_stage: "http_s",
      },
      "shad_lectures"
    );

    const context = { course: meta.course, lecturer: card.lecturer, topic: meta.topic,
      path: meta.gdriveVideoPath, duration: formatMmSs(durationSec), tags: card.interview_tags };
    const postEmbedText = lectureText(context, cardMarkdown);
    const postVec = await embedFn({ text: postEmbedText, model: EMBED_MODEL, outputDimensionality: 768, apiKey });
    store.upsertEmbedding({
      entity_key: `post:${postRow.post_pk}`,
      doc_kind: "post",
      doc_pk: String(postRow.post_pk),
      model: EMBED_MODEL,
      values: postVec,
      content_sha256: sha256Hex(postEmbedText),
    });

    const prefix = `shad:${meta.manifestIdx}:blk:`;
    const staleCards = store.db
      .prepare(`SELECT card_id FROM insight_cards WHERE card_id LIKE ?`)
      .all(`${prefix}%`);
    const freshIds = new Set(card.toc_blocks.map((b) => `${prefix}${String(b.idx).padStart(2, "0")}`));
    for (const row of staleCards) {
      if (!freshIds.has(row.card_id)) {
        store.db.prepare(`DELETE FROM vault_embeddings WHERE entity_key = ?`).run(`card:${row.card_id}`);
        store.db.prepare(`DELETE FROM vault_fts WHERE entity_key = ?`).run(`card:${row.card_id}`);
        store.db.prepare(`DELETE FROM insight_cards WHERE card_id = ?`).run(row.card_id);
      }
    }

    let cardsIndexed = 0;
    for (const b of card.toc_blocks) {
      const cardId = `${prefix}${String(b.idx).padStart(2, "0")}`;
      const permalink = `${meta.gdriveVideoPath}#t=${b.start_sec}`;
      const title = `[ШАД · ${meta.course} · ${b.mmss_range}] ${b.title} (${card.lecturer})`;
      const mechanismWithRef = `${b.concrete_mechanism}\nВидео: ${meta.gdriveVideoPath} [${b.mmss_range}]`;
      store.upsertInsightCard(
        {
          card_id: cardId,
          source_id: source.source_id,
          post_pk: postRow.post_pk,
          insight_type: b.insight_type,
          title,
          verbatim_quote: b.verbatim_quote || b.title,
          concrete_mechanism: mechanismWithRef,
          original_permalink: permalink,
          extracted_artifacts: [meta.gdriveVideoPath, `t=${b.start_sec}-${b.end_sec}`],
          projects: ["shad", "interview-prep"],
          career_tracks: b.interview_tags.length ? b.interview_tags : card.interview_tags.slice(0, 6),
          actionability: "study",
          why_it_matters: b.why_it_matters || `Разбор в лекции ШАД «${meta.topic}» (${card.lecturer}), интервал [${b.mmss_range}].`,
          signal_score: b.signal_score,
          model_used: cardModel,
          truth_status: "active",
          volatility: "foundational",
        },
        "shad_lectures"
      );

      const cardEmbedText = sectionText(context, title, b);
      const vec = await embedFn({ text: cardEmbedText, model: EMBED_MODEL, outputDimensionality: 768, apiKey });
      store.upsertEmbedding({
        entity_key: `card:${cardId}`,
        doc_kind: "card",
        doc_pk: cardId,
        model: EMBED_MODEL,
        values: vec,
        content_sha256: sha256Hex(cardEmbedText),
      });
      cardsIndexed += 1;
    }

    return { postPk: postRow.post_pk, cardsIndexed };
  } finally {
    store.close();
  }
}

function buildTranscribePrompt(meta, segIdx, totalSegs, segDurationSec) {
  return [
    `Ты — научный стенографист ШАД Яндекса (ML / Deep Learning / Systems).`,
    `Перед тобой аудио-сегмент ${segIdx + 1} из ${totalSegs} лекции:`,
    `- Курс: ${meta.course}`,
    `- Тема: ${meta.topic}`,
    `- Лектор: ${meta.lecturer}`,
    `- Длительность этого сегмента: ${formatMmSs(segDurationSec)} (от 00:00 до ${formatMmSs(segDurationSec)}).`,
    ``,
    `Задача: сделай чистый, плотный, технически точный структурированный транскрипт на русском языке.`,
    `Жёсткие правила:`,
    `1. Ставь ОТНОСИТЕЛЬНЫЙ таймкод этого сегмента в формате [MM:SS] в начале КАЖДОГО смыслового абзаца (примерно каждые 30–90 секунд или при смене подтемы). Первый таймкод ~[00:00], последний <= [${formatMmSs(segDurationSec)}].`,
    `2. Разбивай текст на логические подзаголовки ### [MM:SS] Название подтемы.`,
    `3. Убирай слова-паразиты («э-э», «ну типа», «вот»), но СОХРАНЯЙ 100% технической сути: все формулы (в LaTeX $...$), названия алгоритмов, метрик, гиперпараметров, численные бенчмарки, сравнения и прод-кейсы / грабли Яндекса.`,
    `4. Никаких вступлений и мета-комментариев — сразу начинай с транскрипта.`,
  ].join("\n");
}

function buildCardSynthesisPrompt(meta, durationSec, transcriptMd) {
  return [
    `Ты — ведущий ML-архитектор и интервьюер Яндекса / BigTech.`,
    `На основе полного транскрипта лекции ШАД с абсолютными таймкодами [HH:MM:SS] собери структурированную 1-страничную карточку знаний и набор таймкод-блоков для семантического поиска Second Brain.`,
    ``,
    `Метаданные лекции:`,
    `- Курс: ${meta.course}`,
    `- Тема: ${meta.topic}`,
    `- Лектор (из названия файла): ${meta.lecturer}`,
    `- Дата: ${meta.lectureDate}`,
    `- Длительность: ${Math.round(durationSec)} сек (${formatHms(durationSec)})`,
    `- Файл видео: ${meta.gdriveVideoPath}`,
    ``,
    `Верни СТРОГО валидный JSON со схемой:`,
    `{`,
    `  "lecturer_confirmed": "Коротко: только Имя Фамилия лектора (макс. 40 символов, без должности и скобок; если лектор представился иначе, чем в имени файла — укажи реальное Имя Фамилия)",`,
    `  "one_line_summary": "1-2 предложения: главная инженерная ценность лекции на русском",`,
    `  "toc_blocks": [`,
    `    {`,
    `      "start_sec": 0,`,
    `      "end_sec": 720,`,
    `      "title": "Короткое точное название смыслового блока (5-12 слов)",`,
    `      "insight_type": "architecture | mental-model | trick | benchmark | workflow | anti-pattern | tool",`,
    `      "signal_score": 88,`,
    `      "verbatim_quote": "Точная ключевая формулировка/тезис из блока (1-2 предложения на русском)",`,
    `      "concrete_mechanism": "Подробно: математика, алгоритмы, формулы (LaTeX), числа, архитектура и грабли из этого интервала (3-6 предложений, чтобы по блоку можно было ответить на вопрос собеседования)",`,
    `      "why_it_matters": "Зачем это на ML System Design / технических собесах Яндекса и BigTech",`,
    `      "interview_tags": ["tag-1", "tag-2", "tag-3"]`,
    `    }`,
    `  ],`,
    `  "key_mechanisms_and_formulas": ["5-10 плотных пунктов: ключевые механизмы, формулы, асимптотика, бенчмарки"],`,
    `  "yandex_prod_pitfalls": ["4-8 конкретных прод-грабель, компромиссов и практических советов лектора"],`,
    `  "interview_tags": ["8-14 тегов собеседований в kebab-case на английском, например hnsw, ann-search, kv-cache, paged-attention"]`,
    `}`,
    ``,
    `Требования к toc_blocks:`,
    `- 6–10 неперекрывающихся смысловых блоков, покрывающих ВСЮ лекцию от 0 до ${Math.round(durationSec)} сек.`,
    `- start_sec и end_sec ДОЛЖНЫ точно соответствовать таймкодам [HH:MM:SS] из транскрипта (в секундах: 01:15:30 = 4530).`,
    `- Все тексты на ясном, плотном русском языке; термины и названия технологий на английском где принято (HNSW, KV-cache, TensorRT, FlashAttention, PagedAttention и т.д.).`,
    ``,
    `=== ТРАНСКРИПТ ЛЕКЦИИ ===`,
    transcriptMd,
  ].join("\n");
}

async function fetchJsonWithRetry(url, init, { retries = 4, retryDelayMs = 2500, timeoutMs = 300000 } = {}) {
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    try {
      const res = await fetch(url, { ...init, signal: AbortSignal.timeout(timeoutMs) });
      if (res.ok) return await res.json();
      const body = await res.text().catch(() => "");
      if ((res.status === 429 || res.status === 500 || res.status === 502 || res.status === 503 || res.status === 504) && attempt < retries) {
        const waitMs = retryDelayMs * Math.pow(2, attempt);
        console.error(`[retry ${attempt + 1}/${retries}] HTTP ${res.status}, waiting ${waitMs}ms: ${body.slice(0, 180)}`);
        await new Promise((r) => setTimeout(r, waitMs));
        continue;
      }
      throw new Error(`GEMINI_HTTP_${res.status}: ${body.slice(0, 400)}`);
    } catch (err) {
      lastErr = err;
      if (attempt === retries || String(err?.message || "").startsWith("GEMINI_HTTP_400") || String(err?.message || "").startsWith("GEMINI_HTTP_403") || String(err?.message || "").startsWith("GEMINI_HTTP_404")) {
        throw err;
      }
      const waitMs = retryDelayMs * Math.pow(2, attempt);
      console.error(`[retry ${attempt + 1}/${retries}] ${err.message}, waiting ${waitMs}ms`);
      await new Promise((r) => setTimeout(r, waitMs));
    }
  }
  throw lastErr || new Error("GEMINI_REQUEST_FAILED");
}

function extractTextFromResponse(data) {
  const parts = data?.candidates?.[0]?.content?.parts || [];
  return parts
    .filter((p) => !p.thought && typeof p.text === "string")
    .map((p) => p.text)
    .join("")
    .trim();
}

async function callGenerateContent({ model, payload, apiKey, timeoutMs = 360000 }) {
  assertAllowedModel(model, "generateContent");
  const url = `${API_BASE}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const data = await fetchJsonWithRetry(
    url,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    { timeoutMs }
  );
  const text = extractTextFromResponse(data);
  const finishReason = data?.candidates?.[0]?.finishReason || "UNKNOWN";
  if (!text) throw new Error(`GEMINI_EMPTY_RESPONSE (${model}, finishReason=${finishReason})`);
  return { text, usage: data.usageMetadata || {}, finishReason };
}

async function callBatchGenerateContent({ model, requests, displayName, apiKey, pollIntervalMs = 15000, maxWaitMs = 4 * 3600_000 }) {
  assertAllowedModel(model, "batchGenerateContent");
  const jsonlLines = requests.map((r) => JSON.stringify({ key: String(r.key), request: r.request }));
  const jsonlBuf = Buffer.from(jsonlLines.join("\n") + "\n", "utf8");

  const startRes = await fetch(`${UPLOAD_BASE}/files?key=${encodeURIComponent(apiKey)}`, {
    method: "POST",
    headers: {
      "X-Goog-Upload-Protocol": "resumable",
      "X-Goog-Upload-Command": "start",
      "X-Goog-Upload-Header-Content-Length": String(jsonlBuf.length),
      "X-Goog-Upload-Header-Content-Type": "application/jsonl",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ file: { display_name: displayName } }),
    signal: AbortSignal.timeout(60000),
  });
  if (!startRes.ok) {
    throw new Error(`BATCH_UPLOAD_START_HTTP_${startRes.status}: ${(await startRes.text()).slice(0, 300)}`);
  }
  const uploadUrl = startRes.headers.get("x-goog-upload-url");
  if (!uploadUrl) throw new Error("BATCH_UPLOAD_MISSING_URL");

  const finRes = await fetch(uploadUrl, {
    method: "POST",
    headers: {
      "Content-Length": String(jsonlBuf.length),
      "X-Goog-Upload-Offset": "0",
      "X-Goog-Upload-Command": "upload, finalize",
    },
    body: jsonlBuf,
    signal: AbortSignal.timeout(300000),
  });
  if (!finRes.ok) {
    throw new Error(`BATCH_UPLOAD_FINALIZE_HTTP_${finRes.status}: ${(await finRes.text()).slice(0, 300)}`);
  }
  const uploaded = await finRes.json();
  const inputFileName = uploaded?.file?.name;
  if (!inputFileName) throw new Error("BATCH_UPLOAD_NO_FILE_NAME");

  try {
    const createUrl = `${API_BASE}/models/${encodeURIComponent(model)}:batchGenerateContent?key=${encodeURIComponent(apiKey)}`;
    const batchOp = await fetchJsonWithRetry(
      createUrl,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          batch: {
            display_name: displayName,
            input_config: { file_name: inputFileName },
          },
        }),
      },
      { timeoutMs: 120000 }
    );
    const opName = batchOp?.name;
    if (!opName) throw new Error(`BATCH_CREATE_NO_NAME: ${JSON.stringify(batchOp).slice(0, 300)}`);
    console.log(`[batch] submitted ${opName} (${requests.length} reqs, ${(jsonlBuf.length / 1e6).toFixed(1)} MB)`);

    const startedAt = Date.now();
    let op = batchOp;
    while (!op.done) {
      if (Date.now() - startedAt > maxWaitMs) {
        throw new Error(`BATCH_TIMEOUT after ${Math.round(maxWaitMs / 60000)}m on ${opName}`);
      }
      await new Promise((r) => setTimeout(r, pollIntervalMs));
      const pollUrl = `${API_BASE}/${opName}?key=${encodeURIComponent(apiKey)}`;
      op = await fetchJsonWithRetry(pollUrl, { method: "GET" }, { timeoutMs: 60000 });
      const state = op?.metadata?.state || (op.done ? "DONE" : "RUNNING");
      console.log(`[batch] ${opName} state=${state} elapsed=${Math.round((Date.now() - startedAt) / 1000)}s`);
    }
    if (op.error) {
      throw new Error(`BATCH_FAILED: ${JSON.stringify(op.error).slice(0, 400)}`);
    }
    const respFileName = op?.response?.responsesFile;
    if (!respFileName) {
      throw new Error(`BATCH_NO_RESPONSE_FILE: ${JSON.stringify(op.response || {}).slice(0, 300)}`);
    }
    const dlUrl = `${API_BASE}/${respFileName}:download?alt=media&key=${encodeURIComponent(apiKey)}`;
    const dlRes = await fetch(dlUrl, { signal: AbortSignal.timeout(300000) });
    if (!dlRes.ok) {
      throw new Error(`BATCH_DOWNLOAD_HTTP_${dlRes.status}: ${(await dlRes.text()).slice(0, 300)}`);
    }
    const outText = await dlRes.text();
    const results = new Map();
    for (const line of outText.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const obj = JSON.parse(trimmed);
      if (obj.error) {
        results.set(String(obj.key), { error: obj.error });
      } else {
        const resp = obj.response || {};
        results.set(String(obj.key), {
          text: extractTextFromResponse(resp),
          usage: resp.usageMetadata || {},
          finishReason: resp?.candidates?.[0]?.finishReason || "UNKNOWN",
        });
      }
    }
    return results;
  } finally {
    fetch(`${API_BASE}/${inputFileName}?key=${encodeURIComponent(apiKey)}`, { method: "DELETE" }).catch(() => {});
  }
}

function probeDurationSec(filePath) {
  const out = execFileSync(
    "ffprobe",
    ["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", filePath],
    { encoding: "utf8" }
  ).trim();
  const val = Number(out);
  if (!Number.isFinite(val) || val <= 0) throw new Error(`FFPROBE_INVALID_DURATION: ${out}`);
  return Math.round(val);
}

function splitAudioIntoSegments(inputOpusPath, outDir, totalDurationSec, segmentSec = 1320) {
  mkdirSync(outDir, { recursive: true });
  const segs = [];
  let offset = 0;
  let segIdx = 0;
  while (offset < totalDurationSec) {
    const remaining = totalDurationSec - offset;
    const dur = remaining <= segmentSec + 180 ? remaining : segmentSec;
    const outPath = path.join(outDir, `seg_${String(segIdx).padStart(3, "0")}.ogg`);
    execFileSync(
      "ffmpeg",
      [
        "-y",
        "-v",
        "error",
        "-threads",
        "1",
        "-ss",
        String(offset),
        "-t",
        String(dur),
        "-i",
        inputOpusPath,
        "-map_metadata",
        "-1",
        "-c:a",
        "libopus",
        "-application",
        "voip",
        "-compression_level",
        "0",
        "-b:a",
        "24k",
        "-ar",
        "16000",
        "-ac",
        "1",
        outPath,
      ],
      { stdio: ["ignore", "pipe", "pipe"] }
    );
    const actualDur = probeDurationSec(outPath);
    segs.push({ segIdx, offsetSec: offset, durationSec: actualDur, filePath: outPath, sizeBytes: statSync(outPath).size });
    offset += dur;
    segIdx += 1;
  }
  return segs;
}

function writeLocalIndex(stateDb, localShadDir) {
  mkdirSync(localShadDir, { recursive: true });
  const rows = stateDb
    .prepare(`SELECT * FROM lectures WHERE status = 'done' ORDER BY course ASC, lecture_date ASC, stem ASC`)
    .all();
  const totalSpend = getTotalSpendUsd(stateDb);
  const lines = [
    "# ШАД Яндекса — База знаний Tier-1 (40 лекций с таймкодами)",
    "",
    `> **Обновлено:** \`${new Date().toISOString()}\` · **Готово карточек:** \`${rows.length}/40\` · **Накопленный расход Gemini API:** \`$${totalSpend.toFixed(3)}\``,
    `> **Полные транскрипты и карточки в Drive:** \`${DEFAULT_GDRIVE_KNOWLEDGE_ROOT}/\``,
    "",
    "| Курс | Дата | Лектор | Тема | Длина | Карточка |",
    "| --- | --- | --- | --- | --- | --- |",
  ];
  for (const r of rows) {
    const rel = `${r.course}/${r.stem}.md`;
    const esc = (s) => String(s || "").replace(/\|/g, "\\|");
    lines.push(
      `| ${esc(r.course)} | ${esc(r.lecture_date)} | ${esc(r.lecturer)} | ${esc(r.topic)} | \`${formatMmSs(r.duration_sec)}\` | [card](./${encodeURI(rel)}) |`
    );
  }
  lines.push("");
  writeFileSync(path.join(localShadDir, "INDEX.md"), lines.join("\n"), "utf8");
}

async function processLecture({
  meta,
  stateDb,
  vaultDbPath,
  localShadDir,
  workDir,
  gdriveKnowledgeRoot,
  audioModel,
  cardModel,
  mode,
  segmentSec,
  budgetUsd,
  apiKey,
}) {
  const existing = stateDb.prepare(`SELECT * FROM lectures WHERE manifest_idx = ?`).get(meta.manifestIdx);
  if (existing && existing.status === "done") {
    console.log(`[skip] #${meta.manifestIdx} already done: ${meta.course}/${meta.stem}`);
    return { skipped: true };
  }

  assertWithinBudget(stateDb, budgetUsd, `lecture_start:${meta.manifestIdx}`);

  stateDb
    .prepare(
      `INSERT INTO lectures (manifest_idx, status, course, stem, lecturer, topic, lecture_date, gdrive_video_path, audio_rel_path, audio_model, card_model, mode)
       VALUES (?, 'in_progress', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
       ON CONFLICT(manifest_idx) DO UPDATE SET
         status = 'in_progress',
         audio_model = excluded.audio_model,
         card_model = excluded.card_model,
         mode = excluded.mode,
         error = NULL,
         updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')`
    )
    .run(
      meta.manifestIdx,
      meta.course,
      meta.stem,
      meta.lecturer,
      meta.topic,
      meta.lectureDate,
      meta.gdriveVideoPath,
      meta.audioRelPath,
      audioModel,
      cardModel,
      mode
    );

  const lectureWorkDir = path.join(workDir, `lec_${meta.manifestIdx}`);
  rmSync(lectureWorkDir, { recursive: true, force: true });
  mkdirSync(lectureWorkDir, { recursive: true });

  try {
    const localOpus = path.join(lectureWorkDir, "input.opus");
    console.log(`[${meta.manifestIdx}] downloading ${meta.gdriveAudioPath} ...`);
    execFileSync("rclone", ["copyto", meta.gdriveAudioPath, localOpus], { stdio: ["ignore", "pipe", "pipe"] });
    const durationSec = probeDurationSec(localOpus);

    const segDir = path.join(lectureWorkDir, "segs");
    const segs = splitAudioIntoSegments(localOpus, segDir, durationSec, segmentSec);
    rmSync(localOpus, { force: true });

    stateDb
      .prepare(`UPDATE lectures SET duration_sec = ?, segments_total = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE manifest_idx = ?`)
      .run(durationSec, segs.length, meta.manifestIdx);

    console.log(`[${meta.manifestIdx}] duration=${formatHms(durationSec)} (${durationSec}s) -> ${segs.length} segments (${mode}, audio=${audioModel}, card=${cardModel})`);

    const pendingSegs = [];
    for (const seg of segs) {
      const row = stateDb
        .prepare(`SELECT status, transcript_md FROM segments WHERE manifest_idx = ? AND seg_idx = ?`)
        .get(meta.manifestIdx, seg.segIdx);
      if (row && row.status === "done" && row.transcript_md) {
        console.log(`[${meta.manifestIdx}] seg ${seg.segIdx + 1}/${segs.length} cached in SQLite`);
        continue;
      }
      pendingSegs.push(seg);
    }

    if (pendingSegs.length > 0) {
      if (mode === "batch") {
        assertWithinBudget(stateDb, budgetUsd, `audio_batch:${meta.manifestIdx}`);
        const batchReqs = pendingSegs.map((seg) => ({
          key: `seg_${seg.segIdx}`,
          request: {
            contents: [
              {
                role: "user",
                parts: [
                  { inline_data: { mime_type: "audio/ogg", data: readFileSync(seg.filePath).toString("base64") } },
                  { text: buildTranscribePrompt(meta, seg.segIdx, segs.length, seg.durationSec) },
                ],
              },
            ],
            generation_config: {
              temperature: 0.1,
              max_output_tokens: 32768,
              thinking_config: { thinking_level: "low" },
            },
          },
        }));
        const results = await callBatchGenerateContent({
          model: audioModel,
          requests: batchReqs,
          displayName: `shad-lec-${meta.manifestIdx}-audio`,
          apiKey,
        });
        for (const seg of pendingSegs) {
          const r = results.get(`seg_${seg.segIdx}`);
          if (!r || r.error || !r.text) {
            throw new Error(`BATCH_SEG_ERROR lec=${meta.manifestIdx} seg=${seg.segIdx}: ${JSON.stringify(r?.error || "empty")}`);
          }
          const shifted = shiftSegmentTimestamps(r.text, seg.offsetSec, seg.durationSec);
          const metrics = computeUsageCostUsd(audioModel, "batch", r.usage);
          recordUsage(stateDb, { manifestIdx: meta.manifestIdx, stage: `audio_seg_${seg.segIdx}`, model: audioModel, mode: "batch", metrics });
          stateDb
            .prepare(
              `INSERT INTO segments (manifest_idx, seg_idx, offset_sec, duration_sec, status, transcript_md, prompt_tokens, audio_tokens, output_tokens, thoughts_tokens, cost_usd, model, mode)
               VALUES (?, ?, ?, ?, 'done', ?, ?, ?, ?, ?, ?, ?, 'batch')
               ON CONFLICT(manifest_idx, seg_idx) DO UPDATE SET
                 status='done', transcript_md=excluded.transcript_md, prompt_tokens=excluded.prompt_tokens,
                 audio_tokens=excluded.audio_tokens, output_tokens=excluded.output_tokens,
                 thoughts_tokens=excluded.thoughts_tokens, cost_usd=excluded.cost_usd,
                 model=excluded.model, mode=excluded.mode, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')`
            )
            .run(
              meta.manifestIdx,
              seg.segIdx,
              seg.offsetSec,
              seg.durationSec,
              shifted,
              metrics.promptTokens,
              metrics.audioTokens,
              metrics.candidatesTokens,
              metrics.thoughtsTokens,
              metrics.costUsd,
              audioModel
            );
          console.log(
            `[${meta.manifestIdx}] seg ${seg.segIdx + 1}/${segs.length} DONE (batch) in=${metrics.promptTokens} (aud=${metrics.audioTokens}) out=${metrics.candidatesTokens}+th=${metrics.thoughtsTokens} cost=$${metrics.costUsd.toFixed(4)} total=$${getTotalSpendUsd(stateDb).toFixed(4)}`
          );
        }
      } else {
        for (const seg of pendingSegs) {
          assertWithinBudget(stateDb, budgetUsd, `audio_seg:${meta.manifestIdx}:${seg.segIdx}`);
          const b64 = readFileSync(seg.filePath).toString("base64");
          const t0 = Date.now();
          const res = await callGenerateContent({
            model: audioModel,
            apiKey,
            payload: {
              contents: [
                {
                  role: "user",
                  parts: [
                    { inlineData: { mimeType: "audio/ogg", data: b64 } },
                    { text: buildTranscribePrompt(meta, seg.segIdx, segs.length, seg.durationSec) },
                  ],
                },
              ],
              generationConfig: {
                temperature: 0.1,
                maxOutputTokens: 32768,
                thinkingConfig: { thinkingLevel: "low" },
              },
            },
          });
          const shifted = shiftSegmentTimestamps(res.text, seg.offsetSec, seg.durationSec);
          const metrics = computeUsageCostUsd(audioModel, "sync", res.usage);
          recordUsage(stateDb, { manifestIdx: meta.manifestIdx, stage: `audio_seg_${seg.segIdx}`, model: audioModel, mode: "sync", metrics });
          stateDb
            .prepare(
              `INSERT INTO segments (manifest_idx, seg_idx, offset_sec, duration_sec, status, transcript_md, prompt_tokens, audio_tokens, output_tokens, thoughts_tokens, cost_usd, model, mode)
               VALUES (?, ?, ?, ?, 'done', ?, ?, ?, ?, ?, ?, ?, 'sync')
               ON CONFLICT(manifest_idx, seg_idx) DO UPDATE SET
                 status='done', transcript_md=excluded.transcript_md, prompt_tokens=excluded.prompt_tokens,
                 audio_tokens=excluded.audio_tokens, output_tokens=excluded.output_tokens,
                 thoughts_tokens=excluded.thoughts_tokens, cost_usd=excluded.cost_usd,
                 model=excluded.model, mode=excluded.mode, updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')`
            )
            .run(
              meta.manifestIdx,
              seg.segIdx,
              seg.offsetSec,
              seg.durationSec,
              shifted,
              metrics.promptTokens,
              metrics.audioTokens,
              metrics.candidatesTokens,
              metrics.thoughtsTokens,
              metrics.costUsd,
              audioModel
            );
          console.log(
            `[${meta.manifestIdx}] seg ${seg.segIdx + 1}/${segs.length} DONE (${((Date.now() - t0) / 1000).toFixed(1)}s) in=${metrics.promptTokens} (aud=${metrics.audioTokens}) out=${metrics.candidatesTokens}+th=${metrics.thoughtsTokens} cost=$${metrics.costUsd.toFixed(4)} total=$${getTotalSpendUsd(stateDb).toFixed(4)}`
          );
        }
      }
    }

    rmSync(segDir, { recursive: true, force: true });

    const segRows = stateDb
      .prepare(`SELECT * FROM segments WHERE manifest_idx = ? ORDER BY seg_idx ASC`)
      .all(meta.manifestIdx);
    if (segRows.length !== segs.length || segRows.some((r) => r.status !== "done")) {
      throw new Error(`INCOMPLETE_SEGMENTS lec=${meta.manifestIdx}: ${segRows.length}/${segs.length}`);
    }

    const transcriptMd = renderTranscriptMarkdown(meta, durationSec, segRows, audioModel);

    assertWithinBudget(stateDb, budgetUsd, `card_synthesis:${meta.manifestIdx}`);
    const cardPrompt = buildCardSynthesisPrompt(meta, durationSec, transcriptMd);
    let cardText = "";
    let cardUsage = {};
    if (mode === "batch") {
      const results = await callBatchGenerateContent({
        model: cardModel,
        requests: [
          {
            key: `card_${meta.manifestIdx}`,
            request: {
              contents: [{ role: "user", parts: [{ text: cardPrompt }] }],
              generation_config: {
                temperature: 0.2,
                max_output_tokens: 24576,
                response_mime_type: "application/json",
                thinking_config: { thinking_level: "medium" },
              },
            },
          },
        ],
        displayName: `shad-lec-${meta.manifestIdx}-card`,
        apiKey,
      });
      const r = results.get(`card_${meta.manifestIdx}`);
      if (!r || r.error || !r.text) {
        throw new Error(`BATCH_CARD_ERROR lec=${meta.manifestIdx}: ${JSON.stringify(r?.error || "empty")}`);
      }
      cardText = r.text;
      cardUsage = r.usage;
    } else {
      const res = await callGenerateContent({
        model: cardModel,
        apiKey,
        payload: {
          contents: [{ role: "user", parts: [{ text: cardPrompt }] }],
          generationConfig: {
            temperature: 0.2,
            maxOutputTokens: 24576,
            responseMimeType: "application/json",
            thinkingConfig: { thinkingLevel: "medium" },
          },
        },
      });
      cardText = res.text;
      cardUsage = res.usage;
    }

    const cardMetrics = computeUsageCostUsd(cardModel, mode, cardUsage);
    recordUsage(stateDb, { manifestIdx: meta.manifestIdx, stage: "card_synthesis", model: cardModel, mode, metrics: cardMetrics });
    const cleanedJson = cardText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
    const parsedCard = JSON.parse(cleanedJson);
    const card = normalizeCardData(parsedCard, meta, durationSec);
    if (card.toc_blocks.length === 0) {
      throw new Error(`EMPTY_TOC_BLOCKS lec=${meta.manifestIdx}`);
    }

    const cardMd = renderKnowledgeCardMarkdown(meta, durationSec, card, { audioModel, cardModel });
    const finalMeta = { ...meta, lecturer: card.lecturer };
    const finalTranscriptMd = renderTranscriptMarkdown(finalMeta, durationSec, segRows, audioModel);

    const localCardPath = path.join(localShadDir, meta.course, `${meta.stem}.md`);
    mkdirSync(path.dirname(localCardPath), { recursive: true });
    writeFileSync(localCardPath, cardMd, "utf8");

    const tmpTranscript = path.join(lectureWorkDir, "transcript.md");
    const tmpCard = path.join(lectureWorkDir, "card.md");
    writeFileSync(tmpTranscript, finalTranscriptMd, "utf8");
    writeFileSync(tmpCard, cardMd, "utf8");

    const remoteTranscript = `${gdriveKnowledgeRoot.replace(/\/+$/, "")}/transcripts/${meta.course}/${meta.stem}.md`;
    const remoteCard = `${gdriveKnowledgeRoot.replace(/\/+$/, "")}/cards/${meta.course}/${meta.stem}.md`;
    execFileSync("rclone", ["copyto", tmpTranscript, remoteTranscript], { stdio: ["ignore", "pipe", "pipe"] });
    execFileSync("rclone", ["copyto", tmpCard, remoteCard], { stdio: ["ignore", "pipe", "pipe"] });

    const idxRes = await withVaultWriteLock(() => indexLectureIntoVault({
      vaultDbPath,
      meta: finalMeta,
      durationSec,
      card,
      cardMarkdown: cardMd,
      cardModel,
      apiKey,
    }));

    const embedChars = cardMd.length + card.toc_blocks.reduce((a, b) => a + b.concrete_mechanism.length + b.title.length + 200, 0);
    const embedTokens = Math.ceil(embedChars / 3.5);
    const embedMetrics = computeUsageCostUsd(EMBED_MODEL, "sync", { promptTokenCount: embedTokens });
    recordUsage(stateDb, { manifestIdx: meta.manifestIdx, stage: "embeddings", model: EMBED_MODEL, mode: "sync", metrics: embedMetrics });

    const totals = stateDb
      .prepare(
        `SELECT COALESCE(SUM(prompt_tokens),0) AS p, COALESCE(SUM(audio_tokens),0) AS a,
                COALESCE(SUM(output_tokens),0) AS o, COALESCE(SUM(thoughts_tokens),0) AS t,
                COALESCE(SUM(cost_usd),0) AS c
         FROM usage_log WHERE manifest_idx = ?`
      )
      .get(meta.manifestIdx);

    stateDb
      .prepare(
        `UPDATE lectures SET
           status = 'done',
           lecturer = ?,
           segments_done = ?,
           prompt_tokens = ?,
           audio_tokens = ?,
           output_tokens = ?,
           thoughts_tokens = ?,
           cost_usd = ?,
           card_json = ?,
           error = NULL,
           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
         WHERE manifest_idx = ?`
      )
      .run(
        card.lecturer,
        segRows.length,
        totals.p,
        totals.a,
        totals.o,
        totals.t,
        totals.c,
        JSON.stringify(card),
        meta.manifestIdx
      );

    writeLocalIndex(stateDb, localShadDir);
    console.log(
      `[DONE] #${meta.manifestIdx} "${meta.topic}" (${formatMmSs(durationSec)}) | blocks=${idxRes.cardsIndexed} | lec_cost=$${Number(totals.c).toFixed(4)} | total_spend=$${getTotalSpendUsd(stateDb).toFixed(4)} / $${Number(budgetUsd).toFixed(2)}`
    );
    return {
      skipped: false,
      manifestIdx: meta.manifestIdx,
      durationSec,
      blocks: idxRes.cardsIndexed,
      lectureCostUsd: Number(totals.c),
      totalSpendUsd: getTotalSpendUsd(stateDb),
      localCardPath,
      remoteCard,
      remoteTranscript,
    };
  } catch (err) {
    stateDb
      .prepare(`UPDATE lectures SET status = 'error', error = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE manifest_idx = ?`)
      .run(String(err?.message || err).slice(0, 1000), meta.manifestIdx);
    throw err;
  } finally {
    rmSync(lectureWorkDir, { recursive: true, force: true });
  }
}

function parseCli(argv) {
  const opts = {
    manifest: DEFAULT_MANIFEST,
    stateDb: DEFAULT_STATE_DB,
    vaultDb: DEFAULT_VAULT_DB,
    localShadDir: DEFAULT_LOCAL_SHAD_DIR,
    workDir: DEFAULT_WORK_DIR,
    gdriveKnowledgeRoot: DEFAULT_GDRIVE_KNOWLEDGE_ROOT,
    audioModel: "gemini-4-neon",
    cardModel: "gemini-4-neon",
    mode: "sync",
    segmentSec: 1320,
    budgetUsd: 15.0,
    pilot: false,
    match: null,
    limit: null,
    status: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--manifest" && argv[i + 1]) opts.manifest = argv[++i];
    else if (a === "--state-db" && argv[i + 1]) opts.stateDb = argv[++i];
    else if (a === "--vault-db" && argv[i + 1]) opts.vaultDb = argv[++i];
    else if (a === "--local-dir" && argv[i + 1]) opts.localShadDir = argv[++i];
    else if (a === "--work-dir" && argv[i + 1]) opts.workDir = argv[++i];
    else if (a === "--audio-model" && argv[i + 1]) opts.audioModel = argv[++i];
    else if (a === "--card-model" && argv[i + 1]) opts.cardModel = argv[++i];
    else if (a === "--mode" && argv[i + 1]) opts.mode = argv[++i];
    else if (a === "--segment-sec" && argv[i + 1]) opts.segmentSec = Math.max(300, Math.min(1800, Number(argv[++i]) || 1320));
    else if (a === "--budget-usd" && argv[i + 1]) opts.budgetUsd = Math.max(0.5, Number(argv[++i]) || 15.0);
    else if (a === "--match" && argv[i + 1]) opts.match = argv[++i];
    else if (a === "--limit" && argv[i + 1]) opts.limit = Math.max(1, Number(argv[++i]) || 1);
    else if (a === "--pilot") opts.pilot = true;
    else if (a === "--status") opts.status = true;
  }
  if (opts.mode !== "sync" && opts.mode !== "batch") {
    throw new Error(`INVALID_MODE: ${opts.mode} (expected sync or batch)`);
  }
  assertAllowedModel(opts.audioModel, "audio");
  assertAllowedModel(opts.cardModel, "card");
  return opts;
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  const stateDb = openStateDb(opts.stateDb);
  try {
    if (opts.status) {
      const byStatus = stateDb.prepare(`SELECT status, COUNT(*) AS n FROM lectures GROUP BY status`).all();
      const totalSpendUsd = getTotalSpendUsd(stateDb);
      const done = stateDb.prepare(`SELECT manifest_idx, course, topic, duration_sec, cost_usd, audio_model, card_model, mode FROM lectures WHERE status='done' ORDER BY updated_at DESC`).all();
      const errs = stateDb.prepare(`SELECT manifest_idx, topic, error FROM lectures WHERE status='error'`).all();
      console.log(JSON.stringify({ ok: true, budgetUsd: opts.budgetUsd, totalSpendUsd: Number(totalSpendUsd.toFixed(4)), byStatus, doneCount: done.length, errors: errs, recentDone: done.slice(0, 10) }, null, 2));
      return;
    }

    if (!opts.gdriveKnowledgeRoot) throw Error("SB_SHAD_KNOWLEDGE_ROOT_REQUIRED");
    const apiKey = loadGeminiApiKey();
    const manifest = JSON.parse(readFileSync(opts.manifest, "utf8"));
    const items = [];
    for (let i = 0; i < (manifest.items || []).length; i += 1) {
      const it = manifest.items[i];
      if (!it.extract_audio) continue;
      items.push(parseLectureMetadata(it, i, manifest));
    }

    let selected = items;
    if (opts.pilot) {
      selected = items.filter((m) => PILOT_SUBSTRINGS.some((s) => m.targetRelPath.includes(s)));
    } else if (opts.match) {
      const q = opts.match.toLowerCase();
      selected = items.filter((m) => m.targetRelPath.toLowerCase().includes(q) || m.course.toLowerCase().includes(q));
    }
    if (opts.limit) selected = selected.slice(0, opts.limit);

    console.log(
      `[start] SHAD Phase 2 | selected=${selected.length}/${items.length} | mode=${opts.mode} | audio=${opts.audioModel} | card=${opts.cardModel} | budget=$${opts.budgetUsd.toFixed(2)} | spent=$${getTotalSpendUsd(stateDb).toFixed(4)}`
    );

    const summary = { processed: 0, skipped: 0, failed: 0, results: [] };
    for (const meta of selected) {
      try {
        const res = await processLecture({
          meta,
          stateDb,
          vaultDbPath: opts.vaultDb,
          localShadDir: opts.localShadDir,
          workDir: opts.workDir,
          gdriveKnowledgeRoot: opts.gdriveKnowledgeRoot,
          audioModel: opts.audioModel,
          cardModel: opts.cardModel,
          mode: opts.mode,
          segmentSec: opts.segmentSec,
          budgetUsd: opts.budgetUsd,
          apiKey,
        });
        if (res.skipped) summary.skipped += 1;
        else {
          summary.processed += 1;
          summary.results.push(res);
        }
      } catch (err) {
        summary.failed += 1;
        console.error(`[ERROR] #${meta.manifestIdx} ${meta.stem}: ${err.message}`);
        if (String(err?.message || "").includes("BUDGET_CIRCUIT_BREAKER")) {
          console.error(`[HALT] Hard budget circuit breaker triggered. Stopping cleanly.`);
          break;
        }
      }
    }

    console.log(
      JSON.stringify(
        {
          ok: summary.failed === 0,
          ...summary,
          totalSpendUsd: Number(getTotalSpendUsd(stateDb).toFixed(4)),
          budgetUsd: opts.budgetUsd,
        },
        null,
        2
      )
    );
    if (summary.failed > 0) process.exitCode = 1;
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
