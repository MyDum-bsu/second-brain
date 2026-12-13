import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import {
  assertAllowedModel,
  assertWithinBudget,
  computeUsageCostUsd,
  indexLectureIntoVault,
  normalizeCardData,
  openStateDb,
  parseLectureMetadata,
  renderKnowledgeCardMarkdown,
  shiftSegmentTimestamps,
} from "../scripts/shad-knowledge-worker.mjs";
import { openVault } from "../src/vault/store.mjs";

test("assertAllowedModel enforces strict Gemini 4 hierarchy and rejects legacy 2.5/3.x", () => {
  assert.equal(assertAllowedModel("gemini-4-neon"), "gemini-4-neon");
  assert.equal(assertAllowedModel("gemini-4-hydrogen"), "gemini-4-hydrogen");
  for (const bad of ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.8-flash", "gemini-3.5-transcribe"]) {
    assert.throws(() => assertAllowedModel(bad), /DISALLOWED_MODEL/);
  }
});

test("shiftSegmentTimestamps accurately adds offsetSec to single timestamps and ranges", () => {
  const input = "### [00:00] Введение\n[05:30] HNSW граф и [12:15–14:40] сложность поиска.\n[99:99] clamped";
  const out = shiftSegmentTimestamps(input, 1320, 1320); // offset = 22:00
  assert.match(out, /### \[00:22:00\] Введение/);
  assert.match(out, /\[00:27:30\] HNSW граф/);
  assert.match(out, /\[00:34:15–00:36:40\] сложность поиска/);
  // Clamped at offset + segDur + 45 = 1320 + 1365 = 2685s = 00:44:45
  assert.match(out, /\[00:44:45\] clamped/);
});

test("parseLectureMetadata parses 3-part and 2-part SHAD filenames", () => {
  const manifest = { gdrive_dest_root: "gdrive:Fixture/SHAD", gdrive_audio_root: "gdrive:Fixture/SHAD-Audio-Tier1" };
  const m1 = parseLectureMetadata(
    {
      target_dir: "Графы в машинном обучении",
      target_name: "2024-04-04 Лекция - Fixture Instructor - Graph-based nearest neighbor search.mp4",
      target_rel_path: "Графы в машинном обучении/2024-04-04 Лекция - Fixture Instructor - Graph-based nearest neighbor search.mp4",
      size: 1234,
    },
    9,
    manifest
  );
  assert.equal(m1.lectureDate, "2024-04-04");
  assert.equal(m1.lecturer, "Fixture Instructor");
  assert.equal(m1.topic, "Graph-based nearest neighbor search");
  assert.equal(
    m1.gdriveVideoPath,
    "gdrive:Fixture/SHAD/Графы в машинном обучении/2024-04-04 Лекция - Fixture Instructor - Graph-based nearest neighbor search.mp4"
  );

  const m2 = parseLectureMetadata(
    {
      target_dir: "Эффективные системы глубинного обучения",
      target_name: "2024-03-21 Лекция - MLOps, k8s, GitOps and other acronyms.mp4",
      target_rel_path: "Эффективные системы глубинного обучения/2024-03-21 Лекция - MLOps, k8s, GitOps and other acronyms.mp4",
      size: 1234,
    },
    39,
    manifest
  );
  assert.equal(m2.lecturer, "SHAD");
  assert.equal(m2.topic, "MLOps, k8s, GitOps and other acronyms");
});

test("computeUsageCostUsd bills prompt + candidates + thoughts and circuit breaker stops at $15", () => {
  const syncCost = computeUsageCostUsd("gemini-4-neon", "sync", {
    promptTokenCount: 1_000_000,
    candidatesTokenCount: 100_000,
    thoughtsTokenCount: 100_000,
    promptTokensDetails: [{ modality: "AUDIO", tokenCount: 950_000 }],
  });
  assert.equal(Number(syncCost.costUsd.toFixed(2)), 6.0); // $3 in + 0.2M*$15 = $6
  assert.equal(syncCost.audioTokens, 950_000);

  const batchCost = computeUsageCostUsd("gemini-4-neon", "batch", {
    promptTokenCount: 1_000_000,
    candidatesTokenCount: 100_000,
    thoughtsTokenCount: 100_000,
  });
  assert.equal(Number(batchCost.costUsd.toFixed(2)), 3.0); // 50% off

  const tmp = mkdtempSync(path.join(os.tmpdir(), "shad-state-"));
  try {
    const db = openStateDb(path.join(tmp, "state.sqlite"));
    assert.equal(assertWithinBudget(db, 15.0), 0);
    db.prepare(`INSERT INTO usage_log (stage, model, mode, cost_usd) VALUES (?, ?, ?, ?)`).run("test", "gemini-4-neon", "sync", 15.01);
    assert.throws(() => assertWithinBudget(db, 15.0), /BUDGET_CIRCUIT_BREAKER/);
    db.close();
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("indexLectureIntoVault upserts idempotently into vault.sqlite and returns exact video path + minutes in hybridSearch", async () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "shad-vault-"));
  try {
    const vaultPath = path.join(tmp, "vault.sqlite");
    const meta = parseLectureMetadata(
      {
        target_dir: "Графы в машинном обучении",
        target_name: "2024-04-04 Лекция - Fixture Instructor - Graph-based nearest neighbor search.mp4",
        target_rel_path: "Графы в машинном обучении/2024-04-04 Лекция - Fixture Instructor - Graph-based nearest neighbor search.mp4",
        size: 1234,
      },
      9,
      { gdrive_dest_root: "gdrive:Fixture/SHAD", gdrive_audio_root: "gdrive:Fixture/SHAD-Audio-Tier1" }
    );
    const card = normalizeCardData(
      {
        lecturer_confirmed: "Fixture Instructor",
        one_line_summary: "Разбор графовых методов ANN-поиска: NSW, HNSW, Vamana и гарантии точности.",
        toc_blocks: [
          {
            start_sec: 300,
            end_sec: 900,
            title: "Проклятие размерности и иерархический HNSW",
            insight_type: "architecture",
            signal_score: 94,
            verbatim_quote: "В высоких размерностях случайная точка находится на расстоянии sqrt(2) от запроса.",
            concrete_mechanism: "HNSW строит иерархию слоёв skip-list поверх NSW-графа с эвристикой диверсификации рёбер M и efConstruction.",
            why_it_matters: "Классический вопрос ML System Design про векторный поиск в Яндексе.",
            interview_tags: ["hnsw", "ann-search", "vector-db"],
          },
        ],
        key_mechanisms_and_formulas: ["Расстояние до случайной точки на сфере: $\\sqrt{2}$"],
        yandex_prod_pitfalls: ["При высоком recall рост efSearch линейно увеличивает p99 latency"],
        interview_tags: ["hnsw", "ann-search", "ml-system-design"],
      },
      meta,
      3764
    );
    const md = renderKnowledgeCardMarkdown(meta, 3764, card, { audioModel: "gemini-4-neon", cardModel: "gemini-4-neon" });
    assert.match(md, /^---\ncourse: "Графы в машинном обучении"/);
    assert.match(md, /\[05:00–15:00\]/);

    const fakeEmbed = async () => Array.from({ length: 768 }, (_, i) => (i === 0 ? 1 : 0));
    const r1 = await indexLectureIntoVault({ vaultDbPath: vaultPath, meta, durationSec: 3764, card, cardMarkdown: md, cardModel: "gemini-4-neon", embedFn: fakeEmbed });
    const r2 = await indexLectureIntoVault({ vaultDbPath: vaultPath, meta, durationSec: 3764, card, cardMarkdown: md, cardModel: "gemini-4-neon", embedFn: fakeEmbed });
    assert.equal(r1.postPk, r2.postPk);
    assert.equal(r2.cardsIndexed, 1);

    const store = openVault(vaultPath, { readOnly: true });
    try {
      const src = store.getSourceBySlug("shad_lectures");
      assert.equal(src.sync_mode, "disabled");
      const qVec = await fakeEmbed();
      const hits = store.hybridSearch("HNSW проклятие размерности", qVec, { limit: 5 });
      assert.ok(hits.length >= 1);
      const cardHit = hits.find((h) => h.card_id === "shad:9:blk:01");
      assert.ok(cardHit, "expected timecoded SHAD card hit");
      assert.match(cardHit.title, /05:00–15:00/);
      assert.match(cardHit.permalink, /gdrive:Fixture\/SHAD\/.*Graph-based nearest neighbor search\.mp4#t=300$/);
    } finally {
      store.close();
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
