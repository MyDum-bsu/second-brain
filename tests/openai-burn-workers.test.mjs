import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import {
  buildPriorityQueue,
  computeSolCostUsd,
  computeTranscribeCostUsd,
  createBudgetGuard,
  openOpenAiShadDb,
} from "../scripts/shad-openai-expansion.mjs";
import {
  createDistillBudgetGuard,
  openDistillStateDb,
  scorePostForDistillation,
} from "../scripts/second-brain-openai-distill.mjs";
import { withVaultWriteLock } from "../scripts/vault-lock.mjs";

test("buildPriorityQueue skips Gemini extract_audio=true lectures and orders Tier 1 then priority Tier 2", () => {
  const manifest = {
    gdrive_dest_root: "gdrive:Fixture/SHAD",
    gdrive_audio_root: "gdrive:Fixture/SHAD-Audio-Tier1",
    items: [
      { target_dir: "NLP", target_name: "2024-10-17 Лекция - A - LLM.mp4", target_rel_path: "NLP/2024-10-17 Лекция - A - LLM.mp4", tier: 1, extract_audio: true },
      { target_dir: "Распределённые системы", target_name: "2024-09-10 Лекция - Липовский - Paxos.mp4", target_rel_path: "Распределённые системы/2024-09-10 Лекция - Липовский - Paxos.mp4", tier: 2, extract_audio: false },
      { target_dir: "Выпуклый анализ и оптимизация", target_name: "2024-09-05 Лекция - Катруца - Convex.mp4", target_rel_path: "Выпуклый анализ и оптимизация/2024-09-05 Лекция - Катруца - Convex.mp4", tier: 2, extract_audio: false },
      { target_dir: "Вычисления на GPU (C++ и CUDA)", target_name: "2024-09-02 Лекция - CUDA.mp4", target_rel_path: "Вычисления на GPU (C++ и CUDA)/2024-09-02 Лекция - CUDA.mp4", tier: 1, extract_audio: false },
      { target_dir: "C++ Часть 1", target_name: "2024-09-13 Лекция - Парошин - Intro.mp4", target_rel_path: "C++ Часть 1/2024-09-13 Лекция - Парошин - Intro.mp4", tier: 1, extract_audio: false },
    ],
  };
  const q = buildPriorityQueue(manifest);
  assert.equal(q.length, 4);
  assert.equal(q[0].course, "Вычисления на GPU (C++ и CUDA)");
  assert.equal(q[1].course, "C++ Часть 1");
  assert.equal(q[2].course, "Выпуклый анализ и оптимизация");
  assert.equal(q[3].course, "Распределённые системы");
});

test("pricing and concurrent reserve budget guards enforce strict $40.00 and $12.00 hard caps", () => {
  const tr = computeTranscribeCostUsd(300, 295);
  assert.equal(Number(tr.costUsd.toFixed(6)), 0.0225); // 5 min * $0.0045
  const sol = computeSolCostUsd({ prompt_tokens: 1_000_000, completion_tokens: 500_000 });
  assert.equal(Number(sol.costUsd.toFixed(2)), 7.0); // $2 + $5

  const tmp = mkdtempSync(path.join(os.tmpdir(), "oai-cap-"));
  try {
    const db1 = openOpenAiShadDb(path.join(tmp, "shad.sqlite"));
    const g1 = createBudgetGuard(db1, 40.0);
    g1.record({ manifestIdx: 1, stage: "test", model: "gpt-transcribe", costUsd: 39.8 });
    assert.equal(g1.tryReserve(0.15), true);
    assert.equal(g1.tryReserve(0.10), false); // 39.8 + 0.15 + 0.10 > 40.00!
    assert.equal(g1.isHalted, true);
    db1.close();

    const db2 = openDistillStateDb(path.join(tmp, "distill.sqlite"));
    const g2 = createDistillBudgetGuard(db2, 12.0);
    g2.record({ postPk: 1, promptTokens: 100, completionTokens: 100, costUsd: 11.95 });
    assert.equal(g2.tryReserve(0.04), true);
    assert.equal(g2.tryReserve(0.04), false); // 11.95 + 0.04 + 0.04 > 12.00!
    db2.close();
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("scorePostForDistillation prioritizes dense ML/LLM engineering posts and rejects spam", () => {
  const good = scorePostForDistillation({
    slug: "fixture_feed18",
    source_kind: "channel",
    posted_at: "2026-10-12T10:00:00Z",
    views: 5000,
    link_count: 2,
    comment_count: 5,
    raw_text: "Разбор FlashAttention и PagedAttention в vLLM с бенчмарками KV-cache и FP8 квантизации на H100. ".repeat(15),
  });
  const spam = scorePostForDistillation({
    slug: "random_chat",
    source_kind: "supergroup",
    posted_at: "2026-10-12T10:00:00Z",
    raw_text: "Скидка 50% по промокоду на наш курс и розыгрыш призов! Подпишись на спонсора! ".repeat(15),
  });
  assert.ok(good > 60, `expected high score, got ${good}`);
  assert.equal(spam, -1);
});

test("withVaultWriteLock serializes concurrent critical sections cleanly", async () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "vlock-"));
  const lockPath = path.join(tmp, "test.lock");
  const order = [];
  try {
    await Promise.all([
      withVaultWriteLock(async () => {
        order.push("start1");
        await new Promise((r) => setTimeout(r, 40));
        order.push("end1");
      }, { lockPath }),
      withVaultWriteLock(async () => {
        order.push("start2");
        await new Promise((r) => setTimeout(r, 20));
        order.push("end2");
      }, { lockPath }),
    ]);
    assert.ok(
      (order[0] === "start1" && order[1] === "end1" && order[2] === "start2" && order[3] === "end2") ||
      (order[0] === "start2" && order[1] === "end2" && order[2] === "start1" && order[3] === "end1"),
      `overlapping critical sections: ${order.join(",")}`
    );
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
