import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openVault } from "../src/vault/store.mjs";
import { extractSpecificCompoundEntities, runHybridQuery } from "../src/intelligence/extractor.mjs";
import { isBoilerplateNotebookChunk } from "../scripts/mark-boilerplate-posts.mjs";

test("Phase E3: isBoilerplateNotebookChunk flags Colab/pip/matplotlib setup chunks and preserves technical prose", () => {
  const boiler = [
    "[shad_open_repo | shad-open/ai_agents_course | week01.ipynb — Setup]",
    "!pip install langchain openai",
    "from google.colab import userdata",
    "import matplotlib.pyplot as plt",
    "plt.figure(figsize=(8,4))",
    "plt.plot(x, y)",
  ].join("\n");
  assert.equal(isBoilerplateNotebookChunk(boiler, "shad_open_repo"), true);

  const realChunk = [
    "[shad_open_repo | shad-open/ai_agents_course | week04_eval.ipynb — Evaluation]",
    "В этом семинаре мы измеряем reliability и pass@k агентов с лимитом max_tool_calls.",
    "Оценка LLM-as-a-Judge требует калибровки TPR и TNR на ручной разметке эксперта,",
    "иначе смещение судьи маскирует деградацию при длинных цепочках вызовов инструментов.",
    "Дополнительно проверяется устойчивость к prompt injection и детерминированный парсинг JSON.",
  ].join("\n");
  assert.equal(isBoilerplateNotebookChunk(realChunk, "shad_open_repo"), false);
});

test("Phase E3: extractSpecificCompoundEntities detects versioned/compound names without matching ordinary hyphenated phrases", () => {
  const hard = extractSpecificCompoundEntities("YandexGPT-9-SuperNova speculative decoding and PyTorch-4.9-Triton-FPGA kernels");
  assert.deepEqual(hard.map((e) => e.raw), ["YandexGPT-9-SuperNova", "PyTorch-4.9-Triton-FPGA"]);

  const normal = extractSpecificCompoundEntities("end-to-end out-of-date real-time evaluation");
  assert.deepEqual(normal, []);
});

test("Phase E3: entityHardNegGate abstains ungrounded fictional model names even at cosine 0.82 while keeping real entities and filtering boilerplate", async () => {
  const dir = mkdtempSync(join(tmpdir(), "pi-e3-"));
  const store = openVault(join(dir, "vault.sqlite"));
  try {
    const srcOpen = store.upsertSource({ slug: "shad-open/ai_agents_course", title: "AI Agents", source_kind: "channel", folder_tag: "shad_open_repo" });
    const srcAi = store.upsertSource({ slug: "fixture_feed36", title: "TG", source_kind: "channel", folder_tag: "AI" });

    const pReal = store.upsertPost({ source_id: srcAi.source_id, msg_id: 1, permalink: "https://t.me/fixture_feed36/1", raw_text: "Qwen4-35B-A3B serving with vLLM MTP flags." }, "fixture_feed36");
    const pBoiler = store.upsertPost({ source_id: srcOpen.source_id, msg_id: 2, permalink: "https://github.com/y/a/blob/main/s.ipynb", raw_text: "!pip install matplotlib\nfrom google.colab import userdata" }, "shad-open/ai_agents_course");
    store.db.prepare("UPDATE posts SET is_boilerplate = 1 WHERE post_pk = ?").run(pBoiler.post_pk);

    store.upsertEmbedding({ entity_key: `post:${pReal.post_pk}`, doc_kind: "post", doc_pk: String(pReal.post_pk), values: [1, 0, 0, 0], content_sha256: "e1" });
    store.upsertEmbedding({ entity_key: `post:${pBoiler.post_pk}`, doc_kind: "post", doc_pk: String(pBoiler.post_pk), values: [1, 0, 0, 0], content_sha256: "e2" });

    // Query vector has cosine 0.82 with both posts (above 0.65, below 0.90!)
    const mockFetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ embedding: { values: [0.82, 0.5723635, 0, 0] } }),
      text: async () => "",
    });

    // 1. Fictional model -> zero co-occurrence in FTS -> abstains cleanly!
    const hardRes = await runHybridQuery(store, "YandexGPT-9-SuperNova speculative decoding tree acceptance", {
      top: 5, mode: "hybrid", excludeBoilerplate: true, entityHardNegGate: true, apiKey: "fx", fetchImpl: mockFetch,
    });
    assert.equal(hardRes.abstained, true);
    assert.equal(hardRes.count, 0);

    // 2. Real in-corpus compound entity -> co-occurs in FTS -> passes and excludes boilerplate post!
    const realRes = await runHybridQuery(store, "Qwen4-35B-A3B serving vLLM", {
      top: 5, mode: "hybrid", excludeBoilerplate: true, entityHardNegGate: true, apiKey: "fx", fetchImpl: mockFetch,
    });
    assert.equal(realRes.abstained, false);
    assert.equal(realRes.count, 1);
    assert.equal(realRes.hits[0].entity_key, `post:${pReal.post_pk}`);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
