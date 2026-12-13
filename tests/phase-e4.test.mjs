import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openVault, sanitizeFtsQuery, stemFtsToken } from "../src/vault/store.mjs";
import { extractStructuralHeader } from "../scripts/rebuild-fts-headers.mjs";

test("E4: stemFtsToken stems RU/EN inflected words while preserving code/acronyms verbatim", () => {
  const ru1 = stemFtsToken("квантизацией");
  assert.equal(ru1.prefix, true);
  assert.equal(ru1.term, "квантизац");
  const ru2 = stemFtsToken("квантизации");
  assert.equal(ru2.prefix, true);
  assert.equal(ru2.term, "квантизац");
  assert.equal(ru1.term, ru2.term);

  const en1 = stemFtsToken("quantization");
  assert.equal(en1.prefix, true);
  assert.equal(en1.term, "quantiz");
  const en2 = stemFtsToken("transformers");
  assert.equal(en2.prefix, true);
  assert.equal(en2.term, "transform");

  for (const keep of ["CUDA", "FSDP", "vLLM", "FP8", "τ²-bench", "Q4_K_M", "PagedAttention", "Llama-4", "GRPO"]) {
    const res = stemFtsToken(keep);
    assert.equal(res.prefix, false, `must NOT stem ${keep}`);
    assert.equal(res.term, keep);
  }
});

test("E4: sanitizeFtsQuery with stemMorphology=true matches inflected Cyrillic in live SQLite FTS5", () => {
  const qNoStem = sanitizeFtsQuery("квантизацией нейросетей vLLM", { stemMorphology: false });
  assert.equal(qNoStem, "\"квантизацией\" OR \"нейросетей\" OR \"vLLM\"");
  const qStem = sanitizeFtsQuery("квантизацией нейросетей vLLM", { stemMorphology: true });
  assert.equal(qStem, "\"квантизац\"* OR \"нейросет\"* OR \"vLLM\"");

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-e4-"));
  const dbPath = path.join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  try {
    const src = store.upsertSource({ slug: "shad_lectures", title: "SHAD", folder_tag: "SHAD" });
    store.upsertPost({
      source_id: src.source_id,
      msg_id: 1,
      permalink: "https://shad.local/1",
      posted_at: "2026-01-01T00:00:00Z",
      raw_text: "Квантизация нейросетей в продакшне с FP8 и vLLM",
    }, "shad_lectures");

    const miss = store.searchFts("квантизацией", { limit: 5, stemMorphology: false });
    assert.equal(miss.length, 0);

    const hit = store.searchFts("квантизацией", { limit: 5, stemMorphology: true });
    assert.equal(hit.length, 1);
  } finally {
    store.close();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("E4: extractStructuralHeader formats SHAD frontmatter and bracketed headers cleanly", () => {
  const shadText = `---
course: "Распределённые системы"
lecturer: "Fixture Instructor"
date: "2022-12-23"
title: "RAFT"
---
Консенсус в распределённых системах`;
  assert.equal(
    extractStructuralHeader("shad_lectures", "SHAD", shadText),
    "[ШАД | Распределённые системы | RAFT | Fixture Instructor | 2022]",
  );
  const repoText = "[ai_agents_course | week03_tool_use.ipynb | Function Calling]\nContent here";
  assert.equal(
    extractStructuralHeader("shad-open/ai_agents_course", "shad_open_repo", repoText),
    "[ai_agents_course | week03_tool_use.ipynb | Function Calling]",
  );
});
