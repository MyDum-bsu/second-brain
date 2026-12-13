import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { openVault } from "../src/vault/store.mjs";
import {
  EMBED_DIMS,
  EMBED_MODEL,
  HANDBOOK_SLUGS,
  REPO_CATALOG,
  createCatalog,
  batchEmbedTexts,
  createBudgetTracker,
  deterministicMsgId,
  estimateEmbedCostUsd,
  estimateTokens,
  ingestJsonlIntoVault,
  openStateDb,
} from "../scripts/shad-open-harvest.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXTRACTOR_PY = path.resolve(__dirname, "../scripts/shad_open_extract.py");

test("the default SHAD catalog uses public organizations and accepts a complete 27-course fixture", () => {
  assert.ok(REPO_CATALOG.every(row => ["yandexdataschool", "girafe-ai"].includes(row.org)));
  assert.equal(HANDBOOK_SLUGS.length, 6);
  assert.equal(REPO_CATALOG[0].repo, "ai_agents_course");
  assert.equal(REPO_CATALOG[0].exportDigest, true);
  const urls = [REPO_CATALOG[0].url, "https://github.com/fixture/efficient-dl-systems",
    ...Array.from({ length: 25 }, (_, i) => "https://gitlab.com/fixture/course-" + i)];
  const fixture = createCatalog(urls);
  assert.equal(fixture.length, 27);
  assert.equal(fixture[0].repo, "ai_agents_course");
  assert.equal(fixture[0].exportDigest, true);
  assert.equal(fixture[1].repo, "efficient-dl-systems");
  assert.equal(new Set(fixture.map(r => r.url)).size, 27);
  for (const bad of [[], [urls[0], urls[0]], ["file:///fixture"], ["https://github.com/../a"],
    ["https://github.com/ok/a?key=x"], ["https://github.com/fixture/.git"], ["--config"]]) {
    assert.throws(() => createCatalog(bad), /INVALID_CATALOG/);
  }
});

test("shad_open_extract.py parses ipynb (no outputs/base64), pptx+notes, html+yfm-latex, and skips noise", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "shad-open-test-"));
  try {
    const repo = path.join(tmp, "repo");
    mkdirSync(path.join(repo, "week1"), { recursive: true });
    mkdirSync(path.join(repo, "node_modules/pkg"), { recursive: true });

    // 1. Noise files that MUST be ignored
    writeFileSync(path.join(repo, "package-lock.json"), '{"lockfileVersion":3}');
    writeFileSync(path.join(repo, "LICENSE"), "MIT License full text ".repeat(50));
    writeFileSync(path.join(repo, "node_modules/pkg/README.md"), "# Should be skipped\n" + "noise ".repeat(50));

    // 2. Notebook with base64 output that MUST be stripped
    const nb = {
      metadata: { kernelspec: { language: "python" } },
      cells: [
        {
          cell_type: "markdown",
          source: ["# Week 1: Tool Use & tau2-bench\n", "Evaluating autonomous agent memory and safety.\n", "![plot](data:image/png;base64," + "A".repeat(200) + ")"],
        },
        {
          cell_type: "code",
          source: ["def run_eval(agent, task):\n", "    return agent.solve(task)\n"],
          outputs: [
            { output_type: "display_data", data: { "image/png": "B".repeat(5000), "text/plain": ["SECRET_TRACEBACK_NOISE"] } },
          ],
        },
      ],
    };
    writeFileSync(path.join(repo, "week1/seminar.ipynb"), JSON.stringify(nb));

    // 3. Reveal/Diplodoc HTML with yfm-latex
    const html = `
      <html><body><div class="slides">
        <section>
          <h1>Gradient Boosting &amp; Calibration</h1>
          <p>Loss objective: <span class="yfm-latex" data-content="%5Csum_%7Bi%3D1%7D%5En%20L(y_i%2C%20F(x_i))" data-options="%7B%22displayMode%22%3Atrue%7D"></span> with CatBoost oblivious trees and bias-variance trade-off across deep ensembles.</p>
          <script>var secret_js_noise = 12345;</script>
        </section>
      </div></body></html>
    `;
    writeFileSync(path.join(repo, "week1/slides.html"), html);

    // 4. Synthetic valid PPTX with slide + notes via python stdlib zipfile
    execFileSync("python3", [
      "-c",
      `
import zipfile, sys
p = sys.argv[1]
with zipfile.ZipFile(p, "w") as z:
    z.writestr("ppt/slides/slide1.xml", '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Roofline Model and FSDP Sharding</a:t></a:r></a:p><a:p><a:r><a:t>Arithmetic intensity determines compute vs memory bandwidth bound execution on H100 GPUs.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>')
    z.writestr("ppt/notesSlides/notesSlide1.xml", '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Speaker note: compare ZeRO-3 all-gather overlap with communication latency.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>')
`,
      path.join(repo, "week1/lecture.pptx"),
    ]);

    const outJsonl = path.join(tmp, "chunks.jsonl");
    const digestDir = path.join(tmp, "digest");
    const out = execFileSync(
      "python3",
      [
        EXTRACTOR_PY,
        "parse-repo",
        "--repo-dir", repo,
        "--org", "yandexdataschool",
        "--repo", "ai_agents_course",
        "--source-slug", "shad-open/ai_agents_course",
        "--base-url", "https://github.com/yandexdataschool/ai_agents_course",
        "--branch", "main",
        "--gdrive-prefix", "gdrive:Fixture/SHAD-Open-Materials/repos/yandexdataschool__ai_agents_course",
        "--out-jsonl", outJsonl,
        "--export-digest-dir", digestDir,
      ],
      { encoding: "utf8" }
    );
    const stats = JSON.parse(out.trim());
    assert.equal(stats.ok, true);
    assert.equal(stats.files_parsed, 3);
    assert.ok(stats.chunks_emitted >= 3);

    const chunks = readFileSync(outJsonl, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    const joined = chunks.map((c) => c.body).join("\n");
    assert.match(joined, /tau2-bench/);
    assert.match(joined, /def run_eval/);
    assert.doesNotMatch(joined, /SECRET_TRACEBACK_NOISE/);
    assert.doesNotMatch(joined, /AAAAAAA/);
    assert.doesNotMatch(joined, /secret_js_noise/);
    assert.match(joined, /\\sum_\{i=1\}\^n L\(y_i, F\(x_i\)\)/);
    assert.match(joined, /Roofline Model and FSDP Sharding/);
    assert.match(joined, /ZeRO-3 all-gather overlap/);
    assert.ok(existsSync(path.join(digestDir, "README.md")));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("ingestJsonlIntoVault respects vault schema, FTS5, embeddings, and strict budget circuit breaker", async () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "shad-open-vault-"));
  try {
    const vaultDb = path.join(tmp, "vault.sqlite");
    const stateDbPath = path.join(tmp, "state.sqlite");
    const lockPath = path.join(tmp, "vault.lock");
    const jsonlPath = path.join(tmp, "chunks.jsonl");

    const sampleChunks = Array.from({ length: 4 }, (_, i) => ({
      doc_kind: "shad_open_repo",
      source_slug: "shad-open/ai_agents_course",
      source_title: "SHAD Open Repo: yandexdataschool/ai_agents_course",
      folder_tag: "shad_open_repo",
      rel_path: `week${i + 1}/notes.md`,
      chunk_idx: 0,
      title: `Week ${i + 1} Agent Evaluation`,
      permalink: `https://github.com/yandexdataschool/ai_agents_course/blob/main/week${i + 1}/notes.md`,
      gdrive_path: `gdrive:Fixture/SHAD-Open-Materials/repos/yandexdataschool__ai_agents_course/week${i + 1}/notes.md`,
      body: `Chunk ${i + 1} discussing tau2-bench tool use safety memory `.repeat(100),
      content_sha256: `sha_${i}`,
    }));
    writeFileSync(jsonlPath, sampleChunks.map((c) => JSON.stringify(c)).join("\n") + "\n");

    const stateDb = openStateDb(stateDbPath);
    // Tiny budget that allows only ~2 chunks (each chunk ~5500 chars => ~1834 tokens => $0.000275)
    const twoChunkCost = estimateEmbedCostUsd(estimateTokens(sampleChunks[0].body) * 2.5);
    const budget = createBudgetTracker(stateDb, twoChunkCost);
    const fakeVec = Array.from({ length: EMBED_DIMS }, (_, idx) => (idx === 0 ? 1 : 0));
    let embedCalls = 0;

    const res = await ingestJsonlIntoVault({
      jsonlPath,
      itemKey: "repo:test",
      vaultDbPath: vaultDb,
      budget,
      apiKey: "mock",
      lockPath,
      embedFn: async ({ texts, model }) => {
        assert.equal(model, EMBED_MODEL);
        embedCalls += 1;
        return texts.map(() => fakeVec);
      },
    });

    assert.equal(res.chunksIndexed, 4);
    assert.ok(res.vectorsAdded > 0 && res.vectorsAdded < 4, `expected partial vectors under tight cap, got ${res.vectorsAdded}`);
    assert.ok(budget.spent <= budget.cap + 1e-9);
    assert.equal(budget.halted, true);
    assert.equal(embedCalls, 1);

    const store = openVault(vaultDb);
    try {
      const ftsHits = store.db.prepare(`SELECT entity_key, source_slug FROM vault_fts WHERE vault_fts MATCH 'tau2'`).all();
      assert.equal(ftsHits.length, 4);
      const embRows = store.db.prepare(`SELECT doc_kind, model, dims FROM vault_embeddings`).all();
      assert.equal(embRows.length, res.vectorsAdded);
      assert.equal(embRows[0].doc_kind, "post");
      assert.equal(embRows[0].model, EMBED_MODEL);
      assert.equal(embRows[0].dims, EMBED_DIMS);
    } finally {
      store.close();
      stateDb.close();
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("batchEmbedTexts hard-rejects forbidden non-gemini-embedding-2 models", async () => {
  await assert.rejects(
    () => batchEmbedTexts({ texts: ["hello"], apiKey: "x", model: "text-embedding-004" }),
    /FORBIDDEN_EMBED_MODEL/
  );
  assert.ok(deterministicMsgId("a") !== deterministicMsgId("b"));
});
