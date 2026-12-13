import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openIdeaVault } from "../src/vault/idea-store.mjs";

test("isolated idea-vault.sqlite supports CRUD, idempotency, FTS search and markdown export", () => {
  const dir = mkdtempSync(join(tmpdir(), "idea-vault-test-"));
  try {
    const dbPath = join(dir, "idea-vault.sqlite");
    const mdPath = join(dir, "IDEA_VAULT.md");
    const store = openIdeaVault(dbPath);
    try {
      const a = store.addIdea({
        source: "owner_chat",
        project_slug: "second_brain",
        category: "experiment",
        status: "inbox",
        priority: "P1",
        title: "Knowledge-Base Retrieval & Synthesis Eval Benchmark",
        verbatim_text: "Build multi-difficulty real Q&A suites across ML/AI-SDLC/ARO and test agent WITH vs WITHOUT tg-vault for completeness and frontier depth.",
        tags: ["evals", "rag", "knowledge"],
      });
      const dup = store.addIdea({
        project_slug: "second_brain",
        title: "Knowledge-Base Retrieval & Synthesis Eval Benchmark",
        verbatim_text: "duplicate ignored",
      });
      assert.equal(a.idea_id, dup.idea_id);
      const hits = store.searchIdeas("Retrieval OR Synthesis");
      assert.equal(hits.length, 1);
      store.updateIdea(a.idea_id, { status: "active", priority: "P0" });
      store.exportIdeasMarkdown(mdPath);
      const md = readFileSync(mdPath, "utf8");
      assert.match(md, /Knowledge-Base Retrieval & Synthesis Eval Benchmark/);
      assert.equal(store.stats().ideasByStatus.active, 1);
    } finally {
      store.close();
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
