import test from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, statSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openVault } from "../src/vault/store.mjs";

test("vault store persists verbatim posts, comment trees, FTS5 + vector RRF hybrid search, and Idea Vault", () => {
  const dir = mkdtempSync(join(tmpdir(), "pi-vault-"));
  const dbPath = join(dir, "vault.sqlite");
  const mdPath = join(dir, "IDEA_VAULT.md");
  const store = openVault(dbPath);
  try {
    const mode = statSync(dbPath).mode & 0o777;
    assert.equal(mode, 0o600);

    const src = store.upsertSource({ slug: "fixture_feed10", source_kind: "channel", sync_mode: "http_s", tags: ["agents"] });
    const post = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: 659,
        permalink: "https://t.me/fixture_feed10/659",
        posted_at: "2026-12-01T10:00:00Z",
        raw_text: "Выделяю текст в ответе агента и сразу печатаю комментарий с Hex диктовкой https://github.com/example/plugin",
        links: [{ url: "https://github.com/example/plugin", anchor_text: "plugin" }],
        truncation_state: "complete",
        ingest_stage: "http_s",
      },
      "fixture_feed10"
    );
    assert.equal(post.trust_level, "DATA_ONLY");

    const c1 = store.upsertComment(
      {
        post_pk: post.post_pk,
        source_id: src.source_id,
        comment_msg_id: 36998,
        parent_comment_msg_id: null,
        thread_depth: 0,
        permalink: "https://t.me/fixture_feed10/659?comment=36998",
        author_handle: "@fixture_reviewer",
        raw_text: "А в качестве плагинов не хочется доработки опубликовать?",
      },
      "fixture_feed10"
    );
    assert.equal(c1.trust_level, "DATA_ONLY");

    // Embedding + hybrid search
    store.upsertEmbedding({
      entity_key: `post:${post.post_pk}`,
      doc_kind: "post",
      doc_pk: post.post_pk,
      model: "gemini-embedding-2",
      values: [1, 0, 0, 0],
      content_sha256: post.content_sha256,
    });

    const fts = store.searchFts("диктовкой плагинов");
    assert.ok(fts.length >= 2);

    const hybrid = store.hybridSearch("Hex диктовкой", [0.99, 0.01, 0, 0], { limit: 5 });
    assert.equal(hybrid[0].entity_key, `post:${post.post_pk}`);
    assert.equal(hybrid[0].permalink, "https://t.me/fixture_feed10/659");

    const thread = store.getThread("fixture_feed10", 659);
    assert.equal(thread.comments.length, 1);
    assert.equal(thread.links[0].link_kind, "github_repo");

    // Idea Vault CRUD + Markdown export
    const idea = store.addIdea({
      title: "ML System Design weekly drill",
      verbatim_text: "Practice PDD, KV-cache, FSDP distributed training architecture every week.",
      project_slug: "engineering",
      category: "skill_gap",
      priority: "P0",
      status: "active",
    });
    assert.equal(idea.priority, "P0");
    store.updateIdea(idea.idea_id, { notes: "Upgrade after AI folder research" });
    store.exportIdeasMarkdown(mdPath);
    const md = readFileSync(mdPath, "utf8");
    assert.match(md, /ML System Design weekly drill/);
    assert.match(md, /Upgrade after AI folder research/);
  } finally {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
