import test from "node:test";
import assert from "node:assert/strict";
import {
  parseChannelListingHtml,
  parseSingleEmbedHtml,
  parseOgFallbackHtml,
  parseDiscussionHtml,
  parseCommentDiscoveryHtml,
} from "../src/telegram-harvester/public-http.mjs";
import { assertAllowedTelegramUrl } from "../src/vault/fence.mjs";

test("parses /s/ channel listing with code blocks, links, and media_hidden detection", () => {
  const html = `
    <div class="tgme_widget_message_wrap">
      <div class="tgme_widget_message" data-post="fixture_feed10/658">
        <div class="tgme_widget_message_text">Use <code>uv run verl</code> and check <a href="https://github.com/volcengine/verl">verl</a><br>line two</div>
        <span class="tgme_widget_message_views">1.2K</span>
        <time datetime="2026-12-01T12:00:00+00:00"></time>
      </div>
    </div>
    <div class="tgme_widget_message_wrap">
      <div class="tgme_widget_message" data-post="fixture_feed10/659">
        <div class="message_media_not_supported_label">Please open Telegram to view this post</div>
      </div>
    </div>
    <a href="/s/fixture_feed10?after=659">Next</a>
  `;
  const parsed = parseChannelListingHtml(html, "fixture_feed10");
  assert.equal(parsed.posts.length, 2);
  assert.equal(parsed.posts[0].msg_id, 658);
  assert.equal(parsed.posts[0].views, 1200);
  assert.equal(parsed.posts[0].truncation_state, "complete");
  assert.deepEqual(parsed.posts[0].code_blocks, ["uv run verl"]);
  assert.equal(parsed.posts[0].links[0].url, "https://github.com/volcengine/verl");
  assert.equal(parsed.posts[1].msg_id, 659);
  assert.equal(parsed.posts[1].truncation_state, "media_hidden");
  assert.equal(parsed.nextAfter, 659);
});

test("parses ?embed=1 single chat message (owner lifehack) and og:description truncation", () => {
  const embedHtml = `
    <div class="tgme_widget_message_author_name" href="https://t.me/fixture_author"><span>Fixture Author</span></div>
    <a class="tgme_widget_message_reply" href="https://t.me/fixture_feed02/87900">Reply</a>
    <div class="tgme_widget_message_text">Pi works via official SDK &amp; clean harnesses.</div>
    <time datetime="2026-11-05T10:00:00+00:00"></time>
  `;
  const msg = parseSingleEmbedHtml(embedHtml, "fixture_feed02", 87987);
  assert.equal(msg.msg_id, 87987);
  assert.equal(msg.reply_to_msg_id, 87900);
  assert.equal(msg.raw_text, "Pi works via official SDK & clean harnesses.");
  assert.equal(msg.truncation_state, "complete");

  const ogHtml = `<meta property="og:description" content="Long Premium caption truncated at 1024 chars…">`;
  const og = parseOgFallbackHtml(ogHtml);
  assert.equal(og.truncation_state, "og_truncated");
  assert.equal(og.ingest_stage, "http_og_fallback");
});

test("reconstructs comment reply tree from ?embed=1&discussion=1 and detects linked discussion slug", () => {
  const discHtml = `
    <script>var x = {"comments_cnt": 2, "top_msg_id": 36996};</script>
    <input name="peer" value="123456">
    <div class="tgme_widget_message_wrap">
      <div class="tgme_widget_message" data-post-id="36998" data-reply-to="36996">
        <a class="tgme_widget_message_author_name" href="https://t.me/fixture_first"><span>Reviewer One</span></a>
        <div class="tgme_widget_message_text">Top comment on verifier design</div>
        <time datetime="2026-12-01T12:10:00+00:00"></time>
      </div>
    </div>
    <div class="tgme_widget_message_wrap">
      <div class="tgme_widget_message" data-post-id="36999" data-reply-to="36998">
        <a class="tgme_widget_message_author_name" href="https://t.me/fixture_second"><span>Reviewer Two</span></a>
        <div class="tgme_widget_message_text">Reply counterexample to Reviewer One</div>
        <time datetime="2026-12-01T12:15:00+00:00"></time>
      </div>
    </div>
  `;
  const disc = parseDiscussionHtml(discHtml, "fixture_feed10", 659);
  assert.equal(disc.enabled, true);
  assert.equal(disc.commentsCount, 2);
  assert.equal(disc.comments.length, 2);
  assert.equal(disc.comments[0].thread_depth, 0);
  assert.equal(disc.comments[1].parent_comment_msg_id, 36998);
  assert.equal(disc.comments[1].thread_depth, 1);

  const disabled = parseDiscussionHtml(`<div>Discussion is not available at the moment.</div>`, "telegram", 250);
  assert.equal(disabled.enabled, false);

  const discovery = parseCommentDiscoveryHtml(`<a href="https://t.me/fixture_feed11/36996" class="tgme_widget_message_reply">Root</a>`);
  assert.deepEqual(discovery, { linked_discussion_slug: "fixture_feed11", mirrored_msg_id: 36996 });
});

test("SSRF guard blocks non-Telegram hosts and credentials", () => {
  assert.equal(assertAllowedTelegramUrl("https://t.me/s/fixture_feed10"), "https://t.me/s/fixture_feed10");
  assert.throws(() => assertAllowedTelegramUrl("http://169.254.169.254/latest/meta-data"), /SSRF_BLOCKED_HOST/);
  assert.throws(() => assertAllowedTelegramUrl("https://evil.example.com/t.me/fixture_foo"), /SSRF_BLOCKED_HOST/);
  assert.throws(() => assertAllowedTelegramUrl("https://user:" + "pass" + "@t.me/s/fixture"), /SSRF_BLOCKED_AUTHORITY/);
});
