import { assertAllowedTelegramUrl, sanitizeUntrustedText } from "../vault/fence.mjs";

const USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const HTML_ENTITIES = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&#039;": "'",
  "&apos;": "'",
  "&nbsp;": " ",
};

export function decodeHtmlEntities(str) {
  if (!str) return "";
  return String(str)
    .replace(/&(?:amp|lt|gt|quot|#39|#039|apos|nbsp);/g, (m) => HTML_ENTITIES[m] ?? m)
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => {
      const code = Number.parseInt(hex, 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : "";
    })
    .replace(/&#(\d+);/g, (_, dec) => {
      const code = Number.parseInt(dec, 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : "";
    });
}

export function extractTextAndArtifacts(htmlFragment) {
  if (!htmlFragment) return { text: "", codeBlocks: [], links: [] };
  const codeBlocks = [];
  const links = [];

  for (const m of htmlFragment.matchAll(/<(?:pre|code)[^>]*>([\s\S]*?)<\/(?:pre|code)>/gi)) {
    const code = sanitizeUntrustedText(decodeHtmlEntities(m[1].replace(/<br\s*\/?>/gi, "\n").replace(/<[^>]+>/g, "")));
    if (code.length >= 4) codeBlocks.push(code);
  }

  for (const m of htmlFragment.matchAll(/<a\b[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi)) {
    const url = decodeHtmlEntities(m[1]).trim();
    const anchor = sanitizeUntrustedText(decodeHtmlEntities(m[2].replace(/<[^>]+>/g, "")));
    if (/^https?:\/\//i.test(url)) {
      links.push({ url, anchor_text: anchor });
    }
  }

  const withFormatting = htmlFragment
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/p>/gi, "\n")
    .replace(/<pre[^>]*>([\s\S]*?)<\/pre>/gi, (_, inner) => `\n\`\`\`\n${inner}\n\`\`\`\n`)
    .replace(/<code[^>]*>([\s\S]*?)<\/code>/gi, (_, inner) => `\`${inner}\``)
    .replace(/<blockquote[^>]*>([\s\S]*?)<\/blockquote>/gi, (_, inner) => `\n> ${inner}\n`)
    .replace(/<[^>]+>/g, "");

  const text = sanitizeUntrustedText(decodeHtmlEntities(withFormatting)).replace(/\n{3,}/g, "\n\n");
  return { text, codeBlocks, links };
}

function parseViewsCount(raw) {
  if (!raw) return null;
  const s = String(raw).trim().toUpperCase();
  const num = Number.parseFloat(s);
  if (!Number.isFinite(num)) return null;
  if (s.endsWith("K")) return Math.round(num * 1000);
  if (s.endsWith("M")) return Math.round(num * 1_000_000);
  return Math.round(num);
}

function extractBalancedDiv(html, openTagIdx) {
  const startContent = html.indexOf(">", openTagIdx);
  if (startContent === -1) return "";
  let depth = 1;
  let pos = startContent + 1;
  const tagRe = /<(\/?)div\b[^>]*>/gi;
  tagRe.lastIndex = pos;
  let m;
  while ((m = tagRe.exec(html)) !== null) {
    if (m[1] === "/") depth -= 1;
    else depth += 1;
    if (depth === 0) return html.slice(startContent + 1, m.index);
  }
  return html.slice(startContent + 1);
}

function splitMessageWraps(html) {
  const wraps = [];
  const re = /<div\b[^>]*class="[^"]*tgme_widget_message_wrap[^"]*"[^>]*>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    wraps.push(extractBalancedDiv(html, m.index));
  }
  return wraps;
}

function extractFirstDivByClass(fragment, classNeedle) {
  const re = new RegExp(`<div\\b[^>]*class="[^"]*${classNeedle}[^"]*"[^>]*>`, "i");
  const m = re.exec(fragment);
  if (!m) return null;
  return extractBalancedDiv(fragment, m.index);
}

export function parseChannelListingHtml(html, slug) {
  const wraps = splitMessageWraps(html);
  const posts = [];
  for (const wrap of wraps) {
    const postAttr = wrap.match(/data-post="([^"\/]+)\/(\d+)"/i);
    if (!postAttr) continue;
    const postSlug = postAttr[1];
    const msgId = Number(postAttr[2]);
    const textDiv = extractFirstDivByClass(wrap, "tgme_widget_message_text");
    const { text, codeBlocks, links } = extractTextAndArtifacts(textDiv || "");
    const hidden = /message_media_not_supported_label|Please open Telegram to view this post/i.test(wrap);
    const hasMedia = /tgme_widget_message_(?:photo|video|document|voice|roundvideo|audio)/i.test(wrap);
    const timeMatch = wrap.match(/<time\b[^>]*datetime="([^"]+)"/i);
    const viewsMatch = wrap.match(/class="tgme_widget_message_views"[^>]*>([^<]+)</i);
    const fwdMatch = wrap.match(/class="tgme_widget_message_forwarded_from_name"[^>]*>([\s\S]*?)<\/a>/i);
    const authorMatch = wrap.match(/class="tgme_widget_message_owner_name"[^>]*>[\s\S]*?<span[^>]*>([\s\S]*?)<\/span>/i);

    posts.push({
      slug: postSlug || slug,
      msg_id: msgId,
      permalink: `https://t.me/${postSlug || slug}/${msgId}`,
      posted_at: timeMatch ? timeMatch[1] : null,
      author_name: authorMatch ? sanitizeUntrustedText(decodeHtmlEntities(authorMatch[1].replace(/<[^>]+>/g, ""))) : null,
      raw_text: text,
      code_blocks: codeBlocks,
      links,
      has_media: hasMedia,
      truncation_state: hidden && !text ? "media_hidden" : "complete",
      ingest_stage: "http_s",
      views: viewsMatch ? parseViewsCount(viewsMatch[1]) : null,
      forwarded_from: fwdMatch ? sanitizeUntrustedText(decodeHtmlEntities(fwdMatch[1].replace(/<[^>]+>/g, ""))) : null,
    });
  }

  const nextAfter = html.match(/href="\/s\/[^"?]+\?after=(\d+)"/i);
  const prevBefore = html.match(/href="\/s\/[^"?]+\?before=(\d+)"/i);
  return {
    posts,
    nextAfter: nextAfter ? Number(nextAfter[1]) : null,
    prevBefore: prevBefore ? Number(prevBefore[1]) : null,
  };
}

export function parseSingleEmbedHtml(html, slug, msgId) {
  if (/tgme_widget_message_error|err_message/i.test(html)) {
    return null;
  }
  const textDiv = extractFirstDivByClass(html, "tgme_widget_message_text");
  const { text, codeBlocks, links } = extractTextAndArtifacts(textDiv || "");
  const hidden = /message_media_not_supported_label|Please open Telegram to view this post/i.test(html);
  const hasMedia = /tgme_widget_message_(?:photo|video|document|voice|roundvideo|audio)/i.test(html);
  const timeMatch = html.match(/<time\b[^>]*datetime="([^"]+)"/i);
  const authorMatch = html.match(/class="tgme_widget_message_author_name"[^>]*>[\s\S]*?<span[^>]*>([\s\S]*?)<\/span>/i)
    || html.match(/class="tgme_widget_message_owner_name"[^>]*>[\s\S]*?<span[^>]*>([\s\S]*?)<\/span>/i);
  const authorHref = html.match(/class="tgme_widget_message_author_name"[^>]*href="https:\/\/t\.me\/([^"\/?]+)"/i);
  const replyHref = html.match(/class="tgme_widget_message_reply"[^>]*href="https:\/\/t\.me\/[^"\/]+\/(\d+)"/i);
  const viewsMatch = html.match(/class="tgme_widget_message_views"[^>]*>([^<]+)</i);
  const fwdMatch = html.match(/class="tgme_widget_message_forwarded_from_name"[^>]*>([\s\S]*?)<\/a>/i);

  return {
    slug,
    msg_id: Number(msgId),
    permalink: `https://t.me/${slug}/${msgId}`,
    posted_at: timeMatch ? timeMatch[1] : null,
    author_name: authorMatch ? sanitizeUntrustedText(decodeHtmlEntities(authorMatch[1].replace(/<[^>]+>/g, ""))) : null,
    author_handle: authorHref ? `@${authorHref[1]}` : null,
    raw_text: text,
    code_blocks: codeBlocks,
    links,
    has_media: hasMedia,
    truncation_state: hidden && !text ? "media_hidden" : "complete",
    ingest_stage: "http_embed",
    views: viewsMatch ? parseViewsCount(viewsMatch[1]) : null,
    reply_to_msg_id: replyHref ? Number(replyHref[1]) : null,
    forwarded_from: fwdMatch ? sanitizeUntrustedText(decodeHtmlEntities(fwdMatch[1].replace(/<[^>]+>/g, ""))) : null,
  };
}

export function parseOgFallbackHtml(html) {
  const ogDesc = html.match(/<meta\s+property="og:description"\s+content="([\s\S]*?)"\s*\/?>/i)
    || html.match(/<meta\s+name="twitter:description"\s+content="([\s\S]*?)"\s*\/?>/i);
  if (!ogDesc) return null;
  const decoded = sanitizeUntrustedText(decodeHtmlEntities(ogDesc[1]));
  if (!decoded) return null;
  const looksTruncated = decoded.endsWith("...") || decoded.endsWith("…") || decoded.length >= 980;
  return {
    raw_text: decoded,
    truncation_state: looksTruncated ? "og_truncated" : "complete",
    ingest_stage: "http_og_fallback",
  };
}

export function parseDiscussionHtml(html, slug, postMsgId) {
  if (/Discussion is not available at the moment/i.test(html)) {
    return { enabled: false, commentsCount: null, peerId: null, topMsgId: null, comments: [] };
  }
  const cntMatch = html.match(/"comments_cnt"\s*:\s*(\d+)/);
  const peerMatch = html.match(/name="peer"\s+value="([^"]+)"/i) || html.match(/data-peer="([^"]+)"/i);
  const topMatch = html.match(/name="top_msg_id"\s+value="(\d+)"/i) || html.match(/"top_msg_id"\s*:\s*(\d+)/);
  const commentsCount = cntMatch ? Number(cntMatch[1]) : null;
  const peerId = peerMatch ? peerMatch[1] : null;
  const topMsgId = topMatch ? Number(topMatch[1]) : null;

  const wraps = splitMessageWraps(html);
  const rawComments = [];
  for (const wrap of wraps) {
    const idMatch = wrap.match(/data-post-id="(\d+)"/i) || wrap.match(/id="comment-(\d+)"/i) || wrap.match(/\?comment=(\d+)/i);
    if (!idMatch) continue;
    const commentMsgId = Number(idMatch[1]);
    const textDiv = extractFirstDivByClass(wrap, "tgme_widget_message_text");
    const { text, links } = extractTextAndArtifacts(textDiv || "");
    const replyToMatch = wrap.match(/data-reply-to="(\d+)"/i);
    const replyTextDiv = extractFirstDivByClass(wrap, "tgme_widget_message_metatext")
      || extractFirstDivByClass(wrap, "tgme_widget_message_reply");
    const replySnippet = replyTextDiv
      ? sanitizeUntrustedText(decodeHtmlEntities(replyTextDiv.replace(/<[^>]+>/g, " "))).slice(0, 220)
      : null;
    const authorNameMatch = wrap.match(/class="tgme_widget_message_author_name"[^>]*>[\s\S]*?<span[^>]*>([\s\S]*?)<\/span>/i);
    const authorHrefMatch = wrap.match(/class="tgme_widget_message_author_name"[^>]*href="https:\/\/t\.me\/([^"\/?]+)"/i);
    const timeMatch = wrap.match(/<time\b[^>]*datetime="([^"]+)"/i);
    const edited = /class="tgme_widget_message_edited"/i.test(wrap);

    rawComments.push({
      comment_msg_id: commentMsgId,
      discussion_peer_id: peerId,
      parent_comment_msg_id: replyToMatch ? Number(replyToMatch[1]) : null,
      permalink: `https://t.me/${slug}/${postMsgId}?comment=${commentMsgId}`,
      posted_at: timeMatch ? timeMatch[1] : null,
      edited_at: edited && timeMatch ? timeMatch[1] : null,
      author_name: authorNameMatch ? sanitizeUntrustedText(decodeHtmlEntities(authorNameMatch[1].replace(/<[^>]+>/g, ""))) : null,
      author_handle: authorHrefMatch ? `@${authorHrefMatch[1]}` : null,
      raw_text: text,
      reply_quote_snippet: replySnippet,
      links,
      ingest_stage: "http_discussion",
    });
  }

  // Reconstruct tree depths cleanly (avoiding cycles)
  const byId = new Map(rawComments.map((c) => [c.comment_msg_id, c]));
  for (const c of rawComments) {
    let depth = 0;
    let cur = c.parent_comment_msg_id;
    const seen = new Set([c.comment_msg_id]);
    while (cur && cur !== topMsgId && byId.has(cur) && !seen.has(cur) && depth < 12) {
      seen.add(cur);
      depth += 1;
      cur = byId.get(cur).parent_comment_msg_id;
    }
    c.thread_depth = depth;
  }

  return { enabled: true, commentsCount, peerId, topMsgId, comments: rawComments };
}

export function parseCommentDiscoveryHtml(html) {
  const m = html.match(/href="https:\/\/t\.me\/([A-Za-z0-9_]{3,})\/(\d+)"[^>]*class="[^"]*tgme_widget_message_reply/i)
    || html.match(/data-post="([A-Za-z0-9_]{3,})\/(\d+)"/i);
  if (!m) return null;
  return { linked_discussion_slug: m[1], mirrored_msg_id: Number(m[2]) };
}

export function createPoliteFetcher({ minDelayMs = 1500, fetchImpl = fetch } = {}) {
  let lastFetchAt = 0;
  return async function politeGet(rawUrl) {
    const url = assertAllowedTelegramUrl(rawUrl);
    const now = Date.now();
    const wait = minDelayMs - (now - lastFetchAt);
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    lastFetchAt = Date.now();

    const res = await fetchImpl(url, {
      method: "GET",
      redirect: "manual",
      headers: {
        "User-Agent": USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9,ru;q=0.8",
      },
      signal: AbortSignal.timeout(15000),
    });
    if (res.status >= 300 && res.status < 400) {
      return { status: res.status, redirectLocation: res.headers.get("location"), html: "" };
    }
    if (!res.ok) {
      throw new Error(`TELEGRAM_HTTP_${res.status}: ${url}`);
    }
    return { status: res.status, redirectLocation: null, html: await res.text() };
  };
}

export async function syncPublicChannel(store, source, { limit = 20, withDiscussions = true, minDelayMs = 1500, fetchImpl = fetch } = {}) {
  const get = createPoliteFetcher({ minDelayMs, fetchImpl });
  const slug = source.slug;
  const watermark = store.getCursor(source.source_id, "forward_s");
  const startUrl = watermark > 0 ? `https://t.me/s/${slug}?after=${watermark}` : `https://t.me/s/${slug}`;
  const res = await get(startUrl);
  if (res.status >= 300) {
    return { slug, skipped: true, reason: `redirect_${res.status}`, postsIngested: 0, commentsIngested: 0 };
  }

  const parsed = parseChannelListingHtml(res.html, slug);
  const selected = parsed.posts.slice(-Math.max(1, limit));
  let postsIngested = 0;
  let commentsIngested = 0;
  let maxMsgId = watermark;

  for (const p of selected) {
    let postData = { ...p, source_id: source.source_id };
    if (postData.truncation_state === "media_hidden") {
      try {
        const ogRes = await get(`https://t.me/${slug}/${p.msg_id}`);
        if (ogRes.status === 200) {
          const og = parseOgFallbackHtml(ogRes.html);
          if (og) {
            postData.raw_text = og.raw_text;
            postData.truncation_state = og.truncation_state;
            postData.ingest_stage = og.ingest_stage;
          }
        }
      } catch {
        // keep media_hidden marker for Stage 2 MTProto backfill
      }
    }

    const savedPost = store.upsertPost(postData, slug);
    postsIngested += 1;
    if (p.msg_id > maxMsgId) maxMsgId = p.msg_id;

    if (withDiscussions) {
      try {
        const discRes = await get(`https://t.me/${slug}/${p.msg_id}?embed=1&discussion=1&comments_limit=100`);
        if (discRes.status === 200) {
          const disc = parseDiscussionHtml(discRes.html, slug, p.msg_id);
          if (disc.enabled && disc.commentsCount != null) {
            store.upsertPost({ ...postData, comments_count_reported: disc.commentsCount }, slug);
          }
          for (const c of disc.comments) {
            store.upsertComment({ ...c, post_pk: savedPost.post_pk, source_id: source.source_id }, slug);
            commentsIngested += 1;
          }
          if (disc.comments.length > 0 && !source.linked_discussion_slug) {
            try {
              const probe = await get(`https://t.me/${slug}/${p.msg_id}?comment=${disc.comments[0].comment_msg_id}&embed=1`);
              if (probe.status === 200) {
                const found = parseCommentDiscoveryHtml(probe.html);
                if (found && found.linked_discussion_slug && found.linked_discussion_slug !== slug) {
                  source.linked_discussion_slug = found.linked_discussion_slug;
                  store.upsertSource({ ...source, linked_discussion_slug: found.linked_discussion_slug });
                }
              }
            } catch {
              // optional discovery
            }
          }
        }
      } catch {
        // keep post ingested even if discussion fetch fails transiently
      }
    }
  }

  if (maxMsgId > watermark) store.setCursor(source.source_id, "forward_s", maxMsgId);
  store.touchSourceSync(source.source_id);
  return { slug, skipped: false, postsIngested, commentsIngested, maxMsgId };
}

export async function fetchSinglePublicMessage(store, slug, msgId, { fetchImpl = fetch, minDelayMs = 1000 } = {}) {
  const get = createPoliteFetcher({ minDelayMs, fetchImpl });
  const src = store.getSourceBySlug(slug) || store.upsertSource({ slug, source_kind: "supergroup", sync_mode: "http_embed_cursor" });
  const res = await get(`https://t.me/${slug}/${msgId}?embed=1`);
  if (res.status !== 200) return null;
  const parsed = parseSingleEmbedHtml(res.html, slug, msgId);
  if (!parsed) return null;
  if (parsed.truncation_state === "media_hidden") {
    const ogRes = await get(`https://t.me/${slug}/${msgId}`);
    if (ogRes.status === 200) {
      const og = parseOgFallbackHtml(ogRes.html);
      if (og) {
        parsed.raw_text = og.raw_text;
        parsed.truncation_state = og.truncation_state;
        parsed.ingest_stage = og.ingest_stage;
      }
    }
  }
  return store.upsertPost({ ...parsed, source_id: src.source_id }, slug);
}
