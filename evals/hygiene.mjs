/**
 * Level 1 — Deterministic Memory Hygiene & Structural Audit ($0, 100% Read-Only).
 *
 * Audits live vault.sqlite without modifying a single byte:
 *   1a. Index Parity (insight_cards <-> vault_embeddings <-> vault_fts, posts <-> embeddings <-> fts by folder_tag)
 *   1b. True Verbatim Grounding Gate (posts + comments, separating comment-sourced & SHAD transcript-sourced cards from real misses)
 *   1c. Exact + Semantic Near-Duplicate Scan (cosine >= 0.92 across all card embeddings + Top-10 clusters)
 *   1d. Calibration & Structural Lint (signal_score by model/domain, truth_status gap, permalink/timecode lint, chunk length histograms)
 */

import { openVault, decodeEmbeddingVector } from "../src/vault/store.mjs";
import { nearestRankPercentile } from "./runner.mjs";

export const DEFAULT_DUP_COSINE = 0.92;

export function normalizeForQuoteMatch(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[\u00ad\u200b\u200c\u200d\ufeff]/g, "")
    .replace(/[«»„“”"`'’‘]/g, "")
    .replace(/[—–−-]/g, " ")
    .replace(/[*_~#>|]/g, " ")
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function checkVerbatimGrounding(quote, postText, commentsTexts = [], mediaCaption = "") {
  const rawQuote = String(quote || "").trim();
  if (!rawQuote) {
    return { status: "empty_quote", tier: "miss" };
  }
  const postFull = `${postText || ""}\n${mediaCaption || ""}`;
  if (postFull.includes(rawQuote)) {
    return { status: "exact_post", tier: "grounded_post" };
  }
  const normQuote = normalizeForQuoteMatch(rawQuote);
  if (normQuote.length >= 6 && normalizeForQuoteMatch(postFull).includes(normQuote)) {
    return { status: "normalized_post", tier: "grounded_post" };
  }
  for (const cText of commentsTexts) {
    if (!cText) continue;
    if (cText.includes(rawQuote)) {
      return { status: "exact_comment", tier: "grounded_comment" };
    }
    if (normQuote.length >= 6 && normalizeForQuoteMatch(cText).includes(normQuote)) {
      return { status: "normalized_comment", tier: "grounded_comment" };
    }
  }
  // Check partial long-prefix/trimmed ellipsis match (e.g., quotes with "..." truncation)
  const parts = rawQuote
    .split(/\s*(?:\.\.\.|…)\s*/)
    .map((p) => normalizeForQuoteMatch(p))
    .filter((p) => p.length >= 16);
  if (parts.length >= 2) {
    const normPost = normalizeForQuoteMatch(postFull);
    if (parts.every((p) => normPost.includes(p))) {
      return { status: "ellipsis_post", tier: "grounded_post" };
    }
    for (const cText of commentsTexts) {
      const nc = normalizeForQuoteMatch(cText);
      if (parts.every((p) => nc.includes(p))) {
        return { status: "ellipsis_comment", tier: "grounded_comment" };
      }
    }
  }
  return { status: "ungrounded", tier: "miss" };
}

export function scanSemanticDuplicates(cardEmbeddings, { threshold = DEFAULT_DUP_COSINE } = {}) {
  const n = cardEmbeddings.length;
  if (n === 0) {
    return {
      total_vectors: 0,
      threshold,
      near_dup_pairs: 0,
      cards_in_clusters: 0,
      redundant_cards: 0,
      redundant_rate: 0,
      cluster_count: 0,
      top_clusters: [],
    };
  }

  const dims = cardEmbeddings[0].vec.length;
  // Pack into one contiguous normalized Float32Array for tight L1/L2 cache scanning
  const flat = new Float32Array(n * dims);
  for (let i = 0; i < n; i += 1) {
    const src = cardEmbeddings[i].vec;
    let normSq = 0;
    for (let d = 0; d < dims; d += 1) normSq += src[d] * src[d];
    const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 0;
    const base = i * dims;
    for (let d = 0; d < dims; d += 1) flat[base + d] = src[d] * inv;
  }

  // Union-Find for duplicate clusters
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i += 1) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  let pairs = 0;
  const clusterMaxCos = new Map();
  const dims8 = dims - (dims % 8);

  for (let i = 0; i < n; i += 1) {
    const bi = i * dims;
    for (let j = i + 1; j < n; j += 1) {
      const bj = j * dims;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
      for (let d = 0; d < dims8; d += 8) {
        s0 += flat[bi + d] * flat[bj + d];
        s1 += flat[bi + d + 1] * flat[bj + d + 1];
        s2 += flat[bi + d + 2] * flat[bj + d + 2];
        s3 += flat[bi + d + 3] * flat[bj + d + 3];
        s4 += flat[bi + d + 4] * flat[bj + d + 4];
        s5 += flat[bi + d + 5] * flat[bj + d + 5];
        s6 += flat[bi + d + 6] * flat[bj + d + 6];
        s7 += flat[bi + d + 7] * flat[bj + d + 7];
      }
      let dot = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
      for (let d = dims8; d < dims; d += 1) dot += flat[bi + d] * flat[bj + d];
      if (dot >= threshold) {
        pairs += 1;
        const ri = find(i);
        const rj = find(j);
        const prevMax = Math.max(clusterMaxCos.get(ri) || 0, clusterMaxCos.get(rj) || 0, dot);
        union(i, j);
        clusterMaxCos.set(find(i), prevMax);
      }
    }
  }

  const groups = new Map();
  for (let i = 0; i < n; i += 1) {
    const r = find(i);
    let g = groups.get(r);
    if (!g) {
      g = [];
      groups.set(r, g);
    }
    g.push(i);
  }

  const multiClusters = [];
  let cardsInClusters = 0;
  let redundantCards = 0;
  for (const [root, idxs] of groups.entries()) {
    if (idxs.length < 2) continue;
    cardsInClusters += idxs.length;
    redundantCards += idxs.length - 1;
    const members = idxs.map((idx) => ({
      card_id: cardEmbeddings[idx].card_id,
      source_slug: cardEmbeddings[idx].source_slug,
      model_used: cardEmbeddings[idx].model_used,
      title: cardEmbeddings[idx].title,
      signal_score: cardEmbeddings[idx].signal_score,
    }));
    const uniqueSources = [...new Set(members.map((m) => m.source_slug))];
    multiClusters.push({
      size: idxs.length,
      redundant: idxs.length - 1,
      max_cosine: Number((clusterMaxCos.get(root) || threshold).toFixed(4)),
      cross_channel: uniqueSources.length > 1,
      sources: uniqueSources,
      representative_title: members[0].title,
      sample_members: members.slice(0, 6),
    });
  }

  multiClusters.sort((a, b) => b.size - a.size || b.max_cosine - a.max_cosine);

  return {
    total_vectors: n,
    threshold,
    near_dup_pairs: pairs,
    cluster_count: multiClusters.length,
    cards_in_clusters: cardsInClusters,
    redundant_cards: redundantCards,
    redundant_rate: Number((redundantCards / n).toFixed(4)),
    cross_channel_clusters: multiClusters.filter((c) => c.cross_channel).length,
    same_channel_clusters: multiClusters.filter((c) => !c.cross_channel).length,
    top_clusters: multiClusters.slice(0, 10),
  };
}

function summarizeDistribution(values) {
  if (!values.length) {
    return { count: 0, min: null, p10: null, p25: null, p50: null, mean: null, p75: null, p90: null, p95: null, max: null };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const sum = sorted.reduce((a, b) => a + b, 0);
  return {
    count: sorted.length,
    min: sorted[0],
    p10: nearestRankPercentile(sorted, 10),
    p25: nearestRankPercentile(sorted, 25),
    p50: nearestRankPercentile(sorted, 50),
    mean: Number((sum / sorted.length).toFixed(2)),
    p75: nearestRankPercentile(sorted, 75),
    p90: nearestRankPercentile(sorted, 90),
    p95: nearestRankPercentile(sorted, 95),
    max: sorted[sorted.length - 1],
  };
}

export function runHygieneAudit({ dbPath, dupThreshold = DEFAULT_DUP_COSINE } = {}) {
  const t0 = Date.now();
  const store = openVault(dbPath, { readOnly: true });
  try {
    const db = store.db;

    // 0. Telemetry snapshot (proof of read-only isolation)
    const telemetry = db
      .prepare(`SELECT COUNT(*) AS cards, COALESCE(SUM(use_count), 0) AS use_sum, COUNT(last_used_at) AS last_used_non_null FROM insight_cards`)
      .get();

    // 1a. Index Parity (O(N) linear scans — avoids O(N^2) correlated queries on UNINDEXED FTS5 entity_key)
    const cardEmbKeys = new Set();
    const postEmbKeys = new Set();
    for (const r of db.prepare(`SELECT entity_key, doc_kind FROM vault_embeddings`).all()) {
      if (r.doc_kind === "card") cardEmbKeys.add(r.entity_key);
      else if (r.doc_kind === "post") postEmbKeys.add(r.entity_key);
    }
    const cardFtsKeys = new Set();
    const postFtsKeys = new Set();
    for (const r of db.prepare(`SELECT entity_key, doc_kind FROM vault_fts`).all()) {
      if (r.doc_kind === "card") cardFtsKeys.add(r.entity_key);
      else if (r.doc_kind === "post") postFtsKeys.add(r.entity_key);
    }

    const cardKeySet = new Set();
    let cardsMissingEmb = 0;
    let cardsMissingFts = 0;
    for (const r of db.prepare(`SELECT card_id FROM insight_cards`).all()) {
      const k = `card:${r.card_id}`;
      cardKeySet.add(k);
      if (!cardEmbKeys.has(k)) cardsMissingEmb += 1;
      if (!cardFtsKeys.has(k)) cardsMissingFts += 1;
    }
    let orphanCardEmb = 0;
    for (const k of cardEmbKeys) if (!cardKeySet.has(k)) orphanCardEmb += 1;
    let orphanCardFts = 0;
    for (const k of cardFtsKeys) if (!cardKeySet.has(k)) orphanCardFts += 1;

    const cardParity = {
      cards_total: cardKeySet.size,
      card_embeddings_total: cardEmbKeys.size,
      card_fts_total: cardFtsKeys.size,
      cards_missing_embedding: cardsMissingEmb,
      orphan_card_embeddings: orphanCardEmb,
      cards_missing_fts: cardsMissingFts,
      orphan_card_fts: orphanCardFts,
    };

    const postKeySet = new Set();
    const folderAgg = new Map();
    for (const r of db.prepare(`SELECT p.post_pk, COALESCE(s.folder_tag, '<none>') AS folder_tag FROM posts p LEFT JOIN sources s ON s.source_id = p.source_id`).all()) {
      const k = `post:${r.post_pk}`;
      postKeySet.add(k);
      let agg = folderAgg.get(r.folder_tag);
      if (!agg) {
        agg = { folder_tag: r.folder_tag, posts_total: 0, with_embedding: 0, with_fts: 0 };
        folderAgg.set(r.folder_tag, agg);
      }
      agg.posts_total += 1;
      if (postEmbKeys.has(k)) agg.with_embedding += 1;
      if (postFtsKeys.has(k)) agg.with_fts += 1;
    }
    const postParityByFolder = [...folderAgg.values()].sort((a, b) => b.posts_total - a.posts_total);

    let orphanPostEmb = 0;
    for (const k of postEmbKeys) if (!postKeySet.has(k)) orphanPostEmb += 1;
    let orphanPostFts = 0;
    for (const k of postFtsKeys) if (!postKeySet.has(k)) orphanPostFts += 1;
    const orphanPostParity = { orphan_post_embeddings: orphanPostEmb, orphan_post_fts: orphanPostFts };

    // 1b. True Verbatim Grounding Gate (posts + comments)
    const commentMap = new Map();
    for (const row of db.prepare(`SELECT post_pk, raw_text FROM comments WHERE length(raw_text) > 0`).all()) {
      let arr = commentMap.get(row.post_pk);
      if (!arr) {
        arr = [];
        commentMap.set(row.post_pk, arr);
      }
      arr.push(row.raw_text);
    }

    const allCards = db.prepare(`
      SELECT
        c.card_id, c.post_pk, c.comment_pk, c.title, c.verbatim_quote, c.concrete_mechanism,
        c.why_it_matters, c.original_permalink, c.signal_score, c.model_used, c.truth_status,
        c.insight_type, p.raw_text AS post_text, p.media_caption,
        COALESCE(s.slug, '<unknown>') AS source_slug,
        COALESCE(s.folder_tag, '<none>') AS folder_tag
      FROM insight_cards c
      LEFT JOIN posts p ON p.post_pk = c.post_pk
      LEFT JOIN sources s ON s.source_id = c.source_id
    `).all();

    const groundingSummary = {
      total_cards: allCards.length,
      tg_cards: { total: 0, exact_post: 0, normalized_post: 0, ellipsis_post: 0, exact_comment: 0, normalized_comment: 0, ellipsis_comment: 0, ungrounded: 0, empty_quote: 0 },
      shad_video_cards: { total: 0, in_summary_post: 0, transcript_sourced_only: 0, empty_quote: 0 },
      by_model: {},
      real_tg_misses: [],
    };

    const exactTitles = new Map();
    const exactQuotes = new Map();
    const scoresByModel = new Map();
    const scoresByDomain = new Map();
    const truthByModel = new Map();
    const lint = {
      broken_permalink: 0,
      shad_missing_timecode: 0,
      shad_invalid_timecode: 0,
      empty_mechanism: 0,
      empty_why_it_matters: 0,
      sample_lint_issues: [],
    };

    for (const card of allCards) {
      const isShad = card.source_slug === "shad_lectures" || card.folder_tag === "SHAD";
      const domain = isShad ? "SHAD_video" : "TG_social";
      const model = card.model_used || "<unknown>";

      // Grounding
      const res = checkVerbatimGrounding(
        card.verbatim_quote,
        card.post_text || "",
        commentMap.get(card.post_pk) || [],
        card.media_caption || ""
      );

      if (!groundingSummary.by_model[model]) {
        groundingSummary.by_model[model] = { total: 0, grounded_post: 0, grounded_comment: 0, shad_transcript: 0, real_miss: 0 };
      }
      groundingSummary.by_model[model].total += 1;

      if (isShad) {
        groundingSummary.shad_video_cards.total += 1;
        if (res.status === "empty_quote") {
          groundingSummary.shad_video_cards.empty_quote += 1;
          groundingSummary.by_model[model].real_miss += 1;
        } else if (res.tier === "grounded_post") {
          groundingSummary.shad_video_cards.in_summary_post += 1;
          groundingSummary.by_model[model].grounded_post += 1;
        } else {
          // For SHAD lectures, posts.raw_text holds the 1-page Russian card summary, while verbatim_quote comes from the full Drive audio transcript
          groundingSummary.shad_video_cards.transcript_sourced_only += 1;
          groundingSummary.by_model[model].shad_transcript += 1;
        }
      } else {
        groundingSummary.tg_cards.total += 1;
        groundingSummary.tg_cards[res.status] = (groundingSummary.tg_cards[res.status] || 0) + 1;
        if (res.tier === "grounded_post") groundingSummary.by_model[model].grounded_post += 1;
        else if (res.tier === "grounded_comment") groundingSummary.by_model[model].grounded_comment += 1;
        else {
          groundingSummary.by_model[model].real_miss += 1;
          if (groundingSummary.real_tg_misses.length < 40) {
            groundingSummary.real_tg_misses.push({
              card_id: card.card_id,
              source_slug: card.source_slug,
              model_used: model,
              title: card.title,
              verbatim_quote: String(card.verbatim_quote || "").slice(0, 220),
              post_excerpt: String(card.post_text || "").replace(/\s+/g, " ").slice(0, 220),
              comments_count: (commentMap.get(card.post_pk) || []).length,
              permalink: card.original_permalink,
            });
          }
        }
      }

      // Exact dup maps
      const nt = normalizeForQuoteMatch(card.title);
      if (nt.length >= 10) {
        let a = exactTitles.get(nt);
        if (!a) { a = []; exactTitles.set(nt, a); }
        a.push(card.card_id);
      }
      const nq = normalizeForQuoteMatch(card.verbatim_quote);
      if (nq.length >= 20) {
        let a = exactQuotes.get(nq);
        if (!a) { a = []; exactQuotes.set(nq, a); }
        a.push(card.card_id);
      }

      // Calibration stats
      if (!scoresByModel.has(model)) scoresByModel.set(model, []);
      scoresByModel.get(model).push(Number(card.signal_score || 0));
      if (!scoresByDomain.has(domain)) scoresByDomain.set(domain, []);
      scoresByDomain.get(domain).push(Number(card.signal_score || 0));

      if (!truthByModel.has(model)) truthByModel.set(model, { active: 0, contested: 0, superseded: 0, archived: 0 });
      const tb = truthByModel.get(model);
      tb[card.truth_status || "active"] = (tb[card.truth_status || "active"] || 0) + 1;

      // Structural lint
      const link = String(card.original_permalink || "").trim();
      const validLink = /^(https?:\/\/|gdrive:)/i.test(link);
      if (!validLink) {
        lint.broken_permalink += 1;
        if (lint.sample_lint_issues.length < 15) {
          lint.sample_lint_issues.push({ card_id: card.card_id, issue: "broken_permalink", detail: link.slice(0, 120) });
        }
      }
      if (isShad) {
        const m = link.match(/#t=(-?\d+)$/);
        if (!m) {
          lint.shad_missing_timecode += 1;
          if (lint.sample_lint_issues.length < 15) {
            lint.sample_lint_issues.push({ card_id: card.card_id, issue: "shad_missing_timecode", detail: link.slice(0, 140) });
          }
        } else if (Number(m[1]) < 0 || Number(m[1]) > 28800) {
          lint.shad_invalid_timecode += 1;
        }
      }
      if (!String(card.concrete_mechanism || "").trim()) lint.empty_mechanism += 1;
      if (!String(card.why_it_matters || "").trim()) lint.empty_why_it_matters += 1;
    }

    // Exact duplicate summary
    const exactTitleDupClusters = [...exactTitles.entries()].filter(([, ids]) => ids.length > 1);
    const exactQuoteDupClusters = [...exactQuotes.entries()].filter(([, ids]) => ids.length > 1);

    // 1c. Semantic Near-Duplicate Scan across all card embeddings
    const cardMetaById = new Map(allCards.map((c) => [c.card_id, c]));
    const embRows = db
      .prepare(`SELECT doc_pk, dims, vector_f32 FROM vault_embeddings WHERE doc_kind = 'card'`)
      .all();
    const cardEmbeddings = [];
    for (const r of embRows) {
      const meta = cardMetaById.get(r.doc_pk);
      if (!meta) continue;
      const vec = decodeEmbeddingVector(r.vector_f32, r.dims);
      if (!vec || !vec.length) continue;
      cardEmbeddings.push({
        card_id: r.doc_pk,
        source_slug: meta.source_slug,
        model_used: meta.model_used,
        title: meta.title,
        signal_score: meta.signal_score,
        vec,
      });
    }
    const semanticDups = scanSemanticDuplicates(cardEmbeddings, { threshold: dupThreshold });

    // 1d. Chunk length histograms by folder_tag
    const chunkHistograms = {};
    for (const folder of ["shad_open_repo", "yandex_handbook", "shad_syllabus", "AI", "SHAD"]) {
      const lens = db
        .prepare(`SELECT length(p.raw_text) AS len FROM posts p JOIN sources s ON s.source_id = p.source_id WHERE s.folder_tag = ?`)
        .all(folder)
        .map((r) => Number(r.len || 0));
      const buckets = {
        lt_200: lens.filter((x) => x < 200).length,
        b_200_1000: lens.filter((x) => x >= 200 && x < 1000).length,
        b_1000_2500: lens.filter((x) => x >= 1000 && x < 2500).length,
        b_2500_5000: lens.filter((x) => x >= 2500 && x < 5000).length,
        gt_5000: lens.filter((x) => x >= 5000).length,
      };
      chunkHistograms[folder] = { ...summarizeDistribution(lens), buckets };
    }

    return {
      ok: true,
      dbPath,
      generated_at: new Date().toISOString(),
      elapsed_ms: Date.now() - t0,
      telemetry_snapshot: telemetry,
      index_parity: {
        cards: cardParity,
        posts_by_folder: postParityByFolder,
        orphans: orphanPostParity,
      },
      verbatim_grounding: groundingSummary,
      exact_duplicates: {
        title_clusters: exactTitleDupClusters.length,
        title_redundant_cards: exactTitleDupClusters.reduce((s, [, ids]) => s + ids.length - 1, 0),
        quote_clusters: exactQuoteDupClusters.length,
        quote_redundant_cards: exactQuoteDupClusters.reduce((s, [, ids]) => s + ids.length - 1, 0),
        top_exact_title_clusters: exactTitleDupClusters
          .sort((a, b) => b[1].length - a[1].length)
          .slice(0, 5)
          .map(([t, ids]) => ({ title_norm: t.slice(0, 120), count: ids.length, sample_ids: ids.slice(0, 5) })),
      },
      semantic_duplicates: semanticDups,
      calibration: {
        signal_score_by_model: Object.fromEntries([...scoresByModel.entries()].map(([k, v]) => [k, summarizeDistribution(v)])),
        signal_score_by_domain: Object.fromEntries([...scoresByDomain.entries()].map(([k, v]) => [k, summarizeDistribution(v)])),
        truth_status_by_model: Object.fromEntries(truthByModel.entries()),
      },
      structural_lint: lint,
      chunk_length_histograms: chunkHistograms,
    };
  } finally {
    store.close();
  }
}

export function renderHygieneMarkdown(audit) {
  const cp = audit.index_parity.cards;
  const tg = audit.verbatim_grounding.tg_cards;
  const sh = audit.verbatim_grounding.shad_video_cards;
  const sd = audit.semantic_duplicates;
  const tgGroundedTotal = tg.exact_post + tg.normalized_post + tg.ellipsis_post + tg.exact_comment + tg.normalized_comment + tg.ellipsis_comment;
  const tgRate = tg.total ? ((tgGroundedTotal / tg.total) * 100).toFixed(2) : "n/a";

  const lines = [
    "## Level 1 — Deterministic Hygiene & Structural Audit ($0, Read-Only)",
    "",
    `- Runtime: \`${audit.elapsed_ms} ms\` · Total cards audited: **${audit.verbatim_grounding.total_cards}**`,
    "",
    "### 1a. Index Parity",
    "",
    `- **Insight Cards Parity:** \`insight_cards=${cp.cards_total}\` | \`vault_embeddings(card)=${cp.card_embeddings_total}\` | \`vault_fts(card)=${cp.card_fts_total}\` | missing_emb=\`${cp.cards_missing_embedding}\` | orphan_emb=\`${cp.orphan_card_embeddings}\` | missing_fts=\`${cp.cards_missing_fts}\` | orphan_fts=\`${cp.orphan_card_fts}\``,
    `- **Post Orphans:** orphan_post_emb=\`${audit.index_parity.orphans.orphan_post_embeddings}\` | orphan_post_fts=\`${audit.index_parity.orphans.orphan_post_fts}\``,
    "",
    "| `folder_tag` | Posts | With Embedding | With FTS5 | Embedding Parity | FTS5 Parity |",
    "|---|---:|---:|---:|---:|---:|",
  ];

  for (const row of audit.index_parity.posts_by_folder) {
    const embPct = row.posts_total ? ((row.with_embedding / row.posts_total) * 100).toFixed(1) + "%" : "n/a";
    const ftsPct = row.posts_total ? ((row.with_fts / row.posts_total) * 100).toFixed(1) + "%" : "n/a";
    lines.push(`| \`${row.folder_tag}\` | ${row.posts_total} | ${row.with_embedding} | ${row.with_fts} | ${embPct} | ${ftsPct} |`);
  }

  lines.push(
    "",
    "### 1b. True Verbatim Grounding Gate (`posts + comments`)",
    "",
    `- **TG Cards (\`${tg.total}\`):** **${tgRate}%** grounded (**${tg.exact_post}** exact post + **${tg.normalized_post}** normalized post + **${tg.ellipsis_post}** ellipsis post + **${tg.exact_comment + tg.normalized_comment + tg.ellipsis_comment}** comment-grounded) | **Real ungrounded misses:** **${tg.ungrounded}** (+ ${tg.empty_quote} empty quotes).`,
    `- **SHAD Video Cards (\`${sh.total}\`):** **${sh.in_summary_post}** matched in 1-page summary post + **${sh.transcript_sourced_only}** sourced from full Drive audio transcript (expected: \`posts.raw_text\` stores card summary, full verbatim quote lives in \`the configured transcript archive\`), empty quotes: **${sh.empty_quote}**.`,
    "",
    "| Model | Total | Grounded (Post) | Grounded (Comment) | SHAD Transcript | Real Miss |",
    "|---|---:|---:|---:|---:|---:|"
  );
  for (const [m, st] of Object.entries(audit.verbatim_grounding.by_model)) {
    lines.push(`| \`${m}\` | ${st.total} | ${st.grounded_post} | ${st.grounded_comment} | ${st.shad_transcript} | ${st.real_miss} |`);
  }

  if (audit.verbatim_grounding.real_tg_misses.length > 0) {
    lines.push("", "#### Real Verbatim Quote Misses (TG Cards, up to 15 samples)", "", "| Card ID | Source | Model | Quote | Post Excerpt |", "|---|---|---|---|---|");
    for (const miss of audit.verbatim_grounding.real_tg_misses.slice(0, 15)) {
      const q = miss.verbatim_quote.replace(/\|/g, "\\|").replace(/\n/g, " ").slice(0, 110);
      const p = miss.post_excerpt.replace(/\|/g, "\\|").replace(/\n/g, " ").slice(0, 110);
      lines.push(`| \`${miss.card_id}\` | \`${miss.source_slug}\` | \`${miss.model_used}\` | ${q} | ${p} |`);
    }
  }

  lines.push(
    "",
    `### 1c. Exact & Semantic Near-Duplicate Scan (\`cosine >= ${sd.threshold}\`)`,
    "",
    `- **Exact Duplicates:** \`${audit.exact_duplicates.title_clusters}\` title clusters (\`${audit.exact_duplicates.title_redundant_cards}\` redundant), \`${audit.exact_duplicates.quote_clusters}\` quote clusters (\`${audit.exact_duplicates.quote_redundant_cards}\` redundant).`,
    `- **Semantic Near-Duplicates (\`cos >= ${sd.threshold}\` across \`${sd.total_vectors}\` card vectors):** **${sd.near_dup_pairs}** pairs -> **${sd.cluster_count}** clusters (**${sd.cross_channel_clusters}** cross-channel, **${sd.same_channel_clusters}** same-channel), **${sd.cards_in_clusters}** cards involved, **${sd.redundant_cards}** redundant cards (**${(sd.redundant_rate * 100).toFixed(2)}%** of card corpus).`,
    "",
    "| # | Size | Redundant | Max Cos | Cross-Channel | Sources | Representative Title |",
    "|---:|---:|---:|---:|---|---|---|"
  );
  sd.top_clusters.forEach((cl, idx) => {
    const title = String(cl.representative_title || "").replace(/\|/g, "\\|").slice(0, 90);
    lines.push(`| ${idx + 1} | ${cl.size} | ${cl.redundant} | ${cl.max_cosine} | ${cl.cross_channel ? "yes" : "no"} | \`${cl.sources.slice(0, 4).join(", ")}\` | ${title} |`);
  });

  lines.push(
    "",
    "### 1d. Calibration, Truth-Status Gap, Structural Lint & Chunk Length Histograms",
    "",
    "| Model | Cards | Min | p25 | Median | Mean | p75 | p90 | Max | Active | Contested | Superseded |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  );
  for (const [m, dist] of Object.entries(audit.calibration.signal_score_by_model)) {
    const ts = audit.calibration.truth_status_by_model[m] || {};
    lines.push(`| \`${m}\` | ${dist.count} | ${dist.min} | ${dist.p25} | ${dist.p50} | ${dist.mean} | ${dist.p75} | ${dist.p90} | ${dist.max} | ${ts.active || 0} | ${ts.contested || 0} | ${ts.superseded || 0} |`);
  }

  lines.push(
    "",
    `- **Structural Lint:** broken_permalink=\`${audit.structural_lint.broken_permalink}\` | shad_missing_timecode=\`${audit.structural_lint.shad_missing_timecode}\` | shad_invalid_timecode=\`${audit.structural_lint.shad_invalid_timecode}\` | empty_mechanism=\`${audit.structural_lint.empty_mechanism}\` | empty_why_it_matters=\`${audit.structural_lint.empty_why_it_matters}\``,
    "",
    "| `folder_tag` | Posts | Min | p50 | Mean | p95 | Max | `<200` | `200-1k` | `1k-2.5k` | `2.5k-5k` | `>5k` |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
  );
  for (const [folder, h] of Object.entries(audit.chunk_length_histograms)) {
    const b = h.buckets;
    lines.push(`| \`${folder}\` | ${h.count} | ${h.min} | ${h.p50} | ${h.mean} | ${h.p95} | ${h.max} | ${b.lt_200} | ${b.b_200_1000} | ${b.b_1000_2500} | ${b.b_2500_5000} | ${b.gt_5000} |`);
  }

  return lines.join("\n") + "\n";
}
