import { randomBytes } from "node:crypto";
import { chmodSync, mkdirSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { sanitizeUntrustedText } from "../vault/fence.mjs";
import { defaultVolatilityForInsightType } from "../vault/store.mjs";
import { VALID_INSIGHT_TYPES } from "../intelligence/extractor.mjs";

export function writeFileAtomic(filePath, content, mode = 0o600) {
  const dir = dirname(filePath);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const tmpName = `.${randomBytes(6).toString("hex")}.${process.pid}.tmp`;
  const tmpPath = join(dir, tmpName);
  try {
    writeFileSync(tmpPath, content, { encoding: "utf8", mode });
    try {
      chmodSync(tmpPath, mode);
    } catch {
      // ignore chmod errors on filesystems without posix modes
    }
    renameSync(tmpPath, filePath);
  } catch (err) {
    try {
      unlinkSync(tmpPath);
    } catch {
      // ignore cleanup error
    }
    throw err;
  }
  return filePath;
}

export function sanitizePathSegment(raw, fallback = "item") {
  const cleaned = String(raw || "")
    .replace(/[^A-Za-z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 80);
  if (!cleaned || cleaned === "." || cleaned === "..") return fallback;
  return cleaned;
}

function safeParseArray(raw) {
  if (Array.isArray(raw)) return raw;
  try {
    const parsed = JSON.parse(raw || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function yamlScalar(val) {
  if (val === null || val === undefined) return "null";
  if (typeof val === "number" || typeof val === "boolean") return String(val);
  const s = sanitizeUntrustedText(String(val)).replace(/\n/g, " ");
  return JSON.stringify(s);
}

function yamlList(items) {
  const arr = Array.isArray(items) ? items.filter(Boolean) : [];
  if (arr.length === 0) return "[]";
  return `[${arr.map((x) => yamlScalar(x)).join(", ")}]`;
}

export function buildCardFilename(card) {
  const slug = sanitizePathSegment(card.source_slug || card.slug || "unknown", "unknown");
  const msgPart = card.msg_id != null && Number.isFinite(Number(card.msg_id)) ? String(Number(card.msg_id)) : "0";
  const cardId = sanitizePathSegment(card.card_id || "card", "card");
  return `${slug}-${msgPart}-${cardId}.md`;
}

export function renderCardMarkdown(card) {
  const projects = safeParseArray(card.projects ?? card.projects_json);
  const careerTracks = safeParseArray(card.career_tracks ?? card.career_tracks_json);
  const artifacts = safeParseArray(card.extracted_artifacts ?? card.extracted_artifacts_json);
  const linkedComments = safeParseArray(card.linked_comments_evidence ?? card.linked_comments_json);
  const insightType = VALID_INSIGHT_TYPES.has(card.insight_type) ? card.insight_type : "reference";
  const sourceSlug = card.source_slug || card.slug || "unknown";
  const truthStatus = card.truth_status || "active";
  const volatility = card.volatility || defaultVolatilityForInsightType(insightType);
  const supersededBy = card.superseded_by || null;
  const contestedBy = safeParseArray(card.contested_by);
  const useCount = Number(card.use_count || 0);
  const lastUsedAt = card.last_used_at || null;

  const tags = [
    `type/${insightType}`,
    `status/${sanitizePathSegment(truthStatus, "active")}`,
    `volatility/${sanitizePathSegment(volatility, "slow")}`,
    ...projects.map((p) => `project/${sanitizePathSegment(p, "general")}`),
    ...careerTracks.map((t) => `track/${sanitizePathSegment(t, "general")}`),
  ];

  const title = sanitizeUntrustedText(card.title || card.card_id);
  const quote = sanitizeUntrustedText(card.verbatim_quote || "");
  const mechanism = sanitizeUntrustedText(card.concrete_mechanism || "");
  const why = sanitizeUntrustedText(card.why_it_matters || "");
  const permalink = card.original_permalink || card.permalink || "";
  const postedDate = card.posted_at ? String(card.posted_at).slice(0, 10) : null;

  const lines = [
    "---",
    `card_id: ${yamlScalar(card.card_id)}`,
    `insight_type: ${yamlScalar(insightType)}`,
    `truth_status: ${yamlScalar(truthStatus)}`,
    `volatility: ${yamlScalar(volatility)}`,
    `superseded_by: ${yamlScalar(supersededBy)}`,
    `contested_by: ${JSON.stringify(contestedBy)}`,
    `use_count: ${useCount}`,
    `last_used_at: ${yamlScalar(lastUsedAt)}`,
    `title: ${yamlScalar(title)}`,
    `source_slug: ${yamlScalar(sourceSlug)}`,
    `msg_id: ${card.msg_id != null ? Number(card.msg_id) : "null"}`,
    `posted_at: ${yamlScalar(card.posted_at || null)}`,
    `permalink: ${yamlScalar(permalink)}`,
    `signal_score: ${Number(card.signal_score ?? 50)}`,
    `actionability: ${yamlScalar(card.actionability || "reference")}`,
    `projects: ${yamlList(projects)}`,
    `career_tracks: ${yamlList(careerTracks)}`,
    `model_used: ${yamlScalar(card.model_used || "")}`,
    `extracted_at: ${yamlScalar(card.extracted_at || null)}`,
    `trust_level: "DATA_ONLY"`,
    `tags: ${yamlList(tags)}`,
    "---",
    "",
    `# ${title}`,
    "",
    `- **Type:** \`${insightType}\` · **Signal:** \`${Number(card.signal_score ?? 50)}/100\` · **Actionability:** \`${card.actionability || "reference"}\``,
    `- **Truth Status:** \`${truthStatus}\` · **Volatility:** \`${volatility}\` · **Uses:** \`${useCount}\`${lastUsedAt ? ` (last: ${String(lastUsedAt).slice(0, 10)})` : ""}`,
    `- **Source:** [@${sourceSlug}](${permalink})${postedDate ? ` (${postedDate})` : ""}`,
  ];

  if (projects.length > 0) lines.push(`- **Projects:** ${projects.map((p) => `\`${p}\``).join(", ")}`);
  if (careerTracks.length > 0) lines.push(`- **Career Tracks:** ${careerTracks.map((t) => `\`${t}\``).join(", ")}`);

  if (truthStatus === "contested" && contestedBy.length > 0) {
    lines.push("", "> [!WARNING] Contested Card");
    for (const c of contestedBy) {
      const refId = typeof c === "string" ? c : c?.card_id;
      const reason = typeof c === "object" && c?.reason ? sanitizeUntrustedText(c.reason) : "Contested by verified vault evidence.";
      if (refId) lines.push(`> - **Contested by \`${sanitizeUntrustedText(refId)}\`:** ${reason}`);
    }
  } else if (truthStatus === "superseded" && supersededBy) {
    lines.push("", "> [!WARNING] Superseded Card", `> Superseded by \`${sanitizeUntrustedText(supersededBy)}\`.`);
  } else if (truthStatus === "archived") {
    lines.push("", "> [!NOTE] Archived Card", "> Auto-archived unused fast-volatility card (>90 days old, `use_count=0`).");
  }

  lines.push("", "## Verbatim Quote", "");
  for (const qLine of quote.split("\n")) {
    lines.push(`> ${qLine}`);
  }

  lines.push("", "## Concrete Mechanism", "", mechanism || "_Not provided._");

  if (why) {
    lines.push("", "## Why It Matters", "", why);
  }

  if (artifacts.length > 0) {
    lines.push("", "## Extracted Artifacts", "");
    for (const art of artifacts) {
      if (typeof art === "string") {
        lines.push(`- ${sanitizeUntrustedText(art)}`);
      } else if (art && typeof art === "object") {
        const val = sanitizeUntrustedText(art.value || art.url || "");
        const kind = sanitizeUntrustedText(art.kind || "artifact");
        if (val) lines.push(`- \`${kind}\`: ${val}`);
      }
    }
  }

  if (linkedComments.length > 0) {
    lines.push("", "## Linked Comments Evidence", "");
    for (const cm of linkedComments) {
      if (!cm || typeof cm !== "object") continue;
      const author = sanitizeUntrustedText(cm.author || "commenter");
      const stance = sanitizeUntrustedText(cm.stance || "note");
      const cmLink = sanitizeUntrustedText(cm.permalink || "");
      const cmQuote = sanitizeUntrustedText(cm.quote || "");
      lines.push(`- **${author}** (\`${stance}\`)${cmLink ? ` [link](${cmLink})` : ""}: "${cmQuote}"`);
    }
  }

  lines.push("");
  return lines.join("\n");
}

export function exportCardsTree(store, outDir, { limit = 5000 } = {}) {
  const cards = store.listCards({ limit });
  const byType = new Map();
  const writtenFiles = [];

  for (const card of cards) {
    const safeType = VALID_INSIGHT_TYPES.has(card.insight_type)
      ? card.insight_type
      : sanitizePathSegment(card.insight_type, "other");
    const fileName = buildCardFilename(card);
    const relPath = join("cards", safeType, fileName);
    const absPath = join(outDir, relPath);
    writeFileAtomic(absPath, renderCardMarkdown(card));
    writtenFiles.push(relPath);
    if (!byType.has(safeType)) byType.set(safeType, []);
    byType.get(safeType).push({ card, relPath, fileName });
  }

  // Write clean per-category index files for Obsidian navigation
  const typeIndexes = [];
  for (const [insightType, entries] of [...byType.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    entries.sort((a, b) => (Number(b.card.signal_score || 0) - Number(a.card.signal_score || 0)) || String(b.card.extracted_at || "").localeCompare(String(a.card.extracted_at || "")));
    const lines = [
      `# Insight Cards — ${insightType} (${entries.length})`,
      "",
      `[← Back to MOC](../../MOC.md)`,
      "",
      "| Signal | Truth | Volatility | Title | Source | Date | Actionability |",
      "| ---: | --- | --- | --- | --- | --- | --- |",
    ];
    for (const { card, fileName } of entries) {
      const safeTitle = sanitizeUntrustedText(card.title || card.card_id).replace(/\|/g, "\\|");
      const dt = card.posted_at ? String(card.posted_at).slice(0, 10) : "-";
      const truthStatus = card.truth_status || "active";
      const volatility = card.volatility || defaultVolatilityForInsightType(card.insight_type);
      lines.push(`| ${card.signal_score ?? 50} | \`${truthStatus}\` | \`${volatility}\` | [${safeTitle}](./${fileName}) | [@${card.source_slug}](${card.original_permalink}) | ${dt} | \`${card.actionability || "reference"}\` |`);
    }
    lines.push("");
    const indexRel = join("cards", insightType, "index.md");
    writeFileAtomic(join(outDir, indexRel), lines.join("\n"));
    typeIndexes.push({ insightType, count: entries.length, relPath: indexRel });
  }

  return {
    totalExported: writtenFiles.length,
    byTypeCounts: Object.fromEntries([...byType.entries()].map(([k, v]) => [k, v.length])),
    typeIndexes,
    writtenFiles,
  };
}

export function renderMocMarkdown({
  stats,
  exportedCards,
  radarSummaries = {},
  consensusSummaries = [],
  state = {},
  generatedAt = new Date().toISOString(),
}) {
  const channels = stats.sourcesByKind?.channel ?? 0;
  const supergroups = stats.sourcesByKind?.supergroup ?? 0;
  const cardTypes = exportedCards?.typeIndexes || [];
  const topOppCount = radarSummaries.opportunities?.goCount ?? 0;
  const totalOppCount = radarSummaries.opportunities?.totalCount ?? 0;
  const vacCount = radarSummaries.vacancies?.totalCount ?? 0;
  const repoCount = radarSummaries.repos?.totalCount ?? 0;
  const truthCounts = stats.cardsByTruthStatus || {};
  const activeCards = truthCounts.active ?? (stats.cardsTotal ?? 0);
  const contestedCards = truthCounts.contested ?? 0;
  const supersededCards = truthCounts.superseded ?? 0;
  const archivedCards = truthCounts.archived ?? 0;

  const lines = [
    "# Second Brain Index",
    "",
    `> **Updated:** \`${generatedAt}\` · **Last Telegram Sync:** \`${stats.lastSyncedAt || state.last_sync_utc || "unknown"}\` · **Mode:** Code-Driven Obsidian Export (ADR-0016)`,
    "",
    "## Vault Telemetry",
    "",
    "| Metric | Count |",
    "| --- | ---: |",
    `| Sources (Total) | ${stats.sourcesTotal ?? 0} (${channels} channels, ${supergroups} supergroups) |`,
    `| Posts | ${(stats.postsTotal ?? 0).toLocaleString("en-US")} |`,
    `| Comments | ${(stats.commentsTotal ?? 0).toLocaleString("en-US")} |`,
    `| Extracted Links | ${(stats.linksTotal ?? 0).toLocaleString("en-US")} |`,
    `| Atomic Insight Cards | ${stats.cardsTotal ?? 0} (${activeCards} active, ${contestedCards} contested, ${supersededCards} superseded, ${archivedCards} archived) |`,
    `| Vector Embeddings (\`gemini-embedding-2\`) | ${stats.embeddingsTotal ?? 0} (${stats.embeddingsByKind?.card ?? 0} cards, ${stats.embeddingsByKind?.post ?? 0} posts) |`,
    "",
    "## Live Radars",
    "",
    `- **[Contests & Opportunities Radar](./radars/contests-and-opportunities.md)** — ${topOppCount} \`GO\` / ${totalOppCount} ranked opportunities (Kaggle, Polymath, Hackathons, Grants, Fellowships)`,
    `- **[Vacancies & Skills Radar](./radars/vacancies-and-skills.md)** — ${vacCount} distilled hiring signals & live ML/Agents vacancies`,
    `- **[Top Repos, Papers & Models Radar (60d)](./radars/top-repos-and-tools.md)** — ${repoCount} deduplicated GitHub, arXiv & HuggingFace artifacts`,
    "",
    "## Living Truth Consensus (Weekly Neon Audit)",
    "",
  ];

  const consensusList = Array.isArray(consensusSummaries) ? consensusSummaries : [];
  if (consensusList.length === 0) {
    lines.push("_No consensus revision generated yet. Run pipeline with `--run-consensus` (auto-runs every Sunday UTC)._", "");
  } else {
    lines.push("| Topic Cluster | Audited | Contested | Superseded | Updated | Sheet |", "| --- | ---: | ---: | ---: | --- | --- |");
    for (const c of consensusList) {
      const rel = c.relPath || `consensus/${c.topic}.md`;
      const dt = c.updatedAt ? String(c.updatedAt).slice(0, 10) : "-";
      const fcNote = Number(c.foundationalContestedCount || 0) > 0 ? ` (${c.foundationalContestedCount} foundational)` : "";
      lines.push(`| **${sanitizeUntrustedText(c.title || c.topic)}** | ${c.cardsAudited ?? 0} | ${c.contestedCount ?? 0}${fcNote} | ${c.supersededCount ?? 0} | ${dt} | [Read \`${c.topic}.md\`](./${rel}) |`);
    }
    lines.push("");
  }

  lines.push("## Atomic Insight Cards by Type", "");

  if (cardTypes.length === 0) {
    lines.push("_No insight cards exported yet._", "");
  } else {
    lines.push("| Insight Type | Cards | Index |", "| --- | ---: | --- |");
    for (const idx of cardTypes) {
      lines.push(`| \`${idx.insightType}\` | ${idx.count} | [Browse ${idx.insightType}](./${idx.relPath}) |`);
    }
    lines.push("");
  }

  lines.push(
    "## Quick Query CLI",
    "",
    "```bash",
    'node bin/tg-vault.mjs query "RLVR verifier reward hacking" --top 5 --json',
    'node bin/tg-vault.mjs query "contest hackathon Kaggle AIMO" --top 5 --json',
    "```",
    ""
  );

  return lines.join("\n");
}
