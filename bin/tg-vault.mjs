#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { readFileSync, realpathSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { assertPublic } from "../src/memory/policy.mjs";
import { channelName } from "../src/connectors/common.mjs";
import { openVault, DEFAULT_MIN_SEMANTIC_SCORE } from "../src/vault/store.mjs";
import { openIdeaVault } from "../src/vault/idea-store.mjs";
import { wrapDataOnly } from "../src/vault/fence.mjs";
import { syncPublicChannel, fetchSinglePublicMessage } from "../src/telegram-harvester/public-http.mjs";
import { GEMINI_MODELS, embedText } from "../src/intelligence/gemini4.mjs";
import { extractCardsForPost, embedPendingDocs, queryVault, synthesizeDossier } from "../src/intelligence/extractor.mjs";
import { appendGoldenQuery, buildGoldenQuery } from "../evals/schema.mjs";

const DEFAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_IDEA_DB = legacyPath("idea-vault.sqlite");
const DEFAULT_IDEAS_MD = legacyPath("IDEA_VAULT.md");

function parseArgs(argv) {
  const pos = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const next = argv[i + 1];
      let value;
      if (next !== undefined && !next.startsWith("--")) {
        value = next;
        i += 1;
      } else {
        value = true;
      }
      if (key in flags && (key === "expected-ref" || key === "expected-source")) {
        flags[key] = Array.isArray(flags[key]) ? [...flags[key], value] : [flags[key], value];
      } else {
        flags[key] = value;
      }
    } else {
      pos.push(a);
    }
  }
  return { pos, flags };
}

function flagValues(value) {
  if (Array.isArray(value)) return value.filter((item) => typeof item === "string");
  return typeof value === "string" ? [value] : [];
}

function flagEnabled(value) {
  return value === true || value === "true" || value === "1";
}

function seedStarterSources(store, config) {
  if (!config) return 0;
  if (typeof config !== "string") throw Error("INVALID_CONFIG_PATH");
  const data = JSON.parse(readFileSync(config, "utf8"));
  if (data.version !== 1 || !Array.isArray(data.sources)) throw Error("INVALID_CONFIG");
  const sources = data.sources.map(s => {
    assertPublic(s);
    if (s.source_kind !== "channel" || s.sync_mode !== "http_s") throw Error("PUBLIC_CHANNEL_REQUIRED");
    return { slug: channelName(s.slug), source_kind: "channel", sync_mode: "http_s", tags: s.tags ?? [] };
  });
  for (const source of sources) store.upsertSource(source);
  return sources.length;
}

function singleLine(value) {
  return String(value ?? "").replace(/\s+/g, " ").trim();
}

export function formatQueryText(result) {
  const lines = [
    `Query: "${result.query}" | mode=${result.mode}${result.fallback_reason ? ` (fallback: ${result.fallback_reason})` : ""} | hits=${result.count}`,
    "",
  ];
  for (let i = 0; i < result.hits.length; i++) {
    const h = result.hits[i];
    const meta = [
      h.doc_kind.toUpperCase(),
      h.insight_type ? `[${h.insight_type}]` : null,
      h.doc_kind === "card" && h.volatility ? `[${h.volatility}]` : null,
      h.source_slug ? `@${h.source_slug}` : null,
      h.posted_at ? h.posted_at.slice(0, 10) : null,
      h.cosine != null ? `cos=${h.cosine}` : null,
      h.fts_rank != null ? `fts=#${h.fts_rank}` : null,
    ].filter(Boolean).join(" · ");
    const bannerPrefix = h.doc_kind === "card" && h.truth_banner ? `${h.truth_banner} ` : "";
    lines.push(`${i + 1}. ${bannerPrefix}${h.title || h.entity_key} (${meta})`);
    if (h.permalink) lines.push(`   Link: ${h.permalink}`);
    if (h.doc_kind === "card") {
      if (h.truth_status && h.truth_status !== "active") {
        if (h.truth_status === "contested") {
          const contestedBy = Array.isArray(h.contested_by) ? h.contested_by : [];
          const detail = contestedBy
            .map((entry) => {
              const cardId = singleLine(entry?.card_id || "unknown");
              const reason = singleLine(entry?.reason || "");
              return reason ? `${cardId}: ${reason}` : cardId;
            })
            .filter(Boolean)
            .join("; ") || "unknown";
          lines.push(`   Status: CONTESTED (by ${detail})`);
        } else if (h.truth_status === "superseded") {
          lines.push(`   Status: SUPERSEDED (by ${singleLine(h.superseded_by || "unknown")})`);
        } else if (h.truth_status === "archived") {
          lines.push(`   Status: ARCHIVED`);
        }
      }
      if (h.verbatim_quote) lines.push(`   Quote: "${h.verbatim_quote.slice(0, 220)}"`);
      if (h.concrete_mechanism) lines.push(`   Mechanism: ${h.concrete_mechanism.slice(0, 280)}`);
    } else {
      const preview = String(h.snippet || h.text_preview || "").replace(/\s+/g, " ").slice(0, 280);
      if (preview) lines.push(`   Preview: ${preview}`);
    }
    lines.push("");
  }
  return lines.join("\n").trimEnd();
}

function rerankOptionsFromFlags({ rerank = "none", "rerank-thinking": rerankThinking = "none" }) {
  if (!["none", "low"].includes(rerankThinking)) throw new Error(`INVALID_RERANK_THINKING_LEVEL:${rerankThinking}`);
  return { rerank, rerankThinking };
}

async function main() {
  const { pos, flags } = parseArgs(process.argv.slice(2));
  const cmd = pos[0] || "stats";
  const dbPath = typeof flags.db === "string" ? flags.db : DEFAULT_DB;
  const ideaDbPath = typeof flags["idea-db"] === "string" ? flags["idea-db"] : DEFAULT_IDEA_DB;

  if (cmd === "eval") {
    const sub = pos[1] || "";
    if (sub !== "add") {
      throw new Error('Usage: tg-vault eval add --bucket <bucket> --query "<text>" [--id <id>] [--expected-ref <slug/id>...] [--expected-source <slug>...] [--require-contested] [--expect-abstain] [--notes "<text>"] [--file <path>]');
    }
    const filePath = typeof flags.file === "string"
      ? resolve(flags.file)
      : legacyPath("custom-queries.jsonl");
    const record = buildGoldenQuery({
      id: typeof flags.id === "string" ? flags.id : null,
      bucket: typeof flags.bucket === "string" ? flags.bucket : "",
      query: typeof flags.query === "string" ? flags.query : pos.slice(2).join(" "),
      expectedRefs: flagValues(flags["expected-ref"]),
      expectedSources: flagValues(flags["expected-source"]),
      requireContested: flagEnabled(flags["require-contested"]),
      expectAbstain: flagEnabled(flags["expect-abstain"]),
      notes: typeof flags.notes === "string" ? flags.notes : "",
    });
    appendGoldenQuery(filePath, record);
    console.log(JSON.stringify({ ok: true, file: filePath, appended: record }, null, 2));
    return;
  }

  if (cmd === "idea") {
    const ideaStore = openIdeaVault(ideaDbPath);
    try {
      const sub = pos[1] || "list";
      if (sub === "migrate") {
        const migrated = ideaStore.migrateFromMainVault(dbPath);
        ideaStore.exportIdeasMarkdown(DEFAULT_IDEAS_MD);
        console.log(JSON.stringify({ ok: true, migrated, ...ideaStore.stats(), ideasMd: DEFAULT_IDEAS_MD }, null, 2));
        return;
      }
      if (sub === "add") {
        const title = String(flags.title || pos[2] || "").trim();
        const text = String(flags.text || flags.verbatim || title).trim();
        if (!title) throw new Error("Missing --title");
        const row = ideaStore.addIdea({
          source: String(flags.source || "cli"),
          source_ref: typeof flags["source-ref"] === "string" ? flags["source-ref"] : null,
          project_slug: String(flags.project || "general"),
          category: String(flags.category || "idea"),
          status: String(flags.status || "inbox"),
          priority: String(flags.priority || "P2"),
          title,
          verbatim_text: text,
          tags: typeof flags.tags === "string" ? flags.tags.split(",").map((x) => x.trim()).filter(Boolean) : [],
          links: typeof flags.links === "string" ? flags.links.split(",").map((x) => x.trim()).filter(Boolean) : [],
          notes: String(flags.notes || ""),
        });
        ideaStore.exportIdeasMarkdown(DEFAULT_IDEAS_MD);
        console.log(JSON.stringify({ ok: true, idea: row, ideasMd: DEFAULT_IDEAS_MD }, null, 2));
        return;
      }
      if (sub === "search") {
        const q = pos.slice(2).join(" ") || String(flags.q || "");
        console.log(JSON.stringify({ ok: true, results: ideaStore.searchIdeas(q, Number(flags.limit || 20)) }, null, 2));
        return;
      }
      if (sub === "update") {
        const id = Number(pos[2] || flags.id);
        if (!id) throw new Error("Missing idea id");
        const row = ideaStore.updateIdea(id, {
          status: flags.status, priority: flags.priority, project_slug: flags.project,
          category: flags.category, title: flags.title, notes: flags.notes,
        });
        ideaStore.exportIdeasMarkdown(DEFAULT_IDEAS_MD);
        console.log(JSON.stringify({ ok: true, idea: row, ideasMd: DEFAULT_IDEAS_MD }, null, 2));
        return;
      }
      if (sub === "stats") {
        console.log(JSON.stringify({ ok: true, ...ideaStore.stats() }, null, 2));
        return;
      }
      const rows = ideaStore.listIdeas({
        status: typeof flags.status === "string" ? flags.status : null,
        project_slug: typeof flags.project === "string" ? flags.project : null,
        category: typeof flags.category === "string" ? flags.category : null,
        limit: Number(flags.limit || 200),
      });
      console.log(JSON.stringify({ ok: true, count: rows.length, ideas: rows }, null, 2));
      return;
    } finally {
      ideaStore.close();
    }
  }

  if (cmd === "expand-folder" || cmd === "sync-mtproto") {
    throw Error("Use the separate src/mtproto/readonly_sync.py adapter.");
  }
  const store = openVault(dbPath);

  try {
    if (cmd === "init") {
      const sourcesAdded = seedStarterSources(store, flags.config ?? process.env.SB_LEGACY_CONFIG);
      const gapsAdded = 0;
      store.exportIdeasMarkdown(DEFAULT_IDEAS_MD);
      console.log(JSON.stringify({ ok: true, dbPath, sourcesSeeded: sourcesAdded, skillGapsSeeded: gapsAdded, ideasMd: DEFAULT_IDEAS_MD, models: GEMINI_MODELS }, null, 2));
      return;
    }

    if (cmd === "stats") {
      console.log(JSON.stringify({ dbPath, models: GEMINI_MODELS, ...store.getStats() }, null, 2));
      return;
    }

    if (cmd === "sync-public") {
      const limit = Number(flags.limit || 15);
      const withDiscussions = flags["no-discussions"] ? false : true;
      const minDelayMs = Number(flags.delay || 1500);
      const targetSlug = typeof flags.source === "string" ? flags.source : null;
      const sources = targetSlug
        ? [store.getSourceBySlug(targetSlug)].filter(Boolean)
        : store.listSources().filter((s) => s.source_kind === "channel" && s.sync_mode === "http_s");
      const results = [];
      for (const s of sources) {
        results.push(await syncPublicChannel(store, s, { limit, withDiscussions, minDelayMs }));
      }
      console.log(JSON.stringify({ ok: true, results }, null, 2));
      return;
    }

    if (cmd === "fetch-msg") {
      const ref = pos[1] || "";
      const m = ref.match(/^(?:https?:\/\/t\.me\/)?([A-Za-z0-9_]+)\/(\d+)$/);
      if (!m) throw new Error("Usage: tg-vault fetch-msg <slug>/<msg_id>");
      const post = await fetchSinglePublicMessage(store, m[1], Number(m[2]));
      console.log(JSON.stringify(wrapDataOnly(post, "tg-vault/fetch-msg"), null, 2));
      return;
    }


    if (cmd === "extract") {
      const model = typeof flags.model === "string" ? flags.model : GEMINI_MODELS.extract;
      const limit = Number(flags.limit || 10);
      const sourceSlug = typeof flags.source === "string" ? flags.source : null;
      const sql = sourceSlug
        ? `SELECT p.post_pk FROM posts p JOIN sources s ON s.source_id = p.source_id LEFT JOIN insight_cards ic ON ic.post_pk = p.post_pk LEFT JOIN extraction_attempts ea ON ea.post_pk = p.post_pk WHERE s.slug = ? AND ic.card_id IS NULL AND (ea.post_pk IS NULL OR ea.status = 'error') AND length(p.raw_text) >= 80 ORDER BY p.posted_at DESC LIMIT ?`
        : `SELECT p.post_pk FROM posts p LEFT JOIN insight_cards ic ON ic.post_pk = p.post_pk LEFT JOIN extraction_attempts ea ON ea.post_pk = p.post_pk WHERE ic.card_id IS NULL AND (ea.post_pk IS NULL OR ea.status = 'error') AND length(p.raw_text) >= 80 ORDER BY p.posted_at DESC LIMIT ?`;
      const rows = sourceSlug ? store.db.prepare(sql).all(sourceSlug, limit) : store.db.prepare(sql).all(limit);
      const results = [];
      for (const r of rows) {
        try {
          results.push(await extractCardsForPost(store, r.post_pk, { model }));
        } catch (err) {
          results.push({ postPk: r.post_pk, accepted: 0, rejected: 0, error: String(err.message || err) });
        }
      }
      console.log(JSON.stringify({ ok: true, model, processed: results.length, results }, null, 2));
      return;
    }

    if (cmd === "backfill-embeddings") {
      const { executeBackfill, optionsFromFlags } = await import("../scripts/backfill-embeddings.mjs");
      const options = optionsFromFlags(flags);
      options.dbPath = dbPath;
      const result = await executeBackfill(options);
      console.log(JSON.stringify(result, null, 2));
      if (result.evalBeforeAfter) {
        const delta = result.evalBeforeAfter.delta;
        console.error(`semantic_paraphrase Recall@5 delta: ${delta.recall_at_5.delta} | semantic_paraphrase MRR delta: ${delta.mrr.delta}`);
      }
      if (!result.ok) process.exitCode = result.stopReason === "auth" ? 2 : 1;
      return;
    }

    if (cmd === "embed") {
      const limit = Number(flags.limit || 50);
      const res = await embedPendingDocs(store, { limit, model: GEMINI_MODELS.embed });
      console.log(JSON.stringify({ ok: true, ...res }, null, 2));
      return;
    }

    if (cmd === "query" || cmd === "search") {
      const q = pos.slice(1).join(" ").trim();
      if (!q) {
        throw new Error(`Usage: tg-vault ${cmd} "<text>" [--top|--limit N] [--json] [--mode hybrid|fts] [--rerank none|vertex|cascade-v3] [--rerank-thinking none|low] [--source <slug>] [--corpus AI|shad_video|shad_open_repo|yandex_handbook|shad_syllabus] [--min-cosine 0.65] [--include-superseded] [--include-archived] [--no-track-usage]`);
      }
      const top = Number(flags.limit || flags.top || (cmd === "search" ? 15 : 10));
      const mode = String(flags.mode || "hybrid");
      const sourceSlug = typeof flags.source === "string" ? flags.source : null;
      const corpus = typeof flags.corpus === "string" ? flags.corpus : null;
      const minCosine = flags["min-cosine"] !== undefined
        ? Number(flags["min-cosine"])
        : DEFAULT_MIN_SEMANTIC_SCORE;
      const docKinds = flags["with-comments"]
        ? ["card", "post", "comment", "idea"]
        : (typeof flags.kind === "string"
            ? flags.kind.split(",").map((s) => s.trim()).filter(Boolean)
            : ["card", "post"]);
      const res = await queryVault(store, q, {
        top,
        mode,
        ...rerankOptionsFromFlags(flags),
        sourceSlug,
        corpus,
        docKinds,
        minCosine,
        includeSuperseded: flagEnabled(flags["include-superseded"]),
        includeArchived: flagEnabled(flags["include-archived"]),
        trackUsage: !flagEnabled(flags["no-track-usage"]),
      });
      if (cmd === "search" || flags.json) {
        console.log(JSON.stringify(wrapDataOnly(res, `tg-vault/${cmd}`), null, 2));
      } else {
        console.log(formatQueryText(res));
      }
      return;
    }

    if (cmd === "thread") {
      const ref = pos[1] || "";
      const m = ref.match(/^([A-Za-z0-9_]+)\/(\d+)$/);
      if (!m) throw new Error("Usage: tg-vault thread <slug>/<msg_id>");
      const thread = store.getThread(m[1], Number(m[2]));
      console.log(JSON.stringify(wrapDataOnly(thread, "tg-vault/thread"), null, 2));
      return;
    }

    if (cmd === "card-use") {
      const ids = pos.slice(1).map((s) => s.trim()).filter(Boolean);
      if (ids.length === 0) throw new Error("Usage: tg-vault card-use <card_id> [<card_id2> ...]");
      const updated = ids.map((id) => {
        const row = store.recordCardUse(id);
        return row ? { card_id: row.card_id, use_count: row.use_count, last_used_at: row.last_used_at } : { card_id: id, found: false };
      });
      console.log(JSON.stringify({ ok: true, updated }, null, 2));
      return;
    }

    if (cmd === "cards") {
      const cards = store.listCards({
        insightType: typeof flags.type === "string" ? flags.type : null,
        project: typeof flags.project === "string" ? flags.project : null,
        track: typeof flags.track === "string" ? flags.track : null,
        actionability: typeof flags.actionability === "string" ? flags.actionability : null,
        limit: Number(flags.limit || 30),
      });
      console.log(JSON.stringify(wrapDataOnly({ count: cards.length, cards }, "tg-vault/cards"), null, 2));
      return;
    }

    if (cmd === "links") {
      const links = store.listTopLinks({
        linkKind: typeof flags.kind === "string" ? flags.kind : null,
        limit: Number(flags.limit || 30),
      });
      console.log(JSON.stringify(wrapDataOnly({ count: links.length, links }, "tg-vault/links"), null, 2));
      return;
    }

    if (cmd === "synthesize") {
      const q = pos.slice(1).join(" ").trim();
      if (!q) throw new Error("Usage: tg-vault synthesize <topic query>");
      const model = typeof flags.model === "string" ? flags.model : GEMINI_MODELS.synthesize;
      const res = await synthesizeDossier(store, q, { model, limit: Number(flags.limit || 20) });
      console.log(res.markdown);
      return;
    }

    throw new Error(`Unknown command: ${cmd}`);
  } finally {
    store.close();
  }
}

function isDirectExecution() {
  if (!process.argv[1]) return false;
  const modulePath = fileURLToPath(import.meta.url);
  const invokedPath = resolve(process.argv[1]);
  try {
    return realpathSync(modulePath) === realpathSync(invokedPath);
  } catch {
    return modulePath === invokedPath;
  }
}

if (isDirectExecution()) {
  main().catch((err) => {
    console.error(err?.stack || String(err));
    process.exit(1);
  });
}
