#!/usr/bin/env node
import { legacyPath } from "../src/legacy-state.mjs";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync, execFileSync } from "node:child_process";
import { openVault } from "../src/vault/store.mjs";
import { sanitizeUntrustedText } from "../src/vault/fence.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";
import { buildMorningBriefRadar } from "../src/second-brain/morning-brief.mjs";
import { extractCardsForPost, embedPendingDocs } from "../src/intelligence/extractor.mjs";
import { writeFileAtomic, exportCardsTree, renderMocMarkdown } from "../src/second-brain/exporter.mjs";
import {
  buildOpportunitiesRadar,
  buildVacanciesAndSkillsRadar,
  buildTopReposAndToolsRadar,
} from "../src/second-brain/radars.mjs";
import {
  runConsensusRevision,
  loadExistingConsensusSummary,
} from "../src/second-brain/consensus.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const DEFAULT_DB = legacyPath("vault.sqlite");
const DEFAULT_OUT_DIR = legacyPath("second-brain");

function parseArgs(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith("--")) {
        flags[key] = next;
        i += 1;
      } else {
        flags[key] = true;
      }
    }
  }
  return flags;
}

export function resolveHubSyncDest(flags = {}, env = {}) {
  const fromFlag = typeof flags["sync-hub-dest"] === "string" ? flags["sync-hub-dest"].trim() : "";
  if (fromFlag) return fromFlag;
  const fromEnv = typeof env.SECOND_BRAIN_HUB_SYNC_DEST === "string" ? env.SECOND_BRAIN_HUB_SYNC_DEST.trim() : "";
  if (fromEnv) return fromEnv;
  return null;
}

export function buildHubSyncArgv(outDir, dest) {
  const srcDir = `${String(outDir).replace(/\/+$/, "")}/`;
  return [
    "-a",
    "--exclude",
    "evals-latest.md",
    "--exclude",
    "projects-digest.md",
    srcDir,
    String(dest),
  ];
}

export function runHubSync({ outDir, dest, execFileSyncImpl = execFileSync } = {}) {
  if (!dest) return { attempted: false, ok: null, error: null };
  const argv = buildHubSyncArgv(outDir, dest);
  try {
    execFileSyncImpl("rsync", argv, {
      encoding: "utf8",
      timeout: 180000,
      maxBuffer: 4 * 1024 * 1024,
      stdio: ["ignore", "pipe", "pipe"],
    });
    return { attempted: true, ok: true, error: null };
  } catch (err) {
    // Strictly non-fatal: hub sync is a post-run convenience mirror, never a pipeline gate.
    return { attempted: true, ok: false, error: String(err?.message || err).slice(0, 300) };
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

function loadState(statePath) {
  if (!existsSync(statePath)) return { runs: 0, history: [] };
  try {
    return JSON.parse(readFileSync(statePath, "utf8"));
  } catch {
    return { runs: 0, history: [] };
  }
}

function loadExistingOpportunitiesRadar(outDir) {
  const mdPath = join(outDir, "radars", "contests-and-opportunities.md");
  const jsonPath = join(outDir, "radars", "contests-and-opportunities.json");
  if (!existsSync(mdPath) || !existsSync(jsonPath)) return null;
  try {
    const data = JSON.parse(readFileSync(jsonPath, "utf8"));
    const items = Array.isArray(data?.items) ? data.items : [];
    const goItems = items.filter((i) => i.verdict === "GO");
    const backlogItems = items.filter((i) => i.verdict === "BACKLOG");
    const passItems = items.filter((i) => i.verdict === "PASS");
    return {
      outPath: mdPath,
      modelUsed: data.model_used || "unknown",
      fallbackReason: data.fallback_reason || null,
      candidateCount: items.length,
      totalCount: items.length,
      goCount: goItems.length,
      backlogCount: backlogItems.length,
      passCount: passItems.length,
      goItems,
      items,
      preserved: true,
    };
  } catch {
    return null;
  }
}

function runPythonSync(pyBin, pyScript, dbPath, args) {
  const res = spawnSync(pyBin, ["-u", pyScript, "--db", dbPath, ...args], {
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  return {
    ok: res.status === 0,
    status: res.status,
    stdout: res.stdout || "",
    stderr: res.stderr || "",
  };
}

function dedupeSig(text) {
  return sanitizeUntrustedText(text || "")
    .toLowerCase()
    .replace(/https?:\/\/\S+/g, "")
    .replace(/[^a-z0-9а-яё]+/gi, " ")
    .trim()
    .slice(0, 100);
}

const VIP_CHAT_AUTHORS = new Set((process.env.SB_PREFERRED_AUTHORS || "").toLowerCase()
  .split(",").map(value => value.trim()).filter(value => /^@[a-z][a-z0-9_]{4,31}$/.test(value)));

function pruneSupergroupNoise(store, { tinyAgeDays = 7, rawTtlDays = 90, nowMs = Date.now() } = {}) {
  const tinyCutoff = new Date(nowMs - Number(tinyAgeDays) * 86400_000).toISOString();
  const ttlCutoff = new Date(nowMs - Number(rawTtlDays) * 86400_000).toISOString();
  const vipList = [...VIP_CHAT_AUTHORS].map((v) => `'${v.replace(/'/g, "")}'`).join(",");

  const findNoiseIds = store.db.prepare(`
    SELECT p.post_pk
    FROM posts p
    JOIN sources s ON s.source_id = p.source_id
    LEFT JOIN insight_cards ic ON ic.post_pk = p.post_pk
    LEFT JOIN extracted_links l ON l.origin_kind = 'post' AND l.origin_pk = p.post_pk
    WHERE s.source_kind = 'supergroup'
      AND ic.card_id IS NULL
      AND l.link_id IS NULL
      AND lower(coalesce(p.author_handle, '')) NOT IN (${vipList})
      AND (
        (length(trim(coalesce(p.raw_text, ''))) < 60 AND coalesce(p.posted_at, '') < ?)
        OR
        (length(trim(coalesce(p.raw_text, ''))) < 300 AND coalesce(p.posted_at, '') < ?)
      )
  `);

  const rows = findNoiseIds.all(tinyCutoff, ttlCutoff);
  if (rows.length === 0) return { pruned: 0, vacuumed: false };

  // O(N) single-pass bulk delete (never per-row FTS5 scan!)
  store.db.exec("BEGIN");
  try {
    store.db.exec("CREATE TEMP TABLE IF NOT EXISTS _prune_targets (post_pk INTEGER PRIMARY KEY, ek TEXT UNIQUE)");
    store.db.exec("DELETE FROM _prune_targets");
    const ins = store.db.prepare("INSERT INTO _prune_targets (post_pk, ek) VALUES (?, ?)");
    for (const r of rows) ins.run(r.post_pk, `post:${r.post_pk}`);

    store.db.exec("DELETE FROM vault_fts WHERE rowid IN (SELECT f.rowid FROM vault_fts f JOIN _prune_targets t ON f.entity_key = t.ek)");
    store.db.exec("DELETE FROM vault_embeddings WHERE entity_key IN (SELECT ek FROM _prune_targets)");
    store.db.exec("DELETE FROM extraction_attempts WHERE post_pk IN (SELECT post_pk FROM _prune_targets)");
    store.db.exec("DELETE FROM posts WHERE post_pk IN (SELECT post_pk FROM _prune_targets)");
    store.db.exec("DROP TABLE _prune_targets");
    store.db.exec("COMMIT");
  } catch (err) {
    store.db.exec("ROLLBACK");
    throw err;
  }

  let vacuumed = false;
  if (rows.length >= 5000) {
    store.db.exec("VACUUM");
    vacuumed = true;
  }
  return { pruned: rows.length, vacuumed };
}

function selectPostsForExtraction(store, { limit = 60, days = 60, folder = "AI", nowMs = Date.now() } = {}) {
  const cutoffIso = new Date(nowMs - Number(days || 60) * 86400_000).toISOString();
  const vipList = [...VIP_CHAT_AUTHORS].map((v) => `'${v.replace(/'/g, "")}'`).join(",");

  // Pool A: high-signal channel posts (>= 200 chars)
  const channelPool = store.db.prepare(`
    SELECT p.post_pk, p.msg_id, p.permalink, p.posted_at, p.views, p.raw_text, p.author_handle,
           s.slug, s.source_kind, s.folder_tag,
           (SELECT COUNT(*) FROM extracted_links l WHERE l.origin_kind = 'post' AND l.origin_pk = p.post_pk AND l.link_kind IN ('github_repo', 'arxiv', 'huggingface', 'job_posting', 'article')) AS link_cnt
    FROM posts p
    JOIN sources s ON s.source_id = p.source_id
    LEFT JOIN insight_cards ic ON ic.post_pk = p.post_pk
    LEFT JOIN extraction_attempts ea ON ea.post_pk = p.post_pk
    WHERE s.source_kind = 'channel'
      AND (s.folder_tag = ? OR s.tags_json LIKE '%"jobs"%')
      AND COALESCE(p.posted_at, '') >= ?
      AND length(p.raw_text) >= 200
      AND ic.card_id IS NULL
      AND (ea.post_pk IS NULL OR ea.status = 'error')
    ORDER BY p.posted_at DESC
    LIMIT 500
  `).all(folder, cutoffIso);

  // Include substantial group messages and authors explicitly preferred by the operator.
  const chatPool = store.db.prepare(`
    SELECT p.post_pk, p.msg_id, p.permalink, p.posted_at, p.views, p.raw_text, p.author_handle,
           s.slug, s.source_kind, s.folder_tag,
           (SELECT COUNT(*) FROM extracted_links l WHERE l.origin_kind = 'post' AND l.origin_pk = p.post_pk AND l.link_kind IN ('github_repo', 'arxiv', 'huggingface', 'job_posting', 'article')) AS link_cnt
    FROM posts p
    JOIN sources s ON s.source_id = p.source_id
    LEFT JOIN insight_cards ic ON ic.post_pk = p.post_pk
    LEFT JOIN extraction_attempts ea ON ea.post_pk = p.post_pk
    WHERE s.source_kind = 'supergroup'
      AND s.folder_tag = ?
      AND COALESCE(p.posted_at, '') >= ?
      AND ic.card_id IS NULL
      AND (ea.post_pk IS NULL OR ea.status = 'error')
      AND (
        (lower(coalesce(p.author_handle, '')) IN (${vipList}) AND length(p.raw_text) >= 160)
        OR length(p.raw_text) >= 380
      )
    ORDER BY p.posted_at DESC
    LIMIT 300
  `).all(folder, cutoffIso);

  const oppRe = /kaggle|aimo|ai4math|polymath|cayleypy|хакатон|hackathon|fellowship|bounty|призов|prize pool|грант|grant|bitgn/i;
  const techRe = /rlvr|grpo|vllm|sglang|triton|cuda|obsidian|second brain|harness|agent|агент|скилл|skill|хук|hook|memory|памят|lean|verifier|eval|benchmark|arxiv|github\.com|huggingface\.co|ваканс|hiring|founding engineer|system design/i;
  const noiseRe = /подписка на 1 год|скидка\s+\d+%|промокод|купить курс|реклама|erid:/i;

  const scoreItem = (r) => {
    if (noiseRe.test(r.raw_text)) return null;
    const isOpp = oppRe.test(r.raw_text);
    const isTech = techRe.test(r.raw_text);
    const isVip = VIP_CHAT_AUTHORS.has(String(r.author_handle || "").toLowerCase());
    if (r.source_kind === "supergroup" && !isVip && !isOpp && !isTech && Number(r.link_cnt || 0) === 0) {
      return null;
    }
    let score = 0;
    if (isOpp) score += 8;
    if (isVip) score += 6;
    if (isTech) score += 4;
    if (Number(r.link_cnt || 0) > 0) score += 3;
    if (r.raw_text.length >= 600) score += 2;
    if (r.raw_text.length >= 1400) score += 1;
    if (String(r.posted_at || "") >= new Date(nowMs - 14 * 86400_000).toISOString()) score += 2;
    return { ...r, isOpp, isVip, score };
  };

  const scoredChannels = channelPool.map(scoreItem).filter(Boolean).sort((a, b) => (b.score - a.score) || String(b.posted_at || "").localeCompare(String(a.posted_at || "")));
  const scoredChats = chatPool.map(scoreItem).filter(Boolean).sort((a, b) => (b.score - a.score) || String(b.posted_at || "").localeCompare(String(a.posted_at || "")));

  const selected = [];
  const seenSigs = new Set();
  const perSource = new Map();
  const maxPerSource = Math.max(4, Math.ceil(limit / 6));
  const chatQuota = Math.min(scoredChats.length, Math.max(4, Math.floor(limit * 0.35)));

  const take = (arr, cap) => {
    let added = 0;
    for (const r of arr) {
      if (added >= cap || selected.length >= limit) break;
      const sig = dedupeSig(r.raw_text);
      if (!sig || seenSigs.has(sig)) continue;
      const srcCount = perSource.get(r.slug) || 0;
      if (srcCount >= maxPerSource && !r.isOpp && !r.isVip) continue;
      seenSigs.add(sig);
      perSource.set(r.slug, srcCount + 1);
      selected.push(r);
      added++;
    }
  };

  // Reserve up to 35% of slots for group messages.
  take(scoredChats, chatQuota);
  take(scoredChannels, limit - selected.length);
  if (selected.length < limit) take(scoredChats, limit - selected.length);

  return selected;
}

async function runPool(items, concurrency, fn) {
  const lim = Math.max(1, Number(concurrency) || 1);
  const out = new Array(items.length);
  let cursor = 0;
  async function worker() {
    while (cursor < items.length) {
      const idx = cursor++;
      out[idx] = await fn(items[idx], idx);
    }
  }
  await Promise.all(Array.from({ length: Math.min(lim, items.length) }, () => worker()));
  return out;
}

async function main() {
  const t0 = Date.now();
  const flags = parseArgs(process.argv.slice(2));
  const dbPath = typeof flags.db === "string" ? flags.db : DEFAULT_DB;
  const outDir = typeof flags["out-dir"] === "string" ? flags["out-dir"] : DEFAULT_OUT_DIR;
  const folder = typeof flags.folder === "string" ? flags.folder : "AI";
  const skipSync = Boolean(flags["skip-sync"]);
  const syncDays = Number(flags["sync-days"] || 14);
  const newChannelDays = Number(flags["new-channel-days"] || 90);
  const extractLimit = Number(flags["extract-limit"] ?? 60);
  const extractDays = Number(flags["extract-days"] || 60);
  const embedLimit = Number(flags["embed-limit"] ?? 150);
  const concurrency = Math.max(1, Math.min(8, Number(flags.concurrency || 4)));
  const useRadarLlm = !Boolean(flags["skip-radar-llm"]);
  const skipRadars = Boolean(flags["skip-radars"]);
  const forceRadarOverwrite = Boolean(flags["force-radar-overwrite"]);
  const isSundayUtc = new Date(t0).getUTCDay() === 0;
  const skipConsensus = Boolean(flags["skip-consensus"]);
  const runConsensus = Boolean(flags["run-consensus"]) || (isSundayUtc && !skipConsensus);

  const statePath = join(outDir, "state.json");
  const prevState = loadState(statePath);

  const summary = {
    started_at: new Date(t0).toISOString(),
    db_path: dbPath,
    out_dir: outDir,
    folder,
    step1_sync: { skipped: skipSync, newly_discovered_channels: [], new_channels_synced: [], incremental_ok: null },
    step2_extract: { requested_limit: extractLimit, processed_posts: 0, cards_accepted: 0, cards_rejected: 0, errors: [] },
    step3_embed: { requested_limit: embedLimit, model: GEMINI_MODELS.embed, embedded_cards: 0, embedded_posts: 0, errors: [] },
    step3_5_consensus: { skipped: !runConsensus, trigger: flags["run-consensus"] ? "explicit_flag" : (isSundayUtc && !skipConsensus ? "sunday_schedule" : "none") },
    step4_export: {},
  };

  // STEP 1: INGEST (expand-folder + 90d brand-new channels + 14d incremental channel sync)
  if (!skipSync) {
    const pyBin = join(REPO_ROOT, ".venv-mtproto/bin/python");
    const pyScript = join(REPO_ROOT, "src/mtproto/readonly_sync.py");

    const preStore = openVault(dbPath);
    const beforeSlugs = new Set(
      preStore.db.prepare(`SELECT slug FROM sources WHERE source_kind = 'channel' AND folder_tag = ?`).all(folder).map((r) => r.slug)
    );
    preStore.close();

    console.error(`[step1] Expanding Telegram folder "${folder}"...`);
    const expRes = runPythonSync(pyBin, pyScript, dbPath, ["expand-folder", "--folder-name", folder]);
    summary.step1_sync.expand_ok = expRes.ok;
    if (!expRes.ok) {
      summary.step1_sync.expand_error = expRes.stderr.slice(0, 400);
      console.error(`[step1] expand-folder warning: ${summary.step1_sync.expand_error}`);
    }

    const midStore = openVault(dbPath);
    const unsynced = midStore.db.prepare(`
      SELECT s.slug, s.title, s.last_synced_at, COUNT(p.post_pk) AS posts
      FROM sources s
      LEFT JOIN posts p ON p.source_id = s.source_id
      WHERE s.source_kind = 'channel' AND s.folder_tag = ?
      GROUP BY s.source_id
      HAVING s.last_synced_at IS NULL OR COUNT(p.post_pk) = 0
      ORDER BY s.slug ASC
    `).all(folder);
    const afterSlugs = midStore.db.prepare(`SELECT slug FROM sources WHERE source_kind = 'channel' AND folder_tag = ?`).all(folder).map((r) => r.slug);
    midStore.close();

    summary.step1_sync.newly_discovered_channels = afterSlugs.filter((s) => !beforeSlugs.has(s));

    for (const ch of unsynced) {
      console.error(`[step1] Backfilling new/unsynced channel @${ch.slug} (${newChannelDays}d)...`);
      const sRes = runPythonSync(pyBin, pyScript, dbPath, [
        "sync",
        "--source",
        ch.slug,
        "--only-kind",
        "channel",
        "--days",
        String(newChannelDays),
        "--no-comments",
      ]);
      summary.step1_sync.new_channels_synced.push({ slug: ch.slug, ok: sRes.ok });
    }

    console.error(`[step1] Running incremental channel sync (${syncDays}d) for "${folder}"...`);
    const incRes = runPythonSync(pyBin, pyScript, dbPath, [
      "sync",
      "--folder-name",
      folder,
      "--only-kind",
      "channel",
      "--days",
      String(syncDays),
      "--no-comments",
    ]);
    summary.step1_sync.incremental_ok = incRes.ok;
    if (!incRes.ok) {
      summary.step1_sync.incremental_error = incRes.stderr.slice(0, 400);
      console.error(`[step1] incremental sync warning: ${summary.step1_sync.incremental_error}`);
    }

    const chatSyncDays = Number(flags["chat-sync-days"] || 3);
    console.error(`[step1] Running incremental supergroup chat sync (${chatSyncDays}d) for "${folder}"...`);
    const chatRes = runPythonSync(pyBin, pyScript, dbPath, [
      "sync",
      "--folder-name",
      folder,
      "--only-kind",
      "supergroup",
      "--chat-days",
      String(chatSyncDays),
      "--no-comments",
    ]);
    summary.step1_sync.supergroup_sync_ok = chatRes.ok;
    if (!chatRes.ok) {
      summary.step1_sync.supergroup_sync_error = chatRes.stderr.slice(0, 400);
      console.error(`[step1] supergroup sync warning: ${summary.step1_sync.supergroup_sync_error}`);
    }
  }

  const store = openVault(dbPath);
  try {
    // STEP 1.5: AUTOMATIC GARBAGE FILTER & DB PRUNING (removes tiny <60-char chat noise >7d & aged <300-char non-VIP chat >90d; never touches channels/VIP/cards)
    if (!Boolean(flags["skip-prune"])) {
      const pruneRes = pruneSupergroupNoise(store);
      if (pruneRes.pruned > 0) store.invalidateVectorIndex();
      summary.step1_5_prune = pruneRes;
      console.error(`[step1.5] Pruned ${pruneRes.pruned} noisy supergroup rows (vacuumed=${pruneRes.vacuumed})`);
    }
    // STEP 2: EXTRACT Atomic Insight Cards (gemini-4-hydrogen)
    if (extractLimit > 0) {
      const candidates = selectPostsForExtraction(store, { limit: extractLimit, days: extractDays, folder });
      console.error(`[step2] Extracting insight cards from ${candidates.length} high-signal channel posts (concurrency=${concurrency})...`);
      const results = await runPool(candidates, concurrency, async (post) => {
        try {
          return await extractCardsForPost(store, post.post_pk, { model: GEMINI_MODELS.extract });
        } catch (err) {
          const msg = String(err?.message || err).slice(0, 220);
          store.recordExtractionAttempt({ post_pk: post.post_pk, model_used: GEMINI_MODELS.extract, accepted_count: 0, rejected_count: 0, status: "error" });
          return { postPk: post.post_pk, slug: post.slug, msgId: post.msg_id, accepted: 0, rejected: 0, error: msg };
        }
      });
      summary.step2_extract.processed_posts = results.length;
      for (const r of results) {
        summary.step2_extract.cards_accepted += r.accepted || 0;
        summary.step2_extract.cards_rejected += r.rejected || 0;
        if (r.error) summary.step2_extract.errors.push({ postPk: r.postPk, slug: r.slug, error: r.error });
      }
      console.error(`[step2] Done: processed=${summary.step2_extract.processed_posts}, accepted=${summary.step2_extract.cards_accepted}, rejected=${summary.step2_extract.cards_rejected}, errors=${summary.step2_extract.errors.length}`);
    }

    // STEP 3: EMBED pending insight_cards + recent high-signal posts (gemini-embedding-2)
    if (embedLimit > 0) {
      console.error(`[step3] Embedding pending cards & high-signal posts (budget=${embedLimit}, model=${GEMINI_MODELS.embed})...`);
      const embRes = await embedPendingDocs(store, {
        limit: embedLimit,
        model: GEMINI_MODELS.embed,
        concurrency,
      });
      summary.step3_embed.embedded_cards = embRes.embeddedCards;
      summary.step3_embed.embedded_posts = embRes.embeddedPosts;
      summary.step3_embed.errors = embRes.errors.slice(0, 10);
      console.error(`[step3] Done: cards=${embRes.embeddedCards}, posts=${embRes.embeddedPosts}, errors=${embRes.errors.length}`);
    }

    // STEP 3.5: LIVING TRUTH & WEEKLY CONSENSUS REVISION (gemini-4-neon, runs before export so card frontmatter reflects fresh truth_status!)
    let consensusSummaries = loadExistingConsensusSummary(outDir);
    if (runConsensus) {
      console.error(`[step3.5] Running Living Truth Consensus Revision with ${GEMINI_MODELS.synthesize}...`);
      try {
        const consRes = await runConsensusRevision(store, outDir, {
          model: GEMINI_MODELS.synthesize, nowMs: t0, archiveExpired: true,
        });
        consensusSummaries = consRes.topics.filter(t => !t.error);
        Object.assign(summary.step3_5_consensus, {
          model: consRes.modelUsed,
          archived_fast: consRes.archivedFast,
          applied_updates_count: consRes.appliedUpdates.length,
          rejected_references_count: consRes.rejectedReferences.length,
          summary_path: consRes.summaryPath,
          topics: consRes.topics.map(t => t.error ? { topic: t.topic, error: t.error } : {
            topic: t.topic,
            path: t.outPath,
            cards_audited: t.cardsAudited,
            active: t.activeCount,
            contested: t.contestedCount,
            superseded: t.supersededCount,
            foundational_contested: t.foundationalContestedCount,
            contradictions: t.contradictionsCount,
            superseded_pairs: t.supersededPairsCount,
            rejected_refs: t.rejectedReferencesCount,
          }),
          applied_updates: consRes.appliedUpdates,
        });
        if (consensusSummaries.length !== consRes.topics.length) summary.step3_5_consensus.error = "CONSENSUS_TOPIC_FAILURE";
      } catch (err) {
        summary.step3_5_consensus.error = err?.code || "CONSENSUS_REVISION_FAILED";
      }
      if (summary.step3_5_consensus.error) console.error(`[step3.5] ${summary.step3_5_consensus.error}; continuing to export`);
    }

    // STEP 4: Code-Driven Obsidian Markdown Export + 3 Zero-Noise Radars
    console.error(`[step4] Exporting Obsidian cards tree and updating radars/MOC in ${outDir}...`);
    const exportedCards = exportCardsTree(store, outDir);

    const existingOpp = loadExistingOpportunitiesRadar(outDir);
    const hasRichExistingOpp =
      existingOpp &&
      existingOpp.modelUsed &&
      !/deterministic/i.test(existingOpp.modelUsed);

    let oppRadar;
    if (skipRadars && existingOpp) {
      console.error(`[step4] --skip-radars active: preserving existing opportunities radar (${existingOpp.modelUsed}).`);
      oppRadar = existingOpp;
    } else if (!useRadarLlm && hasRichExistingOpp && !forceRadarOverwrite) {
      console.error(`[step4] --skip-radar-llm active: preserving existing ${existingOpp.modelUsed} contests-and-opportunities radar (${existingOpp.goCount} GO / ${existingOpp.totalCount} total).`);
      oppRadar = existingOpp;
    } else {
      oppRadar = await buildOpportunitiesRadar(store, outDir, {
        days: 90,
        referenceDate: new Date().toISOString().slice(0, 10),
        model: GEMINI_MODELS.synthesize,
        useLlm: useRadarLlm,
      });
    }

    let vacRadar;
    let repoRadar;
    if (skipRadars && existsSync(join(outDir, "radars", "vacancies-and-skills.md")) && existsSync(join(outDir, "radars", "top-repos-and-tools.md"))) {
      vacRadar = {
        outPath: join(outDir, "radars", "vacancies-and-skills.md"),
        hiringCardsCount: store.listCards({ insightType: "hiring-signal", limit: 60 }).length,
        postsCount: 0,
        totalCount: prevState.last_step4_export?.vacancies_total ?? 38,
        preserved: true,
      };
      repoRadar = {
        outPath: join(outDir, "radars", "top-repos-and-tools.md"),
        githubCount: 0,
        arxivCount: 0,
        hfCount: 0,
        totalCount: prevState.last_step4_export?.repos_total ?? 75,
        preserved: true,
      };
    } else {
      vacRadar = buildVacanciesAndSkillsRadar(store, outDir, { days: 14, limit: 25 });
      repoRadar = buildTopReposAndToolsRadar(store, outDir, { days: 60, limitPerCategory: 25 });
    }
    try {
      const { proposalCount } = await buildMorningBriefRadar(store.db, {
        outDir,
        portfolioProfilePath: process.env.PORTFOLIO_PROFILE_PATH || null,
        useLlm: process.env.SECOND_BRAIN_SKIP_MORNING_BRIEF_LLM !== "1",
      });
      console.error(`[second-brain] morning-brief complete: proposalCount=${proposalCount}`);
    } catch (err) {
      console.error("[second-brain] morning-brief synthesis skipped:", err?.message || err);
    }

    const stats = store.getStats();
    const generatedAt = new Date().toISOString();
    const mocMd = renderMocMarkdown({
      stats,
      exportedCards,
      radarSummaries: {
        opportunities: { goCount: oppRadar.goCount, totalCount: oppRadar.totalCount },
        vacancies: { totalCount: vacRadar.totalCount },
        repos: { totalCount: repoRadar.totalCount },
      },
      consensusSummaries,
      state: { last_sync_utc: stats.lastSyncedAt || prevState.last_sync_utc || null },
      generatedAt,
    });
    const mocPath = join(outDir, "MOC.md");
    writeFileAtomic(mocPath, mocMd);

    summary.step4_export = {
      moc_path: mocPath,
      cards_exported: exportedCards.totalExported,
      cards_by_type: exportedCards.byTypeCounts,
      consensus_topics: consensusSummaries.length,
      radars: {
        opportunities: {
          path: oppRadar.outPath,
          model: oppRadar.modelUsed,
          preserved: Boolean(oppRadar.preserved),
          fallback: oppRadar.fallbackReason,
          candidates: oppRadar.candidateCount,
          go: oppRadar.goCount,
          backlog: oppRadar.backlogCount,
          pass: oppRadar.passCount,
          top_go: (oppRadar.goItems || []).slice(0, 5).map((g) => ({
            title: g.title,
            score: g.composite_score,
            deadline: g.deadline,
            permalinks: g.evidence_permalinks,
          })),
        },
        vacancies: {
          path: vacRadar.outPath,
          preserved: Boolean(vacRadar.preserved),
          hiring_cards: vacRadar.hiringCardsCount,
          posts: vacRadar.postsCount,
        },
        repos_and_tools: {
          path: repoRadar.outPath,
          preserved: Boolean(repoRadar.preserved),
          github: repoRadar.githubCount,
          arxiv: repoRadar.arxivCount,
          huggingface: repoRadar.hfCount,
        },
      },
    };
    summary.vault_stats = {
      sources: stats.sourcesTotal,
      posts: stats.postsTotal,
      comments: stats.commentsTotal,
      links: stats.linksTotal,
      cards: stats.cardsTotal,
      cards_by_truth_status: stats.cardsByTruthStatus,
      cards_by_volatility: stats.cardsByVolatility,
      cards_used_count: stats.cardsUsedCount,
      cards_never_used_count: stats.cardsNeverUsedCount,
      card_use_total: stats.cardUseTotal,
      top_used_cards: stats.topUsedCards,
      embeddings: stats.embeddingsTotal,
      last_synced_at: stats.lastSyncedAt,
    };
    summary.finished_at = generatedAt;
    summary.elapsed_ms = Date.now() - t0;

    // Persist atomic pipeline state JSON
    const nextState = {
      version: 1,
      runs: (Number(prevState.runs) || 0) + 1,
      last_run_utc: generatedAt,
      last_sync_utc: stats.lastSyncedAt || prevState.last_sync_utc || null,
      last_consensus_utc: runConsensus && !summary.step3_5_consensus.error ? generatedAt : (prevState.last_consensus_utc || null),
      last_elapsed_ms: summary.elapsed_ms,
      vault_stats: summary.vault_stats,
      last_step2_extract: {
        processed_posts: summary.step2_extract.processed_posts,
        cards_accepted: summary.step2_extract.cards_accepted,
        cards_rejected: summary.step2_extract.cards_rejected,
        errors_count: summary.step2_extract.errors.length,
      },
      last_step3_embed: {
        model: summary.step3_embed.model,
        embedded_cards: summary.step3_embed.embedded_cards,
        embedded_posts: summary.step3_embed.embedded_posts,
        errors_count: summary.step3_embed.errors.length,
      },
      last_step3_5_consensus: runConsensus
        ? {
            error: summary.step3_5_consensus.error,
            model: summary.step3_5_consensus.model,
            applied_updates_count: summary.step3_5_consensus.applied_updates_count,
            rejected_references_count: summary.step3_5_consensus.rejected_references_count,
            archived_fast_count: summary.step3_5_consensus.archived_fast?.archivedCount,
          }
        : (prevState.last_step3_5_consensus || null),
      last_step4_export: {
        cards_exported: exportedCards.totalExported,
        cards_by_type: exportedCards.byTypeCounts,
        opportunities_go: oppRadar.goCount,
        opportunities_total: oppRadar.totalCount,
        vacancies_total: vacRadar.totalCount,
        repos_total: repoRadar.totalCount,
        consensus_topics: consensusSummaries.length,
      },
      history: [
        ...(Array.isArray(prevState.history) ? prevState.history.slice(-19) : []),
        {
          at: generatedAt,
          elapsed_ms: summary.elapsed_ms,
          extracted: summary.step2_extract.cards_accepted,
          embedded: summary.step3_embed.embedded_cards + summary.step3_embed.embedded_posts,
          cards_total: stats.cardsTotal,
          opp_go: oppRadar.goCount,
          consensus_ran: runConsensus,
        },
      ],
    };
    writeFileAtomic(statePath, JSON.stringify(nextState, null, 2) + "\n");

    // STEP 6: OPTIONAL HUB SYNC (opt-in via --sync-hub-dest or SECOND_BRAIN_HUB_SYNC_DEST; rsync argv, never shell; non-fatal)
    const hubSyncDest = resolveHubSyncDest(flags, process.env);
    summary.step6_hub_sync = runHubSync({ outDir, dest: hubSyncDest });
    if (summary.step6_hub_sync.attempted && summary.step6_hub_sync.ok) {
      console.error(`[step6] Hub sync ok -> ${hubSyncDest}`);
    } else if (summary.step6_hub_sync.attempted) {
      console.error(`[step6] hub sync warning (non-fatal): ${summary.step6_hub_sync.error}`);
    }

    console.log(JSON.stringify({ ok: true, ...summary }, null, 2));
  } finally {
    store.close();
  }
}

if (isDirectExecution()) {
  main().catch((err) => {
    console.error(err?.stack || String(err));
    process.exit(1);
  });
}
