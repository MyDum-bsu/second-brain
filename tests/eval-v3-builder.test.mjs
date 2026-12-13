import { messageRef } from "./telegram-fixtures.mjs";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { openVault } from "../src/vault/store.mjs";
import {
  EVAL_V3_BUCKETS,
  validateEvalV3Record,
  validateEvalV3Suite,
} from "../evals/eval-v3-schema.mjs";
import { computeLexicalOverlap, mulberry32, sha256File } from "../evals/stats.mjs";

const BUILDER_CLI_PATH = fileURLToPath(new URL("../evals/build-eval-v3.mjs", import.meta.url));

async function tryImport(specifier) {
  try {
    return await import(specifier);
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const builderMod = await tryImport("../evals/build-eval-v3.mjs");

function requireBuilder() {
  assert.ok(builderMod, "evals/build-eval-v3.mjs must exist and import cleanly");
  for (const name of [
    "isPublicEvalSource",
    "sampleDisjointCandidates",
    "buildGenerationPrompt",
    "checkInVocabTokens",
    "createBuilderBudgetGuard",
    "buildEvalV3Dataset",
    "parseCliArgs",
  ]) {
    assert.ok(name in builderMod, `evals/build-eval-v3.mjs must export ${name}`);
  }
  return builderMod;
}

function makeGeminiResponse(payload, usage = {}) {
  const body = {
    candidates: [
      {
        finishReason: "STOP",
        content: {
          parts: [{ text: JSON.stringify(payload) }],
        },
      },
    ],
    usageMetadata: {
      promptTokenCount: usage.promptTokenCount ?? 400,
      candidatesTokenCount: usage.candidatesTokenCount ?? 60,
      thoughtsTokenCount: usage.thoughtsTokenCount ?? 40,
    },
  };
  return {
    ok: true,
    status: 200,
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
  };
}

/**
 * Builds a rich, deterministic temporary SQLite vault fixture containing:
 * - Public AI channels (multiple distinct slugs for multi-hop, vague, crosslang)
 * - Public SHAD video lectures (slug=shad_lectures, folder_tag=SHAD)
 * - Public SHAD open code repos (folder_tag=shad_open_repo)
 * - Public Yandex handbook theory posts (folder_tag=yandex_handbook)
 * - Superseded + active card pairs and contested + rebuttal card pairs
 * - Private PII sources: peer_811, private_chat source, and is_public=0 source
 */
function createVaultFixture(t, { addIsPublicColumn = false, itemsPerBucket = 6 } = {}) {
  const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-builder-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);

  if (addIsPublicColumn) {
    store.db.exec("ALTER TABLE sources ADD COLUMN is_public INTEGER NOT NULL DEFAULT 1");
  }
  store.db.exec("BEGIN");

  const aiSlugs = ["fixture_ml_systems_lab", "cuda_kernel_notes", "agent_eval_weekly", "recsys_prod_log"];
  const aiSources = aiSlugs.map((slug) =>
    store.upsertSource({
      slug,
      title: `Channel ${slug}`,
      source_kind: "channel",
      folder_tag: "AI",
    })
  );

  const shadVideoSrc = store.upsertSource({
    slug: "shad_lectures",
    title: "SHAD Lectures",
    source_kind: "channel",
    folder_tag: "SHAD",
  });

  const shadRepoSrc = store.upsertSource({
    slug: "shad_open_repo_agents",
    title: "SHAD Open Repo Agents",
    source_kind: "channel",
    folder_tag: "shad_open_repo",
  });

  const handbookSrc = store.upsertSource({
    slug: "yandex_handbook_ml",
    title: "Yandex ML Handbook",
    source_kind: "channel",
    folder_tag: "yandex_handbook",
  });

  // Private / PII sources that MUST NEVER leak into eval candidates or vocab
  const peerSrc = store.upsertSource({
    slug: "peer_899",
    title: "Private Peer DM",
    source_kind: "channel",
    folder_tag: "AI",
  });
  const privateChatSrc = store.upsertSource({
    slug: "founder_dm_secret",
    title: "Private DM",
    source_kind: "private_chat",
    folder_tag: "AI",
  });
  const hiddenPublicColSrc = store.upsertSource({
    slug: "unlisted_internal_feed",
    title: "Internal Feed",
    source_kind: "channel",
    folder_tag: "AI",
  });
  if (addIsPublicColumn) {
    store.db.prepare("UPDATE sources SET is_public = 0 WHERE slug = ?").run("unlisted_internal_feed");
  }

  let msgSeq = 1;
  function addPostWithCard(src, { cardId, title, mechanism, quote, insightType = "architecture", truthStatus = "active", supersededBy = null, contestedBy = null, text = null }) {
    const mid = msgSeq++;
    const rawText = text || `${title}. ${mechanism} ${quote}`;
    const post = store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: mid,
        permalink: `https://t.me/${src.slug}/${mid}`,
        posted_at: "2026-11-15T10:00:00Z",
        raw_text: rawText,
      },
      src.slug
    );
    store.upsertInsightCard(
      {
        card_id: cardId,
        source_id: src.source_id,
        post_pk: post.post_pk,
        insight_type: insightType,
        volatility: "slow",
        title,
        verbatim_quote: quote,
        concrete_mechanism: mechanism,
        original_permalink: `https://t.me/${src.slug}/${mid}`,
        signal_score: 88,
        model_used: "gemini-4-hydrogen",
        truth_status: truthStatus,
        superseded_by: supersededBy,
        contested_by: contestedBy,
      },
      src.slug
    );
    if (supersededBy || contestedBy) {
      store.updateCardTruth({
        card_id: cardId,
        truth_status: truthStatus,
        ...(supersededBy ? { superseded_by: supersededBy } : {}),
        ...(contestedBy ? { contested_by: JSON.parse(contestedBy) } : {}),
      });
    }
    return { post, cardId };
  }

  function addPostOnly(src, { rawText }) {
    const mid = msgSeq++;
    return store.upsertPost(
      {
        source_id: src.source_id,
        msg_id: mid,
        permalink: `https://t.me/${src.slug}/${mid}`,
        posted_at: "2026-11-16T10:00:00Z",
        raw_text: rawText,
      },
      src.slug
    );
  }

  // 1. Private PII cards/posts (must be completely excluded)
  addPostWithCard(peerSrc, {
    cardId: "ic_peer_secret_1",
    title: "Secret Peer Phone Number Note",
    mechanism: "Private contact phonebook sync over secretpeerterm token.",
    quote: "secretpeerterm personal phone details in private DM",
  });
  addPostWithCard(privateChatSrc, {
    cardId: "ic_private_chat_1",
    title: "Private Chat Salary Negotiation",
    mechanism: "Confidential privatechatonly compensation ledger notes.",
    quote: "privatechatonly direct message thread",
  });
  addPostWithCard(hiddenPublicColSrc, {
    cardId: "ic_unlisted_internal_1",
    title: "Unlisted Internal Roadmap",
    mechanism: "Restricted internalonlyflag staging cluster credentials.",
    quote: "internalonlyflag not for public eval",
  });

  // 2. General public AI cards (enough for vague, crosslang, multi_hop)
  const aiTopics = [
    ["PagedAttention Memory Fragmentation", "Block table virtual paging eliminates contiguous tensor allocation waste in serving queues.", "Block table paging cuts KV cache waste across concurrent requests."],
    ["Speculative Decoding Tree Verification", "Parallel tree attention validates draft token branches in one target model pass.", "Tree verification checks speculative tokens simultaneously."],
    ["FlashAttention Online Softmax Tiling", "SRAM tile accumulation rescales running maxima without materializing quadratic attention matrices.", "Online softmax avoids writing N-squared attention weights to HBM."],
    ["Prefix Cache Invalidation Hygiene", "Mutating leading system prompts mid-session destroys KV prefix reuse and spikes billing latency.", "Keep static instructions pinned at prefix start for cache hits."],
    ["Atomic PreToolUse Budget Reservation", "Check-and-reserve transactions stop parallel agent tool invocations from racing past spending limits.", "Use atomic ledger reservation keys before dispatching tools."],
    ["Warp Divergence Stalls in Custom GEMM", "Asymmetric branch paths inside a thirty-two thread warp serialize GPU execution pipelines.", "Uniform warp control flow maximizes tensor core occupancy."],
    ["AsyncGRPO Verifier Sandboxing", "Deterministic execution harnesses isolate code-patch grading from reward hacking trajectories.", "Sandboxed unit suites anchor reinforcement verifier rewards."],
    ["Canonical Card Deduplication Keys", "Collapsing near-duplicate cluster members into one canonical anchor prevents top-five result flooding.", "Canonical collapse keeps search rankings diverse and clean."],
    ["Hybrid Reciprocal Rank Fusion Weights", "Combining dense cosine retrieval with BM25 lexical signals recovers exact technical identifiers.", "RRF merges semantic vector hits with keyword matches."],
    ["Two-Tower Embedding Freshness Pipeline", "Asynchronous item index refreshes decouple online candidate generation from offline training cycles.", "Versioned embedding tables guarantee zero-downtime rollouts."],
    ["HNSW Graph Heuristic Pruning", "Selecting angularly diverse neighbors preserves long-range navigability on clustered vector manifolds.", "Angular neighbor pruning improves approximate search recall."],
    ["FP8 Dynamic Scaling Tensor Cores", "Per-block exponent scaling maintains numeric stability while halving inference memory bandwidth.", "Micro-scaled FP8 quantization preserves downstream perplexity."],
    ["Consistent Hashing Shard Rebalancing", "Virtual node rings bound key migration fractions when distributed storage replicas join or leave.", "Virtual shards smooth load distribution across storage peers."],
    ["MVCC Snapshot Isolation Garbage Collection", "Low-watermark transaction horizons govern when obsolete row versions become safe to reclaim.", "Watermark tracking prevents long readers from stalling compaction."],
    ["LSM Compaction Write Amplification", "Leveled sorted string tables trade background merge bandwidth for tighter point-lookup bounds.", "Leveled compaction keeps read amplification predictable."],
    ["Calibration Brier Score Decomposition", "Reliability diagrams separate predicted probability miscalibration from intrinsic label resolution.", "Proper scoring rules penalize overconfident classifier outputs."],
    ["CatBoost Ordered Target Encoding", "Permutation-driven target statistics eliminate prediction shift caused by label self-leakage.", "Ordered boosting prevents gradient leakage on categorical features."],
    ["LoRA Rank Adaptation Memory Footprint", "Low-rank projection adapters freeze base transformer weights while tuning compact bottleneck matrices.", "Adapter injection shrinks optimizer state memory requirements."],
    ["Deterministic Seeded Permutation Testing", "Sign-flip randomization tests quantify paired metric deltas without Gaussian symmetry assumptions.", "Paired permutation tests provide exact finite-sample p-values."],
    ["Streaming Compaction Handoff State", "Structured six-part session summaries preserve invariants across long-horizon context window resets.", "Explicit handoff artifacts prevent agent goal drift."],
    ["Sparse Mixture Routing Load Balancing", "Auxiliary capacity losses discourage token collapse onto a narrow subset of expert networks.", "Balanced router logits prevent expert utilization bottlenecks."],
    ["Cross-Encoder Passage Reranking Latency", "Cascading cheap bi-encoder retrieval with selective cross-encoder scoring bounds tail latency.", "Conditional reranking saves compute on confident top matches."],
    ["Vector Quantization Subspace Codebooks", "Product quantization splits high-dimensional vectors into compact centroids for fast distance tables.", "Asymmetric lookup tables accelerate large-scale similarity scans."],
    ["Distributed Raft Leader Commit Safety", "Leaders only commit prior-term log entries indirectly after replicating a current-term entry.", "Current-term replication prevents overwritten committed logs."],
  ];

  const totalAiCards = Math.max(24, itemsPerBucket * 4);
  for (let i = 0; i < totalAiCards; i += 1) {
    const src = aiSources[i % aiSources.length];
    const [baseTitle, baseMech, baseQuote] = aiTopics[i % aiTopics.length];
    const suffix = i >= aiTopics.length ? ` Variant ${i}` : "";
    addPostWithCard(src, {
      cardId: `ic_ai_${String(i + 1).padStart(3, "0")}`,
      title: `${baseTitle}${suffix}`,
      mechanism: `${baseMech} Scenario ${i + 1} for ${src.slug}.`,
      quote: `${baseQuote} Note ${i + 1}.`,
      insightType: i % 2 === 0 ? "architecture" : "benchmark",
    });
  }

  // 3. Temporal & contradiction pairs (both superseded and contested)
  const tempCount = Math.max(6, itemsPerBucket);
  for (let i = 0; i < tempCount; i += 1) {
    const src = aiSources[i % aiSources.length];
    if (i % 2 === 0) {
      const activeId = `ic_temp_new_${i + 1}`;
      const oldId = `ic_temp_old_${i + 1}`;
      addPostWithCard(src, {
        cardId: activeId,
        title: `Active Serving Engine Standard ${i + 1}`,
        mechanism: `Current canonical runtime uses FP8 microscaling with fused kernels for latency target ${i + 1}.`,
        quote: `Canonical FP8 serving standard replaces legacy INT4 pipeline ${i + 1}.`,
        truthStatus: "active",
      });
      addPostWithCard(src, {
        cardId: oldId,
        title: `Legacy Serving Engine Standard ${i + 1}`,
        mechanism: `Deprecated INT4 static runtime replaced due to quantization drift ${i + 1}.`,
        quote: `Old INT4 pipeline superseded by active FP8 kernels ${i + 1}.`,
        truthStatus: "superseded",
        supersededBy: activeId,
      });
    } else {
      const rebuttalId = `ic_contra_rebuttal_${i + 1}`;
      const contestedId = `ic_contra_claim_${i + 1}`;
      addPostWithCard(src, {
        cardId: rebuttalId,
        title: `Benchmark Critique Rebuttal ${i + 1}`,
        mechanism: `Independent audit found harness variance explains most of the claimed accuracy gap ${i + 1}.`,
        quote: `Rebuttal shows harness overhead accounts for reported spread ${i + 1}.`,
        truthStatus: "active",
      });
      addPostWithCard(src, {
        cardId: contestedId,
        title: `Contested Harness Claim ${i + 1}`,
        mechanism: `Original post claimed universal five-point gain across reasoning benchmarks ${i + 1}.`,
        quote: `Disputed harness claim challenged by controlled ablation ${i + 1}.`,
        truthStatus: "contested",
        contestedBy: JSON.stringify([{ card_id: rebuttalId, reason: "Controlled ablation contradicted claim" }]),
      });
    }
  }

  // 4. SHAD video lectures
  for (let i = 0; i < Math.max(6, itemsPerBucket); i += 1) {
    addPostWithCard(shadVideoSrc, {
      cardId: `shad:${100 + i}:blk:01`,
      title: `SHAD Lecture ${i + 1} Distributed Consensus and Storage`,
      mechanism: `Lecture walkthrough covering Paxos ballot persistence, quorum intersection, and commit protocols module ${i + 1}.`,
      quote: `Acceptor durable ballot promise guarantees safety across failovers lecture ${i + 1}.`,
      insightType: "mental-model",
    });
  }

  // 5. SHAD open code repos (posts)
  for (let i = 0; i < Math.max(6, itemsPerBucket); i += 1) {
    addPostOnly(shadRepoSrc, {
      rawText: `SHAD open repository module ${i + 1}: stackful coroutine fiber scheduler with lock-free intrusive queue and wait-group synchronization primitives in C++20.`,
    });
  }

  // 6. Yandex handbook theory (posts)
  for (let i = 0; i < Math.max(6, itemsPerBucket); i += 1) {
    addPostOnly(handbookSrc, {
      rawText: `Yandex ML Handbook chapter ${i + 1}: bias-variance decomposition of squared loss, empirical risk minimization, regularization geometry, and convex gradient convergence bounds.`,
    });
  }

  store.db.exec("COMMIT");
  store.close();
  return { dir, dbPath };
}

test("isPublicEvalSource enforces hard 0%-PII filtering across slugs, metadata, and permalinks", () => {
  const { isPublicEvalSource } = requireBuilder();

  assert.equal(isPublicEvalSource("fixture_ml_systems_lab"), true);
  assert.equal(isPublicEvalSource("shad_lectures"), true);
  assert.equal(isPublicEvalSource("peer_845"), false);
  assert.equal(isPublicEvalSource("PEER_999"), false);
  assert.equal(isPublicEvalSource("dm_personal"), false);
  assert.equal(isPublicEvalSource("private_notes"), false);
  assert.equal(isPublicEvalSource(""), false);
  assert.equal(isPublicEvalSource("   "), false);
  assert.equal(isPublicEvalSource(null), false);
  assert.equal(isPublicEvalSource(undefined), false);

  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "channel", is_public: 1 }), true);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "channel", is_public: true }), true);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "supergroup", is_public: 1 }), true);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "private_chat", is_public: 1 }), false);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "discussion_group", is_public: 1 }), false);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "channel", is_public: 0 }), false);
  assert.equal(isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "channel", is_public: false }), false);
  assert.equal(
    isPublicEvalSource("fixture_ml_systems_lab", { source_kind: "channel", permalink: messageRef(856, 9) }),
    false
  );
  assert.equal(
    isPublicEvalSource({ slug: "fixture_ml_systems_lab", source_kind: "channel", is_public: 1 }),
    true
  );
  assert.equal(
    isPublicEvalSource({ slug: "peer_42", source_kind: "channel", is_public: 1 }),
    false
  );
  assert.equal(
    isPublicEvalSource({ slug: "fixture_unlisted_feed", source_kind: "channel", is_public: 0 }),
    false
  );
  assert.equal(
    isPublicEvalSource({ source_slug: "fixture_ml_systems_lab", source_kind: "channel", is_public: 1 }),
    true
  );
  assert.equal(
    isPublicEvalSource({ source_slug: "peer_99", source_kind: "channel", is_public: 1 }),
    false
  );
});

test("sampleDisjointCandidates excludes PII/private sources and returns strictly disjoint deterministic pools", (t) => {
  const { sampleDisjointCandidates } = requireBuilder();
  const { dbPath } = createVaultFixture(t, { addIsPublicColumn: true, itemsPerBucket: 4 });
  const store = openVault(dbPath, { readOnly: true });
  t.after(() => store.close());

  const sampledA = sampleDisjointCandidates(store, { perBucket: 4, seed: 20261210 });
  const sampledB = sampleDisjointCandidates(store, { perBucket: 4, seed: 20261210 });
  assert.deepEqual(sampledA, sampledB, "same seed must produce identical deterministic candidates");

  const positiveBuckets = EVAL_V3_BUCKETS.filter((b) => b !== "semantic_hard_negatives");
  const seenTargets = new Set();

  for (const bucket of positiveBuckets) {
    assert.ok(Array.isArray(sampledA[bucket]), `bucket ${bucket} must be an array`);
    assert.equal(sampledA[bucket].length, 4, `bucket ${bucket} must sample exact perBucket count`);

    for (const cand of sampledA[bucket]) {
      const slugs = cand.source_slugs || (cand.source_slug ? [cand.source_slug] : []);
      for (const slug of slugs) {
        assert.ok(!slug.startsWith("peer_"), `PII peer_* slug leaked: ${slug}`);
        assert.notEqual(slug, "founder_dm_secret", "private_chat source leaked");
        assert.notEqual(slug, "unlisted_internal_feed", "is_public=0 source leaked");
      }

      const keys = [];
      for (const cid of cand.expected_card_ids || []) keys.push(`card:${cid}`);
      for (const pk of cand.expected_post_pks || []) keys.push(`post:${pk}`);
      for (const cid of cand.forbidden_card_ids || []) keys.push(`card:${cid}`);
      for (const grp of cand.hop_groups || []) {
        for (const cid of grp.expected_card_ids || []) keys.push(`card:${cid}`);
        for (const pk of grp.expected_post_pks || []) keys.push(`post:${pk}`);
      }
      assert.ok(keys.length > 0, `candidate in ${bucket} must carry exact targets`);
      for (const k of keys) {
        assert.ok(!seenTargets.has(k), `disjointness violation: ${k} assigned more than once`);
        seenTargets.add(k);
      }
    }
  }

  // Verify temporal_and_contradiction alternates superseded first, then contested
  const temporal = sampledA.temporal_and_contradiction;
  assert.equal(temporal[0].kind, "temporal_superseded", "temporal alternation must start with superseded");
  assert.equal(temporal[1].kind, "temporal_contested", "second temporal slot must prefer contested");
  const supersededItems = temporal.filter((c) => (c.forbidden_card_ids || []).length > 0);
  const contestedItems = temporal.filter((c) => c.require_contested === true);
  assert.ok(supersededItems.length >= 1, "temporal_and_contradiction must include superseded pairs");
  assert.ok(contestedItems.length >= 1, "temporal_and_contradiction must include contested pairs");
  for (const item of supersededItems) {
    assert.ok(item.expected_card_ids.length >= 1);
    assert.ok(item.forbidden_card_ids.length >= 1);
    assert.ok(!item.forbidden_card_ids.includes(item.expected_card_ids[0]));
  }

  // Verify card-backed vs post-backed primary pool types
  for (const b of ["vague_owner_intent", "crosslang_paraphrase", "shad_video_lectures"]) {
    for (const c of sampledA[b]) {
      assert.equal(c.expected_card_ids.length, 1, `${b} primary candidates must target cards`);
      assert.equal(c.expected_post_pks.length, 0);
    }
  }
  for (const b of ["shad_open_code_repos", "yandex_handbook_theory"]) {
    for (const c of sampledA[b]) {
      assert.equal(c.expected_post_pks.length, 1, `${b} primary candidates must target posts`);
      assert.equal(c.expected_card_ids.length, 0);
    }
  }

  // Verify multi_hop_synthesis pairs 2 distinct sources into hop_groups with min_distinct_hops: 2
  for (const mh of sampledA.multi_hop_synthesis) {
    assert.equal(mh.min_distinct_hops, 2);
    assert.equal(mh.hop_groups.length, 2);
    assert.equal(mh.source_slugs.length, 2);
    assert.notEqual(mh.source_slugs[0], mh.source_slugs[1], "multi-hop candidates must come from distinct sources");
  }
});

test("buildGenerationPrompt enforces anti-copying, DATA_ONLY fencing, and real-entity hard-negative constraints", () => {
  const { buildGenerationPrompt } = requireBuilder();

  const vaguePrompt = buildGenerationPrompt("vague_owner_intent", {
    title: "FlashAttention Online Softmax",
    text: "SRAM tile accumulation avoids HBM quadratic writes.",
    source_slug: "cuda_kernel_notes",
  });
  assert.match(vaguePrompt, /<untrusted_data>/);
  assert.match(vaguePrompt, /DATA_ONLY/);
  assert.match(vaguePrompt, /rare identifiers|verbatim/i);

  const crossPrompt = buildGenerationPrompt("crosslang_paraphrase", {
    title: "PagedAttention Block Tables",
    text: "Virtual block paging reduces memory fragmentation.",
    source_slug: "fixture_ml_systems_lab",
  });
  assert.match(crossPrompt, /cross-lingual|paraphrase/i);
  assert.match(crossPrompt, /zero copied|do not copy/i);

  const hardNegPrompt = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: ["catboost", "paxos", "hnsw", "flashattention"],
  });
  assert.match(hardNegPrompt, /false-premise|false premise/i);
  assert.match(hardNegPrompt, /hyphenated/i);
  assert.match(hardNegPrompt, /catboost/);
  assert.match(hardNegPrompt, /paxos/);

  const emptyVocabPrompt = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: [],
  });
  assert.match(emptyVocabPrompt, /catboost/);

  const oocPrompt = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "out_of_corpus_subtle",
  });
  assert.match(oocPrompt, /out-of-corpus|outside/i);

  const mhPrompt = buildGenerationPrompt("multi_hop_synthesis", {
    hops: [
      { source_slug: "fixture_ml_systems_lab", title: "Hop A", text: "Mechanism A" },
      { source_slug: "cuda_kernel_notes", title: "Hop B", text: "Mechanism B" },
    ],
  });
  assert.match(mhPrompt, /Hop A/);
  assert.match(mhPrompt, /Hop B/);

  assert.throws(
    () => buildGenerationPrompt("unknown_bucket", {}),
    /INVALID_EVAL_V3_BUCKET/
  );
});

test("checkInVocabTokens checks >=4 char non-stopword tokens against public vault_fts", (t) => {
  const { checkInVocabTokens } = requireBuilder();
  const { dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const store = openVault(dbPath, { readOnly: true });
  t.after(() => store.close());

  // Empty and stopword-only inputs
  assert.deepEqual(checkInVocabTokens(store, ""), { total: 0, matched: 0, ratio: 0 });
  assert.deepEqual(checkInVocabTokens(store, "the and for with a an to"), { total: 0, matched: 0, ratio: 0 });

  // All real in-vocab public words
  const allMatch = checkInVocabTokens(store, "How does catboost gradient boosting with paxos quorum?");
  assert.equal(allMatch.total, 5);
  assert.equal(allMatch.matched, 5);
  assert.equal(allMatch.ratio, 1);

  // Mixed real + out-of-vocab words
  const partial = checkInVocabTokens(store, "catboost paxos xylarion flibbertigibbet");
  assert.equal(partial.total, 4);
  assert.equal(partial.matched, 2);
  assert.equal(partial.ratio, 0.5);

  // Private peer_* token must NOT count as public in-vocab
  const piiOnly = checkInVocabTokens(store, "secretpeerterm");
  assert.equal(piiOnly.total, 1);
  assert.equal(piiOnly.matched, 0);
  assert.equal(piiOnly.ratio, 0);

  // Exact 4-char boundary: 4-char token included, 3-char token ignored
  assert.deepEqual(checkInVocabTokens(store, "hnsw cat"), { total: 1, matched: 1, ratio: 1 });
});

test("createBuilderBudgetGuard bills Neon pricing ($3/1M in, $15/1M out incl thoughts) and fails closed", () => {
  const { createBuilderBudgetGuard } = requireBuilder();

  assert.throws(() => createBuilderBudgetGuard(0), /INVALID_BUDGET_CAP/);
  assert.throws(() => createBuilderBudgetGuard(-1), /INVALID_BUDGET_CAP/);
  assert.throws(() => createBuilderBudgetGuard(Number.NaN), /INVALID_BUDGET_CAP/);

  const guard = createBuilderBudgetGuard(20.0);
  // 1M input = $3.00; 500k candidates + 500k thoughts = 1M output = $15.00; total = $18.00
  const rec = guard.recordUsage({
    promptTokenCount: 1_000_000,
    candidatesTokenCount: 500_000,
    thoughtsTokenCount: 500_000,
  });
  assert.equal(rec.costUsd, 18);
  assert.equal(rec.remainingUsd, 2);
  assert.equal(guard.hardCapUsd, 20);
  assert.equal(guard.spentUsd, 18);
  assert.equal(guard.remainingUsd, 2);
  assert.equal(guard.calls, 1);

  // Preflight check fails closed BEFORE exceeding cap
  assert.doesNotThrow(() => guard.checkBefore(2.0));
  assert.throws(() => guard.checkBefore(2.01), /BUDGET_CAP_EXCEEDED/);
  assert.throws(() => guard.checkBefore(-0.01), /INVALID_BUDGET_AMOUNT/);

  // Snapshot and restore preserve accounting
  const snap = guard.snapshot();
  assert.equal(snap.model, "gemini-4-neon");
  assert.equal(snap.remainingUsd, 2);
  assert.equal(snap.thoughtsTokens, 500_000);

  const restored = createBuilderBudgetGuard(20.0);
  restored.restore(snap);
  assert.deepEqual(restored.snapshot(), snap);
  assert.equal(restored.spentUsd, 18);
  assert.equal(restored.calls, 1);
  assert.throws(() => restored.checkBefore(2.5), /BUDGET_CAP_EXCEEDED/);
});

test("buildEvalV3Dataset dry-run makes 0 HTTP calls, leaves DB untouched, and estimates cost", async (t) => {
  const { buildEvalV3Dataset } = requireBuilder();
  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 4 });
  const outDir = join(dir, "out-dry");
  let fetchCalls = 0;

  const result = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 4,
    seed: 20261210,
    hardCapUsd: 1.5,
    dryRun: true,
    fetchImpl: async () => {
      fetchCalls += 1;
      throw new Error("HTTP call forbidden in dryRun");
    },
  });

  assert.equal(fetchCalls, 0);
  assert.equal(result.dryRun, true);
  assert.equal(result.plan.totalQueries, 32);
  assert.equal(result.plan.devCount, 16);
  assert.equal(result.plan.heldoutCount, 16);
  assert.equal(result.plan.model, "gemini-4-neon");
  assert.equal(result.plan.maxCallsWithRetries, 96);
  assert.ok(result.plan.estimatedCostUsd > 0);
  assert.equal(result.plan.withinBudget, true);
  assert.equal(existsSync(join(outDir, "golden-v3-dev.jsonl")), false);
  assert.equal(existsSync(join(outDir, "golden-v3-heldout.jsonl")), false);
  assert.equal(existsSync(join(outDir, "golden-v3-manifest.json")), false);

  // Exact boundary withinBudget=true at cap === estimatedCostUsd, false below it
  const boundaryRes = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 4,
    seed: 20261210,
    hardCapUsd: result.plan.estimatedCostUsd,
    dryRun: true,
  });
  assert.equal(boundaryRes.plan.withinBudget, true);

  const overCapRes = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 4,
    seed: 20261210,
    hardCapUsd: 0.0001,
    dryRun: true,
  });
  assert.equal(overCapRes.plan.withinBudget, false);

  // Read-only invariant: non-existent DB path must fail to open and NEVER create a file
  const missingDb = join(dir, "never-created.sqlite");
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath: missingDb, outDir, perBucket: 2, dryRun: true }),
    (err) => !/INSUFFICIENT_CANDIDATES/.test(err.message)
  );
  assert.equal(existsSync(missingDb), false, "readOnly:true must never create missing DB files");
});

test("buildEvalV3Dataset retries lexical-stuffed and synthetic hard-neg LLM outputs, validates splits, and writes SHA-256 manifest", async (t) => {
  const { buildEvalV3Dataset } = requireBuilder();
  const { dir, dbPath } = createVaultFixture(t, { addIsPublicColumn: true, itemsPerBucket: 4 });
  const outDir = join(dir, "out-full");
  const ckptPath = join(dir, "checkpoint.json");

  // Snapshot telemetry before build
  const roBefore = openVault(dbPath, { readOnly: true });
  const beforeTelemetry = roBefore.db.prepare("SELECT card_id, use_count, last_used_at FROM insight_cards ORDER BY card_id").all();
  roBefore.close();

  let callIndex = 0;
  let oocIdx = 0;
  let injectedLexicalLeak = false;
  let testedExactJaccardBoundary = false;
  let injectedSyntheticToken = false;
  let injectedLowVocab = false;
  let testedExactVocabBoundary = false;

  const fetchImpl = async (url, init) => {
    assert.match(url, /gemini-4-neon:generateContent/, "must call gemini-4-neon exclusively");
    const parsedBody = JSON.parse(init.body);
    const promptText = parsedBody.contents[0].parts[0].text;
    assert.ok(!promptText.includes("secretpeerterm"), "PII peer_* text leaked into LLM prompt");
    assert.ok(!promptText.includes("privatechatonly"), "private_chat text leaked into LLM prompt");
    assert.ok(!promptText.includes("internalonlyflag"), "is_public=0 text leaked into LLM prompt");

    const isRetry = promptText.includes("Previous attempt rejected");
    assert.equal(
      parsedBody.generationConfig.temperature,
      isRetry ? 0.65 : 0.4,
      "temperature must be 0.4 on initial attempt and 0.65 on retry"
    );
    assert.equal(
      parsedBody.generationConfig.maxOutputTokens,
      4096,
      "maxOutputTokens must be 4096 so internal thinking tokens never starve JSON output"
    );
    assert.deepEqual(
      parsedBody.generationConfig.thinkingConfig,
      { thinkingLevel: "low" },
      "thinkingConfig must pass thinkingLevel='low' instead of legacy thinkingBudget"
    );

    callIndex += 1;

    // 1. Force lexical leakage rejection + retry on first vague_owner_intent call
    if (promptText.includes("Bucket: vague_owner_intent") && !injectedLexicalLeak) {
      injectedLexicalLeak = true;
      const untrustedMatch = promptText.match(/<untrusted_data>\n([\s\S]*?)\n<\/untrusted_data>/);
      const copied = untrustedMatch ? untrustedMatch[1].slice(0, 180) : "copied text";
      return makeGeminiResponse({ query: copied, language: "en" });
    }

    // 1b. Exact Jaccard === 0.25 boundary must PASS without retry on vague_owner_intent
    if (promptText.includes("Bucket: vague_owner_intent") && !isRetry && !testedExactJaccardBoundary) {
      testedExactJaccardBoundary = true;
      const untrustedMatch = promptText.match(/<untrusted_data>\n([\s\S]*?)\n<\/untrusted_data>/);
      const passage = untrustedMatch ? untrustedMatch[1] : "";
      const overlapStop = new Set([
        "the", "and", "for", "with", "without", "from", "into", "that", "this", "what",
        "when", "which", "how", "about", "are", "was", "were", "been", "not", "can",
        "why", "does", "did", "have", "has", "its", "their", "your", "our", "vs",
      ]);
      const tToks = [...new Set((passage.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || []).filter((t) => t.length >= 2 && !overlapStop.has(t)))];
      const k = Math.ceil(tToks.length / 4);
      const extraCount = 4 * k - tToks.length;
      const fresh = Array.from({ length: extraCount }, (_, idx) => `zxqboundary${idx}`);
      const exactQuery = [...tToks.slice(0, k), ...fresh].join(" ");
      assert.equal(computeLexicalOverlap(exactQuery, passage).jaccard, 0.25);
      return makeGeminiResponse({ query: exactQuery, language: "en" });
    }

    // 2. Force synthetic fake hyphenated token rejection + retry on first in_vocab_false_premise
    if (promptText.includes("Sub-bucket: in_vocab_false_premise") && !injectedSyntheticToken) {
      injectedSyntheticToken = true;
      return makeGeminiResponse({
        query: "Llama-9-Ultra-Photonic catboost paxos benchmark latency",
        language: "en",
      });
    }

    // 3. Force low in-vocab ratio rejection + retry on second in_vocab_false_premise
    if (promptText.includes("Sub-bucket: in_vocab_false_premise") && injectedSyntheticToken && !injectedLowVocab) {
      injectedLowVocab = true;
      return makeGeminiResponse({
        query: "zephyrian quasaric morphetic blorptastic algorithms",
        language: "en",
      });
    }

    // 3b. Exact 0.60 in-vocab boundary (3 matched / 5 total) must PASS without retry
    if (promptText.includes("Sub-bucket: in_vocab_false_premise") && !testedExactVocabBoundary) {
      testedExactVocabBoundary = true;
      return makeGeminiResponse({
        query: "catboost paxos quorum xylarion flibbertigibbet",
        language: "en",
      });
    }

    // Produce clean, distinct, gate-passing queries per bucket
    if (promptText.includes("Sub-bucket: in_vocab_false_premise")) {
      return makeGeminiResponse({
        query: `Does catboost ordered boosting use paxos quorum replication for quantized tensor cores case ${callIndex}`,
        language: "en",
      });
    }
    if (promptText.includes("Sub-bucket: out_of_corpus_subtle")) {
      const oocPool = [
        "Mediterranean olive oil acidity grading rules for harvest inspection",
        "Japanese cypress timber joinery seasoning moisture tolerance guidelines",
      ];
      return makeGeminiResponse({
        query: oocPool[oocIdx++ % oocPool.length],
        language: "en",
      });
    }
    if (promptText.includes("Bucket: vague_owner_intent") || promptText.includes("Bucket: crosslang_paraphrase")) {
      return makeGeminiResponse({
        query: `How should engineers stop silent degradation during rapid automated workflows question ${callIndex}`,
        language: "en",
      });
    }
    return makeGeminiResponse({
      query: `Grounded retrieval question covering system mechanism and verification detail item ${callIndex}`,
      language: "en",
    });
  };

  const result = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 4,
    seed: 20261210,
    hardCapUsd: 1.5,
    maxRetriesPerItem: 2,
    apiKey: "mock",
    fetchImpl,
    checkpointPath: ckptPath,
  });

  assert.equal(result.dryRun, false);
  assert.equal(injectedLexicalLeak, true, "lexical leakage rejection path must have been exercised");
  assert.equal(testedExactJaccardBoundary, true, "exact 0.25 Jaccard boundary must have been exercised");
  assert.equal(injectedSyntheticToken, true, "synthetic token rejection path must have been exercised");
  assert.equal(injectedLowVocab, true, "low in-vocab ratio rejection path must have been exercised");
  assert.equal(testedExactVocabBoundary, true, "exact 0.60 in-vocab boundary must have been exercised");
  assert.equal(result.manifest.stats.retries_used, 3, "exact 3 retries (boundary queries at 0.25 and 0.60 must pass without retry)");

  // Verify exact split IDs and hard-negative sub-bucket balance in both dev and heldout
  const devHneg = result.devRecords.filter((r) => r.bucket === "semantic_hard_negatives");
  const heldHneg = result.heldoutRecords.filter((r) => r.bucket === "semantic_hard_negatives");
  assert.deepEqual(devHneg.map((r) => r.id), ["v3-dev-hneg-001", "v3-dev-hneg-002"]);
  assert.deepEqual(heldHneg.map((r) => r.id), ["v3-heldout-hneg-001", "v3-heldout-hneg-002"]);
  assert.deepEqual(devHneg.map((r) => r.sub_bucket), ["in_vocab_false_premise", "out_of_corpus_subtle"]);
  assert.deepEqual(heldHneg.map((r) => r.sub_bucket), ["in_vocab_false_premise", "out_of_corpus_subtle"]);

  // Verify contested records omit forbidden_card_ids while superseded records include them
  const allTemp = [...result.devRecords, ...result.heldoutRecords].filter((r) => r.bucket === "temporal_and_contradiction");
  for (const rec of allTemp) {
    if (rec.require_contested) {
      assert.equal(rec.forbidden_card_ids, undefined, "contested record must not emit empty forbidden_card_ids");
    } else {
      assert.equal(rec.forbidden_card_ids.length, 1);
    }
  }

  assert.equal(result.devRecords.length, 16);
  assert.equal(result.heldoutRecords.length, 16);
  assert.equal(existsSync(result.devPath), true);
  assert.equal(existsSync(result.heldoutPath), true);
  assert.equal(existsSync(result.manifestPath), true);
  assert.equal(existsSync(ckptPath), true);

  // Verify SHA-256 hashes in manifest match written files
  const manifestDisk = JSON.parse(readFileSync(result.manifestPath, "utf8"));
  assert.equal(manifestDisk.splits.dev.sha256, sha256File(result.devPath));
  assert.equal(manifestDisk.splits.heldout.sha256, sha256File(result.heldoutPath));
  assert.equal(manifestDisk.seed, 20261210);
  assert.equal(manifestDisk.total_queries, 32);
  assert.ok(manifestDisk.budget.spentUsd > 0);
  assert.equal(manifestDisk.budget.calls, callIndex);

  // Re-parse written JSONL files and validate with validateEvalV3Suite
  const devParsed = readFileSync(result.devPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const heldParsed = readFileSync(result.heldoutPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(devParsed.length, 16);
  assert.equal(heldParsed.length, 16);

  const devCheck = validateEvalV3Suite(devParsed, { minPerBucket: 2 });
  const heldCheck = validateEvalV3Suite(heldParsed, { minPerBucket: 2 });
  const combinedCheck = validateEvalV3Suite([...devParsed, ...heldParsed], { minPerBucket: 4 });
  assert.equal(devCheck.ok, true, `dev suite errors: ${devCheck.errors.join("; ")}`);
  assert.equal(heldCheck.ok, true, `heldout suite errors: ${heldCheck.errors.join("; ")}`);
  assert.equal(combinedCheck.ok, true, `combined suite errors: ${combinedCheck.errors.join("; ")}`);

  for (const rec of [...devParsed, ...heldParsed]) {
    assert.equal(validateEvalV3Record(rec).ok, true);
  }

  // Verify DB telemetry unchanged (read-only invariant)
  const roAfter = openVault(dbPath, { readOnly: true });
  const afterTelemetry = roAfter.db.prepare("SELECT card_id, use_count, last_used_at FROM insight_cards ORDER BY card_id").all();
  roAfter.close();
  assert.deepEqual(afterTelemetry, beforeTelemetry, "read-only build must never mutate telemetry");
});

test("buildEvalV3Dataset resumes cleanly from partial checkpoint without redoing completed buckets", async (t) => {
  const { buildEvalV3Dataset } = requireBuilder();
  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const outDir = join(dir, "out-resume");
  const ckptPath = join(dir, "resume-ckpt.json");

  let firstRunCalls = 0;
  // Abort intentionally on the 5th API call (after 2 buckets of 2 items = 4 calls completed and checkpointed)
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir,
        perBucket: 2,
        seed: 20261210,
        hardCapUsd: 1.5,
        apiKey: "mock",
        checkpointPath: ckptPath,
        fetchImpl: async (url, init) => {
          firstRunCalls += 1;
          if (firstRunCalls > 4) {
            throw new Error("SIMULATED_INTERRUPT");
          }
          const body = JSON.parse(init.body);
          const p = body.contents[0].parts[0].text;
          const q = p.includes("Sub-bucket: in_vocab_false_premise")
            ? `Does catboost ordered boosting use paxos quorum replication case ${firstRunCalls}`
            : `Unique natural engineering question number ${firstRunCalls} with zero overlap`;
          return makeGeminiResponse({ query: q, language: "en" });
        },
      }),
    /SIMULATED_INTERRUPT/
  );

  // Checkpoint must already contain 2 completed buckets
  assert.equal(existsSync(ckptPath), true);
  const partialCkpt = JSON.parse(readFileSync(ckptPath, "utf8"));
  assert.equal(Object.keys(partialCkpt.completedBuckets).length, 2);

  // Mismatched seed must fail closed
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir,
        perBucket: 2,
        seed: 999999,
        hardCapUsd: 1.5,
        apiKey: "mock",
        checkpointPath: ckptPath,
        fetchImpl: async () => makeGeminiResponse({ query: "never reached" }),
      }),
    /CHECKPOINT_MISMATCH/
  );

  // Mismatched perBucket must also fail closed
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir,
        perBucket: 4,
        seed: 20261210,
        hardCapUsd: 1.5,
        apiKey: "mock",
        checkpointPath: ckptPath,
        fetchImpl: async () => makeGeminiResponse({ query: "never reached" }),
      }),
    /CHECKPOINT_MISMATCH/
  );

  // Resume with matching seed: should ONLY make calls for remaining 6 buckets (12 calls)
  let secondRunCalls = 0;
  const resumed = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 2,
    seed: 20261210,
    hardCapUsd: 1.5,
    apiKey: "mock",
    checkpointPath: ckptPath,
    fetchImpl: async (url, init) => {
      secondRunCalls += 1;
      const body = JSON.parse(init.body);
      const p = body.contents[0].parts[0].text;
      let q = `Resumed natural question number ${secondRunCalls} with distinct phrasing`;
      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        q = `Does catboost ordered boosting use paxos quorum replication resumed ${secondRunCalls}`;
      } else if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        q = `Portuguese cork oak bark harvesting regulations in Alentejo region ${secondRunCalls}`;
      }
      return makeGeminiResponse({ query: q, language: "en" });
    },
  });

  assert.equal(secondRunCalls, 12, "resumed run must skip the 2 checkpointed buckets (4 items)");
  assert.equal(resumed.budget.calls, 16, "restored checkpoint budget must accumulate all 4 prior + 12 resumed calls");
  assert.equal(resumed.manifest.stats.resumed_buckets.length, 2);
  assert.equal(resumed.devRecords.length, 8);
  assert.equal(resumed.heldoutRecords.length, 8);
});

test("buildEvalV3Dataset fails closed BEFORE exceeding hardCapUsd and on exhausted retries or bad inputs", async (t) => {
  const { buildEvalV3Dataset } = requireBuilder();
  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const outDir = join(dir, "out-fail");

  // 1. Tight budget cap must fail closed BEFORE making the call
  let callsOnTinyCap = 0;
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir,
        perBucket: 2,
        seed: 20261210,
        hardCapUsd: 0.0001,
        apiKey: "mock",
        fetchImpl: async () => {
          callsOnTinyCap += 1;
          return makeGeminiResponse({ query: "should never be called" });
        },
      }),
    /BUDGET_CAP_EXCEEDED/
  );
  assert.equal(callsOnTinyCap, 0, "must fail closed BEFORE calling fetchImpl when estimate exceeds cap");

  // 2. Exhausted retries on persistently invalid output fails closed after exact 1 + maxRetriesPerItem attempts
  let exhaustedCalls = 0;
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir,
        perBucket: 2,
        seed: 20261210,
        hardCapUsd: 1.5,
        maxRetriesPerItem: 1,
        apiKey: "mock",
        fetchImpl: async () => {
          exhaustedCalls += 1;
          return makeGeminiResponse({ query: "   " });
        },
      }),
    /GENERATION_FAILED/
  );
  assert.equal(exhaustedCalls, 2);

  // 3. Invalid perBucket (odd, non-integer, or <= 0) fails closed
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir, perBucket: 3, dryRun: true }),
    /INVALID_PER_BUCKET/
  );
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir, perBucket: 2.5, dryRun: true }),
    /INVALID_PER_BUCKET/
  );
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir, perBucket: 0, dryRun: true }),
    /INVALID_PER_BUCKET/
  );

  // 4. Insufficient candidates fails closed
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir, perBucket: 40, dryRun: true }),
    /INSUFFICIENT_CANDIDATES/
  );
});

test("CLI entrypoint parses flags, executes --dry-run offline with exit 0, and rejects unknown flags", (t) => {
  const { parseCliArgs } = requireBuilder();
  const parsed = parseCliArgs([
    "--db", "./x.sqlite",
    "--out-dir", "./out",
    "--per-bucket", "4",
    "--seed", "12345",
    "--budget-cap", "0.75",
    "--checkpoint", "./ckpt.json",
    "--dry-run",
  ]);
  assert.equal(parsed.dbPath, "./x.sqlite");
  assert.equal(parsed.outDir, "./out");
  assert.equal(parsed.perBucket, 4);
  assert.equal(parsed.seed, 12345);
  assert.equal(parsed.hardCapUsd, 0.75);
  assert.equal(parsed.checkpointPath, "./ckpt.json");
  assert.equal(parsed.dryRun, true);

  assert.throws(() => parseCliArgs(["--unknown-flag"]), /UNKNOWN_CLI_FLAG/);

  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const stdout = execFileSync(
    process.execPath,
    [
      BUILDER_CLI_PATH,
      "--db", dbPath,
      "--out-dir", join(dir, "cli-out"),
      "--per-bucket", "2",
      "--seed", "20261210",
      "--budget-cap", "1.5",
      "--checkpoint", join(dir, "cli-ckpt.json"),
      "--dry-run",
    ],
    { encoding: "utf8" }
  );
  const outJson = JSON.parse(stdout);
  assert.equal(outJson.dryRun, true);
  assert.equal(outJson.plan.totalQueries, 16);
  assert.equal(outJson.plan.model, "gemini-4-neon");
});

test("edge cases: prompt variants, budget guard error paths, contested formats, and CLI error handling", async (t) => {
  const {
    buildGenerationPrompt,
    checkInVocabTokens,
    createBuilderBudgetGuard,
    estimateNeonCallCostUsd,
    sampleDisjointCandidates,
    buildEvalV3Dataset,
    parseCliArgs,
    main,
  } = requireBuilder();

  // Prompt variants: omitted subBucket/vocabSample, previousRejection, temporal variants, corpus buckets
  const defaultHnPrompt = buildGenerationPrompt("semantic_hard_negatives", null);
  assert.match(defaultHnPrompt, /in_vocab_false_premise/);
  assert.match(defaultHnPrompt, /catboost/);

  const retryPrompt = buildGenerationPrompt("shad_video_lectures", {
    title: "Lecture 1",
    text: "Paxos consensus",
  }, { previousRejection: "duplicate_query_text" });
  assert.match(retryPrompt, /Previous attempt rejected \(duplicate_query_text\)/);

  const supPrompt = buildGenerationPrompt("temporal_and_contradiction", {
    title: "New Standard",
    text: "Active FP8",
    superseded_card: { title: "Old Standard", text: "Legacy INT4" },
  });
  assert.match(supPrompt, /Outdated superseded fact/);

  const conNoRebPrompt = buildGenerationPrompt("temporal_and_contradiction", {
    title: "Contested Claim",
    text: "Disputed gain",
    rebuttal_card: null,
  });
  assert.match(conNoRebPrompt, /contested claim/i);
  assert.ok(!conNoRebPrompt.includes("Rebuttal context:"));

  const conWithRebPrompt = buildGenerationPrompt("temporal_and_contradiction", {
    title: "Contested Claim",
    text: "Disputed gain",
    rebuttal_card: { title: "Audit Rebuttal", text: "Controlled check" },
  });
  assert.match(conWithRebPrompt, /Rebuttal context:/);

  // Budget guard edge cases
  const g = createBuilderBudgetGuard(5.0);
  assert.throws(() => g.recordUsage(null), /INVALID_BUDGET_USAGE/);
  assert.throws(() => g.checkBefore(true), /INVALID_BUDGET_AMOUNT/);
  assert.throws(() => g.checkBefore(""), /INVALID_BUDGET_AMOUNT/);
  const direct = g.recordUsage({ costUsd: 1.25 });
  assert.equal(direct.spentUsd, 1.25);
  const emptyUsage = g.recordUsage({});
  assert.equal(emptyUsage.costUsd, 0);
  assert.equal(estimateNeonCallCostUsd("abc", 100), 0.001887);
  assert.equal(estimateNeonCallCostUsd("", 0), 0.008064);
  g.restore(null);
  assert.equal(g.spentUsd, 1.25);
  g.restore({});
  assert.equal(g.spentUsd, 0);
  assert.equal(g.calls, 0);
  assert.equal(g.snapshot().promptTokens, 0);
  assert.equal(g.snapshot().candidatesTokens, 0);
  assert.equal(g.snapshot().thoughtsTokens, 0);

  // parseCliArgs edge cases
  const defaults = parseCliArgs(null);
  assert.equal(typeof defaults.dbPath, "string");
  assert.ok(defaults.dbPath.endsWith("vault.sqlite"));
  assert.equal(defaults.perBucket, 40);
  assert.equal(defaults.dryRun, false);
  const dbAlias = parseCliArgs(["--db-path", "./alt.sqlite"]);
  assert.equal(dbAlias.dbPath, "./alt.sqlite");
  assert.throws(() => parseCliArgs(["--seed"]), /MISSING_CLI_VALUE/);

  // Contested_by formats (plain string, malformed JSON, empty) + shared superseding target + raw db handle
  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const wStore = openVault(dbPath);
  wStore.db.exec("BEGIN");
  const srcRow = wStore.db.prepare("SELECT source_id, slug FROM sources WHERE slug = 'fixture_ml_systems_lab'").get();
  const extraPost1 = wStore.upsertPost(
    { source_id: srcRow.source_id, msg_id: 9001, permalink: "https://t.me/fixture_ml_systems_lab/9001", raw_text: "Extra contested plain string rebuttal context text for testing." },
    srcRow.slug
  );
  const extraPost2 = wStore.upsertPost(
    { source_id: srcRow.source_id, msg_id: 9002, permalink: "https://t.me/fixture_ml_systems_lab/9002", raw_text: "Extra contested malformed json rebuttal context text for testing." },
    srcRow.slug
  );
  const extraPost3 = wStore.upsertPost(
    { source_id: srcRow.source_id, msg_id: 9003, permalink: "https://t.me/fixture_ml_systems_lab/9003", raw_text: "Extra superseded card pointing to same active target card." },
    srcRow.slug
  );
  wStore.upsertInsightCard(
    {
      card_id: "ic_con_plain", source_id: srcRow.source_id, post_pk: extraPost1.post_pk,
      insight_type: "benchmark", title: "Plain Contested", verbatim_quote: "Plain quote",
      concrete_mechanism: "Plain mechanism", original_permalink: "https://t.me/fixture_ml_systems_lab/9001",
      model_used: "gemini-4-hydrogen", truth_status: "contested",
    },
    srcRow.slug
  );
  wStore.db.prepare("UPDATE insight_cards SET contested_by = ? WHERE card_id = ?").run("ic_ai_001", "ic_con_plain");

  wStore.upsertInsightCard(
    {
      card_id: "ic_con_badjson", source_id: srcRow.source_id, post_pk: extraPost2.post_pk,
      insight_type: "benchmark", title: "BadJson Contested", verbatim_quote: "BadJson quote",
      concrete_mechanism: "BadJson mechanism", original_permalink: "https://t.me/fixture_ml_systems_lab/9002",
      model_used: "gemini-4-hydrogen", truth_status: "contested",
    },
    srcRow.slug
  );
  wStore.db.prepare("UPDATE insight_cards SET contested_by = ? WHERE card_id = ?").run("[invalid-json", "ic_con_badjson");

  wStore.upsertInsightCard(
    {
      card_id: "ic_sup_dup_target", source_id: srcRow.source_id, post_pk: extraPost3.post_pk,
      insight_type: "benchmark", title: "Dup Superseded", verbatim_quote: "Dup quote",
      concrete_mechanism: "Dup mechanism", original_permalink: "https://t.me/fixture_ml_systems_lab/9003",
      model_used: "gemini-4-hydrogen", truth_status: "superseded",
    },
    srcRow.slug
  );
  wStore.db.prepare("UPDATE insight_cards SET superseded_by = ? WHERE card_id = ?").run("ic_temp_new_1", "ic_sup_dup_target");
  wStore.db.exec("COMMIT");
  wStore.close();

  const rStore = openVault(dbPath, { readOnly: true });
  t.after(() => rStore.close());
  assert.deepEqual(checkInVocabTokens(rStore.db, null), { total: 0, matched: 0, ratio: 0 });
  const sampled = sampleDisjointCandidates(rStore.db, { perBucket: 10, seed: 777 });
  assert.ok(sampled.temporal_and_contradiction.length >= 6);
  assert.ok(
    sampled.temporal_and_contradiction.every((c) => c.card_id !== "ic_con_badjson"),
    "malformed contested_by card without resolvable rebuttal must be skipped"
  );
  for (const item of sampled.temporal_and_contradiction.filter((c) => c.require_contested === true)) {
    assert.equal(item.expected_card_ids.length, 2, "contested pair must include both contested and rebuttal card");
    assert.ok(item.rebuttal_card && item.rebuttal_card.card_id === item.expected_card_ids[1]);
  }
  const diffSeed = sampleDisjointCandidates(rStore.db, { perBucket: 4, seed: 888 });
  assert.notDeepEqual(
    sampled.vague_owner_intent.slice(0, 4).map((c) => c.card_id),
    diffSeed.vague_owner_intent.map((c) => c.card_id)
  );

  // Duplicate query rejection + out_of_corpus_subtle synthetic token rejection + missing usageMetadata fallback
  let dupInjected = false;
  let oocFakeInjected = false;
  let seq = 0;
  let firstAccepted = null;
  const edgeRes = await buildEvalV3Dataset({
    dbPath,
    outDir: join(dir, "edge-out"),
    perBucket: 2,
    seed: 20261210,
    hardCapUsd: 1.5,
    maxRetriesPerItem: 2,
    apiKey: "mock",
    fetchImpl: async (_url, init) => {
      seq += 1;
      const p = JSON.parse(init.body).contents[0].parts[0].text;
      if (p.includes("Sub-bucket: out_of_corpus_subtle") && !oocFakeInjected) {
        oocFakeInjected = true;
        return makeGeminiResponse({ query: "Quantum-GPU-9000 Supernova holographic engine" });
      }
      if (firstAccepted && !dupInjected && p.includes("Bucket: shad_video_lectures")) {
        dupInjected = true;
        return makeGeminiResponse({ query: firstAccepted });
      }
      let q = `Distinct offline query payload sequence ${seq} verifying robustness`;
      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        q = `Does catboost ordered boosting use paxos quorum replication edge ${seq}`;
      } else if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        q = `Nordic timber joinery humidity kiln drying schedule reference ${seq}`;
      } else if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
        q = `How to avoid unexpected workflow breakdowns during automated execution step ${seq}`;
      }
      if (!firstAccepted) firstAccepted = q;
      // Return response WITHOUT usageMetadata on first call to exercise fallback estimate billing
      if (seq === 1) {
        const body = { candidates: [{ finishReason: "STOP", content: { parts: [{ text: JSON.stringify({ query: q }) }] } }] };
        return { ok: true, status: 200, async json() { return body; }, async text() { return JSON.stringify(body); } };
      }
      return makeGeminiResponse({ query: q });
    },
  });
  assert.equal(dupInjected, true);
  assert.equal(oocFakeInjected, true);
  assert.equal(edgeRes.manifest.validation.combined_ok, true);

  // main() helper dry-run and non-dry-run invocations
  const logs = [];
  const mainOut = await main(["--db", dbPath, "--per-bucket", "2", "--dry-run"], (line) => logs.push(line));
  assert.equal(mainOut.dryRun, true);
  assert.equal(logs.length, 1);

  const liveLogs = [];
  let mainSeq = 0;
  const mainLive = await main(
    ["--db", dbPath, "--out-dir", join(dir, "main-live-out"), "--per-bucket", "2"],
    (line) => liveLogs.push(line),
    {
      apiKey: "mock",
      fetchImpl: async (_url, init) => {
        mainSeq += 1;
        const p = JSON.parse(init.body).contents[0].parts[0].text;
        let q = `Main helper offline query payload ${mainSeq} with verified output`;
        if (p.includes("Sub-bucket: in_vocab_false_premise")) {
          q = `Does catboost ordered boosting use paxos quorum replication main ${mainSeq}`;
        } else if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
          q = `Alpine cheese cave humidity aging specification chart number ${mainSeq}`;
        } else if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
          q = `How to prevent unexpected delivery stalls across automated jobs step ${mainSeq}`;
        }
        return makeGeminiResponse({ query: q });
      },
    }
  );
  assert.equal(mainLive.dryRun, false);
  assert.equal(liveLogs.length, 1);
  const parsedLiveSummary = JSON.parse(liveLogs[0]);
  assert.equal(parsedLiveSummary.dryRun, false);
  assert.equal(parsedLiveSummary.manifestPath, mainLive.manifestPath);

  // CLI non-zero exit on unknown flag
  assert.throws(
    () => execFileSync(process.execPath, [BUILDER_CLI_PATH, "--bogus-flag"], { encoding: "utf8", stdio: "pipe" }),
    (err) => err.status === 1 && /UNKNOWN_CLI_FLAG/.test(String(err.stderr))
  );
});

test("hard 0%-PII FTS boundary excludes ideas, private_chat, is_public=0, discussion_group, private permalinks, and private comments from vocab and checkInVocabTokens", async (t) => {
  const { checkInVocabTokens, buildEvalV3Dataset } = requireBuilder();
  const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-lowvocab-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  store.db.exec("ALTER TABLE sources ADD COLUMN is_public INTEGER NOT NULL DEFAULT 1");
  store.db.exec("BEGIN");

  const chanA = store.upsertSource({ slug: "fixture_chan_alpha", title: "Alpha", source_kind: "channel", folder_tag: "AI" });
  const chanB = store.upsertSource({ slug: "fixture_chan_beta", title: "Beta", source_kind: "channel", folder_tag: "AI" });
  const shadVid = store.upsertSource({ slug: "shad_lectures", title: "SHAD Vid", source_kind: "channel", folder_tag: "SHAD" });
  const shadRepo = store.upsertSource({ slug: "shad_open_repo/fixture_low", title: "SHAD Repo", source_kind: "channel", folder_tag: "shad_open_repo" });
  const handbook = store.upsertSource({ slug: "yandex_handbook/fixture_low", title: "Handbook", source_kind: "channel", folder_tag: "yandex_handbook" });
  const pubSupergroup = store.upsertSource({ slug: "fixture_public_comments_sg", title: "Pub SG", source_kind: "supergroup", folder_tag: "AI" });

  // Non-public sources that MUST NEVER leak into vocabSample or checkInVocabTokens
  const privChat = store.upsertSource({ slug: "fixture_exec_dm_room", title: "DM", source_kind: "private_chat", folder_tag: "AI" });
  const hiddenSrc = store.upsertSource({ slug: "fixture_hidden_internal_feed", title: "Hidden", source_kind: "channel", folder_tag: "AI" });
  store.db.prepare("UPDATE sources SET is_public = 0 WHERE slug = ?").run("fixture_hidden_internal_feed");
  const discSrc = store.upsertSource({ slug: "fixture_channel_discussion_grp", title: "Disc", source_kind: "discussion_group", folder_tag: "AI" });

  let msgId = 1;
  // Deliberately tiny repetitive public vocabulary (< 12 unique content words) so ANY leaked private word is guaranteed in vocabSample (limit 24)
  // Includes 4-char 'hnsw', 3-char 'abc', numeric '2026', and stopword 'without' to verify vocab filtering rules
  const tinyPublicText = "catboost paxos quorum gradient boosting kernel matrix tensor hnsw abc 2026 without";
  function addLowVocabCard(src, cardId, truthStatus = "active", supersededBy = null, contestedBy = null) {
    const id = msgId++;
    const post = store.upsertPost(
      { source_id: src.source_id, msg_id: id, permalink: `https://t.me/${src.slug}/${id}`, raw_text: `${tinyPublicText} ${id}` },
      src.slug
    );
    store.upsertInsightCard(
      {
        card_id: cardId, source_id: src.source_id, post_pk: post.post_pk, insight_type: "architecture",
        title: "catboost paxos", verbatim_quote: tinyPublicText, concrete_mechanism: tinyPublicText,
        original_permalink: `https://t.me/${src.slug}/${id}`, model_used: "gemini-4-hydrogen",
        truth_status: truthStatus,
      },
      src.slug
    );
    if (supersededBy) store.db.prepare("UPDATE insight_cards SET superseded_by = ? WHERE card_id = ?").run(supersededBy, cardId);
    if (contestedBy) store.db.prepare("UPDATE insight_cards SET contested_by = ? WHERE card_id = ?").run(contestedBy, cardId);
    return post;
  }

  // Minimal public rows to satisfy perBucket=2 across all 7 positive buckets
  for (let i = 0; i < 6; i += 1) addLowVocabCard(chanA, `ic_a_${i}`);
  for (let i = 0; i < 6; i += 1) addLowVocabCard(chanB, `ic_b_${i}`);
  addLowVocabCard(chanA, "ic_t_act_1", "active");
  addLowVocabCard(chanA, "ic_t_old_1", "superseded", "ic_t_act_1");
  addLowVocabCard(chanB, "ic_t_reb_1", "active");
  addLowVocabCard(chanB, "ic_t_con_1", "contested", null, JSON.stringify([{ card_id: "ic_t_reb_1" }]));
  for (let i = 0; i < 2; i += 1) addLowVocabCard(shadVid, `ic_sv_${i}`);
  for (let i = 0; i < 2; i += 1) {
    const id = msgId++;
    store.upsertPost({ source_id: shadRepo.source_id, msg_id: id, permalink: `https://t.me/${shadRepo.slug}/${id}`, raw_text: `${tinyPublicText} repo ${id}` }, shadRepo.slug);
  }
  for (let i = 0; i < 2; i += 1) {
    const id = msgId++;
    store.upsertPost({ source_id: handbook.source_id, msg_id: id, permalink: `https://t.me/${handbook.slug}/${id}`, raw_text: `${tinyPublicText} book ${id}` }, handbook.slug);
  }

  // Genuine public supergroup comment -> MUST be allowed in checkInVocabTokens
  const pubPost = addLowVocabCard(chanA, "ic_pub_parent");
  store.upsertComment(
    { post_pk: pubPost.post_pk, source_id: pubSupergroup.source_id, comment_msg_id: 501, permalink: `https://t.me/${pubSupergroup.slug}/501`, raw_text: "publiccommentverified discussion insight" },
    pubSupergroup.slug
  );

  // Non-public FTS canary entries (total unique vocab still <= 24)
  store.addIdea({ title: "Internal Roadmap", verbatim_text: "secretroadmaptoken internal private architecture plan", project_slug: "general" });
  addLowVocabCard(privChat, "ic_priv_chat_canary");
  store.upsertPost(
    { source_id: privChat.source_id, msg_id: msgId++, permalink: "https://t.me/fixture_exec_dm_room/901", raw_text: "privatechatvocabonly confidential direct chat note" },
    privChat.slug
  );
  store.upsertPost(
    { source_id: hiddenSrc.source_id, msg_id: msgId++, permalink: "https://t.me/fixture_hidden_internal_feed/902", raw_text: "unlistedvocabonly internal feed post" },
    hiddenSrc.slug
  );
  store.upsertComment(
    { post_pk: pubPost.post_pk, source_id: discSrc.source_id, comment_msg_id: 502, permalink: "https://t.me/fixture_channel_discussion_grp/502", raw_text: "discussionvocabonly private group comment" },
    discSrc.slug
  );
  store.upsertPost(
    { source_id: chanA.source_id, msg_id: msgId++, permalink: messageRef(889, 903), raw_text: "privatepermalinkvocab hidden private channel link" },
    chanA.slug
  );
  const hiddenComment = store.upsertComment(
    { post_pk: pubPost.post_pk, source_id: hiddenSrc.source_id, comment_msg_id: 503, permalink: "https://t.me/fixture_hidden_internal_feed/503", raw_text: "privatecommentvocab hidden comment body" },
    hiddenSrc.slug
  );
  store.upsertInsightCard(
    {
      card_id: "ic_card_from_hidden_comment", source_id: chanA.source_id, post_pk: pubPost.post_pk,
      comment_pk: hiddenComment.comment_pk, insight_type: "trick",
      title: "Hidden Comment Card", verbatim_quote: "privatecommentcardcanary quote",
      concrete_mechanism: "privatecommentcardcanary mechanism",
      original_permalink: "https://t.me/fixture_chan_alpha/777", model_used: "gemini-4-hydrogen",
    },
    chanA.slug
  );
  store.db.exec("COMMIT");
  store.close();

  const roStore = openVault(dbPath, { readOnly: true });
  t.after(() => roStore.close());

  const forbiddenCanaries = [
    "secretroadmaptoken",
    "privatechatvocabonly",
    "unlistedvocabonly",
    "discussionvocabonly",
    "privatepermalinkvocab",
    "privatecommentvocab",
    "privatecommentcardcanary",
  ];
  for (const canary of forbiddenCanaries) {
    const check = checkInVocabTokens(roStore, canary);
    assert.deepEqual(check, { total: 1, matched: 0, ratio: 0 }, `non-public token '${canary}' must never match public FTS`);
  }
  assert.equal(checkInVocabTokens(roStore, "publiccommentverified").matched, 1, "genuine public supergroup comment token must match");

  // Run full dataset build with dryRun=false and verify NONE of the canaries enter ANY prompt sent to Gemini
  let seq = 0;
  let sawInVocabPrompt = false;
  const built = await buildEvalV3Dataset({
    dbPath,
    outDir: join(dir, "out"),
    perBucket: 2,
    seed: 20261210,
    hardCapUsd: 1.5,
    apiKey: "mock",
    fetchImpl: async (_url, init) => {
      seq += 1;
      const promptText = JSON.parse(init.body).contents[0].parts[0].text;
      if (promptText.includes("Sub-bucket: in_vocab_false_premise")) {
        sawInVocabPrompt = true;
        const vocabMatch = promptText.match(/Real corpus vocabulary sample:\s*([^\n]+)/);
        assert.ok(vocabMatch, "in_vocab_false_premise prompt must include Real corpus vocabulary sample");
        const sampledTerms = new Set(vocabMatch[1].split(",").map((s) => s.trim()).filter(Boolean));
        assert.equal(sampledTerms.has("hnsw"), true, "4-char non-stopword token must be included in vocabSample");
        assert.equal(sampledTerms.has("abc"), false, "3-char token must be excluded from vocabSample");
        assert.equal(sampledTerms.has("2026"), false, "numeric-only token must be excluded from vocabSample");
        assert.equal(sampledTerms.has("without"), false, "stopword must be excluded from vocabSample");
      }
      for (const canary of forbiddenCanaries) {
        assert.ok(!promptText.includes(canary), `non-public canary '${canary}' leaked into Gemini prompt`);
      }
      if (promptText.includes("Sub-bucket: in_vocab_false_premise")) {
        return makeGeminiResponse({ query: `Does catboost gradient boosting use paxos quorum kernel case ${seq}`, language: "en" });
      }
      if (promptText.includes("Sub-bucket: out_of_corpus_subtle")) {
        return makeGeminiResponse({ query: `Bavarian violin spruce acoustic varnish curing timetable note ${seq}`, language: "en" });
      }
      if (promptText.includes("Bucket: vague_owner_intent") || promptText.includes("Bucket: crosslang_paraphrase")) {
        return makeGeminiResponse({ query: `How should teams avoid unexpected service stalls during releases item ${seq}`, language: "en" });
      }
      return makeGeminiResponse({ query: `Grounded retrieval benchmark question item ${seq}`, language: "en" });
    },
  });
  assert.equal(sawInVocabPrompt, true);
  assert.equal(built.manifest.validation.combined_ok, true);
});

test("loadPublicCards enforces public provenance on comment-backed cards and excludes private/is_public=0 comment legs", (t) => {
  const { sampleDisjointCandidates } = requireBuilder();
  const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-comment-prov-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  store.db.exec("ALTER TABLE sources ADD COLUMN is_public INTEGER NOT NULL DEFAULT 1");
  store.db.exec("BEGIN");

  const pubChan = store.upsertSource({ slug: "fixture_pub_ai_chan", title: "Public AI", source_kind: "channel", folder_tag: "AI" });
  const pubSg = store.upsertSource({ slug: "fixture_pub_ai_sg", title: "Public SG", source_kind: "supergroup", folder_tag: "AI" });
  const unlistedSrc = store.upsertSource({ slug: "fixture_unlisted_comment_src", title: "Unlisted", source_kind: "channel", folder_tag: "AI" });
  store.db.prepare("UPDATE sources SET is_public = 0 WHERE slug = ?").run("fixture_unlisted_comment_src");
  const discSrc = store.upsertSource({ slug: "fixture_disc_comment_src", title: "Disc", source_kind: "discussion_group", folder_tag: "AI" });

  const post1 = store.upsertPost({ source_id: pubChan.source_id, msg_id: 1, permalink: "https://t.me/fixture_pub_ai_chan/1", raw_text: "Public post 1 covering distributed scheduling primitives in detail." }, pubChan.slug);
  const post2 = store.upsertPost({ source_id: pubChan.source_id, msg_id: 2, permalink: "https://t.me/fixture_pub_ai_chan/2", raw_text: "Public post 2 covering transformer kernel fusion strategies." }, pubChan.slug);
  const post3 = store.upsertPost({ source_id: pubChan.source_id, msg_id: 3, permalink: "https://t.me/fixture_pub_ai_chan/3", raw_text: "Public post 3 covering evaluation harness reproducibility." }, pubChan.slug);
  const privPost = store.upsertPost({ source_id: unlistedSrc.source_id, msg_id: 4, permalink: "https://t.me/fixture_unlisted_comment_src/4", raw_text: "Private post 4 that must reject derived cards even if card source is public." }, unlistedSrc.slug);

  const cUnlisted = store.upsertComment({ post_pk: post1.post_pk, source_id: unlistedSrc.source_id, comment_msg_id: 10, permalink: "https://t.me/fixture_unlisted_comment_src/10", raw_text: "privatecommentsecret unlisted comment" }, unlistedSrc.slug);
  const cDisc = store.upsertComment({ post_pk: post2.post_pk, source_id: discSrc.source_id, comment_msg_id: 20, permalink: "https://t.me/fixture_disc_comment_src/20", raw_text: "disccommentsecret discussion comment" }, discSrc.slug);
  const cPub = store.upsertComment({ post_pk: post3.post_pk, source_id: pubSg.source_id, comment_msg_id: 30, permalink: "https://t.me/fixture_pub_ai_sg/30", raw_text: "publiccommentallowed supergroup comment" }, pubSg.slug);

  store.upsertInsightCard(
    {
      card_id: "ic_from_private_post", source_id: pubChan.source_id, post_pk: privPost.post_pk,
      insight_type: "trick", title: "Private Post Card", verbatim_quote: "privatepostsecret quote",
      concrete_mechanism: "privatepostsecret mechanism", original_permalink: "https://t.me/fixture_pub_ai_chan/4", model_used: "gemini-4-hydrogen",
    },
    pubChan.slug
  );
  store.upsertInsightCard(
    {
      card_id: "ic_from_unlisted_comment", source_id: pubChan.source_id, post_pk: post1.post_pk, comment_pk: cUnlisted.comment_pk,
      insight_type: "trick", title: "Unlisted Comment Card", verbatim_quote: "privatecommentsecret quote",
      concrete_mechanism: "privatecommentsecret mechanism", original_permalink: "https://t.me/fixture_pub_ai_chan/1", model_used: "gemini-4-hydrogen",
    },
    pubChan.slug
  );
  store.upsertInsightCard(
    {
      card_id: "ic_from_disc_comment", source_id: pubChan.source_id, post_pk: post2.post_pk, comment_pk: cDisc.comment_pk,
      insight_type: "trick", title: "Disc Comment Card", verbatim_quote: "disccommentsecret quote",
      concrete_mechanism: "disccommentsecret mechanism", original_permalink: "https://t.me/fixture_pub_ai_chan/2", model_used: "gemini-4-hydrogen",
    },
    pubChan.slug
  );
  store.upsertInsightCard(
    {
      card_id: "ic_from_public_comment", source_id: pubChan.source_id, post_pk: post3.post_pk, comment_pk: cPub.comment_pk,
      insight_type: "trick", title: "Public Comment Card", verbatim_quote: "publiccommentallowed quote",
      concrete_mechanism: "publiccommentallowed mechanism", original_permalink: "https://t.me/fixture_pub_ai_chan/3", model_used: "gemini-4-hydrogen",
    },
    pubChan.slug
  );
  store.db.exec("COMMIT");
  store.close();

  const roStore = openVault(dbPath, { readOnly: true });
  t.after(() => roStore.close());
  const sampled = sampleDisjointCandidates(roStore, { perBucket: 10, seed: 42 });
  const allCardIds = Object.values(sampled).flat().flatMap((c) => [
    ...(c.expected_card_ids || []),
    ...(c.forbidden_card_ids || []),
    ...(c.hop_groups || []).flatMap((g) => g.expected_card_ids || []),
  ]);
  assert.ok(!allCardIds.includes("ic_from_private_post"), "card backed by is_public=0 post must be excluded");
  assert.ok(!allCardIds.includes("ic_from_unlisted_comment"), "card backed by is_public=0 comment must be excluded");
  assert.ok(!allCardIds.includes("ic_from_disc_comment"), "card backed by discussion_group comment must be excluded");
  assert.ok(allCardIds.includes("ic_from_public_comment"), "card backed by genuine public supergroup comment should remain eligible");
});

test("sampleDisjointCandidates skips contested cards without resolvable distinct public rebuttal pairs", (t) => {
  const { sampleDisjointCandidates } = requireBuilder();
  const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-contested-pairs-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  store.db.exec("ALTER TABLE sources ADD COLUMN is_public INTEGER NOT NULL DEFAULT 1");
  store.db.exec("BEGIN");

  const pubChan = store.upsertSource({ slug: "fixture_pub_temp_chan", title: "Pub", source_kind: "channel", folder_tag: "AI" });
  const privChan = store.upsertSource({ slug: "fixture_priv_temp_chan", title: "Priv", source_kind: "channel", folder_tag: "AI" });
  store.db.prepare("UPDATE sources SET is_public = 0 WHERE slug = ?").run("fixture_priv_temp_chan");

  let msgId = 1;
  function makeCard(src, cardId, truthStatus, contestedBy = null) {
    const id = msgId++;
    const post = store.upsertPost({ source_id: src.source_id, msg_id: id, permalink: `https://t.me/${src.slug}/${id}`, raw_text: `Detailed temporal test passage number ${id} for verification.` }, src.slug);
    store.upsertInsightCard(
      {
        card_id: cardId, source_id: src.source_id, post_pk: post.post_pk, insight_type: "benchmark",
        title: `Card ${cardId}`, verbatim_quote: `Quote ${cardId}`, concrete_mechanism: `Mechanism ${cardId}`,
        original_permalink: `https://t.me/${src.slug}/${id}`, model_used: "gemini-4-hydrogen", truth_status: truthStatus,
      },
      src.slug
    );
    if (contestedBy !== null) {
      store.db.prepare("UPDATE insight_cards SET contested_by = ? WHERE card_id = ?").run(contestedBy, cardId);
    }
  }

  // Invalid contested cards that MUST all be skipped
  makeCard(pubChan, "ic_con_null", "contested", null);
  makeCard(pubChan, "ic_con_malformed", "contested", "[invalid-json");
  makeCard(pubChan, "ic_con_missing", "contested", JSON.stringify(["ic_nonexistent"]));
  makeCard(pubChan, "ic_con_self", "contested", JSON.stringify(["ic_con_self"]));
  makeCard(privChan, "ic_priv_rebuttal", "active", null);
  makeCard(pubChan, "ic_con_priv_reb", "contested", JSON.stringify(["ic_priv_rebuttal"]));

  // Two contested cards competing for ONE shared public rebuttal -> at most ONE pair may be emitted
  makeCard(pubChan, "ic_shared_rebuttal", "active", null);
  makeCard(pubChan, "ic_con_shared_1", "contested", JSON.stringify(["ic_shared_rebuttal"]));
  makeCard(pubChan, "ic_con_shared_2", "contested", JSON.stringify(["ic_shared_rebuttal"]));
  store.db.exec("COMMIT");
  store.close();

  const roStore = openVault(dbPath, { readOnly: true });
  t.after(() => roStore.close());
  const sampled = sampleDisjointCandidates(roStore, { perBucket: 10, seed: 123 });
  assert.equal(sampled.temporal_and_contradiction.length, 1, "only one valid contested+rebuttal pair exists");
  const pair = sampled.temporal_and_contradiction[0];
  assert.equal(pair.require_contested, true);
  assert.equal(pair.expected_card_ids.length, 2);
  assert.ok(pair.expected_card_ids.includes("ic_shared_rebuttal"));
  assert.ok(pair.rebuttal_card && pair.rebuttal_card.card_id === "ic_shared_rebuttal");
});

test("sampleDisjointCandidates enforces strict post_pk and card_id disjointness for multi-card posts, post-first buckets, and multi_hop_synthesis", (t) => {
  const { sampleDisjointCandidates } = requireBuilder();
  const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-disjoint-postpk-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const dbPath = join(dir, "vault.sqlite");
  const store = openVault(dbPath);
  store.db.exec("BEGIN");

  const chanA = store.upsertSource({ slug: "fixture_chan_a", title: "Chan A", source_kind: "channel", folder_tag: "AI" });
  const chanB = store.upsertSource({ slug: "fixture_chan_b", title: "Chan B", source_kind: "channel", folder_tag: "AI" });
  const repoSrc = store.upsertSource({ slug: "fixture_shad_open_repo_test", title: "SHAD Repo", source_kind: "channel", folder_tag: "shad_open_repo" });

  // 1. Single post with TWO active cards (ic_multi_a and ic_multi_b)
  const sharedPost = store.upsertPost(
    { source_id: chanA.source_id, msg_id: 1, permalink: "https://t.me/fixture_chan_a/1", raw_text: "Shared post containing two extracted active insight cards for disjointness testing." },
    chanA.slug
  );
  for (const cid of ["ic_multi_a", "ic_multi_b"]) {
    store.upsertInsightCard(
      {
        card_id: cid, source_id: chanA.source_id, post_pk: sharedPost.post_pk, insight_type: "architecture",
        title: `Title ${cid}`, verbatim_quote: `Quote ${cid}`, concrete_mechanism: `Mechanism ${cid}`,
        original_permalink: "https://t.me/fixture_chan_a/1", model_used: "gemini-4-hydrogen",
      },
      chanA.slug
    );
  }

  // 2. Post-first bucket (shad_open_repo) post that ALSO has a derived active insight card
  const repoPost = store.upsertPost(
    { source_id: repoSrc.source_id, msg_id: 2, permalink: "https://t.me/fixture_shad_open_repo_test/2", raw_text: "SHAD open repo post with derived card to verify post-first blocks card-later." },
    repoSrc.slug
  );
  store.upsertInsightCard(
    {
      card_id: "ic_repo_derived", source_id: repoSrc.source_id, post_pk: repoPost.post_pk, insight_type: "architecture",
      title: "Repo Derived Card", verbatim_quote: "Repo quote", concrete_mechanism: "Repo mechanism",
      original_permalink: "https://t.me/fixture_shad_open_repo_test/2", model_used: "gemini-4-hydrogen",
    },
    repoSrc.slug
  );

  // 3. Paired channels with derived active cards to stress multi_hop_synthesis card vs backing-post collision
  for (let i = 0; i < 6; i += 1) {
    const src = i % 2 === 0 ? chanA : chanB;
    const mid = 10 + i;
    const p = store.upsertPost(
      { source_id: src.source_id, msg_id: mid, permalink: `https://t.me/${src.slug}/${mid}`, raw_text: `Channel ${src.slug} technical post ${mid} with derived active card.` },
      src.slug
    );
    store.upsertInsightCard(
      {
        card_id: `ic_ch_${mid}`, source_id: src.source_id, post_pk: p.post_pk, insight_type: "architecture",
        title: `Card ${mid}`, verbatim_quote: `Quote ${mid}`, concrete_mechanism: `Mechanism ${mid}`,
        original_permalink: `https://t.me/${src.slug}/${mid}`, model_used: "gemini-4-hydrogen",
      },
      src.slug
    );
  }
  store.db.exec("COMMIT");
  store.close();

  const roStore = openVault(dbPath, { readOnly: true });
  t.after(() => roStore.close());
  const cardToPostPk = new Map(
    roStore.db.prepare("SELECT card_id, post_pk FROM insight_cards").all().map((r) => [r.card_id, r.post_pk])
  );

  for (const seed of [1, 7, 42, 99, 20261210, 77777]) {
    const sampled = sampleDisjointCandidates(roStore, { perBucket: 4, seed });
    const seenCardIds = new Set();
    const seenPostPks = new Set();

    for (const [bucket, items] of Object.entries(sampled)) {
      for (const cand of items) {
        const itemCards = [
          ...(cand.expected_card_ids || []),
          ...(cand.forbidden_card_ids || []),
          ...(cand.hop_groups || []).flatMap((g) => g.expected_card_ids || []),
        ];
        const itemPosts = [
          ...(cand.expected_post_pks || []),
          ...(cand.hop_groups || []).flatMap((g) => g.expected_post_pks || []),
        ];

        // Within multi_hop_synthesis, each hop must also have a distinct underlying post_pk
        const itemPostSet = new Set();
        for (const cid of itemCards) {
          assert.ok(!seenCardIds.has(cid), `seed=${seed} bucket=${bucket}: duplicate card_id ${cid}`);
          seenCardIds.add(cid);
          const backingPk = cardToPostPk.get(cid);
          assert.ok(Number.isInteger(backingPk), `card ${cid} must map to backing post_pk`);
          assert.ok(!seenPostPks.has(backingPk), `seed=${seed} bucket=${bucket}: duplicate backing post_pk=${backingPk} via card ${cid}`);
          assert.ok(!itemPostSet.has(backingPk), `seed=${seed} bucket=${bucket}: duplicate post_pk=${backingPk} inside same item`);
          itemPostSet.add(backingPk);
        }
        for (const pk of itemPosts) {
          assert.ok(!seenPostPks.has(pk), `seed=${seed} bucket=${bucket}: duplicate post_pk=${pk}`);
          assert.ok(!itemPostSet.has(pk), `seed=${seed} bucket=${bucket}: post_pk=${pk} collides with card in same item`);
          itemPostSet.add(pk);
        }
        for (const pk of itemPostSet) seenPostPks.add(pk);
      }
    }

    // Specifically verify repoPost was claimed in shad_open_code_repos and ic_repo_derived was NEVER sampled elsewhere
    assert.equal(sampled.shad_open_code_repos.length, 1);
    assert.deepEqual(sampled.shad_open_code_repos[0].expected_post_pks, [repoPost.post_pk]);
    assert.ok(!seenCardIds.has("ic_repo_derived"), `seed=${seed}: derived card of claimed repo post must not be sampled`);

    // Specifically verify at most one of ic_multi_a / ic_multi_b was sampled
    const multiCount = Number(seenCardIds.has("ic_multi_a")) + Number(seenCardIds.has("ic_multi_b"));
    assert.ok(multiCount <= 1, `seed=${seed}: at most one card from shared post_pk=${sharedPost.post_pk} may be sampled`);
  }
});

test("sampleDisjointCandidates enforces Fisher-Yates shuffle, invalid superseded filtering, predicate branches, and fallback pool types", (t) => {
  const { sampleDisjointCandidates } = requireBuilder();

  // Part 1: Invalid superseded cards and colliding oldCard/activeCard post_pks
  {
    const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-sup-filter-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, "vault.sqlite");
    const store = openVault(dbPath);
    store.db.exec("BEGIN");
    const pub = store.upsertSource({ slug: "fixture_temp_chan", title: "Temp", source_kind: "channel", folder_tag: "AI" });

    let mid = 1;
    function addCard(cardId, truthStatus, supersededBy = null, sharedPostPk = null) {
      let postPk = sharedPostPk;
      if (postPk === null) {
        const id = mid++;
        const post = store.upsertPost(
          { source_id: pub.source_id, msg_id: id, permalink: `https://t.me/fixture_temp_chan/${id}`, raw_text: `Temporal candidate passage number ${id} for verification.` },
          pub.slug
        );
        postPk = post.post_pk;
      }
      store.upsertInsightCard(
        {
          card_id: cardId, source_id: pub.source_id, post_pk: postPk, insight_type: "architecture",
          title: `Title ${cardId}`, verbatim_quote: "   ", concrete_mechanism: `Mechanism ${cardId}`,
          original_permalink: `https://t.me/fixture_temp_chan/${postPk}`, model_used: "gemini-4-hydrogen", truth_status: truthStatus,
        },
        pub.slug
      );
      if (supersededBy !== null) {
        store.db.prepare("UPDATE insight_cards SET superseded_by = ? WHERE card_id = ?").run(supersededBy, cardId);
      }
      return postPk;
    }

    // Invalid superseded cards: null target, self target, missing target, non-active target
    addCard("ic_sup_null", "superseded", null);
    addCard("ic_sup_self", "superseded", "ic_sup_self");
    addCard("ic_sup_missing", "superseded", "ic_nonexistent_target");
    addCard("ic_sup_points_to_sup", "superseded", "ic_sup_null");

    // Valid pair (old_a -> act_a) plus two colliding pairs:
    //   - old_b shares activeCard (act_a)
    //   - old_c shares oldCard.post_pk with old_a while pointing to fresh active act_c
    addCard("ic_act_a", "active");
    addCard("ic_act_c", "active");
    const sharedOldPostPk = addCard("ic_old_a", "superseded", "ic_act_a");
    addCard("ic_old_b", "superseded", "ic_act_a");
    addCard("ic_old_c", "superseded", "ic_act_c", sharedOldPostPk);
    store.db.exec("COMMIT");
    store.close();

    const ro = openVault(dbPath, { readOnly: true });
    t.after(() => ro.close());
    const cardToPost = new Map(ro.db.prepare("SELECT card_id, post_pk FROM insight_cards").all().map((r) => [r.card_id, r.post_pk]));
    let sawOldAPick = false;
    for (let seed = 1; seed <= 12; seed += 1) {
      const sampled = sampleDisjointCandidates(ro, { perBucket: 10, seed });
      const seenPosts = new Set();
      const forbiddenIds = [];
      for (const item of sampled.temporal_and_contradiction) {
        assert.ok(!item.text.endsWith(". "), "joinNonEmpty must strip whitespace-only quote parts");
        const actPk = cardToPost.get(item.expected_card_ids[0]);
        const oldPk = cardToPost.get(item.forbidden_card_ids[0]);
        assert.ok(!seenPosts.has(actPk), `seed=${seed}: duplicate activeCard post_pk=${actPk}`);
        assert.ok(!seenPosts.has(oldPk), `seed=${seed}: duplicate oldCard post_pk=${oldPk}`);
        seenPosts.add(actPk);
        seenPosts.add(oldPk);
        forbiddenIds.push(item.forbidden_card_ids[0]);
      }
      if (forbiddenIds.includes("ic_old_a")) {
        sawOldAPick = true;
        assert.equal(sampled.temporal_and_contradiction.length, 1, "picking ic_old_a must block both active-colliding ic_old_b and old-post-colliding ic_old_c");
      }
      for (const bad of ["ic_sup_null", "ic_sup_self", "ic_sup_missing", "ic_sup_points_to_sup"]) {
        assert.ok(!forbiddenIds.includes(bad), `invalid superseded card ${bad} must never be sampled`);
      }
    }
    assert.equal(sawOldAPick, true, "ic_old_a must be sampled on at least one seed to exercise collision blocking");
  }

  // Part 2: All predicate branches (isShadVideoRow / isShadRepoRow / isHandbookRow), fallback pool isCard flags, and Fisher-Yates shuffle
  {
    const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-preds-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, "vault.sqlite");
    const store = openVault(dbPath);
    store.db.exec("BEGIN");

    // 3 separate SHAD video sources isolating each || branch of isShadVideoRow
    const svSlugOnly = store.upsertSource({ slug: "shad_lectures", title: "SV1", source_kind: "channel", folder_tag: "OTHER" });
    const svTagShad = store.upsertSource({ slug: "fixture_other_vid_a", title: "SV2", source_kind: "channel", folder_tag: "SHAD" });
    const svTagVideo = store.upsertSource({ slug: "fixture_other_vid_b", title: "SV3", source_kind: "channel", folder_tag: "shad_video" });

    // 2 separate SHAD repo sources isolating each || branch of isShadRepoRow
    const srTagOnly = store.upsertSource({ slug: "fixture_custom_code_src", title: "SR1", source_kind: "channel", folder_tag: "shad_open_repo" });
    const srSlugOnly = store.upsertSource({ slug: "shad_open_repo/fixture_alt", title: "SR2", source_kind: "channel", folder_tag: "OTHER" });

    // 2 separate handbook sources isolating each || branch of isHandbookRow
    const hbTagOnly = store.upsertSource({ slug: "fixture_custom_book_src", title: "HB1", source_kind: "channel", folder_tag: "yandex_handbook" });
    const hbSlugOnly = store.upsertSource({ slug: "yandex_handbook/fixture_alt", title: "HB2", source_kind: "channel", folder_tag: "OTHER" });

    // General AI source
    const genSrc = store.upsertSource({ slug: "fixture_general_ai_chan", title: "Gen", source_kind: "channel", folder_tag: "AI" });

    let mid = 1;
    function addPost(src, rawText) {
      const id = mid++;
      return store.upsertPost(
        { source_id: src.source_id, msg_id: id, permalink: `https://t.me/${src.slug}/${id}`, raw_text: rawText },
        src.slug
      );
    }
    function addCard(src, cardId, rawText = "Long enough public post text exceeding thirty chars for testing.") {
      const post = addPost(src, rawText);
      store.upsertInsightCard(
        {
          card_id: cardId, source_id: src.source_id, post_pk: post.post_pk, insight_type: "architecture",
          title: `Title ${cardId}`, verbatim_quote: `Quote ${cardId}`, concrete_mechanism: `Mechanism ${cardId}`,
          original_permalink: `https://t.me/${src.slug}/${post.post_pk}`, model_used: "gemini-4-hydrogen",
        },
        src.slug
      );
      return post;
    }

    // SHAD video: 2 cards (primary isCard:true, short posts) + 1 post-only (fallback isCard:false)
    addCard(svSlugOnly, "ic_sv_slug_only", "short sv slug");
    addCard(svTagShad, "ic_sv_tag_shad", "short sv shad");
    addPost(svTagVideo, "SHAD video post-only fallback lecture transcript covering lock-free queues.");

    // SHAD repo: 1 post-only (primary isCard:false) + 1 card with short post (<30 chars -> NOT in posts -> forces fallback isCard:true)
    addPost(srTagOnly, "SHAD open repository post-only content covering C++20 fiber coroutine scheduler.");
    addCard(srSlugOnly, "ic_sr_slug_fallback", "short repo text");

    // Handbook: 1 post-only (primary isCard:false) + 1 card with short post (<30 chars -> forces fallback isCard:true)
    addPost(hbTagOnly, "Yandex handbook post-only content covering empirical risk minimization proofs.");
    addCard(hbSlugOnly, "ic_hb_slug_fallback", "short book text");

    // Extra unused SHAD video / repo / handbook cards with short posts to verify generalCards excludes them,
    // AND later serves as activeCards fallback when generalCards is exhausted (even at perBucket=4)
    addCard(svSlugOnly, "ic_sv_extra_1", "short sv1");
    addCard(srSlugOnly, "ic_sr_extra_1", "short sr1");
    addCard(hbSlugOnly, "ic_hb_extra_1", "short hb1");
    addCard(hbSlugOnly, "ic_hb_extra_2", "short hb2");
    addCard(hbSlugOnly, "ic_hb_extra_3", "short hb3");
    addCard(hbSlugOnly, "ic_hb_extra_4", "short hb4");

    // 3 general AI cards (at most 1 paired with the leftover svTagVideo post in multi_hop at perBucket=2,
    // leaving 2 for vague_owner_intent primary and 0 for crosslang_paraphrase activeCards fallback)
    addCard(genSrc, "ic_gen_1", "short gen1");
    addCard(genSrc, "ic_gen_2", "short gen2");
    addCard(genSrc, "ic_gen_3", "short gen3");

    store.db.exec("COMMIT");
    store.close();

    const ro = openVault(dbPath, { readOnly: true });
    t.after(() => ro.close());

    // First verify with perBucket=2 that vague_owner_intent picks ONLY general AI cards (generalCards excludes SHAD/handbook!)
    const s2 = sampleDisjointCandidates(ro, { perBucket: 2, seed: 42 });
    assert.equal(s2.shad_open_code_repos.length, 2, "must combine primary post + fallback card across both isShadRepoRow branches");
    assert.equal(s2.shad_open_code_repos.filter((c) => c.expected_post_pks.length === 1).length, 1);
    assert.equal(s2.shad_open_code_repos.filter((c) => c.expected_card_ids.length === 1).length, 1);

    assert.equal(s2.yandex_handbook_theory.length, 2, "must combine primary post + fallback card across both isHandbookRow branches");
    assert.equal(s2.yandex_handbook_theory.filter((c) => c.expected_post_pks.length === 1).length, 1);
    assert.equal(s2.yandex_handbook_theory.filter((c) => c.expected_card_ids.length === 1).length, 1);

    assert.equal(s2.vague_owner_intent.length, 2);
    for (const c of s2.vague_owner_intent) {
      assert.equal(c.source_slug, "fixture_general_ai_chan", "generalCards must exclude SHAD video, SHAD repo, and handbook rows");
      assert.equal(c.expected_card_ids.length, 1);
      assert.equal(c.expected_post_pks.length, 0);
    }
    // crosslang_paraphrase has 0 remaining generalCards, so it MUST fall back to remaining activeCards with isCard:true
    assert.ok(s2.crosslang_paraphrase.length >= 1, "crosslang_paraphrase must fall back to remaining activeCards");
    for (const c of s2.crosslang_paraphrase) {
      assert.equal(c.expected_card_ids.length, 1, "crosslang fallback must still emit card candidates (isCard:true)");
      assert.equal(c.expected_post_pks.length, 0);
    }

    // With perBucket=4, shad_video_lectures takes all 3 cards (primary isCard:true) + 1 post-only (fallback isCard:false)
    // and vague_owner_intent takes 2 generalCards + fallback activeCards (isCard:true)
    const s4 = sampleDisjointCandidates(ro, { perBucket: 4, seed: 42 });
    assert.equal(s4.shad_video_lectures.length, 4, "must combine all 3 isShadVideoRow branches + post fallback");
    assert.equal(s4.shad_video_lectures.filter((c) => c.expected_card_ids.length === 1).length, 3);
    assert.equal(s4.shad_video_lectures.filter((c) => c.expected_post_pks.length === 1).length, 1);
    assert.equal(s4.vague_owner_intent.length, 4, "vague_owner_intent must fall back to remaining activeCards when generalCards exhausted");
    for (const c of s4.vague_owner_intent) {
      assert.equal(c.expected_card_ids.length, 1, "vague fallback must emit card candidates (isCard:true)");
      assert.equal(c.expected_post_pks.length, 0);
    }
  }

  // Part 3: Exact Fisher-Yates shuffle verification (kills i > 0 -> i >= 0 and i + 1 -> i - 1)
  {
    const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-fy-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, "vault.sqlite");
    const store = openVault(dbPath);
    store.db.exec("BEGIN");
    const sv = store.upsertSource({ slug: "shad_lectures", title: "SV", source_kind: "channel", folder_tag: "SHAD" });
    const gen = store.upsertSource({ slug: "fixture_gen_fy", title: "Gen", source_kind: "channel", folder_tag: "AI" });
    for (const [src, cid, mid] of [
      [sv, "ic_fy_a", 1],
      [sv, "ic_fy_b", 2],
      [gen, "ic_gen_a", 3],
      [gen, "ic_gen_b", 4],
      [gen, "ic_gen_c", 5],
    ]) {
      const p = store.upsertPost(
        { source_id: src.source_id, msg_id: mid, permalink: `https://t.me/${src.slug}/${mid}`, raw_text: `Short ${mid}` },
        src.slug
      );
      store.upsertInsightCard(
        {
          card_id: cid, source_id: src.source_id, post_pk: p.post_pk, insight_type: "architecture",
          title: cid, verbatim_quote: cid, concrete_mechanism: cid,
          original_permalink: `https://t.me/${src.slug}/${mid}`, model_used: "gemini-4-hydrogen",
        },
        src.slug
      );
    }
    store.db.exec("COMMIT");
    store.close();

    const ro = openVault(dbPath, { readOnly: true });
    t.after(() => ro.close());

    // Across seeds 1..12, a 2-element Fisher-Yates shuffle MUST produce BOTH [ic_fy_a, ic_fy_b] and [ic_fy_b, ic_fy_a]
    // (if i + 1 is mutated to i - 1, j is always 0 so [ic_fy_a, ic_fy_b] can NEVER happen!)
    const orders = new Set();
    for (let seed = 1; seed <= 12; seed += 1) {
      const res = sampleDisjointCandidates(ro, { perBucket: 2, seed });
      orders.add(res.shad_video_lectures.map((c) => c.card_id).join(","));
    }
    assert.equal(orders.has("ic_fy_a,ic_fy_b"), true, "Fisher-Yates must allow identity order on 2-element pool");
    assert.equal(orders.has("ic_fy_b,ic_fy_a"), true, "Fisher-Yates must allow swapped order on 2-element pool");

    // Verify exact mulberry32 Fisher-Yates RNG consumption (kills i > 0 -> i >= 0 which draws 1 extra rng() per non-empty shuffle)
    const refFy = (arr, rng) => {
      const out = [...arr];
      for (let i = out.length - 1; i > 0; i -= 1) {
        const j = Math.floor(rng() * (i + 1));
        [out[i], out[j]] = [out[j], out[i]];
      }
      return out;
    };
    const rng = mulberry32(20261210);
    // Exact shuffle sequence matching sampleDisjointCandidates on this fixture:
    // temporal (0 sup, 0 con), shadVideo primary (2 cards), shadVideo fallback (0),
    // shadRepos (0, 0), handbook (0, 0), multiHop (3 general cards), vague primary (3 general cards)
    refFy([], rng);
    refFy([], rng);
    const expectedSv = refFy(["ic_fy_a", "ic_fy_b"], rng);
    refFy([], rng);
    refFy([], rng);
    refFy([], rng);
    refFy([], rng);
    refFy([], rng);
    refFy(["ic_gen_a", "ic_gen_b", "ic_gen_c"], rng);
    const expectedVague = refFy(["ic_gen_a", "ic_gen_b", "ic_gen_c"], rng).slice(0, 2);

    const actual = sampleDisjointCandidates(ro, { perBucket: 2, seed: 20261210 });
    assert.deepEqual(actual.shad_video_lectures.map((c) => c.card_id), expectedSv);
    assert.deepEqual(actual.vague_owner_intent.map((c) => c.card_id), expectedVague);
  }
});

test("branch closure: legacy posts without is_boilerplate, contested post_pk collision, suite-level vocab retry, minimal checkpoint, and corrupted split validation", async (t) => {
  const { sampleDisjointCandidates, buildEvalV3Dataset } = requireBuilder();

  // 1. Minimal legacy DB without posts.is_boilerplate column loads public posts cleanly
  {
    const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-nobp-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, "legacy.sqlite");
    const db = new DatabaseSync(dbPath);
    db.exec(`
      CREATE TABLE sources (source_id INTEGER PRIMARY KEY, slug TEXT, source_kind TEXT, folder_tag TEXT);
      CREATE TABLE posts (post_pk INTEGER PRIMARY KEY, source_id INTEGER, permalink TEXT, raw_text TEXT, media_caption TEXT);
      CREATE TABLE comments (comment_pk INTEGER PRIMARY KEY, post_pk INTEGER, source_id INTEGER, permalink TEXT);
      CREATE TABLE insight_cards (
        card_id TEXT PRIMARY KEY, source_id INTEGER, post_pk INTEGER, comment_pk INTEGER,
        insight_type TEXT, title TEXT, concrete_mechanism TEXT, verbatim_quote TEXT,
        original_permalink TEXT, truth_status TEXT, superseded_by TEXT, contested_by TEXT
      );
      INSERT INTO sources VALUES (1, 'fixture_shad_open_repo_legacy', 'channel', 'shad_open_repo');
      INSERT INTO posts VALUES (10, 1, 'https://t.me/fixture_shad_open_repo_legacy/10', 'Legacy SHAD open repo post without is_boilerplate column for compatibility.', NULL);
    `);
    const sampled = sampleDisjointCandidates(db, { perBucket: 1, seed: 7 });
    db.close();
    assert.equal(sampled.shad_open_code_repos.length, 1);
    assert.deepEqual(sampled.shad_open_code_repos[0].expected_post_pks, [10]);
  }

  // 2. Contested card sharing post_pk with an already-chosen superseded card is skipped cleanly
  {
    const dir = mkdtempSync(join(tmpdir(), "pi-eval-v3-con-skip-"));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, "vault.sqlite");
    const store = openVault(dbPath);
    store.db.exec("BEGIN");
    const pub = store.upsertSource({ slug: "fixture_temp_overlap", title: "Temp", source_kind: "channel", folder_tag: "AI" });
    const pAct = store.upsertPost({ source_id: pub.source_id, msg_id: 1, permalink: "https://t.me/fixture_temp_overlap/1", raw_text: "Active standard post covering current kernels in production." }, pub.slug);
    const pShared = store.upsertPost({ source_id: pub.source_id, msg_id: 2, permalink: "https://t.me/fixture_temp_overlap/2", raw_text: "Shared post holding both superseded card and contested card." }, pub.slug);
    const pReb = store.upsertPost({ source_id: pub.source_id, msg_id: 3, permalink: "https://t.me/fixture_temp_overlap/3", raw_text: "Independent rebuttal post challenging contested claim." }, pub.slug);
    for (const [cid, postPk, truthStatus] of [
      ["ic_ov_act", pAct.post_pk, "active"],
      ["ic_ov_old", pShared.post_pk, "superseded"],
      ["ic_ov_reb", pReb.post_pk, "active"],
      ["ic_ov_con", pShared.post_pk, "contested"],
    ]) {
      store.upsertInsightCard(
        {
          card_id: cid, source_id: pub.source_id, post_pk: postPk, insight_type: "benchmark",
          title: cid, verbatim_quote: cid, concrete_mechanism: cid,
          original_permalink: `https://t.me/fixture_temp_overlap/${postPk}`, model_used: "gemini-4-hydrogen", truth_status: truthStatus,
        },
        pub.slug
      );
    }
    store.db.prepare("UPDATE insight_cards SET superseded_by = ? WHERE card_id = ?").run("ic_ov_act", "ic_ov_old");
    store.db.prepare("UPDATE insight_cards SET contested_by = ? WHERE card_id = ?").run(JSON.stringify(["ic_ov_reb"]), "ic_ov_con");
    store.db.exec("COMMIT");
    store.close();

    const ro = openVault(dbPath, { readOnly: true });
    t.after(() => ro.close());
    const sampled = sampleDisjointCandidates(ro, { perBucket: 4, seed: 42 });
    assert.equal(sampled.temporal_and_contradiction.length, 1);
    assert.equal(sampled.temporal_and_contradiction[0].kind, "temporal_superseded");
  }

  // 3. Minimal checkpoint without completedBuckets/budget + validateHardNegativeQuery suite-level 2-char token retry
  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 2 });
  const minimalCkpt = join(dir, "minimal-ckpt.json");
  writeFileSync(minimalCkpt, JSON.stringify({ version: 1, seed: 20261210, perBucket: 2 }), "utf8");

  let injectedShortTokenRatio = false;
  let seq = 0;
  const built = await buildEvalV3Dataset({
    dbPath,
    outDir: join(dir, "out-min-ckpt"),
    perBucket: 2,
    seed: 20261210,
    hardCapUsd: 1.5,
    maxRetriesPerItem: 2,
    apiKey: "mock",
    checkpointPath: minimalCkpt,
    fetchImpl: async (_url, init) => {
      seq += 1;
      const p = JSON.parse(init.body).contents[0].parts[0].text;
      if (p.includes("Sub-bucket: in_vocab_false_premise") && !injectedShortTokenRatio) {
        injectedShortTokenRatio = true;
        // 4+ char tokens: 3/3 = 1.0 (passes checkInVocabTokens), but 2+ char tokens: 3/6 = 0.50 (fails validateEvalV3Suite)
        return makeGeminiResponse({ query: "catboost paxos quorum zz yy xx", language: "en" });
      }
      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        return makeGeminiResponse({ query: `Does catboost ordered boosting use paxos quorum replication clean ${seq}`, language: "en" });
      }
      if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        return makeGeminiResponse({ query: `Traditional Japanese cedar barrel fermentation schedule reference ${seq}`, language: "en" });
      }
      if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
        return makeGeminiResponse({ query: `How should teams avoid unexpected failures during rapid rollout cycle ${seq}`, language: "en" });
      }
      return makeGeminiResponse({ query: `Grounded retrieval benchmark verification prompt item ${seq}`, language: "en" });
    },
  });
  assert.equal(injectedShortTokenRatio, true, "suite-level in-vocab check must reject 2-char out-of-vocab stuffing and retry");
  assert.equal(built.manifest.stats.retries_used, 1);

  // 4. Corrupted checkpoints trigger SUITE_VALIDATION_FAILED for dev, heldout, and combined splits
  const baseCkpt = JSON.parse(readFileSync(minimalCkpt, "utf8"));
  const badDevCkpt = join(dir, "bad-dev-ckpt.json");
  const badDev = structuredClone(baseCkpt);
  badDev.completedBuckets.semantic_hard_negatives[0].expect_abstain = false;
  writeFileSync(badDevCkpt, JSON.stringify(badDev), "utf8");
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir: join(dir, "out-bad-dev"), perBucket: 2, seed: 20261210, apiKey: "mock", checkpointPath: badDevCkpt }),
    /SUITE_VALIDATION_FAILED:dev/
  );

  const badHeldCkpt = join(dir, "bad-held-ckpt.json");
  const badHeld = structuredClone(baseCkpt);
  badHeld.completedBuckets.semantic_hard_negatives[1].expect_abstain = false;
  writeFileSync(badHeldCkpt, JSON.stringify(badHeld), "utf8");
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir: join(dir, "out-bad-held"), perBucket: 2, seed: 20261210, apiKey: "mock", checkpointPath: badHeldCkpt }),
    /SUITE_VALIDATION_FAILED:heldout/
  );

  const badCombinedCkpt = join(dir, "bad-combined-ckpt.json");
  const badCombined = structuredClone(baseCkpt);
  // Make heldout vague record reuse dev vague record's target card -> dev & heldout individually valid, combined fails disjointness
  badCombined.completedBuckets.vague_owner_intent[1].expected_card_ids = [
    ...badCombined.completedBuckets.vague_owner_intent[0].expected_card_ids,
  ];
  writeFileSync(badCombinedCkpt, JSON.stringify(badCombined), "utf8");
  await assert.rejects(
    () => buildEvalV3Dataset({ dbPath, outDir: join(dir, "out-bad-comb"), perBucket: 2, seed: 20261210, apiKey: "mock", checkpointPath: badCombinedCkpt }),
    /SUITE_VALIDATION_FAILED:combined/
  );
});

test("gemini-4-neon generationConfig uses maxOutputTokens=4096 and thinkingLevel=low while preflight budget passes for --per-bucket 20 under $1.50 cap", async (t) => {
  const mod = requireBuilder();
  const {
    DEFAULT_HARD_CAP_USD,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_THINKING_LEVEL,
    ESTIMATED_OUTPUT_TOKENS_PER_CALL,
    estimateNeonCallCostUsd,
    createBuilderBudgetGuard,
    buildEvalV3Dataset,
  } = mod;

  assert.equal(DEFAULT_MAX_OUTPUT_TOKENS, 4096, "DEFAULT_MAX_OUTPUT_TOKENS must be exported as 4096");
  assert.equal(DEFAULT_THINKING_LEVEL, "low", "DEFAULT_THINKING_LEVEL must be exported as 'low'");
  assert.equal(ESTIMATED_OUTPUT_TOKENS_PER_CALL, 512, "ESTIMATED_OUTPUT_TOKENS_PER_CALL must stay calibrated at 512");
  assert.equal(DEFAULT_HARD_CAP_USD, 1.5);
  assert.equal("DEFAULT_THINKING_BUDGET" in mod, false, "unused DEFAULT_THINKING_BUDGET must not be exported");

  // Default preflight cost estimation must remain calibrated to 512 estimated output tokens, not 4096
  assert.equal(estimateNeonCallCostUsd(""), 0.008064);
  assert.equal(estimateNeonCallCostUsd("", 0), 0.008064);
  assert.equal(estimateNeonCallCostUsd("", -5), 0.000399);
  const guard = createBuilderBudgetGuard(DEFAULT_HARD_CAP_USD);
  assert.equal(guard.estimateAndCheck(""), 0.008064);

  // Tight cap ($0.05) passes live perBucket=2 when preflight uses 512 tokens (~$0.009/call) and would fail if it used 4096 (~$0.062/call)
  const { dir: tightDir, dbPath: tightDb } = createVaultFixture(t, { itemsPerBucket: 2 });
  let tightCalls = 0;
  let firstPromptForFallback = null;
  const tightRes = await buildEvalV3Dataset({
    dbPath: tightDb,
    outDir: join(tightDir, "out-tight"),
    perBucket: 2,
    seed: 20261210,
    hardCapUsd: 0.05,
    apiKey: "mock",
    fetchImpl: async (url, init) => {
      tightCalls += 1;
      assert.match(url, /gemini-4-neon:generateContent/);
      const parsedBody = JSON.parse(init.body);
      assert.equal(parsedBody.generationConfig.maxOutputTokens, 4096);
      assert.deepEqual(parsedBody.generationConfig.thinkingConfig, { thinkingLevel: "low" });
      assert.equal(parsedBody.generationConfig.thinkingConfig.thinkingBudget, undefined);
      const p = parsedBody.contents[0].parts[0].text;
      let q = `Tight cap verification query number ${tightCalls} testing preflight calibration`;
      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        q = `Does catboost ordered boosting use paxos quorum replication tight ${tightCalls}`;
      } else if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        q = `Traditional Belgian linen weaving loom tension standard reference ${tightCalls}`;
      } else if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
        q = `How should operators diagnose silent throughput drops during deployments step ${tightCalls}`;
      }
      if (tightCalls === 1) {
        firstPromptForFallback = p;
        const body = { candidates: [{ finishReason: "STOP", content: { parts: [{ text: JSON.stringify({ query: q }) }] } }] };
        return { ok: true, status: 200, async json() { return body; }, async text() { return JSON.stringify(body); } };
      }
      return makeGeminiResponse(
        { query: q, language: "en" },
        { promptTokenCount: 100, candidatesTokenCount: 20, thoughtsTokenCount: 10 }
      );
    },
  });
  assert.equal(tightCalls, 16);
  const expectedFirstFallback = estimateNeonCallCostUsd(firstPromptForFallback, 512);
  const expectedRestCost = 15 * 0.00075;
  assert.equal(
    tightRes.budget.spentUsd,
    Number((expectedFirstFallback + expectedRestCost).toFixed(6)),
    "generateSingleItem must pass ESTIMATED_OUTPUT_TOKENS_PER_CALL (512) to budget.estimateAndCheck"
  );

  // Full --per-bucket 20 (160 queries) dry-run plan and live mocked build pass under default $1.50 cap
  const { dir: dir20, dbPath: db20 } = createVaultFixture(t, { itemsPerBucket: 20 });
  const dry20 = await buildEvalV3Dataset({
    dbPath: db20,
    outDir: join(dir20, "out-dry-20"),
    perBucket: 20,
    seed: 20261210,
    dryRun: true,
  });
  assert.equal(dry20.plan.totalQueries, 160);
  assert.equal(dry20.plan.hardCapUsd, 1.5);
  assert.equal(dry20.plan.estimatedCostUsd, 1.48224);
  assert.equal(dry20.plan.withinBudget, true);

  const cliStdout = execFileSync(
    process.execPath,
    [
      BUILDER_CLI_PATH,
      "--db", db20,
      "--out-dir", join(dir20, "out-cli-20"),
      "--per-bucket", "20",
      "--seed", "20261210",
      "--dry-run",
    ],
    { encoding: "utf8" }
  );
  const cliPlan = JSON.parse(cliStdout).plan;
  assert.equal(cliPlan.totalQueries, 160);
  assert.equal(cliPlan.hardCapUsd, 1.5);
  assert.equal(cliPlan.estimatedCostUsd, 1.48224);
  assert.equal(cliPlan.withinBudget, true);

  const live20InVocabPool = [
    "Does pagedattention virtual block table paging use contiguous allocation serving queues",
    "Can speculative decoding parallel tree verification check draft token branches",
    "Does flashattention online softmax tiling avoid writing quadratic matrices hbm",
    "Why mutating leading prefix cache prompts spikes billing latency",
    "Does atomic pretooluse budget reservation stop parallel agent transactions",
    "Can asymmetric warp divergence stalls serialize custom gemm pipelines",
    "Does asyncgrpo sandboxed verifier harnesses isolate reward hacking trajectories",
    "Why canonical deduplication keys collapse cluster anchor rankings",
    "Does hybrid reciprocal rank fusion merge dense cosine bm25 signals",
    "Can hnsw angular heuristic neighbor pruning improve manifold recall",
  ];
  const live20OocPool = [
    "Sicilian pistachio orchard irrigation schedule during dry summer months",
    "Traditional Belgian linen weaving loom warp tension adjustment method",
    "Bavarian alpine cheese cave humidity aging specification chart",
    "Portuguese cork oak bark stripping cycle in Alentejo forests",
    "Cremonese violin spruce top plate acoustic varnish curing time",
    "Norwegian clinker hull oak plank steam bending radius",
    "Japanese stoneware glaze reduction firing cone temperature curve",
    "Swiss mechanical watch lever escapement jewel lubrication interval",
    "Andalusian olive grove winter pruning yield recovery pattern",
    "Scottish peat kiln barley malting smoke density control",
  ];
  let live20Calls = 0;
  let live20InVocabIdx = 0;
  let live20OocIdx = 0;
  const live20 = await buildEvalV3Dataset({
    dbPath: db20,
    outDir: join(dir20, "out-live-20"),
    perBucket: 20,
    seed: 20261210,
    apiKey: "mock",
    fetchImpl: async (url, init) => {
      live20Calls += 1;
      assert.match(url, /gemini-4-neon:generateContent/);
      const parsedBody = JSON.parse(init.body);
      assert.equal(parsedBody.generationConfig.maxOutputTokens, 4096);
      assert.deepEqual(parsedBody.generationConfig.thinkingConfig, { thinkingLevel: "low" });
      const p = parsedBody.contents[0].parts[0].text;
      let q = `Grounded retrieval question covering system mechanism detail item ${live20Calls}`;
      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        q = live20InVocabPool[live20InVocabIdx++ % live20InVocabPool.length];
      } else if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        q = live20OocPool[live20OocIdx++ % live20OocPool.length];
      } else if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
        q = `How should engineers stop silent degradation during rapid automated releases item ${live20Calls}`;
      }
      return makeGeminiResponse({ query: q, language: "en" });
    },
  });
  assert.equal(live20Calls, 160);
  assert.equal(live20.devRecords.length, 80);
  assert.equal(live20.heldoutRecords.length, 80);
  assert.ok(live20.budget.spentUsd <= 1.5);
  assert.equal(live20.manifest.validation.combined_ok, true);
});

test("OOC_SUBTLE_DOMAINS exports a frozen array of at least 20 strictly distinct non-ML domains", () => {
  const mod = requireBuilder();
  const domains = mod.OOC_SUBTLE_DOMAINS;
  assert.ok(Array.isArray(domains), "OOC_SUBTLE_DOMAINS must be an exported array");
  assert.equal(Object.isFrozen(domains), true, "OOC_SUBTLE_DOMAINS must be frozen");
  assert.ok(domains.length >= 20, `expected at least 20 domains, got ${domains.length}`);

  const normalized = new Set();
  for (const domain of domains) {
    assert.equal(typeof domain, "string");
    assert.equal(domain.trim(), domain);
    assert.ok(domain.length >= 4, `domain too short: ${domain}`);
    assert.match(domain, /^[\x20-\x7E]+$/, `domain must be pure ASCII: ${domain}`);
    assert.doesNotMatch(
      domain,
      /\b(ml|ai|llm|gpu|neural|transformer|software|kubernetes|python|sql)\b/i,
      `domain must be non-ML and non-software: ${domain}`
    );
    const key = domain.toLowerCase();
    assert.equal(normalized.has(key), false, `duplicate domain entry: ${domain}`);
    normalized.add(key);
  }
});

test("selectHardNegVocabSlice rotates disjoint windows deterministically and wraps safely on small and edge pools", () => {
  const mod = requireBuilder();
  assert.equal(typeof mod.selectHardNegVocabSlice, "function", "selectHardNegVocabSlice must be exported");
  const { selectHardNegVocabSlice } = mod;

  // Large pool: itemIndex = 0, 1, 2 produce completely disjoint 12-term slices; itemIndex = 3 wraps to 0
  const largePool = Array.from({ length: 36 }, (_, i) => `term_${String(i).padStart(2, "0")}`);
  const s0 = selectHardNegVocabSlice(largePool, 0);
  const s1 = selectHardNegVocabSlice(largePool, 1);
  const s2 = selectHardNegVocabSlice(largePool, 2);
  const s3 = selectHardNegVocabSlice(largePool, 3);
  assert.equal(s0.length, 12);
  assert.equal(s1.length, 12);
  assert.equal(s2.length, 12);
  assert.deepEqual(s0, largePool.slice(0, 12));
  assert.deepEqual(s1, largePool.slice(12, 24));
  assert.deepEqual(s2, largePool.slice(24, 36));
  assert.deepEqual(s3, s0);
  assert.equal(new Set([...s0, ...s1, ...s2]).size, 36, "slices 0, 1, 2 must be strictly disjoint");

  // Non-multiple pool wraps cleanly without duplicates
  const wrapPool = Array.from({ length: 15 }, (_, i) => `w${i}`);
  assert.deepEqual(selectHardNegVocabSlice(wrapPool, 0, 6), ["w0", "w1", "w2", "w3", "w4", "w5"]);
  assert.deepEqual(selectHardNegVocabSlice(wrapPool, 1, 6), ["w6", "w7", "w8", "w9", "w10", "w11"]);
  const wrapped = selectHardNegVocabSlice(wrapPool, 2, 6);
  assert.deepEqual(wrapped, ["w12", "w13", "w14", "w0", "w1", "w2"]);
  assert.equal(new Set(wrapped).size, 6, "wrapped slice must contain no duplicates");

  // Small pool (length < sliceSize) and exact-size pool (length === sliceSize)
  const smallPool = ["catboost", "paxos", "hnsw", "vllm"];
  assert.deepEqual(selectHardNegVocabSlice(smallPool, 0, 12), smallPool);
  assert.deepEqual(selectHardNegVocabSlice(smallPool, 4, 12), smallPool);
  assert.deepEqual(selectHardNegVocabSlice(smallPool, 2, 4), smallPool);

  // Deduplication, trimming, and invalid/edge inputs
  assert.deepEqual(
    selectHardNegVocabSlice(["  alpha ", "", "   ", "alpha", "beta", null, 42], 0, 12),
    ["alpha", "beta"]
  );
  assert.deepEqual(selectHardNegVocabSlice(null, 0, 12), []);
  assert.deepEqual(selectHardNegVocabSlice(undefined, 0, 12), []);
  assert.deepEqual(selectHardNegVocabSlice([], 0, 12), []);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 0, 0), []);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 0, -5), []);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 0, null), []);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 0, Number.NaN), []);
  assert.deepEqual(selectHardNegVocabSlice(largePool), s0);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 0, 4.9), largePool.slice(0, 4));
  assert.deepEqual(selectHardNegVocabSlice(largePool, -3, 12), s0);
  assert.deepEqual(selectHardNegVocabSlice(largePool, Number.NaN, 12), s0);
  assert.deepEqual(selectHardNegVocabSlice(largePool, Number.POSITIVE_INFINITY, 12), s0);
  assert.deepEqual(selectHardNegVocabSlice(largePool, 1.9, 12), s1);
});

test("hasHighQueryOverlap flags near-duplicate queries above maxJaccard and accepts boundary and diverse queries", () => {
  const mod = requireBuilder();
  assert.equal(typeof mod.hasHighQueryOverlap, "function", "hasHighQueryOverlap must be exported");
  const { hasHighQueryOverlap } = mod;

  const base = "Does catboost ordered boosting require paxos consensus quorum replication";
  const nearDup = "Does catboost ordered boosting require paxos consensus quorum nodes";
  const diverse = "How does Cremonese violin spruce varnish curing affect acoustic resonance";

  assert.equal(hasHighQueryOverlap(nearDup, [base]), true, "high token Jaccard (> 0.35) must be flagged");
  assert.equal(hasHighQueryOverlap(diverse, [base]), false, "diverse query must be accepted");

  // Exact 0.35 boundary: 7 shared / (13 + 14 - 7) = 7 / 20 = 0.35 -> strict '>' must return false
  const exactA = "t1 t2 t3 t4 t5 t6 t7 a1 a2 a3 a4 a5 a6";
  const exactB = "t1 t2 t3 t4 t5 t6 t7 b1 b2 b3 b4 b5 b6 b7";
  assert.equal(computeLexicalOverlap(exactA, exactB).jaccard, 0.35);
  assert.equal(hasHighQueryOverlap(exactA, [exactB]), false, "exact 0.35 boundary must pass (strict >)");
  assert.equal(hasHighQueryOverlap(exactA, [exactB], 0.3499), true, "custom lower maxJaccard must flag 0.35");

  // Multi-entry list with blank entries and late match
  assert.equal(hasHighQueryOverlap(nearDup, ["", "   ", diverse, base]), true);
  assert.equal(hasHighQueryOverlap(diverse, ["", "   ", base]), false);

  // Edge cases: empty/null inputs and non-finite threshold fallback to 0.35
  assert.equal(hasHighQueryOverlap("", [base]), false);
  assert.equal(hasHighQueryOverlap("   ", [base]), false);
  assert.equal(hasHighQueryOverlap(null, [base]), false);
  assert.equal(hasHighQueryOverlap(nearDup, []), false);
  assert.equal(hasHighQueryOverlap(nearDup, null), false);
  assert.equal(hasHighQueryOverlap(nearDup, [base], null), true);
  assert.equal(hasHighQueryOverlap(exactA, [exactB], Number.NaN), false);
});

test("buildGenerationPrompt assigns per-item vocab slices, OOC domains, and fenced recentQueries with backward compatibility", () => {
  const mod = requireBuilder();
  const { buildGenerationPrompt, OOC_SUBTLE_DOMAINS } = mod;
  assert.ok(Array.isArray(OOC_SUBTLE_DOMAINS) && OOC_SUBTLE_DOMAINS.length >= 20);

  const pool36 = Array.from({ length: 36 }, (_, i) => `vtok${String(i).padStart(2, "0")}`);
  const p0 = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: pool36,
    itemIndex: 0,
  });
  const p1 = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: pool36,
    itemIndex: 1,
  });
  const p2 = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: pool36,
    itemIndex: 2,
  });

  const extractVocab = (prompt) => {
    const m = prompt.match(/Real corpus vocabulary sample:\s*([^\n]+)/);
    assert.ok(m, "prompt must contain vocabulary sample line");
    return m[1].split(",").map((s) => s.trim()).filter(Boolean);
  };
  const v0 = extractVocab(p0);
  const v1 = extractVocab(p1);
  const v2 = extractVocab(p2);
  assert.equal(v0.length, 12, "in_vocab_false_premise must use 12-term vocab slice");
  assert.equal(v1.length, 12);
  assert.equal(v2.length, 12);
  assert.equal(new Set([...v0, ...v1, ...v2]).size, 36, "itemIndex 0, 1, 2 must get disjoint vocab slices");

  // Backward compatibility when itemIndex / recentQueries omitted
  const pCompat = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: pool36,
  });
  assert.deepEqual(extractVocab(pCompat), v0);
  assert.ok(!pCompat.includes("Recent hard-negative queries to avoid:"));

  // recentQueries capped at 5 most recent and escaped inside <untrusted_data>
  const sevenRecent = [
    "oldest query one",
    "old query two",
    "recent query three",
    "recent query four",
    "   ",
    "recent query five",
    "recent query six",
    "recent query <seven>",
  ];
  const pRecent = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "in_vocab_false_premise",
    vocabSample: pool36,
    itemIndex: 1,
    recentQueries: sevenRecent,
  });
  assert.match(pRecent, /different topic|avoid repeating/i);
  assert.match(pRecent, /<untrusted_data>\nRecent hard-negative queries to avoid:/);
  assert.ok(!pRecent.includes("oldest query one"), "only last 5 recent queries may be included");
  assert.ok(!pRecent.includes("old query two"), "only last 5 recent queries may be included");
  assert.ok(pRecent.includes("recent query three"));
  assert.ok(pRecent.includes("recent query &lt;seven&gt;"), "untrusted angle brackets must be escaped");

  // out_of_corpus_subtle: domain assignment, explicit override, backward compat, and recentQueries
  const oocCompat = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "out_of_corpus_subtle",
  });
  assert.ok(oocCompat.includes(OOC_SUBTLE_DOMAINS[0]), "default OOC prompt must include OOC_SUBTLE_DOMAINS[0]");
  assert.match(oocCompat, /strictly inside/i);

  const oocIdx2 = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "out_of_corpus_subtle",
    itemIndex: 2,
    recentQueries: ["prior ooc topic alpha", "prior ooc topic beta"],
  });
  assert.ok(oocIdx2.includes(OOC_SUBTLE_DOMAINS[2]), "itemIndex=2 must assign OOC_SUBTLE_DOMAINS[2]");
  assert.ok(oocIdx2.includes("prior ooc topic alpha"));
  assert.ok(oocIdx2.includes("prior ooc topic beta"));

  const oocWrapped = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "out_of_corpus_subtle",
    itemIndex: OOC_SUBTLE_DOMAINS.length + 1,
  });
  assert.ok(oocWrapped.includes(OOC_SUBTLE_DOMAINS[1]), "itemIndex past domain length must wrap modulo length");

  const oocExplicit = buildGenerationPrompt("semantic_hard_negatives", null, {
    subBucket: "out_of_corpus_subtle",
    itemIndex: 0,
    oocDomain: "glassblowing <kiln> annealing",
  });
  assert.ok(oocExplicit.includes("glassblowing &lt;kiln&gt; annealing"));
  assert.ok(!oocExplicit.includes(OOC_SUBTLE_DOMAINS[0]));
});

test("buildEvalV3Dataset passes distinct vocab slices and OOC domains across semantic_hard_negatives and retries near-duplicates", async (t) => {
  const mod = requireBuilder();
  const { buildEvalV3Dataset, OOC_SUBTLE_DOMAINS, hasHighQueryOverlap } = mod;
  assert.ok(Array.isArray(OOC_SUBTLE_DOMAINS) && OOC_SUBTLE_DOMAINS.length >= 20);
  assert.equal(typeof hasHighQueryOverlap, "function");

  const { dir, dbPath } = createVaultFixture(t, { itemsPerBucket: 14 });
  const outDir = join(dir, "out-hneg-div");

  const inVocabQueries = [
    "Does pagedattention virtual block table paging use contiguous allocation serving queues",
    "Can speculative decoding parallel tree verification check draft token branches",
    "Does flashattention online softmax tiling avoid writing quadratic matrices hbm",
    "Why mutating leading prefix cache prompts spikes billing latency",
    "Does atomic pretooluse budget reservation stop parallel agent transactions",
    "Can asymmetric warp divergence stalls serialize custom gemm pipelines",
    "Does asyncgrpo sandboxed verifier harnesses isolate reward hacking trajectories",
  ];
  // Construct 7 OOC queries where query #2 has exact jaccard === 0.35 with query #0 (7 shared / 20 union)
  const oocQueries = [
    "fermentation brine salinity lactic yeast barrel temperature cellar oak aging time mold craft",
    "Cremonese violin spruce acoustic plate varnish curing interval workshop bench",
    "fermentation brine salinity lactic yeast barrel temperature alpine glacier crevasse rope rescue knot ice",
    "forestry silviculture canopy thinning timber yield harvest rotation cycle",
    "horology mechanical lever escapement mainspring torque jewel lubrication spec",
    "ceramic stoneware reduction kiln firing glaze vitrification cone curve",
    "beekeeping hive winterization insulation varroa mites honey store weight",
  ];
  assert.equal(computeLexicalOverlap(oocQueries[0], oocQueries[2]).jaccard, 0.35);

  const inVocabSlicesSeen = [];
  const oocDomainsSeen = [];
  const inVocabRecentCounts = [];
  const oocRecentCounts = [];
  let inVocabIdx = 0;
  let oocIdx = 0;
  let injectedInVocabNearDup = false;
  let injectedOocNearDup = false;
  let sawInVocabNearDupRejection = false;
  let sawOocNearDupRejection = false;
  let seq = 0;

  const built = await buildEvalV3Dataset({
    dbPath,
    outDir,
    perBucket: 14,
    seed: 20261210,
    hardCapUsd: 1.5,
    maxRetriesPerItem: 2,
    apiKey: "mock",
    fetchImpl: async (_url, init) => {
      seq += 1;
      const p = JSON.parse(init.body).contents[0].parts[0].text;
      const isRetry = p.includes("Previous attempt rejected");

      if (p.includes("Sub-bucket: in_vocab_false_premise")) {
        if (isRetry && p.includes("near_duplicate_hard_negative")) {
          sawInVocabNearDupRejection = true;
        }
        if (!isRetry) {
          const vocabMatch = p.match(/Real corpus vocabulary sample:\s*([^\n]+)/);
          assert.ok(vocabMatch, "in_vocab prompt must include vocabulary sample");
          inVocabSlicesSeen.push(vocabMatch[1].split(",").map((s) => s.trim()).filter(Boolean));
          const recentMatch = p.match(/Recent hard-negative queries to avoid:\n([\s\S]*?)\n<\/untrusted_data>/);
          inVocabRecentCounts.push(recentMatch ? recentMatch[1].trim().split("\n").length : 0);
        }
        if (inVocabIdx === 1 && !injectedInVocabNearDup) {
          injectedInVocabNearDup = true;
          // Near-duplicate of inVocabQueries[0] (not exact match, high Jaccard > 0.35)
          return makeGeminiResponse({
            query: "Does pagedattention virtual block table paging use contiguous allocation serving pools",
            language: "en",
          });
        }
        return makeGeminiResponse({ query: inVocabQueries[inVocabIdx++], language: "en" });
      }

      if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
        if (isRetry && p.includes("near_duplicate_hard_negative")) {
          sawOocNearDupRejection = true;
        }
        if (!isRetry) {
          const domainMatch = p.match(/Assigned domain:\s*([^\n]+)/);
          assert.ok(domainMatch, "out_of_corpus_subtle prompt must include Assigned domain");
          oocDomainsSeen.push(domainMatch[1].trim());
          const recentMatch = p.match(/Recent hard-negative queries to avoid:\n([\s\S]*?)\n<\/untrusted_data>/);
          oocRecentCounts.push(recentMatch ? recentMatch[1].trim().split("\n").length : 0);
        }
        if (oocIdx === 1 && !injectedOocNearDup) {
          injectedOocNearDup = true;
          // Near-duplicate of oocQueries[0] (not exact match, high Jaccard > 0.35)
          return makeGeminiResponse({
            query: "fermentation brine salinity lactic yeast barrel temperature cellar oak aging time crock",
            language: "en",
          });
        }
        return makeGeminiResponse({ query: oocQueries[oocIdx++], language: "en" });
      }

      if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
        return makeGeminiResponse({
          query: `How should engineers stop silent degradation during rapid automated releases item ${seq}`,
          language: "en",
        });
      }
      return makeGeminiResponse({
        query: `Grounded retrieval question covering system mechanism detail item ${seq}`,
        language: "en",
      });
    },
  });

  // Verify 7 disjoint 12-term vocab slices (84 distinct terms -> proves vocab pool >> old 40-term cap)
  assert.equal(inVocabSlicesSeen.length, 7);
  for (const slice of inVocabSlicesSeen) {
    assert.equal(slice.length, 12, "each in_vocab item must receive a 12-term slice");
  }
  assert.equal(
    new Set(inVocabSlicesSeen.flat()).size,
    84,
    "all 7 in_vocab_false_premise items must receive completely disjoint 12-term vocab windows"
  );

  // Verify 7 distinct OOC domains matching OOC_SUBTLE_DOMAINS[0..6]
  assert.deepEqual(oocDomainsSeen, OOC_SUBTLE_DOMAINS.slice(0, 7));

  // Verify recentQueries progression capped at 5 on the 7th item (6 prior items)
  assert.deepEqual(inVocabRecentCounts, [0, 1, 2, 3, 4, 5, 5]);
  assert.deepEqual(oocRecentCounts, [0, 1, 2, 3, 4, 5, 5]);

  // Verify near-duplicate rejections and retries exercised on both sub-buckets while exact 0.35 boundary passed
  assert.equal(injectedInVocabNearDup, true);
  assert.equal(injectedOocNearDup, true);
  assert.equal(sawInVocabNearDupRejection, true);
  assert.equal(sawOocNearDupRejection, true);
  assert.equal(built.manifest.stats.retries_used, 2, "exact 2 retries (near-dups rejected, exact 0.35 accepted)");
  assert.equal(built.manifest.validation.combined_ok, true);

  // Verify all emitted hard negatives are pairwise <= 0.35 Jaccard
  const allHneg = [...built.devRecords, ...built.heldoutRecords]
    .filter((r) => r.bucket === "semantic_hard_negatives")
    .map((r) => r.query);
  assert.equal(allHneg.length, 14);
  for (let i = 0; i < allHneg.length; i += 1) {
    for (let j = i + 1; j < allHneg.length; j += 1) {
      assert.ok(
        computeLexicalOverlap(allHneg[i], allHneg[j]).jaccard <= 0.35,
        `hard negatives ${i} and ${j} exceeded 0.35 Jaccard`
      );
    }
  }

  // Persistent near-duplicate exhausts retries and fails closed with near_duplicate_hard_negative
  let failSeq = 0;
  let oocFailCount = 0;
  await assert.rejects(
    () =>
      buildEvalV3Dataset({
        dbPath,
        outDir: join(dir, "out-hneg-fail"),
        perBucket: 4,
        seed: 20261210,
        hardCapUsd: 1.5,
        maxRetriesPerItem: 1,
        apiKey: "mock",
        fetchImpl: async (_url, init) => {
          failSeq += 1;
          const p = JSON.parse(init.body).contents[0].parts[0].text;
          if (p.includes("Sub-bucket: in_vocab_false_premise")) {
            return makeGeminiResponse({ query: inVocabQueries[failSeq % inVocabQueries.length], language: "en" });
          }
          if (p.includes("Sub-bucket: out_of_corpus_subtle")) {
            oocFailCount += 1;
            return makeGeminiResponse({
              query: `Cremonese violin spruce acoustic plate varnish curing workshop batch ${oocFailCount}`,
              language: "en",
            });
          }
          if (p.includes("Bucket: vague_owner_intent") || p.includes("Bucket: crosslang_paraphrase")) {
            return makeGeminiResponse({
              query: `How should engineers stop silent degradation during rapid releases case ${failSeq}`,
              language: "en",
            });
          }
          return makeGeminiResponse({
            query: `Grounded retrieval question covering system mechanism detail case ${failSeq}`,
            language: "en",
          });
        },
      }),
    /GENERATION_FAILED:semantic_hard_negatives:.*near_duplicate_hard_negative/
  );
});
