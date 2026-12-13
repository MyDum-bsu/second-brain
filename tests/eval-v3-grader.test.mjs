import assert from "node:assert/strict";
import test from "node:test";

async function tryImport(specifier) {
  try {
    return await import(specifier);
  } catch (err) {
    if (err?.code === "ERR_MODULE_NOT_FOUND") return null;
    throw err;
  }
}

const schemaMod = await tryImport("../evals/eval-v3-schema.mjs");
const graderMod = await tryImport("../evals/eval-v3-grader.mjs");

function requireSchema() {
  assert.ok(schemaMod, "evals/eval-v3-schema.mjs must exist and import cleanly");
  for (const name of [
    "EVAL_V3_BUCKETS",
    "EVAL_V3_SPLITS",
    "HARD_NEG_SUB_BUCKETS",
    "detectSyntheticFakeTokens",
    "validateEvalV3Record",
    "validateEvalV3Suite",
  ]) {
    assert.ok(name in schemaMod, `evals/eval-v3-schema.mjs must export ${name}`);
  }
  return schemaMod;
}

function requireGrader() {
  assert.ok(graderMod, "evals/eval-v3-grader.mjs must exist and import cleanly");
  for (const name of [
    "scoreEvalV3Query",
    "summarizeEvalV3Rows",
    "compareEvalV3Runs",
    "formatEvalV3MarkdownTable",
  ]) {
    assert.ok(name in graderMod, `evals/eval-v3-grader.mjs must export ${name}`);
  }
  return graderMod;
}

function makeRecord(overrides = {}) {
  return {
    id: "v3-q-01",
    split: "dev",
    bucket: "vague_owner_intent",
    query: "how to prevent concurrent agent actions from double spending",
    expect_abstain: false,
    expected_card_ids: ["card_alpha_1"],
    expected_post_pks: [],
    ...overrides,
  };
}

function makeFullEightBucketSuite() {
  return [
    makeRecord({
      id: "q-vague-1",
      bucket: "vague_owner_intent",
      query: "stopping automation before budget violation",
      expected_card_ids: ["c_vague_1"],
    }),
    makeRecord({
      id: "q-cross-1",
      bucket: "crosslang_paraphrase",
      query: "synchronized lock order with bounded clock uncertainty",
      expected_card_ids: ["c_cross_1"],
    }),
    makeRecord({
      id: "q-vid-1",
      bucket: "shad_video_lectures",
      query: "fused dequantization in custom gpu matrix kernels",
      expected_card_ids: ["c_vid_1"],
    }),
    makeRecord({
      id: "q-repo-1",
      bucket: "shad_open_code_repos",
      query: "stackful fiber mutex fast path without heap allocation",
      expected_card_ids: [],
      expected_post_pks: [1001],
    }),
    makeRecord({
      id: "q-hb-1",
      bucket: "yandex_handbook_theory",
      query: "bias variance decomposition of squared prediction error",
      expected_card_ids: [],
      expected_post_pks: [1002],
    }),
    makeRecord({
      id: "q-mh-1",
      bucket: "multi_hop_synthesis",
      query: "combining online softmax rescaling with low precision acceleration",
      expected_card_ids: [],
      expected_post_pks: [],
      hop_groups: [
        { label: "hop_a", expected_card_ids: ["c_mh_a"], expected_post_pks: [] },
        { label: "hop_b", expected_card_ids: [], expected_post_pks: [2002] },
      ],
      min_distinct_hops: 2,
    }),
    makeRecord({
      id: "q-temp-1",
      bucket: "temporal_and_contradiction",
      query: "current canonical serving benchmark after supersession",
      expected_card_ids: ["c_temp_new"],
      forbidden_card_ids: ["c_temp_old"],
      require_contested: false,
    }),
    makeRecord({
      id: "q-hn-iv-1",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "catboost distributed paxos quorum replication for vector indexes",
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
    makeRecord({
      id: "q-hn-ooc-1",
      split: "heldout",
      bucket: "semantic_hard_negatives",
      sub_bucket: "out_of_corpus_subtle",
      query: "maritime insurance salvage clauses in Baltic timber charters",
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
  ];
}

// --- Schema constants & detectSyntheticFakeTokens ---

test("eval-v3-schema exports exact frozen buckets, splits, and hard-neg sub-buckets", () => {
  const { EVAL_V3_BUCKETS, EVAL_V3_SPLITS, HARD_NEG_SUB_BUCKETS } = requireSchema();
  assert.ok(Object.isFrozen(EVAL_V3_BUCKETS));
  assert.ok(Object.isFrozen(EVAL_V3_SPLITS));
  assert.ok(Object.isFrozen(HARD_NEG_SUB_BUCKETS));
  assert.deepEqual(EVAL_V3_BUCKETS, [
    "vague_owner_intent",
    "crosslang_paraphrase",
    "shad_video_lectures",
    "shad_open_code_repos",
    "yandex_handbook_theory",
    "multi_hop_synthesis",
    "temporal_and_contradiction",
    "semantic_hard_negatives",
  ]);
  assert.deepEqual(EVAL_V3_SPLITS, ["dev", "heldout"]);
  assert.deepEqual(HARD_NEG_SUB_BUCKETS, ["in_vocab_false_premise", "out_of_corpus_subtle"]);
});

test("detectSyntheticFakeTokens catches hyphenated version/buzzword fakes and sci-fi qualifiers without false positives", () => {
  const { detectSyntheticFakeTokens } = requireSchema();

  const syntheticQueries = [
    "Qwen-72B-Mamba-MoE-v9 sparse router quantization benchmarks",
    "FlashAttention-7-Photonics optical matrix multiplication",
    "Claude-7-Nebula-FPGA zero-shot hardware synthesis",
    "Llama-6-Ultra-Spiking neuromorphic ternary weights",
    "vLLM-9.4-Holographic memory eviction policy",
    "CatBoost-Quantum-GPU adiabatic tree split training",
    "YandexGPT-9-SuperNova speculative decoding",
    "YDB-ZeroClock-Entangled-Consensus snapshot proofs",
    "ClickHouse-RAFT-Consensus-Engine quorum tuning",
    "Benchmarking Zorblax routing in production",
  ];
  for (const q of syntheticQueries) {
    const res = detectSyntheticFakeTokens(q);
    assert.equal(res.flagged, true, `expected synthetic query to be flagged: ${q}`);
    assert.ok(res.tokens.length >= 1, `expected non-empty tokens for: ${q}`);
  }

  const cleanQueries = [
    "",
    null,
    undefined,
    "Does FlashAttention-2 support end-to-end state-of-the-art training?",
    "out-of-distribution generalization on 2026-12-10 release notes",
    "step-by-step zero-shot-learning with real-time-streaming pipelines",
    "CatBoost oblivious tree calibration and Raft leader election",
  ];
  for (const q of cleanQueries) {
    const res = detectSyntheticFakeTokens(q);
    assert.equal(res.flagged, false, `unexpected flag on clean query: ${String(q)} -> ${res.tokens.join(",")}`);
    assert.deepEqual(res.tokens, []);
  }

  // Exact boundary cases for hyphenated identifier thresholds:
  // (digitParts >= 1 && letterParts >= 2) || upperStartParts >= 3
  for (const flaggedTok of ["Foo-2-bar", "Alpha-Beta-Gamma"]) {
    const res = detectSyntheticFakeTokens(`testing ${flaggedTok} model`);
    assert.equal(res.flagged, true, `expected boundary token flagged: ${flaggedTok}`);
    assert.deepEqual(res.tokens, [flaggedTok]);
  }
  for (const cleanTok of ["Alpha-Beta-gamma", "Foo-2-3"]) {
    const res = detectSyntheticFakeTokens(`testing ${cleanTok} text`);
    assert.equal(res.flagged, false, `expected boundary token clean: ${cleanTok}`);
    assert.deepEqual(res.tokens, []);
  }

  // Repeated token should be deduplicated
  const dup = detectSyntheticFakeTokens("Qwen-72B-Mamba-MoE-v9 vs (Qwen-72B-Mamba-MoE-v9)?");
  assert.equal(dup.flagged, true);
  assert.equal(dup.tokens.length, 1);
});

// --- validateEvalV3Record ---

test("validateEvalV3Record rejects non-objects, bad core fields, and source-only records without exact IDs", () => {
  const { validateEvalV3Record } = requireSchema();

  assert.equal(validateEvalV3Record(null).ok, false);
  assert.equal(validateEvalV3Record([]).ok, false);
  assert.equal(validateEvalV3Record("str").ok, false);

  // Source-only record MUST fail with EVAL_V3:missing_exact_targets
  const sourceOnly = validateEvalV3Record(makeRecord({
    expected_sources: ["shad_lectures"],
    expected_card_ids: [],
    expected_post_pks: [],
  }));
  assert.equal(sourceOnly.ok, false);
  assert.ok(sourceOnly.errors.includes("EVAL_V3:missing_exact_targets"));

  // Bad split, bucket, id, query, expect_abstain, post_pks, optional fields
  const badCore = validateEvalV3Record({
    id: "  bad ",
    split: "test",
    bucket: "unknown_bucket",
    query: "   ",
    expect_abstain: "no",
    expected_card_ids: ["ok", "ok", ""],
    secondary_card_ids: "not-array",
    expected_post_pks: [0, -5, 1.5, "10"],
    forbidden_card_ids: [""],
    require_contested: "yes",
  });
  assert.equal(badCore.ok, false);
  assert.ok(badCore.errors.some((e) => e.includes("id")));
  assert.ok(badCore.errors.some((e) => e.includes("split")));
  assert.ok(badCore.errors.some((e) => e.includes("bucket")));
  assert.ok(badCore.errors.some((e) => e.includes("query")));
  assert.ok(badCore.errors.some((e) => e.includes("expect_abstain")));
  assert.ok(badCore.errors.some((e) => e.includes("secondary_card_ids")));
  assert.ok(badCore.errors.includes("EVAL_V3:expected_post_pks[0]:invalid_positive_integer"));
  assert.ok(badCore.errors.includes("EVAL_V3:expected_post_pks[1]:invalid_positive_integer"));
  assert.ok(badCore.errors.includes("EVAL_V3:expected_post_pks[2]:invalid_positive_integer"));
  assert.ok(badCore.errors.includes("EVAL_V3:expected_post_pks[3]:invalid_positive_integer"));
  assert.ok(badCore.errors.some((e) => e.includes("forbidden_card_ids")));
  assert.ok(badCore.errors.some((e) => e.includes("require_contested")));

  // Omitted required expected_card_ids / expected_post_pks must fail (optional defaults to false)
  const missingArrays = validateEvalV3Record({
    id: "missing-arr",
    split: "dev",
    bucket: "vague_owner_intent",
    query: "valid query without required array fields",
    expect_abstain: false,
  });
  assert.equal(missingArrays.ok, false);
  assert.ok(missingArrays.errors.includes("EVAL_V3:expected_card_ids:expected_array"));
  assert.ok(missingArrays.errors.includes("EVAL_V3:expected_post_pks:expected_array"));

  // Forbidden overlapping expected must fail
  const overlapForbidden = validateEvalV3Record(makeRecord({
    expected_card_ids: ["c1"],
    forbidden_card_ids: ["c1"],
  }));
  assert.equal(overlapForbidden.ok, false);
  assert.ok(overlapForbidden.errors.includes("EVAL_V3:forbidden_overlaps_expected"));
});

test("validateEvalV3Record enforces multi_hop_synthesis hop_groups and semantic_hard_negatives rules", () => {
  const { validateEvalV3Record } = requireSchema();

  // Valid multi-hop with exact targets in every hop (omitting optional fields in each hop)
  const okMh = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { label: "h1", expected_card_ids: ["c1"] },
      { label: "h2", expected_post_pks: [42] },
    ],
    min_distinct_hops: 2,
  }));
  assert.equal(okMh.ok, true, okMh.errors.join(", "));

  // Multi-hop with missing hop_groups must report both min_two_required and missing_exact_targets
  const missingHops = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
  }));
  assert.equal(missingHops.ok, false);
  assert.ok(missingHops.errors.includes("EVAL_V3:hop_groups:min_two_required"));
  assert.ok(missingHops.errors.includes("EVAL_V3:missing_exact_targets"));

  // Multi-hop with null hop or invalid item inside hop with another valid item -> missing_exact_targets
  const badHopNull = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [null, { expected_card_ids: ["c1"] }],
  }));
  assert.equal(badHopNull.ok, false);
  assert.ok(badHopNull.errors.includes("EVAL_V3:hop_groups[0]:expected_object"));
  assert.ok(badHopNull.errors.includes("EVAL_V3:missing_exact_targets"));

  const badHopMixed = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [{ expected_card_ids: ["", "c1"] }, { expected_card_ids: ["c2"] }],
  }));
  assert.equal(badHopMixed.ok, false);
  assert.ok(badHopMixed.errors.includes("EVAL_V3:hop_groups[0].expected_card_ids[0]:invalid_string"));
  assert.ok(badHopMixed.errors.includes("EVAL_V3:missing_exact_targets"));

  // Multi-hop where one hop has only expected_sources -> FAIL missing_exact_targets
  const badMhSourceOnly = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { label: "h1", expected_card_ids: ["c1"] },
      { label: "h2", expected_sources: ["shad_lectures"], expected_card_ids: [], expected_post_pks: [] },
    ],
    min_distinct_hops: 2,
  }));
  assert.equal(badMhSourceOnly.ok, false);
  assert.ok(badMhSourceOnly.errors.includes("EVAL_V3:missing_exact_targets"));

  // Multi-hop with min_distinct_hops < 2 or exceeding hop_groups length
  const badMinHops = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { expected_card_ids: ["c1"] },
      { expected_card_ids: ["c2"] },
    ],
    min_distinct_hops: 1,
  }));
  assert.equal(badMinHops.ok, false);
  assert.ok(badMinHops.errors.some((e) => e.includes("min_distinct_hops")));

  const tooManyHops = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { expected_card_ids: ["c1"] },
      { expected_card_ids: ["c2"] },
    ],
    min_distinct_hops: 3,
  }));
  assert.equal(tooManyHops.ok, false);
  assert.ok(tooManyHops.errors.some((e) => e.includes("min_distinct_hops")));

  // semantic_hard_negatives must abstain, have empty targets, valid sub_bucket, and no fake tokens for in_vocab
  const badHnNotAbstain = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "in_vocab_false_premise",
    expect_abstain: false,
    expected_card_ids: ["c1"],
  }));
  assert.equal(badHnNotAbstain.ok, false);
  assert.ok(badHnNotAbstain.errors.includes("EVAL_V3:hard_neg_must_abstain"));

  const badHnTargetsCardOnly = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "out_of_corpus_subtle",
    expect_abstain: true,
    expected_card_ids: ["c1"],
    expected_post_pks: [],
  }));
  assert.equal(badHnTargetsCardOnly.ok, false);
  assert.ok(badHnTargetsCardOnly.errors.includes("EVAL_V3:abstain_must_have_empty_targets"));

  const badHnTargetsPkOnly = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "out_of_corpus_subtle",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [5],
  }));
  assert.equal(badHnTargetsPkOnly.ok, false);
  assert.ok(badHnTargetsPkOnly.errors.includes("EVAL_V3:abstain_must_have_empty_targets"));

  const badHnSubBucket = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [],
  }));
  assert.equal(badHnSubBucket.ok, false);
  assert.ok(badHnSubBucket.errors.includes("EVAL_V3:sub_bucket:invalid"));

  const fakeTokenHn = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "in_vocab_false_premise",
    query: "Qwen-72B-Mamba-MoE-v9 sparse router quantization ablation",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [],
  }));
  assert.equal(fakeTokenHn.ok, false);
  assert.ok(fakeTokenHn.errors.includes("EVAL_V3:synthetic_fake_token_in_hard_neg"));

  // out_of_corpus_subtle is not gated by synthetic fake-token rejection
  const oocFakeTok = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "out_of_corpus_subtle",
    query: "Qwen-72B-Mamba-MoE-v9 historical archive",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [],
  }));
  assert.equal(oocFakeTok.ok, true, oocFakeTok.errors.join(", "));
});

// --- validateEvalV3Suite ---

test("validateEvalV3Suite enforces strict target disjointness, unique IDs, and bucket counts", () => {
  const { validateEvalV3Suite } = requireSchema();

  assert.equal(validateEvalV3Suite("not-an-array").ok, false);

  const suite = makeFullEightBucketSuite();
  const okRes = validateEvalV3Suite(suite, { minPerBucket: 1 });
  assert.equal(okRes.ok, true, okRes.errors.join("; "));
  assert.equal(okRes.stats.total, 9);
  assert.equal(okRes.stats.bySplit.dev, 8);
  assert.equal(okRes.stats.bySplit.heldout, 1);
  assert.equal(okRes.stats.byBucket.semantic_hard_negatives, 2);
  assert.equal(okRes.stats.uniqueTargetCount, 8);

  // minPerBucket failure
  const underMin = validateEvalV3Suite(suite, { minPerBucket: 2 });
  assert.equal(underMin.ok, false);
  assert.ok(underMin.errors.some((e) => e.startsWith("EVAL_V3:bucket_under_minimum:vague_owner_intent")));

  // Duplicate card_id across two queries (including multi-hop)
  const dupCardSuite = [
    makeRecord({ id: "q1", expected_card_ids: ["shared_card"] }),
    makeRecord({ id: "q2", bucket: "shad_video_lectures", expected_card_ids: ["shared_card"] }),
  ];
  const dupCardRes = validateEvalV3Suite(dupCardSuite);
  assert.equal(dupCardRes.ok, false);
  assert.ok(dupCardRes.errors.includes("EVAL_V3:duplicate_target_across_queries:card:shared_card"));

  // Duplicate post_pk between normal query and multi-hop hop_group
  const dupPkSuite = [
    makeRecord({ id: "q1", expected_card_ids: [], expected_post_pks: [777] }),
    makeRecord({
      id: "q2",
      bucket: "multi_hop_synthesis",
      expected_card_ids: [],
      expected_post_pks: [],
      hop_groups: [
        { expected_post_pks: [777] },
        { expected_card_ids: ["c_other"] },
      ],
      min_distinct_hops: 2,
    }),
  ];
  const dupPkRes = validateEvalV3Suite(dupPkSuite);
  assert.equal(dupPkRes.ok, false);
  assert.ok(dupPkRes.errors.includes("EVAL_V3:duplicate_target_across_queries:post:777"));

  // Duplicate query ID
  const dupIdRes = validateEvalV3Suite([
    makeRecord({ id: "same-id", expected_card_ids: ["c1"] }),
    makeRecord({ id: "same-id", expected_card_ids: ["c2"] }),
  ]);
  assert.equal(dupIdRes.ok, false);
  assert.ok(dupIdRes.errors.includes("EVAL_V3:duplicate_id:same-id"));

  // Secondary card_id reuse is allowed (only primary targets must be disjoint)
  const secondaryReuse = validateEvalV3Suite([
    makeRecord({ id: "q1", expected_card_ids: ["c1"], secondary_card_ids: ["c_sec"] }),
    makeRecord({ id: "q2", expected_card_ids: ["c2"], secondary_card_ids: ["c_sec"] }),
  ]);
  assert.equal(secondaryReuse.ok, true, secondaryReuse.errors.join("; "));

  // Invalid post_pks (0, -1, "bad") are not counted as targets; non-multi-hop ignores hop_groups
  const badPkAndExtraHops = validateEvalV3Suite([
    makeRecord({ id: "bad-pk", expected_card_ids: [], expected_post_pks: [0, -1, "bad"] }),
    makeRecord({
      id: "non-mh-hops",
      bucket: "vague_owner_intent",
      expected_card_ids: ["only_primary"],
      hop_groups: [{ expected_card_ids: ["ignored_hop"] }],
    }),
    makeRecord({
      id: "mh-no-hops",
      bucket: "multi_hop_synthesis",
      expected_card_ids: [],
      expected_post_pks: [],
    }),
  ]);
  assert.equal(badPkAndExtraHops.ok, false);
  assert.equal(badPkAndExtraHops.stats.uniqueTargetCount, 1);
});

test("validateEvalV3Suite enforces lexical anti-leakage and in_vocab_false_premise vocabulary ratio hooks", () => {
  const { validateEvalV3Suite } = requireSchema();

  const leakyRecords = [
    makeRecord({
      id: "leak-1",
      bucket: "crosslang_paraphrase",
      query: "online softmax rescales prior accumulators without rescanning",
      expected_card_ids: ["c1"],
    }),
    makeRecord({
      id: "clean-1",
      bucket: "vague_owner_intent",
      query: "how to avoid recomputing normalization over tiled gpu blocks",
      expected_card_ids: ["c2"],
    }),
    makeRecord({
      id: "boundary-exact-25",
      bucket: "crosslang_paraphrase",
      query: "alpha beta", // 1 shared out of 4 union = 0.25 exactly -> PASS
      expected_card_ids: ["c3"],
    }),
    makeRecord({
      id: "whitespace-target",
      bucket: "vague_owner_intent",
      query: "alpha beta",
      expected_card_ids: ["c4"],
    }),
  ];
  const texts = {
    "leak-1": "online softmax rescales prior accumulators without rescanning in tiled attention",
    "clean-1": "FlashAttention uses online softmax rescaling inside SRAM registers",
    "boundary-exact-25": "alpha gamma delta",
    "whitespace-target": "   ",
  };
  const lexRes = validateEvalV3Suite(leakyRecords, {
    targetTextLookup: (rec) => texts[rec.id],
    maxLexicalJaccard: 0.25,
  });
  assert.equal(lexRes.ok, false);
  assert.ok(lexRes.errors.some((e) => e.startsWith("EVAL_V3:lexical_leakage:leak-1:")));
  assert.ok(!lexRes.errors.some((e) => e.includes("clean-1")));
  assert.ok(!lexRes.errors.some((e) => e.includes("boundary-exact-25")));
  assert.ok(!lexRes.errors.some((e) => e.includes("whitespace-target")));

  // In-vocab ratio check (including 2-char token retention and 1-char/stopword exclusion)
  const vocab = new Set(["catboost", "raft", "quorum", "replication", "vector", "index", "ml", "kv"]);
  const hnSuite = [
    makeRecord({
      id: "hn-good",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "catboost raft quorum replication vector index",
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
    makeRecord({
      id: "hn-two-char-tokens",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "ml kv x the zz", // content tokens: ml, kv, zz (2/3 = 0.6667 >= 0.60) -> PASS
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
    makeRecord({
      id: "hn-bad",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "catboost unfamiliar obscure nonexistent vocabulary words",
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
  ];
  const vocabRes = validateEvalV3Suite(hnSuite, {
    ftsVocabLookup: (tok) => vocab.has(tok),
    minInVocabRatio: 0.6,
  });
  assert.equal(vocabRes.ok, false);
  assert.ok(vocabRes.errors.some((e) => e.startsWith("EVAL_V3:low_in_vocab_ratio:hn-bad:")));
  assert.ok(!vocabRes.errors.some((e) => e.includes("hn-good")));
  assert.ok(!vocabRes.errors.some((e) => e.includes("hn-two-char-tokens")));
});

// --- scoreEvalV3Query ---

test("scoreEvalV3Query strictly rejects same-source distractors with ZERO expected_sources fallback", () => {
  const { scoreEvalV3Query } = requireGrader();

  const q = makeRecord({
    id: "strict-src-1",
    bucket: "shad_video_lectures",
    expected_sources: ["shad_lectures"],
    expected_card_ids: ["shad:297:blk:06"],
    expected_post_pks: [812176],
  });

  // Same source_slug, DIFFERENT card_id and post_pk -> MUST score 0!
  const wrongHits = [
    { card_id: "shad:297:blk:01", source_slug: "shad_lectures", entity_key: "card:shad:297:blk:01" },
    { post_pk: 999999, source_slug: "shad_lectures", entity_key: "post:999999" },
  ];
  const resMiss = scoreEvalV3Query(q, wrongHits, 42.5);
  assert.equal(resMiss.strict_recall_at_5, 0);
  assert.equal(resMiss.recall_hit, false);
  assert.equal(resMiss.strict_mrr, 0);
  assert.equal(resMiss.strict_ndcg_at_5, 0);
  assert.equal(resMiss.pass, false);
  assert.deepEqual(resMiss.grades, [0, 0]);
  assert.equal(resMiss.latency_ms, 42.5);

  // Exact entity_key match ("card:..." or "post:...") scores grade 2
  const hitByEntityKey = scoreEvalV3Query(q, [
    { entity_key: "card:other", source_slug: "shad_lectures" },
    { entity_key: "post:812176", source_slug: "other_source" },
  ], 10);
  assert.equal(hitByEntityKey.strict_recall_at_5, 1);
  assert.equal(hitByEntityKey.recall_hit, true);
  assert.equal(hitByEntityKey.first_relevant_rank, 2);
  assert.equal(hitByEntityKey.strict_mrr, 0.5);
  assert.deepEqual(hitByEntityKey.grades, [0, 2]);
  assert.equal(hitByEntityKey.pass, true);
});

test("scoreEvalV3Query computes exact graded nDCG@5, MRR, duplicate penalty, and top-5 cutoff", () => {
  const { scoreEvalV3Query } = requireGrader();

  const q = makeRecord({
    id: "graded-1",
    expected_card_ids: ["c_primary"],
    secondary_card_ids: ["c_secondary"],
    expected_post_pks: [],
  });

  // Ideal order: [c_primary (2), c_secondary (1)] -> nDCG = 1.0
  const ideal = scoreEvalV3Query(q, [
    { card_id: "c_primary" },
    { card_id: "c_secondary" },
  ]);
  assert.equal(ideal.strict_ndcg_at_5, 1);
  assert.equal(ideal.strict_mrr, 1);
  assert.equal(ideal.dup_at_5, 0);

  // Swapped order: [c_secondary (1), c_primary (2)]
  // DCG = 1/log2(2) + 3/log2(3), IDCG = 3/log2(2) + 1/log2(3)
  const expectedSwapped = (1 + 3 / Math.log2(3)) / (3 + 1 / Math.log2(3));
  const swapped = scoreEvalV3Query(q, [
    { card_id: "c_secondary" },
    { card_id: "c_primary" },
  ]);
  assert.ok(Math.abs(swapped.strict_ndcg_at_5 - expectedSwapped) < 1e-5);
  assert.equal(swapped.strict_mrr, 1);
  assert.deepEqual(swapped.grades, [1, 2]);

  // Secondary-only hit at rank 3
  const secOnly = scoreEvalV3Query(q, [
    { card_id: "x1" },
    { card_id: "x2" },
    { card_id: "c_secondary" },
  ]);
  assert.equal(secOnly.strict_recall_at_5, 1);
  assert.equal(secOnly.forbidden_leak, false);
  assert.equal(secOnly.pass, true);
  assert.ok(Math.abs(secOnly.strict_mrr - 1 / 3) < 1e-5);
  const expectedSecOnly = (1 / Math.log2(4)) / (3 + 1 / Math.log2(3));
  assert.ok(Math.abs(secOnly.strict_ndcg_at_5 - expectedSecOnly) < 1e-5);

  // Duplicate post_pk hits must compute dup_at_5 via post:<pk> and not double-count nDCG
  const postDupQ = makeRecord({ id: "post-dup", expected_card_ids: [], expected_post_pks: [812176, 812177] });
  const postDupRes = scoreEvalV3Query(postDupQ, [
    { post_pk: "812176" },
    { entity_key: "post:812176" },
  ]);
  assert.equal(postDupRes.dup_at_5, 0.5);
  const expectedOneOfTwo = 3 / (3 + 3 / Math.log2(3));
  assert.ok(Math.abs(postDupRes.strict_ndcg_at_5 - expectedOneOfTwo) < 1e-5);

  // Duplicate hit must NOT double-count DCG and must increase dup_at_5
  const dupHits = scoreEvalV3Query(q, [
    { card_id: "c_primary", canonical_key: "canon_1" },
    { card_id: "c_primary", canonical_key: "canon_1" },
    { card_id: "x1", canonical_key: "canon_2" },
    { card_id: "x2", canonical_key: "canon_2" },
  ]);
  const expectedSinglePrimary = 3 / (3 + 1 / Math.log2(3));
  assert.ok(Math.abs(dupHits.strict_ndcg_at_5 - expectedSinglePrimary) < 1e-5);
  assert.equal(dupHits.dup_at_5, 0.5);

  // Hit at rank 6 is outside top-5 and MUST be ignored
  const rank6 = scoreEvalV3Query(q, [
    { card_id: "x1" },
    { card_id: "x2" },
    { card_id: "x3" },
    { card_id: "x4" },
    { card_id: "x5" },
    { card_id: "c_primary" },
  ]);
  assert.equal(rank6.strict_recall_at_5, 0);
  assert.equal(rank6.strict_ndcg_at_5, 0);
  assert.equal(rank6.hit_count, 5);
});

test("scoreEvalV3Query enforces exact multi-hop ID matching, forbidden leak detection, and abstention", () => {
  const { scoreEvalV3Query } = requireGrader();

  // Multi-hop: only exact card_ids/post_pks in hop_groups count (no source fallback)
  const mhQ = makeRecord({
    id: "mh-strict",
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { label: "a", expected_sources: ["fixture_chan_a"], expected_card_ids: ["c_hop_a"], expected_post_pks: [] },
      { label: "b", expected_sources: ["fixture_chan_b"], expected_card_ids: [], expected_post_pks: [500] },
    ],
    min_distinct_hops: 2,
  });

  // One exact hop + one same-source distractor -> multi_hop_all_found = 0, pass = false
  const partialMh = scoreEvalV3Query(mhQ, [
    { card_id: "c_hop_a", source_slug: "fixture_chan_a" },
    { post_pk: 501, source_slug: "fixture_chan_b" },
  ]);
  assert.equal(partialMh.strict_recall_at_5, 1);
  assert.equal(partialMh.matched_hops, 1);
  assert.equal(partialMh.multi_hop_all_found, 0);
  assert.equal(partialMh.pass, false);

  // Both exact hops matched -> multi_hop_all_found = 1, pass = true
  const fullMh = scoreEvalV3Query(mhQ, [
    { card_id: "c_hop_a" },
    { entity_key: "post:500" },
  ]);
  assert.equal(fullMh.matched_hops, 2);
  assert.equal(fullMh.multi_hop_all_found, 1);
  assert.equal(fullMh.pass, true);
  assert.equal(fullMh.strict_ndcg_at_5, 1);

  // Duplicate post_pk hit in multi-hop must NOT double-count DCG
  const dupPostMh = scoreEvalV3Query(mhQ, [
    { post_pk: 500 },
    { entity_key: "post:500" },
  ]);
  assert.equal(dupPostMh.matched_hops, 1);
  assert.equal(dupPostMh.multi_hop_all_found, 0);
  const expectedHalfMh = 3 / (3 + 3 / Math.log2(3));
  assert.ok(Math.abs(dupPostMh.strict_ndcg_at_5 - expectedHalfMh) < 1e-5);

  // Forbidden superseded card leak sets grade 0, forbidden_leak = true, and fails pass
  const tempQ = makeRecord({
    id: "temp-strict",
    bucket: "temporal_and_contradiction",
    expected_card_ids: ["c_new"],
    forbidden_card_ids: ["c_old"],
  });
  const leaked = scoreEvalV3Query(tempQ, [
    { card_id: "c_old" },
    { card_id: "c_new" },
  ]);
  assert.equal(leaked.forbidden_leak, true);
  assert.equal(leaked.first_forbidden_rank, 1);
  assert.equal(leaked.grades[0], 0);
  assert.equal(leaked.grades[1], 2);
  assert.equal(leaked.strict_recall_at_5, 1);
  assert.equal(leaked.pass, false);

  const cleanTemp = scoreEvalV3Query(tempQ, [{ card_id: "c_new" }]);
  assert.equal(cleanTemp.forbidden_leak, false);
  assert.equal(cleanTemp.pass, true);

  // Abstention query
  const hnQ = makeRecord({
    id: "hn-1",
    bucket: "semantic_hard_negatives",
    sub_bucket: "in_vocab_false_premise",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [],
  });
  const abstained = scoreEvalV3Query(hnQ, []);
  assert.equal(abstained.abstained, true);
  assert.equal(abstained.forbidden_leak, false);
  assert.equal(abstained.strict_ndcg_at_5, 0);
  assert.equal(abstained.pass, true);
  assert.equal(abstained.dup_at_5, 0);

  const failedAbstain = scoreEvalV3Query(hnQ, [{ card_id: "spurious" }]);
  assert.equal(failedAbstain.abstained, false);
  assert.equal(failedAbstain.forbidden_leak, false);
  assert.equal(failedAbstain.strict_ndcg_at_5, 0);
  assert.equal(failedAbstain.pass, false);
});

// --- summarizeEvalV3Rows, compareEvalV3Runs, formatEvalV3MarkdownTable ---

test("summarizeEvalV3Rows aggregates all metrics, split abstention, percentiles, and per-bucket breakdown", () => {
  const { scoreEvalV3Query, summarizeEvalV3Rows } = requireGrader();

  // Empty input edge case
  const empty = summarizeEvalV3Rows([]);
  assert.equal(empty.total, 0);
  assert.equal(empty.strict_recall_at_5, null);
  assert.equal(empty.p50_ms, null);
  assert.equal(empty.p95_ms, null);

  const suite = makeFullEightBucketSuite();
  const rows = [
    scoreEvalV3Query(suite[0], [{ card_id: "c_vague_1" }, { card_id: "c_vague_1" }], 10), // dup_at_5 = 0.5
    scoreEvalV3Query(suite[1], [{ card_id: "wrong" }], 20),
    scoreEvalV3Query(suite[2], [{ card_id: "x" }, { card_id: "c_vid_1" }], 30),
    scoreEvalV3Query(suite[3], [{ post_pk: 1001 }], 40),
    scoreEvalV3Query(suite[4], [{ post_pk: 1002 }], 50),
    scoreEvalV3Query(suite[5], [{ card_id: "c_mh_a" }, { post_pk: 2002 }], 60),
    scoreEvalV3Query(suite[6], [{ card_id: "c_temp_old" }, { card_id: "c_temp_new" }], 70),
    scoreEvalV3Query(suite[7], [], 80), // in_vocab abstained
    scoreEvalV3Query(suite[8], [{ card_id: "spurious" }], 90), // ooc failed abstain
  ];

  const sum = summarizeEvalV3Rows(rows);
  assert.equal(sum.total, 9);
  assert.equal(sum.positive_count, 7);
  assert.equal(sum.abstain_count, 2);
  // 6 of 7 positive rows hit recall
  assert.ok(Math.abs(sum.strict_recall_at_5 - 6 / 7) < 1e-5);
  // MRR: 1 + 0 + 0.5 + 1 + 1 + 1 + 0.5 = 5 / 7
  assert.ok(Math.abs(sum.strict_mrr - 5 / 7) < 1e-5);
  // nDCG > 0.7 and < 1
  assert.ok(sum.strict_ndcg_at_5 > 0.7 && sum.strict_ndcg_at_5 < 0.9);
  assert.equal(sum.multi_hop_all_found, 1);
  assert.equal(sum.abstention_all, 0.5);
  assert.equal(sum.abstention_in_vocab_false_premise, 1);
  assert.equal(sum.abstention_out_of_corpus, 0);
  assert.ok(Math.abs(sum.forbidden_leak_rate - 1 / 7) < 1e-5);
  assert.ok(Math.abs(sum.dup_at_5 - 0.5 / 7) < 1e-5);
  // Pass: 0,2,3,4,5,7 pass -> 6 / 9
  assert.ok(Math.abs(sum.overall_pass_rate - 6 / 9) < 1e-5);
  assert.equal(sum.p50_ms, 50);
  assert.equal(sum.p95_ms, 90);
  assert.equal(Object.keys(sum.by_bucket).length, 8);
  assert.equal(sum.by_bucket.vague_owner_intent.primary_metric, "strict_recall_at_5");
  assert.equal(sum.by_bucket.vague_owner_intent.strict_recall_at_5, 1);
  assert.equal(sum.by_bucket.vague_owner_intent.strict_mrr, 1);
  assert.equal(sum.by_bucket.vague_owner_intent.strict_ndcg_at_5, 1);
  assert.equal(sum.by_bucket.vague_owner_intent.dup_at_5, 0.5);
  assert.equal(sum.by_bucket.vague_owner_intent.multi_hop_all_found, null);
  assert.equal(sum.by_bucket.multi_hop_synthesis.primary_metric, "multi_hop_all_found");
  assert.equal(sum.by_bucket.multi_hop_synthesis.multi_hop_all_found, 1);
  assert.equal(sum.by_bucket.semantic_hard_negatives.primary_metric, "abstention_all");
  assert.equal(sum.by_bucket.semantic_hard_negatives.abstention_all, 0.5);
  assert.equal(sum.by_bucket.temporal_and_contradiction.primary_metric, "pass_rate");
  assert.equal(sum.by_bucket.temporal_and_contradiction.forbidden_leak_rate, 1);
  assert.equal(sum.by_bucket.temporal_and_contradiction.pass_rate, 0);
});

test("compareEvalV3Runs produces deterministic paired stats, 8-slice gate, and Markdown table", () => {
  const { scoreEvalV3Query, compareEvalV3Runs, formatEvalV3MarkdownTable } = requireGrader();

  // Build 16 queries (2 per bucket across all 8 buckets) so permutation test has power
  const queries = [];
  const buckets = [
    "vague_owner_intent",
    "crosslang_paraphrase",
    "shad_video_lectures",
    "shad_open_code_repos",
    "yandex_handbook_theory",
    "multi_hop_synthesis",
    "temporal_and_contradiction",
    "semantic_hard_negatives",
  ];
  for (const b of buckets) {
    for (let i = 1; i <= 2; i += 1) {
      const id = `${b}-${i}`;
      if (b === "multi_hop_synthesis") {
        queries.push(makeRecord({
          id,
          bucket: b,
          expected_card_ids: [],
          expected_post_pks: [],
          hop_groups: [
            { expected_card_ids: [`${id}-a`] },
            { expected_card_ids: [`${id}-b`] },
          ],
          min_distinct_hops: 2,
        }));
      } else if (b === "semantic_hard_negatives") {
        queries.push(makeRecord({
          id,
          bucket: b,
          sub_bucket: i === 1 ? "in_vocab_false_premise" : "out_of_corpus_subtle",
          expect_abstain: true,
          expected_card_ids: [],
          expected_post_pks: [],
        }));
      } else if (b === "temporal_and_contradiction") {
        queries.push(makeRecord({
          id,
          bucket: b,
          expected_card_ids: [`${id}-new`],
          forbidden_card_ids: [`${id}-old`],
        }));
      } else {
        queries.push(makeRecord({
          id,
          bucket: b,
          expected_card_ids: [`${id}-card`],
        }));
      }
    }
  }

  // Run A: partial recall, dup hits, temporal leaks WITH recall hit (pass_rate=0 vs recall=1),
  // split abstention (in_vocab=0, ooc=1); Run B: clean improvement across all metrics
  const rowsA = queries.map((q, idx) => {
    if (q.expect_abstain) {
      return scoreEvalV3Query(q, q.sub_bucket === "in_vocab_false_premise" ? [{ card_id: "fp" }] : [], 100);
    }
    if (q.bucket === "multi_hop_synthesis") return scoreEvalV3Query(q, [{ card_id: `${q.id}-a` }], 110);
    if (q.bucket === "temporal_and_contradiction") {
      return scoreEvalV3Query(q, [{ card_id: `${q.id}-old` }, { card_id: `${q.id}-new` }], 120);
    }
    return scoreEvalV3Query(
      q,
      idx % 2 === 0 ? [{ card_id: `${q.id}-card` }, { card_id: `${q.id}-card` }] : [{ card_id: "miss" }],
      90
    );
  });
  const rowsB = queries.map((q) => {
    if (q.expect_abstain) return scoreEvalV3Query(q, [], 80);
    if (q.bucket === "multi_hop_synthesis") {
      return scoreEvalV3Query(q, [{ card_id: `${q.id}-a` }, { card_id: `${q.id}-b` }], 85);
    }
    if (q.bucket === "temporal_and_contradiction") return scoreEvalV3Query(q, [{ card_id: `${q.id}-new` }], 95);
    return scoreEvalV3Query(q, [{ card_id: `${q.id}-card` }], 75);
  });

  const cmp1 = compareEvalV3Runs(rowsA, rowsB, { maxSliceDrop: 0.05, iterations: 2000, seed: 20261210 });
  const cmp2 = compareEvalV3Runs(rowsA, rowsB, { maxSliceDrop: 0.05, iterations: 2000, seed: 20261210 });
  assert.deepEqual(cmp1, cmp2, "comparison must be deterministic for fixed seed");
  assert.equal(cmp1.n_total, 16);
  assert.equal(cmp1.slice_gate.passed, true);
  assert.equal(cmp1.slice_gate.slices.length, 8);
  assert.equal(cmp1.metrics.strict_recall_at_5.meanB, 1);
  assert.ok(cmp1.metrics.strict_recall_at_5.delta > 0.3);
  assert.equal(cmp1.metrics.strict_mrr.meanB, 1);
  assert.ok(cmp1.metrics.strict_mrr.meanA < 0.7 && cmp1.metrics.strict_mrr.meanA > 0.4);
  assert.equal(cmp1.metrics.strict_ndcg_at_5.meanB, 1);
  assert.ok(cmp1.metrics.strict_ndcg_at_5.meanA < 0.7 && cmp1.metrics.strict_ndcg_at_5.meanA > 0.4);
  assert.equal(cmp1.metrics.multi_hop_all_found.n, 2);
  assert.equal(cmp1.metrics.multi_hop_all_found.meanA, 0);
  assert.equal(cmp1.metrics.multi_hop_all_found.meanB, 1);
  assert.equal(cmp1.metrics.overall_pass_rate.meanB, 1);
  assert.ok(cmp1.metrics.overall_pass_rate.delta > 0.5);
  assert.ok(cmp1.metrics.overall_pass_rate.pValue < 0.01);
  assert.equal(cmp1.metrics.abstention_in_vocab_false_premise.n, 1);
  assert.equal(cmp1.metrics.abstention_in_vocab_false_premise.meanA, 0);
  assert.equal(cmp1.metrics.abstention_in_vocab_false_premise.meanB, 1);
  assert.equal(cmp1.metrics.abstention_out_of_corpus.n, 1);
  assert.equal(cmp1.metrics.abstention_out_of_corpus.meanA, 1);
  assert.equal(cmp1.metrics.abstention_out_of_corpus.meanB, 1);
  assert.equal(cmp1.metrics.forbidden_leak_rate.meanB, 0);
  assert.ok(cmp1.metrics.dup_at_5.meanA > 0);
  assert.equal(cmp1.metrics.dup_at_5.meanB, 0);
  assert.equal(cmp1.slice_tests.temporal_and_contradiction.primary_metric, "pass_rate");
  assert.equal(cmp1.slice_tests.temporal_and_contradiction.meanA, 0);
  assert.equal(cmp1.slice_tests.temporal_and_contradiction.meanB, 1);

  // Slice regression detection: regress one bucket by > 5pp
  const rowsBRegressed = rowsB.map((r) => (
    r.id === "vague_owner_intent-1"
      ? scoreEvalV3Query(queries[0], [{ card_id: "wrong" }], 75)
      : r
  ));
  // Make rowsA hit both vague queries so dropping one is -50pp
  const rowsAHighVague = rowsA.map((r, i) => (
    r.bucket === "vague_owner_intent"
      ? scoreEvalV3Query(queries[i], [{ card_id: `${queries[i].id}-card` }], 90)
      : r
  ));
  const cmpFail = compareEvalV3Runs(rowsAHighVague, rowsBRegressed, { maxSliceDrop: 0.05, iterations: 1000, seed: 20261210 });
  assert.equal(cmpFail.slice_gate.passed, false);
  assert.equal(cmpFail.slice_gate.violations.length, 1);
  assert.equal(cmpFail.slice_gate.violations[0].bucket, "vague_owner_intent");

  // Mismatched IDs must fail closed
  assert.throws(() => compareEvalV3Runs(rowsA, rowsB.slice(1)), /EVAL_V3_COMPARE:id_set_mismatch/);
  assert.throws(() => compareEvalV3Runs(rowsA, [rowsB[0], rowsB[0]]), /EVAL_V3_COMPARE:duplicate_id/);

  // Markdown formatting contains metrics, 8 buckets, latency, exact formatted numbers, and gate status
  const md = formatEvalV3MarkdownTable(cmp1, { labelA: "E3", labelB: "E5" });
  assert.ok(md.includes("strict_recall_at_5"));
  assert.ok(md.includes("strict_ndcg_at_5"));
  assert.ok(md.includes("abstention_in_vocab_false_premise"));
  assert.ok(md.includes("abstention_out_of_corpus"));
  assert.ok(md.includes("forbidden_leak_rate"));
  assert.ok(md.includes("vague_owner_intent"));
  assert.ok(md.includes("semantic_hard_negatives"));
  assert.ok(md.includes("100.0%"));
  assert.ok(md.includes("+0.0pp"));
  assert.ok(md.includes("90.00ms"));
  assert.ok(md.includes("PASS"));
  assert.ok(md.includes("E3") && md.includes("E5"));
  assert.ok(!md.includes("NaN"));
});

test("edge cases: schema validation boundaries, null/empty inputs, and non-mutation", () => {
  const { detectSyntheticFakeTokens, validateEvalV3Record, validateEvalV3Suite } = requireSchema();

  // Every fantasy qualifier standalone + lowercase versioned identifier
  for (const word of ["photonic", "quantum-gpu", "holographic", "supernova", "nebula-fpga", "zeroclock", "zorblax", "qwen-72b-v9"]) {
    const res = detectSyntheticFakeTokens(`evaluating ${word} throughput`);
    assert.equal(res.flagged, true, `expected ${word} to be flagged`);
    assert.deepEqual(res.tokens, [word]);
  }
  // Malformed empty hyphen segments and single-hyphen names are not flagged
  assert.equal(detectSyntheticFakeTokens("FlashAttention-2 GPT-4o foo--bar").flagged, false);

  // Record array/object/hop edge cases
  const badArrays = validateEvalV3Record(makeRecord({
    expected_card_ids: "nope",
    expected_post_pks: "nope",
    hop_groups: "nope",
    min_distinct_hops: "2",
  }));
  assert.equal(badArrays.ok, false);
  assert.ok(badArrays.errors.includes("EVAL_V3:expected_card_ids:expected_array"));
  assert.ok(badArrays.errors.includes("EVAL_V3:expected_post_pks:expected_array"));
  assert.ok(badArrays.errors.includes("EVAL_V3:hop_groups:expected_array"));
  assert.ok(badArrays.errors.includes("EVAL_V3:min_distinct_hops:invalid"));

  const dupPkAndBadHop = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [10, 10],
    hop_groups: [null, { expected_card_ids: [""], expected_post_pks: [-1] }],
  }));
  assert.equal(dupPkAndBadHop.ok, false);
  assert.ok(dupPkAndBadHop.errors.includes("EVAL_V3:expected_post_pks:duplicate_values"));
  assert.ok(dupPkAndBadHop.errors.includes("EVAL_V3:hop_groups[0]:expected_object"));
  assert.ok(dupPkAndBadHop.errors.includes("EVAL_V3:hop_groups[1].expected_card_ids[0]:invalid_string"));
  assert.ok(dupPkAndBadHop.errors.includes("EVAL_V3:hop_groups[1].expected_post_pks[0]:invalid_positive_integer"));

  const singleHop = validateEvalV3Record(makeRecord({
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [{ expected_card_ids: ["c1"] }],
  }));
  assert.equal(singleHop.ok, false);
  assert.ok(singleHop.errors.includes("EVAL_V3:hop_groups:min_two_required"));
  assert.ok(singleHop.errors.includes("EVAL_V3:missing_exact_targets"));

  // Secondary card on abstain record fails
  const abstainWithSec = validateEvalV3Record(makeRecord({
    bucket: "semantic_hard_negatives",
    sub_bucket: "out_of_corpus_subtle",
    expect_abstain: true,
    expected_card_ids: [],
    expected_post_pks: [],
    secondary_card_ids: ["c_sec"],
  }));
  assert.equal(abstainWithSec.ok, false);
  assert.ok(abstainWithSec.errors.includes("EVAL_V3:abstain_must_have_empty_targets"));

  // Suite with null entry + boundary lexical/in-vocab checks + non-paraphrase exemption
  const mixedSuite = [
    null,
    makeRecord({
      id: "vid-exact-overlap",
      bucket: "shad_video_lectures",
      query: "exact identical tokens copied verbatim from lecture transcript",
      expected_card_ids: ["c_vid_exact"],
    }),
    makeRecord({
      id: "vague-null-text",
      bucket: "vague_owner_intent",
      query: "unique query with missing target text",
      expected_card_ids: ["c_vague_null"],
    }),
    makeRecord({
      id: "hn-exact-boundary",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "alpha beta gamma delta epsilon", // 3 of 5 = 0.60 exactly -> PASS
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
    makeRecord({
      id: "hn-stopwords-only",
      bucket: "semantic_hard_negatives",
      sub_bucket: "in_vocab_false_premise",
      query: "the and for with", // 0 content tokens -> ratio 0 -> FAIL
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
    makeRecord({
      id: "hn-ooc-exempt",
      bucket: "semantic_hard_negatives",
      sub_bucket: "out_of_corpus_subtle",
      query: "unrelated historical treaty terms",
      expect_abstain: true,
      expected_card_ids: [],
      expected_post_pks: [],
    }),
  ];
  const vocab3 = new Set(["alpha", "beta", "gamma"]);
  const suiteRes = validateEvalV3Suite(mixedSuite, {
    targetTextLookup: (rec) => (rec.id === "vid-exact-overlap" ? rec.query : null),
    ftsVocabLookup: (tok) => vocab3.has(tok),
    minInVocabRatio: 0.60,
  });
  assert.equal(suiteRes.ok, false);
  assert.ok(suiteRes.errors.some((e) => e.startsWith("index_0:EVAL_V3:record:expected_object")));
  assert.ok(!suiteRes.errors.some((e) => e.includes("vid-exact-overlap")));
  assert.ok(!suiteRes.errors.some((e) => e.includes("vague-null-text")));
  assert.ok(!suiteRes.errors.some((e) => e.includes("hn-exact-boundary")));
  assert.ok(suiteRes.errors.some((e) => e.startsWith("EVAL_V3:low_in_vocab_ratio:hn-stopwords-only:")));
  assert.ok(!suiteRes.errors.some((e) => e.includes("hn-ooc-exempt")));

  // Repeated invocation determinism & opts=null safety
  const rec = makeRecord({ id: "pure-rec", expected_card_ids: ["c_pure"] });
  const snap = JSON.stringify(rec);
  assert.deepEqual(validateEvalV3Suite([rec], null), validateEvalV3Suite([rec]));
  assert.equal(JSON.stringify(rec), snap);
});

test("edge cases: grader null/canonical/multi-hop/boundary/ordering/markdown handling", () => {
  const { scoreEvalV3Query, summarizeEvalV3Rows, compareEvalV3Runs, formatEvalV3MarkdownTable } = requireGrader();

  // Null/undefined hits & invalid/negative latency
  const q = makeRecord({ id: "edge-1", expected_card_ids: ["c1", "c2", "c3", "c4", "c5", "c6"], secondary_card_ids: ["c1"] });
  const emptyHit = scoreEvalV3Query(q, null, -15);
  assert.equal(emptyHit.abstained, true);
  assert.equal(emptyHit.latency_ms, 0);
  assert.equal(emptyHit.strict_ndcg_at_5, 0);

  // Ideal grades capped at 5: returning 5 of 6 primary cards yields nDCG = 1.0
  const fiveOfSix = scoreEvalV3Query(q, [
    { card_id: "c1" },
    { card_id: "c2" },
    { card_id: "c3" },
    { card_id: "c4" },
    { card_id: "c5" },
  ], NaN);
  assert.equal(fiveOfSix.strict_ndcg_at_5, 1);
  assert.equal(fiveOfSix.latency_ms, 0);

  // Forbidden card with matching post_pk MUST still get grade 0 and forbidden_leak = true
  const forbVsPk = makeRecord({
    id: "forb-pk",
    bucket: "temporal_and_contradiction",
    expected_card_ids: [],
    expected_post_pks: [555],
    forbidden_card_ids: ["c_superseded"],
  });
  const forbRes = scoreEvalV3Query(forbVsPk, [{ card_id: "c_superseded", post_pk: 555 }]);
  assert.equal(forbRes.forbidden_leak, true);
  assert.equal(forbRes.grades[0], 0);
  assert.equal(forbRes.strict_recall_at_5, 0);
  assert.equal(forbRes.pass, false);

  // Canonical key variants (canonical_card_id, canonical_id, entity_key, empty object)
  const canonDup = scoreEvalV3Query(makeRecord({ expected_card_ids: ["c1"] }), [
    { card_id: "c1", canonical_card_id: "canon_a" },
    { card_id: "c2", canonical_card_id: "canon_a" },
    { entity_key: "post:10", canonical_id: "cid_1" },
    { entity_key: "post:11", canonical_id: "cid_1" },
    {},
  ]);
  assert.equal(canonDup.dup_at_5, 0.4);

  // Malformed entity_key / post_pk should not match (even if expected_post_pks has invalid entries);
  // whitespace card_id falls back to entity_key
  const badKeys = scoreEvalV3Query(makeRecord({ expected_card_ids: ["c1"], expected_post_pks: [0, 1.5, -5, 1] }), [
    { entity_key: "card:" },
    { entity_key: "card:   " },
    { post_pk: true },
    { post_pk: 0 },
    { post_pk: 1.5 },
  ]);
  assert.equal(badKeys.strict_recall_at_5, 0);
  const nonStringPk = scoreEvalV3Query(makeRecord({ expected_card_ids: [], expected_post_pks: [1] }), [
    { post_pk: ["1"] },
    { entity_key: "post:-5" },
  ]);
  assert.equal(nonStringPk.strict_recall_at_5, 0);

  const wsFallback = scoreEvalV3Query(makeRecord({ expected_card_ids: ["c1"] }), [
    { card_id: "   ", entity_key: "card:c1" },
  ]);
  assert.equal(wsFallback.strict_recall_at_5, 1);

  // Non-multi-hop ignores hop_groups; multi-hop without hop_groups stays safe and returns 0
  const nonMhWithHops = scoreEvalV3Query(
    makeRecord({ bucket: "vague_owner_intent", expected_card_ids: ["c1"], hop_groups: [{ expected_card_ids: ["h_only"] }] }),
    [{ card_id: "h_only" }]
  );
  assert.equal(nonMhWithHops.strict_recall_at_5, 0);
  const mhNoHops = scoreEvalV3Query(
    makeRecord({ bucket: "multi_hop_synthesis", expected_card_ids: [], expected_post_pks: [], min_distinct_hops: 1 }),
    [{ card_id: "any" }]
  );
  assert.equal(mhNoHops.multi_hop_all_found, 0);
  assert.equal(mhNoHops.pass, false);

  // Multi-hop: 2 hits in SAME hop group only count as 1 matched hop; min_distinct_hops=3
  const mh3 = makeRecord({
    id: "mh-3",
    bucket: "multi_hop_synthesis",
    expected_card_ids: [],
    expected_post_pks: [],
    hop_groups: [
      { expected_card_ids: ["a1", "a2"] },
      { expected_card_ids: ["b1"] },
      { expected_post_pks: [300] },
    ],
    min_distinct_hops: 3,
  });
  const sameHop = scoreEvalV3Query(mh3, [{ card_id: "a1" }, { card_id: "a2" }, { card_id: "b1" }]);
  assert.equal(sameHop.matched_hops, 2);
  assert.equal(sameHop.multi_hop_all_found, 0);
  assert.equal(sameHop.pass, false);

  const allThree = scoreEvalV3Query(mh3, [{ card_id: "a1" }, { card_id: "b1" }, { post_pk: 300 }]);
  assert.equal(allThree.matched_hops, 3);
  assert.equal(allThree.multi_hop_all_found, 1);
  assert.equal(allThree.pass, true);

  // summarizeEvalV3Rows handles null input, sparse rows with undefined metrics, and custom bucket names
  assert.equal(summarizeEvalV3Rows(null).total, 0);
  const sparseSum = summarizeEvalV3Rows([{ id: "sp1", bucket: "vague_owner_intent", expect_abstain: false }]);
  assert.equal(sparseSum.strict_recall_at_5, 0);
  assert.equal(sparseSum.strict_mrr, 0);
  const customSum = summarizeEvalV3Rows([
    scoreEvalV3Query(makeRecord({ id: "cu1", bucket: "custom_z", expected_card_ids: ["cz"] }), [{ card_id: "cz" }], 5),
    scoreEvalV3Query(makeRecord({ id: "cu2", bucket: "custom_a", expected_card_ids: ["ca"] }), [{ card_id: "ca" }], 15),
  ]);
  assert.deepEqual(Object.keys(customSum.by_bucket), ["custom_a", "custom_z"]);

  // compareEvalV3Runs: empty runs, reordered rowsB, invalid inputs, exact 5pp boundary
  const emptyCmp = compareEvalV3Runs([], [], { iterations: 100, seed: 1 });
  assert.equal(emptyCmp.n_total, 0);
  assert.equal(emptyCmp.slice_gate.passed, true);

  assert.throws(() => compareEvalV3Runs("bad", []), /EVAL_V3_COMPARE:expected_array:A/);
  assert.throws(() => compareEvalV3Runs([], "bad"), /EVAL_V3_COMPARE:expected_array:B/);
  assert.throws(() => compareEvalV3Runs([{}], [{}]), /EVAL_V3_COMPARE:missing_id:A/);
  assert.throws(
    () => compareEvalV3Runs([{ id: "a" }, { id: "b" }], [{ id: "a" }, { id: "c" }]),
    /EVAL_V3_COMPARE:id_set_mismatch:2:2/
  );

  // Exact -0.05 boundary (20/20 -> 19/20) MUST FAIL at maxSliceDrop=0.05 (<= -maxSliceDrop),
  // including when all other 7 buckets are unchanged; -0.04 (25/25 -> 24/25) MUST PASS; -0.10 MUST FAIL
  const qs20 = Array.from({ length: 20 }, (_, i) => makeRecord({ id: `b-${i}`, expected_card_ids: [`cb-${i}`] }));
  const runFull = qs20.map((item) => scoreEvalV3Query(item, [{ card_id: item.expected_card_ids[0] }], 10));
  const runDrop5 = qs20.map((item, i) => scoreEvalV3Query(item, [i === 0 ? { card_id: "miss" } : { card_id: item.expected_card_ids[0] }], 10));
  const runDrop5Reversed = [...runDrop5].reverse();
  const cmpExactBoundary = compareEvalV3Runs(runFull, runDrop5, { maxSliceDrop: 0.05, iterations: 500, seed: 20261210 });
  const cmpExactReversed = compareEvalV3Runs(runFull, runDrop5Reversed, { maxSliceDrop: 0.05, iterations: 500, seed: 20261210 });
  assert.equal(cmpExactBoundary.slice_gate.passed, false);
  assert.equal(cmpExactBoundary.slice_gate.status, "FAIL");
  assert.equal(cmpExactBoundary.slice_gate.maxDrop, 0.05);
  assert.equal(cmpExactBoundary.slice_gate.violations.length, 1);
  assert.deepEqual(cmpExactBoundary.slice_gate.violations[0], {
    bucket: "vague_owner_intent",
    metric: "strict_recall_at_5",
    valueA: 1,
    valueB: 0.95,
    delta: -0.05,
    max_allowed_drop: -0.05,
  });
  assert.equal(cmpExactBoundary.slice_gate.slices[0].status, "FAIL");
  assert.deepEqual(cmpExactBoundary.metrics, cmpExactReversed.metrics);

  // Full 8-bucket suite: 7 unchanged buckets + 1 bucket at exact -0.05 drop -> FAIL with 1 violation
  const other7Queries = makeFullEightBucketSuite().filter((r) => r.bucket !== "vague_owner_intent");
  const other7Rows = other7Queries.map((item) => {
    if (item.expect_abstain) return scoreEvalV3Query(item, [], 10);
    if (item.bucket === "multi_hop_synthesis") {
      return scoreEvalV3Query(item, [{ card_id: "c_mh_a" }, { post_pk: 2002 }], 10);
    }
    const hit = item.expected_card_ids.length > 0
      ? { card_id: item.expected_card_ids[0] }
      : { post_pk: item.expected_post_pks[0] };
    return scoreEvalV3Query(item, [hit], 10);
  });
  const cmp8ExactBoundary = compareEvalV3Runs(
    [...runFull, ...other7Rows],
    [...runDrop5, ...other7Rows],
    { maxSliceDrop: 0.05, iterations: 500, seed: 20261210 }
  );
  assert.equal(cmp8ExactBoundary.slice_gate.passed, false);
  assert.equal(cmp8ExactBoundary.slice_gate.status, "FAIL");
  assert.equal(cmp8ExactBoundary.slice_gate.slices.length, 8);
  assert.equal(cmp8ExactBoundary.slice_gate.violations.length, 1);
  assert.equal(cmp8ExactBoundary.slice_gate.violations[0].bucket, "vague_owner_intent");
  assert.equal(cmp8ExactBoundary.slice_gate.slices.filter((s) => s.status === "PASS").length, 7);

  // Drop smaller than maxSliceDrop: 25/25 -> 24/25 is -0.04 (> -0.05) -> PASS
  const qs25 = Array.from({ length: 25 }, (_, i) => makeRecord({ id: `p-${i}`, expected_card_ids: [`cp-${i}`] }));
  const run25Full = qs25.map((item) => scoreEvalV3Query(item, [{ card_id: item.expected_card_ids[0] }], 10));
  const run25Drop4 = qs25.map((item, i) => scoreEvalV3Query(item, [i === 0 ? { card_id: "miss" } : { card_id: item.expected_card_ids[0] }], 10));
  const cmpPassUnderDrop = compareEvalV3Runs(run25Full, run25Drop4, { maxSliceDrop: 0.05, iterations: 500, seed: 20261210 });
  assert.equal(cmpPassUnderDrop.slice_gate.passed, true);
  assert.equal(cmpPassUnderDrop.slice_gate.status, "PASS");
  assert.equal(cmpPassUnderDrop.slice_gate.violations.length, 0);
  assert.equal(cmpPassUnderDrop.slice_gate.slices[0].delta, -0.04);
  assert.equal(cmpPassUnderDrop.slice_gate.slices[0].status, "PASS");

  const runDrop10 = qs20.map((item, i) => scoreEvalV3Query(item, [i < 2 ? { card_id: "miss" } : { card_id: item.expected_card_ids[0] }], 10));
  const cmpFailBoundary = compareEvalV3Runs(runFull, runDrop10, { maxSliceDrop: 0.05, iterations: 500, seed: 20261210 });
  assert.equal(cmpFailBoundary.slice_gate.passed, false);
  assert.equal(cmpFailBoundary.slice_gate.violations[0].delta, -0.1);

  // Markdown formatter on empty report, partial-null CI, p = 0.001 boundary, and FAIL report with p < 0.001
  const emptyMd = formatEvalV3MarkdownTable({});
  assert.ok(emptyMd.includes("n/a"));
  assert.ok(!emptyMd.includes("NaN"));
  const failMd = formatEvalV3MarkdownTable({
    metrics: {
      strict_recall_at_5: { n: 20, meanA: 1, meanB: 0.5, delta: -0.5, ci95: [-0.7, -0.3], pValue: 0.0001, significant05: true },
      strict_mrr: { n: 20, meanA: 0.5, meanB: 0.5, delta: 0, ci95: [null, 0.1], pValue: 0.001, significant05: true },
      strict_ndcg_at_5: { n: 20, meanA: NaN, meanB: undefined, delta: null, ci95: [0.1, null], pValue: NaN, significant05: false },
    },
    slice_gate: {
      status: "FAIL",
      maxDrop: 0.05,
      violations: [{ bucket: "vague_owner_intent" }],
      slices: [{ bucket: "vague_owner_intent", n: 20, primary_metric: "strict_recall_at_5", valueA: 1, valueB: 0.5, delta: -0.5, status: "FAIL" }],
    },
    slice_tests: { vague_owner_intent: { ci95: [-0.7, -0.3], pValue: 0.0001 } },
    latency_ms: { p50_A: 10, p95_A: 20, p50_B: 12, p95_B: 25 },
  });
  assert.ok(failMd.includes("`<0.001`"));
  assert.ok(failMd.includes("`0.0010`"));
  assert.ok(failMd.includes("[-70.0pp, -30.0pp]"));
  assert.ok(!failMd.includes("[n/a"));
  assert.ok(!failMd.includes("n/a]"));
  assert.ok(failMd.includes("+0.0pp"));
  assert.ok(failMd.includes("10.00ms"));
  assert.ok(failMd.includes("**FAIL**"));
  assert.ok(failMd.includes("YES"));
});

