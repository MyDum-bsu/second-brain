#!/usr/bin/env node
// Compatibility data for v1, v2 and v2.1 parser and tournament tests.
// The session intent bucket uses a public label. Every question is synthetic.
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const topics = [
  "Harbor", "Aurora", "Flint", "Delta", "Northstar", "Cobalt", "Orchid", "Keel", "Cedar", "Atlas",
  "Prairie", "Grove", "Mesa", "Timber", "Island", "Flume", "Beacon", "Mosaic", "Frost", "Coral",
];

const prompts = {
  session_intent: "What prompted the retry policy for",
  real_owner_logs: "Which deployment did the team approve for",
  semantic_paraphrase: "What prevents an idle reader from blocking",
  semantic_paraphrase_crosslang: "Where is the equivalent of a bounded buffer in",
  shad_video_timecodes: "When does the lecture introduce the convergence proof for",
  shad_open_repos: "Which repository defines the preconditioner for",
  yandex_handbooks: "Which chapter states the smoothness assumption for",
  temporal_knowledge_updates: "Which cache policy replaced the original recommendation for",
  multi_hop_synthesis: "How does the paper inform the implementation in",
  contradiction_recall: "Which sources disagree about the accepted precision for",
  out_of_corpus: "What is the unrecorded rainfall estimate for",
  out_of_corpus_and_hard_negatives: "Which unpublished theorem guarantees perfect recall in",
};
const v1 = ["session_intent", "semantic_paraphrase", "contradiction_recall", "out_of_corpus"];
const v2 = ["real_owner_logs", "semantic_paraphrase_crosslang", "shad_video_timecodes", "shad_open_repos",
  "yandex_handbooks", "contradiction_recall", "out_of_corpus_and_hard_negatives"];
const buckets = [...v2.slice(0, 5), "temporal_knowledge_updates", "multi_hop_synthesis", ...v2.slice(5)];

function generate(version, keys, counts, split) {
  return keys.flatMap((bucket, k) => Array.from({ length: counts[k] }, (_, index) => {
    const offset = (split === "heldout" ? 12 : 0) + index;
    const id = `demo-${version}-${k + 1}-${offset + 1}`;
    const tag = topics[offset].toLowerCase();
    const source = "fixture_" + tag;
    const expect_abstain = bucket.startsWith("out_of_corpus");
    const require_contested = bucket === "contradiction_recall";
    const multi = bucket === "multi_hop_synthesis";
    const expected_sources = expect_abstain ? [] : multi ? [source, source + "_code"] : [source];
    const pk = 100 * (k + 1) + offset + 1;
    const card = id + "-active";
    const row = { id, bucket, query: prompts[bucket] + " " + topics[offset] + "?",
      expected_sources, expected_card_ids: expect_abstain || multi ? [] : require_contested ? [card, id + "-other"] : [card],
      require_contested, expect_abstain, notes: "Synthetic compatibility example." };
    if (!split) row.expected_msg_refs = expect_abstain ? [] : [source + "/" + pk];
    if (version !== "v1") row.domain = bucket.startsWith("shad") ? "shad" : "engineering";
    if (version === "v2" && expect_abstain) row.ooc_difficulty = index < 5 ? "easy" : "hard";
    if (split) {
      row.split = split;
      row.expected_post_pks = expect_abstain || multi ? [] : [pk];
      if (bucket === "temporal_knowledge_updates") row.forbidden_card_ids = [id + "-old"];
      if (multi) {
        row.min_distinct_hops = 2;
        row.hop_groups = expected_sources.map((s, i) => ({
          expected_sources: [s], expected_card_ids: [id + "-hop" + i], expected_post_pks: [pk + 1000 * i],
        }));
      }
      if (expect_abstain) row.sub_bucket = index % 2 ? "in_vocab_false_premise" : "out_of_corpus";
    }
    return row;
  }));
}

export function publicFixtures() {
  return {
    "golden-queries.jsonl": generate("v1", v1, [7, 9, 7, 5]),
    "golden-queries-v2.jsonl": generate("v2", v2, [12, 12, 14, 12, 10, 8, 12]),
    "golden-v2-dev.jsonl": generate("v21", buckets, buckets.map(() => 12), "dev"),
    "golden-v2-heldout.jsonl": generate("v21", buckets, buckets.map(() => 8), "heldout"),
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  for (const [name, rows] of Object.entries(publicFixtures())) {
    writeFileSync(join(import.meta.dirname, name), rows.map(row => JSON.stringify(row) + "\n").join(""));
  }
}
