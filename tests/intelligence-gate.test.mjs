import test from "node:test";
import assert from "node:assert/strict";
import { validateInsightCard } from "../src/intelligence/extractor.mjs";
import { GEMINI_MODELS } from "../src/intelligence/gemini4.mjs";

test("legacy model settings expose only the routes the tools actually use", () => {
  assert.equal(GEMINI_MODELS.extract, "gemini-4-hydrogen");
  assert.deepEqual(Object.keys(GEMINI_MODELS).sort(), ["deep", "embed", "extract", "synthesize"]);
  assert.equal(GEMINI_MODELS.synthesize, "gemini-4-neon");
  assert.equal(GEMINI_MODELS.deep, "gemini-4-carbon");
  assert.equal(GEMINI_MODELS.embed, "gemini-embedding-2");
});

test("Mechanical Anti-Slop Gate rejects hallucinated quotes and generic filler, accepts verbatim mechanism", () => {
  const corpus = [
    "In GRPO training with verl, disabling KL penalty and using clip-higher eps_high=0.28 prevented entropy collapse on math verifiers.",
    "Comment: Note that without length-normalized loss, long CoT traces still drift on 7B models.",
  ];

  const valid = validateInsightCard(
    {
      insight_type: "trick",
      title: "Clip-Higher eps_high=0.28 prevents GRPO entropy collapse",
      verbatim_quote: "disabling KL penalty and using clip-higher eps_high=0.28 prevented entropy collapse",
      concrete_mechanism: "Set clip-higher eps_high=0.28 and remove KL penalty in verl GRPO runs, pairing with length-normalized loss on 7B models to prevent CoT length drift.",
    },
    corpus
  );
  assert.equal(valid.ok, true);

  const hallucinated = validateInsightCard(
    {
      insight_type: "trick",
      title: "Fake quote test",
      verbatim_quote: "This sentence never existed in the post or comments at all",
      concrete_mechanism: "Detailed technical mechanism exceeding forty characters for testing quote rejection.",
    },
    corpus
  );
  assert.equal(hallucinated.ok, false);
  assert.ok(hallucinated.errors.includes("quote_not_verbatim_substring"));

  const slop = validateInsightCard(
    {
      insight_type: "workflow",
      title: "Generic summary slop",
      verbatim_quote: "disabling KL penalty and using clip-higher eps_high=0.28",
      concrete_mechanism: "The author discusses the importance of training stability in modern RL systems.",
    },
    corpus
  );
  assert.equal(slop.ok, false);
  assert.ok(slop.errors.includes("generic_slop_phrase"));
});
