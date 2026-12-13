# Eval Suite v4

**Keep `mode=fast` as the Codex default.** With offline MCP over stdio, fast passed 39/80 (48.8%) and deep passed 36/80 (45.0%). Both retrieved complete evidence on 0/10 multi-hop questions. Fast had higher recall and about half the warm p95 latency. The 58/80 result below used frozen learned query vectors. The public synthetic and private splits both informed development and cannot establish blind performance.

Measured on December 12, 2026 with Node 22.23.5 on a shared AMD EPYC 7B12 VM. The process detected six effective CPUs. A run compares the repository's v3 hybrid implementation with v4 fast and deep, using the same questions and vector inputs. Time is wall-clock milliseconds per request. API USD is the incremental charge for that evaluation. CPU time, historical embedding charges and storage are excluded.

## Offline MCP deployment check

We replayed the private questions against a separately migrated copy of the snapshot using the default `local-subword-192-v1` vectors with no provider. The process used one named project plus shared evidence. The project name is withheld from the published receipt. This run and the learned-vector comparison below share the same split hash, timestamps, top five and grader. [Aggregate receipt](mcp-offline.json) records the process timings and grades. There were no API charges.

| Agent call | Pass | R@5 | MRR@5 | All hops | Abstain | Tool errors | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stdio fast | 39/80 | 31/70 | 0.395 | 0/10 | 10/10 | 0 | 229.72 | 802.01 |
| stdio deep | 36/80 | 29/70 | 0.373 | 0/10 | 10/10 | 0 | 485.93 | 1575.95 |

One persistent `sb-mcp --project PROJECT --preload` process served `sb_ask` over stdio. After initialization, discovery of seven read tools and one neutral request per mode, the client submitted each of the 80 questions twice in both modes. It alternated the first mode across questions and rounds. The 160 timings per mode include JSON encoding, transport, retrieval, decoding and envelope checks. Scoring ran outside the timer. The client compared response digests across rounds. A tool error counts as a miss. Both offline modes missed complete evidence on all ten multi-hop questions. The [standalone replay](../docs/EXPERIMENTS_AND_EVALS.md#measuring-the-default-agent-path) independently reproduced every quality metric and error count on a fresh copy. The table retains the original timings.

In the first offline run on this snapshot, fast passed 43/80 and deep passed 39/80. Deep answered one of the ten negative questions. This prompted a separate development check and new synthetic tests with partial, unrelated evidence. A stricter trial blocked every partial fallback without a typed connection. It passed 38/80 fast and 35/80 deep and abstained on all negatives, but it also blocked independent questions. Development cases and a synthetic two-question example led to a separate check for explicit question boundaries. Bare conjunctions still require complete coverage or a visible path. These repeated measurements are exploratory.

In a separate cold-start trial the client requested eviction of the private copy's file cache before launch. Process start through initialization took 26253.75 ms. Discovery took 57.82 ms, the first unrelated question took 1026.60 ms and correctly returned no evidence, and the stats call took 1209.53 ms. These are single observations under shared load. Preloading moves the index cost to initialization. Keep the server alive for repeated requests.

## [SYNTHETIC PUBLIC FIXTURE]

107 fictional observations, 8 development questions and 66 public regression questions. Of the 66, 48 require evidence and 18 require abstention. [JSON receipt](synthetic.json) includes per-case predictions and file digests.

| Engine | Pass | R@5 | MRR@5 | p50 ms | p95 ms | First ms | API USD | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v3 | 38/66 | 47/48 | 0.892 | 14.03 | 42.95 | 30.08 | 0 | Reference |
| v4 fast | 57/66 | 47/48 | 0.979 | 5.71 | 34.19 | 25.01 | 0 | Pass |
| v4 deep | 65/66 | 47/48 | 0.979 | 9.53 | 56.03 | 8.15 | 0 | Pass |

| Strict slice | v3 | v4 fast | v4 deep |
|---|---:|---:|---:|
| Retrieval and answer span | 19/20 | 19/20 | 19/20 |
| Temporal update | 0/14 | 14/14 | 14/14 |
| Explicit two-clause conjunction | 0/8 | 0/8 | 8/8 |
| Exact conflict cluster | 3/6 | 6/6 | 6/6 |
| In-vocabulary false premise | 8/10 | 10/10 | 10/10 |
| Outside corpus | 8/8 | 8/8 | 8/8 |

All eight conjunctions use `<name> <topic> and <name> adoption` with explicitly linked evidence. Deep can split this wording on `and`. Credit requires both cited spans. The JSON key `multi_hop` refers to this single template in the public fixture. The temporal slice contains six “Which …?” questions, six “Current …” queries and two “after correction” questions.

All engines missed a low-overlap paraphrase in `test-16`. Local signed subword vectors preserve spelling, with limited paraphrase coverage. The public set was used for regression checks. An earlier run before plural normalization scored 56/66 fast and 64/66 deep. Byte pins prevent silent fixture changes. Public results are repeatable functionality tests, with no claim of a blind study.

`npm run bench:synthetic` took 5.02 seconds including npm, startup and report output. In-process evaluation took 3.59 seconds. The runner rotates engine order on every question. Each arm issued one neutral probe before scoring. The deep probe reused the fast index. Warm times exclude these probes. JSON and Markdown are written to `.benchmarks/synthetic`. In this run the Pareto frontier for pass rate, p95 and API cost included v4 fast, v4 deep. Timing and frontier membership depend on host load.

**Scoring.** R@5 counts an answerable question with any correct item in the top five. MRR@5 uses the first such rank. Passing also requires every expected item in the top five and in citations, all required spans in both the answer and citations from the expected sources, and no disclosure of forbidden evidence. Relationship prose alone cannot earn credit. Temporal cases require the expected version first. Conflict cases require exactly one complete, correct component. Negatives require no answer, hits, citations or conflict. Consequently R@5 can be high even when a clause lacks evidence. The v3 reference exposed a forbidden item on 13 of 48 positives. Both v4 arms exposed none. The v3 projection receives one indexed document per observation, identical offline vectors and the final stored truth label and conflict links. Its search lacks independent valid and knowledge times.

## [REAL VAULT READ-ONLY]

A stable main-file and WAL copy was taken at `2026-12-12T13:37:26.219Z`. The source was read as files. SQLite opened the private snapshot read-only with query-only mode. The replay checked usage counters and SQLite change counts before and after. The original snapshot files kept their sizes, inodes and modification times. [Aggregate JSON](real-vault.json) contains no private questions or individual answers.

| Material | Legacy | Projected | Excluded |
|---|---:|---:|---:|
| Posts | 180,089 | 165,755 | 14,334 |
| Comments | 10,975 | 10,326 | 649 |
| Cards | 4,804 | 4,694 | 110 |

The projection retained 180,775 observations and 101,671 learned vectors. Exclusions include non-public, untraceable, archived, empty and boilerplate records. The importer omitted 3 unsafe or unresolved links and 93 failed vector validations. One historical correction used joint observation time. FTS5 verified the compacted postings against the stored text. The independent cutover rehearsal produced the same counts and verified the same FTS segment count.

The v3 reader used its own public-only filters. Both engines use the same exact vector scan kernel. The v4 data projection and retrieval rules change together in this comparison. All 80 development questions were checked for overlap with the 80 held-out questions, including secondary, forbidden and hop evidence IDs. The split has 70 positives and 10 negatives. The runner used a single frozen 768-dimensional vector per question, with lexical subqueries in deep mode. No subquery vectors were generated. The first unit-vector request per arm is measured separately. It includes loading the index with the OS file cache potentially warm from migration. Three rounds with rotating arm order verified identical responses and grades. Warm percentiles pool 240 observations per engine. Label parsing, migration, provider calls, cache reads and transport are outside the timed section.

| Engine | Pass | R@5 | MRR@5 | nDCG@5 | p50 ms | p95 ms | First ms | API USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 52/80 | 50/70 | 0.619 | 0.599 | 692.18 | 2534.58 | 11767.67 | 0 |
| v4 fast | 58/80 | 52/70 | 0.651 | 0.641 | 169.21 | 593.71 | 4056.52 | 0 |
| v4 deep | 58/80 | 52/70 | 0.651 | 0.641 | 268.11 | 825.71 | 108.86 | 0 |

Deep reused the fast index. Its first measurement is already warm. Fast met the warm targets of p50 below 250 ms and p95 below 1,500 ms. Deep p95 was below 4 seconds. Fresh CLI processes pay startup and index loading again. A persistent MCP process can load the index at startup with `--preload`. The measured Pareto frontier contained v4 fast. Online embedding or reranking changes the cost and latency.

| v3 grader slice | n | v3 | v4 fast | v4 deep |
|---|---:|---:|---:|---:|
| Vague intent | 10 | 2 | 2 | 2 |
| Cross-language paraphrase | 10 | 4 | 4 | 4 |
| Video | 10 | 10 | 10 | 10 |
| Code repository | 10 | 9 | 10 | 10 |
| Handbook | 10 | 9 | 10 | 10 |
| Complete multi-hop evidence | 10 | 2 | 2 | 2 |
| Temporal and contradiction, combined | 10 | 10 | 10 | 10 |
| In-vocabulary abstention | 5 | 1 | 5 | 5 |
| Out-of-corpus abstention | 5 | 5 | 5 | 5 |

The first five slices count any correct top-five hit. The grader can credit a migrated card for its single visible parent post. Checking both clocks and project scope for all 4,691 active cards left every parent mapping unchanged. Multi-hop requires all requested hops. Temporal and contradiction use the original combined pass rule. Negatives require abstention. Forbidden-evidence disclosure was zero for all arms. The combined slice cannot establish independent real temporal and contradiction QA performance. The deep path missed full evidence on 8 real multi-hop questions. The public fixture has explicit graph links and much simpler language.

### Iterations and uncertainty

For the paired test with cached learned vectors, the gate flags a slice when its primary metric drops by at least five percentage points relative to v3. Both final candidates passed every slice and the absolute abstention and disclosure checks. The comparison was run more than once.

| Replay | Fast pass | Deep pass | Limitations |
|---|---:|---:|---|
| Initial | 56/80 | 56/80 | Both multi-hop 0/10. Deep combined temporal/conflict 9/10. |
| After retaining independent clauses | 58/80 | 56/80 | Deep multi-hop 1/10 and abstention 9/10. |
| After preserving learned hits and requiring connected fallback evidence | 58/80 | 58/80 | Multi-hop remained 2/10. |
| SSD snapshot with 588 additional posts, vector validation and compacted FTS | 58/80 | 58/80 | Multi-hop 2/10 on both. |
| New snapshot with 503 more posts, covering indexes, 16 KiB pages and tighter redaction | 58/80 | 58/80 | Multi-hop 2/10 fast and 2/10 deep. |

Development questions and synthetic cases guided changes after aggregate failures were visible. This split is no longer blind. Each paired comparison uses 10,000 resamples and seed 20261210. Intervals are bootstrap estimates and p-values use two-sided randomization. Positive differences favor v4. The unit pp means percentage points.

| Arm vs v3 | Metric | n | Difference | 95% interval | p |
|---|---|---:|---:|---:|---:|
| v4 fast | Pass (pp) | 80 | +7.50 | +2.50 to +13.75 | 0.032 |
| v4 fast | R@5 (pp) | 70 | +2.86 | 0.00 to +7.14 | 0.505 |
| v4 fast | MRR@5 | 70 | +0.032 | -0.031 to +0.094 | 0.331 |
| v4 deep | Pass (pp) | 80 | +7.50 | +2.50 to +13.75 | 0.032 |
| v4 deep | R@5 (pp) | 70 | +2.86 | 0.00 to +7.14 | 0.505 |
| v4 deep | MRR@5 | 70 | +0.032 | -0.031 to +0.094 | 0.331 |

These exploratory comparisons are unadjusted for multiple metrics and repeated inspections. A fresh independently labelled split is required for confirmatory claims.

- Dev SHA-256 is `04ab58c63e9e52a6c21a99f133982aad2feb2d61bff53100f200b6fb82f1a7b5`.
- Held-out SHA-256 is `ad0cf6d9b2408f852d971b123e6b6a1e5dba11a3b01726997c7507698e6f9fc6`.

## [EXTERNAL PUBLIC DATASETS]

These are text-only evidence retrieval measurements with v4 fast, k = 5 and local subword vectors. Each sample starts with an empty database. The cost was $0 in API calls. Latency covers the query and extractive response on a busy shared host, excluding parsing, ingestion and output files. Replaying the saved predictions as a separate engine reproduced all scores. The comparison below includes every question, even when a source label is missing. The [receipt](external-v4.json) includes per-slice metrics, denominators and the SHA-256 of each input file.

| Dataset | Strict pass | Scorable pass | Group recall | Turn recall | All groups | Abstain | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo10 | 660/1986 | 660/1979 | 32.66% | 32.66% | 455/1533 | 205/446 | 12.45 | 71.58 |
| LongMemEval Oracle | 192/500 | 192/461 | 47.66% | 32.41% | 174/431 | 18/30 | 6.50 | 71.50 |
| LongMemEval-S | 193/500 | 193/459 | 48.31% | 33.14% | 177/429 | 16/30 | 18.96 | 52.61 |

Before the partial-clause checks, strict pass counts were 658, 208 and 212 respectively. The final rules changed the ranked ID lists on 14, 21 and 24 questions. Tighter evidence requirements can improve abstention and also discard relevant matches. All input revisions, eligibility rules and denominators stayed fixed.

A group is one dialogue turn for LoCoMo and one session for LongMemEval. Group and marked-turn recall are macro averages across scorable positives. An answerable question passes when every required group appears in the first five results. Negatives pass only with no results. Strict pass retains every unscorable question as a miss. A session can be credited even if the answer-bearing turn is absent. The low turn recall and missed abstentions limit what the local model can answer reliably.

- [LoCoMo10](https://github.com/snap-research/locomo/blob/main/data/locomo10.json) has 10 conversations. The adapter normalized six references with joined or padded IDs. Four positive questions have no evidence and three have unresolved references. All 446 category 5 questions require abstention.
- [LongMemEval](https://github.com/xiaowu0162/LongMemEval) uses the [cleaned release](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main). Oracle omits distractors. The S variant includes them. Strict question-time filtering removed 65 sessions from Oracle and 1,475 from S. Evidence for 39 and 41 questions respectively would require a future session. S also contained 13 identical repeated sessions and 64 eligible turns with no text after sanitization. The loader kept repeats at their recorded times and skipped blank turns.
- LoCoMo10 SHA-256 is `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
- Oracle SHA-256 is `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`.
- LongMemEval-S SHA-256 is `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.

[Reproduction commands](../docs/EXPERIMENTS_AND_EVALS.md) show how to export label-free input packets, rescore other systems and compare latency and API cost. These numbers measure evidence retrieval. We did not run an official QA judge or benchmark Mem0, Zep, Graphiti or HippoRAG 2.
