# Second Brain v4 architecture

An observation is a dated piece of evidence. A belief is the answer obtained by selecting observations at a valid time and a knowledge time. Every result carries identifiers that can be looked up independently.

## Store and layers

[The schema](../src/memory/schema.mjs) uses one SQLite WAL database. `sb_items` holds immutable observations. `sb_entities` and `sb_mentions` normalize names while preserving the spelling of each mention. `sb_edges` links items. `sb_fts` is an external-content FTS5 table. `sb_vectors` keys vectors by model and item. Foreign keys and a savepoint protect each batch. Forward references within a batch resolve after inserts.

| Layer | Accepted kinds | Example evidence |
|---|---|---|
| `episodic` | `post`, `comment`, `video`, `repo`, `handbook`, `paper`, `session`, `note`, `turn` | Timestamped message, revision or lecture segment |
| `semantic` | `card`, `fact`, `theorem`, `definition`, `problem`, `proof` | A claim and its evidence links |
| `procedural` | `skill`, `playbook`, `postmortem`, `tool_delta` | A tested process, failed approach or changed tool |
| `decision` | `decision`, `adr`, `preference`, `taste` | A versioned choice with an effective interval |

Supported entities are `model`, `paper`, `repo`, `tool`, `person`, `concept` and `course`. Entity keys are normalized type/name pairs. Supported edges are `supersedes`, `contradicts`, `supports`, `implements`, `benchmarks` and `depends_on`. Symmetric support and disagreement pairs use a canonical endpoint order. An item can describe several entities. A shared mention is a discovery clue, never proof that two sources agree.

The write boundary requires a unique `id`, a public `source`, `layer`, `kind`, `text` and `event_time`. Use a new ID for a changed observation. IDs are global to the file. The cleaned text has a SHA-256 digest. A second fingerprint includes metadata, typed relations and any imported embedding. Replaying an identical record is a no-op. Reusing its ID with a different fingerprint rejects the entire batch. SQLite triggers prohibit in-place updates and deletions. To remove material for retention or privacy reasons, rebuild a filtered store and retire all prior copies.

The [legacy sync bridge](../scripts/sync-legacy-to-v4.mjs) keeps a separate mapping in `sb_legacy_heads` from each public legacy ID to its current v4 ID and document and vector digests. The first run compares existing cutover fingerprints and builds this mapping and supporting indexes. Later runs compare the projection against the mapping. A document edit appends an observation, links it to the previous version and remaps dependent evidence. This link tracks a revision of the same legacy record and leaves its authority unchanged. A vector-only change updates the imported search index without adding another citation. The original ingest fingerprint remains immutable. Vector rankings can change across snapshots.

## Time and belief revision

| Field | Question it answers | Default |
|---|---|---|
| `event_time` | When did the event occur? | Required |
| `published_at` | When was the evidence published? | Event time |
| `available_at` | When could this reader have known it? | Publication time for historical imports |
| `valid_from` | When did the claim take effect? | Event time |
| `valid_until` | When did it expire? | Open end |

Use timestamps with offsets or UTC dates. The reader normalizes them to UTC. A date denotes the start of that day. For imported material with a delayed discovery, supply a real `available_at`. Never backdate evidence to make a historical result pass.

For a point-in-time question with `as_of=T` and `known_at=K`, the [reader](../src/memory/store.mjs) requires `valid_from ≤ T` and `available_at ≤ K` in the selected scope. Current search additionally requires `T < valid_until` when an end exists and excludes visible replacements effective by T. Both the edge and its endpoints must be observable. By default K equals T and T is now. Historical citations and timelines also include expired and superseded records.

Consider the public Pollen records. The limit was twelve. A revision effective January 1 became available March 1. Both commands ask about February.

```sh
node bin/sb.mjs ask "Pollen batch limit" --as-of 2026-02-01
node bin/sb.mjs ask "Pollen batch limit" --as-of 2026-02-01 --known-at 2026-04-01
```

The first returns twelve and the second returns forty. The reader derives `superseded_by` and the shortened `valid_until` only from visible revisions. The earlier citation cannot reveal a future successor.

[Ingestion](../src/memory/ingest.mjs) treats `claim_key` and `value` as a pair. A primary claim from the same project and source with a later effective time creates supersession edges to earlier versions. A late backfill remains invisible to readers with earlier knowledge times. Primary peers with the same effective time or different sources create support for equal values and contradiction for unequal values. Explicit replacements require primary authority, increasing effective time and no cycle. An unverified agent note cannot replace a decision. The engine does not infer authority from arbitrary prose.

A conflict is a connected component of active contradiction edges. Retrieve both sides even if ranking found only one side. Large components carry a truncation flag. A component can contain several distinct disputes. Consult its actual edges before claiming every pair disagrees.

## Retrieval

1. Normalize the query and parse required phrases, version constraints and named references. Filter FTS candidates by project and clocks in SQL. BM25 weights title, `search_context` and body at 4, 2 and 1. A bounded initial sort can supply the entire eligible prefix. If it fills before enough rows survive the filters, repeat the ranking with full SQL filtering before the limit. Resolve fused candidate records and entity labels in one query.
2. Run exact cosine search over packed, normalized Float32 vectors. Check project, validity and availability before accepting a candidate into top-k. The reader counts and streams visible project vectors in key order within one read snapshot. It copies each row into the matrix before reading the next and rejects inconsistent dimensions or counts. The cache observes SQLite changes in the current and other connections. Worker threads share the read-only matrix, distribute row blocks and retire stalled score buffers. A warm search runs BM25 on the caller during the scan. Each claimed block contributes its full length to a completion counter. The next request can reuse the buffer when all rows are accounted for, even if one worker was idle. A lexical failure still drains all outstanding blocks. Large matrices with a dimension divisible by 16 use a [fixed SIMD kernel](../src/vault/vector-simd.mjs) built from the [WebAssembly instruction encodings](https://github.com/WebAssembly/simd/blob/main/proposals/simd/BinarySIMD.md) in Node. The query occupies one scratch row of doubles. Each worker reads the same matrix. Two pairs of double-precision sums preserve the scalar order before rounding once to Float32. Unsupported runtimes and shapes use JavaScript. Requests run in the calling thread while workers initialize. Memory consumption is linear in the number of dimensions and records.
3. Fuse rankings with reciprocal rank `1/(60 + rank)` per retriever. Apply evidence coverage, source, overlay and freshness adjustments. A fast-changing claim has a 90-day half-life for its freshness bonus. Slow claims use 1,095 days. Foundational material has no age penalty. Explicit revision and expiry take precedence.
4. Gate the evidence. Phrase and version mismatches can veto a candidate. Learned evidence needs a top cosine of at least 0.74, or at least 0.70 with a margin of 0.015. Full term coverage or high learned similarity can skip reranking. These cutoffs were selected empirically. They do not estimate probabilities. The local hash model alone cannot assert a semantic match.
5. Fast mode optionally reranks a grey result once. It sends at most eight fenced excerpts, caps the default wait at 750 ms and accepts only unique candidate IDs. A timeout, malformed selection or explicit empty selection yields abstention. No model can supply citations.
6. Deep mode decomposes into at most three clauses. It reserves direct evidence, expands up to two hops over typed links and mentions, and returns the evidence path. A batch of learned vectors can include one per clause. A clause passing the same dense confidence gate can reserve its best eligible match after the full-query leader. When only the full vector is cached, general lexical clauses cannot evict a complete learned result set. A comparison that names a distinct source in each clause (a handle or an underscore-separated identifier) also searches each source without its name in the text query. It reserves positions after the full-query leader only if every named source supplies independent evidence. The response counts those positions in `meta.source_anchors`. Additional `related` items stay separate from the top-k grades.

A bare conjunction can express one assertion. When the whole question has no eligible match, the reader requires a visible typed path of one or two hops to combine partial evidence. A shared mention alone cannot supply that path. Independent lookups qualify when each has at least two substantive terms and complete coverage. A question boundary, semicolon or second explicit interrogative also allows separate excerpts with at least three matching terms per question. This check applies to long queries in the original pool and to offline subquery searches. Named comparisons can qualify separately through the source lookup above. An independent excerpt establishes no relationship between sources.

`ask` composes an extractive answer with numbered quotes, references, source IDs, offsets, hashes and any conflicts. Its `connections` use one-based indices into `citations`. Directed links preserve the assertion direction even if traversal starts from the target. A shared entity means co-mention. Every relationship statement uses two cited endpoints and a fixed verb. Uncited neighbors stay in `related`. `search` exposes ranks and evidence without the prose bundle. Abstention means no supporting hit and a null answer. Operators should still check evidence for high-impact decisions.

### Vector choices

Every observation can receive a local `local-subword-192-v1` vector. The deterministic signed projection of words and character trigrams uses the first 8,192 characters of the search document. It represents spelling overlap. Imported learned vectors live in separate model spaces, with one dimension count per model. An optional JSONL field such as `"embedding":{"model":"demo","values":[1,0]}` adds a vector. Supply a query vector from the same model through the library or the explicitly configured embedding adapter. Real benchmark replays use a frozen embedding cache. An uncached online provider adds cost, traffic and latency.

New stores use 16 KiB SQLite pages. A 768-dimensional float32 embedding with a typical key fits in an index cell without an overflow page. The loader sizes the selected model from `sb_dimensions` and checks access through `sb_scope`. Both indexes cover the required columns, so loading vectors avoids reading episode bodies. Sizing and streaming use the same WAL snapshot. Readers can still use the previous v4 index layout. They never rewrite an existing file to speed up a read.

A bulk migration optimizes FTS5, runs `VACUUM` on the unpublished destination, then checks the postings against the source text. The explicit integer primary key keeps document row IDs stable. This adds work and temporary space during import to reduce random reads when a new process loads its first index.

## Trust, scope and operations

The process reads the `SB_PROJECTS` allowlist at startup. Its only default is `shared`. The `SB_PROJECT` pin limits the capability selected with `--project`. A project sees its overlay and `shared`. A narrowed read can see only `shared`. A project writer can write only its own project. The administrative reader scope `all` covers configured projects only, including during vector loading. Records cannot use it as a label. Cross-project supersession is prohibited. Use independent files and operating-system identities for mutually untrusted tenants. A shell with direct SQLite access can bypass application checks.

The [policy](../src/memory/policy.mjs) rejects non-public flags, private peer identifiers, encoded private references, spoofed trust and executable content. It strips controls, bidi overrides and active markup. The [agent sanitizer](../src/memory/sanitize.mjs) checks common credentials, email addresses and phone formats, including Unicode and percent-encoded variants. It blocks matching queries before embedding, masks agent notes before storage and scrubs evidence before clipping. Imported text can still contain personal information on disk. Every snippet and citation is untrusted `DATA_ONLY` with `executable: false`. Keep it out of instruction and command channels. A local vault is never a release artifact.

New files are owner-only. A read refuses a foreign application header before opening SQLite. [Migration](../src/memory/migrate.mjs) projects a stable private copy of the v2/v3 main file and WAL into a fresh store. It validates parent, comment, linked and canonical evidence. It excludes incomplete or private chains. The projection respects declared event, publication, availability and validity fields. A malformed clock excludes that observation. Edits and extractions also constrain availability. A reply waits for its parent. Derived cards wait for all cited inputs, including transitive dependencies. Similarity groups from legacy deduplication do not imply derivation. Legacy data cannot recover unrecorded intermediate states. A replacement pointing to an earlier publication uses joint observation time when necessary. The receipt counts these cases.

Learned vectors must agree with their legacy document key and any stored content stamp. The importer recognizes vault record stamps, raw course text, card search headers and reproducible lecture inputs. A mismatch increments `excluded.vectors`. The observation remains searchable by text and local vector. Older tables with no hash column report retained vectors separately in `unversioned_vectors`. These checks detect inconsistent cache entries. They cannot authenticate a malicious source.

See [connectors](CONNECTORS.md), [agent setup](AGENT_INTEGRATION.md), [cutover](CUTOVER_AND_OPEN_SOURCE_PLAN.md) and [benchmarks](../reports/EVAL_V4_BENCHMARK.md).
