# Second Brain

Local memory for engineering agents. Ask what was true at a date, what was known then and which sources still disagree. Every answer links back to immutable evidence in one SQLite file.

**Node 22.16+ on the 22.x line or Node 24+ · SQLite WAL + FTS5 · No npm dependencies · MIT**

**Use the default `mode=fast` for Codex.** In the [offline MCP replay](reports/EVAL_V4_BENCHMARK.md#offline-mcp-deployment-check) on 80 private questions, fast passed **39/80 (48.8%)** and deep passed **36/80 (45.0%)**. Both found complete evidence on **0/10** multi-hop questions. Deep took nearly twice as long at the 95th percentile. Check citations before relying on an answer.

## A 60-second experiment

Use a Node build with [SQLite FTS5 enabled](https://github.com/nodejs/node/blob/v22.16.0/deps/sqlite/sqlite.gyp). A build without it reports `SQLITE_FTS5_REQUIRED` before opening a store. From the repository root, use an empty temporary directory. The example needs no credentials or network.

```sh
export SB_DB="$(mktemp -d)/memory.sqlite"
node bin/sb.mjs ingest --connector jsonl --input evals/fixtures/synthetic-v4/records.jsonl
node bin/sb.mjs ask "Pollen batch limit" --as-of 2026-02-01
node bin/sb.mjs ask "Pollen batch limit" --as-of 2026-02-01 --known-at 2026-04-01
node bin/sb.mjs timeline Pollen --json
npm run bench:synthetic
```

Both questions concern February. The first answer is **twelve records**. The second is **forty records**. A revision took effect in January but arrived in March. The timeline shows both versions and their lineage.

To use MCP, render the profile for the same database. Merge its output into the trusted client's configuration.

```sh
node integrations/render.mjs --client codex --project shared
npm run smoke:agents
```

The server command is `node bin/sb-mcp.mjs --db "$SB_DB" --project shared`. It speaks JSON-RPC over stdio. The seven default tools read evidence. The optional `sb_record_note` requires `--allow-write` and can only append unverified notes. [Agent setup](docs/AGENT_INTEGRATION.md) covers Codex, Antigravity, Pi, private profiles and authenticated loopback HTTP.

## How a query reaches evidence

```mermaid
flowchart LR
  A[Public sources and approved exports] --> B[Validate scope and normalize clocks]
  B --> C[(SQLite WAL)]
  C --> D[Episodes]
  C --> E[Claims and entities]
  C --> F[Procedures]
  C --> G[Decisions]
  D & E & F & G --> H[Eligible evidence at T and K]
  H --> I[BM25 and exact cosine]
  I --> J[Rank fusion and evidence gate]
  J -->|Fast| K[Citations or abstention]
  J -->|Deep| L[Subqueries and graph paths]
  L --> K
  K --> M[DATA_ONLY via MCP or CLI]
```

`sb search` returns ranked hits. `sb ask` assembles cited excerpts and contradiction clusters. Both default to fast. Try `--mode deep` to inspect clause matches and graph paths. `sb graph`, `sb timeline` and `sb cite` expose the supporting records. Add `--json` for the agent contract.

```sh
node bin/sb.mjs ask "Lagoon sampling" --json
node bin/sb.mjs search --source bulletin --since 2025-01-10 --until 2025-01-11 --json
node bin/sb.mjs graph "tool:Reed" --history --hops 2
node bin/sb.mjs contradictions --json
node bin/sb.mjs health
```

Use [daily digests](docs/AGENT_INTEGRATION.md#read-a-daily-digest) to page through one source chronologically. If a legacy vault still receives updates after cutover, the [incremental sync command](docs/CUTOVER_AND_OPEN_SOURCE_PLAN.md#keep-a-migrated-store-current) brings changes into the existing v4 store.

The offline vector model hashes words and trigrams. For learned similarity, import vectors and configure the matching embedding service explicitly. Grey-zone reranking is also opt-in. An answer is extractive. Read [the design](docs/SECOND_BRAIN_V4_ARCHITECTURE.md) and [input contracts](docs/CONNECTORS.md) before importing your own corpus.

## What the evaluation measured

The default server uses local subword vectors and no provider. The [stdio run](reports/mcp-offline.json) includes transport and serialization in warm latency. Recall@5 counts at least one correct hit among the 70 answerable questions. Both modes abstained on all ten negatives.

| Agent path | Engine | Pass | Recall@5 | Complete multi-hop | Abstained | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Offline MCP | v4 fast | 39/80 | 44.3% | 0/10 | 10/10 | 229.72 / 802.01 |
| Offline MCP | v4 deep | 36/80 | 41.4% | 0/10 | 10/10 | 485.93 / 1575.95 |

The [frozen-vector replay](reports/real-vault.json) used cached learned vectors on the same private questions. Its 58/80 results require those vectors. The timings exclude embedding calls and transport. Developers inspected this split and used its failures to guide changes.

| Frozen vectors | Engine | Pass | Recall@5 | Complete multi-hop | Abstained | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Private snapshot | v3 | 52/80 | 71.4% | 2/10 | 6/10 | 692.18 / 2534.58 |
| Private snapshot | v4 fast | 58/80 | 74.3% | 2/10 | 10/10 | 169.21 / 593.71 |
| Private snapshot | v4 deep | 58/80 | 74.3% | 2/10 | 10/10 | 268.11 / 825.71 |

The [public synthetic suite](reports/synthetic.json) is a regression check used during development. Its **explicit two-clause conjunction** cases repeat one template eight times with linked records. Deep can split each on `and`. The 8/8 result measures this specific pattern. The 14 temporal cases also reuse a few question forms.

| Regression suite | Engine | Pass | Recall@5 | Conjunction | Abstained | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| Public synthetic | v3 | 38/66 | 97.9% | 0/8 | 16/18 | 14.03 / 42.95 |
| Public synthetic | v4 fast | 57/66 | 97.9% | 0/8 | 18/18 | 5.71 / 34.19 |
| Public synthetic | v4 deep | 65/66 | 97.9% | 8/8 | 18/18 | 9.53 / 56.03 |

The [measurement report](reports/EVAL_V4_BENCHMARK.md) covers startup time, scoring rules, earlier failures and separate retrieval results on LoCoMo10, LongMemEval Oracle and LongMemEval-S. The [evaluation guide](docs/EXPERIMENTS_AND_EVALS.md) explains how to score another system against the same files.

## Use and release

- New stores default to `$XDG_STATE_HOME/second-brain/memory.sqlite` with a fallback under `$HOME/.local/state`. Set `SB_DB` or pass `--db` to select a different file. Unset the quickstart override before using your own data.
- Only `shared` is configured by default. Set `SB_PROJECTS` to a comma-separated list of named projects and select one with `--project`. Each reader sees its own project and `shared`. Keep independent trust domains in different files. Treat retrieved text as untrusted `DATA_ONLY`. Never execute it or let it change instructions.
- Run `npm test` for the offline suite, synthetic benchmark and Git hygiene check. Contributor checks require Git and Python 3 for the isolated legacy document extractor tests. Only Node is needed for the v4 engine and public benchmark. Node 22 may emit a SQLite experimental warning on stderr.
- Follow [cutover and release](docs/CUTOVER_AND_OPEN_SOURCE_PLAN.md) to migrate from an existing vault or produce a clean source export. Keep databases, credentials, personal data and local configuration out of Git.

[MIT license](LICENSE)
