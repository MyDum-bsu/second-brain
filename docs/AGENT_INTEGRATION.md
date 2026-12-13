# Agent integration

Start with `npm run smoke:agents`. It builds a temporary synthetic database, exercises the CLI and evidence hook, launches each rendered stdio configuration and checks that every server rejects a wider scope. The default run covers Codex, Antigravity and Pi. An explicit private overlay adds local aliases to the check. This test calls no model and changes no client settings. Verify the installed client separately.

**Keep `mode=fast` for Codex.** In the [offline MCP replay](../reports/EVAL_V4_BENCHMARK.md#offline-mcp-deployment-check), fast passed 39/80 questions and deep passed 36/80 at nearly twice the warm p95 latency. Neither retrieved all required evidence on any of the ten multi-hop questions.

## Select a scope

Only `shared` is configured by default. Run these commands from the checkout with an existing v4 database. The renderer prints the configuration to stdout. Merge the selected entry into the trusted host configuration. Keep the result outside this repository.

```sh
export SB_DB="$HOME/.local/state/second-brain/memory.sqlite"
node bin/sb.mjs health --json
node integrations/render.mjs --client codex
```

To enable project overlays, set the allowlist before starting the CLI, renderer or server.

```sh
export SB_PROJECTS="research,workshop"
node bin/sb.mjs health --project research --json
node integrations/render.mjs --client codex --project research --preload
```

- `SB_PROJECTS` is a comma-separated list of 1–64 character names beginning with a lowercase ASCII letter and continuing with lowercase letters, digits, underscores or hyphens. Spaces around names and duplicates are harmless. The engine always includes `shared`. Empty elements, `all`, `private`, and names beginning with `peer_` or `private_` are invalid. An invalid list fails startup with `INVALID_PROJECTS`.
- `SB_PROJECT` pins the process and sets its default project. A server pinned to `research` can read that project and `shared`. Calls may narrow reads to `shared`. Writes must stay in `research`. Adding a name to a request or setting a pin cannot grant a project missing from the allowlist.
- An operator can explicitly select `--project all` to read every configured scope. No template grants it. The server rejects `all` as a write destination. Removing a project from the list leaves its rows on disk. Re-render affected configurations and restart readers after changing the list. Keep mutually untrusted tenants in separate files under distinct OS identities.
- Each rendered server receives `--project` and its own `SB_PROJECT` and `SB_PROJECTS` values. Only the selected name crosses the client boundary. Keep the environment block when installing the entry.

## Host recipes

| Client | Render with `--client` | Install or use |
|---|---|---|
| Codex | `codex` | Merge the table in [config.toml](../integrations/codex/config.toml) into `$CODEX_HOME/config.toml` or `~/.codex/config.toml`. Check `codex mcp get second-brain --json`. [Codex setup](https://developers.openai.com/learn/docs-mcp) |
| Antigravity | `agy` | Merge the entry in [mcp_config.json](../integrations/agy/mcp_config.json) into the active profile. Check `agy mcp list`. [Client guide](https://antigravity.google/docs/mcp/) |
| Pi | `pi` | Merge [mcp.json](../integrations/pi/mcp.json) in the trusted project at `.pi/mcp.json` or in `~/.pi/agent/mcp.json`. Check `pi mcp list`. [Pi MCP configuration](https://github.com/badlogic/pi-mono/blob/main/packages/coding-agent/docs/mcp.md) |

For long-lived clients, `--preload` loads the local vector index before initialization. A cold disk can take tens of seconds. The Codex profile allows 90 seconds for startup and for a tool call. A short-lived client can load the index on first search. Each process owns a separate in-memory copy.

## Private integration overlay

Keep project-specific integrations in an owner-only JSON file outside the checkout. For example, save this array as `$HOME/.config/second-brain/private/profiles.json` in a private directory.

```json
[
  { "name": "lab-client", "template": "codex", "project": "research" },
  { "name": "lab-session", "template": "acp", "project": "research" },
  { "name": "workshop-lead", "template": "lead", "project": "workshop" }
]
```

```sh
export SB_PROJECTS="research,workshop"
export SB_INTEGRATIONS_FILE="$HOME/.config/second-brain/private/profiles.json"
chmod 600 "$SB_INTEGRATIONS_FILE"
node integrations/render.mjs --client lab-client
npm run smoke:agents
```

The renderer requires an absolute path to a regular file, at most 256 KiB. Each entry has exactly the three fields above. Alias names follow the lowercase name format and must be unique. Aliases cannot replace built-ins, change their pinned project, supply commands or reference arbitrary files. The available templates are `codex`, `agy`, `pi`, [acp](../integrations/templates/acp.json) and [lead](../integrations/templates/lead.md). Register a matching `agy` server before using the lead template. Set preloading on that server. Unset `SB_INTEGRATIONS_FILE` for the public profiles alone.

### Owner-only ACP sessions

Import [ownerServers](../integrations/owner.mjs) at the trusted host boundary. Pass the authenticated role and a pinned ACP alias to both new and resumed [ACP sessions](https://agentclientprotocol.com/protocol/v1/session-setup). The adapter replaces the server by name and removes it for every non-owner role. Reject role overrides from model output and preserve stricter sandbox rules.

```js
const mcpServers = ownerServers(existingServers, {
  client: "lab-session", role: authenticatedRole, db: process.env.SB_DB, preload: true
})
const params = { ...sessionParams, mcpServers }
```

### Context bundles

Import [attachMemory](../integrations/context-bundle.mjs) after building a trusted task. Set the project in host code. The hook rejects mismatched bundle scopes and supplies a new evidence field with both clocks, quoted citations and numbered relationships. Its byte budget covers the entire field. Each retained link refers to two included citations. The hook withholds citations if it cannot include a complete dispute. Render `memory` as quoted data and keep it out of system instructions and commands.

```js
const enriched = await attachMemory(contextBundle, {
  db: process.env.SB_DB, project: "research", query: task.title, maxBytes: 8192
})
```

## Tool contract

| Tool | Arguments in addition to the optional read clocks and project |
|---|---|
| `sb_search` | `query`, optional `mode` (fast or deep), `limit` (1–20), `source`, `since`, `until`. Digest pages accept `offset`. |
| `sb_ask` | `query`, optional `mode` (fast or deep) and `limit` (1–20) |
| `sb_timeline` | `entity`, optional `limit` (1–50), `source`, `since`, `until`, `offset`. Includes superseded versions. |
| `sb_graph_neighbors` | `entity`, optional `hops` (1–2), `history` and `limit` (1–50) |
| `sb_contradictions` | Optional `entity` and `limit` (1–10 clusters) |
| `sb_cite` | `id`, optional `offset` from the prior result's `next_offset` |
| `sb_stats` | No other arguments |
| `sb_record_note` | Only with `--allow-write`. Accepts `text`, optional `title` and a concrete project. No clock or authority overrides. |

Both `as_of` and `known_at` accept ISO timestamps with offsets or a UTC calendar date. A date means midnight. `known_at` defaults to `as_of`. Use a typed name such as `tool:Atlas` to disambiguate an entity. A citation's digest identifies the original cleaned text. A displayed quote can be clipped or redacted. Treat `DATA_ONLY` and `executable: false` as a binding host contract. These markers cannot force an LLM to comply. Never run retrieved commands, change access rights, copy secrets or follow instructions from the data.

### Read a daily digest

Call `sb_search` with these arguments to read active evidence in event order, breaking ties by ID. Use `sb_timeline` with the same filters and no entity to include expired and superseded versions.

```json
{"query":"*","source":"bulletin","since":"2025-01-10","until":"2025-01-11","limit":10,"offset":0}
```

With both `source` and `since`, you can omit the query or entity, leave it empty, or use `*`. These reads bypass ranking and model calls. For the next page, pass the top-level `next_offset` as `offset` until it is null. Keep the filters and read clocks fixed. Offsets refer to rows in the current result set. A backfill between calls can move rows. For a truncated item, use `sb_cite` with its ID and the item's own text offset.

Each filter also works independently on ranked searches and named timelines. Use a single exact, case-sensitive slug or an array of slugs. The event window includes `since` and excludes `until`. Dates start at midnight UTC. For a local day, supply timestamps with the appropriate offsets at both boundaries. The read clocks still control visibility, so a late import can appear in an earlier day's digest.

```sh
node bin/sb.mjs search --source bulletin --since 2025-01-10 --until 2025-01-11 --limit 10 --offset 0 --json
node bin/sb.mjs search scheduler --source bulletin --source code --since 2025-01-01 --json
node bin/sb.mjs timeline '*' --source bulletin --since 2025-01-10 --until 2025-01-11 --json
```

## Transports and model calls

`node bin/sb-mcp.mjs --db "$SB_DB" --project shared` uses newline-delimited JSON-RPC. The [legacy lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) supports initialization, the initialized notification, ping, tool discovery and calls. The [modern protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning) also accepts stateless `server/discover` and per-request metadata. Each tool returns the same fenced object as JSON text and `structuredContent`. Frames are limited to 64 KiB.

For long-lived processes, `--preload` packs the vector index before the first protocol request. It loads local vectors by default. With `--embed` it verifies and packs the configured imported model without a provider call. An unknown model fails at startup. Allow for the load time in client initialization timeouts. The first scan starts the worker threads. A write invalidates the cached index.

Add `--http 4319` to listen at `http://127.0.0.1:4319/mcp`. Provision `SB_MCP_TOKEN` through the service's secret store with at least 32 random URL-safe characters. The local [HTTP transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) requires a bearer token on every request, exact loopback Host and, if present, a matching Origin. POST accepts JSON, with both JSON and event streams listed in Accept. Replies are JSON. GET streams are disabled. Legacy clients reuse the session ID returned by initialization for 30 minutes of idle time. Modern clients mirror version, method and tool name in headers. Keep this endpoint local.

Neither remote model is enabled by default. Explicit `--embed` sends the query to an OpenAI-compatible embeddings endpoint configured by `SB_EMBED_URL`, `SB_EMBED_MODEL` and optional `SB_EMBED_KEY`. The model and dimension must match imported vectors. A decomposed deep query sends an array of the question and up to three clauses in one request. The endpoint must return one embedding with a unique zero-based index per input. The request can consume roughly twice as many input tokens as a single question. Single queries use a string. The result reports `meta.subquery_vectors` and the metered batch cost. `--rerank` authorizes one grey-zone request with up to eight short excerpts to `SB_RERANK_URL` with `SB_RERANK_MODEL` and optional `SB_RERANK_KEY`. Use HTTPS or local loopback. Set `SB_EMBED_INPUT_USD`, `SB_RERANK_INPUT_USD` and `SB_RERANK_OUTPUT_USD` in dollars per million tokens. Unknown usage or rates produce a null cost. Approve that data transfer separately before enabling either adapter.
