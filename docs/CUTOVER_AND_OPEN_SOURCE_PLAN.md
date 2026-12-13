# Cutover and open-source release

These are two separate approvals. Neither the benchmark nor the test suite installs a client, changes a production store, creates a remote or pushes Git history.

## One-command local cutover

Stop or pause legacy ingest long enough to copy the database and its WAL. Set `LEGACY_DB` to the absolute path of the existing v2/v3 database. Use a private local disk with room for a source copy, the new index, its WAL and temporary space. A store with many vectors can require several times the source size. Keep the original backup.

Run this once from the new checkout as the owner, with the project scope unset.

```sh
node scripts/cutover.mjs --source "$LEGACY_DB" --target "$HOME/.local/state/second-brain/memory.sqlite"
```

The source is read as files. A changing source, rollback journal, failed integrity check, empty projection, or existing destination (including stale sidecars) stops the operation. The command copies the main file and optional WAL into a private temporary directory, opens that snapshot read-only, and builds a separate WAL database. It optimizes the FTS5 segments and runs `VACUUM` on the unpublished destination. Allow space for an additional database-sized copy during compaction. It verifies the postings against stored content, checks referential integrity and counts, checkpoints WAL and exercises the seven read-only MCP tools through discovery and a stats call. A hard link publishes the verified file without overwriting a prior destination. The staging directory is removed. The destination must support hard links.

Check the JSON receipt. `migration.excluded` counts omitted records, including private scopes, missing or ambiguous provenance, empty text and boilerplate. A public-source record can still contain sensitive text. Inspect the projection locally before granting an agent access. Moving the file into a public repository is never part of the cutover.

```sh
export SB_DB="$HOME/.local/state/second-brain/memory.sqlite"
node bin/sb.mjs health --json
node integrations/render.mjs --client codex --project shared
```

A client with an existing database override keeps using it until reconfigured. Before switching a named project, set `SB_PROJECTS` and re-render its profile with `--project NAME`. The [integration guide](AGENT_INTEGRATION.md) covers private aliases and the child process environment. Restart the client and check `sb_stats` for the expected scope. Start read-only with the default fast mode and local subword vectors. Existing import jobs do not follow the cutover. Point new jobs at `sb ingest` one source at a time after checking their scope and clocks. Avoid concurrent writers during the handoff.

**Rollback** stops the new clients and writers and restores their previous configuration. The source remains available. Retain the new database and its WAL together for reconciliation of any subsequent notes. To retry, build another fresh target, verify it and switch the client path. Never copy an open SQLite main file alone or replace a live file under running readers.

## Keep a migrated store current

If the legacy service still collects posts, run the bridge after each successful `second-brain-incremental-sync.service` run. Use the same legacy vault and existing v4 target as the initial cutover. Run as their owner with `SB_PROJECT` unset. This command writes to the shared scope.

```sh
node scripts/sync-legacy-to-v4.mjs --source "$LEGACY_DB" --target "$SB_DB"
node bin/sb.mjs health --db "$SB_DB" --json
```

For a 30-minute schedule, chain the command to the collector's success path with absolute paths to Node, the script and the two files. Keep the jobs serialized. Check exit status and retain the aggregate receipt outside the checkout. The command runs once and installs no timer.

The bridge reads a SQLite transaction snapshot, including committed WAL entries. SQLite may maintain shared-memory sidecars. It checks the public projection on each pass because late arrivals and edits can share timestamps or have no change clock. Only changes are written. Allow time for a full scan and room for WAL growth. A failed batch rolls back. Retry after resolving the error.

Edits preserve the original citation. Use the [daily digest](AGENT_INTEGRATION.md#read-a-daily-digest) to check the active version and a timeline to inspect older versions. The bridge does not purge history. For removals or privacy changes, restrict access immediately and follow the filtered rebuild procedure in the [architecture guide](SECOND_BRAIN_V4_ARCHITECTURE.md#store-and-layers).

Before enabling the schedule, rehearse against a private backup pair. Run twice with unchanged input and verify zero changes on the second pass. Check a known recent item through MCP. To roll back, disable the follow-up command and stop writers. Preserve subsequent notes and switch readers to a verified pre-sync backup if necessary.

## Public release from a private checkout

The development repository and its ancestors are private. Earlier commits, authors and deleted files can contain sensitive material. Do not push, fork, mirror or rebase this history into a public repository.

1. Review the clean tip and its included files. Set `PUBLIC_DIR` to a **new** directory outside every existing checkout. Use a private parent directory. In an operator checkout, prepare an owner-only terms file outside the tree and include every private project, client alias, host and source identifier. Keep it enabled through the export and verification. Run the following from the development root.

```sh
export PUBLIC_DIR="$HOME/second-brain-public"
export SB_PRIVATE_TERMS_FILE="$HOME/.config/second-brain/private/terms.txt"
unset SB_INTEGRATIONS_FILE SB_PROJECTS SB_PROJECT SB_DECISION_SCHEMA SB_LEGACY_SESSION_BUCKET
npm test &&
node scripts/export-oss.mjs "$PUBLIC_DIR" &&
(cd "$PUBLIC_DIR" && npm test && npm run smoke:agents)
```

The exporter rejects a dirty worktree, reads indexed blobs with Git's file modes and rescans the fresh tree. Only source files cross this boundary. Ignored databases, build outputs and Git metadata remain behind. In an exported archive, `node scripts/oss-hygiene-check.mjs` checks the filesystem. Inside Git it also checks the index, nonignored new files, and added lines in staged and unstaged diffs. A match reports a rule and location without printing the value.

The same rules apply to tests, fixtures and production files. The scanner checks common percent and string escape encodings, rejects private overlay files and permits only reviewed integration paths. Keep project names out of public receipts. For example, the [offline replay receipt](../reports/mcp-offline.json) replaces the private project with `null` and preserves the original measurements.

Use an owner-only UTF-8 file (mode `0600`, up to 256 KiB) with one literal term per line (3–256 characters). Matches are case-insensitive substrings. For a project that is also a common technical word, a line such as `project:analysis` also catches `--project analysis`, project fields and project environment assignments. Use a bare name for any term that must be blocked everywhere. An invalid or empty dictionary fails the scan. Never include it in the archive.

2. Inspect every exported file, generated reports and the license. The detector covers common key formats, private host and IP patterns, contact fields, Telegram links, local paths, SQLite headers, private artifacts, links and binary data. A scanner cannot identify every human name, secret or inference from free text. Review the corpus license and aggregates manually. Keep real questions and third-party datasets out of the export.
3. Only after explicit publication approval, open a **new shell** in the export. Set `GITHUB_OWNER` to the approved GitHub owner. Check the authenticated GitHub CLI account, visibility and intended public commit identity. Use a verified public or GitHub-provided no-reply address. The commands below create a single new root commit. Stop if the destination already exists, the identity is wrong, or any check fails.

```sh
set -eu
cd "$PUBLIC_DIR"
test ! -e .git
if git rev-parse --is-inside-work-tree >/dev/null 2>&1
then
  exit 1
fi
git init -b main
git config user.name "Second Brain Contributors"
git config user.email "$PUBLIC_COMMIT_EMAIL"
git add -- .
node scripts/oss-hygiene-check.mjs
git diff --cached --stat
git commit -m "Release Second Brain v4"
test "$(git rev-list --count HEAD)" = 1
test -z "$(git status --porcelain)"
gh repo create "$GITHUB_OWNER/second-brain" --public --source=. --remote=origin --push
```

Never run this block in a development worktree. Subsequent releases should be reviewed changes against this clean public lineage. The MIT license covers the source distribution and the synthetic fixtures. Source material brought in by an operator retains its own terms.
