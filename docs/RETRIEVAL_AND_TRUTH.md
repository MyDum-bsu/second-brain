# Legacy retrieval and migration

The v3 baseline uses [runHybridQuery](../src/intelligence/extractor.mjs) over the [legacy store](../src/vault/store.mjs). It fuses FTS and cosine candidates and applies the final saved truth state. Its lifecycle labels include active, contested, superseded and archived. Query telemetry is optional. Use the [v4 harness](EXPERIMENTS_AND_EVALS.md) for a read-only comparison.

Keep the two formats separate. The old `tg-vault` client accepts an explicit `--db` and defaults to a new directory under `$XDG_STATE_HOME/second-brain/legacy`. Its `init` command is empty by default. A private copy of [the optional config](../examples/config.example.json) can supply public channel rows with `slug`, `source_kind` set to `channel`, `sync_mode` set to `http_s` and optional `tags`. Supply it via `--config`. Use the `jobs` tag for the legacy vacancy filter. Never commit that copy.

The v4 agent entry points use [the v4 reader](../src/memory/store.mjs). They expose a historical view of what the new store knows. A legacy snapshot contains only the versions the old application retained. Read [the clock rules](SECOND_BRAIN_V4_ARCHITECTURE.md) before comparing results across formats.
