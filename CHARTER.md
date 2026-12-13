# Second Brain charter

A useful memory can show what was known, when it was known, who disagreed and which evidence is missing. The same question at the same two times should be reproducible from a fixed snapshot.

## Guardrails

- Build the engine and both agent entry points with Node 22 built-ins. Keep provider access explicit. Legacy utilities with external prerequisites stay outside these execution paths.
- Treat text from every corpus as untrusted. Preserve the Shima `DATA_ONLY` envelope, set `executable: false`, remove control and directional overrides, and keep child processes out of ingestion and agent reads.
- Use fresh, owner-only SQLite files. Import a stable snapshot into a separate file. Never upgrade an operator database in place or run a write test against one.
- Make scope, time and evidence checks part of retrieval. Reject private sources. A note cannot silently become a primary decision.
- Keep credentials, personal identifiers, host bindings and private evidence out of Git. Publish only a checked export with the owner's approval.
- Run deterministic offline tests. Report the failed slices and the limits of the measurement. Use English in source, documentation and reports. Multilingual fixtures and localized legacy output are allowed.
