# Second Brain contributor guide

- Read `CHARTER.md` before coding. In a managed checkout also read the local preferences file at `$SB_OWNER_TASTE` or the operator's default `owner-taste.md` location when present. Never include the file or its contents in a release.
- Use Node 22 built-ins only. Keep the engine free of external npm dependencies.
- Start with a failing deterministic test in `tests/*.test.mjs`. Use isolated temporary databases, injected fetch functions and no live network in tests.
- Run `npm test` before committing. It includes the synthetic benchmark and the release scan.
- Keep local data, raw logs and generated client configurations outside the checkout.
- Never publish a private development history. Follow the [release plan](docs/CUTOVER_AND_OPEN_SOURCE_PLAN.md) with owner approval.
