# Import contracts

Use `node bin/sb.mjs ingest --connector NAME --input FILE --project PROJECT`. The default project is `shared`. Add named projects to [`SB_PROJECTS`](AGENT_INTEGRATION.md#select-a-scope) before ingesting their data. A batch is atomic. Validate the receipt's `inserted` and `unchanged` counts. Keep raw inputs separate from this tree.

## JSONL

The most direct import is a UTF-8 file with one object per line. These two rows describe a decision and the research it depends on.

```jsonl
{"id":"study-1","layer":"episodic","kind":"paper","source":"science","event_time":"2026-03-10","text":"A tiled scan reduced peak memory in the lab.","entities":[{"type":"concept","name":"Tiled scan"}]}
{"id":"choice-1","layer":"decision","kind":"adr","source":"architecture","event_time":"2026-03-15","text":"Use a tiled scan for the offline index.","authority":"primary","claim_key":"index.method","value":"tiled","edges":[{"relation":"depends_on","to":"study-1"}]}
```

The vocabulary and defaults are in [the schema guide](SECOND_BRAIN_V4_ARCHITECTURE.md). Only use `primary` for authority you have established independently. Use explicit publication and availability dates for late imports. A connector cannot mark text executable or change the chosen project.

## Source formats

Unless noted below a file may contain one JSON object, an array or a `.jsonl` stream. Use a trusted export path. The default file budget is 32 MiB. Pass `--observed-at` to date a connector observation when the input omits its availability. Native JSONL carries its own clocks. Remote fetches use the retrieval time for first observation.

| Connector | Required content | Result |
|---|---|---|
| `telegram` | Public `slug` or `--channel`, positive `msg_id`, `posted_at` and `raw_text`. A public listing HTML snapshot requires `--channel`. | An immutable post per message and content hash. Author metadata is omitted. |
| `shad` | A common `id`, `course`, `event_time` and `type`. A `video` has a YouTube `url` and `segments` with `start_sec` and `text`. A `repo` uses an owner/repo ID, a relative `path`, `text` and preferably an immutable `revision`. A `handbook` needs `section` and `text`. | Time-linked lecture segments, repository files and handbook sections with course context. Prepare transcripts separately. |
| `optimization` | A single E6b export as below. | Foundational semantic nodes with typed prerequisites. |
| `agent-catalog` | A reviewed directory containing `SKILL.md`, `PLAYBOOK.md`, `POSTMORTEM.md`, Markdown directly beneath `playbooks` or `tool-deltas.jsonl`. | Versioned procedures. Hidden entries are skipped, symbolic links rejected. Files are read as data. |
| `tool-deltas` | `tool`, `capability`, `before`, `after`, `timestamp` and optional `id`. | A primary procedural claim for a tool/capability pair. |
| `recallsvc` | An object with `ok: true` and `results`. Each excerpt has `project`, `session_id`, `message_id`, `created_at`, `role` and `snippet`. | Only user and assistant excerpts for explicitly approved sessions. Machine paths and extra fields are dropped. |
| `decision-ledger` | Approved `owner-decision.v1` rows, described below. | Primary decisions with explicit supersession links. |
| `arxiv` | An Atom response or rows with `id`, `title`, `summary` and `published`. | A paper with a version-aware reference. Prefer versioned IDs. |
| `github` | API metadata with `full_name`, `private: false`, `updated_at` and optional `description`. | A public repository observation per update. |
| `science-radar` | Mixed public paper and repository rows with `type` set to `arxiv` or `github`. | One batch for both corpora. |

### Optimization graph

```json
{
  "version": "E6b",
  "course": "Convex analysis",
  "event_time": "2026-01-12",
  "nodes": [
    {"id":"convexity","type":"definition","title":"Convexity","text":"Every chord bounds the function above."},
    {"id":"bound","type":"theorem","title":"Jensen bound","text":"A convex function of a mean is bounded by the mean of the function.","depends_on":["convexity"]}
  ],
  "edges": [{"from":"convexity","type":"supports","to":"bound"}]
}
```

This is the E6b interchange contract exercised by the offline tests. Map a native library to this export before ingest. Every link must resolve inside the graph. Publish a changed node under a fresh ID.

### Session and decision bridges

Use one `--approve ID` for each session or decision, including every predecessor. Both bridges require a named project. Never forward an unrestricted session export. The approval list is an operator input, separate from the file.

```sh
export SB_PROJECTS="research"
node bin/sb.mjs ingest --connector recallsvc --project research \
  --input "$SESSION_EXPORT" --approve "$SESSION_ID"
node bin/sb.mjs ingest --connector decision-ledger --project research \
  --input "$LEDGER_EXPORT" --approve "$PREVIOUS_ID" --approve "$DECISION_ID"
```

A ledger row has `schema`, `id`, `scope` equal to `project:PROJECT`, `status`, `timestamp`, `rule` and `sha256`. For an existing namespaced ledger, pin the exact schema in the private environment, for example `SB_DECISION_SCHEMA=example.owner-decision.v1`. The connector accepts only the selected schema. An active replacement includes `supersedes`. A row marked `superseded` must have a replacement in the batch. Compute SHA-256 over canonical JSON without the `sha256` property, with recursively sorted keys, preserved array order and no extra spaces. This detects accidental edits. It cannot authenticate the author.

## Explicit network access

Only `--allow-network` with no input path enables a connector fetch. Supported combinations are `telegram --channel NAME`, `arxiv --query TERMS`, `github --repo ORG/REPO` and `recallsvc --project PROJECT --query TERMS --approve ID`. They request one public listing, feed or metadata response at a time. Responses are limited to 8 MiB and ten seconds. Redirects fail closed. Set `SB_RECALL_URL` to the trusted service origin and `SB_RECALL_TOKEN` through a secret manager. The recall adapter issues a scoped FTS search at `/api/search`. Use HTTPS or local IPv4 loopback.

Legacy collectors are separate operator programs. Their optional Python, media, model or archive dependencies are outside the Node engine. Configure public catalogs with `SB_SHAD_CATALOG` (a JSON array of GitHub or GitLab repository URLs), `SB_SHAD_ARCHIVE_ROOT` and `SB_SHAD_KNOWLEDGE_ROOT`. Legacy source preferences come from `SB_TRUSTED_CHANNELS`, `SB_PREFERRED_AUTHORS` and `SB_WATCH_REPOS` as comma-separated values. Set `SB_BRIEF_EXCLUDE` to comma-separated literal phrases to omit matching channel and discussion posts from the morning brief. Configure only the utilities you intend to run.
