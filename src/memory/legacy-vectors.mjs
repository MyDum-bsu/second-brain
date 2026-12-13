import { buildCardSearchText, decodeEmbeddingVector } from "../vault/store.mjs";
import { lectureText, sectionText } from "../vault/lecture-text.mjs";
import { hash } from "./policy.mjs";

// Rebuild old search headers in memory only. Neither paths nor author fields
// from these headers belong in the migration receipt.
export function lectureContext(text) {
  const meta = Object.create(null);
  for (const line of text.split("\n", 10)) {
    const entry = line.match(/^(course|lecturer|duration_sec|gdrive_video_path): (.*)$/);
    if (!entry) continue;
    try { meta[entry[1]] = JSON.parse(entry[2]); } catch { return; }
  }
  const { course, lecturer, duration_sec: seconds, gdrive_video_path: path } = meta;
  const topic = text.match(/^# (.+)$/m)?.[1];
  if (![topic, path, course, lecturer].every(v => typeof v === "string" && v)
      || !Number.isSafeInteger(seconds) || seconds < 0) return;
  const duration = [Math.floor(seconds / 60), seconds % 60].map(v => String(v).padStart(2, "0")).join(":");
  const tags = text.trimEnd().split("\n").at(-1).split(" · ").map(t => t.slice(1, -1));
  return { topic, path, course, lecturer, duration, tags };
}

function sectionMatches(digest, c, context) {
  const range = c.concrete_mechanism?.match(/\[(\d+:\d\d–\d+:\d\d)\]$/)?.[1];
  const suffix = `Видео: ${context.path} [${range}]`;
  if (!range || !c.concrete_mechanism.endsWith(suffix)) return false;
  let tags;
  try { tags = JSON.parse(c.career_tracks_json); } catch { return false; }
  if (!Array.isArray(tags) || !tags.every(t => typeof t === "string")) return false;
  const block = { mmss_range: range, interview_tags: tags, verbatim_quote: c.verbatim_quote,
    concrete_mechanism: c.concrete_mechanism.slice(0, -suffix.length).trim(), why_it_matters: c.why_it_matters };
  if (digest === hash(sectionText(context, c.title, block))) return true;
  // The old writer filled empty quotes with the title after computing the embedding text.
  return c.title?.endsWith(`] ${c.verbatim_quote} (${context.lecturer})`)
    && digest === hash(sectionText(context, c.title, { ...block, verbatim_quote: "" }));
}

function matches(digest, kind, doc, context) {
  if (!/^[0-9a-f]{64}$/.test(digest)) return false;
  if (kind === "card") {
    return digest === hash(buildCardSearchText(doc)) || (context && sectionMatches(digest, doc, context));
  }
  // Vault backfills used the content stamp. The course importer hashed the raw text.
  return doc.content_sha256 === digest || hash(doc.raw_text) === digest
    || (context && hash(lectureText(context, doc.raw_text.trimEnd() + "\n")) === digest);
}

export function legacyVectors(db, receipt) {
  const read = db.prepare("SELECT * FROM vault_embeddings WHERE entity_key=?");
  return (id, doc, context) => {
    const row = read.get(id);
    if (!row) return;
    const colon = id.indexOf(":"), kind = id.slice(0, colon);
    if (("doc_kind" in row && row.doc_kind !== kind) || ("doc_pk" in row && String(row.doc_pk) !== id.slice(colon + 1))
        || ("content_sha256" in row && !matches(row.content_sha256, kind, doc, context))) {
      receipt.excluded.vectors++;
      return;
    }
    const values = decodeEmbeddingVector(row.vector_f32, row.dims);
    if (!values || row.dims !== values.length) throw Error("INVALID_LEGACY_VECTOR");
    if (!("content_sha256" in row)) receipt.unversioned_vectors++;
    receipt.vectors++;
    return { model: row.model, values };
  };
}
