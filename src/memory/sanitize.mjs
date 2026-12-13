// Keep this module free of database, network and process imports. Redact before truncating.
import { publicReference } from "./policy.mjs";

// Start once per identifier, even for long runs of hyphenated or underscored words.
export const credentialName = /(?<![\w-])(?:[\w-]*(?:api[_-]?(?:key|hash)|(?:access|refresh|bot)[_-]?token)|(?:[\w-]*[_-])?(?:token|key|passw(?:or)?d|pwd)|(?=[\w-]*secret)[\w-]+)/i;
const assignment = new RegExp(credentialName.source + String.raw`["']?\s*[:=]\s*(?:"(?:[^"\\]|\\[\s\S])*(?:"|\\?$)|'(?:[^'\\]|\\[\s\S])*(?:'|\\?$)|[^\s,"'}]+)`, "gi");
const patterns = [
  /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)/g,
  /\b(?:proxy-)?authorization["']?\s*[:=]\s*["']?(?:Basic|Bearer)\s+[\w.~+/=-]+/gi,
  /\bBearer\s+[A-Za-z0-9._~+/=-]{8,}/gi,
  /(?<![a-z\d+.-])[a-z][a-z\d+.-]*:\/\/[^/:\s@]+:[^/\s@]*@/gi,
  assignment,
  /(?<![A-Za-z0-9])(?:AIza|sk-|gh[pousr]_|github_pat_|glpat-|xox[baprs]-)[A-Za-z0-9_-]{12,}/g,
  /\b(?:AKIA|ASIA)[A-Z0-9]{16}\b/g,
  /\beyJ[\w-]{12,}\.[\w-]{12,}\.[\w-]{12,}/g,
  /(?<![0-9])\d{7,12}:[A-Za-z0-9_-]{20,}/g,
];

// A standalone Basic field encodes user:password. Avoid masking prose like "basic introduction".
const basic = /\bBasic\s+([a-z\d+/]+={0,2})/gi;
const localPart = /(?<![\p{L}\p{M}\p{N}_.%+'’-])[\p{L}\p{M}\p{N}_.%+'’-]+/u;
const atSign = /\s*(?:@|\[\s*at\s*\]|\(\s*at\s*\))\s*/;
// Allow a space after the first dot. Once the address has a suffix, ". "
// usually ends the sentence, so require an explicit separator for a spaced dot.
const domainStart = /[\p{L}\p{M}\p{N}_-]+\s*(?:[.。]|\[\s*dot\s*\]|\(\s*dot\s*\))\s*/u;
const domainEnd = /(?:[\p{L}\p{M}\p{N}_-]+(?:[.。]|\s+[.。]\s*|\s*(?:\[\s*dot\s*\]|\(\s*dot\s*\))\s*))*\p{L}[\p{L}\p{M}\p{N}-]+/u;
export const contactAddress = new RegExp(localPart.source + atSign.source + domainStart.source + domainEnd.source, "iu");

// International format (8–15 digits), plus domestic and unprefixed RU/BY forms.
// Require a grouped area code without "+" to avoid joining unrelated decimals.
const international = /\+(?:[\p{Zs}\t]+(?=\p{Nd}{1,3}[^\p{Nd}]))?\(?\p{Nd}(?:[\p{Zs}\t.()\p{Pd}−]*\p{Nd}){7,14}/u;
const regional = /(?:[78][\p{Zs}\t.(\p{Pd}]*\p{Nd}{3}|375[\p{Zs}\t.(\p{Pd}]*\p{Nd}{2})(?:[\p{Zs}\t.()\p{Pd}−]*\p{Nd}){7}/u;
export const contactPhone = new RegExp(/(?<![\p{L}\p{N}_])/u.source +
  "(?:" + international.source + "|" + regional.source + ")" + /(?![\p{L}\p{N}_])/u.source, "u");
const addresses = new RegExp(contactAddress, "giu");
const phones = new RegExp(contactPhone, "gu");
const privateRefs = [
  /(?:^|(?<=[^\p{L}\p{N}]))peer_[\w.-]+/giu,
  /\btg:\/\/\S+/gi,
];
const telegramLinks = /(?:https?:\/\/)?(?:t\.me|telegram\.(?:me|dog))\.?[/\\]\S+/gi;

const mask = () => "[REDACTED]";
const mark = match => "\0".repeat(match.length);
const controls = /[\p{Cf}\u0000-\u0008\u000b-\u001f\u007f-\u009f]/gu;
function redactPlain(text, replace, contacts) {
  // Match against the same input. An assignment can overlap the start of a
  // longer Basic credential or a grouped phone number. Mask their union.
  let hidden;
  function collect(pattern, accept) {
    for (const match of text.matchAll(pattern)) {
      if (accept && !accept(match)) continue;
      hidden ??= new Uint8Array(text.length);
      hidden.fill(1, match.index, match.index + match[0].length);
    }
  }
  for (const pattern of patterns) collect(pattern);
  collect(basic, ([, token]) => Buffer.from(token, "base64").includes(":"));
  if (contacts) {
    if (/@|[[(]\s*at/i.test(text)) collect(addresses);
    collect(phones);
    // Validate the parsed path too. A dot segment can hide a private route.
    collect(telegramLinks, ([link]) => !publicReference(link.replace(/^(?:https?:\/\/)?/i, "https://")));
    for (const pattern of privateRefs) collect(pattern);
  }
  if (!hidden) return text;
  let result = "", pos = 0;
  for (let start = hidden.indexOf(1); start >= 0; start = hidden.indexOf(1, pos)) {
    const end = hidden.indexOf(0, start);
    const next = end < 0 ? text.length : end;
    result += text.slice(pos, start) + replace(text.slice(start, next));
    pos = next;
  }
  return result + text.slice(pos);
}

// Match across literal spaces as well as encoded ones. Restore the original
// escapes outside masked spans, including in links that contain no private data.
function markEncoded(text, contacts) {
  const spans = [];
  let delta = 0;
  const decoded = text.replace(/[^\s<>"]+/gu, (raw, offset) => {
    if (!/%[\da-f]{2}/i.test(raw)) return raw;
    const start = offset + delta;
    let value = raw;
    for (let depth = 0; depth < 3 && /%[\da-f]{2}/i.test(value); depth++) {
      // An email local part can contain a literal percent alongside escaped bytes.
      try { value = value.replace(/(?:%[\da-f]{2})+/gi, decodeURIComponent).normalize("NFKC").replace(controls, ""); }
      catch { value = "\0"; }
    }
    if (/%[\da-f]{2}/i.test(value)) value = "\0";
    spans.push({ raw, start, end: start + value.length });
    delta += value.length - raw.length;
    return value;
  });
  const marked = redactPlain(decoded, mark, contacts);
  let result = "", pos = 0;
  for (const { raw, start, end } of spans) {
    result += marked.slice(pos, start);
    const hide = start === end ? marked[start] === "\0" : marked.slice(start, end).includes("\0");
    result += hide ? mark(raw) : raw;
    pos = end;
  }
  return result + marked.slice(pos);
}

function redactVariants(text, contacts) {
  text = text.replace(controls, "");
  const folded = text.normalize("NFKC");
  const encoded = /%[\da-f]{2}/i.test(folded);
  if (text === folded && !encoded) return redactPlain(text, mask, contacts);

  // Match the whole normalized value before removing any ASCII substring.
  // A compatibility character can expand into several characters or combine
  // with adjacent accents. Preserve the spelling of unrelated math and code.
  const marked = encoded ? markEncoded(folded, contacts) : redactPlain(folded, mark, contacts);
  if (marked === folded) return redactPlain(text, mask, contacts);
  if (text === folded) return marked.replace(/\0+/g, mask);
  let result = "", pos = 0, hidden = false;
  for (const { segment } of new Intl.Segmenter("en").segment(text)) {
    const normalized = segment.normalize("NFKC");
    if (!folded.startsWith(normalized, pos)) return mask();
    const end = pos + normalized.length;
    const hide = marked.slice(pos, end).includes("\0");
    if (!hide) result += segment;
    else if (!hidden) result += mask();
    hidden = hide;
    pos = end;
  }
  return result;
}

export function redactCredentials(text) {
  return redactVariants(text, false);
}

export function redactSecrets(text) {
  return redactVariants(text, true);
}

export function page(item, offset = 0, limit = 8192) {
  if (!item) return null;
  const safe = redactSecrets(item.text);
  if (offset > safe.length) throw Error("INVALID_OFFSET");
  let end = Math.min(offset + limit, safe.length);
  if (end < safe.length && /[\ud800-\udbff]/.test(safe[end - 1])) end--;
  const truncated = end < safe.length;
  return { ...item, text: safe.slice(offset, end), offset, truncated, next_offset: truncated ? end : null };
}
