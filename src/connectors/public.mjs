import { parseChannelListingHtml, decodeHtmlEntities } from "../telegram-harvester/public-http.mjs";
import { clean, hash, identifier, integer, publicReference } from "../memory/policy.mjs";
import { channelName, list, repoName, requirePublic, stableId, stamp } from "./common.mjs";

export function telegram(data, opts) {
  if (typeof data === "string") data = parseChannelListingHtml(data, channelName(opts.channel)).posts;
  return list(data).map(row => {
    requirePublic(row, opts.project);
    const slug = channelName(row.slug ?? opts.channel);
    if (opts.channel && slug.toLowerCase() !== opts.channel.toLowerCase()) throw Error("CHANNEL_MISMATCH");
    const msg = integer(row.msg_id, 1, Number.MAX_SAFE_INTEGER, "MESSAGE_ID");
    const ref = `https://t.me/${slug}/${msg}`;
    if (row.permalink && row.permalink !== ref) throw Error("CHANNEL_REF_MISMATCH");
    const text = clean(row.raw_text ?? row.text, 100_000, true);
    return { id: stableId(opts.project, "telegram", ref + ":" + hash(text)), ref, source: slug, text,
      layer: "episodic", kind: "post", ...stamp(row, row.posted_at ?? row.event_time, opts) };
  });
}

export function shad(data, opts) {
  return list(data).flatMap(row => {
    requirePublic(row, opts.project);
    const course = clean(row.course, 150, true);
    const id = identifier(row.id);
    const base = { ...stamp(row, row.event_time, opts), layer: "episodic", kind: row.type,
      source: "shad", title: row.title ?? course, entities: [{ type: "course", name: course }] };
    if (row.type === "video") {
      const url = new URL(row.url);
      if (url.protocol !== "https:" || !["youtube.com", "www.youtube.com", "youtu.be"].includes(url.hostname)
          || url.username || url.password || url.port) throw Error("VIDEO_URL");
      if (!Array.isArray(row.segments) || !row.segments.length) throw Error("INVALID_SEGMENTS");
      return row.segments.map(segment => {
        requirePublic(segment, opts.project);
        const start = integer(segment.start_sec, 0, 86400, "VIDEO_OFFSET");
        url.searchParams.set("t", String(start));
        return { ...base, id: stableId(opts.project, "video", id + ":" + start),
          ref: url.href, text: segment.text, search_context: course + " " + start + "s" };
      });
    }
    if (row.type === "repo") {
      const repo = repoName(id), path = row.path;
      if (!path || typeof path !== "string" || path.startsWith("/") || /[\\?#]/.test(path) ||
        path.split("/").some(p => !p || p === ".." || p === ".")) throw Error("INVALID_FILE_PATH");
      const ref = `https://github.com/${repo}/blob/${identifier(row.revision ?? "HEAD")}/${path.split("/").map(encodeURIComponent).join("/")}`;
      return [{ ...base, id: stableId(opts.project, "repo", ref + ":" + hash(row.text)), ref, text: row.text,
        search_context: course + " " + path, entities: [...base.entities, { type: "repo", name: repo }] }];
    }
    if (row.type !== "handbook") throw Error("INVALID_SHAD_TYPE");
    const section = clean(row.section, 512, true);
    return [{ ...base, id: stableId(opts.project, "handbook", JSON.stringify([id, section, row.text])),
      ref: row.url ?? id, text: row.text, search_context: course + " " + section }];
  });
}

function atomRows(atom) {
  if (/<!DOCTYPE|<!ENTITY/i.test(atom)) throw Error("UNSAFE_ATOM");
  const rows = [];
  for (const m of atom.matchAll(/<entry(?:\s[^>]*)?>([\s\S]*?)<\/entry>/gi)) {
    const tag = key => decodeHtmlEntities(m[1].match(new RegExp("<" + key + "[^>]*>([\\s\\S]*?)</" + key + ">", "i"))?.[1] ?? "").trim();
    rows.push({ id: tag("id"), title: tag("title"), published: tag("published"), summary: tag("summary") });
  }
  if (!rows.length) throw Error("EMPTY_ATOM_FEED");
  return rows;
}

export function science(data, opts) {
  const rows = opts.name === "arxiv" && typeof data === "string" ? atomRows(data) : list(data);
  return rows.map(row => {
    requirePublic(row, opts.project);
    const type = opts.name === "science-radar" ? row.type : opts.name;
    if (type === "github") {
      if (row.private !== false || (row.visibility && row.visibility !== "public")) throw Error("GITHUB_NOT_PUBLIC");
      const name = repoName(row.full_name);
      if (opts.repo && name.toLowerCase() !== opts.repo.toLowerCase()) throw Error("REPO_MISMATCH");
      const time = stamp(row, row.updated_at ?? row.event_time, opts);
      return { id: stableId(opts.project, type, name + ":" + time.event_time), source: type, title: name,
        ref: "https://github.com/" + name, text: row.description ?? name, kind: "repo", layer: "episodic",
        ...time, entities: [{ type: "repo", name }] };
    }
    if (type !== "arxiv") throw Error("INVALID_SCIENCE_TYPE");
    const id = String(row.id).replace(/^https?:\/\/arxiv\.org\/abs\//, "");
    if (!/^\d{4}\.\d{4,5}(?:v[1-9]\d*)?$/.test(id)) throw Error("INVALID_PAPER");
    const title = clean(row.title, 1024, true);
    return { id: stableId(opts.project, type, id), source: type, ref: "https://arxiv.org/abs/" + id,
      title, text: row.summary, kind: "paper", layer: "episodic", ...stamp(row, row.published, opts),
      entities: [{ type: "paper", name: id }] };
  });
}

export function optimization(data, opts) {
  requirePublic(data, opts.project);
  if (data.version !== "E6b" || !Array.isArray(data.nodes)) throw Error("OPTIMIZATION_VERSION");
  const key = raw => stableId(opts.project, "optimization", identifier(raw));
  const edges = new Map();
  for (const node of data.nodes) {
    requirePublic(node, opts.project);
    if (edges.has(node.id)) throw Error("DUPLICATE_NODE");
    edges.set(node.id, (node.depends_on ?? []).map(to => ({ relation: "depends_on", to: key(to) })));
  }
  for (const edge of data.edges ?? []) {
    requirePublic(edge, opts.project);
    if (!edges.has(edge.from) || !edges.has(edge.to)) throw Error("MISSING_EDGE_NODE");
    edges.get(edge.from).push({ relation: edge.type, to: key(edge.to) });
  }
  return data.nodes.map(node => {
    if (!publicReference(node.id)) throw Error("NODE_SCOPE");
    if ((node.depends_on ?? []).some(id => !edges.has(id))) throw Error("MISSING_EDGE_NODE");
    return { id: key(node.id), ref: node.ref ?? "optimization:" + node.id,
      layer: "semantic", kind: node.type, volatility: "foundational", source: "optimization",
      title: node.title ?? node.id, text: node.text, search_context: [data.course, node.section, node.type].filter(Boolean).join(" "),
      ...stamp(node, node.event_time ?? data.event_time, opts),
      entities: [{ type: "concept", name: node.title ?? node.id }, { type: "course", name: data.course ?? "Optimization" }],
      edges: edges.get(node.id) };
  });
}
