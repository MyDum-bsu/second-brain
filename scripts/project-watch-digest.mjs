#!/usr/bin/env node
import { mkdir, rename, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";

export const PROJECT_WATCHLIST = Object.freeze([]);

function validateWatchlist(repos) {
  if (!Array.isArray(repos) || repos.length > 100 ||
      repos.some(repo => typeof repo !== "string" || !/^[\w-]+\/[\w-][\w.-]*$/.test(repo))) {
    throw Error("INVALID_PROJECT");
  }
  return [...new Set(repos)];
}

const GITHUB_API_ROOT = "https://api.github.com/repos";
const WINDOW_DAYS = 7;
const DAY_MS = 24 * 60 * 60 * 1000;
const CONTROL_RE = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\u202A-\u202E\u2066-\u2069]/g;

function cleanText(value, maxLength = 180) {
  return String(value ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(CONTROL_RE, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLength);
}

function escapeMarkdownText(value, maxLength = 180) {
  return cleanText(value, maxLength)
    .replace(/\\/g, "\\\\")
    .replace(/([`\[\]<>])/g, "\\$1");
}

function repoWebUrl(repo) {
  return `https://github.com/${repo}`;
}

function releaseWebUrl(repo, tag) {
  const rawTag = cleanText(tag, 120);
  if (!rawTag) return repoWebUrl(repo);
  return `${repoWebUrl(repo)}/releases/tag/${encodeURIComponent(rawTag)}`;
}

function commitWebUrl(repo, sha) {
  const cleanSha = cleanText(sha, 80);
  if (!/^[0-9a-f]{7,64}$/i.test(cleanSha)) return repoWebUrl(repo);
  return `${repoWebUrl(repo)}/commit/${cleanSha}`;
}

function isoDate(value) {
  const ms = Date.parse(value || "");
  return Number.isFinite(ms) ? new Date(ms).toISOString().slice(0, 10) : "unknown-date";
}

function cleanError(error) {
  return cleanText(error?.message || error || "unknown error", 140) || "unknown error";
}

async function fetchJson(fetchImpl, url, token, { nullOn404 = false } = {}) {
  const headers = {
    Accept: "application/vnd.github+json",
    "User-Agent": "second-brain-project-watch",
    "X-GitHub-Api-Version": "2022-11-28",
  };
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetchImpl(url, { headers });
  if (response.status === 404) {
    if (nullOn404) return null;
    throw new Error("GITHUB_API_404");
  }
  if (!response.ok) {
    const body = typeof response.text === "function" ? cleanText(await response.text(), 100) : "";
    throw new Error(`GITHUB_API_${response.status}${body ? `: ${body}` : ""}`);
  }
  return response.json();
}

async function fetchRepoWatch(repo, { fetchImpl, sinceIso, token }) {
  const encodedSince = encodeURIComponent(sinceIso);
  const releaseUrl = `${GITHUB_API_ROOT}/${repo}/releases/latest`;
  const commitsUrl = `${GITHUB_API_ROOT}/${repo}/commits?since=${encodedSince}&per_page=100`;
  const [releaseResult, commitsResult] = await Promise.allSettled([
    fetchJson(fetchImpl, releaseUrl, token, { nullOn404: true }),
    fetchJson(fetchImpl, commitsUrl, token),
  ]);

  return {
    repo,
    release: releaseResult.status === "fulfilled" ? releaseResult.value : null,
    releaseError: releaseResult.status === "rejected" ? cleanError(releaseResult.reason) : null,
    commits: commitsResult.status === "fulfilled" && Array.isArray(commitsResult.value) ? commitsResult.value : [],
    commitsError: commitsResult.status === "rejected" ? cleanError(commitsResult.reason) : null,
  };
}

export async function fetchProjectWatchSnapshot({ fetchImpl = fetch, nowMs = Date.now(), token = null, watchlist = PROJECT_WATCHLIST } = {}) {
  if (typeof fetchImpl !== "function") throw new Error("FETCH_IMPL_REQUIRED");
  const generatedAt = new Date(nowMs).toISOString();
  const sinceIso = new Date(nowMs - WINDOW_DAYS * DAY_MS).toISOString();
  const repos = await Promise.all(
    validateWatchlist(watchlist).map((repo) => fetchRepoWatch(repo, { fetchImpl, sinceIso, token }))
  );
  return { generatedAt, sinceIso, windowDays: WINDOW_DAYS, repos };
}

function renderRelease(repo, release, releaseError) {
  if (releaseError) return `Latest release: unavailable (${escapeMarkdownText(releaseError, 140)})`;
  if (!release) return "Latest release: none observed";
  const tag = cleanText(release.tag_name || release.name || "untagged", 120);
  const label = escapeMarkdownText(tag || "untagged", 120);
  const name = cleanText(release.name || "", 120);
  const suffix = name && name !== tag ? ` — ${escapeMarkdownText(name, 120)}` : "";
  return `Latest release: [${label}](${releaseWebUrl(repo, tag)}) (${isoDate(release.published_at)})${suffix}`;
}

function renderCommit(repo, item) {
  const sha = cleanText(item?.sha || "", 80);
  const shortSha = sha ? sha.slice(0, 7) : "unknown";
  const message = escapeMarkdownText(String(item?.commit?.message || "").split("\n")[0] || "untitled commit", 140);
  const author = escapeMarkdownText(item?.author?.login || item?.commit?.author?.name || "unknown", 60);
  const date = isoDate(item?.commit?.author?.date || item?.commit?.committer?.date);
  return `- [\`${shortSha}\`](${commitWebUrl(repo, sha)}) ${message} — ${author} (${date})`;
}

export function renderProjectWatchDigest(snapshot) {
  const lines = [
    "# Project Watch Digest",
    "",
    `> Generated: \`${snapshot.generatedAt}\` · Window: \`${snapshot.sinceIso}\` → \`${snapshot.generatedAt}\` · Repositories: \`${snapshot.repos.length}\``,
    "",
  ];

  for (const entry of snapshot.repos) {
    lines.push(`## [${entry.repo}](${repoWebUrl(entry.repo)})`, "");
    lines.push(renderRelease(entry.repo, entry.release, entry.releaseError));
    if (entry.commitsError) {
      lines.push(`7-day commits: unavailable (${escapeMarkdownText(entry.commitsError, 140)})`);
    } else {
      const commitCount = entry.commits.length >= 100 ? "100+" : String(entry.commits.length);
      lines.push(`7-day commits: ${commitCount}`);
      if (entry.commits.length === 0) {
        lines.push("", "- No commits in this window.");
      } else {
        lines.push("");
        for (const commit of entry.commits) lines.push(renderCommit(entry.repo, commit));
      }
    }
    lines.push("");
  }

  return lines.join("\n").trimEnd();
}

export async function generateProjectWatchDigest({ fetchImpl = fetch, nowMs = Date.now(), token = null, watchlist = PROJECT_WATCHLIST } = {}) {
  const snapshot = await fetchProjectWatchSnapshot({ fetchImpl, nowMs, token, watchlist });
  return renderProjectWatchDigest(snapshot);
}

function parseCliArgs(argv) {
  const args = { out: null, help: false };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--out") {
      args.out = argv[i + 1] || null;
      i += 1;
    } else if (argv[i] === "--help" || argv[i] === "-h") {
      args.help = true;
    } else {
      throw new Error(`UNKNOWN_ARG:${argv[i]}`);
    }
  }
  return args;
}

export async function main(argv = process.argv.slice(2), env = process.env) {
  const args = parseCliArgs(argv);
  if (args.help) {
    console.log("Usage: node scripts/project-watch-digest.mjs [--out <digest.md>]");
    return;
  }
  const watchlist = validateWatchlist((env.SB_WATCH_REPOS || "").split(",").map(s => s.trim()).filter(Boolean));
  const markdown = await generateProjectWatchDigest({ watchlist, token: env.GITHUB_TOKEN || env.GH_TOKEN || null });
  if (!args.out) {
    console.log(markdown);
    return;
  }
  const outPath = resolve(args.out);
  await mkdir(dirname(outPath), { recursive: true });
  const tmpPath = `${outPath}.tmp-${process.pid}`;
  await writeFile(tmpPath, `${markdown}\n`, "utf8");
  await rename(tmpPath, outPath);
  console.log(JSON.stringify({ ok: true, out: outPath, repos: watchlist.length }));
}

const invokedAsScript = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (invokedAsScript) {
  main().catch((err) => {
    console.error(err?.stack || String(err));
    process.exit(1);
  });
}
