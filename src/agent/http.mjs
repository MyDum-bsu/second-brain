import { randomUUID, timingSafeEqual } from "node:crypto";
import { createServer } from "node:http";
import { rpcSession, failure, parseError, META, MAX_BYTES, LEGACY } from "./rpc.mjs";
import { integer } from "../memory/policy.mjs";

export function checkListener(port, token) {
  integer(port, 1, 65535, "PORT");
  if (typeof token !== "string" || !/^[A-Za-z0-9._~+/-]{32,512}={0,2}$/.test(token)) throw Error("INVALID_MCP_TOKEN");
}

function decodeName(value) {
  if (typeof value !== "string" || !value.startsWith("=?base64?")) return value;
  const match = /^=\?base64\?([A-Za-z0-9+/]+={0,2})\?=$/.exec(value);
  if (!match) return null;
  const bytes = Buffer.from(match[1], "base64");
  return bytes.toString("base64") === match[1] ? bytes.toString("utf8") : null;
}

// A loopback-only Streamable HTTP endpoint. Modern requests are stateless.
// Legacy clients get an expiring session for initialization, never for authorization.
export function httpBridge({ tools, port, token }) {
  checkListener(port, token);
  const secret = Buffer.from("Bearer " + token);
  const host = "127.0.0.1:" + port;
  const sessions = new Map();
  const response = (status, body, headers = {}) => ({ status, body, headers: { "cache-control": "no-store", ...headers } });
  return async function route({ method, url, headers: h, body }) {
    if (h.host !== host || (h.origin !== undefined && h.origin !== "http://" + host)) return response(403);
    const auth = Buffer.from(h.authorization ?? "");
    if (auth.length !== secret.length || !timingSafeEqual(auth, secret)) return response(401, undefined, { "www-authenticate": "Bearer" });
    if (url !== "/mcp") return response(404);
    const now = Date.now();
    for (const [key, session] of sessions) if (session.until < now) sessions.delete(key);
    const id = h["mcp-session-id"];
    if (method === "DELETE") return response(sessions.delete(id) ? 204 : 404);
    if (method !== "POST") return response(405, undefined, { allow: "POST, DELETE" });
    const types = (h.accept ?? "").split(",").map(x => x.split(";")[0].trim().toLowerCase());
    if (!types.includes("application/json") || !types.includes("text/event-stream")) return response(406);
    if (!/^application\/json(?:\s*;|$)/i.test(h["content-type"] ?? "")) return response(415);
    if (Number(h["content-length"]) > MAX_BYTES) return response(413);
    let req;
    try {
      const chunks = [];
      let size = 0;
      for await (const chunk of body) {
        size += chunk.byteLength;
        if (size > MAX_BYTES) return response(413);
        chunks.push(chunk);
      }
      req = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks)));
    } catch { return response(400, parseError()); }
    if (!req || typeof req.method !== "string") return response(400, failure(null, -32600, "Invalid Request"));
    const requested = req.params?._meta?.[META + "protocolVersion"];
    const version = h["mcp-protocol-version"];
    const modern = requested !== undefined || req.method === "server/discover" ||
      (version !== undefined && !LEGACY.includes(version) && !id);
    if (modern) {
      const named = ["tools/call", "resources/read", "prompts/get"].includes(req.method);
      const expected = req.method === "resources/read" ? req.params?.uri : req.params?.name;
      if (!version || version !== requested || h["mcp-method"] !== req.method
        || (named && (typeof expected !== "string" || decodeName(h["mcp-name"]) !== expected))) {
        return response(400, failure(req.id, -32020, "Header mismatch"));
      }
      const reply = await rpcSession(tools).handle(req);
      if (!reply) return response(202);
      return response(reply.error?.code === -32601 ? 404 : reply.error ? 400 : 200, reply);
    }
    if (req.method === "initialize") {
      if (id) return response(400);
      if (sessions.size >= 64) return response(429);
      const session = rpcSession(tools);
      const reply = await session.handle(req);
      if (!reply || reply.error) return response(400, reply);
      const key = randomUUID();
      sessions.set(key, { session, until: now + 1_800_000 });
      return response(200, reply, { "mcp-session-id": key });
    }
    if (!id) return response(400);
    const record = sessions.get(id);
    if (!record) return response(404);
    if (version && version !== record.session.version) return response(400);
    record.until = now + 1_800_000;
    const reply = await record.session.handle(req);
    return reply ? response(200, reply) : response(202);
  };
}

export function serveHttp(options) {
  const handle = httpBridge(options);
  const server = createServer({ requestTimeout: 10_000, headersTimeout: 5_000 }, async (req, res) => {
    try {
      const reply = await handle({ method: req.method, url: req.url, headers: req.headers, body: req.iterator({ destroyOnReturn: false }) });
      req.resume();
      if (res.destroyed) return;
      if (reply.body) res.setHeader("content-type", "application/json; charset=utf-8");
      res.writeHead(reply.status, reply.headers);
      res.end(reply.body ? JSON.stringify(reply.body) : undefined);
    } catch { if (!res.headersSent) res.writeHead(500); res.end(); }
  });
  server.maxConnections = 64;
  server.listen(options.port, "127.0.0.1");
  return server;
}
