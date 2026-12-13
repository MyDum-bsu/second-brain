import { render } from "./render.mjs";

// role must come from the host's authenticated session, never a tool argument.
// Use only at the provider's ACP session boundary. A guest does not inherit this server.
export function ownerServers(existing, { db, client, role, preload = false }) {
  const other = existing.filter(server => server.name !== "second-brain");
  if (role !== "owner") return other;
  const config = render(client, { db, preload });
  let mcpServers;
  try { ({ mcpServers } = JSON.parse(config)); }
  catch { throw Error("INVALID_ACP_PROFILE"); }
  if (!Array.isArray(mcpServers)) throw Error("INVALID_ACP_PROFILE");
  return [...other, ...mcpServers];
}
