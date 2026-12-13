import { homedir } from "node:os";
import { join } from "node:path";

// Keep legacy tools separate from both the production source and the v4 store.
export function legacyPath(...parts) {
  const state = process.env.XDG_STATE_HOME || join(homedir(), ".local", "state");
  return join(process.env.SB_LEGACY_HOME || join(state, "second-brain", "legacy"), ...parts);
}
