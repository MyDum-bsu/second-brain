// Build negative parser inputs from synthetic IDs. Never use a real chat.
export function messageRef(peer, message) {
  return ["https://t.me", "c", peer, message].join("/");
}
