#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${HOME}/.config/second-brain"
ENV_FILE="${ENV_DIR}/mtproto.env"
SESSION_DIR="${HOME}/.local/state/second-brain/legacy/mtproto"
DB_FILE="${HOME}/.local/state/second-brain/legacy/vault.sqlite"

mkdir -p "${ENV_DIR}" "${SESSION_DIR}"
chmod 700 "${ENV_DIR}" "${SESSION_DIR}"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "=== Read-Only MTProto Credentials Setup (my.telegram.org -> API development tools) ==="
  read -r -p "TG_API_ID: " TG_API_ID
  read -r -s -p "TG_API_HASH (hidden): " TG_API_HASH
  echo ""
  umask 077
  cat > "${ENV_FILE}" <<ENVEOF
TG_API_ID=${TG_API_ID}
TG_API_HASH=${TG_API_HASH}
ENVEOF
  chmod 600 "${ENV_FILE}"
  echo "Saved ${ENV_FILE} with chmod 600."
fi

echo "=== Ensuring vault SQLite schema is initialized ==="
node "${REPO_DIR}/bin/tg-vault.mjs" init --db "${DB_FILE}"

echo "=== Interactive Read-Only Login (Telethon, 0 write methods) ==="
"${REPO_DIR}/.venv-mtproto/bin/python" "${REPO_DIR}/src/mtproto/readonly_sync.py" \
  --env-file "${ENV_FILE}" \
  --session-file "${SESSION_DIR}/readonly" \
  --db "${DB_FILE}" \
  auth


# Run expand-folder separately with an explicit invite slug if needed.
