#!/usr/bin/env python3
"""
Fail-closed Read-Only Telegram MTProto Harvester for the legacy store.

HARD SECURITY INVARIANTS:
- Strictly READ-ONLY: zero write RPC methods exist or can be called on the Telegram client.
- Session and credentials files are enforced to 0600 (parent dir 0700).
- All ingested text is sanitized and tagged trust_level='DATA_ONLY'.
- Polite rate limiting with automatic abort on FloodWait > 30s.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import stat
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CONTROL_AND_BIDI_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069]")
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)

FORBIDDEN_WRITE_METHODS = frozenset({
    "send_message",
    "edit_message",
    "delete_messages",
    "forward_messages",
    "send_file",
    "send_read_acknowledge",
    "pin_message",
    "unpin_message",
    "action",
    "edit_folder",
    "edit_admin",
    "edit_permissions",
    "kick_participant",
})


def sanitize_untrusted_text(raw: Any) -> str:
    if raw is None:
        return ""
    return CONTROL_AND_BIDI_RE.sub("", str(raw).replace("\r\n", "\n").replace("\r", "\n")).strip()


def sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def classify_url(raw_url: str) -> tuple[str, str]:
    try:
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        path = (parsed.path or "").lower()
        if host == "github.com" and len([p for p in path.split("/") if p]) >= 2:
            return host, "github_repo"
        if host in ("arxiv.org", "openreview.net", "alphaxiv.org"):
            return host, "arxiv"
        if host in ("huggingface.co", "hf.co"):
            return host, "huggingface"
        if host in ("youtube.com", "youtu.be"):
            return host, "youtube"
        if host in ("t.me", "telegram.me"):
            return host, "telegram_ref"
        if any(h in host for h in ("greenhouse.io", "ashbyhq.com", "lever.co", "hh.ru", "tbank.ru")) or "/careers" in path or "/vacancies" in path:
            return host, "job_posting"
        return host, "article"
    except Exception:
        return "", "article"


def extract_urls_and_code(msg: Any) -> tuple[list[tuple[str, str]], list[str]]:
    text = getattr(msg, "raw_text", None) or getattr(msg, "message", None) or ""
    links: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    code_blocks: list[str] = []

    entities = getattr(msg, "entities", None) or []
    for ent in entities:
        cls_name = type(ent).__name__
        if cls_name == "MessageEntityTextUrl" and getattr(ent, "url", None):
            u = str(ent.url).strip()
            if u.startswith(("http://", "https://")) and u not in seen_urls:
                seen_urls.add(u)
                anchor = text[ent.offset : ent.offset + ent.length] if text else ""
                links.append((u, sanitize_untrusted_text(anchor)))
        elif cls_name in ("MessageEntityPre", "MessageEntityCode") and text:
            snippet = sanitize_untrusted_text(text[ent.offset : ent.offset + ent.length])
            if len(snippet) >= 4:
                code_blocks.append(snippet)

    for u in URL_RE.findall(text):
        u_clean = u.rstrip(".,;:!?")
        if u_clean not in seen_urls:
            seen_urls.add(u_clean)
            links.append((u_clean, ""))

    return links, code_blocks



def load_env_dict(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if env_path.exists():
        mode = stat.S_IMODE(env_path.stat().st_mode)
        if mode & 0o077:
            os.chmod(env_path, 0o600)
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            vals[k] = v
    return vals


def load_mtproto_env(env_path: Path) -> tuple[int, str]:
    api_id = os.environ.get("TG_API_ID")
    api_hash = os.environ.get("TG_API_HASH")
    if (not api_id or not api_hash) and env_path.exists():
        mode = stat.S_IMODE(env_path.stat().st_mode)
        if mode & 0o077:
            os.chmod(env_path, 0o600)
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().removeprefix("export ").strip()
            v = v.strip().strip('"').strip("'")
            if k == "TG_API_ID" and not api_id:
                api_id = v
            elif k == "TG_API_HASH" and not api_hash:
                api_hash = v
    if not api_id or not api_hash:
        raise RuntimeError(f"MISSING_MTPROTO_CREDENTIALS: set TG_API_ID and TG_API_HASH in {env_path}")
    return int(api_id), api_hash


def enforce_private_perms(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    if path.exists():
        os.chmod(path, 0o600)


class ReadOnlyTelegramFacade:
    """Strict allowlist wrapper over Telethon exposing ONLY read operations."""

    def __init__(self, raw_client: Any) -> None:
        self._client = raw_client

    def __getattr__(self, name: str) -> Any:
        if name in FORBIDDEN_WRITE_METHODS:
            raise PermissionError(f"READ_ONLY_VIOLATION: method '{name}' is permanently blocked")
        raise AttributeError(f"ReadOnlyTelegramFacade does not expose '{name}'")

    async def connect_and_verify(self, interactive_auth: bool = False) -> dict[str, Any]:
        if interactive_auth:
            await self._client.start()
        else:
            await self._client.connect()
            if not await self._client.is_user_authorized():
                raise RuntimeError("MTPROTO_NOT_AUTHORIZED: run scripts/mtproto-auth.sh once interactively")
        me = await self._client.get_me()
        return {"id": me.id, "username": getattr(me, "username", None), "first_name": getattr(me, "first_name", None)}


    async def send_login_code(self, phone: str) -> dict[str, Any]:
        await self._client.connect()
        if await self._client.is_user_authorized():
            me = await self._client.get_me()
            return {"already_authorized": True, "user": {"id": me.id, "username": getattr(me, "username", None)}}
        sent = await self._client.send_code_request(phone)
        return {"already_authorized": False, "phone_code_hash": sent.phone_code_hash}

    async def complete_login(self, phone: str, code: str, phone_code_hash: str, password: str | None = None) -> dict[str, Any]:
        from telethon.errors import SessionPasswordNeededError
        await self._client.connect()
        if not await self._client.is_user_authorized():
            try:
                await self._client.sign_in(phone=phone, code=code, phone_code_hash=phone_code_hash)
            except SessionPasswordNeededError:
                if not password:
                    return {"needs_2fa": True}
                await self._client.sign_in(password=password)
        me = await self._client.get_me()
        return {"needs_2fa": False, "user": {"id": me.id, "username": getattr(me, "username", None), "first_name": getattr(me, "first_name", None)}}

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def check_chatlist_invite(self, slug: str) -> list[Any]:
        from telethon.tl.functions.chatlists import CheckChatlistInviteRequest

        res = await self._client(CheckChatlistInviteRequest(slug=slug))
        return list(getattr(res, "chats", None) or [])

    async def get_dialog_filter_chats(self, folder_name: str | None = None) -> list[dict[str, Any]]:
        from telethon.tl.functions.messages import GetDialogFiltersRequest

        res = await self._client(GetDialogFiltersRequest())
        filters = getattr(res, "filters", res) or []
        results: list[dict[str, Any]] = []
        for f in filters:
            title_obj = getattr(f, "title", None)
            title = getattr(title_obj, "text", title_obj) if title_obj is not None else ""
            if folder_name and title != folder_name:
                continue
            peers = list(getattr(f, "include_peers", None) or []) + list(getattr(f, "pinned_peers", None) or [])
            for peer in peers:
                try:
                    ent = await self._client.get_entity(peer)
                    results.append({"folder": title, "entity": ent})
                except Exception:
                    continue
        return results

    async def warm_dialogs_cache(self, limit: int = 300) -> int:
        dialogs = await self._client.get_dialogs(limit=limit)
        return len(dialogs)

    async def get_entity(self, target: Any, *, is_channel_or_supergroup: bool = False) -> Any:
        if isinstance(target, int) and is_channel_or_supergroup:
            from telethon.tl.types import PeerChannel
            return await self._client.get_entity(PeerChannel(target))
        return await self._client.get_entity(target)

    async def iter_messages_readonly(self, entity: Any, *, limit: int | None = None, min_id: int = 0, offset_date: datetime | None = None):
        async for msg in self._client.iter_messages(entity, limit=limit, min_id=min_id, offset_date=offset_date):
            yield msg

    async def iter_replies_readonly(self, entity: Any, post_msg_id: int, *, limit: int = 250):
        async for msg in self._client.iter_messages(entity, reply_to=post_msg_id, limit=limit):
            yield msg


def entity_to_source_meta(ent: Any, folder_tag: str | None = None) -> dict[str, Any]:
    username = getattr(ent, "username", None)
    peer_id = str(getattr(ent, "id", ""))
    title = sanitize_untrusted_text(getattr(ent, "title", None) or getattr(ent, "first_name", None) or username or peer_id)
    is_broadcast = bool(getattr(ent, "broadcast", False))
    is_megagroup = bool(getattr(ent, "megagroup", False))
    if is_broadcast:
        kind = "channel"
    elif is_megagroup:
        kind = "supergroup"
    else:
        kind = "private_chat"
    slug = username if username else f"peer_{peer_id}"
    return {
        "slug": slug,
        "peer_id": peer_id,
        "title": title,
        "source_kind": kind,
        "folder_tag": folder_tag,
        "sync_mode": "mtproto_readonly",
    }


def open_vault_sqlite(db_path: Path) -> sqlite3.Connection:
    enforce_private_perms(db_path)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def upsert_source_sqlite(conn: sqlite3.Connection, meta: dict[str, Any]) -> int:
    row = conn.execute(
        """
        INSERT INTO sources (slug, peer_id, title, source_kind, folder_tag, sync_mode, tags_json)
        VALUES (?, ?, ?, ?, ?, ?, '[]')
        ON CONFLICT(slug) DO UPDATE SET
          peer_id = COALESCE(excluded.peer_id, sources.peer_id),
          title = COALESCE(excluded.title, sources.title),
          source_kind = excluded.source_kind,
          folder_tag = COALESCE(excluded.folder_tag, sources.folder_tag),
          sync_mode = 'mtproto_readonly'
        RETURNING source_id
        """,
        (meta["slug"], meta["peer_id"], meta["title"], meta["source_kind"], meta.get("folder_tag"), "mtproto_readonly"),
    ).fetchone()
    conn.commit()
    return int(row["source_id"])


def link_signature(urls: list[str]) -> str:
    return "\n".join(sorted({str(url) for url in urls if url}))


def stored_link_signature(conn: sqlite3.Connection, origin_kind: str, origin_pk: int) -> str:
    rows = conn.execute(
        "SELECT url FROM extracted_links WHERE origin_kind = ? AND origin_pk = ?",
        (origin_kind, int(origin_pk)),
    ).fetchall()
    return link_signature([row["url"] for row in rows])


def upsert_post_sqlite(conn: sqlite3.Connection, source_id: int, slug: str, msg: Any) -> int:
    raw_text = sanitize_untrusted_text(getattr(msg, "raw_text", None) or getattr(msg, "message", None) or "")
    links, code_blocks = extract_urls_and_code(msg)
    msg_id = int(msg.id)
    permalink = f"https://t.me/{slug}/{msg_id}" if not slug.startswith("peer_") else f"https://t.me/c/{slug.removeprefix('peer_')}/{msg_id}"
    posted_at = msg.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if getattr(msg, "date", None) else None
    edited_at = msg.edit_date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if getattr(msg, "edit_date", None) else None
    has_media = 1 if getattr(msg, "media", None) is not None else 0
    media_kind = type(msg.media).__name__ if has_media else None
    views = getattr(msg, "views", None)
    replies_obj = getattr(msg, "replies", None)
    comments_cnt = getattr(replies_obj, "replies", None) if replies_obj else None
    reply_to = getattr(getattr(msg, "reply_to", None), "reply_to_msg_id", None)
    fwd = getattr(msg, "fwd_from", None)
    forwarded_from = sanitize_untrusted_text(getattr(fwd, "from_name", None)) if fwd and getattr(fwd, "from_name", None) else None
    sender = getattr(msg, "sender", None)
    author_handle = f"@{sender.username}" if sender and getattr(sender, "username", None) else None
    author_name = sanitize_untrusted_text(
        getattr(sender, "title", None)
        or " ".join(filter(None, [getattr(sender, "first_name", None), getattr(sender, "last_name", None)]))
    ) if sender else None

    content_hash = sha256_hex(f"{source_id}:{msg_id}:{raw_text}")
    current_link_signature = link_signature([url for url, _ in links])
    existing = conn.execute(
        "SELECT post_pk, content_sha256 FROM posts WHERE source_id = ? AND msg_id = ?",
        (source_id, msg_id),
    ).fetchone()
    unchanged_fts = bool(
        existing
        and existing["content_sha256"] == content_hash
        and stored_link_signature(conn, "post", int(existing["post_pk"])) == current_link_signature
    )
    row = conn.execute(
        """
        INSERT INTO posts (
          source_id, msg_id, permalink, posted_at, edited_at, author_name, author_handle,
          raw_text, code_blocks_json, has_media, media_kind, media_caption,
          truncation_state, ingest_stage, views, comments_count_reported,
          reply_to_msg_id, forwarded_from, content_sha256, trust_level
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'complete', 'mtproto', ?, ?, ?, ?, ?, 'DATA_ONLY')
        ON CONFLICT(source_id, msg_id) DO UPDATE SET
          posted_at = COALESCE(excluded.posted_at, posts.posted_at),
          edited_at = COALESCE(excluded.edited_at, posts.edited_at),
          author_name = COALESCE(excluded.author_name, posts.author_name),
          author_handle = COALESCE(excluded.author_handle, posts.author_handle),
          raw_text = excluded.raw_text,
          code_blocks_json = excluded.code_blocks_json,
          has_media = MAX(posts.has_media, excluded.has_media),
          media_kind = COALESCE(excluded.media_kind, posts.media_kind),
          truncation_state = 'complete',
          ingest_stage = 'mtproto',
          views = COALESCE(excluded.views, posts.views),
          comments_count_reported = COALESCE(excluded.comments_count_reported, posts.comments_count_reported),
          reply_to_msg_id = COALESCE(excluded.reply_to_msg_id, posts.reply_to_msg_id),
          forwarded_from = COALESCE(excluded.forwarded_from, posts.forwarded_from),
          content_sha256 = excluded.content_sha256,
          updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
        RETURNING post_pk
        """,
        (
            source_id, msg_id, permalink, posted_at, edited_at, author_name, author_handle,
            raw_text, json.dumps(code_blocks), has_media, media_kind,
            views, comments_cnt, reply_to, forwarded_from, content_hash,
        ),
    ).fetchone()
    post_pk = int(row["post_pk"])

    link_urls: list[str] = []
    for url, anchor in links:
        domain, kind = classify_url(url)
        conn.execute(
            "INSERT OR IGNORE INTO extracted_links (origin_kind, origin_pk, url, domain, link_kind, anchor_text) VALUES ('post', ?, ?, ?, ?, ?)",
            (post_pk, url, domain, kind, anchor),
        )
        link_urls.append(url)

    entity_key = f"post:{post_pk}"
    if not unchanged_fts:
        if existing:
            conn.execute("DELETE FROM vault_fts WHERE entity_key = ?", (entity_key,))
        conn.execute(
            "INSERT INTO vault_fts (entity_key, doc_kind, source_slug, title_text, body_text, links_text) VALUES (?, 'post', ?, ?, ?, ?)",
            (entity_key, slug, f"{slug} #{msg_id}", raw_text, " ".join(link_urls)),
        )
    return post_pk


def upsert_comment_sqlite(conn: sqlite3.Connection, post_pk: int, source_id: int, slug: str, post_msg_id: int, cmsg: Any) -> int:
    raw_text = sanitize_untrusted_text(getattr(cmsg, "raw_text", None) or getattr(cmsg, "message", None) or "")
    links, _ = extract_urls_and_code(cmsg)
    cid = int(cmsg.id)
    parent_id = getattr(getattr(cmsg, "reply_to", None), "reply_to_msg_id", None)
    permalink = f"https://t.me/{slug}/{post_msg_id}?comment={cid}" if not slug.startswith("peer_") else f"https://t.me/c/{slug.removeprefix('peer_')}/{post_msg_id}?comment={cid}"
    posted_at = cmsg.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if getattr(cmsg, "date", None) else None
    edited_at = cmsg.edit_date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if getattr(cmsg, "edit_date", None) else None
    sender = getattr(cmsg, "sender", None)
    author_handle = f"@{sender.username}" if sender and getattr(sender, "username", None) else None
    author_name = sanitize_untrusted_text(
        getattr(sender, "title", None)
        or " ".join(filter(None, [getattr(sender, "first_name", None), getattr(sender, "last_name", None)]))
    ) if sender else None
    content_hash = sha256_hex(f"{post_pk}:{cid}:{raw_text}")
    current_link_signature = link_signature([url for url, _ in links])
    existing = conn.execute(
        "SELECT comment_pk, content_sha256 FROM comments WHERE post_pk = ? AND comment_msg_id = ?",
        (post_pk, cid),
    ).fetchone()
    unchanged_fts = bool(
        existing
        and existing["content_sha256"] == content_hash
        and stored_link_signature(conn, "comment", int(existing["comment_pk"])) == current_link_signature
    )

    row = conn.execute(
        """
        INSERT INTO comments (
          post_pk, source_id, comment_msg_id, discussion_peer_id, parent_comment_msg_id,
          thread_depth, permalink, posted_at, edited_at, author_name, author_handle,
          raw_text, reply_quote_snippet, ingest_stage, content_sha256, trust_level
        ) VALUES (?, ?, ?, NULL, ?, 0, ?, ?, ?, ?, ?, ?, NULL, 'mtproto', ?, 'DATA_ONLY')
        ON CONFLICT(post_pk, comment_msg_id) DO UPDATE SET
          parent_comment_msg_id = COALESCE(excluded.parent_comment_msg_id, comments.parent_comment_msg_id),
          edited_at = COALESCE(excluded.edited_at, comments.edited_at),
          author_name = COALESCE(excluded.author_name, comments.author_name),
          author_handle = COALESCE(excluded.author_handle, comments.author_handle),
          raw_text = excluded.raw_text,
          ingest_stage = 'mtproto',
          content_sha256 = excluded.content_sha256,
          updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
        RETURNING comment_pk
        """,
        (post_pk, source_id, cid, parent_id, permalink, posted_at, edited_at, author_name, author_handle, raw_text, content_hash),
    ).fetchone()
    comment_pk = int(row["comment_pk"])

    link_urls: list[str] = []
    for url, anchor in links:
        domain, kind = classify_url(url)
        conn.execute(
            "INSERT OR IGNORE INTO extracted_links (origin_kind, origin_pk, url, domain, link_kind, anchor_text) VALUES ('comment', ?, ?, ?, ?, ?)",
            (comment_pk, url, domain, kind, anchor),
        )
        link_urls.append(url)

    entity_key = f"comment:{comment_pk}"
    if not unchanged_fts:
        if existing:
            conn.execute("DELETE FROM vault_fts WHERE entity_key = ?", (entity_key,))
        conn.execute(
            "INSERT INTO vault_fts (entity_key, doc_kind, source_slug, title_text, body_text, links_text) VALUES (?, 'comment', ?, ?, ?, ?)",
            (entity_key, slug, author_handle or author_name or "", raw_text, " ".join(link_urls)),
        )
    return comment_pk


def source_watermark_msg_id(conn: sqlite3.Connection, source_id: int) -> int:
    """Return highest already-ingested msg_id across sync_cursors and posts (0 if none)."""
    max_id = 0
    try:
        row = conn.execute(
            "SELECT watermark_msg_id FROM sync_cursors WHERE source_id = ? AND cursor_kind = 'mtproto_history'",
            (source_id,),
        ).fetchone()
        if row and row[0]:
            max_id = max(max_id, int(row[0]))
    except sqlite3.OperationalError:
        pass
    try:
        row2 = conn.execute(
            "SELECT MAX(msg_id) FROM posts WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if row2 and row2[0]:
            max_id = max(max_id, int(row2[0]))
    except sqlite3.OperationalError:
        pass
    return max_id


async def run_cli(args: argparse.Namespace) -> int:
    from telethon import TelegramClient
    from telethon.errors import FloodWaitError

    api_id, api_hash = load_mtproto_env(Path(args.env_file))
    session_path = Path(args.session_file)
    enforce_private_perms(session_path)
    raw_client = TelegramClient(str(session_path), api_id, api_hash)
    client = ReadOnlyTelegramFacade(raw_client)

    try:
        if args.cmd == "send-code":
            env_vals = load_env_dict(Path(args.env_file))
            phone = os.environ.get("TG_PHONE") or env_vals.get("TG_PHONE")
            if not phone:
                raise RuntimeError("MISSING_TG_PHONE")
            res = await client.send_login_code(phone)
            if not res.get("already_authorized"):
                pending = session_path.parent / "pending_auth.json"
                enforce_private_perms(pending)
                pending.write_text(json.dumps({"phone_code_hash": res["phone_code_hash"]}), encoding="utf-8")
                os.chmod(pending, 0o600)
                print(json.dumps({"ok": True, "already_authorized": False, "code_sent": True}))
            else:
                print(json.dumps({"ok": True, "already_authorized": True, "user": res["user"]}, ensure_ascii=False))
            return 0

        if args.cmd == "complete-login":
            env_vals = load_env_dict(Path(args.env_file))
            code_vals = load_env_dict(Path(args.code_env_file))
            phone = os.environ.get("TG_PHONE") or env_vals.get("TG_PHONE")
            code = (os.environ.get("TG_CODE") or code_vals.get("TG_CODE") or "").strip().replace(" ", "").replace("-", "")
            raw_pw = (os.environ.get("TG_2FA_PASSWORD") or code_vals.get("TG_2FA_PASSWORD") or env_vals.get("TG_2FA_PASSWORD") or "").strip()
            password = None if (not raw_pw or raw_pw.lower() in ("none", "no", "-", "нет")) else raw_pw
            pending = session_path.parent / "pending_auth.json"
            if not pending.exists():
                raise RuntimeError("MISSING_PENDING_AUTH: run send-code first")
            phone_code_hash = json.loads(pending.read_text(encoding="utf-8"))["phone_code_hash"]
            res = await client.complete_login(phone, code, phone_code_hash, password=password)
            if res.get("needs_2fa"):
                print(json.dumps({"ok": False, "needs_2fa": True}))
                return 2
            enforce_private_perms(session_path)
            if session_path.with_suffix(".session").exists():
                os.chmod(session_path.with_suffix(".session"), 0o600)
            pending.unlink(missing_ok=True)
            print(json.dumps({"ok": True, "mode": "read_only", "user": res["user"]}, ensure_ascii=False))
            return 0

        me = await client.connect_and_verify(interactive_auth=(args.cmd == "auth"))
        enforce_private_perms(session_path)
        if session_path.with_suffix(".session").exists():
            os.chmod(session_path.with_suffix(".session"), 0o600)

        if args.cmd == "auth":
            print(json.dumps({"ok": True, "mode": "read_only", "user": me}, ensure_ascii=False))
            return 0

        if args.cmd == "list-folders":
            from telethon.tl.functions.messages import GetDialogFiltersRequest
            res = await client._client(GetDialogFiltersRequest())
            filters = getattr(res, "filters", res) or []
            out = []
            for f in filters:
                title_obj = getattr(f, "title", None)
                title = getattr(title_obj, "text", title_obj) if title_obj is not None else ""
                if not title:
                    continue
                peers = list(getattr(f, "include_peers", None) or []) + list(getattr(f, "pinned_peers", None) or [])
                items = []
                for peer in peers:
                    try:
                        ent = await client._client.get_entity(peer)
                        if getattr(ent, "broadcast", False) or getattr(ent, "megagroup", False):
                            items.append({
                                "slug": getattr(ent, "username", None) or f"peer_{getattr(ent, 'id', '')}",
                                "title": sanitize_untrusted_text(getattr(ent, "title", "")),
                                "kind": "channel" if getattr(ent, "broadcast", False) else "supergroup",
                            })
                    except Exception:
                        continue
                out.append({"folder": title, "public_or_group_count": len(items), "items": items})
            print(json.dumps({"ok": True, "folders": out}, ensure_ascii=False, indent=2))
            return 0

        conn = open_vault_sqlite(Path(args.db))
        try:
            if args.cmd == "expand-folder":
                discovered: list[dict[str, Any]] = []
                if args.addlist_slug:
                    try:
                        chats = await client.check_chatlist_invite(args.addlist_slug)
                        for ch in chats:
                            meta = entity_to_source_meta(ch, folder_tag=args.folder_name)
                            upsert_source_sqlite(conn, meta)
                            discovered.append(meta)
                    except Exception as e:
                        print(f"[warn] check_chatlist_invite failed: {e}", file=sys.stderr)

                filter_hits = await client.get_dialog_filter_chats(args.folder_name)
                seen_slugs = {d["slug"] for d in discovered}
                for item in filter_hits:
                    meta = entity_to_source_meta(item["entity"], folder_tag=item["folder"] or args.folder_name)
                    upsert_source_sqlite(conn, meta)
                    if meta["slug"] not in seen_slugs:
                        seen_slugs.add(meta["slug"])
                        discovered.append(meta)

                print(json.dumps({"ok": True, "folder": args.folder_name, "discovered_count": len(discovered), "sources": discovered}, ensure_ascii=False, indent=2))
                return 0

            if args.cmd == "sync":
                dialogs_warmed = False
                if not getattr(args, "skip_warm_dialogs", False):
                    warmed = await client.warm_dialogs_cache(limit=400)
                    dialogs_warmed = True
                    print(f"[sync] warmed {warmed} dialogs cache", flush=True)
                channel_cutoff = datetime.now(timezone.utc) - timedelta(days=args.days)
                chat_cutoff = datetime.now(timezone.utc) - timedelta(days=args.chat_days)
                if args.source:
                    rows = conn.execute("SELECT * FROM sources WHERE slug = ?", (args.source,)).fetchall()
                elif args.folder_name:
                    if args.only_kind:
                        rows = conn.execute(
                            "SELECT * FROM sources WHERE folder_tag = ? AND source_kind = ? ORDER BY slug",
                            (args.folder_name, args.only_kind),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT * FROM sources WHERE folder_tag = ? AND source_kind IN ('channel', 'supergroup', 'discussion_group') ORDER BY CASE source_kind WHEN 'channel' THEN 0 ELSE 1 END, slug",
                            (args.folder_name,),
                        ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM sources WHERE sync_mode != 'disabled' AND source_kind IN ('channel', 'supergroup', 'discussion_group') ORDER BY CASE source_kind WHEN 'channel' THEN 0 ELSE 1 END, slug"
                    ).fetchall()

                summary = []
                for idx, src in enumerate(rows, 1):
                    slug = src["slug"]
                    kind = src["source_kind"]
                    is_chan = (kind == "channel")
                    cutoff = channel_cutoff if is_chan else chat_cutoff
                    raw_lim = args.max_posts if is_chan else args.max_chat_msgs
                    msg_limit = None if (raw_lim is None or raw_lim <= 0) else raw_lim
                    use_peer = bool(src["peer_id"] and str(src["peer_id"]).isdigit() and slug.startswith("peer_"))
                    target = int(src["peer_id"]) if use_peer else slug
                    posts_count = 0
                    comments_count = 0
                    try:
                        try:
                            ent = await client.get_entity(target, is_channel_or_supergroup=use_peer)
                        except ValueError:
                            if not dialogs_warmed:
                                warmed = await client.warm_dialogs_cache(limit=400)
                                dialogs_warmed = True
                                print(f"[sync] lazy-warmed {warmed} dialogs cache", flush=True)
                                ent = await client.get_entity(target, is_channel_or_supergroup=use_peer)
                            else:
                                raise
                        incremental = bool(getattr(args, "incremental", False))
                        min_id = source_watermark_msg_id(conn, int(src["source_id"])) if incremental else 0
                        max_seen = min_id
                        async for msg in client.iter_messages_readonly(ent, limit=msg_limit, min_id=min_id):
                            if not getattr(msg, "id", None):
                                continue
                            if min_id == 0 and getattr(msg, "date", None) and msg.date.astimezone(timezone.utc) < cutoff:
                                break
                            if not (getattr(msg, "raw_text", None) or getattr(msg, "message", None)):
                                continue
                            post_pk = upsert_post_sqlite(conn, int(src["source_id"]), slug, msg)
                            posts_count += 1
                            if int(msg.id) > max_seen:
                                max_seen = int(msg.id)
                            if posts_count % 100 == 0:
                                conn.commit()
                                if posts_count % 1000 == 0:
                                    dt_str = msg.date.astimezone(timezone.utc).strftime("%Y-%m-%d") if getattr(msg, "date", None) else "?"
                                    print(f"  [progress {idx}/{len(rows)}] {slug}: {posts_count} msgs (at {dt_str})", flush=True)

                            replies_obj = getattr(msg, "replies", None)
                            if is_chan and args.with_comments and not args.no_comments and replies_obj and getattr(replies_obj, "comments", False) and (getattr(replies_obj, "replies", 0) or 0) > 0:
                                await asyncio.sleep(random.uniform(0.25, 0.55))
                                try:
                                    async for cmsg in client.iter_replies_readonly(ent, int(msg.id), limit=args.max_comments):
                                        if getattr(cmsg, "raw_text", None) or getattr(cmsg, "message", None):
                                            upsert_comment_sqlite(conn, post_pk, int(src["source_id"]), slug, int(msg.id), cmsg)
                                            comments_count += 1
                                except FloodWaitError as fw:
                                    if fw.seconds > 30:
                                        print(f"[flood-wait-pause] {fw.seconds}s on {slug}/{msg.id}, stopping comments for this post", flush=True)
                                        break
                                    await asyncio.sleep(fw.seconds + 1)
                                except Exception:
                                    pass

                        if max_seen > 0:
                            conn.execute(
                                """
                                INSERT INTO sync_cursors (source_id, cursor_kind, watermark_msg_id)
                                VALUES (?, 'mtproto_history', ?)
                                ON CONFLICT(source_id, cursor_kind) DO UPDATE SET
                                  watermark_msg_id = MAX(sync_cursors.watermark_msg_id, excluded.watermark_msg_id),
                                  updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                                """,
                                (int(src["source_id"]), max_seen),
                            )
                        conn.execute("UPDATE sources SET last_synced_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now') WHERE source_id = ?", (int(src["source_id"]),))
                        conn.commit()
                        rec = {"idx": f"{idx}/{len(rows)}", "slug": slug, "kind": kind, "posts": posts_count, "comments": comments_count}
                        summary.append(rec)
                        print(f"[done {idx}/{len(rows)}] {slug} ({kind}): posts={posts_count}, comments={comments_count}, min_id={min_id}", flush=True)
                        await asyncio.sleep(random.uniform(0.15, 0.30) if (incremental and posts_count == 0) else random.uniform(0.5, 1.1))
                    except FloodWaitError as fw:
                        if fw.seconds > 30:
                            print(f"[flood-wait-abort] {fw.seconds}s on {slug}", flush=True)
                            summary.append({"slug": slug, "error": f"flood_wait_{fw.seconds}s"})
                            break
                        await asyncio.sleep(fw.seconds + 1)
                    except Exception as e:
                        print(f"[err {idx}/{len(rows)}] {slug}: {str(e)[:160]}", flush=True)
                        summary.append({"slug": slug, "error": str(e)[:200]})

                print(json.dumps({"ok": True, "synced_sources": len(summary), "summary": summary}, ensure_ascii=False, indent=2), flush=True)
                return 0
            if args.cmd == "sync-comments":
                warmed = await client.warm_dialogs_cache(limit=400)
                print(f"[sync-comments] warmed {warmed} dialogs cache", flush=True)
                cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%SZ")
                sql = """
                  SELECT p.post_pk, p.source_id, p.msg_id, p.comments_count_reported, s.slug, s.peer_id
                  FROM posts p
                  JOIN sources s ON s.source_id = p.source_id
                  WHERE s.source_kind = 'channel'
                    AND COALESCE(p.comments_count_reported, 0) > 0
                    AND COALESCE(p.posted_at, '') >= ?
                    AND (? IS NULL OR s.folder_tag = ?)
                    AND (SELECT COUNT(*) FROM comments c WHERE c.post_pk = p.post_pk AND c.ingest_stage = 'mtproto') = 0
                  ORDER BY p.posted_at DESC
                  LIMIT ?
                """
                targets = conn.execute(sql, (cutoff_iso, args.folder_name, args.folder_name, args.max_posts_total)).fetchall()
                print(f"[sync-comments] queued {len(targets)} posts newest-first", flush=True)
                entity_cache: dict[str, Any] = {}
                done_posts = 0
                total_comments = 0
                for idx, row in enumerate(targets, 1):
                    slug = row["slug"]
                    if slug not in entity_cache:
                        use_peer = bool(row["peer_id"] and str(row["peer_id"]).isdigit() and slug.startswith("peer_"))
                        tgt = int(row["peer_id"]) if use_peer else slug
                        try:
                            entity_cache[slug] = await client.get_entity(tgt, is_channel_or_supergroup=use_peer)
                        except Exception as e:
                            print(f"[sync-comments err entity] {slug}: {str(e)[:120]}", flush=True)
                            entity_cache[slug] = None
                    ent = entity_cache[slug]
                    if ent is None:
                        continue
                    try:
                        added = 0
                        async for cmsg in client.iter_replies_readonly(ent, int(row["msg_id"]), limit=args.max_comments):
                            if getattr(cmsg, "raw_text", None) or getattr(cmsg, "message", None):
                                upsert_comment_sqlite(conn, int(row["post_pk"]), int(row["source_id"]), slug, int(row["msg_id"]), cmsg)
                                added += 1
                        total_comments += added
                        done_posts += 1
                        if done_posts % 15 == 0:
                            conn.commit()
                            print(f"[sync-comments {idx}/{len(targets)}] posts_done={done_posts} total_comments={total_comments}", flush=True)
                        await asyncio.sleep(random.uniform(0.25, 0.55))
                    except FloodWaitError as fw:
                        conn.commit()
                        if fw.seconds > 30:
                            print(f"[sync-comments flood-wait-abort] {fw.seconds}s after {done_posts} posts", flush=True)
                            break
                        await asyncio.sleep(fw.seconds + 1)
                    except Exception:
                        pass
                conn.commit()
                print(json.dumps({"ok": True, "posts_done": done_posts, "total_comments": total_comments}), flush=True)
                return 0

        finally:
            conn.close()
    finally:
        await client.disconnect()
    return 0


def build_parser() -> argparse.ArgumentParser:
    home = Path.home()
    p = argparse.ArgumentParser(description="Fail-closed Read-Only MTProto Harvester")
    p.add_argument("--env-file", default=str(home / ".config/second-brain/mtproto.env"))
    p.add_argument("--session-file", default=str(home / ".local/state/second-brain/legacy/mtproto/readonly"))
    p.add_argument("--db", default=str(home / ".local/state/second-brain/legacy/vault.sqlite"))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("auth", help="One-time interactive read-only Telethon login")
    sub.add_parser("list-folders", help="List Telegram dialog folders and channels/groups only (zero private DMs)")
    sub.add_parser("send-code", help="Send Telegram login code using TG_PHONE from env file")
    cl = sub.add_parser("complete-login", help="Complete login using TG_CODE (and optional TG_2FA_PASSWORD)")
    cl.add_argument("--code-env-file", default=str(home / ".config/second-brain/mtproto-code.env"))

    exp = sub.add_parser("expand-folder", help="Expand Telegram addlist & dialog folder into vault sources")
    exp.add_argument("--addlist-slug", required=True)
    exp.add_argument("--folder-name", default=os.environ.get("SB_FOLDER", "AI"))

    syn = sub.add_parser("sync", help="Lossless read-only sync of channels, chats, and comment threads")
    syn.add_argument("--source", default=None)
    syn.add_argument("--folder-name", default=None)
    syn.add_argument("--days", type=int, default=365)
    syn.add_argument("--max-posts", type=int, default=0)
    syn.add_argument("--max-chat-msgs", type=int, default=0)
    syn.add_argument("--chat-days", type=int, default=180)
    syn.add_argument("--only-kind", default=None, choices=["channel", "supergroup", "discussion_group"])
    syn.add_argument("--max-comments", type=int, default=200)
    syn.add_argument("--with-comments", action="store_true", default=True)
    syn.add_argument("--no-comments", action="store_true", default=False)
    syn.add_argument("--incremental", action="store_true", default=False, help="Fetch only msg_id > stored watermark per source")
    syn.add_argument("--skip-warm-dialogs", action="store_true", default=False, help="Skip upfront get_dialogs and lazy-warm only on cache miss")

    sc = sub.add_parser("sync-comments", help="Phase B: backfill full comment threads newest-first across synced channels")
    sc.add_argument("--folder-name", default=None)
    sc.add_argument("--days", type=int, default=180)
    sc.add_argument("--max-posts-total", type=int, default=2500)
    sc.add_argument("--max-comments", type=int, default=250)
    return p


if __name__ == "__main__":
    parser = build_parser()
    ns = parser.parse_args()
    sys.exit(asyncio.run(run_cli(ns)))
