import ast
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mtproto"))
import readonly_sync as mod


class TestReadOnlyMTProto(unittest.TestCase):
    def test_ast_contains_zero_write_rpc_calls(self):
        src_path = Path(__file__).resolve().parents[1] / "src" / "mtproto" / "readonly_sync.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden_calls = {
            "send_message",
            "edit_message",
            "delete_messages",
            "forward_messages",
            "send_file",
            "send_read_acknowledge",
            "SendMessageRequest",
            "JoinChannelRequest",
            "LeaveChannelRequest",
            "SendReactionRequest",
        }
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_calls:
                    found.append(node.func.attr)
                elif isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                    found.append(node.func.id)
        self.assertEqual(found, [], f"Forbidden write RPC call found: {found}")

    def test_facade_blocks_write_methods_at_runtime(self):
        facade = mod.ReadOnlyTelegramFacade(SimpleNamespace())
        with self.assertRaises(PermissionError):
            _ = facade.send_message
        with self.assertRaises(PermissionError):
            _ = facade.delete_messages
        with self.assertRaises(PermissionError):
            _ = facade.send_read_acknowledge

    def test_sqlite_mtproto_upgrades_og_truncated_post_to_complete(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "vault.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            conn.executescript(
                """
                CREATE TABLE sources (source_id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT UNIQUE, peer_id TEXT, title TEXT, source_kind TEXT NOT NULL, linked_discussion_slug TEXT, folder_tag TEXT, sync_mode TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]', last_synced_at TEXT, created_at TEXT DEFAULT '');
                CREATE TABLE posts (post_pk INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER NOT NULL, msg_id INTEGER NOT NULL, permalink TEXT NOT NULL, posted_at TEXT, edited_at TEXT, author_name TEXT, author_handle TEXT, raw_text TEXT NOT NULL DEFAULT '', code_blocks_json TEXT NOT NULL DEFAULT '[]', has_media INTEGER NOT NULL DEFAULT 0, media_kind TEXT, media_caption TEXT, truncation_state TEXT NOT NULL, ingest_stage TEXT NOT NULL, views INTEGER, comments_count_reported INTEGER, reply_to_msg_id INTEGER, forwarded_from TEXT, content_sha256 TEXT NOT NULL, trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY', updated_at TEXT DEFAULT '', UNIQUE(source_id, msg_id));
                CREATE TABLE extracted_links (link_id INTEGER PRIMARY KEY AUTOINCREMENT, origin_kind TEXT NOT NULL, origin_pk INTEGER NOT NULL, url TEXT NOT NULL, domain TEXT, link_kind TEXT NOT NULL, anchor_text TEXT, first_seen_at TEXT DEFAULT '', UNIQUE(origin_kind, origin_pk, url));
                CREATE VIRTUAL TABLE vault_fts USING fts5(entity_key UNINDEXED, doc_kind UNINDEXED, source_slug UNINDEXED, title_text, body_text, links_text);
                """
            )
            sid = mod.upsert_source_sqlite(conn, {"slug": "fixture_feed14", "peer_id": "1001", "title": "Fixture Feed", "source_kind": "channel", "folder_tag": "AI"})
            # Insert og_truncated row first
            conn.execute(
                "INSERT INTO posts (source_id, msg_id, permalink, raw_text, truncation_state, ingest_stage, content_sha256) VALUES (?, 4843, 'https://t.me/fixture_feed14/4843', 'Short truncated...', 'og_truncated', 'http_og_fallback', 'oldhash')",
                (sid,),
            )
            conn.commit()
            full_text = "Full 2000+ character verbatim podcast breakdown with https://arxiv.org/abs/2601.00001 and deep RLVR notes."
            fake_msg = SimpleNamespace(
                id=4843,
                raw_text=full_text,
                date=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
                edit_date=None,
                media=object(),
                views=5000,
                replies=SimpleNamespace(replies=14, comments=True),
                reply_to=None,
                fwd_from=None,
                sender=None,
                entities=[],
            )
            mod.upsert_post_sqlite(conn, sid, "fixture_feed14", fake_msg)
            conn.commit()
            row = conn.execute("SELECT raw_text, truncation_state, ingest_stage FROM posts WHERE msg_id = 4843").fetchone()
            self.assertEqual(row["raw_text"], full_text)
            self.assertEqual(row["truncation_state"], "complete")
            self.assertEqual(row["ingest_stage"], "mtproto")
            link = conn.execute("SELECT link_kind FROM extracted_links WHERE url LIKE '%arxiv%'").fetchone()
            self.assertEqual(link["link_kind"], "arxiv")
            conn.close()


    def test_incremental_watermark_and_cli_flags(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "vault.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            conn.executescript(
                """
                CREATE TABLE sources (source_id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT UNIQUE, peer_id TEXT, title TEXT, source_kind TEXT NOT NULL, linked_discussion_slug TEXT, folder_tag TEXT, sync_mode TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]', last_synced_at TEXT, created_at TEXT DEFAULT '');
                CREATE TABLE posts (post_pk INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER NOT NULL, msg_id INTEGER NOT NULL, permalink TEXT NOT NULL, posted_at TEXT, edited_at TEXT, author_name TEXT, author_handle TEXT, raw_text TEXT NOT NULL DEFAULT '', code_blocks_json TEXT NOT NULL DEFAULT '[]', has_media INTEGER NOT NULL DEFAULT 0, media_kind TEXT, media_caption TEXT, truncation_state TEXT NOT NULL, ingest_stage TEXT NOT NULL, views INTEGER, comments_count_reported INTEGER, reply_to_msg_id INTEGER, forwarded_from TEXT, content_sha256 TEXT NOT NULL, trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY', updated_at TEXT DEFAULT '', UNIQUE(source_id, msg_id));
                CREATE TABLE sync_cursors (source_id INTEGER NOT NULL, cursor_kind TEXT NOT NULL, watermark_msg_id INTEGER NOT NULL, updated_at TEXT DEFAULT '', PRIMARY KEY (source_id, cursor_kind));
                """
            )
            sid = mod.upsert_source_sqlite(conn, {"slug": "fixture_inc_chat", "peer_id": "42", "title": "Inc", "source_kind": "supergroup", "folder_tag": "AI"})
            self.assertEqual(mod.source_watermark_msg_id(conn, sid), 0)
            conn.execute(
                "INSERT INTO posts (source_id, msg_id, permalink, raw_text, truncation_state, ingest_stage, content_sha256) VALUES (?, 500, 'https://t.me/fixture_inc/500', 'hi', 'complete', 'mtproto', 'h1')",
                (sid,),
            )
            self.assertEqual(mod.source_watermark_msg_id(conn, sid), 500)
            conn.execute(
                "INSERT INTO sync_cursors (source_id, cursor_kind, watermark_msg_id) VALUES (?, 'mtproto_history', 720)",
                (sid,),
            )
            self.assertEqual(mod.source_watermark_msg_id(conn, sid), 720)
            conn.close()

        ns = mod.build_parser().parse_args(["sync", "--folder-name", "AI", "--incremental", "--skip-warm-dialogs", "--no-comments"])
        self.assertTrue(ns.incremental)
        self.assertTrue(ns.skip_warm_dialogs)
        self.assertTrue(ns.no_comments)

if __name__ == "__main__":
    unittest.main()
