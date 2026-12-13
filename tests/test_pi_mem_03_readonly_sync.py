import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mtproto"))
import readonly_sync as mod


class CountingConnection(sqlite3.Connection):
    def execute(self, sql, parameters=(), /):
        normalized = " ".join(str(sql).split()).upper()
        if normalized.startswith("DELETE FROM VAULT_FTS") or normalized.startswith("INSERT INTO VAULT_FTS"):
            self.fts_writes = getattr(self, "fts_writes", 0) + 1
        return super().execute(sql, parameters)


class TestPiMem03ReadonlySyncFts(unittest.TestCase):
    def test_unchanged_rows_skip_fts_writes_and_edited_rows_reindex(self):
        with tempfile.TemporaryDirectory() as td:
            conn = sqlite3.connect(str(Path(td) / "vault.sqlite"), factory=CountingConnection)
            conn.row_factory = sqlite3.Row
            conn.executescript(
                """
                CREATE TABLE sources (source_id INTEGER PRIMARY KEY AUTOINCREMENT, slug TEXT UNIQUE, peer_id TEXT, title TEXT, source_kind TEXT NOT NULL, linked_discussion_slug TEXT, folder_tag TEXT, sync_mode TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]', last_synced_at TEXT, created_at TEXT DEFAULT '');
                CREATE TABLE posts (post_pk INTEGER PRIMARY KEY AUTOINCREMENT, source_id INTEGER NOT NULL, msg_id INTEGER NOT NULL, permalink TEXT NOT NULL, posted_at TEXT, edited_at TEXT, author_name TEXT, author_handle TEXT, raw_text TEXT NOT NULL DEFAULT '', code_blocks_json TEXT NOT NULL DEFAULT '[]', has_media INTEGER NOT NULL DEFAULT 0, media_kind TEXT, media_caption TEXT, truncation_state TEXT NOT NULL, ingest_stage TEXT NOT NULL, views INTEGER, comments_count_reported INTEGER, reply_to_msg_id INTEGER, forwarded_from TEXT, content_sha256 TEXT NOT NULL, trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY', updated_at TEXT DEFAULT '', UNIQUE(source_id, msg_id));
                CREATE TABLE comments (comment_pk INTEGER PRIMARY KEY AUTOINCREMENT, post_pk INTEGER NOT NULL, source_id INTEGER NOT NULL, comment_msg_id INTEGER NOT NULL, discussion_peer_id TEXT, parent_comment_msg_id INTEGER, thread_depth INTEGER NOT NULL DEFAULT 0, permalink TEXT NOT NULL, posted_at TEXT, edited_at TEXT, author_name TEXT, author_handle TEXT, raw_text TEXT NOT NULL DEFAULT '', reply_quote_snippet TEXT, ingest_stage TEXT NOT NULL, content_sha256 TEXT NOT NULL, trust_level TEXT NOT NULL DEFAULT 'DATA_ONLY', updated_at TEXT DEFAULT '', UNIQUE(post_pk, comment_msg_id));
                CREATE TABLE extracted_links (link_id INTEGER PRIMARY KEY AUTOINCREMENT, origin_kind TEXT NOT NULL, origin_pk INTEGER NOT NULL, url TEXT NOT NULL, domain TEXT, link_kind TEXT NOT NULL, anchor_text TEXT, first_seen_at TEXT DEFAULT '', UNIQUE(origin_kind, origin_pk, url));
                CREATE VIRTUAL TABLE vault_fts USING fts5(entity_key UNINDEXED, doc_kind UNINDEXED, source_slug UNINDEXED, title_text, body_text, links_text);
                """
            )
            sid = mod.upsert_source_sqlite(conn, {"slug": "fixture_syncchat", "peer_id": "9001", "title": "Sync Chat", "source_kind": "supergroup", "folder_tag": "AI"})
            stamp = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
            msg = SimpleNamespace(id=77, raw_text="original sqlite lock reproduction", date=stamp, edit_date=None, media=None, views=10, replies=None, reply_to=None, fwd_from=None, sender=None, entities=[])

            post_pk = mod.upsert_post_sqlite(conn, sid, "fixture_syncchat", msg)
            conn.commit()
            self.assertGreaterEqual(conn.fts_writes, 1, "new post must be indexed")
            conn.fts_writes = 0
            mod.upsert_post_sqlite(conn, sid, "fixture_syncchat", msg)
            self.assertEqual(conn.fts_writes, 0, "unchanged post must not rewrite vault_fts")
            msg.raw_text = "edited sqlite lock reproduction with fresh verifier wording"
            mod.upsert_post_sqlite(conn, sid, "fixture_syncchat", msg)
            self.assertGreaterEqual(conn.fts_writes, 1, "edited post must reindex vault_fts")
            post_row = conn.execute("SELECT body_text FROM vault_fts WHERE entity_key = ?", (f"post:{post_pk}",)).fetchone()
            self.assertIsNotNone(post_row)
            self.assertIn("fresh verifier wording", post_row["body_text"])

            cmsg = SimpleNamespace(id=501, raw_text="original comment indexing", date=stamp, edit_date=None, sender=None, reply_to=None, entities=[])
            comment_pk = mod.upsert_comment_sqlite(conn, post_pk, sid, "fixture_syncchat", 77, cmsg)
            conn.commit()
            conn.fts_writes = 0
            mod.upsert_comment_sqlite(conn, post_pk, sid, "fixture_syncchat", 77, cmsg)
            self.assertEqual(conn.fts_writes, 0, "unchanged comment must not rewrite vault_fts")
            cmsg.raw_text = "edited comment indexing with a concrete counterexample"
            mod.upsert_comment_sqlite(conn, post_pk, sid, "fixture_syncchat", 77, cmsg)
            self.assertGreaterEqual(conn.fts_writes, 1, "edited comment must reindex vault_fts")
            comment_row = conn.execute("SELECT body_text FROM vault_fts WHERE entity_key = ?", (f"comment:{comment_pk}",)).fetchone()
            self.assertIsNotNone(comment_row)
            self.assertIn("concrete counterexample", comment_row["body_text"])

            link_entity = type("MessageEntityTextUrl", (), {})()
            link_entity.url = "https://example.com/verifier"
            link_entity.offset = 0
            link_entity.length = 4
            msg.entities = [link_entity]
            conn.fts_writes = 0
            mod.upsert_post_sqlite(conn, sid, "fixture_syncchat", msg)
            self.assertGreaterEqual(conn.fts_writes, 1, "changed post link signature must reindex vault_fts")
            link_row = conn.execute("SELECT links_text FROM vault_fts WHERE entity_key = ?", (f"post:{post_pk}",)).fetchone()
            self.assertIsNotNone(link_row)
            self.assertIn("https://example.com/verifier", link_row["links_text"])
            conn.fts_writes = 0
            mod.upsert_post_sqlite(conn, sid, "fixture_syncchat", msg)
            self.assertEqual(conn.fts_writes, 0, "unchanged post link signature must not rewrite vault_fts")
            conn.close()


if __name__ == "__main__":
    unittest.main()
