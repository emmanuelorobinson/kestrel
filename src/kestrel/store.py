"""SQLite: the posts seen in the feed and the suggestions made from them."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .feed import Post

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
  id TEXT PRIMARY KEY,
  url TEXT,
  author TEXT NOT NULL,
  author_name TEXT,
  text TEXT NOT NULL,
  created_at TEXT,
  first_seen_at TEXT NOT NULL,
  captured_at TEXT NOT NULL,
  replies INTEGER, reposts INTEGER, likes INTEGER, views INTEGER, bookmarks INTEGER,
  quoted_text TEXT,
  is_reply INTEGER NOT NULL DEFAULT 0,
  has_media INTEGER NOT NULL DEFAULT 0,
  promoted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS posts_captured ON posts(captured_at);
CREATE TABLE IF NOT EXISTS suggestions (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  kind TEXT NOT NULL,
  target_post_id TEXT,
  spark TEXT NOT NULL,
  text TEXT NOT NULL,
  scores TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'new',
  posted_url TEXT,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS suggestions_status ON suggestions(status, created_at);
"""


def _iso(dt: datetime | None) -> str | None:
    return dt.astimezone(UTC).isoformat() if dt else None


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def upsert_posts(self, posts: list[Post]) -> tuple[int, int]:
        """Insert new posts; refresh counts on ones already seen. Returns (new, updated)."""
        new = updated = 0
        with self.db:
            for p in posts:
                cur = self.db.execute(
                    """INSERT INTO posts (id,url,author,author_name,text,created_at,first_seen_at,captured_at,
                         replies,reposts,likes,views,bookmarks,quoted_text,is_reply,has_media,promoted)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET
                         captured_at=excluded.captured_at,
                         url=COALESCE(excluded.url, posts.url),
                         created_at=COALESCE(posts.created_at, excluded.created_at),
                         replies=COALESCE(excluded.replies, posts.replies),
                         reposts=COALESCE(excluded.reposts, posts.reposts),
                         likes=COALESCE(excluded.likes, posts.likes),
                         views=COALESCE(excluded.views, posts.views),
                         bookmarks=COALESCE(excluded.bookmarks, posts.bookmarks)
                       RETURNING (first_seen_at = captured_at) AS inserted""",
                    (
                        p.id,
                        p.url,
                        p.author,
                        p.author_name,
                        p.text,
                        _iso(p.created_at),
                        _iso(p.captured_at),
                        _iso(p.captured_at),
                        p.replies,
                        p.reposts,
                        p.likes,
                        p.views,
                        p.bookmarks,
                        p.quoted_text,
                        int(p.is_reply),
                        int(p.has_media),
                        int(p.promoted),
                    ),
                )
                if cur.fetchone()["inserted"]:
                    new += 1
                else:
                    updated += 1
        return new, updated

    def recent_posts(self, hours: float, now: datetime | None = None) -> list[Post]:
        now = now or datetime.now(UTC)
        since = _iso(now - timedelta(hours=hours))
        rows = self.db.execute(
            "SELECT * FROM posts WHERE captured_at >= ? ORDER BY captured_at DESC", (since,)
        )
        return [self._post(r) for r in rows]

    def get_post(self, post_id: str) -> Post | None:
        r = self.db.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        return self._post(r) if r else None

    def count_posts(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM posts").fetchone()[0]

    @staticmethod
    def _post(r: sqlite3.Row) -> Post:
        return Post(
            id=r["id"],
            url=r["url"],
            author=r["author"],
            author_name=r["author_name"],
            text=r["text"],
            created_at=_dt(r["created_at"]),
            captured_at=_dt(r["captured_at"]),
            replies=r["replies"],
            reposts=r["reposts"],
            likes=r["likes"],
            views=r["views"],
            bookmarks=r["bookmarks"],
            quoted_text=r["quoted_text"],
            is_reply=bool(r["is_reply"]),
            has_media=bool(r["has_media"]),
            promoted=bool(r["promoted"]),
        )

    # --- suggestions -------------------------------------------------------------------------------

    def add_suggestion(
        self, kind: str, target_post_id: str | None, spark: str, text: str, scores: dict
    ) -> str:
        sid = uuid.uuid4().hex[:10]
        now = _iso(datetime.now(UTC))
        with self.db:
            self.db.execute(
                "INSERT INTO suggestions (id,created_at,kind,target_post_id,spark,text,scores,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (sid, now, kind, target_post_id, spark, text, json.dumps(scores), now),
            )
        return sid

    def set_status(self, sid: str, status: str, posted_url: str | None = None) -> bool:
        with self.db:
            cur = self.db.execute(
                "UPDATE suggestions SET status=?, posted_url=COALESCE(?, posted_url), updated_at=? WHERE id=?",
                (status, posted_url, _iso(datetime.now(UTC)), sid),
            )
        return cur.rowcount == 1

    def suggestions(self, status: str | None = None, days: float = 7, limit: int = 50) -> list[dict]:
        since = _iso(datetime.now(UTC) - timedelta(days=days))
        q = "SELECT * FROM suggestions WHERE created_at >= ?"
        args: list = [since]
        if status:
            q += " AND status = ?"
            args.append(status)
        q += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        return [{**dict(r), "scores": json.loads(r["scores"])} for r in self.db.execute(q, args)]

    def replied_post_ids(self, days: float = 7) -> set[str]:
        since = _iso(datetime.now(UTC) - timedelta(days=days))
        rows = self.db.execute(
            "SELECT target_post_id FROM suggestions WHERE status='posted' AND target_post_id IS NOT NULL "
            "AND created_at >= ?",
            (since,),
        )
        return {r[0] for r in rows}
