"""SQLite storage: every post the bot has seen, its drafts and multi-agent actions.

Post status flow:
    ignored              not a visitor/question, too old, or no text
    pending  -> approved -> posted | unverified | failed
             -> skipped
    engaged              only a like / threaded reply is planned (tracked in agent_actions)

Multi-agent action flow (`agent_actions`):
    pending  -> approved -> posted | unverified | failed
             -> skipped

Comment history = every executed comment/reply/like in agent_actions or legacy posts.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
import re
import sqlite3

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    post_id           TEXT PRIMARY KEY,
    group_url         TEXT NOT NULL,
    url               TEXT NOT NULL,
    author_id         TEXT,
    author_name       TEXT,
    text              TEXT,
    created_at        INTEGER,            -- unix seconds from Facebook, may be NULL
    first_seen        TEXT NOT NULL,      -- local ISO time the bot first saw it
    first_time_poster INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    analysis          TEXT,               -- JSON from the drafter
    draft             TEXT,               -- reply drafted
    final_comment     TEXT,               -- reply approved (maybe edited)
    approved_by       TEXT,               -- auto | review | edited
    primary_agent_id  TEXT,               -- agent that posted the primary comment
    existing_comments TEXT,               -- JSON list of pre-existing Facebook comments
    error             TEXT,
    posted_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_posts_status ON posts(status);

CREATE TABLE IF NOT EXISTS authors (
    author_id  TEXT PRIMARY KEY,
    name       TEXT,
    first_seen TEXT NOT NULL,
    post_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS agent_actions (
    action_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id             TEXT NOT NULL,
    agent_id            TEXT NOT NULL,
    action_type         TEXT NOT NULL, -- 'comment', 'reply', 'like', 'like_and_reply', 'skip'
    target_action_id    INTEGER,       -- parent agent_actions.action_id (if targeting our agent's comment)
    target_agent_id     TEXT,          -- agent or author being replied to or liked
    target_comment_text TEXT,          -- parent comment text snippet
    content             TEXT,          -- text to post (empty for 'like' or 'skip')
    confidence          TEXT,          -- 'high', 'medium', 'low'
    analysis            TEXT,          -- JSON details
    status              TEXT NOT NULL, -- 'pending', 'approved', 'posted', 'unverified', 'failed', 'skipped'
    approved_by         TEXT,          -- 'auto', 'review', 'edited'
    error               TEXT,
    delay_minutes       INTEGER NOT NULL DEFAULT 0,
    scheduled_after     TEXT,          -- ISO timestamp when this action can execute
    created_at          TEXT NOT NULL,
    executed_at         TEXT,
    FOREIGN KEY (post_id) REFERENCES posts(post_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_actions_post ON agent_actions(post_id);
CREATE INDEX IF NOT EXISTS idx_agent_actions_agent ON agent_actions(agent_id);
CREATE INDEX IF NOT EXISTS idx_agent_actions_status ON agent_actions(status);

CREATE TABLE IF NOT EXISTS training_examples (
    example_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id       TEXT,
    agent_id      TEXT,
    post_text     TEXT NOT NULL,
    reply_text    TEXT NOT NULL,
    rating        TEXT NOT NULL DEFAULT 'good', -- 'good' | 'edited' | 'bad'
    feedback_note TEXT DEFAULT '',
    source        TEXT NOT NULL DEFAULT 'auto_posted', -- 'auto_posted' | 'user_good' | 'user_edited' | 'user_bad' | 'manual'
    usage_count   INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_training_post ON training_examples(post_id);
CREATE INDEX IF NOT EXISTS idx_training_rating ON training_examples(rating);

CREATE TABLE IF NOT EXISTS seen_notifications (
    notif_key   TEXT PRIMARY KEY,
    post_id     TEXT,
    author_name TEXT,
    reply_text  TEXT,
    action_id   INTEGER,
    status      TEXT NOT NULL, -- 'queued' | 'ignored_team' | 'ignored_spam' | 'ignored_other'
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path=DB_PATH, timeout: float = 30.0):
        self.db = sqlite3.connect(path, timeout=timeout, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout = 30000")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns and tables introduced after a database was first created."""
        post_cols = {row[1] for row in self.db.execute("PRAGMA table_info(posts)")}
        if "approved_by" not in post_cols:
            self.db.execute("ALTER TABLE posts ADD COLUMN approved_by TEXT")
        if "primary_agent_id" not in post_cols:
            self.db.execute("ALTER TABLE posts ADD COLUMN primary_agent_id TEXT")
        if "existing_comments" not in post_cols:
            self.db.execute("ALTER TABLE posts ADD COLUMN existing_comments TEXT")

        act_cols = {row[1] for row in self.db.execute("PRAGMA table_info(agent_actions)")}
        if "target_action_id" not in act_cols:
            self.db.execute("ALTER TABLE agent_actions ADD COLUMN target_action_id INTEGER")
        if "delay_minutes" not in act_cols:
            self.db.execute("ALTER TABLE agent_actions ADD COLUMN delay_minutes INTEGER NOT NULL DEFAULT 0")

        self.db.execute("UPDATE posts SET status = 'unverified' WHERE status = 'failed' AND posted_at IS NOT NULL")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- scanning -------------------------------------------------------

    def has_post(self, post_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM posts WHERE post_id = ?", (post_id,)).fetchone() is not None

    def get_post(self, post_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM posts WHERE post_id = ?", (post_id,)).fetchone()

    def is_empty(self) -> bool:
        """True before the first scan has stored anything."""
        return self.db.execute("SELECT 1 FROM posts LIMIT 1").fetchone() is None

    def total_posts(self) -> int:
        row = self.db.execute("SELECT COUNT(*) FROM posts").fetchone()
        return row[0] if row else 0

    def known_post_ids(self) -> set[str]:
        """Return all post_ids already recorded in the database."""
        return {row[0] for row in self.db.execute("SELECT post_id FROM posts")}

    def claim_post(
        self, post: dict, group_url: str, status: str, error: str | None = None, baseline: bool = False
    ) -> tuple[bool, bool]:
        """Atomically insert a newly seen post. Returns (claimed, first_time_poster).

        Safe across parallel multi-agent scanners: only the first agent to claim a post_id
        gets claimed=True.
        """
        existing_json = json.dumps(post["comments"], ensure_ascii=False) if post.get("comments") else None
        author_id = post.get("author_id")
        cur = self.db.execute(
            """INSERT OR IGNORE INTO posts (post_id, group_url, url, author_id, author_name, text, created_at,
                                            first_seen, first_time_poster, status, existing_comments, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)""",
            (
                post["post_id"], group_url, post["url"], author_id, post.get("author_name"),
                post.get("text"), post.get("created_at"), _now(), status, existing_json, error,
            ),
        )
        if cur.rowcount == 0:
            self.db.commit()
            return False, False

        first_time = False
        if author_id:
            self.db.execute(
                """INSERT INTO authors (author_id, name, first_seen, post_count)
                   VALUES (?, ?, ?, 1)
                   ON CONFLICT(author_id) DO UPDATE SET post_count = post_count + 1""",
                (author_id, post.get("author_name"), _now()),
            )
            row = self.db.execute("SELECT post_count FROM authors WHERE author_id = ?", (author_id,)).fetchone()
            if row and row["post_count"] == 1 and not baseline:
                first_time = True
                self.db.execute(
                    "UPDATE posts SET first_time_poster = 1 WHERE post_id = ?", (post["post_id"],)
                )
        self.db.commit()
        return True, first_time

    def add_post(
        self, post: dict, group_url: str, status: str, error: str | None = None, baseline: bool = False
    ) -> bool:
        """Insert a newly seen post. Returns True if the author was never seen before."""
        _, first_time = self.claim_post(post, group_url, status, error=error, baseline=baseline)
        return first_time

    def save_existing_comments(self, post_id: str, comments: list[dict]) -> None:
        if not comments:
            return
        self.db.execute(
            "UPDATE posts SET existing_comments = ? WHERE post_id = ?",
            (json.dumps(comments, ensure_ascii=False), post_id),
        )
        self.db.commit()

    def get_existing_comments(self, post_id: str) -> list[dict]:
        row = self.db.execute("SELECT existing_comments FROM posts WHERE post_id = ?", (post_id,)).fetchone()
        if not row or not row["existing_comments"]:
            return []
        try:
            data = json.loads(row["existing_comments"])
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def discard_post(self, post_id: str) -> None:
        """Undo add_post (incl. the author count) so the next scan tries this post again."""
        row = self.db.execute(
            "SELECT author_id, first_time_poster FROM posts WHERE post_id = ?", (post_id,)
        ).fetchone()
        if row is None:
            return
        if row["author_id"]:
            if row["first_time_poster"]:
                self.db.execute("DELETE FROM authors WHERE author_id = ?", (row["author_id"],))
            else:
                self.db.execute(
                    "UPDATE authors SET post_count = post_count - 1 WHERE author_id = ?", (row["author_id"],)
                )
        self.db.execute("DELETE FROM posts WHERE post_id = ?", (post_id,))
        self.db.commit()

    def discard_unfinished(self) -> int:
        """Drop posts stuck in 'new' (scan was interrupted mid-draft) so they are drafted again."""
        rows = self.db.execute("SELECT post_id FROM posts WHERE status = 'new'").fetchall()
        for row in rows:
            self.discard_post(row["post_id"])
        return len(rows)

    def save_analysis(self, post_id: str, analysis: dict, status: str, primary_agent_id: str | None = None) -> None:
        self.db.execute(
            "UPDATE posts SET analysis = ?, draft = ?, status = ?, primary_agent_id = COALESCE(?, primary_agent_id) WHERE post_id = ?",
            (json.dumps(analysis, ensure_ascii=False), analysis.get("reply") or None, status, primary_agent_id, post_id),
        )
        self.db.commit()

    # ---- legacy / post-level review & posting ----------------------------

    def by_status(self, status: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM posts WHERE status = ? ORDER BY first_seen", (status,)
        ).fetchall()

    def legacy_approved(self) -> list[sqlite3.Row]:
        """Approved posts that do not have a managed agent_actions record."""
        return self.db.execute(
            """SELECT p.* FROM posts p
               WHERE p.status = 'approved'
                 AND p.final_comment IS NOT NULL AND p.final_comment != ''
                 AND NOT EXISTS (
                     SELECT 1 FROM agent_actions a WHERE a.post_id = p.post_id AND a.action_type = 'comment'
                 )
               ORDER BY p.first_seen"""
        ).fetchall()

    def approve(self, post_id: str, comment: str, by: str = "review", primary_agent_id: str | None = None) -> None:
        self.db.execute(
            """UPDATE posts
               SET status = 'approved', final_comment = ?, approved_by = ?,
                   primary_agent_id = COALESCE(?, primary_agent_id)
               WHERE post_id = ?""",
            (comment, by, primary_agent_id, post_id),
        )
        self.db.commit()

    def set_status(self, post_id: str, status: str, error: str | None = None) -> None:
        self.db.execute("UPDATE posts SET status = ?, error = ? WHERE post_id = ?", (status, error, post_id))
        self.db.commit()

    def mark_posted(self, post_id: str, final_comment: str | None = None, approved_by: str | None = None) -> None:
        self.db.execute(
            """UPDATE posts
               SET status = 'posted', posted_at = ?, error = NULL,
                   final_comment = COALESCE(?, final_comment, draft),
                   approved_by = COALESCE(?, approved_by)
               WHERE post_id = ?""",
            (_now(), final_comment, approved_by, post_id),
        )
        self.db.commit()

    def mark_unverified(self, post_id: str, error: str) -> None:
        """Comment was submitted but not seen on the page. It is in the history and counts toward the daily cap."""
        self.db.execute(
            "UPDATE posts SET status = 'unverified', posted_at = ?, error = ? WHERE post_id = ?",
            (_now(), error, post_id),
        )
        self.db.commit()

    # ---- history --------------------------------------------------------

    def history(self, limit: int | None = None) -> list[dict]:
        """Combined executed actions (multi-agent + legacy posts), newest first."""
        rows = self.db.execute(
            """SELECT a.executed_at AS commented_at, a.status, a.agent_id, a.action_type,
                      p.group_url, p.url, p.author_name, p.created_at AS post_created_at,
                      p.text AS post_text, p.analysis, p.draft,
                      a.content AS final_comment, a.approved_by, a.target_agent_id
               FROM agent_actions a
               JOIN posts p ON a.post_id = p.post_id
               WHERE a.executed_at IS NOT NULL
                 AND a.action_type IN ('comment', 'reply', 'like_and_reply', 'like')
               ORDER BY a.executed_at DESC"""
        ).fetchall()

        items = [dict(r) for r in rows]

        # Include legacy posts that have no corresponding agent_actions
        legacy_rows = self.db.execute(
            """SELECT p.posted_at AS commented_at, p.status,
                      COALESCE(p.primary_agent_id, 'default') AS agent_id,
                      'comment' AS action_type,
                      p.group_url, p.url, p.author_name, p.created_at AS post_created_at,
                      p.text AS post_text, p.analysis, p.draft,
                      p.final_comment, p.approved_by, NULL AS target_agent_id
               FROM posts p
               WHERE p.posted_at IS NOT NULL
                 AND NOT EXISTS (SELECT 1 FROM agent_actions a WHERE a.post_id = p.post_id)
               ORDER BY p.posted_at DESC"""
        ).fetchall()

        items.extend(dict(r) for r in legacy_rows)
        items.sort(key=lambda x: x["commented_at"] or "", reverse=True)
        if limit:
            items = items[: int(limit)]
        return items

    def export_history(self, path) -> int:
        """Write the full comment & engagement history to CSV. Returns row count."""
        rows = self.history()
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "commented_at", "status", "agent_id", "action_type", "group", "post_url", "author",
                "post_written_at", "post_text", "questions", "travel_dates", "draft", "comment",
                "target_agent_id", "approved_by",
            ])
            for r in rows:
                analysis = json.loads(r["analysis"]) if r.get("analysis") else {}
                written = (
                    dt.datetime.fromtimestamp(r["post_created_at"]).isoformat(timespec="minutes")
                    if r.get("post_created_at") else ""
                )
                writer.writerow([
                    r["commented_at"], r["status"], r["agent_id"], r["action_type"],
                    r["group_url"], r["url"], r["author_name"] or "", written,
                    r["post_text"] or "", "; ".join(analysis.get("questions") or []),
                    analysis.get("travel_dates") or "", r["draft"] or "",
                    r["final_comment"] or "", r.get("target_agent_id") or "", r["approved_by"] or "",
                ])
        return len(rows)

    def posted_today(self) -> int:
        """Comments submitted today across legacy posts + agent_actions."""
        today = dt.date.today().isoformat()
        row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions
               WHERE executed_at IS NOT NULL
                 AND action_type IN ('comment', 'reply', 'like_and_reply')
                 AND substr(executed_at, 1, 10) = ?""",
            (today,),
        ).fetchone()
        act_count = row[0] if row else 0
        legacy_row = self.db.execute(
            """SELECT COUNT(*) FROM posts p
               WHERE p.posted_at IS NOT NULL AND substr(p.posted_at, 1, 10) = ?
                 AND NOT EXISTS (SELECT 1 FROM agent_actions a WHERE a.post_id = p.post_id)""",
            (today,),
        ).fetchone()
        return act_count + (legacy_row[0] if legacy_row else 0)

    def counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT status, COUNT(*) FROM posts GROUP BY status").fetchall()
        return {r[0]: r[1] for r in rows}

    # ---- multi-agent coordination actions -------------------------------

    def add_action(
        self,
        post_id: str,
        agent_id: str,
        action_type: str,
        content: str = "",
        target_action_id: int | None = None,
        target_agent_id: str | None = None,
        target_comment_text: str | None = None,
        confidence: str = "medium",
        analysis: dict | None = None,
        status: str = "pending",
        approved_by: str | None = None,
        delay_minutes: int = 0,
        scheduled_after: str | None = None,
    ) -> int:
        cur = self.db.execute(
            """INSERT INTO agent_actions (
                   post_id, agent_id, action_type, target_action_id, target_agent_id,
                   target_comment_text, content, confidence, analysis, status, approved_by,
                   delay_minutes, scheduled_after, created_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                post_id, agent_id, action_type, target_action_id, target_agent_id,
                target_comment_text, content, confidence,
                json.dumps(analysis, ensure_ascii=False) if analysis else None,
                status, approved_by, delay_minutes, scheduled_after, _now(),
            ),
        )
        self.db.commit()
        return cur.lastrowid

    def get_post_actions(self, post_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM agent_actions WHERE post_id = ? ORDER BY action_id", (post_id,)
        ).fetchall()

    def has_agent_acted(self, post_id: str, agent_id: str) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM agent_actions WHERE post_id = ? AND agent_id = ? LIMIT 1",
            (post_id, agent_id),
        ).fetchone()
        return row is not None

    def get_primary_comment(self, post_id: str, include_pending: bool = False) -> dict | None:
        """Find the primary top-level comment made on this post by our agents (or legacy posts)."""
        statuses = ("posted", "approved", "unverified", "pending") if include_pending else ("posted", "approved", "unverified")
        placeholders = ",".join("?" for _ in statuses)
        row = self.db.execute(
            f"""SELECT * FROM agent_actions
                WHERE post_id = ? AND action_type = 'comment' AND status IN ({placeholders})
                ORDER BY action_id LIMIT 1""",
            (post_id, *statuses),
        ).fetchone()
        if row:
            return {
                "action_id": row["action_id"],
                "agent_id": row["agent_id"],
                "content": row["content"],
                "status": row["status"],
                "executed_at": row["executed_at"],
            }
        p = self.db.execute("SELECT * FROM posts WHERE post_id = ?", (post_id,)).fetchone()
        p_statuses = ("posted", "approved", "unverified", "pending") if include_pending else ("posted", "approved", "unverified")
        if p and (p["final_comment"] or p["draft"]) and p["status"] in p_statuses:
            return {
                "action_id": None,
                "agent_id": p["primary_agent_id"] or "default",
                "content": p["final_comment"] or p["draft"],
                "status": p["status"],
                "executed_at": p["posted_at"],
            }
        return None

    def get_existing_replies(self, post_id: str) -> list[str]:
        """Return replies already planned or posted on this post so subsequent agents don't repeat them."""
        rows = self.db.execute(
            """SELECT content FROM agent_actions
               WHERE post_id = ? AND action_type IN ('reply', 'like_and_reply')
                 AND status IN ('posted', 'approved', 'unverified', 'pending')
                 AND content IS NOT NULL AND content != ''
               ORDER BY action_id""",
            (post_id,),
        ).fetchall()
        return [r["content"] for r in rows]

    def posts_ready_for_collaboration(self) -> list[sqlite3.Row]:
        """Posts where our primary comment is approved/posted and has text."""
        return self.db.execute(
            """SELECT DISTINCT p.*
               FROM posts p
               JOIN agent_actions a ON a.post_id = p.post_id
               WHERE a.action_type = 'comment'
                 AND a.status IN ('posted', 'unverified', 'approved')
                 AND p.text IS NOT NULL AND p.text != ''"""
        ).fetchall()

    def pending_actions(self, agent_id: str | None = None) -> list[sqlite3.Row]:
        sql = """SELECT a.*, p.url, p.text AS post_text, p.author_name AS post_author,
                        COALESCE(t.content, a.target_comment_text) AS live_target_comment
                 FROM agent_actions a
                 JOIN posts p ON a.post_id = p.post_id
                 LEFT JOIN agent_actions t ON a.target_action_id = t.action_id
                 WHERE a.status = 'pending'
                   AND (a.target_action_id IS NULL OR t.status NOT IN ('skipped', 'failed'))"""
        params: list = []
        if agent_id:
            sql += " AND a.agent_id = ?"
            params.append(agent_id)
        # Prioritize inbound client replies, then desert safari prospects, then tour/booking inquiries, then others.
        # Match keywords against the visitor's post text only (not our reply, which contains "edtourism.com").
        hay = "lower(COALESCE(p.text, ''))"
        sql += (
            " ORDER BY CASE "
            "WHEN json_extract(a.analysis, '$.kind') = 'client_reply' THEN 0 "
            "WHEN a.action_type IN ('reply', 'like_and_reply') THEN 1 "
            "ELSE 2 END, "
            f"CASE WHEN {hay} GLOB '*safari*' OR {hay} GLOB '*dune*' OR {hay} GLOB '*quad*' "
            f"OR {hay} GLOB '*buggy*' OR {hay} GLOB '*camel*' OR {hay} GLOB '*bbq*' THEN 0 "
            f"WHEN {hay} GLOB '*package*' OR {hay} GLOB '*book*' OR {hay} GLOB '*tour*' "
            f"OR {hay} GLOB '*ticket*' OR {hay} GLOB '*agency*' OR {hay} GLOB '*recommend*' "
            f"OR {hay} GLOB '*itinerary*' OR {hay} GLOB '*price*' THEN 1 "
            "ELSE 2 END, a.action_id"
        )
        return self.db.execute(sql, params).fetchall()

    def due_actions(self, agent_id: str | None = None) -> list[sqlite3.Row]:
        """Approved actions whose parent comment (if any) is posted AND scheduled time has arrived."""
        now = _now()
        sql = """SELECT a.*, p.url, p.group_url, p.text AS post_text, p.author_name AS post_author,
                        COALESCE(t.content, a.target_comment_text) AS live_target_comment
                 FROM agent_actions a
                 JOIN posts p ON a.post_id = p.post_id
                 LEFT JOIN agent_actions t ON a.target_action_id = t.action_id
                 WHERE a.status = 'approved'
                   AND (a.scheduled_after IS NULL OR a.scheduled_after <= ?)
                   AND (a.target_action_id IS NULL OR t.status IN ('posted', 'unverified'))"""
        params: list = [now]
        if agent_id:
            sql += " AND a.agent_id = ?"
            params.append(agent_id)
        # Prioritize inbound client replies, then desert safari prospects, then tour/booking inquiries, then others.
        # Match keywords against the visitor's post text only (not our reply, which contains "edtourism.com").
        hay = "lower(COALESCE(p.text, ''))"
        sql += (
            " ORDER BY CASE "
            "WHEN json_extract(a.analysis, '$.kind') = 'client_reply' THEN 0 "
            "WHEN a.action_type IN ('reply', 'like_and_reply') THEN 1 "
            "ELSE 2 END, "
            f"CASE WHEN {hay} GLOB '*safari*' OR {hay} GLOB '*dune*' OR {hay} GLOB '*quad*' "
            f"OR {hay} GLOB '*buggy*' OR {hay} GLOB '*camel*' OR {hay} GLOB '*bbq*' THEN 0 "
            f"WHEN {hay} GLOB '*package*' OR {hay} GLOB '*book*' OR {hay} GLOB '*tour*' "
            f"OR {hay} GLOB '*ticket*' OR {hay} GLOB '*agency*' OR {hay} GLOB '*recommend*' "
            f"OR {hay} GLOB '*itinerary*' OR {hay} GLOB '*price*' THEN 1 "
            "ELSE 2 END, a.action_id"
        )
        return self.db.execute(sql, params).fetchall()

    def waiting_delay_count(self, agent_id: str) -> int:
        """Approved actions still waiting for their natural delay or parent comment."""
        now = _now()
        row = self.db.execute(
            """SELECT COUNT(*)
               FROM agent_actions a
               LEFT JOIN agent_actions t ON a.target_action_id = t.action_id
               WHERE a.agent_id = ? AND a.status = 'approved'
                 AND (
                     (a.scheduled_after IS NOT NULL AND a.scheduled_after > ?)
                     OR (a.target_action_id IS NOT NULL AND t.status NOT IN ('posted', 'unverified'))
                 )""",
            (agent_id, now),
        ).fetchone()
        return row[0] if row else 0

    def approve_action(self, action_id: int, content: str | None = None, by: str = "review") -> None:
        row = self.db.execute("SELECT * FROM agent_actions WHERE action_id = ?", (action_id,)).fetchone()
        if row is None:
            return
        final_text = content if content is not None else row["content"]
        self.db.execute(
            "UPDATE agent_actions SET status = 'approved', content = ?, approved_by = ? WHERE action_id = ?",
            (final_text, by, action_id),
        )
        # Keep posts table and dependent child actions in sync when a primary comment is edited/approved.
        if row["action_type"] == "comment":
            self.db.execute(
                """UPDATE posts
                   SET status = 'approved', final_comment = ?, approved_by = ?,
                       primary_agent_id = COALESCE(primary_agent_id, ?)
                   WHERE post_id = ? AND status IN ('pending', 'new', 'approved')""",
                (final_text, by, row["agent_id"], row["post_id"]),
            )
            self.db.execute(
                "UPDATE agent_actions SET target_comment_text = ? WHERE target_action_id = ?",
                (final_text, action_id),
            )
        self.db.commit()

    def set_action_status(self, action_id: int, status: str, error: str | None = None) -> None:
        row = self.db.execute("SELECT * FROM agent_actions WHERE action_id = ?", (action_id,)).fetchone()
        self.db.execute(
            "UPDATE agent_actions SET status = ?, error = ? WHERE action_id = ?",
            (status, error, action_id),
        )
        if status in ("skipped", "failed", "pending_approval"):
            # Cancel dependent pending/approved descendant actions across multi-step funnel chains.
            reason = (
                "parent awaiting admin approval"
                if status == "pending_approval"
                else f"parent action {status}"
            )
            queue = [action_id]
            while queue:
                pid = queue.pop(0)
                children = self.db.execute(
                    """SELECT action_id FROM agent_actions
                       WHERE target_action_id = ? AND status IN ('pending', 'approved')""",
                    (pid,),
                ).fetchall()
                for child in children:
                    cid = child["action_id"]
                    self.db.execute(
                        "UPDATE agent_actions SET status = 'skipped', error = ? WHERE action_id = ?",
                        (reason, cid),
                    )
                    queue.append(cid)
        if row and row["action_type"] == "comment" and status in ("skipped", "failed", "pending_approval"):
            if status in ("skipped", "pending_approval"):
                self.db.execute(
                    "UPDATE posts SET status = 'skipped', error = COALESCE(?, error) WHERE post_id = ? AND status IN ('pending', 'approved')",
                    (error, row["post_id"]),
                )
            elif status == "failed":
                self.db.execute(
                    "UPDATE posts SET status = 'failed', error = ? WHERE post_id = ? AND status IN ('pending', 'approved')",
                    (error, row["post_id"]),
                )
        self.db.commit()

    def mark_action_pending_approval(self, action_id: int, error: str) -> None:
        """Record a submitted comment/reply held by group admins ('Pending').

        Sets executed_at so it still counts against daily & per-group caps, while skipping
        dependent teammate replies that cannot find an invisible comment.
        """
        now_iso = _now()
        self.db.execute(
            "UPDATE agent_actions SET executed_at = ? WHERE action_id = ?",
            (now_iso, action_id),
        )
        self.set_action_status(action_id, "pending_approval", error=error)

    def mark_action_executed(self, action_id: int, unverified_error: str | None = None) -> None:
        now_dt = dt.datetime.now()
        now_iso = now_dt.isoformat(timespec="seconds")
        status = "unverified" if unverified_error else "posted"
        row = self.db.execute("SELECT * FROM agent_actions WHERE action_id = ?", (action_id,)).fetchone()
        self.db.execute(
            "UPDATE agent_actions SET status = ?, error = ?, executed_at = ? WHERE action_id = ?",
            (status, unverified_error, now_iso, action_id),
        )
        if row:
            if row["action_type"] == "comment":
                # Sync posts table if this is the first posted comment or legacy sync.
                self.db.execute(
                    """UPDATE posts
                       SET status = ?, posted_at = COALESCE(posted_at, ?),
                           final_comment = COALESCE(final_comment, ?),
                           approved_by = COALESCE(approved_by, ?),
                           primary_agent_id = COALESCE(primary_agent_id, ?),
                           error = ?
                       WHERE post_id = ?""",
                    (status, now_iso, row["content"], row["approved_by"], row["agent_id"], unverified_error, row["post_id"]),
                )
            # Re-anchor child actions' scheduled_after relative to the ACTUAL execution timestamp!
            children = self.db.execute(
                "SELECT action_id, delay_minutes FROM agent_actions WHERE target_action_id = ? AND status IN ('pending', 'approved')",
                (action_id,),
            ).fetchall()
            for child in children:
                delay = int(child["delay_minutes"] or 0)
                sched = (now_dt + dt.timedelta(minutes=delay)).isoformat(timespec="seconds")
                self.db.execute(
                    "UPDATE agent_actions SET scheduled_after = ?, target_comment_text = ? WHERE action_id = ?",
                    (sched, row["content"], child["action_id"]),
                )
        self.db.commit()

    def posted_today_by_agent(self, agent_id: str) -> int:
        today = dt.date.today().isoformat()
        row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions
               WHERE agent_id = ? AND executed_at IS NOT NULL
                 AND action_type IN ('comment', 'reply', 'like_and_reply', 'like')
                 AND substr(executed_at, 1, 10) = ?""",
            (agent_id, today),
        ).fetchone()
        return row[0] if row else 0

    def posted_today_by_agent_in_group(self, agent_id: str, group_url: str) -> int:
        """Count top-level comments submitted today by agent_id in a specific group."""
        norm = (group_url or "").strip().rstrip("/")
        if not norm:
            return 0
        today = dt.date.today().isoformat()
        row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions a
               JOIN posts p ON a.post_id = p.post_id
               WHERE a.agent_id = ? AND a.executed_at IS NOT NULL
                 AND a.action_type = 'comment'
                 AND substr(a.executed_at, 1, 10) = ?
                 AND rtrim(COALESCE(p.group_url, ''), '/') = ?""",
            (agent_id, today, norm),
        ).fetchone()
        return row[0] if row else 0

    def link_replies_today_by_agent(self, agent_id: str) -> int:
        """Count non-inbound actions containing an external URL posted by agent_id today."""
        today = dt.date.today().isoformat()
        row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions
               WHERE agent_id = ? AND executed_at IS NOT NULL
                 AND action_type IN ('comment', 'reply', 'like_and_reply')
                 AND COALESCE(json_extract(analysis, '$.kind'), '') != 'client_reply'
                 AND (lower(COALESCE(content, '')) LIKE '%http://%'
                      OR lower(COALESCE(content, '')) LIKE '%https://%')
                 AND substr(executed_at, 1, 10) = ?""",
            (agent_id, today),
        ).fetchone()
        return row[0] if row else 0

    def client_replies_today_by_agent(self, agent_id: str) -> int:
        """Count inbound client-reply actions executed by agent_id today."""
        today = dt.date.today().isoformat()
        row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions
               WHERE agent_id = ? AND executed_at IS NOT NULL
                 AND json_extract(analysis, '$.kind') = 'client_reply'
                 AND substr(executed_at, 1, 10) = ?""",
            (agent_id, today),
        ).fetchone()
        return row[0] if row else 0

    def has_seen_notification(self, notif_key: str) -> bool:
        return self.db.execute(
            "SELECT 1 FROM seen_notifications WHERE notif_key = ?", (notif_key,)
        ).fetchone() is not None

    def mark_notification_seen(
        self,
        notif_key: str,
        post_id: str,
        author_name: str,
        reply_text: str,
        status: str,
        action_id: int | None = None,
    ) -> None:
        self.db.execute(
            """INSERT OR IGNORE INTO seen_notifications
               (notif_key, post_id, author_name, reply_text, action_id, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (notif_key, post_id, author_name, reply_text, action_id, status, _now()),
        )
        self.db.commit()

    def is_own_comment_text(self, text: str) -> bool:
        """Return True if text matches a comment/reply written by any of our own agents."""
        norm = " ".join((text or "").lower().split())
        if len(norm) < 12:
            return False
        snip = norm[:40]
        rows = self.db.execute(
            """SELECT content FROM agent_actions
               WHERE status IN ('approved', 'posted', 'unverified', 'pending')
                 AND content IS NOT NULL AND length(content) >= 12"""
        ).fetchall()
        for r in rows:
            cand = " ".join((r["content"] or "").lower().split())
            if snip in cand or (len(cand) >= 12 and cand[:40] in norm):
                return True
        return False

    def ensure_notification_post(
        self, post_id: str, url: str, author_name: str = "", text: str = ""
    ) -> None:
        """Ensure posts has a row for an older post referenced by a Facebook notification."""
        self.db.execute(
            """INSERT OR IGNORE INTO posts
               (post_id, group_url, url, author_id, author_name, text, created_at,
                first_seen, first_time_poster, status)
               VALUES (?, ?, ?, '', ?, ?, '', ?, 0, 'engaged')""",
            (post_id, url, url, author_name, text, _now()),
        )
        self.db.commit()

    def recent_action_issues(self, limit: int = 5) -> list[sqlite3.Row]:
        return self.db.execute(
            """SELECT a.agent_id, a.action_type, a.status, a.error, p.url
               FROM agent_actions a
               JOIN posts p ON a.post_id = p.post_id
               WHERE a.status IN ('failed', 'unverified')
               ORDER BY a.action_id DESC LIMIT ?""",
            (limit,),
        ).fetchall()

    # ---- bulk review helpers --------------------------------------------

    def approve_all_pending(self, agent_id: str | None = None) -> int:
        rows = self.pending_actions(agent_id=agent_id)
        for row in rows:
            self.approve_action(row["action_id"], by="review")
        return len(rows)

    def skip_all_pending(self, agent_id: str | None = None) -> int:
        rows = self.pending_actions(agent_id=agent_id)
        for row in rows:
            self.set_action_status(row["action_id"], "skipped")
        return len(rows)

    # ---- continuous training & feedback ---------------------------------

    def record_training_example(
        self,
        post_text: str,
        reply_text: str,
        rating: str = "good",
        source: str = "auto_posted",
        feedback_note: str = "",
        post_id: str | None = None,
        agent_id: str | None = None,
        overwrite_human: bool = True,
    ) -> int:
        """Save or update a training example used to continuously improve future replies."""
        clean_post = str(post_text or "").strip()
        clean_reply = str(reply_text or "").strip()
        if not clean_post or not clean_reply:
            return 0
        norm_rating = rating if rating in ("good", "edited", "bad") else "good"
        now = _now()

        if post_id:
            existing = self.db.execute(
                "SELECT example_id, source FROM training_examples WHERE post_id = ? ORDER BY example_id LIMIT 1",
                (post_id,),
            ).fetchone()
            if existing:
                is_human = existing["source"] in ("user_good", "user_edited", "user_bad", "manual")
                if is_human and not overwrite_human:
                    return int(existing["example_id"])
                self.db.execute(
                    """UPDATE training_examples
                       SET post_text = ?, reply_text = ?, rating = ?, feedback_note = ?, source = ?,
                           agent_id = COALESCE(?, agent_id), updated_at = ?
                       WHERE example_id = ?""",
                    (clean_post, clean_reply, norm_rating, feedback_note or "", source, agent_id, now, existing["example_id"]),
                )
                self.db.commit()
                return int(existing["example_id"])

        cur = self.db.execute(
            """INSERT INTO training_examples (
                   post_id, agent_id, post_text, reply_text, rating, feedback_note, source, created_at, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (post_id, agent_id, clean_post, clean_reply, norm_rating, feedback_note or "", source, now, now),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def set_training_rating(
        self,
        example_id: int,
        rating: str,
        reply_text: str | None = None,
        feedback_note: str | None = None,
    ) -> None:
        norm_rating = rating if rating in ("good", "edited", "bad") else "good"
        source = "user_bad" if norm_rating == "bad" else ("user_edited" if norm_rating == "edited" else "user_good")
        self.db.execute(
            """UPDATE training_examples
               SET rating = ?,
                   source = CASE WHEN source = 'manual' AND ? != 'bad' THEN 'manual' ELSE ? END,
                   reply_text = COALESCE(?, reply_text),
                   feedback_note = COALESCE(?, feedback_note),
                   updated_at = ?
               WHERE example_id = ?""",
            (norm_rating, norm_rating, source, reply_text, feedback_note, _now(), example_id),
        )
        self.db.commit()

    def delete_training_example(self, example_id: int) -> None:
        self.db.execute("DELETE FROM training_examples WHERE example_id = ?", (example_id,))
        self.db.commit()

    def list_training_examples(self, limit: int = 100) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM training_examples ORDER BY updated_at DESC, example_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]

    def rate_action_training(
        self,
        action_id: int,
        rating: str,
        edited_reply: str | None = None,
        feedback_note: str = "",
    ) -> dict:
        """Record human feedback (good / bad / edited) on a drafted or posted action."""
        row = self.db.execute(
            """SELECT a.*, p.text AS post_text
               FROM agent_actions a
               JOIN posts p ON a.post_id = p.post_id
               WHERE a.action_id = ?""",
            (action_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Action {action_id} not found")

        clean_edit = (edited_reply or "").strip()
        final_reply = clean_edit or (row["content"] or "").strip()
        if clean_edit:
            eff_rating = "edited"
            source = "user_edited"
            if row["status"] in ("pending", "approved"):
                self.approve_action(action_id, content=clean_edit, by="edited")
        elif rating == "bad":
            eff_rating = "bad"
            source = "user_bad"
            if row["status"] in ("pending", "approved"):
                self.set_action_status(action_id, "skipped")
        else:
            eff_rating = "good"
            source = "user_good"
            if row["status"] == "pending":
                self.approve_action(action_id, by="review")

        ex_id = self.record_training_example(
            post_text=row["post_text"] or "",
            reply_text=final_reply or (row["target_comment_text"] or "(like)"),
            rating=eff_rating,
            source=source,
            feedback_note=feedback_note,
            post_id=row["post_id"],
            agent_id=row["agent_id"],
            overwrite_human=True,
        )
        return {"example_id": ex_id, "rating": eff_rating, "source": source, "action_id": action_id}

    def relevant_training_examples(
        self,
        post_text: str,
        max_good: int = 4,
        max_bad: int = 3,
    ) -> tuple[list[dict], list[dict]]:
        """Retrieve relevant good examples and recent bad/avoid rules without blocking readers."""
        stop_words = {"the", "and", "for", "with", "this", "that", "from", "have", "what", "when", "where", "your", "are"}
        tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", (post_text or "").lower())
            if w not in stop_words
        }
        source_weight = {"user_edited": 6, "user_good": 5, "manual": 5, "auto_posted": 2, "user_bad": 4}

        good_rows = [
            dict(r) for r in self.db.execute(
                "SELECT * FROM training_examples WHERE rating IN ('good', 'edited') ORDER BY updated_at DESC, example_id DESC LIMIT 200"
            ).fetchall()
        ]
        for row in good_rows:
            row_tokens = set(re.findall(r"[a-z0-9]{3,}", (row["post_text"] or "").lower())) - stop_words
            overlap = len(tokens & row_tokens)
            row["_score"] = source_weight.get(row["source"], 1) + overlap * 3
        good_rows.sort(key=lambda r: (r["_score"], r["updated_at"], r["example_id"]), reverse=True)
        chosen_good = good_rows[: max(0, int(max_good))]

        bad_rows = [
            dict(r) for r in self.db.execute(
                "SELECT * FROM training_examples WHERE rating = 'bad' ORDER BY updated_at DESC, example_id DESC LIMIT 50"
            ).fetchall()
        ]
        chosen_bad = bad_rows[: max(0, int(max_bad))]
        return chosen_good, chosen_bad

    def training_stats(self) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT rating, source, COUNT(*) AS cnt FROM training_examples GROUP BY rating, source"
        ).fetchall()
        stats = {"total": 0, "good": 0, "edited": 0, "bad": 0, "auto_captured": 0, "manual_or_human": 0}
        for r in rows:
            cnt = int(r["cnt"])
            stats["total"] += cnt
            if r["rating"] in ("good", "edited", "bad"):
                stats[r["rating"]] += cnt
            if r["source"] == "auto_posted":
                stats["auto_captured"] += cnt
            else:
                stats["manual_or_human"] += cnt
        return stats

    def export_training_jsonl(self, path, destination: str = "Dubai, UAE") -> int:
        """Export positive/edited examples in OpenAI/Qwen chat JSONL format for offline fine-tuning."""
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = self.db.execute(
            """SELECT post_text, reply_text, rating, source
               FROM training_examples
               WHERE rating IN ('good', 'edited')
               ORDER BY example_id ASC"""
        ).fetchall()
        sys_msg = (
            f"You are a helpful local tourism assistant in {destination}. "
            "Answer visitor questions naturally and accurately in one or two short sentences."
        )
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                record = {
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": r["post_text"]},
                        {"role": "assistant", "content": r["reply_text"]},
                    ],
                    "meta": {"rating": r["rating"], "source": r["source"]},
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(rows)

    # ---- dashboard analytics & feeds ------------------------------------

    def dashboard_summary(self, agents: dict[str, dict] | None = None) -> dict:
        action_rows = self.db.execute("SELECT status, COUNT(*) AS cnt FROM agent_actions GROUP BY status").fetchall()
        actions_by_status = {r["status"]: int(r["cnt"]) for r in action_rows}

        exec_row = self.db.execute(
            """SELECT COUNT(*) FROM agent_actions
               WHERE executed_at IS NOT NULL AND status IN ('posted', 'unverified')"""
        ).fetchone()
        legacy_exec = self.db.execute(
            """SELECT COUNT(*) FROM posts p
               WHERE p.posted_at IS NOT NULL AND p.status IN ('posted', 'unverified')
                 AND NOT EXISTS (SELECT 1 FROM agent_actions a WHERE a.post_id = p.post_id)"""
        ).fetchone()

        per_agent: list[dict] = []
        for aid, acfg in (agents or {}).items():
            posted_today = self.posted_today_by_agent(aid)
            due_now = len(self.due_actions(agent_id=aid))
            waiting_delay = self.waiting_delay_count(aid)
            pending_cnt = len(self.pending_actions(agent_id=aid))
            failed_row = self.db.execute(
                "SELECT COUNT(*) FROM agent_actions WHERE agent_id = ? AND status IN ('failed', 'unverified')",
                (aid,),
            ).fetchone()
            per_agent.append({
                "agent_id": aid,
                "name": acfg.get("name", aid),
                "groups_count": len(acfg.get("groups") or []),
                "max_per_day": int(acfg.get("post", {}).get("max_per_day", 15)),
                "posted_today": posted_today,
                "due_now": due_now,
                "waiting_delay": waiting_delay,
                "pending": pending_cnt,
                "issues": int(failed_row[0]) if failed_row else 0,
            })

        return {
            "total_posts": self.total_posts(),
            "posts_by_status": self.counts(),
            "actions_by_status": actions_by_status,
            "posted_today": self.posted_today(),
            "total_commented_all_time": (int(exec_row[0]) if exec_row else 0) + (int(legacy_exec[0]) if legacy_exec else 0),
            "per_agent": per_agent,
            "training": self.training_stats(),
        }

    def list_actions_detailed(
        self,
        status: str = "all",
        agent_id: str | None = None,
        search: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """Return multi-agent actions (plus legacy executed posts when appropriate) with post & training rating."""
        sql = """SELECT a.action_id, a.post_id, a.agent_id, a.action_type, a.target_action_id,
                        a.target_agent_id, a.target_comment_text, a.content, a.confidence,
                        a.status, a.approved_by, a.error, a.delay_minutes, a.scheduled_after,
                        a.created_at, a.executed_at,
                        p.group_url, p.url, p.author_name, p.text AS post_text, p.created_at AS post_created_at,
                        te.example_id AS training_example_id, te.rating AS training_rating,
                        te.feedback_note AS training_note
                 FROM agent_actions a
                 JOIN posts p ON a.post_id = p.post_id
                 LEFT JOIN training_examples te ON te.post_id = a.post_id
                 WHERE 1=1"""
        params: list = []
        if status and status != "all":
            if status == "executed":
                sql += " AND a.status IN ('posted', 'unverified')"
            else:
                sql += " AND a.status = ?"
                params.append(status)
        else:
            sql += " AND a.action_type != 'skip'"
        if agent_id and agent_id != "all":
            sql += " AND a.agent_id = ?"
            params.append(agent_id)
        if search:
            like = f"%{search.strip()}%"
            sql += " AND (p.text LIKE ? OR a.content LIKE ? OR p.author_name LIKE ? OR p.group_url LIKE ?)"
            params.extend([like, like, like, like])
        sql += " ORDER BY COALESCE(a.executed_at, a.created_at) DESC, a.action_id DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    def list_posts_detailed(
        self,
        status: str = "all",
        search: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        sql = """SELECT p.post_id, p.group_url, p.url, p.author_name, p.text, p.created_at,
                        p.first_seen, p.first_time_poster, p.status, p.analysis, p.draft,
                        p.final_comment, p.approved_by, p.primary_agent_id, p.error, p.posted_at
                 FROM posts p
                 WHERE 1=1"""
        params: list = []
        if status and status != "all":
            sql += " AND p.status = ?"
            params.append(status)
        if search:
            like = f"%{search.strip()}%"
            sql += " AND (p.text LIKE ? OR p.draft LIKE ? OR p.final_comment LIKE ? OR p.author_name LIKE ? OR p.group_url LIKE ?)"
            params.extend([like, like, like, like, like])
        sql += " ORDER BY p.first_seen DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        return [dict(r) for r in self.db.execute(sql, params).fetchall()]

    def group_stats(self, groups: list[str]) -> list[dict]:
        """Return scraped post and commented counts aggregated per configured group URL."""
        rows = self.db.execute(
            """SELECT p.group_url,
                      COUNT(DISTINCT p.post_id) AS posts_seen,
                      SUM(CASE WHEN p.status = 'ignored' THEN 1 ELSE 0 END) AS ignored_posts,
                      COUNT(DISTINCT CASE WHEN a.status IN ('posted', 'unverified') THEN a.action_id END) AS comments_posted,
                      COUNT(DISTINCT CASE WHEN a.status IN ('approved', 'pending') THEN a.action_id END) AS queued_actions
               FROM posts p
               LEFT JOIN agent_actions a ON a.post_id = p.post_id
               GROUP BY p.group_url"""
        ).fetchall()
        by_url: dict[str, dict] = {}
        for r in rows:
            key = (r["group_url"] or "").rstrip("/")
            entry = by_url.setdefault(key, {"posts_seen": 0, "ignored_posts": 0, "comments_posted": 0, "queued_actions": 0})
            entry["posts_seen"] += int(r["posts_seen"] or 0)
            entry["ignored_posts"] += int(r["ignored_posts"] or 0)
            entry["comments_posted"] += int(r["comments_posted"] or 0)
            entry["queued_actions"] += int(r["queued_actions"] or 0)

        result = []
        seen_keys: set[str] = set()
        for g in groups:
            key = g.rstrip("/")
            seen_keys.add(key)
            stats = by_url.get(key, {"posts_seen": 0, "ignored_posts": 0, "comments_posted": 0, "queued_actions": 0})
            result.append({"group_url": g, **stats})
        return result
