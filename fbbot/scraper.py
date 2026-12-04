"""Read new posts from a Facebook group feed.

Facebook's HTML uses random class names that change often, so instead of
parsing the page we read the JSON data Facebook itself loads:
  1. JSON embedded in <script type="application/json"> on first load
  2. /api/graphql/ responses fired while we scroll the feed
Every post in that data is a dict with "__typename": "Story" and a post URL.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
from collections import deque
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

if TYPE_CHECKING:
    from playwright.sync_api import BrowserContext

from .browser import ensure_logged_in
from .config import DEBUG_DIR

POST_URL_RE = re.compile(r"/groups/([^/?#]+)/(?:posts|permalink)/(\d+)")
# A shared post nests the original post here. Its text, time and author are not the
# sharer's, and it may belong to another group, so the parser never looks inside it.
SKIP_KEYS = frozenset({"attached_story"})


# ---- JSON helpers ---------------------------------------------------------

def parse_blob(text: str) -> list:
    """Parse a Facebook JSON payload (may hold several JSON docs, one per line)."""
    text = text.strip()
    if text.startswith("for (;;);"):
        text = text[len("for (;;);"):]
    try:
        return [json.loads(text)]
    except json.JSONDecodeError:
        pass
    docs = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            docs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return docs


def _walk(obj):
    """Yield every dict inside obj."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            yield cur
            stack.extend(v for k, v in cur.items() if k not in SKIP_KEYS)
        elif isinstance(cur, list):
            stack.extend(cur)


def _nearest(obj, pick):
    """Breadth-first search: return pick(d) for the closest dict where it is not None."""
    queue = deque([obj])
    while queue:
        cur = queue.popleft()
        if isinstance(cur, dict):
            found = pick(cur)
            if found is not None:
                return found
            queue.extend(v for k, v in cur.items() if k not in SKIP_KEYS)
        elif isinstance(cur, list):
            queue.extend(cur)
    return None


def _pick_message(d: dict):
    msg = d.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("text"), str) and msg["text"].strip():
        return msg["text"].strip()
    return None


def _pick_actor(d: dict):
    actors = d.get("actors")
    if isinstance(actors, list) and actors and isinstance(actors[0], dict) and actors[0].get("name"):
        return actors[0]
    return None


def _pick_time(d: dict):
    t = d.get("creation_time")
    if isinstance(t, int) and t > 1_000_000_000:
        return t
    return None


def _extract_story_comments(story_obj: dict) -> list[dict]:
    """Extract preview/existing comments nested inside a Story JSON payload."""
    comments: list[dict] = []
    seen_texts: set[str] = set()
    # Walk in document order (Facebook's own order) and remember whether we are inside
    # another comment: a Comment nested in a Comment is a threaded reply.
    stack: list[tuple[object, bool]] = [(story_obj, False)]
    while stack:
        cur, inside_comment = stack.pop()
        if isinstance(cur, list):
            stack.extend((v, inside_comment) for v in reversed(cur))
            continue
        if not isinstance(cur, dict):
            continue
        is_comment = cur.get("__typename") == "Comment"
        if is_comment:
            body = cur.get("body") or cur.get("preferred_body") or {}
            text = body.get("text") if isinstance(body, dict) else None
            if isinstance(text, str) and text.strip() and text.strip() not in seen_texts:
                seen_texts.add(text.strip())
                author = cur.get("author")
                author_name = author.get("name") if isinstance(author, dict) else None
                comments.append(
                    {"author": author_name or "Someone", "text": text.strip(), "is_reply": inside_comment}
                )
        children = [v for k, v in cur.items() if k not in SKIP_KEYS]
        stack.extend((v, inside_comment or is_comment) for v in reversed(children))
    return comments


def extract_posts(payload) -> dict[str, dict]:
    """Find group posts in one Facebook JSON payload, keyed by post_id."""
    found: dict[str, dict] = {}
    for d in _walk(payload):
        if d.get("__typename") != "Story":
            continue
        url = d.get("url") or d.get("wwwURL") or d.get("permalink_url")
        if not isinstance(url, str):
            continue
        match = POST_URL_RE.search(url)
        if not match:
            continue
        post_id = str(d.get("post_id") or match.group(2))
        record = {
            "post_id": post_id,
            "url": url.split("?")[0],
            "text": _nearest(d, _pick_message),
            "created_at": _nearest(d, _pick_time),
        }
        actor = _nearest(d, _pick_actor)
        if actor:
            record["author_name"] = actor.get("name")
            record["author_id"] = str(actor["id"]) if actor.get("id") else None
        comments = _extract_story_comments(d)
        if comments:
            record["comments"] = comments
        _merge_into(found, record)
    return found


def _merge_into(found: dict[str, dict], record: dict) -> None:
    current = found.setdefault(record["post_id"], {})
    for key, value in record.items():
        if value and not current.get(key):
            current[key] = value


# ---- browser --------------------------------------------------------------

def _newest_first(group_url: str) -> str:
    parts = urlsplit(group_url)
    query = dict(parse_qsl(parts.query))
    query["sorting_setting"] = "CHRONOLOGICAL"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def _ingest_payloads(payloads: list, posts: dict[str, dict]) -> list[str]:
    """Extract posts from payloads into `posts` and return the list of post_ids touched."""
    touched: list[str] = []
    for payload in payloads:
        for pid, record in extract_posts(payload).items():
            _merge_into(posts, record)
            touched.append(pid)
    return touched


def should_stop_scrolling(
    batch_ids: list[str],
    known_ids: set[str] | None,
    known_seen_total: int,
    stop_after_seen: int,
    empty_scrolls: int,
) -> bool:
    """Stop scrolling early when feed hits previously seen posts or stops loading."""
    if empty_scrolls >= 2:
        return True
    if not known_ids or stop_after_seen <= 0 or not batch_ids:
        return False
    has_unseen = any(pid not in known_ids for pid in batch_ids)
    return (not has_unseen) and (known_seen_total >= stop_after_seen)


def scrape_group(
    ctx: BrowserContext,
    group_url: str,
    scrolls: int,
    debug: bool = False,
    known_ids: set[str] | None = None,
    stop_after_seen: int = 3,
    agent_id: str | None = None,
) -> list[dict]:
    """Open the group sorted by new posts, scroll (with early stop on seen posts), and return posts."""
    page = ctx.new_page()
    responses: list = []
    page.on("response", lambda r: responses.append(r) if "/api/graphql" in r.url else None)
    try:
        page.goto(_newest_first(group_url), wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(5_000)
        ensure_logged_in(page, agent_id=agent_id)

        # Share links (/share/g/...) redirect to /groups/<id>/ and often drop query params.
        if "/groups/" in page.url and "sorting_setting=CHRONOLOGICAL" not in page.url:
            responses.clear()
            page.goto(_newest_first(page.url), wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_timeout(5_000)
            ensure_logged_in(page, agent_id=agent_id)

        posts: dict[str, dict] = {}
        raw_bodies: list[str] = []
        seen_known_ids: set[str] = set()

        initial_payloads: list = []
        for blob in page.locator('script[type="application/json"]').all_text_contents():
            if '"Story"' in blob:
                initial_payloads.extend(parse_blob(blob))
        initial_ids = _ingest_payloads(initial_payloads, posts)
        if known_ids:
            seen_known_ids.update(pid for pid in initial_ids if pid in known_ids)

        resp_idx = 0
        empty_scrolls = 0
        for _ in range(scrolls):
            page.mouse.wheel(0, 2_500)
            page.wait_for_timeout(random.randint(1_500, 3_000))  # give the feed time to load

            batch_payloads: list = []
            while resp_idx < len(responses):
                response = responses[resp_idx]
                resp_idx += 1
                try:
                    body = response.text()
                except Exception:  # body already discarded by the browser
                    continue
                raw_bodies.append(body)
                batch_payloads.extend(parse_blob(body))

            batch_ids = _ingest_payloads(batch_payloads, posts)
            if not batch_ids:
                empty_scrolls += 1
            else:
                empty_scrolls = 0
            if known_ids:
                seen_known_ids.update(pid for pid in batch_ids if pid in known_ids)

            if should_stop_scrolling(batch_ids, known_ids, len(seen_known_ids), stop_after_seen, empty_scrolls):
                break

        if debug or not posts:
            _dump_debug(group_url, page.content(), raw_bodies, posts)
        return list(posts.values())
    finally:
        page.close()


def _dump_debug(group_url: str, html: str, bodies: list[str], posts: dict) -> None:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = DEBUG_DIR / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "page.html").write_text(html, encoding="utf-8")
    (folder / "graphql.txt").write_text("\n\n----\n\n".join(bodies), encoding="utf-8")
    (folder / "posts.json").write_text(json.dumps(posts, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "group.txt").write_text(group_url, encoding="utf-8")
    print(f"  debug files saved to {folder}")
