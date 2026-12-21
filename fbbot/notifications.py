"""Monitor Facebook Notifications for real client replies to our comments."""
from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

if TYPE_CHECKING:
    from playwright.sync_api import BrowserContext

from .browser import ensure_logged_in

NOTIFICATIONS_URL = "https://www.facebook.com/notifications/"

# Matches Facebook notification wording for comments/replies/mentions (skips likes & group highlights).
_REPLY_NOTIF_RE = re.compile(
    r"\b(?:replied to your comment|replied to a comment|mentioned you in (?:a|their) comments?|"
    r"commented on your|also commented on)\b",
    re.I,
)
_SKIP_NOTIF_RE = re.compile(
    r"\b(?:like(?:d)? your|reacted to your|love(?:d)? your|group_highlight|"
    r"approved your|invited you|friend request|birthday)\b",
    re.I,
)
_AUTHOR_PREFIX_RE = re.compile(
    r"^(?:unread\s+|read\s+)?"
    r"(.+?)\s+"
    r"(?:replied to|mentioned you|commented on|also commented)\b",
    re.I,
)


def _norm(text: str) -> str:
    return " ".join((text or "").strip().split())


def make_notif_key(post_id: str, author: str, reply_text: str) -> str:
    """Stable deduplication key for a single client reply."""
    raw = f"{post_id}|{_norm(author).lower()}|{_norm(reply_text).lower()[:80]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def extract_post_id_and_url(href: str) -> tuple[str | None, str | None]:
    """Extract (post_id, canonical_post_url) from either /posts/<id>/ or ?post_id=<id> FB links."""
    if not href or "/groups/" not in href:
        return None, None
    parts = urlsplit(href)
    if "multi_permalinks" in parts.query:
        return None, None
    group_match = re.search(r"/groups/([^/?#]+)", parts.path)
    if not group_match:
        return None, None
    group_slug = group_match.group(1)

    post_match = re.search(r"/posts/(\d+)", parts.path)
    if post_match:
        post_id = post_match.group(1)
        return post_id, f"https://www.facebook.com/groups/{group_slug}/posts/{post_id}/"

    qs = parse_qs(parts.query)
    post_ids = qs.get("post_id") or []
    if post_ids and post_ids[0].isdigit():
        post_id = post_ids[0]
        return post_id, f"https://www.facebook.com/groups/{group_slug}/posts/{post_id}/"
    return None, None


def extract_notification_authors(notif_text: str) -> list[str]:
    """Pull individual author names from 'A and B mentioned you...' or 'A replied to...'."""
    clean = _norm(notif_text)
    m = _AUTHOR_PREFIX_RE.match(clean)
    if not m:
        return []
    head = m.group(1).strip()
    # Remove Facebook trailing counts like "and 2 others"
    head = re.sub(r"\band\s+\d+\s+others?\b", "", head, flags=re.I)
    parts = [p.strip(" ,.") for p in re.split(r",|\band\b", head, flags=re.I)]
    return [p for p in parts if p and len(p) >= 2]


def should_ignore_author(author: str, ignore_names: set[str]) -> bool:
    clean = _norm(author).lower()
    if not clean:
        return True
    if clean in {"anonymous participant", "anonymous member", "facebook user"}:
        return False
    return any(ig and (clean == ig or ig in clean or clean in ig) for ig in ignore_names)


def is_reply_notification(href: str, text: str, ignore_names: set[str]) -> bool:
    """True if a notification link represents a comment/reply/mention involving a non-team person."""
    if not href or "comment_id=" not in href:
        return False
    if "notif_t=feedback_reaction" in href or "group_highlight" in href:
        return False
    post_id, _ = extract_post_id_and_url(href)
    if not post_id:
        return False
    clean = _norm(text)
    if _SKIP_NOTIF_RE.search(clean) and not _REPLY_NOTIF_RE.search(clean):
        return False
    if not _REPLY_NOTIF_RE.search(clean):
        return False
    authors = extract_notification_authors(clean)
    # Skip notifications where every named actor is one of our own accounts.
    if authors and all(should_ignore_author(a, ignore_names) for a in authors):
        return False
    return True


def _strip_leading_mention(reply_text: str, ignore_names: set[str]) -> str:
    """Trim leading '@Name' / 'Name ' auto-mention that Facebook adds inside threaded replies."""
    clean = _norm(reply_text)
    for name in sorted(ignore_names, key=len, reverse=True):
        if name and clean.lower().startswith(name.lower() + " "):
            clean = clean[len(name) :].strip(" ,:-–—")
            break
    return clean


def _extract_comment_candidates(page, ignore_names: set[str], our_names: set[str]) -> tuple[str, list[dict]]:
    """Read post text and non-team comments/replies visible inside the active post dialog."""
    from .poster import _expand_comments, _get_post_scope

    scope = _get_post_scope(page)
    _expand_comments(page, scope=scope, include_filter=True, max_clicks=10)

    data = scope.evaluate(
        """() => {
          const dialogArts = [...document.querySelectorAll('div[role="dialog"] div[role="article"]')];
          const articles = dialogArts.length ? dialogArts : [...document.querySelectorAll('div[role="article"]')];
          const seen = new Set();
          const comments = [];
          for (const art of articles) {
            const aria = (art.getAttribute('aria-label') || '').trim();
            if (!/^(comment|reply) by /i.test(aria)) continue;
            const rawLines = (art.innerText || '').split('\\n').map(s => s.trim()).filter(Boolean);
            const authorMatch = aria.match(/^(?:comment|reply) by (.+?)(?: to | (?:\\d+|a |an |just |yesterday|today|on ))/i);
            const author = authorMatch ? authorMatch[1].trim() : (rawLines[0] || '');
            // Remove metadata/action lines from comment text
            const bodyLines = rawLines.filter(ln =>
              ln !== author &&
              ln !== '·' &&
              !/^(reply|share|like|edit|delete|hide|report|see more|\\d+[smhdwy]|\\d+)$/i.test(ln) &&
              !/^(monday|tuesday|wednesday|thursday|friday|saturday|sunday),/i.test(ln) &&
              !/^by author$/i.test(ln) &&
              !/^top fan$/i.test(ln) &&
              !/likereplyshare$/i.test(ln)
            );
            const text = bodyLines.join(' ').trim();
            if (!text) continue;
            const key = author.toLowerCase() + '|' + text.slice(0, 60).toLowerCase();
            if (seen.has(key)) continue;
            seen.add(key);
            const isReply = /^reply by /i.test(aria);
            comments.push({ author, text, aria, is_reply: isReply });
          }
          const fullText = (document.querySelector('div[role="dialog"]')?.innerText || document.body.innerText || '').slice(0, 600);
          return { post_text: fullText, comments };
        }"""
    )
    post_text = _norm(data.get("post_text") or "")
    replies: list[dict] = []
    for c in data.get("comments") or []:
        author = _norm(c.get("author") or "")
        aria = (c.get("aria") or "").lower()
        text = _norm(c.get("text") or "")
        if should_ignore_author(author, ignore_names):
            continue
        # Only pick replies that either directly answer one of our accounts or mention one of our accounts.
        mentions_us = any(n and n in text.lower() for n in our_names) or any(
            n and f"to {n}" in aria for n in our_names
        )
        if not c.get("is_reply") and not mentions_us:
            continue
        if not mentions_us:
            continue
        replies.append({
            "author": author,
            "text": text,
            "clean_text": _strip_leading_mention(text, ignore_names),
        })
    return post_text, replies


def scrape_reply_notifications(
    ctx: BrowserContext,
    ignore_authors: list[str] | set[str],
    max_items: int = 10,
    agent_id: str | None = None,
) -> list[dict]:
    """Open Facebook Notifications and extract real client replies directed at our primary comment."""
    ignore_set = {_norm(n).lower() for n in (ignore_authors or []) if _norm(n)}
    # Use the same ignore set for detecting "replies addressed to our team/primary comment".
    found: list[dict] = []
    page = ctx.new_page()
    try:
        page.goto(NOTIFICATIONS_URL, wait_until="domcontentloaded", timeout=45_000)
        page.wait_for_timeout(4_500)
        ensure_logged_in(page, agent_id=agent_id)

        links = page.evaluate(
            """() => {
              const out = [];
              for (const a of document.querySelectorAll('a[href]')) {
                const href = a.getAttribute('href') || '';
                const txt = (a.innerText || '').trim().replace(/\\s+/g, ' ');
                if (!href || !txt) continue;
                out.push({ href, txt });
              }
              return out;
            }"""
        )
        seen_post_urls: set[str] = set()
        candidates: list[tuple[str, str, str, list[str]]] = []
        for item in links:
            href = item.get("href") or ""
            if href.startswith("/"):
                href = "https://www.facebook.com" + href
            txt = item.get("txt") or ""
            if not is_reply_notification(href, txt, ignore_set):
                continue
            post_id, post_url = extract_post_id_and_url(href)
            if not post_id or not post_url or post_url in seen_post_urls:
                continue
            seen_post_urls.add(post_url)
            candidates.append((href, post_id, post_url, extract_notification_authors(txt)))
            if len(candidates) >= max(1, int(max_items)):
                break

        for notif_href, post_id, post_url, notif_authors in candidates:
            try:
                page.goto(notif_href, wait_until="domcontentloaded", timeout=45_000)
                page.wait_for_timeout(4_000)
                post_text, client_replies = _extract_comment_candidates(page, ignore_set, ignore_set)
                for cr in client_replies:
                    found.append({
                        "post_id": post_id,
                        "post_url": post_url,
                        "post_text": post_text,
                        "author": cr["author"],
                        "reply_text": cr["text"],
                        "clean_reply_text": cr["clean_text"],
                        "notif_authors": notif_authors,
                    })
            except Exception:
                continue
    finally:
        page.close()
    return found
