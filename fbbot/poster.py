"""Post comments, likes, and threaded replies on Facebook group posts."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.sync_api import BrowserContext, Locator, Page

from .browser import ensure_logged_in

# aria-label words of the comment box in common Facebook languages.
# Add yours in config.yaml under post.comment_box_labels if it is missing.
COMMENT_WORDS = [
    "comment", "answer", "write an answer", "public comment",
    "kommentar", "kommentieren", "comentario", "comentar", "commentaire",
    "commento", "yorum", "تعليق", "تبصرہ", "تبصرہ کریں",
]
LIKE_WORDS = [
    "like", "react", "پسند", "پسند کریں", "me gusta", "j'aime", "gefällt mir", "curtir",
]
UNLIKE_WORDS = re.compile(r"remove|unlike|undo|ہٹائیں|quitar|supprimer|entfernen", re.I)
REPLY_WORDS = [
    "reply", "replies", "جواب", "جواب دیں", "responder", "répondre", "antworten", "rispondi",
]
REPLY_BOX_WORDS = [
    "reply", "write a reply", "جواب", "responder", "répondre", "antworten", "rispondi",
]
# Never type into these: Messenger chat boxes would send a private message.
BLOCK_WORDS = re.compile(r"message|nachricht|messenger|chat|mensaje|پیغام|رسالة", re.I)


class PostError(RuntimeError):
    pass


class PostUnverified(PostError):
    """Enter was pressed and the box cleared, but the comment is not visible; it may be live."""


class PostPending(PostError):
    """Comment/reply was submitted, but Facebook placed it in admin 'Pending' approval."""


_CONTENT_UNAVAILABLE_RE = re.compile(
    r"this content isn['\u2019]t available right now|this page isn['\u2019]t available",
    re.I,
)
_PENDING_BADGE_RE = re.compile(
    r"(?:\bpending\b\s*[·•\-\s]*learn more|\bawaiting\s+(?:admin\s+)?approval\b|\bpending\s+approval\b)",
    re.I,
)


def _is_content_unavailable(page: Page) -> bool:
    try:
        txt = page.locator("body").inner_text() or ""
        return bool(_CONTENT_UNAVAILABLE_RE.search(txt))
    except Exception:
        return False


def _is_comment_pending_approval(page: Page, snippet: str) -> bool:
    if not snippet:
        return False
    try:
        matches = page.get_by_text(snippet, exact=False)
        for i in range(min(matches.count(), 5)):
            el = matches.nth(i)
            container = el.locator("xpath=./ancestor-or-self::div[@role='article'][1]")
            target = container if container.count() else el.locator("xpath=./ancestor::div[2]")
            txt = (target.inner_text() or "") if target.count() else ""
            if _PENDING_BADGE_RE.search(txt):
                return True
            parent = target.locator("xpath=..") if target.count() else None
            if parent and parent.count():
                ptxt = parent.inner_text() or ""
                if len(ptxt) <= len(txt) + 120 and _PENDING_BADGE_RE.search(ptxt):
                    return True
    except Exception:
        return False
    return False


def _label(box: Locator) -> str:
    return " ".join(
        filter(None, [box.get_attribute("aria-label"), box.get_attribute("aria-placeholder")])
    )


def _get_post_scope(page: Page) -> Page | Locator:
    """Return the active post modal dialog when Facebook opens a post in an overlay, else page."""
    try:
        dialogs = page.locator('div[role="dialog"]')
        best = None
        for i in range(dialogs.count()):
            d = dialogs.nth(i)
            if not d.is_visible():
                continue
            aria = (d.get_attribute("aria-label") or "").lower()
            if any(w in aria for w in ("messenger", "notification", "chat")):
                continue
            try:
                txt_len = len(d.inner_text() or "")
            except Exception:
                continue
            if txt_len > 100:
                # Keep the last matching dialog (innermost post modal).
                best = d
        if best is not None:
            return best
    except Exception:
        pass
    return page


def _scroll_scope(page: Page, scope: Page | Locator, dy: int = 750) -> None:
    """Scroll inside the post modal dialog when present, otherwise scroll the page."""
    try:
        if scope is not page:
            box = scope.bounding_box()
            if box:
                page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    except Exception:
        pass
    page.mouse.wheel(0, dy)
    page.wait_for_timeout(1_200)


def _find_comment_box(scope: Page | Locator, pattern: re.Pattern) -> Locator | None:
    boxes = scope.locator('div[role="textbox"][contenteditable="true"]')
    for i in range(boxes.count()):
        box = boxes.nth(i)
        if not box.is_visible():
            continue
        label = _label(box)
        if BLOCK_WORDS.search(label):
            continue
        if pattern.search(label):
            return box
    return None


def _find_comment_button(scope: Page | Locator, pattern: re.Pattern) -> Locator | None:
    """The "Comment" action button, not the "12 comments" counter or a chat button."""
    buttons = scope.get_by_role("button", name=pattern)
    for i in range(min(buttons.count(), 15)):
        button = buttons.nth(i)
        if not button.is_visible():
            continue
        name = (button.get_attribute("aria-label") or button.inner_text() or "").strip()
        if re.search(r"\d", name) or BLOCK_WORDS.search(name):
            continue
        return button
    return None


_EXPAND_REPLIES_RE = re.compile(
    r"view\s+more\s+comments|view\s+previous\s+comments|more\s+comments|view\s+all\s+.*comments|"
    r"view\s+(?:all\s+)?(?:\d+\s+)?(?:more\s+)?repl(?:y|ies)|"
    r"^\d+\s+(?:more\s+)?repl(?:y|ies)$|"
    r"replied\s*[·•]\s*\d+\s*repl(?:y|ies)",
    re.I,
)
_EXPAND_TEXT_RE = re.compile(
    r"^(?:view\s+(?:all\s+)?(?:\d+\s+)?(?:more\s+)?)?repl(?:y|ies)$|"
    r"^\d+\s+(?:more\s+)?repl(?:y|ies)$|"
    r"^view\s+(?:more|previous)\s+comments$|"
    r"replied\s*[·•]\s*\d+\s*repl(?:y|ies)$",
    re.I,
)


def _comment_snippets(target_comment_text: str) -> list[str]:
    """Build ordered fallback prefixes for matching a Facebook comment."""
    clean = " ".join(target_comment_text.strip().split())
    snippets = [clean[:45]]
    for candidate in (
        clean[:25] if len(clean) > 25 else "",
        re.split(r"[\u2013\u2014]", clean, maxsplit=1)[0].strip()[:40],
        clean.replace("'", "\u2019")[:45] if "'" in clean else "",
        clean.replace("\u2019", "'")[:45] if "\u2019" in clean else "",
    ):
        if candidate and len(candidate) >= 12 and candidate not in snippets:
            snippets.append(candidate)
    return snippets


def _locate_visible_snippet(scope: Page | Locator, snippets: list[str]) -> tuple[Locator | None, str]:
    for snip in snippets:
        candidates = scope.get_by_text(snip, exact=False)
        for i in range(candidates.count()):
            cand = candidates.nth(i)
            try:
                if cand.is_visible():
                    return cand, snip
            except Exception:
                continue
    return None, snippets[0]


def _switch_to_all_comments(page: Page, scope: Page | Locator) -> None:
    """Switch 'Most relevant' / 'Top comments' dropdown inside scope to 'All comments'."""
    try:
        filter_btn = scope.get_by_role("button", name=re.compile(r"most relevant|top comments", re.I)).first
        if not (filter_btn.count() and filter_btn.is_visible()):
            return
        filter_btn.click(timeout=5_000)
        page.wait_for_timeout(1_200)
        picked = False
        menuitems = page.get_by_role("menuitem")
        # Prefer "All comments" strictly before "Newest" so replies aren't skipped/reordered.
        for pat in (re.compile(r"^all comments\b", re.I), re.compile(r"^newest\b", re.I)):
            for i in range(menuitems.count()):
                item = menuitems.nth(i)
                try:
                    if pat.match((item.inner_text() or "").strip()):
                        item.click(timeout=6_000, force=True)
                        picked = True
                        break
                except Exception:
                    continue
            if picked:
                break
        if not picked:
            alt = page.get_by_text(re.compile(r"^all comments$", re.I)).first
            if alt.count() and alt.is_visible():
                alt.click(timeout=6_000, force=True)
                picked = True
        if picked:
            page.wait_for_timeout(4_500)
    except Exception:
        pass


def _click_expand_control(page: Page, el: Locator) -> bool:
    try:
        if not el.is_visible():
            return False
        label = (el.get_attribute("aria-label") or el.inner_text() or "").strip()
        if not label or re.fullmatch(r"reply", label, re.I) or "hide" in label.lower() or BLOCK_WORDS.search(label):
            return False
        try:
            el.scroll_into_view_if_needed(timeout=2_500)
        except Exception:
            pass
        try:
            el.click(timeout=3_000)
        except Exception:
            el.click(timeout=3_000, force=True)
        page.wait_for_timeout(1_400)
        return True
    except Exception:
        return False


def _expand_comments(
    page: Page,
    scope: Page | Locator | None = None,
    include_filter: bool = True,
    snippets: list[str] | None = None,
    max_clicks: int = 10,
    deadline: float | None = None,
) -> None:
    """Switch 'Most relevant' to 'All comments' and recursively expand nested reply threads inside scope."""
    if deadline is not None and time.monotonic() >= deadline:
        return
    target = scope if scope is not None else _get_post_scope(page)
    if include_filter:
        _switch_to_all_comments(page, target)

    # Multi-pass click loop so Level-2 nested "View 1 reply" revealed by Level-1 clicks also opens.
    total_clicks = 0
    stuck_attempts: dict[str, int] = {}
    while total_clicks < max_clicks:
        if deadline is not None and time.monotonic() >= deadline:
            return
        if snippets:
            found, _ = _locate_visible_snippet(target, snippets)
            if found is not None:
                return
        clicked_this_pass = False
        for loc in (
            target.get_by_role("button", name=_EXPAND_REPLIES_RE),
            target.get_by_text(_EXPAND_TEXT_RE),
        ):
            if deadline is not None and time.monotonic() >= deadline:
                return
            try:
                count = min(loc.count(), 18)
            except Exception:
                continue
            for i in range(count):
                if total_clicks >= max_clicks or (deadline is not None and time.monotonic() >= deadline):
                    break
                el = loc.nth(i)
                try:
                    raw_label = (el.get_attribute("aria-label") or el.inner_text() or "").strip()
                except Exception:
                    continue
                if not raw_label or re.fullmatch(r"reply", raw_label, re.I) or "hide" in raw_label.lower():
                    continue
                try:
                    box = el.bounding_box()
                    key = f"{raw_label[:40]}@{int(box['y'] // 25) if box else i}"
                except Exception:
                    key = f"{raw_label[:40]}#{i}"
                if stuck_attempts.get(key, 0) >= 2:
                    continue
                if _click_expand_control(page, el):
                    stuck_attempts[key] = stuck_attempts.get(key, 0) + 1
                    total_clicks += 1
                    clicked_this_pass = True
                    break  # Re-query fresh locators after DOM mutates.
            if clicked_this_pass:
                break
        if not clicked_this_pass:
            break


def _find_comment_container(
    page: Page,
    target_comment_text: str,
    scope: Page | Locator | None = None,
    time_budget_seconds: float = 45.0,
) -> tuple[Locator, str]:
    """Scroll and expand comment threads (including multi-level nested replies) inside the post modal."""
    target = scope if scope is not None else _get_post_scope(page)
    snippets = _comment_snippets(target_comment_text)
    deadline = time.monotonic() + max(5.0, time_budget_seconds)

    _expand_comments(page, scope=target, include_filter=True, snippets=snippets, max_clicks=10, deadline=deadline)

    target_el = None
    matched_snippet = snippets[0]
    for attempt in range(7):
        target_el, matched_snippet = _locate_visible_snippet(target, snippets)
        if target_el is not None:
            break
        if time.monotonic() >= deadline:
            break
        if attempt in (1, 3, 5):
            _expand_comments(
                page, scope=target, include_filter=False, snippets=snippets, max_clicks=6, deadline=deadline
            )
            target_el, matched_snippet = _locate_visible_snippet(target, snippets)
            if target_el is not None or time.monotonic() >= deadline:
                break
        _scroll_scope(page, target, 800)

    if target_el is None or not target_el.is_visible():
        suffix = " (expand time budget reached)" if time.monotonic() >= deadline else ""
        raise PostError(f"Target comment '{snippets[0]}' not found on page{suffix}")

    try:
        target_el.scroll_into_view_if_needed(timeout=3_000)
    except Exception:
        pass
    page.wait_for_timeout(800)

    # Closest role="article" ancestor is the comment itself (not the outer post).
    container = target_el.locator("xpath=./ancestor-or-self::div[@role='article'][1]")
    if not container.count():
        container = target_el.locator("xpath=./ancestor::div[3]")
    return container, matched_snippet


def _find_like_button(container: Locator) -> tuple[Locator | None, bool]:
    """Find the Like button inside a comment container. Returns (button, already_liked)."""
    like_pattern = re.compile("|".join(re.escape(w) for w in LIKE_WORDS), re.I)
    buttons = container.get_by_role("button", name=like_pattern)
    for i in range(min(buttons.count(), 10)):
        btn = buttons.nth(i)
        if not btn.is_visible():
            continue
        name = (btn.get_attribute("aria-label") or btn.inner_text() or "").strip()
        if BLOCK_WORDS.search(name):
            continue
        pressed = (btn.get_attribute("aria-pressed") or "").lower() == "true"
        if pressed or UNLIKE_WORDS.search(name):
            return btn, True
        return btn, False
    return None, False


def _find_reply_button(container: Locator) -> Locator | None:
    reply_pattern = re.compile("|".join(re.escape(w) for w in REPLY_WORDS), re.I)
    buttons = container.get_by_role("button", name=reply_pattern)
    for i in range(min(buttons.count(), 10)):
        btn = buttons.nth(i)
        if not btn.is_visible():
            continue
        name = (btn.get_attribute("aria-label") or btn.inner_text() or "").strip()
        if BLOCK_WORDS.search(name):
            continue
        return btn
    txt = container.get_by_text(reply_pattern).first
    if txt.count() and txt.is_visible():
        return txt
    return None


def _find_reply_box(page: Page, container: Locator, extra_labels: list[str] | None = None) -> Locator | None:
    """Locate the nested reply textbox without accidentally grabbing the post's main comment box."""
    # 1. Facebook auto-focuses the reply input right after clicking Reply.
    focused = page.locator('div[role="textbox"][contenteditable="true"]:focus')
    if focused.count() and focused.first.is_visible():
        lbl = _label(focused.first)
        if not BLOCK_WORDS.search(lbl):
            return focused.first

    # 2. Search within the comment thread (container's parent) for a reply or comment box.
    words = [w.strip() for w in REPLY_BOX_WORDS + COMMENT_WORDS + list(extra_labels or []) if w and w.strip()]
    any_pattern = re.compile("|".join(re.escape(w) for w in words), re.I)
    thread = container.locator("xpath=..")
    boxes = thread.locator('div[role="textbox"][contenteditable="true"]')
    for i in range(boxes.count()):
        box = boxes.nth(i)
        if not box.is_visible():
            continue
        lbl = _label(box)
        if not BLOCK_WORDS.search(lbl) and (not lbl or any_pattern.search(lbl)):
            return box

    # 3. Last resort: match explicit reply-specific label anywhere on the page (never main comment box).
    reply_words = [w.strip() for w in REPLY_BOX_WORDS + list(extra_labels or []) if w and w.strip()]
    reply_pattern = re.compile("|".join(re.escape(w) for w in reply_words), re.I)
    return _find_comment_box(page, reply_pattern)


def _submit_reply(page: Page, box: Locator, reply_text: str) -> None:
    box.click()
    page.keyboard.type(reply_text, delay=35)
    page.wait_for_timeout(800)
    page.keyboard.press("Enter")
    page.wait_for_timeout(6_000)

    if box.is_visible() and box.inner_text().strip():
        raise PostError("Reply text is still in the box; Facebook did not accept it")
    snippet = reply_text.strip()[:40]
    if snippet and not page.get_by_text(snippet, exact=False).count():
        raise PostUnverified("Reply submitted, but not visible on the page; check the post by hand")
    if _is_comment_pending_approval(page, snippet):
        raise PostPending("Reply submitted, awaiting group admin approval (Pending)")


@contextmanager
def _open_post_page(ctx: BrowserContext, url: str, agent_id: str | None = None):
    page = ctx.new_page()
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(5_000)
        ensure_logged_in(page, agent_id=agent_id)
        if _is_content_unavailable(page):
            raise PostError("Content or group is unavailable (removed or restricted)")
        yield page
    finally:
        page.close()


def post_comment(
    ctx: BrowserContext,
    url: str,
    text: str,
    extra_labels: list[str],
    dry_run: bool = False,
    agent_id: str | None = None,
) -> None:
    # Drop blank labels: an empty alternative would match every text box on the page.
    words = [w.strip() for w in COMMENT_WORDS + list(extra_labels or []) if w and w.strip()]
    pattern = re.compile("|".join(re.escape(w) for w in words), re.I)
    with _open_post_page(ctx, url, agent_id=agent_id) as page:
        scope = _get_post_scope(page)
        box = _find_comment_box(scope, pattern)
        if box is None:
            # Some layouts only show the box after pressing the "Comment" button.
            button = _find_comment_button(scope, pattern)
            if button is not None:
                button.click()
                page.wait_for_timeout(2_000)
                box = _find_comment_box(scope, pattern)
        if box is None and scope is not page:
            # Fallback to whole page only if modal detection missed the active box.
            box = _find_comment_box(page, pattern)
        if box is None:
            raise PostError("comment box not found (comments off, or your language is missing in comment_box_labels)")

        if dry_run:
            print(f"    dry run: found comment box '{_label(box)}', nothing typed")
            return

        box.click()
        page.keyboard.type(text, delay=35)  # Facebook's editor ignores pasted-in values
        page.wait_for_timeout(800)
        page.keyboard.press("Enter")
        page.wait_for_timeout(6_000)

        if box.is_visible() and box.inner_text().strip():
            raise PostError("comment text is still in the box; Facebook did not accept it")
        snippet = text[:40]
        if not page.get_by_text(snippet, exact=False).count():
            raise PostUnverified("submitted, but the comment is not visible on the page; check the post by hand")
        if _is_comment_pending_approval(page, snippet):
            raise PostPending("Comment submitted, awaiting group admin approval (Pending)")


def like_comment(
    ctx: BrowserContext,
    url: str,
    target_comment_text: str,
    dry_run: bool = False,
    agent_id: str | None = None,
) -> None:
    """Find a specific comment on a post and click its Like button."""
    with _open_post_page(ctx, url, agent_id=agent_id) as page:
        container, snippet = _find_comment_container(page, target_comment_text)
        like_btn, already_liked = _find_like_button(container)
        if like_btn is None:
            raise PostError(f"Like button not found inside comment '{snippet}'")

        if already_liked:
            print(f"    comment '{snippet}' is already liked; skipping click")
            return

        if dry_run:
            print(f"    dry run: located Like button for '{snippet}', click skipped")
            return

        like_btn.click()
        page.wait_for_timeout(2_000)


def reply_to_comment(
    ctx: BrowserContext,
    url: str,
    target_comment_text: str,
    reply_text: str,
    extra_labels: list[str] | None = None,
    dry_run: bool = False,
    agent_id: str | None = None,
) -> None:
    """Find a specific comment, click 'Reply', type the reply and submit it."""
    with _open_post_page(ctx, url, agent_id=agent_id) as page:
        container, snippet = _find_comment_container(page, target_comment_text)
        reply_btn = _find_reply_button(container)
        if reply_btn is None:
            raise PostError(f"Reply button not found under comment '{snippet}'")

        if dry_run:
            print(f"    dry run: located Reply button for '{snippet}', typing skipped")
            return

        reply_btn.click()
        page.wait_for_timeout(2_000)

        box = _find_reply_box(page, container, extra_labels)
        if box is None or not box.is_visible():
            raise PostError("Reply comment box did not appear after clicking Reply")

        _submit_reply(page, box, reply_text)


def like_and_reply_comment(
    ctx: BrowserContext,
    url: str,
    target_comment_text: str,
    reply_text: str,
    extra_labels: list[str] | None = None,
    dry_run: bool = False,
    agent_id: str | None = None,
) -> None:
    """Find a specific comment, Like it (if not already liked), then click Reply and submit."""
    with _open_post_page(ctx, url, agent_id=agent_id) as page:
        container, snippet = _find_comment_container(page, target_comment_text)
        like_btn, already_liked = _find_like_button(container)
        reply_btn = _find_reply_button(container)

        if like_btn is None:
            raise PostError(f"Like button not found inside comment '{snippet}'")
        if reply_btn is None:
            raise PostError(f"Reply button not found under comment '{snippet}'")

        if dry_run:
            print(f"    dry run: located Like + Reply buttons for '{snippet}', action skipped")
            return

        if not already_liked:
            like_btn.click()
            page.wait_for_timeout(1_200)

        reply_btn.click()
        page.wait_for_timeout(2_000)

        box = _find_reply_box(page, container, extra_labels)
        if box is None or not box.is_visible():
            raise PostError("Reply comment box did not appear after clicking Reply")

        _submit_reply(page, box, reply_text)
