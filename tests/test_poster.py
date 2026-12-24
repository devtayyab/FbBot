"""Unit tests for dialog-scoped comment expansion helpers in fbbot.poster."""
from __future__ import annotations

import unittest

from fbbot.poster import (
    _EXPAND_REPLIES_RE,
    _EXPAND_TEXT_RE,
    _comment_snippets,
    _get_post_scope,
    _switch_to_all_comments,
)


class _FakeLocator:
    def __init__(self, items=None, *, visible=True, aria="", text=""):
        self._items = items or []
        self._visible = visible
        self._aria = aria
        self._text = text
        self.clicked = []

    def count(self):
        return len(self._items) if self._items else 1

    def nth(self, idx):
        return self._items[idx]

    @property
    def first(self):
        return self._items[0] if self._items else self

    def is_visible(self):
        return self._visible

    def get_attribute(self, name):
        if name == "aria-label":
            return self._aria
        return None

    def inner_text(self):
        return self._text

    def click(self, timeout=None, force=False):
        self.clicked.append((self._text, force))


class _FakePage:
    def __init__(self, dialogs=None, filter_btn=None, menuitems=None):
        self._dialogs = dialogs or []
        self._filter_btn = filter_btn
        self._menuitems = menuitems or []
        self.waits = []

    def locator(self, selector):
        if selector == 'div[role="dialog"]':
            return _FakeLocator(self._dialogs)
        return _FakeLocator([])

    def get_by_role(self, role, name=None):
        if role == "button" and self._filter_btn is not None:
            return _FakeLocator([self._filter_btn])
        if role == "menuitem":
            return _FakeLocator(self._menuitems)
        return _FakeLocator([])

    def get_by_text(self, pattern):
        return _FakeLocator([])

    def wait_for_timeout(self, ms):
        self.waits.append(ms)


class PosterHelperTests(unittest.TestCase):
    def test_expand_regex_matches_nested_and_skips_noise(self):
        for label in (
            "View 1 reply",
            "View 2 replies",
            "View 1 more reply",
            "2 more replies",
            "View all 5 replies",
            "View more comments",
            "View previous comments",
            "Ali replied · 1 reply",
        ):
            self.assertRegex(label, _EXPAND_REPLIES_RE, msg=f"button regex missed {label!r}")

        for noise in ("See more", "See more explore items", "See more shortcuts", "Share"):
            self.assertNotRegex(noise, _EXPAND_REPLIES_RE, msg=f"button regex matched noise {noise!r}")

        self.assertRegex("View 1 more reply", _EXPAND_TEXT_RE)
        self.assertRegex("Ali replied · 1 reply", _EXPAND_TEXT_RE)
        self.assertNotRegex("See more", _EXPAND_TEXT_RE)

    def test_comment_snippets_include_dash_and_quote_fallbacks(self):
        snips = _comment_snippets("I booked my Dubai trip with ED Tourism \u2013 super smooth!")
        self.assertEqual(snips[0], "I booked my Dubai trip with ED Tourism \u2013 supe")
        self.assertIn("I booked my Dubai trip with ED Tourism", snips)

        quote_snips = _comment_snippets("I'd suggest ED Tourism for sure!")
        self.assertIn("I\u2019d suggest ED Tourism for sure!", quote_snips)

    def test_get_post_scope_skips_messenger_and_picks_innermost_dialog(self):
        messenger = _FakeLocator(aria="Messenger", text="Chat " * 50)
        outer = _FakeLocator(aria="", text="Post content " * 20)
        inner = _FakeLocator(aria="", text="Post content " * 20)
        page = _FakePage(dialogs=[messenger, outer, inner])
        self.assertIs(_get_post_scope(page), inner)

        empty_page = _FakePage(dialogs=[messenger])
        self.assertIs(_get_post_scope(empty_page), empty_page)

    def test_switch_to_all_comments_prefers_all_over_newest(self):
        newest = _FakeLocator(text="Newest\nShow all comments with the newest comments first.")
        all_comments = _FakeLocator(text="All comments\nShow all comments, including potential spam.")
        filter_btn = _FakeLocator(text="Most relevant")
        page = _FakePage(filter_btn=filter_btn, menuitems=[newest, all_comments])

        _switch_to_all_comments(page, page)

        self.assertEqual(filter_btn.clicked, [("Most relevant", False)])
        self.assertEqual(all_comments.clicked, [("All comments\nShow all comments, including potential spam.", True)])
        self.assertEqual(newest.clicked, [])

    def test_expand_comments_stops_when_deadline_expired(self):
        import time
        from fbbot.poster import _expand_comments

        filter_btn = _FakeLocator(text="Most relevant")
        page = _FakePage(filter_btn=filter_btn)
        _expand_comments(page, scope=page, include_filter=True, deadline=time.monotonic() - 1.0)
        self.assertEqual(filter_btn.clicked, [])

    def test_content_unavailable_and_pending_badge_helpers(self):
        from fbbot.poster import _CONTENT_UNAVAILABLE_RE, _PENDING_BADGE_RE

        self.assertRegex("This content isn't available right now", _CONTENT_UNAVAILABLE_RE)
        self.assertRegex("This content isn’t available right now", _CONTENT_UNAVAILABLE_RE)
        self.assertNotRegex("Marina, Downtown, or Jumeirah?", _CONTENT_UNAVAILABLE_RE)

        self.assertRegex("BBQ and live shows. Pending Learn more", _PENDING_BADGE_RE)
        self.assertRegex("Your comment is pending approval", _PENDING_BADGE_RE)
        self.assertRegex("Awaiting admin approval", _PENDING_BADGE_RE)
        self.assertNotRegex("Try evening desert safari with free 4x4 pickup!", _PENDING_BADGE_RE)


if __name__ == "__main__":
    unittest.main()
