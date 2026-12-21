"""Unit tests for Facebook Notifications client-reply detection and filtering."""
from __future__ import annotations

import unittest

from fbbot.notifications import (
    _strip_leading_mention,
    extract_notification_authors,
    extract_post_id_and_url,
    is_reply_notification,
    make_notif_key,
    should_ignore_author,
)


class NotificationHelperTests(unittest.TestCase):
    def test_extract_post_id_and_url_supports_both_fb_formats(self):
        self.assertEqual(
            extract_post_id_and_url(
                "https://www.facebook.com/groups/837343257383746/?post_id=1661499231634807&comment_id=1&reply_comment_id=2"
            ),
            ("1661499231634807", "https://www.facebook.com/groups/837343257383746/posts/1661499231634807/"),
        )
        self.assertEqual(
            extract_post_id_and_url(
                "https://www.facebook.com/groups/dubaitourismtipsandadvice/posts/2132458867409130/?comment_id=9"
            ),
            ("2132458867409130", "https://www.facebook.com/groups/dubaitourismtipsandadvice/posts/2132458867409130/"),
        )
        self.assertEqual(
            extract_post_id_and_url(
                "https://www.facebook.com/groups/g1/?multi_permalinks=123%2C456&notif_t=group_highlight"
            ),
            (None, None),
        )

    def test_is_reply_notification_skips_team_only_likes_and_highlights(self):
        team = {"lucas bennett", "kainat malik", "ethan blake"}

        # Team-only mention -> SKIP
        self.assertFalse(is_reply_notification(
            "https://www.facebook.com/groups/bookmysafar/?post_id=123&comment_id=45&reply_comment_id=67",
            "Unread Ethan Blake and Kainat Malik mentioned you in their comments. 20h",
            team,
        ))
        self.assertFalse(is_reply_notification(
            "https://www.facebook.com/groups/869822194641867/?post_id=123&comment_id=45",
            "Unread Kainat Malik mentioned you in a comment in Dubai Lovers. 17h",
            team,
        ))
        # Like reaction -> SKIP
        self.assertFalse(is_reply_notification(
            "https://www.facebook.com/groups/g1/posts/123/?comment_id=45&notif_t=feedback_reaction_generic",
            'Unread Anonymous participant and Kainat Malik like your comment: "Hi" 4h',
            team,
        ))
        # Mixed team + REAL client -> KEEP!
        self.assertTrue(is_reply_notification(
            "https://www.facebook.com/groups/837343257383746/?post_id=1661499231634807&comment_id=1661598158291581&reply_comment_id=1661633738288023",
            "Unread Kainat Malik and Hansa Geesara mentioned you in their comments. 22h",
            team,
        ))
        # Direct client reply -> KEEP!
        self.assertTrue(is_reply_notification(
            "https://www.facebook.com/groups/g1/?post_id=999&comment_id=11&reply_comment_id=22",
            "Unread Sarah Khan replied to your comment in Dubai Travel. 5m",
            team,
        ))

    def test_author_parsing_ignore_and_mention_strip(self):
        team = {"lucas bennett", "kainat malik", "ethan blake"}
        self.assertEqual(
            extract_notification_authors("Unread Kainat Malik and Hansa Geesara mentioned you in their comments. 22h"),
            ["Kainat Malik", "Hansa Geesara"],
        )
        self.assertTrue(should_ignore_author("Kainat Malik", team))
        self.assertFalse(should_ignore_author("Hansa Geesara", team))
        self.assertFalse(should_ignore_author("Anonymous participant", team))
        self.assertEqual(_strip_leading_mention("Lucas Bennett Thank you so much!", team), "Thank you so much!")
        self.assertEqual(
            make_notif_key("123", "Hansa Geesara", "Thank you"),
            make_notif_key("123", "  hansa geesara ", "thank   you"),
        )


if __name__ == "__main__":
    unittest.main()
