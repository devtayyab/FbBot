"""Offline tests for the Facebook JSON parser. Run: .venv/bin/python -m unittest"""
import json
import unittest

from fbbot.scraper import extract_posts, parse_blob, should_stop_scrolling

STORY = {
    "__typename": "Story",
    "post_id": "111",
    "url": "https://www.facebook.com/groups/travelgroup/posts/111/?__cft__=x",
    "comet_sections": {
        "content": {
            "story": {
                "__typename": "Story",
                "post_id": "111",
                "url": "https://www.facebook.com/groups/travelgroup/posts/111/",
                "actors": [{"__typename": "User", "id": "42", "name": "Sara K"}],
                "message": {"text": "Coming to Lahore next week, where should I stay?"},
                "attached_story": {
                    "__typename": "Story",
                    "message": {"text": "a shared post deeper down"},
                },
            }
        },
        "context_layout": {"story": {"comet_sections": {"metadata": [{"story": {"creation_time": 1762862400}}]}}},
    },
}
COMMENT = {"__typename": "Comment", "url": "https://www.facebook.com/groups/travelgroup/posts/111/?comment_id=9"}


class ExtractTest(unittest.TestCase):
    def test_extracts_post_fields(self):
        posts = extract_posts({"data": {"node": {"group_feed": {"edges": [{"node": STORY}, {"node": COMMENT}]}}}})
        self.assertEqual(list(posts), ["111"])
        post = posts["111"]
        self.assertEqual(post["url"], "https://www.facebook.com/groups/travelgroup/posts/111/")
        self.assertEqual(post["text"], "Coming to Lahore next week, where should I stay?")
        self.assertEqual(post["author_name"], "Sara K")
        self.assertEqual(post["author_id"], "42")
        self.assertEqual(post["created_at"], 1762862400)

    def test_permalink_urls_and_missing_post_id(self):
        story = {"__typename": "Story", "url": "https://www.facebook.com/groups/123/permalink/555/"}
        self.assertIn("555", extract_posts(story))

    def test_extracts_permalink_url_field(self):
        story = {
            "__typename": "Story",
            "post_id": "777",
            "permalink_url": "https://www.facebook.com/groups/123/posts/777/?ref=share",
            "creation_time": 1796202949,
            "actors": [{"__typename": "User", "id": "88", "name": "Ali"}],
            "message": {"text": "Best metro pass in Dubai?"},
        }
        posts = extract_posts(story)
        self.assertIn("777", posts)
        self.assertEqual(posts["777"]["url"], "https://www.facebook.com/groups/123/posts/777/")
        self.assertEqual(posts["777"]["author_name"], "Ali")
        self.assertEqual(posts["777"]["text"], "Best metro pass in Dubai?")
        self.assertEqual(posts["777"]["created_at"], 1796202949)

    def test_shared_post_does_not_borrow_attached_story_fields(self):
        story = {
            "__typename": "Story",
            "post_id": "222",
            "url": "https://www.facebook.com/groups/travelgroup/posts/222/",
            "attached_story": {
                "__typename": "Story",
                "post_id": "999",
                "url": "https://www.facebook.com/groups/othergroup/posts/999/",
                "message": {"text": "the original shared post"},
                "creation_time": 1500000000,
            },
            "comet_sections": {"metadata": [{"story": {"creation_time": 1762862400}}]},
        }
        posts = extract_posts(story)
        self.assertEqual(list(posts), ["222"])
        self.assertIsNone(posts["222"].get("text"))
        self.assertEqual(posts["222"]["created_at"], 1762862400)

    def test_parse_blob_handles_prefix_and_multiple_docs(self):
        blob = "for (;;);" + json.dumps({"a": 1}) + "\n" + json.dumps({"b": 2}) + "\nnot json"
        self.assertEqual(parse_blob(blob), [{"a": 1}, {"b": 2}])

    def test_extracts_nested_story_comments(self):
        story = {
            "__typename": "Story",
            "post_id": "333",
            "url": "https://www.facebook.com/groups/travelgroup/posts/333/",
            "message": {"text": "Best biryani in Lahore?"},
            "feedback": {
                "display_comments": {
                    "edges": [
                        {"node": {
                            "__typename": "Comment", "author": {"name": "Bilal"}, "body": {"text": "Try Gulberg!"},
                            "feedback": {"replies": {"edges": [
                                {"node": {"__typename": "Comment", "author": {"name": "Sana"}, "body": {"text": "Agreed"}}}
                            ]}},
                        }},
                        {"node": {"__typename": "Comment", "author": {"name": "Omar"}, "body": {"text": "Or Johar Town"}}},
                    ]
                }
            },
        }
        posts = extract_posts(story)
        self.assertIn("333", posts)
        self.assertEqual(posts["333"]["comments"], [
            {"author": "Bilal", "text": "Try Gulberg!", "is_reply": False},
            {"author": "Sana", "text": "Agreed", "is_reply": True},
            {"author": "Omar", "text": "Or Johar Town", "is_reply": False},
        ])

    def test_should_stop_scrolling(self):
        known = {"1", "2", "3", "4"}
        # Still finding new posts -> keep scrolling
        self.assertFalse(should_stop_scrolling(["1", "99"], known, 3, 3, 0))
        # All seen in batch, but haven't hit threshold yet -> keep scrolling
        self.assertFalse(should_stop_scrolling(["1", "2"], known, 2, 3, 0))
        # All seen in batch AND threshold reached -> stop early
        self.assertTrue(should_stop_scrolling(["2", "3"], known, 3, 3, 0))
        # Two empty scroll cycles -> stop early
        self.assertTrue(should_stop_scrolling([], known, 0, 3, 2))


if __name__ == "__main__":
    unittest.main()
