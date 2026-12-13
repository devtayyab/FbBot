"""Offline tests for parsing model output. Run: .venv/bin/python -m unittest"""
import json
import pathlib
import tempfile
import unittest

from fbbot.drafter import Analysis, CollaborationAnalysis, Drafter, _clean, _ensure_website_link, _extract_json
from fbbot.store import Store


class ExtractJsonTest(unittest.TestCase):
    def test_strips_think_block_and_code_fence(self):
        raw = '<think>let me see {not json}</think>\n```json\n{"relevant": true, "reply": "Hi"}\n```'
        self.assertEqual(_extract_json(raw), '{"relevant": true, "reply": "Hi"}')

    def test_rejects_output_without_json(self):
        with self.assertRaises(ValueError):
            _extract_json("Sorry, I can't help with that.")

    def test_lenient_fields(self):
        a = Analysis.model_validate_json('{"relevant": true, "reply": "Go early", "confidence": "High", "travel_dates": null}')
        self.assertEqual(a.confidence, "high")
        self.assertEqual(a.travel_dates, "")
        self.assertEqual(a.questions, [])

    def test_collaboration_analysis(self):
        c = CollaborationAnalysis.model_validate_json(
            '{"action": "Reply", "reply": "Agree with Ali!", "confidence": "HIGH", "reason": "Adds tip"}'
        )
        self.assertEqual(c.action, "reply")
        self.assertEqual(c.reply, "Agree with Ali!")
        self.assertEqual(c.confidence, "high")

    def test_collaboration_like_action(self):
        c = CollaborationAnalysis.model_validate_json(
            '{"action": "like", "reply": null, "confidence": "medium", "reason": "Already answered"}'
        )
        self.assertEqual(c.action, "like")
        self.assertEqual(c.reply, "")

    def test_collaboration_like_and_reply_and_better_comment(self):
        c1 = CollaborationAnalysis.model_validate_json(
            '{"action": "like_and_reply", "reply": "Agreed, also go before 8pm!", "confidence": "high", "reason": "Extra tip"}'
        )
        self.assertEqual(c1.action, "like_and_reply")
        self.assertEqual(c1.reply, "Agreed, also go before 8pm!")

        c2 = CollaborationAnalysis.model_validate_json(
            '{"action": "comment", "reply": "Better standalone advice here.", "confidence": "high", "reason": "Missed main question"}'
        )
        self.assertEqual(c2.action, "comment")
        self.assertEqual(c2.reply, "Better standalone advice here.")

    def test_clean_removes_newlines_and_quotes(self):
        self.assertEqual(_clean('"Take the metro.\nIt is fast."'), "Take the metro. It is fast.")


class PeerCollaborationTest(unittest.TestCase):
    """Between teammates the only outcomes are comment, reply or skip, whatever the model says."""

    def _run(self, answer: dict):
        import json as _json
        from fbbot.drafter import Drafter

        class FakeBackend:
            def complete(self, user, system_override=None, schema_override=None):
                self.system, self.schema = system_override, schema_override
                return _json.dumps(answer)

        d = Drafter.__new__(Drafter)
        d.provider, d.destination, d.persona, d.max_words, d.knowledge = "claude", "Lahore", "a local", 40, "notes"
        d._backend = FakeBackend()
        return d, d.analyze_collaboration("post", "existing", "Ali", peer=True)

    def test_like_becomes_skip(self):
        _, out = self._run({"action": "like", "reply": "", "confidence": "high", "reason": "complete"})
        self.assertEqual(out.action, "skip")

    def test_like_and_reply_loses_the_like(self):
        _, out = self._run(
            {"action": "like_and_reply", "reply": "It opens at 6pm, not 4pm.", "confidence": "high", "reason": "hours"}
        )
        self.assertEqual(out.action, "reply")

    def test_empty_text_is_skip(self):
        _, out = self._run({"action": "comment", "reply": "", "confidence": "high", "reason": ""})
        self.assertEqual(out.action, "skip")

    def test_peer_prompt_and_schema_are_used(self):
        from fbbot.drafter import PEER_SCHEMA
        d, out = self._run(
            {"action": "comment", "reply": "Fare is 500, agree it first.", "confidence": "high", "reason": "fare"}
        )
        self.assertEqual(out.action, "comment")
        self.assertIs(d._backend.schema, PEER_SCHEMA)
        self.assertIn("MORE ACCURATE", d._backend.system)


class PromotionAndTrainingDrafterTest(unittest.TestCase):
    def test_ensure_website_link_appends_only_when_missing(self):
        promo = {"website_url": "https://dubaitours.example.com", "website_name": "Dubai Tours", "include_link": "always"}
        with_link = _ensure_website_link("Take the Red Line metro to Marina.", promo)
        self.assertTrue(with_link.endswith("Explore more (Dubai Tours): https://dubaitours.example.com"))
        # Does not double-append if domain is already mentioned
        already = _ensure_website_link("Book on dubaitours.example.com for sunset tours.", promo)
        self.assertEqual(already, "Book on dubaitours.example.com for sunset tours.")

    def test_analyze_injects_learned_examples_and_appends_website_link(self):
        class FakeBackend:
            def complete(self, user, system_override=None, schema_override=None):
                self.last_system = system_override
                return json.dumps({
                    "relevant": True,
                    "is_visitor": True,
                    "questions": ["Best desert safari?"],
                    "travel_dates": "",
                    "reply": "Go around 3:30 PM for sunset views.",
                    "confidence": "medium",
                    "skip_reason": "",
                })

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(pathlib.Path(tmp) / "t.db")
            try:
                store.record_training_example(
                    post_text="Best time for desert safari in Dubai?",
                    reply_text="Afternoon 3-4 PM pickup is ideal.",
                    source="user_good",
                    rating="good",
                )
                store.record_training_example(
                    post_text="Hotel recommendation?",
                    reply_text="Great question! Hope this helps!",
                    source="user_bad",
                    rating="bad",
                    feedback_note="No cheesy filler phrases",
                )
                d = Drafter.__new__(Drafter)
                d.provider = "qwen"
                d.destination = "Dubai, UAE"
                d.persona = "a local guide"
                d.max_words = 40
                d.knowledge = "Desert safari starts 3-4 PM."
                d.promotion = {
                    "website_url": "https://dubaitours.example.com",
                    "website_name": "",
                    "include_link": "always",
                    "tourism_mode": True,
                }
                d.training_cfg = {"enabled": True, "max_good_examples": 3, "max_avoid_rules": 2}
                d._base_system = "BASE SYSTEM"
                d.store = store
                d._backend = FakeBackend()

                out = d.analyze("Planning desert safari next week, any tips?")
                self.assertTrue(out.relevant)
                self.assertIn("https://dubaitours.example.com", out.reply)
                self.assertIn("<learned_examples>", d._backend.last_system)
                self.assertIn("<avoid_mistakes>", d._backend.last_system)
                self.assertIn("No cheesy filler phrases", d._backend.last_system)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
