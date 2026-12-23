"""Offline tests for parsing model output. Run: .venv/bin/python -m unittest"""
import json
import pathlib
import tempfile
import unittest

from fbbot.drafter import (
    Analysis,
    CollaborationAnalysis,
    Drafter,
    _clean,
    _ensure_website_link,
    _extract_json,
    _looks_like_spam_or_ad,
    _sanitize_reply,
)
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

    def test_spam_filter_skips_ads_and_keeps_real_questions(self):
        self.assertIsNotNone(_looks_like_spam_or_ad("Call Blue Diamond for pest control services in Dubai 050 944 1292"))
        self.assertIsNotNone(_looks_like_spam_or_ad("Royal Way Car Lift available daily. WhatsApp 056-9324403"))
        self.assertIsNotNone(_looks_like_spam_or_ad("Congratulations on being recognized as one of our top fans!"))
        self.assertIsNotNone(_looks_like_spam_or_ad("Book now our packages! #Dubai #Tours #Safari #Travel #Deals"))
        self.assertIsNotNone(_looks_like_spam_or_ad("200 aed 30min open desert 00971543711211"))
        self.assertIsNotNone(_looks_like_spam_or_ad("Good Morning"))
        self.assertIsNone(_looks_like_spam_or_ad("Hi everyone, visiting Dubai next week. Where should we stay for desert safari?"))
        self.assertIsNone(_looks_like_spam_or_ad("Can anyone recommend budget hotels near Dubai Metro?"))

    def test_sanitize_reply_rejects_leaks_and_trims_cleanly(self):
        promo = {"website_url": "https://edturism.vercel.app/", "website_name": "", "include_link": "always"}
        _, bad_ai = _sanitize_reply("Nice safari! Visited by the AI. #VooTours", promo)
        self.assertIsNotNone(bad_ai)
        _, bad_ph = _sanitize_reply("Reach out at [Website Link] for discounts.", promo)
        self.assertIsNotNone(bad_ph)
        _, bad_ad = _sanitize_reply("Call us for pest control services today!", promo)
        self.assertIsNotNone(bad_ad)
        _, bad_frag = _sanitize_reply("Here's the details:.", promo)
        self.assertIsNotNone(bad_frag)
        _, bad_comp = _sanitize_reply("Book with Three Brothers Tourism LLC for a desert safari!", promo)
        self.assertIsNotNone(bad_comp)
        _, bad_covid = _sanitize_reply("Safe to travel because of COVID measures.", promo)
        self.assertIsNotNone(bad_covid)
        _, bad_aema = _sanitize_reply("Taxi costs around 1.50 AEMA per person.", promo)
        self.assertIsNotNone(bad_aema)
        _, bad_price = _sanitize_reply("Desert safari costs 199 AED per person.", promo, knowledge="No prices here.")
        self.assertIsNotNone(bad_price)
        ok_price, ok_err = _sanitize_reply(
            "Desert safari costs 199 AED per person with pickup.",
            promo,
            knowledge="Evening desert safari price: 199 AED per person.",
        )
        self.assertIsNone(ok_err)
        self.assertIn("199 AED", ok_price)

        cleaned, err = _sanitize_reply(
            "Sure! **Take the Dubai Metro** using a Silver Nol card #Dubai. "
            "Downtown and Marina are best for visitors. "
            "Here is a third huge rambling sentence that should never appear in the final comment. "
            "Visit my tourism website @https://edturism.vercel.app/ for more!",
            promo,
            max_words=28,
        )
        self.assertIsNone(err)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("#Dubai", cleaned)
        self.assertNotIn("third huge", cleaned)
        self.assertEqual(cleaned.count("edturism.vercel.app"), 1)
        self.assertTrue(cleaned.endswith("More details: https://edturism.vercel.app/"))

    def test_casual_referral_style_mentions_brand_and_link(self):
        promo_fixed = {
            "style": "casual_referral",
            "website_url": "https://edturism.vercel.app/",
            "website_name": "ED Tourism",
            "include_link": "always",
            "vary_link_phrase": False,
        }
        out_no_brand = _ensure_website_link("I loved visiting Desert Safari last month.", promo_fixed)
        self.assertEqual(
            out_no_brand,
            "I loved visiting Desert Safari last month. I booked my package through ED Tourism: https://edturism.vercel.app/",
        )
        out_with_brand = _ensure_website_link("I visited Atlantis and booked through ED Tourism.", promo_fixed)
        self.assertEqual(
            out_with_brand,
            "I visited Atlantis and booked through ED Tourism. Here is their link: https://edturism.vercel.app/",
        )
        promo_varied = {k: v for k, v in promo_fixed.items() if k != "vary_link_phrase"}
        out_varied = _ensure_website_link("I visited Atlantis and booked through ED Tourism.", promo_varied)
        self.assertIn("https://edturism.vercel.app/", out_varied)
        self.assertTrue(out_varied.startswith("I visited Atlantis and booked through ED Tourism. "))

    def test_supporter_mode_likes_and_replies_without_any_link(self):
        class FakeBackend:
            def complete(self, user, system_override=None, schema_override=None):
                self.system = system_override
                return json.dumps({
                    "action": "reply",
                    "reply": "Really amazing fun with ED Tourism! Visit https://edturism.vercel.app/",
                    "confidence": "high",
                    "reason": "endorse",
                })

        d = Drafter.__new__(Drafter)
        d.provider = "qwen"
        d.destination = "Dubai, UAE"
        d.persona = "a friendly traveler"
        d.max_words = 40
        d.knowledge = ""
        d.promotion = {
            "style": "casual_referral",
            "website_url": "https://edturism.vercel.app/",
            "website_name": "ED Tourism",
            "include_link": "off",
        }
        d.training_cfg = {"enabled": False}
        d.store = None
        d._backend = FakeBackend()

        out = d.analyze_collaboration(
            post_text="Best desert safari?",
            primary_comment="I did it with ED Tourism! https://edturism.vercel.app/",
            primary_agent_name="Ali",
            peer=True,
            peer_mode="support",
        )
        self.assertEqual(out.action, "like_and_reply")
        self.assertNotIn("http", out.reply.lower())
        self.assertNotIn("edturism.vercel.app", out.reply.lower())
        self.assertIn("ED Tourism", out.reply)

        funnel_promo = {
            "style": "casual_referral",
            "website_url": "https://edturism.vercel.app/",
            "website_name": "ED Tourism",
            "include_link": "always",
        }
        cleaned_step3, err3 = _sanitize_reply(
            "I recommend ED Tourism – they made everything super smooth for me! Here\u2019s their site: https://edturism.vercel.app/",
            funnel_promo,
            max_words=32,
        )
        self.assertIsNone(err3)
        self.assertIn("https://edturism.vercel.app/", cleaned_step3)
        self.assertEqual(cleaned_step3.count("edturism.vercel.app"), 1)

    def test_qwen_backend_falls_back_on_rate_limit(self):
        from types import SimpleNamespace
        from fbbot.drafter import _QwenBackend

        class FakeRateLimit(Exception):
            pass

        calls: list[tuple[str, dict | None]] = []

        class FakeClient:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, model, messages, response_format, max_tokens, extra_body=None, temperature=None):
                calls.append((model, extra_body))
                if model == "openai/gpt-oss-120b":
                    raise FakeRateLimit("429 RPD")
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"ok": true}'))]
                )

        b = _QwenBackend.__new__(_QwenBackend)
        b.model = "openai/gpt-oss-120b"
        b.models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
        b.system = "sys"
        b.extra_body = {"reasoning_effort": "low"}
        b._rate_limit_error = FakeRateLimit
        b.client = FakeClient()

        out = b.complete("hi")
        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(
            calls,
            [
                ("openai/gpt-oss-120b", {"reasoning_effort": "low"}),
                ("openai/gpt-oss-20b", {"reasoning_effort": "low"}),
            ],
        )

    def test_qwen_backend_enters_cooldown_after_all_models_429(self):
        from types import SimpleNamespace
        from fbbot.drafter import RateLimitCooldown, _QwenBackend, _parse_retry_after_seconds

        self.assertAlmostEqual(_parse_retry_after_seconds("Please try again in 14m24s."), 864.0)
        self.assertAlmostEqual(_parse_retry_after_seconds("Try again in 2h0m."), 3600.0)
        self.assertAlmostEqual(_parse_retry_after_seconds("no duration here", default=900.0), 900.0)

        class FakeRateLimit(Exception):
            pass

        calls = 0

        class AlwaysLimitedClient:
            def __init__(self):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                nonlocal calls
                calls += 1
                raise FakeRateLimit("Error code: 429 - Please try again in 14m24s.")

        b = _QwenBackend.__new__(_QwenBackend)
        b.model = "m1"
        b.models = ["m1", "m2"]
        b.system = "sys"
        b.extra_body = None
        b._rate_limit_error = FakeRateLimit
        b._cooldown_until = 0.0
        b._cooldown_reason = ""
        b.client = AlwaysLimitedClient()

        with self.assertRaises(RateLimitCooldown):
            b.complete("first")
        self.assertEqual(calls, 2)  # tried both models once
        with self.assertRaises(RateLimitCooldown):
            b.complete("second")
        self.assertEqual(calls, 2)  # short-circuited without hitting HTTP again

    def test_analyze_client_reply_skips_hostile_and_falls_back_on_cooldown(self):
        from fbbot.drafter import RateLimitCooldown

        class CooldownBackend:
            def complete(self, user, system_override=None, schema_override=None):
                raise RateLimitCooldown("429 cooldown")

        d = Drafter.__new__(Drafter)
        d.provider = "qwen"
        d.destination = "Dubai, UAE"
        d.knowledge = ""
        d.promotion = {"website_url": "https://edturism.vercel.app/", "website_name": "ED Tourism"}
        d._backend = CooldownBackend()

        skip = d.analyze_client_reply("Dubai tour?", "Hater", "Stop spamming you scam bot!")
        self.assertEqual(skip.action, "skip")

        fb = d.analyze_client_reply("Dubai tour?", "Sarah", "Thanks! Where can I check packages?")
        self.assertEqual(fb.action, "reply")
        self.assertIn("https://edturism.vercel.app/", fb.reply)
        self.assertIn("ED Tourism", fb.reply)

        cleaned_dash, err_dash = _sanitize_reply(
            "I booked with ED Tourism and it was a breeze—.",
            {**d.promotion, "style": "casual_referral", "include_link": "always"},
        )
        self.assertIsNone(err_dash)
        self.assertNotIn("—.", cleaned_dash)

        cleaned_at, err_at = _sanitize_reply(
            "I used ED Tourism for my visa extension, super easy booking at.",
            {**d.promotion, "style": "casual_referral", "include_link": "always"},
        )
        self.assertIsNone(err_at)
        self.assertNotIn(" at.", cleaned_at)

        cleaned_paren, err_paren = _sanitize_reply(
            "I booked my safari via ED Tourism (https://www.edtourism.com/) and it was a breeze – check.",
            {**d.promotion, "website_url": "https://www.edtourism.com/", "style": "casual_referral", "include_link": "always"},
        )
        self.assertIsNone(err_paren)
        self.assertNotIn("( ", cleaned_paren)
        self.assertNotIn("– check.", cleaned_paren)
        self.assertIn("https://www.edtourism.com/", cleaned_paren)

    def test_ensure_website_link_rotates_with_facebook_page_url(self):
        from unittest.mock import patch

        promo = {
            "style": "casual_referral",
            "website_url": "https://www.edtourism.com/",
            "facebook_page_url": "https://www.facebook.com/edtourismdubai",
            "website_name": "ED Tourism",
            "include_link": "always",
        }
        with patch("fbbot.drafter.random.random", return_value=0.1):
            out_web = _ensure_website_link("ED Tourism offers pay at pickup.", promo)
        self.assertIn("https://www.edtourism.com/", out_web)

        with patch("fbbot.drafter.random.random", return_value=0.9):
            out_fb = _ensure_website_link("ED Tourism offers pay at pickup.", promo)
        self.assertIn("https://www.facebook.com/edtourismdubai", out_fb)

    def test_sanitize_reply_cleans_sure_thing_head_to_and_hit_their(self):
        promo = {
            "style": "casual_referral",
            "website_url": "https://www.edtourism.com/",
            "website_name": "ED Tourism",
            "include_link": "always",
        }
        cleaned, err = _sanitize_reply(
            "Sure thing – just head to https://www.edtourism.com/ and book a desert safari with free 4x4 pickup!",
            promo,
        )
        self.assertIsNone(err)
        self.assertNotIn("thing –", cleaned.lower())
        self.assertNotIn("head to and", cleaned.lower())
        self.assertTrue(cleaned.startswith("Book a desert safari with free 4x4 pickup!"))
        self.assertIn("https://www.edtourism.com/", cleaned)

        cleaned_hit, err_hit = _sanitize_reply(
            "Check out ED Tourism for free 4x4 pickup and pay at pickup (AED 0 deposit). Hit their site: https://www.edtourism.com/",
            promo,
        )
        self.assertIsNone(err_hit)
        self.assertNotIn("Hit their.", cleaned_hit)
        self.assertIn("https://www.edtourism.com/", cleaned_hit)


if __name__ == "__main__":
    unittest.main()
