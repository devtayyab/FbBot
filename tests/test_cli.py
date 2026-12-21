"""Unit tests for multi-agent parallel scan and error isolation in cli.py."""
import pathlib
import tempfile
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from fbbot import cli
from fbbot.browser import NotLoggedIn
from fbbot.config import DEFAULTS, _merge
from fbbot.drafter import Analysis, CollaborationAnalysis
from fbbot.store import Store


class FakeDrafter:
    setup_errors = (ValueError,)

    def __init__(self, cfg):
        self.agent_id = cfg["agent_id"]

    def analyze(self, text: str, first_time_poster: bool = False):
        return Analysis(relevant=True, reply=f"Reply from {self.agent_id}", confidence="high")

    def analyze_collaboration(self, post_text: str, primary_comment: str, primary_agent_name: str = "",
                              existing_replies=None, peer: bool = False):
        return CollaborationAnalysis(action="skip", reply="", confidence="high", reason="ok")


class MultiAgentCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = pathlib.Path(self.tmp.name)
        self.tmp.close()

    def tearDown(self):
        for suffix in ("", "-wal", "-shm"):
            p = pathlib.Path(str(self.db_path) + suffix)
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

    def _make_cfg(self):
        return _merge(DEFAULTS, {
            "groups": [
                "https://fb.com/groups/g1",
                "https://fb.com/groups/g2",
                "https://fb.com/groups/g3",
                "https://fb.com/groups/g4",
            ],
            "destination": "Dubai, UAE",
            "scan": {"max_parallel_agents": 2, "scrolls": 1, "stop_after_seen": 3},
            "agents": {
                "agent_1": {"name": "Ali", "post": {"auto_post": False}},
                "agent_2": {"name": "Hamza", "post": {"auto_post": False}},
            },
        })

    def test_parallel_sharded_scan_across_agents(self):
        cfg = self._make_cfg()
        scraped_by_agent: list[tuple[str, str]] = []

        @contextmanager
        def fake_browser(agent_cfg, agent_id="default", headless=None):
            yield SimpleNamespace(agent_id=agent_id)

        def fake_scrape(ctx, group_url, scrolls, debug=False, known_ids=None, stop_after_seen=3, agent_id=None):
            scraped_by_agent.append((ctx.agent_id, group_url))
            gid = group_url.rsplit("/", 1)[-1]
            return [{
                "post_id": f"post_{gid}",
                "url": f"{group_url}/posts/post_{gid}",
                "text": f"Question in {gid}?",
                "author_name": "Visitor",
                "author_id": f"u_{gid}",
            }]

        args = SimpleNamespace(agent=None, all_groups=False, workers=2, debug=False)
        with (
            patch.object(cli, "Store", lambda: Store(self.db_path)),
            patch.object(cli, "_browser", fake_browser),
            patch("fbbot.drafter.Drafter", FakeDrafter),
            patch("fbbot.scraper.scrape_group", fake_scrape),
            patch.object(cli, "_notify"),
        ):
            cli.cmd_scan(cfg, args)

        # Agent 1 got g1, g3 and Agent 2 got g2, g4
        a1_groups = sorted(g for aid, g in scraped_by_agent if aid == "agent_1")
        a2_groups = sorted(g for aid, g in scraped_by_agent if aid == "agent_2")
        self.assertEqual(a1_groups, ["https://fb.com/groups/g1", "https://fb.com/groups/g3"])
        self.assertEqual(a2_groups, ["https://fb.com/groups/g2", "https://fb.com/groups/g4"])

        with Store(self.db_path) as s:
            pending = s.pending_actions()
            self.assertEqual(len(pending), 4)
            by_agent = {r["post_id"]: r["agent_id"] for r in pending}
            self.assertEqual(by_agent["post_g1"], "agent_1")
            self.assertEqual(by_agent["post_g2"], "agent_2")

    def test_one_logged_out_agent_does_not_stop_healthy_agent(self):
        cfg = self._make_cfg()

        @contextmanager
        def fake_browser(agent_cfg, agent_id="default", headless=None):
            yield SimpleNamespace(agent_id=agent_id)

        def fake_scrape(ctx, group_url, scrolls, debug=False, known_ids=None, stop_after_seen=3, agent_id=None):
            if ctx.agent_id == "agent_1":
                raise NotLoggedIn("agent_1 session expired")
            gid = group_url.rsplit("/", 1)[-1]
            return [{
                "post_id": f"post_{gid}",
                "url": f"{group_url}/posts/post_{gid}",
                "text": "Where to stay in Dubai?",
                "author_name": "Visitor",
            }]

        args = SimpleNamespace(agent=None, all_groups=False, workers=2, debug=False)
        with (
            patch.object(cli, "Store", lambda: Store(self.db_path)),
            patch.object(cli, "_browser", fake_browser),
            patch("fbbot.drafter.Drafter", FakeDrafter),
            patch("fbbot.scraper.scrape_group", fake_scrape),
            patch.object(cli, "_notify"),
        ):
            cli.cmd_scan(cfg, args)

        with Store(self.db_path) as s:
            pending = s.pending_actions()
            self.assertEqual(len(pending), 2)
            self.assertTrue(all(r["agent_id"] == "agent_2" for r in pending))


    def _run_scan(self, cfg, args):
        scraped_by_agent: list[tuple[str, str]] = []

        @contextmanager
        def fake_browser(agent_cfg, agent_id="default", headless=None):
            yield SimpleNamespace(agent_id=agent_id)

        def fake_scrape(ctx, group_url, scrolls, debug=False, known_ids=None, stop_after_seen=3, agent_id=None):
            scraped_by_agent.append((ctx.agent_id, group_url))
            gid = group_url.rsplit("/", 1)[-1]
            return [{
                "post_id": f"post_{gid}",
                "url": f"{group_url}/posts/post_{gid}",
                "text": f"Question in {gid}?",
                "author_name": "Visitor",
                "author_id": f"u_{gid}",
            }]

        with (
            patch.object(cli, "Store", lambda: Store(self.db_path)),
            patch.object(cli, "_browser", fake_browser),
            patch("fbbot.drafter.Drafter", FakeDrafter),
            patch("fbbot.scraper.scrape_group", fake_scrape),
            patch.object(cli, "_notify"),
        ):
            cli.cmd_scan(cfg, args)
        return scraped_by_agent

    def test_cmd_scan_count_expands_single_agent_config(self):
        cfg = self._make_cfg()
        cfg["agents"] = {"agent_1": cfg["agents"]["agent_1"]}
        args = SimpleNamespace(agent=None, agents=None, count=2, all_groups=False, workers=2, debug=False)

        scraped_by_agent = self._run_scan(cfg, args)

        a1_groups = sorted(g for aid, g in scraped_by_agent if aid == "agent_1")
        a2_groups = sorted(g for aid, g in scraped_by_agent if aid == "agent_2")
        self.assertEqual(a1_groups, ["https://fb.com/groups/g1", "https://fb.com/groups/g3"])
        self.assertEqual(a2_groups, ["https://fb.com/groups/g2", "https://fb.com/groups/g4"])

        with Store(self.db_path) as s:
            pending = s.pending_actions()
            self.assertEqual({r["agent_id"] for r in pending}, {"agent_1", "agent_2"})
            self.assertEqual(len(pending), 4)

    def test_cmd_scan_agents_flag_filters_and_shards_subset(self):
        cfg = self._make_cfg()
        cfg["agents"]["agent_3"] = {"name": "Zain", "post": {"auto_post": False}}
        args = SimpleNamespace(agent=None, agents="agent_1,agent_3", count=None, all_groups=False, workers=2, debug=False)

        scraped_by_agent = self._run_scan(cfg, args)

        seen_agents = {aid for aid, _ in scraped_by_agent}
        self.assertEqual(seen_agents, {"agent_1", "agent_3"})
        self.assertEqual({g for _, g in scraped_by_agent}, set(cfg["groups"]))

    def test_cmd_post_auto_captures_training_and_exports_jsonl(self):
        cfg = self._make_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = pathlib.Path(tmp) / "train.jsonl"
            hist_path = pathlib.Path(tmp) / "history.csv"
            cfg["training"] = {"enabled": True, "auto_capture": True, "dataset_path": str(ds_path)}
            cfg["agents"] = {"agent_1": {"name": "Ali", "post": {"auto_post": True}}}

            with Store(self.db_path) as s:
                s.add_post(
                    {"post_id": "p999", "url": "https://fb.com/groups/g1/posts/999", "text": "Best tour in Dubai?"},
                    "https://fb.com/groups/g1",
                    "approved",
                )
                s.add_action(
                    post_id="p999",
                    agent_id="agent_1",
                    action_type="comment",
                    content="Try desert safari! Details: https://tours.example.com",
                    confidence="high",
                    status="approved",
                    approved_by="auto",
                )

            @contextmanager
            def fake_browser(agent_cfg, agent_id="default", headless=None):
                yield SimpleNamespace(agent_id=agent_id)

            args = SimpleNamespace(agent=None, agents="agent_1", count=None, workers=1, dry_run=False)
            with (
                patch.object(cli, "Store", lambda: Store(self.db_path)),
                patch.object(cli, "_browser", fake_browser),
                patch.object(cli, "HISTORY_CSV", hist_path),
                patch("fbbot.poster.post_comment"),
            ):
                cli.cmd_post(cfg, args)

            with Store(self.db_path) as s:
                examples = s.list_training_examples()
                self.assertEqual(len(examples), 1)
                self.assertEqual(examples[0]["source"], "auto_posted")
                self.assertIn("https://tours.example.com", examples[0]["reply_text"])
            self.assertTrue(ds_path.exists())
            self.assertIn("https://tours.example.com", ds_path.read_text(encoding="utf-8"))

    def test_conversation_funnel_chains_4_steps_and_is_idempotent(self):
        cfg = _merge(DEFAULTS, {
            "groups": ["https://fb.com/groups/g1"],
            "destination": "Dubai, UAE",
            "promotion": {
                "style": "conversation_funnel",
                "website_url": "https://edturism.vercel.app/",
                "website_name": "ED Tourism",
                "include_link": "always",
            },
            "agents": {
                "agent_1": {
                    "role": "primary", "name": "Ali",
                    "post": {"auto_post": True, "auto_post_min_confidence": "low"},
                    "collaboration": {"reply_delay_mins": 0},
                },
                "agent_2": {
                    "role": "supporter", "name": "Hamza",
                    "post": {"auto_post": True, "auto_post_min_confidence": "low"},
                    "collaboration": {"funnel_step": "ask_service", "min_delay_after_primary_mins": 0},
                },
                "agent_3": {
                    "role": "supporter", "name": "Zain",
                    "post": {"auto_post": True, "auto_post_min_confidence": "low"},
                    "collaboration": {"funnel_step": "endorse", "min_delay_after_primary_mins": 0},
                },
            },
        })
        from fbbot.config import get_agents

        class FunnelDrafter:
            setup_errors = (ValueError,)

            def __init__(self, agent_cfg):
                self.agent_id = agent_cfg["agent_id"]

            def analyze_funnel_step(self, post_text, step, primary_comment="", question_reply="", recommendation_reply=""):
                replies = {
                    "ask_service": ("like_and_reply", "Which services do you suggest for booking?"),
                    "recommend_link": ("reply", "I suggest ED Tourism! Link: https://edturism.vercel.app/"),
                    "endorse": ("like_and_reply", "Their services are really good, highly recommended!"),
                }
                act, txt = replies[step]
                return CollaborationAnalysis(action=act, reply=txt, confidence="high", reason=step)

        agents = get_agents(cfg)
        drafters = {aid: FunnelDrafter(acfg) for aid, acfg in agents.items()}

        with Store(self.db_path) as s:
            s.add_post({"post_id": "f1", "url": "https://fb.com/g/f1", "text": "Best desert safari?"}, "https://fb.com/groups/g1", "approved")
            act1 = s.add_action(
                post_id="f1", agent_id="agent_1", action_type="comment",
                content="I visited recently and really loved it!", status="approved", approved_by="auto",
            )
            primary_info = s.get_primary_comment("f1")
            created1 = cli._coordinate_post(s, "f1", "Best desert safari?", agents, drafters, primary_info)
            created2 = cli._coordinate_post(s, "f1", "Best desert safari?", agents, drafters, primary_info)
            self.assertEqual(created1, 3)
            self.assertEqual(created2, 0)  # idempotent!

            acts = [dict(r) for r in s.get_post_actions("f1")]
            self.assertEqual(len(acts), 4)
            self.assertNotIn("http", acts[0]["content"])
            self.assertEqual((acts[1]["agent_id"], acts[1]["action_type"], acts[1]["target_action_id"]), ("agent_2", "like_and_reply", act1))
            self.assertNotIn("http", acts[1]["content"])
            self.assertEqual((acts[2]["agent_id"], acts[2]["action_type"], acts[2]["target_action_id"]), ("agent_1", "reply", acts[1]["action_id"]))
            self.assertIn("https://edturism.vercel.app/", acts[2]["content"])
            self.assertEqual((acts[3]["agent_id"], acts[3]["action_type"], acts[3]["target_action_id"]), ("agent_3", "like_and_reply", acts[2]["action_id"]))
            self.assertNotIn("http", acts[3]["content"])

            # Verify strict sequential gating: only act1 is due first, then act2, then act3, then act4
            self.assertEqual([r["action_id"] for r in s.due_actions("agent_1")], [act1])
            self.assertEqual(s.due_actions("agent_2"), [])
            s.mark_action_executed(act1)
            self.assertEqual([r["action_id"] for r in s.due_actions("agent_2")], [acts[1]["action_id"]])
            s.mark_action_executed(acts[1]["action_id"])
            self.assertEqual([r["action_id"] for r in s.due_actions("agent_1")], [acts[2]["action_id"]])
            s.mark_action_executed(acts[2]["action_id"])
            self.assertEqual([r["action_id"] for r in s.due_actions("agent_3")], [acts[3]["action_id"]])

    def test_post_agent_worker_holds_link_replies_when_daily_link_cap_reached(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        with Store(self.db_path) as s:
            s.add_post({"post_id": "lc1", "url": "https://fb.com/g/lc1", "text": "q1"}, "https://fb.com/groups/g1", "approved")
            s.add_post({"post_id": "lc2", "url": "https://fb.com/g/lc2", "text": "q2"}, "https://fb.com/groups/g1", "approved")
            s.add_post({"post_id": "lc3", "url": "https://fb.com/g/lc3", "text": "q3"}, "https://fb.com/groups/g1", "approved")
            done_link = s.add_action(post_id="lc1", agent_id="agent_1", action_type="reply", content="Already https://edturism.vercel.app/", status="approved")
            s.mark_action_executed(done_link)
            held_link = s.add_action(post_id="lc2", agent_id="agent_1", action_type="reply", content="Next https://edturism.vercel.app/", status="approved")
            free_comment = s.add_action(post_id="lc3", agent_id="agent_1", action_type="comment", content="Loved visiting Dubai!", status="approved")

        agent_cfg = {
            "agent_id": "agent_1",
            "post": {
                "max_per_day": 10,
                "max_per_run": 5,
                "max_link_replies_per_day": 1,
                "min_delay_seconds": 0,
                "max_delay_seconds": 0,
                "comment_box_labels": [],
            },
            "training": {"auto_capture": False},
        }
        posted = []
        with patch.object(cli, "Store", side_effect=lambda: Store(self.db_path)), \
             patch.object(cli, "_browser", return_value=nullcontext(object())), \
             patch("fbbot.poster.post_comment", side_effect=lambda *a, **kw: posted.append(("comment", a[2]))), \
             patch("fbbot.poster.reply_to_comment", side_effect=lambda *a, **kw: posted.append(("reply", a[3]))):
            executed, _ = cli._post_agent_worker("agent_1", agent_cfg, dry_run=False)

        self.assertEqual(executed, 1)
        self.assertEqual(posted, [("comment", "Loved visiting Dubai!")])
        with Store(self.db_path) as s:
            r_held = s.db.execute("SELECT status FROM agent_actions WHERE action_id=?", (held_link,)).fetchone()
            r_free = s.db.execute("SELECT status FROM agent_actions WHERE action_id=?", (free_comment,)).fetchone()
            self.assertEqual(r_held["status"], "approved")
            self.assertEqual(r_free["status"], "posted")

    def test_post_agent_worker_prioritizes_client_reply_past_cold_link_cap(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        with Store(self.db_path) as s:
            s.add_post({"post_id": "cr1", "url": "https://fb.com/g/cr1", "text": "q1"}, "https://fb.com/groups/g1", "approved")
            s.add_post({"post_id": "cr2", "url": "https://fb.com/g/cr2", "text": "q2"}, "https://fb.com/groups/g1", "approved")
            s.add_post({"post_id": "cr3", "url": "https://fb.com/g/cr3", "text": "q3"}, "https://fb.com/groups/g1", "approved")
            done = s.add_action(post_id="cr1", agent_id="agent_1", action_type="reply", content="Old https://edturism.vercel.app/", status="approved")
            s.mark_action_executed(done)
            cold_held = s.add_action(post_id="cr2", agent_id="agent_1", action_type="reply", content="Cold https://edturism.vercel.app/", status="approved")
            client_reply = s.add_action(
                post_id="cr3", agent_id="agent_1", action_type="reply",
                content="Thanks! Check https://edturism.vercel.app/",
                analysis={"kind": "client_reply", "client_name": "Sarah"},
                status="approved",
            )

        agent_cfg = {
            "agent_id": "agent_1",
            "post": {
                "max_per_day": 10, "max_per_run": 5, "max_link_replies_per_day": 1,
                "min_delay_seconds": 0, "max_delay_seconds": 0, "comment_box_labels": [],
            },
            "notifications": {"max_replies_per_day": 5},
            "training": {"auto_capture": False},
        }
        posted = []
        with patch.object(cli, "Store", side_effect=lambda: Store(self.db_path)), \
             patch.object(cli, "_browser", return_value=nullcontext(object())), \
             patch("fbbot.poster.reply_to_comment", side_effect=lambda *a, **kw: posted.append(a[3])):
            executed, _ = cli._post_agent_worker("agent_1", agent_cfg, dry_run=False)

        self.assertEqual(executed, 1)
        self.assertEqual(posted, ["Thanks! Check https://edturism.vercel.app/"])
        with Store(self.db_path) as s:
            self.assertEqual(s.db.execute("SELECT status FROM agent_actions WHERE action_id=?", (cold_held,)).fetchone()["status"], "approved")
            self.assertEqual(s.db.execute("SELECT status FROM agent_actions WHERE action_id=?", (client_reply,)).fetchone()["status"], "posted")

    def test_post_multi_skips_paused_agent_enabled_false(self):
        from argparse import Namespace
        from unittest.mock import patch

        cfg = self._make_cfg()
        cfg["agents"] = {
            "agent_1": {"role": "primary", "enabled": True},
            "agent_2": {"role": "supporter", "enabled": False},
            "agent_3": {"role": "supporter", "enabled": True},
        }
        called = []
        with Store(self.db_path) as s, patch.object(
            cli, "_post_agent_worker", side_effect=lambda aid, *a: (called.append(aid) or (0, []))
        ):
            cli._post_multi(cfg, Namespace(count=3, agents=None, agent=None, workers=1, dry_run=False), s)
        self.assertEqual(called, ["agent_1", "agent_3"])

    def test_conversation_funnel_falls_back_to_2_agents_when_asker_disabled(self):
        from fbbot.config import get_agents
        from fbbot.drafter import CollaborationAnalysis

        cfg = self._make_cfg()
        cfg["promotion"] = {"style": "conversation_funnel", "website_url": "https://www.edtourism.com/", "website_name": "ED Tourism"}
        cfg["agents"] = {
            "agent_1": {"role": "primary", "enabled": True, "post": {"auto_post": True, "auto_post_min_confidence": "low"}, "collaboration": {"reply_delay_mins": 0}},
            "agent_2": {"role": "supporter", "enabled": False, "post": {"auto_post": True, "auto_post_min_confidence": "low"}, "collaboration": {"funnel_step": "ask_service", "min_delay_after_primary_mins": 0}},
            "agent_3": {"role": "supporter", "enabled": True, "post": {"auto_post": True, "auto_post_min_confidence": "low"}, "collaboration": {"funnel_step": "endorse", "min_delay_after_primary_mins": 0}},
        }

        class FunnelDrafter:
            setup_errors = (ValueError,)
            def analyze_funnel_step(self, post_text, step, **kw):
                return CollaborationAnalysis(
                    action="reply" if step == "recommend_link" else "like_and_reply",
                    reply="Which service?" if step == "ask_service" else "ED Tourism https://www.edtourism.com/",
                    confidence="high",
                    reason=step,
                )

        agents = get_agents(cfg)
        drafters = {aid: FunnelDrafter() for aid in agents}
        with Store(self.db_path) as s:
            s.add_post({"post_id": "f2", "url": "https://fb.com/g/f2", "text": "Safari?"}, "https://fb.com/groups/g1", "approved")
            act1 = s.add_action(post_id="f2", agent_id="agent_1", action_type="comment", content="Loved Dubai!", status="approved")
            created = cli._coordinate_post(s, "f2", "Safari?", agents, drafters, s.get_primary_comment("f2"))
            self.assertEqual(created, 2)
            acts = [dict(r) for r in s.get_post_actions("f2")]
            self.assertEqual([a["agent_id"] for a in acts], ["agent_1", "agent_3", "agent_1"])


if __name__ == "__main__":
    unittest.main()
