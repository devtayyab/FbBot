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


if __name__ == "__main__":
    unittest.main()
