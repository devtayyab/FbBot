"""Unit tests for the interactive and CLI multi-agent launcher (run_agents.py)."""
import unittest
from unittest.mock import patch

import run_agents
from fbbot.config import DEFAULTS, _merge


class LauncherTest(unittest.TestCase):
    def _make_cfg(self):
        return _merge(DEFAULTS, {
            "groups": [
                "https://fb.com/groups/g1",
                "https://fb.com/groups/g2",
                "https://fb.com/groups/g3",
                "https://fb.com/groups/g4",
            ],
            "destination": "Dubai, UAE",
            "scan": {"max_parallel_agents": 2},
            "agents": {
                "agent_1": {"name": "Ali"},
            },
        })

    def test_interactive_count_2_runs_two_agents(self):
        cfg = self._make_cfg()
        prompts = iter(["2", "n", "1", "2"])
        captured = {}

        def fake_cmd_run(expanded_cfg, args):
            captured["cfg"] = expanded_cfg
            captured["args"] = args

        with (
            patch.object(run_agents, "ensure_config_exists"),
            patch.object(run_agents, "load_config", return_value=cfg),
            patch.object(run_agents, "has_saved_login", return_value=True),
            patch.object(run_agents.cli, "cmd_run", side_effect=fake_cmd_run),
            patch("builtins.input", side_effect=lambda _="": next(prompts)),
        ):
            run_agents.run_interactive([])

        self.assertEqual(list(captured["cfg"]["agents"].keys()), ["agent_1", "agent_2"])
        self.assertEqual(captured["args"].count, 2)
        self.assertEqual(captured["args"].agents, "agent_1,agent_2")
        self.assertEqual(captured["args"].workers, 2)
        self.assertFalse(captured["args"].dry_run)

    def test_interactive_prompts_login_for_missing_agent(self):
        cfg = self._make_cfg()
        prompts = iter(["2", "n", "y", "2", "1"])
        logged_in: list[str] = []
        scanned = {}

        def fake_login(_cfg, args):
            logged_in.append(args.agent)

        def fake_scan(_cfg, args):
            scanned["args"] = args

        with (
            patch.object(run_agents, "ensure_config_exists"),
            patch.object(run_agents, "load_config", return_value=cfg),
            patch.object(run_agents, "has_saved_login", side_effect=lambda aid: aid == "agent_1"),
            patch.object(run_agents.cli, "cmd_login", side_effect=fake_login),
            patch.object(run_agents.cli, "cmd_scan", side_effect=fake_scan),
            patch("builtins.input", side_effect=lambda _="": next(prompts)),
        ):
            run_agents.run_interactive([])

        self.assertEqual(logged_in, ["agent_2"])
        self.assertEqual(scanned["args"].count, 2)
        self.assertEqual(scanned["args"].agents, "agent_1,agent_2")
        self.assertEqual(scanned["args"].workers, 1)

    def test_non_interactive_flags_dispatch_scan(self):
        cfg = self._make_cfg()
        scanned = {}

        def fake_scan(expanded_cfg, args):
            scanned["cfg"] = expanded_cfg
            scanned["args"] = args

        with (
            patch.object(run_agents, "ensure_config_exists"),
            patch.object(run_agents, "load_config", return_value=cfg),
            patch.object(run_agents, "has_saved_login", return_value=True),
            patch.object(run_agents.cli, "cmd_scan", side_effect=fake_scan),
        ):
            run_agents.run_interactive(
                ["--count", "2", "--mode", "scan", "--workers", "2", "--skip-login-check"]
            )

        self.assertEqual(list(scanned["cfg"]["agents"].keys()), ["agent_1", "agent_2"])
        self.assertEqual(scanned["args"].count, 2)
        self.assertEqual(scanned["args"].agents, "agent_1,agent_2")
        self.assertEqual(scanned["args"].workers, 2)


if __name__ == "__main__":
    unittest.main()
