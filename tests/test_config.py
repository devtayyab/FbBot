"""Unit tests for config loading, 100+ group sharding, groups_file, and proxy parsing."""
import pathlib
import tempfile
import unittest

from fbbot.config import (
    DEFAULTS,
    _load_groups_source,
    _merge,
    expand_agents_to_count,
    get_agents,
    parse_proxy,
)


class ConfigScalingTest(unittest.TestCase):
    def test_parse_proxy_variants(self):
        self.assertIsNone(parse_proxy(""))
        self.assertIsNone(parse_proxy(None))
        self.assertEqual(
            parse_proxy("http://alice:s3cr3t@10.0.0.1:8080"),
            {"server": "http://10.0.0.1:8080", "username": "alice", "password": "s3cr3t"},
        )
        self.assertEqual(
            parse_proxy("10.0.0.2:3128"),
            {"server": "http://10.0.0.2:3128"},
        )
        self.assertEqual(
            parse_proxy({"server": "socks5://127.0.0.1:1080", "username": "u", "password": "p"}),
            {"server": "socks5://127.0.0.1:1080", "username": "u", "password": "p"},
        )

    def test_groups_file_loading_deduplicates_and_strips_comments(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as fh:
            fh.write("# Dubai groups\n")
            fh.write("https://www.facebook.com/groups/1/ # first\n\n")
            fh.write("https://www.facebook.com/groups/2/\n")
            fh.write("https://www.facebook.com/groups/1/\n")
            path = pathlib.Path(fh.name)
        try:
            urls = _load_groups_source(["https://www.facebook.com/groups/0/"], path)
            self.assertEqual(
                urls,
                [
                    "https://www.facebook.com/groups/0/",
                    "https://www.facebook.com/groups/1/",
                    "https://www.facebook.com/groups/2/",
                ],
            )
        finally:
            path.unlink(missing_ok=True)

    def test_shards_105_groups_evenly_across_5_agents(self):
        groups = [f"https://www.facebook.com/groups/{i}/" for i in range(105)]
        cfg = _merge(DEFAULTS, {
            "groups": groups,
            "destination": "Dubai, UAE",
            "agents": {f"agent_{i}": {"name": f"Agent {i}"} for i in range(1, 6)},
        })
        agents = get_agents(cfg)
        self.assertEqual(len(agents), 5)
        assigned = []
        for aid, acfg in agents.items():
            self.assertEqual(len(acfg["groups"]), 21, f"{aid} should receive 21 groups")
            assigned.extend(acfg["groups"])
        # Zero overlap and 100% coverage
        self.assertEqual(len(set(assigned)), 105)
        self.assertEqual(set(assigned), set(groups))

    def test_explicit_agent_groups_override_global_sharding(self):
        cfg = _merge(DEFAULTS, {
            "groups": ["https://fb.com/g/1", "https://fb.com/g/2", "https://fb.com/g/3"],
            "destination": "Dubai, UAE",
            "agents": {
                "agent_1": {"groups": ["https://fb.com/g/custom"], "proxy": "http://u:p@1.2.3.4:8000"},
                "agent_2": {"name": "Agent 2"},
            },
        })
        agents = get_agents(cfg)
        self.assertEqual(agents["agent_1"]["groups"], ["https://fb.com/g/custom"])
        self.assertEqual(agents["agent_1"]["proxy"]["server"], "http://1.2.3.4:8000")
        self.assertEqual(agents["agent_2"]["groups"], ["https://fb.com/g/1", "https://fb.com/g/2", "https://fb.com/g/3"])

    def test_shard_groups_false_gives_all_groups(self):
        groups = ["https://fb.com/g/1", "https://fb.com/g/2"]
        cfg = _merge(DEFAULTS, {
            "groups": groups,
            "destination": "Dubai, UAE",
            "scan": {"shard_groups": False},
            "agents": {"agent_1": {}, "agent_2": {}},
        })
        agents = get_agents(cfg)
        self.assertEqual(agents["agent_1"]["groups"], groups)
        self.assertEqual(agents["agent_2"]["groups"], groups)

    def test_expand_agents_to_count_grows_and_slices_cleanly(self):
        cfg = _merge(DEFAULTS, {
            "groups": ["https://fb.com/g/1", "https://fb.com/g/2", "https://fb.com/g/3", "https://fb.com/g/4"],
            "destination": "Dubai, UAE",
            "agents": {
                "agent_1": {"name": "Ali"},
                "agent_2": {"name": "Hamza"},
            },
        })
        expanded = expand_agents_to_count(cfg, 3)
        self.assertEqual(list(expanded["agents"].keys()), ["agent_1", "agent_2", "agent_3"])
        self.assertEqual(expanded["agents"]["agent_1"]["name"], "Ali")
        self.assertEqual(len(get_agents(expanded)), 3)

        sliced = expand_agents_to_count(cfg, 1)
        self.assertEqual(list(sliced["agents"].keys()), ["agent_1"])

    def test_get_agents_active_ids_shards_only_across_selected_agents(self):
        groups = [f"https://fb.com/g/{i}" for i in range(4)]
        cfg = _merge(DEFAULTS, {
            "groups": groups,
            "destination": "Dubai, UAE",
            "agents": {"agent_1": {}, "agent_2": {}, "agent_3": {}},
        })
        active = get_agents(cfg, active_ids=["agent_1", "agent_3"])
        self.assertEqual(list(active.keys()), ["agent_1", "agent_3"])
        self.assertEqual(len(active["agent_1"]["groups"]), 2)
        self.assertEqual(len(active["agent_3"]["groups"]), 2)
        combined = active["agent_1"]["groups"] + active["agent_3"]["groups"]
        self.assertEqual(set(combined), set(groups))


if __name__ == "__main__":
    unittest.main()
