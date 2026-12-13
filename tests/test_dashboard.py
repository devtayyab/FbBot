"""Integration tests for the web Dashboard HTTP API and HTML serving."""
import json
import pathlib
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

from fbbot.dashboard import RunnerManager, create_dashboard_server
from fbbot.store import Store


class DashboardServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp_dir.name)
        self.db_path = root / "bot.db"
        self.cfg_path = root / "config.yaml"
        self.cfg_path.write_text(
            yaml.safe_dump({
                "groups": ["https://www.facebook.com/groups/111/"],
                "destination": "Dubai, UAE",
                "post": {"auto_post": True, "auto_post_min_confidence": "low"},
                "agents": {"agent_1": {"name": "Ali", "post": {"auto_post": True}}},
            }, sort_keys=False),
            encoding="utf-8",
        )
        with Store(self.db_path) as s:
            s.add_post(
                {"post_id": "p1", "url": "https://fb.com/groups/111/posts/p1", "text": "Best desert safari in Dubai?", "author_name": "Sara"},
                "https://www.facebook.com/groups/111/",
                "posted",
            )
            self.act_id = s.add_action(
                post_id="p1",
                agent_id="agent_1",
                action_type="comment",
                content="Go around 4 PM for sunset.",
                confidence="high",
                status="approved",
                approved_by="auto",
            )
            s.mark_action_executed(self.act_id)

        self.runner = RunnerManager(root)
        self.server = create_dashboard_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            config_path=self.cfg_path,
            runner=self.runner,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.runner.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp_dir.cleanup()

    def _get(self, path: str):
        with urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path: str, body: dict):
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_html_and_overview_and_actions(self):
        code, html = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("FB Tourism Agent Dashboard", html)

        code, raw = self._get("/api/overview?count=1")
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertEqual(data["summary"]["total_commented_all_time"], 1)
        self.assertEqual(len(data["groups"]), 1)

        _, act_raw = self._get("/api/actions?status=all")
        acts = json.loads(act_raw)["actions"]
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0]["content"], "Go around 4 PM for sunset.")

    def test_add_and_remove_groups_and_save_website_settings(self):
        _, res = self._post("/api/groups/add", {
            "urls": "https://facebook.com/groups/222/?ref=share\nhttps://www.facebook.com/groups/111/\nhttps://notfacebook.com/bad"
        })
        self.assertEqual(res["added"], ["https://www.facebook.com/groups/222/"])
        self.assertEqual(len(res["skipped"]), 1)
        self.assertEqual(len(res["invalid"]), 1)

        _, rem = self._post("/api/groups/remove", {"url": "https://www.facebook.com/groups/222/"})
        self.assertTrue(rem["removed"])
        self.assertEqual(rem["groups"], ["https://www.facebook.com/groups/111/"])

        _, set_res = self._post("/api/settings", {
            "promotion": {
                "website_url": "https://dubaitours.example.com",
                "website_name": "Dubai Tours",
                "include_link": "always",
                "tourism_mode": True,
            },
            "post": {
                "auto_post": True,
                "auto_post_min_confidence": "low",
                "max_per_run": 12,
                "max_per_day": 30,
                "min_delay_seconds": 45,
                "max_delay_seconds": 120,
            },
        })
        self.assertEqual(set_res["config"]["promotion"]["website_url"], "https://dubaitours.example.com")
        saved_yaml = yaml.safe_load(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_yaml["post"]["max_per_day"], 30)
        self.assertTrue(saved_yaml["agents"]["agent_1"]["post"]["auto_post"])

    def test_training_feedback_and_jsonl_export(self):
        _, rate_res = self._post("/api/actions/rate", {
            "action_id": self.act_id,
            "rating": "edited",
            "edited_reply": "Book desert safari around 4 PM! Tours: https://dubaitours.example.com",
            "feedback_note": "Include tour link",
        })
        self.assertEqual(rate_res["rating"], "edited")

        _, manual_res = self._post("/api/training/add", {
            "post_text": "Need hotel near metro?",
            "reply_text": "Stay in Downtown or Marina near Red Line.",
            "rating": "good",
            "feedback_note": "Helpful area advice",
        })
        self.assertTrue(manual_res["example_id"] > 0)

        _, tr_raw = self._get("/api/training")
        tr = json.loads(tr_raw)
        self.assertEqual(tr["exported_count"], 2)

        _, jsonl_raw = self._get("/api/training/export.jsonl")
        lines = [json.loads(ln) for ln in jsonl_raw.strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["messages"][-1]["role"], "assistant")

        _, bad_res = self._post("/api/training/update", {"example_id": manual_res["example_id"], "rating": "bad"})
        self.assertTrue(bad_res["updated"])
        _, jsonl_after = self._get("/api/training/export.jsonl")
        self.assertEqual(len(jsonl_after.strip().splitlines()), 1)

        with self.assertRaises(HTTPError):
            self._post("/api/groups/add", {"urls": 123})


if __name__ == "__main__":
    unittest.main()
