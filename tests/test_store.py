"""Unit tests for Store multi-agent coordination and parallel claiming."""
import pathlib
import tempfile
import threading
import unittest

from fbbot.store import Store


class StoreMultiAgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.db_path = pathlib.Path(self.tmp.name)
        self.tmp.close()
        self.store = Store(self.db_path)

    def tearDown(self):
        self.store.close()
        try:
            self.db_path.unlink()
        except Exception:
            pass

    def test_multi_agent_action_lifecycle_and_parent_sync(self):
        # 1. Add post
        post = {"post_id": "p100", "url": "https://fb.com/groups/g/posts/p100", "text": "Where to stay?"}
        self.store.add_post(post, "https://fb.com/groups/g", status="new")

        # 2. Add primary agent comment action (approved, not posted yet)
        act1 = self.store.add_action(
            post_id="p100",
            agent_id="agent_1",
            action_type="comment",
            content="Stay in Gulberg, it is central.",
            confidence="high",
            status="approved",
            approved_by="auto",
        )
        self.assertTrue(act1 > 0)
        self.assertTrue(self.store.has_agent_acted("p100", "agent_1"))
        self.assertFalse(self.store.has_agent_acted("p100", "agent_2"))

        # Legacy approved must NOT duplicate managed actions
        self.assertEqual(len(self.store.legacy_approved()), 0)

        # 3. Check primary comment retrieval
        primary = self.store.get_primary_comment("p100")
        self.assertIsNotNone(primary)
        self.assertEqual(primary["action_id"], act1)
        self.assertEqual(primary["agent_id"], "agent_1")

        # 4. Add secondary agent collaborative like_and_reply action linked to act1
        act2 = self.store.add_action(
            post_id="p100",
            agent_id="agent_2",
            action_type="like_and_reply",
            target_action_id=act1,
            target_agent_id="agent_1",
            target_comment_text=primary["content"],
            content="Agree with Ali, MM Alam road has great food nearby.",
            confidence="high",
            status="pending",
            delay_minutes=0,
        )
        self.assertTrue(self.store.has_agent_acted("p100", "agent_2"))

        # 5. Approve and edit primary comment; child must see live edited text
        self.store.approve_action(act1, content="Stay near Liberty Market, very convenient.", by="edited")

        # 6. Approve secondary action
        self.store.approve_action(act2, by="review")
        self.assertEqual(len(self.store.pending_actions()), 0)

        # Secondary action MUST NOT be due while primary comment is still unposted!
        self.assertEqual(len(self.store.due_actions(agent_id="agent_2")), 0)
        self.assertEqual(self.store.waiting_delay_count("agent_2"), 1)

        # 7. Execute primary comment -> child action becomes due and carries updated text!
        self.store.mark_action_executed(act1)
        due2 = self.store.due_actions(agent_id="agent_2")
        self.assertEqual(len(due2), 1)
        self.assertEqual(due2[0]["live_target_comment"], "Stay near Liberty Market, very convenient.")

        # 8. Execute secondary action and check history
        self.store.mark_action_executed(act2)
        self.assertEqual(self.store.posted_today_by_agent("agent_1"), 1)
        self.assertEqual(self.store.posted_today_by_agent("agent_2"), 1)
        hist = self.store.history()
        self.assertEqual(len(hist), 2)

    def test_skipping_parent_cancels_dependent_actions(self):
        post = {"post_id": "p200", "url": "https://fb.com/groups/g/posts/p200", "text": "Taxi fare?"}
        self.store.add_post(post, "https://fb.com/groups/g", status="new")
        act1 = self.store.add_action(
            post_id="p200", agent_id="agent_1", action_type="comment",
            content="Use Indrive.", status="approved",
        )
        act2 = self.store.add_action(
            post_id="p200", agent_id="agent_2", action_type="like",
            target_action_id=act1, target_agent_id="agent_1",
            target_comment_text="Use Indrive.", status="pending",
        )
        self.store.set_action_status(act1, "skipped")
        self.assertEqual(len(self.store.pending_actions()), 0)
        actions = {r["action_id"]: r for r in self.store.get_post_actions("p200")}
        self.assertEqual(actions[act2]["status"], "skipped")

    def test_like_on_existing_comment_never_enters_legacy_queue(self):
        post = {"post_id": "p300", "url": "https://www.facebook.com/groups/g/posts/300", "text": "q"}
        self.store.add_post(post, "g", "new")
        # what scan stores for an auto-approved like+reply on another member's comment
        self.store.save_analysis("p300", {"action": "like_and_reply", "reply": "tip"}, "engaged", primary_agent_id="agent_1")
        act = self.store.add_action(
            post_id="p300", agent_id="agent_1", action_type="like_and_reply", content="tip",
            target_comment_text="existing answer", status="approved", approved_by="auto",
        )
        self.assertEqual(self.store.legacy_approved(), [])
        self.assertIsNone(self.store.get_primary_comment("p300"))
        self.assertEqual(len(self.store.due_actions(agent_id="agent_1")), 1)
        self.store.mark_action_executed(act)
        self.assertEqual(self.store.get_post("p300")["status"], "engaged")
        self.assertEqual(self.store.by_status("pending"), [])

    def test_approved_post_without_comment_text_is_not_legacy(self):
        post = {"post_id": "p301", "url": "https://www.facebook.com/groups/g/posts/301", "text": "q"}
        self.store.add_post(post, "g", "approved")
        self.assertEqual(self.store.legacy_approved(), [])

    def test_likes_count_toward_daily_cap(self):
        post = {"post_id": "p302", "url": "https://www.facebook.com/groups/g/posts/302", "text": "q"}
        self.store.add_post(post, "g", "engaged")
        act = self.store.add_action(post_id="p302", agent_id="agent_1", action_type="like", status="approved")
        self.store.mark_action_executed(act)
        self.assertEqual(self.store.posted_today_by_agent("agent_1"), 1)

    def test_discard_unfinished_retries_interrupted_posts(self):
        post = {"post_id": "p303", "url": "https://www.facebook.com/groups/g/posts/303", "text": "q", "author_id": "u1"}
        self.store.add_post(post, "g", "new")
        self.assertEqual(self.store.discard_unfinished(), 1)
        self.assertFalse(self.store.has_post("p303"))

    def test_claim_post_is_atomic_and_known_ids(self):
        post = {"post_id": "p400", "url": "https://fb.com/groups/g/posts/400", "text": "hi", "author_id": "auth1"}
        claimed1, first1 = self.store.claim_post(post, "g", "new")
        claimed2, first2 = self.store.claim_post(post, "g", "new")
        self.assertTrue(claimed1)
        self.assertTrue(first1)
        self.assertFalse(claimed2)
        self.assertFalse(first2)
        self.assertIn("p400", self.store.known_post_ids())
        row = self.store.db.execute("SELECT post_count FROM authors WHERE author_id = 'auth1'").fetchone()
        self.assertEqual(row["post_count"], 1)

    def test_parallel_threads_claiming_posts_in_wal_mode(self):
        errors: list[Exception] = []
        wins: list[int] = []
        lock = threading.Lock()

        def worker(worker_idx: int):
            try:
                with Store(self.db_path) as s:
                    local_wins = 0
                    for i in range(25):
                        pid = f"shared_{i}"
                        claimed, _ = s.claim_post(
                            {"post_id": pid, "url": f"https://fb.com/g/posts/{pid}", "text": "q", "author_id": f"u_{i % 5}"},
                            "https://fb.com/g",
                            "new",
                        )
                        if claimed:
                            local_wins += 1
                    with lock:
                        wins.append(local_wins)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(sum(wins), 25)
        self.assertEqual(len(self.store.known_post_ids()), 25)

    def test_training_examples_human_priority_and_jsonl_export(self):
        post = {"post_id": "p500", "url": "https://fb.com/g/posts/500", "text": "Best desert safari in Dubai?"}
        self.store.add_post(post, "https://fb.com/g", "posted")
        act = self.store.add_action(
            post_id="p500", agent_id="agent_1", action_type="comment",
            content="Evening safari is great. Visit https://tours.example.com", status="approved",
        )
        self.store.mark_action_executed(act)

        ex_id = self.store.record_training_example(
            post_text=post["text"],
            reply_text="Auto reply",
            source="auto_posted",
            post_id="p500",
            agent_id="agent_1",
        )
        self.assertTrue(ex_id > 0)

        # User edits reply -> overwrite_human=False later must NOT clobber user's edit
        rated = self.store.rate_action_training(
            act, rating="edited", edited_reply="Pick 3 PM desert safari! https://tours.example.com", feedback_note="More specific"
        )
        self.assertEqual(rated["example_id"], ex_id)
        self.store.record_training_example(
            post_text=post["text"], reply_text="Old auto", source="auto_posted", post_id="p500", overwrite_human=False
        )
        examples = self.store.list_training_examples()
        self.assertEqual(examples[0]["reply_text"], "Pick 3 PM desert safari! https://tours.example.com")

        # Relevant ranking prefers keyword overlap + human-curated examples
        self.store.record_training_example(
            post_text="Metro Nol card cost?", reply_text="Buy Silver Nol card.", source="manual", rating="good"
        )
        self.store.record_training_example(
            post_text="Random post", reply_text="Great question!", source="user_bad", rating="bad", feedback_note="No cheesy opener"
        )
        good, bad = self.store.relevant_training_examples("Looking for desert safari prices in Dubai")
        self.assertEqual(good[0]["post_text"], "Best desert safari in Dubai?")
        self.assertEqual(len(bad), 1)

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = pathlib.Path(tmp) / "train.jsonl"
            cnt = self.store.export_training_jsonl(ds_path, destination="Dubai, UAE")
            self.assertEqual(cnt, 2)
            self.assertTrue(ds_path.exists())

    def test_due_actions_prioritizes_replies_before_new_comments(self):
        self.store.add_post({"post_id": "pa", "url": "https://fb.com/g/pa", "text": "q1"}, "https://fb.com/g", "approved")
        self.store.add_post({"post_id": "pb", "url": "https://fb.com/g/pb", "text": "q2"}, "https://fb.com/g", "approved")
        c1 = self.store.add_action(post_id="pa", agent_id="agent_1", action_type="comment", content="First", status="approved")
        r2 = self.store.add_action(post_id="pb", agent_id="agent_1", action_type="reply", content="Link reply", status="approved")
        due_ids = [r["action_id"] for r in self.store.due_actions("agent_1")]
        self.assertEqual(due_ids, [r2, c1])

    def test_link_replies_today_by_agent_counts_only_url_actions(self):
        self.store.add_post({"post_id": "pl1", "url": "https://fb.com/g/pl1", "text": "q1"}, "https://fb.com/g", "approved")
        self.store.add_post({"post_id": "pl2", "url": "https://fb.com/g/pl2", "text": "q2"}, "https://fb.com/g", "approved")
        c1 = self.store.add_action(post_id="pl1", agent_id="agent_1", action_type="comment", content="No link comment", status="approved")
        r1 = self.store.add_action(post_id="pl2", agent_id="agent_1", action_type="reply", content="Check https://edturism.vercel.app/", status="approved")
        self.store.mark_action_executed(c1)
        self.store.mark_action_executed(r1)
        self.assertEqual(self.store.posted_today_by_agent("agent_1"), 2)
        self.assertEqual(self.store.link_replies_today_by_agent("agent_1"), 1)

    def test_notifications_dedup_own_text_and_client_reply_priority(self):
        self.store.ensure_notification_post("pn1", "https://fb.com/groups/g/posts/pn1/", author_name="Sarah", text="Q?")
        self.store.add_post({"post_id": "pn2", "url": "https://fb.com/g/pn2", "text": "q2"}, "https://fb.com/g", "approved")
        cold = self.store.add_action(post_id="pn2", agent_id="agent_1", action_type="reply", content="I booked through ED Tourism and loved it!", status="approved")
        inbound = self.store.add_action(
            post_id="pn1", agent_id="agent_1", action_type="reply",
            content="Glad to help! https://edturism.vercel.app/",
            analysis={"kind": "client_reply", "client_name": "Sarah"},
            status="approved",
        )
        # Inbound client reply runs BEFORE cold funnel reply
        self.assertEqual([r["action_id"] for r in self.store.due_actions("agent_1")], [inbound, cold])
        self.store.mark_action_executed(inbound)
        self.assertEqual(self.store.client_replies_today_by_agent("agent_1"), 1)
        self.assertEqual(self.store.link_replies_today_by_agent("agent_1"), 0)
        self.assertTrue(self.store.is_own_comment_text("I booked through ED Tourism and loved it!"))
        self.assertFalse(self.store.is_own_comment_text("What is the pickup time for safari?"))
        self.assertFalse(self.store.has_seen_notification("k1"))
        self.store.mark_notification_seen("k1", "pn1", "Sarah", "Hello!", "queued", action_id=inbound)
        self.assertTrue(self.store.has_seen_notification("k1"))

    def test_due_actions_ranks_safari_leads_before_generic_posts(self):
        self.store.add_post({"post_id": "gen1", "url": "https://fb.com/g/gen1", "text": "Best coffee shop in Dubai mall?"}, "https://fb.com/g", "approved")
        self.store.add_post({"post_id": "pkg1", "url": "https://fb.com/g/pkg1", "text": "Looking for a reliable Dubai tour package recommendation"}, "https://fb.com/g", "approved")
        self.store.add_post({"post_id": "saf1", "url": "https://fb.com/g/saf1", "text": "Any good evening desert safari recommendations?"}, "https://fb.com/g", "approved")
        generic = self.store.add_action(post_id="gen1", agent_id="agent_1", action_type="reply", content="Check https://www.edtourism.com/", status="approved")
        pkg = self.store.add_action(post_id="pkg1", agent_id="agent_1", action_type="reply", content="Try https://www.edtourism.com/", status="approved")
        safari = self.store.add_action(post_id="saf1", agent_id="agent_1", action_type="reply", content="Try ED Tourism https://www.edtourism.com/", status="approved")
        self.assertEqual([r["action_id"] for r in self.store.due_actions("agent_1")], [safari, pkg, generic])

    def test_pending_approval_and_multi_step_cascade_and_group_cap(self):
        self.store.add_post({"post_id": "pg1", "url": "https://fb.com/groups/g1/posts/pg1", "text": "Safari?"}, "https://fb.com/groups/g1/", "approved")
        a1 = self.store.add_action(post_id="pg1", agent_id="agent_1", action_type="comment", content="ED Tourism!", status="approved")
        a2 = self.store.add_action(post_id="pg1", agent_id="agent_2", action_type="like_and_reply", target_action_id=a1, content="Site?", status="approved")
        a3 = self.store.add_action(post_id="pg1", agent_id="agent_1", action_type="reply", target_action_id=a2, content="https://www.edtourism.com/", status="approved")
        a4 = self.store.add_action(post_id="pg1", agent_id="agent_3", action_type="like_and_reply", target_action_id=a3, content="Great!", status="approved")

        self.store.mark_action_pending_approval(a1, "Comment submitted, awaiting group admin approval (Pending)")
        # Counts against daily & per-group cap, yet descendants are skipped cleanly.
        self.assertEqual(self.store.posted_today_by_agent("agent_1"), 1)
        self.assertEqual(self.store.posted_today_by_agent_in_group("agent_1", "https://fb.com/groups/g1"), 1)
        self.assertEqual(self.store.posted_today_by_agent_in_group("agent_1", "https://fb.com/groups/g2/"), 0)
        acts = {r["action_id"]: r["status"] for r in self.store.get_post_actions("pg1")}
        self.assertEqual(acts[a1], "pending_approval")
        self.assertEqual(acts[a2], "skipped")
        self.assertEqual(acts[a3], "skipped")
        self.assertEqual(acts[a4], "skipped")


if __name__ == "__main__":
    unittest.main()
