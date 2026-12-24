"""Command line: login, scan, review, post, run, loop, status, history, try.

Supports single-account mode and parallel multi-agent swarm mode across 100+ groups.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import pathlib
import random
import subprocess
import sys
import threading
import time
import webbrowser

from .browser import NotLoggedIn, open_browser
from .config import (
    HISTORY_CSV,
    ROOT,
    TRAINING_DATASET_PATH,
    expand_agents_to_count,
    get_agent_config,
    get_agents,
    load_config,
)
from .store import Store

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
_PRINT_LOCK = threading.Lock()


def _log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def _browser(agent_cfg: dict, agent_id: str = "default", headless: bool | None = None):
    return open_browser(
        agent_id=agent_id,
        headless=agent_cfg["scan"]["headless"] if headless is None else headless,
        channel=agent_cfg.get("browser_channel", "chrome"),
        proxy=agent_cfg.get("proxy"),
    )


def _notify(message: str) -> None:
    """Show a macOS notification; ignore errors on other systems."""
    try:
        subprocess.run(
            ["osascript", "-e", f'display notification "{message}" with title "FB Bot"'],
            check=False, capture_output=True, timeout=5,
        )
    except Exception:
        pass


def _resolve_agents(cfg: dict, args) -> tuple[dict[str, dict], list[str]]:
    """Resolve active agent configs and IDs from --agent, --agents, or --count."""
    count = getattr(args, "count", None)
    forced_agent = getattr(args, "agent", None)
    agents_csv = getattr(args, "agents", None)

    working_cfg = expand_agents_to_count(cfg, int(count)) if count else cfg
    all_agents = get_agents(working_cfg)
    available_ids = list(all_agents.keys())

    if forced_agent:
        if forced_agent not in all_agents:
            raise SystemExit(f"Unknown agent '{forced_agent}'. Configured agents: {', '.join(available_ids)}")
        return all_agents, [forced_agent]

    if agents_csv:
        chosen = [a.strip() for a in str(agents_csv).split(",") if a.strip()]
        unknown = [a for a in chosen if a not in all_agents]
        if unknown:
            raise SystemExit(f"Unknown agent(s) {unknown}. Configured agents: {', '.join(available_ids)}")
        if not chosen:
            raise SystemExit("Provide at least one agent ID with --agents.")
        return get_agents(working_cfg, active_ids=chosen), chosen

    return all_agents, available_ids


def _find_chained_action(store: Store, post_id: str, agent_id: str, target_action_id: int | None):
    if target_action_id is None:
        return None
    return store.db.execute(
        """SELECT * FROM agent_actions
           WHERE post_id = ? AND agent_id = ? AND target_action_id = ?
           ORDER BY action_id LIMIT 1""",
        (post_id, agent_id, target_action_id),
    ).fetchone()


def _auto_status(agent_cfg: dict, confidence: str) -> tuple[str, str | None]:
    auto = bool(agent_cfg["post"]["auto_post"])
    min_rank = CONFIDENCE_RANK[agent_cfg["post"]["auto_post_min_confidence"]]
    approved = auto and CONFIDENCE_RANK[confidence] >= min_rank
    return ("approved", "auto") if approved else ("pending", None)


def _plan_funnel_chain(
    store: Store,
    post_id: str,
    post_text: str,
    agents: dict[str, dict],
    drafters: dict,
    primary_info: dict,
) -> int:
    """Plan the 4-step thread: primary (no link) -> asker (like+ask) -> primary (reply+link) -> endorser (like+praise)."""
    primary_id = primary_info.get("agent_id", "default")
    act1_id = primary_info.get("action_id")
    primary_comment = primary_info.get("content") or ""
    if not act1_id or not primary_comment or primary_id not in agents:
        return 0

    asker_id = None
    endorser_id = None
    for aid, acfg in agents.items():
        if aid == primary_id or not acfg.get("enabled", True):
            continue
        step = str((acfg.get("collaboration") or {}).get("funnel_step") or "").strip().lower()
        if step == "ask_service" and asker_id is None:
            asker_id = aid
        elif step == "endorse" and endorser_id is None:
            endorser_id = aid
    if not asker_id and endorser_id:
        asker_id, endorser_id = endorser_id, None
    if not asker_id:
        return 0

    created = 0
    # Step 2: asker likes & asks which service primary suggests (no link)
    act2_row = _find_chained_action(store, post_id, asker_id, act1_id)
    if act2_row is None:
        asker_cfg = agents[asker_id]
        collab = drafters[asker_id].analyze_funnel_step(
            post_text=post_text, step="ask_service", primary_comment=primary_comment
        )
        if not collab or collab.action == "skip" or not collab.reply:
            return created
        delay2 = int((asker_cfg.get("collaboration") or {}).get("min_delay_after_primary_mins", 15))
        status2, by2 = _auto_status(asker_cfg, collab.confidence)
        act2_id = store.add_action(
            post_id=post_id,
            agent_id=asker_id,
            action_type="like_and_reply",
            content=collab.reply,
            target_action_id=act1_id,
            target_agent_id=primary_id,
            target_comment_text=primary_comment,
            confidence=collab.confidence,
            analysis=collab.model_dump(),
            status=status2,
            approved_by=by2,
            delay_minutes=delay2,
        )
        created += 1
        _log(f"  -> [{asker_id}] Step 2 LIKE+ASK (delay {delay2}m): '{collab.reply}'")
        act2_content = collab.reply
    else:
        act2_id = act2_row["action_id"]
        act2_content = act2_row["content"] or ""
        if act2_row["status"] in ("skipped", "failed"):
            return created

    # Step 3: primary replies to asker recommending brand + website link
    act3_row = _find_chained_action(store, post_id, primary_id, act2_id)
    if act3_row is None:
        prim_cfg = agents[primary_id]
        collab3 = drafters[primary_id].analyze_funnel_step(
            post_text=post_text,
            step="recommend_link",
            primary_comment=primary_comment,
            question_reply=act2_content,
        )
        if not collab3 or collab3.action == "skip" or not collab3.reply:
            return created
        delay3 = int((prim_cfg.get("collaboration") or {}).get("reply_delay_mins", 8))
        status3, by3 = _auto_status(prim_cfg, collab3.confidence)
        act3_id = store.add_action(
            post_id=post_id,
            agent_id=primary_id,
            action_type="reply",
            content=collab3.reply,
            target_action_id=act2_id,
            target_agent_id=asker_id,
            target_comment_text=act2_content,
            confidence=collab3.confidence,
            analysis=collab3.model_dump(),
            status=status3,
            approved_by=by3,
            delay_minutes=delay3,
        )
        created += 1
        _log(f"  -> [{primary_id}] Step 3 REPLY+LINK (delay {delay3}m): '{collab3.reply}'")
        act3_content = collab3.reply
    else:
        act3_id = act3_row["action_id"]
        act3_content = act3_row["content"] or ""
        if act3_row["status"] in ("skipped", "failed"):
            return created

    # Step 4: endorser likes & replies praising services (no link)
    if endorser_id and _find_chained_action(store, post_id, endorser_id, act3_id) is None:
        end_cfg = agents[endorser_id]
        collab4 = drafters[endorser_id].analyze_funnel_step(
            post_text=post_text,
            step="endorse",
            primary_comment=primary_comment,
            question_reply=act2_content,
            recommendation_reply=act3_content,
        )
        if collab4 and collab4.action != "skip" and collab4.reply:
            delay4 = int((end_cfg.get("collaboration") or {}).get("min_delay_after_primary_mins", 15))
            status4, by4 = _auto_status(end_cfg, collab4.confidence)
            store.add_action(
                post_id=post_id,
                agent_id=endorser_id,
                action_type="like_and_reply",
                content=collab4.reply,
                target_action_id=act3_id,
                target_agent_id=primary_id,
                target_comment_text=act3_content,
                confidence=collab4.confidence,
                analysis=collab4.model_dump(),
                status=status4,
                approved_by=by4,
                delay_minutes=delay4,
            )
            created += 1
            _log(f"  -> [{endorser_id}] Step 4 LIKE+ENDORSE (delay {delay4}m): '{collab4.reply}'")

    return created


def _coordinate_post(
    store: Store,
    post_id: str,
    post_text: str,
    agents: dict[str, dict],
    drafters: dict,
    primary_info: dict,
) -> int:
    """Let the other agents check a teammate's approved/posted comment.

    In `conversation_funnel` mode, chains: primary (no link) -> asker (like+ask) ->
    primary (reply+link) -> endorser (like+praise, no link).
    """
    primary_content = primary_info["content"]
    primary_owner = primary_info.get("agent_id", "default")
    primary_cfg = agents.get(primary_owner, {})
    if (primary_cfg.get("promotion") or {}).get("style") == "conversation_funnel":
        return _plan_funnel_chain(store, post_id, post_text, agents, drafters, primary_info)

    primary_action_id = primary_info.get("action_id")
    primary_name = agents.get(primary_owner, {}).get("name", primary_owner)
    created_count = 0

    for sec_id, sec_drafter in drafters.items():
        if sec_id == primary_owner or store.has_agent_acted(post_id, sec_id):
            continue

        sec_cfg = agents[sec_id]
        collab_cfg = sec_cfg.get("collaboration", {})
        peer_mode = str(
            collab_cfg.get("peer_mode") or ("support" if sec_cfg.get("role") == "supporter" else "accuracy")
        ).strip().lower()
        existing_replies = store.get_existing_replies(post_id)

        try:
            collab = sec_drafter.analyze_collaboration(
                post_text=post_text,
                primary_comment=primary_content,
                primary_agent_name=primary_name,
                existing_replies=existing_replies,
                peer=True,
                peer_mode=peer_mode,
            )
        except Exception as exc:
            if isinstance(exc, sec_drafter.setup_errors):
                raise SystemExit(f"AI model setup problem for {sec_id} (check API key/model): {exc}")
            _log(f"  collaboration check failed for {sec_id}: {exc!r}")
            continue

        if not collab or collab.action == "skip":
            store.add_action(
                post_id=post_id,
                agent_id=sec_id,
                action_type="skip",
                target_action_id=primary_action_id,
                status="skipped",
                analysis=collab.model_dump() if collab else None,
            )
            continue

        action = collab.action
        if peer_mode == "support":
            if action == "like_and_reply" and not collab_cfg.get("allow_like_and_reply", True):
                action = "reply" if collab_cfg.get("allow_reply", True) else ("like" if collab_cfg.get("allow_like", True) else "skip")
            if action not in ("like_and_reply", "reply", "like"):
                action = "skip"
        else:
            # Respect the agent's feature flags. Between accuracy-mode teammates only 'comment' and 'reply' exist.
            if action == "comment" and not collab_cfg.get("allow_better_comment", True):
                action = "reply"
            if action == "reply" and not collab_cfg.get("allow_reply", True):
                action = "skip"
            if action not in ("comment", "reply"):
                action = "skip"

        if action == "skip":
            store.add_action(
                post_id=post_id,
                agent_id=sec_id,
                action_type="skip",
                target_action_id=primary_action_id,
                status="skipped",
                analysis=collab.model_dump(),
            )
            continue

        delay_mins = int(collab_cfg.get("min_delay_after_primary_mins", 15))
        base_time = dt.datetime.now()
        if primary_info.get("executed_at"):
            try:
                base_time = dt.datetime.fromisoformat(primary_info["executed_at"])
            except ValueError:
                pass
        sched_time = (base_time + dt.timedelta(minutes=delay_mins)).isoformat(timespec="seconds")

        sec_auto = sec_cfg["post"]["auto_post"]
        sec_min_rank = CONFIDENCE_RANK[sec_cfg["post"]["auto_post_min_confidence"]]
        sec_auto_approved = sec_auto and CONFIDENCE_RANK[collab.confidence] >= sec_min_rank
        sec_status = "approved" if sec_auto_approved else "pending"
        sec_by = "auto" if sec_auto_approved else None

        content = collab.reply if action in ("comment", "reply", "like_and_reply") else ""
        store.add_action(
            post_id=post_id,
            agent_id=sec_id,
            action_type=action,
            content=content,
            target_action_id=primary_action_id,
            target_agent_id=primary_owner,
            target_comment_text="" if action == "comment" else primary_content,
            confidence=collab.confidence,
            analysis=collab.model_dump(),
            status=sec_status,
            approved_by=sec_by,
            delay_minutes=delay_mins,
            scheduled_after=sched_time,
        )
        created_count += 1
        labels = {
            "comment": f"MORE ACCURATE COMMENT: '{content}'",
            "reply": f"REPLY: '{content}'",
            "like_and_reply": f"LIKE + REPLY: '{content}'",
            "like": "LIKE",
        }
        _log(f"  -> [{sec_id}] Planned {labels.get(action, action)} on [{primary_name}] (delay {delay_mins}m)")

    return created_count


# ---- login ----------------------------------------------------------------

def cmd_login(cfg: dict, args) -> None:
    agents = get_agents(cfg)
    forced = getattr(args, "agent", None)

    if forced:
        if forced not in agents:
            print(f"Note: '{forced}' is not in config.yaml agents ({', '.join(agents.keys())}), logging in anyway.")
        targets = [forced]
    elif len(agents) > 1:
        print("Configured agents:", ", ".join(agents.keys()))
        choice = input("Which agent to log in? (enter agent id or 'all') [all]: ").strip() or "all"
        if choice.lower() == "all":
            targets = list(agents.keys())
        elif choice in agents:
            targets = [choice]
        else:
            raise SystemExit(f"Unknown agent '{choice}'. Choose from: {', '.join(agents.keys())}")
    else:
        targets = list(agents.keys())

    for agent_id in targets:
        agent_cfg = agents.get(agent_id) or get_agent_config(cfg, agent_id)
        print(f"Logging in Facebook for agent '{agent_id}' ({agent_cfg.get('name', agent_id)})...")
        with _browser(agent_cfg, agent_id=agent_id, headless=False) as ctx:
            page = ctx.new_page()
            try:
                page.goto("https://www.facebook.com/", wait_until="domcontentloaded", timeout=60_000)
            except Exception as exc:
                print(f"Note: Facebook is still loading ({exc.__class__.__name__}); finish loading/login in the browser window.")
            input(f"Log in to Facebook for agent '{agent_id}' in the browser window (incl. 2FA), then press Enter... ")
        print(f"Saved. Profile for agent '{agent_id}' is ready.")


# ---- scan -----------------------------------------------------------------

def _process_new_post(
    store: Store,
    drafter,
    agent_id: str,
    agent_cfg: dict,
    group_url: str,
    post: dict,
    max_age: dt.timedelta,
    baseline: bool,
) -> dict[str, int]:
    """Claim and evaluate a single scraped post for one agent. Returns stat deltas."""
    stats = {"new": 0, "drafted": 0, "auto_approved": 0, "errors": 0}
    post_id = post["post_id"]
    created = post.get("created_at")

    if created and dt.datetime.now() - dt.datetime.fromtimestamp(created) > max_age:
        claimed, _ = store.claim_post(post, group_url, "ignored", "older than max_post_age_hours", baseline=baseline)
        if claimed:
            stats["new"] = 1
        return stats

    if not post.get("text"):
        claimed, _ = store.claim_post(post, group_url, "ignored", "no text (photo or link only)", baseline=baseline)
        if claimed:
            stats["new"] = 1
        return stats

    claimed, first_time = store.claim_post(post, group_url, "new", baseline=baseline)
    if not claimed:
        return stats
    stats["new"] = 1

    ext_comments = post.get("comments") or []
    auto = agent_cfg["post"]["auto_post"]
    min_rank = CONFIDENCE_RANK[agent_cfg["post"]["auto_post_min_confidence"]]
    tag = " [first-time poster]" if first_time else ""

    if ext_comments:
        top_level = [c for c in ext_comments if not c.get("is_reply")] or ext_comments
        first_ext = top_level[0]
        try:
            collab = drafter.analyze_collaboration(
                post_text=post["text"],
                primary_comment=first_ext["text"],
                primary_agent_name=first_ext.get("author") or "a group member",
                existing_replies=[c["text"] for c in ext_comments if c is not first_ext],
            )
        except Exception as exc:
            from .drafter import RateLimitCooldown

            store.discard_post(post_id)
            if isinstance(exc, (drafter.setup_errors, RateLimitCooldown)):
                raise
            stats["errors"] = 1
            _log(f"  [{agent_id}] drafting failed, will retry next scan: {exc!r}")
            return stats

        if not collab or collab.action == "skip":
            store.save_analysis(
                post_id,
                collab.model_dump() if collab else {"skip_reason": "existing comments sufficient"},
                "ignored",
            )
            return stats

        stats["drafted"] = 1
        is_auto = auto and CONFIDENCE_RANK[collab.confidence] >= min_rank
        status = "approved" if is_auto else "pending"
        by = "auto" if is_auto else None
        content = collab.reply if collab.action in ("comment", "reply", "like_and_reply") else ""

        post_status = status if collab.action == "comment" else "engaged"
        store.save_analysis(post_id, collab.model_dump(), post_status, primary_agent_id=agent_id)
        if collab.action == "comment" and is_auto:
            store.approve(post_id, content, by="auto", primary_agent_id=agent_id)
        if is_auto:
            stats["auto_approved"] = 1

        store.add_action(
            post_id=post_id,
            agent_id=agent_id,
            action_type=collab.action,
            content=content,
            target_agent_id=first_ext.get("author") or "group_member",
            target_comment_text="" if collab.action == "comment" else first_ext["text"],
            confidence=collab.confidence,
            analysis=collab.model_dump(),
            status=status,
            approved_by=by,
        )
        _log(f"  + [{agent_id}] {collab.action.upper()} (existing FB comment){tag}: {content or '(like)'}")
        return stats

    # No existing comments -> draft primary standalone comment
    try:
        analysis = drafter.analyze(post["text"], first_time_poster=first_time)
    except Exception as exc:
        from .drafter import RateLimitCooldown

        store.discard_post(post_id)
        if isinstance(exc, (drafter.setup_errors, RateLimitCooldown)):
            raise
        stats["errors"] = 1
        _log(f"  [{agent_id}] drafting failed, will retry next scan: {exc!r}")
        return stats

    if analysis is None:
        store.set_status(post_id, "ignored", "model declined to draft")
        return stats
    if not analysis.relevant:
        store.save_analysis(post_id, analysis.model_dump(), "ignored")
        return stats

    stats["drafted"] = 1
    is_auto = auto and CONFIDENCE_RANK[analysis.confidence] >= min_rank
    status = "approved" if is_auto else "pending"
    by = "auto" if is_auto else None

    store.save_analysis(post_id, analysis.model_dump(), status, primary_agent_id=agent_id)
    if is_auto:
        store.approve(post_id, analysis.reply, by="auto", primary_agent_id=agent_id)
        stats["auto_approved"] = 1

    store.add_action(
        post_id=post_id,
        agent_id=agent_id,
        action_type="comment",
        content=analysis.reply,
        confidence=analysis.confidence,
        analysis=analysis.model_dump(),
        status=status,
        approved_by=by,
    )
    _log(f"  + [{agent_id}] {post.get('author_name') or '?'}{tag}: {analysis.reply}")
    return stats


def _scan_agent_worker(
    agent_id: str,
    agent_cfg: dict,
    groups: list[str],
    known_ids: set[str],
    baseline: bool,
    debug: bool,
) -> dict[str, int]:
    """Scan all groups assigned to one agent using its own browser profile and proxy."""
    from .drafter import Drafter, RateLimitCooldown
    from .scraper import scrape_group

    totals = {"new": 0, "drafted": 0, "auto_approved": 0, "errors": 0, "groups": 0}
    if not groups:
        return totals

    drafter = Drafter(agent_cfg)
    max_age = dt.timedelta(hours=int(agent_cfg["scan"]["max_post_age_hours"]))
    scrolls = int(agent_cfg["scan"]["scrolls"])
    stop_after_seen = int(agent_cfg["scan"].get("stop_after_seen", 3))

    cooldown_active = False
    with Store() as store, _browser(agent_cfg, agent_id=agent_id) as ctx:
        drafter.store = store
        for idx, group_url in enumerate(groups, 1):
            if cooldown_active:
                break
            _log(f"[{agent_id}] Scanning ({idx}/{len(groups)}): {group_url}")
            try:
                posts = scrape_group(
                    ctx,
                    group_url,
                    scrolls,
                    debug=debug,
                    known_ids=known_ids,
                    stop_after_seen=stop_after_seen,
                    agent_id=agent_id,
                )
            except NotLoggedIn:
                raise
            except Exception as exc:
                _log(f"  [{agent_id}] group scan failed ({group_url}): {exc!r}")
                totals["errors"] += 1
                continue

            totals["groups"] += 1
            _log(f"  [{agent_id}] {len(posts)} posts loaded")
            for post in posts:
                post_id = post["post_id"]
                if post.get("comments") and store.has_post(post_id):
                    store.save_existing_comments(post_id, post["comments"])
                if store.has_post(post_id):
                    continue
                try:
                    delta = _process_new_post(
                        store, drafter, agent_id, agent_cfg, group_url, post, max_age, baseline
                    )
                except RateLimitCooldown as exc:
                    totals["errors"] += 1
                    cooldown_active = True
                    _log(f"  [{agent_id}] {exc} — pausing further group scanning this cycle")
                    break
                except drafter.setup_errors as exc:
                    raise SystemExit(f"AI model setup problem for {agent_id} (check API key/model): {exc}")
                for k, v in delta.items():
                    totals[k] += v
                known_ids.add(post_id)

    return totals


def cmd_scan(cfg: dict, args) -> None:
    from .drafter import Drafter, RateLimitCooldown

    agents, target_ids = _resolve_agents(cfg, args)
    forced_agent = getattr(args, "agent", None)
    all_groups_flag = getattr(args, "all_groups", False)
    workers_arg = getattr(args, "workers", None)
    workers = int(workers_arg if workers_arg is not None else cfg["scan"].get("max_parallel_agents", 2))
    workers = max(1, min(workers, len(target_ids)))

    with Store() as store:
        baseline = store.is_empty()
        stale = store.discard_unfinished()
        if stale:
            print(f"Retrying {stale} post(s) left unfinished by an interrupted scan.")
        known_ids = store.known_post_ids()

    # Build per-agent group list (skip supporter agents unless explicitly forced via --agent)
    agent_groups: dict[str, list[str]] = {}
    scan_ids = [aid for aid in target_ids if forced_agent or agents[aid].get("groups")]
    if not scan_ids:
        print("No agents have groups assigned to scan.")
        return
    for aid in scan_ids:
        if forced_agent and all_groups_flag:
            agent_groups[aid] = list(cfg["groups"])
        else:
            agent_groups[aid] = list(agents[aid]["groups"])
    target_ids = scan_ids
    workers = max(1, min(workers, len(target_ids)))

    # Initialize drafters once up-front to fail fast on bad API keys
    drafters = {aid: Drafter(agents[aid]) for aid in agents}

    totals = {"new": 0, "drafted": 0, "auto_approved": 0, "errors": 0, "groups": 0}
    login_failures: list[tuple[str, NotLoggedIn]] = []

    if workers == 1 or len(target_ids) == 1:
        for aid in target_ids:
            try:
                res = _scan_agent_worker(aid, agents[aid], agent_groups[aid], known_ids, baseline, args.debug)
                for k, v in res.items():
                    totals[k] += v
            except NotLoggedIn as exc:
                login_failures.append((aid, exc))
                _log(f"[{aid}] Stopped (login needed): {exc}")
    else:
        print(f"Starting parallel scan across {len(target_ids)} agents (workers={workers})...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _scan_agent_worker,
                    aid,
                    agents[aid],
                    agent_groups[aid],
                    set(known_ids),
                    baseline,
                    args.debug,
                ): aid
                for aid in target_ids
            }
            for fut in as_completed(futs):
                aid = futs[fut]
                try:
                    res = fut.result()
                    for k, v in res.items():
                        totals[k] += v
                except NotLoggedIn as exc:
                    login_failures.append((aid, exc))
                    _log(f"[{aid}] Stopped (login needed): {exc}")

    if len(login_failures) == len(target_ids):
        raise login_failures[0][1]

    # Peer coordination pass across all agents (teammates with different knowledge_file check accuracy)
    coordinated_actions = 0
    with Store() as store:
        for d in drafters.values():
            d.store = store
        if len(agents) > 1:
            setup_errs = tuple({e for d in drafters.values() for e in getattr(d, "setup_errors", ())})
            for row in store.posts_ready_for_collaboration():
                primary_info = store.get_primary_comment(row["post_id"], include_pending=False)
                if primary_info:
                    try:
                        coordinated_actions += _coordinate_post(
                            store, row["post_id"], row["text"], agents, drafters, primary_info
                        )
                    except RateLimitCooldown as exc:
                        totals["errors"] += 1
                        _log(f"  collaboration paused: {exc}")
                        break
                    except Exception as exc:
                        if setup_errs and isinstance(exc, setup_errs):
                            raise
                        totals["errors"] += 1
                        _log(f"  collaboration skipped for {row['post_id']}: {exc!r}")
        if (cfg.get("notifications") or {}).get("enabled"):
            try:
                time.sleep(8)
                notif_queued = _check_notifications_for_primary(cfg, store, agents, drafters)
                coordinated_actions += notif_queued
            except NotLoggedIn as exc:
                totals["errors"] += 1
                _log(f"  notification check skipped (login needed): {exc}")
            except Exception as exc:
                totals["errors"] += 1
                _log(f"  notification check skipped: {exc!r}")
        pending = len(store.pending_actions())

    print(
        f"Groups scanned: {totals['groups']}, New posts: {totals['new']}, replies drafted: {totals['drafted']}, "
        f"auto-approved: {totals['auto_approved']}, coordinated actions: {coordinated_actions}, "
        f"errors: {totals['errors']}, waiting for review: {pending}"
    )
    if pending:
        _notify(f"{pending} draft replies waiting: python bot.py review")


# ---- review ---------------------------------------------------------------

def cmd_review(cfg: dict, args) -> None:
    agent_filter = getattr(args, "agent", None)
    with Store() as store:
        _review(store, agent_id=agent_filter)


def _review(store: Store, agent_id: str | None = None) -> None:
    pending = store.pending_actions(agent_id=agent_id)
    if not pending:
        legacy_pending = store.by_status("pending") if not agent_id else []
        legacy_only = [
            r for r in legacy_pending
            if not store.get_post_actions(r["post_id"])
        ]
        if not legacy_only:
            print("Nothing to review.")
            return
        _review_legacy(store, legacy_only)
        return

    print(f"{len(pending)} actions to review. Keys: [a]pprove  [e]dit  [s]kip  [o]pen post  [q]uit\n")
    for row in pending:
        print("=" * 70)
        action_type = row["action_type"].upper()
        aid = row["agent_id"]
        post_url = row["url"]
        target_comment = row["live_target_comment"] or row["target_comment_text"] or ""

        if action_type == "COMMENT":
            lbl = "BETTER COMMENT" if row["target_action_id"] or row["target_agent_id"] else "PRIMARY COMMENT"
            print(f"[{aid}] {lbl} on post by {row['post_author'] or '?'}\n{post_url}\n")
            print((row["post_text"] or "")[:800])
            print(f"\nDraft: {row['content']}")
        elif action_type == "LIKE":
            print(f"[{aid}] LIKE on [{row['target_agent_id']}]'s comment\n{post_url}\n")
            print(f"Target Comment: {target_comment}")
        elif action_type in ("REPLY", "LIKE_AND_REPLY"):
            lbl = "LIKE + THREADED REPLY" if action_type == "LIKE_AND_REPLY" else "THREADED REPLY"
            print(f"[{aid}] {lbl} to [{row['target_agent_id']}]'s comment\n{post_url}\n")
            print(f"Target Comment: {target_comment}")
            print(f"\nReply Draft: {row['content']}")

        while True:
            choice = input("> ").strip().lower()
            if choice == "a":
                store.approve_action(row["action_id"], by="review")
                break
            if choice == "e":
                if action_type == "LIKE":
                    print("Like action cannot be edited. Approve [a] or Skip [s].")
                    continue
                new = input("Your edit: ").strip()
                if new:
                    store.approve_action(row["action_id"], content=new, by="edited")
                    break
            elif choice == "s":
                store.set_action_status(row["action_id"], "skipped")
                break
            elif choice == "o":
                webbrowser.open(post_url)
            elif choice == "q":
                return
    print("Done. Approved actions execute with: python bot.py post")


def _review_legacy(store: Store, pending: list) -> None:
    for row in pending:
        tag = "  (first-time poster)" if row["first_time_poster"] else ""
        print("=" * 70)
        print(f"{row['author_name'] or '?'}{tag}\n{row['url']}\n")
        print((row["text"] or "")[:1200])
        print(f"\nDraft: {row['draft']}")
        while True:
            choice = input("> ").strip().lower()
            if choice == "a":
                store.approve(row["post_id"], row["draft"], by="review")
                break
            if choice == "e":
                new = input("Your comment: ").strip()
                if new:
                    store.approve(row["post_id"], new, by="edited")
                    break
            elif choice == "s":
                store.set_status(row["post_id"], "skipped")
                break
            elif choice == "o":
                webbrowser.open(row["url"])
            elif choice == "q":
                return


# ---- post -----------------------------------------------------------------

def cmd_post(cfg: dict, args) -> None:
    with Store() as store:
        _post_multi(cfg, args, store)


def _post_agent_worker(agent_id: str, agent_cfg: dict, dry_run: bool) -> tuple[int, list[str]]:
    """Execute all due actions for a single agent inside its own browser & DB session."""
    from .poster import (
        PostError,
        PostPending,
        PostUnverified,
        like_and_reply_comment,
        like_comment,
        post_comment,
        reply_to_comment,
    )

    executed = 0
    newly_posted_primary: list[str] = []

    with Store() as store:
        pc = agent_cfg["post"]
        due = store.due_actions(agent_id=agent_id)
        if not due:
            return 0, []

        room_today = pc["max_per_day"] - store.posted_today_by_agent(agent_id)
        if room_today <= 0:
            _log(f"[{agent_id}] Daily limit ({pc['max_per_day']}) reached; {len(due)} waiting.")
            return 0, []

        max_links = pc.get("max_link_replies_per_day")
        links_left = None
        if max_links is not None:
            links_left = max(0, int(max_links) - store.link_replies_today_by_agent(agent_id))
        max_client = (agent_cfg.get("notifications") or {}).get("max_replies_per_day")
        client_left = None
        if max_client is not None:
            client_left = max(0, int(max_client) - store.client_replies_today_by_agent(agent_id))

        max_per_group = pc.get("max_per_group_per_day")
        group_counts: dict[str, int] = {}
        filtered_due = []
        skipped_for_link_cap = 0
        skipped_for_group_cap = 0
        for act in due:
            is_client_reply = False
            raw_analysis = act["analysis"] if "analysis" in act.keys() else None
            if raw_analysis:
                try:
                    is_client_reply = json.loads(raw_analysis).get("kind") == "client_reply"
                except Exception:
                    is_client_reply = False
            if is_client_reply:
                if client_left is not None:
                    if client_left <= 0:
                        continue
                    client_left -= 1
            else:
                grp_url = (act["group_url"] if "group_url" in act.keys() else "") or ""
                norm_grp = grp_url.strip().rstrip("/")
                if act["action_type"] == "comment" and max_per_group is not None and norm_grp:
                    if norm_grp not in group_counts:
                        group_counts[norm_grp] = store.posted_today_by_agent_in_group(agent_id, norm_grp)
                    if group_counts[norm_grp] >= int(max_per_group):
                        skipped_for_group_cap += 1
                        continue
                txt_low = (act["content"] or "").lower()
                has_link = "http://" in txt_low or "https://" in txt_low
                if has_link and links_left is not None:
                    if links_left <= 0:
                        skipped_for_link_cap += 1
                        continue
                    links_left -= 1
                if act["action_type"] == "comment" and max_per_group is not None and norm_grp:
                    group_counts[norm_grp] += 1
            filtered_due.append(act)
            if len(filtered_due) >= min(pc["max_per_run"], room_today):
                break

        if skipped_for_group_cap:
            _log(f"[{agent_id}] Per-group daily cap ({max_per_group}) reached; holding {skipped_for_group_cap} comment(s) until tomorrow.")
        if skipped_for_link_cap:
            _log(f"[{agent_id}] Link reply daily cap ({max_links}) reached; holding {skipped_for_link_cap} link reply(s) until tomorrow.")
        batch = filtered_due
        if not batch:
            return 0, []

        _log(f"\n--- Posting batch for [{agent_id}] ({len(batch)} actions) ---")
        with _browser(agent_cfg, agent_id=agent_id) as ctx:
            for i, act in enumerate(batch):
                if i:
                    wait = random.uniform(pc["min_delay_seconds"], pc["max_delay_seconds"])
                    _log(f"  [{agent_id}] waiting {wait:.0f}s")
                    time.sleep(wait)

                action_type = act["action_type"]
                post_url = act["url"]
                target_comment = act["live_target_comment"] or act["target_comment_text"] or ""
                _log(f"[{agent_id}] Executing {action_type.upper()} on {post_url}")

                try:
                    if action_type == "comment":
                        _log(f"  [{agent_id}] Top-level comment: {act['content']}")
                        post_comment(
                            ctx, post_url, act["content"], pc["comment_box_labels"],
                            dry_run=dry_run, agent_id=agent_id,
                        )
                    elif action_type == "like":
                        _log(f"  [{agent_id}] Liking comment: {target_comment[:45]}...")
                        like_comment(ctx, post_url, target_comment, dry_run=dry_run, agent_id=agent_id)
                    elif action_type == "reply":
                        _log(f"  [{agent_id}] Replying to: {target_comment[:45]}... -> {act['content']}")
                        reply_to_comment(
                            ctx, post_url, target_comment, act["content"],
                            pc["comment_box_labels"], dry_run=dry_run, agent_id=agent_id,
                        )
                    elif action_type == "like_and_reply":
                        _log(f"  [{agent_id}] Liking & Replying to: {target_comment[:45]}... -> {act['content']}")
                        like_and_reply_comment(
                            ctx, post_url, target_comment, act["content"],
                            pc["comment_box_labels"], dry_run=dry_run, agent_id=agent_id,
                        )

                    if not dry_run:
                        store.mark_action_executed(act["action_id"])
                        executed += 1
                        if action_type == "comment":
                            newly_posted_primary.append(act["post_id"])
                        if (
                            agent_cfg.get("training", {}).get("auto_capture", True)
                            and action_type in ("comment", "reply", "like_and_reply")
                            and act["content"]
                        ):
                            store.record_training_example(
                                post_text=act["post_text"] or "",
                                reply_text=act["content"],
                                rating="good",
                                source="auto_posted",
                                feedback_note="Auto-captured from posted comment",
                                post_id=act["post_id"],
                                agent_id=agent_id,
                                overwrite_human=False,
                            )
                        _log(f"  [{agent_id}] Success")
                except PostPending as exc:
                    if not dry_run:
                        store.mark_action_pending_approval(act["action_id"], str(exc))
                    _log(f"  [{agent_id}] Pending admin approval: {exc}")
                except PostUnverified as exc:
                    if not dry_run:
                        store.mark_action_executed(act["action_id"], unverified_error=str(exc))
                        if action_type == "comment":
                            newly_posted_primary.append(act["post_id"])
                    _log(f"  [{agent_id}] Unverified: {exc}")
                except PostError as exc:
                    if not dry_run:
                        store.set_action_status(act["action_id"], "failed", error=str(exc))
                    _log(f"  [{agent_id}] Failed: {exc}")

    return executed, newly_posted_primary


def _check_notifications_for_primary(
    cfg: dict,
    store: Store,
    agents: dict[str, dict],
    drafters: dict,
) -> int:
    """Monitor primary agent's FB Notifications for real client replies and queue website suggestions."""
    notif_cfg = cfg.get("notifications") or {}
    if not notif_cfg.get("enabled"):
        return 0
    from .notifications import make_notif_key, scrape_reply_notifications, should_ignore_author

    primary_id = None
    for aid, acfg in agents.items():
        if str(acfg.get("role") or "primary").strip().lower() == "primary":
            primary_id = aid
            break
    if not primary_id:
        primary_id = next(iter(agents), None)
    if not primary_id:
        return 0

    ignore_list = list(notif_cfg.get("ignore_authors") or [])
    for acfg in agents.values():
        nm = str(acfg.get("name") or "").strip()
        if nm and nm not in ignore_list:
            ignore_list.append(nm)
    ignore_set = {n.strip().lower() for n in ignore_list if n and n.strip()}

    max_items = int(notif_cfg.get("max_per_cycle", 5))
    auto_post = bool(notif_cfg.get("auto_post", False))
    status = "approved" if auto_post else "pending"
    approved_by = "auto" if auto_post else None

    _log(f"[{primary_id}] Checking Facebook Notifications for client replies...")
    with _browser(agents[primary_id], agent_id=primary_id) as ctx:
        items = scrape_reply_notifications(
            ctx, ignore_authors=ignore_list, max_items=max_items, agent_id=primary_id
        )

    queued = 0
    for item in items:
        post_id = item["post_id"]
        author = item["author"]
        raw_reply = item["reply_text"]
        clean_reply = item.get("clean_reply_text") or raw_reply
        key = make_notif_key(post_id, author, raw_reply)
        if store.has_seen_notification(key):
            continue
        if should_ignore_author(author, ignore_set) or store.is_own_comment_text(clean_reply):
            store.mark_notification_seen(key, post_id, author, raw_reply, "ignored_team")
            continue

        analysis = drafters[primary_id].analyze_client_reply(
            post_text=item.get("post_text") or "",
            client_name=author,
            client_reply=clean_reply,
        )
        if not analysis or analysis.action == "skip" or not analysis.reply:
            store.mark_notification_seen(key, post_id, author, raw_reply, "ignored_spam")
            _log(f"  [{primary_id}] client reply skipped ({author}): {analysis.reason if analysis else 'empty'}")
            continue

        store.ensure_notification_post(post_id, item["post_url"], author_name=author, text=item.get("post_text") or "")
        payload = analysis.model_dump()
        payload["kind"] = "client_reply"
        payload["client_name"] = author
        act_id = store.add_action(
            post_id=post_id,
            agent_id=primary_id,
            action_type="reply",
            content=analysis.reply,
            target_agent_id=author,
            target_comment_text=raw_reply,
            confidence=analysis.confidence,
            analysis=payload,
            status=status,
            approved_by=approved_by,
        )
        store.mark_notification_seen(key, post_id, author, raw_reply, "queued", action_id=act_id)
        queued += 1
        _log(f"  + [{primary_id}] CLIENT REPLY queued for {author}: '{analysis.reply}'")

    if not queued:
        _log(f"  [{primary_id}] No new client replies found in notifications.")
    return queued


def _post_multi(cfg: dict, args, store: Store) -> None:
    agents, agents_to_run = _resolve_agents(cfg, args)
    target_agent = getattr(args, "agent", None)

    workers_arg = getattr(args, "workers", None)
    workers = int(workers_arg if workers_arg is not None else cfg["post"].get("max_parallel_agents", 2))
    workers = max(1, min(workers, len(agents_to_run)))

    newly_posted_primary_posts: list[str] = []
    login_failures: list[tuple[str, NotLoggedIn]] = []

    notif_cfg = cfg.get("notifications") or {}
    active_to_run = []
    for aid in agents_to_run:
        if not agents[aid].get("enabled", True):
            _log(f"[{aid}] Paused (enabled: false) — skipping posting")
            continue
        active_to_run.append(aid)
    if not active_to_run:
        return
    workers = max(1, min(workers, len(active_to_run)))

    if workers == 1 or len(active_to_run) == 1:
        for aid in active_to_run:
            try:
                acfg = {**agents[aid], "notifications": notif_cfg}
                _, posted_ids = _post_agent_worker(aid, acfg, args.dry_run)
                newly_posted_primary_posts.extend(posted_ids)
            except NotLoggedIn as exc:
                login_failures.append((aid, exc))
                _log(f"[{aid}] Stopped (login needed): {exc}")
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_post_agent_worker, aid, {**agents[aid], "notifications": notif_cfg}, args.dry_run): aid
                for aid in active_to_run
            }
            for fut in as_completed(futs):
                aid = futs[fut]
                try:
                    _, posted_ids = fut.result()
                    newly_posted_primary_posts.extend(posted_ids)
                except NotLoggedIn as exc:
                    login_failures.append((aid, exc))
                    _log(f"[{aid}] Stopped (login needed): {exc}")

    if len(login_failures) == len(active_to_run):
        raise login_failures[0][1]

    # Legacy queue (only posts without agent_actions rows)
    legacy_approved = store.legacy_approved()
    if legacy_approved and not target_agent:
        print("Checking legacy queue...")
        _post_legacy(cfg, args, store, legacy_approved)

    # After primary comments go live, trigger secondary agents' offline collaboration evaluation
    if not args.dry_run and newly_posted_primary_posts and len(agents) > 1:
        _coordinate_after_post(agents, store, newly_posted_primary_posts)

    if not args.dry_run:
        store.export_history(HISTORY_CSV)
        if cfg.get("training", {}).get("enabled", True):
            raw_ds = cfg.get("training", {}).get("dataset_path")
            if raw_ds:
                p = pathlib.Path(str(raw_ds))
                ds_path = p if p.is_absolute() else (ROOT / p)
            else:
                ds_path = TRAINING_DATASET_PATH
            store.export_training_jsonl(ds_path, destination=cfg.get("destination") or "Dubai, UAE")


def _coordinate_after_post(agents: dict[str, dict], store: Store, post_ids: list[str]) -> None:
    """Evaluate collaboration for secondary agents right after a primary comment is posted."""
    from .drafter import Drafter

    drafters = {aid: Drafter(acfg) for aid, acfg in agents.items()}
    for d in drafters.values():
        d.store = store
    total_planned = 0
    for post_id in set(post_ids):
        post = store.get_post(post_id)
        if not post or not post["text"]:
            continue
        primary_info = store.get_primary_comment(post_id, include_pending=False)
        if not primary_info:
            continue
        total_planned += _coordinate_post(store, post_id, post["text"], agents, drafters, primary_info)
    if total_planned:
        pending = len(store.pending_actions())
        print(f"Coordinated {total_planned} follow-up agent action(s). Pending review: {pending}")


def _post_legacy(cfg: dict, args, store: Store, approved: list) -> None:
    from .poster import PostError, PostUnverified, post_comment

    pc = cfg["post"]
    room_today = pc["max_per_day"] - store.posted_today()
    batch = approved[: max(0, min(pc["max_per_run"], room_today))]
    if not batch:
        return

    with _browser(cfg, agent_id="default") as ctx:
        for i, row in enumerate(batch):
            if i:
                wait = random.uniform(pc["min_delay_seconds"], pc["max_delay_seconds"])
                print(f"  waiting {wait:.0f}s")
                time.sleep(wait)
            print(f"Commenting on {row['url']}\n  {row['final_comment']}")
            try:
                post_comment(ctx, row["url"], row["final_comment"], pc["comment_box_labels"], dry_run=args.dry_run)
            except PostUnverified as exc:
                store.mark_unverified(row["post_id"], str(exc))
                print(f"  unverified: {exc}")
                continue
            except PostError as exc:
                if not args.dry_run:
                    store.set_status(row["post_id"], "failed", str(exc))
                print(f"  failed: {exc}")
                continue
            if not args.dry_run:
                store.mark_posted(row["post_id"])
                print("  posted")


# ---- run / loop / status / try ---------------------------------------------

def cmd_run(cfg: dict, args) -> None:
    """One cycle: scan for new posts and coordinate drafts, then execute due actions."""
    print(f"=== {dt.datetime.now():%Y-%m-%d %H:%M} ===")
    cmd_scan(cfg, args)
    # Give persistent Chrome profile locks a moment to release on Windows before reopening for posting.
    time.sleep(10)
    cmd_post(cfg, args)


def cmd_loop(cfg: dict, args) -> None:
    """Keep running `run` every N minutes until you press Ctrl+C (reloading config.yaml each cycle)."""
    while True:
        try:
            fresh_cfg = load_config(require_groups=True, require_destination=True)
            cmd_run(fresh_cfg, args)
        except NotLoggedIn:
            raise
        except Exception as exc:
            print(f"Cycle failed: {exc!r}")
        print(f"Next run in {args.minutes} minutes.\n")
        time.sleep(args.minutes * 60)


def cmd_dashboard(cfg: dict, args) -> None:
    """Launch the local web dashboard for monitoring, groups, website link, and training."""
    from .dashboard import serve_dashboard

    serve_dashboard(
        host=getattr(args, "host", "127.0.0.1"),
        port=int(getattr(args, "port", 8080)),
        open_browser=not bool(getattr(args, "no_browser", False)),
    )


def cmd_status(cfg: dict, args) -> None:
    with Store() as store:
        agents, _ = _resolve_agents(cfg, args)
        total_groups = len({u for a in agents.values() for u in (a.get("groups") or [])})
        print("=== Facebook Bot Swarm Status ===")
        print(f"Configured Agents: {len(agents)} ({', '.join(agents.keys())}) | Total Unique Groups: {total_groups}")
        print("Posts in DB:", store.counts() or "none yet")
        print("\nAgent Activity Today:")
        for aid, acfg in agents.items():
            posted = store.posted_today_by_agent(aid)
            due = len(store.due_actions(agent_id=aid))
            waiting_delay = store.waiting_delay_count(aid)
            pending = len(store.pending_actions(agent_id=aid))
            max_d = acfg["post"]["max_per_day"]
            grp_cnt = len(acfg.get("groups") or [])
            proxy_tag = f" | proxy: {acfg['proxy']['server']}" if acfg.get("proxy") else ""
            print(
                f"  [{aid}] '{acfg.get('name', aid)}' ({grp_cnt} groups{proxy_tag}): {posted}/{max_d} posted today | "
                f"{due} ready now | {waiting_delay} waiting delay | {pending} pending review"
            )

        print("\nRecent Issues:")
        issues = store.recent_action_issues(limit=5)
        for row in issues:
            print(f"  [{row['agent_id']}] {row['action_type']} {row['status']}: {row['url']} -> {row['error']}")
        if not issues:
            for status in ("failed", "unverified"):
                for row in store.by_status(status)[-3:]:
                    print(f"  {status}: {row['url']} -> {row['error']}")


def cmd_history(cfg: dict, args) -> None:
    """Show the posts and engagements the swarm executed, newest first, and refresh the CSV."""
    with Store() as store:
        rows = store.history(limit=args.limit)
        total = store.export_history(HISTORY_CSV)
    if not rows:
        print("No comments or engagements posted yet.")
        return
    for r in rows:
        mark = "" if r["status"] == "posted" else f"  [{r['status']}]"
        act = r["action_type"].upper()
        print(f"{r['commented_at']}  [{r['agent_id']}] {act}  on {r['author_name'] or '?'}  ({r['approved_by'] or '?'}){mark}")
        print(f"  post:    {(r['post_text'] or '').replace(chr(10), ' ')[:110]}")
        if r["final_comment"]:
            print(f"  comment: {r['final_comment']}")
        print(f"  {r['url']}\n")
    print(f"Showing {len(rows)} of {total}. Full history: {HISTORY_CSV}")


def cmd_try(cfg: dict, args) -> None:
    """Draft a reply for any text, or test collaboration with an existing comment."""
    from .drafter import Drafter

    agents = get_agents(cfg)
    agent_id = getattr(args, "agent", None) or list(agents.keys())[0]
    if agent_id not in agents:
        raise SystemExit(f"Unknown agent '{agent_id}'. Configured agents: {', '.join(agents.keys())}")
    drafter = Drafter(agents[agent_id])

    with Store() as store:
        drafter.store = store
        if args.existing_comment:
            print(f"Testing collaborative reaction for agent '{agent_id}'...")
            collab = drafter.analyze_collaboration(
                post_text=args.text,
                primary_comment=args.existing_comment,
                primary_agent_name=args.primary_name or "Ali",
                peer=args.peer,
            )
            print(collab.model_dump_json(indent=2) if collab else "Declined.")
        else:
            print(f"Testing primary drafting for agent '{agent_id}'...")
            analysis = drafter.analyze(args.text)
            print(analysis.model_dump_json(indent=2) if analysis else "Declined.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bot.py", description="Facebook travel group multi-agent helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_login = sub.add_parser("login", help="log in to Facebook once in the bot's browser (or for a specific agent)")
    p_login.add_argument("--agent", help="agent id to log in (e.g. agent_1, agent_2)")

    p_scan = sub.add_parser("scan", help="find new posts and coordinate drafts across sharded agents")
    p_scan.add_argument("--agent", help="run scan for one specific agent only")
    p_scan.add_argument("--agents", help="comma-separated agent IDs to run (e.g. agent_1,agent_2)")
    p_scan.add_argument("--count", type=int, help="number of agents to run (e.g. --count 2)")
    p_scan.add_argument("--all-groups", action="store_true", help="with --agent, scan all global groups instead of just its shard")
    p_scan.add_argument("--workers", type=int, help="number of parallel agent browsers during scan")
    p_scan.add_argument("--debug", action="store_true", help="save raw Facebook data to data/debug/")

    p_review = sub.add_parser("review", help="approve, edit or skip drafted comments, likes and replies")
    p_review.add_argument("--agent", help="filter pending items for a specific agent")

    p_post = sub.add_parser("post", help="post approved comments, likes and replies")
    p_post.add_argument("--agent", help="only execute actions for this specific agent")
    p_post.add_argument("--agents", help="comma-separated agent IDs to run (e.g. agent_1,agent_2)")
    p_post.add_argument("--count", type=int, help="number of agents to run (e.g. --count 2)")
    p_post.add_argument("--workers", type=int, help="number of parallel agent browsers during post")
    p_post.add_argument("--dry-run", action="store_true", help="open posts and find buttons, do not click or type")

    p_run = sub.add_parser("run", help="scan, coordinate, then execute actions")
    p_run.add_argument("--agent", help="run cycle for one specific agent only")
    p_run.add_argument("--agents", help="comma-separated agent IDs to run (e.g. agent_1,agent_2)")
    p_run.add_argument("--count", type=int, help="number of agents to run (e.g. --count 2)")
    p_run.add_argument("--all-groups", action="store_true")
    p_run.add_argument("--workers", type=int, help="number of parallel agent browsers")
    p_run.add_argument("--debug", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_loop = sub.add_parser("loop", help="run every N minutes in this terminal")
    p_loop.add_argument("--minutes", type=int, default=60)
    p_loop.add_argument("--agents", help="comma-separated agent IDs to run")
    p_loop.add_argument("--count", type=int, help="number of agents to run (e.g. --count 2)")
    p_loop.add_argument("--workers", type=int, help="number of parallel agent browsers")
    p_loop.add_argument("--debug", action="store_true")
    p_loop.add_argument("--dry-run", action="store_true")

    p_status = sub.add_parser("status", help="show counts, agent activities, groups and recent failures")
    p_status.add_argument("--agents", help="comma-separated agent IDs to inspect")
    p_status.add_argument("--count", type=int, help="preview sharding for N agents")

    p_dash = sub.add_parser("dashboard", help="open web dashboard for live monitoring, groups, website link, and training")
    p_dash.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    p_dash.add_argument("--port", type=int, default=8080, help="bind port (default: 8080)")
    p_dash.add_argument("--no-browser", action="store_true", help="do not auto-open browser window")

    p_hist = sub.add_parser("history", help="list posts commented on and update CSV")
    p_hist.add_argument("--limit", type=int, default=20)

    p_try = sub.add_parser("try", help="draft a reply or test collaborative reaction without Facebook")
    p_try.add_argument("text")
    p_try.add_argument("--agent", help="which agent should test")
    p_try.add_argument("--existing-comment", help="existing comment text to test collaboration (like/reply/comment)")
    p_try.add_argument("--primary-name", help="name of commenter who posted existing comment")
    p_try.add_argument("--peer", action="store_true",
                       help="treat the existing comment as a teammate's (act only with a more accurate answer)")

    # Windows consoles and redirected logs default to cp1252, which cannot print Urdu or emoji.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parser.parse_args(argv)
    needs_groups = args.command in ("scan", "run", "loop")
    needs_destination = needs_groups or args.command == "try"
    cfg = load_config(require_groups=needs_groups, require_destination=needs_destination)
    handler = globals()[f"cmd_{args.command}"]
    try:
        handler(cfg, args)
    except NotLoggedIn as exc:
        print(f"Stopped: {exc}")
        _notify("Facebook login needed: python bot.py login")
        sys.exit(2)
