#!/usr/bin/env python3
"""Interactive multi-agent launcher.

Run `python run_agents.py` (or `run_agents.bat` on Windows).
It asks how many agents to run (e.g. 2 -> runs agent_1 and agent_2),
checks Facebook login status, shards groups evenly across them, and launches!
"""
from __future__ import annotations

import argparse
import shutil
import sys
from types import SimpleNamespace

import yaml

from fbbot import cli
from fbbot.config import (
    CONFIG_PATH,
    ROOT,
    expand_agents_to_count,
    get_agents,
    get_profile_dir,
    load_config,
)


def has_saved_login(agent_id: str) -> bool:
    """Return True if the agent's browser profile already holds Facebook cookies."""
    prof = get_profile_dir(agent_id)
    return (prof / "Default" / "Network" / "Cookies").exists() or (prof / "Default" / "Cookies").exists()


def _ask_int(prompt: str, default: int, minimum: int = 1) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw:
            return default
        if raw.isdigit() and int(raw) >= minimum:
            return int(raw)
        print(f"Please enter a number >= {minimum}.")


def _save_expanded_agents(cfg: dict) -> None:
    """Persist expanded `agents:` block back into config.yaml cleanly."""
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    raw["agents"] = cfg["agents"]
    CONFIG_PATH.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


def ensure_config_exists() -> None:
    if CONFIG_PATH.exists():
        return
    example = ROOT / "config.example.yaml"
    if not example.exists():
        raise SystemExit("config.yaml and config.example.yaml are both missing.")
    ans = input("config.yaml nahi mili. config.example.yaml se copy banayein? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        shutil.copyfile(example, CONFIG_PATH)
        print(f"Created {CONFIG_PATH}. Please add your Facebook group URL(s) inside config.yaml first.")
    raise SystemExit(1)


def run_interactive(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="run_agents.py", description="Interactive multi-agent Facebook bot launcher")
    parser.add_argument("--count", type=int, help="How many agents to run (skips prompt)")
    parser.add_argument(
        "--mode",
        choices=("run", "scan", "review", "post", "post-dry", "loop", "status", "dashboard"),
        help="Execution mode (skips prompt)",
    )
    parser.add_argument("--port", type=int, default=8080, help="Dashboard HTTP port (default: 8080)")
    parser.add_argument("--workers", type=int, help="Parallel Chrome windows (skips prompt)")
    parser.add_argument("--minutes", type=int, default=60, help="Loop interval in minutes (default: 60)")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip-login-check", action="store_true", help="Do not prompt to login missing profiles")
    parsed = parser.parse_args(argv)

    ensure_config_exists()
    cfg = load_config(require_groups=False, require_destination=False)
    existing = get_agents(cfg)

    print("=== FB Bot Multi-Agent Launcher ===")
    print(f"Destination : {cfg.get('destination') or '(not set)'}")
    print(f"Total Groups: {len(cfg.get('groups') or [])}")
    print("Configured Agents:")
    for aid, acfg in existing.items():
        status = "logged in" if has_saved_login(aid) else "not logged in"
        print(f"  - {aid} ({acfg.get('name', aid)}) [{status}]")
    print()

    default_count = len(existing)
    count = parsed.count if parsed.count is not None else _ask_int(
        f"Kitne agents run karne hain? (How many agents?) [{default_count}]: ",
        default=default_count,
        minimum=1,
    )

    expanded_cfg = expand_agents_to_count(cfg, count)
    selected_agents = get_agents(expanded_cfg)
    selected_ids = list(selected_agents.keys())

    if count > len(existing) and parsed.count is None:
        save_ans = input(
            f"config.yaml mein abhi {len(existing)} agent(s) hain. Kya {count} agents config.yaml mein save kar dein? [Y/n]: "
        ).strip().lower()
        if save_ans in ("", "y", "yes"):
            _save_expanded_agents(expanded_cfg)
            print(f"Updated config.yaml with {count} agents.")

    print(f"\nSelected {count} agent(s): {', '.join(selected_ids)}")
    for aid, acfg in selected_agents.items():
        print(f"  [{aid}] assigned {len(acfg.get('groups') or [])} group(s)")

    if not parsed.skip_login_check and parsed.mode != "dashboard":
        missing_login = [aid for aid in selected_ids if not has_saved_login(aid)]
        if missing_login:
            print(f"\nYe agent(s) abhi Facebook login nahi hain: {', '.join(missing_login)}")
            do_login = input("Kya abhi Chrome mein inka login karwana hai? [Y/n]: ").strip().lower()
            if do_login in ("", "y", "yes"):
                for aid in missing_login:
                    cli.cmd_login(expanded_cfg, SimpleNamespace(agent=aid))

    mode = parsed.mode
    if not mode:
        print("\nKya run karna hai?")
        print("  [1] Scan + Post (Full cycle)")
        print("  [2] Scan only   (sirf posts scan & draft replies)")
        print("  [3] Review      (drafts approve / edit / skip)")
        print("  [4] Post dry-run (buttons check, kuch type nahi hoga)")
        print("  [5] Post live   (approved comments/replies post karein)")
        print("  [6] Loop        (har N minutes baad automatically chalega)")
        print("  [7] Status      (swarm stats dekhein)")
        print("  [8] Dashboard   (live web dashboard + groups + training)")
        choice_map = {
            "1": "run",
            "2": "scan",
            "3": "review",
            "4": "post-dry",
            "5": "post",
            "6": "loop",
            "7": "status",
            "8": "dashboard",
        }
        while True:
            pick = input("Select [1]: ").strip() or "1"
            if pick in choice_map:
                mode = choice_map[pick]
                break
            print("Please choose 1 to 8.")

    needs_groups = mode in ("scan", "run", "loop")
    needs_dest = needs_groups
    if needs_groups or needs_dest:
        # Validate real groups and destination before launching browsers
        load_config(require_groups=needs_groups, require_destination=needs_dest)

    workers = parsed.workers
    if workers is None and mode in ("scan", "post", "post-dry", "run", "loop") and count > 1:
        default_workers = min(count, int(expanded_cfg["scan"].get("max_parallel_agents", 2)))
        workers = _ask_int(
            f"Kitne Chrome browsers ek sath parallel chalane hain? (1-{count}) [{default_workers}]: ",
            default=default_workers,
            minimum=1,
        )
    elif workers is None:
        workers = 1

    minutes = parsed.minutes
    if mode == "loop" and parsed.mode is None:
        minutes = _ask_int("Har kitne minutes baad cycle chale? [60]: ", default=60, minimum=1)

    dry_run = mode == "post-dry"
    args = SimpleNamespace(
        agent=None,
        agents=",".join(selected_ids),
        count=count,
        all_groups=False,
        workers=workers,
        debug=parsed.debug,
        dry_run=dry_run,
        minutes=minutes,
        host="127.0.0.1",
        port=parsed.port,
        no_browser=False,
    )

    print(f"\nLaunching mode='{mode}' for {count} agent(s) ({', '.join(selected_ids)}), workers={workers}...\n")
    try:
        if mode == "scan":
            cli.cmd_scan(expanded_cfg, args)
        elif mode == "review":
            cli.cmd_review(expanded_cfg, args)
        elif mode in ("post", "post-dry"):
            cli.cmd_post(expanded_cfg, args)
        elif mode == "run":
            cli.cmd_run(expanded_cfg, args)
        elif mode == "loop":
            cli.cmd_loop(expanded_cfg, args)
        elif mode == "status":
            cli.cmd_status(expanded_cfg, args)
        elif mode == "dashboard":
            cli.cmd_dashboard(expanded_cfg, args)
    except cli.NotLoggedIn as exc:
        print(f"\nStopped: {exc}")
        sys.exit(2)


if __name__ == "__main__":
    run_interactive()
