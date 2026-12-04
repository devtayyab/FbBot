"""Paths, config loading, multi-agent sharding, proxy parsing and .env support."""
from __future__ import annotations

import copy
import os
import pathlib
from urllib.parse import urlsplit, urlunsplit

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROFILE_DIR = DATA / "fb_profile"  # legacy single-account profile
PROFILES_DIR = DATA / "profiles"   # multi-agent profiles: data/profiles/<agent_id>/
DB_PATH = DATA / "bot.db"
DEBUG_DIR = DATA / "debug"
LOG_DIR = DATA / "logs"
CONFIG_PATH = ROOT / "config.yaml"
KNOWLEDGE_PATH = ROOT / "knowledge.md"
ENV_PATH = ROOT / ".env"

DEFAULTS: dict = {
    "groups": [],
    "groups_file": "",
    "destination": "",
    "persona": "a friendly local who has lived here for years and likes helping visitors",
    "browser_channel": "chrome",  # your installed Google Chrome; "chromium" = Playwright's bundled one
    "proxy": "",
    "scan": {
        "scrolls": 8,
        "stop_after_seen": 3,      # early-stop scrolling once N known posts appear with no new ones
        "max_post_age_hours": 48,
        "headless": False,
        "shard_groups": True,      # split global groups evenly across agents when agents don't set own groups
        "max_parallel_agents": 2,  # concurrent browsers during scan
    },
    "post": {
        "auto_post": False,
        "auto_post_min_confidence": "high",
        "max_per_run": 5,
        "max_per_day": 15,
        "min_delay_seconds": 90,
        "max_delay_seconds": 240,
        "max_parallel_agents": 2,  # concurrent browsers during post
        "comment_box_labels": [],
    },
    "llm": {
        "provider": "qwen",  # qwen | claude
        "model": "",  # empty = qwen-plus for qwen, claude-opus-5-5 for claude
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",  # qwen only
        "api_key_env": "DASHSCOPE_API_KEY",  # qwen only; claude reads ANTHROPIC_API_KEY
        "extra_body": {},  # qwen only; config.example.yaml sets enable_thinking: false for Alibaba Cloud
        "effort": "low",  # claude only
        "max_reply_words": 40,
    },
}
HISTORY_CSV = DATA / "comment_history.csv"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_env() -> None:
    """Load KEY=VALUE lines from .env without overriding real env vars.

    launchd does not read your shell profile, so the API key lives here.
    """
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _validate_confidence(value: object, context: str = "post.auto_post_min_confidence") -> str:
    confidence = str(value).strip().lower()
    if confidence not in ("high", "medium", "low"):
        raise SystemExit(f"{context} in config.yaml must be high, medium or low.")
    return confidence


def parse_proxy(raw: object) -> dict | None:
    """Normalize a proxy string (http://user:pass@host:port) or dict for Playwright."""
    if not raw:
        return None
    if isinstance(raw, dict):
        server = str(raw.get("server") or "").strip()
        if not server:
            return None
        out = {"server": server}
        if raw.get("username"):
            out["username"] = str(raw["username"])
        if raw.get("password"):
            out["password"] = str(raw["password"])
        return out
    text = str(raw).strip()
    if not text:
        return None
    if "://" not in text:
        text = f"http://{text}"
    parts = urlsplit(text)
    if not parts.hostname:
        raise SystemExit(f"Invalid proxy URL: {raw!r}")
    netloc = parts.hostname if parts.port is None else f"{parts.hostname}:{parts.port}"
    proxy: dict[str, str] = {"server": urlunsplit((parts.scheme, netloc, "", "", ""))}
    if parts.username is not None:
        proxy["username"] = parts.username
    if parts.password is not None:
        proxy["password"] = parts.password
    return proxy


def _load_groups_source(groups_list: list | None, groups_file: str | pathlib.Path | None) -> list[str]:
    """Combine inline groups list and newline-delimited groups_file, preserving order without duplicates."""
    seen: set[str] = set()
    urls: list[str] = []

    def _add(item: object) -> None:
        if not isinstance(item, str):
            return
        u = item.strip()
        if not u or u.startswith("#") or u in seen:
            return
        seen.add(u)
        urls.append(u)

    for g in groups_list or []:
        _add(g)

    if groups_file:
        p = pathlib.Path(str(groups_file))
        path = p if p.is_absolute() else (ROOT / p)
        if not path.exists():
            raise SystemExit(f"groups_file not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            # Allow inline comments only after whitespace
            cleaned = line.split(" #", 1)[0].strip()
            _add(cleaned)

    return urls


def load_config(require_groups: bool = True, require_destination: bool | None = None) -> dict:
    load_env()
    if not CONFIG_PATH.exists():
        raise SystemExit(
            "config.yaml is missing. Run: cp config.example.yaml config.yaml, then fill in your group URL."
        )
    cfg = _merge(DEFAULTS, yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {})
    cfg["groups"] = _load_groups_source(cfg.get("groups"), cfg.get("groups_file"))

    if require_destination is None:
        require_destination = require_groups

    agents = get_agents(cfg)
    has_any_groups = bool(cfg["groups"]) or any(bool(a.get("groups")) for a in agents.values())
    if require_groups:
        all_urls = list(cfg["groups"]) + [u for a in agents.values() for u in (a.get("groups") or [])]
        if not has_any_groups or any("YOUR_GROUP" in g for g in all_urls):
            raise SystemExit("Set at least one real group URL under 'groups' or 'groups_file' in config.yaml.")

    if require_destination:
        if not cfg.get("destination") or "YOUR_CITY" in cfg["destination"]:
            raise SystemExit("Set 'destination' in config.yaml (the place visitors are coming to).")

    cfg["post"]["auto_post_min_confidence"] = _validate_confidence(cfg["post"]["auto_post_min_confidence"])
    parse_proxy(cfg.get("proxy"))
    for path in (DATA, DEBUG_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)
    return cfg


def get_profile_dir(agent_id: str | None = None) -> pathlib.Path:
    """Return the profile directory for a specific agent or default."""
    if not agent_id or agent_id == "default":
        if PROFILE_DIR.exists() and not (PROFILES_DIR / "default").exists():
            return PROFILE_DIR
        return PROFILES_DIR / "default"
    return PROFILES_DIR / agent_id


def expand_agents_to_count(cfg: dict, count: int) -> dict:
    """Return a copy of cfg containing `count` agents (creating agent_2..agent_N if needed)."""
    if count < 1:
        raise SystemExit("Agent count must be at least 1.")
    out = copy.deepcopy(cfg)
    existing = dict(out.get("agents") or {})
    if not existing:
        existing["agent_1"] = {
            "name": "Agent 1",
            "persona": out.get("persona", DEFAULTS["persona"]),
            "knowledge_file": "knowledge.md",
            "browser_channel": out.get("browser_channel", "chrome"),
        }

    ids = list(existing.keys())
    if len(ids) >= count:
        selected = {aid: existing[aid] for aid in ids[:count]}
    else:
        selected = dict(existing)
        template = copy.deepcopy(existing[ids[0]])
        idx = 1
        while len(selected) < count:
            aid = f"agent_{idx}"
            if aid not in selected:
                entry = copy.deepcopy(template)
                entry["name"] = f"Agent {idx}"
                selected[aid] = entry
            idx += 1

    out["agents"] = selected
    return out


def get_agents(cfg: dict, active_ids: list[str] | None = None) -> dict[str, dict]:
    """Return mapping of agent_id -> merged agent config (with sharded groups if shared)."""
    configured_agents = cfg.get("agents")
    if isinstance(configured_agents, dict) and configured_agents:
        agent_ids = list(active_ids) if active_ids else list(configured_agents.keys())
        return {aid: get_agent_config(cfg, aid, agent_ids=agent_ids) for aid in agent_ids if aid in configured_agents}
    return {"default": get_agent_config(cfg, "default", agent_ids=["default"])}


def get_agent_config(cfg: dict, agent_id: str, agent_ids: list[str] | None = None) -> dict:
    """Merge agent-specific settings with global configuration and resolve group assignment."""
    base = copy.deepcopy(cfg)
    configured_agents = base.get("agents") or {}
    agent_overrides = configured_agents.get(agent_id) or {}

    scan_cfg = _merge(base.get("scan", {}), agent_overrides.get("scan") or {})
    post_cfg = _merge(base.get("post", {}), agent_overrides.get("post") or {})
    post_cfg["auto_post_min_confidence"] = _validate_confidence(
        post_cfg.get("auto_post_min_confidence", "high"),
        context=f"agents.{agent_id}.post.auto_post_min_confidence",
    )

    # Resolve groups: explicit per-agent groups/groups_file take precedence;
    # otherwise shard global groups evenly across agents that share the global pool.
    if agent_overrides.get("groups") or agent_overrides.get("groups_file"):
        resolved_groups = _load_groups_source(agent_overrides.get("groups"), agent_overrides.get("groups_file"))
    else:
        global_groups = _load_groups_source(base.get("groups"), base.get("groups_file"))
        all_ids = agent_ids or list(configured_agents.keys()) or [agent_id]
        shared_ids = [
            aid for aid in all_ids
            if not ((configured_agents.get(aid) or {}).get("groups") or (configured_agents.get(aid) or {}).get("groups_file"))
        ]
        if scan_cfg.get("shard_groups", True) and len(shared_ids) > 1 and agent_id in shared_ids:
            idx = shared_ids.index(agent_id)
            resolved_groups = global_groups[idx :: len(shared_ids)]
        else:
            resolved_groups = global_groups

    raw_proxy = agent_overrides.get("proxy", base.get("proxy", ""))

    return {
        "agent_id": agent_id,
        "name": agent_overrides.get("name", agent_id),
        "persona": agent_overrides.get("persona", base.get("persona")),
        "destination": base.get("destination", ""),
        "groups": resolved_groups,
        "browser_channel": agent_overrides.get("browser_channel", base.get("browser_channel", "chrome")),
        "proxy": parse_proxy(raw_proxy),
        "knowledge_file": agent_overrides.get("knowledge_file", "knowledge.md"),
        "scan": scan_cfg,
        "post": post_cfg,
        "llm": _merge(base.get("llm", {}), agent_overrides.get("llm") or {}),
        "collaboration": _merge({
            "min_delay_after_primary_mins": 15,
            "allow_like": True,
            "allow_reply": True,
            "allow_like_and_reply": True,
            "allow_better_comment": True,
        }, agent_overrides.get("collaboration") or {}),
    }


def load_knowledge(knowledge_file: str | pathlib.Path | None = None) -> str:
    path = KNOWLEDGE_PATH
    if knowledge_file:
        p = pathlib.Path(knowledge_file)
        path = p if p.is_absolute() else (ROOT / p)
    if not path.exists():
        if path != KNOWLEDGE_PATH and KNOWLEDGE_PATH.exists():
            return KNOWLEDGE_PATH.read_text(encoding="utf-8").strip() or "(no local notes yet)"
        return "(no local notes yet)"
    text = path.read_text(encoding="utf-8").strip()
    return text or "(no local notes yet)"
