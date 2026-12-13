"""Local web dashboard for live comment monitoring, group management, website link settings, and self-training."""
from __future__ import annotations

from collections import deque
import datetime as dt
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .config import (
    CONFIG_PATH,
    DATA,
    DB_PATH,
    DEFAULTS,
    ROOT,
    TRAINING_DATASET_PATH,
    _merge,
    add_group_urls,
    expand_agents_to_count,
    get_agents,
    load_raw_config,
    remove_group_url,
    save_config_patch,
)
from .store import Store


def _resolve_path(raw: str | pathlib.Path | None, fallback: pathlib.Path, base_dir: pathlib.Path = ROOT) -> pathlib.Path:
    if not raw:
        return fallback
    p = pathlib.Path(str(raw))
    return p if p.is_absolute() else (base_dir / p)


def _load_merged_config(config_path: pathlib.Path) -> dict:
    raw = load_raw_config(config_path)
    return _merge(DEFAULTS, raw)


def _export_dataset(store: Store, cfg: dict, base_dir: pathlib.Path) -> tuple[pathlib.Path, int]:
    ds_raw = (cfg.get("training") or {}).get("dataset_path")
    ds_path = _resolve_path(ds_raw, TRAINING_DATASET_PATH, base_dir=base_dir)
    count = store.export_training_jsonl(ds_path, destination=cfg.get("destination") or "Dubai, UAE")
    return ds_path, count


class RunnerManager:
    """Manage a background bot subprocess launched from the Dashboard."""

    def __init__(self, root_dir: pathlib.Path = ROOT):
        self.root_dir = root_dir
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._logs: deque[str] = deque(maxlen=400)
        self._meta: dict = {
            "mode": None,
            "count": 1,
            "workers": 1,
            "minutes": 30,
            "started_at": None,
            "last_exit_code": None,
        }

    def _append_log(self, line: str) -> None:
        ts = dt.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(f"[{ts}] {line.rstrip()}")

    def _pump_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in iter(proc.stdout.readline, ""):
                if line:
                    self._append_log(line)
                if proc.poll() is not None and not line:
                    break
        except Exception as exc:
            self._append_log(f"[runner error] {exc!r}")
        finally:
            code = proc.poll()
            with self._lock:
                self._meta["last_exit_code"] = code
            self._append_log(f"Process exited with code {code}")

    def start(self, mode: str = "loop", count: int = 1, workers: int = 1, minutes: int = 30) -> dict:
        if mode not in ("loop", "run", "scan", "post"):
            raise ValueError(f"Unsupported mode: {mode}")
        with self._lock:
            if self._proc and self._proc.poll() is None:
                raise RuntimeError("Agent runner is already running. Stop it first.")

            cmd = [
                sys.executable,
                str(self.root_dir / "bot.py"),
                mode,
                "--count", str(max(1, int(count))),
                "--workers", str(max(1, int(workers))),
            ]
            if mode == "loop":
                cmd.extend(["--minutes", str(max(1, int(minutes)))])

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            proc = subprocess.Popen(
                cmd,
                cwd=str(self.root_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            self._proc = proc
            self._logs.clear()
            self._meta = {
                "mode": mode,
                "count": max(1, int(count)),
                "workers": max(1, int(workers)),
                "minutes": max(1, int(minutes)),
                "started_at": dt.datetime.now().isoformat(timespec="seconds"),
                "last_exit_code": None,
            }
            self._reader = threading.Thread(target=self._pump_output, args=(proc,), daemon=True)
            self._reader.start()
        self._append_log(f"Started: {' '.join(cmd)}")
        return self.status()

    def stop(self) -> dict:
        proc = None
        with self._lock:
            proc = self._proc
        if proc and proc.poll() is None:
            self._append_log("Stopping agent runner...")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        return self.status()

    def status(self) -> dict:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            pid = self._proc.pid if running and self._proc else None
            exit_code = None if running else (self._proc.poll() if self._proc else self._meta.get("last_exit_code"))
            return {
                "running": running,
                "pid": pid,
                "mode": self._meta.get("mode"),
                "count": self._meta.get("count", 1),
                "workers": self._meta.get("workers", 1),
                "minutes": self._meta.get("minutes", 30),
                "started_at": self._meta.get("started_at"),
                "last_exit_code": exit_code,
                "logs": list(self._logs),
            }


def _sanitized_config(cfg: dict) -> dict:
    return {
        "destination": cfg.get("destination", ""),
        "persona": cfg.get("persona", ""),
        "promotion": copy_dict(cfg.get("promotion") or DEFAULTS["promotion"]),
        "post": copy_dict(cfg.get("post") or DEFAULTS["post"]),
        "scan": copy_dict(cfg.get("scan") or DEFAULTS["scan"]),
        "training": copy_dict(cfg.get("training") or DEFAULTS["training"]),
        "llm": {
            "provider": (cfg.get("llm") or {}).get("provider", "qwen"),
            "model": (cfg.get("llm") or {}).get("model", ""),
            "base_url": (cfg.get("llm") or {}).get("base_url", ""),
            "max_reply_words": (cfg.get("llm") or {}).get("max_reply_words", 40),
        },
        "groups_file": cfg.get("groups_file", ""),
        "configured_agents": list((cfg.get("agents") or {}).keys()) or ["agent_1"],
    }


def copy_dict(data: dict) -> dict:
    return json.loads(json.dumps(data))


def _resolve_active_groups(cfg: dict, base_dir: pathlib.Path) -> list[str]:
    from .config import _load_groups_source

    gf = cfg.get("groups_file")
    gf_path = _resolve_path(gf, base_dir / str(gf), base_dir=base_dir) if gf else None
    if gf_path and not gf_path.exists():
        gf_path = None
    return _load_groups_source(cfg.get("groups"), gf_path)


def _group_shard_map(cfg: dict, count: int | None = None, base_dir: pathlib.Path = ROOT) -> tuple[dict[str, dict], dict[str, list[str]], list[str]]:
    working = json.loads(json.dumps(cfg))
    all_groups = _resolve_active_groups(working, base_dir)
    working["groups"] = all_groups
    working["groups_file"] = ""
    if count and count >= 1:
        working = expand_agents_to_count(working, count)
    agents = get_agents(working)
    by_group: dict[str, list[str]] = {}
    for aid, acfg in agents.items():
        for g in acfg.get("groups") or []:
            by_group.setdefault(g.rstrip("/"), []).append(aid)
    return agents, by_group, all_groups


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the SPA and JSON APIs."""

    server_version = "FbBotDashboard/1.0"

    def __init__(
        self,
        *args,
        db_path: pathlib.Path = DB_PATH,
        config_path: pathlib.Path = CONFIG_PATH,
        runner: RunnerManager | None = None,
        **kwargs,
    ):
        self.db_path = pathlib.Path(db_path)
        self.config_path = pathlib.Path(config_path)
        self.base_dir = self.config_path.parent
        self.runner = runner or RunnerManager(self.base_dir)
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-poll HTTP request logs in stdout
        return

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}")
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _with_store(self) -> Store:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return Store(self.db_path)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                return self._send_html(DASHBOARD_HTML)

            if parsed.path == "/api/overview":
                cfg = _load_merged_config(self.config_path)
                raw_cnt = qs.get("count", [None])[0]
                count = int(raw_cnt) if raw_cnt and raw_cnt.isdigit() else None
                agents, shard_map, all_groups = _group_shard_map(cfg, count=count, base_dir=self.base_dir)
                with self._with_store() as store:
                    summary = store.dashboard_summary(agents)
                    gstats = store.group_stats(all_groups)
                for item in gstats:
                    item["agents"] = shard_map.get(item["group_url"].rstrip("/"), [])
                return self._send_json({
                    "summary": summary,
                    "config": _sanitized_config(cfg),
                    "groups": gstats,
                    "runner": self.runner.status(),
                })

            if parsed.path == "/api/actions":
                status = qs.get("status", ["all"])[0]
                agent_id = qs.get("agent_id", ["all"])[0]
                search = qs.get("search", [""])[0]
                limit = int(qs.get("limit", ["120"])[0])
                with self._with_store() as store:
                    items = store.list_actions_detailed(status=status, agent_id=agent_id, search=search, limit=limit)
                return self._send_json({"actions": items})

            if parsed.path == "/api/posts":
                status = qs.get("status", ["all"])[0]
                search = qs.get("search", [""])[0]
                limit = int(qs.get("limit", ["120"])[0])
                with self._with_store() as store:
                    items = store.list_posts_detailed(status=status, search=search, limit=limit)
                return self._send_json({"posts": items})

            if parsed.path == "/api/groups":
                cfg = _load_merged_config(self.config_path)
                raw_cnt = qs.get("count", [None])[0]
                count = int(raw_cnt) if raw_cnt and raw_cnt.isdigit() else None
                _, shard_map, all_groups = _group_shard_map(cfg, count=count, base_dir=self.base_dir)
                with self._with_store() as store:
                    gstats = store.group_stats(all_groups)
                for item in gstats:
                    item["agents"] = shard_map.get(item["group_url"].rstrip("/"), [])
                return self._send_json({"groups": gstats})

            if parsed.path == "/api/training":
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    stats = store.training_stats()
                    examples = store.list_training_examples(limit=150)
                    ds_path, exported = _export_dataset(store, cfg, self.base_dir)
                return self._send_json({
                    "stats": stats,
                    "examples": examples,
                    "dataset_path": str(ds_path),
                    "exported_count": exported,
                    "modelfile_hint": _build_modelfile_preview(cfg, examples),
                })

            if parsed.path == "/api/training/export.jsonl":
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    ds_path, _ = _export_dataset(store, cfg, self.base_dir)
                data = ds_path.read_bytes() if ds_path.exists() else b""
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="training_dataset.jsonl"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/logs":
                return self._send_json(self.runner.status())

            return self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        try:
            body = self._read_json()

            if parsed.path == "/api/groups/add":
                raw_urls = body.get("urls", [])
                if isinstance(raw_urls, str):
                    urls = raw_urls.splitlines()
                elif isinstance(raw_urls, list):
                    urls = [str(u) for u in raw_urls]
                else:
                    raise ValueError("'urls' must be a newline-separated string or list.")
                agent_id = (body.get("agent_id") or "").strip() or None
                res = add_group_urls(urls, agent_id=agent_id, config_path=self.config_path)
                return self._send_json(res)

            if parsed.path == "/api/groups/remove":
                target = str(body.get("url") or "").strip()
                removed = remove_group_url(target, config_path=self.config_path)
                cfg = _load_merged_config(self.config_path)
                return self._send_json({"removed": removed, "groups": _resolve_active_groups(cfg, self.base_dir)})

            if parsed.path == "/api/settings":
                patch: dict = {}
                if "destination" in body:
                    patch["destination"] = str(body["destination"]).strip()
                if "persona" in body:
                    patch["persona"] = str(body["persona"]).strip()
                if isinstance(body.get("promotion"), dict):
                    p = body["promotion"]
                    inc = str(p.get("include_link", "always")).strip().lower()
                    if inc not in ("always", "natural", "off"):
                        raise ValueError("include_link must be always, natural, or off.")
                    patch["promotion"] = {
                        "website_url": str(p.get("website_url", "")).strip(),
                        "website_name": str(p.get("website_name", "")).strip(),
                        "include_link": inc,
                        "tourism_mode": bool(p.get("tourism_mode", True)),
                    }
                if isinstance(body.get("post"), dict):
                    po = body["post"]
                    conf = str(po.get("auto_post_min_confidence", "low")).strip().lower()
                    if conf not in ("high", "medium", "low"):
                        raise ValueError("auto_post_min_confidence must be high, medium, or low.")
                    patch["post"] = {
                        "auto_post": bool(po.get("auto_post", True)),
                        "auto_post_min_confidence": conf,
                        "max_per_run": max(1, int(po.get("max_per_run", 10))),
                        "max_per_day": max(1, int(po.get("max_per_day", 25))),
                        "min_delay_seconds": max(5, int(po.get("min_delay_seconds", 60))),
                        "max_delay_seconds": max(5, int(po.get("max_delay_seconds", 180))),
                    }
                if isinstance(body.get("scan"), dict):
                    sc = body["scan"]
                    patch["scan"] = {
                        "scrolls": max(1, int(sc.get("scrolls", 5))),
                        "max_post_age_hours": max(1, int(sc.get("max_post_age_hours", 48))),
                        "headless": bool(sc.get("headless", False)),
                        "max_parallel_agents": max(1, int(sc.get("max_parallel_agents", 2))),
                    }
                if isinstance(body.get("training"), dict):
                    tr = body["training"]
                    patch["training"] = {
                        "enabled": bool(tr.get("enabled", True)),
                        "auto_capture": bool(tr.get("auto_capture", True)),
                    }
                updated = save_config_patch(patch, config_path=self.config_path)
                return self._send_json({"saved": True, "config": _sanitized_config(updated)})

            if parsed.path == "/api/actions/rate":
                action_id = int(body["action_id"])
                rating = str(body.get("rating") or "good").strip().lower()
                edited_reply = body.get("edited_reply")
                note = str(body.get("feedback_note") or "").strip()
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    res = store.rate_action_training(action_id, rating, edited_reply=edited_reply, feedback_note=note)
                    _export_dataset(store, cfg, self.base_dir)
                return self._send_json(res)

            if parsed.path == "/api/actions/bulk":
                decision = str(body.get("decision") or "").strip().lower()
                with self._with_store() as store:
                    if decision == "approve_all":
                        cnt = store.approve_all_pending()
                    elif decision == "skip_all":
                        cnt = store.skip_all_pending()
                    else:
                        raise ValueError("decision must be approve_all or skip_all.")
                return self._send_json({"updated": cnt})

            if parsed.path == "/api/training/add":
                post_text = str(body.get("post_text") or "").strip()
                reply_text = str(body.get("reply_text") or "").strip()
                rating = str(body.get("rating") or "good").strip().lower()
                note = str(body.get("feedback_note") or "").strip()
                if not post_text or not reply_text:
                    raise ValueError("Both post_text and reply_text are required.")
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    ex_id = store.record_training_example(
                        post_text=post_text,
                        reply_text=reply_text,
                        rating=rating,
                        source="manual" if rating != "bad" else "user_bad",
                        feedback_note=note,
                    )
                    _export_dataset(store, cfg, self.base_dir)
                return self._send_json({"example_id": ex_id})

            if parsed.path == "/api/training/update":
                example_id = int(body["example_id"])
                rating = str(body.get("rating") or "good").strip().lower()
                reply_text = body.get("reply_text")
                note = body.get("feedback_note")
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    store.set_training_rating(example_id, rating, reply_text=reply_text, feedback_note=note)
                    _export_dataset(store, cfg, self.base_dir)
                return self._send_json({"updated": True})

            if parsed.path == "/api/training/delete":
                example_id = int(body["example_id"])
                cfg = _load_merged_config(self.config_path)
                with self._with_store() as store:
                    store.delete_training_example(example_id)
                    _export_dataset(store, cfg, self.base_dir)
                return self._send_json({"deleted": True})

            if parsed.path == "/api/runner/start":
                mode = str(body.get("mode") or "loop").strip().lower()
                count = int(body.get("count") or 1)
                workers = int(body.get("workers") or 1)
                minutes = int(body.get("minutes") or 30)
                st = self.runner.start(mode=mode, count=count, workers=workers, minutes=minutes)
                return self._send_json(st)

            if parsed.path == "/api/runner/stop":
                return self._send_json(self.runner.stop())

            return self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def _build_modelfile_preview(cfg: dict, examples: list[dict]) -> str:
    base_model = (cfg.get("llm") or {}).get("model") or "qwen2.5:7b"
    dest = cfg.get("destination") or "Dubai, UAE"
    website_url = (cfg.get("promotion") or {}).get("website_url") or ""
    lines = [
        f"FROM {base_model}",
        'SYSTEM """',
        f"You are a helpful tourism assistant in {dest}. Reply warmly to tourism posts in 1-2 short sentences.",
    ]
    if website_url:
        lines.append(f"Always include helpful tourism website link at the end: {website_url}")
    lines.append('"""')
    for ex in examples[:6]:
        if ex.get("rating") in ("good", "edited"):
            p = (ex.get("post_text") or "").replace('"', '\\"')[:160]
            r = (ex.get("reply_text") or "").replace('"', '\\"')[:220]
            lines.append(f'MESSAGE user "{p}"')
            lines.append(f'MESSAGE assistant "{r}"')
    return "\n".join(lines)


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: pathlib.Path = DB_PATH,
    config_path: pathlib.Path = CONFIG_PATH,
    runner: RunnerManager | None = None,
) -> ThreadingHTTPServer:
    handler_cls = partial(
        DashboardHandler,
        db_path=pathlib.Path(db_path),
        config_path=pathlib.Path(config_path),
        runner=runner or RunnerManager(pathlib.Path(config_path).parent),
    )
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8080,
    open_browser: bool = True,
    db_path: pathlib.Path = DB_PATH,
    config_path: pathlib.Path = CONFIG_PATH,
) -> None:
    runner = RunnerManager(pathlib.Path(config_path).parent)
    server = create_dashboard_server(
        host=host,
        port=port,
        db_path=db_path,
        config_path=config_path,
        runner=runner,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"FB Bot Dashboard running at {url}")
    print("Press Ctrl+C to stop the dashboard server.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard...")
    finally:
        runner.stop()
        server.shutdown()
        server.server_close()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FB Tourism Agent Dashboard</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel2: #162032;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 18px 20px 48px; }
  .topbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px; margin-bottom: 16px; }
  .title h1 { margin: 0; font-size: 22px; display: flex; align-items: center; gap: 10px; }
  .subtitle { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: var(--panel); border: 1px solid var(--border); padding: 10px 12px; border-radius: 10px; }
  .controls label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 4px; }
  input, select, textarea { background: #0b1220; color: var(--text); border: 1px solid var(--border); border-radius: 7px; padding: 7px 10px; font-size: 13px; }
  input[type="number"] { width: 68px; }
  button { border: none; border-radius: 7px; padding: 8px 13px; font-size: 13px; font-weight: 600; cursor: pointer; color: #fff; background: #3b82f6; }
  button:hover { filter: brightness(1.08); }
  button.green { background: #16a34a; }
  button.red { background: #dc2626; }
  button.amber { background: #d97706; }
  button.slate { background: #334155; }
  button.sm { padding: 5px 9px; font-size: 12px; }
  .banner { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.55); border-radius: 10px; padding: 12px 14px; margin-bottom: 16px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .banner.hidden { display: none; }
  .banner .quick-link { display: flex; gap: 8px; align-items: center; flex: 1; min-width: 280px; justify-content: flex-end; }
  .banner input { min-width: 260px; flex: 1; max-width: 380px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card .k { font-size: 12px; color: var(--muted); }
  .card .v { font-size: 26px; font-weight: 700; margin-top: 4px; }
  .card .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; text-transform: uppercase; }
  .pill.posted { background: rgba(34,197,94,.2); color: #4ade80; }
  .pill.approved { background: rgba(56,189,248,.2); color: #38bdf8; }
  .pill.pending { background: rgba(245,158,11,.2); color: #fbbf24; }
  .pill.failed, .pill.unverified { background: rgba(239,68,68,.2); color: #f87171; }
  .pill.ignored, .pill.skipped { background: rgba(148,163,184,.18); color: #cbd5e1; }
  .pill.running { background: rgba(34,197,94,.22); color: #4ade80; }
  .pill.stopped { background: rgba(148,163,184,.18); color: #cbd5e1; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
  .tab { background: var(--panel2); color: var(--muted); border: 1px solid var(--border); }
  .tab.active { background: #1d4ed8; color: #fff; border-color: #2563eb; }
  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .hidden { display: none; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  .row-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; align-items: center; }
  .feed-item { background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px; margin-bottom: 10px; }
  .feed-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 8px; font-size: 12px; color: var(--muted); }
  .post-box { font-size: 13px; color: #cbd5e1; background: rgba(15,23,42,.55); padding: 8px 10px; border-radius: 6px; margin-bottom: 8px; white-space: pre-wrap; }
  .comment-box { font-size: 14px; color: #f8fafc; background: rgba(34,197,94,.08); border-left: 3px solid var(--green); padding: 8px 10px; border-radius: 5px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-size: 12px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
  .field { margin-bottom: 12px; }
  .field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
  .field input[type="text"], .field input[type="url"], .field select, .field textarea { width: 100%; }
  .logbox { background: #050a14; color: #a7f3d0; font-family: ui-monospace, Consolas, monospace; font-size: 12px; padding: 12px; border-radius: 8px; border: 1px solid var(--border); height: 380px; overflow-y: auto; white-space: pre-wrap; }
  .toast { position: fixed; right: 20px; bottom: 20px; background: #0f172a; border: 1px solid var(--accent); padding: 10px 14px; border-radius: 8px; font-size: 13px; z-index: 99; box-shadow: 0 10px 25px rgba(0,0,0,.45); }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="title">
      <h1>FB Tourism Agent Dashboard <span id="runnerBadge" class="pill stopped">STOPPED</span></h1>
      <div class="subtitle" id="subInfo">Loading config &amp; database...</div>
    </div>
    <div class="controls">
      <label>Agents <input type="number" id="runCount" min="1" value="1"></label>
      <label>Workers <input type="number" id="runWorkers" min="1" value="1"></label>
      <label>Loop (min) <input type="number" id="runMinutes" min="1" value="30"></label>
      <button class="green" onclick="startRunner('loop')">Start Auto Loop</button>
      <button onclick="startRunner('run')">Run 1 Cycle</button>
      <button class="red" onclick="stopRunner()">Stop</button>
      <label style="margin-left:6px;"><input type="checkbox" id="autoRefresh" checked> Live 5s</label>
    </div>
  </div>

  <div id="websiteBanner" class="banner hidden">
    <div>
      <strong>Website Link Set Nahi Hai:</strong> Apni tourism website ka link daal dein taake har comment mein add ho sake.
    </div>
    <div class="quick-link">
      <input type="url" id="bannerWebsiteUrl" placeholder="https://your-tourism-site.com">
      <button class="amber" onclick="saveQuickWebsite()">Save Link</button>
    </div>
  </div>

  <div class="cards" id="summaryCards"></div>
  <div id="agentBar" style="margin-bottom:14px;"></div>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('activity', this)">Commented &amp; Live Queue</button>
    <button class="tab" onclick="switchTab('posts', this)">All Scanned Posts</button>
    <button class="tab" onclick="switchTab('groups', this)">Groups Manager (+ Add)</button>
    <button class="tab" onclick="switchTab('training', this)">Self-Training Brain</button>
    <button class="tab" onclick="switchTab('settings', this)">Website Link &amp; Settings</button>
    <button class="tab" onclick="switchTab('logs', this)">Live Logs</button>
  </div>

  <div id="tab-activity" class="panel">
    <div class="toolbar">
      <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
        <select id="actStatusFilter" onchange="loadActions()">
          <option value="all">All Actions</option>
          <option value="executed">Posted / Live</option>
          <option value="approved">Auto-Approved Queue</option>
          <option value="pending">Pending Review</option>
          <option value="failed">Failed</option>
        </select>
        <input type="text" id="actSearch" placeholder="Search post or comment..." oninput="loadActions()">
      </div>
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <button class="sm green" onclick="bulkPending('approve_all')">Approve All Pending</button>
        <button class="sm slate" onclick="bulkPending('skip_all')">Skip Old Pending</button>
      </div>
    </div>
    <div id="actionsList"></div>
  </div>

  <div id="tab-posts" class="panel hidden">
    <div class="toolbar">
      <div style="display:flex; gap:8px; flex-wrap:wrap;">
        <select id="postStatusFilter" onchange="loadPosts()">
          <option value="all">All Scanned Posts</option>
          <option value="posted">Posted</option>
          <option value="approved">Approved</option>
          <option value="pending">Pending</option>
          <option value="ignored">Ignored</option>
          <option value="failed">Failed</option>
        </select>
        <input type="text" id="postSearch" placeholder="Search scanned posts..." oninput="loadPosts()">
      </div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Status</th>
          <th>Group / Author</th>
          <th>Post</th>
          <th>Comment / Skip Reason</th>
          <th>Time</th>
        </tr>
      </thead>
      <tbody id="postsTableBody"></tbody>
    </table>
  </div>

  <div id="tab-groups" class="panel hidden">
    <div class="grid-2">
      <div>
        <h3 style="margin-top:0;">Naye Facebook Groups Add Karein</h3>
        <p style="font-size:13px; color:var(--muted);">Jo bhi naya tourism group join karein, uska link yahan paste karke Add kar dein. Agli scan cycle mein agent khud usko cover kar lega.</p>
        <div class="field">
          <label>Group URLs (ek line mein ek link)</label>
          <textarea id="newGroupUrls" rows="6" placeholder="https://www.facebook.com/groups/123456789/&#10;https://www.facebook.com/share/g/AbCdEfGh/"></textarea>
        </div>
        <button class="green" onclick="addGroups()">+ Add Groups</button>
      </div>
      <div>
        <h3 style="margin-top:0;">Configured Groups (<span id="groupsCount">0</span>)</h3>
        <table>
          <thead>
            <tr>
              <th>Group Link</th>
              <th>Agent</th>
              <th>Scanned / Posted</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="groupsTableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div id="tab-training" class="panel hidden">
    <div class="grid-2" style="margin-bottom:16px;">
      <div>
        <h3 style="margin-top:0;">Agent Ko Naya Example Sikhayein</h3>
        <p style="font-size:13px; color:var(--muted);">Har live comment khud DB mein save hota hai. Yahan aap khud bhi Q&amp;A examples add kar sakte hain aur niche JSONL dataset export kar sakte hain.</p>
        <div class="field">
          <label>Sample Facebook Post</label>
          <textarea id="trainPost" rows="3" placeholder="Hi everyone, looking for desert safari and city tour in Dubai next week..."></textarea>
        </div>
        <div class="field">
          <label>Ideal Reply (including website link)</label>
          <textarea id="trainReply" rows="3" placeholder="Evening desert safari with pickup starts around 3-4 PM, and book Burj Khalifa early. Explore packages at https://your-site.com"></textarea>
        </div>
        <div class="field">
          <label>Type &amp; Note</label>
          <div style="display:flex; gap:8px;">
            <select id="trainRating" style="width:160px;">
              <option value="good">Good Example (Learn)</option>
              <option value="bad">Avoid Mistake (Don't do)</option>
            </select>
            <input type="text" id="trainNote" placeholder="Short note (optional)">
          </div>
        </div>
        <button class="green" onclick="addTrainingExample()">Save Training Example</button>
      </div>
      <div>
        <h3 style="margin-top:0;">Continuous Learning Stats</h3>
        <div id="trainingStatsBox" style="font-size:13px; line-height:1.7; margin-bottom:10px;"></div>
        <a href="/api/training/export.jsonl" style="display:inline-block; background:#3b82f6; color:#fff; padding:8px 12px; border-radius:7px; font-weight:600; font-size:13px;">Download training_dataset.jsonl</a>
        <div class="field" style="margin-top:12px;">
          <label>Ollama Custom Modelfile Preview (optional fine-tune template)</label>
          <textarea id="modelfilePreview" rows="6" readonly></textarea>
        </div>
      </div>
    </div>
    <h3>Learned Examples &amp; Feedback History</h3>
    <table>
      <thead>
        <tr>
          <th>Rating / Source</th>
          <th>Post</th>
          <th>Learned Reply / Avoid Pattern</th>
          <th>Actions</th>
        </tr>
      </thead>
      <tbody id="trainingTableBody"></tbody>
    </table>
  </div>

  <div id="tab-settings" class="panel hidden">
    <div class="grid-2">
      <div>
        <h3 style="margin-top:0;">Tourism Website Link &amp; Auto-Targeting</h3>
        <div class="field">
          <label>Tourism Website URL</label>
          <input type="url" id="setWebsiteUrl" placeholder="https://your-tourism-website.com">
        </div>
        <div class="field">
          <label>Website / Brand Name (optional)</label>
          <input type="text" id="setWebsiteName" placeholder="Dubai Tours">
        </div>
        <div class="field">
          <label>Website Link Mode</label>
          <select id="setIncludeLink">
            <option value="always">Always include website link in every tourism comment</option>
            <option value="natural">Include naturally when helpful</option>
            <option value="off">Do not add link</option>
          </select>
        </div>
        <div class="field">
          <label><input type="checkbox" id="setTourismMode"> Tourism Mode (Comment on all tourism/travel related posts)</label>
        </div>
        <div class="field">
          <label>Destination Context</label>
          <input type="text" id="setDestination" placeholder="Dubai, UAE">
        </div>
      </div>
      <div>
        <h3 style="margin-top:0;">Auto-Post (No Approval) &amp; Rate Limits</h3>
        <div class="field">
          <label><input type="checkbox" id="setAutoPost"> Auto-Post WITHOUT manual approval (approval na le)</label>
        </div>
        <div class="field">
          <label>Minimum Confidence for Auto-Post</label>
          <select id="setConfidence">
            <option value="low">low (comment on all matched tourism posts)</option>
            <option value="medium">medium</option>
            <option value="high">high</option>
          </select>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
          <div class="field"><label>Max Per Run</label><input type="number" id="setMaxPerRun" min="1" style="width:100%;"></div>
          <div class="field"><label>Max Per Day (per agent)</label><input type="number" id="setMaxPerDay" min="1" style="width:100%;"></div>
          <div class="field"><label>Min Delay (sec)</label><input type="number" id="setMinDelay" min="5" style="width:100%;"></div>
          <div class="field"><label>Max Delay (sec)</label><input type="number" id="setMaxDelay" min="5" style="width:100%;"></div>
          <div class="field"><label>Scrolls Per Group</label><input type="number" id="setScrolls" min="1" style="width:100%;"></div>
          <div class="field"><label>Max Post Age (hours)</label><input type="number" id="setMaxAge" min="1" style="width:100%;"></div>
        </div>
        <div class="field">
          <label><input type="checkbox" id="setHeadless"> Run Chrome Headless (background, no visible window)</label>
        </div>
        <div class="field">
          <label><input type="checkbox" id="setTrainAuto" checked> Continuous Training (auto-capture posted comments &amp; apply feedback)</label>
        </div>
      </div>
    </div>
    <button class="green" onclick="saveSettings()">Save All Settings</button>
  </div>

  <div id="tab-logs" class="panel hidden">
    <div class="toolbar">
      <h3 style="margin:0;">Live Bot Runner Logs</h3>
      <button class="sm slate" onclick="loadOverview()">Refresh Logs</button>
    </div>
    <div id="logsBox" class="logbox">No logs yet. Click "Start Auto Loop" or "Run 1 Cycle" above.</div>
  </div>
</div>

<div id="toast" class="toast hidden"></div>

<script>
let currentTab = 'activity';
let lastConfig = null;
let settingsDirty = false;
let runnerInputsInit = false;
let actionsById = new Map();
let currentGroups = [];

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  setTimeout(() => el.classList.add('hidden'), 3500);
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || 'Request failed');
  return data;
}

function switchTab(name, btn) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (btn) btn.classList.add('active');
  ['activity', 'posts', 'groups', 'training', 'settings', 'logs'].forEach(id => {
    document.getElementById('tab-' + id).classList.toggle('hidden', id !== name);
  });
  if (name === 'activity') loadActions();
  if (name === 'posts') loadPosts();
  if (name === 'training') loadTraining();
}

function renderSummary(data) {
  const s = data.summary;
  const cfg = data.config;
  const runner = data.runner;
  lastConfig = cfg;

  const badge = document.getElementById('runnerBadge');
  badge.textContent = runner.running ? `RUNNING (${runner.mode})` : 'STOPPED';
  badge.className = 'pill ' + (runner.running ? 'running' : 'stopped');
  if (!runnerInputsInit && cfg.configured_agents) {
    document.getElementById('runCount').value = cfg.configured_agents.length || 1;
    document.getElementById('runWorkers').value = Math.min(cfg.configured_agents.length || 1, (cfg.scan && cfg.scan.max_parallel_agents) || 2);
    runnerInputsInit = true;
  }

  const website = (cfg.promotion && cfg.promotion.website_url) || '';
  document.getElementById('websiteBanner').classList.toggle('hidden', Boolean(website));
  document.getElementById('subInfo').textContent =
    `Destination: ${cfg.destination || 'Not set'} | LLM: ${cfg.llm.provider}/${cfg.llm.model || 'default'} | Auto-Post: ${cfg.post.auto_post ? 'ON (No Approval)' : 'OFF'} | Website: ${website || 'Not set'}`;

  const qApproved = (s.actions_by_status && s.actions_by_status.approved) || 0;
  const qPending = (s.actions_by_status && s.actions_by_status.pending) || 0;
  const qFailed = ((s.actions_by_status && s.actions_by_status.failed) || 0) + ((s.actions_by_status && s.actions_by_status.unverified) || 0);
  const tr = s.training || {};

  document.getElementById('summaryCards').innerHTML = `
    <div class="card"><div class="k">Posted Today</div><div class="v" style="color:var(--green)">${s.posted_today}</div><div class="sub">All-time comments: ${s.total_commented_all_time}</div></div>
    <div class="card"><div class="k">Auto Queue / Waiting</div><div class="v" style="color:var(--accent)">${qApproved}</div><div class="sub">Pending review: ${qPending}</div></div>
    <div class="card"><div class="k">Total Scanned Posts</div><div class="v">${s.total_posts}</div><div class="sub">Ignored: ${(s.posts_by_status && s.posts_by_status.ignored) || 0}</div></div>
    <div class="card"><div class="k">Groups Watched</div><div class="v">${data.groups.length}</div><div class="sub">Issues/Failed: ${qFailed}</div></div>
    <div class="card"><div class="k">Training Examples</div><div class="v" style="color:var(--purple)">${tr.total || 0}</div><div class="sub">Good/Edited: ${(tr.good||0)+(tr.edited||0)} | Avoid: ${tr.bad||0}</div></div>
  `;

  document.getElementById('agentBar').innerHTML = (s.per_agent || []).map(a =>
    `<span class="card" style="display:inline-block; padding:8px 12px; margin:0 8px 6px 0;">
       <strong>${esc(a.agent_id)}</strong> (${esc(a.name)}) — ${a.groups_count} groups | Today: <strong>${a.posted_today}/${a.max_per_day}</strong> | Ready: ${a.due_now} | Delay wait: ${a.waiting_delay}
     </span>`
  ).join('');

  currentGroups = data.groups || [];
  document.getElementById('groupsCount').textContent = currentGroups.length;
  document.getElementById('groupsTableBody').innerHTML = currentGroups.map((g, idx) => `
    <tr>
      <td><a href="${esc(g.group_url)}" target="_blank">${esc(g.group_url)}</a></td>
      <td>${esc((g.agents || []).join(', ') || '-')}</td>
      <td>${g.posts_seen} seen / <strong style="color:var(--green)">${g.comments_posted}</strong> posted (${g.queued_actions} queued)</td>
      <td><button class="sm red" onclick="removeGroup(${idx})">Remove</button></td>
    </tr>
  `).join('') || '<tr><td colspan="4" style="color:var(--muted)">No groups configured yet.</td></tr>';

  document.getElementById('logsBox').textContent = (runner.logs && runner.logs.length) ? runner.logs.join('\\n') : 'No logs yet.';
  const lb = document.getElementById('logsBox');
  lb.scrollTop = lb.scrollHeight;

  if (!settingsDirty) populateSettings(cfg);
}

function populateSettings(cfg) {
  const promo = cfg.promotion || {};
  const post = cfg.post || {};
  const scan = cfg.scan || {};
  const tr = cfg.training || {};
  document.getElementById('setWebsiteUrl').value = promo.website_url || '';
  document.getElementById('setWebsiteName').value = promo.website_name || '';
  document.getElementById('setIncludeLink').value = promo.include_link || 'always';
  document.getElementById('setTourismMode').checked = promo.tourism_mode !== false;
  document.getElementById('setDestination').value = cfg.destination || '';
  document.getElementById('setAutoPost').checked = Boolean(post.auto_post);
  document.getElementById('setConfidence').value = post.auto_post_min_confidence || 'low';
  document.getElementById('setMaxPerRun').value = post.max_per_run || 10;
  document.getElementById('setMaxPerDay').value = post.max_per_day || 25;
  document.getElementById('setMinDelay').value = post.min_delay_seconds || 60;
  document.getElementById('setMaxDelay').value = post.max_delay_seconds || 180;
  document.getElementById('setScrolls').value = scan.scrolls || 5;
  document.getElementById('setMaxAge').value = scan.max_post_age_hours || 48;
  document.getElementById('setHeadless').checked = Boolean(scan.headless);
  document.getElementById('setTrainAuto').checked = tr.enabled !== false && tr.auto_capture !== false;
}

document.querySelectorAll('#tab-settings input, #tab-settings select').forEach(el => {
  el.addEventListener('change', () => { settingsDirty = true; });
});

async function loadOverview() {
  const cnt = document.getElementById('runCount').value;
  const data = await api('/api/overview?count=' + encodeURIComponent(cnt || '1'));
  renderSummary(data);
}

async function loadActions() {
  const st = document.getElementById('actStatusFilter').value;
  const q = document.getElementById('actSearch').value;
  const data = await api(`/api/actions?status=${encodeURIComponent(st)}&search=${encodeURIComponent(q)}`);
  const box = document.getElementById('actionsList');
  if (!data.actions.length) {
    box.innerHTML = '<div style="color:var(--muted); padding:14px;">Abhi koi matching comment/action nahi mila.</div>';
    return;
  }
  actionsById = new Map();
  box.innerHTML = data.actions.map(a => {
    actionsById.set(a.action_id, a);
    const trBadge = a.training_rating ? `<span class="pill ${a.training_rating === 'bad' ? 'failed' : 'posted'}">Train: ${esc(a.training_rating)}</span>` : '';
    const timeStr = a.executed_at || a.scheduled_after || a.created_at || '';
    return `
      <div class="feed-item">
        <div class="feed-head">
          <div>
            <span class="pill ${esc(a.status)}">${esc(a.status)}</span>
            <strong>[${esc(a.agent_id)}] ${esc(a.action_type.toUpperCase())}</strong>
            <span>by ${esc(a.author_name || '?')} (${esc(a.approved_by || 'queue')})</span>
            ${trBadge}
          </div>
          <div>
            <span>${esc(timeStr)}</span> &middot;
            <a href="${esc(a.url)}" target="_blank">Open Post &#8599;</a> &middot;
            <a href="${esc(a.group_url)}" target="_blank">Group</a>
          </div>
        </div>
        <div class="post-box">${esc((a.post_text || '').slice(0, 380))}</div>
        <div class="comment-box">${esc(a.content || a.target_comment_text || '(like)')}</div>
        ${a.error ? `<div style="color:var(--red); font-size:12px; margin-top:6px;">Error: ${esc(a.error)}</div>` : ''}
        <div class="row-actions">
          <button class="sm green" onclick="rateAction(${a.action_id}, 'good')">&#128077; Good (Train)</button>
          <button class="sm red" onclick="rateAction(${a.action_id}, 'bad')">&#128078; Avoid (Train)</button>
          <button class="sm slate" onclick="editAndTrain(${a.action_id})">&#9998; Edit &amp; Learn</button>
        </div>
      </div>
    `;
  }).join('');
}

async function loadPosts() {
  const st = document.getElementById('postStatusFilter').value;
  const q = document.getElementById('postSearch').value;
  const data = await api(`/api/posts?status=${encodeURIComponent(st)}&search=${encodeURIComponent(q)}`);
  document.getElementById('postsTableBody').innerHTML = data.posts.map(p => {
    let detail = p.final_comment || p.draft || '';
    if (!detail && p.analysis) {
      try { detail = JSON.parse(p.analysis).skip_reason || ''; } catch (_) {}
    }
    if (!detail && p.error) detail = p.error;
    return `
      <tr>
        <td><span class="pill ${esc(p.status)}">${esc(p.status)}</span></td>
        <td><a href="${esc(p.url)}" target="_blank">${esc(p.author_name || 'Post')} &#8599;</a><div style="font-size:11px; color:var(--muted)">${esc(p.group_url)}</div></td>
        <td>${esc((p.text || '').slice(0, 220))}</td>
        <td>${esc(detail)}</td>
        <td style="font-size:11px; color:var(--muted)">${esc(p.posted_at || p.first_seen || '')}</td>
      </tr>
    `;
  }).join('') || '<tr><td colspan="5" style="color:var(--muted)">No scanned posts found.</td></tr>';
}

async function loadTraining() {
  const data = await api('/api/training');
  const st = data.stats || {};
  document.getElementById('trainingStatsBox').innerHTML =
    `Total Learned Examples: <strong>${st.total || 0}</strong> (Good: ${st.good || 0}, Edited: ${st.edited || 0}, Avoid Rules: ${st.bad || 0})<br>` +
    `Auto-Captured from Live Comments: <strong>${st.auto_captured || 0}</strong> | Human Curated: <strong>${st.manual_or_human || 0}</strong><br>` +
    `Dataset File: <code>${esc(data.dataset_path)}</code> (${data.exported_count} JSONL training lines)`;
  document.getElementById('modelfilePreview').value = data.modelfile_hint || '';
  document.getElementById('trainingTableBody').innerHTML = (data.examples || []).map(ex => `
    <tr>
      <td><span class="pill ${ex.rating === 'bad' ? 'failed' : 'posted'}">${esc(ex.rating)}</span><div style="font-size:11px;color:var(--muted);margin-top:4px;">${esc(ex.source)}</div></td>
      <td>${esc((ex.post_text || '').slice(0, 200))}</td>
      <td>${esc(ex.reply_text || '')}${ex.feedback_note ? `<div style="font-size:11px;color:var(--amber);margin-top:4px;">Note: ${esc(ex.feedback_note)}</div>` : ''}</td>
      <td>
        <button class="sm slate" onclick="toggleTrain(${ex.example_id}, '${ex.rating === 'bad' ? 'good' : 'bad'}')">${ex.rating === 'bad' ? 'Mark Good' : 'Mark Avoid'}</button>
        <button class="sm red" onclick="deleteTrain(${ex.example_id})">Delete</button>
      </td>
    </tr>
  `).join('') || '<tr><td colspan="4" style="color:var(--muted)">No training examples yet.</td></tr>';
}

async function saveQuickWebsite() {
  const url = document.getElementById('bannerWebsiteUrl').value.trim();
  if (!url) return showToast('Website URL enter karein.');
  await api('/api/settings', {
    method: 'POST',
    body: JSON.stringify({
      promotion: {
        website_url: url,
        website_name: (lastConfig && lastConfig.promotion && lastConfig.promotion.website_name) || '',
        include_link: 'always',
        tourism_mode: true,
      },
    }),
  });
  settingsDirty = false;
  showToast('Website link save ho gaya!');
  await loadOverview();
}

async function saveSettings() {
  const payload = {
    destination: document.getElementById('setDestination').value.trim(),
    promotion: {
      website_url: document.getElementById('setWebsiteUrl').value.trim(),
      website_name: document.getElementById('setWebsiteName').value.trim(),
      include_link: document.getElementById('setIncludeLink').value,
      tourism_mode: document.getElementById('setTourismMode').checked,
    },
    post: {
      auto_post: document.getElementById('setAutoPost').checked,
      auto_post_min_confidence: document.getElementById('setConfidence').value,
      max_per_run: Number(document.getElementById('setMaxPerRun').value || 10),
      max_per_day: Number(document.getElementById('setMaxPerDay').value || 25),
      min_delay_seconds: Number(document.getElementById('setMinDelay').value || 60),
      max_delay_seconds: Number(document.getElementById('setMaxDelay').value || 180),
    },
    scan: {
      scrolls: Number(document.getElementById('setScrolls').value || 5),
      max_post_age_hours: Number(document.getElementById('setMaxAge').value || 48),
      headless: document.getElementById('setHeadless').checked,
    },
    training: {
      enabled: document.getElementById('setTrainAuto').checked,
      auto_capture: document.getElementById('setTrainAuto').checked,
    },
  };
  await api('/api/settings', { method: 'POST', body: JSON.stringify(payload) });
  settingsDirty = false;
  showToast('Settings config.yaml mein save ho gayin!');
  await loadOverview();
}

async function addGroups() {
  const raw = document.getElementById('newGroupUrls').value.trim();
  if (!raw) return showToast('Group URL paste karein.');
  const res = await api('/api/groups/add', { method: 'POST', body: JSON.stringify({ urls: raw }) });
  document.getElementById('newGroupUrls').value = '';
  let msg = `Added ${res.added.length} group(s), skipped ${res.skipped.length} duplicate(s).`;
  if (res.invalid && res.invalid.length) msg += ` Invalid: ${res.invalid.length}`;
  showToast(msg);
  await loadOverview();
}

async function removeGroup(idx) {
  const item = currentGroups[idx];
  if (!item) return;
  await api('/api/groups/remove', { method: 'POST', body: JSON.stringify({ url: item.group_url }) });
  showToast('Group remove ho gaya.');
  await loadOverview();
}

async function rateAction(actionId, rating) {
  let note = '';
  if (rating === 'bad') {
    note = prompt('Optional: agent ko kya nahi karna chahiye? (leave blank to just mark Avoid)') || '';
  }
  await api('/api/actions/rate', { method: 'POST', body: JSON.stringify({ action_id: actionId, rating, feedback_note: note }) });
  showToast('Feedback saved — agent ne seekh liya!');
  await loadActions();
  await loadOverview();
}

async function editAndTrain(actionId) {
  const act = actionsById.get(actionId) || {};
  const edited = prompt('Behtar reply likhein (agent isay future replies ke liye seekhega):', act.content || '');
  if (edited === null || !edited.trim()) return;
  await api('/api/actions/rate', {
    method: 'POST',
    body: JSON.stringify({ action_id: actionId, rating: 'edited', edited_reply: edited.trim(), feedback_note: 'User edited reply' }),
  });
  showToast('Edited reply save & train ho gaya!');
  await loadActions();
  await loadOverview();
}

async function bulkPending(decision) {
  const res = await api('/api/actions/bulk', { method: 'POST', body: JSON.stringify({ decision }) });
  showToast(`Updated ${res.updated} pending action(s).`);
  await loadActions();
  await loadOverview();
}

async function addTrainingExample() {
  const post_text = document.getElementById('trainPost').value.trim();
  const reply_text = document.getElementById('trainReply').value.trim();
  const rating = document.getElementById('trainRating').value;
  const feedback_note = document.getElementById('trainNote').value.trim();
  await api('/api/training/add', {
    method: 'POST',
    body: JSON.stringify({ post_text, reply_text, rating, feedback_note }),
  });
  document.getElementById('trainPost').value = '';
  document.getElementById('trainReply').value = '';
  document.getElementById('trainNote').value = '';
  showToast('Training example saved!');
  await loadTraining();
  await loadOverview();
}

async function toggleTrain(exampleId, rating) {
  await api('/api/training/update', { method: 'POST', body: JSON.stringify({ example_id: exampleId, rating }) });
  await loadTraining();
  await loadOverview();
}

async function deleteTrain(exampleId) {
  await api('/api/training/delete', { method: 'POST', body: JSON.stringify({ example_id: exampleId }) });
  await loadTraining();
  await loadOverview();
}

async function startRunner(mode) {
  const count = Number(document.getElementById('runCount').value || 1);
  const workers = Number(document.getElementById('runWorkers').value || 1);
  const minutes = Number(document.getElementById('runMinutes').value || 30);
  try {
    await api('/api/runner/start', { method: 'POST', body: JSON.stringify({ mode, count, workers, minutes }) });
    showToast(`Started ${mode} (${count} agent(s))!`);
    await loadOverview();
  } catch (e) {
    showToast(e.message);
  }
}

async function stopRunner() {
  await api('/api/runner/stop', { method: 'POST', body: JSON.stringify({}) });
  showToast('Agent runner stopped.');
  await loadOverview();
}

async function tick() {
  try {
    await loadOverview();
    if (currentTab === 'activity') await loadActions();
    if (currentTab === 'posts') await loadPosts();
    if (currentTab === 'training') await loadTraining();
  } catch (e) {
    console.error(e);
  }
}

tick();
setInterval(() => {
  if (document.getElementById('autoRefresh').checked) tick();
}, 5000);
</script>
</body>
</html>
"""
