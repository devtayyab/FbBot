# FbBot — Multi-Agent Facebook Group Lead & Engagement Bot

Automated, multi-agent assistant that monitors Facebook Groups for travel/business leads, filters out already-scanned posts using incremental scrolling, drafts context-aware replies via local (Ollama) or cloud LLMs, coordinates safely across multiple agent accounts, and logs everything in SQLite.

---

## Key Features

- **Interactive Multi-Agent Launcher (`run_agents.py` / `run_agents.bat`)**: Prompts *"Kitne agents run karne hain?"* — enter `2` (or any number `N`) to automatically spin up `agent_1..agent_N`, check Facebook logins, shard groups evenly across agents, and run parallel Chrome workers.
- **100+ Group Scaling & Auto-Sharding**: Load large group lists from `config.yaml` or an external `groups.txt` (`groups_file`), automatically distributed evenly across all active agents (`shard_groups: true`).
- **Isolated Chrome Profiles & Proxies**: Each agent gets its own persistent Chrome profile under `data/profiles/<agent_id>/` and optional dedicated HTTP/SOCKS proxy.
- **Duplicate Prevention (SQLite WAL)**: Shared SQLite database (`data/fbbot.db`) in WAL mode uses atomic `claim_post` locks so multiple agents never double-comment on the same post.
- **Incremental Early-Stop Scraping**: Remembers previously seen posts and stops scrolling early on repeat scans instead of re-scanning the entire feed every time.
- **Smart Collaboration & Accuracy**:
  - **External Group Members**: Evaluates whether to `comment`, `like`, `reply`, `like_and_reply`, or `skip`.
  - **Peer Agents (Teammates)**: Recognizes comments by configured teammate accounts to avoid redundant or conflicting replies.

---

## Quick Setup (Windows / Linux / macOS)

### 1. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Ensure Google Chrome is installed (or install Playwright's Chromium binary via `playwright install chromium` if not using system Chrome).

### 2. Configure `config.yaml` and Groups

Copy the example config and customize it:
```powershell
copy config.example.yaml config.yaml
```

Key settings in `config.yaml`:
- `destination`: Target destination/domain context (e.g., `"Dubai, UAE"`).
- `groups` or `groups_file`: Add Facebook Group URLs inline or point `groups_file: "groups.txt"` for 100+ groups (one URL per line).
- `shard_groups: true`: Automatically splits global groups evenly across active agents.
- `llm`: Choose local Ollama (e.g. `qwen2.5-coder:7b` at `http://localhost:11434/v1`) or a cloud provider (`openai` / `anthropic`) via `.env` API keys.
- `agents`: Define `agent_1`, `agent_2`, ... with optional per-agent `proxy`, `persona`, `channel`, or custom `groups`.

### 3. Log In Each Facebook Account Once

Run login per agent to save Facebook session cookies in `data/profiles/<agent_id>/`:
```powershell
.\.venv\Scripts\python.exe bot.py login --agent agent_1
.\.venv\Scripts\python.exe bot.py login --agent agent_2
```
*(Or let `run_agents.py` detect missing logins and open the browser login flow automatically.)*

---

## Running Agents Interactively (Recommended)

Use the interactive launcher if you want to choose the number of agents at runtime (for example, typing `2` runs `agent_1` and `agent_2` automatically even if `config.yaml` only lists `agent_1`).

**Windows (double-click or run in PowerShell/CMD):**
```powershell
.\run_agents.bat
```

**Or directly with Python:**
```powershell
.\.venv\Scripts\python.exe run_agents.py
```

### Interactive Prompts Flow
1. **Agent Count**: `Kitne agents run karne hain? (How many agents?)` — enter `2` (or `N`). If `N` exceeds the agents currently in `config.yaml`, the launcher dynamically expands `agent_1..agent_N` (and optionally saves them to `config.yaml`).
2. **Facebook Login Check**: Checks `data/profiles/<agent_id>/` for saved session cookies and offers to launch `login` for any missing agent.
3. **Action Mode**:
   - `[1]` `run` — Scan groups, draft comments, and post
   - `[2]` `scan` — Scan groups and draft actions only
   - `[3]` `review` — Interactively review/approve queued actions
   - `[4]` `post-dry` — Dry-run posting without clicking Submit
   - `[5]` `post` — Post previously approved/queued actions
   - `[6]` `loop` — Continuous monitoring loop on an interval
   - `[7]` `status` — Show agent, group shard, and database status
4. **Parallel Chrome Workers**: Choose how many Chrome browser instances run concurrently (`1` to `N`).

### Non-Interactive Launcher Usage
You can also pass flags directly to `run_agents.py`:
```powershell
.\.venv\Scripts\python.exe run_agents.py --count 2 --mode scan --workers 2
.\.venv\Scripts\python.exe run_agents.py --count 4 --mode loop --workers 4 --minutes 15
.\.venv\Scripts\python.exe run_agents.py --count 2 --mode status --skip-login-check
```

Available flags:
- `--count N`: Number of agents (`agent_1..agent_N`)
- `--mode {run,scan,review,post-dry,post,loop,status}`: Execution mode
- `--workers W`: Parallel Chrome worker count
- `--minutes M`: Loop interval in minutes (used with `--mode loop`)
- `--debug`: Keep Chrome visible / verbose debug logging
- `--skip-login-check`: Skip interactive profile login prompts

---

## Full CLI Reference (`bot.py`)

Run commands directly with `.\.venv\Scripts\python.exe bot.py <command>` (or `python bot.py <command>`):

| Command | Description | Key Flags |
|---|---|---|
| `login` | Open Chrome to sign in and save cookies | `--agent agent_1` |
| `scan` | Scan assigned groups and draft leads | `--count N`, `--agents a1,a2`, `--workers W`, `--all-groups`, `--debug` |
| `review` | Interactively inspect/approve drafted actions | — |
| `post` | Execute due actions (comment/like/reply) | `--count N`, `--agents a1,a2`, `--workers W`, `--dry-run` |
| `run` | Full cycle: scan + post | `--count N`, `--agents a1,a2`, `--workers W`, `--dry-run`, `--debug` |
| `loop` | Repeat scan+post continuously | `--minutes 15`, `--count N`, `--agents a1,a2`, `--workers W` |
| `dashboard` | Web UI for live comments, groups, website link & training | `--host 127.0.0.1`, `--port 8080`, `--no-browser` |
| `status` | Show agent assignments and DB metrics | `--count N`, `--agents a1,a2` |
| `history` | View/export past activity | — |
| `try` | Test drafting on sample text/post | — |

Examples:
```powershell
# Open the Web Dashboard (live feed, + Add Groups, Website Link, Training & Start/Stop)
.\start_dashboard.bat
# Or via Python:
.\.venv\Scripts\python.exe bot.py dashboard

# Run 2 agents cleanly with sharded groups
.\.venv\Scripts\python.exe bot.py run --count 2 --workers 2

# Run specific agents by name
.\.venv\Scripts\python.exe bot.py scan --agents agent_1,agent_3 --workers 2

# Check how groups are sharded across 3 agents
.\.venv\Scripts\python.exe bot.py status --count 3
```

---

## Web Dashboard, Self-Training & Dynamic Groups

Launch `.\start_dashboard.bat` (or `python bot.py dashboard`) to open `http://127.0.0.1:8080`:
- **Live Monitoring**: See every scanned post, posted comment, clickable post URL, active agents, and live runner logs stored in SQLite (`data/bot.db`).
- **Start / Stop Auto-Loop**: Run continuous morning/24-7 cycles straight from the browser (`Start Auto Loop` or `Run 1 Cycle`).
- **Groups Manager**: Paste and add/remove Facebook group URLs without editing YAML manually; `loop` reloads new groups automatically on the next cycle.
- **Tourism Website Link & Zero-Approval Auto-Post**: Set `promotion.website_url`, `include_link: always`, `tourism_mode: true`, and `post.auto_post: true` (`auto_post_min_confidence: low`) directly in **Website Link & Settings**.
- **Continuous Self-Training**: Every live comment is captured in `training_examples` and exported to `data/training_dataset.jsonl`, while `👍 Good`, `👎 Avoid`, and `✏️ Edit & Learn` feedback immediately shapes future replies.

---

## Scaling to 100+ Groups & 24/7 Deployment

1. **Spread Groups Across Agents**: Avoid putting 100+ groups on a single Facebook account. Create multiple agents (`agent_1..agent_5`) so each account handles ~20–25 groups with separate Chrome profiles and proxies (`proxy` field per agent).
2. **Use `groups.txt`**: Put all group URLs in `groups.txt` (one URL per line) and set `groups_file: "groups.txt"` in `config.yaml`.
3. **LLM Throughput**: Local Ollama works well for 1–2 sequential agents on CPU/GPU; for 4+ parallel Chrome workers on a lightweight VPS/AWS EC2 instance without a GPU, configure a fast cloud API endpoint in `.env` / `config.yaml`.
4. **Scheduled / 24-7 Runs**:
   - Use `bot.py loop --count N --workers W --minutes 15`, or
   - Schedule periodic runs via `scripts/hourly.ps1` (Windows Task Scheduler) or `scripts/hourly.sh` (Linux cron / systemd).
