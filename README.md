# agent-bridge-mcp

A local-only Python MCP server and CLI that lets a local **Grokbot** client:

- **Search & read past conversation turns** from **Claude Code**, **OpenAI Codex**, and **Google Antigravity**
- **Read & write memories and prompt files** (`MEMORY.md`, `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, rules, skills, and artifacts) with automatic timestamped backups and undo
- **Send new or resumed turns** (synchronously or asynchronously) to `claude`, `codex`, and `agy`

Everything stays 100% local on your laptop—no tunnels, no cloud database, and no always-on background daemon. Queries lazily refresh only changed files via mtime/size checks.

---

## Install (for your friend)

Requires Python 3.11+ (easiest with [`uv`](https://docs.astral.sh/uv/)).

```bash
# Install directly from GitHub:
uv tool install git+https://github.com/wca4a/agent-bridge-mcp.git

# Or from a local clone:
uv tool install /path/to/agent-bridge-mcp
# or inside a virtualenv:
pip install -e /path/to/agent-bridge-mcp
```

---

## First-Time Setup & Auto-Discovery

Run once after install:

```bash
agent-bridge setup --auto-scan-common-roots --configure-grok
```

You can also pass specific project folders:

```bash
agent-bridge setup --add-root ~/Projects --add-root ~/work --configure-grok
```

What `agent-bridge setup` does automatically:
1. Finds installed local CLIs (`claude`, `codex`, `agy`, `grok`).
2. Finds local data directories (`~/.claude`, `~/.codex`, `~/.gemini/antigravity`, `~/.gemini/antigravity-cli`, `~/.gemini/config`, `~/.agents`).
3. Auto-discovers existing project workspaces from Claude/Codex/Antigravity session history plus any `--add-root` directories.
4. Builds the local SQLite + FTS5 index at `~/.agent-bridge/index.db` and writes `~/.agent-bridge/config.toml`.
5. Optionally registers `[mcp_servers.agent_bridge]` in `~/.grok/config.toml` (or prints the exact setup snippets).

---

## Connecting to Grokbot

### Option 1: Local `stdio` MCP (recommended)
```bash
grok mcp add agent_bridge -- agent-bridge serve
```
Or in `~/.grok/config.toml`:
```toml
[mcp_servers.agent_bridge]
command = "agent-bridge"
args = ["serve"]
startup_timeout_sec = 30
tool_timeout_sec = 600
```

### Option 2: Localhost Streamable HTTP MCP
```bash
agent-bridge serve --http --host 127.0.0.1 --port 8765
```
Point your client to `http://127.0.0.1:8765/mcp`.

---

## Exposed MCP Tools

| Category | Tools |
| :--- | :--- |
| **Status & Sync** | `bridge_status`, `refresh_index` |
| **Turns** | `list_sessions`, `search_turns`, `get_session` |
| **Memories & Prompts** | `list_documents`, `search_documents`, `read_document` |
| **Safe Writes** | `write_memory` (`claude` \| `codex` \| `antigravity` \| `all`), `edit_prompt_file`, `undo_last_write` |
| **Send Turns** | `send_turn` (sync), `start_turn` + `poll_turn` (async for long coding turns) |

---

## Safety Guardrails

- **Allowlisted writes:** `write_memory` and `edit_prompt_file` refuse to write outside client directories (`~/.claude`, `~/.codex`, `~/.gemini/config`, `~/.agents`) and discovered/configured project roots.
- **Automatic backups & undo:** Every file modification snapshots the prior file into `~/.agent-bridge/backups/` and can be reverted via `undo_last_write`.
- **Per-turn safety modes:** Pass `safety_mode="read_only"`, `"accept_edits"`, `"auto"`, or `"default"` when dispatching turns.
- **Optional secret redaction:** Run `agent-bridge setup --redact-secrets` to strip common API key/token patterns during indexing.
