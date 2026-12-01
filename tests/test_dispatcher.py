"""Unit tests for TurnDispatcher command building, output parsing, and sync/async execution."""

from __future__ import annotations

import json
import stat
import sys
import time
from pathlib import Path

from agent_bridge.config import BridgeConfig
from agent_bridge.dispatcher import TurnDispatcher, build_command, parse_cli_output


def test_build_commands_all_clients(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        app_dir=tmp_path / ".agent-bridge",
        binaries={
            "claude": "/usr/local/bin/claude",
            "codex": "/usr/local/bin/codex",
            "agy": "/usr/local/bin/agy",
        },
    )

    c_cmd = build_command(
        cfg,
        client="claude",
        prompt="hello",
        cwd=str(tmp_path),
        session_id="s1",
        safety_mode="read_only",
    )
    assert c_cmd[:5] == ["/usr/local/bin/claude", "-p", "hello", "--output-format", "json"]
    assert "--resume" in c_cmd and "s1" in c_cmd
    assert "--permission-mode" in c_cmd and "plan" in c_cmd

    x_new = build_command(
        cfg, client="codex", prompt="hello", cwd=str(tmp_path), safety_mode="accept_edits"
    )
    assert x_new[:4] == ["/usr/local/bin/codex", "exec", "--json", "--skip-git-repo-check"]
    assert "-s" in x_new and "workspace-write" in x_new

    x_res = build_command(
        cfg, client="codex", prompt="follow up", cwd=str(tmp_path), session_id="t9"
    )
    assert x_res[:4] == ["/usr/local/bin/codex", "exec", "resume", "t9"]

    a_cmd = build_command(
        cfg,
        client="antigravity",
        prompt="check logs",
        cwd=str(tmp_path),
        session_id="conv-1",
        safety_mode="read_only",
        timeout_sec=120,
    )
    assert a_cmd[:5] == ["/usr/local/bin/agy", "-p", "check logs", "--output-format", "json"]
    assert "--resume" in a_cmd and "conv-1" in a_cmd
    assert "--sandbox" in a_cmd
    assert "--print-timeout" in a_cmd and "120s" in a_cmd


def test_parse_cli_outputs() -> None:
    sid, reply, meta = parse_cli_output(
        "claude",
        json.dumps({"session_id": "cs-1", "result": "All tests pass.", "num_turns": 2}),
    )
    assert sid == "cs-1"
    assert reply == "All tests pass."
    assert meta["num_turns"] == 2

    codex_jsonl = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-99"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Refactored parser.py"},
                }
            ),
        ]
    )
    sid, reply, _ = parse_cli_output("codex", codex_jsonl)
    assert sid == "th-99"
    assert reply == "Refactored parser.py"

    sid, reply, _ = parse_cli_output(
        "antigravity",
        json.dumps({"conversation_id": "ag-7", "result": "Done!"}),
    )
    assert sid == "ag-7"
    assert reply == "Done!"


def test_sync_and_async_turn_dispatch(tmp_path: Path) -> None:
    fake_claude = tmp_path / "fake-claude"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps({'session_id': 'fake-s1', 'result': 'Echo: ' + ' '.join(sys.argv[1:])}))\n",
        encoding="utf-8",
    )
    fake_claude.chmod(fake_claude.stat().st_mode | stat.S_IEXEC)

    cfg = BridgeConfig(
        app_dir=tmp_path / ".agent-bridge",
        binaries={"claude": str(fake_claude)},
    )
    dispatcher = TurnDispatcher(cfg)

    res = dispatcher.send_turn(client="claude", prompt="ping", cwd=str(tmp_path))
    assert res.status == "completed"
    assert res.session_id == "fake-s1"
    assert "ping" in res.reply

    job = dispatcher.start_turn(client="claude", prompt="async ping", cwd=str(tmp_path))
    deadline = time.monotonic() + 5.0
    state = dispatcher.poll_turn(job.job_id)
    while state["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        state = dispatcher.poll_turn(job.job_id)
    assert state["status"] == "completed"
    assert "async ping" in state["result"]["reply"]
