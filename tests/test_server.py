"""Tests for FastMCP server tool registration and CLI setup flow."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_bridge.cli import main
from agent_bridge.config import BridgeConfig
from agent_bridge.server import build_mcp_server


def test_mcp_server_registers_expected_tools(tmp_path: Path) -> None:
    cfg = BridgeConfig(
        app_dir=tmp_path / ".agent-bridge",
        claude_dir=tmp_path / ".claude",
        codex_dir=tmp_path / ".codex",
        antigravity_dir=tmp_path / ".gemini" / "antigravity",
        antigravity_cli_dir=tmp_path / ".gemini" / "antigravity-cli",
        gemini_config_dir=tmp_path / ".gemini" / "config",
        gemini_dir=tmp_path / ".gemini",
        agents_dir=tmp_path / ".agents",
    )
    mcp = build_mcp_server(cfg)
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    expected = {
        "bridge_status",
        "refresh_index",
        "list_sessions",
        "search_turns",
        "get_session",
        "list_documents",
        "search_documents",
        "read_document",
        "write_memory",
        "edit_prompt_file",
        "undo_last_write",
        "send_turn",
        "start_turn",
        "poll_turn",
    }
    assert expected.issubset(tool_names)


def test_cli_setup_and_doctor(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENT_BRIDGE_HOME", str(tmp_path / ".agent-bridge"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))
    proj = tmp_path / "sample-repo"
    proj.mkdir()
    (proj / "CLAUDE.md").write_text("# Sample\nHello.\n", encoding="utf-8")

    rc = main(["setup", "--add-root", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / ".agent-bridge" / "config.toml").is_file()
    assert (tmp_path / ".agent-bridge" / "index.db").is_file()

    rc_doc = main(["doctor"])
    assert rc_doc == 0
