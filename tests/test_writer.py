"""Unit tests for SafeWriter: allowlist enforcement, cross-client writes, backups, and undo."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_bridge.config import BridgeConfig
from agent_bridge.writer import SafeWriter


def _make_cfg(tmp_path: Path) -> tuple[BridgeConfig, Path]:
    project = tmp_path / "my-project"
    project.mkdir()
    cfg = BridgeConfig(
        app_dir=tmp_path / ".agent-bridge",
        claude_dir=tmp_path / ".claude",
        codex_dir=tmp_path / ".codex",
        antigravity_dir=tmp_path / ".gemini" / "antigravity",
        antigravity_cli_dir=tmp_path / ".gemini" / "antigravity-cli",
        gemini_config_dir=tmp_path / ".gemini" / "config",
        gemini_dir=tmp_path / ".gemini",
        agents_dir=tmp_path / ".agents",
        project_roots=[project],
    )
    return cfg, project


def test_write_memory_all_clients(tmp_path: Path) -> None:
    cfg, project = _make_cfg(tmp_path)
    writer = SafeWriter(cfg)

    results = writer.write_memory(
        client="all",
        title="Database Conventions",
        content="Always use UUIDv7 primary keys.",
        scope="project",
        project_path=str(project),
    )
    assert len(results) == 3
    by_client = {r.client: Path(r.path) for r in results}
    assert by_client["claude"].is_file()
    assert by_client["codex"].is_file()
    assert by_client["antigravity"].is_file()
    assert "UUIDv7" in by_client["claude"].read_text(encoding="utf-8")
    # MEMORY.md index updated for claude & codex
    assert (by_client["claude"].parent / "MEMORY.md").is_file()
    assert (by_client["codex"].parent / "MEMORY.md").is_file()


def test_edit_prompt_patch_and_undo(tmp_path: Path) -> None:
    cfg, project = _make_cfg(tmp_path)
    writer = SafeWriter(cfg)
    claude_md = project / "CLAUDE.md"
    claude_md.write_text("# Rules\nUse tabs.\n", encoding="utf-8")

    res = writer.edit_prompt_file(
        file_path=str(claude_md),
        mode="patch",
        old_text="Use tabs.",
        new_text="Use 4 spaces.",
    )
    assert res.backup_path is not None
    assert "Use 4 spaces." in claude_md.read_text(encoding="utf-8")

    undone = writer.undo_last_write()
    assert undone["action"] == "restored_from_backup"
    assert "Use tabs." in claude_md.read_text(encoding="utf-8")


def test_refuses_write_outside_allowed_roots(tmp_path: Path) -> None:
    cfg, _ = _make_cfg(tmp_path)
    writer = SafeWriter(cfg)
    outside = tmp_path / "forbidden.md"
    with pytest.raises(PermissionError):
        writer.edit_prompt_file(file_path=str(outside), content="nope", mode="replace")
