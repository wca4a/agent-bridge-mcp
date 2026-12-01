"""Integration tests for incremental indexing, auto-discovery, and FTS5 search."""

from __future__ import annotations

import json
from pathlib import Path

from agent_bridge.config import BridgeConfig
from agent_bridge.db import BridgeDB
from agent_bridge.indexer import BridgeIndexer
from agent_bridge.parsers.common import encode_claude_project_path


def _make_fixture_env(tmp_path: Path) -> tuple[BridgeConfig, Path]:
    project = tmp_path / "code" / "demo-app"
    project.mkdir(parents=True)
    (project / "CLAUDE.md").write_text("# Demo App\nAlways run pytest before commit.\n", encoding="utf-8")
    (project / "AGENTS.md").write_text("# Agents\nUse strict typing everywhere.\n", encoding="utf-8")
    (project / "GEMINI.md").write_text("# Gemini\nPrefer FastAPI for HTTP APIs.\n", encoding="utf-8")
    (project / ".agents" / "rules").mkdir(parents=True)
    (project / ".agents" / "rules" / "style.md").write_text("# Style\nKeep functions small.\n", encoding="utf-8")

    claude_dir = tmp_path / ".claude"
    encoded = encode_claude_project_path(project)
    c_proj = claude_dir / "projects" / encoded
    (c_proj / "memory").mkdir(parents=True)
    (c_proj / "memory" / "MEMORY.md").write_text("- [Deploy Notes](deploy.md)\n", encoding="utf-8")
    (c_proj / "memory" / "deploy.md").write_text("# Deploy Notes\nDeploy to Fly.io region iad.\n", encoding="utf-8")
    (c_proj / "c-sess-1.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "c-sess-1",
                "cwd": str(project),
                "timestamp": "2026-12-01T09:00:00Z",
                "message": {"role": "user", "content": "Investigate Redis cache eviction issue"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    codex_dir = tmp_path / ".codex"
    (codex_dir / "sessions" / "2026" / "12" / "01").mkdir(parents=True)
    (codex_dir / "memories").mkdir(parents=True)
    (codex_dir / "memories" / "MEMORY.md").write_text("# Codex Memory\nPrefers uv for Python.\n", encoding="utf-8")
    (codex_dir / "sessions" / "2026" / "12" / "01" / "rollout-2026-12-01.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-12-01T09:10:00Z",
                        "type": "session_meta",
                        "payload": {"id": "codex-1", "cwd": str(project)},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-01T09:10:05Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Optimize Postgres vacuum schedule"}],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ag_dir = tmp_path / ".gemini" / "antigravity"
    ag_logs = ag_dir / "brain" / "ag-conv-1" / ".system_generated" / "logs"
    ag_logs.mkdir(parents=True)
    (ag_dir / "brain" / "ag-conv-1" / "implementation_plan.md").write_text(
        "# Plan\nMigrate billing webhook to Stripe v2.\n", encoding="utf-8"
    )
    (ag_logs / "transcript.jsonl").write_text(
        json.dumps(
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "created_at": "2026-12-01T09:20:00Z",
                "content": "<USER_REQUEST>\nRefactor Stripe webhook handler\n</USER_REQUEST>",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = BridgeConfig(
        app_dir=tmp_path / ".agent-bridge",
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        antigravity_dir=ag_dir,
        antigravity_cli_dir=tmp_path / ".gemini" / "antigravity-cli",
        gemini_config_dir=tmp_path / ".gemini" / "config",
        gemini_dir=tmp_path / ".gemini",
        agents_dir=tmp_path / ".agents",
    )
    return cfg, project


def test_indexer_auto_discovers_and_searches(tmp_path: Path) -> None:
    cfg, project = _make_fixture_env(tmp_path)
    db = BridgeDB(cfg.db_path)
    indexer = BridgeIndexer(cfg, db)

    rep1 = indexer.sync(force=True)
    assert rep1.sessions_indexed == 3
    assert str(project.resolve()) in rep1.discovered_projects
    assert rep1.documents_indexed >= 7  # CLAUDE.md, AGENTS.md, GEMINI.md, style.md, memories, artifact

    # Second incremental sync should skip everything unchanged
    rep2 = indexer.sync(force=False)
    assert rep2.sessions_indexed == 0
    assert rep2.documents_indexed == 0
    assert rep2.files_skipped_unchanged >= 10

    # FTS5 turn search across clients
    redis_hits = db.search_turns("Redis eviction")
    assert len(redis_hits) == 1
    assert redis_hits[0]["client"] == "claude"

    stripe_hits = db.search_turns("Stripe webhook")
    assert len(stripe_hits) == 1
    assert stripe_hits[0]["client"] == "antigravity"

    # FTS5 document search including punctuation safety
    doc_hits = db.search_documents("Fly.io")
    assert len(doc_hits) == 1
    assert doc_hits[0]["kind"] == "memory"
    assert doc_hits[0]["client"] == "claude"

    # Read document by doc_id
    full_doc = db.read_document(doc_hits[0]["doc_id"])
    assert full_doc is not None
    assert "region iad" in full_doc["content"]
    db.close()


def test_concurrent_reader_never_locks_during_active_sync(tmp_path: Path) -> None:
    import fcntl
    from concurrent.futures import ThreadPoolExecutor

    cfg, _ = _make_fixture_env(tmp_path)
    db_writer = BridgeDB(cfg.db_path)
    indexer_writer = BridgeIndexer(cfg, db_writer)
    indexer_writer.sync(force=True)

    # Simulate another process holding sync.lock while a second BridgeDB + BridgeIndexer serves queries
    db_reader = BridgeDB(cfg.db_path)
    indexer_reader = BridgeIndexer(cfg, db_reader)

    cfg.ensure_dirs()
    with indexer_writer.lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            # Non-blocking sync_if_stale should skip cleanly instead of blocking or failing
            report = indexer_reader.sync_if_stale()
            assert report is not None
            assert report.skipped_locked is True

            # Concurrent reads from WAL succeed without raising "database is locked"
            def _query(_i: int) -> int:
                return len(db_reader.search_turns("Redis"))

            with ThreadPoolExecutor(max_workers=6) as pool:
                counts = list(pool.map(_query, range(12)))
            assert all(c == 1 for c in counts)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    db_reader.close()
    db_writer.close()
