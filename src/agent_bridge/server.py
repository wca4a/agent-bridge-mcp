"""FastMCP server exposing Claude Code, Codex, and Antigravity to Grokbot."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from mcp.server.mcpserver import MCPServer

from .config import BridgeConfig, load_config, save_config
from .db import BridgeDB
from .dispatcher import TurnDispatcher
from .indexer import BridgeIndexer
from .writer import SafeWriter


@dataclass
class BridgeRuntime:
    cfg: BridgeConfig
    db: BridgeDB
    indexer: BridgeIndexer
    writer: SafeWriter
    dispatcher: TurnDispatcher

    @classmethod
    def create(cls, cfg: BridgeConfig | None = None) -> "BridgeRuntime":
        resolved = cfg or load_config()
        resolved.ensure_dirs()
        db = BridgeDB(resolved.db_path)
        indexer = BridgeIndexer(resolved, db)
        writer = SafeWriter(resolved)
        dispatcher = TurnDispatcher(resolved)
        return cls(
            cfg=resolved,
            db=db,
            indexer=indexer,
            writer=writer,
            dispatcher=dispatcher,
        )

    def best_effort_refresh(self) -> dict[str, Any] | None:
        try:
            return self.indexer.sync(force=False, blocking=False).to_dict()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                return {"skipped_locked": True, "warning": str(exc)}
            raise

    def sync_and_persist_projects(self, *, force: bool = False) -> dict[str, Any] | None:
        prev = {str(p) for p in self.cfg.discovered_projects}
        try:
            report = (
                self.indexer.sync(force=force, blocking=True)
                if force
                else self.indexer.sync_if_stale()
            )
        except sqlite3.OperationalError as exc:
            if not force and ("locked" in str(exc).lower() or "busy" in str(exc).lower()):
                return {"skipped_locked": True, "warning": str(exc)}
            raise
        if report is not None:
            if not report.skipped_locked:
                curr = {str(p) for p in self.cfg.discovered_projects}
                if curr != prev and self.cfg.config_path.is_file():
                    save_config(self.cfg)
            return report.to_dict()
        return None


def build_mcp_server(cfg: BridgeConfig | None = None) -> MCPServer:
    rt = BridgeRuntime.create(cfg)
    mcp = MCPServer(
        name="agent-bridge",
        instructions=(
            "Local bridge to Claude Code, OpenAI Codex, and Google Antigravity on this Mac. "
            "Use this server to search/read past conversation turns, inspect or write memories "
            "and prompt files (CLAUDE.md, AGENTS.md, GEMINI.md, rules, skills), and dispatch "
            "new or resumed turns to any of the three local coding agents."
        ),
    )

    @mcp.tool()
    def bridge_status() -> dict[str, Any]:
        """Return installed CLI binaries, discovered project directories, and indexed counts."""
        sync_info = rt.sync_and_persist_projects(force=False)
        return {
            "config_path": str(rt.cfg.config_path),
            "db_path": str(rt.cfg.db_path),
            "binaries": rt.cfg.refresh_binaries(),
            "client_dirs": {
                "claude": {"path": str(rt.cfg.claude_dir), "exists": rt.cfg.claude_dir.exists()},
                "codex": {"path": str(rt.cfg.codex_dir), "exists": rt.cfg.codex_dir.exists()},
                "antigravity": {
                    "path": str(rt.cfg.antigravity_dir),
                    "exists": rt.cfg.antigravity_dir.exists(),
                },
                "antigravity_cli": {
                    "path": str(rt.cfg.antigravity_cli_dir),
                    "exists": rt.cfg.antigravity_cli_dir.exists(),
                },
            },
            "discovered_projects": [str(p) for p in rt.cfg.all_project_dirs()],
            "index_stats": rt.db.stats(),
            "last_sync": sync_info,
        }

    @mcp.tool()
    def refresh_index(force: bool = False) -> dict[str, Any]:
        """Re-scan Claude, Codex, and Antigravity transcripts, memories, and prompt files."""
        report = rt.sync_and_persist_projects(force=force) or rt.indexer.sync(force=force).to_dict()
        return {"sync": report, "stats": rt.db.stats()}

    @mcp.tool()
    def list_sessions(
        client: str | None = None,
        project: str | None = None,
        since: str | None = None,
        include_subagents: bool = False,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """List recent sessions across claude, codex, and antigravity."""
        rt.sync_and_persist_projects(force=False)
        return rt.db.list_sessions(
            client=client,
            project=project,
            since=since,
            include_subagents=include_subagents,
            limit=limit,
        )

    @mcp.tool()
    def search_turns(
        query: str,
        client: str | None = None,
        project: str | None = None,
        role: str | None = None,
        since: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Full-text search across past conversation turns in Claude, Codex, and Antigravity."""
        rt.sync_and_persist_projects(force=False)
        return rt.db.search_turns(
            query,
            client=client,
            project=project,
            role=role,
            since=since,
            limit=limit,
        )

    @mcp.tool()
    def get_session(
        session_id: str,
        client: str | None = None,
        start_turn: int = 0,
        limit: int = 50,
        include_tool_outputs: bool = False,
        include_thinking: bool = False,
    ) -> dict[str, Any]:
        """Read turn-by-turn transcript for a specific session_id."""
        rt.sync_and_persist_projects(force=False)
        result = rt.db.get_session(
            session_id,
            client=client,
            start_turn=start_turn,
            limit=limit,
            include_tool_outputs=include_tool_outputs,
            include_thinking=include_thinking,
        )
        if result is None:
            return {"error": f"Session not found: {session_id}"}
        return result

    @mcp.tool()
    def list_documents(
        client: str | None = None,
        kind: str | None = None,
        scope: str | None = None,
        project: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List indexed memories, prompt files (CLAUDE.md/AGENTS.md/GEMINI.md), rules, skills, and artifacts."""
        rt.sync_and_persist_projects(force=False)
        return rt.db.list_documents(
            client=client,
            kind=kind,
            scope=scope,
            project=project,
            limit=limit,
        )

    @mcp.tool()
    def search_documents(
        query: str,
        client: str | None = None,
        kind: str | None = None,
        project: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Full-text search across all indexed memory files, prompts, rules, skills, and artifacts."""
        rt.sync_and_persist_projects(force=False)
        return rt.db.search_documents(
            query,
            client=client,
            kind=kind,
            project=project,
            limit=limit,
        )

    @mcp.tool()
    def read_document(id_or_path: str) -> dict[str, Any]:
        """Read the full contents of an indexed memory, prompt, rule, skill, or artifact by doc_id or file_path."""
        rt.sync_and_persist_projects(force=False)
        doc = rt.db.read_document(id_or_path)
        if doc is None:
            return {"error": f"Document not found: {id_or_path}"}
        return doc

    @mcp.tool()
    def write_memory(
        client: str,
        title: str,
        content: str,
        scope: str = "project",
        project_path: str | None = None,
        mode: str = "replace",
    ) -> dict[str, Any]:
        """
        Write a memory note for 'claude', 'codex', 'antigravity', or 'all'.
        Automatically creates a backup before modifying any existing file and updates MEMORY.md indexes.
        """
        results = rt.writer.write_memory(
            client=client,
            title=title,
            content=content,
            scope=scope,
            project_path=project_path,
            mode=mode,
        )
        rt.best_effort_refresh()
        return {"written": [r.to_dict() for r in results]}

    @mcp.tool()
    def edit_prompt_file(
        file_path: str,
        content: str | None = None,
        mode: str = "replace",
        old_text: str | None = None,
        new_text: str | None = None,
    ) -> dict[str, Any]:
        """
        Create, replace, append, or patch a prompt/rule/memory file (e.g. CLAUDE.md, AGENTS.md, GEMINI.md).
        Only writes inside allowed client or project roots, and creates a timestamped backup first.
        """
        res = rt.writer.edit_prompt_file(
            file_path=file_path,
            content=content,
            mode=mode,
            old_text=old_text,
            new_text=new_text,
        )
        rt.best_effort_refresh()
        return res.to_dict()

    @mcp.tool()
    def undo_last_write() -> dict[str, Any]:
        """Undo the most recent memory or prompt file write made through agent-bridge."""
        info = rt.writer.undo_last_write()
        rt.best_effort_refresh()
        return info

    @mcp.tool()
    def send_turn(
        client: str,
        prompt: str,
        cwd: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        safety_mode: str = "default",
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """
        Send a synchronous turn to 'claude', 'codex', or 'antigravity' and wait for its reply.
        Pass session_id to resume an existing conversation. For long tasks (>60s), prefer start_turn + poll_turn.
        safety_mode: 'default' | 'read_only' | 'accept_edits' | 'auto'.
        """
        res = rt.dispatcher.send_turn(
            client=client,
            prompt=prompt,
            cwd=cwd,
            session_id=session_id,
            model=model,
            safety_mode=safety_mode,
            timeout_sec=timeout_sec,
        )
        rt.best_effort_refresh()
        return res.to_dict()

    @mcp.tool()
    def start_turn(
        client: str,
        prompt: str,
        cwd: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        safety_mode: str = "default",
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """
        Start a turn asynchronously in 'claude', 'codex', or 'antigravity' and immediately return a job_id.
        Use poll_turn(job_id) to check progress and read the final reply without hitting MCP tool timeouts.
        """
        job = rt.dispatcher.start_turn(
            client=client,
            prompt=prompt,
            cwd=cwd,
            session_id=session_id,
            model=model,
            safety_mode=safety_mode,
            timeout_sec=timeout_sec,
        )
        return job.to_dict()

    @mcp.tool()
    def poll_turn(job_id: str) -> dict[str, Any]:
        """Check status or retrieve the completed reply for an async turn started with start_turn."""
        status = rt.dispatcher.poll_turn(job_id)
        if status.get("status") in ("completed", "failed", "timed_out"):
            rt.best_effort_refresh()
        return status

    return mcp
