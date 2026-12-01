"""SQLite + FTS5 storage layer for agent-bridge."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .parsers.common import ParsedDocument, ParsedSession

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS indexed_files (
    file_path TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    client TEXT NOT NULL,
    session_id TEXT NOT NULL,
    project_path TEXT,
    title TEXT,
    started_at TEXT,
    updated_at TEXT,
    source_path TEXT NOT NULL,
    is_subagent INTEGER NOT NULL DEFAULT 0,
    parent_session_id TEXT,
    turn_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (client, session_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_path);
CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source_path);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    thinking TEXT,
    tool_calls_json TEXT,
    timestamp TEXT,
    model TEXT,
    FOREIGN KEY (client, session_id) REFERENCES sessions(client, session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(client, session_id, turn_index);

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    text,
    thinking,
    content='turns',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, text, thinking) VALUES (new.id, new.text, COALESCE(new.thinking, ''));
END;
CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, text, thinking) VALUES ('delete', old.id, old.text, COALESCE(old.thinking, ''));
END;
CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, text, thinking) VALUES ('delete', old.id, old.text, COALESCE(old.thinking, ''));
    INSERT INTO turns_fts(rowid, text, thinking) VALUES (new.id, new.text, COALESCE(new.thinking, ''));
END;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL UNIQUE,
    client TEXT NOT NULL,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    project_path TEXT,
    file_path TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_client_kind ON documents(client, kind);
CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_path);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    title,
    content,
    file_path,
    content='documents',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
    INSERT INTO documents_fts(rowid, title, content, file_path) VALUES (new.id, new.title, new.content, new.file_path);
END;
CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, title, content, file_path) VALUES ('delete', old.id, old.title, old.content, old.file_path);
END;
CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
    INSERT INTO documents_fts(documents_fts, rowid, title, content, file_path) VALUES ('delete', old.id, old.title, old.content, old.file_path);
    INSERT INTO documents_fts(rowid, title, content, file_path) VALUES (new.id, new.title, new.content, new.file_path);
END;
"""


def _safe_fts_query(query: str) -> str:
    """Convert user search text into a safe FTS5 MATCH query."""
    cleaned = query.strip()
    if not cleaned:
        return ""
    tokens = re.findall(r'"[^"]+"|\S+', cleaned)
    safe_tokens: list[str] = []
    for tok in tokens:
        if tok.upper() in ("AND", "OR", "NOT"):
            safe_tokens.append(tok.upper())
            continue
        if tok.startswith('"') and tok.endswith('"') and len(tok) > 2:
            inner = tok[1:-1].replace('"', '""')
            safe_tokens.append(f'"{inner}"')
        else:
            inner = tok.replace('"', '""')
            safe_tokens.append(f'"{inner}"')
    return " ".join(safe_tokens)


class BridgeDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def _init_pragmas_and_schema(self) -> None:
        last_err: Exception | None = None
        for attempt in range(6):
            try:
                with self._lock:
                    self._conn.execute("PRAGMA busy_timeout = 30000")
                    self._conn.execute("PRAGMA journal_mode = WAL")
                    self._conn.execute("PRAGMA synchronous = NORMAL")
                    self._conn.execute("PRAGMA foreign_keys = ON")
                    self._conn.executescript(SCHEMA_SQL)
                    self._conn.commit()
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "locked" not in msg and "busy" not in msg:
                    raise
                last_err = exc
                time.sleep(0.1 * (attempt + 1))
        if last_err is not None:
            raise last_err

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_indexed_files(self) -> dict[str, tuple[float, int]]:
        with self._lock:
            cur = self._conn.execute("SELECT file_path, mtime, size FROM indexed_files")
            return {row["file_path"]: (row["mtime"], row["size"]) for row in cur.fetchall()}

    def _record_indexed_file_in_tx(
        self, file_path: str, kind: str, mtime: float, size: int
    ) -> None:
        now = datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")
        self._conn.execute(
            """
            INSERT INTO indexed_files (file_path, kind, mtime, size, indexed_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(file_path) DO UPDATE SET
                kind=excluded.kind,
                mtime=excluded.mtime,
                size=excluded.size,
                indexed_at=excluded.indexed_at
            """,
            (file_path, kind, mtime, size, now),
        )

    def record_indexed_file(self, file_path: str, kind: str, mtime: float, size: int) -> None:
        with self._lock, self._conn:
            self._record_indexed_file_in_tx(file_path, kind, mtime, size)

    def remove_missing_files(self, live_paths: set[str]) -> int:
        with self._lock:
            existing = set(self.get_indexed_files().keys())
            stale = existing - live_paths
            if not stale:
                return 0
            with self._conn:
                for path in stale:
                    self._conn.execute("DELETE FROM sessions WHERE source_path = ?", (path,))
                    self._conn.execute("DELETE FROM documents WHERE file_path = ?", (path,))
                    self._conn.execute("DELETE FROM indexed_files WHERE file_path = ?", (path,))
            return len(stale)

    def upsert_session(
        self,
        session: ParsedSession,
        *,
        file_kind: str | None = None,
        mtime: float | None = None,
        size: int | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM turns WHERE client = ? AND session_id = ?",
                (session.client, session.session_id),
            )
            self._conn.execute(
                """
                INSERT INTO sessions (
                    client, session_id, project_path, title, started_at, updated_at,
                    source_path, is_subagent, parent_session_id, turn_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client, session_id) DO UPDATE SET
                    project_path=excluded.project_path,
                    title=excluded.title,
                    started_at=excluded.started_at,
                    updated_at=excluded.updated_at,
                    source_path=excluded.source_path,
                    is_subagent=excluded.is_subagent,
                    parent_session_id=excluded.parent_session_id,
                    turn_count=excluded.turn_count
                """,
                (
                    session.client,
                    session.session_id,
                    session.project_path,
                    session.title,
                    session.started_at,
                    session.updated_at,
                    session.source_path,
                    1 if session.is_subagent else 0,
                    session.parent_session_id,
                    len(session.turns),
                ),
            )
            if session.turns:
                self._conn.executemany(
                    """
                    INSERT INTO turns (
                        client, session_id, turn_index, role, text,
                        thinking, tool_calls_json, timestamp, model
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            session.client,
                            session.session_id,
                            t.turn_index,
                            t.role,
                            t.text,
                            t.thinking,
                            t.tool_calls_json,
                            t.timestamp,
                            t.model,
                        )
                        for t in session.turns
                    ],
                )
            if file_kind is not None and mtime is not None and size is not None:
                self._record_indexed_file_in_tx(session.source_path, file_kind, mtime, size)

    def upsert_document(
        self,
        doc: ParsedDocument,
        *,
        file_kind: str | None = None,
        mtime: float | None = None,
        size: int | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, client, kind, scope, project_path,
                    file_path, title, content, sha256, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    doc_id=excluded.doc_id,
                    client=excluded.client,
                    kind=excluded.kind,
                    scope=excluded.scope,
                    project_path=excluded.project_path,
                    title=excluded.title,
                    content=excluded.content,
                    sha256=excluded.sha256,
                    updated_at=excluded.updated_at
                """,
                (
                    doc.doc_id,
                    doc.client,
                    doc.kind,
                    doc.scope,
                    doc.project_path,
                    doc.file_path,
                    doc.title,
                    doc.content,
                    doc.sha256,
                    doc.updated_at,
                ),
            )
            if file_kind is not None and mtime is not None and size is not None:
                self._record_indexed_file_in_tx(doc.file_path, file_kind, mtime, size)

    def commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_client: dict[str, dict[str, int]] = {}
            for row in self._conn.execute(
                "SELECT client, COUNT(*) AS sessions, COALESCE(SUM(turn_count), 0) AS turns "
                "FROM sessions GROUP BY client"
            ):
                by_client.setdefault(row["client"], {"sessions": 0, "turns": 0, "documents": 0})
                by_client[row["client"]]["sessions"] = row["sessions"]
                by_client[row["client"]]["turns"] = row["turns"]
            for row in self._conn.execute(
                "SELECT client, COUNT(*) AS docs FROM documents GROUP BY client"
            ):
                by_client.setdefault(row["client"], {"sessions": 0, "turns": 0, "documents": 0})
                by_client[row["client"]]["documents"] = row["docs"]
            return {
                "by_client": by_client,
                "total_sessions": sum(v["sessions"] for v in by_client.values()),
                "total_turns": sum(v["turns"] for v in by_client.values()),
                "total_documents": sum(v["documents"] for v in by_client.values()),
            }

    def list_sessions(
        self,
        *,
        client: str | None = None,
        project: str | None = None,
        since: str | None = None,
        include_subagents: bool = False,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if client:
            clauses.append("client = ?")
            params.append(client)
        if project:
            clauses.append("project_path LIKE ?")
            params.append(f"%{project}%")
        if since:
            clauses.append("updated_at >= ?")
            params.append(since)
        if not include_subagents:
            clauses.append("is_subagent = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT client, session_id, project_path, title, started_at, updated_at,
                   source_path, is_subagent, parent_session_id, turn_count
            FROM sessions
            {where}
            ORDER BY updated_at DESC
            LIMIT ?
        """
        params.append(max(1, min(limit, 200)))
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def get_session(
        self,
        session_id: str,
        *,
        client: str | None = None,
        start_turn: int = 0,
        limit: int = 50,
        include_tool_outputs: bool = False,
        include_thinking: bool = False,
    ) -> dict[str, Any] | None:
        with self._lock:
            if client:
                sess = self._conn.execute(
                    "SELECT * FROM sessions WHERE client = ? AND session_id = ?",
                    (client, session_id),
                ).fetchone()
            else:
                sess = self._conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ? ORDER BY updated_at DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
            if not sess:
                return None
            role_clause = "" if include_tool_outputs else "AND role != 'tool'"
            rows = self._conn.execute(
                f"""
                SELECT turn_index, role, text, thinking, tool_calls_json, timestamp, model
                FROM turns
                WHERE client = ? AND session_id = ? AND turn_index >= ? {role_clause}
                ORDER BY turn_index ASC
                LIMIT ?
                """,
                (sess["client"], sess["session_id"], max(0, start_turn), max(1, min(limit, 300))),
            ).fetchall()
        turns: list[dict[str, Any]] = []
        for r in rows:
            item = {
                "turn_index": r["turn_index"],
                "role": r["role"],
                "text": r["text"],
                "timestamp": r["timestamp"],
                "model": r["model"],
            }
            if r["tool_calls_json"]:
                item["tool_calls_json"] = r["tool_calls_json"]
            if include_thinking and r["thinking"]:
                item["thinking"] = r["thinking"]
            turns.append(item)
        return {
            "session": dict(sess),
            "turns": turns,
        }

    def search_turns(
        self,
        query: str,
        *,
        client: str | None = None,
        project: str | None = None,
        role: str | None = None,
        since: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        fts_query = _safe_fts_query(query)
        if not fts_query:
            return []
        clauses = ["turns_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if client:
            clauses.append("t.client = ?")
            params.append(client)
        if project:
            clauses.append("s.project_path LIKE ?")
            params.append(f"%{project}%")
        if role:
            clauses.append("t.role = ?")
            params.append(role)
        if since:
            clauses.append("COALESCE(t.timestamp, s.updated_at) >= ?")
            params.append(since)
        where = " AND ".join(clauses)
        sql = f"""
            SELECT
                t.client,
                t.session_id,
                t.turn_index,
                t.role,
                t.timestamp,
                s.project_path,
                s.title AS session_title,
                snippet(turns_fts, 0, '[', ']', '...', 32) AS snippet
            FROM turns_fts
            JOIN turns t ON t.id = turns_fts.rowid
            JOIN sessions s ON s.client = t.client AND s.session_id = t.session_id
            WHERE {where}
            ORDER BY bm25(turns_fts)
            LIMIT ?
        """
        params.append(max(1, min(limit, 100)))
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def list_documents(
        self,
        *,
        client: str | None = None,
        kind: str | None = None,
        scope: str | None = None,
        project: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if client:
            clauses.append("client = ?")
            params.append(client)
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if scope:
            clauses.append("scope = ?")
            params.append(scope)
        if project:
            clauses.append("project_path LIKE ?")
            params.append(f"%{project}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT doc_id, client, kind, scope, project_path, file_path, title, updated_at,
                   LENGTH(content) AS char_count
            FROM documents
            {where}
            ORDER BY updated_at DESC
            LIMIT ?
        """
        params.append(max(1, min(limit, 500)))
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def search_documents(
        self,
        query: str,
        *,
        client: str | None = None,
        kind: str | None = None,
        project: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        fts_query = _safe_fts_query(query)
        if not fts_query:
            return []
        clauses = ["documents_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if client:
            clauses.append("d.client = ?")
            params.append(client)
        if kind:
            clauses.append("d.kind = ?")
            params.append(kind)
        if project:
            clauses.append("d.project_path LIKE ?")
            params.append(f"%{project}%")
        where = " AND ".join(clauses)
        sql = f"""
            SELECT
                d.doc_id,
                d.client,
                d.kind,
                d.scope,
                d.project_path,
                d.file_path,
                d.title,
                d.updated_at,
                snippet(documents_fts, 1, '[', ']', '...', 32) AS snippet
            FROM documents_fts
            JOIN documents d ON d.id = documents_fts.rowid
            WHERE {where}
            ORDER BY bm25(documents_fts)
            LIMIT ?
        """
        params.append(max(1, min(limit, 100)))
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def read_document(self, id_or_path: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT doc_id, client, kind, scope, project_path, file_path, title, content, sha256, updated_at "
                "FROM documents WHERE doc_id = ? OR file_path = ?",
                (id_or_path, str(Path(id_or_path).expanduser().resolve()) if "/" in id_or_path else id_or_path),
            ).fetchone()
        return dict(row) if row else None

    def distinct_project_paths(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT project_path FROM sessions
                WHERE project_path IS NOT NULL AND project_path != ''
                UNION
                SELECT DISTINCT project_path FROM documents
                WHERE project_path IS NOT NULL AND project_path != ''
                """
            ).fetchall()
        return [r[0] for r in rows if r[0]]
