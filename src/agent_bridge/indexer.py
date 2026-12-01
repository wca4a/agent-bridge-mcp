"""Incremental multi-client indexer and project auto-discovery."""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .config import BridgeConfig
from .db import BridgeDB
from .parsers.antigravity import (
    discover_antigravity_document_specs,
    discover_antigravity_transcripts,
    load_antigravity_document,
    parse_antigravity_transcript,
)
from .parsers.claude import (
    discover_claude_document_specs,
    discover_claude_transcripts,
    load_claude_document,
    parse_claude_transcript,
)
from .parsers.codex import (
    discover_codex_document_specs,
    discover_codex_transcripts,
    load_codex_document,
    parse_codex_transcript,
)
from .parsers.common import encode_claude_project_path

SKIP_DIR_NAMES = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".next",
    "dist",
    "build",
    "target",
    ".cache",
}
PROJECT_MARKER_FILES = {"CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", "AGENTS.override.md", "GEMINI.md"}
PROJECT_MARKER_DIRS = {".claude", ".agents", ".agent"}


@dataclass
class SyncReport:
    sessions_indexed: int = 0
    documents_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_removed: int = 0
    discovered_projects: list[str] = None  # type: ignore[assignment]
    duration_ms: int = 0
    skipped_locked: bool = False

    def __post_init__(self) -> None:
        if self.discovered_projects is None:
            self.discovered_projects = []

    def to_dict(self) -> dict:
        return {
            "sessions_indexed": self.sessions_indexed,
            "documents_indexed": self.documents_indexed,
            "files_skipped_unchanged": self.files_skipped_unchanged,
            "files_removed": self.files_removed,
            "discovered_projects_count": len(self.discovered_projects),
            "duration_ms": self.duration_ms,
            "skipped_locked": self.skipped_locked,
        }


def scan_roots_for_projects(roots: list[Path], max_depth: int = 3) -> list[Path]:
    """Walk configured root folders up to max_depth to find repos with prompt/rule files."""
    found: set[Path] = set()
    for root in roots:
        resolved_root = root.expanduser().resolve()
        if not resolved_root.is_dir():
            continue
        root_depth = len(resolved_root.parts)
        for current, dirs, files in os.walk(resolved_root):
            cur_path = Path(current)
            depth = len(cur_path.parts) - root_depth
            if any(f in PROJECT_MARKER_FILES for f in files) or any(
                d in PROJECT_MARKER_DIRS for d in dirs
            ):
                found.add(cur_path)
            if depth >= max_depth:
                dirs[:] = []
                continue
            dirs[:] = [
                d
                for d in dirs
                if d not in SKIP_DIR_NAMES and not (d.startswith(".") and d not in PROJECT_MARKER_DIRS)
            ]
    return sorted(found)


class BridgeIndexer:
    def __init__(self, cfg: BridgeConfig, db: BridgeDB) -> None:
        self.cfg = cfg
        self.db = db
        self._last_sync_monotonic: float = 0.0
        self._thread_lock = threading.Lock()

    @property
    def lock_path(self) -> Path:
        return self.cfg.app_dir / "sync.lock"

    @contextmanager
    def _acquire_sync_lock(self, *, blocking: bool) -> Iterator[bool]:
        """Serialize index writes across threads and processes without blocking WAL readers."""
        acquired_thread = self._thread_lock.acquire(blocking=blocking)
        if not acquired_thread:
            yield False
            return
        fh = None
        acquired_file = False
        try:
            self.cfg.ensure_dirs()
            fh = self.lock_path.open("a+", encoding="utf-8")
            if fcntl is not None:
                flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    fcntl.flock(fh.fileno(), flags)
                    acquired_file = True
                except BlockingIOError:
                    yield False
                    return
            else:
                acquired_file = True
            yield True
        finally:
            if fh is not None:
                if acquired_file and fcntl is not None:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                fh.close()
            self._thread_lock.release()

    def sync_if_stale(self) -> SyncReport | None:
        now = time.monotonic()
        if self._last_sync_monotonic > 0 and (now - self._last_sync_monotonic) < self.cfg.sync_min_interval_sec:
            return None
        return self.sync(force=False, blocking=False)

    def sync(self, *, force: bool = False, blocking: bool = True) -> SyncReport:
        t0 = time.monotonic()
        report = SyncReport()
        with self._acquire_sync_lock(blocking=blocking) as acquired:
            if not acquired:
                report.skipped_locked = True
                report.duration_ms = int((time.monotonic() - t0) * 1000)
                return report

            existing = {} if force else self.db.get_indexed_files()
            live_paths: set[str] = set()

            def needs_index(path: Path) -> tuple[bool, float, int]:
                try:
                    st = path.stat()
                except OSError:
                    return False, 0.0, 0
                key = str(path.resolve())
                live_paths.add(key)
                prev = existing.get(key)
                if prev and abs(prev[0] - st.st_mtime) < 1e-6 and prev[1] == st.st_size:
                    report.files_skipped_unchanged += 1
                    return False, st.st_mtime, st.st_size
                return True, st.st_mtime, st.st_size

            # 1. Index Claude transcripts
            for path, is_subagent, parent_id in discover_claude_transcripts(self.cfg.claude_dir):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                sess = parse_claude_transcript(
                    path,
                    is_subagent=is_subagent,
                    parent_session_id=parent_id,
                    redact=self.cfg.redact_secrets,
                )
                if sess:
                    self.db.upsert_session(
                        sess, file_kind="session:claude", mtime=mtime, size=size
                    )
                    report.sessions_indexed += 1

            # 2. Index Codex transcripts
            for path in discover_codex_transcripts(self.cfg.codex_dir):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                sess = parse_codex_transcript(path, redact=self.cfg.redact_secrets)
                if sess:
                    self.db.upsert_session(
                        sess, file_kind="session:codex", mtime=mtime, size=size
                    )
                    report.sessions_indexed += 1

            # 3. Index Antigravity transcripts
            for path in discover_antigravity_transcripts(
                self.cfg.antigravity_dir, self.cfg.antigravity_cli_dir
            ):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                sess = parse_antigravity_transcript(path, redact=self.cfg.redact_secrets)
                if sess:
                    self.db.upsert_session(
                        sess, file_kind="session:antigravity", mtime=mtime, size=size
                    )
                    report.sessions_indexed += 1

            # 4. Auto-discover project directories from indexed sessions + configured project_roots
            discovered_set: set[Path] = set()
            for raw_proj in self.db.distinct_project_paths():
                p = Path(raw_proj).expanduser()
                if p.is_dir():
                    discovered_set.add(p.resolve())
            for p in self.cfg.discovered_projects:
                if p.expanduser().is_dir():
                    discovered_set.add(p.expanduser().resolve())
            for p in scan_roots_for_projects(
                self.cfg.project_roots, max_depth=self.cfg.max_scan_depth
            ):
                discovered_set.add(p)

            all_projects = sorted(discovered_set)
            self.cfg.discovered_projects = all_projects
            report.discovered_projects = [str(p) for p in all_projects]

            encoded_to_project = {encode_claude_project_path(p): str(p) for p in all_projects}

            # 5. Index Claude documents
            for path, kind, scope, proj_path in discover_claude_document_specs(
                self.cfg.claude_dir, all_projects, encoded_to_project
            ):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                doc = load_claude_document(
                    path, kind, scope, proj_path, redact=self.cfg.redact_secrets
                )
                if doc:
                    self.db.upsert_document(
                        doc, file_kind=f"doc:claude:{kind}", mtime=mtime, size=size
                    )
                    report.documents_indexed += 1

            # 6. Index Codex documents
            for path, kind, scope, proj_path in discover_codex_document_specs(
                self.cfg.codex_dir, all_projects
            ):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                doc = load_codex_document(
                    path, kind, scope, proj_path, redact=self.cfg.redact_secrets
                )
                if doc:
                    self.db.upsert_document(
                        doc, file_kind=f"doc:codex:{kind}", mtime=mtime, size=size
                    )
                    report.documents_indexed += 1

            # 7. Index Antigravity documents
            for path, kind, scope, proj_path in discover_antigravity_document_specs(
                antigravity_dir=self.cfg.antigravity_dir,
                antigravity_cli_dir=self.cfg.antigravity_cli_dir,
                gemini_config_dir=self.cfg.gemini_config_dir,
                gemini_dir=self.cfg.gemini_dir,
                agents_dir=self.cfg.agents_dir,
                project_dirs=all_projects,
            ):
                changed, mtime, size = needs_index(path)
                if not changed:
                    continue
                doc = load_antigravity_document(
                    path, kind, scope, proj_path, redact=self.cfg.redact_secrets
                )
                if doc:
                    self.db.upsert_document(
                        doc, file_kind=f"doc:antigravity:{kind}", mtime=mtime, size=size
                    )
                    report.documents_indexed += 1

            report.files_removed = self.db.remove_missing_files(live_paths)
            self._last_sync_monotonic = time.monotonic()
            report.duration_ms = int((self._last_sync_monotonic - t0) * 1000)
            return report
