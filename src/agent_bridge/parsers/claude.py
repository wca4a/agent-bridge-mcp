"""Parser and document discovery for Claude Code (~/.claude)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from .common import (
    ParsedDocument,
    ParsedSession,
    ParsedTurn,
    compact_json,
    extract_content_blocks,
    make_document,
    redact_secrets,
    safe_iso_mtime,
    safe_iterdir,
    safe_rglob,
    summarize_title,
)


def discover_claude_transcripts(claude_dir: Path) -> Iterator[tuple[Path, bool, str | None]]:
    """Yield (jsonl_path, is_subagent, parent_session_id) for Claude Code sessions."""
    projects_dir = claude_dir / "projects"
    for proj_dir in safe_iterdir(projects_dir):
        if not proj_dir.is_dir():
            continue
        for item in safe_iterdir(proj_dir):
            if item.is_file() and item.suffix == ".jsonl":
                yield item, False, None
            elif item.is_dir():
                subagents_dir = item / "subagents"
                for sub in safe_iterdir(subagents_dir):
                    if sub.is_file() and sub.suffix == ".jsonl":
                        yield sub, True, item.name


def _best_effort_decode_project_dir(encoded: str) -> str | None:
    if not encoded.startswith("-"):
        return None
    candidate = Path("/" + encoded.lstrip("-").replace("-", "/"))
    if candidate.exists():
        return str(candidate)
    return None


def parse_claude_transcript(
    path: Path,
    *,
    is_subagent: bool = False,
    parent_session_id: str | None = None,
    redact: bool = False,
) -> ParsedSession | None:
    resolved = path.resolve()
    session_id = path.stem
    project_path: str | None = None
    title: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    turns: list[ParsedTurn] = []

    try:
        fh = resolved.open("r", encoding="utf-8", errors="replace")
    except OSError:
        return None

    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            if not project_path and isinstance(obj.get("cwd"), str) and obj["cwd"]:
                project_path = obj["cwd"]
            if isinstance(obj.get("sessionId"), str) and obj["sessionId"] and not is_subagent:
                session_id = obj["sessionId"]

            ts = obj.get("timestamp")
            if isinstance(ts, str) and ts:
                if started_at is None:
                    started_at = ts
                updated_at = ts

            entry_type = str(obj.get("type", "")).lower()
            if entry_type == "summary":
                summ = obj.get("summary")
                if isinstance(summ, str) and summ.strip():
                    title = summarize_title(summ)
                continue

            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            role_raw = str(msg.get("role") or entry_type).lower()
            if role_raw not in ("user", "assistant", "system"):
                continue

            text, tool_calls, thinking = extract_content_blocks(msg.get("content"))
            raw_content = msg.get("content")
            is_tool_result_only = (
                role_raw == "user"
                and isinstance(raw_content, list)
                and len(raw_content) > 0
                and all(
                    isinstance(b, dict) and str(b.get("type", "")).lower() == "tool_result"
                    for b in raw_content
                )
            )
            role = "tool" if is_tool_result_only else role_raw

            if not text and not tool_calls and not thinking:
                continue
            if redact:
                text = redact_secrets(text)
                if thinking:
                    thinking = redact_secrets(thinking)

            if role == "user" and title is None and text:
                title = summarize_title(text)

            turns.append(
                ParsedTurn(
                    turn_index=len(turns),
                    role=role,
                    text=text,
                    thinking=thinking,
                    tool_calls_json=compact_json(tool_calls),
                    timestamp=ts if isinstance(ts, str) else None,
                    model=msg.get("model") if isinstance(msg.get("model"), str) else None,
                )
            )

    if not project_path:
        encoded_dir = path.parent.parent.name if is_subagent else path.parent.name
        project_path = _best_effort_decode_project_dir(encoded_dir)

    mtime_iso = safe_iso_mtime(resolved)
    return ParsedSession(
        session_id=session_id,
        client="claude",
        project_path=project_path,
        title=title or f"Claude session {session_id[:8]}",
        started_at=started_at or mtime_iso,
        updated_at=updated_at or mtime_iso,
        source_path=str(resolved),
        is_subagent=is_subagent,
        parent_session_id=parent_session_id,
        turns=turns,
    )


def discover_claude_document_specs(
    claude_dir: Path,
    project_dirs: list[Path],
    encoded_to_project: dict[str, str],
) -> list[tuple[Path, str, str, str | None]]:
    """Return list of (path, kind, scope, project_path) for Claude memories & prompt files."""
    specs: list[tuple[Path, str, str, str | None]] = []
    seen: set[Path] = set()

    def add(path: Path, kind: str, scope: str, project_path: str | None) -> None:
        if not path.is_file():
            return
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        specs.append((resolved, kind, scope, project_path))

    # Global Claude files
    add(claude_dir / "CLAUDE.md", "prompt", "global", None)
    add(claude_dir / "settings.json", "config", "global", None)
    for sub, kind in (("commands", "prompt"), ("skills", "skill"), ("agents", "prompt"), ("memory", "memory")):
        for md in safe_rglob(claude_dir / sub, "*.md"):
            add(md, kind, "global", None)

    # Auto-memory under ~/.claude/projects/<encoded>/memory/*.md
    for proj_dir in safe_iterdir(claude_dir / "projects"):
        if not proj_dir.is_dir():
            continue
        mem_dir = proj_dir / "memory"
        if mem_dir.is_dir():
            proj_path = encoded_to_project.get(proj_dir.name) or _best_effort_decode_project_dir(
                proj_dir.name
            )
            for md in safe_rglob(mem_dir, "*.md"):
                add(md, "memory", "project", proj_path)

    # Project-level CLAUDE.md, commands, skills
    for proj in project_dirs:
        pstr = str(proj)
        add(proj / "CLAUDE.md", "prompt", "project", pstr)
        add(proj / "CLAUDE.local.md", "prompt", "project", pstr)
        add(proj / ".claude" / "CLAUDE.md", "prompt", "project", pstr)
        add(proj / ".claude" / "CLAUDE.local.md", "prompt", "project", pstr)
        for sub, kind in (("commands", "prompt"), ("skills", "skill"), ("rules", "rule")):
            for md in safe_rglob(proj / ".claude" / sub, "*.md"):
                add(md, kind, "project", pstr)

    return specs


def load_claude_document(
    path: Path,
    kind: str,
    scope: str,
    project_path: str | None,
    *,
    redact: bool = False,
) -> ParsedDocument | None:
    return make_document(
        client="claude",
        kind=kind,
        scope=scope,
        project_path=project_path,
        file_path=path,
        redact=redact,
    )
