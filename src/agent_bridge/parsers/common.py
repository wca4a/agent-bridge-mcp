"""Shared data models and utilities for client parsers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def safe_iterdir(path: Path) -> list[Path]:
    try:
        if not path.is_dir():
            return []
        return sorted(path.iterdir())
    except OSError:
        return []


def safe_rglob(path: Path, pattern: str) -> Iterator[Path]:
    """Recursively yield files matching suffix/name pattern, skipping unreadable dirs."""
    if not path.is_dir():
        return
    for root, dirs, files in os.walk(path, onerror=lambda _err: None):
        dirs.sort()
        files.sort()
        root_p = Path(root)
        for name in files:
            candidate = root_p / name
            if candidate.match(pattern):
                yield candidate


def iter_jsonl_dicts(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a JSONL file, skipping malformed lines."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError:
        return

SECRET_PATTERNS = (
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
)


@dataclass
class ParsedTurn:
    turn_index: int
    role: str  # "user" | "assistant" | "tool" | "system"
    text: str
    thinking: str | None = None
    tool_calls_json: str | None = None
    timestamp: str | None = None
    model: str | None = None


@dataclass
class ParsedSession:
    session_id: str
    client: str  # "claude" | "codex" | "antigravity"
    project_path: str | None
    title: str | None
    started_at: str | None
    updated_at: str | None
    source_path: str
    is_subagent: bool = False
    parent_session_id: str | None = None
    turns: list[ParsedTurn] = field(default_factory=list)


@dataclass
class ParsedDocument:
    doc_id: str
    client: str  # "claude" | "codex" | "antigravity" | "shared"
    kind: str  # "memory" | "prompt" | "rule" | "skill" | "artifact" | "config"
    scope: str  # "global" | "project" | "session"
    project_path: str | None
    file_path: str
    title: str
    content: str
    sha256: str
    updated_at: str


def make_doc_id(file_path: Path) -> str:
    return hashlib.sha256(str(file_path.resolve()).encode("utf-8")).hexdigest()[:16]


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_iso_mtime(path: Path) -> str:
    try:
        ts = path.stat().st_mtime
        return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except OSError:
        return datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")


def encode_claude_project_path(project_path: Path | str) -> str:
    """Encode an absolute path the way Claude Code names ~/.claude/projects/<dir>."""
    normalized = str(Path(project_path).expanduser().resolve())
    return re.sub(r"[^A-Za-z0-9]", "-", normalized)


def redact_secrets(text: str) -> str:
    if not text:
        return text
    out = text
    for pattern in SECRET_PATTERNS:
        if pattern.groups:
            out = pattern.sub(r"\1[REDACTED]", out)
        else:
            out = pattern.sub("[REDACTED]", out)
    return out


def summarize_title(text: str | None, max_len: int = 100) -> str | None:
    if not text:
        return None
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return None
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def extract_content_blocks(content: Any) -> tuple[str, list[dict[str, Any]], str | None]:
    """Extract (text, tool_calls, thinking) from string or structured content blocks."""
    if content is None:
        return "", [], None
    if isinstance(content, str):
        return content, [], None
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content), [], None

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type", "")).lower()
        if btype in ("text", "input_text", "output_text"):
            val = block.get("text")
            if isinstance(val, str) and val.strip():
                text_parts.append(val)
        elif btype in ("thinking", "reasoning", "summary_text"):
            val = block.get("thinking") or block.get("text") or block.get("summary")
            if isinstance(val, str) and val.strip():
                thinking_parts.append(val)
        elif btype in ("tool_use", "function_call", "custom_tool_call"):
            tool_calls.append(
                {
                    "id": block.get("id") or block.get("call_id"),
                    "name": block.get("name"),
                    "input": block.get("input") or block.get("arguments"),
                }
            )
        elif btype in ("tool_result", "function_call_output"):
            inner = block.get("content") or block.get("output")
            if isinstance(inner, str):
                text_parts.append(inner)
            elif isinstance(inner, list):
                sub_text, _, _ = extract_content_blocks(inner)
                if sub_text:
                    text_parts.append(sub_text)
        elif "text" in block and isinstance(block["text"], str):
            text_parts.append(block["text"])

    return (
        "\n".join(text_parts).strip(),
        tool_calls,
        "\n".join(thinking_parts).strip() or None,
    )


def compact_json(data: Any, max_chars: int = 8000) -> str | None:
    if not data:
        return None
    raw = json.dumps(data, ensure_ascii=False)
    if len(raw) > max_chars:
        return raw[: max_chars - 3] + "..."
    return raw


def read_text_file(path: Path, max_bytes: int = 512_000) -> str | None:
    try:
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size > max_bytes:
            with path.open("rb") as f:
                raw = f.read(max_bytes)
            return raw.decode("utf-8", errors="replace") + "\n\n[...truncated...]"
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def make_document(
    *,
    client: str,
    kind: str,
    scope: str,
    project_path: str | None,
    file_path: Path,
    title: str | None = None,
    redact: bool = False,
) -> ParsedDocument | None:
    content = read_text_file(file_path)
    if content is None:
        return None
    if redact:
        content = redact_secrets(content)
    resolved = file_path.resolve()
    doc_title = title or resolved.name
    # Extract first markdown H1 if present and no custom title was given
    if not title and resolved.suffix.lower() == ".md":
        for line in content.splitlines()[:10]:
            stripped = line.strip()
            if stripped.startswith("# "):
                doc_title = stripped[2:].strip()
                break
    return ParsedDocument(
        doc_id=make_doc_id(resolved),
        client=client,
        kind=kind,
        scope=scope,
        project_path=project_path,
        file_path=str(resolved),
        title=doc_title,
        content=content,
        sha256=content_sha256(content),
        updated_at=safe_iso_mtime(resolved),
    )
