"""Parser and document discovery for Google Antigravity (~/.gemini/antigravity)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from .common import (
    ParsedDocument,
    ParsedSession,
    ParsedTurn,
    compact_json,
    iter_jsonl_dicts,
    make_document,
    redact_secrets,
    safe_iso_mtime,
    safe_iterdir,
    safe_rglob,
    summarize_title,
)

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
WORKSPACE_PATH_RE = re.compile(r"(?:workspace|cwd|project_root)[\"']?\s*[:=]\s*[\"']?(/[^\"'\s\n]+)")


def discover_antigravity_transcripts(
    antigravity_dir: Path,
    antigravity_cli_dir: Path,
) -> Iterator[Path]:
    """Yield Antigravity transcript JSONL paths from desktop and CLI brains."""
    seen_convs: set[str] = set()
    for base in (antigravity_dir, antigravity_cli_dir):
        for conv_dir in safe_iterdir(base / "brain"):
            if not conv_dir.is_dir():
                continue
            conv_id = conv_dir.name
            if conv_id in seen_convs:
                continue
            logs_dir = conv_dir / ".system_generated" / "logs"
            compact = logs_dir / "transcript.jsonl"
            full = logs_dir / "transcript_full.jsonl"
            if compact.is_file():
                seen_convs.add(conv_id)
                yield compact
            elif full.is_file():
                seen_convs.add(conv_id)
                yield full
            else:
                for candidate in safe_iterdir(conv_dir):
                    if candidate.is_file() and candidate.suffix == ".jsonl":
                        seen_convs.add(conv_id)
                        yield candidate
                        break


def _extract_conv_id(path: Path) -> str:
    parts = path.parts
    if "brain" in parts:
        idx = parts.index("brain")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return path.stem


def _clean_user_input(raw: str) -> str:
    match = USER_REQUEST_RE.search(raw)
    if match:
        return match.group(1).strip()
    return raw.strip()


def parse_antigravity_transcript(path: Path, *, redact: bool = False) -> ParsedSession | None:
    resolved = path.resolve()
    conv_id = _extract_conv_id(resolved)
    project_path: str | None = None
    title: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    turns: list[ParsedTurn] = []

    if not resolved.is_file():
        return None

    for obj in iter_jsonl_dicts(resolved):
        ts = obj.get("created_at") or obj.get("timestamp")
        if isinstance(ts, str) and ts:
            if started_at is None:
                started_at = ts
            updated_at = ts

        if not project_path:
            for key in ("workspace", "project_path", "cwd"):
                val = obj.get(key)
                if isinstance(val, str) and val.startswith("/"):
                    project_path = val
                    break

        step_type = str(obj.get("type", "")).upper()
        source = str(obj.get("source", "")).upper()
        content = obj.get("content")
        text = content if isinstance(content, str) else ""
        thinking = obj.get("thinking") if isinstance(obj.get("thinking"), str) else None
        tool_calls = obj.get("tool_calls") if isinstance(obj.get("tool_calls"), list) else None
        model = obj.get("model") if isinstance(obj.get("model"), str) else None

        if step_type == "USER_INPUT" or source == "USER_EXPLICIT":
            role = "user"
            text = _clean_user_input(text)
            if title is None and text:
                title = summarize_title(text)
        elif step_type == "PLANNER_RESPONSE":
            role = "assistant"
        elif step_type in ("GENERIC", "TOOL_RESPONSE", "COMMAND_OUTPUT"):
            role = "tool"
        else:
            role = "assistant" if source == "MODEL" else "system"

        if not text and not thinking and not tool_calls:
            continue
        if redact:
            text = redact_secrets(text)
            if thinking:
                thinking = redact_secrets(thinking)

        turns.append(
            ParsedTurn(
                turn_index=len(turns),
                role=role,
                text=text,
                thinking=thinking,
                tool_calls_json=compact_json(tool_calls),
                timestamp=ts if isinstance(ts, str) else None,
                model=model,
            )
        )

    mtime_iso = safe_iso_mtime(resolved)
    return ParsedSession(
        session_id=conv_id,
        client="antigravity",
        project_path=project_path,
        title=title or f"Antigravity conversation {conv_id[:8]}",
        started_at=started_at or mtime_iso,
        updated_at=updated_at or mtime_iso,
        source_path=str(resolved),
        turns=turns,
    )


def discover_antigravity_document_specs(
    *,
    antigravity_dir: Path,
    antigravity_cli_dir: Path,
    gemini_config_dir: Path,
    gemini_dir: Path,
    agents_dir: Path,
    project_dirs: list[Path],
) -> list[tuple[Path, str, str, str | None]]:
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

    # Global Antigravity / Gemini rules, skills, settings
    add(gemini_dir / "GEMINI.md", "prompt", "global", None)
    add(antigravity_cli_dir / "settings.json", "config", "global", None)

    for md in safe_rglob(gemini_config_dir, "*.md"):
        kind = "skill" if md.name == "SKILL.md" else "rule"
        add(md, kind, "global", None)

    for md in safe_rglob(agents_dir / "rules", "*.md"):
        add(md, "rule", "global", None)
    for md in safe_rglob(agents_dir / "skills", "SKILL.md"):
        add(md, "skill", "global", None)

    # Brain artifacts & memory markdown files (excluding .system_generated and scratch)
    for base in (antigravity_dir, antigravity_cli_dir):
        for conv_dir in safe_iterdir(base / "brain"):
            if not conv_dir.is_dir():
                continue
            for md in safe_iterdir(conv_dir):
                if md.is_file() and md.suffix == ".md":
                    add(md, "artifact", "session", None)
        for md in safe_rglob(base / "knowledge", "*.md"):
            add(md, "memory", "global", None)

    # Project-level GEMINI.md, .agents/rules, .agents/skills
    for proj in project_dirs:
        pstr = str(proj)
        add(proj / "GEMINI.md", "prompt", "project", pstr)
        for agent_dirname in (".agents", ".agent"):
            adir = proj / agent_dirname
            if not adir.is_dir():
                continue
            for md in safe_rglob(adir / "rules", "*.md"):
                add(md, "rule", "project", pstr)
            for md in safe_rglob(adir / "skills", "SKILL.md"):
                add(md, "skill", "project", pstr)

    return specs


def load_antigravity_document(
    path: Path,
    kind: str,
    scope: str,
    project_path: str | None,
    *,
    redact: bool = False,
) -> ParsedDocument | None:
    return make_document(
        client="antigravity",
        kind=kind,
        scope=scope,
        project_path=project_path,
        file_path=path,
        redact=redact,
    )
