"""Parser and document discovery for OpenAI Codex CLI (~/.codex)."""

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
    extract_content_blocks,
    iter_jsonl_dicts,
    make_document,
    redact_secrets,
    safe_iso_mtime,
    safe_rglob,
    summarize_title,
)

UUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)


def discover_codex_transcripts(codex_dir: Path) -> Iterator[Path]:
    yield from safe_rglob(codex_dir / "sessions", "*.jsonl")


def parse_codex_transcript(path: Path, *, redact: bool = False) -> ParsedSession | None:
    resolved = path.resolve()
    m = UUID_RE.search(path.stem)
    session_id = m.group(1) if m else path.stem
    project_path: str | None = None
    title: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    model: str | None = None

    response_turns: list[ParsedTurn] = []
    event_turns: list[ParsedTurn] = []

    if not resolved.is_file():
        return None

    for obj in iter_jsonl_dicts(resolved):
        ts = obj.get("timestamp")
        if isinstance(ts, str) and ts:
            if started_at is None:
                started_at = ts
            updated_at = ts

        rec_type = str(obj.get("type", "")).lower()
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}

        if rec_type == "session_meta":
            if isinstance(payload.get("id"), str) and payload["id"]:
                session_id = payload["id"]
            if isinstance(payload.get("cwd"), str) and payload["cwd"]:
                project_path = payload["cwd"]
            if isinstance(payload.get("model"), str) and payload["model"]:
                model = payload["model"]
            continue

        if rec_type == "turn_context":
            if not project_path and isinstance(payload.get("cwd"), str) and payload["cwd"]:
                project_path = payload["cwd"]
            if isinstance(payload.get("model"), str) and payload["model"]:
                model = payload["model"]
            continue

        if rec_type == "response_item":
            ptype = str(payload.get("type", "")).lower()
            if ptype == "message":
                role = str(payload.get("role", "assistant")).lower()
                if role not in ("user", "assistant", "system", "developer"):
                    role = "assistant"
                if role == "developer":
                    role = "system"
                text, tool_calls, thinking = extract_content_blocks(payload.get("content"))
                if not text and not tool_calls and not thinking:
                    continue
                if redact:
                    text = redact_secrets(text)
                    if thinking:
                        thinking = redact_secrets(thinking)
                if role == "user" and title is None and text:
                    title = summarize_title(text)
                response_turns.append(
                    ParsedTurn(
                        turn_index=len(response_turns),
                        role=role,
                        text=text,
                        thinking=thinking,
                        tool_calls_json=compact_json(tool_calls),
                        timestamp=ts if isinstance(ts, str) else None,
                        model=model,
                    )
                )
            elif ptype in ("function_call", "custom_tool_call"):
                call = {
                    "id": payload.get("call_id") or payload.get("id"),
                    "name": payload.get("name"),
                    "input": payload.get("arguments") or payload.get("input"),
                }
                response_turns.append(
                    ParsedTurn(
                        turn_index=len(response_turns),
                        role="assistant",
                        text="",
                        tool_calls_json=compact_json([call]),
                        timestamp=ts if isinstance(ts, str) else None,
                        model=model,
                    )
                )
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                out = payload.get("output")
                text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                if redact:
                    text = redact_secrets(text)
                if text:
                    response_turns.append(
                        ParsedTurn(
                            turn_index=len(response_turns),
                            role="tool",
                            text=text,
                            timestamp=ts if isinstance(ts, str) else None,
                            model=model,
                        )
                    )
            elif ptype == "reasoning":
                summary = payload.get("summary")
                text, _, thinking = extract_content_blocks(summary)
                thought = thinking or text
                if thought:
                    if redact:
                        thought = redact_secrets(thought)
                    response_turns.append(
                        ParsedTurn(
                            turn_index=len(response_turns),
                            role="assistant",
                            text="",
                            thinking=thought,
                            timestamp=ts if isinstance(ts, str) else None,
                            model=model,
                        )
                    )
            continue

        if rec_type == "event_msg":
            ptype = str(payload.get("type", "")).lower()
            if ptype == "user_message":
                msg = payload.get("message") or payload.get("text")
                if isinstance(msg, str) and msg.strip():
                    if redact:
                        msg = redact_secrets(msg)
                    if title is None:
                        title = summarize_title(msg)
                    event_turns.append(
                        ParsedTurn(
                            turn_index=len(event_turns),
                            role="user",
                            text=msg.strip(),
                            timestamp=ts if isinstance(ts, str) else None,
                            model=model,
                        )
                    )
            elif ptype == "agent_message":
                msg = payload.get("message") or payload.get("text")
                if isinstance(msg, str) and msg.strip():
                    if redact:
                        msg = redact_secrets(msg)
                    event_turns.append(
                        ParsedTurn(
                            turn_index=len(event_turns),
                            role="assistant",
                            text=msg.strip(),
                            timestamp=ts if isinstance(ts, str) else None,
                            model=model,
                        )
                    )
            continue

        # Fallback: top-level message object
        if rec_type == "message" or isinstance(obj.get("role"), str):
            role = str(obj.get("role", "assistant")).lower()
            if role in ("user", "assistant", "system"):
                text, tool_calls, thinking = extract_content_blocks(obj.get("content"))
                if text or tool_calls or thinking:
                    if redact:
                        text = redact_secrets(text)
                    if role == "user" and title is None and text:
                        title = summarize_title(text)
                    response_turns.append(
                        ParsedTurn(
                            turn_index=len(response_turns),
                            role=role,
                            text=text,
                            thinking=thinking,
                            tool_calls_json=compact_json(tool_calls),
                            timestamp=ts if isinstance(ts, str) else None,
                            model=model,
                        )
                    )

    turns = response_turns if response_turns else event_turns
    for i, t in enumerate(turns):
        t.turn_index = i

    mtime_iso = safe_iso_mtime(resolved)
    return ParsedSession(
        session_id=session_id,
        client="codex",
        project_path=project_path,
        title=title or f"Codex session {session_id[:8]}",
        started_at=started_at or mtime_iso,
        updated_at=updated_at or mtime_iso,
        source_path=str(resolved),
        turns=turns,
    )


def discover_codex_document_specs(
    codex_dir: Path,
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

    # Global Codex files
    add(codex_dir / "AGENTS.md", "prompt", "global", None)
    add(codex_dir / "AGENTS.override.md", "prompt", "global", None)
    add(codex_dir / "config.toml", "config", "global", None)

    for md in safe_rglob(codex_dir / "memories", "*.md"):
        add(md, "memory", "global", None)

    for md in safe_rglob(codex_dir / "skills", "SKILL.md"):
        add(md, "skill", "global", None)

    # Project-level AGENTS.md
    for proj in project_dirs:
        pstr = str(proj)
        add(proj / "AGENTS.md", "prompt", "project", pstr)
        add(proj / "AGENTS.override.md", "prompt", "project", pstr)

    return specs


def load_codex_document(
    path: Path,
    kind: str,
    scope: str,
    project_path: str | None,
    *,
    redact: bool = False,
) -> ParsedDocument | None:
    return make_document(
        client="codex",
        kind=kind,
        scope=scope,
        project_path=project_path,
        file_path=path,
        redact=redact,
    )
