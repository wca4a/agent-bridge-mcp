"""Unit tests for Claude, Codex, and Antigravity transcript parsers."""

from __future__ import annotations

import json
from pathlib import Path

from agent_bridge.parsers.antigravity import parse_antigravity_transcript
from agent_bridge.parsers.claude import parse_claude_transcript
from agent_bridge.parsers.codex import parse_codex_transcript


def test_parse_claude_transcript(tmp_path: Path) -> None:
    proj_dir = tmp_path / "projects" / "-Users-alice-myrepo"
    proj_dir.mkdir(parents=True)
    transcript = proj_dir / "sess-123.jsonl"
    lines = [
        {
            "type": "user",
            "sessionId": "sess-123",
            "cwd": "/Users/alice/myrepo",
            "timestamp": "2026-12-01T10:00:00Z",
            "message": {"role": "user", "content": "Fix the auth middleware bug"},
        },
        {
            "type": "assistant",
            "sessionId": "sess-123",
            "timestamp": "2026-12-01T10:00:05Z",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4",
                "content": [
                    {"type": "thinking", "thinking": "Inspect middleware.py"},
                    {"type": "text", "text": "Checking middleware with token sk-ant-1234567890abcdefghij1234"},
                    {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "middleware.py"}},
                ],
            },
        },
        {
            "type": "user",
            "sessionId": "sess-123",
            "timestamp": "2026-12-01T10:00:06Z",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "def auth(): pass"}],
            },
        },
        {"type": "summary", "summary": "Auth middleware fix"},
    ]
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    sess = parse_claude_transcript(transcript, redact=True)
    assert sess is not None
    assert sess.client == "claude"
    assert sess.session_id == "sess-123"
    assert sess.project_path == "/Users/alice/myrepo"
    assert sess.title == "Auth middleware fix"
    assert len(sess.turns) == 3
    assert [t.role for t in sess.turns] == ["user", "assistant", "tool"]
    assert "[REDACTED]" in sess.turns[1].text
    assert sess.turns[1].thinking == "Inspect middleware.py"
    assert sess.turns[1].tool_calls_json is not None


def test_parse_codex_transcript(tmp_path: Path) -> None:
    session_file = tmp_path / "rollout-2026-12-01T10-00-00-11111111-2222-3333-4444-555555555555.jsonl"
    lines = [
        {
            "timestamp": "2026-12-01T10:00:00Z",
            "type": "session_meta",
            "payload": {
                "id": "11111111-2222-3333-4444-555555555555",
                "cwd": "/Users/alice/api-server",
                "model": "gpt-5-codex",
            },
        },
        {
            "timestamp": "2026-12-01T10:00:01Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Add pagination to GET /users"}],
            },
        },
        {
            "timestamp": "2026-12-01T10:00:04Z",
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Added cursor pagination to users.py."}],
            },
        },
    ]
    session_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    sess = parse_codex_transcript(session_file)
    assert sess is not None
    assert sess.client == "codex"
    assert sess.session_id == "11111111-2222-3333-4444-555555555555"
    assert sess.project_path == "/Users/alice/api-server"
    assert sess.title == "Add pagination to GET /users"
    assert len(sess.turns) == 2
    assert sess.turns[1].text == "Added cursor pagination to users.py."


def test_parse_antigravity_transcript(tmp_path: Path) -> None:
    conv_dir = tmp_path / "brain" / "abcd-9999" / ".system_generated" / "logs"
    conv_dir.mkdir(parents=True)
    transcript = conv_dir / "transcript.jsonl"
    lines = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "created_at": "2026-12-01T11:00:00Z",
            "content": "<USER_REQUEST>\nBuild a dashboard widget\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x</ADDITIONAL_METADATA>",
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-01T11:00:02Z",
            "model": "gemini-4-neon-high",
            "thinking": "Let's scaffold the component.",
            "content": "Created Widget.tsx with live metrics.",
        },
        {
            "step_index": 2,
            "source": "MODEL",
            "type": "GENERIC",
            "created_at": "2026-12-01T11:00:03Z",
            "content": "Command exited with code 0",
        },
    ]
    transcript.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    sess = parse_antigravity_transcript(transcript)
    assert sess is not None
    assert sess.client == "antigravity"
    assert sess.session_id == "abcd-9999"
    assert sess.title == "Build a dashboard widget"
    assert [t.role for t in sess.turns] == ["user", "assistant", "tool"]
    assert sess.turns[0].text == "Build a dashboard widget"
    assert sess.turns[1].thinking == "Let's scaffold the component."
