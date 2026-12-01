"""Sync and async headless turn dispatcher for Claude Code, Codex, and Antigravity."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BridgeConfig

VALID_SAFETY_MODES = ("read_only", "accept_edits", "auto", "default")


@dataclass
class TurnResult:
    client: str
    status: str  # "completed" | "failed" | "timed_out"
    session_id: str | None
    reply: str
    exit_code: int | None
    duration_ms: int
    cwd: str
    command: list[str]
    stderr: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "client": self.client,
            "status": self.status,
            "session_id": self.session_id,
            "reply": self.reply,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "cwd": self.cwd,
        }
        if self.stderr:
            out["stderr"] = self.stderr
        if self.metadata:
            out["metadata"] = self.metadata
        return out


@dataclass
class TurnJob:
    job_id: str
    client: str
    cwd: str
    prompt_preview: str
    status: str = "running"  # "running" | "completed" | "failed" | "timed_out"
    started_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")
    )
    started_monotonic: float = field(default_factory=time.monotonic)
    result: TurnResult | None = None

    def to_dict(self) -> dict[str, Any]:
        elapsed_ms = int((time.monotonic() - self.started_monotonic) * 1000)
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "client": self.client,
            "cwd": self.cwd,
            "prompt_preview": self.prompt_preview,
            "status": self.status,
            "started_at": self.started_at,
            "elapsed_ms": elapsed_ms if self.status == "running" else (self.result.duration_ms if self.result else elapsed_ms),
        }
        if self.result is not None:
            payload["result"] = self.result.to_dict()
        return payload


def build_command(
    cfg: BridgeConfig,
    *,
    client: str,
    prompt: str,
    cwd: str,
    session_id: str | None = None,
    model: str | None = None,
    safety_mode: str = "default",
    timeout_sec: int = 300,
) -> list[str]:
    client_norm = client.strip().lower()
    if safety_mode not in VALID_SAFETY_MODES:
        raise ValueError(f"Invalid safety_mode {safety_mode!r}; choose from {VALID_SAFETY_MODES}.")

    binary_key = "agy" if client_norm == "antigravity" else client_norm
    binary = cfg.binaries.get(binary_key)
    if not binary:
        raise FileNotFoundError(
            f"CLI binary for {client_norm!r} ({binary_key!r}) was not found. "
            f"Run `agent-bridge setup` after installing it."
        )

    if client_norm == "claude":
        cmd = [binary, "-p", prompt, "--output-format", "json"]
        if session_id:
            cmd.extend(["--resume", session_id])
        if model:
            cmd.extend(["--model", model])
        mode_map = {
            "read_only": "plan",
            "accept_edits": "acceptEdits",
            "auto": "auto",
        }
        if safety_mode in mode_map:
            cmd.extend(["--permission-mode", mode_map[safety_mode]])
        return cmd

    if client_norm == "codex":
        if session_id:
            cmd = [binary, "exec", "resume", session_id, "--json", "--skip-git-repo-check"]
            if model:
                cmd.extend(["-m", model])
            cmd.append(prompt)
            return cmd
        cmd = [binary, "exec", "--json", "--skip-git-repo-check", "-C", cwd]
        if safety_mode == "read_only":
            cmd.extend(["-s", "read-only"])
        elif safety_mode == "accept_edits":
            cmd.extend(["-s", "workspace-write"])
        elif safety_mode == "auto":
            cmd.append("--approve-for-me")
        if model:
            cmd.extend(["-m", model])
        cmd.append(prompt)
        return cmd

    if client_norm == "antigravity":
        cmd = [binary, "-p", prompt, "--output-format", "json"]
        if session_id:
            cmd.extend(["--resume", session_id])
        if model:
            cmd.extend(["--model", model])
        mode_map = {
            "read_only": "plan",
            "accept_edits": "accept-edits",
            "auto": "auto",
        }
        if safety_mode in mode_map:
            cmd.extend(["--mode", mode_map[safety_mode]])
        if safety_mode == "read_only":
            cmd.append("--sandbox")
        if timeout_sec > 0:
            cmd.extend(["--print-timeout", f"{timeout_sec}s"])
        return cmd

    raise ValueError(f"Unsupported client: {client!r}. Choose claude, codex, or antigravity.")


def parse_cli_output(
    client: str,
    stdout: str,
    fallback_session_id: str | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    """Extract (session_id, reply_text, metadata) from headless JSON/JSONL CLI output."""
    text = stdout.strip()
    if not text:
        return fallback_session_id, "", {}

    if client == "claude":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                sid = obj.get("session_id") or fallback_session_id
                reply = obj.get("result") or ""
                meta = {
                    k: obj[k]
                    for k in ("is_error", "stop_reason", "num_turns", "total_cost_usd", "usage")
                    if k in obj
                }
                return sid, str(reply), meta
        except json.JSONDecodeError:
            pass
        return fallback_session_id, text, {}

    if client == "codex":
        session_id = fallback_session_id
        messages: list[str] = []
        meta: dict[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            ev_type = str(ev.get("type", "")).lower()
            if ev_type == "thread.started" and isinstance(ev.get("thread_id"), str):
                session_id = ev["thread_id"]
            elif isinstance(ev.get("session_id"), str):
                session_id = ev["session_id"]
            elif isinstance(ev.get("thread_id"), str) and not session_id:
                session_id = ev["thread_id"]

            if ev_type == "item.completed":
                item = ev.get("item")
                if isinstance(item, dict) and str(item.get("type", "")).lower() in (
                    "agent_message",
                    "message",
                ):
                    msg = item.get("text") or item.get("content")
                    if isinstance(msg, str) and msg.strip():
                        messages.append(msg.strip())
            elif ev_type == "turn.completed" and isinstance(ev.get("usage"), dict):
                meta["usage"] = ev["usage"]
            elif ev_type == "error":
                meta["error"] = ev.get("message") or ev
        reply = "\n\n".join(messages) if messages else text
        return session_id, reply, meta

    if client == "antigravity":
        # Single JSON object or JSONL stream
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                sid = (
                    obj.get("conversation_id")
                    or obj.get("conversationId")
                    or obj.get("session_id")
                    or fallback_session_id
                )
                reply = (
                    obj.get("result")
                    or obj.get("response")
                    or obj.get("content")
                    or obj.get("text")
                    or ""
                )
                meta = {
                    k: obj[k]
                    for k in ("model", "usage", "is_error", "stop_reason")
                    if k in obj
                }
                return sid, str(reply), meta
        except json.JSONDecodeError:
            pass
        # Try JSONL fallback
        session_id = fallback_session_id
        chunks: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            for key in ("conversation_id", "conversationId", "session_id"):
                if isinstance(ev.get(key), str):
                    session_id = ev[key]
            for key in ("result", "response", "content", "text"):
                if isinstance(ev.get(key), str) and ev[key].strip():
                    chunks.append(ev[key].strip())
                    break
        return session_id, ("\n".join(chunks) if chunks else text), {}

    return fallback_session_id, text, {}


class TurnDispatcher:
    def __init__(self, cfg: BridgeConfig) -> None:
        self.cfg = cfg
        self._jobs: dict[str, TurnJob] = {}
        self._lock = threading.Lock()

    def send_turn(
        self,
        *,
        client: str,
        prompt: str,
        cwd: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        safety_mode: str = "default",
        timeout_sec: int | None = None,
    ) -> TurnResult:
        client_norm = client.strip().lower()
        target_cwd = str(Path(cwd).expanduser().resolve()) if cwd else str(Path.cwd())
        if not Path(target_cwd).is_dir():
            raise FileNotFoundError(f"Working directory does not exist: {target_cwd}")

        effective_timeout = timeout_sec if timeout_sec is not None else self.cfg.default_turn_timeout_sec
        cmd = build_command(
            self.cfg,
            client=client_norm,
            prompt=prompt,
            cwd=target_cwd,
            session_id=session_id,
            model=model,
            safety_mode=safety_mode,
            timeout_sec=effective_timeout,
        )

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=target_cwd,
                capture_output=True,
                text=True,
                timeout=effective_timeout if effective_timeout > 0 else None,
            )
            duration_ms = int((time.monotonic() - t0) * 1000)
            parsed_sid, reply, meta = parse_cli_output(
                client_norm, proc.stdout, fallback_session_id=session_id
            )
            status = "completed" if proc.returncode == 0 else "failed"
            return TurnResult(
                client=client_norm,
                status=status,
                session_id=parsed_sid,
                reply=reply,
                exit_code=proc.returncode,
                duration_ms=duration_ms,
                cwd=target_cwd,
                command=cmd,
                stderr=proc.stderr.strip() or None,
                metadata=meta,
            )
        except subprocess.TimeoutExpired as exc:
            duration_ms = int((time.monotonic() - t0) * 1000)
            partial_out = exc.stdout if isinstance(exc.stdout, str) else ""
            parsed_sid, reply, meta = parse_cli_output(
                client_norm, partial_out, fallback_session_id=session_id
            )
            return TurnResult(
                client=client_norm,
                status="timed_out",
                session_id=parsed_sid,
                reply=reply,
                exit_code=None,
                duration_ms=duration_ms,
                cwd=target_cwd,
                command=cmd,
                stderr=f"Timed out after {effective_timeout}s",
                metadata=meta,
            )

    def start_turn(
        self,
        *,
        client: str,
        prompt: str,
        cwd: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        safety_mode: str = "default",
        timeout_sec: int | None = None,
    ) -> TurnJob:
        client_norm = client.strip().lower()
        target_cwd = str(Path(cwd).expanduser().resolve()) if cwd else str(Path.cwd())
        if not Path(target_cwd).is_dir():
            raise FileNotFoundError(f"Working directory does not exist: {target_cwd}")

        # Validate command before spawning thread so errors fail fast
        build_command(
            self.cfg,
            client=client_norm,
            prompt=prompt,
            cwd=target_cwd,
            session_id=session_id,
            model=model,
            safety_mode=safety_mode,
            timeout_sec=timeout_sec if timeout_sec is not None else self.cfg.default_turn_timeout_sec,
        )

        job = TurnJob(
            job_id=uuid.uuid4().hex[:12],
            client=client_norm,
            cwd=target_cwd,
            prompt_preview=" ".join(prompt.strip().split())[:100],
        )
        with self._lock:
            self._jobs[job.job_id] = job

        def _runner() -> None:
            try:
                res = self.send_turn(
                    client=client_norm,
                    prompt=prompt,
                    cwd=target_cwd,
                    session_id=session_id,
                    model=model,
                    safety_mode=safety_mode,
                    timeout_sec=timeout_sec,
                )
                with self._lock:
                    job.result = res
                    job.status = res.status
            except Exception as exc:  # pragma: no cover
                with self._lock:
                    job.status = "failed"
                    job.result = TurnResult(
                        client=client_norm,
                        status="failed",
                        session_id=session_id,
                        reply="",
                        exit_code=-1,
                        duration_ms=int((time.monotonic() - job.started_monotonic) * 1000),
                        cwd=target_cwd,
                        command=[],
                        stderr=str(exc),
                    )

        thread = threading.Thread(target=_runner, name=f"turn-{job.job_id}", daemon=True)
        thread.start()
        return job

    def poll_turn(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            return job.to_dict()

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]
