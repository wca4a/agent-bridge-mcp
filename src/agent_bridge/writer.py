"""Safe memory and prompt file writer with allowlisted roots and automatic backups."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BridgeConfig
from .parsers.common import encode_claude_project_path


@dataclass
class WriteResult:
    client: str
    path: str
    created: bool
    backup_path: str | None
    index_file_updated: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "client": self.client,
            "path": self.path,
            "created": self.created,
            "backup_path": self.backup_path,
            "index_file_updated": self.index_file_updated,
        }


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower()).strip("_")
    return slug[:64] or "note"


class SafeWriter:
    def __init__(self, cfg: BridgeConfig) -> None:
        self.cfg = cfg

    @property
    def history_path(self) -> Path:
        return self.cfg.backups_dir / "history.jsonl"

    def _assert_allowed(self, target: Path) -> Path:
        resolved = target.expanduser().resolve()
        for root in self.cfg.allowed_write_roots():
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        allowed_str = ", ".join(str(r) for r in self.cfg.allowed_write_roots())
        raise PermissionError(
            f"Refusing to write outside allowed directories: {resolved}. "
            f"Allowed roots: {allowed_str}. "
            f"Add it to extra_writable_roots or project_roots in {self.cfg.config_path}."
        )

    def _backup_and_record(self, target: Path) -> tuple[bool, str | None]:
        self.cfg.ensure_dirs()
        existed = target.exists()
        backup_path: str | None = None
        entry_id = uuid.uuid4().hex[:10]
        ts = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if existed:
            backup_file = self.cfg.backups_dir / f"{ts}-{entry_id}-{target.name}"
            shutil.copy2(target, backup_file)
            backup_path = str(backup_file)
        record = {
            "id": entry_id,
            "timestamp": ts,
            "target_path": str(target),
            "existed": existed,
            "backup_path": backup_path,
        }
        with self.history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return existed, backup_path

    def _write_text_atomic(self, target: Path, content: str) -> tuple[bool, str | None]:
        resolved = self._assert_allowed(target)
        existed, backup_path = self._backup_and_record(resolved)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp = resolved.with_name(f".{resolved.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(resolved)
        return (not existed), backup_path

    def _ensure_memory_index_link(self, index_file: Path, filename: str, title: str) -> str | None:
        link_line = f"- [{title}]({filename})"
        if index_file.is_file():
            existing = index_file.read_text(encoding="utf-8", errors="replace")
            if filename in existing:
                return None
            new_content = existing.rstrip() + "\n" + link_line + "\n"
        else:
            new_content = f"# Memory Index\n\n{link_line}\n"
        self._write_text_atomic(index_file, new_content)
        return str(index_file.resolve())

    def write_memory(
        self,
        *,
        client: str,
        title: str,
        content: str,
        scope: str = "project",
        project_path: str | None = None,
        mode: str = "replace",
    ) -> list[WriteResult]:
        """Write a memory note for claude, codex, antigravity, or all three."""
        client_norm = client.strip().lower()
        if client_norm == "all":
            results: list[WriteResult] = []
            for target_client in ("claude", "codex", "antigravity"):
                results.extend(
                    self.write_memory(
                        client=target_client,
                        title=title,
                        content=content,
                        scope=scope,
                        project_path=project_path,
                        mode=mode,
                    )
                )
            return results

        if client_norm not in ("claude", "codex", "antigravity"):
            raise ValueError(f"Unsupported client: {client!r}. Use claude, codex, antigravity, or all.")
        if scope not in ("project", "global"):
            raise ValueError(f"Unsupported scope: {scope!r}. Use 'project' or 'global'.")
        if mode not in ("replace", "append"):
            raise ValueError(f"Unsupported mode: {mode!r}. Use 'replace' or 'append'.")

        slug = slugify(title)
        filename = f"{slug}.md"
        index_file: Path | None = None

        if client_norm == "claude":
            if scope == "project" and project_path:
                encoded = encode_claude_project_path(project_path)
                mem_dir = self.cfg.claude_dir / "projects" / encoded / "memory"
            else:
                mem_dir = self.cfg.claude_dir / "memory"
            target = mem_dir / filename
            index_file = mem_dir / "MEMORY.md"
        elif client_norm == "codex":
            mem_dir = self.cfg.codex_dir / "memories"
            target = mem_dir / filename
            index_file = mem_dir / "MEMORY.md"
        else:  # antigravity
            if scope == "project" and project_path:
                proj = Path(project_path).expanduser().resolve()
                target = proj / ".agents" / "rules" / filename
            else:
                target = self.cfg.gemini_config_dir / "rules" / filename

        formatted = content.strip()
        if not formatted.startswith("#"):
            formatted = f"# {title.strip()}\n\n{formatted}\n"
        else:
            formatted = formatted + "\n"

        if mode == "append" and target.is_file():
            existing = target.read_text(encoding="utf-8", errors="replace").rstrip()
            body = existing + "\n\n" + content.strip() + "\n"
        else:
            body = formatted

        created, backup_path = self._write_text_atomic(target, body)
        index_updated = (
            self._ensure_memory_index_link(index_file, filename, title.strip())
            if index_file is not None
            else None
        )
        return [
            WriteResult(
                client=client_norm,
                path=str(target.resolve()),
                created=created,
                backup_path=backup_path,
                index_file_updated=index_updated,
            )
        ]

    def edit_prompt_file(
        self,
        *,
        file_path: str,
        content: str | None = None,
        mode: str = "replace",
        old_text: str | None = None,
        new_text: str | None = None,
    ) -> WriteResult:
        """Create, replace, append, or patch a prompt/rule/memory file inside allowed roots."""
        target = Path(file_path).expanduser()
        resolved = self._assert_allowed(target)

        if mode == "replace":
            if content is None:
                raise ValueError("`content` is required when mode='replace'.")
            final_text = content
        elif mode == "append":
            if content is None:
                raise ValueError("`content` is required when mode='append'.")
            existing = resolved.read_text(encoding="utf-8", errors="replace") if resolved.is_file() else ""
            sep = "\n\n" if existing and not existing.endswith("\n\n") else ""
            final_text = existing.rstrip("\n") + sep + content
            if not final_text.endswith("\n"):
                final_text += "\n"
        elif mode == "patch":
            if not resolved.is_file():
                raise FileNotFoundError(f"Cannot patch non-existent file: {resolved}")
            if not old_text or new_text is None:
                raise ValueError("`old_text` and `new_text` are required when mode='patch'.")
            existing = resolved.read_text(encoding="utf-8", errors="replace")
            if old_text not in existing:
                raise ValueError(f"`old_text` not found in {resolved}")
            final_text = existing.replace(old_text, new_text, 1)
        else:
            raise ValueError(f"Unsupported mode: {mode!r}. Use replace, append, or patch.")

        created, backup_path = self._write_text_atomic(resolved, final_text)
        return WriteResult(
            client="file",
            path=str(resolved),
            created=created,
            backup_path=backup_path,
        )

    def undo_last_write(self) -> dict[str, Any]:
        """Revert the most recent write recorded in backups/history.jsonl."""
        if not self.history_path.is_file():
            raise FileNotFoundError("No write history found to undo.")
        lines = [ln for ln in self.history_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise FileNotFoundError("Write history is empty.")
        last = json.loads(lines[-1])
        target = Path(last["target_path"])
        self._assert_allowed(target)

        if last["existed"]:
            backup = Path(last["backup_path"])
            if not backup.is_file():
                raise FileNotFoundError(f"Backup file missing: {backup}")
            shutil.copy2(backup, target)
            action = "restored_from_backup"
        else:
            if target.exists():
                target.unlink()
            action = "deleted_created_file"

        # Pop the undone record from history
        remaining = "\n".join(lines[:-1]) + ("\n" if len(lines) > 1 else "")
        self.history_path.write_text(remaining, encoding="utf-8")
        return {
            "action": action,
            "target_path": str(target),
            "undone_entry_id": last["id"],
        }
