"""CLI entrypoint for setup, diagnostics, scanning, and serving agent-bridge."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import BridgeConfig, load_config, save_config
from .server import BridgeRuntime, build_mcp_server

COMMON_PROJECT_ROOTS = (
    Path.home() / "Projects",
    Path.home() / "projects",
    Path.home() / "Code",
    Path.home() / "code",
    Path.home() / "Developer",
    Path.home() / "dev",
    Path.home() / "src",
    Path.home() / "workspace",
)


def _agent_bridge_command() -> str:
    return shutil.which("agent-bridge") or "agent-bridge"


def _grok_toml_snippet(binary_cmd: str) -> str:
    return (
        "[mcp_servers.agent_bridge]\n"
        f'command = "{binary_cmd}"\n'
        'args = ["serve"]\n'
        "startup_timeout_sec = 30\n"
        "tool_timeout_sec = 600\n"
    )


def _configure_grok_toml(binary_cmd: str) -> tuple[Path, bool]:
    grok_config = Path.home() / ".grok" / "config.toml"
    grok_config.parent.mkdir(parents=True, exist_ok=True)
    snippet = _grok_toml_snippet(binary_cmd)
    if grok_config.is_file():
        existing = grok_config.read_text(encoding="utf-8", errors="replace")
        if "[mcp_servers.agent_bridge]" in existing:
            return grok_config, False
        updated = existing.rstrip() + "\n\n" + snippet
    else:
        updated = snippet
    grok_config.write_text(updated, encoding="utf-8")
    return grok_config, True


def _print_summary(cfg: BridgeConfig, stats: dict, discovered_count: int) -> None:
    print("\n=== agent-bridge summary ===")
    print(f"Config:   {cfg.config_path}")
    print(f"Database: {cfg.db_path}")
    print("\nDetected CLIs:")
    for name in ("claude", "codex", "agy", "grok"):
        val = cfg.binaries.get(name)
        status = val if val else "(not found)"
        print(f"  - {name:6s}: {status}")

    print("\nClient data directories:")
    for label, path in (
        ("Claude", cfg.claude_dir),
        ("Codex", cfg.codex_dir),
        ("Antigravity", cfg.antigravity_dir),
        ("Antigravity CLI", cfg.antigravity_cli_dir),
        ("Gemini config", cfg.gemini_config_dir),
        ("Shared .agents", cfg.agents_dir),
    ):
        mark = "OK" if path.exists() else "missing"
        print(f"  - {label:16s}: {path} [{mark}]")

    print(f"\nDiscovered project workspaces: {discovered_count}")
    print(
        f"Indexed total: {stats['total_sessions']} sessions, "
        f"{stats['total_turns']} turns, {stats['total_documents']} memories/prompts"
    )
    for client, counts in sorted(stats["by_client"].items()):
        print(
            f"  - {client:12s}: {counts['sessions']} sessions | "
            f"{counts['turns']} turns | {counts['documents']} docs"
        )


def cmd_setup(args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.refresh_binaries()

    roots = list(cfg.project_roots)
    if args.add_root:
        for raw in args.add_root:
            p = Path(raw).expanduser().resolve()
            if p not in roots:
                roots.append(p)
    if args.auto_scan_common_roots:
        for candidate in COMMON_PROJECT_ROOTS:
            if candidate.is_dir():
                resolved = candidate.resolve()
                if resolved not in roots:
                    roots.append(resolved)

    cfg.project_roots = roots
    if args.redact_secrets is not None:
        cfg.redact_secrets = args.redact_secrets

    save_config(cfg)
    rt = BridgeRuntime.create(cfg)
    report = rt.indexer.sync(force=args.force)
    save_config(rt.cfg)

    _print_summary(rt.cfg, rt.db.stats(), len(report.discovered_projects))
    print(
        f"\nScan completed in {report.duration_ms}ms "
        f"(+{report.sessions_indexed} sessions, +{report.documents_indexed} docs, "
        f"{report.files_skipped_unchanged} unchanged)."
    )

    binary_cmd = _agent_bridge_command()
    if args.configure_grok:
        grok_path, added = _configure_grok_toml(binary_cmd)
        if added:
            print(f"\nAdded [mcp_servers.agent_bridge] to {grok_path}")
        else:
            print(f"\n[mcp_servers.agent_bridge] already present in {grok_path}")
    else:
        print("\n=== Connect to Grokbot ===")
        print("Option 1 — Grok CLI:")
        print(f"  grok mcp add agent_bridge -- {binary_cmd} serve")
        print("\nOption 2 — ~/.grok/config.toml (or re-run with --configure-grok):")
        print(_grok_toml_snippet(binary_cmd))
        print("Option 3 — Localhost Streamable HTTP MCP:")
        print(f"  {binary_cmd} serve --http --port 8765")
        print("  URL: http://127.0.0.1:8765/mcp")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    cfg = load_config()
    cfg.refresh_binaries()
    rt = BridgeRuntime.create(cfg)
    _print_summary(cfg, rt.db.stats(), len(cfg.all_project_dirs()))
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    rt = BridgeRuntime.create()
    report = rt.indexer.sync(force=args.force)
    if rt.cfg.config_path.is_file():
        save_config(rt.cfg)
    print(json.dumps({"sync": report.to_dict(), "stats": rt.db.stats()}, indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    mcp = build_mcp_server()
    if args.http:
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    rt = BridgeRuntime.create()
    rt.indexer.sync_if_stale()
    if args.docs:
        rows = rt.db.search_documents(
            args.query, client=args.client, kind=args.kind, limit=args.limit
        )
    else:
        rows = rt.db.search_turns(args.query, client=args.client, limit=args.limit)
    print(json.dumps(rows, indent=2))
    return 0


def cmd_send(args: argparse.Namespace) -> int:
    rt = BridgeRuntime.create()
    res = rt.dispatcher.send_turn(
        client=args.client,
        prompt=args.prompt,
        cwd=args.cwd,
        session_id=args.session_id,
        model=args.model,
        safety_mode=args.mode,
        timeout_sec=args.timeout,
    )
    rt.indexer.sync(force=False)
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.status == "completed" else 1


def cmd_write_memory(args: argparse.Namespace) -> int:
    rt = BridgeRuntime.create()
    results = rt.writer.write_memory(
        client=args.client,
        title=args.title,
        content=args.content,
        scope=args.scope,
        project_path=args.project,
        mode=args.mode,
    )
    rt.indexer.sync(force=False)
    print(json.dumps([r.to_dict() for r in results], indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-bridge",
        description="Local MCP bridge for Claude Code, OpenAI Codex, and Google Antigravity.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser(
        "setup",
        aliases=["init"],
        help="Auto-discover local CLIs, projects, memories, and transcripts and build the index.",
    )
    p_setup.add_argument(
        "--add-root",
        action="append",
        help="Add a project root folder to scan for CLAUDE.md/AGENTS.md/GEMINI.md (repeatable).",
    )
    p_setup.add_argument(
        "--auto-scan-common-roots",
        action="store_true",
        help="Also scan common folders (~/Projects, ~/Code, ~/Developer, ~/dev) if they exist.",
    )
    p_setup.add_argument(
        "--redact-secrets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable regex secret redaction during indexing (default: disabled for local-only).",
    )
    p_setup.add_argument(
        "--configure-grok",
        action="store_true",
        help="Write [mcp_servers.agent_bridge] into ~/.grok/config.toml automatically.",
    )
    p_setup.add_argument("--force", action="store_true", help="Force full re-index.")
    p_setup.set_defaults(func=cmd_setup)

    p_doc = sub.add_parser("doctor", help="Show detected CLIs, directories, and index health.")
    p_doc.set_defaults(func=cmd_doctor)

    p_scan = sub.add_parser("scan", help="Run an incremental (or full) index scan.")
    p_scan.add_argument("--force", action="store_true", help="Re-parse all files.")
    p_scan.set_defaults(func=cmd_scan)

    p_serve = sub.add_parser("serve", help="Run the MCP server (stdio by default, or --http).")
    p_serve.add_argument("--http", action="store_true", help="Serve over Streamable HTTP instead of stdio.")
    p_serve.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="HTTP bind port (default: 8765).")
    p_serve.set_defaults(func=cmd_serve)

    p_search = sub.add_parser("search", help="Search indexed turns or memories/prompts.")
    p_search.add_argument("query", help="Search query.")
    p_search.add_argument("--docs", action="store_true", help="Search memories/prompts instead of turns.")
    p_search.add_argument("--client", choices=("claude", "codex", "antigravity"), default=None)
    p_search.add_argument("--kind", default=None, help="Document kind filter when using --docs.")
    p_search.add_argument("--limit", type=int, default=15)
    p_search.set_defaults(func=cmd_search)

    p_send = sub.add_parser("send", help="Send a headless turn to claude, codex, or antigravity.")
    p_send.add_argument("client", choices=("claude", "codex", "antigravity"))
    p_send.add_argument("prompt", help="Prompt text to send.")
    p_send.add_argument("--cwd", default=None, help="Working directory / project path.")
    p_send.add_argument("--session-id", default=None, help="Existing session/conversation ID to resume.")
    p_send.add_argument("--model", default=None, help="Optional model override.")
    p_send.add_argument(
        "--mode",
        choices=("default", "read_only", "accept_edits", "auto"),
        default="default",
    )
    p_send.add_argument("--timeout", type=int, default=None)
    p_send.set_defaults(func=cmd_send)

    p_mem = sub.add_parser("write-memory", help="Write a memory note for one or all clients.")
    p_mem.add_argument("client", choices=("claude", "codex", "antigravity", "all"))
    p_mem.add_argument("title", help="Memory title.")
    p_mem.add_argument("content", help="Markdown memory content.")
    p_mem.add_argument("--scope", choices=("project", "global"), default="project")
    p_mem.add_argument("--project", default=None, help="Project directory path.")
    p_mem.add_argument("--mode", choices=("replace", "append"), default="replace")
    p_mem.set_defaults(func=cmd_write_memory)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
