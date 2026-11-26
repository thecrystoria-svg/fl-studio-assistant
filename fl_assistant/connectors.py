"""Universal AI client connector generator & safe auto-installer for Claude and Antigravity."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from .safety import FLWriteBlocked, safe_copy, safe_mkdir, safe_write_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_NAME = "fl-studio-assistant"


def default_ai_config_paths() -> dict[str, Path]:
    """Return standard Windows MCP config locations for Antigravity, Claude Desktop, and Claude Code."""
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
    return {
        "antigravity": home / ".gemini" / "antigravity" / "mcp_config.json",
        "claude_desktop": appdata / "Claude" / "claude_desktop_config.json",
        "claude_code": home / ".claude.json",
    }


def _mcp_entry() -> dict[str, Any]:
    return {
        "command": sys.executable,
        "args": ["-m", "fl_assistant.mcp_server"],
        "cwd": str(PROJECT_ROOT),
    }


def get_connector_configs(
    http_host: str = "127.0.0.1",
    api_port: int = 8765,
    mcp_http_port: int = 8766,
) -> dict[str, Any]:
    """Return copy-paste configuration snippets for every major AI ecosystem."""
    python_exe = sys.executable
    return {
        "project_root": str(PROJECT_ROOT),
        "python_executable": python_exe,
        "mcp_stdio": {
            "description": "For Antigravity, Claude Desktop, Claude Code, Cursor, Windsurf, VS Code Copilot.",
            "mcpServers": {SERVER_NAME: _mcp_entry()},
        },
        "mcp_streamable_http": {
            "description": "For remote/web MCP clients or multi-agent swarms connecting over HTTP.",
            "start_command": f'"{python_exe}" -m fl_assistant.mcp_server --transport streamable-http --host {http_host} --port {mcp_http_port}',
            "url": f"http://{http_host}:{mcp_http_port}/mcp",
            "sse_start_command": f'"{python_exe}" -m fl_assistant.mcp_server --transport sse --host {http_host} --port {mcp_http_port}',
            "sse_url": f"http://{http_host}:{mcp_http_port}/sse",
        },
        "rest_openapi": {
            "description": "For ChatGPT Custom Actions, OpenWebUI, LangChain, CrewAI, n8n, or any HTTP agent.",
            "start_command": f'"{python_exe}" -m fl_assistant.server',
            "base_url": f"http://{http_host}:{api_port}",
            "openapi_schema_url": f"http://{http_host}:{api_port}/openapi.json",
            "docs_url": f"http://{http_host}:{api_port}/docs",
        },
        "cli_json": {
            "description": "For shell-capable AI coding agents and zero-token automation scripts.",
            "examples": [
                f'"{python_exe}" -m fl_assistant.cli brief',
                f'"{python_exe}" -m fl_assistant.cli talk "arm track 1 and record"',
                f'"{python_exe}" -m fl_assistant.cli distribute mix.wav --platform spotify',
                f'"{python_exe}" -m fl_assistant.cli connect-ai --apply',
            ],
        },
    }


def _merge_mcp_file(path: Path, entry: dict[str, Any], apply: bool) -> dict[str, Any]:
    existed = path.exists()
    raw_text = path.read_text(encoding="utf-8") if existed else ""

    if raw_text.strip():
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "path": str(path),
                "code": "INVALID_JSON",
                "message": f"Skipped {path.name}: existing file is invalid JSON ({exc}).",
            }
        if not isinstance(data, dict):
            return {
                "ok": False,
                "path": str(path),
                "code": "INVALID_SCHEMA",
                "message": f"Skipped {path.name}: root JSON must be an object.",
            }
    else:
        data = {}

    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
        data["mcpServers"] = servers
    elif not isinstance(servers, dict):
        return {
            "ok": False,
            "path": str(path),
            "code": "INVALID_SCHEMA",
            "message": f"Skipped {path.name}: mcpServers is not an object.",
        }

    already_exact = servers.get(SERVER_NAME) == entry
    if not apply:
        return {
            "ok": True,
            "path": str(path),
            "existed": existed,
            "configured": already_exact,
            "would_update": not already_exact,
        }

    backup_path: str | None = None
    try:
        safe_mkdir(path.parent)
        if existed and raw_text.strip():
            bak = path.with_suffix(path.suffix + ".bak")
            safe_copy(path, bak)
            backup_path = str(bak)
        servers[SERVER_NAME] = entry
        safe_write_text(path, json.dumps(data, indent=2) + "\n")
    except FLWriteBlocked as exc:
        return {"ok": False, "path": str(path), "code": "FL_FILES_RESTRICTED", "message": str(exc)}
    return {
        "ok": True,
        "path": str(path),
        "updated": True,
        "backup": backup_path,
    }


def install_ai_clients(
    apply: bool = False,
    targets: list[str] | None = None,
    paths_override: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Inspect or safely register fl-studio-assistant in Antigravity, Claude Desktop, and Claude Code."""
    cfg_paths = paths_override or default_ai_config_paths()
    selected = targets or list(cfg_paths.keys())
    entry = _mcp_entry()
    results: dict[str, Any] = {}

    for name in selected:
        path = cfg_paths.get(name)
        if path is None:
            results[name] = {"ok": False, "code": "UNKNOWN_TARGET", "message": f"Unknown AI client '{name}'."}
            continue
        results[name] = _merge_mcp_file(path, entry, apply=apply)

    all_ok = all(v.get("ok") for v in results.values())
    return {
        "ok": all_ok,
        "applied": apply,
        "server_name": SERVER_NAME,
        "clients": results,
        "note": "Restart Antigravity / Claude Desktop after applying so they load the new MCP tools.",
    }
