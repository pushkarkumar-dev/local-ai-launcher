"""The user's Claude Code MCP servers, for the "Choose MCP servers" option.

Claude Code keeps MCP servers in three places:

* user scope:    "mcpServers" in ~/.claude.json (or $CLAUDE_CONFIG_DIR/.claude.json)
* local scope:   "projects" → <this folder> → "mcpServers" in the same file
* project scope: .mcp.json in this folder

When servers are picked, claude-local copies only those entries into a
session file and launches `claude --strict-mcp-config --mcp-config <file>`,
so Claude Code loads exactly those servers and nothing else. The file can
hold tokens from the servers' "env" / "headers", so it is written with mode
0600 in a 0700 folder, named after the session's process id, and removed by
a later launch once that process has ended. ~/.claude.json is only read.

The last choice (mode and server names, no config) is remembered in the same
state folder so the menu can start from it.
"""

from __future__ import annotations

import json
import os
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import print_warning

SCOPE_LABEL = {"user": "user", "local": "local (this folder)", "project": "project (.mcp.json)"}


@dataclass
class McpServer:
    name: str
    scope: str                 # user | local | project
    config: Dict[str, Any]
    disabled_here: bool = False  # turned off with /mcp in this folder


def claude_config_path() -> Path:
    base = os.environ.get("CLAUDE_CONFIG_DIR")
    if base:
        return Path(base).expanduser() / ".claude.json"
    return Path.home() / ".claude.json"


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        print_warning(f"Could not read MCP servers from {path}: {e}")
        return None
    return data if isinstance(data, dict) else None


def _servers(block: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(block, dict):
        return {}
    return {str(k): v for k, v in block.items() if isinstance(v, dict)}


def find_servers(cwd: Optional[str] = None) -> List[McpServer]:
    """All MCP servers Claude Code would load here, in its precedence order:
    local beats project beats user when two share a name."""
    cwd = os.path.realpath(cwd or os.getcwd())
    data = _read(claude_config_path()) or {}
    projects = data.get("projects") if isinstance(data.get("projects"), dict) else {}
    proj = projects.get(cwd) or projects.get(os.getcwd()) or {}
    if not isinstance(proj, dict):
        proj = {}
    disabled = set(proj.get("disabledMcpServers") or [])

    found: Dict[str, McpServer] = {}
    for name, cfg in _servers(data.get("mcpServers")).items():
        found[name] = McpServer(name, "user", cfg)
    mcp_json = _read(Path(cwd) / ".mcp.json") or {}
    for name, cfg in _servers(mcp_json.get("mcpServers")).items():
        found[name] = McpServer(name, "project", cfg)
    for name, cfg in _servers(proj.get("mcpServers")).items():
        found[name] = McpServer(name, "local", cfg)
    for s in found.values():
        s.disabled_here = s.name in disabled
    return list(found.values())


def describe(server: McpServer) -> str:
    """One line for the menu, without secrets: no env, headers or URL query."""
    cfg = server.config
    kind = str(cfg.get("type") or ("http" if cfg.get("url") else "stdio"))
    if cfg.get("url"):
        u = urllib.parse.urlsplit(str(cfg["url"]))
        host = u.netloc.rsplit("@", 1)[-1]  # drop any user:password@
        where = urllib.parse.urlunsplit((u.scheme, host, u.path, "", ""))
    else:
        parts = [os.path.basename(str(cfg.get("command", "")))]
        parts += [os.path.basename(str(a)) if "/" in str(a) else str(a)
                  for a in (cfg.get("args") or [])[:2]]
        where = " ".join(p for p in parts if p)
    return f"{kind} · {where} · {SCOPE_LABEL.get(server.scope, server.scope)}"


# ----------------------------------------------------------------------------
# State folder: remembered choice and per-session config files
# ----------------------------------------------------------------------------

def state_dir() -> Path:
    override = os.environ.get("LOCAL_AI_LAUNCHER_STATE_DIR")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "local-ai-launcher"


def _ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def load_last_choice() -> Dict[str, Any]:
    return _read(state_dir() / "claude-mcp-last.json") or {}


def save_last_choice(mode: str, servers: List[str]) -> None:
    try:
        d = _ensure_private_dir(state_dir())
        tmp = d / "claude-mcp-last.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"mode": mode, "servers": servers}, f, indent=2)
        os.replace(tmp, d / "claude-mcp-last.json")
    except OSError:
        pass  # only a convenience


def session_config_path(pid: int) -> Path:
    return state_dir() / "sessions" / f"claude-mcp-{pid}.json"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_stale_session_configs() -> None:
    folder = state_dir() / "sessions"
    if not folder.is_dir():
        return
    for p in folder.glob("claude-mcp-*.json"):
        try:
            pid = int(p.stem.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if pid != os.getpid() and not _pid_alive(pid):
            try:
                p.unlink()
            except OSError:
                pass


def write_session_config(servers: List[McpServer], pid: int) -> Path:
    path = session_config_path(pid)
    _ensure_private_dir(path.parent.parent)
    _ensure_private_dir(path.parent)
    payload = {"mcpServers": {s.name: s.config for s in servers}}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.chmod(path, 0o600)
    return path
