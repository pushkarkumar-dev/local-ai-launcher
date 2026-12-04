"""--mcp-tools: keep only some tools of an MCP server, for one session.

Shared by claude-local and codex-local. A filter names a server and the tools
to keep, as names or shell wildcards:

    --mcp-tools comfy-gateway:queue_run,get_run,run_edit_image_qwen*
    "mcp_tools": {"comfy-gateway": ["queue_run", "get_run", "run_edit_image_qwen*"]}

The flag can be given several times (one server each) and replaces the
config's list for that server. The server's command is wrapped in
mcp_filter.py, which hides the other tools (see there). Only stdio servers
(a command, not a URL) can be filtered.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .common import EXIT_USAGE, LauncherError

FILTER_PATH = str(Path(__file__).resolve().parent / "mcp_filter.py")

Filters = Dict[str, List[str]]


def _patterns(value: Any, where: str) -> List[str]:
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        items = [p for v in value for p in v.split(",")]
    else:
        raise LauncherError(f"{where} must be a list of tool names (or one comma-separated string).")
    out = list(dict.fromkeys(p.strip() for p in items if p.strip()))
    if not out:
        raise LauncherError(f"{where} names no tools.")
    return out


def config_filters(raw: Any) -> Filters:
    """The "mcp_tools" object from config.json."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise LauncherError('"mcp_tools" in the config must be an object: '
                            '{"server": ["tool", "tool*"]}.')
    return {str(k): _patterns(v, f"mcp_tools.{k}") for k, v in raw.items()}


def cli_filters(specs: List[str]) -> Filters:
    """--mcp-tools SERVER:TOOL,TOOL… (each flag one server)."""
    out: Filters = {}
    for spec in specs:
        server, sep, tools = spec.partition(":")
        server = server.strip()
        if not sep or not server or not tools.strip():
            raise LauncherError(f"--mcp-tools {spec}: write it as SERVER:TOOL,TOOL "
                                f"(wildcards work, e.g. comfy-gateway:queue_run,run_edit_image_qwen*).",
                                exit_code=EXIT_USAGE)
        out.setdefault(server, [])
        out[server] = list(dict.fromkeys(out[server] + _patterns(tools, f"--mcp-tools {server}")))
    return out


def merged(config: Filters, cli: Filters) -> Filters:
    """The flag replaces the config's list for its server."""
    out = dict(config)
    out.update(cli)
    return out


def is_stdio(cfg: Mapping[str, Any]) -> bool:
    kind = str(cfg.get("type") or "stdio").lower()
    return kind == "stdio" and bool(cfg.get("command")) and not cfg.get("url")


def wrap_command(command: str, args: List[str], patterns: List[str]) -> Tuple[str, List[str]]:
    """(command, args) that run the server behind mcp_filter.py."""
    return sys.executable, ["-I", FILTER_PATH, "--keep", ",".join(patterns), "--",
                            str(command)] + [str(a) for a in args]


def wrap_server(name: str, cfg: Mapping[str, Any], patterns: List[str]) -> Dict[str, Any]:
    """A copy of a Claude Code server entry with its command wrapped."""
    if not is_stdio(cfg):
        raise LauncherError(f"--mcp-tools can't filter '{name}': it is a URL (HTTP) server, and "
                            f"only command (stdio) servers can be filtered.",
                            hint="Load it whole: leave it out of --mcp-tools.", exit_code=EXIT_USAGE)
    out = dict(cfg)
    out["command"], out["args"] = wrap_command(cfg["command"], list(cfg.get("args") or []), patterns)
    return out


def summary(filters: Filters, names: Optional[List[str]] = None) -> str:
    """'comfy-gateway: queue_run, get_run, run_edit_image_qwen*' for the launch summary."""
    keys = [n for n in (names if names is not None else list(filters)) if n in filters]
    return "; ".join(f"{n}: {', '.join(filters[n])}" for n in keys)
