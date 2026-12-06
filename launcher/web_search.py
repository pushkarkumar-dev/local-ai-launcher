"""claude-local's web_search tool: settings and the MCP server entry.

The server itself is web_search_mcp.py (see there for why and how).
Config, under "claude" in config/config.json:

    "web_search": {"enabled": true, "model": "haiku", "timeout_seconds": 120}

or "web_search": false. --no-web-search turns it off for one session.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

from .common import LauncherError
from .mcp_servers import McpServer

SERVER_NAME = "web-search"
SERVER_PATH = str(Path(__file__).resolve().parent / "web_search_mcp.py")
DEFAULT_MODEL = "haiku"
DEFAULT_TIMEOUT = 120


@dataclass
class WebSearch:
    enabled: bool
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT
    claude_path: str = "claude"
    reason: str = ""

    def server(self) -> McpServer:
        return McpServer(SERVER_NAME, "user", {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-I", SERVER_PATH],
            "env": {
                "LAL_WEB_SEARCH_CLAUDE": self.claude_path,
                "LAL_WEB_SEARCH_MODEL": self.model,
                "LAL_WEB_SEARCH_TIMEOUT": str(self.timeout_seconds),
            },
        })

    def allowed_tools(self) -> Tuple[str, ...]:
        """Claude Code's name for the tool, pre-approved in the session."""
        return (f"mcp__{SERVER_NAME}__web_search",) if self.enabled else ()

    def summary_row(self) -> str:
        if not self.enabled:
            return self.reason or "off"
        return (f"web_search tool: headless Claude Code ({self.model}) on your Claude login; "
                f"built-in WebSearch hidden")


def web_search_settings(claude_cfg: Mapping[str, Any], disabled_by_flag: bool,
                        claude_path: str) -> WebSearch:
    raw = claude_cfg.get("web_search", True)
    if raw is False:
        return WebSearch(False, reason="off: \"web_search\": false in the config")
    if raw is True or raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise LauncherError("claude.web_search in the config must be true, false or an object "
                            "like {\"model\": \"haiku\"}.")
    if raw.get("enabled", True) is False:
        return WebSearch(False, reason="off: web_search.enabled is false in the config")
    if disabled_by_flag:
        return WebSearch(False, reason="off: --no-web-search")
    model = raw.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or not model.strip():
        raise LauncherError("claude.web_search.model must be a model name, e.g. \"haiku\".")
    try:
        timeout = float(raw.get("timeout_seconds", DEFAULT_TIMEOUT))
        if timeout <= 0:
            raise ValueError
    except (TypeError, ValueError):
        raise LauncherError("claude.web_search.timeout_seconds must be a positive number.")
    return WebSearch(True, model.strip(), timeout, claude_path)
