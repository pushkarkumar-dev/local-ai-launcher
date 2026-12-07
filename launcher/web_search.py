"""claude-local's web_search tool: settings and the MCP server entry.

The server itself is web_search_mcp.py (see there for why and how).
Config, under "claude" in config/config.json:

    "web_search": {"enabled": true, "backend": "auto", "model": "haiku",
                   "timeout_seconds": 120, "tavily_key_env": "TAVILY_API_KEY",
                   "tavily_depth": "basic"}

or "web_search": false. --no-web-search turns it off for one session.

backend: "auto" (default) searches with Tavily when $TAVILY_API_KEY (or the
variable tavily_key_env names) is set, and falls back to headless Claude Code
when a Tavily search fails; without the key it uses Claude Code. "tavily"
uses Tavily only (the key must be set), "claude" Claude Code only.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from .common import LauncherError
from .mcp_servers import McpServer

SERVER_NAME = "web-search"
SERVER_PATH = str(Path(__file__).resolve().parent / "web_search_mcp.py")
DEFAULT_MODEL = "haiku"
DEFAULT_TIMEOUT = 120
DEFAULT_TAVILY_KEY_ENV = "TAVILY_API_KEY"
BACKENDS = ("auto", "tavily", "claude")
DEPTHS = ("basic", "advanced")


@dataclass
class WebSearch:
    enabled: bool
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT
    claude_path: str = "claude"
    reason: str = ""
    backend: str = "claude"            # what runs: "claude" or "tavily"
    fallback: bool = False             # tavily: Claude Code when a search fails
    tavily_key_env: str = DEFAULT_TAVILY_KEY_ENV
    tavily_depth: str = "basic"

    def server(self) -> McpServer:
        # The Tavily key is not written here (this entry goes into a session
        # file): the server inherits it from the session's environment.
        env = {
            "LAL_WEB_SEARCH_CLAUDE": self.claude_path,
            "LAL_WEB_SEARCH_MODEL": self.model,
            "LAL_WEB_SEARCH_TIMEOUT": str(self.timeout_seconds),
            "LAL_WEB_SEARCH_BACKEND": self.backend,
        }
        if self.backend == "tavily":
            env["LAL_WEB_SEARCH_TAVILY_KEY_ENV"] = self.tavily_key_env
            env["LAL_WEB_SEARCH_TAVILY_DEPTH"] = self.tavily_depth
            if self.fallback:
                env["LAL_WEB_SEARCH_FALLBACK"] = "claude"
        return McpServer(SERVER_NAME, "user", {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-I", SERVER_PATH],
            "env": env,
        })

    def allowed_tools(self) -> Tuple[str, ...]:
        """Claude Code's name for the tool, pre-approved in the session."""
        return (f"mcp__{SERVER_NAME}__web_search",) if self.enabled else ()

    def summary_row(self) -> str:
        if not self.enabled:
            return self.reason or "off"
        if self.backend == "tavily":
            credits = "2 credits" if self.tavily_depth == "advanced" else "1 credit"
            then = (f", headless Claude Code ({self.model}) if it fails" if self.fallback else "")
            return (f"web_search tool: Tavily ({self.tavily_depth}, {credits} a search, "
                    f"key from ${self.tavily_key_env}){then}; built-in WebSearch hidden")
        return (f"web_search tool: headless Claude Code ({self.model}) on your Claude login; "
                f"built-in WebSearch hidden")


def web_search_settings(claude_cfg: Mapping[str, Any], disabled_by_flag: bool,
                        claude_path: str, environ: Optional[Mapping[str, str]] = None
                        ) -> WebSearch:
    environ = os.environ if environ is None else environ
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

    backend = raw.get("backend", "auto")
    if backend not in BACKENDS:
        raise LauncherError(f"claude.web_search.backend must be one of {', '.join(BACKENDS)}.")
    key_env = raw.get("tavily_key_env", DEFAULT_TAVILY_KEY_ENV)
    if not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        raise LauncherError("claude.web_search.tavily_key_env must be an environment variable "
                            "NAME (e.g. \"TAVILY_API_KEY\"), not a key.",
                            hint="Export the key in your shell; never put it in the config file.")
    depth = raw.get("tavily_depth", "basic")
    if depth not in DEPTHS:
        raise LauncherError("claude.web_search.tavily_depth must be \"basic\" (1 credit) or "
                            "\"advanced\" (2 credits).")
    has_key = bool(str(environ.get(key_env, "")).strip())
    if backend == "tavily" and not has_key:
        raise LauncherError(f"claude.web_search.backend is \"tavily\" but ${key_env} is not set.",
                            hint=f"export {key_env}=tvly-… in your shell, or set the backend "
                                 f"to \"auto\" or \"claude\".")
    use_tavily = backend == "tavily" or (backend == "auto" and has_key)
    return WebSearch(True, model.strip(), timeout, claude_path,
                     backend="tavily" if use_tavily else "claude",
                     fallback=use_tavily and backend == "auto",
                     tavily_key_env=key_env, tavily_depth=depth)
