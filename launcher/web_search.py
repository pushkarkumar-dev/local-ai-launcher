"""claude-local's web_search tool: settings and the MCP server entry.

The server itself is web_search_mcp.py (see there for why and how).
Config, under "claude" in config/config.json:

    "web_search": {"enabled": true, "order": ["exa", "tavily", "claude"],
                   "model": "haiku", "timeout_seconds": 120,
                   "exa_key_env": "EXA_API_KEY", "tavily_key_env": "TAVILY_API_KEY",
                   "tavily_depth": "basic"}

or "web_search": false. --no-web-search turns it off for one session.

order: the backends tried in turn until one gives results. exa works without
a key (Exa's free rate limit); tavily is skipped when its key is not set;
claude uses your Claude Code login.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple

from .common import LauncherError
from .mcp_servers import McpServer

SERVER_NAME = "web-search"
SERVER_PATH = str(Path(__file__).resolve().parent / "web_search_mcp.py")
DEFAULT_MODEL = "haiku"
DEFAULT_TIMEOUT = 120
DEFAULT_ORDER = ("exa", "tavily", "claude")
DEFAULT_KEY_ENV = {"exa": "EXA_API_KEY", "tavily": "TAVILY_API_KEY"}
DEPTHS = ("basic", "advanced")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class WebSearch:
    enabled: bool
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT
    claude_path: str = "claude"
    reason: str = ""
    order: List[str] = field(default_factory=lambda: list(DEFAULT_ORDER))
    exa_key_env: str = DEFAULT_KEY_ENV["exa"]
    exa_keyed: bool = False
    tavily_key_env: str = DEFAULT_KEY_ENV["tavily"]
    tavily_depth: str = "basic"
    skipped: List[str] = field(default_factory=list)

    def server(self) -> McpServer:
        # Keys are not written here (this entry goes into a session file):
        # the server inherits them from the session's environment.
        env = {
            "LAL_WEB_SEARCH_ORDER": ",".join(self.order),
            "LAL_WEB_SEARCH_CLAUDE": self.claude_path,
            "LAL_WEB_SEARCH_MODEL": self.model,
            "LAL_WEB_SEARCH_TIMEOUT": str(self.timeout_seconds),
        }
        if "exa" in self.order:
            env["LAL_WEB_SEARCH_EXA_KEY_ENV"] = self.exa_key_env
        if "tavily" in self.order:
            env["LAL_WEB_SEARCH_TAVILY_KEY_ENV"] = self.tavily_key_env
            env["LAL_WEB_SEARCH_TAVILY_DEPTH"] = self.tavily_depth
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
        names = {
            "exa": f"Exa ({'key from $' + self.exa_key_env if self.exa_keyed else 'free, no key'})",
            "tavily": (f"Tavily ({self.tavily_depth}, "
                       f"{'2 credits' if self.tavily_depth == 'advanced' else '1 credit'})"),
            "claude": f"headless Claude Code ({self.model})",
        }
        row = "web_search tool: " + " → ".join(names[b] for b in self.order)
        if self.skipped:
            row += f" (skipped: {', '.join(self.skipped)})"
        return row + "; built-in WebSearch hidden"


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
                            "like {\"order\": [\"exa\", \"tavily\", \"claude\"]}.")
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

    order = raw.get("order", list(DEFAULT_ORDER))
    if (not isinstance(order, list) or not order or len(set(order)) != len(order)
            or any(b not in DEFAULT_ORDER for b in order)):
        raise LauncherError("claude.web_search.order must be a list of backends, each once, from "
                            "\"exa\", \"tavily\" and \"claude\", e.g. [\"exa\", \"tavily\", \"claude\"].")
    keys = {}
    for b in ("exa", "tavily"):
        name = raw.get(f"{b}_key_env", DEFAULT_KEY_ENV[b])
        if not isinstance(name, str) or not ENV_NAME.fullmatch(name):
            raise LauncherError(f"claude.web_search.{b}_key_env must be an environment variable "
                                f"NAME (e.g. \"{DEFAULT_KEY_ENV[b]}\"), not a key.",
                                hint="Export the key in your shell; never put it in the config file.")
        keys[b] = name
    depth = raw.get("tavily_depth", "basic")
    if depth not in DEPTHS:
        raise LauncherError("claude.web_search.tavily_depth must be \"basic\" (1 credit) or "
                            "\"advanced\" (2 credits).")

    def has(name: str) -> bool:
        return bool(str(environ.get(name, "")).strip())

    skipped = []
    if "tavily" in order and not has(keys["tavily"]):
        order = [b for b in order if b != "tavily"]
        skipped.append(f"Tavily, ${keys['tavily']} not set")
    if not order:
        raise LauncherError(f"claude.web_search.order lists only Tavily, but ${keys['tavily']} "
                            f"is not set.",
                            hint=f"export {keys['tavily']}=tvly-… in your shell, or add \"exa\" "
                                 f"or \"claude\" to the order.")
    return WebSearch(True, model.strip(), timeout, claude_path, order=order,
                     exa_key_env=keys["exa"], exa_keyed=has(keys["exa"]),
                     tavily_key_env=keys["tavily"], tavily_depth=depth, skipped=skipped)
