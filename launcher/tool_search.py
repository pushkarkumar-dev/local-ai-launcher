"""Claude Code's tool search, for claude-local.

Claude Code can leave MCP tool definitions out of each request until the
model asks for one: its ToolSearch tool answers "select:NAME" with
tool_reference blocks, and the server then adds those tools' definitions.
That needs Claude Code's experimental betas, which claude-local otherwise
turns off (CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1) because not every server
accepts the extra request fields. ENABLE_TOOL_SEARCH=true alone changes
nothing while the betas are off.

Tested 2026-12-08 with comfy-gateway's 114 tools, "call get_queue":
Basalt on the DGX Spark and on the Windows workstation (Qwen4 35B A3B) took
the requests, and the model searched for the tool and called it. First
prompt 23.7K tokens, against 30.4K with "mcp_tools" cutting the gateway to 6
tools and 114K with all tools and no tool search. LM Studio accepted the
requests too, but an 8B model there misused ToolSearch (wrong query, then
ran out of context). vLLM, Hibana and Ollama: not tested.

"tool_search" under "claude" in the config:
  "auto" (default)  on for Basalt servers, off elsewhere
  true              on for every server
  false             off

While it is on, the config's "mcp_tools" lists are not applied: tool search
already keeps the definitions out, and the model sees every tool. A
--mcp-tools flag still applies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .common import LauncherError

# Engines (owned_by in /v1/models) where "auto" turns tool search on.
TESTED_ENGINES = {"basalt": "Basalt"}


@dataclass
class ToolSearch:
    enabled: bool
    reason: str

    def env(self) -> dict:
        return {"ENABLE_TOOL_SEARCH": "true"} if self.enabled else {}

    def summary_row(self) -> str:
        if self.enabled:
            return (f"on ({self.reason}): MCP tool definitions load when the model asks; "
                    f"\"mcp_tools\" in the config is not applied")
        return f"off ({self.reason})"


def tool_search_settings(claude_cfg: Mapping[str, Any], engine: Optional[str]) -> ToolSearch:
    """Decide from claude.tool_search and the model's serving engine."""
    value = claude_cfg.get("tool_search", "auto")
    if value is True:
        return ToolSearch(True, "tool_search: true")
    if value is False:
        return ToolSearch(False, "tool_search: false")
    if value != "auto":
        raise LauncherError('claude.tool_search in the config must be "auto", true or false.')
    name = TESTED_ENGINES.get((engine or "").lower())
    if name:
        return ToolSearch(True, f"auto: {name} server")
    return ToolSearch(False, "auto: on only for Basalt servers")
