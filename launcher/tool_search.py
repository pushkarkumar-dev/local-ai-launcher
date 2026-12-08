"""Claude Code's tool search, for claude-local.

Claude Code can leave MCP tool definitions out of each request until the
model asks for one: its ToolSearch tool answers "select:NAME" with
tool_reference blocks, and the server then adds those tools' definitions.
That needs Claude Code's experimental betas, which claude-local otherwise
turns off (CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1) because not every server
accepts the extra request fields. ENABLE_TOOL_SEARCH=true alone changes
nothing while the betas are off.

Who adds a found tool: Basalt does it itself. LM Studio refuses the
tool_reference blocks (Claude Code then sends every tool in full), so for it,
and for any server not known to handle them, the compatibility shim does the
server's part (compat_shim.resolve_tool_references). That needs the shim.

Tested 2026-12-08 with comfy-gateway's 114 tools, "call get_queue":
Basalt on the DGX Spark and on the Windows workstation (Qwen4 35B A3B) took
the requests, and the model searched for the tool and called it. First
prompt 23.7K tokens, against 30.4K with "mcp_tools" cutting the gateway to 6
tools and 114K with all tools and no tool search. LM Studio
(qwen4-35b-a3b-uncensored, 64K context): through the shim, 4 of 4 tasks
right with a 23.4K first prompt; without it, Claude Code fell back to all
tools (114K) and overflowed. vLLM, Hibana and Ollama: not tested.

"tool_search" under "claude" in the config:
  "auto" (default)  on for Basalt and LM Studio, off elsewhere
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

# Engines (owned_by in /v1/models) that add found tools themselves.
NATIVE_ENGINES = {"basalt": "Basalt"}
# Providers where "auto" turns it on with the shim adding found tools.
SHIM_PROVIDERS = {"lmstudio": "LM Studio"}


@dataclass
class ToolSearch:
    enabled: bool
    reason: str
    via_shim: bool = False   # the compatibility shim resolves tool_reference blocks

    def env(self) -> dict:
        return {"ENABLE_TOOL_SEARCH": "true"} if self.enabled else {}

    def summary_row(self) -> str:
        if not self.enabled:
            return f"off ({self.reason})"
        how = "the shim adds found tools" if self.via_shim else "the server adds found tools"
        return (f"on ({self.reason}; {how}): MCP tool definitions load when the model "
                f"asks; \"mcp_tools\" in the config is not applied")


def tool_search_settings(claude_cfg: Mapping[str, Any], engine: Optional[str],
                         provider: str = "", shim: bool = True) -> ToolSearch:
    """Decide from claude.tool_search, the model's serving engine, the
    provider and whether the compatibility shim runs."""
    value = claude_cfg.get("tool_search", "auto")
    if not (value == "auto" or value is True or value is False):
        raise LauncherError('claude.tool_search in the config must be "auto", true or false.')
    if value is False:
        return ToolSearch(False, "tool_search: false")
    native = NATIVE_ENGINES.get((engine or "").lower())
    if native:
        return ToolSearch(True, "tool_search: true" if value is True else f"auto: {native} server")
    if value is True:
        # Unknown server: let the shim do the server's part when it runs.
        return ToolSearch(True, "tool_search: true", via_shim=shim)
    name = SHIM_PROVIDERS.get(provider)
    if name and shim:
        return ToolSearch(True, f"auto: {name}", via_shim=True)
    if name:
        return ToolSearch(False, f"auto: {name} needs the compatibility shim for it (--no-shim)")
    return ToolSearch(False, "auto: on only for Basalt and LM Studio")
