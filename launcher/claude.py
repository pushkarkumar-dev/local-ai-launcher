"""claude-local: run Claude Code against a model on a self-hosted server.

Claude Code talks the Anthropic Messages API (/v1/messages), which LM Studio
and vLLM serve natively. Everything is scoped to the launched process:

* environment variables in the child process only, and
* the same non-secret routing variables in `--settings '{"env": …}'`, which
  outranks user and project settings files.

Nothing on disk is written. ANTHROPIC_API_KEY is removed from the child, so
the Anthropic key can't be sent anywhere.

By default requests go through a compatibility shim on 127.0.0.1 that lives
only as long as the session (see compat_shim.py for why).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from .common import (EXIT_CANCELLED, EXIT_ERROR, EXIT_USAGE, STYLE, Cancelled, LauncherError,
                     cli_version, eprint, print_error, print_warning, shell_quote_cmd,
                     start_compat_shim, which)
from .config import Settings, load_settings
from .providers import PROVIDERS
from .mcp_servers import (McpServer, describe, find_servers, load_last_choice,
                          remove_stale_session_configs, save_last_choice, session_config_path,
                          write_session_config)
from .tool_filter import Filters, cli_filters, is_stdio, merged, summary, wrap_server
from .tool_search import tool_search_settings
from .selection import (LaunchOptions, Target, confirm_launch, resolve_target,
                        route_check_model, show_summary, split_args, wants_info_only)
from .terminal_ui import MenuItem, TerminalUI
from .web_search import WebSearch, web_search_settings

PROTOCOL = "Anthropic Messages API (/v1/messages)"
TESTED_VERSION = (2, 1, 317)
MIN_VERSION = (2, 0, 0)

# Removed from the child environment: anything that could carry Anthropic
# credentials or send traffic to another backend.
REMOVED_ENV = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_BEDROCK_MANTLE_BASE_URL",
    "ANTHROPIC_VERTEX_BASE_URL",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_AUTH_TOKEN",
    "ANTHROPIC_UNIX_SOCKET",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_BETAS",
)

MODEL_VARS = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)

HELP = """\
claude-local: run Claude Code on a model served by LM Studio or vLLM (local or on the LAN)

Usage:
  claude-local [launcher options] [claude arguments…]
  claude-local [launcher options] -- [claude arguments…]

Launcher options:
  --provider NAME   lmstudio or vllm (ollama is planned for phase 2)
  --url URL         server to use, e.g. http://192.168.1.50:1234
  --model ID        a model that is already loaded (skips the model menu)
  --mcp             load your MCP servers (skips the MCP question)
  --no-mcp          don't load MCP servers (adds --strict-mcp-config); much
                    smaller prompts and faster local runs (skips the question)
  --mcp-servers A,B load only these MCP servers, by name (skips the question)
  --mcp-tools SERVER:TOOL,TOOL…
                    keep only these tools of that server (names or wildcards,
                    e.g. comfy-gateway:queue_run,get_run,run_edit_image_qwen*);
                    repeat it for more servers. Alone, it loads only the
                    servers it names; with --mcp or --mcp-servers it filters
                    those. "mcp_tools" in config/config.json does the same for
                    every session that loads the server.
  --no-shim         talk to the server directly, without the compatibility shim
  --no-web-search   don't add the web_search tool (see "Web search" below)
  --yes             skip the final confirmation (and the MCP question: MCP stays on)
  --dry-run         show what would be launched, then exit
  -h, --help        this help (use `claude-local -- --help` for Claude's help)

Without one of those, claude-local asks after the model menu: all MCP servers,
no MCP servers (faster), or choose servers from a checklist (Space ticks one;
your last pick is remembered). Set "mcp" under "claude" in config/config.json
to "on", "off" or "pick" (straight to the checklist) to skip the question.

Web search: Claude Code's built-in WebSearch runs on Anthropic's servers, so a
local model gets nothing back from it. claude-local hides it and adds a
web_search tool (an MCP server, loaded even with --no-mcp). Each search tries
Exa (free, no key needed; about 0.5 s), then Tavily (when $TAVILY_API_KEY is
set; 1 credit), then a short headless `claude -p` search with your own Claude
Code login (Haiku, about 10-20 s), until one gives results. WebFetch is
unchanged. Settings: "web_search" under "claude" in config/config.json, e.g.
{"order": ["exa", "tavily", "claude"], "tavily_depth": "basic"}.

Tool search: on Basalt servers claude-local turns on Claude Code's tool
search, so MCP tool definitions are sent only when the model asks for one
(comfy-gateway's 114 tools: a 24K-token first prompt instead of 114K). It
needs Claude Code's experimental betas, which stay off on other servers.
Set "tool_search" under "claude" to true (every server) or false (never).
While it is on, "mcp_tools" in the config is not applied; --mcp-tools is.

Permission mode: claude-local starts Claude Code in acceptEdits, not auto.
Auto mode's safety check runs on the local model (25-80 s per tool call, and
a failed check blocks the call). Pass --permission-mode yourself, or set
"permission_mode" under "claude" (a mode, or "keep" for Claude Code's own
default).

Every other argument goes to `claude` unchanged, for example:
  claude-local --resume
  claude-local --continue
  claude-local --provider lmstudio --model qwen3.8-27b -p "explain this repo"

Servers come from config/config.json, or from LMSTUDIO_URL / VLLM_URL
(comma-separated for several). If the server needs a token, export it as
LMSTUDIO_API_KEY / VLLM_API_KEY. With --url and no --provider, the server
type is detected.

Nothing is written to ~/.claude; `claude` keeps working exactly as before.
(Picked MCP servers go to a private session file under
~/.local/state/local-ai-launcher, removed by a later launch.)
"""

SHIM_PLACEHOLDER = "http://127.0.0.1:<port>"


def messages_servers_only(settings: Settings, opts: LaunchOptions) -> Settings:
    """Claude Code needs the Anthropic Messages API: leave out servers whose
    provider doesn't offer it (OpenAI-compatible cloud APIs such as Nebius,
    which codex-local uses), and refuse --provider naming one."""
    prov = PROVIDERS.get(opts.provider or "")
    if prov is not None and not prov.serves_messages:
        raise LauncherError(f"claude-local can't use --provider {opts.provider}: "
                            f"{prov.label} servers have no Anthropic Messages API.",
                            hint=prov.upgrade_hint, exit_code=EXIT_USAGE)
    return replace(settings, endpoints=[e for e in settings.endpoints
                                        if PROVIDERS[e.provider].serves_messages])

PERMISSION_MODES = ("acceptEdits", "auto", "bypassPermissions", "manual", "dontAsk", "plan")
DEFAULT_PERMISSION_MODE = "acceptEdits"
AUTO_MODE_WARNING = ("Auto mode checks most tool calls with a safety model, and in claude-local "
                     "that model is your local one: 25-80 s per check, and a failed check blocks "
                     "the call. Accept edits (the claude-local default) is much faster.")


def permission_mode(settings: Settings, passthrough: List[str]) -> Tuple[Optional[str], str]:
    """(mode to pass with --permission-mode or None, summary row).

    Claude Code 2.1.33x starts in auto mode by default, and auto mode's safety
    check goes to the local model like every other request (2026-12-06: three
    checks took 2.5 min, then failed and blocked a web_search call). So
    claude-local starts in acceptEdits unless the user picks a mode."""
    for i, a in enumerate(passthrough):
        if a == "--dangerously-skip-permissions":
            return None, "bypass (your --dangerously-skip-permissions)"
        if a == "--permission-mode" or a.startswith("--permission-mode="):
            mode = a.split("=", 1)[1] if "=" in a else (passthrough[i + 1] if i + 1 < len(passthrough) else "")
            if mode == "auto":
                print_warning(AUTO_MODE_WARNING)
            return None, f"{mode} (your --permission-mode)"
    raw = settings.claude.get("permission_mode", DEFAULT_PERMISSION_MODE)
    if raw in (None, "", "keep"):
        return None, "Claude Code's default (\"permission_mode\": \"keep\" in the config)"
    if raw not in PERMISSION_MODES:
        raise LauncherError(f"claude.permission_mode must be one of {', '.join(PERMISSION_MODES)} "
                            f"or \"keep\", not \"{raw}\".")
    if raw == "auto":
        print_warning(AUTO_MODE_WARNING)
    note = "file edits without asking; commands outside your allow list ask" if raw == "acceptEdits" else ""
    return raw, f"{raw}" + (f": {note}" if note else "") + ("" if raw != DEFAULT_PERMISSION_MODE else "  [claude-local default; Shift+Tab changes it]")


def use_shim(settings: Settings, opts: LaunchOptions) -> bool:
    return bool(settings.claude.get("compat_shim", True)) and not opts.no_shim


MCP_PROMPT = "MCP servers for this session:"
PICK_PROMPT = "Tick the MCP servers to load:"
MCP_MODES = ("ask", "on", "off", "pick")


@dataclass
class McpChoice:
    mode: str                       # all | none | pick
    source: str                     # what decided it (menu, --no-mcp, config, …)
    servers: List[McpServer] = field(default_factory=list)  # for "pick"

    @property
    def strict(self) -> bool:
        return self.mode in ("none", "pick")

    def summary_row(self, total: int) -> str:
        if self.mode == "none":
            row = "off: built-in tools only (faster)"
        elif self.mode == "all":
            row = "on: your MCP servers are loaded"
        elif self.servers:
            row = (f"picked {len(self.servers)} of {total}: "
                   + ", ".join(s.name for s in self.servers))
        else:
            row = "picked none: built-in tools only (faster)"
        if self.source not in ("menu", "default"):
            row += f"  [{self.source}]"
        return row


def mcp_mode(settings: Settings) -> str:
    """'ask' (default), 'on', 'off' or 'pick' from the config. The older key
    load_mcp_servers=false still means 'off'."""
    mode = settings.claude.get("mcp")
    if mode is None:
        return "ask" if settings.claude.get("load_mcp_servers", True) else "off"
    mode = str(mode).strip().lower()
    if mode not in MCP_MODES:
        raise LauncherError(f"claude.mcp in the config must be \"ask\", \"on\", \"off\" or "
                            f"\"pick\", not \"{settings.claude.get('mcp')}\".")
    return mode


def _servers_by_name(names: str, available: List[McpServer]) -> List[McpServer]:
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    by_name = {s.name: s for s in available}
    unknown = [n for n in wanted if n not in by_name]
    if unknown:
        raise LauncherError(
            f"Unknown MCP server{'s' if len(unknown) > 1 else ''}: {', '.join(unknown)}.",
            hint="Available here: " + (", ".join(by_name) or "none") + ".",
            exit_code=EXIT_USAGE)
    return [by_name[n] for n in dict.fromkeys(wanted)]


def pick_servers(ui: TerminalUI, available: List[McpServer],
                 remembered: List[str]) -> List[McpServer]:
    items = []
    for s in available:
        items.append(MenuItem(s.name, details=[describe(s)],
                              tag="[off via /mcp here]" if s.disabled_here else "",
                              tag_style="yellow"))
    checked = [s.name in remembered for s in available]
    idx = ui.multiselect(PICK_PROMPT, items, checked,
                         hint="Pass the names instead: --mcp-servers NAME,NAME")
    ui.line()
    return [available[i] for i in idx]


def choose_mcp(settings: Settings, opts: LaunchOptions, ui: TerminalUI) -> McpChoice:
    """Decide which MCP servers the session gets."""
    if opts.no_mcp:
        return McpChoice("none", "--no-mcp")
    if opts.with_mcp:
        return McpChoice("all", "--mcp")
    if opts.mcp_servers is not None:
        return McpChoice("pick", "--mcp-servers",
                         _servers_by_name(opts.mcp_servers, find_servers()))
    if opts.mcp_tools:
        return McpChoice("pick", "--mcp-tools",
                         _servers_by_name(",".join(cli_filters(opts.mcp_tools)), find_servers()))
    if "--strict-mcp-config" in opts.passthrough:
        return McpChoice("none", "your --strict-mcp-config")
    if any(a == "--mcp-config" or a.startswith("--mcp-config=") for a in opts.passthrough):
        return McpChoice("all", "your --mcp-config")
    mode = mcp_mode(settings)
    if mode in ("on", "off"):
        return McpChoice("all" if mode == "on" else "none", "config")
    if opts.yes or not ui.interactive:
        return McpChoice("all", "default")

    available = find_servers()
    last = load_last_choice()
    remembered = [n for n in (last.get("servers") or []) if isinstance(n, str)]
    if mode == "pick":
        return McpChoice("pick", "config", pick_servers(ui, available, remembered))

    names = [s.name for s in available]
    items = [
        MenuItem("All MCP servers",
                 details=[f"Every MCP server Claude Code finds ({len(names)} in your config, "
                          f"plus plugin servers)",
                          "Much larger prompt: slower replies on a local model"]),
        MenuItem("No MCP servers", tag="[FASTER]", tag_style="green",
                 details=["Built-in tools only (Bash, Read, Edit, Grep, …)",
                          "Much smaller prompt: faster replies"]),
    ]
    if available:
        last_names = [n for n in remembered if n in names]
        items.append(MenuItem(
            "Choose MCP servers…",
            details=["Tick only the servers this session needs",
                     "Last time: " + (", ".join(last_names) if last_names else "nothing picked yet")]))
    default = {"all": 0, "none": 1, "pick": 2}.get(str(last.get("mode")), 0)
    idx = ui.select(MCP_PROMPT, items, default=min(default, len(items) - 1))
    ui.line()
    if idx == 0:
        return McpChoice("all", "menu")
    if idx == 1:
        return McpChoice("none", "menu")
    return McpChoice("pick", "menu", pick_servers(ui, available, remembered))


def apply_tool_filters(mcp: McpChoice, filters: Filters,
                       cli: Filters) -> Tuple[List[McpServer], Dict[str, List[str]]]:
    """(servers for the session file, filters in effect). For "pick" that is
    every picked server, the filtered ones wrapped; for "all", only the
    filtered ones: a --mcp-config entry replaces the same-named server from
    the user's config (Claude Code 2.1.335, tested 2026-12-03)."""
    if mcp.mode == "none" or not filters:
        return list(mcp.servers), {}
    if mcp.mode == "all" and mcp.source.startswith("your "):
        if cli:
            raise LauncherError(f"--mcp-tools can't be combined with {mcp.source[5:]}.",
                                exit_code=EXIT_USAGE)
        return [], {}
    loaded = mcp.servers if mcp.mode == "pick" else [s for s in find_servers()
                                                     if not s.disabled_here]
    names = {s.name for s in loaded}
    missing = [n for n in cli if n not in names]
    if missing:
        raise LauncherError(f"--mcp-tools names {', '.join(missing)}, which "
                            f"{'is' if len(missing) == 1 else 'are'} not loaded in this session.",
                            hint="Add it to --mcp-servers, or drop --mcp-servers / --mcp.",
                            exit_code=EXIT_USAGE)
    out: List[McpServer] = []
    used: Dict[str, List[str]] = {}
    for s in loaded:
        pats = filters.get(s.name)
        if pats and not is_stdio(s.config) and s.name not in cli:
            print_warning(f"mcp_tools.{s.name} in the config is ignored: '{s.name}' is a URL "
                          f"server, and only command (stdio) servers can be filtered.")
            pats = None
        if pats:
            out.append(McpServer(s.name, s.scope, wrap_server(s.name, s.config, pats),
                                 s.disabled_here))
            used[s.name] = pats
        elif mcp.mode == "pick":
            out.append(s)
    return out, used


def build_launch(target: Target, settings: Settings, claude_path: str,
                 passthrough: List[str], base_env: Dict[str, str],
                 base_url: Optional[str] = None, strict_mcp: bool = False,
                 mcp_config: Optional[str] = None, allow_tools: Tuple[str, ...] = (),
                 perm_mode: Optional[str] = None, tool_search: bool = False
                 ) -> Tuple[List[str], Dict[str, str], List[Tuple[str, str]]]:
    """Return (argv, child_env, env lines for display). Display lines never
    contain a real token. base_url replaces the server URL (used for the shim).
    strict_mcp adds --strict-mcp-config; mcp_config adds --mcp-config FILE;
    allow_tools are pre-approved (the launcher's own web_search). tool_search
    keeps the experimental betas on (tool search needs them) and forces it on."""
    model = target.model
    opts = settings.claude
    upstream = target.provider.anthropic_base_url(target.endpoint)

    routing: Dict[str, str] = {"ANTHROPIC_BASE_URL": base_url or upstream}
    for var in MODEL_VARS:
        routing[var] = model.id
    if model.context_length:
        routing["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(model.context_length)
    if tool_search:
        routing["ENABLE_TOOL_SEARCH"] = "true"
    elif opts.get("disable_experimental_betas", True):
        routing["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    if opts.get("disable_nonessential_traffic", True):
        routing["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    extra = opts.get("extra_env") or {}
    if not isinstance(extra, dict):
        raise LauncherError("claude.extra_env in the config must be an object.")
    for k, v in extra.items():
        if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            raise LauncherError(
                f"claude.extra_env.{k} looks like a secret. Secrets don't belong in the "
                f"config file; export them in your shell instead.")
        routing[str(k)] = str(v)

    token = target.provider.token(target.endpoint)
    env = {k: v for k, v in base_env.items() if k not in REMOVED_ENV}
    env.update(routing)
    env["ANTHROPIC_AUTH_TOKEN"] = token or target.provider.placeholder_token

    # The built-in WebSearch is a server tool of Anthropic's API: a local model
    # gets an empty result from it, so it is hidden (web_search replaces it).
    permissions: Dict[str, List[str]] = {"deny": ["WebSearch"]}
    if allow_tools:
        # Pre-approved, so no prompt and no auto-mode check: that check runs on
        # the local model too, and took 2.5 min, then failed and blocked
        # web_search (2026-12-06).
        permissions["allow"] = list(allow_tools)
    flag_settings = json.dumps({"env": routing, "permissions": permissions},
                               separators=(",", ":"))
    argv = [claude_path, "--model", model.id]
    if "--settings" in passthrough or any(a.startswith("--settings=") for a in passthrough):
        print_warning("You passed --settings yourself, so claude-local does not add its own. "
                      "Routing then relies on the process environment only; make sure your "
                      "settings file has no ANTHROPIC_* entries in 'env'.")
    else:
        argv += ["--settings", flag_settings]
    if strict_mcp and "--strict-mcp-config" not in passthrough:
        argv.append("--strict-mcp-config")
    if mcp_config:
        argv += ["--mcp-config", mcp_config]
    if perm_mode:
        argv += ["--permission-mode", perm_mode]
    argv += passthrough

    removed = [k for k in REMOVED_ENV if k in base_env]
    shown_url = routing["ANTHROPIC_BASE_URL"]
    if base_url and base_url != upstream:
        shown_url += f"  (compat shim → {upstream})"
    display: List[Tuple[str, str]] = [
        ("ANTHROPIC_BASE_URL", shown_url),
        ("ANTHROPIC_AUTH_TOKEN",
         f"<from {target.provider.token_source(target.endpoint)}>" if token
         else f"{target.provider.placeholder_token} (placeholder; "
              f"${target.endpoint.api_key_env} is not set)"),
        ("ANTHROPIC_MODEL + DEFAULT_{OPUS,SONNET,HAIKU,FABLE}_MODEL + SUBAGENT", model.id),
    ]
    for k in ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS",
              "ENABLE_TOOL_SEARCH", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"):
        if k in routing:
            display.append((k, routing[k]))
    for k in extra:
        display.append((str(k), str(extra[k])))
    if removed:
        display.append(("removed", ", ".join(removed)))
    return argv, env, display


def display_command(argv: List[str]) -> str:
    """The command as shown to the user: the --settings JSON is shortened."""
    shown = list(argv)
    if "--settings" in shown:
        i = shown.index("--settings")
        if i + 1 < len(shown):
            shown[i + 1] = "'{\"env\":{…routing above…}}'"
            return " ".join([shell_quote_cmd(shown[:i + 1]), shown[i + 1],
                             shell_quote_cmd(shown[i + 2:])]).strip()
    return shell_quote_cmd(shown)




def check_conflicts(passthrough: List[str]) -> None:
    for a in passthrough:
        if a == "--model" or a.startswith("--model="):
            raise LauncherError(
                "Pass the model as a launcher option before any `--`: claude-local --model ID",
                hint="claude-local checks that the model is loaded before launching.",
                exit_code=EXIT_USAGE)


def find_claude() -> str:
    override = os.environ.get("LOCAL_AI_LAUNCHER_CLAUDE_BIN")
    if override:
        return override
    path = which("claude", ("~/.local/bin", "~/.claude/local"))
    if not path:
        raise LauncherError(
            "Claude Code CLI ('claude') was not found on PATH.",
            hint="Install it: https://docs.claude.com/en/docs/claude-code/setup")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        opts = split_args(argv, extra_flags=("--mcp", "--no-mcp", "--mcp-servers",
                                                   "--mcp-tools", "--no-shim", "--no-web-search"))
        if opts.help:
            sys.stdout.write(HELP)
            return 0
        claude_path = find_claude()
        if wants_info_only(opts.passthrough):
            os.execv(claude_path, [claude_path] + opts.passthrough)
        check_conflicts(opts.passthrough)

        settings = messages_servers_only(load_settings(), opts)
        ui = TerminalUI()
        ui.banner("Claude Code · self-hosted models")

        version_text, version = cli_version(claude_path)
        if version and version < MIN_VERSION:
            print_warning(f"Claude Code {version_text} is older than "
                          f"{'.'.join(map(str, MIN_VERSION))}; some settings may be ignored.")

        target = resolve_target(settings, opts, ui)

        route = target.provider.check_route(target.endpoint, "/v1/messages",
                                            settings.timeout_seconds,
                                            route_check_model(target))
        if route.ok is False:
            raise LauncherError(
                f"{target.endpoint.url} does not offer the Anthropic Messages API "
                f"(/v1/messages), which Claude Code needs.",
                hint=target.provider.upgrade_hint)
        if route.ok is None:
            print_warning(f"Could not confirm /v1/messages on {target.endpoint.url}: "
                          f"{route.detail}")

        shim = use_shim(settings, opts)
        mcp = choose_mcp(settings, opts, ui)
        cli = cli_filters(opts.mcp_tools)
        tsearch = tool_search_settings(settings.claude, target.model.engine,
                                       target.provider.id, shim)
        config_filters = {} if tsearch.enabled else settings.mcp_tools
        session_servers, used = apply_tool_filters(mcp, merged(config_filters, cli), cli)
        search = web_search_settings(settings.claude, opts.no_web_search, claude_path)
        if search.enabled and mcp.source == "your --mcp-config":
            search = WebSearch(False, reason="off: you passed your own --mcp-config")
        if search.enabled:
            session_servers = session_servers + [search.server()]
        perm, perm_row = permission_mode(settings, opts.passthrough)
        # execve keeps this process id, so the session file is named after it.
        mcp_file = str(session_config_path(os.getpid())) if session_servers else None
        cmd, env, env_lines = build_launch(
            target, settings, claude_path, opts.passthrough, dict(os.environ),
            base_url=SHIM_PLACEHOLDER if shim else None, strict_mcp=mcp.strict,
            mcp_config=mcp_file, allow_tools=search.allowed_tools(), perm_mode=perm,
            tool_search=tsearch.enabled)
        ver = version_text.split(" (")[0] if version_text else ""
        total = len(find_servers()) if mcp.mode == "pick" else 0
        rows = [("MCP", mcp.summary_row(total)), ("Search", search.summary_row()),
                ("Mode", perm_row)]
        if mcp.mode != "none":
            rows.append(("Tool search", tsearch.summary_row()))
        if used:
            rows.append(("MCP tools", "only " + summary(used)))
        show_summary(ui, "Claude Code", ver, target, PROTOCOL, display_command(cmd), env_lines,
                     extra_rows=rows)
        if mcp.mode == "all" and mcp.source == "default":
            ui.line(ui.style.dim("Tip: --no-mcp skips your MCP servers' tool lists, "
                                 "--mcp-servers NAME,NAME loads only those, and --mcp-tools "
                                 "SERVER:TOOL,TOOL keeps only some tools. Each makes every "
                                 "local request smaller and faster."))
            ui.line()

        if opts.dry_run:
            ui.line(STYLE.dim("Dry run: nothing launched."))
            return 0
        confirm_launch(ui, opts, target)

        if mcp.source == "menu" or mcp.mode == "pick":
            # "All" / "None" keep the remembered checklist for next time.
            names = ([s.name for s in mcp.servers] if mcp.mode == "pick"
                     else list(load_last_choice().get("servers") or []))
            save_last_choice(mcp.mode, names)
        remove_stale_session_configs()
        if mcp_file:
            write_session_config(session_servers, os.getpid())
        if shim:
            port = start_compat_shim(target.provider.anthropic_base_url(target.endpoint),
                                     resolve_tool_refs=tsearch.via_shim)
            cmd, env, _ = build_launch(target, settings, claude_path, opts.passthrough,
                                       dict(os.environ), base_url=f"http://127.0.0.1:{port}",
                                       strict_mcp=mcp.strict, mcp_config=mcp_file,
                                       allow_tools=search.allowed_tools(), perm_mode=perm,
                                       tool_search=tsearch.enabled)
        ui.line(ui.style.green("Launching Claude Code…"))
        ui.line()
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(cmd[0], cmd, env)
        return EXIT_ERROR  # not reached
    except Cancelled:
        eprint("\nCancelled. Nothing was launched.")
        return EXIT_CANCELLED
    except KeyboardInterrupt:
        eprint("\nCancelled. Nothing was launched.")
        return EXIT_CANCELLED
    except LauncherError as e:
        print_error(e)
        return e.exit_code
    except OSError as e:
        print_error(LauncherError(f"Could not start Claude Code: {e}"))
        return EXIT_ERROR
