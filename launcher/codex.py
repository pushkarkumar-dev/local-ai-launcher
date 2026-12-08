"""codex-local: run OpenAI Codex against a model on a self-hosted server.

Codex talks the OpenAI Responses API (/v1/responses). It is pointed at the
server with a custom model provider defined only through `-c` overrides,
which apply to the launched process and are never written to ~/.codex.

Why not `codex --oss --local-provider lmstudio`? In Codex 0.166 that start-up
path can download a missing model (`lms get --yes`), warm-load it, and falls
back to openai/gpt-oss-20b when no model is given. The launcher must never
load models, so it uses a plain provider definition instead.

By default the provider points at the compatibility shim on 127.0.0.1, which
merges Codex's two leading "developer" messages into one (see compat_shim.py).

--no-mcp turns off, for this run only, every MCP server and plugin named in
$CODEX_HOME/config.toml and ChatGPT apps, with `-c …enabled=false` overrides.
Their tool definitions can make one request larger than a local model's whole
context (414K tokens measured with Codex 0.172 on 2026-12-02).

--mcp-tools SERVER:TOOL,… (and "mcp_tools" in config.json) keeps only some
tools of a stdio server by wrapping its command in mcp_filter.py, again with
`-c` overrides (mcp_servers.NAME.command / .args). Alone, the flag turns off
everything else the way --no-mcp does and keeps the servers it names.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Tuple

from .common import (EXIT_CANCELLED, EXIT_ERROR, EXIT_USAGE, STYLE, Cancelled, LauncherError,
                     cli_version, eprint, print_error, print_warning, shell_quote_cmd,
                     start_compat_shim, which)
from .config import Settings, load_settings
from .selection import (Target, confirm_launch, resolve_target, route_check_model, show_summary,
                        split_args, wants_info_only)
from .terminal_ui import TerminalUI
from .tool_filter import Filters, cli_filters, is_stdio, merged, summary, wrap_command

PROTOCOL = "OpenAI Responses API (/v1/responses)"
PROVIDER_ID = "local_ai_launcher"
SHIM_PLACEHOLDER = "http://127.0.0.1:<port>/v1"
TESTED_VERSION = (0, 166, 0)
MIN_VERSION = (0, 100, 0)

HELP = """\
codex-local: run OpenAI Codex on a model served by LM Studio or vLLM (local or on the LAN)

Usage:
  codex-local [launcher options] [codex arguments…]
  codex-local [launcher options] -- [codex arguments…]

Launcher options:
  --provider NAME   lmstudio or vllm (ollama is planned for phase 2)
  --url URL         server to use, e.g. http://192.168.1.50:1234
  --model ID, -m ID a model that is already loaded (skips the model menu)
  --yes             skip the final confirmation
  --no-mcp          turn off your MCP servers, plugins and ChatGPT apps for this
                    run (much smaller prompts; Codex keeps its built-in tools)
  --mcp             keep them on, even if the config says "mcp": "off"
  --mcp-tools SERVER:TOOL,TOOL…
                    keep only these tools of that MCP server (names or
                    wildcards, e.g. comfy-gateway:queue_run,run_edit_image_qwen*);
                    repeat it for more servers. Alone, it turns off everything
                    else like --no-mcp and keeps the servers it names; with
                    --mcp it filters those and leaves the rest on. "mcp_tools"
                    in config/config.json filters every session that has the
                    server on.
  --no-shim         talk to the server directly, without the compatibility shim
  --dry-run         show what would be launched, then exit
  -h, --help        this help (use `codex-local -- --help` for Codex's help)

Every other argument goes to `codex` unchanged, subcommands included:
  codex-local
  codex-local resume --last
  codex-local --model qwen3.8-27b exec "summarise README.md"

Servers come from config/config.json, or from LMSTUDIO_URL / VLLM_URL
(comma-separated for several). If the server needs a token, export it as
LMSTUDIO_API_KEY / VLLM_API_KEY. With --url and no --provider, the server
type is detected.

Nothing is written to ~/.codex; `codex` keeps working exactly as before.
"""


def toml_string(s: str) -> str:
    """A TOML basic string."""
    out = s.replace("\\", "\\\\").replace('"', '\\"')
    out = re.sub(r"[\x00-\x1f\x7f]", lambda m: "\\u%04x" % ord(m.group()), out)
    return f'"{out}"'


def build_overrides(target: Target, settings: Settings,
                    base_url: Optional[str] = None) -> List[str]:
    """base_url replaces the server's /v1 URL (used for the shim)."""
    model = target.model
    p = f"model_providers.{PROVIDER_ID}"
    name = f"{target.provider.label} - {target.endpoint.name} (local-ai-launcher)"
    ov = [
        f"model_provider={toml_string(PROVIDER_ID)}",
        f"{p}.name={toml_string(name)}",
        f"{p}.base_url={toml_string(base_url or target.provider.openai_base_url(target.endpoint))}",
        f"{p}.wire_api={toml_string('responses')}",
    ]
    if target.provider.token(target.endpoint):
        # Codex reads the token from this variable itself; it never appears in argv.
        ov.append(f"{p}.env_key={toml_string(target.endpoint.api_key_env)}")
    ov.append(f"model={toml_string(model.id)}")
    ov.append(f"review_model={toml_string(model.id)}")
    if model.context_length:
        ov.append(f"model_context_window={model.context_length}")
        pct = settings.codex.get("auto_compact_percent", 80)
        try:
            pct = int(pct)
        except (TypeError, ValueError):
            raise LauncherError("codex.auto_compact_percent must be an integer.")
        if 10 <= pct <= 95:
            ov.append(f"model_auto_compact_token_limit={model.context_length * pct // 100}")
    ov.extend(target.provider.codex_overrides)
    extra = settings.codex.get("extra_overrides") or []
    if not isinstance(extra, list):
        raise LauncherError("codex.extra_overrides in the config must be a list of strings.")
    for item in extra:
        ov.append(str(item))
    return ov


# --- MCP servers and plugins ----------------------------------------------

_TABLE_RE = re.compile(r"^\s*\[\s*([^\[\]]+?)\s*\]\s*(#.*)?$")
_KEY_RE = re.compile(r'^\s*("([^"]*)"|\'([^\']*)\'|([A-Za-z0-9_-]+))\s*=')
_PART_RE = re.compile(r'\s*("([^"]*)"|\'([^\']*)\'|([A-Za-z0-9_@-]+))\s*(\.|$)')
# A name Codex's `-c` parser can take unquoted: it splits the path on dots,
# and keeps quotes as part of the name (which would add a new, empty entry).
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_@-]+$")


def codex_config_path() -> str:
    home = os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")
    return os.path.join(home, "config.toml")


def _split_key_path(text: str) -> Optional[List[str]]:
    parts: List[str] = []
    pos = 0
    while pos < len(text):
        m = _PART_RE.match(text, pos)
        if not m:
            return None
        parts.append(next(g for g in (m.group(2), m.group(3), m.group(4)) if g is not None))
        pos = m.end()
        if not m.group(5):
            break
    return parts


def parse_codex_extensions(text: str) -> Tuple[List[str], List[str]]:
    """(MCP server names, enabled plugin names) from a Codex config.toml.
    Uses tomllib when this Python has it (3.11+), else a line-based reader that
    understands [mcp_servers.NAME] / [plugins."NAME"] tables and inline
    entries under [mcp_servers]."""
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        tomllib = None
    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            servers = data.get("mcp_servers") if isinstance(data.get("mcp_servers"), dict) else {}
            plugins = data.get("plugins") if isinstance(data.get("plugins"), dict) else {}
            return (list(servers),
                    [n for n, v in plugins.items()
                     if not (isinstance(v, dict) and v.get("enabled") is False)])
    servers: List[str] = []
    plugins: Dict[str, bool] = {}
    table: List[str] = []
    for line in text.splitlines():
        m = _TABLE_RE.match(line)
        if m and not line.lstrip().startswith("[["):
            table = _split_key_path(m.group(1)) or []
            if len(table) >= 2 and table[0] == "mcp_servers" and table[1] not in servers:
                servers.append(table[1])
            if len(table) == 2 and table[0] == "plugins":
                plugins.setdefault(table[1], True)
            continue
        k = _KEY_RE.match(line)
        if not k:
            continue
        key = next(g for g in (k.group(2), k.group(3), k.group(4)) if g is not None)
        if table == ["mcp_servers"] and key not in servers:
            servers.append(key)
        if len(table) == 2 and table[0] == "plugins" and key == "enabled":
            plugins[table[1]] = "false" not in line.split("=", 1)[1].split("#")[0]
    return servers, [n for n, on in plugins.items() if on]


def no_mcp_overrides(path: Optional[str] = None) -> Tuple[List[str], List[str], List[str]]:
    """(-c overrides, MCP server names, plugin names) that turn off ChatGPT
    apps and every MCP server and plugin in the Codex config, for one run."""
    path = path or codex_config_path()
    try:
        with open(path, encoding="utf-8") as f:
            servers, plugins = parse_codex_extensions(f.read())
    except OSError:
        servers, plugins = [], []
    for name in servers + plugins:
        if not _SAFE_NAME_RE.match(name):
            raise LauncherError(
                f"--no-mcp can't turn off '{name}' from {path}: Codex's -c option can't "
                f"name it (only letters, digits, '_', '-' and '@' work).",
                hint="Turn it off in that file yourself, or run without --no-mcp.")
    ov = ["features.apps=false"]
    ov += [f"mcp_servers.{n}.enabled=false" for n in servers]
    ov += [f"plugins.{n}.enabled=false" for n in plugins]
    return ov, servers, plugins


def codex_servers(path: Optional[str] = None) -> Dict[str, Dict]:
    """The [mcp_servers.*] tables of the Codex config (needs Python 3.11+)."""
    path = path or codex_config_path()
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        raise LauncherError("--mcp-tools / \"mcp_tools\" with codex-local needs Python 3.11 or "
                            "newer, to read the MCP servers' commands from config.toml.")
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise LauncherError(f"Could not read the MCP servers in {path}: {e}")
    servers = data.get("mcp_servers")
    if not isinstance(servers, dict):
        return {}
    return {str(k): v for k, v in servers.items() if isinstance(v, dict)}


def filter_overrides(filters: Filters, cli: Filters, servers: Dict[str, Dict],
                     path: Optional[str] = None) -> Tuple[List[str], Dict[str, List[str]]]:
    """(-c overrides that wrap each filtered server's command, filters in
    effect). Servers that are turned off in config.toml are skipped unless the
    flag names them."""
    path = path or codex_config_path()
    ov: List[str] = []
    used: Dict[str, List[str]] = {}
    for name, pats in filters.items():
        cfg = servers.get(name)
        if cfg is None:
            if name in cli:
                raise LauncherError(f"--mcp-tools names '{name}', which is not an MCP server in "
                                    f"{path}.", hint="Available: " + (", ".join(servers) or "none") + ".",
                                    exit_code=EXIT_USAGE)
            continue
        if cfg.get("enabled") is False and name not in cli:
            continue
        if not is_stdio(cfg):
            if name in cli:
                raise LauncherError(f"--mcp-tools can't filter '{name}': it is a URL (HTTP) server, "
                                    f"and only command (stdio) servers can be filtered.",
                                    exit_code=EXIT_USAGE)
            print_warning(f"mcp_tools.{name} in the config is ignored: '{name}' is a URL "
                          f"server, and only command (stdio) servers can be filtered.")
            continue
        if not _SAFE_NAME_RE.match(name):
            raise LauncherError(f"--mcp-tools can't filter '{name}': Codex's -c option can't name "
                                f"it (only letters, digits, '_', '-' and '@' work).")
        args = cfg.get("args") or []
        if not isinstance(args, list):
            raise LauncherError(f"mcp_servers.{name}.args in {path} is not a list.")
        command, new_args = wrap_command(str(cfg["command"]), [str(a) for a in args], pats)
        ov.append(f"mcp_servers.{name}.command={toml_string(command)}")
        ov.append(f"mcp_servers.{name}.args=[" + ",".join(toml_string(a) for a in new_args) + "]")
        if name in cli:
            ov.append(f"mcp_servers.{name}.enabled=true")
        used[name] = pats
    return ov, used


def mcp_mode(opts, settings: Settings) -> bool:
    """True when MCP servers, plugins and apps stay on (Codex's default)."""
    if opts.no_mcp:
        return False
    if opts.with_mcp:
        return True
    mode = settings.codex.get("mcp", "on")
    if mode not in ("on", "off"):
        raise LauncherError('codex.mcp in the config must be "on" or "off".')
    return mode == "on"


def build_launch(target: Target, settings: Settings, codex_path: str,
                 passthrough: List[str], base_env: Dict[str, str],
                 base_url: Optional[str] = None, mcp_off: Optional[List[str]] = None
                 ) -> Tuple[List[str], Dict[str, str], List[Tuple[str, str]]]:
    overrides = build_overrides(target, settings, base_url) + list(mcp_off or [])
    argv = [codex_path]
    for ov in overrides:
        argv += ["-c", ov]
    argv += passthrough
    env = dict(base_env)
    token = target.provider.token(target.endpoint)
    var = target.endpoint.api_key_env
    from_file = bool(token) and not base_env.get(var)
    if from_file:
        # From api_key_file: Codex reads tokens from a variable (env_key), so
        # it goes into this one, for the child process only.
        env[var] = token
    display: List[Tuple[str, str]] = []
    if base_url:
        display.append(("provider base_url",
                        f"{base_url}  (compat shim → {target.provider.openai_base_url(target.endpoint)})"))
    if token:
        display.append((var, f"<from file {target.endpoint.api_key_file}; read by Codex via env_key>"
                        if from_file else "<set; read by Codex via env_key>"))
    return argv, env, display


def display_command(argv: List[str]) -> str:
    return shell_quote_cmd(argv)


_CONFLICT_KEYS = ("model=", "model_provider=", "model_providers.", "oss_provider=")


def check_conflicts(passthrough: List[str]) -> None:
    for i, a in enumerate(passthrough):
        if a in ("--oss", "--local-provider") or a.startswith("--local-provider="):
            raise LauncherError(
                f"Don't pass {a.split('=')[0]} to codex-local: it sets up the provider itself, "
                f"and Codex's --oss mode may download or load models.",
                exit_code=EXIT_USAGE)
        if a in ("-c", "--config") and i + 1 < len(passthrough):
            val = passthrough[i + 1].replace(" ", "")
            if val.startswith(_CONFLICT_KEYS):
                raise LauncherError(
                    f"`{a} {passthrough[i + 1]}` would override the provider or model that "
                    f"codex-local sets. Use --provider/--url/--model instead.",
                    exit_code=EXIT_USAGE)


def find_codex() -> str:
    override = os.environ.get("LOCAL_AI_LAUNCHER_CODEX_BIN")
    if override:
        return override
    path = which("codex", ("~/.local/bin",))
    if not path:
        raise LauncherError(
            "OpenAI Codex CLI ('codex') was not found on PATH.",
            hint="Install it: https://developers.openai.com/codex/cli")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        opts = split_args(argv, model_short_flag=True,
                          extra_flags=("--no-shim", "--no-mcp", "--mcp", "--mcp-tools"))
        if opts.help:
            sys.stdout.write(HELP)
            return 0
        codex_path = find_codex()
        if wants_info_only(opts.passthrough):
            os.execv(codex_path, [codex_path] + opts.passthrough)
        check_conflicts(opts.passthrough)

        settings = load_settings()
        ui = TerminalUI()
        ui.banner("OpenAI Codex · self-hosted models")

        version_text, version = cli_version(codex_path)
        if version and version < MIN_VERSION:
            print_warning(f"{version_text} is older than {'.'.join(map(str, MIN_VERSION))}; "
                          f"custom providers may not use the Responses API there.")

        target = resolve_target(settings, opts, ui)

        route = target.provider.check_route(target.endpoint, "/v1/responses",
                                            settings.timeout_seconds,
                                            route_check_model(target))
        if route.ok is False:
            raise LauncherError(
                f"{target.endpoint.url} does not offer the OpenAI Responses API "
                f"(/v1/responses), which this Codex version requires.",
                hint=target.provider.upgrade_hint)
        if route.ok is None:
            print_warning(f"Could not confirm /v1/responses on {target.endpoint.url}: "
                          f"{route.detail}")

        shim = bool(settings.codex.get("compat_shim", True)) and not opts.no_shim
        cli = cli_filters(opts.mcp_tools)
        only_named = bool(cli) and not opts.with_mcp   # --mcp-tools alone
        mcp_on = only_named or mcp_mode(opts, settings)
        mcp_off, servers, plugins = (no_mcp_overrides() if only_named or not mcp_on
                                     else ([], [], []))
        used: Dict[str, List[str]] = {}
        filters = merged(settings.mcp_tools, cli)
        if mcp_on and filters:
            all_servers = codex_servers()
            if only_named:
                filters = {n: p for n, p in filters.items() if n in cli}
            wrap, used = filter_overrides(filters, cli, all_servers)
            if only_named:
                mcp_off = [o for o in mcp_off
                           if not any(o == f"mcp_servers.{n}.enabled=false" for n in cli)]
                servers = [n for n in servers if n not in cli]
            mcp_off += wrap
        cmd, env, env_lines = build_launch(target, settings, codex_path, opts.passthrough,
                                           dict(os.environ),
                                           base_url=SHIM_PLACEHOLDER if shim else None,
                                           mcp_off=mcp_off)
        ver = version_text.replace("codex-cli ", "") if version_text else ""
        if only_named:
            mcp_row = (f"only {', '.join(cli)}; off for this run: {len(servers)} other MCP "
                       f"server{'s' if len(servers) != 1 else ''}, {len(plugins)} plugin"
                       f"{'s' if len(plugins) != 1 else ''}, ChatGPT apps")
        elif mcp_on:
            mcp_row = "on: your MCP servers, plugins and ChatGPT apps (as in plain codex)"
        else:
            mcp_row = (f"off for this run: {len(servers)} MCP server"
                       f"{'s' if len(servers) != 1 else ''}, {len(plugins)} plugin"
                       f"{'s' if len(plugins) != 1 else ''}, ChatGPT apps")
        show_summary(ui, "OpenAI Codex", ver, target, PROTOCOL, display_command(cmd), env_lines,
                     extra_rows=[("MCP", mcp_row)]
                     + ([("MCP tools", "only " + summary(used))] if used else []))
        if mcp_on and not only_named:
            ui.line(ui.style.dim("Tip: --no-mcp leaves out your MCP servers', plugins' and apps' "
                                 "tool lists, which can be bigger than a local model's context."))
            ui.line()

        if opts.dry_run:
            ui.line(STYLE.dim("Dry run: nothing launched."))
            return 0
        confirm_launch(ui, opts, target)
        if shim:
            port = start_compat_shim(target.endpoint.url)
            cmd, env, _ = build_launch(target, settings, codex_path, opts.passthrough,
                                       dict(os.environ), base_url=f"http://127.0.0.1:{port}/v1",
                                       mcp_off=mcp_off)
        ui.line(ui.style.green("Launching Codex…"))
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
        print_error(LauncherError(f"Could not start Codex: {e}"))
        return EXIT_ERROR
