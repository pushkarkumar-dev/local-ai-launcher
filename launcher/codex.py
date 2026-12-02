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
from .selection import (Target, confirm_launch, resolve_target, show_summary, split_args,
                        wants_info_only)
from .terminal_ui import TerminalUI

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
    extra = settings.codex.get("extra_overrides") or []
    if not isinstance(extra, list):
        raise LauncherError("codex.extra_overrides in the config must be a list of strings.")
    for item in extra:
        ov.append(str(item))
    return ov


def build_launch(target: Target, settings: Settings, codex_path: str,
                 passthrough: List[str], base_env: Dict[str, str],
                 base_url: Optional[str] = None
                 ) -> Tuple[List[str], Dict[str, str], List[Tuple[str, str]]]:
    overrides = build_overrides(target, settings, base_url)
    argv = [codex_path]
    for ov in overrides:
        argv += ["-c", ov]
    argv += passthrough
    env = dict(base_env)  # the token (if any) is already in its own variable
    token = target.provider.token(target.endpoint)
    display: List[Tuple[str, str]] = []
    if base_url:
        display.append(("provider base_url",
                        f"{base_url}  (compat shim → {target.provider.openai_base_url(target.endpoint)})"))
    if token:
        display.append((target.endpoint.api_key_env, "<set; read by Codex via env_key>"))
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
        opts = split_args(argv, model_short_flag=True, extra_flags=("--no-shim",))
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
                                            settings.timeout_seconds)
        if route.ok is False:
            raise LauncherError(
                f"{target.endpoint.url} does not offer the OpenAI Responses API "
                f"(/v1/responses), which this Codex version requires.",
                hint=target.provider.upgrade_hint)
        if route.ok is None:
            print_warning(f"Could not confirm /v1/responses on {target.endpoint.url}: "
                          f"{route.detail}")

        shim = bool(settings.codex.get("compat_shim", True)) and not opts.no_shim
        cmd, env, env_lines = build_launch(target, settings, codex_path, opts.passthrough,
                                           dict(os.environ),
                                           base_url=SHIM_PLACEHOLDER if shim else None)
        ver = version_text.replace("codex-cli ", "") if version_text else ""
        show_summary(ui, "OpenAI Codex", ver, target, PROTOCOL, display_command(cmd), env_lines)

        if opts.dry_run:
            ui.line(STYLE.dim("Dry run: nothing launched."))
            return 0
        confirm_launch(ui, opts, target)
        if shim:
            port = start_compat_shim(target.endpoint.url)
            cmd, env, _ = build_launch(target, settings, codex_path, opts.passthrough,
                                       dict(os.environ), base_url=f"http://127.0.0.1:{port}/v1")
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
