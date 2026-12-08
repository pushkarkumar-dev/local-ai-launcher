"""local-ai-launcher doctor: read-only diagnostics.

Nothing here writes files, loads models or prints secrets. The optional
generation checks send one tiny request to a model that is already loaded.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__
from .common import (EXIT_ERROR, EXIT_OK, EXIT_USAGE, LauncherError, Style, HttpError,
                     cli_version, http_json, http_request, is_loopback_host,
                     is_public_ip_literal, print_error, url_host, which)
from .config import KNOWN_PROVIDERS, PROJECT_ROOT, load_settings
from .models import detail_lines, format_context, model_warnings
from .providers import LMS_DIRS, PROVIDERS, ProbeResult, _run_json, probe_all
from . import claude as claude_mod
from . import codex as codex_mod

S = Style(sys.stdout)

HELP = """\
local-ai-launcher: helper command for claude-local and codex-local

Usage:
  local-ai-launcher doctor [--quick]   check CLIs, servers, models and API compatibility
  local-ai-launcher version            print the launcher version
  local-ai-launcher help               this help

doctor --quick skips the two tiny generation requests.
"""


def ok(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}{S.green('✔')} {msg}")


def warn(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}{S.yellow('!')} {msg}")


def bad(msg: str, indent: int = 2) -> None:
    print(f"{' ' * indent}{S.red('✘')} {msg}")


def info(msg: str, indent: int = 4) -> None:
    print(f"{' ' * indent}{S.dim(msg)}")


def section(title: str) -> None:
    print()
    print(S.bold(title))


def _version_note(v: Optional[tuple], tested: tuple) -> str:
    if not v:
        return ""
    if v == tested:
        return " (tested version)"
    return " (newer than the tested " + ".".join(map(str, tested)) + ")" if v > tested else \
        " (older than the tested " + ".".join(map(str, tested)) + ")"


def check_environment() -> int:
    problems = 0
    section("Environment")
    ok(f"Python {platform.python_version()} ({sys.executable})")
    if sys.version_info < (3, 9):
        bad("Python 3.9 or newer is required")
        problems += 1
    jq = which("jq")
    if jq:
        ok(f"jq available ({jq}); not required by the launcher")
    else:
        info("jq not found; not required by the launcher")
    ok(f"local-ai-launcher {__version__} ({PROJECT_ROOT})")

    home_bin = os.path.expanduser("~/bin")
    path_dirs = [os.path.realpath(p) for p in os.environ.get("PATH", "").split(":") if p]
    if os.path.realpath(home_bin) in path_dirs:
        ok("~/bin is on PATH")
    else:
        warn("~/bin is not on PATH in this shell (run install.sh, then open a new terminal)")
    for cmd in ("claude-local", "codex-local", "local-ai-launcher"):
        p = os.path.join(home_bin, cmd)
        if os.path.islink(p) and os.path.realpath(p) == str(PROJECT_ROOT / "bin" / cmd):
            ok(f"~/bin/{cmd} → this project")
        elif os.path.exists(p):
            warn(f"~/bin/{cmd} exists but does not point to this project")
        else:
            warn(f"~/bin/{cmd} is not installed (run ./install.sh)")
    return problems


def check_clis() -> int:
    problems = 0
    section("Agent CLIs")
    for label, finder, mod in (("Claude Code", claude_mod.find_claude, claude_mod),
                               ("OpenAI Codex", codex_mod.find_codex, codex_mod)):
        try:
            path = finder()
        except LauncherError as e:
            bad(e.message)
            problems += 1
            continue
        text, v = cli_version(path)
        if v and v < mod.MIN_VERSION:
            warn(f"{label}: {text} at {path}, older than the minimum "
                 f"{'.'.join(map(str, mod.MIN_VERSION))}")
        else:
            ok(f"{label}: {text}{_version_note(v, mod.TESTED_VERSION)}  {S.dim(path)}")
    return problems


def check_isolation() -> None:
    section("Configuration isolation (read-only checks)")
    cs = Path.home() / ".claude" / "settings.json"
    if cs.is_file():
        try:
            data = json.loads(cs.read_text(encoding="utf-8"))
            env = data.get("env") or {}
            risky = sorted(k for k in env if k.startswith("ANTHROPIC_") or k.startswith("CLAUDE_CODE_USE_"))
            if risky:
                warn(f"~/.claude/settings.json sets {', '.join(risky)} in 'env'. claude-local "
                     f"overrides these with --settings, but check them.")
            else:
                ok("~/.claude/settings.json has no ANTHROPIC_* routing in 'env'")
            if data.get("apiKeyHelper"):
                warn("~/.claude/settings.json defines apiKeyHelper; its key could be sent to "
                     "the local server instead of the placeholder token.")
            if data.get("model"):
                info(f"its \"model\": \"{data['model']}\" is overridden by --model for "
                     f"claude-local only")
        except (ValueError, OSError) as e:
            warn(f"could not read ~/.claude/settings.json: {e}")
    else:
        info("~/.claude/settings.json not found")

    ct = Path.home() / ".codex" / "config.toml"
    if ct.is_file():
        try:
            text = ct.read_text(encoding="utf-8")
            if re.search(r"^\s*model_provider\s*=", text, re.M):
                info("~/.codex/config.toml sets model_provider; codex-local overrides it with -c")
            else:
                ok("~/.codex/config.toml has no active model_provider")
            if re.search(r'^\s*\[model_providers\.("?)local_ai_launcher\1\]', text, re.M):
                warn("~/.codex/config.toml defines [model_providers.local_ai_launcher]; "
                     "codex-local's -c overrides layer on top of it")
        except OSError as e:
            warn(f"could not read ~/.codex/config.toml: {e}")
    else:
        info("~/.codex/config.toml not found")

    if os.environ.get("ANTHROPIC_API_KEY"):
        info("ANTHROPIC_API_KEY is set in this shell; claude-local removes it from the child")
    if os.environ.get("OPENAI_BASE_URL"):
        info(f"OPENAI_BASE_URL={os.environ['OPENAI_BASE_URL']} is set; plain `codex` may use "
             f"it, codex-local ignores it")


def check_lm_link() -> None:
    if os.environ.get("LOCAL_AI_LAUNCHER_NO_LMS") == "1":
        return
    lms = which("lms", LMS_DIRS)
    if not lms:
        return
    status = _run_json([lms, "link", "status", "--json"])
    if not isinstance(status, dict):
        return
    section("LM Link (as seen by this Mac's LM Studio)")
    ok(f"this device: {status.get('deviceName', '?')}, status {status.get('status', '?')}")
    for peer in status.get("peers") or []:
        models = peer.get("loadedModels") or []
        line = f"{peer.get('deviceName', '?')}: {peer.get('status', '?')}"
        line += f", loaded: {', '.join(models)}" if models else ", no models loaded"
        (ok if peer.get("status") == "connected" else warn)(line)


def _generation_check(p: ProbeResult, path: str, body: dict, timeout: float) -> None:
    prov = PROVIDERS[p.endpoint.provider]
    t0 = time.time()
    try:
        status, text = http_request("POST", p.endpoint.url + path, body=body,
                                    headers=prov.auth_headers(p.endpoint), timeout=timeout)
    except HttpError as e:
        bad(f"POST {path} with {body['model']}: {e.detail}", indent=6)
        return
    dt = time.time() - t0
    if 200 <= status < 300:
        ok(f"POST {path} with {body['model']}: HTTP {status} in {dt:.1f}s", indent=6)
    else:
        bad(f"POST {path} with {body['model']}: HTTP {status} {text[:160]}", indent=6)


def check_servers(quick: bool) -> int:
    settings = load_settings()
    section("Configuration")
    ok(f"config file: {settings.config_path or 'none (built-in defaults)'}")
    for var in ("LMSTUDIO_URL", "OLLAMA_URL", "VLLM_URL"):
        if os.environ.get(var):
            info(f"{var}={os.environ[var]} overrides the config file")
    info(f"timeout {settings.timeout_seconds}s, minimum context "
         f"{format_context(settings.min_context_tokens)}")

    probes = probe_all(settings.endpoints, settings.timeout_seconds)
    running = 0
    for pid in KNOWN_PROVIDERS:
        prov = PROVIDERS[pid]
        mine = [p for p in probes if p.endpoint.provider == pid]
        suffix = "" if prov.implemented else S.dim("  (planned, phase 2)")
        section(f"{prov.label} servers{suffix}")
        if not mine:
            info("none configured")
            continue
        for p in mine:
            ep = p.endpoint
            head = f"{ep.name}  {S.dim(ep.url)}"
            if is_public_ip_literal(url_host(ep.url)):
                warn(f"{ep.url} is a public IP; keep inference servers on the LAN")
            tok = prov.token(ep)
            tok_note = f"token from {prov.token_source(ep)}" if tok else "no token"
            if not prov.implemented:
                info(f"{head}: {p.detail}")
                continue
            if not p.ok:
                bad(f"{head}: {p.status}, {p.detail}")
                if p.hint:
                    info(p.hint)
                continue
            running += 1
            ok(f"{head}: RUNNING ({tok_note}), {p.detail}")
            if not p.models:
                warn("No models currently loaded. Load a model and retry.")
            for m in p.models:
                print(f"      {S.bold(m.title)}")
                for d in detail_lines(m):
                    info(f"  {d}")
                for w in model_warnings(m, settings.min_context_tokens):
                    print(f"      {S.yellow('!')} {w}")
            for m in p.swappable:
                print(f"      {S.bold(m.title)} {S.yellow('[SWAPS IN]')}")
                for d in detail_lines(m):
                    info(f"  {d}")

            # Compatibility checks
            print(f"    {S.dim('API compatibility:')}")
            try:
                status, data = http_json("GET", ep.url + "/v1/models",
                                         headers=prov.auth_headers(ep),
                                         timeout=settings.timeout_seconds)
                n = len(data.get("data", [])) if isinstance(data, dict) else 0
                ok(f"GET /v1/models: HTTP {status} ({n} ids)", indent=6)
            except HttpError as e:
                bad(f"GET /v1/models: {e.detail}", indent=6)
            routes = (("/v1/messages", "claude-local", True),
                      ("/v1/responses", "codex-local", True),
                      ("/v1/messages/count_tokens", "claude-local", False))
            if not prov.serves_messages:
                info(f"- {prov.label}: codex-local only (no Anthropic Messages API)", indent=6)
                routes = tuple(r for r in routes if r[1] != "claude-local")
            for path, who, required in routes:
                c = prov.check_route(ep, path, settings.timeout_seconds,
                                    p.models[0].id if p.models else None)
                if c.ok:
                    ok(f"POST {path}: {c.detail} (used by {who})", indent=6)
                elif c.ok is False and required:
                    bad(f"POST {path}: {c.detail}; {who} will not work", indent=6)
                elif c.ok is False:
                    info(f"- POST {path}: not offered (optional; Claude Code falls back "
                         f"to estimating token counts)", indent=6)
                else:
                    warn(f"POST {path}: {c.detail}", indent=6)
            if p.models and not quick:
                m = p.models[0]
                if prov.serves_messages:
                    _generation_check(p, "/v1/messages",
                                      {"model": m.id, "max_tokens": 8,
                                       "messages": [{"role": "user", "content": "ping"}]}, 180)
                _generation_check(p, "/v1/responses",
                                  {"model": m.id, "input": "ping", "max_output_tokens": 16},
                                  180)
    if running == 0:
        print()
        bad("No inference server is reachable.")
    return 0 if running else 1


def doctor(args: List[str]) -> int:
    quick = "--quick" in args
    print(S.bold("local-ai-launcher doctor"))
    problems = check_environment()
    problems += check_clis()
    check_isolation()
    check_lm_link()
    problems += check_servers(quick)
    print()
    if problems:
        print(S.yellow(f"Done, with {problems} problem(s) above."))
        return EXIT_ERROR
    print(S.green("All checks passed."))
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args or args[0] in ("help", "-h", "--help"):
            sys.stdout.write(HELP)
            return EXIT_OK if args else EXIT_USAGE
        if args[0] in ("version", "--version"):
            print(f"local-ai-launcher {__version__}")
            return EXIT_OK
        if args[0] == "doctor":
            return doctor(args[1:])
        print_error(LauncherError(f"Unknown command '{args[0]}'.", hint="Try: local-ai-launcher doctor"))
        return EXIT_USAGE
    except LauncherError as e:
        print_error(e)
        return e.exit_code
    except KeyboardInterrupt:
        return 130
