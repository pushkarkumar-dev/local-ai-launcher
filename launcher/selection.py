"""Shared flow for both launchers: parse launcher options, probe servers,
choose server and model, show the summary and confirm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .common import (EXIT_USAGE, LauncherError, is_public_ip_literal, print_warning,
                     url_host)
from .config import KNOWN_PROVIDERS, Endpoint, Settings, cli_endpoint
from .models import ModelInfo, detail_lines, format_context, model_warnings
from .providers import (AUTH_ERROR, NOT_RUNNING, PROVIDERS, RUNNING, TIMEOUT, Provider,
                        ProbeResult, detectable_provider_ids, implemented_provider_ids,
                        probe_all)
from .terminal_ui import MenuItem, TerminalUI

NO_MODELS_MESSAGE = "No models currently loaded. Load a model in LM Studio or Ollama and retry."


# ----------------------------------------------------------------------------
# Argument splitting
# ----------------------------------------------------------------------------

@dataclass
class LaunchOptions:
    provider: Optional[str] = None
    url: Optional[str] = None
    model: Optional[str] = None
    yes: bool = False
    dry_run: bool = False
    help: bool = False
    no_mcp: bool = False
    with_mcp: bool = False
    no_shim: bool = False
    no_web_search: bool = False         # claude-local only
    mcp_servers: Optional[str] = None   # --mcp-servers a,b (claude-local only)
    mcp_tools: List[str] = field(default_factory=list)  # --mcp-tools SERVER:T,T (repeatable)
    passthrough: List[str] = field(default_factory=list)


INFO_FLAGS = {"--help", "-h", "--version"}


def split_args(argv: List[str], model_short_flag: bool = False,
               extra_flags: Tuple[str, ...] = ()) -> LaunchOptions:
    """Take the launcher's own options out of argv; keep the rest, in order,
    for the agent CLI. A lone `--` ends the launcher's options."""
    opts = LaunchOptions()
    value_opts = {"--provider": "provider", "--url": "url", "--model": "model"}
    if model_short_flag:
        value_opts["-m"] = "model"
    if "--mcp-servers" in extra_flags:
        value_opts["--mcp-servers"] = "mcp_servers"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            opts.passthrough.extend(argv[i + 1:])
            break
        name, eq, val = a.partition("=")
        if name == "--mcp-tools" and name in extra_flags:
            if not eq:
                if i + 1 >= len(argv) or argv[i + 1] == "--":
                    raise LauncherError(f"{name} needs a value.", exit_code=EXIT_USAGE)
                val = argv[i + 1]
                i += 1
            if not val:
                raise LauncherError(f"{name} needs a value.", exit_code=EXIT_USAGE)
            opts.mcp_tools.append(val)
        elif name in value_opts:
            if not eq:
                if i + 1 >= len(argv) or argv[i + 1] == "--":
                    raise LauncherError(f"{name} needs a value.", exit_code=EXIT_USAGE)
                val = argv[i + 1]
                i += 1
            if not val:
                raise LauncherError(f"{name} needs a value.", exit_code=EXIT_USAGE)
            setattr(opts, value_opts[name], val)
        elif a == "--yes":
            opts.yes = True
        elif a == "--dry-run":
            opts.dry_run = True
        elif a == "--no-mcp" and a in extra_flags:
            opts.no_mcp = True
        elif a == "--mcp" and a in extra_flags:
            opts.with_mcp = True
        elif a == "--no-shim" and a in extra_flags:
            opts.no_shim = True
        elif a == "--no-web-search" and a in extra_flags:
            opts.no_web_search = True
        elif a in ("--help", "-h") and not opts.passthrough:
            opts.help = True
        else:
            opts.passthrough.append(a)
        i += 1
    if opts.no_mcp and opts.with_mcp:
        raise LauncherError("Use either --mcp or --no-mcp, not both.", exit_code=EXIT_USAGE)
    if opts.mcp_servers is not None and (opts.no_mcp or opts.with_mcp):
        raise LauncherError("--mcp-servers already says which servers to load; drop "
                            "--mcp / --no-mcp.", exit_code=EXIT_USAGE)
    if opts.mcp_tools and opts.no_mcp:
        raise LauncherError("--mcp-tools picks tools of MCP servers, and --no-mcp turns them all "
                            "off; use one of them.", exit_code=EXIT_USAGE)
    if opts.provider:
        opts.provider = opts.provider.strip().lower()
    return opts


def wants_info_only(passthrough: List[str]) -> bool:
    """True when the agent CLI is only asked for help or its version, which
    needs no model."""
    return any(a in INFO_FLAGS for a in passthrough)


# ----------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------

@dataclass
class Target:
    provider: Provider
    endpoint: Endpoint
    model: ModelInfo
    probe: ProbeResult
    warnings: List[str]


def _provider_list_hint() -> str:
    hint = "Available: " + ", ".join(implemented_provider_ids()) + "."
    planned = [p for p in KNOWN_PROVIDERS if not PROVIDERS[p].implemented]
    if planned:
        hint += " Planned for phase 2: " + ", ".join(planned) + "."
    return hint


def _validate_provider(pid: Optional[str]) -> None:
    if pid is None:
        return
    if pid not in KNOWN_PROVIDERS:
        raise LauncherError(f"Unknown provider '{pid}'.", hint=_provider_list_hint(),
                            exit_code=EXIT_USAGE)
    if not PROVIDERS[pid].implemented:
        raise LauncherError(
            f"{PROVIDERS[pid].label} support is planned (phase 2) and not built yet.",
            hint=_provider_list_hint(),
            exit_code=EXIT_USAGE,
        )


URL_VARS_HINT = "Set LMSTUDIO_URL / VLLM_URL (or pass --url) to use another server."


def candidate_endpoints(settings: Settings, opts: LaunchOptions, ui: TerminalUI) -> List[Endpoint]:
    _validate_provider(opts.provider)
    if opts.url:
        pids = [opts.provider] if opts.provider else detectable_provider_ids()
        eps = [cli_endpoint(pid, opts.url) for pid in pids]
        for configured in settings.endpoints:
            if configured.provider in pids and configured.url == eps[0].url:
                return [configured]
        # Unknown URL and no --provider: try every provider; resolve_target
        # keeps the one that recognises the server.
        return eps
    pids = [opts.provider] if opts.provider else implemented_provider_ids()
    eps = [e for e in settings.endpoints if e.provider in pids]
    if not eps:
        label = PROVIDERS[pids[0]].label if len(pids) == 1 else "inference"
        raise LauncherError(
            f"No {label} servers are configured.",
            hint="Set LMSTUDIO_URL=http://HOST:1234 or VLLM_URL=http://HOST:8000, pass "
                 "--url, or add an endpoint to config/config.json.",
        )
    return eps


_STATUS_STYLE = {RUNNING: "green", NOT_RUNNING: "red", TIMEOUT: "yellow",
                 AUTH_ERROR: "yellow"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def hidden_summary(hidden: List[ProbeResult], wanted: Optional[str] = None) -> str:
    """One line on the servers left out of the list, e.g. 'Not shown: 2 servers
    with no model loaded, 1 not reachable'."""
    down = sum(1 for p in hidden if not p.ok)
    empty = sum(1 for p in hidden if p.ok and not p.models)
    other = len(hidden) - down - empty  # running, models loaded, but not --model
    parts = []
    if empty:
        parts.append(f"{_plural(empty, 'server')} with no model loaded")
    if other:
        parts.append(f"{_plural(other, 'server')} without '{wanted}'")
    if down:
        parts.append(f"{down} not reachable" if parts
                     else f"{_plural(down, 'server')} not reachable")
    return "Not shown: " + ", ".join(parts) + " (local-ai-launcher doctor lists every server)"


def show_server_status(ui: TerminalUI, probes: List[ProbeResult], show_planned: bool,
                       hidden: Optional[List[ProbeResult]] = None,
                       wanted: Optional[str] = None) -> None:
    s = ui.style
    ui.line(s.bold("Inference servers:"))
    name_w = max(len(f"{PROVIDERS[p.endpoint.provider].label} · {p.endpoint.name}")
                 for p in probes)
    url_w = max(len(p.endpoint.url) for p in probes)
    for p in probes:
        label = f"{PROVIDERS[p.endpoint.provider].label} · {p.endpoint.name}".ljust(name_w)
        style = _STATUS_STYLE.get(p.status, "red")
        dot = "●" if p.ok else "○"
        colour = {"green": s.green, "red": s.red, "yellow": s.yellow}[style]
        tag = colour(f"{dot} [{p.status}]")
        extra = s.dim(f" {p.detail}") if p.detail else ""
        ui.line(f"  {label}  {s.dim(p.endpoint.url.ljust(url_w))}  {tag}{extra}")
    if hidden:
        ui.line(s.dim(f"  {hidden_summary(hidden, wanted)}"))
    if show_planned:
        planned = [PROVIDERS[p].label for p in KNOWN_PROVIDERS if not PROVIDERS[p].implemented]
        if planned:
            ui.line(s.dim(f"  {', '.join(planned)}: planned (phase 2)"))
    ui.line()


def _unreachable_error(probes: List[ProbeResult]) -> LauncherError:
    lines = []
    for p in probes:
        lines.append(f"{PROVIDERS[p.endpoint.provider].label} · {p.endpoint.name} "
                     f"({p.endpoint.url}): {p.status.lower()}, {p.detail}")
        if p.hint:
            lines.append(f"  → {p.hint}")
    lines.append(URL_VARS_HINT)
    return LauncherError("No inference server is reachable.", hint="\n".join(lines))


def _no_models_error(running: List[ProbeResult]) -> LauncherError:
    names = "\n".join(f"  {PROVIDERS[p.endpoint.provider].label} · {p.endpoint.name} "
                      f"({p.endpoint.url})" for p in running)
    return LauncherError(
        NO_MODELS_MESSAGE,
        hint=f"Running, but with no model in memory:\n{names}\n"
             f"The launcher never loads models itself.")


def find_model(models: List[ModelInfo], wanted: str) -> Optional[ModelInfo]:
    for m in models:
        if m.id == wanted:
            return m
    low = wanted.lower()
    for m in models:
        if m.id.lower() == low:
            return m
    by_key = [m for m in models if m.model_key and m.model_key.lower() == low]
    if len(by_key) == 1:
        return by_key[0]
    return None


def _model_not_loaded_error(wanted: str, probes: List[ProbeResult]) -> LauncherError:
    loaded_ids = sorted({m.id for p in probes for m in p.models})
    downloaded = any(wanted.lower() in (d.lower() for d in p.downloaded) for p in probes)
    if downloaded:
        msg = f"Model '{wanted}' is downloaded but not loaded."
        hint = ("Load it on its server (in LM Studio: `lms load " + wanted + "`) and retry. "
                "The launcher never loads or unloads models itself.")
    else:
        msg = f"Unsupported model identifier '{wanted}': it is not loaded on any reachable server."
        hint = ""
    if loaded_ids:
        hint += ("\n" if hint else "") + "Loaded right now: " + ", ".join(loaded_ids)
    else:
        hint += ("\n" if hint else "") + NO_MODELS_MESSAGE
    return LauncherError(msg, hint=hint)


def _server_item(p: ProbeResult) -> MenuItem:
    prov = PROVIDERS[p.endpoint.provider]
    return MenuItem(label=f"{prov.label} · {p.endpoint.name}", tag=f"[{p.status}]",
                    tag_style="green" if p.ok else "red",
                    details=[p.endpoint.url, p.detail])


def _model_item(m: ModelInfo) -> MenuItem:
    if m.swap_in:
        return MenuItem(label=m.title, tag="[SWAPS IN]", tag_style="yellow",
                        details=detail_lines(m))
    return MenuItem(label=m.title, details=detail_lines(m))


def resolve_target(settings: Settings, opts: LaunchOptions, ui: TerminalUI) -> Target:
    endpoints = candidate_endpoints(settings, opts, ui)
    for ep in endpoints:
        if is_public_ip_literal(url_host(ep.url)):
            print_warning(f"{ep.url} is a public internet address. Keep inference servers "
                          f"on your LAN or a VPN (see README, 'Secure LAN access').")

    ui.line(ui.style.dim("Checking servers…"))
    probes = probe_all(endpoints, settings.timeout_seconds)
    if len({p.endpoint.url for p in probes}) == 1 and len(probes) > 1:
        # --url without --provider: keep the provider that recognised it.
        recognised = [p for p in probes if p.ok]
        if recognised:
            probes = recognised[:1]
    show_planned = opts.provider is None and not opts.url

    # Only servers that can be used right now are shown and offered: running,
    # with a model loaded (with --model: with that model loaded), or a Basalt
    # server that swaps the model in when asked. A server that has the model
    # loaded wins over one that would have to swap it in.
    reachable = [p for p in probes if p.ok]
    if opts.model:
        usable = ([p for p in reachable if find_model(p.models, opts.model)]
                  or [p for p in reachable if find_model(p.swappable, opts.model)])
    else:
        usable = [p for p in reachable if p.choices]
    if not usable:
        show_server_status(ui, probes, show_planned)
        if not reachable:
            raise _unreachable_error(probes)
        if opts.model:
            raise _model_not_loaded_error(opts.model, reachable)
        raise _no_models_error(reachable)
    used = {id(p) for p in usable}
    show_server_status(ui, usable, show_planned,
                       hidden=[p for p in probes if id(p) not in used], wanted=opts.model)

    # ---- server -------------------------------------------------------
    if len(usable) == 1:
        chosen = usable[0]
        ui.line(ui.style.green("✔ ") + ui.style.bold("Server: ") +
                f"{PROVIDERS[chosen.endpoint.provider].label} · {chosen.endpoint.name}"
                + ui.style.dim(f"  ({chosen.endpoint.url})"))
    else:
        idx = ui.select("Select inference server:", [_server_item(p) for p in usable])
        chosen = usable[idx]
    ui.line()

    # ---- model --------------------------------------------------------
    choices = chosen.choices
    if opts.model:
        model = find_model(choices, opts.model)
        assert model is not None
        ui.line(ui.style.green("✔ ") + ui.style.bold("Model: ") + model.id)
    elif len(choices) == 1 or (len(chosen.models) == 1 and (opts.yes or not ui.interactive)):
        model = choices[0]
        note = "the only loaded model" if chosen.models else "the only model, not loaded yet"
        ui.line(ui.style.green("✔ ") + ui.style.bold("Model: ") + model.title +
                ui.style.dim(f"  ({note})"))
    else:
        prompt = "Select a model:" if chosen.swappable else "Select a loaded model:"
        idx = ui.select(prompt, [_model_item(m) for m in choices])
        model = choices[idx]
    ui.line()

    warnings = model_warnings(model, settings.min_context_tokens)
    if model.swap_in:
        warnings.insert(0, swap_warning(model, chosen))
    return Target(provider=PROVIDERS[chosen.endpoint.provider], endpoint=chosen.endpoint,
                  model=model, probe=chosen, warnings=warnings)


def swap_warning(model: ModelInfo, probe: ProbeResult) -> str:
    loaded = ", ".join(m.id for m in probe.models)
    text = (f"'{model.id}' is not loaded on {probe.endpoint.name}: the first request swaps it "
            f"in, which can take a minute")
    if loaded:
        text += (f", and unloads {loaded}. Another session still using {loaded} would swap "
                 f"it back on its next request, so run one model at a time on this server")
    return text + "."


def route_check_model(target: Target) -> Optional[str]:
    """A model the server has loaded already, for Provider.check_route."""
    return target.probe.models[0].id if target.probe.models else None


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def show_summary(ui: TerminalUI, agent: str, agent_version: str, target: Target,
                 protocol: str, command: str, env_lines: List[Tuple[str, str]],
                 extra_rows: Optional[List[Tuple[str, str]]] = None) -> None:
    s = ui.style
    m = target.model
    rows = [
        ("Agent", f"{agent} {agent_version}".strip()),
        ("Provider", f"{target.provider.label} · {target.endpoint.name}"),
        ("Server", target.endpoint.url),
        ("API", protocol),
        ("Model", m.id),
    ]
    if m.context_length:
        how = "once swapped in" if m.swap_in else "loaded"
        rows.append(("Context", f"{format_context(m.context_length)} tokens ({how})"))
    if m.device:
        rows.append(("Device", m.device))
    rows += extra_rows or []
    ui.line(s.bold("Ready to launch"))
    for k, v in rows:
        ui.line(f"  {s.dim(k.ljust(9))} {v}")
    if env_lines:
        ui.line(f"  {s.dim('Env'.ljust(9))} " + s.dim("(this process only)"))
        for k, v in env_lines:
            ui.line(s.dim(f"    {k}={v}"))
    ui.line(f"  {s.dim('Command'.ljust(9))} {command}")
    ui.line()
    for w in target.warnings:
        print_warning(w)
    if target.warnings:
        ui.line()


def confirm_launch(ui: TerminalUI, opts: LaunchOptions, target: Target) -> None:
    from .common import Cancelled

    if opts.yes:
        return
    default = not target.warnings
    if not ui.confirm("Launch now?", default=default):
        raise Cancelled()
