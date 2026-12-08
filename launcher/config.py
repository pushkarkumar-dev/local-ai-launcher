"""Configuration: config file + environment overrides -> a list of endpoints.

Lookup order for the config file:
  1. $LOCAL_AI_LAUNCHER_CONFIG
  2. <project>/config/config.json
  3. <project>/config/config.example.json
  4. built-in defaults (localhost only)

Environment overrides (each replaces that provider's endpoints; a
comma-separated list gives several servers):
  LMSTUDIO_URL, OLLAMA_URL, VLLM_URL
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import LauncherError, normalize_base_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWN_PROVIDERS = ("lmstudio", "ollama", "vllm", "openai")

ENV_URL_VARS = {
    "lmstudio": "LMSTUDIO_URL",
    "ollama": "OLLAMA_URL",
    "vllm": "VLLM_URL",
}

# Environment variable that holds a server API token, per provider. The
# token value is read at launch time only and never stored or printed.
DEFAULT_TOKEN_ENV = {
    "lmstudio": "LMSTUDIO_API_KEY",
    "ollama": "OLLAMA_API_KEY",
    "vllm": "VLLM_API_KEY",
    "openai": "OPENAI_COMPAT_API_KEY",
}

BUILTIN_ENDPOINTS = [
    {"provider": "lmstudio", "name": "Local LM Studio", "url": "http://localhost:1234"},
    {"provider": "ollama", "name": "Local Ollama", "url": "http://localhost:11434"},
    {"provider": "vllm", "name": "Local vLLM", "url": "http://localhost:8000"},
]


@dataclass
class Endpoint:
    provider: str
    name: str
    url: str
    api_key_env: str
    source: str = "config"  # config | env | cli | builtin
    # Context to assume when the server doesn't report one (Hibana doesn't
    # send max_model_len). Never overrides a value the server reports.
    context_tokens: Optional[int] = None
    # A file holding the token (used when api_key_env is unset). Only the
    # path is stored; the file is read at launch time and never printed.
    api_key_file: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.provider}@{self.url}"


@dataclass
class Settings:
    endpoints: List[Endpoint]
    timeout_seconds: float = 3.0
    min_context_tokens: int = 32768
    claude: Dict[str, Any] = field(default_factory=dict)
    codex: Dict[str, Any] = field(default_factory=dict)
    config_path: Optional[Path] = None
    # "mcp_tools": {"server": ["tool", "tool*"]}, for both launchers
    mcp_tools: Dict[str, List[str]] = field(default_factory=dict)

    def endpoints_for(self, provider: str) -> List[Endpoint]:
        return [e for e in self.endpoints if e.provider == provider]


def config_file_path() -> Optional[Path]:
    env = os.environ.get("LOCAL_AI_LAUNCHER_CONFIG")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise LauncherError(
                f"LOCAL_AI_LAUNCHER_CONFIG points to '{p}', which does not exist."
            )
        return p
    for name in ("config.json", "config.example.json"):
        p = PROJECT_ROOT / "config" / name
        if p.is_file():
            return p
    return None


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except ValueError as e:
        raise LauncherError(f"Config file {path} is not valid JSON: {e}")
    except OSError as e:
        raise LauncherError(f"Cannot read config file {path}: {e}")
    if not isinstance(data, dict):
        raise LauncherError(f"Config file {path} must contain a JSON object.")
    return data


def _endpoint_from_dict(d: Dict[str, Any], where: str, source: str) -> Endpoint:
    if not isinstance(d, dict):
        raise LauncherError(f"{where}: each endpoint must be an object.")
    provider = str(d.get("provider", "")).strip().lower()
    if provider not in KNOWN_PROVIDERS:
        raise LauncherError(
            f"{where}: unknown provider '{d.get('provider')}'.",
            hint="Known providers: " + ", ".join(KNOWN_PROVIDERS),
        )
    url = d.get("url")
    if not url:
        raise LauncherError(f"{where}: endpoint is missing 'url'.")
    try:
        norm = normalize_base_url(str(url))
    except LauncherError as e:
        raise LauncherError(f"{where}: {e.message}", hint=e.hint)
    token_env = str(d.get("api_key_env") or DEFAULT_TOKEN_ENV[provider])
    if not token_env.replace("_", "").isalnum():
        raise LauncherError(
            f"{where}: api_key_env must be an environment variable NAME, not a token."
        )
    name = str(d.get("name") or norm)
    ctx = d.get("context_tokens")
    if ctx is not None:
        if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx <= 0:
            raise LauncherError(f"{where}: context_tokens must be a positive integer.")
    key_file = d.get("api_key_file")
    if key_file is not None:
        key_file = str(key_file).strip()
        # A path, never the token itself pasted into the config.
        if not key_file or not (key_file.startswith(("/", "~/")) or "/" in key_file):
            raise LauncherError(
                f"{where}: api_key_file must be the PATH of a file holding the token "
                f"(e.g. ~/.config/nebius/tokenfactory.key), not the token.")
        key_file = os.path.expanduser(key_file)
    return Endpoint(provider=provider, name=name, url=norm, api_key_env=token_env,
                    source=source, context_tokens=ctx, api_key_file=key_file)


def _env_endpoints(provider: str) -> Optional[List[Endpoint]]:
    var = ENV_URL_VARS[provider]
    raw = os.environ.get(var, "").strip()
    if not raw:
        return None
    out: List[Endpoint] = []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    for i, part in enumerate(parts, 1):
        try:
            url = normalize_base_url(part)
        except LauncherError as e:
            raise LauncherError(f"{var}: {e.message}", hint=e.hint)
        name = var if len(parts) == 1 else f"{var} #{i}"
        out.append(Endpoint(provider=provider, name=name, url=url,
                            api_key_env=DEFAULT_TOKEN_ENV[provider], source="env"))
    return out


def load_settings() -> Settings:
    path = config_file_path()
    data: Dict[str, Any] = _read_json(path) if path else {}

    raw_endpoints = data.get("endpoints")
    source = "config"
    if raw_endpoints is None:
        raw_endpoints = BUILTIN_ENDPOINTS
        source = "builtin"
    if not isinstance(raw_endpoints, list):
        raise LauncherError(f"Config file {path}: 'endpoints' must be a list.")

    endpoints: List[Endpoint] = []
    for i, d in enumerate(raw_endpoints, 1):
        if isinstance(d, dict) and d.get("enabled") is False:
            continue
        endpoints.append(_endpoint_from_dict(d, f"{path or 'defaults'} endpoint #{i}", source))

    # Environment overrides replace that provider's endpoints.
    for provider in ENV_URL_VARS:
        env_eps = _env_endpoints(provider)
        if env_eps is not None:
            endpoints = [e for e in endpoints if e.provider != provider] + env_eps

    # Drop duplicates (same provider + URL), keeping the first.
    seen = set()
    unique: List[Endpoint] = []
    for e in endpoints:
        if e.key not in seen:
            seen.add(e.key)
            unique.append(e)

    timeout = data.get("timeout_seconds", 3)
    env_timeout = os.environ.get("LOCAL_AI_LAUNCHER_TIMEOUT")
    if env_timeout:
        timeout = env_timeout
    try:
        timeout_f = float(timeout)
        if timeout_f <= 0:
            raise ValueError
    except (TypeError, ValueError):
        raise LauncherError(f"timeout_seconds must be a positive number, got '{timeout}'.")

    try:
        min_ctx = int(data.get("min_context_tokens", 32768))
    except (TypeError, ValueError):
        raise LauncherError("min_context_tokens must be an integer.")

    claude = data.get("claude") or {}
    codex = data.get("codex") or {}
    if not isinstance(claude, dict) or not isinstance(codex, dict):
        raise LauncherError("'claude' and 'codex' sections must be JSON objects.")

    from .tool_filter import config_filters
    return Settings(endpoints=unique, timeout_seconds=timeout_f, min_context_tokens=min_ctx,
                    claude=claude, codex=codex, config_path=path,
                    mcp_tools=config_filters(data.get("mcp_tools")))


def cli_endpoint(provider: str, url: str) -> Endpoint:
    """An endpoint given with --url on the command line."""
    norm = normalize_base_url(url)
    return Endpoint(provider=provider, name="--url", url=norm,
                    api_key_env=DEFAULT_TOKEN_ENV[provider], source="cli")
