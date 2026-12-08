"""Inference providers.

Each provider knows how to check a server, list the models that are loaded
right now, and which base URLs the Claude (Anthropic Messages) and Codex
(OpenAI Responses) integrations use.

LM Studio, vLLM and OpenAI-compatible cloud APIs (codex-local only) are
implemented. Ollama is registered as a planned provider: doctor can see
whether it answers, but the launchers refuse it until its class is written
and tested.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .common import HttpError, http_json, http_request, is_loopback_host, url_host, which
from .config import Endpoint
from .models import ModelInfo

# Probe statuses
RUNNING = "RUNNING"
NOT_RUNNING = "NOT RUNNING"
TIMEOUT = "TIMEOUT"
AUTH_ERROR = "AUTH ERROR"
UNSUPPORTED = "UNSUPPORTED"
ERROR = "ERROR"
PLANNED = "PLANNED"


@dataclass
class ProbeResult:
    endpoint: Endpoint
    status: str
    detail: str = ""
    hint: str = ""
    models: List[ModelInfo] = field(default_factory=list)  # loaded models only
    downloaded: List[str] = field(default_factory=list)    # on disk, not loaded
    # Not loaded, but the server swaps it in when a request names it (Basalt)
    swappable: List[ModelInfo] = field(default_factory=list)

    @property
    def choices(self) -> List[ModelInfo]:
        """Models a session can use: the loaded ones, then the swappable ones."""
        return self.models + self.swappable

    @property
    def ok(self) -> bool:
        return self.status == RUNNING


@dataclass
class EndpointCheck:
    name: str
    ok: Optional[bool]  # None = could not tell
    detail: str


def _asks_for_model(text: str) -> bool:
    """A JSON error that says the model is missing (Basalt answers so before
    it looks at the path)."""
    try:
        err = json.loads(text).get("error")
    except (ValueError, AttributeError):
        return False
    if not isinstance(err, dict):
        return False
    msg = str(err.get("message", "")).lower()
    return err.get("param") == "model" or ("model" in msg and "required" in msg)


class Provider:
    MODEL_REQUIRED = "the server wants a model named before it checks the path"
    id = ""
    label = ""
    implemented = False
    placeholder_token = ""
    start_hint = ""
    upgrade_hint = ""  # shown when a required API route is missing
    serves_messages = True   # offers the Anthropic Messages API (claude-local)
    detectable = True        # tried when --url is given without --provider
    codex_overrides: Tuple[str, ...] = ()  # extra `codex -c` settings for this provider

    # --- auth -------------------------------------------------------------
    def token(self, endpoint: Endpoint) -> Optional[str]:
        """$api_key_env, else the contents of api_key_file. Never printed."""
        value = os.environ.get(endpoint.api_key_env, "")
        if value:
            return value
        if endpoint.api_key_file:
            try:
                with open(endpoint.api_key_file, "r", encoding="utf-8") as f:
                    return f.read().strip() or None
            except OSError:
                return None
        return None

    def token_source(self, endpoint: Endpoint) -> Optional[str]:
        """Where the token comes from, for display: '$VAR' or 'file PATH'."""
        if os.environ.get(endpoint.api_key_env):
            return f"${endpoint.api_key_env}"
        if endpoint.api_key_file and self.token(endpoint):
            return f"file {endpoint.api_key_file}"
        return None

    def auth_headers(self, endpoint: Endpoint) -> Dict[str, str]:
        tok = self.token(endpoint)
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    # --- URLs -------------------------------------------------------------
    def anthropic_base_url(self, endpoint: Endpoint) -> str:
        return endpoint.url

    def openai_base_url(self, endpoint: Endpoint) -> str:
        return endpoint.url + "/v1"

    # --- discovery --------------------------------------------------------
    def probe(self, endpoint: Endpoint, timeout: float) -> ProbeResult:
        raise NotImplementedError

    def _network_failure(self, endpoint: Endpoint, err: HttpError) -> ProbeResult:
        if err.kind == "refused":
            return ProbeResult(endpoint, NOT_RUNNING, err.detail, hint=self.start_hint)
        if err.kind == "timeout":
            return ProbeResult(
                endpoint, TIMEOUT, err.detail,
                hint="The host did not answer in time. Check that it is on, that the "
                     "server listens on the LAN (not only 127.0.0.1) and that its "
                     "firewall allows this Mac.")
        if err.kind == "dns":
            return ProbeResult(endpoint, ERROR, err.detail,
                               hint="Check the host name, or use the IP address.")
        if err.kind == "unreachable":
            return ProbeResult(endpoint, ERROR, err.detail,
                               hint="Check the network route to that host.")
        return ProbeResult(endpoint, ERROR, err.detail)

    def _http_failure(self, endpoint: Endpoint, err: HttpError, path: str) -> ProbeResult:
        if err.status in (401, 403):
            source = self.token_source(endpoint)
            if source:
                hint = (f"The token from {source} was rejected. Check it "
                        f"against the server's API token settings.")
            elif endpoint.api_key_file:
                hint = (f"The server requires an API token, and {endpoint.api_key_file} "
                        f"is missing, empty or unreadable.")
            else:
                hint = (f"The server requires an API token. Export it as "
                        f"${endpoint.api_key_env}, or set \"api_key_file\" on the endpoint "
                        f"(never put the token itself in the config file).")
            return ProbeResult(endpoint, AUTH_ERROR, f"HTTP {err.status} on {path}", hint=hint)
        if err.status == 404:
            return ProbeResult(
                endpoint, UNSUPPORTED, f"{path} not found (HTTP 404)",
                hint=f"This does not look like a {self.label} server, or its version "
                     f"is too old.")
        return ProbeResult(endpoint, ERROR, f"HTTP {err.status} on {path}")

    # --- compatibility ----------------------------------------------------
    def check_route(self, endpoint: Endpoint, path: str, timeout: float,
                    loaded_model: Optional[str] = None) -> EndpointCheck:
        """Check that a POST route exists without generating anything: an
        empty body gets a validation error (400) from a route that exists.
        No model is named, so nothing can be loaded. (loaded_model: see
        VLLMProvider.check_route.)"""
        return self._route_status(endpoint, path, {}, timeout)

    def _route_status(self, endpoint: Endpoint, path: str, body: dict,
                      timeout: float) -> EndpointCheck:
        url = endpoint.url + path
        try:
            status, text = http_request("POST", url, body=body, headers=self.auth_headers(endpoint),
                                        timeout=timeout)
        except HttpError as e:
            return EndpointCheck(path, None, e.detail)
        if status in (401, 403):
            return EndpointCheck(path, None, f"HTTP {status} (authentication)")
        if status == 404 and _asks_for_model(text):
            return EndpointCheck(path, False, Provider.MODEL_REQUIRED)
        if status == 404 or "Unexpected endpoint" in text:
            return EndpointCheck(path, False, "not supported by this server")
        if status in (400, 422) or 200 <= status < 300:
            return EndpointCheck(path, True, "available")
        return EndpointCheck(path, None, f"HTTP {status}")


class LMStudioProvider(Provider):
    id = "lmstudio"
    label = "LM Studio"
    implemented = True
    placeholder_token = "lmstudio"
    start_hint = ("Start the LM Studio server (Developer tab, or `lms server start`). "
                  "For a remote machine, enable 'Serve on Local Network' there.")
    upgrade_hint = "Update LM Studio to the latest version."

    MODELS_PATH = "/api/v1/models"

    def probe(self, endpoint: Endpoint, timeout: float) -> ProbeResult:
        with ThreadPoolExecutor(max_workers=2) as pool:
            devices_future = None
            if is_loopback_host(url_host(endpoint.url)):
                devices_future = pool.submit(lm_link_devices)
            try:
                _, data = http_json("GET", endpoint.url + self.MODELS_PATH,
                                    headers=self.auth_headers(endpoint), timeout=timeout)
            except HttpError as e:
                if e.kind == "http":
                    return self._http_failure(endpoint, e, self.MODELS_PATH)
                if e.kind == "invalid_json":
                    return ProbeResult(endpoint, UNSUPPORTED,
                                       f"{self.MODELS_PATH} did not return JSON",
                                       hint=f"Is this really an LM Studio server?")
                return self._network_failure(endpoint, e)
            devices = devices_future.result() if devices_future else {}

        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return ProbeResult(endpoint, UNSUPPORTED,
                               f"unexpected response from {self.MODELS_PATH}",
                               hint="LM Studio 0.4 or newer is required.")
        models, downloaded = parse_lmstudio_models(data, devices)
        detail = f"{len(models)} model{'s' if len(models) != 1 else ''} loaded"
        where = sorted({m.device.replace(" (via LM Link)", "") for m in models if m.device})
        if where:
            detail += " · on " + ", ".join(where)
        return ProbeResult(endpoint, RUNNING, detail, models=models, downloaded=downloaded)


def parse_lmstudio_models(data: dict, devices: Optional[Dict[str, str]] = None
                          ) -> Tuple[List[ModelInfo], List[str]]:
    """Turn GET /api/v1/models into (loaded LLM instances, downloaded LLM keys)."""
    devices = devices or {}
    loaded: List[ModelInfo] = []
    downloaded: List[str] = []
    for m in data.get("models", []):
        if not isinstance(m, dict) or m.get("type") != "llm":
            continue
        key = m.get("key")
        instances = m.get("loaded_instances") or []
        if not instances:
            if key:
                downloaded.append(key)
            continue
        quant = m.get("quantization") or {}
        caps = m.get("capabilities") or {}
        for inst in instances:
            if not isinstance(inst, dict) or not inst.get("id"):
                continue
            cfg = inst.get("config") or {}
            reasoning = None
            if "reasoning" in caps:
                reasoning = bool(caps.get("reasoning"))
            loaded.append(ModelInfo(
                id=inst["id"],
                provider="lmstudio",
                display_name=m.get("display_name"),
                model_key=key,
                params=m.get("params_string"),
                quantization=quant.get("name") if isinstance(quant, dict) else None,
                context_length=_int_or_none(cfg.get("context_length")),
                max_context_length=_int_or_none(m.get("max_context_length")),
                size_bytes=_int_or_none(m.get("size_bytes")),
                format=m.get("format"),
                architecture=m.get("architecture"),
                tool_use=caps.get("trained_for_tool_use") if "trained_for_tool_use" in caps else None,
                vision=caps.get("vision") if "vision" in caps else None,
                reasoning=reasoning,
                device=devices.get(inst["id"]),
            ))
    return loaded, downloaded


def _int_or_none(v) -> Optional[int]:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


LMS_DIRS = ("~/.lmstudio/bin",)


def _run_json(argv: List[str], timeout: float = 5.0):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    try:
        return json.loads(out.stdout)
    except ValueError:
        return None


def lm_link_devices() -> Dict[str, str]:
    """Map loaded model identifier -> device label, using the read-only
    `lms ps --json` and `lms link status --json`. Empty when unavailable."""
    if os.environ.get("LOCAL_AI_LAUNCHER_NO_LMS") == "1":
        return {}
    lms = which("lms", LMS_DIRS)
    if not lms:
        return {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        ps_f = pool.submit(_run_json, [lms, "ps", "--json"])
        link_f = pool.submit(_run_json, [lms, "link", "status", "--json"])
        ps, link = ps_f.result(), link_f.result()
    if not isinstance(ps, list):
        return {}
    names: Dict[str, str] = {}
    local_id = None
    if isinstance(link, dict):
        local_id = link.get("deviceIdentifier")
        for peer in link.get("peers") or []:
            if isinstance(peer, dict) and peer.get("deviceIdentifier"):
                names[peer["deviceIdentifier"]] = peer.get("deviceName") or peer["deviceIdentifier"]
    out: Dict[str, str] = {}
    for entry in ps:
        if not isinstance(entry, dict) or not entry.get("identifier"):
            continue
        dev = entry.get("deviceIdentifier")
        if not dev or dev == local_id:
            out[entry["identifier"]] = "this Mac"
        else:
            out[entry["identifier"]] = f"{names.get(dev, dev)} (via LM Link)"
    return out


class VLLMProvider(Provider):
    """vLLM's OpenAI-compatible server (`vllm serve`). It serves one model (or a
    base model plus LoRA adapters) for its whole lifetime, so every model in
    GET /v1/models is loaded, and max_model_len is the context it runs with.
    The same server offers /v1/messages (Claude Code) and /v1/responses (Codex).

    Hibana (owned_by "hibana") is accepted too: it also serves exactly one
    loaded model and offers /v1/messages, but not /v1/responses, and it
    doesn't report max_model_len (set context_tokens on the endpoint).

    Basalt (owned_by "basalt") is accepted too: it offers /v1/messages and
    /v1/responses, reports its context as meta.n_ctx, and can unload or put a
    model to sleep, so only entries with status "loaded" that are not asleep
    are offered. A request to any other entry could load it."""

    id = "vllm"
    label = "vLLM"
    implemented = True
    placeholder_token = "vllm"
    start_hint = ("Start vLLM on that machine (`vllm serve <model> --host 0.0.0.0 "
                  "--port <port>`) and check the port in the URL.")
    upgrade_hint = ("Update vLLM to a recent release (tested with 0.30.0). A Hibana server "
                    "has no /v1/responses: use claude-local with it.")
    SERVER_NAMES = {"hibana": "Hibana", "basalt": "Basalt"}

    MODELS_PATH = "/v1/models"
    ACCEPTED_OWNERS = {"vllm", "hibana", "basalt"}

    # Fields of the wrong type: a route that exists refuses this with 400
    # before generating. (Basalt generates a reply to a body that only names a
    # model, even without messages: tested 2026-12-04.)
    INVALID_BODY = {"messages": "-", "input": 0, "max_tokens": 1}

    def check_route(self, endpoint: Endpoint, path: str, timeout: float,
                    loaded_model: Optional[str] = None) -> EndpointCheck:
        """As Provider.check_route. Basalt (main f374a95d, 2026-12-04) checks
        the model before the route: an empty body gets 404 "model: required"
        on every path. Then the check is repeated naming a model that is
        loaded already (so nothing loads or swaps), with INVALID_BODY."""
        c = self._route_status(endpoint, path, {}, timeout)
        if c.ok is False and loaded_model and c.detail == self.MODEL_REQUIRED:
            body = dict(self.INVALID_BODY, model=loaded_model)
            c = self._route_status(endpoint, path, body, timeout)
        return c

    def probe(self, endpoint: Endpoint, timeout: float) -> ProbeResult:
        headers = self.auth_headers(endpoint)
        with ThreadPoolExecutor(max_workers=1) as pool:
            version_future = pool.submit(_vllm_version, endpoint.url, timeout)
            try:
                _, data = http_json("GET", endpoint.url + self.MODELS_PATH,
                                    headers=headers, timeout=timeout)
            except HttpError as e:
                if e.kind == "http":
                    return self._http_failure(endpoint, e, self.MODELS_PATH)
                if e.kind == "invalid_json":
                    return ProbeResult(endpoint, UNSUPPORTED,
                                       f"{self.MODELS_PATH} did not return JSON",
                                       hint="Is this really a vLLM server?")
                return self._network_failure(endpoint, e)
            version = version_future.result()

        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            return ProbeResult(endpoint, UNSUPPORTED,
                               f"unexpected response from {self.MODELS_PATH}",
                               hint="Is this really a vLLM server?")
        # Other servers answer /v1/models too. LM Studio lists models there that
        # are only downloaded, and asking for one would load it, so only
        # entries vLLM itself owns are accepted.
        owners = {m.get("owned_by") for m in data["data"] if isinstance(m, dict)}
        if owners - self.ACCEPTED_OWNERS:
            other = ", ".join(sorted(str(o) for o in owners - self.ACCEPTED_OWNERS))
            return ProbeResult(endpoint, UNSUPPORTED,
                               f"{self.MODELS_PATH} is not from vLLM, Hibana or Basalt "
                               f"(owned_by: {other})",
                               hint="Use --provider lmstudio, or check the URL.")
        models, swappable, not_loaded = parse_vllm_models(data)
        for m in models + swappable:
            if m.context_length is None and endpoint.context_tokens:
                m.context_length = endpoint.context_tokens
        detail = f"{len(models)} model{'s' if len(models) != 1 else ''} loaded"
        if swappable:
            detail += f", {len(swappable)} to swap in"
        if not_loaded:
            detail += f", {len(not_loaded)} not loaded"
        if version:
            detail += f" · vLLM {version}"
        else:
            names = [self.SERVER_NAMES[o] for o in sorted(owners) if o in self.SERVER_NAMES]
            if names:
                detail += " · " + ", ".join(names)
        return ProbeResult(endpoint, RUNNING, detail, models=models, downloaded=not_loaded,
                           swappable=swappable)


def _vllm_version(url: str, timeout: float) -> Optional[str]:
    """GET /version, which vLLM serves without authentication. None if absent."""
    try:
        _, data = http_json("GET", url + "/version", timeout=timeout)
    except HttpError:
        return None
    v = data.get("version") if isinstance(data, dict) else None
    return str(v) if v else None


def _hf_repo(path: Optional[str]) -> Optional[str]:
    """'…/models--nvidia--Some-Model/snapshots/…' -> 'nvidia/Some-Model'; a
    path outside the Hugging Face cache is returned unchanged."""
    if not path:
        return None
    m = re.search(r"models--([^/]+?)--([^/]+)", path)
    return f"{m.group(1)}/{m.group(2)}" if m else path


# A Basalt server holds one model at a time and swaps in the one a request
# names (Basalt main f374a95d, 2026-12-04: "a request's model field swaps it
# in", Qwen4 35B A3B ~25 s, Inkling 2 Mini ~55 s).
SWAP_STATES = ("unloaded", "loading", "loaded")


def _vllm_entry_state(m: dict) -> str:
    """'loaded', 'swap' (Basalt swaps it in on request) or 'no'. vLLM lists
    only loaded models and has no status field. Basalt adds status.value and
    asleep: anything but "loaded" and awake is not loaded."""
    status = m.get("status")
    value = status.get("value") if isinstance(status, dict) else status
    if value in (None, "loaded") and m.get("asleep") is not True:
        return "loaded"
    if m.get("owned_by") == "basalt" and value in SWAP_STATES:
        return "swap"
    return "no"


def parse_vllm_models(data: dict) -> Tuple[List[ModelInfo], List[ModelInfo], List[str]]:
    """Turn GET /v1/models into (loaded models, models Basalt swaps in when
    asked, ids listed but not usable). Only what the server reports is filled
    in: the served name, the context (max_model_len, or Basalt's meta.n_ctx;
    0 while loading counts as unknown), the weights it was started from (plus
    the base model for a LoRA adapter) and image input."""
    out: List[ModelInfo] = []
    swap: List[ModelInfo] = []
    not_loaded: List[str] = []
    for m in data.get("data", []):
        if not isinstance(m, dict) or not m.get("id"):
            continue
        state = _vllm_entry_state(m)
        if state == "no":
            not_loaded.append(str(m["id"]))
            continue
        extra: Dict[str, str] = {}
        if m.get("parent"):
            extra["LoRA adapter on"] = str(m["parent"])
        weights = _hf_repo(m.get("root"))
        if weights and weights != m["id"]:
            extra["Weights"] = weights
        meta = m.get("meta") if isinstance(m.get("meta"), dict) else {}
        arch = m.get("architecture") if isinstance(m.get("architecture"), dict) else {}
        modalities = arch.get("input_modalities")
        if state == "swap":
            extra["Not loaded"] = "the server swaps it in on the first request (up to a minute)"
        (out if state == "loaded" else swap).append(ModelInfo(
            id=m["id"],
            provider="vllm",
            context_length=(_int_or_none(m.get("max_model_len"))
                            or _int_or_none(meta.get("n_ctx")) or None),
            vision=("image" in modalities) if isinstance(modalities, list) else None,
            swap_in=state == "swap",
            engine=str(m["owned_by"]) if m.get("owned_by") else None,
            extra=extra,
        ))
    return out, swap, not_loaded


class PlannedProvider(Provider):
    """A provider that is designed for but not implemented yet (phase 2).
    probe() only reports whether something answers at its usual path."""

    implemented = False

    def __init__(self, pid: str, label: str, check_path: str):
        self.id = pid
        self.label = label
        self.check_path = check_path

    def probe(self, endpoint: Endpoint, timeout: float) -> ProbeResult:
        try:
            status, _ = http_request("GET", endpoint.url + self.check_path,
                                     headers=self.auth_headers(endpoint), timeout=timeout)
        except HttpError as e:
            return ProbeResult(endpoint, PLANNED, f"not reachable ({e.detail})")
        return ProbeResult(endpoint, PLANNED,
                           f"answers on {self.check_path} (HTTP {status}); "
                           f"launcher support is planned for phase 2")


class OpenAICompatProvider(Provider):
    """A cloud service with OpenAI's APIs and a token, e.g. Nebius Token
    Factory (https://api.tokenfactory.nebius.com, tested 2026-12-08). It
    serves every model it lists, all the time, so nothing is ever loaded.
    Codex talks to its /v1/responses. It has no Anthropic Messages API
    (Nebius answers /v1/messages with 404), so claude-local doesn't offer it.

    GET /v1/models?verbose=true lists each model's context_length,
    architecture.modality ("text+image->text"), pricing (dollars per token)
    and supported_features. A model that reports features without "tools"
    can't run an agent and is left out; so is one that doesn't write text.
    Not tried when --url comes without --provider: LM Studio and vLLM
    answer /v1/models too."""

    id = "openai"
    label = "OpenAI-compatible API"
    implemented = True
    placeholder_token = "none"
    serves_messages = False
    detectable = False
    # Codex's web_search tool runs only on OpenAI's servers, and Nebius
    # rejects a request that carries it alongside many other tools ("Unsupported
    # tool type in client tool search", GLM-5.3-Flash, 2026-12-08).
    codex_overrides = ('web_search="disabled"',)
    start_hint = "Check the URL and this Mac's internet connection."
    upgrade_hint = ("This service speaks only OpenAI's APIs: use it with codex-local "
                    "(claude-local needs the Anthropic Messages API).")

    MODELS_PATH = "/v1/models"

    def probe(self, endpoint: Endpoint, timeout: float) -> ProbeResult:
        try:
            _, data = http_json("GET", endpoint.url + self.MODELS_PATH + "?verbose=true",
                                headers=self.auth_headers(endpoint), timeout=timeout)
        except HttpError as e:
            if e.kind == "http":
                return self._http_failure(endpoint, e, self.MODELS_PATH)
            if e.kind == "invalid_json":
                return ProbeResult(endpoint, UNSUPPORTED, f"{self.MODELS_PATH} did not return JSON",
                                   hint="Is this really an OpenAI-compatible API?")
            return self._network_failure(endpoint, e)
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            return ProbeResult(endpoint, UNSUPPORTED, f"unexpected response from {self.MODELS_PATH}",
                               hint="Is this really an OpenAI-compatible API?")
        models, skipped = parse_openai_models(data, endpoint.context_tokens)
        detail = f"{len(models)} model{'s' if len(models) != 1 else ''} with tool calls"
        if skipped:
            detail += f", {len(skipped)} without"
        return ProbeResult(endpoint, RUNNING, detail, models=models, downloaded=skipped)


def _per_million(value) -> Optional[str]:
    try:
        v = float(value) * 1_000_000
    except (TypeError, ValueError):
        return None
    return f"${v:.2f}".rstrip("0").rstrip(".") if v else "$0"


def parse_openai_models(data: dict, default_ctx: Optional[int] = None
                        ) -> Tuple[List[ModelInfo], List[str]]:
    """(models an agent can use, ids left out) from GET /v1/models?verbose=true."""
    out: List[ModelInfo] = []
    skipped: List[str] = []
    for m in data.get("data", []):
        if not isinstance(m, dict) or not m.get("id"):
            continue
        mid = str(m["id"])
        feats = m.get("supported_features")
        arch = m.get("architecture") if isinstance(m.get("architecture"), dict) else {}
        modality = str(arch.get("modality") or "")
        inputs, _, outputs = modality.partition("->")
        if isinstance(feats, list) and "tools" not in feats:
            skipped.append(mid)
            continue
        if outputs and "text" not in outputs:
            skipped.append(mid)
            continue
        extra: Dict[str, str] = {}
        pricing = m.get("pricing") if isinstance(m.get("pricing"), dict) else {}
        p_in, p_out = _per_million(pricing.get("prompt")), _per_million(pricing.get("completion"))
        if p_in and p_out:
            extra["Price"] = f"{p_in} in / {p_out} out per 1M tokens"
        ctx = (_int_or_none(m.get("context_length")) or _int_or_none(m.get("max_model_len"))
               or default_ctx)
        out.append(ModelInfo(
            id=mid, provider="openai",
            display_name=str(m["name"]) if m.get("name") and m["name"] != mid else None,
            context_length=ctx,
            vision=("image" in inputs) if inputs else None,
            tool_use=True if isinstance(feats, list) else None,
            reasoning=("reasoning" in feats) if isinstance(feats, list) else None,
            extra=extra,
        ))
    return out, skipped


PROVIDERS: Dict[str, Provider] = {
    "lmstudio": LMStudioProvider(),
    "ollama": PlannedProvider("ollama", "Ollama", "/api/version"),
    "vllm": VLLMProvider(),
    "openai": OpenAICompatProvider(),
}


def implemented_provider_ids() -> List[str]:
    return [pid for pid, p in PROVIDERS.items() if p.implemented]


def detectable_provider_ids() -> List[str]:
    """Providers tried on a --url given without --provider."""
    return [pid for pid, p in PROVIDERS.items() if p.implemented and p.detectable]


def get_provider(pid: str) -> Provider:
    return PROVIDERS[pid]


def probe_all(endpoints: List[Endpoint], timeout: float) -> List[ProbeResult]:
    """Probe endpoints in parallel, keeping their order."""
    if not endpoints:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(endpoints))) as pool:
        futures = [pool.submit(PROVIDERS[e.provider].probe, e, timeout) for e in endpoints]
        return [f.result() for f in futures]
