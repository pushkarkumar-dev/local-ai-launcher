"""Test doubles: fake LM Studio and vLLM servers and fake `claude` / `codex` binaries."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

LOADED_MODELS_PAYLOAD = {
    "models": [
        {
            "type": "llm", "publisher": "qwen", "key": "qwen/qwen3-coder-30b",
            "display_name": "Qwen3 Coder 30B", "architecture": "qwen3moe",
            "quantization": {"name": "Q4_K_M", "bits_per_weight": 4},
            "size_bytes": 18_600_000_000, "params_string": "30B-A3B",
            "loaded_instances": [
                {"id": "qwen/qwen3-coder-30b", "config": {"context_length": 131072}},
            ],
            "max_context_length": 262144, "format": "gguf",
            "capabilities": {"vision": False, "trained_for_tool_use": True},
        },
        {
            "type": "llm", "publisher": "openai", "key": "openai/gpt-oss-20b",
            "display_name": "GPT-OSS 20B", "architecture": "gpt_oss",
            "quantization": {"name": "MXFP4", "bits_per_weight": 4},
            "size_bytes": 12_100_000_000, "params_string": "20B",
            "loaded_instances": [
                {"id": "openai/gpt-oss-20b", "config": {"context_length": 65536}},
                {"id": "openai/gpt-oss-20b:2", "config": {"context_length": 16384}},
            ],
            "max_context_length": 131072, "format": "gguf",
            "capabilities": {"vision": False, "trained_for_tool_use": True,
                             "reasoning": {"allowed_options": ["low", "medium", "high"]}},
        },
        {
            "type": "llm", "publisher": "google", "key": "google/gemma-4-31b",
            "display_name": "Gemma 4 31B", "loaded_instances": [],
            "max_context_length": 262144, "format": "gguf", "capabilities": {},
        },
        {
            "type": "embedding", "publisher": "nomic-ai",
            "key": "text-embedding-nomic-embed-text-v1.5",
            "loaded_instances": [{"id": "text-embedding-nomic-embed-text-v1.5", "config": {}}],
        },
    ]
}

EMPTY_PAYLOAD = {
    "models": [
        {"type": "llm", "key": "google/gemma-4-31b", "display_name": "Gemma 4 31B",
         "loaded_instances": []},
    ]
}

ONE_MODEL_PAYLOAD = {"models": [LOADED_MODELS_PAYLOAD["models"][0]]}


class FakeLMStudio:
    """scenario: normal | empty | one | auth | notlmstudio | slow | no_messages | no_responses

    Records every request as (method, path, body) so tests can prove that no
    generation or model-load request is ever made during launch."""

    def __init__(self, scenario: str = "normal", token: Optional[str] = None):
        self.scenario = scenario
        self.token = token
        self.requests: List[tuple] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _send(self, status: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _auth_ok(self) -> bool:
                if outer.scenario == "auth":
                    return False
                if outer.token:
                    return self.headers.get("Authorization") == f"Bearer {outer.token}"
                return True

            def do_GET(self):
                outer.requests.append(("GET", self.path, None, self.headers.get("Authorization")))
                if outer.scenario == "slow":
                    time.sleep(2)
                if not self._auth_ok():
                    return self._send(401, {"error": "unauthorized"})
                if outer.scenario == "notlmstudio":
                    return self._send(404, {"error": "not found"})
                if self.path == "/api/v1/models":
                    payload = {"empty": EMPTY_PAYLOAD, "one": ONE_MODEL_PAYLOAD}.get(
                        outer.scenario, LOADED_MODELS_PAYLOAD)
                    return self._send(200, payload)
                if self.path == "/v1/models":
                    return self._send(200, {"data": [{"id": "x"}]})
                return self._send(404, {"error": f"Unexpected endpoint or method. (GET {self.path})"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n).decode() if n else ""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw
                outer.requests.append(("POST", self.path, body, self.headers.get("Authorization")))
                if not self._auth_ok():
                    return self._send(401, {"error": "unauthorized"})
                missing = {"no_messages": "/v1/messages", "no_responses": "/v1/responses"}
                if self.path in ("/v1/messages", "/v1/responses") and \
                        missing.get(outer.scenario) != self.path:
                    if not body:
                        return self._send(400, {"error": {"type": "invalid_request_error"}})
                    if isinstance(body, dict) and body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(b"event: one\ndata: {}\n\n")
                        self.wfile.flush()
                        time.sleep(0.8)
                        self.wfile.write(b"event: two\ndata: {}\n\n")
                        self.wfile.flush()
                        return None
                    return self._send(200, {"ok": True})
                # LM Studio's real behaviour for unknown POST routes:
                return self._send(200, {"error": f"Unexpected endpoint or method. (POST {self.path})"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def generation_or_load_requests(self) -> List[tuple]:
        """Requests that could generate text or load a model."""
        out = []
        for method, path, body, _ in self.requests:
            if method == "POST" and body:  # any POST with a non-empty body
                out.append((method, path, body))
            if "load" in path or "unload" in path:
                out.append((method, path, body))
        return out


VLLM_MODEL = "qwen3.8-flash-next"

VLLM_MODELS_PAYLOAD = {
    "object": "list",
    "data": [
        {"id": VLLM_MODEL, "object": "model", "owned_by": "vllm",
         "root": "/hf/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4/snapshots/fc694b5",
         "parent": None, "max_model_len": 262144},
        {"id": "sql-lora", "object": "model", "owned_by": "vllm",
         "root": "/adapters/sql-lora", "parent": VLLM_MODEL, "max_model_len": 262144},
    ],
}


BASALT_MODEL = "Inkling 2 Mini"


def _basalt_entry(mid: str, status: str, asleep: bool = False) -> dict:
    return {"id": mid, "object": "model", "created": 1796242030, "owned_by": "basalt",
            "status": {"value": status}, "asleep": asleep, "meta": {"n_ctx": 262144},
            "architecture": {"input_modalities": ["text", "image"],
                             "output_modalities": ["text"]}}


# Shaped after GET /v1/models of a live Basalt server (0.6.2 on 2026-12-02,
# main f374a95d on 2026-12-04), plus an unloaded and a sleeping entry (Basalt
# swaps either in on request) and a failed one (never offered).
BASALT_MODELS_PAYLOAD = {
    "object": "list",
    "data": [_basalt_entry(BASALT_MODEL, "loaded"),
             _basalt_entry("Other Model", "unloaded"),
             _basalt_entry("Sleepy Model", "loaded", asleep=True),
             _basalt_entry("Broken Model", "failed")],
}


def is_route_check(body) -> bool:
    """The launcher's deliberately invalid route-check body (never generates)."""
    return (isinstance(body, dict) and isinstance(body.get("messages"), str)
            and isinstance(body.get("input"), int))


class FakeVLLM:
    """A fake `vllm serve`, shaped after vLLM 0.30.0: GET /v1/models with
    owned_by "vllm" and max_model_len, GET /version (no auth), 400 for an empty
    POST to an existing route, 404 for unknown routes, 401 on a bad token.

    scenario: normal | one | small_ctx | hibana (owned_by "hibana", no
    max_model_len, no /version, no /v1/responses: like a Hibana server) |
    basalt (owned_by "basalt", context in meta.n_ctx, status and asleep
    fields, image input, no /version; one model loaded, one unloaded, one
    asleep, one failed; like Basalt main f374a95d it checks the model before
    the path: a POST without one gets 404 "model is required" on every path,
    and a known route generates for any body that only names a model)"""

    def __init__(self, scenario: str = "normal", token: Optional[str] = None):
        self.scenario = scenario
        self.token = token
        self.requests: List[tuple] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _auth_ok(self) -> bool:
                if not outer.token or not self.path.startswith("/v1"):
                    return True
                return self.headers.get("Authorization") == f"Bearer {outer.token}"

            def do_GET(self):
                outer.requests.append(("GET", self.path, None, self.headers.get("Authorization")))
                if not self._auth_ok():
                    return self._send(401, {"error": "Unauthorized"})
                if self.path == "/version" and outer.scenario not in ("hibana", "basalt"):
                    return self._send(200, {"version": "0.30.0"})
                if self.path.split("?")[0] == "/v1/models":
                    payload = json.loads(json.dumps(VLLM_MODELS_PAYLOAD))
                    if outer.scenario in ("one", "small_ctx"):
                        payload["data"] = payload["data"][:1]
                    if outer.scenario == "small_ctx":
                        payload["data"][0]["max_model_len"] = 8192
                    if outer.scenario == "hibana":
                        payload["data"] = [{"id": VLLM_MODEL, "object": "model",
                                            "owned_by": "hibana", "root": VLLM_MODEL}]
                    if outer.scenario == "basalt":
                        payload = json.loads(json.dumps(BASALT_MODELS_PAYLOAD))
                    return self._send(200, payload)
                return self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n).decode() if n else ""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw
                outer.requests.append(("POST", self.path, body, self.headers.get("Authorization")))
                if not self._auth_ok():
                    return self._send(401, {"error": "Unauthorized"})
                routes = ["/v1/messages", "/v1/messages/count_tokens"]
                if outer.scenario != "hibana":
                    routes.append("/v1/responses")
                if outer.scenario == "basalt":
                    if not isinstance(body, dict) or not body.get("model"):
                        return self._send(404, {"error": {"message": "model is required",
                                                          "type": "invalid_request_error",
                                                          "param": "model"}})
                    if self.path.split("?")[0] not in routes:
                        return self._send(404, {"error": {"code": "unknown_url"}})
                    if is_route_check(body):
                        return self._send(400, {"error": {"type": "invalid_request_error"}})
                    return self._send(200, {"ok": True})
                if self.path.split("?")[0] in routes:
                    if not body:
                        return self._send(400, {"error": {"type": "BadRequestError"}})
                    return self._send(200, {"ok": True})
                return self._send(404, {"detail": "Not Found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def generation_or_load_requests(self) -> List[tuple]:
        return [(m, p, b) for m, p, b, _ in self.requests
                if m == "POST" and b and not is_route_check(b)]

    def models_named(self) -> List[str]:
        """Models named in POSTs (a request naming a model can make Basalt swap)."""
        return [b["model"] for m, _, b, _ in self.requests
                if m == "POST" and isinstance(b, dict) and "model" in b]


FAKE_AGENT = r'''#!{python}
import json, os, sys
if "--version" in sys.argv[1:2]:
    print("{version}")
    sys.exit(0)
keep = {{k: v for k, v in os.environ.items()
        if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "LMSTUDIO_", "OPENAI_", "ENABLE_TOOL_SEARCH"))}}
with open(os.environ["FAKE_AGENT_OUT"], "w") as f:
    json.dump({{"argv": sys.argv[1:], "env": keep}}, f)
'''


def make_fake_agent(dirpath: str, name: str, version: str) -> str:
    path = os.path.join(dirpath, name)
    with open(path, "w") as f:
        f.write(FAKE_AGENT.format(python=sys.executable, version=version))
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


def write_config(dirpath: str, endpoints: List[Dict], **extra) -> str:
    path = os.path.join(dirpath, "config.json")
    cfg = {"timeout_seconds": 1, "endpoints": endpoints}
    cfg.update(extra)
    # web_search adds an MCP server to every claude-local session; tests about
    # MCP choices leave it out unless they ask for it.
    cfg["claude"] = dict(cfg.get("claude") or {})
    cfg["claude"].setdefault("web_search", False)
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


def free_port() -> int:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class TempDir:
    def __enter__(self) -> str:
        self._td = tempfile.TemporaryDirectory()
        return self._td.name

    def __exit__(self, *exc):
        self._td.cleanup()
