"""OpenAI-compatible cloud APIs (Nebius Token Factory): codex-local only,
tokens from a key file, models from GET /v1/models?verbose=true."""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import VLLM_MODEL, FakeVLLM, write_config  # noqa: E402
from launcher.common import LauncherError  # noqa: E402
from launcher.config import _endpoint_from_dict  # noqa: E402
from launcher.providers import PROVIDERS, detectable_provider_ids, parse_openai_models  # noqa: E402
from test_launcher import AgentHarness  # noqa: E402

TOKEN = "nb-test-token-1234567890"
CLOUD_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

# Shaped after Nebius's GET /v1/models?verbose=true (2026-12-08)
CLOUD_MODELS = {"object": "list", "data": [
    {"id": CLOUD_MODEL, "name": "DeepSeek-V4.1-Flash", "object": "model", "owned_by": "system",
     "context_length": 1048576, "architecture": {"modality": "text->text"},
     "pricing": {"prompt": "0.0000001", "completion": "0.0000004"},
     "supported_features": ["tools", "json_mode", "reasoning"]},
    {"id": "vendor/vision-model", "object": "model", "owned_by": "system",
     "context_length": 262144, "architecture": {"modality": "text+image->text"},
     "supported_features": ["tools"]},
    {"id": "Qwen/Qwen3-Embedding-8B", "object": "model", "owned_by": "system",
     "context_length": 40960, "architecture": {"modality": "text->embedding"},
     "supported_features": []},
    {"id": "vendor/chat-only", "object": "model", "owned_by": "system",
     "supported_features": ["json_mode"]},
    {"id": "vendor/plain", "object": "model", "owned_by": "system"},
]}


class FakeCloud:
    """Bearer token required on everything; /v1/models and /v1/responses only
    (no /v1/messages, like Nebius)."""

    def __init__(self):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, payload):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _handle(self):
                outer.requests.append((self.command, self.path))
                n = int(self.headers.get("Content-Length") or 0)
                if n:
                    self.rfile.read(n)
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    return self._send(401, {"detail": "Unauthorized"})
                path = self.path.split("?")[0]
                if self.command == "GET" and path == "/v1/models":
                    return self._send(200, CLOUD_MODELS)
                if self.command == "POST" and path == "/v1/responses":
                    return self._send(400, {"error": {"type": "invalid_request_error"}})
                return self._send(404, {"detail": "Not Found"})

            do_GET = do_POST = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class ParseTests(unittest.TestCase):
    def test_models_without_tools_or_text_output_are_left_out(self):
        models, skipped = parse_openai_models(CLOUD_MODELS, default_ctx=65536)
        self.assertEqual([m.id for m in models], [CLOUD_MODEL, "vendor/vision-model", "vendor/plain"])
        self.assertEqual(skipped, ["Qwen/Qwen3-Embedding-8B", "vendor/chat-only"])
        ds, vis, plain = models
        self.assertEqual(ds.context_length, 1048576)
        self.assertEqual(ds.display_name, "DeepSeek-V4.1-Flash")
        self.assertIs(ds.vision, False)
        self.assertIs(ds.reasoning, True)
        self.assertEqual(ds.extra["Price"], "$0.1 in / $0.4 out per 1M tokens")
        self.assertIs(vis.vision, True)
        # Nothing reported: unknown, and the endpoint's context_tokens fills in
        self.assertIsNone(plain.tool_use)
        self.assertEqual(plain.context_length, 65536)

    def test_never_detected_from_a_bare_url(self):
        self.assertNotIn("openai", detectable_provider_ids())
        self.assertFalse(PROVIDERS["openai"].serves_messages)


class KeyFileTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self._td = tempfile.TemporaryDirectory()
        self.key = os.path.join(self._td.name, "cloud.key")
        with open(self.key, "w") as f:
            f.write(TOKEN + "\n")
        self.ep = _endpoint_from_dict({"provider": "openai", "url": "https://api.example.com",
                                       "api_key_env": "CLOUD_TEST_KEY",
                                       "api_key_file": self.key}, "t", "config")
        self._saved = os.environ.pop("CLOUD_TEST_KEY", None)

    def tearDown(self):
        self._td.cleanup()
        if self._saved is not None:
            os.environ["CLOUD_TEST_KEY"] = self._saved
        else:
            os.environ.pop("CLOUD_TEST_KEY", None)

    def test_token_from_file_and_env_wins(self):
        prov = PROVIDERS["openai"]
        self.assertEqual(prov.token(self.ep), TOKEN)
        self.assertEqual(prov.token_source(self.ep), f"file {self.key}")
        os.environ["CLOUD_TEST_KEY"] = "from-env"
        self.assertEqual(prov.token(self.ep), "from-env")
        self.assertEqual(prov.token_source(self.ep), "$CLOUD_TEST_KEY")

    def test_missing_file_means_no_token(self):
        os.remove(self.key)
        self.assertIsNone(PROVIDERS["openai"].token(self.ep))

    def test_a_pasted_token_is_refused(self):
        with self.assertRaises(LauncherError) as cm:
            _endpoint_from_dict({"provider": "openai", "url": "https://api.example.com",
                                 "api_key_file": "sk-abcdef123456"}, "t", "config")
        self.assertIn("PATH", cm.exception.message)
        self.assertNotIn("sk-abcdef123456", cm.exception.message)


class LauncherTests(AgentHarness):
    def _config(self, url, extra_endpoints=()):
        key = os.path.join(self.tmp, "cloud.key")
        with open(key, "w") as f:
            f.write(TOKEN)
        os.chmod(key, 0o600)
        eps = list(extra_endpoints) + [{"provider": "openai", "name": "Cloud", "url": url,
                                        "api_key_env": "OPENAI_TEST_KEY", "api_key_file": key}]
        return write_config(self.tmp, eps)

    def test_codex_gets_the_token_from_the_file_only_in_its_env(self):
        with FakeCloud() as srv:
            r = self.run_cmd("codex-local", ["--provider", "openai", "--model", CLOUD_MODEL,
                                             "--no-mcp", "--yes"], config=self._config(srv.url))
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = self.agent_record()
            argv = rec["argv"]
            self.assertEqual(rec["env"]["OPENAI_TEST_KEY"], TOKEN)
            self.assertIn('model_providers.local_ai_launcher.env_key="OPENAI_TEST_KEY"', argv)
            self.assertIn('web_search="disabled"', argv)
            self.assertIn('model="deepseek-ai/DeepSeek-V4.1-Flash"', argv)
            self.assertIn("model_context_window=1048576", argv)
            for text in (r.stdout, r.stderr, json.dumps(argv)):
                self.assertNotIn(TOKEN, text)
            self.assertIn("from file", r.stdout + r.stderr)
            # The launcher only asks which routes exist: nothing generates
            self.assertNotIn(("POST", "/v1/messages"), srv.requests)

    def test_claude_refuses_the_provider(self):
        with FakeCloud() as srv:
            r = self.run_cmd("claude-local", ["--provider", "openai", "--yes"],
                             config=self._config(srv.url))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("no Anthropic Messages API", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_claude_never_lists_or_probes_cloud_servers(self):
        with FakeCloud() as srv, FakeVLLM() as vllm:
            cfg = self._config(srv.url, [{"provider": "vllm", "name": "V", "url": vllm.url}])
            r = self.run_cmd("claude-local", ["--model", VLLM_MODEL, "--yes", "--no-mcp"],
                             config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(srv.requests, [])
            self.assertNotIn("Cloud", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
