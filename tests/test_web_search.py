"""Tests for claude-local's web_search tool (launcher/web_search*.py).

The MCP server is driven over stdio with a fake `claude` that records how it
was called; no real search and no network."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fakes import FakeLMStudio, write_config  # noqa: E402
from test_launcher import MODEL, AgentHarness  # noqa: E402

SERVER = str(ROOT / "launcher" / "web_search_mcp.py")

# Answers like `claude -p --output-format json`. FAKE_SEARCH_MODE picks the case.
FAKE_CLAUDE = r'''#!{python}
import json, os, sys, time
mode = os.environ.get("FAKE_SEARCH_MODE", "ok")
log = os.environ.get("FAKE_SEARCH_LOG")
if log:
    with open(log, "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(),
            "env": sorted(k for k in os.environ if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDECODE", "LAL_")))}}) + "\n")
if mode == "slow":
    time.sleep(1.0)
if mode == "error":
    print(json.dumps({{"type": "result", "is_error": True, "result": "Not logged in · Please run /login"}}))
    sys.exit(1)
if mode == "garbage":
    print("boom")
    sys.exit(2)
prompt = sys.argv[sys.argv.index("-p") + 1]
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False,
                  "result": "1. **Result** https://example.com/ for: " + prompt.splitlines()[0]}}))
'''


def make_fake_claude(dirpath: str) -> str:
    path = os.path.join(dirpath, "fake-claude")
    with open(path, "w") as f:
        f.write(FAKE_CLAUDE.format(python=sys.executable))
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


class FakeTavily:
    """A local stand-in for https://api.tavily.com/search. `status` picks the
    answer; every request body and Authorization header is recorded."""

    def __init__(self, status=200):
        self.status = status
        self.requests = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body,
                                      "auth": self.headers.get("Authorization")})
                if fake.status == 200:
                    n = body["max_results"]
                    out = {"query": body["query"], "results": [
                        {"title": f"Page {i}", "url": f"https://site{i}.example/",
                         "content": "  word " * 200, "score": 0.9} for i in range(n)]}
                else:
                    out = {"detail": {"error": "This request exceeds your plan's set usage limit."}}
                data = json.dumps(out).encode()
                self.send_response(fake.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/search"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.claude = make_fake_claude(self.td.name)
        self.log = os.path.join(self.td.name, "calls.jsonl")

    def tearDown(self):
        self.td.cleanup()

    def converse(self, messages, mode="ok", timeout="30", **extra):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LAL_", "TAVILY_"))}
        env.update(LAL_WEB_SEARCH_CLAUDE=self.claude, LAL_WEB_SEARCH_MODEL="haiku",
                   LAL_WEB_SEARCH_TIMEOUT=timeout, FAKE_SEARCH_MODE=mode, FAKE_SEARCH_LOG=self.log,
                   # what a claude-local session puts in its MCP servers' environment
                   ANTHROPIC_BASE_URL="http://127.0.0.1:9", ANTHROPIC_AUTH_TOKEN="vllm",
                   ANTHROPIC_MODEL="local-model", CLAUDE_CODE_MAX_CONTEXT_TOKENS="1000",
                   CLAUDECODE="1")
        env.update(extra)
        inp = "".join(json.dumps(m) + "\n" for m in messages)
        out = subprocess.run([sys.executable, "-I", SERVER], input=inp, capture_output=True,
                             text=True, env=env, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        replies = [json.loads(line) for line in out.stdout.splitlines() if line.strip()]
        return {r["id"]: r for r in replies}

    def calls(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [json.loads(line) for line in f]

    @staticmethod
    def call(i, args):
        return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
                "params": {"name": "web_search", "arguments": args}}

    def test_handshake_and_list(self):
        r = self.converse([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "ping"},
            {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
        ])
        self.assertEqual(r[1]["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("tools", r[1]["result"]["capabilities"])
        tools = r[2]["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["web_search"])
        self.assertEqual(tools[0]["inputSchema"]["required"], ["query"])
        self.assertEqual(r[3]["result"], {})
        self.assertEqual(r[4]["error"]["code"], -32601)
        self.assertEqual(len(r), 4)  # the notification got no answer

    def test_search_runs_clean_headless_claude(self):
        r = self.converse([self.call(1, {"query": "latest python", "max_results": 3,
                                         "allowed_domains": ["python.org"]})])
        res = r[1]["result"]
        self.assertFalse(res["isError"])
        self.assertIn("https://example.com/", res["content"][0]["text"])
        self.assertIn("latest python", res["content"][0]["text"])
        (c,) = self.calls()
        argv = c["argv"]
        self.assertEqual(argv[argv.index("--model") + 1], "haiku")
        self.assertEqual(argv[argv.index("--tools") + 1], "WebSearch")
        for flag in ("--strict-mcp-config", "--no-session-persistence"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--setting-sources") + 1], "")
        prompt = argv[argv.index("-p") + 1]
        self.assertIn("up to 3 results", prompt)
        self.assertIn("python.org", prompt)
        # the local session's routing and markers never reach the search
        self.assertEqual(c["env"], [])
        # it runs in its own empty folder
        self.assertIn("lal-web-search-", c["cwd"])

    def test_bad_input_and_unknown_tool(self):
        r = self.converse([
            self.call(1, {"query": "  "}),
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "other", "arguments": {}}},
            self.call(3, {"query": "x", "max_results": 999}),
        ])
        self.assertTrue(r[1]["result"]["isError"])
        self.assertEqual(r[2]["error"]["code"], -32602)
        self.assertFalse(r[3]["result"]["isError"])
        argv = self.calls()[0]["argv"]
        self.assertIn("up to 10 results", argv[argv.index("-p") + 1])

    def test_errors_are_tool_errors(self):
        r = self.converse([self.call(1, {"query": "x"})], mode="error")
        self.assertTrue(r[1]["result"]["isError"])
        self.assertIn("/login", r[1]["result"]["content"][0]["text"])
        r = self.converse([self.call(1, {"query": "x"})], mode="garbage")
        self.assertTrue(r[1]["result"]["isError"])
        self.assertIn("no result", r[1]["result"]["content"][0]["text"])
        r = self.converse([self.call(1, {"query": "x"})], mode="slow", timeout="0.3")
        self.assertIn("longer than", r[1]["result"]["content"][0]["text"])

    def test_parallel_calls(self):
        t0 = time.time()
        r = self.converse([self.call(i, {"query": f"q{i}"}) for i in range(1, 5)], mode="slow")
        self.assertEqual(sorted(r), [1, 2, 3, 4])
        self.assertTrue(all(not x["result"]["isError"] for x in r.values()))
        self.assertLess(time.time() - t0, 3.5)  # 4 searches of 1 s each, not one after another

    def tavily_env(self, tav, fallback=False, key="tvly-test-key"):
        env = dict(LAL_WEB_SEARCH_BACKEND="tavily", LAL_WEB_SEARCH_TAVILY_URL=tav.url,
                   LAL_WEB_SEARCH_TAVILY_KEY_ENV="MY_TAVILY", LAL_WEB_SEARCH_TAVILY_DEPTH="basic")
        if key:
            env["MY_TAVILY"] = key
        if fallback:
            env["LAL_WEB_SEARCH_FALLBACK"] = "claude"
        return env

    def test_tavily_search(self):
        with FakeTavily() as tav:
            r = self.converse([self.call(1, {"query": "latest python", "max_results": 3,
                                             "allowed_domains": ["python.org"]})],
                              **self.tavily_env(tav))
        res = r[1]["result"]
        self.assertFalse(res["isError"])
        text = res["content"][0]["text"]
        self.assertIn("1. **Page 0**\n   https://site0.example/", text)
        self.assertIn("3. **Page 2**", text)
        self.assertIn("…", text)  # long content is cut
        self.assertLess(len(text), 3 * 600)
        (req,) = tav.requests
        self.assertEqual(req["auth"], "Bearer tvly-test-key")
        self.assertEqual(req["body"], {"query": "latest python", "max_results": 3,
                                       "search_depth": "basic",
                                       "include_domains": ["python.org"]})
        self.assertEqual(self.calls(), [])  # Claude Code was not run

    def test_tavily_errors_and_fallback(self):
        with FakeTavily(status=432) as tav:
            r = self.converse([self.call(1, {"query": "x"})], **self.tavily_env(tav))
            res = r[1]["result"]
            self.assertTrue(res["isError"])
            self.assertIn("credits are used up", res["content"][0]["text"])
            self.assertEqual(self.calls(), [])
            r = self.converse([self.call(1, {"query": "x"})], **self.tavily_env(tav, fallback=True))
        res = r[1]["result"]
        self.assertFalse(res["isError"])
        self.assertIn("Tavily failed", res["content"][0]["text"])
        self.assertIn("https://example.com/", res["content"][0]["text"])
        (c,) = self.calls()
        self.assertEqual(c["env"], [])  # no LAL_* (or Tavily) variables reach claude
        with FakeTavily() as tav:
            r = self.converse([self.call(1, {"query": "x"})], **self.tavily_env(tav, key=""))
        self.assertIn("$MY_TAVILY is not set", r[1]["result"]["content"][0]["text"])
        self.assertEqual(tav.requests, [])


class LauncherTests(AgentHarness):
    def session_servers(self, argv):
        if "--mcp-config" not in argv:
            return {}
        with open(argv[argv.index("--mcp-config") + 1]) as f:
            return json.load(f)["mcpServers"]

    def run_claude(self, args, env=None, **cfg):
        with FakeLMStudio() as srv:
            config = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}], **cfg)
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"] + args, config=config,
                             **(env or {}))
        self.assertEqual(r.returncode, 0, r.stderr)
        return r, self.agent_record()["argv"]

    def test_on_by_default_even_with_no_mcp(self):
        r, argv = self.run_claude(["--no-mcp"], claude={"web_search": True})
        servers = self.session_servers(argv)
        self.assertEqual(list(servers), ["web-search"])
        ws = servers["web-search"]
        self.assertEqual(ws["args"][-1], str(ROOT / "launcher" / "web_search_mcp.py"))
        self.assertEqual(ws["env"]["LAL_WEB_SEARCH_MODEL"], "haiku")
        self.assertEqual(ws["env"]["LAL_WEB_SEARCH_CLAUDE"], self.claude)
        self.assertIn("--strict-mcp-config", argv)
        settings = json.loads(argv[argv.index("--settings") + 1])
        self.assertEqual(settings["permissions"]["deny"], ["WebSearch"])
        # pre-approved: no prompt, no auto-mode check on the local model
        self.assertEqual(settings["permissions"]["allow"], ["mcp__web-search__web_search"])
        self.assertIn("headless Claude Code (haiku)", r.stderr)

    def test_added_next_to_all_servers_and_model_setting(self):
        r, argv = self.run_claude([], claude={"web_search": {"model": "sonnet"}})
        self.assertNotIn("--strict-mcp-config", argv)
        self.assertEqual(self.session_servers(argv)["web-search"]["env"]["LAL_WEB_SEARCH_MODEL"],
                         "sonnet")

    def test_turned_off(self):
        for args, cfg, reason in (
                (["--no-mcp", "--no-web-search"], {"web_search": True}, "--no-web-search"),
                (["--no-mcp"], {"web_search": False}, "\"web_search\": false"),
                (["--no-mcp"], {"web_search": {"enabled": False}}, "enabled is false")):
            r, argv = self.run_claude(args, claude=cfg)
            self.assertNotIn("--mcp-config", argv)
            self.assertIn(reason, r.stderr)
            # the built-in tool stays hidden: it can't work on a local model
            settings = json.loads(argv[argv.index("--settings") + 1])
            self.assertEqual(settings["permissions"]["deny"], ["WebSearch"])
            self.assertNotIn("allow", settings["permissions"])

    def test_tavily_backend(self):
        key = "tvly-secret-value-123"
        # auto + key set: Tavily, with Claude Code as the fallback; the key stays out of the file
        r, argv = self.run_claude(["--no-mcp"], env={"TAVILY_API_KEY": key},
                                  claude={"web_search": True})
        env = self.session_servers(argv)["web-search"]["env"]
        self.assertEqual(env["LAL_WEB_SEARCH_BACKEND"], "tavily")
        self.assertEqual(env["LAL_WEB_SEARCH_TAVILY_KEY_ENV"], "TAVILY_API_KEY")
        self.assertEqual(env["LAL_WEB_SEARCH_FALLBACK"], "claude")
        self.assertNotIn(key, json.dumps(argv) + r.stdout + r.stderr)
        self.assertIn("Tavily (basic, 1 credit a search", r.stderr)
        # auto without a key: Claude Code
        r, argv = self.run_claude(["--no-mcp"], claude={"web_search": True})
        env = self.session_servers(argv)["web-search"]["env"]
        self.assertEqual(env["LAL_WEB_SEARCH_BACKEND"], "claude")
        self.assertNotIn("LAL_WEB_SEARCH_FALLBACK", env)
        # tavily only, another variable, advanced
        r, argv = self.run_claude(["--no-mcp"], env={"MY_TAV": key}, claude={"web_search": {
            "backend": "tavily", "tavily_key_env": "MY_TAV", "tavily_depth": "advanced"}})
        env = self.session_servers(argv)["web-search"]["env"]
        self.assertEqual(env["LAL_WEB_SEARCH_TAVILY_KEY_ENV"], "MY_TAV")
        self.assertEqual(env["LAL_WEB_SEARCH_TAVILY_DEPTH"], "advanced")
        self.assertNotIn("LAL_WEB_SEARCH_FALLBACK", env)
        # backend "claude" ignores the key
        r, argv = self.run_claude(["--no-mcp"], env={"TAVILY_API_KEY": key},
                                  claude={"web_search": {"backend": "claude"}})
        self.assertEqual(self.session_servers(argv)["web-search"]["env"]["LAL_WEB_SEARCH_BACKEND"],
                         "claude")

    def test_tavily_config_errors(self):
        for cfg, msg in (({"backend": "tavily"}, "TAVILY_API_KEY is not set"),
                         ({"backend": "bing"}, "backend must be one of"),
                         ({"tavily_key_env": "tvly-abc-123"}, "variable NAME"),
                         ({"tavily_depth": "deep"}, "tavily_depth")):
            with FakeLMStudio() as srv:
                config = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                                      claude={"web_search": cfg})
                r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], config=config)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(msg, r.stderr)

    def test_permission_mode(self):
        # default: acceptEdits, not Claude Code's auto (its check runs on the local model)
        r, argv = self.run_claude(["--no-mcp"])
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "acceptEdits")
        self.assertIn("claude-local default", r.stderr)
        # your own mode wins and isn't doubled; auto gets a warning
        r, argv = self.run_claude(["--no-mcp", "--permission-mode", "auto"])
        self.assertEqual(argv.count("--permission-mode"), 1)
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "auto")
        self.assertIn("Auto mode checks most tool calls", r.stderr)
        r, argv = self.run_claude(["--no-mcp", "--dangerously-skip-permissions"])
        self.assertNotIn("--permission-mode", argv)
        # config: another mode, or "keep" for Claude Code's own default
        r, argv = self.run_claude(["--no-mcp"], claude={"permission_mode": "plan"})
        self.assertEqual(argv[argv.index("--permission-mode") + 1], "plan")
        r, argv = self.run_claude(["--no-mcp"], claude={"permission_mode": "keep"})
        self.assertNotIn("--permission-mode", argv)

    def test_bad_config(self):
        with FakeLMStudio() as srv:
            config = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                                  claude={"web_search": {"timeout_seconds": -1}})
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], config=config)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("timeout_seconds", r.stderr)


if __name__ == "__main__":
    unittest.main()
