"""Tests for --mcp-tools: the stdio filter, its parsing, and both launchers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import BASALT_MODEL, VLLM_MODEL, FakeLMStudio, FakeVLLM, write_config  # noqa: E402
from launcher.codex import filter_overrides  # noqa: E402
from launcher.common import LauncherError  # noqa: E402
from launcher.mcp_filter import Filter  # noqa: E402
from launcher.selection import split_args  # noqa: E402
from launcher.tool_filter import FILTER_PATH, cli_filters, config_filters, merged, wrap_server  # noqa: E402
from launcher.tool_search import tool_search_settings  # noqa: E402
from test_launcher import FAKE_SERVERS, MODEL, AgentHarness, write_claude_json  # noqa: E402

try:
    import tomllib  # noqa: F401
    HAVE_TOMLLIB = True
except ImportError:
    HAVE_TOMLLIB = False

# A stdio MCP server with four tools; tools/call echoes the tool's name.
FAKE_MCP = textwrap.dedent("""
    import json, sys
    TOOLS = [{"name": n, "inputSchema": {"type": "object"}}
             for n in ("queue_run", "get_run", "run_edit_image_qwen", "run_viggle_swap")]
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        m = msg.get("method")
        if m == "initialize":
            result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "fake", "version": "1"}}
        elif m == "tools/list":
            result = {"tools": TOOLS}
        elif m == "tools/call":
            result = {"content": [{"type": "text", "text": "ran " + msg["params"]["name"]}]}
        else:
            result = {}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\\n")
        sys.stdout.flush()
""")


class FilterUnitTests(unittest.TestCase):
    def test_list_is_filtered_and_hidden_calls_refused(self):
        f = Filter(["queue_run", "run_edit_image_qwen*"])
        self.assertIsNone(f.from_client({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}))
        reply = {"jsonrpc": "2.0", "id": 7, "result": {"tools": [
            {"name": "queue_run"}, {"name": "get_run"}, {"name": "run_edit_image_qwen_2ref"}]}}
        self.assertTrue(f.from_server(reply))
        self.assertEqual([t["name"] for t in reply["result"]["tools"]],
                         ["queue_run", "run_edit_image_qwen_2ref"])
        # Only answers to the client's own tools/list requests are touched
        other = {"jsonrpc": "2.0", "id": 8, "result": {"tools": [{"name": "get_run"}]}}
        self.assertFalse(f.from_server(other))
        refused = f.from_client({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                                 "params": {"name": "get_run"}})
        self.assertEqual(refused["id"], 9)
        self.assertIn("not available", refused["error"]["message"])
        self.assertIsNone(f.from_client({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                                         "params": {"name": "queue_run"}}))

    def test_parsing_and_merging(self):
        cli = cli_filters(["comfy:queue_run, get_run", "comfy:run_edit*", "other:x"])
        self.assertEqual(cli, {"comfy": ["queue_run", "get_run", "run_edit*"], "other": ["x"]})
        for bad in ("comfy", "comfy:", ":x"):
            with self.assertRaises(LauncherError):
                cli_filters([bad])
        cfg = config_filters({"comfy": ["a", "b"], "keep": "c,d"})
        self.assertEqual(cfg, {"comfy": ["a", "b"], "keep": ["c", "d"]})
        with self.assertRaises(LauncherError):
            config_filters({"comfy": 3})
        self.assertEqual(merged(cfg, {"comfy": ["z"]}), {"comfy": ["z"], "keep": ["c", "d"]})

    def test_wrap_server(self):
        w = wrap_server("alpha", FAKE_SERVERS["alpha"], ["a*"])
        self.assertEqual(w["command"], sys.executable)
        self.assertEqual(w["args"], ["-I", FILTER_PATH, "--keep", "a*", "--", "/opt/bin/node",
                                     "/srv/alpha/server.js"])
        self.assertEqual(w["env"], FAKE_SERVERS["alpha"]["env"])
        with self.assertRaises(LauncherError):
            wrap_server("beta", FAKE_SERVERS["beta"], ["a"])

    def test_split_args(self):
        o = split_args(["--mcp-tools", "a:x", "--mcp-tools=b:y", "--continue"],
                       extra_flags=("--mcp-tools", "--no-mcp"))
        self.assertEqual(o.mcp_tools, ["a:x", "b:y"])
        self.assertEqual(o.passthrough, ["--continue"])
        with self.assertRaises(LauncherError):
            split_args(["--mcp-tools", "a:x", "--no-mcp"], extra_flags=("--mcp-tools", "--no-mcp"))



class ToolSearchSettingsTests(unittest.TestCase):
    def test_auto_true_false(self):
        ts = tool_search_settings({}, "basalt", "vllm")
        self.assertTrue(ts.enabled)
        self.assertFalse(ts.via_shim)   # Basalt adds found tools itself
        self.assertTrue(tool_search_settings({"tool_search": "auto"}, "Basalt").enabled)
        for engine in ("vllm", "hibana", None):
            self.assertFalse(tool_search_settings({}, engine, "vllm").enabled, engine)
        ts = tool_search_settings({}, None, "lmstudio")
        self.assertTrue(ts.enabled)
        self.assertTrue(ts.via_shim)
        self.assertFalse(tool_search_settings({}, None, "lmstudio", shim=False).enabled)
        ts = tool_search_settings({"tool_search": True}, "vllm", "vllm")
        self.assertTrue(ts.enabled)
        self.assertTrue(ts.via_shim)
        self.assertFalse(tool_search_settings({"tool_search": True}, "vllm", "vllm",
                                              shim=False).via_shim)
        self.assertFalse(tool_search_settings({"tool_search": False}, "basalt").enabled)
        for bad in ("on", 1, None):
            with self.assertRaises(LauncherError):
                tool_search_settings({"tool_search": bad}, "basalt")


class FilterProcessTests(unittest.TestCase):
    def test_through_a_real_stdio_server(self):
        with tempfile.TemporaryDirectory() as d:
            server = os.path.join(d, "server.py")
            with open(server, "w") as f:
                f.write(FAKE_MCP)
            msgs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "run_viggle_swap", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                 "params": {"name": "get_run", "arguments": {}}},
            ]
            r = subprocess.run(
                [sys.executable, "-I", FILTER_PATH, "--keep", "get_run,run_edit_image_qwen*,nope",
                 "--", sys.executable, server],
                input="".join(json.dumps(m) + "\n" for m in msgs),
                capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            replies = {m["id"]: m for m in map(json.loads, r.stdout.splitlines())}
            self.assertEqual(sorted(replies), [1, 2, 3, 4])
            self.assertEqual(replies[1]["result"]["serverInfo"]["name"], "fake")
            self.assertEqual([t["name"] for t in replies[2]["result"]["tools"]],
                             ["get_run", "run_edit_image_qwen"])
            self.assertIn("not available", replies[3]["error"]["message"])
            self.assertEqual(replies[4]["result"]["content"][0]["text"], "ran get_run")
            self.assertIn("no tool matches nope", r.stderr)


class LauncherTests(AgentHarness):
    def _session_servers(self, argv):
        with open(argv[argv.index("--mcp-config") + 1]) as f:
            return json.load(f)["mcpServers"]

    def test_claude_mcp_tools_alone_loads_only_that_server(self):
        home = write_claude_json(os.path.join(self.tmp, "home"), FAKE_SERVERS)
        with FakeLMStudio("one") as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-tools",
                                              "alpha:a1,a2*"], url=srv.url,
                             CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            self.assertIn("--strict-mcp-config", argv)
            servers = self._session_servers(argv)
            self.assertEqual(list(servers), ["alpha"])
            self.assertEqual(servers["alpha"]["args"][:4], ["-I", FILTER_PATH, "--keep", "a1,a2*"])
            self.assertEqual(servers["alpha"]["env"], FAKE_SERVERS["alpha"]["env"])
            self.assertIn("picked 1 of 3: alpha  [--mcp-tools]", r.stderr)
            self.assertIn("only alpha: a1, a2*", r.stderr)
            self.assertNotIn("s3cret", r.stderr)

            # A URL server can't be filtered; a server not loaded can't be named
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-tools", "beta:x"],
                             url=srv.url, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 2)
            self.assertIn("URL (HTTP) server", r.stderr)
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-servers", "gamma",
                                              "--mcp-tools", "alpha:x"], url=srv.url,
                             CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 2)
            self.assertIn("not loaded in this session", r.stderr)

    def test_claude_config_filter_with_all_servers(self):
        home = write_claude_json(os.path.join(self.tmp, "home"), FAKE_SERVERS)
        with FakeLMStudio("one") as srv:
            cfg = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                               mcp_tools={"gamma": ["g1"], "beta": ["b1"]},
                               claude={"tool_search": False})
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp"], config=cfg,
                             CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            # All servers stay on: only the filtered one is replaced, not strict
            self.assertNotIn("--strict-mcp-config", argv)
            self.assertEqual(list(self._session_servers(argv)), ["gamma"])
            self.assertIn("mcp_tools.beta in the config is ignored", r.stderr)
            self.assertIn("only gamma: g1", r.stderr)
            os.remove(self.out)
            # --mcp-servers alpha: the config's filters for other servers don't apply
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-servers", "alpha"],
                             config=cfg, CLAUDE_CONFIG_DIR=home)
            servers = self._session_servers(self.agent_record()["argv"])
            self.assertEqual(servers["alpha"], FAKE_SERVERS["alpha"])
            self.assertNotIn("MCP tools", r.stderr)

    def test_claude_tool_search_on_basalt_skips_config_filters(self):
        home = write_claude_json(os.path.join(self.tmp, "home"), FAKE_SERVERS)
        with FakeVLLM("basalt") as srv:
            cfg = write_config(self.tmp, [{"provider": "vllm", "url": srv.url}],
                               mcp_tools={"gamma": ["g1"]})
            r = self.run_cmd("claude-local", ["--model", BASALT_MODEL, "--yes", "--mcp"],
                             config=cfg, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv, env = self.agent_record()["argv"], self.agent_record()["env"]
            flag_env = json.loads(argv[argv.index("--settings") + 1])["env"]
            for e in (env, flag_env):
                self.assertEqual(e["ENABLE_TOOL_SEARCH"], "true")
                self.assertNotIn("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", e)
            # gamma isn't wrapped, so there is no session file (web_search is off in tests)
            self.assertNotIn("--mcp-config", argv)
            self.assertIn("Tool search", r.stderr)
            self.assertIn("auto: Basalt server", r.stderr)
            self.assertNotIn("only gamma", r.stderr)
            os.remove(self.out)

            # --mcp-tools still applies with tool search on
            r = self.run_cmd("claude-local", ["--model", BASALT_MODEL, "--yes", "--mcp-tools",
                                              "alpha:a1"], config=cfg, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            servers = self._session_servers(self.agent_record()["argv"])
            self.assertEqual(servers["alpha"]["args"][:4], ["-I", FILTER_PATH, "--keep", "a1"])
            os.remove(self.out)

            # tool_search: false keeps the old behaviour on Basalt
            cfg = write_config(self.tmp, [{"provider": "vllm", "url": srv.url}],
                               mcp_tools={"gamma": ["g1"]}, claude={"tool_search": False})
            r = self.run_cmd("claude-local", ["--model", BASALT_MODEL, "--yes", "--mcp"],
                             config=cfg, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            env = self.agent_record()["env"]
            self.assertNotIn("ENABLE_TOOL_SEARCH", env)
            self.assertEqual(env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"], "1")
            self.assertIn("gamma", self._session_servers(self.agent_record()["argv"]))

    def test_claude_tool_search_on_lmstudio_through_the_shim(self):
        home = write_claude_json(os.path.join(self.tmp, "home"), FAKE_SERVERS)
        with FakeLMStudio("one") as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp"], url=srv.url,
                             CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            env = self.agent_record()["env"]
            self.assertEqual(env["ENABLE_TOOL_SEARCH"], "true")
            self.assertIn("auto: LM Studio; the shim adds found tools", r.stderr)
            os.remove(self.out)
            # Without the shim nobody would add found tools: off
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp", "--no-shim"],
                             url=srv.url, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("ENABLE_TOOL_SEARCH", self.agent_record()["env"])
            self.assertIn("needs the compatibility shim", r.stderr)

    def test_claude_tool_search_off_elsewhere(self):
        home = write_claude_json(os.path.join(self.tmp, "home"), FAKE_SERVERS)
        with FakeVLLM() as srv:
            cfg = write_config(self.tmp, [{"provider": "vllm", "url": srv.url}])
            r = self.run_cmd("claude-local", ["--model", VLLM_MODEL, "--yes", "--mcp"],
                             config=cfg, CLAUDE_CONFIG_DIR=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            env = self.agent_record()["env"]
            self.assertNotIn("ENABLE_TOOL_SEARCH", env)
            self.assertEqual(env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"], "1")
            self.assertIn("off (auto: on only for Basalt and LM Studio)", r.stderr)
            os.remove(self.out)
            # --no-mcp: no row at all
            r = self.run_cmd("claude-local", ["--model", VLLM_MODEL, "--yes", "--no-mcp"],
                             config=cfg, CLAUDE_CONFIG_DIR=home)
            self.assertNotIn("Tool search", r.stderr)

    @unittest.skipUnless(HAVE_TOMLLIB, "needs Python 3.11+")
    def test_codex_mcp_tools(self):
        home = os.path.join(self.tmp, "codex-home")
        os.makedirs(home, exist_ok=True)
        with open(os.path.join(home, "config.toml"), "w") as f:
            f.write('[mcp_servers.comfy]\ncommand = "/venv/python"\nargs = ["server.py"]\n'
                    '[mcp_servers.other]\ncommand = "x"\n'
                    '[mcp_servers.web]\nurl = "https://example/mcp"\n'
                    '[plugins."video-kit@example-market"]\nenabled = true\n')
        with FakeLMStudio() as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--mcp-tools",
                                             "comfy:queue_run,get_*", "exec", "hi"],
                             url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            wrapped = ("mcp_servers.comfy.args=[" + ",".join(json.dumps(a) for a in
                       ["-I", FILTER_PATH, "--keep", "queue_run,get_*", "--", "/venv/python",
                        "server.py"]) + "]")
            for ov in ("features.apps=false", "mcp_servers.other.enabled=false",
                       "mcp_servers.web.enabled=false",
                       "plugins.video-kit@example-market.enabled=false",
                       f"mcp_servers.comfy.command={json.dumps(sys.executable)}", wrapped,
                       "mcp_servers.comfy.enabled=true"):
                self.assertIn(ov, argv)
                self.assertEqual(argv[argv.index(ov) - 1], "-c")
            self.assertNotIn("mcp_servers.comfy.enabled=false", argv)
            self.assertIn("only comfy; off for this run: 2 other MCP servers, 1 plugin", r.stderr)
            self.assertEqual(argv[-2:], ["exec", "hi"])
            os.remove(self.out)
            # With --mcp everything stays on and only comfy is wrapped
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--mcp", "--mcp-tools",
                                             "comfy:queue_run"], url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            self.assertFalse(any(a.endswith("enabled=false") for a in argv))
            self.assertIn(f"mcp_servers.comfy.command={json.dumps(sys.executable)}", argv)
            # Unknown or URL servers are refused
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--mcp-tools", "nope:x"],
                             url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 2)
            self.assertIn("not an MCP server", r.stderr)
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--mcp-tools", "web:x"],
                             url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 2)
            self.assertIn("URL (HTTP) server", r.stderr)

    @unittest.skipUnless(HAVE_TOMLLIB, "needs Python 3.11+")
    def test_codex_filter_overrides_skip_disabled(self):
        servers = {"a": {"command": "c", "enabled": False}, "b": {"command": "c"}}
        ov, used = filter_overrides({"a": ["x"], "b": ["y"]}, {}, servers, path="cfg")
        self.assertEqual(list(used), ["b"])
        ov, used = filter_overrides({"a": ["x"]}, {"a": ["x"]}, servers, path="cfg")
        self.assertIn("mcp_servers.a.enabled=true", ov)


if __name__ == "__main__":
    unittest.main()
