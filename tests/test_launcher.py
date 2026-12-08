"""Unit and end-to-end tests. Run from the project root:

    python3 -m unittest discover -s tests -v

End-to-end tests run the real bin/ scripts against fake LM Studio and vLLM servers,
with fake `claude` / `codex` binaries that record their argv and environment.
No real server, CLI or config file is touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import (BASALT_MODEL, BASALT_MODELS_PAYLOAD, EMPTY_PAYLOAD, LOADED_MODELS_PAYLOAD, VLLM_MODEL,  # noqa: E402
                   VLLM_MODELS_PAYLOAD, FakeLMStudio, FakeVLLM, TempDir, free_port,
                   make_fake_agent, write_config)
from launcher.codex import no_mcp_overrides, parse_codex_extensions, toml_string  # noqa: E402
from launcher.common import LauncherError, normalize_base_url  # noqa: E402
from launcher.mcp_servers import (describe, find_servers,  # noqa: E402
                                  remove_stale_session_configs, write_session_config)
from launcher.models import format_context  # noqa: E402
from launcher.providers import parse_lmstudio_models, parse_vllm_models  # noqa: E402
from launcher.selection import NO_MODELS_MESSAGE, find_model, split_args  # noqa: E402
from launcher.terminal_ui import _parse_numbers  # noqa: E402

API_KEY = "sk-ant-api03-SHOULD-NEVER-LEAK-1234567890"
TOKEN = "lmstudio-secret-token-abcdef123456"
MODEL = "qwen/qwen3-coder-30b"


_ISOLATED = tempfile.mkdtemp(prefix="lal-test-")  # never read the real ~/.claude.json


def clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LMSTUDIO_", "LOCAL_AI_LAUNCHER", "ANTHROPIC_", "TAVILY_"))
           and k not in ("OLLAMA_URL", "VLLM_URL", "CLAUDE_CONFIG_DIR", "ENABLE_TOOL_SEARCH")}
    env.update({"NO_COLOR": "1", "LOCAL_AI_LAUNCHER_NO_TTY": "1",
                "LOCAL_AI_LAUNCHER_NO_LMS": "1",
                "CLAUDE_CONFIG_DIR": os.path.join(_ISOLATED, "claude-home"),
                "CODEX_HOME": os.path.join(_ISOLATED, "codex-home"),
                "LOCAL_AI_LAUNCHER_STATE_DIR": os.path.join(_ISOLATED, "state")})
    env.update(extra)
    return env


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def write_claude_json(home: str, user: dict, local: dict = None, cwd: str = None,
                      disabled=None) -> str:
    os.makedirs(home, exist_ok=True)
    data = {"mcpServers": user}
    if local is not None or disabled is not None:
        data["projects"] = {os.path.realpath(cwd or os.getcwd()): {
            "mcpServers": local or {}, "disabledMcpServers": disabled or []}}
    with open(os.path.join(home, ".claude.json"), "w") as f:
        json.dump(data, f)
    return home


FAKE_SERVERS = {
    "alpha": {"type": "stdio", "command": "/opt/bin/node", "args": ["/srv/alpha/server.js"],
              "env": {"ALPHA_TOKEN": "s3cret-alpha"}},
    "beta": {"type": "http", "url": "https://user:pw@beta.example:8443/mcp?key=s3cret-beta",
             "headers": {"Authorization": "Bearer s3cret-hdr"}},
    "gamma": {"type": "stdio", "command": "uvx", "args": ["gamma-mcp"]},
}


class McpServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lal-mcp-")
        self._old = {k: os.environ.get(k) for k in ("CLAUDE_CONFIG_DIR",
                                                   "LOCAL_AI_LAUNCHER_STATE_DIR")}
        os.environ["CLAUDE_CONFIG_DIR"] = os.path.join(self.tmp, "home")
        os.environ["LOCAL_AI_LAUNCHER_STATE_DIR"] = os.path.join(self.tmp, "state")

    def tearDown(self):
        for k, v in self._old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_scopes_precedence_and_disabled(self):
        proj = os.path.join(self.tmp, "proj")
        os.makedirs(proj)
        with open(os.path.join(proj, ".mcp.json"), "w") as f:
            json.dump({"mcpServers": {"gamma": {"command": "proj-gamma"},
                                      "delta": {"command": "delta"}}}, f)
        write_claude_json(os.environ["CLAUDE_CONFIG_DIR"], FAKE_SERVERS,
                          local={"alpha": {"command": "local-alpha"}}, cwd=proj,
                          disabled=["beta"])
        found = {s.name: s for s in find_servers(proj)}
        self.assertEqual(list(found), ["alpha", "beta", "gamma", "delta"])
        self.assertEqual((found["alpha"].scope, found["alpha"].config["command"]),
                         ("local", "local-alpha"))
        self.assertEqual(found["gamma"].scope, "project")
        self.assertEqual(found["beta"].scope, "user")
        self.assertTrue(found["beta"].disabled_here)
        self.assertFalse(found["gamma"].disabled_here)

    def test_missing_config_means_no_servers(self):
        self.assertEqual(find_servers(self.tmp), [])

    def test_describe_hides_secrets(self):
        write_claude_json(os.environ["CLAUDE_CONFIG_DIR"], FAKE_SERVERS)
        text = " ".join(describe(s) for s in find_servers(self.tmp))
        self.assertIn("http · https://beta.example:8443/mcp", text)
        self.assertIn("stdio · node server.js", text)
        for secret in ("s3cret", "user:pw", "Bearer"):
            self.assertNotIn(secret, text)

    def test_session_file_is_private_and_stale_ones_go(self):
        write_claude_json(os.environ["CLAUDE_CONFIG_DIR"], FAKE_SERVERS)
        servers = find_servers(self.tmp)
        path = write_session_config(servers[:1], os.getpid())
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(path.parent).st_mode & 0o777, 0o700)
        with open(path) as f:
            self.assertEqual(json.load(f), {"mcpServers": {"alpha": FAKE_SERVERS["alpha"]}})
        dead = path.parent / "claude-mcp-999999.json"  # no such process
        dead.write_text("{}")
        remove_stale_session_configs()
        self.assertFalse(dead.exists())
        self.assertTrue(path.exists())  # ours: still running

    def test_parse_numbers(self):
        self.assertEqual(_parse_numbers("1,3 5-6", 6), [0, 2, 4, 5])
        self.assertEqual(_parse_numbers("2 2", 3), [1])
        for bad in ("0", "7", "a", "3-1", "1-", "-2"):
            with self.subTest(bad=bad):
                self.assertIsNone(_parse_numbers(bad, 6))


class UrlTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_base_url("http://localhost:1234/"), "http://localhost:1234")
        self.assertEqual(normalize_base_url("http://10.0.0.5:1234/v1"), "http://10.0.0.5:1234")
        self.assertEqual(normalize_base_url(" https://box.lan/api/v1 "), "https://box.lan")

    def test_invalid(self):
        for bad in ("", "localhost:1234", "ftp://x:1", "http://", "http://h:port",
                    "http://user:pw@h:1", "http://h:1/?a=b"):
            with self.subTest(bad=bad), self.assertRaises(LauncherError):
                normalize_base_url(bad)


class ArgTests(unittest.TestCase):
    def test_passthrough_kept_in_order(self):
        o = split_args(["--resume", "abc", "--provider", "LMStudio", "--continue",
                        "--model=m1", "--dangerously-skip-permissions", "-p", "hi"])
        self.assertEqual(o.provider, "lmstudio")
        self.assertEqual(o.model, "m1")
        self.assertEqual(o.passthrough,
                         ["--resume", "abc", "--continue", "--dangerously-skip-permissions",
                          "-p", "hi"])

    def test_double_dash(self):
        o = split_args(["--yes", "--", "--model", "x", "--help"])
        self.assertTrue(o.yes)
        self.assertIsNone(o.model)
        self.assertFalse(o.help)
        self.assertEqual(o.passthrough, ["--model", "x", "--help"])

    def test_short_model_only_for_codex(self):
        self.assertEqual(split_args(["-m", "x"], model_short_flag=True).model, "x")
        self.assertEqual(split_args(["-m", "x"]).passthrough, ["-m", "x"])

    def test_help(self):
        self.assertTrue(split_args(["--help"]).help)
        o = split_args(["exec", "--help"], model_short_flag=True)
        self.assertFalse(o.help)
        self.assertEqual(o.passthrough, ["exec", "--help"])

    def test_missing_value(self):
        with self.assertRaises(LauncherError):
            split_args(["--model"])


class ParseTests(unittest.TestCase):
    def test_only_loaded_llms(self):
        models, downloaded = parse_lmstudio_models(LOADED_MODELS_PAYLOAD)
        ids = [m.id for m in models]
        self.assertEqual(ids, ["qwen/qwen3-coder-30b", "openai/gpt-oss-20b",
                               "openai/gpt-oss-20b:2"])
        self.assertNotIn("text-embedding-nomic-embed-text-v1.5", ids)
        self.assertEqual(downloaded, ["google/gemma-4-31b"])

    def test_metadata(self):
        models, _ = parse_lmstudio_models(LOADED_MODELS_PAYLOAD)
        q = models[0]
        self.assertEqual(q.quantization, "Q4_K_M")
        self.assertEqual(q.params, "30B-A3B")
        self.assertEqual(q.context_length, 131072)
        self.assertEqual(q.max_context_length, 262144)
        self.assertTrue(q.tool_use)
        self.assertIsNone(q.vram_bytes)  # LM Studio doesn't report it; never invented
        self.assertIsNone(q.reasoning)
        self.assertTrue(models[1].reasoning)
        self.assertEqual(models[2].context_length, 16384)

    def test_lm_link_device_in_server_summary(self):
        from unittest import mock
        from launcher.config import Endpoint
        from launcher.providers import LMStudioProvider
        devices = {"qwen/qwen3-coder-30b": "spark-ffd6 (via LM Link)",
                   "openai/gpt-oss-20b": "this Mac", "openai/gpt-oss-20b:2": "this Mac"}
        with FakeLMStudio() as srv, \
                mock.patch("launcher.providers.lm_link_devices", return_value=devices):
            r = LMStudioProvider().probe(Endpoint("lmstudio", "t", srv.url, "X"), 3)
        self.assertEqual(r.detail, "3 models loaded · on spark-ffd6, this Mac")
        self.assertEqual(r.models[0].device, "spark-ffd6 (via LM Link)")

    def test_empty(self):
        models, downloaded = parse_lmstudio_models(EMPTY_PAYLOAD)
        self.assertEqual(models, [])
        self.assertEqual(downloaded, ["google/gemma-4-31b"])

    def test_find_model(self):
        models, _ = parse_lmstudio_models(LOADED_MODELS_PAYLOAD)
        self.assertEqual(find_model(models, "QWEN/qwen3-coder-30b").id, MODEL)
        self.assertEqual(find_model(models, "openai/gpt-oss-20b:2").id, "openai/gpt-oss-20b:2")
        self.assertIsNone(find_model(models, "google/gemma-4-31b"))

    def test_vllm_models(self):
        models, swappable, not_loaded = parse_vllm_models(VLLM_MODELS_PAYLOAD)
        self.assertEqual([m.id for m in models], [VLLM_MODEL, "sql-lora"])
        self.assertEqual((swappable, not_loaded), ([], []))
        base, lora = models
        self.assertEqual(base.provider, "vllm")
        self.assertEqual(base.context_length, 262144)  # max_model_len = what it runs with
        self.assertEqual(base.extra, {"Weights": "nvidia/Qwen3.8-Flash-Next-NVFP4"})
        self.assertEqual(lora.extra["LoRA adapter on"], VLLM_MODEL)
        # vLLM doesn't report these; they are never invented
        for attr in ("params", "quantization", "size_bytes", "vram_bytes", "tool_use"):
            self.assertIsNone(getattr(base, attr), attr)

    def test_basalt_models(self):
        models, swappable, not_loaded = parse_vllm_models(BASALT_MODELS_PAYLOAD)
        # Loaded and awake: ready. Unloaded or asleep: Basalt swaps it in on request.
        self.assertEqual([m.id for m in models], [BASALT_MODEL])
        self.assertEqual([m.id for m in swappable], ["Other Model", "Sleepy Model"])
        self.assertIn("Not loaded", swappable[0].extra)
        self.assertEqual(not_loaded, ["Broken Model"])
        # Context 0 (Basalt while a model loads) is unknown, not zero
        loading = {"data": [dict(BASALT_MODELS_PAYLOAD["data"][1], meta={"n_ctx": 0})]}
        self.assertIsNone(parse_vllm_models(loading)[1][0].context_length)
        self.assertEqual(models[0].context_length, 262144)  # meta.n_ctx
        self.assertTrue(models[0].vision)
        self.assertIsNone(models[0].tool_use)

    CODEX_TOML = '''model = "gpt-6.1"

[projects."/tmp/x"]
trust_level = "trusted"

[plugins."video-kit@example-market"]
enabled = true

[plugins."old@market"]
enabled = false   # already off

[mcp_servers.repl_tool]
command = "node"

[mcp_servers.repl_tool.env]
X = "1"

[mcp_servers."upscaler"]
url = "http://localhost:1/mcp"

[mcp_servers]
inline-one = { command = "x" }
'''

    def test_parse_codex_extensions(self):
        expected = (["repl_tool", "upscaler", "inline-one"], ["video-kit@example-market"])
        self.assertEqual(tuple(map(sorted, parse_codex_extensions(self.CODEX_TOML))),
                         tuple(map(sorted, expected)))
        # The line-based reader (Python 3.9 / 3.10) gives the same answer
        saved = sys.modules.get("tomllib", "absent")
        sys.modules["tomllib"] = None
        try:
            got = parse_codex_extensions(self.CODEX_TOML)
        finally:
            if saved == "absent":
                del sys.modules["tomllib"]
            else:
                sys.modules["tomllib"] = saved
        self.assertEqual(tuple(map(sorted, got)), tuple(map(sorted, expected)))

    def test_no_mcp_overrides(self):
        with TempDir() as d:
            path = os.path.join(d, "config.toml")
            with open(path, "w") as f:
                f.write('[mcp_servers."upscaler"]\nurl = "u"\n[plugins."video-kit@example-market"]\nenabled = true\n')
            ov, servers, plugins = no_mcp_overrides(path)
            # Names go unquoted: Codex's -c keeps quotes as part of the name.
            self.assertEqual(ov, ["features.apps=false", "mcp_servers.upscaler.enabled=false",
                                  "plugins.video-kit@example-market.enabled=false"])
            with open(path, "w") as f:
                f.write('[mcp_servers."has.dot"]\nurl = "u"\n')
            with self.assertRaises(LauncherError):
                no_mcp_overrides(path)
            # No config file: only apps are turned off
            self.assertEqual(no_mcp_overrides(os.path.join(d, "missing.toml"))[0],
                             ["features.apps=false"])

    def test_format(self):
        self.assertEqual(format_context(262144), "256K")
        self.assertEqual(format_context(23808), "23,808")
        self.assertEqual(toml_string('a "b" \\ c'), '"a \\"b\\" \\\\ c"')


# ---------------------------------------------------------------------------
# End-to-end tests
# ---------------------------------------------------------------------------

class AgentHarness(unittest.TestCase):
    """Temp dir, fake agent binaries and run_cmd(); no tests of its own."""

    def setUp(self):
        self._td = TempDir()
        self.tmp = self._td.__enter__()
        self.out = os.path.join(self.tmp, "agent.json")
        self.claude = make_fake_agent(self.tmp, "claude", "2.1.317 (Claude Code)")
        self.codex = make_fake_agent(self.tmp, "codex", "codex-cli 0.166.0")

    def tearDown(self):
        self._td.__exit__(None, None, None)

    def run_cmd(self, cmd, args, url=None, config=None, **env_extra):
        base = dict(FAKE_AGENT_OUT=self.out, LOCAL_AI_LAUNCHER_CLAUDE_BIN=self.claude,
                    LOCAL_AI_LAUNCHER_CODEX_BIN=self.codex)
        base.update(env_extra)
        env = clean_env(**base)
        if config is None and url is not None:
            config = write_config(self.tmp, [{"provider": "lmstudio", "name": "Fake",
                                              "url": url}])
        if config:
            env["LOCAL_AI_LAUNCHER_CONFIG"] = config
        return subprocess.run([sys.executable, str(ROOT / "bin" / cmd)] + args, env=env,
                              capture_output=True, text=True, timeout=60,
                              stdin=subprocess.DEVNULL)

    def agent_record(self):
        with open(self.out) as f:
            return json.load(f)


class EndToEnd(AgentHarness):

    # ---- Claude --------------------------------------------------------
    def test_claude_forwards_args_and_scopes_env(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local",
                             ["--model", MODEL, "--yes", "--resume", "abc", "--continue",
                              "--dangerously-skip-permissions", "-p", "hello world"],
                             url=srv.url, ANTHROPIC_API_KEY=API_KEY)
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = self.agent_record()
            argv, env = rec["argv"], rec["env"]
            self.assertEqual(argv[:2], ["--model", MODEL])
            self.assertEqual(argv[2], "--settings")
            self.assertEqual(argv[4:], ["--resume", "abc", "--continue",
                                        "--dangerously-skip-permissions", "-p", "hello world"])
            flag_env = json.loads(argv[3])["env"]
            # Default: through the compatibility shim on 127.0.0.1, same URL in both places
            self.assertRegex(flag_env["ANTHROPIC_BASE_URL"], r"^http://127\.0\.0\.1:\d+$")
            self.assertNotEqual(flag_env["ANTHROPIC_BASE_URL"], srv.url)
            self.assertEqual(env["ANTHROPIC_BASE_URL"], flag_env["ANTHROPIC_BASE_URL"])
            self.assertNotIn("ANTHROPIC_AUTH_TOKEN", flag_env)
            self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "lmstudio")
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            for var in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                        "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                        "ANTHROPIC_DEFAULT_FABLE_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"):
                self.assertEqual(env[var], MODEL, var)
            self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "131072")
            self.assertNotIn(API_KEY, r.stdout + r.stderr + json.dumps(rec))
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_claude_mcp_servers_flag_loads_only_those(self):
        home = write_claude_json(os.path.join(self.tmp, "home-pick"), FAKE_SERVERS)
        state = os.path.join(self.tmp, "state-pick")
        with FakeLMStudio("one") as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-servers",
                                              "gamma,alpha", "--continue"], url=srv.url,
                             CLAUDE_CONFIG_DIR=home, LOCAL_AI_LAUNCHER_STATE_DIR=state)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            i = argv.index("--mcp-config")
            self.assertEqual(argv[i - 1], "--strict-mcp-config")
            self.assertEqual(argv[i + 2:], ["--permission-mode", "acceptEdits", "--continue"])
            with open(argv[i + 1]) as f:
                self.assertEqual(list(json.load(f)["mcpServers"]), ["gamma", "alpha"])
            self.assertEqual(os.stat(argv[i + 1]).st_mode & 0o777, 0o600)
            self.assertIn("picked 2 of 3: gamma, alpha  [--mcp-servers]", r.stderr)
            self.assertNotIn("s3cret", r.stderr)
            with open(os.path.join(state, "claude-mcp-last.json")) as f:
                self.assertEqual(json.load(f), {"mode": "pick", "servers": ["gamma", "alpha"]})

            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp-servers",
                                              "alpha,nope"], url=srv.url,
                             CLAUDE_CONFIG_DIR=home, LOCAL_AI_LAUNCHER_STATE_DIR=state)
            self.assertEqual(r.returncode, 2)
            self.assertIn("Unknown MCP server: nope", r.stderr)
            self.assertIn("Available here: alpha, beta, gamma", r.stderr)

            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp",
                                              "--mcp-servers", "alpha"], url=srv.url)
            self.assertEqual(r.returncode, 2)
            self.assertIn("--mcp-servers already says", r.stderr)

    def test_claude_no_shim_and_no_mcp(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--no-shim",
                                              "--no-mcp", "--continue"], url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = self.agent_record()
            self.assertEqual(rec["env"]["ANTHROPIC_BASE_URL"], srv.url)
            self.assertEqual(json.loads(rec["argv"][3])["env"]["ANTHROPIC_BASE_URL"], srv.url)
            self.assertEqual(rec["argv"][4:], ["--strict-mcp-config", "--permission-mode", "acceptEdits", "--continue"])

    def test_mcp_defaults_without_terminal_and_flag_conflict(self):
        with FakeLMStudio() as srv:
            # --yes / no terminal: no question, MCP stays on, and the tip is shown
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("--strict-mcp-config", self.agent_record()["argv"])
            self.assertIn("Tip: --no-mcp", r.stderr)
            self.assertIn("on: your MCP servers are loaded", r.stderr)
            # your own --strict-mcp-config counts as "without", and isn't doubled
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--strict-mcp-config"],
                             url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.agent_record()["argv"].count("--strict-mcp-config"), 1)
            self.assertIn("[your --strict-mcp-config]", r.stderr)
            # both flags at once is a usage error
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes", "--mcp", "--no-mcp"],
                             url=srv.url)
            self.assertEqual(r.returncode, 2)
            # an invalid config value is reported
            cfg = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                               claude={"mcp": "maybe"})
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertIn('claude.mcp in the config must be', r.stderr)

    def test_codex_rejects_claude_only_flags(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--dry-run",
                                             "--mcp-servers", "x"], url=srv.url)
            # --mcp-servers is not a codex-local option, so it is passed through to codex
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("--mcp-servers x", r.stderr)

    def test_claude_token_stays_out_of_argv_and_output(self):
        with FakeLMStudio(token=TOKEN) as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], url=srv.url,
                             LMSTUDIO_API_KEY=TOKEN)
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = self.agent_record()
            self.assertEqual(rec["env"]["ANTHROPIC_AUTH_TOKEN"], TOKEN)
            self.assertNotIn(TOKEN, json.dumps(rec["argv"]))
            self.assertNotIn(TOKEN, r.stdout + r.stderr)
            self.assertIn("<from $LMSTUDIO_API_KEY>", r.stderr)

    def test_auth_error_without_token(self):
        with FakeLMStudio(token=TOKEN) as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("AUTH ERROR", r.stderr)
            self.assertIn("LMSTUDIO_API_KEY", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_claude_model_conflict(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local", ["--yes", "--", "--model", "other"], url=srv.url)
            self.assertEqual(r.returncode, 2)
            self.assertFalse(os.path.exists(self.out))

    def test_messages_endpoint_missing(self):
        with FakeLMStudio("no_messages") as srv:
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("/v1/messages", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    # ---- Codex ---------------------------------------------------------
    def test_codex_forwards_args_with_overrides(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("codex-local",
                             ["-m", "openai/gpt-oss-20b", "--yes", "exec",
                              "--skip-git-repo-check", "say hi"], url=srv.url,
                             OPENAI_API_KEY=API_KEY)
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            pairs = []
            i = 0
            while i < len(argv) and argv[i] == "-c":
                pairs.append(argv[i + 1])
                i += 2
            self.assertEqual(argv[i:], ["exec", "--skip-git-repo-check", "say hi"])
            self.assertIn('model_provider="local_ai_launcher"', pairs)
            base = next(p for p in pairs if ".base_url=" in p)
            # Default: through the compatibility shim on 127.0.0.1
            self.assertRegex(base, r'base_url="http://127\.0\.0\.1:\d+/v1"$')
            self.assertNotIn(srv.url, base)
            self.assertIn('model_providers.local_ai_launcher.wire_api="responses"', pairs)
            self.assertIn('model="openai/gpt-oss-20b"', pairs)
            self.assertIn("model_context_window=65536", pairs)
            self.assertFalse(any("env_key" in p for p in pairs))
            self.assertNotIn("--oss", argv)
            self.assertNotIn(API_KEY, r.stdout + r.stderr + json.dumps(argv))
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_codex_no_mcp(self):
        home = os.path.join(self.tmp, "codex-home")
        os.makedirs(home, exist_ok=True)
        with open(os.path.join(home, "config.toml"), "w") as f:
            f.write('[mcp_servers."image-server"]\ncommand = "x"\n'
                    '[plugins."video-kit@example-market"]\nenabled = true\n')
        with FakeLMStudio() as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--no-mcp", "exec", "hi"],
                             url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("off for this run: 1 MCP server, 1 plugin, ChatGPT apps", r.stderr)
            argv = self.agent_record()["argv"]
            for ov in ("features.apps=false", "mcp_servers.image-server.enabled=false",
                       "plugins.video-kit@example-market.enabled=false"):
                self.assertIn(ov, argv)
                self.assertEqual(argv[argv.index(ov) - 1], "-c")
            self.assertEqual(argv[-2:], ["exec", "hi"])
            os.remove(self.out)
            # Default: on, with a tip; nothing is turned off
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"], url=srv.url, CODEX_HOME=home)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Tip: --no-mcp", r.stderr)
            self.assertFalse(any("enabled=false" in a for a in self.agent_record()["argv"]))
            os.remove(self.out)
            # "mcp": "off" in the config, and --mcp wins over it
            cfg = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                               codex={"mcp": "off"})
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"], config=cfg, CODEX_HOME=home)
            self.assertIn("features.apps=false", self.agent_record()["argv"])
            os.remove(self.out)
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--mcp"], config=cfg,
                             CODEX_HOME=home)
            self.assertNotIn("features.apps=false", self.agent_record()["argv"])
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_codex_no_shim_points_at_server(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes", "--no-shim"], url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f'model_providers.local_ai_launcher.base_url="{srv.url}/v1"',
                          self.agent_record()["argv"])

    def test_codex_token_by_env_key(self):
        with FakeLMStudio(token=TOKEN) as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"], url=srv.url,
                             LMSTUDIO_API_KEY=TOKEN)
            self.assertEqual(r.returncode, 0, r.stderr)
            rec = self.agent_record()
            self.assertIn('model_providers.local_ai_launcher.env_key="LMSTUDIO_API_KEY"',
                          rec["argv"])
            self.assertNotIn(TOKEN, json.dumps(rec["argv"]) + r.stdout + r.stderr)
            self.assertEqual(rec["env"]["LMSTUDIO_API_KEY"], TOKEN)

    def test_codex_rejects_oss_and_model_overrides(self):
        with FakeLMStudio() as srv:
            for extra in (["--oss"], ["--local-provider", "ollama"], ["-c", "model=gpt-5"],
                          ["-c", "model_provider=openai"]):
                with self.subTest(extra=extra):
                    r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"] + extra,
                                     url=srv.url)
                    self.assertEqual(r.returncode, 2, r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_responses_endpoint_missing(self):
        with FakeLMStudio("no_responses") as srv:
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("/v1/responses", r.stderr)

    # ---- Discovery and errors -----------------------------------------
    def test_no_models_loaded(self):
        with FakeLMStudio("empty") as srv:
            for cmd in ("claude-local", "codex-local"):
                r = self.run_cmd(cmd, ["--yes"], url=srv.url)
                self.assertEqual(r.returncode, 1)
                self.assertIn(NO_MODELS_MESSAGE, r.stderr)
            self.assertFalse(os.path.exists(self.out))
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_server_not_running(self):
        url = f"http://127.0.0.1:{free_port()}"
        r = self.run_cmd("claude-local", ["--yes"], url=url)
        self.assertEqual(r.returncode, 1)
        self.assertIn("No inference server is reachable", r.stderr)
        self.assertIn("NOT RUNNING", r.stderr)

    def test_timeout(self):
        with FakeLMStudio("slow") as srv:
            cfg = write_config(self.tmp, [{"provider": "lmstudio", "url": srv.url}],
                               timeout_seconds=0.5)
            r = self.run_cmd("claude-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertIn("TIMEOUT", r.stderr)

    def test_not_an_lmstudio_server(self):
        with FakeLMStudio("notlmstudio") as srv:
            r = self.run_cmd("claude-local", ["--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("UNSUPPORTED", r.stderr)

    def test_invalid_url(self):
        r = self.run_cmd("claude-local", ["--yes"], LMSTUDIO_URL="localhost:1234")
        self.assertEqual(r.returncode, 1)
        self.assertIn("scheme is missing", r.stderr)
        r = self.run_cmd("codex-local", ["--yes", "--url", "ftp://box:1234"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("only http:// and https://", r.stderr)

    def test_planned_and_unknown_providers(self):
        for prov, code, text in (("ollama", 2, "planned"), ("foo", 2, "Unknown provider")):
            r = self.run_cmd("claude-local", ["--provider", prov, "--yes"])
            self.assertEqual(r.returncode, code, r.stderr)
            self.assertIn(text, r.stderr)

    def test_model_not_loaded(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local", ["--model", "google/gemma-4-31b", "--yes"],
                             url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("downloaded but not loaded", r.stderr)
            r = self.run_cmd("claude-local", ["--model", "nope/nope", "--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("Unsupported model identifier", r.stderr)
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_single_model_is_auto_selected(self):
        with FakeLMStudio("one") as srv:
            r = self.run_cmd("claude-local", ["--yes"], url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("the only loaded model", r.stderr)
            self.assertEqual(self.agent_record()["argv"][1], MODEL)

    def test_menu_without_terminal_explains(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local", ["--yes"], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("needs an interactive terminal", r.stderr)
            r = self.run_cmd("claude-local", ["--model", MODEL], url=srv.url)
            self.assertEqual(r.returncode, 1)
            self.assertIn("--yes", r.stderr)

    def test_low_context_warning_and_dry_run(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("claude-local", ["--model", "openai/gpt-oss-20b:2", "--dry-run"],
                             url=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("below the 32K minimum", r.stderr)
            self.assertIn("Dry run", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_two_servers_from_env(self):
        with FakeLMStudio() as a, FakeLMStudio("one") as b:
            urls = f"{a.url},{b.url}"
            r = self.run_cmd("codex-local", ["--yes", "--no-shim", "--model", "openai/gpt-oss-20b"],
                             LMSTUDIO_URL=urls)
            # only server a has that model, so no menu is needed
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f'base_url="{a.url}/v1"', " ".join(self.agent_record()["argv"]))
            os.remove(self.out)
            r = self.run_cmd("codex-local", ["--yes", "--model", MODEL], LMSTUDIO_URL=urls)
            self.assertEqual(r.returncode, 1)  # on both: menu needed, no terminal
            self.assertIn("LMSTUDIO_URL #1", r.stderr)
            self.assertIn("LMSTUDIO_URL #2", r.stderr)
            r = self.run_cmd("codex-local", ["--yes", "--no-shim", "--model", MODEL, "--url", b.url],
                             LMSTUDIO_URL=urls)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f'base_url="{b.url}/v1"', " ".join(self.agent_record()["argv"]))

    def test_help_and_info_passthrough(self):
        for cmd in ("claude-local", "codex-local"):
            r = self.run_cmd(cmd, ["--help"])
            self.assertEqual(r.returncode, 0)
            self.assertIn(f"{cmd}:", r.stdout)
            self.assertFalse(os.path.exists(self.out))
        r = self.run_cmd("claude-local", ["--", "--help"])
        self.assertEqual(r.returncode, 0, r.stderr)
        rec = self.agent_record()
        self.assertEqual(rec["argv"], ["--help"])
        self.assertNotIn("ANTHROPIC_BASE_URL", rec["env"])

    def test_missing_cli(self):
        with FakeLMStudio() as srv:
            env = dict(HOME=self.tmp, PATH="/usr/bin:/bin")
            r = self.run_cmd("claude-local", ["--model", MODEL, "--yes"], url=srv.url,
                             LOCAL_AI_LAUNCHER_CLAUDE_BIN="", **env)
            self.assertEqual(r.returncode, 1)
            self.assertIn("'claude') was not found", r.stderr)
            r = self.run_cmd("codex-local", ["--model", MODEL, "--yes"], url=srv.url,
                             LOCAL_AI_LAUNCHER_CODEX_BIN="", **env)
            self.assertEqual(r.returncode, 1)
            self.assertIn("'codex') was not found", r.stderr)

    def test_doctor(self):
        with FakeLMStudio() as srv:
            r = self.run_cmd("local-ai-launcher", ["doctor", "--quick"], url=srv.url)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("RUNNING", r.stdout)
            self.assertIn("POST /v1/responses: available", r.stdout)
            self.assertIn("count_tokens: not offered", r.stdout)
            self.assertIn("planned, phase 2", r.stdout)
            self.assertEqual(srv.generation_or_load_requests(), [])


class VLLMEndToEnd(AgentHarness):
    """The same launchers against a fake vLLM server."""

    def vllm_config(self, url, **extra):
        return write_config(self.tmp, [{"provider": "vllm", "name": "Fake vLLM", "url": url}],
                            **extra)

    def test_claude_on_vllm(self):
        with FakeVLLM() as srv:
            r = self.run_cmd("claude-local", ["--model", VLLM_MODEL, "--yes", "-p", "hi"],
                             config=self.vllm_config(srv.url), ANTHROPIC_API_KEY=API_KEY)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("vLLM 0.30.0", r.stderr)
            rec = self.agent_record()
            argv, env = rec["argv"], rec["env"]
            self.assertEqual(argv[:2], ["--model", VLLM_MODEL])
            self.assertEqual(argv[4:], ["--permission-mode", "acceptEdits", "-p", "hi"])
            self.assertRegex(env["ANTHROPIC_BASE_URL"], r"^http://127\.0\.0\.1:\d+$")
            self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "vllm")
            self.assertEqual(env["ANTHROPIC_DEFAULT_OPUS_MODEL"], VLLM_MODEL)
            self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "262144")
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            self.assertNotIn(API_KEY, r.stdout + r.stderr + json.dumps(rec))
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_codex_on_vllm_no_shim(self):
        with FakeVLLM() as srv:
            r = self.run_cmd("codex-local", ["-m", "sql-lora", "--yes", "--no-shim", "exec", "x"],
                             config=self.vllm_config(srv.url))
            self.assertEqual(r.returncode, 0, r.stderr)
            argv = self.agent_record()["argv"]
            self.assertIn(f'model_providers.local_ai_launcher.base_url="{srv.url}/v1"', argv)
            self.assertIn('model="sql-lora"', argv)
            self.assertIn("model_context_window=262144", argv)
            self.assertEqual(argv[-2:], ["exec", "x"])
            self.assertEqual(srv.generation_or_load_requests(), [])

    def test_vllm_token(self):
        with FakeVLLM(token=TOKEN) as srv:
            cfg = self.vllm_config(srv.url)
            r = self.run_cmd("claude-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertIn("AUTH ERROR", r.stderr)
            self.assertIn("VLLM_API_KEY", r.stderr)
            r = self.run_cmd("claude-local", ["--model", VLLM_MODEL, "--yes"], config=cfg,
                             VLLM_API_KEY=TOKEN)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.agent_record()["env"]["ANTHROPIC_AUTH_TOKEN"], TOKEN)
            self.assertNotIn(TOKEN, r.stdout + r.stderr)
            self.assertIn("<from $VLLM_API_KEY>", r.stderr)
            r = self.run_cmd("codex-local", ["--model", VLLM_MODEL, "--yes"], config=cfg,
                             VLLM_API_KEY=TOKEN)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('model_providers.local_ai_launcher.env_key="VLLM_API_KEY"',
                          self.agent_record()["argv"])

    def test_url_without_provider_is_detected(self):
        with FakeVLLM("one") as v, FakeLMStudio("one") as lm:
            empty = write_config(self.tmp, [])
            r = self.run_cmd("codex-local", ["--url", v.url, "--yes", "--no-shim"], config=empty)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("vLLM · --url", r.stderr)
            self.assertNotIn("LM Studio · --url", r.stderr)
            self.assertIn(f'base_url="{v.url}/v1"', " ".join(self.agent_record()["argv"]))
            r = self.run_cmd("claude-local", ["--url", lm.url, "--yes"], config=empty)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("LM Studio · --url", r.stderr)
            self.assertEqual(self.agent_record()["argv"][1], MODEL)

    def test_vllm_provider_refuses_other_servers(self):
        # LM Studio's /v1/models lists downloaded models too; using one would load it.
        with FakeLMStudio() as lm:
            r = self.run_cmd("claude-local", ["--yes"], config=self.vllm_config(lm.url))
            self.assertEqual(r.returncode, 1)
            self.assertIn("UNSUPPORTED", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_hibana_server(self):
        # Hibana: owned_by "hibana", no max_model_len, no /v1/responses.
        with FakeVLLM("hibana") as srv:
            cfg = write_config(self.tmp, [{"provider": "vllm", "name": "Hibana", "url": srv.url,
                                           "context_tokens": 262144}])
            r = self.run_cmd("claude-local", ["--yes", "-p", "hi"], config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("1 model loaded · Hibana", r.stderr)
            env = self.agent_record()["env"]
            self.assertEqual(env["ANTHROPIC_MODEL"], VLLM_MODEL)
            self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "262144")
            os.remove(self.out)
            r = self.run_cmd("codex-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertIn("/v1/responses", r.stderr)
            self.assertFalse(os.path.exists(self.out))
            self.assertEqual(srv.generation_or_load_requests(), [])
            # Without context_tokens nothing is invented
            r = self.run_cmd("claude-local", ["--yes"], config=self.vllm_config(srv.url))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS", self.agent_record()["env"])

    def test_basalt_server(self):
        # Basalt: owned_by "basalt", meta.n_ctx, status/asleep, both APIs, a model id with spaces.
        with FakeVLLM("basalt") as srv:
            cfg = write_config(self.tmp, [{"provider": "vllm", "name": "Basalt", "url": srv.url}])
            r = self.run_cmd("claude-local", ["--yes", "-p", "hi"], config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("1 model loaded, 2 to swap in, 1 not loaded · Basalt", r.stderr)
            self.assertNotIn("swaps it in", r.stderr)  # --yes keeps the loaded model
            rec = self.agent_record()
            self.assertEqual(rec["env"]["ANTHROPIC_MODEL"], BASALT_MODEL)
            self.assertEqual(rec["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "262144")
            self.assertIn(BASALT_MODEL, rec["argv"])
            os.remove(self.out)
            r = self.run_cmd("codex-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('model="Inkling 2 Mini"', " ".join(self.agent_record()["argv"]))
            os.remove(self.out)
            # An unloaded or sleeping model is offered: the session's first request
            # swaps it in. The launcher's own checks name only the loaded model.
            for name in ("Other Model", "Sleepy Model"):
                for agent in ("claude-local", "codex-local"):
                    r = self.run_cmd(agent, ["--yes", "--model", name], config=cfg)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertIn(f"'{name}' is not loaded on Basalt", r.stderr)
                    self.assertIn(f"unloads {BASALT_MODEL}", r.stderr)
                    self.assertIn("(once swapped in)", r.stderr)
                    self.assertIn(name, " ".join(self.agent_record()["argv"] +
                                                 list(self.agent_record()["env"].values())))
                    os.remove(self.out)
            # A failed entry is refused, never requested
            r = self.run_cmd("claude-local", ["--yes", "--model", "Broken Model"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertFalse(os.path.exists(self.out))
            self.assertEqual(srv.generation_or_load_requests(), [])
            self.assertEqual(set(srv.models_named()), {BASALT_MODEL})

    def test_context_tokens_never_overrides_the_server(self):
        with FakeVLLM("one") as srv:
            cfg = write_config(self.tmp, [{"provider": "vllm", "url": srv.url,
                                           "context_tokens": 65536}])
            r = self.run_cmd("claude-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(self.agent_record()["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"],
                             "262144")
            for bad in ("lots", 0, True):
                cfg = write_config(self.tmp, [{"provider": "vllm", "url": srv.url,
                                               "context_tokens": bad}])
                r = self.run_cmd("claude-local", ["--dry-run"], config=cfg)
                self.assertEqual(r.returncode, 1, bad)
                self.assertIn("context_tokens must be a positive integer", r.stderr)

    def test_vllm_env_override_and_small_context(self):
        with FakeVLLM("small_ctx") as srv:
            r = self.run_cmd("claude-local", ["--dry-run"], config=write_config(self.tmp, []),
                             VLLM_URL=srv.url)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("vLLM · VLLM_URL", r.stderr)
            self.assertIn("--max-model-len", r.stderr)

    def test_only_servers_with_models_are_offered(self):
        # Two running servers, but only the vLLM one has a model: it is picked
        # without a menu (no terminal needed), and the empty one isn't listed.
        with FakeLMStudio("empty") as lm, FakeVLLM("one") as v:
            cfg = write_config(self.tmp, [
                {"provider": "lmstudio", "name": "Empty LM Studio", "url": lm.url},
                {"provider": "vllm", "name": "Fake vLLM", "url": v.url},
                {"provider": "vllm", "name": "Down", "url": f"http://127.0.0.1:{free_port()}"}])
            r = self.run_cmd("claude-local", ["--yes", "--no-shim"], config=cfg)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("Empty LM Studio", r.stderr)
            self.assertNotIn("Down", r.stderr)
            self.assertIn("Not shown: 1 server with no model loaded, 1 not reachable", r.stderr)
            self.assertIn("✔ Server: vLLM · Fake vLLM", r.stderr)
            self.assertEqual(self.agent_record()["env"]["ANTHROPIC_BASE_URL"], v.url)

    def test_no_server_has_a_model(self):
        with FakeLMStudio("empty") as a, FakeLMStudio("empty") as b:
            cfg = write_config(self.tmp, [
                {"provider": "lmstudio", "name": "Empty A", "url": a.url},
                {"provider": "lmstudio", "name": "Empty B", "url": b.url}])
            r = self.run_cmd("codex-local", ["--yes"], config=cfg)
            self.assertEqual(r.returncode, 1)
            self.assertIn(NO_MODELS_MESSAGE, r.stderr)
            self.assertIn("Running, but with no model in memory", r.stderr)
            self.assertIn("Empty B", r.stderr)
            self.assertFalse(os.path.exists(self.out))

    def test_vllm_doctor(self):
        with FakeVLLM() as srv:
            r = self.run_cmd("local-ai-launcher", ["doctor", "--quick"],
                             config=self.vllm_config(srv.url))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("RUNNING", r.stdout)
            self.assertIn("Weights: nvidia/Qwen3.8-Flash-Next-NVFP4", r.stdout)
            self.assertIn("POST /v1/messages: available", r.stdout)
            self.assertIn("POST /v1/responses: available", r.stdout)
            self.assertIn("POST /v1/messages/count_tokens: available", r.stdout)
            self.assertEqual(srv.generation_or_load_requests(), [])


if __name__ == "__main__":
    unittest.main()
