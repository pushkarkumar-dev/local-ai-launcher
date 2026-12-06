"""Interactive menu tests in a real pseudo-terminal: arrow keys, j/k,
numbers, the plain numbered menu, cancellation (q, Esc, Ctrl-C, "n")."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import select
import struct
import sys
import termios
import time
import unittest
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeLMStudio, TempDir, make_fake_agent, write_config  # noqa: E402

DOWN = b"\x1b[B"
MCP_PROMPT = "MCP servers for this session:"
UP = b"\x1b[A"
ESC = b"\x1b"


def run_in_pty(argv: List[str], env: dict, script: List[Tuple[str, bytes]],
               timeout: float = 30.0) -> Tuple[int, str]:
    """Run argv in a pty. For each (text, keys): wait until text has appeared
    in the output since the previous step, then type keys."""
    pid, fd = pty.fork()
    if pid == 0:  # child
        os.execve(argv[0], argv, env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    out = b""
    pos = 0
    deadline = time.time() + timeout
    steps = list(script)
    while True:
        if steps:
            want, keys = steps[0]
            idx = out.find(want.encode(), pos)
            if idx != -1:
                time.sleep(0.15)  # let the menu finish drawing / enter cbreak mode
                os.write(fd, keys)
                pos = idx + len(want)
                steps.pop(0)
                continue
        if time.time() > deadline:
            os.kill(pid, 9)
            raise AssertionError(f"timed out waiting for {steps[0][0]!r}; output:\n"
                                 + out.decode("utf-8", "replace"))
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                chunk = b""
            if not chunk:
                break
            out += chunk
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") \
        else (status >> 8)
    return code, out.decode("utf-8", "replace")


class MenuTests(unittest.TestCase):
    def setUp(self):
        self._td = TempDir()
        self.tmp = self._td.__enter__()
        self.out = os.path.join(self.tmp, "agent.json")
        self.claude = make_fake_agent(self.tmp, "claude", "2.1.317 (Claude Code)")
        self.codex = make_fake_agent(self.tmp, "codex", "codex-cli 0.166.0")

    def tearDown(self):
        self._td.__exit__(None, None, None)

    def env(self, urls: List[str], **extra) -> dict:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("LMSTUDIO_", "LOCAL_AI_LAUNCHER", "ANTHROPIC_"))}
        cfg = write_config(self.tmp, [{"provider": "lmstudio", "name": f"Fake {i + 1}",
                                       "url": u} for i, u in enumerate(urls)])
        env.update(TERM="xterm-256color", NO_COLOR="1", LOCAL_AI_LAUNCHER_CONFIG=cfg,
                   LOCAL_AI_LAUNCHER_NO_LMS="1", FAKE_AGENT_OUT=self.out,
                   LOCAL_AI_LAUNCHER_CLAUDE_BIN=self.claude,
                   LOCAL_AI_LAUNCHER_CODEX_BIN=self.codex,
                   CLAUDE_CONFIG_DIR=os.path.join(self.tmp, "claude-home"),
                   LOCAL_AI_LAUNCHER_STATE_DIR=os.path.join(self.tmp, "state"))
        env.update(extra)
        return env

    def argv(self, cmd: str, *args: str) -> List[str]:
        return [sys.executable, str(ROOT / "bin" / cmd), *args]

    def launched_model(self, cmd: str = "claude") -> str:
        with open(self.out) as f:
            argv = json.load(f)["argv"]
        if cmd == "claude":
            return argv[1]
        return next(a.split("=", 1)[1].strip('"') for a in argv if a.startswith("model="))

    def test_arrow_down_and_enter(self):
        with FakeLMStudio() as srv:
            code, out = run_in_pty(self.argv("claude-local", "--resume"), self.env([srv.url]),
                                   [("Select a loaded model:", DOWN + b"\r"),
                                    (MCP_PROMPT, DOWN + b"\r"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            self.assertEqual(self.launched_model(), "openai/gpt-oss-20b")
            self.assertIn("Qwen3 Coder 30B", out)
            self.assertIn("Quantization: Q4_K_M", out)
            self.assertIn("No MCP servers", out)
            self.assertIn("[FASTER]", out)
            with open(self.out) as f:
                argv = json.load(f)["argv"]
            self.assertEqual(argv[-4:], ["--strict-mcp-config", "--permission-mode", "acceptEdits", "--resume"])

    def test_j_k_and_wraparound(self):
        with FakeLMStudio() as srv:
            code, out = run_in_pty(self.argv("codex-local"), self.env([srv.url]),
                                   [("Select a loaded model:", UP + b"j" + b"k" + b"\r"),
                                    ("Launch now?", b"\r")])
            # UP from the first item wraps to the last (gpt-oss-20b:2); j wraps to the
            # first; k wraps back to the last. Its 16K context triggers a warning, so
            # Enter means "no" and nothing is launched.
            self.assertEqual(code, 130, out)
            self.assertIn("below the 32K minimum", out)
            self.assertFalse(os.path.exists(self.out))

    def test_number_selects_and_codex_launches(self):
        with FakeLMStudio() as srv:
            code, out = run_in_pty(self.argv("codex-local", "resume", "--last"),
                                   self.env([srv.url]),
                                   [("Select a loaded model:", b"1"),
                                    ("Launch now?", b"\r")])
            self.assertEqual(code, 0, out)
            self.assertEqual(self.launched_model("codex"), "qwen/qwen3-coder-30b")
            with open(self.out) as f:
                self.assertEqual(json.load(f)["argv"][-2:], ["resume", "--last"])

    def test_server_menu_then_model_menu(self):
        with FakeLMStudio() as a, FakeLMStudio() as b:
            code, out = run_in_pty(self.argv("claude-local", "--no-shim"),
                                   self.env([a.url, b.url]),
                                   [("Select inference server:", b"2"),
                                    ("Select a loaded model:", b"1"),
                                    (MCP_PROMPT, b"1"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            with open(self.out) as f:
                rec = json.load(f)
            self.assertEqual(rec["env"]["ANTHROPIC_BASE_URL"], b.url)
            self.assertNotIn("--strict-mcp-config", rec["argv"])
            self.assertIn("MCP       on: your MCP servers are loaded", out)
            self.assertIn("[RUNNING]", out)

    def test_server_menu_leaves_out_servers_without_models(self):
        with FakeLMStudio("empty") as e, FakeLMStudio() as a, FakeLMStudio("one") as b:
            code, out = run_in_pty(self.argv("claude-local", "--no-shim", "--no-mcp"),
                                   self.env([e.url, a.url, b.url]),
                                   [("Select inference server:", DOWN + b"\r"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            self.assertNotIn("Fake 1", out)  # the empty server
            self.assertIn("Not shown: 1 server with no model loaded", out)
            self.assertIn("1. LM Studio · Fake 2", out)
            self.assertIn("2. LM Studio · Fake 3", out)
            with open(self.out) as f:
                self.assertEqual(json.load(f)["env"]["ANTHROPIC_BASE_URL"], b.url)

    def test_plain_numbered_menu(self):
        with FakeLMStudio() as srv:
            code, out = run_in_pty(self.argv("claude-local"),
                                   self.env([srv.url], LOCAL_AI_LAUNCHER_PLAIN_MENU="1"),
                                   [("Select [1-3", b"9\n"),
                                    ("between 1 and 3", b"2\n"),
                                    ("Select [1-2", b"2\n"),
                                    ("Launch now?", b"y\n")])
            self.assertEqual(code, 0, out)
            self.assertEqual(self.launched_model(), "openai/gpt-oss-20b")
            with open(self.out) as f:
                self.assertIn("--strict-mcp-config", json.load(f)["argv"])

    def test_cancel_keys(self):
        for keys in (b"q", ESC, b"\x03"):
            with self.subTest(keys=keys), FakeLMStudio() as srv:
                code, out = run_in_pty(self.argv("claude-local"), self.env([srv.url]),
                                       [("Select a loaded model:", keys)])
                self.assertEqual(code, 130, out)
                self.assertIn("Cancelled. Nothing was launched.", out)
                self.assertFalse(os.path.exists(self.out))

    def test_cancel_at_confirmation(self):
        with FakeLMStudio("one") as srv:
            code, out = run_in_pty(self.argv("claude-local"), self.env([srv.url]),
                                   [(MCP_PROMPT, b"\r"), ("Launch now?", b"n")])
            self.assertEqual(code, 130, out)
            self.assertFalse(os.path.exists(self.out))

    def test_cancel_at_mcp_menu(self):
        with FakeLMStudio("one") as srv:
            code, out = run_in_pty(self.argv("claude-local"), self.env([srv.url]),
                                   [(MCP_PROMPT, b"q")])
            self.assertEqual(code, 130, out)
            self.assertFalse(os.path.exists(self.out))

    def test_mcp_flags_and_config_skip_the_question(self):
        cases = ((["--no-mcp"], {}, True),
                 (["--mcp"], {}, False),
                 ([], {"claude": {"mcp": "off"}}, True),
                 ([], {"claude": {"mcp": "on"}}, False))
        for args, cfg_extra, stripped in cases:
            with self.subTest(args=args, cfg=cfg_extra), FakeLMStudio("one") as srv:
                env = self.env([srv.url])
                if cfg_extra:
                    env["LOCAL_AI_LAUNCHER_CONFIG"] = write_config(
                        self.tmp, [{"provider": "lmstudio", "url": srv.url}], **cfg_extra)
                code, out = run_in_pty(self.argv("claude-local", *args), env,
                                       [("Launch now?", b"y")])
                self.assertEqual(code, 0, out)
                self.assertNotIn(MCP_PROMPT, out)
                with open(self.out) as f:
                    argv = json.load(f)["argv"]
                self.assertEqual("--strict-mcp-config" in argv, stripped)
                os.remove(self.out)

    def _write_servers(self) -> None:
        home = os.path.join(self.tmp, "claude-home")
        os.makedirs(home, exist_ok=True)
        with open(os.path.join(home, ".claude.json"), "w") as f:
            json.dump({"mcpServers": {
                "alpha": {"command": "node", "args": ["/srv/a.js"], "env": {"T": "s3cret"}},
                "beta": {"type": "http", "url": "http://127.0.0.1:9/mcp"},
                "gamma": {"command": "uvx", "args": ["gamma-mcp"]}}}, f)

    def _picked(self) -> List[str]:
        with open(self.out) as f:
            argv = json.load(f)["argv"]
        self.assertIn("--strict-mcp-config", argv)
        with open(argv[argv.index("--mcp-config") + 1]) as f:
            return list(json.load(f)["mcpServers"])

    def test_choose_mcp_servers_checklist_and_memory(self):
        self._write_servers()
        with FakeLMStudio("one") as srv:
            env = self.env([srv.url])
            # 3 = Choose…; tick alpha (Space), move down twice, tick gamma (x), Enter
            code, out = run_in_pty(self.argv("claude-local", "--no-shim"), env,
                                   [(MCP_PROMPT, b"3"),
                                    ("Tick the MCP servers", b" " + DOWN + DOWN + b"x"),
                                    ("2 of 3 ticked", b"\r"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            self.assertIn("Choose MCP servers", out)
            self.assertIn("stdio · node a.js · user", out)
            self.assertNotIn("s3cret", out)
            self.assertIn("picked 2 of 3: alpha, gamma", out)
            self.assertEqual(self._picked(), ["alpha", "gamma"])
            os.remove(self.out)
            # second run: the menu starts on "Choose…" with alpha and gamma ticked;
            # Enter, Enter keeps them, then "a" twice is all → none → all
            code, out = run_in_pty(self.argv("claude-local", "--no-shim"), env,
                                   [("Last time: alpha, gamma", b"\r"),
                                    ("2 of 3 ticked", b"a"),
                                    ("3 of 3 ticked", b"\r"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            self.assertEqual(self._picked(), ["alpha", "beta", "gamma"])

    def test_choose_none_means_no_mcp(self):
        self._write_servers()
        with FakeLMStudio("one") as srv:
            code, out = run_in_pty(self.argv("claude-local", "--no-shim"), self.env([srv.url]),
                                   [(MCP_PROMPT, b"3"), ("0 of 3 ticked", b"\r"),
                                    ("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            with open(self.out) as f:
                argv = json.load(f)["argv"]
            self.assertIn("--strict-mcp-config", argv)
            self.assertNotIn("--mcp-config", argv)
            self.assertIn("picked none", out)

    def test_choose_plain_menu_and_pick_config(self):
        self._write_servers()
        with FakeLMStudio("one") as srv:
            env = self.env([srv.url], LOCAL_AI_LAUNCHER_PLAIN_MENU="1")
            env["LOCAL_AI_LAUNCHER_CONFIG"] = write_config(
                self.tmp, [{"provider": "lmstudio", "url": srv.url}], claude={"mcp": "pick"})
            code, out = run_in_pty(self.argv("claude-local", "--no-shim"), env,
                                   [("Numbers to load", b"9\n"),
                                    ("Please enter numbers", b"2-3\n"),
                                    ("Launch now?", b"y\n")])
            self.assertEqual(code, 0, out)
            self.assertNotIn(MCP_PROMPT, out)  # "pick" goes straight to the checklist
            self.assertEqual(self._picked(), ["beta", "gamma"])

    def test_no_servers_hides_choose(self):
        with FakeLMStudio("one") as srv:
            code, out = run_in_pty(self.argv("claude-local"), self.env([srv.url]),
                                   [(MCP_PROMPT, b"q")])
            self.assertEqual(code, 130, out)
            self.assertNotIn("Choose MCP servers", out)

    def test_codex_has_no_mcp_question(self):
        with FakeLMStudio("one") as srv:
            code, out = run_in_pty(self.argv("codex-local"), self.env([srv.url]),
                                   [("Launch now?", b"y")])
            self.assertEqual(code, 0, out)
            self.assertNotIn(MCP_PROMPT, out)

    def test_cancel_plain_menu(self):
        with FakeLMStudio() as srv:
            code, out = run_in_pty(self.argv("codex-local"),
                                   self.env([srv.url], LOCAL_AI_LAUNCHER_PLAIN_MENU="1"),
                                   [("Select [1-3", b"q\n")])
            self.assertEqual(code, 130, out)
            self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
